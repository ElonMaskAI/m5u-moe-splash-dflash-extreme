#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/verify_tree.h"

// The convolution inputs before a command's first row: the rows a state
// cell carries, or after `consumed` rows (in `rows`) the last of those rows
// and the carried ones: row r of the carried state the rows leave, at(r, c)
// its channel c. The consumed rows are the first of `rows`, or, given a path
// (a decode step's pending path, a row mask of its previous step's tape),
// the rows the path holds in its order.
struct GdnConvHistory {
  device const bfloat *row_of[SPLASH_GDN_CONVOLUTION_TAPS - 1];

  bfloat at(uint row, uint channel) const { return row_of[row][channel]; }
};

inline GdnConvHistory gdn_conv_history(device const bfloat *carried, device const bfloat *rows, uint conv_dim,
                                       uint rows_width, uint consumed, uint path = 0) {
  constexpr uint Carried = SPLASH_GDN_CONVOLUTION_TAPS - 1;
  GdnConvHistory history;
  for (uint row = 0; row < Carried; ++row) {
    const uint source = consumed + row;
    const uint index = source - Carried;
    history.row_of[row] = source < Carried ? carried + source * conv_dim
                                           : rows + (path ? splash_path_row(path, index) : index) * rows_width;
  }
  return history;
}

// The rows of a token's convolution inputs, at its taps' positions: the
// token at `depth` of a path, its own row and its predecessors' of the
// command at rows path_rows[tap] (tap position depth + tap, the token's own
// the last), the path's tokens before the command's rows from the history.
struct GdnConvTaps {
  device const bfloat *row_of[SPLASH_GDN_CONVOLUTION_TAPS];
};

inline GdnConvTaps gdn_conv_taps(device const bfloat *packed, uint packed_width, GdnConvHistory history, uint depth,
                                 thread const uint (&path_rows)[SPLASH_GDN_CONVOLUTION_TAPS]) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS, Carried = Taps - 1;
  GdnConvTaps taps;
  for (uint tap = 0; tap < Taps; ++tap) {
    const uint position = depth + tap;
    taps.row_of[tap] = position < Carried ? history.row_of[position] : packed + path_rows[tap] * packed_width;
  }
  return taps;
}

// The same for a token of the command's rows in order, the path of a
// prompt's rows.
inline GdnConvTaps gdn_conv_taps(device const bfloat *packed, uint packed_width, GdnConvHistory history,
                                 uint token) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS, Carried = Taps - 1;
  uint rows[Taps];
  for (uint tap = 0; tap < Taps; ++tap)
    rows[tap] = token + tap - Carried;
  return gdn_conv_taps(packed, packed_width, history, token, rows);
}

// Causal convolution of one channel over a token's taps, rounded to bf16 and
// gated by SiLU.
inline bfloat gdn_conv_silu(GdnConvTaps taps, device const bfloat *conv_weights, uint channel) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS;
  float value = 0.0f;
  for (uint tap = 0; tap < Taps; ++tap)
    value += float(taps.row_of[tap][channel]) * float(conv_weights[channel * Taps + tap]);
  value = float(bfloat(value));
  return bfloat(splash_silu(value));
}

// The gates of one (token, value head): beta = sigmoid(b) and
// decay = exp(a_scale * softplus(bf16(a + dt_bias))), the softplus rounded to
// bf16 as the reference does.
struct GdnGates {
  bfloat beta;
  float decay;
};

inline GdnGates gdn_gates(device const bfloat *packed_row,
                          device const bfloat *dt_bias,
                          device const float *a_scale, uint b_offset,
                          uint a_offset, uint head) {
  float b = float(packed_row[b_offset + head]);
  GdnGates gates;
  gates.beta = bfloat(splash_sigmoid(b));
  bfloat x = bfloat(float(packed_row[a_offset + head]) + float(dt_bias[head]));
  float xf = float(x);
  bfloat softplus =
      bfloat(max(xf, 0.0f) +
             fast::log2(1.0f + fast::exp2(-1.44269504089f * abs(xf))) *
                 0.69314718056f);
  gates.decay = fast::exp(a_scale[head] * float(softplus));
  return gates;
}

// The position of value head `head` among the GDN output's head blocks: the
// head itself, or with `tiled` llama.cpp's GGUF order, which puts value head
// j of every key head next to each other (GDNGatePrefillParams).
template <uint KeyHeads, uint ValueHeads>
inline uint gdn_output_head(uint head, bool tiled) {
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  return tiled ? (head % HeadsPerKey) * KeyHeads + head / HeadsPerKey : head;
}

// Gated RMSNorm of one row (HeadDim = 128 dimensions, 32g + lane per lane)
// by one simdgroup without barriers or threadgroup scratch. Reassociation is
// off so prefill_gdn_gate, gdn_decode_gate, and verify_gdn_gate_split produce
// bitwise identical outputs; recurrent_row and hidden_row may alias.
template <uint HeadDim, class RecurrentRow, class W>
inline void gdn_gate_simdgroup_row(RecurrentRow recurrent_row,
                                   device const bfloat *packed_z_row,
                                   device const W *norm_weight,
                                   device bfloat *hidden_row,
                                   bool sigmoid_gate, uint lane,
                                   threadgroup bfloat *shared_row = nullptr) {
#pragma clang fp reassociate(off)
  static_assert(HeadDim % 32 == 0, "one lane per 32 head dimensions");
  constexpr uint Groups = HeadDim / 32;
  bfloat gate[Groups];
  W weight[Groups];
  float value[Groups];
  for (uint g = 0; g < Groups; ++g) {
    const uint dim = 32 * g + lane;
    gate[g] = packed_z_row[dim];
    weight[g] = norm_weight[dim];
    value[g] = float(recurrent_row[dim]);
  }
  float total = 0.0f;
  for (uint g = 0; g < Groups; ++g)
    total += simd_sum(value[g] * value[g]);
  const float inverse = rsqrt(total / HeadDim + kRmsEpsilon);
  for (uint g = 0; g < Groups; ++g) {
    const uint dim = 32 * g + lane;
    const bfloat normalized = bfloat((value[g] * inverse) * float(weight[g]));
    const float z = float(gate[g]);
    // Qwen3.5 gates by silu(z), the Qwen4 architecture by sigmoid(z).
    const bfloat gated = bfloat((float(normalized) * (sigmoid_gate ? 1.0f : z)) /
                                (1.0f + fast::exp2(-1.44269504089f * z)));
    hidden_row[dim] = gated;
    if (shared_row)
      shared_row[dim] = gated;
  }
}

// Gated RMSNorm of four consecutive (token, value head) tasks per 128-thread
// threadgroup (one task per simdgroup, zero barriers, zero threadgroup memory).
// ValueHeads is a multiple of 4 for every compiled geometry, so every task in
// the grid lies within tokens * ValueHeads.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth, class W>
inline void gdn_gate_phase(device const bfloat *recurrent,
                           device const bfloat *packed,
                           device const W *norm_weight, device bfloat *hidden,
                           uint group, bool tiled, uint lane, uint simd_group,
                           bool sigmoid_gate = false) {
  static_assert(ValueHeads % 4 == 0, "four tasks per threadgroup tile every token");
  const uint task = group * 4 + simd_group;
  const uint token = task / ValueHeads;
  const uint head = task % ValueHeads;
  const ulong hidden_base =
      (ulong(token) * ValueHeads +
       gdn_output_head<KeyHeads, ValueHeads>(head, tiled)) *
      HeadDim;
  gdn_gate_simdgroup_row<HeadDim>(
      recurrent + ulong(task) * HeadDim,
      packed + ulong(token) * PackedWidth + ConvDim + head * HeadDim,
      norm_weight, hidden + hidden_base, sigmoid_gate, lane);
}
