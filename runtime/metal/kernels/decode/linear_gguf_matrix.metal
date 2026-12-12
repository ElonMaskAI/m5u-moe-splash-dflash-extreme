// Decode projections of 3 to 64 rows (ops::LinearTile::GgufMatrix): the column tile's grid, a threadgroup of
// GGUF_COLUMN_SPLITS simdgroups along K over GGUF_COLUMN_COLUMNS columns of one K partition (grid.y), whose
// simdgroups run matmul2d on 16-row fragments with the weights decoded into registers (kernels/common/
// gguf_matrix_tile.h), in the format its tensor holds at run time (fused_formats, kernels/common/gguf_segments.h).
// The staged tile stages each 32-input step in threadgroup memory behind a barrier; the matrix tile streams the planes
// as the column tile does and keeps every simdgroup's chain to its share of K.
//
// After K, each fi's sums meet in threadgroup memory and fold in simdgroup order, so a value depends on its K
// partitions alone, not on the other columns or rows. Unsplit, the threadgroup stores it as the tiles do (kernels/
// common/gguf_tile.h): bf16, or fp32 (the plain epilogue's logits), plus the residual, bf16(v) * silu(gate) (_g, the
// up pass of a gate/up pair), or a hyper-connection mix's low step of v (_l); split, it stores its fp32 partials
// [split][row][destination column] and the last partition to arrive adds them in partition order
// (kernels/common/split_reduce.h).
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "metal/abi/Sampling.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/split_reduce.h"

namespace gguf_matrix {

// A tensor's planes, bound in slots (w0, w1, meta).
struct Planes {
  device uchar *w0, *w1, *meta;
};

// A threadgroup's memory for standard matrix projections: `table` is only read
// during the K loop, `parts` is only written/read during the post-K fragment
// fold (behind a threadgroup barrier), and `arrival` is only written/read in
// split_arrive_last after the last fragment fold (behind a threadgroup
// barrier). Unioning them shrinks threadgroup memory from 17,412 B to exactly
// 16,384 B (16 KiB), avoiding the >16 KiB occupancy cliff.
struct Shared {
  union {
    half2 table[kQuantPairTableEntries];
    float parts[GGUF_COLUMN_SPLITS][kMatrixFragmentRows][GGUF_COLUMN_COLUMNS];
    uint arrival;
  };
};
static_assert(sizeof(Shared) <= 16384, "gguf_matrix::Shared must fit within 16 KiB");

// The outputs a thread folds of a fi: elements t and t + 256 of its 16 x 32.
constant constexpr uint kOutputs = kMatrixFragmentRows * GGUF_COLUMN_COLUMNS / GGUF_COLUMN_THREADS;

template <GgufEpilogue Ep, ushort Fragments, class Out>
inline void project(device const bfloat *input, Planes planes, device const bfloat *aux, device Out *output,
                    device coherent(device) float *partials, device atomic_uint *counters, const GgufColumnParams p,
                    uint tile, uint split, uint rows_group, uint sg, uint lane, threadgroup Shared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  // The row group's rows: [row0, row0 + live) of the plan's, Fragments fragments' worth each.
  constexpr uint kGroupRows = Fragments * kMatrixFragmentRows;
  const uint row0 = rows_group * kGroupRows, live = min(p.rows - row0, kGroupRows);
  // The partition's groups, simdgroup s taking every GGUF_COLUMN_SPLITS-th from its s-th: the threadgroup's
  // simdgroups read adjacent groups at once, one stream of the planes a threadgroup rather than one a simdgroup.
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const auto at = [&](uint row, uint column) { return ulong(row) * p.out_stride + destination0 + column; };
  const auto partial = [&](uint s, uint row, uint column) {
    return (ulong(s) * p.rows + row) * p.out_stride + destination0 + column;
  };
  float own[Fragments][kOutputs];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    matrix_sums<F, Fragments>(
        input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta, column0, begin + sg, end, GGUF_COLUMN_SPLITS,
        shared.table, ushort(lane), [&](ushort fi, auto elements) __attribute__((always_inline)) {
          // The fragment's live rows, which alone meet: a plan's rows past them are padding.
          const uint first = uint(fi) * kMatrixFragmentRows,
                     rows = live > first ? min(live - first, uint(kMatrixFragmentRows)) : 0;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
            if (row < rows) shared.parts[sg][row][column] = v;
          });
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (uint o = 0; o < kOutputs; ++o) {
            const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                       column = index % GGUF_COLUMN_COLUMNS, r = row0 + first + row;
            if (row >= rows) continue;
            float total = 0.0f;
            for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][column];
            own[fi][o] = total;
            if (p.splits > 1) partials[partial(split, r, column)] = total;
            else output[at(r, column)] = gguf_epilogue<Ep, Out>(total, aux, at(r, column));
          }
        });
  });
  if (p.splits == 1) return;
  // Ensure all threads have finished reading `shared.parts` before thread 0 writes `shared.arrival`.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // One counter per 32 destination columns of each row group.
  device atomic_uint *counter =
      counters + rows_group * (p.out_stride / GGUF_COLUMN_COLUMNS) + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                 column = index % GGUF_COLUMN_COLUMNS, r = row0 + fi * kMatrixFragmentRows + row;
      if (r >= row0 + live) continue;
      const float total =
          split_sum(own[fi][o], split, p.splits, [&](uint s) { return partials[partial(s, r, column)]; });
      output[at(r, column)] = gguf_epilogue<Ep, Out>(total, aux, at(r, column));
    }
  split_release(counter, tid);
}

// One-pass gate/up (LinearConfig::oneGateUpPass, up to kMaximumMatrixPairRows = 16
// rows): both tensors share the input rows loaded into L1 per 32-input group
// and reduce in exact gguf_matrix_a / gguf_matrix_g order, writing
// bf16(up) * silu(bf16(gate)) directly to output with zero gate scratch traffic.
inline void project_gate_up(device const bfloat *input, Planes gate_planes, Planes up_planes, device bfloat *output,
                            device coherent(device) float *partials, device atomic_uint *counters,
                            const GgufColumnParams p, uint tile, uint split, uint sg, uint lane,
                            threadgroup Shared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint live = min(p.rows, uint(kMatrixFragmentRows));
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const uint partial_width = 2 * p.out_stride;
  const auto at = [&](uint row, uint column) { return ulong(row) * p.out_stride + destination0 + column; };
  const auto partial = [&](uint s, ushort t, uint row, uint column) {
    return (ulong(s) * p.rows + row) * partial_width + ulong(t) * p.out_stride + destination0 + column;
  };
  float own[2][kOutputs];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    matrix_sums_gate_up<F>(
        input, K, gate_planes.w0, gate_planes.w1, gate_planes.meta, up_planes.w0, up_planes.w1,
        up_planes.meta, column0, begin + sg, end, GGUF_COLUMN_SPLITS, shared.table, ushort(lane),
        [&](ushort t, auto elements) __attribute__((always_inline)) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
            if (row < live) shared.parts[sg][row][column] = v;
          });
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (uint o = 0; o < kOutputs; ++o) {
            const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                       column = index % GGUF_COLUMN_COLUMNS;
            if (row >= live) continue;
            float total = 0.0f;
            for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][column];
            own[t][o] = total;
            if (p.splits > 1) {
              partials[partial(split, t, row, column)] = total;
            } else if (t == 1) {
              output[at(row, column)] = bfloat(float(bfloat(total)) * splash_silu(float(bfloat(own[0][o]))));
            }
          }
        });
  });
  if (p.splits == 1) return;
  // Ensure all threads have finished reading `shared.parts` before thread 0 writes `shared.arrival`.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint *counter = counters + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
#pragma unroll
  for (uint o = 0; o < kOutputs; ++o) {
    const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
               column = index % GGUF_COLUMN_COLUMNS;
    if (row >= live) continue;
    const float g_total =
        split_sum(own[0][o], split, p.splits, [&](uint s) { return partials[partial(s, 0, row, column)]; });
    const float u_total =
        split_sum(own[1][o], split, p.splits, [&](uint s) { return partials[partial(s, 1, row, column)]; });
    output[at(row, column)] = bfloat(float(bfloat(u_total)) * splash_silu(float(bfloat(g_total))));
  }
  split_release(counter, tid);
}

// The same row fragments as project(), over eight hidden columns of each of four streams.
template <ushort Fragments>
inline void hyper_mix(device const bfloat *input, Planes planes, device const bfloat *normalized,
                      device bfloat *mixed, const GgufMatrixMixParams p, uint tile, uint sg, uint lane,
                      threadgroup Shared &shared) {
  constexpr uint streams = HYPER_CONNECTION_MAXIMUM_STREAMS, width = GGUF_COLUMN_COLUMNS / streams;
  static_assert(streams == 4 && width == 8);
  const uint tid = sg * 32 + lane, hidden = p.hidden, h0 = tile * width;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    matrix_sums<F, Fragments, true>(
        input, p.input_size, planes.w0, planes.w1, planes.meta, h0, sg, p.input_size / 32, GGUF_COLUMN_SPLITS,
        shared.table, ushort(lane), [&](ushort fi, auto elements) __attribute__((always_inline)) {
          const uint row0 = uint(fi) * kMatrixFragmentRows,
                     live = p.rows > row0 ? min(p.rows - row0, uint(kMatrixFragmentRows)) : 0;
          // All readers of the table or the previous fragment finish before the next reuses it.
          threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint col, float v) { if (row < live) shared.parts[sg][row][col] = v; });
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint i = tid; i < live * GGUF_COLUMN_COLUMNS; i += GGUF_COLUMN_THREADS) {
            const uint r = i / GGUF_COLUMN_COLUMNS, c = i % GGUF_COLUMN_COLUMNS;
            float gate = 0.0f;
            for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) gate += shared.parts[s][r][c];
            // This thread alone reads and replaces this column's first partial.
            shared.parts[0][r][c] = float(bfloat(gate));
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid < live * width) {
            const uint r = tid / width, h = tid % width;
            const ulong base = ulong(row0 + r) * p.streams * hidden + h0 + h;
            float sum = 0.0f;
            for (uint s = 0; s < p.streams; ++s)
              sum = hyper_mix_accum(sum, float(normalized[base + s * hidden]), shared.parts[0][r][s * width + h]);
            mixed[ulong(row0 + r) * hidden + h0 + h] = hyper_mix_finish(sum);
          }
        }, hidden);
  });
}

// Fused hyper-connection up projection + stream average (LinearEpilogue::HyperMix):
// all GGUF_COLUMN_SPLITS simdgroups (256 threads) run one 16-row fragment per
// threadgroup (grid.z = ceil(rows / 16)) over the 32 output columns of `mixed`,
// walking K in exact gguf_matrix_a order for each stream s = 0..3 and folding
// normalized * sigmoid(bf16(gate)) directly into registers with zero gate DRAM
// traffic. Reuses the 16 KiB union `Shared` by refilling codebook tables per stream.
inline void project_hyper_mix(device const bfloat *input, Planes planes, device const bfloat *normalized,
                              device bfloat *output, const GgufColumnParams p, uint tile, uint rows_group, uint sg,
                              uint lane, threadgroup Shared &shared) {
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint hidden = p.out_stride / HYPER_CONNECTION_MAXIMUM_STREAMS;
  const uint row0 = rows_group * kMatrixFragmentRows, live = min(p.rows - row0, uint(kMatrixFragmentRows));
  const uint out_col0 = tile * GGUF_COLUMN_COLUMNS;
  float mix_sum[kOutputs];
#pragma unroll
  for (uint o = 0; o < kOutputs; ++o) mix_sum[o] = 0.0f;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    for (uint stream = 0; stream < HYPER_CONNECTION_MAXIMUM_STREAMS; ++stream) {
      if constexpr (F::Kind == QuantCodebook) {
        if (stream > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
      const uint stream_col0 = stream * hidden + out_col0;
      matrix_sums<F, 1>(
          input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta, stream_col0, sg, groups, GGUF_COLUMN_SPLITS,
          shared.table, ushort(lane), [&](ushort, auto elements) __attribute__((always_inline)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            elements([&](uint row, uint col, float v) __attribute__((always_inline)) {
              if (row < live) shared.parts[sg][row][col] = v;
            });
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (uint o = 0; o < kOutputs; ++o) {
              const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                         col = index % GGUF_COLUMN_COLUMNS;
              if (row >= live) continue;
              float total = 0.0f;
              for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][col];
              const ulong norm_at = ulong(row0 + row) * p.out_stride + stream_col0 + col;
              mix_sum[o] = hyper_mix_accum(mix_sum[o], float(normalized[norm_at]), float(bfloat(total)));
            }
          });
    }
  });
#pragma unroll
  for (uint o = 0; o < kOutputs; ++o) {
    const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
               col = index % GGUF_COLUMN_COLUMNS;
    if (row >= live) continue;
    output[ulong(row0 + row) * hidden + out_col0 + col] = hyper_mix_finish(mix_sum[o]);
  }
}

// Threadgroup memory for weight-stationary multi-group decode matrix tiles
// (65..256 rows): unions the 9 KiB cooperative operand stage + codebook table
// with the 4-byte split arrival word, remaining well within 16 KiB SRAM.
struct SharedWide {
  union {
    MatrixWideStage stage;
    uint arrival;
  };
};
static_assert(sizeof(SharedWide) <= 16384, "gguf_matrix::SharedWide must fit within 16 KiB");

// Exact LogitFinish + argmax_shard ordering helpers matching sampling.metal and
// logit_finish.metal bit for bit. Empty sentinel is 0ul (every selectable float's
// ordered key is >= 0x00800000u).
inline bool argmax_unselectable(float value) {
  const uint bits = as_type<uint>(value);
  return (bits & 0x7fffffffu) > 0x7f800000u || bits == 0xff800000u;
}
inline uint argmax_logit_key(float value) {
  uint bits = as_type<uint>(value);
  bits = (bits << 1) ? bits : 0u;
  return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
}
inline float argmax_key_logit(uint key) {
  return as_type<float>((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
}
inline ulong argmax_pack(float value, uint token) {
  return (ulong(argmax_logit_key(value)) << 32) | ulong(~token);
}
inline uint greedy_subshard(uint destination0) {
  // Aligns shard assignment (destination0 >> 8) & 15 with decode_sample_argmax_sharded
  // while spreading 4096-token blocks across 16 sub-shards per shard (256 slots/row).
  return (((destination0 >> 8) & (SPLASH_TARGET_SAMPLING_SHARDS - 1u)) << 4) |
         ((destination0 >> 12) & 15u);
}

// Reduces one simdgroup's 32 columns of one live row across lanes 0..31 and
// folds the winner into shard_pairs[row][subshard] via lock-free 64-bit atomic max.
inline void argmax_reduce_store_simd(float val, uint token, uint row, uint lane, uint valid_tokens,
                                     float softcap, uint subshard, device atomic_ulong *shard_pairs) {
  float v = -INFINITY;
  uint idx = 0xffffffffu;
  if (token < valid_tokens) {
    if (softcap != 0.0f) val = softcap * precise::tanh(val / softcap);
    if (!argmax_unselectable(val)) {
      v = val;
      idx = token;
    }
  }
  const float best = simd_max(v);
  const uint best_idx = simd_min(v == best ? idx : 0xffffffffu);
  if (lane == 0u && best_idx != 0xffffffffu) {
    atomic_max_explicit(&shard_pairs[ulong(row) * SPLASH_TARGET_VOCABULARY_RANGES + subshard],
                        argmax_pack(best, best_idx), memory_order_relaxed);
  }
}

// Reduces each of the 16 rows in one cooperative fragment across the 4 lanes per
// row (`lane ^ 1`, `lane ^ 8`) purely in registers and commits 1 atomic max per live row.
inline void argmax_reduce_fragment_store(thread const float (&vals)[16], uint frag_row0, ushort2 coord,
                                         uint total_rows, uint destination0, uint valid_tokens, float softcap,
                                         uint subshard, uint lane, device atomic_ulong *shard_pairs) {
#pragma unroll
  for (ushort r8 = 0; r8 < 2; ++r8) {
    const uint r = frag_row0 + uint(coord.y) + 8u * uint(r8);
    const bool valid_row = r < total_rows;
    float bval = -INFINITY;
    uint btok = 0xffffffffu;
    if (valid_row) {
#pragma unroll
      for (ushort hi = 0; hi < 2; ++hi) {
#pragma unroll
        for (ushort lo = 0; lo < 4; ++lo) {
          const ushort e = ushort(r8 * 4u + hi * 8u + lo);
          const uint token = destination0 + uint(coord.x) + 16u * hi + lo;
          if (token >= valid_tokens) continue;
          float v = vals[e];
          if (softcap != 0.0f) v = softcap * precise::tanh(v / softcap);
          if (argmax_unselectable(v)) continue;
          if (v > bval || (v == bval && token < btok)) {
            bval = v;
            btok = token;
          }
        }
      }
    }
    const auto merge_xor = [&](ushort mask) __attribute__((always_inline)) {
      const float oval = simd_shuffle_xor(bval, mask);
      const uint otok = simd_shuffle_xor(btok, mask);
      if (oval > bval || (oval == bval && otok < btok)) {
        bval = oval;
        btok = otok;
      }
    };
    merge_xor(ushort(1u));
    merge_xor(ushort(8u));
    if (valid_row && (lane & 9u) == 0u && btok != 0xffffffffu) {
      atomic_max_explicit(&shard_pairs[ulong(r) * SPLASH_TARGET_VOCABULARY_RANGES + subshard],
                          argmax_pack(bval, btok), memory_order_relaxed);
    }
  }
}

// Weight-stationary single-pass multi-group projection for 65..256 rows (`grid.z == 1`):
// streams each 32-column weight tile from DRAM once across all 8 simdgroups' row fragments.
template <GgufEpilogue Ep, ushort FragmentsPerSg, class Out>
inline void project_wide(device const bfloat *input, Planes planes, device const bfloat *aux, device Out *output,
                         device coherent(device) float *partials, device atomic_uint *counters,
                         const GgufColumnParams p, uint tile, uint split, uint sg, uint lane,
                         threadgroup SharedWide &shared) {
  const uint tid = sg * 32u + lane, K = p.input_size, groups = K / 32u;
  const uint begin = split * groups / p.splits, end = (split + 1u) * groups / p.splits;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const auto at = [&](uint row, uint column) { return ulong(row) * p.out_stride + destination0 + column; };
  const auto partial = [&](uint s, uint row, uint column) {
    return (ulong(s) * p.rows + row) * p.out_stride + destination0 + column;
  };
  float own[FragmentsPerSg][16];
  ushort2 saved_coord{0, 0};
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.stage.table, tid, GGUF_COLUMN_THREADS);
    matrix_sums_wide<F, FragmentsPerSg>(
        input, K, p.rows, planes.w0, planes.w1, planes.meta, column0, begin, end, shared.stage, sg, ushort(lane),
        [&](ushort fi, uint frag_row0, ushort2 coord, thread float (&vals)[16]) __attribute__((always_inline)) {
          saved_coord = coord;
          if (frag_row0 >= p.rows) return;
#pragma unroll
          for (ushort e = 0; e < 16; ++e) {
            const uint r = frag_row0 + uint(coord.y + 8u * ((e >> 2) & 1u));
            if (r >= p.rows) continue;
            const uint col = uint(coord.x + 16u * (e >> 3) + (e & 3u));
            const float total = vals[e];
            own[fi][e] = total;
            if (p.splits > 1u) partials[partial(split, r, col)] = total;
            else output[at(r, col)] = gguf_epilogue<Ep, Out>(total, aux, at(r, col));
          }
        });
  });
  if (p.splits == 1u) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint *counter = counters + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
#pragma unroll
  for (ushort fi = 0; fi < FragmentsPerSg; ++fi) {
    const uint frag_row0 = (uint(fi) * GGUF_COLUMN_SPLITS + sg) * kMatrixFragmentRows;
    if (frag_row0 >= p.rows) continue;
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
      const uint r = frag_row0 + uint(saved_coord.y + 8u * ((e >> 2) & 1u));
      if (r >= p.rows) continue;
      const uint col = uint(saved_coord.x + 16u * (e >> 3) + (e & 3u));
      const float total =
          split_sum(own[fi][e], split, p.splits, [&](uint s) { return partials[partial(s, r, col)]; });
      output[at(r, col)] = gguf_epilogue<Ep, Out>(total, aux, at(r, col));
    }
  }
  split_release(counter, tid);
}

// Fused greedy vocabulary head for 1..64 rows: computes exact matrix sums into
// shard_pairs without writing the large fp32 logits buffer.
template <ushort Fragments>
inline void project_greedy(device const bfloat *input, Planes planes, device atomic_ulong *shard_pairs,
                           device coherent(device) float *partials, device atomic_uint *counters,
                           const GgufGreedyArgmaxParams p, uint tile, uint split, uint rows_group, uint sg, uint lane,
                           threadgroup Shared &shared) {
  const uint tid = sg * 32u + lane, K = p.input_size, groups = K / 32u;
  constexpr uint kGroupRows = Fragments * kMatrixFragmentRows;
  const uint row0 = rows_group * kGroupRows, live = min(p.rows - row0, kGroupRows);
  const uint begin = split * groups / p.splits, end = (split + 1u) * groups / p.splits;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const uint valid_tokens = p.tokens ? min(p.tokens, p.out_stride) : p.out_stride;
  const uint subshard = greedy_subshard(destination0);
  const auto partial = [&](uint s, uint row, uint column) {
    return (ulong(s) * p.rows + row) * p.out_stride + destination0 + column;
  };
  float own[Fragments][kOutputs];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    matrix_sums<F, Fragments>(
        input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta, column0, begin + sg, end, GGUF_COLUMN_SPLITS,
        shared.table, ushort(lane), [&](ushort fi, auto elements) __attribute__((always_inline)) {
          const uint first = uint(fi) * kMatrixFragmentRows,
                     rows = live > first ? min(live - first, uint(kMatrixFragmentRows)) : 0u;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
            if (row < rows) shared.parts[sg][row][column] = v;
          });
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (uint o = 0; o < kOutputs; ++o) {
            const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                       column = index % GGUF_COLUMN_COLUMNS, r = row0 + first + row;
            if (row >= rows) continue;
            float total = 0.0f;
            for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][column];
            own[fi][o] = total;
            if (p.splits > 1u) partials[partial(split, r, column)] = total;
            else argmax_reduce_store_simd(total, destination0 + column, r, lane, valid_tokens, p.softcap,
                                          subshard, shard_pairs);
          }
        });
  });
  if (p.splits == 1u) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint *counter =
      counters + rows_group * (p.out_stride / GGUF_COLUMN_COLUMNS) + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                 column = index % GGUF_COLUMN_COLUMNS, r = row0 + fi * kMatrixFragmentRows + row;
      if (r >= row0 + live) continue;
      const float total =
          split_sum(own[fi][o], split, p.splits, [&](uint s) { return partials[partial(s, r, column)]; });
      argmax_reduce_store_simd(total, destination0 + column, r, lane, valid_tokens, p.softcap, subshard, shard_pairs);
    }
  split_release(counter, tid);
}

// Weight-stationary fused greedy vocabulary head for 65..256 rows (`grid.z == 1`).
template <ushort FragmentsPerSg>
inline void project_wide_greedy(device const bfloat *input, Planes planes, device atomic_ulong *shard_pairs,
                                device coherent(device) float *partials, device atomic_uint *counters,
                                const GgufGreedyArgmaxParams p, uint tile, uint split, uint sg, uint lane,
                                threadgroup SharedWide &shared) {
  const uint tid = sg * 32u + lane, K = p.input_size, groups = K / 32u;
  const uint begin = split * groups / p.splits, end = (split + 1u) * groups / p.splits;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const uint valid_tokens = p.tokens ? min(p.tokens, p.out_stride) : p.out_stride;
  const uint subshard = greedy_subshard(destination0);
  const auto partial = [&](uint s, uint row, uint column) {
    return (ulong(s) * p.rows + row) * p.out_stride + destination0 + column;
  };
  float own[FragmentsPerSg][16];
  ushort2 saved_coord{0, 0};
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.stage.table, tid, GGUF_COLUMN_THREADS);
    matrix_sums_wide<F, FragmentsPerSg>(
        input, K, p.rows, planes.w0, planes.w1, planes.meta, column0, begin, end, shared.stage, sg, ushort(lane),
        [&](ushort fi, uint frag_row0, ushort2 coord, thread float (&vals)[16]) __attribute__((always_inline)) {
          saved_coord = coord;
          if (frag_row0 >= p.rows) return;
          if (p.splits > 1u) {
#pragma unroll
            for (ushort e = 0; e < 16; ++e) {
              own[fi][e] = vals[e];
              const uint r = frag_row0 + uint(coord.y + 8u * ((e >> 2) & 1u));
              if (r < p.rows) {
                const uint col = uint(coord.x + 16u * (e >> 3) + (e & 3u));
                partials[partial(split, r, col)] = vals[e];
              }
            }
          } else {
            argmax_reduce_fragment_store(vals, frag_row0, coord, p.rows, destination0, valid_tokens, p.softcap,
                                         subshard, lane, shard_pairs);
          }
        });
  });
  if (p.splits == 1u) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint *counter = counters + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
#pragma unroll
  for (ushort fi = 0; fi < FragmentsPerSg; ++fi) {
    const uint frag_row0 = (uint(fi) * GGUF_COLUMN_SPLITS + sg) * kMatrixFragmentRows;
    if (frag_row0 >= p.rows) continue;
    float reduced[16];
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
      const uint r = frag_row0 + uint(saved_coord.y + 8u * ((e >> 2) & 1u));
      if (r >= p.rows) {
        reduced[e] = 0.0f;
        continue;
      }
      const uint col = uint(saved_coord.x + 16u * (e >> 3) + (e & 3u));
      reduced[e] = split_sum(own[fi][e], split, p.splits, [&](uint s) { return partials[partial(s, r, col)]; });
    }
    argmax_reduce_fragment_store(reduced, frag_row0, saved_coord, p.rows, destination0, valid_tokens, p.softcap,
                                 subshard, lane, shard_pairs);
  }
  split_release(counter, tid);
}

} // namespace gguf_matrix

// Grid (the tensor's columns / GGUF_COLUMN_COLUMNS, K partitions, row groups), GGUF_COLUMN_THREADS threads; a row
// group holds up to 16 F rows (F fragments: _m16, _m32, _m48, _m64), and the input buffer holds as many a row group
// (ops::matrixRowGroups: a decode step of 65 to 128 rows runs two). Bindings: input, the
// tensor's planes (w0, w1, meta), output; then the residual (_r) or the gate scratch (_g), none for _a and _l; then the
// split partials and counters (any buffer when unsplit) and GgufColumnParams.
#define GGUF_MATRIX_ARGS                                                                                       \
  device const bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],   \
      device uchar *meta [[buffer(3)]]
#define GGUF_MATRIX_SPLIT_ARGS(i)                                                                              \
  device coherent(device) float *partials [[buffer(i)]], device atomic_uint *counters [[buffer(i + 1)]]
#define GGUF_MATRIX_THREAD_ARGS                                                                                \
  uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                    \
      uint lane [[thread_index_in_simdgroup]]
#define GGUF_MATRIX_PLAIN(Name, Ep, Out, F)                                                                    \
  kernel void Name(GGUF_MATRIX_ARGS, device Out *output [[buffer(4)]], GGUF_MATRIX_SPLIT_ARGS(5),              \
                   constant GgufColumnParams &p [[buffer(7)]], GGUF_MATRIX_THREAD_ARGS) {                      \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    gguf_matrix::project<Ep, F, Out>(input, {w0, w1, meta}, input, output, partials, counters, p, group.x,     \
                                     group.y, group.z, sg, lane, shared);                                      \
  }
#define GGUF_MATRIX_AUX(Name, Ep, F)                                                                           \
  kernel void Name(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]], device const bfloat *aux [[buffer(5)]], \
                   GGUF_MATRIX_SPLIT_ARGS(6), constant GgufColumnParams &p [[buffer(8)]], GGUF_MATRIX_THREAD_ARGS) { \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    gguf_matrix::project<Ep, F, bfloat>(input, {w0, w1, meta}, aux, output, partials, counters, p, group.x,    \
                                        group.y, group.z, sg, lane, shared);                                   \
  }
// A fused projection's segments in one dispatch (kernels/common/gguf_segments.h), as gguf_column_fused runs them:
// the threadgroup's columns pick their segment, whose planes and format they decode as the segment's own dispatch
// does. Grid (the segments' columns / GGUF_COLUMN_COLUMNS, K partitions). Bindings: input, the segments' planes,
// output, the split partials and counters; then GgufColumnFusedParams.
#define GGUF_MATRIX_FUSED(Name, F)                                                                             \
  kernel void Name(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]], \
                   GGUF_MATRIX_SPLIT_ARGS(11), constant GgufColumnFusedParams &p [[buffer(13)]],               \
                   GGUF_MATRIX_THREAD_ARGS) {                                                                  \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    GGUF_SEGMENT_OF(group.x, p.cols, GGUF_COLUMN_COLUMNS);                                                     \
    const GgufColumnParams segment{p.rows, p.input_size, p.out_stride, p.offset[s], p.fmt[s], p.splits};      \
    gguf_matrix::project<EpNone, F, bfloat>(input, {w0, w1, meta}, input, output, partials, counters, segment, \
                                            local, group.y, group.z, sg, lane, shared);                        \
  }
#define GGUF_MATRIX_MIX(Name, F)                                                                                        \
  kernel void Name(GGUF_MATRIX_ARGS, device const bfloat *normalized [[buffer(4)]], device bfloat *mixed [[buffer(5)]], \
                   constant GgufMatrixMixParams &p [[buffer(6)]], GGUF_MATRIX_THREAD_ARGS) {                            \
    threadgroup gguf_matrix::Shared shared;                                                                             \
    gguf_matrix::hyper_mix<F>(input, {w0, w1, meta}, normalized, mixed, p, group.x, sg, lane, shared);                  \
  }
kernel void gguf_matrix_u_m16(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]],
                              device const bfloat *normalized [[buffer(5)]], GGUF_MATRIX_SPLIT_ARGS(6),
                              constant GgufColumnParams &p [[buffer(8)]], GGUF_MATRIX_THREAD_ARGS) {
  (void)partials;
  (void)counters;
  threadgroup gguf_matrix::Shared shared;
  gguf_matrix::project_hyper_mix(input, {w0, w1, meta}, normalized, output, p, group.x, group.z, sg, lane, shared);
}
kernel void gguf_matrix_gate_up_m16(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]],
                                    device uchar *uw0 [[buffer(5)]], device uchar *uw1 [[buffer(6)]],
                                    device uchar *umeta [[buffer(7)]], GGUF_MATRIX_SPLIT_ARGS(8),
                                    constant GgufColumnParams &p [[buffer(10)]], GGUF_MATRIX_THREAD_ARGS) {
  threadgroup gguf_matrix::Shared shared;
  gguf_matrix::project_gate_up(input, {w0, w1, meta}, {uw0, uw1, umeta}, output, partials, counters, p, group.x,
                               group.y, sg, lane, shared);
}
#define GGUF_MATRIX_ROWS(F, R)                                                                                 \
  GGUF_MATRIX_MIX(gguf_matrix_hyper_mix_m##R, F)                                                               \
  GGUF_MATRIX_PLAIN(gguf_matrix_a_m##R, EpNone, bfloat, F)                                                     \
  GGUF_MATRIX_PLAIN(gguf_matrix_a_f32_m##R, EpNone, float, F)                                                  \
  GGUF_MATRIX_PLAIN(gguf_matrix_l_m##R, EpHyperLow, bfloat, F)                                                 \
  GGUF_MATRIX_AUX(gguf_matrix_r_m##R, EpResidual, F)                                                           \
  GGUF_MATRIX_AUX(gguf_matrix_g_m##R, EpUpWithGate, F)                                                         \
  GGUF_MATRIX_FUSED(gguf_matrix_fused_m##R, F)
GGUF_MATRIX_ROWS(1, 16)
GGUF_MATRIX_ROWS(2, 32)
GGUF_MATRIX_ROWS(3, 48)
GGUF_MATRIX_ROWS(4, 64)
#undef GGUF_MATRIX_ROWS

// Weight-stationary multi-group decode matrix kernels for 65..256 rows (grid.z == 1).
#define GGUF_MATRIX_WIDE(Name, Ep, Out, FPerSg)                                                                \
  kernel void Name(GGUF_MATRIX_ARGS, device Out *output [[buffer(4)]], GGUF_MATRIX_SPLIT_ARGS(5),              \
                   constant GgufColumnParams &p [[buffer(7)]], GGUF_MATRIX_THREAD_ARGS) {                      \
    threadgroup gguf_matrix::SharedWide shared;                                                                \
    gguf_matrix::project_wide<Ep, FPerSg, Out>(input, {w0, w1, meta}, input, output, partials, counters, p,    \
                                               group.x, group.y, sg, lane, shared);                            \
  }
GGUF_MATRIX_WIDE(gguf_matrix_a_m128, EpNone, bfloat, 1)
GGUF_MATRIX_WIDE(gguf_matrix_a_m256, EpNone, bfloat, 2)
GGUF_MATRIX_WIDE(gguf_matrix_a_f32_m128, EpNone, float, 1)
GGUF_MATRIX_WIDE(gguf_matrix_a_f32_m256, EpNone, float, 2)
#undef GGUF_MATRIX_WIDE

// Fused greedy argmax vocabulary head kernels (1..64 and weight-stationary 65..256).
#define GGUF_MATRIX_GREEDY(Name, F)                                                                            \
  kernel void Name(GGUF_MATRIX_ARGS, device atomic_ulong *shard_pairs [[buffer(4)]],                           \
                   GGUF_MATRIX_SPLIT_ARGS(5), constant GgufGreedyArgmaxParams &p [[buffer(7)]],                \
                   GGUF_MATRIX_THREAD_ARGS) {                                                                  \
    threadgroup gguf_matrix::Shared shared;                                                                    \
    gguf_matrix::project_greedy<F>(input, {w0, w1, meta}, shard_pairs, partials, counters, p, group.x,         \
                                   group.y, group.z, sg, lane, shared);                                        \
  }
GGUF_MATRIX_GREEDY(gguf_matrix_greedy_m16, 1)
GGUF_MATRIX_GREEDY(gguf_matrix_greedy_m32, 2)
GGUF_MATRIX_GREEDY(gguf_matrix_greedy_m48, 3)
GGUF_MATRIX_GREEDY(gguf_matrix_greedy_m64, 4)
#undef GGUF_MATRIX_GREEDY

#define GGUF_MATRIX_WIDE_GREEDY(Name, FPerSg)                                                                  \
  kernel void Name(GGUF_MATRIX_ARGS, device atomic_ulong *shard_pairs [[buffer(4)]],                           \
                   GGUF_MATRIX_SPLIT_ARGS(5), constant GgufGreedyArgmaxParams &p [[buffer(7)]],                \
                   GGUF_MATRIX_THREAD_ARGS) {                                                                  \
    threadgroup gguf_matrix::SharedWide shared;                                                                \
    gguf_matrix::project_wide_greedy<FPerSg>(input, {w0, w1, meta}, shard_pairs, partials, counters, p,        \
                                             group.x, group.y, sg, lane, shared);                              \
  }
GGUF_MATRIX_WIDE_GREEDY(gguf_matrix_greedy_m128, 1)
GGUF_MATRIX_WIDE_GREEDY(gguf_matrix_greedy_m256, 2)
#undef GGUF_MATRIX_WIDE_GREEDY

kernel void gguf_greedy_argmax_clear(device ulong *shard_pairs [[buffer(0)]], constant uint &count [[buffer(1)]],
                                     uint tid [[thread_position_in_grid]]) {
  if (tid < count) shard_pairs[tid] = 0ul;
}

kernel void gguf_greedy_argmax_finalize(device const ulong *shard_pairs [[buffer(0)]],
                                        device float *partial_values [[buffer(1)]],
                                        device uint *partial_indices [[buffer(2)]],
                                        device uint *output_tokens [[buffer(3)]],
                                        constant GgufGreedyFinalizeParams &p [[buffer(4)]],
                                        uint group_id [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group_id;
  if (row >= p.rows) return;
  threadgroup ulong shard_best[SPLASH_TARGET_SAMPLING_SHARDS];
  const auto simd_max_packed = [](ulong v, ushort mask) __attribute__((always_inline)) {
    const uint o_hi = simd_shuffle_xor(uint(v >> 32), mask);
    const uint o_lo = simd_shuffle_xor(uint(v), mask);
    const ulong other = (ulong(o_hi) << 32) | ulong(o_lo);
    return v >= other ? v : other;
  };
  ulong best = shard_pairs[ulong(row) * SPLASH_TARGET_VOCABULARY_RANGES + tid];
  best = simd_max_packed(best, ushort(8u));
  best = simd_max_packed(best, ushort(4u));
  best = simd_max_packed(best, ushort(2u));
  best = simd_max_packed(best, ushort(1u));
  if ((tid & 15u) == 0u) {
    const uint shard = tid >> 4;
    shard_best[shard] = best;
    const ulong out = ulong(row) * p.shards + shard;
    partial_values[out] = best ? gguf_matrix::argmax_key_logit(uint(best >> 32)) : -INFINITY;
    partial_indices[out] = best ? ~uint(best) : 0xffffffffu;
  }
  if (p.write_tokens != 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
      ulong overall = tid < SPLASH_TARGET_SAMPLING_SHARDS ? shard_best[tid] : 0ul;
      overall = simd_max_packed(overall, ushort(8u));
      overall = simd_max_packed(overall, ushort(4u));
      overall = simd_max_packed(overall, ushort(2u));
      overall = simd_max_packed(overall, ushort(1u));
      if (tid == 0u) output_tokens[row] = overall ? ~uint(overall) : 0xffffffffu;
    }
  }
}
#undef GGUF_MATRIX_MIX
#undef GGUF_MATRIX_FUSED
#undef GGUF_MATRIX_AUX
#undef GGUF_MATRIX_PLAIN
#undef GGUF_MATRIX_THREAD_ARGS
#undef GGUF_MATRIX_SPLIT_ARGS
#undef GGUF_MATRIX_ARGS
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
