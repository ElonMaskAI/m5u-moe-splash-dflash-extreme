#pragma once
#include "metal/abi/HyperConnection.h"
#include "metal/kernels/common/activation.h"

// What both GGUF GEMM families (kernels/shared/gguf_linear.metal and
// kernels/decode/linear_gguf_sgmatrix.metal) do to a finished fp32 sum.
enum GgufEpilogue : ushort { EpNone, EpResidual, EpUpWithGate, EpHyperLow };

// The output of sum v at element `at`: v, v plus the residual aux[at], the bf16-rounded up value v times silu of the
// gate aux[at], or silu of the bf16-rounded v over the streams, a hyper-connection mix's low step as
// hyper_connection_low computes it from the bf16 row, as the destination's type Out: bf16, or fp32 (the plain
// epilogue's logits).
template <GgufEpilogue Ep, class Out = bfloat> inline Out gguf_epilogue(float v, device const bfloat *aux, ulong at) {
  if constexpr (Ep == EpResidual) v += float(aux[at]);
  if constexpr (Ep == EpUpWithGate) v = float(bfloat(v)) * splash_silu(float(aux[at]));
  if constexpr (Ep == EpHyperLow) v = splash_silu(float(bfloat(v)) / float(HYPER_CONNECTION_MAXIMUM_STREAMS));
  return Out(v);
}

// A hyper-connection mix as an up projection's epilogue (ops::LinearEpilogue::HyperMix) or fused matrix mix:
// the strict left-associative running FMA sum over the streams of normalized * sigmoid(the bf16 gate), and its mean,
// matching hyper_connection_mix bit for bit under reassociate(off) without enabling fp reassociation.
inline float hyper_mix_accum(float sum, float normalized_value, float gate) {
  return fma(normalized_value, splash_sigmoid(gate), sum);
}
inline bfloat hyper_mix_finish(float sum) {
  return bfloat(sum / float(HYPER_CONNECTION_MAXIMUM_STREAMS));
}
