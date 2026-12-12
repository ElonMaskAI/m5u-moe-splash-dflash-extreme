#pragma once

// Parameter layout shared by host dispatch code and MSL 4.1 MPP 27.0
// blockwise quantized MatMul kernels (runtime/metal/kernels/shared/mpp27_quant.metal).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

enum Mpp27MatmulFlags : uint32_t {
  kMpp27FlagTileM16N32 = 1u << 0,
  kMpp27FlagOutputHalf = 1u << 1,
};

struct Mpp27MatmulParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t strideA;
  uint32_t strideB;
  uint32_t strideScaleB;
  uint32_t strideC;
  uint32_t flags;
};

static_assert(sizeof(Mpp27MatmulParams) == 32,
              "Mpp27MatmulParams must be 32 bytes on both sides");
