// SPLASH_MSL_4_1
#include "metal/abi/Mpp27Quant.h"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 410 && \
    defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__) && \
    defined(__HAVE_TENSOR_MULTIPLANE__)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

namespace {

using Mpp27BwScale =
    tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;

template <typename WeightFmt, typename OutType, int BM, int BN>
inline void mpp27_run_bw(device half *a,
                         device uchar *b,
                         device uchar *bs,
                         device OutType *c,
                         Mpp27MatmulParams p,
                         uint2 tg) {
  tensor<device half, dextents<int32_t, 2>, tensor_inline> A(
      a, dextents<int32_t, 2>(int(p.K), int(p.M)));
  tensor<device WeightFmt, dextents<int32_t, 2>, tensor_inline, Mpp27BwScale> B(
      b, dextents<int32_t, 2>(int(p.K), int(p.N)), Mpp27BwScale(bs));
  tensor<device OutType, dextents<int32_t, 2>, tensor_inline> C(
      c, dextents<int32_t, 2>(int(p.N), int(p.M)));
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, static_cast<int>(dynamic_extent),
      false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, int(tg.y) * BM);
  auto mB = B.slice(0, int(tg.x) * BN);
  auto mC = C.slice(int(tg.x) * BN, int(tg.y) * BM);
  op.run(mA, mB, mC);
}

}  // namespace

#define MPP27_DEF_KERNEL(NAME, FMT, OUT, BM, BN)                        \
  kernel void NAME(device half *a [[buffer(0)]],                        \
                   device uchar *b [[buffer(1)]],                       \
                   device uchar *bs [[buffer(2)]],                      \
                   device OUT *c [[buffer(3)]],                         \
                   constant Mpp27MatmulParams &p [[buffer(4)]],         \
                   uint2 tg [[threadgroup_position_in_grid]]) {         \
    mpp27_run_bw<FMT, OUT, BM, BN>(a, b, bs, c, p, tg);                 \
  }

MPP27_DEF_KERNEL(mpp27_matmul_half_int4_ue8m0, int4b_format, float, 64, 64)
MPP27_DEF_KERNEL(mpp27_matmul_half_int4_ue8m0_m16, int4b_format, float, 16, 32)
MPP27_DEF_KERNEL(mpp27_matmul_half_int4_ue8m0_f16, int4b_format, half, 64, 64)
MPP27_DEF_KERNEL(mpp27_matmul_half_fp4_ue8m0, metal_fp4_e2m1_format, float, 64, 64)
MPP27_DEF_KERNEL(mpp27_matmul_half_fp4_ue8m0_m16, metal_fp4_e2m1_format, float, 16, 32)
MPP27_DEF_KERNEL(mpp27_matmul_half_fp8_ue8m0, metal_fp8_e4m3_format, float, 64, 64)
MPP27_DEF_KERNEL(mpp27_matmul_half_fp8_ue8m0_m16, metal_fp8_e4m3_format, float, 16, 32)

#undef MPP27_DEF_KERNEL

#endif
