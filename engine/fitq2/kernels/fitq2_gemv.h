// SPDX-License-Identifier: Apache-2.0
// Crucible Rank-1 FITQ 2.0 Decode GEMV & RHT Kernels (M = 1..4) for AMD RDNA 3.5 (gfx1151, Wave32).
// Also compiles portably under NVIDIA CUDA (B200 sm_100) and pure host C++20 for bit-exact parity tests.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include "../fitq2_swar.h"

#include "fitq2_types.h"

namespace crucible::fitq2_kernels {

#if defined(__HIPCC__) || defined(__CUDACC__)
#define FITQ2_DEV __device__ __forceinline__
#else
#define FITQ2_DEV inline
#endif

static constexpr float kFitq2HadNorm128 = 0.08838834764831844655f;  // 1 / sqrt(128)
static constexpr int kFitq2BufferWord3 = 0x31004000;
static constexpr int kFitq2CacheMallKeep = 0;   // cachepolicy = 0: keep hot x_rot in 32 MiB MALL
static constexpr int kFitq2CacheStreamSlc = 4;  // cachepolicy = 4: SLC=1 streaming hint for .trellis weights

struct U32x2Pod {
  uint32_t x, y;
};
struct U32x4Pod {
  uint32_t x, y, z, w;
};

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
using AmgU32x4 = uint32_t __attribute__((ext_vector_type(4)));
using AmgU32x2 = uint32_t __attribute__((ext_vector_type(2)));
using AmgF16x2 = _Float16 __attribute__((ext_vector_type(2)));
using AmgF16x16 = _Float16 __attribute__((ext_vector_type(16)));
using AmgF32x8 = float __attribute__((ext_vector_type(8)));
using AmgI32x4 = int __attribute__((ext_vector_type(4)));
using AmgI32x8 = int __attribute__((ext_vector_type(8)));
#endif

// -----------------------------------------------------------------------------
// 1. 32 MiB MALL Cache-Preserving Raw Buffer Loads (SLC=1 for weights, 0 for x_rot)
// -----------------------------------------------------------------------------
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
FITQ2_DEV __amdgpu_buffer_rsrc_t MakeBufRsrc(const void* base, uint32_t nbytes) {
  return __builtin_amdgcn_make_buffer_rsrc(
      const_cast<void*>(base), static_cast<short>(0), static_cast<int>(nbytes), kFitq2BufferWord3);
}
FITQ2_DEV U32x4Pod LoadSlcB128(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0) {
  const AmgU32x4 v = (AmgU32x4)__builtin_amdgcn_raw_buffer_load_b128(
      r, static_cast<int>(voff), static_cast<int>(soff), kFitq2CacheStreamSlc);
  return {v.x, v.y, v.z, v.w};
}
FITQ2_DEV U32x2Pod LoadSlcB64(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0) {
  const AmgU32x2 v = (AmgU32x2)__builtin_amdgcn_raw_buffer_load_b64(
      r, static_cast<int>(voff), static_cast<int>(soff), kFitq2CacheStreamSlc);
  return {v.x, v.y};
}
FITQ2_DEV uint32_t LoadSlcB32(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0) {
  return static_cast<uint32_t>(__builtin_amdgcn_raw_buffer_load_b32(
      r, static_cast<int>(voff), static_cast<int>(soff), kFitq2CacheStreamSlc));
}
FITQ2_DEV U32x4Pod LoadMallB128(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0) {
  const AmgU32x4 v = (AmgU32x4)__builtin_amdgcn_raw_buffer_load_b128(
      r, static_cast<int>(voff), static_cast<int>(soff), kFitq2CacheMallKeep);
  return {v.x, v.y, v.z, v.w};
}
#endif

// Loads one 16x16 FITQ 2.0 tile (`words_u32` u32 words, always even: 4..64) into registers using
// SLC=1 non-temporal streaming buffer loads on gfx1151 so weights never evict x_rot from MALL.
FITQ2_HD void LoadTileWordsSlc(const uint32_t* tile_ptr, int words_u32, uint32_t (&dst)[64]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t rsrc =
      MakeBufRsrc(tile_ptr, static_cast<uint32_t>(words_u32) * sizeof(uint32_t));
  int i = 0;
  for (; i + 4 <= words_u32; i += 4) {
    const U32x4Pod q = LoadSlcB128(rsrc, static_cast<uint32_t>(i * 4), 0u);
    dst[i + 0] = q.x;
    dst[i + 1] = q.y;
    dst[i + 2] = q.z;
    dst[i + 3] = q.w;
  }
  if (i + 2 <= words_u32) {
    const U32x2Pod p = LoadSlcB64(rsrc, static_cast<uint32_t>(i * 4), 0u);
    dst[i + 0] = p.x;
    dst[i + 1] = p.y;
  }
#elif defined(__CUDA_ARCH__)
  // Odd tiles at fractional rates can start eight bytes into a vector.
  int i = 0;
  if (reinterpret_cast<uintptr_t>(tile_ptr) & 15u) {
    for (; i < words_u32; ++i) dst[i] = __ldcs(tile_ptr + i);
    return;
  }
  for (; i + 4 <= words_u32; i += 4) {
    const uint4 q = __ldcs(reinterpret_cast<const uint4*>(tile_ptr + i));
    dst[i + 0] = q.x;
    dst[i + 1] = q.y;
    dst[i + 2] = q.z;
    dst[i + 3] = q.w;
  }
  for (; i < words_u32; ++i) dst[i] = __ldcs(tile_ptr + i);
#else
  std::memcpy(dst, tile_ptr, static_cast<size_t>(words_u32) * sizeof(uint32_t));
#endif
}

FITQ2_HD void LoadPlain8Row16Slc(const uint8_t* row_ptr_16b, uint32_t (&a)[4]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t rsrc = MakeBufRsrc(row_ptr_16b, 16u);
  const U32x4Pod q = LoadSlcB128(rsrc, 0u, 0u);
  a[0] = q.x;
  a[1] = q.y;
  a[2] = q.z;
  a[3] = q.w;
#elif defined(__CUDA_ARCH__)
  if ((reinterpret_cast<uintptr_t>(row_ptr_16b) & 15u) == 0u) {
    const uint4 q = __ldcs(reinterpret_cast<const uint4*>(row_ptr_16b));
    a[0] = q.x;
    a[1] = q.y;
    a[2] = q.z;
    a[3] = q.w;
  } else {
    const auto* p32 = reinterpret_cast<const uint32_t*>(row_ptr_16b);
    a[0] = __ldcs(p32 + 0);
    a[1] = __ldcs(p32 + 1);
    a[2] = __ldcs(p32 + 2);
    a[3] = __ldcs(p32 + 3);
  }
#else
  std::memcpy(a, row_ptr_16b, 16);
#endif
}

// -----------------------------------------------------------------------------
// 2. Ultra-Fast 0x6400 v_perm_b32 Bit-Exact u8x4 -> Centered f16x2 Unpacker
// -----------------------------------------------------------------------------
// IEEE-754 binary16 0x6400 == 1024.0 has mantissa step 1.0 across [1024, 2048), so (0x6400 | q_u8)
// equals 1024.0 + q bit-exactly for EVERY u8 in [0, 255].
// Because 8 of the 16 FITQ 2.0 codes have odd `centre_x2` (half-integer centre, e.g. 22.5, 28.5),
// subtracting `1024 + floor(centre)` first brings magnitudes into `[-128, +255]` (FP16 ULP <= 0.125),
// and a second packed f16x2 add of `-0.5 * (centre_x2 & 1)` produces 100% bit-exact (q - centre)
// in FP16 for ALL 16 codes and ALL q in [0..255] with zero int-to-float scalar conversions.
struct CenteredF16Offsets {
  uint32_t off0_f16x2;  // packed f16x2 of -(1024 + (centre_x2 >> 1))
  uint32_t off1_f16x2;  // packed f16x2 of (centre_x2 & 1) ? -0.5h : 0.0h
};

FITQ2_HD CenteredF16Offsets MakeCenteredF16Offsets(int32_t centre_x2) {
  // -(1024 + floor(centre)) lies in [-1152, -1024]: biased exp = 25 (0x6400), sign = 1 (0x8000),
  // mantissa = (centre_x2 >> 1) in [0, 128] -> exact binary16 bits 0xE400u | uint16_t(centre_x2 >> 1)!
  const uint16_t h0 = static_cast<uint16_t>(0xE400u | static_cast<uint16_t>(centre_x2 >> 1));
  const uint16_t h1 = (centre_x2 & 1) ? uint16_t(0xB800u) : uint16_t(0x0000u);  // -0.5h = 0xB800
  return {
      static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h0) << 16),
      static_cast<uint32_t>(h1) | (static_cast<uint32_t>(h1) << 16),
  };
}

// Software-portable mirror of AMDGCN v_perm_b32(src0, src1, sel) + exact packed binary16 adds.
FITQ2_HD uint32_t PermB32Emul(uint32_t src0, uint32_t src1, uint32_t sel) {
  uint8_t bytes[8];
  bytes[0] = static_cast<uint8_t>(src1 & 0xFFu);
  bytes[1] = static_cast<uint8_t>((src1 >> 8) & 0xFFu);
  bytes[2] = static_cast<uint8_t>((src1 >> 16) & 0xFFu);
  bytes[3] = static_cast<uint8_t>((src1 >> 24) & 0xFFu);
  bytes[4] = static_cast<uint8_t>(src0 & 0xFFu);
  bytes[5] = static_cast<uint8_t>((src0 >> 8) & 0xFFu);
  bytes[6] = static_cast<uint8_t>((src0 >> 16) & 0xFFu);
  bytes[7] = static_cast<uint8_t>((src0 >> 24) & 0xFFu);
  uint32_t out = 0;
  for (int b = 0; b < 4; ++b) {
    const uint32_t s = (sel >> (8 * b)) & 0xFFu;
    const uint8_t picked = (s < 8u) ? bytes[s] : (s == 12u ? 0u : 0xFFu);
    out |= static_cast<uint32_t>(picked) << (8 * b);
  }
  return out;
}

FITQ2_HD void UnpackU8x4ToCenteredF16x2(uint32_t q_u8x4, CenteredF16Offsets offs,
                                        uint32_t& out_lo_f16x2, uint32_t& out_hi_f16x2) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  union {
    uint32_t u;
    AmgF16x2 f;
  } ua, ub, o0, o1;
  ua.u = __builtin_amdgcn_perm(0x64006400u, q_u8x4, 0x05010500u);
  ub.u = __builtin_amdgcn_perm(0x64006400u, q_u8x4, 0x05030502u);
  o0.u = offs.off0_f16x2;
  o1.u = offs.off1_f16x2;
  ua.f = (ua.f + o0.f) + o1.f;
  ub.f = (ub.f + o0.f) + o1.f;
  out_lo_f16x2 = ua.u;
  out_hi_f16x2 = ub.u;
#elif defined(__CUDA_ARCH__)
  const uint32_t raw_lo = PermB32Emul(0x64006400u, q_u8x4, 0x05010500u);
  const uint32_t raw_hi = PermB32Emul(0x64006400u, q_u8x4, 0x05030502u);
  __half2 h_lo, h_hi, o0, o1;
  std::memcpy(&h_lo, &raw_lo, 4);
  std::memcpy(&h_hi, &raw_hi, 4);
  std::memcpy(&o0, &offs.off0_f16x2, 4);
  std::memcpy(&o1, &offs.off1_f16x2, 4);
  h_lo = __hadd2(__hadd2(h_lo, o0), o1);
  h_hi = __hadd2(__hadd2(h_hi, o0), o1);
  std::memcpy(&out_lo_f16x2, &h_lo, 4);
  std::memcpy(&out_hi_f16x2, &h_hi, 4);
#else
  const uint32_t raw_lo = PermB32Emul(0x64006400u, q_u8x4, 0x05010500u);
  const uint32_t raw_hi = PermB32Emul(0x64006400u, q_u8x4, 0x05030502u);
  const float o0 = fitq2_rt::Fp16BitsToF32(static_cast<uint16_t>(offs.off0_f16x2 & 0xFFFFu));
  const float o1 = fitq2_rt::Fp16BitsToF32(static_cast<uint16_t>(offs.off1_f16x2 & 0xFFFFu));
  auto add2 = [&](uint32_t packed) -> uint32_t {
    const float a0 = fitq2_rt::Fp16BitsToF32(static_cast<uint16_t>(packed & 0xFFFFu));
    const float a1 = fitq2_rt::Fp16BitsToF32(static_cast<uint16_t>(packed >> 16));
    const uint16_t r0 = fitq2_rt::F32ToFp16Bits(fitq2_rt::Fp16BitsToF32(fitq2_rt::F32ToFp16Bits(a0 + o0)) + o1);
    const uint16_t r1 = fitq2_rt::F32ToFp16Bits(fitq2_rt::Fp16BitsToF32(fitq2_rt::F32ToFp16Bits(a1 + o0)) + o1);
    return static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
  };
  out_lo_f16x2 = add2(raw_lo);
  out_hi_f16x2 = add2(raw_hi);
#endif
}

// -----------------------------------------------------------------------------
// 3. Hardware Dot Primitives (A8 v_dot4_i32_iu8 / sudot4 & A16 v_dot2_f32_f16)
// -----------------------------------------------------------------------------
FITQ2_HD int32_t Sudot4I8U8(uint32_t a_i8x4, uint32_t b_u8x4, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  return __builtin_amdgcn_sudot4(
      true, static_cast<int>(a_i8x4), false, static_cast<int>(b_u8x4), acc, false);
#else
  for (int i = 0; i < 4; ++i) {
    const int32_t ai = static_cast<int32_t>(static_cast<int8_t>((a_i8x4 >> (8 * i)) & 0xFFu));
    const int32_t bi = static_cast<int32_t>((b_u8x4 >> (8 * i)) & 0xFFu);
    acc += ai * bi;
  }
  return acc;
#endif
}

FITQ2_HD float Fdot2F16(uint32_t a_f16x2, uint32_t b_f16x2, float acc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const auto va = __builtin_bit_cast(AmgF16x2, a_f16x2);
  const auto vb = __builtin_bit_cast(AmgF16x2, b_f16x2);
  return __builtin_amdgcn_fdot2(va, vb, acc, false);
#elif defined(__CUDA_ARCH__)
  __half2 ha, hb;
  std::memcpy(&ha, &a_f16x2, 4);
  std::memcpy(&hb, &b_f16x2, 4);
  const float2 fa = __half22float2(ha);
  const float2 fb = __half22float2(hb);
  return fmaf(fa.y, fb.y, fmaf(fa.x, fb.x, acc));
#else
  const float a0 = fitq2_rt::Fp16BitsToF32(static_cast<uint16_t>(a_f16x2 & 0xFFFFu));
  const float a1 = fitq2_rt::Fp16BitsToF32(static_cast<uint16_t>(a_f16x2 >> 16));
  const float b0 = fitq2_rt::Fp16BitsToF32(static_cast<uint16_t>(b_f16x2 & 0xFFFFu));
  const float b1 = fitq2_rt::Fp16BitsToF32(static_cast<uint16_t>(b_f16x2 >> 16));
  return std::fma(a1, b1, std::fma(a0, b0, acc));
#endif
}

// -----------------------------------------------------------------------------
// 4. Zero-LDS 6-VALU Wave32 Reductions & 128-Wide DPP Walsh-Hadamard
// -----------------------------------------------------------------------------
#if defined(__HIPCC__) || defined(__CUDACC__)
FITQ2_DEV float Wave32SumDpp(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  float t;
  __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
  __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
  __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
  __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
  __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
  return v + t;
#elif defined(__CUDA_ARCH__)
  #pragma unroll
  for (int m = 1; m < 32; m <<= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
  return v;
#else
  return v;
#endif
}

FITQ2_DEV float Wave32MaxAbsDpp(float v) {
  v = fabsf(v);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  float t;
  __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
  __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
  __asm__("v_max_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
  __asm__("v_max_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
  __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
  return fmaxf(v, t);
#elif defined(__CUDA_ARCH__)
  #pragma unroll
  for (int m = 1; m < 32; m <<= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
  return v;
#else
  return v;
#endif
}

FITQ2_DEV int Fitq2UniformI32(int v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  return __builtin_amdgcn_readfirstlane(v);
#else
  return v;
#endif
}

template <typename T>
FITQ2_DEV const T* Fitq2UniformPtr(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const uint64_t u = reinterpret_cast<uintptr_t>(p);
  const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
  const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
  return reinterpret_cast<const T*>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
#else
  return p;
#endif
}

template <int CID>
FITQ2_HD void Fitq2DecodeRowCt(const uint32_t* tp, int32_t rt_code_id, int f, uint32_t (&a)[4]) {
  if constexpr (CID != 0) {
    fitq2::decode_row_by_id(CID, tp, f, a);
  } else {
    fitq2::decode_row_by_id(rt_code_id, tp, f, a);
  }
}

template <int CID>
FITQ2_HD void Fitq2DecodeHalfCt(
    const uint32_t* tp, int32_t rt_code_id, int f, int half, uint32_t& a0, uint32_t& a1) {
  if constexpr (CID != 0) {
    fitq2::decode_half_by_id(CID, tp, f, half, a0, a1);
  } else {
    fitq2::decode_half_by_id(rt_code_id, tp, f, half, a0, a1);
  }
}

template <int M>
FITQ2_DEV float Wave32XorLane(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const int x = __float_as_int(v);
  if constexpr (M == 16) {
    return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, true, false));
  } else {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, x, 0x160 + M, 0xf, 0xf, false));
  }
#elif defined(__CUDA_ARCH__)
  return __shfl_xor_sync(0xFFFFFFFFu, v, M);
#else
  return v;
#endif
}

template <int M>
FITQ2_DEV void Wave32WhtStage(float (&v)[4], int lane) {
  const float s = (lane & M) ? -1.0f : 1.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float o = Wave32XorLane<M>(v[i]);
    v[i] = fmaf(s, v[i], o);
  }
}

FITQ2_DEV void Wave32Wht128(float (&v)[4], int lane) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
  Wave32WhtStage<1>(v, lane);
  Wave32WhtStage<2>(v, lane);
  Wave32WhtStage<4>(v, lane);
  Wave32WhtStage<8>(v, lane);
  Wave32WhtStage<16>(v, lane);
}
#endif  // __HIPCC__ || __CUDACC__

// Tile pointer resolver for both GPTQModel input-major [K/16, N/16, W] and Crucible output-major [N/16, K/16, W].
FITQ2_HD const uint32_t* ResolveFitq2Tile(
    const uint32_t* trellis_u32, int tk, int tn, int tk_count, int tn_count,
    int words_u32, fitq2_rt::Fitq2TileOrder order) {
  const size_t idx = (order == fitq2_rt::Fitq2TileOrder::kOutputMajor)
                         ? (static_cast<size_t>(tn) * static_cast<size_t>(tk_count) + static_cast<size_t>(tk))
                         : (static_cast<size_t>(tk) * static_cast<size_t>(tn_count) + static_cast<size_t>(tn));
  return trellis_u32 + idx * static_cast<size_t>(words_u32);
}

// NemoChonk exact clamped_relu2 activation:
//   u = max(0, 16 * tanh(round_bf16(z) / 16));  out = round_bf16(u * u)
FITQ2_HD float NemoClampedRelu2(float z) {
  const float zb = fitq2_rt::Bf16BitsToF32(fitq2_rt::F32ToBf16Bits(z));
  const float u = fmaxf(0.0f, 16.0f * tanhf(zb * 0.0625f));
  return fitq2_rt::Bf16BitsToF32(fitq2_rt::F32ToBf16Bits(u * u));
}

// -----------------------------------------------------------------------------
// 5. Device Kernels: Input RHT (A16 & A8), Decode GEMV (A16 & A8), Output RHT
// -----------------------------------------------------------------------------
// Only the kernel TU owns the launchable symbols. The backend also uses these host helpers.
#if (defined(__HIPCC__) || defined(__CUDACC__)) && (defined(FITQ2_KERNEL_TU) || defined(FITQ2_ORACLE_WITH_GPU))

// Grid: dim3(K / 128, M), Block: 32 (one Wave32 per 128-channel RHT block, 0 bytes LDS).
__global__ void __launch_bounds__(32) fitq2_k_rht_in_a16(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ suh_f16,
    uint16_t* __restrict__ x_rot_f16,
    int K) {
  const int blk = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int base = blk * 128 + lane * 4;
  const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(base);

  float v[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float s = fitq2_rt::Fp16BitsToF32(suh_f16[base + j]);
    v[j] = x_in[row_off + static_cast<size_t>(j)] * s;
  }
  Wave32Wht128(v, lane);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    x_rot_f16[row_off + static_cast<size_t>(j)] = fitq2_rt::F32ToFp16Bits(v[j] * kFitq2HadNorm128);
  }
}

// Grid: dim3(K / 128, M), Block: 32 (one Wave32 per 128-channel RHT block + dynamic INT8 quantize, 0 bytes LDS).
// Writes x_rot_i8 [M, K], x_scale [M, K/128], x_sum16 [M, K/16], and x_sum128 [M, K/128].
__global__ void __launch_bounds__(32) fitq2_k_rht_in_a8(
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ suh_f16,
    int8_t* __restrict__ x_rot_i8,
    float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum16,
    int32_t* __restrict__ x_sum128,
    int K) {
  const int blk = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int base = blk * 128 + lane * 4;
  const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(base);

  float v[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float s = fitq2_rt::Fp16BitsToF32(suh_f16[base + j]);
    v[j] = x_in[row_off + static_cast<size_t>(j)] * s;
  }
  Wave32Wht128(v, lane);

  float local_max = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] *= kFitq2HadNorm128;
    local_max = fmaxf(local_max, fabsf(v[j]));
  }
  const float amax = Wave32MaxAbsDpp(local_max);
  const float sx = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
  const float inv_sx = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

  int8_t q[4];
  int32_t sum4 = 0;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int qi = static_cast<int>(nearbyintf(v[j] * inv_sx));
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    q[j] = static_cast<int8_t>(qi);
    sum4 += qi;
  }
  uint32_t packed_q4 = 0;
  for (int j = 0; j < 4; ++j) packed_q4 |= uint32_t(uint8_t(q[j])) << (8 * j);
  *reinterpret_cast<uint32_t*>(x_rot_i8 + row_off) = packed_q4;

  // Sum 4-lane quads -> 16-channel sub-tile sum (for GEMV) and 32-lane -> 128-channel block sum (for WMMA).
  float qsum_f = static_cast<float>(sum4);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  float tq;
  __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(tq) : "v"(qsum_f));
  __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(qsum_f) : "v"(tq));
#elif defined(__CUDA_ARCH__)
  qsum_f += __shfl_xor_sync(0xFFFFFFFFu, qsum_f, 1);
  qsum_f += __shfl_xor_sync(0xFFFFFFFFu, qsum_f, 2);
#endif
  if ((lane & 3) == 0) {
    const int tk = blk * 8 + (lane >> 2);
    x_sum16[static_cast<size_t>(row) * static_cast<size_t>(K / 16) + static_cast<size_t>(tk)] =
        static_cast<int32_t>(qsum_f);
  }
  const float sum128_f = Wave32SumDpp(static_cast<float>(sum4));
  if (lane == 0) {
    const size_t blk_idx = static_cast<size_t>(row) * static_cast<size_t>(K / 128) + static_cast<size_t>(blk);
    x_scale[blk_idx] = sx;
    x_sum128[blk_idx] = static_cast<int32_t>(sum128_f);
  }
}

// Decode GEMV A16 (M = 1..4): 0x6400 centered FP16 -> v_dot2_f32_f16 (__builtin_amdgcn_fdot2),
// zero tile_w[64] stack allocation (decodes directly from global/cache `tp`), 0 spills, 0 bytes LDS!
template <int MaxM, int CID>
FITQ2_DEV void RunLinearGemvA16(
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const uint16_t* __restrict__ x_rot_f16,
    const float* __restrict__ fitq_srow,
    float* __restrict__ y_rot,
    int M, int K, int N,
    int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  const int tn = static_cast<int>(blockIdx.x);
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tk_count = K / 16;
  const int tn_count = N / 16;
  const int f_base = wave * 4;
  const CenteredF16Offsets offs = MakeCenteredF16Offsets(centre_x2);
  const int eff_cid = (CID != 0) ? CID : code_id;
  const int m_lim = (MaxM == 1) ? 1 : M;
  const bool raw_plain8 = (eff_cid == fitq2::CODE_PLAIN8 && plain8_u8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);

  float acc[4][MaxM];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    #pragma unroll
    for (int m = 0; m < MaxM; ++m) acc[r][m] = 0.0f;
  }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t x_rsrc =
      MakeBufRsrc(x_rot_f16, static_cast<uint32_t>(M * K * sizeof(uint16_t)));
#endif

  for (int tk = lane; tk < tk_count; tk += 32) {
    const uint32_t* tp = raw_plain8
        ? nullptr
        : ResolveFitq2Tile(trellis_u32, tk, tn, tk_count, tn_count, words_u32, tile_order);

    uint32_t xh_m[MaxM][8];
    for (int m = 0; m < m_lim; ++m) {
      const size_t x_off_elems = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
      const uint32_t byte_off = static_cast<uint32_t>(x_off_elems * sizeof(uint16_t));
      const U32x4Pod lo = LoadMallB128(x_rsrc, byte_off, 0u);
      const U32x4Pod hi = LoadMallB128(x_rsrc, byte_off + 16u, 0u);
      xh_m[m][0] = lo.x; xh_m[m][1] = lo.y; xh_m[m][2] = lo.z; xh_m[m][3] = lo.w;
      xh_m[m][4] = hi.x; xh_m[m][5] = hi.y; xh_m[m][6] = hi.z; xh_m[m][7] = hi.w;
#else
      std::memcpy(xh_m[m], x_rot_f16 + x_off_elems, 32);
#endif
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int f = f_base + r;
      uint32_t a[4];
      if (raw_plain8) {
        LoadPlain8Row16Slc(plain8_u8 + static_cast<size_t>(16 * tn + f) * static_cast<size_t>(K) + 16 * tk, a);
      } else {
        Fitq2DecodeRowCt<CID>(tp, code_id, f, a);
      }
      uint32_t wf[8];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        UnpackU8x4ToCenteredF16x2(a[i], offs, wf[2 * i], wf[2 * i + 1]);
      }
      for (int m = 0; m < m_lim; ++m) {
        float dot = acc[r][m];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
          dot = Fdot2F16(xh_m[m][p], wf[p], dot);
        }
        acc[r][m] = dot;
      }
    }
  }

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int n = 16 * tn + f_base + r;
    const float row_scale = unit * fitq_srow[n];
    for (int m = 0; m < m_lim; ++m) {
      const float total = Wave32SumDpp(acc[r][m]);
      if (lane == 0) {
        y_rot[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = total * row_scale;
      }
    }
  }
}

template <int MaxM = 4, int CID = 0>
__global__ void __launch_bounds__(128) fitq2_k_gemv_a16(
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const uint16_t* __restrict__ x_rot_f16,
    const float* __restrict__ fitq_srow,
    float* __restrict__ y_rot,
    int M, int K, int N,
    int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  RunLinearGemvA16<MaxM, CID>(
      trellis_u32, plain8_u8, x_rot_f16, fitq_srow, y_rot,
      M, K, N, code_id, words_u32, centre_x2, unit, tile_order);
}

// Decode GEMV A8 (M = 1..4): uses v_dot4_i32_iu8 (__builtin_amdgcn_sudot4), 0 stack spills, 0 bytes LDS!
template <int MaxM, int CID>
FITQ2_DEV void RunLinearGemvA8(
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const int8_t* __restrict__ x_rot_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum16,
    const float* __restrict__ fitq_srow,
    float* __restrict__ y_rot,
    int M, int K, int N,
    int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  const int tn = static_cast<int>(blockIdx.x);
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tk_count = K / 16;
  const int tn_count = N / 16;
  const int blk_count = K / 128;
  const int f_base = wave * 4;
  const int eff_cid = (CID != 0) ? CID : code_id;
  const int m_lim = (MaxM == 1) ? 1 : M;
  const bool raw_plain8 = (eff_cid == fitq2::CODE_PLAIN8 && plain8_u8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);

  float acc[4][MaxM];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    #pragma unroll
    for (int m = 0; m < MaxM; ++m) acc[r][m] = 0.0f;
  }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t x_rsrc =
      MakeBufRsrc(x_rot_i8, static_cast<uint32_t>(M * K));
#endif

  for (int tk = lane; tk < tk_count; tk += 32) {
    const uint32_t* tp = raw_plain8
        ? nullptr
        : ResolveFitq2Tile(trellis_u32, tk, tn, tk_count, tn_count, words_u32, tile_order);

    uint32_t xq_m[MaxM][4];
    float half_sx_m[MaxM];
    int32_t sum16_m[MaxM];
    const int blk = tk >> 3;
    for (int m = 0; m < m_lim; ++m) {
      const size_t x_off = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
      const U32x4Pod qx = LoadMallB128(x_rsrc, static_cast<uint32_t>(x_off), 0u);
      xq_m[m][0] = qx.x; xq_m[m][1] = qx.y; xq_m[m][2] = qx.z; xq_m[m][3] = qx.w;
#else
      std::memcpy(xq_m[m], x_rot_i8 + x_off, 16);
#endif
      half_sx_m[m] = 0.5f * x_scale[static_cast<size_t>(m) * static_cast<size_t>(blk_count) + static_cast<size_t>(blk)];
      sum16_m[m] = x_sum16[static_cast<size_t>(m) * static_cast<size_t>(tk_count) + static_cast<size_t>(tk)];
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int f = f_base + r;
      uint32_t a[4];
      if (raw_plain8) {
        LoadPlain8Row16Slc(plain8_u8 + static_cast<size_t>(16 * tn + f) * static_cast<size_t>(K) + 16 * tk, a);
      } else {
        Fitq2DecodeRowCt<CID>(tp, code_id, f, a);
      }
      for (int m = 0; m < m_lim; ++m) {
        int32_t idot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          idot = Sudot4I8U8(xq_m[m][i], a[i], idot);
        }
        const int32_t centered_x2 = 2 * idot - centre_x2 * sum16_m[m];
        acc[r][m] = fmaf(static_cast<float>(centered_x2), half_sx_m[m], acc[r][m]);
      }
    }
  }

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int n = 16 * tn + f_base + r;
    const float row_scale = unit * fitq_srow[n];
    for (int m = 0; m < m_lim; ++m) {
      const float total = Wave32SumDpp(acc[r][m]);
      if (lane == 0) {
        y_rot[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = total * row_scale;
      }
    }
  }
}

template <int MaxM = 4, int CID = 0>
__global__ void __launch_bounds__(128) fitq2_k_gemv_a8(
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const int8_t* __restrict__ x_rot_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum16,
    const float* __restrict__ fitq_srow,
    float* __restrict__ y_rot,
    int M, int K, int N,
    int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  RunLinearGemvA8<MaxM, CID>(
      trellis_u32, plain8_u8, x_rot_i8, x_scale, x_sum16, fitq_srow, y_rot,
      M, K, N, code_id, words_u32, centre_x2, unit, tile_order);
}

// Output RHT + svh sign flip + epilogue (0: store, 1: add residual, 2: NemoChonk clamped_relu2).
// Note: (unit * fitq_srow) was already applied in FP32 BEFORE this 128-wide Walsh-Hadamard!
// Grid: dim3(N / 128, M), Block: 32 (one Wave32 per 128-channel block, 0 bytes LDS).
__global__ void __launch_bounds__(32) fitq2_k_rht_out(
    const float* __restrict__ y_rot,
    const uint16_t* __restrict__ svh_f16,
    float* __restrict__ y_out,
    int N, int epilogue_kind) {
  const int blk = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int base = blk * 128 + lane * 4;
  const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(base);

  float v[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = y_rot[row_off + static_cast<size_t>(j)];
  Wave32Wht128(v, lane);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float sv = fitq2_rt::Fp16BitsToF32(svh_f16[base + j]);
    float val = v[j] * (kFitq2HadNorm128 * sv);
    if (epilogue_kind == 1) {
      val += y_out[row_off + static_cast<size_t>(j)];
    } else if (epilogue_kind == 2) {
      val = NemoClampedRelu2(val);
    }
    y_out[row_off + static_cast<size_t>(j)] = val;
  }
}

#endif  // __HIPCC__ || __CUDACC__

// -----------------------------------------------------------------------------
// 6. Exact Host Wave32 Emulators (runs identical 0x6400 + sudot4 + Hadamard math on CPU)
// -----------------------------------------------------------------------------
inline void Fitq2RhtInA16Host(const float* x_in, const uint16_t* suh_f16, uint16_t* x_rot_f16, int M, int K) {
  float buf[128];
  for (int m = 0; m < M; ++m) {
    for (int b = 0; b < K; b += 128) {
      for (int j = 0; j < 128; ++j) {
        buf[j] = x_in[static_cast<size_t>(m) * K + b + j] * fitq2_rt::Fp16BitsToF32(suh_f16[b + j]);
      }
      fitq2::hadamard128_f32(buf);
      for (int j = 0; j < 128; ++j) {
        x_rot_f16[static_cast<size_t>(m) * K + b + j] = fitq2_rt::F32ToFp16Bits(buf[j]);
      }
    }
  }
}

inline void Fitq2RhtInA8Host(const float* x_in, const uint16_t* suh_f16,
                             int8_t* x_rot_i8, float* x_scale, int32_t* x_sum16, int32_t* x_sum128,
                             int M, int K) {
  float buf[128];
  for (int m = 0; m < M; ++m) {
    for (int b = 0; b < K; b += 128) {
      for (int j = 0; j < 128; ++j) {
        buf[j] = x_in[static_cast<size_t>(m) * K + b + j] * fitq2_rt::Fp16BitsToF32(suh_f16[b + j]);
      }
      fitq2::hadamard128_f32(buf);
      float amax = 0.0f;
      for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(buf[j]));
      const float sx = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
      const float inv_sx = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      int32_t s128 = 0;
      for (int sub = 0; sub < 8; ++sub) {
        int32_t s16 = 0;
        for (int j = 0; j < 16; ++j) {
          int qi = static_cast<int>(std::nearbyint(buf[sub * 16 + j] * inv_sx));
          qi = std::max(-127, std::min(127, qi));
          x_rot_i8[static_cast<size_t>(m) * K + b + sub * 16 + j] = static_cast<int8_t>(qi);
          s16 += qi;
        }
        x_sum16[static_cast<size_t>(m) * (K / 16) + (b / 16) + sub] = s16;
        s128 += s16;
      }
      const size_t blk_idx = static_cast<size_t>(m) * (K / 128) + (b / 128);
      x_scale[blk_idx] = sx;
      x_sum128[blk_idx] = s128;
    }
  }
}

inline void Fitq2RhtOutHost(const float* y_rot, const uint16_t* svh_f16, float* y_out,
                            int M, int N, int epilogue_kind) {
  float buf[128];
  for (int m = 0; m < M; ++m) {
    for (int b = 0; b < N; b += 128) {
      std::memcpy(buf, y_rot + static_cast<size_t>(m) * N + b, 128 * sizeof(float));
      fitq2::hadamard128_f32(buf);
      for (int j = 0; j < 128; ++j) {
        float val = buf[j] * fitq2_rt::Fp16BitsToF32(svh_f16[b + j]);
        if (epilogue_kind == 1) val += y_out[static_cast<size_t>(m) * N + b + j];
        else if (epilogue_kind == 2) val = NemoClampedRelu2(val);
        y_out[static_cast<size_t>(m) * N + b + j] = val;
      }
    }
  }
}

inline void Fitq2GemvA16Host(
    const uint32_t* trellis_u32, const uint8_t* plain8_u8,
    const uint16_t* x_rot_f16, const float* fitq_srow, float* y_rot,
    int M, int K, int N, int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  const int tk_count = K / 16;
  const int tn_count = N / 16;
  const CenteredF16Offsets offs = MakeCenteredF16Offsets(centre_x2);
  const bool raw_plain8 = (code_id == fitq2::CODE_PLAIN8 && plain8_u8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);

  for (int tn = 0; tn < tn_count; ++tn) {
    // Emulate exact Wave32 lane accumulation + tree reduction order.
    float lane_acc[16][4][32] = {};
    for (int lane = 0; lane < 32; ++lane) {
      for (int tk = lane; tk < tk_count; tk += 32) {
        uint32_t tile_w[64];
        if (!raw_plain8) {
          const uint32_t* tp = ResolveFitq2Tile(trellis_u32, tk, tn, tk_count, tn_count, words_u32, tile_order);
          LoadTileWordsSlc(tp, words_u32, tile_w);
        }
        uint32_t xh_m[4][8];
        for (int m = 0; m < M; ++m) {
          std::memcpy(xh_m[m], x_rot_f16 + static_cast<size_t>(m) * K + 16 * tk, 32);
        }
        for (int f = 0; f < 16; ++f) {
          uint32_t a[4];
          if (raw_plain8) {
            LoadPlain8Row16Slc(plain8_u8 + static_cast<size_t>(16 * tn + f) * K + 16 * tk, a);
          } else {
            fitq2::decode_row_by_id(code_id, tile_w, f, a);
          }
          uint32_t wf[8];
          for (int i = 0; i < 4; ++i) UnpackU8x4ToCenteredF16x2(a[i], offs, wf[2 * i], wf[2 * i + 1]);
          for (int m = 0; m < M; ++m) {
            float dot = lane_acc[f][m][lane];
            for (int p = 0; p < 8; ++p) dot = Fdot2F16(xh_m[m][p], wf[p], dot);
            lane_acc[f][m][lane] = dot;
          }
        }
      }
    }
    for (int f = 0; f < 16; ++f) {
      const int n = 16 * tn + f;
      const float row_scale = unit * fitq_srow[n];
      for (int m = 0; m < M; ++m) {
        float s[32];
        for (int l = 0; l < 32; ++l) s[l] = lane_acc[f][m][l];
        for (int stride = 1; stride < 32; stride <<= 1) {
          for (int l = 0; l < 32; l += 2 * stride) s[l] += s[l + stride];
        }
        y_rot[static_cast<size_t>(m) * N + n] = s[0] * row_scale;
      }
    }
  }
}

inline void Fitq2GemvA8Host(
    const uint32_t* trellis_u32, const uint8_t* plain8_u8,
    const int8_t* x_rot_i8, const float* x_scale, const int32_t* x_sum16,
    const float* fitq_srow, float* y_rot,
    int M, int K, int N, int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  const int tk_count = K / 16;
  const int tn_count = N / 16;
  const int blk_count = K / 128;
  const bool raw_plain8 = (code_id == fitq2::CODE_PLAIN8 && plain8_u8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);

  for (int tn = 0; tn < tn_count; ++tn) {
    float lane_acc[16][4][32] = {};
    for (int lane = 0; lane < 32; ++lane) {
      for (int tk = lane; tk < tk_count; tk += 32) {
        uint32_t tile_w[64];
        if (!raw_plain8) {
          const uint32_t* tp = ResolveFitq2Tile(trellis_u32, tk, tn, tk_count, tn_count, words_u32, tile_order);
          LoadTileWordsSlc(tp, words_u32, tile_w);
        }
        uint32_t xq_m[4][4];
        float half_sx[4];
        int32_t sum16[4];
        for (int m = 0; m < M; ++m) {
          std::memcpy(xq_m[m], x_rot_i8 + static_cast<size_t>(m) * K + 16 * tk, 16);
          half_sx[m] = 0.5f * x_scale[static_cast<size_t>(m) * blk_count + (tk >> 3)];
          sum16[m] = x_sum16[static_cast<size_t>(m) * tk_count + tk];
        }
        for (int f = 0; f < 16; ++f) {
          uint32_t a[4];
          if (raw_plain8) {
            LoadPlain8Row16Slc(plain8_u8 + static_cast<size_t>(16 * tn + f) * K + 16 * tk, a);
          } else {
            fitq2::decode_row_by_id(code_id, tile_w, f, a);
          }
          for (int m = 0; m < M; ++m) {
            int32_t idot = 0;
            for (int i = 0; i < 4; ++i) idot = Sudot4I8U8(xq_m[m][i], a[i], idot);
            const int32_t centered_x2 = 2 * idot - centre_x2 * sum16[m];
            lane_acc[f][m][lane] = std::fma(static_cast<float>(centered_x2), half_sx[m], lane_acc[f][m][lane]);
          }
        }
      }
    }
    for (int f = 0; f < 16; ++f) {
      const int n = 16 * tn + f;
      const float row_scale = unit * fitq_srow[n];
      for (int m = 0; m < M; ++m) {
        float s[32];
        for (int l = 0; l < 32; ++l) s[l] = lane_acc[f][m][l];
        for (int stride = 1; stride < 32; stride <<= 1) {
          for (int l = 0; l < 32; l += 2 * stride) s[l] += s[l + stride];
        }
        y_rot[static_cast<size_t>(m) * N + n] = s[0] * row_scale;
      }
    }
  }
}

}  // namespace crucible::fitq2_kernels
