// SPDX-License-Identifier: Apache-2.0
// Standalone Modular HIP/CUDA Translation Unit for Crucible `engine/fitq2` (`MODULAR_BUILD=1`).
// Zero `-fgpu-rdc`; every `__global__` symbol uses the `fitq2_k_*` namespace/prefix so
// `tools/check_modular_hsaco.py` sees 0 duplicate `.kd` kernel descriptors across Crucible's TUs.
// Zero stack-allocated `tile_w[64]` arrays and compile-time CodeId specialization -> 0 scratch spills on gfx1151.

#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
using Fitq2GpuStream = hipStream_t;
#define FITQ2_GET_LAST_ERR() static_cast<int>(hipGetLastError())
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
using Fitq2GpuStream = cudaStream_t;
#define FITQ2_GET_LAST_ERR() static_cast<int>(cudaGetLastError())
#endif

#include <cstdlib>
#include <algorithm>

#define FITQ2_KERNEL_TU 1
#include "fitq2.h"

#if defined(__HIPCC__) || defined(__CUDACC__)

namespace crucible::fitq2_kernels {

FITQ2_DEV void Fitq2SyncThreads() {
  __syncthreads();
}

FITQ2_DEV void Fitq2DecodePlain8HalfSlc(
    const uint8_t* plain8_u8, int n_row, int K, int tk, int half, uint32_t& a0, uint32_t& a1) {
  const uint8_t* p = plain8_u8 + static_cast<size_t>(n_row) * static_cast<size_t>(K)
                   + static_cast<size_t>(16 * tk + (half ? 8 : 0));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t pr = MakeBufRsrc(p, 8u);
  const U32x2Pod q = LoadSlcB64(pr, 0u, 0u);
  a0 = q.x;
  a1 = q.y;
#else
  std::memcpy(&a0, p, 4);
  std::memcpy(&a1, p + 4, 4);
#endif
}

template <int Prof, typename Fn>
FITQ2_DEV void DispatchByMoeProfile(int32_t code_id, Fn&& fn) {
  if constexpr (Prof == fitq2_mod::kFitq2MoeProfileHi4) {
    switch (code_id) {
      case fitq2::CODE_FQ2P5: fn(std::integral_constant<int, fitq2::CODE_FQ2P5>{}); return;
      case fitq2::CODE_FQ3:   fn(std::integral_constant<int, fitq2::CODE_FQ3>{});   return;
      case fitq2::CODE_FQ3P5: fn(std::integral_constant<int, fitq2::CODE_FQ3P5>{}); return;
      case fitq2::CODE_FQ4:   fn(std::integral_constant<int, fitq2::CODE_FQ4>{});   return;
      default: return;
    }
  } else if constexpr (Prof == fitq2_mod::kFitq2MoeProfileLo4) {
    switch (code_id) {
      case fitq2::CODE_FQ1P5:  fn(std::integral_constant<int, fitq2::CODE_FQ1P5>{});  return;
      case fitq2::CODE_FQ1P75: fn(std::integral_constant<int, fitq2::CODE_FQ1P75>{}); return;
      case fitq2::CODE_FQ2:    fn(std::integral_constant<int, fitq2::CODE_FQ2>{});    return;
      case fitq2::CODE_FQ2P5:  fn(std::integral_constant<int, fitq2::CODE_FQ2P5>{});  return;
      default: return;
    }
  } else {
    switch (code_id) {
      case fitq2::CODE_FQ1P5:  fn(std::integral_constant<int, fitq2::CODE_FQ1P5>{});  return;
      case fitq2::CODE_FQ1P75: fn(std::integral_constant<int, fitq2::CODE_FQ1P75>{}); return;
      case fitq2::CODE_FQ2:    fn(std::integral_constant<int, fitq2::CODE_FQ2>{});    return;
      case fitq2::CODE_FQ2P5:  fn(std::integral_constant<int, fitq2::CODE_FQ2P5>{});  return;
      case fitq2::CODE_FQ3:    fn(std::integral_constant<int, fitq2::CODE_FQ3>{});    return;
      case fitq2::CODE_FQ3P5:  fn(std::integral_constant<int, fitq2::CODE_FQ3P5>{});  return;
      case fitq2::CODE_FQ4:    fn(std::integral_constant<int, fitq2::CODE_FQ4>{});    return;
      case fitq2::CODE_PLAIN8: fn(std::integral_constant<int, fitq2::CODE_PLAIN8>{}); return;
      default:                 fn(std::integral_constant<int, 0>{});                  return;
    }
  }
}

// -----------------------------------------------------------------------------
// MoE Input / Output 128-Wide DPP Walsh-Hadamard Transforms (4 waves/WG)
// -----------------------------------------------------------------------------
template <bool StepW2>
__global__ void __launch_bounds__(128) fitq2_k_moe_rht_in_a16(
    const fitq2_mod::Fitq2ExpertPairView* __restrict__ experts,
    const int* __restrict__ expert_ids,
    const float* __restrict__ x_in,
    uint16_t* __restrict__ x_rot_f16,
    int K, int top_k) {
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int blk = static_cast<int>(blockIdx.x) * 4 + wave;
  if (blk >= (K / 128)) return;

  const int slot = static_cast<int>(blockIdx.y);
  const int exp_id = expert_ids[slot];
  const fitq2_mod::Fitq2MatrixView& mat = StepW2 ? experts[exp_id].w2 : experts[exp_id].w1;
  const int src_row = StepW2 ? slot : (slot / top_k);
  const int base = blk * 128 + lane * 4;
  const float* src = x_in + static_cast<size_t>(src_row) * static_cast<size_t>(K) + static_cast<size_t>(base);
  uint16_t* dst = x_rot_f16 + static_cast<size_t>(slot) * static_cast<size_t>(K) + static_cast<size_t>(base);

  float v[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = src[j] * fitq2_rt::Fp16BitsToF32(mat.suh_f16[base + j]);
  }
  Wave32Wht128(v, lane);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    dst[j] = fitq2_rt::F32ToFp16Bits(v[j] * kFitq2HadNorm128);
  }
}

template <bool StepW2>
__global__ void __launch_bounds__(128) fitq2_k_moe_rht_in_a8(
    const fitq2_mod::Fitq2ExpertPairView* __restrict__ experts,
    const int* __restrict__ expert_ids,
    const float* __restrict__ x_in,
    int8_t* __restrict__ x_rot_i8,
    float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum16,
    int32_t* __restrict__ x_sum128,
    int K, int top_k) {
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int blk = static_cast<int>(blockIdx.x) * 4 + wave;
  if (blk >= (K / 128)) return;

  const int slot = static_cast<int>(blockIdx.y);
  const int exp_id = expert_ids[slot];
  const fitq2_mod::Fitq2MatrixView& mat = StepW2 ? experts[exp_id].w2 : experts[exp_id].w1;
  const int src_row = StepW2 ? slot : (slot / top_k);
  const int base = blk * 128 + lane * 4;
  const float* src = x_in + static_cast<size_t>(src_row) * static_cast<size_t>(K) + static_cast<size_t>(base);
  const size_t dst_off = static_cast<size_t>(slot) * static_cast<size_t>(K) + static_cast<size_t>(base);

  float v[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = src[j] * fitq2_rt::Fp16BitsToF32(mat.suh_f16[base + j]);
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
  *reinterpret_cast<uint32_t*>(x_rot_i8 + dst_off) = packed_q4;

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
    x_sum16[static_cast<size_t>(slot) * static_cast<size_t>(K / 16) + static_cast<size_t>(tk)] =
        static_cast<int32_t>(qsum_f);
  }
  const float sum128_f = Wave32SumDpp(static_cast<float>(sum4));
  if (lane == 0) {
    const size_t blk_idx = static_cast<size_t>(slot) * static_cast<size_t>(K / 128) + static_cast<size_t>(blk);
    x_scale[blk_idx] = sx;
    x_sum128[blk_idx] = static_cast<int32_t>(sum128_f);
  }
}

template <bool StepW2>
__global__ void __launch_bounds__(128) fitq2_k_moe_rht_out(
    const fitq2_mod::Fitq2ExpertPairView* __restrict__ experts,
    const int* __restrict__ expert_ids,
    const float* __restrict__ y_rot,
    float* __restrict__ y_out,
    int N) {
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int blk = static_cast<int>(blockIdx.x) * 4 + wave;
  if (blk >= (N / 128)) return;

  const int slot = static_cast<int>(blockIdx.y);
  const int exp_id = expert_ids[slot];
  const fitq2_mod::Fitq2MatrixView& mat = StepW2 ? experts[exp_id].w2 : experts[exp_id].w1;
  const int base = blk * 128 + lane * 4;
  const size_t off = static_cast<size_t>(slot) * static_cast<size_t>(N) + static_cast<size_t>(base);

  float v[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = y_rot[off + static_cast<size_t>(j)];
  Wave32Wht128(v, lane);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float val = v[j] * (kFitq2HadNorm128 * fitq2_rt::Fp16BitsToF32(mat.svh_f16[base + j]));
    if constexpr (!StepW2) {
      val = NemoClampedRelu2(val);
    }
    y_out[off + static_cast<size_t>(j)] = val;
  }
}

// -----------------------------------------------------------------------------
// MoE CSR Histogram + Worklist Builder (0 host sync!)
// work[0] = num_active, work[1] = num_wtiles, work[4..] = active experts,
// work[4 + num_experts..] = (exp_id, tile_g0) 32-row tile pairs.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) fitq2_k_moe_build_csr(
    const int* __restrict__ expert_ids,
    int32_t* __restrict__ group_offs,
    int32_t* __restrict__ group_slots,
    int32_t* __restrict__ work,
    int slots, int num_experts) {
  __shared__ int32_t counts[512];
  __shared__ int32_t cursor[512];
  const int t = static_cast<int>(threadIdx.x);
  for (int e = t; e < num_experts; e += 256) counts[e] = 0;
  __syncthreads();
  for (int s = t; s < slots; s += 256) {
    const int e = expert_ids[s];
    if (e >= 0 && e < num_experts) atomicAdd(&counts[e], 1);
  }
  __syncthreads();
  if (t == 0) {
    int32_t sum = 0;
    int32_t num_active = 0;
    int32_t num_wtiles = 0;
    int32_t* active_experts = work + 4;
    int32_t* wtile_pairs = work + 4 + num_experts;
    for (int e = 0; e < num_experts; ++e) {
      const int32_t cnt = counts[e];
      group_offs[e] = sum;
      cursor[e] = sum;
      if (cnt > 0) {
        active_experts[num_active++] = e;
        for (int32_t g = sum; g < sum + cnt; g += 32) {
          wtile_pairs[2 * num_wtiles + 0] = e;
          wtile_pairs[2 * num_wtiles + 1] = g;
          ++num_wtiles;
        }
      }
      sum += cnt;
    }
    group_offs[num_experts] = sum;
    work[0] = num_active;
    work[1] = num_wtiles;
    work[2] = 0;
    work[3] = 0;
  }
  __syncthreads();
  for (int s = t; s < slots; s += 256) {
    const int e = expert_ids[s];
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(&cursor[e], 1);
      group_slots[pos] = s;
    }
  }
}

// -----------------------------------------------------------------------------
// MoE Solo Decode A16 (4-wave K-collaborative Wave32, M == 1, 256B LDS)
// lane16 = lane & 15 (output row within 16-row tile), half = (lane >> 4) & 1 (k=0..7 vs 8..15).
// -----------------------------------------------------------------------------
template <bool StepW2, int Prof>
__global__ void __launch_bounds__(128) fitq2_k_moe_gemv_a16(
    const fitq2_mod::Fitq2ExpertPairView* __restrict__ experts,
    const int* __restrict__ expert_ids,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot,
    int K, int N) {
  const int tn = static_cast<int>(blockIdx.x);
  const int slot = static_cast<int>(blockIdx.y);
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int f = lane & 15;
  const int half = (lane >> 4) & 1;

  const int exp_id = Fitq2UniformI32(expert_ids[slot]);
  const fitq2_mod::Fitq2MatrixView& mat = StepW2 ? experts[exp_id].w2 : experts[exp_id].w1;

  const int tk_count = K / 16;
  const int tn_count = N / 16;
  const int32_t code_id = Fitq2UniformI32(mat.code_id);
  const int32_t words_u32 = Fitq2UniformI32(mat.words_u32);
  const int32_t centre_x2 = Fitq2UniformI32(mat.centre_x2);
  const float unit = mat.unit;
  const auto tile_order = mat.tile_order;
  const uint32_t* trellis = Fitq2UniformPtr(mat.trellis_u32);
  const uint8_t* plain8 = Fitq2UniformPtr(mat.plain8_u8);
  const float* srow = Fitq2UniformPtr(mat.fitq_srow);

  const CenteredF16Offsets offs = MakeCenteredF16Offsets(centre_x2);
  const bool raw_plain8 = (code_id == fitq2::CODE_PLAIN8 && plain8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);
  const uint16_t* x_row = Fitq2UniformPtr(x_rot_f16 + static_cast<size_t>(slot) * static_cast<size_t>(K));

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t x_rsrc = MakeBufRsrc(x_row, static_cast<uint32_t>(K * sizeof(uint16_t)));
#endif

  auto run_solo = [&](auto cid_tag) -> float {
    constexpr int CID = decltype(cid_tag)::value;
    float acc = 0.0f;
    for (int tk = wave; tk < tk_count; tk += 4) {
      uint32_t a0 = 0, a1 = 0;
      if (raw_plain8) {
        Fitq2DecodePlain8HalfSlc(plain8, 16 * tn + f, K, tk, half, a0, a1);
      } else {
        const uint32_t* tp = Fitq2UniformPtr(
            ResolveFitq2Tile(trellis, tk, tn, tk_count, tn_count, words_u32, tile_order));
        Fitq2DecodeHalfCt<CID>(tp, code_id, f, half, a0, a1);
      }
      uint32_t wf[4];
      UnpackU8x4ToCenteredF16x2(a0, offs, wf[0], wf[1]);
      UnpackU8x4ToCenteredF16x2(a1, offs, wf[2], wf[3]);

      uint32_t xh[4];
      const size_t x_elems = static_cast<size_t>(16 * tk + (half ? 8 : 0));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
      const U32x4Pod q = LoadMallB128(x_rsrc, static_cast<uint32_t>(x_elems * sizeof(uint16_t)), 0u);
      xh[0] = q.x; xh[1] = q.y; xh[2] = q.z; xh[3] = q.w;
#else
      std::memcpy(xh, x_row + x_elems, 16);
#endif
      #pragma unroll
      for (int p = 0; p < 4; ++p) acc = Fdot2F16(xh[p], wf[p], acc);
    }
    return acc;
  };

  float acc = 0.0f;
  DispatchByMoeProfile<Prof>(code_id, [&](auto tag) { acc = run_solo(tag); });

  acc += Wave32XorLane<16>(acc);
  __shared__ float lds[4][16];
  if (lane < 16) lds[wave][lane] = acc;
  __syncthreads();

  if (wave == 0 && lane < 16) {
    const float sum = lds[0][lane] + lds[1][lane] + lds[2][lane] + lds[3][lane];
    const int n = 16 * tn + lane;
    y_rot[static_cast<size_t>(slot) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
        sum * (unit * srow[n]);
  }
}

// -----------------------------------------------------------------------------
// MoE Deduplicated Batch A16 (2 <= M < min_m): reads expert weights once per <=4 slots!
// -----------------------------------------------------------------------------
template <bool StepW2, int Prof>
__global__ void __launch_bounds__(128) fitq2_k_moe_dedup_a16(
    const fitq2_mod::Fitq2ExpertPairView* __restrict__ experts,
    const int32_t* __restrict__ group_offs,
    const int32_t* __restrict__ group_slots,
    const int32_t* __restrict__ work,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot,
    int K, int N, int total_slots) {
  const int num_active = Fitq2UniformI32(work[0]);
  const int a_idx = static_cast<int>(blockIdx.y);
  if (a_idx >= num_active) return;

  const int tn = static_cast<int>(blockIdx.x);
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int f = lane & 15;
  const int half = (lane >> 4) & 1;

  const int exp_id = Fitq2UniformI32(work[4 + a_idx]);
  const int begin = Fitq2UniformI32(group_offs[exp_id]);
  const int end = Fitq2UniformI32(group_offs[exp_id + 1]);
  if (begin >= end) return;

  const fitq2_mod::Fitq2MatrixView& mat = StepW2 ? experts[exp_id].w2 : experts[exp_id].w1;
  const int tk_count = K / 16;
  const int tn_count = N / 16;
  const int32_t code_id = Fitq2UniformI32(mat.code_id);
  const int32_t words_u32 = Fitq2UniformI32(mat.words_u32);
  const int32_t centre_x2 = Fitq2UniformI32(mat.centre_x2);
  const float unit = mat.unit;
  const auto tile_order = mat.tile_order;
  const uint32_t* trellis = Fitq2UniformPtr(mat.trellis_u32);
  const uint8_t* plain8 = Fitq2UniformPtr(mat.plain8_u8);
  const float* srow = Fitq2UniformPtr(mat.fitq_srow);

  const CenteredF16Offsets offs = MakeCenteredF16Offsets(centre_x2);
  const bool raw_plain8 = (code_id == fitq2::CODE_PLAIN8 && plain8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t x_rsrc =
      MakeBufRsrc(x_rot_f16, static_cast<uint32_t>(static_cast<size_t>(total_slots) * static_cast<size_t>(K) * sizeof(uint16_t)));
#else
  (void)total_slots;
#endif

  __shared__ float lds[4][16];

  for (int b0 = begin; b0 < end; b0 += 4) {
    const int batch = (end - b0 < 4) ? (end - b0) : 4;
#if !(defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__))
    const uint16_t* x_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
#endif
    int b_slots[4] = {0, 0, 0, 0};
    for (int b = 0; b < batch; ++b) {
      b_slots[b] = Fitq2UniformI32(group_slots[b0 + b]);
#if !(defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__))
      x_ptrs[b] = Fitq2UniformPtr(x_rot_f16 + static_cast<size_t>(b_slots[b]) * static_cast<size_t>(K));
#endif
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto run_dedup = [&](auto cid_tag) {
      constexpr int CID = decltype(cid_tag)::value;
      for (int tk = wave; tk < tk_count; tk += 4) {
        uint32_t a0 = 0, a1 = 0;
        if (raw_plain8) {
          Fitq2DecodePlain8HalfSlc(plain8, 16 * tn + f, K, tk, half, a0, a1);
        } else {
          const uint32_t* tp = Fitq2UniformPtr(
              ResolveFitq2Tile(trellis, tk, tn, tk_count, tn_count, words_u32, tile_order));
          Fitq2DecodeHalfCt<CID>(tp, code_id, f, half, a0, a1);
        }
        uint32_t wf[4];
        UnpackU8x4ToCenteredF16x2(a0, offs, wf[0], wf[1]);
        UnpackU8x4ToCenteredF16x2(a1, offs, wf[2], wf[3]);

        const size_t tk_elem = static_cast<size_t>(16 * tk + (half ? 8 : 0));
        for (int b = 0; b < batch; ++b) {
          uint32_t xh[4];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
          const uint64_t x_byte = (static_cast<size_t>(b_slots[b]) * static_cast<size_t>(K) + tk_elem) * sizeof(uint16_t);
          const U32x4Pod q = LoadMallB128(x_rsrc, static_cast<uint32_t>(x_byte), 0u);
          xh[0] = q.x; xh[1] = q.y; xh[2] = q.z; xh[3] = q.w;
#else
          std::memcpy(xh, x_ptrs[b] + tk_elem, 16);
#endif
          #pragma unroll
          for (int p = 0; p < 4; ++p) acc[b] = Fdot2F16(xh[p], wf[p], acc[b]);
        }
      }
    };

    DispatchByMoeProfile<Prof>(code_id, [&](auto tag) { run_dedup(tag); });

    for (int b = 0; b < batch; ++b) {
      const float a = acc[b] + Wave32XorLane<16>(acc[b]);
      if (lane < 16) lds[wave][lane] = a;
      __syncthreads();
      if (wave == 0 && lane < 16) {
        const float sum = lds[0][lane] + lds[1][lane] + lds[2][lane] + lds[3][lane];
        const int n = 16 * tn + lane;
        y_rot[static_cast<size_t>(b_slots[b]) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
            sum * (unit * srow[n]);
      }
      if (b + 1 < batch || b0 + 4 < end) __syncthreads();
    }
  }
}

// -----------------------------------------------------------------------------
// MoE Grouped Fused WMMA A16 (M >= min_m):
//   Half-wave permlanex16 swap (1 tile decode per half-wave) + direct tp load
// -----------------------------------------------------------------------------
FITQ2_DEV uint32_t Wave32SwapHalfU32(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
      static_cast<int>(x), static_cast<int>(x), 0x76543210u, 0xfedcba98u, true, false));
#elif defined(__CUDA_ARCH__)
  return __shfl_xor_sync(0xFFFFFFFFu, x, 16);
#else
  return x;
#endif
}

template <int CID, int RM>
FITQ2_DEV void RunMoeWmmaSwapKloop(
    const uint32_t* __restrict__ trellis,
    const uint8_t* __restrict__ plain8,
    fitq2_rt::Fitq2TileOrder tile_order,
    int32_t code_id,
    int32_t words_u32,
    int tn0, int tn1, int tn_count, int tk_count, int bk_count, int K,
    const CenteredF16Offsets& offs,
    uint32_t (&xs)[2][32][18],
    int rows, const int32_t* __restrict__ group_slots, int g0,
    const uint16_t* __restrict__ x_rot_f16, int total_slots,
    int lane, int lane16, int parity,
    float (&acc)[RM][2][8]) {
  const bool raw_plain8 = (code_id == fitq2::CODE_PLAIN8 && plain8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t x_rsrc =
      MakeBufRsrc(x_rot_f16, static_cast<uint32_t>(static_cast<size_t>(total_slots) * static_cast<size_t>(K) * sizeof(uint16_t)));
#else
  (void)total_slots;
#endif
  const int tid = static_cast<int>(threadIdx.x);
  const int lr = tid >> 2;
  const int lc4 = tid & 3;
  const int my_load_slot = (lr < rows) ? group_slots[g0 + lr] : -1;

  auto fetch_stage = [&](int bk_idx, uint32_t (&w)[4]) {
    w[0] = w[1] = w[2] = w[3] = 0u;
    if (my_load_slot >= 0) {
      const size_t x_elems = static_cast<size_t>(my_load_slot) * static_cast<size_t>(K)
                           + static_cast<size_t>(bk_idx * 32 + lc4 * 8);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
      const U32x4Pod q = LoadMallB128(x_rsrc, static_cast<uint32_t>(x_elems * sizeof(uint16_t)), 0u);
      w[0] = q.x; w[1] = q.y; w[2] = q.z; w[3] = q.w;
#else
      std::memcpy(w, x_rot_f16 + x_elems, 16);
#endif
    }
  };
  auto store_stage = [&](int buf, const uint32_t (&w)[4]) {
    xs[buf][lr][lc4 * 4 + 0] = w[0];
    xs[buf][lr][lc4 * 4 + 1] = w[1];
    xs[buf][lr][lc4 * 4 + 2] = w[2];
    xs[buf][lr][lc4 * 4 + 3] = w[3];
  };

  {
    uint32_t init_w[4];
    fetch_stage(0, init_w);
    store_stage(0, init_w);
    Fitq2SyncThreads();
  }

  const int tn_mine = parity ? tn1 : tn0;
  for (int bk = 0; bk < bk_count; ++bk) {
    const int cur = bk & 1;
    const int nxt = cur ^ 1;
    uint32_t nxt_w[4];
    if (bk + 1 < bk_count) fetch_stage(bk + 1, nxt_w);

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int tk = 2 * bk + sub;
      const int u32_off = sub * 8;
      uint32_t af[RM][8];
      #pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        const int row = rm * 16 + lane16;
        #pragma unroll
        for (int p = 0; p < 8; ++p) af[rm][p] = xs[cur][row][u32_off + p];
      }

      uint32_t a[4];
      if (raw_plain8) {
        LoadPlain8Row16Slc(
            plain8 + static_cast<size_t>(16 * tn_mine + lane16) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk), a);
      } else {
        const uint32_t* tp = ResolveFitq2Tile(trellis, tk, tn_mine, tk_count, tn_count, words_u32, tile_order);
        Fitq2DecodeRowCt<CID>(tp, code_id, lane16, a);
      }
      uint32_t bf_mine[8];
      #pragma unroll
      for (int i = 0; i < 4; ++i) UnpackU8x4ToCenteredF16x2(a[i], offs, bf_mine[2 * i], bf_mine[2 * i + 1]);

#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
      uint32_t bf_other[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) bf_other[i] = Wave32SwapHalfU32(bf_mine[i]);
      #pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        Wave32WmmaF16Step(af[rm], parity ? bf_other : bf_mine, acc[rm][0], lane);
        Wave32WmmaF16Step(af[rm], parity ? bf_mine : bf_other, acc[rm][1], lane);
      }
#else
      (void)bf_mine;
      uint32_t a0[4], a1[4], bf0[8], bf1[8];
      if (raw_plain8) {
        LoadPlain8Row16Slc(plain8 + static_cast<size_t>(16 * tn0 + lane16) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk), a0);
        LoadPlain8Row16Slc(plain8 + static_cast<size_t>(16 * tn1 + lane16) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk), a1);
      } else {
        Fitq2DecodeRowCt<CID>(ResolveFitq2Tile(trellis, tk, tn0, tk_count, tn_count, words_u32, tile_order), code_id, lane16, a0);
        Fitq2DecodeRowCt<CID>(ResolveFitq2Tile(trellis, tk, tn1, tk_count, tn_count, words_u32, tile_order), code_id, lane16, a1);
      }
      for (int i = 0; i < 4; ++i) {
        UnpackU8x4ToCenteredF16x2(a0[i], offs, bf0[2 * i], bf0[2 * i + 1]);
        UnpackU8x4ToCenteredF16x2(a1[i], offs, bf1[2 * i], bf1[2 * i + 1]);
      }
      for (int rm = 0; rm < RM; ++rm) {
        Wave32WmmaF16Step(af[rm], bf0, acc[rm][0], lane);
        Wave32WmmaF16Step(af[rm], bf1, acc[rm][1], lane);
      }
#endif
    }
    if (bk + 1 < bk_count) {
      store_stage(nxt, nxt_w);
      Fitq2SyncThreads();
    }
  }
}

template <bool StepW2, int Prof, int OutMode = 0>
__global__ void __launch_bounds__(128) fitq2_k_moe_wmma_fused_a16(
    const fitq2_mod::Fitq2ExpertPairView* __restrict__ experts,
    const int32_t* __restrict__ group_offs,
    const int32_t* __restrict__ group_slots,
    const int32_t* __restrict__ work,
    const uint16_t* __restrict__ x_rot_f16,
    void* __restrict__ y_out,
    int K, int N, int total_slots, int num_experts) {
  const int num_wtiles = Fitq2UniformI32(work[1]);
  const int wt = static_cast<int>(blockIdx.y);
  if (wt >= num_wtiles) return;

  const int32_t* wtile_pairs = work + 4 + num_experts;
  const int exp_id = Fitq2UniformI32(wtile_pairs[2 * wt + 0]);
  const int g0 = Fitq2UniformI32(wtile_pairs[2 * wt + 1]);
  const int end = Fitq2UniformI32(group_offs[exp_id + 1]);
  const int rows = (end - g0 < 32) ? (end - g0) : 32;
  if (rows <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int parity = (lane >> 4) & 1;

  const int tn0 = static_cast<int>(blockIdx.x) * 8 + wave * 2;
  const int tn1 = tn0 + 1;
  const int tn_count = N / 16;
  const int tk_count = K / 16;
  const int bk_count = K / 32;

  const fitq2_mod::Fitq2MatrixView& mat = StepW2 ? experts[exp_id].w2 : experts[exp_id].w1;
  const int32_t code_id = Fitq2UniformI32(mat.code_id);
  const int32_t words_u32 = Fitq2UniformI32(mat.words_u32);
  const int32_t centre_x2 = Fitq2UniformI32(mat.centre_x2);
  const float unit = mat.unit;
  const auto tile_order = mat.tile_order;
  const uint32_t* trellis = Fitq2UniformPtr(mat.trellis_u32);
  const uint8_t* plain8 = Fitq2UniformPtr(mat.plain8_u8);
  const float* srow = Fitq2UniformPtr(mat.fitq_srow);
  const uint16_t* svh = Fitq2UniformPtr(mat.svh_f16);
  const uint16_t* w2_suh = (!StepW2 && OutMode == 1) ? Fitq2UniformPtr(experts[exp_id].w2.suh_f16) : nullptr;
  const CenteredF16Offsets offs = MakeCenteredF16Offsets(centre_x2);

  union alignas(16) MoeWmmaSmem {
    uint32_t xs[2][32][18];
    float fw[16][132];
  };
  __shared__ MoeWmmaSmem smem;

  const int col0 = 16 * tn0 + lane16;
  const int col1 = 16 * tn1 + lane16;
  const float scale0 = unit * srow[col0];
  const float scale1 = unit * srow[col1];
  const int wg_col0 = wave * 32 + lane16;
  const int wg_col1 = wg_col0 + 16;

  auto write_strip = [&](int r_off, int r_lim, const float (&c0)[8], const float (&c1)[8]) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int lr_w = 2 * j + parity;
      if (lr_w < r_lim) {
        smem.fw[lr_w][wg_col0] = c0[j] * scale0;
        smem.fw[lr_w][wg_col1] = c1[j] * scale1;
      }
    }
    __syncthreads();
    for (int r = wave; r < r_lim; r += 4) {
      const int col0 = static_cast<int>(blockIdx.x) * 128 + lane * 4;
      float v[4] = {
          smem.fw[r][lane * 4 + 0], smem.fw[r][lane * 4 + 1],
          smem.fw[r][lane * 4 + 2], smem.fw[r][lane * 4 + 3]};
      Wave32Wht128(v, lane);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float sv = svh ? fitq2_rt::Fp16BitsToF32(svh[col0 + j]) : 1.0f;
        float val = v[j] * (kFitq2HadNorm128 * sv);
        if constexpr (!StepW2) {
          val = NemoClampedRelu2(val);
          if constexpr (OutMode == 1) {
            const float su = w2_suh ? fitq2_rt::Fp16BitsToF32(w2_suh[col0 + j]) : 1.0f;
            val *= su;
          }
        }
        v[j] = val;
      }
      const int out_slot = group_slots[g0 + r_off + r];
      if constexpr (!StepW2 && OutMode == 1) {
        Wave32Wht128(v, lane);
        uint16_t* xh_out = reinterpret_cast<uint16_t*>(y_out) + static_cast<size_t>(out_slot) * static_cast<size_t>(N) + col0;
        uint2 pk;
        const uint16_t h0 = fitq2_rt::F32ToFp16Bits(v[0] * kFitq2HadNorm128);
        const uint16_t h1 = fitq2_rt::F32ToFp16Bits(v[1] * kFitq2HadNorm128);
        const uint16_t h2 = fitq2_rt::F32ToFp16Bits(v[2] * kFitq2HadNorm128);
        const uint16_t h3 = fitq2_rt::F32ToFp16Bits(v[3] * kFitq2HadNorm128);
        pk.x = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        pk.y = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
        *reinterpret_cast<uint2*>(xh_out) = pk;
      } else {
        float4* dst = reinterpret_cast<float4*>(
            reinterpret_cast<float*>(y_out) + static_cast<size_t>(out_slot) * static_cast<size_t>(N) + col0);
        *dst = make_float4(v[0], v[1], v[2], v[3]);
      }
    }
  };

  if (rows <= 16) {
    float acc[1][2][8] = {};
    DispatchByMoeProfile<Prof>(code_id, [&](auto tag) {
      RunMoeWmmaSwapKloop<decltype(tag)::value, 1>(
          trellis, plain8, tile_order, code_id, words_u32, tn0, tn1, tn_count, tk_count, bk_count, K,
          offs, smem.xs, rows, group_slots, g0, x_rot_f16, total_slots, lane, lane16, parity, acc);
    });
    __syncthreads();
    write_strip(0, rows, acc[0][0], acc[0][1]);
  } else {
    float acc[2][2][8] = {};
    DispatchByMoeProfile<Prof>(code_id, [&](auto tag) {
      RunMoeWmmaSwapKloop<decltype(tag)::value, 2>(
          trellis, plain8, tile_order, code_id, words_u32, tn0, tn1, tn_count, tk_count, bk_count, K,
          offs, smem.xs, rows, group_slots, g0, x_rot_f16, total_slots, lane, lane16, parity, acc);
    });
    __syncthreads();
    write_strip(0, 16, acc[0][0], acc[0][1]);
    __syncthreads();
    write_strip(16, rows - 16, acc[1][0], acc[1][1]);
  }
}

// -----------------------------------------------------------------------------
// MoE Zero-Spill A8 GEMV & WMMA Kernels (no tile_w[64] stack array!)
// -----------------------------------------------------------------------------
template <bool StepW2, int Prof>
__global__ void __launch_bounds__(128) fitq2_k_moe_gemv_a8(
    const fitq2_mod::Fitq2ExpertPairView* __restrict__ experts,
    const int* __restrict__ expert_ids,
    const int8_t* __restrict__ x_rot_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum16,
    float* __restrict__ y_rot,
    int K, int N) {
  const int tn = static_cast<int>(blockIdx.x);
  const int slot = static_cast<int>(blockIdx.y);
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int exp_id = Fitq2UniformI32(expert_ids[slot]);
  const fitq2_mod::Fitq2MatrixView& mat = StepW2 ? experts[exp_id].w2 : experts[exp_id].w1;

  const int tk_count = K / 16;
  const int tn_count = N / 16;
  const int blk_count = K / 128;
  const int f_base = wave * 4;
  const int32_t code_id = Fitq2UniformI32(mat.code_id);
  const int32_t words_u32 = Fitq2UniformI32(mat.words_u32);
  const int32_t centre_x2 = Fitq2UniformI32(mat.centre_x2);
  const float unit = mat.unit;
  const auto tile_order = mat.tile_order;
  const uint32_t* trellis = Fitq2UniformPtr(mat.trellis_u32);
  const uint8_t* plain8 = Fitq2UniformPtr(mat.plain8_u8);
  const float* srow = Fitq2UniformPtr(mat.fitq_srow);
  const bool raw_plain8 = (code_id == fitq2::CODE_PLAIN8 && plain8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);
  const int8_t* x_row = Fitq2UniformPtr(x_rot_i8 + static_cast<size_t>(slot) * static_cast<size_t>(K));

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t x_rsrc = MakeBufRsrc(x_row, static_cast<uint32_t>(K));
#endif

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  auto run_a8 = [&](auto cid_tag) {
    constexpr int CID = decltype(cid_tag)::value;
    for (int tk = lane; tk < tk_count; tk += 32) {
      const uint32_t* tp = raw_plain8 ? nullptr
          : ResolveFitq2Tile(trellis, tk, tn, tk_count, tn_count, words_u32, tile_order);
      uint32_t xq[4];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
      const U32x4Pod qx = LoadMallB128(x_rsrc, static_cast<uint32_t>(16 * tk), 0u);
      xq[0] = qx.x; xq[1] = qx.y; xq[2] = qx.z; xq[3] = qx.w;
#else
      std::memcpy(xq, x_row + 16 * tk, 16);
#endif
      const float half_sx = 0.5f * x_scale[static_cast<size_t>(slot) * static_cast<size_t>(blk_count) + static_cast<size_t>(tk >> 3)];
      const int32_t s16 = x_sum16[static_cast<size_t>(slot) * static_cast<size_t>(tk_count) + static_cast<size_t>(tk)];

      auto step_row = [&](int r) {
        const int f = f_base + r;
        uint32_t a[4];
        if (raw_plain8) {
          LoadPlain8Row16Slc(plain8 + static_cast<size_t>(16 * tn + f) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk), a);
        } else {
          Fitq2DecodeRowCt<CID>(tp, code_id, f, a);
        }
        int32_t idot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) idot = Sudot4I8U8(xq[i], a[i], idot);
        const int32_t centered_x2 = 2 * idot - centre_x2 * s16;
        acc[r] = fmaf(static_cast<float>(centered_x2), half_sx, acc[r]);
      };
      if constexpr (CID == 0) {
#if defined(__clang__)
        #pragma clang loop unroll(disable)
#endif
        for (int r = 0; r < 4; ++r) step_row(r);
      } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) step_row(r);
      }
    }
  };

  if constexpr (Prof == fitq2_mod::kFitq2MoeProfileTier8) {
    run_a8(std::integral_constant<int, 0>{});
  } else {
    DispatchByMoeProfile<Prof>(code_id, [&](auto tag) { run_a8(tag); });
  }

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int n = 16 * tn + f_base + r;
    const float total = Wave32SumDpp(acc[r]);
    if (lane == 0) {
      y_rot[static_cast<size_t>(slot) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
          total * (unit * srow[n]);
    }
  }
}

template <bool StepW2, int Prof>
__global__ void __launch_bounds__(128) fitq2_k_moe_wmma_a8(
    const fitq2_mod::Fitq2ExpertPairView* __restrict__ experts,
    const int32_t* __restrict__ group_offs,
    const int32_t* __restrict__ group_slots,
    const int8_t* __restrict__ x_rot_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum128,
    float* __restrict__ y_rot,
    int K, int N, int total_slots) {
  const int exp_id = static_cast<int>(blockIdx.y);
  const int begin = Fitq2UniformI32(group_offs[exp_id]);
  const int end = Fitq2UniformI32(group_offs[exp_id + 1]);
  if (begin >= end) return;

  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int lane16 = lane & 15;
  const int parity = (lane >> 4) & 1;

  const int tn = static_cast<int>(blockIdx.x) * 4 + wave;
  const int tn_count = N / 16;
  if (tn >= tn_count) return;

  const fitq2_mod::Fitq2MatrixView& mat = StepW2 ? experts[exp_id].w2 : experts[exp_id].w1;
  const int tk_count = K / 16;
  const int blk_count = K / 128;
  const int32_t code_id = Fitq2UniformI32(mat.code_id);
  const int32_t words_u32 = Fitq2UniformI32(mat.words_u32);
  const int32_t centre_x2 = Fitq2UniformI32(mat.centre_x2);
  const float unit = mat.unit;
  const auto tile_order = mat.tile_order;
  const uint32_t* trellis = Fitq2UniformPtr(mat.trellis_u32);
  const uint8_t* plain8 = Fitq2UniformPtr(mat.plain8_u8);
  const float* srow = Fitq2UniformPtr(mat.fitq_srow);
  const bool raw_plain8 = (code_id == fitq2::CODE_PLAIN8 && plain8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t x_rsrc =
      MakeBufRsrc(x_rot_i8, static_cast<uint32_t>(static_cast<size_t>(total_slots) * static_cast<size_t>(K)));
#else
  (void)total_slots;
#endif

  const int col = 16 * tn + lane16;
  const float col_scale = unit * srow[col];

  for (int g0 = begin; g0 < end; g0 += 16) {
    float acc_f32[8] = {};
    const int my_idx = g0 + lane16;
    const int my_slot = (my_idx < end) ? group_slots[my_idx] : -1;

    auto run_wmma_a8 = [&](auto cid_tag) {
      constexpr int CID = decltype(cid_tag)::value;
      for (int blk = 0; blk < blk_count; ++blk) {
        int32_t acc_i32[8] = {};
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
          const int tk = blk * 8 + sub;
          uint32_t bf_u8x16[4];
          if (raw_plain8) {
            LoadPlain8Row16Slc(plain8 + static_cast<size_t>(col) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk), bf_u8x16);
          } else {
            const uint32_t* tp = Fitq2UniformPtr(
                ResolveFitq2Tile(trellis, tk, tn, tk_count, tn_count, words_u32, tile_order));
            Fitq2DecodeRowCt<CID>(tp, code_id, lane16, bf_u8x16);
          }

          uint32_t af_i8x16[4] = {};
          if (my_slot >= 0) {
            const size_t x_off = static_cast<size_t>(my_slot) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
            const U32x4Pod qx = LoadMallB128(x_rsrc, static_cast<uint32_t>(x_off), 0u);
            af_i8x16[0] = qx.x; af_i8x16[1] = qx.y; af_i8x16[2] = qx.z; af_i8x16[3] = qx.w;
#else
            std::memcpy(af_i8x16, x_rot_i8 + x_off, 16);
#endif
          }
          Wave32WmmaIu8Step(af_i8x16, bf_u8x16, acc_i32, lane);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int g_row = g0 + 2 * j + parity;
          if (g_row < end) {
            const int out_slot = group_slots[g_row];
            const size_t b_idx = static_cast<size_t>(out_slot) * static_cast<size_t>(blk_count) + static_cast<size_t>(blk);
            const float half_sx = 0.5f * x_scale[b_idx];
            const int32_t s128 = x_sum128[b_idx];
            const int32_t centered_x2 = 2 * acc_i32[j] - centre_x2 * s128;
            acc_f32[j] = fmaf(static_cast<float>(centered_x2), half_sx, acc_f32[j]);
          }
        }
      }
    };

    DispatchByMoeProfile<Prof>(code_id, [&](auto tag) { run_wmma_a8(tag); });

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int g_row = g0 + 2 * j + parity;
      if (g_row < end) {
        const int out_slot = group_slots[g_row];
        y_rot[static_cast<size_t>(out_slot) * static_cast<size_t>(N) + static_cast<size_t>(col)] =
            acc_f32[j] * col_scale;
      }
    }
  }
}

}  // namespace crucible::fitq2_kernels

namespace crucible::fitq2_mod {

namespace {

inline int ResolveMoeWmmaMinM(Fitq2Mode mode) noexcept {
  static const int env_override = []() {
    const char* s = std::getenv("CRUCIBLE_FITQ2_MOE_WMMA_MIN_M");
    if (s && *s) {
      const int v = std::atoi(s);
      if (v >= 2) return v;
    }
    return 0;
  }();
  if (env_override > 0) return env_override;
  return (mode == Fitq2Mode::kA16) ? 2 : 12;
}

template <int MaxM>
void LaunchLinearGemvA16ByCode(
    const Fitq2MatrixView& mat, const uint16_t* x_rot_f16, float* y_rot,
    int M, int K, int N, dim3 grid, Fitq2GpuStream st) {
  auto go = [&](auto cid_tag) {
    constexpr int CID = decltype(cid_tag)::value;
    fitq2_kernels::fitq2_k_gemv_a16<MaxM, CID><<<grid, 128, 0, st>>>(
        mat.trellis_u32, mat.plain8_u8, x_rot_f16, mat.fitq_srow, y_rot,
        M, K, N, mat.code_id, mat.words_u32, mat.centre_x2, mat.unit, mat.tile_order);
  };
  switch (mat.code_id) {
    case fitq2::CODE_FQ0P5:  go(std::integral_constant<int, fitq2::CODE_FQ0P5>{});  return;
    case fitq2::CODE_FQ0P75: go(std::integral_constant<int, fitq2::CODE_FQ0P75>{}); return;
    case fitq2::CODE_FQ1:    go(std::integral_constant<int, fitq2::CODE_FQ1>{});    return;
    case fitq2::CODE_FQ1P25: go(std::integral_constant<int, fitq2::CODE_FQ1P25>{}); return;
    case fitq2::CODE_FQ1P5:  go(std::integral_constant<int, fitq2::CODE_FQ1P5>{});  return;
    case fitq2::CODE_FQ1P75: go(std::integral_constant<int, fitq2::CODE_FQ1P75>{}); return;
    case fitq2::CODE_FQ2:    go(std::integral_constant<int, fitq2::CODE_FQ2>{});    return;
    case fitq2::CODE_FQ2P5:  go(std::integral_constant<int, fitq2::CODE_FQ2P5>{});  return;
    case fitq2::CODE_FQ3:    go(std::integral_constant<int, fitq2::CODE_FQ3>{});    return;
    case fitq2::CODE_FQ3P5:  go(std::integral_constant<int, fitq2::CODE_FQ3P5>{});  return;
    case fitq2::CODE_FQ4:    go(std::integral_constant<int, fitq2::CODE_FQ4>{});    return;
    case fitq2::CODE_FQ4P5:  go(std::integral_constant<int, fitq2::CODE_FQ4P5>{});  return;
    case fitq2::CODE_FQ5:    go(std::integral_constant<int, fitq2::CODE_FQ5>{});    return;
    case fitq2::CODE_FQ5P5:  go(std::integral_constant<int, fitq2::CODE_FQ5P5>{});  return;
    case fitq2::CODE_FQ6:    go(std::integral_constant<int, fitq2::CODE_FQ6>{});    return;
    case fitq2::CODE_PLAIN8: go(std::integral_constant<int, fitq2::CODE_PLAIN8>{}); return;
    default:                 return;
  }
}

template <int MaxM>
void LaunchLinearGemvA8ByCode(
    const Fitq2MatrixView& mat, const Fitq2WorkspaceView& ws,
    int M, int K, int N, dim3 grid, Fitq2GpuStream st) {
  auto go = [&](auto cid_tag) {
    constexpr int CID = decltype(cid_tag)::value;
    fitq2_kernels::fitq2_k_gemv_a8<MaxM, CID><<<grid, 128, 0, st>>>(
        mat.trellis_u32, mat.plain8_u8, ws.x_rot_i8, ws.x_scale, ws.x_sum16,
        mat.fitq_srow, ws.y_rot,
        M, K, N, mat.code_id, mat.words_u32, mat.centre_x2, mat.unit, mat.tile_order);
  };
  switch (mat.code_id) {
    case fitq2::CODE_FQ0P5:  go(std::integral_constant<int, fitq2::CODE_FQ0P5>{});  return;
    case fitq2::CODE_FQ0P75: go(std::integral_constant<int, fitq2::CODE_FQ0P75>{}); return;
    case fitq2::CODE_FQ1:    go(std::integral_constant<int, fitq2::CODE_FQ1>{});    return;
    case fitq2::CODE_FQ1P25: go(std::integral_constant<int, fitq2::CODE_FQ1P25>{}); return;
    case fitq2::CODE_FQ1P5:  go(std::integral_constant<int, fitq2::CODE_FQ1P5>{});  return;
    case fitq2::CODE_FQ1P75: go(std::integral_constant<int, fitq2::CODE_FQ1P75>{}); return;
    case fitq2::CODE_FQ2:    go(std::integral_constant<int, fitq2::CODE_FQ2>{});    return;
    case fitq2::CODE_FQ2P5:  go(std::integral_constant<int, fitq2::CODE_FQ2P5>{});  return;
    case fitq2::CODE_FQ3:    go(std::integral_constant<int, fitq2::CODE_FQ3>{});    return;
    case fitq2::CODE_FQ3P5:  go(std::integral_constant<int, fitq2::CODE_FQ3P5>{});  return;
    case fitq2::CODE_FQ4:    go(std::integral_constant<int, fitq2::CODE_FQ4>{});    return;
    case fitq2::CODE_FQ4P5:  go(std::integral_constant<int, fitq2::CODE_FQ4P5>{});  return;
    case fitq2::CODE_FQ5:    go(std::integral_constant<int, fitq2::CODE_FQ5>{});    return;
    case fitq2::CODE_FQ5P5:  go(std::integral_constant<int, fitq2::CODE_FQ5P5>{});  return;
    case fitq2::CODE_FQ6:    go(std::integral_constant<int, fitq2::CODE_FQ6>{});    return;
    case fitq2::CODE_PLAIN8: go(std::integral_constant<int, fitq2::CODE_PLAIN8>{}); return;
    default:                 return;
  }
}

template <int RM>
void LaunchLinearWmmaA16ByCode(
    const Fitq2MatrixView& mat, const uint16_t* x_rot_f16, float* y_rot,
    int M, int K, int N, dim3 grid, Fitq2GpuStream st) {
  auto go = [&](auto cid_tag) {
    constexpr int CID = decltype(cid_tag)::value;
    fitq2_kernels::fitq2_k_wmma_a16<RM, CID><<<grid, 128, 0, st>>>(
        mat.trellis_u32, mat.plain8_u8, x_rot_f16, mat.fitq_srow, y_rot,
        M, K, N, mat.code_id, mat.words_u32, mat.centre_x2, mat.unit, mat.tile_order);
  };
  switch (mat.code_id) {
    case fitq2::CODE_FQ0P5:  go(std::integral_constant<int, fitq2::CODE_FQ0P5>{});  return;
    case fitq2::CODE_FQ0P75: go(std::integral_constant<int, fitq2::CODE_FQ0P75>{}); return;
    case fitq2::CODE_FQ1:    go(std::integral_constant<int, fitq2::CODE_FQ1>{});    return;
    case fitq2::CODE_FQ1P25: go(std::integral_constant<int, fitq2::CODE_FQ1P25>{}); return;
    case fitq2::CODE_FQ1P5:  go(std::integral_constant<int, fitq2::CODE_FQ1P5>{});  return;
    case fitq2::CODE_FQ1P75: go(std::integral_constant<int, fitq2::CODE_FQ1P75>{}); return;
    case fitq2::CODE_FQ2:    go(std::integral_constant<int, fitq2::CODE_FQ2>{});    return;
    case fitq2::CODE_FQ2P5:  go(std::integral_constant<int, fitq2::CODE_FQ2P5>{});  return;
    case fitq2::CODE_FQ3:    go(std::integral_constant<int, fitq2::CODE_FQ3>{});    return;
    case fitq2::CODE_FQ3P5:  go(std::integral_constant<int, fitq2::CODE_FQ3P5>{});  return;
    case fitq2::CODE_FQ4:    go(std::integral_constant<int, fitq2::CODE_FQ4>{});    return;
    case fitq2::CODE_FQ4P5:  go(std::integral_constant<int, fitq2::CODE_FQ4P5>{});  return;
    case fitq2::CODE_FQ5:    go(std::integral_constant<int, fitq2::CODE_FQ5>{});    return;
    case fitq2::CODE_FQ5P5:  go(std::integral_constant<int, fitq2::CODE_FQ5P5>{});  return;
    case fitq2::CODE_FQ6:    go(std::integral_constant<int, fitq2::CODE_FQ6>{});    return;
    case fitq2::CODE_PLAIN8: go(std::integral_constant<int, fitq2::CODE_PLAIN8>{}); return;
    default:                 return;
  }
}

template <int RM>
void LaunchLinearWmmaA8ByCode(
    const Fitq2MatrixView& mat, const Fitq2WorkspaceView& ws,
    int M, int K, int N, dim3 grid, Fitq2GpuStream st) {
  auto go = [&](auto cid_tag) {
    constexpr int CID = decltype(cid_tag)::value;
    fitq2_kernels::fitq2_k_wmma_a8<RM, CID><<<grid, 128, 0, st>>>(
        mat.trellis_u32, mat.plain8_u8, ws.x_rot_i8, ws.x_scale, ws.x_sum128,
        mat.fitq_srow, ws.y_rot,
        M, K, N, mat.code_id, mat.words_u32, mat.centre_x2, mat.unit, mat.tile_order);
  };
  switch (mat.code_id) {
    case fitq2::CODE_FQ0P5:  go(std::integral_constant<int, fitq2::CODE_FQ0P5>{});  return;
    case fitq2::CODE_FQ0P75: go(std::integral_constant<int, fitq2::CODE_FQ0P75>{}); return;
    case fitq2::CODE_FQ1:    go(std::integral_constant<int, fitq2::CODE_FQ1>{});    return;
    case fitq2::CODE_FQ1P25: go(std::integral_constant<int, fitq2::CODE_FQ1P25>{}); return;
    case fitq2::CODE_FQ1P5:  go(std::integral_constant<int, fitq2::CODE_FQ1P5>{});  return;
    case fitq2::CODE_FQ1P75: go(std::integral_constant<int, fitq2::CODE_FQ1P75>{}); return;
    case fitq2::CODE_FQ2:    go(std::integral_constant<int, fitq2::CODE_FQ2>{});    return;
    case fitq2::CODE_FQ2P5:  go(std::integral_constant<int, fitq2::CODE_FQ2P5>{});  return;
    case fitq2::CODE_FQ3:    go(std::integral_constant<int, fitq2::CODE_FQ3>{});    return;
    case fitq2::CODE_FQ3P5:  go(std::integral_constant<int, fitq2::CODE_FQ3P5>{});  return;
    case fitq2::CODE_FQ4:    go(std::integral_constant<int, fitq2::CODE_FQ4>{});    return;
    case fitq2::CODE_FQ4P5:  go(std::integral_constant<int, fitq2::CODE_FQ4P5>{});  return;
    case fitq2::CODE_FQ5:    go(std::integral_constant<int, fitq2::CODE_FQ5>{});    return;
    case fitq2::CODE_FQ5P5:  go(std::integral_constant<int, fitq2::CODE_FQ5P5>{});  return;
    case fitq2::CODE_FQ6:    go(std::integral_constant<int, fitq2::CODE_FQ6>{});    return;
    case fitq2::CODE_PLAIN8: go(std::integral_constant<int, fitq2::CODE_PLAIN8>{}); return;
    default:                 return;
  }
}

template <bool StepW2, int Prof>
void LaunchMoeA16Profile(
    const Fitq2ExpertGroupView& group, const int* d_expert_ids,
    const uint16_t* x_rot_in, void* y_final_out,
    int m_tokens, int slots, int K, int N, int wmma_min_m,
    bool has_csr, bool fused_wmma_out, bool chained_w2_xh, Fitq2GpuStream st) {
  if (fused_wmma_out) {
    const int max_wtiles = (slots / 32) + std::min(slots, group.num_experts);
    if (!StepW2 && chained_w2_xh) {
      fitq2_kernels::fitq2_k_moe_wmma_fused_a16<StepW2, Prof, 1><<<dim3(N / 128, max_wtiles), 128, 0, st>>>(
          group.dev_experts, group.scratch_group_offs, group.scratch_group_slots, group.scratch_work,
          x_rot_in, y_final_out, K, N, slots, group.num_experts);
    } else {
      fitq2_kernels::fitq2_k_moe_wmma_fused_a16<StepW2, Prof, 0><<<dim3(N / 128, max_wtiles), 128, 0, st>>>(
          group.dev_experts, group.scratch_group_offs, group.scratch_group_slots, group.scratch_work,
          x_rot_in, y_final_out, K, N, slots, group.num_experts);
    }
  } else if (m_tokens >= 2 && has_csr) {
    const int max_active = std::min(slots, group.num_experts);
    fitq2_kernels::fitq2_k_moe_dedup_a16<StepW2, Prof><<<dim3(N / 16, max_active), 128, 0, st>>>(
        group.dev_experts, group.scratch_group_offs, group.scratch_group_slots, group.scratch_work,
        x_rot_in, group.scratch_yrot, K, N, slots);
  } else {
    fitq2_kernels::fitq2_k_moe_gemv_a16<StepW2, Prof><<<dim3(N / 16, slots), 128, 0, st>>>(
        group.dev_experts, d_expert_ids, x_rot_in, group.scratch_yrot, K, N);
  }
}

template <bool StepW2, int Prof>
void LaunchMoeA8Profile(
    const Fitq2ExpertGroupView& group, const int* d_expert_ids,
    int m_tokens, int slots, int K, int N, int wmma_min_m,
    bool has_csr, Fitq2GpuStream st) {
  if (m_tokens >= wmma_min_m && has_csr) {
    fitq2_kernels::fitq2_k_moe_wmma_a8<StepW2, Prof><<<dim3((N / 16 + 3) / 4, group.num_experts), 128, 0, st>>>(
        group.dev_experts, group.scratch_group_offs, group.scratch_group_slots,
        group.scratch_xq, group.scratch_xscale, group.scratch_xsum128, group.scratch_yrot, K, N, slots);
  } else {
    fitq2_kernels::fitq2_k_moe_gemv_a8<StepW2, Prof><<<dim3(N / 16, slots), 128, 0, st>>>(
        group.dev_experts, d_expert_ids,
        group.scratch_xq, group.scratch_xscale, group.scratch_xsum16, group.scratch_yrot, K, N);
  }
}

template <bool StepW2>
void DispatchMoeStepByProfile(
    const Fitq2ExpertGroupView& group, const int* d_expert_ids,
    const uint16_t* x_rot_in, void* y_final_out,
    int m_tokens, int slots, int K, int N, int wmma_min_m,
    bool has_csr, bool fused_wmma_out, bool chained_w2_xh, Fitq2GpuStream st) {
  if (group.mode == Fitq2Mode::kA16) {
    switch (group.code_profile) {
      case kFitq2MoeProfileHi4:  LaunchMoeA16Profile<StepW2, kFitq2MoeProfileHi4>(group, d_expert_ids, x_rot_in, y_final_out, m_tokens, slots, K, N, wmma_min_m, has_csr, fused_wmma_out, chained_w2_xh, st); return;
      case kFitq2MoeProfileLo4:  LaunchMoeA16Profile<StepW2, kFitq2MoeProfileLo4>(group, d_expert_ids, x_rot_in, y_final_out, m_tokens, slots, K, N, wmma_min_m, has_csr, fused_wmma_out, chained_w2_xh, st); return;
      default:                   LaunchMoeA16Profile<StepW2, kFitq2MoeProfileTier8>(group, d_expert_ids, x_rot_in, y_final_out, m_tokens, slots, K, N, wmma_min_m, has_csr, fused_wmma_out, chained_w2_xh, st); return;
    }
  } else {
    switch (group.code_profile) {
      case kFitq2MoeProfileHi4:  LaunchMoeA8Profile<StepW2, kFitq2MoeProfileHi4>(group, d_expert_ids, m_tokens, slots, K, N, wmma_min_m, has_csr, st); return;
      case kFitq2MoeProfileLo4:  LaunchMoeA8Profile<StepW2, kFitq2MoeProfileLo4>(group, d_expert_ids, m_tokens, slots, K, N, wmma_min_m, has_csr, st); return;
      default:                   LaunchMoeA8Profile<StepW2, kFitq2MoeProfileTier8>(group, d_expert_ids, m_tokens, slots, K, N, wmma_min_m, has_csr, st); return;
    }
  }
}

}  // namespace

int LaunchFitq2LinearGpu(
    const Fitq2MatrixView& mat,
    const Fitq2WorkspaceView& ws,
    const float* d_x_in,
    float* d_y_out,
    int M,
    Fitq2Mode mode,
    Fitq2Epilogue epilogue,
    bool force_wmma,
    void* raw_stream) {
  if (M <= 0) return 0;
  const Fitq2GpuStream st = reinterpret_cast<Fitq2GpuStream>(raw_stream);
  const int K = mat.in_features;
  const int N = mat.out_features;
  if (K <= 0 || N <= 0 || (K % 128) != 0 || (N % 128) != 0 || fitq2::code_index_from_id(mat.code_id) < 0) return -1;
  const bool use_wmma = force_wmma || (M > 4);

  if (mode == Fitq2Mode::kA16) {
    fitq2_kernels::fitq2_k_rht_in_a16<<<dim3(K / 128, M), 32, 0, st>>>(
        d_x_in, mat.suh_f16, ws.x_rot_f16, K);
    if (!use_wmma) {
      if (M == 1) {
        LaunchLinearGemvA16ByCode<1>(mat, ws.x_rot_f16, ws.y_rot, M, K, N, dim3(N / 16), st);
      } else {
        LaunchLinearGemvA16ByCode<4>(mat, ws.x_rot_f16, ws.y_rot, M, K, N, dim3(N / 16), st);
      }
    } else {
      constexpr int kRM = 2;
      const int grid_x = (N / 16 + 3) / 4;
      const int grid_y = (M + (16 * kRM) - 1) / (16 * kRM);
      LaunchLinearWmmaA16ByCode<kRM>(
          mat, ws.x_rot_f16, ws.y_rot, M, K, N, dim3(grid_x, grid_y), st);
    }
  } else {
    fitq2_kernels::fitq2_k_rht_in_a8<<<dim3(K / 128, M), 32, 0, st>>>(
        d_x_in, mat.suh_f16, ws.x_rot_i8, ws.x_scale, ws.x_sum16, ws.x_sum128, K);
    if (!use_wmma) {
      if (M == 1) {
        LaunchLinearGemvA8ByCode<1>(mat, ws, M, K, N, dim3(N / 16), st);
      } else {
        LaunchLinearGemvA8ByCode<4>(mat, ws, M, K, N, dim3(N / 16), st);
      }
    } else {
      constexpr int kRM = 2;
      const int grid_x = (N / 16 + 3) / 4;
      const int grid_y = (M + (16 * kRM) - 1) / (16 * kRM);
      LaunchLinearWmmaA8ByCode<kRM>(mat, ws, M, K, N, dim3(grid_x, grid_y), st);
    }
  }

  fitq2_kernels::fitq2_k_rht_out<<<dim3(N / 128, M), 32, 0, st>>>(
      ws.y_rot, mat.svh_f16, d_y_out, N, static_cast<int>(epilogue));
  return FITQ2_GET_LAST_ERR();
}

int LaunchFitq2MoeStepGpu(
    const Fitq2ExpertGroupView& group,
    bool step_w2,
    const int* d_expert_ids,
    const float* d_in,
    float* d_out,
    int m_tokens,
    int top_k,
    void* raw_stream,
    bool chained_w2_xh,
    bool skip_csr) {
  if (m_tokens <= 0 || top_k <= 0) return 0;
  const int slots = m_tokens * top_k;
  if (group.num_experts <= 0 || group.num_experts > 512 || slots > group.max_slots) return -1;
  const Fitq2GpuStream st = reinterpret_cast<Fitq2GpuStream>(raw_stream);
  const int K = step_w2 ? group.inner_dim : group.latent_dim;
  const int N = step_w2 ? group.latent_dim : group.inner_dim;
  if (K <= 0 || N <= 0 || (K % 128) != 0 || (N % 128) != 0) return -1;

  const int wmma_min_m = ResolveMoeWmmaMinM(group.mode);
  const bool has_csr = (group.scratch_group_offs != nullptr &&
                        group.scratch_group_slots != nullptr &&
                        group.scratch_work != nullptr);
  const bool fused_wmma_out = (group.mode == Fitq2Mode::kA16 && m_tokens >= wmma_min_m && has_csr);
  if (m_tokens >= 2 && has_csr && !skip_csr) {
    fitq2_kernels::fitq2_k_moe_build_csr<<<1, 256, 0, st>>>(
        d_expert_ids, group.scratch_group_offs, group.scratch_group_slots, group.scratch_work,
        slots, group.num_experts);
  }

  const int blk_in_x = (K / 128 + 3) / 4;
  const int blk_out_x = (N / 128 + 3) / 4;

  if (!step_w2) {
    if (group.mode == Fitq2Mode::kA16) {
      fitq2_kernels::fitq2_k_moe_rht_in_a16<false><<<dim3(blk_in_x, slots), 128, 0, st>>>(
          group.dev_experts, d_expert_ids, d_in, group.scratch_xh, K, top_k);
      DispatchMoeStepByProfile<false>(
          group, d_expert_ids, group.scratch_xh, d_out, m_tokens, slots, K, N, wmma_min_m, has_csr, fused_wmma_out, chained_w2_xh, st);
    } else {
      fitq2_kernels::fitq2_k_moe_rht_in_a8<false><<<dim3(blk_in_x, slots), 128, 0, st>>>(
          group.dev_experts, d_expert_ids, d_in,
          group.scratch_xq, group.scratch_xscale, group.scratch_xsum16, group.scratch_xsum128, K, top_k);
      DispatchMoeStepByProfile<false>(
          group, d_expert_ids, nullptr, d_out, m_tokens, slots, K, N, wmma_min_m, has_csr, false, false, st);
    }
    if (!fused_wmma_out) {
      fitq2_kernels::fitq2_k_moe_rht_out<false><<<dim3(blk_out_x, slots), 128, 0, st>>>(
          group.dev_experts, d_expert_ids, group.scratch_yrot, d_out, N);
    }
  } else {
    if (group.mode == Fitq2Mode::kA16) {
      const bool read_chained_xh = fused_wmma_out && chained_w2_xh;
      const uint16_t* x_rot_in = read_chained_xh
          ? reinterpret_cast<const uint16_t*>(d_in)
          : group.scratch_xh;
      if (!read_chained_xh) {
        fitq2_kernels::fitq2_k_moe_rht_in_a16<true><<<dim3(blk_in_x, slots), 128, 0, st>>>(
            group.dev_experts, d_expert_ids, d_in, group.scratch_xh, K, top_k);
      }
      DispatchMoeStepByProfile<true>(
          group, d_expert_ids, x_rot_in, d_out, m_tokens, slots, K, N, wmma_min_m, has_csr, fused_wmma_out, chained_w2_xh, st);
    } else {
      fitq2_kernels::fitq2_k_moe_rht_in_a8<true><<<dim3(blk_in_x, slots), 128, 0, st>>>(
          group.dev_experts, d_expert_ids, d_in,
          group.scratch_xq, group.scratch_xscale, group.scratch_xsum16, group.scratch_xsum128, K, top_k);
      DispatchMoeStepByProfile<true>(
          group, d_expert_ids, nullptr, d_out, m_tokens, slots, K, N, wmma_min_m, has_csr, false, false, st);
    }
    if (!fused_wmma_out) {
      fitq2_kernels::fitq2_k_moe_rht_out<true><<<dim3(blk_out_x, slots), 128, 0, st>>>(
          group.dev_experts, d_expert_ids, group.scratch_yrot, d_out, N);
    }
  }
  return FITQ2_GET_LAST_ERR();
}

int LaunchFitq2MoeExpertsGpu(
    const Fitq2ExpertGroupView& group,
    const int* d_expert_ids,
    const float* d_down,
    float* d_mid,
    float* d_out,
    int m_tokens,
    int top_k,
    void* raw_stream) {
  const int err1 = LaunchFitq2MoeStepGpu(
      group, /*step_w2=*/false, d_expert_ids, d_down, d_mid, m_tokens, top_k, raw_stream, /*chained_w2_xh=*/true, /*skip_csr=*/false);
  if (err1 != 0) return err1;
  return LaunchFitq2MoeStepGpu(
      group, /*step_w2=*/true, d_expert_ids, d_mid, d_out, m_tokens, top_k, raw_stream, /*chained_w2_xh=*/true, /*skip_csr=*/true);
}

}  // namespace crucible::fitq2_mod

#endif  // __HIPCC__ || __CUDACC__
