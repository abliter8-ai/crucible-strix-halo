// SPDX-License-Identifier: Apache-2.0
// Crucible Rank-1 FITQ 2.0 Zero-LDS Wave32 WMMA Kernels (M >= 16, Prefill & Speculative Verify)
// for AMD RDNA 3.5 (gfx1151):
//   - A16: __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 fed by 0x6400 v_perm_b32 exact centered FP16
//   - A8:  __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 (a_signed=true, b_signed=false)
//   - Pre-Hadamard (unit * fitq_srow) FP32 scaling BEFORE 128-wide DPP WHT + svh sign flip
//   - 0 bytes LDS (lane & 15 decodes all 16 consecutive K elements of column n_local = lane & 15!)
#pragma once

#include "fitq2_gemv.h"

namespace crucible::fitq2_kernels {

#if defined(__HIPCC__) || defined(__CUDACC__)

// Portable Wave32 16x16x16 FP16 WMMA step:
//   - On gfx1151: single hardware `v_wmma_f32_16x16x16_f16` instruction (`1024` ops/clk/CU).
//   - On CUDA (B200 verification): warp-shuffle emulation matching exact Wave32 fragment layout:
//       lane16 = lane & 15, parity = (lane >> 4) & 1
//       a_words[0..7] in lane holds row `m_local = lane16`, k = 0..15 (packed f16x2)
//       b_words[0..7] in lane holds col `n_local = lane16`, k = 0..15 (packed f16x2)
//       acc[j] (j = 0..7) accumulates C[m_local = 2*j + parity, n_local = lane16].
FITQ2_DEV void Wave32WmmaF16Step(
    const uint32_t (&a_words)[8], const uint32_t (&b_words)[8], float (&acc)[8], int lane) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  (void)lane;
  AmgF16x16 af, bf;
  AmgF32x8 cf;
  __builtin_memcpy(&af, a_words, 32);
  __builtin_memcpy(&bf, b_words, 32);
  __builtin_memcpy(&cf, acc, 32);
  cf = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, cf);
  __builtin_memcpy(acc, &cf, 32);
#elif defined(__CUDA_ARCH__)
  const int parity = (lane >> 4) & 1;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int src_m_lane = 2 * j + parity;
    float sum = acc[j];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      const uint32_t aw = __shfl_sync(0xFFFFFFFFu, a_words[p], src_m_lane);
      sum = Fdot2F16(aw, b_words[p], sum);
    }
    acc[j] = sum;
  }
#else
  (void)a_words; (void)b_words; (void)acc; (void)lane;
#endif
}

// Portable Wave32 16x16x16 IU8 WMMA step (signed int8 A x unsigned uint8 B -> int32 C):
//   - On gfx1151: single hardware `v_wmma_i32_16x16x16_iu8` (`1024` ops/clk/CU, 4 VGPRs/operand).
//   - On CUDA (B200 verification): warp-shuffle emulation matching exact Wave32 fragment layout.
FITQ2_DEV void Wave32WmmaIu8Step(
    const uint32_t (&a_i8x16)[4], const uint32_t (&b_u8x16)[4], int32_t (&acc)[8], int lane) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  (void)lane;
  AmgI32x4 af, bf;
  AmgI32x8 cf;
  __builtin_memcpy(&af, a_i8x16, 16);
  __builtin_memcpy(&bf, b_u8x16, 16);
  __builtin_memcpy(&cf, acc, 32);
  cf = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, false, bf, cf, false);
  __builtin_memcpy(acc, &cf, 32);
#elif defined(__CUDA_ARCH__)
  const int parity = (lane >> 4) & 1;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int src_m_lane = 2 * j + parity;
    int32_t sum = acc[j];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t aw = __shfl_sync(0xFFFFFFFFu, a_i8x16[p], src_m_lane);
      sum = Sudot4I8U8(aw, b_u8x16[p], sum);
    }
    acc[j] = sum;
  }
#else
  (void)a_i8x16; (void)b_u8x16; (void)acc; (void)lane;
#endif
}

#if (defined(__HIPCC__) || defined(__CUDACC__)) && (defined(FITQ2_KERNEL_TU) || defined(FITQ2_ORACLE_WITH_GPU))

// Prefill & Speculative-Verify A16 WMMA Kernel (specialized on compile-time RM and CodeId):
//   - 4 waves per WG (128 threads), 0 bytes LDS, 0 uint32_t tile_w[64] stack buffer -> 0 spills!
//   - Each wave owns 1 output column tile `tn = blockIdx.x * 4 + wave` (16 cols) and `RM` row
//     tiles (`m0 = blockIdx.y * (16 * RM)`), decoding directly via SWAR pointers into bf_words[8].
template <int RM, int CID>
FITQ2_DEV void RunLinearWmmaA16(
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const uint16_t* __restrict__ x_rot_f16,
    const float* __restrict__ fitq_srow,
    float* __restrict__ y_rot,
    int M, int K, int N,
    int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  const int wave = static_cast<int>(threadIdx.x) >> 5;  // 0..3
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int lane16 = lane & 15;
  const int parity = (lane >> 4) & 1;

  const int tn = static_cast<int>(blockIdx.x) * 4 + wave;
  const int tn_count = N / 16;
  if (tn >= tn_count) return;

  const int tk_count = K / 16;
  const int m0 = static_cast<int>(blockIdx.y) * (16 * RM);
  if (m0 >= M) return;

  const CenteredF16Offsets offs = MakeCenteredF16Offsets(centre_x2);
  const int eff_cid = (CID != 0) ? CID : code_id;
  const bool raw_plain8 = (eff_cid == fitq2::CODE_PLAIN8 && plain8_u8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t x_rsrc =
      MakeBufRsrc(x_rot_f16, static_cast<uint32_t>(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t)));
#endif

  float acc[RM][8];
  #pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[rm][j] = 0.0f;
  }

  for (int tk = 0; tk < tk_count; ++tk) {
    uint32_t a[4];
    if (raw_plain8) {
      LoadPlain8Row16Slc(
          plain8_u8 + static_cast<size_t>(16 * tn + lane16) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk), a);
    } else {
      const uint32_t* tp = Fitq2UniformPtr(
          ResolveFitq2Tile(trellis_u32, tk, tn, tk_count, tn_count, words_u32, tile_order));
      Fitq2DecodeRowCt<CID>(tp, code_id, lane16, a);
    }

    uint32_t bf_words[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      UnpackU8x4ToCenteredF16x2(a[i], offs, bf_words[2 * i], bf_words[2 * i + 1]);
    }

    #pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
      const int m_row = m0 + 16 * rm + lane16;
      uint32_t af_words[8] = {};
      if (m_row < M) {
        const size_t x_off_elems = static_cast<size_t>(m_row) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        const uint32_t byte_off = static_cast<uint32_t>(x_off_elems * sizeof(uint16_t));
        const U32x4Pod lo = LoadMallB128(x_rsrc, byte_off, 0u);
        const U32x4Pod hi = LoadMallB128(x_rsrc, byte_off + 16u, 0u);
        af_words[0] = lo.x; af_words[1] = lo.y; af_words[2] = lo.z; af_words[3] = lo.w;
        af_words[4] = hi.x; af_words[5] = hi.y; af_words[6] = hi.z; af_words[7] = hi.w;
#else
        std::memcpy(af_words, x_rot_f16 + x_off_elems, 32);
#endif
      }
      Wave32WmmaF16Step(af_words, bf_words, acc[rm], lane);
    }
  }

  const int col = 16 * tn + lane16;
  const float col_scale = unit * fitq_srow[col];
  #pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int m_row = m0 + 16 * rm + 2 * j + parity;
      if (m_row < M) {
        y_rot[static_cast<size_t>(m_row) * static_cast<size_t>(N) + static_cast<size_t>(col)] =
            acc[rm][j] * col_scale;
      }
    }
  }
}

template <int RM = 2, int CID = 0>
__global__ void __launch_bounds__(128) fitq2_k_wmma_a16(
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const uint16_t* __restrict__ x_rot_f16,
    const float* __restrict__ fitq_srow,
    float* __restrict__ y_rot,
    int M, int K, int N,
    int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  RunLinearWmmaA16<RM, CID>(
      trellis_u32, plain8_u8, x_rot_f16, fitq_srow, y_rot,
      M, K, N, code_id, words_u32, centre_x2, unit, tile_order);
}

// Prefill & Speculative-Verify A8 IU8 WMMA Kernel (zero-spill, specialized on compile-time RM and CodeId):
template <int RM, int CID>
FITQ2_DEV void RunLinearWmmaA8(
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const int8_t* __restrict__ x_rot_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum128,
    const float* __restrict__ fitq_srow,
    float* __restrict__ y_rot,
    int M, int K, int N,
    int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int lane16 = lane & 15;
  const int parity = (lane >> 4) & 1;

  const int tn = static_cast<int>(blockIdx.x) * 4 + wave;
  const int tn_count = N / 16;
  if (tn >= tn_count) return;

  const int tk_count = K / 16;
  const int blk_count = K / 128;
  const int m0 = static_cast<int>(blockIdx.y) * (16 * RM);
  if (m0 >= M) return;

  const int eff_cid = (CID != 0) ? CID : code_id;
  const bool raw_plain8 = (eff_cid == fitq2::CODE_PLAIN8 && plain8_u8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  const __amdgpu_buffer_rsrc_t x_rsrc =
      MakeBufRsrc(x_rot_i8, static_cast<uint32_t>(static_cast<size_t>(M) * static_cast<size_t>(K)));
#endif

  float acc_f32[RM][8];
  #pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc_f32[rm][j] = 0.0f;
  }

  for (int blk = 0; blk < blk_count; ++blk) {
    int32_t acc_i32[RM][8];
    #pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc_i32[rm][j] = 0;
    }

    #pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
      const int tk = blk * 8 + sub;
      uint32_t bf_u8x16[4];
      if (raw_plain8) {
        LoadPlain8Row16Slc(
            plain8_u8 + static_cast<size_t>(16 * tn + lane16) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk),
            bf_u8x16);
      } else {
        const uint32_t* tp = Fitq2UniformPtr(
            ResolveFitq2Tile(trellis_u32, tk, tn, tk_count, tn_count, words_u32, tile_order));
        Fitq2DecodeRowCt<CID>(tp, code_id, lane16, bf_u8x16);
      }

      #pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        const int m_row = m0 + 16 * rm + lane16;
        uint32_t af_i8x16[4] = {};
        if (m_row < M) {
          const size_t x_off = static_cast<size_t>(m_row) * static_cast<size_t>(K) + static_cast<size_t>(16 * tk);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
          const U32x4Pod qx = LoadMallB128(x_rsrc, static_cast<uint32_t>(x_off), 0u);
          af_i8x16[0] = qx.x; af_i8x16[1] = qx.y; af_i8x16[2] = qx.z; af_i8x16[3] = qx.w;
#else
          std::memcpy(af_i8x16, x_rot_i8 + x_off, 16);
#endif
        }
        Wave32WmmaIu8Step(af_i8x16, bf_u8x16, acc_i32[rm], lane);
      }
    }

    #pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int m_row = m0 + 16 * rm + 2 * j + parity;
        if (m_row < M) {
          const size_t b_idx = static_cast<size_t>(m_row) * static_cast<size_t>(blk_count) + static_cast<size_t>(blk);
          const float half_sx = 0.5f * x_scale[b_idx];
          const int32_t s128 = x_sum128[b_idx];
          const int32_t centered_x2 = 2 * acc_i32[rm][j] - centre_x2 * s128;
          acc_f32[rm][j] = fmaf(static_cast<float>(centered_x2), half_sx, acc_f32[rm][j]);
        }
      }
    }
  }

  const int col = 16 * tn + lane16;
  const float col_scale = unit * fitq_srow[col];
  #pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int m_row = m0 + 16 * rm + 2 * j + parity;
      if (m_row < M) {
        y_rot[static_cast<size_t>(m_row) * static_cast<size_t>(N) + static_cast<size_t>(col)] =
            acc_f32[rm][j] * col_scale;
      }
    }
  }
}

template <int RM = 2, int CID = 0>
__global__ void __launch_bounds__(128) fitq2_k_wmma_a8(
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const int8_t* __restrict__ x_rot_i8,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum128,
    const float* __restrict__ fitq_srow,
    float* __restrict__ y_rot,
    int M, int K, int N,
    int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  RunLinearWmmaA8<RM, CID>(
      trellis_u32, plain8_u8, x_rot_i8, x_scale, x_sum128, fitq_srow, y_rot,
      M, K, N, code_id, words_u32, centre_x2, unit, tile_order);
}

#endif  // (HIPCC || CUDACC) && (FITQ2_KERNEL_TU || FITQ2_ORACLE_WITH_GPU)
#endif  // __HIPCC__ || __CUDACC__

// -----------------------------------------------------------------------------
// Exact Host Wave32 WMMA Emulators (executes identical 16x16x16 fragment math on CPU)
// -----------------------------------------------------------------------------
inline void Fitq2WmmaA16Host(
    const uint32_t* trellis_u32, const uint8_t* plain8_u8,
    const uint16_t* x_rot_f16, const float* fitq_srow, float* y_rot,
    int M, int K, int N, int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  const int tk_count = K / 16;
  const int tn_count = N / 16;
  const CenteredF16Offsets offs = MakeCenteredF16Offsets(centre_x2);
  const bool raw_plain8 = (code_id == fitq2::CODE_PLAIN8 && plain8_u8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);

  for (int m0 = 0; m0 < M; m0 += 16) {
    const int m_lim = std::min(16, M - m0);
    for (int tn = 0; tn < tn_count; ++tn) {
      float acc[16][16] = {};
      for (int tk = 0; tk < tk_count; ++tk) {
        uint32_t tile_w[64];
        if (!raw_plain8) {
          const uint32_t* tp = ResolveFitq2Tile(trellis_u32, tk, tn, tk_count, tn_count, words_u32, tile_order);
          LoadTileWordsSlc(tp, words_u32, tile_w);
        }
        uint32_t bf[16][8];
        for (int nl = 0; nl < 16; ++nl) {
          uint32_t a[4];
          if (raw_plain8) {
            LoadPlain8Row16Slc(plain8_u8 + static_cast<size_t>(16 * tn + nl) * K + 16 * tk, a);
          } else {
            fitq2::decode_row_by_id(code_id, tile_w, nl, a);
          }
          for (int i = 0; i < 4; ++i) UnpackU8x4ToCenteredF16x2(a[i], offs, bf[nl][2 * i], bf[nl][2 * i + 1]);
        }
        for (int ml = 0; ml < m_lim; ++ml) {
          uint32_t af[8];
          std::memcpy(af, x_rot_f16 + static_cast<size_t>(m0 + ml) * K + 16 * tk, 32);
          for (int nl = 0; nl < 16; ++nl) {
            float dot = acc[ml][nl];
            for (int p = 0; p < 8; ++p) dot = Fdot2F16(af[p], bf[nl][p], dot);
            acc[ml][nl] = dot;
          }
        }
      }
      for (int ml = 0; ml < m_lim; ++ml) {
        for (int nl = 0; nl < 16; ++nl) {
          const int col = 16 * tn + nl;
          y_rot[static_cast<size_t>(m0 + ml) * N + col] = acc[ml][nl] * (unit * fitq_srow[col]);
        }
      }
    }
  }
}

inline void Fitq2WmmaA8Host(
    const uint32_t* trellis_u32, const uint8_t* plain8_u8,
    const int8_t* x_rot_i8, const float* x_scale, const int32_t* x_sum128,
    const float* fitq_srow, float* y_rot,
    int M, int K, int N, int32_t code_id, int32_t words_u32, int32_t centre_x2, float unit,
    fitq2_rt::Fitq2TileOrder tile_order) {
  const int tk_count = K / 16;
  const int tn_count = N / 16;
  const int blk_count = K / 128;
  const bool raw_plain8 = (code_id == fitq2::CODE_PLAIN8 && plain8_u8 != nullptr &&
                           tile_order == fitq2_rt::Fitq2TileOrder::kInputMajor);

  for (int m0 = 0; m0 < M; m0 += 16) {
    const int m_lim = std::min(16, M - m0);
    for (int tn = 0; tn < tn_count; ++tn) {
      float acc_f32[16][16] = {};
      for (int blk = 0; blk < blk_count; ++blk) {
        int32_t acc_i32[16][16] = {};
        for (int sub = 0; sub < 8; ++sub) {
          const int tk = blk * 8 + sub;
          uint32_t tile_w[64];
          if (!raw_plain8) {
            const uint32_t* tp = ResolveFitq2Tile(trellis_u32, tk, tn, tk_count, tn_count, words_u32, tile_order);
            LoadTileWordsSlc(tp, words_u32, tile_w);
          }
          uint32_t bf[16][4];
          for (int nl = 0; nl < 16; ++nl) {
            if (raw_plain8) {
              LoadPlain8Row16Slc(plain8_u8 + static_cast<size_t>(16 * tn + nl) * K + 16 * tk, bf[nl]);
            } else {
              fitq2::decode_row_by_id(code_id, tile_w, nl, bf[nl]);
            }
          }
          for (int ml = 0; ml < m_lim; ++ml) {
            uint32_t af[4];
            std::memcpy(af, x_rot_i8 + static_cast<size_t>(m0 + ml) * K + 16 * tk, 16);
            for (int nl = 0; nl < 16; ++nl) {
              int32_t idot = acc_i32[ml][nl];
              for (int i = 0; i < 4; ++i) idot = Sudot4I8U8(af[i], bf[nl][i], idot);
              acc_i32[ml][nl] = idot;
            }
          }
        }
        for (int ml = 0; ml < m_lim; ++ml) {
          const size_t b_idx = static_cast<size_t>(m0 + ml) * blk_count + blk;
          const float half_sx = 0.5f * x_scale[b_idx];
          const int32_t s128 = x_sum128[b_idx];
          for (int nl = 0; nl < 16; ++nl) {
            const int32_t centered_x2 = 2 * acc_i32[ml][nl] - centre_x2 * s128;
            acc_f32[ml][nl] = std::fma(static_cast<float>(centered_x2), half_sx, acc_f32[ml][nl]);
          }
        }
      }
      for (int ml = 0; ml < m_lim; ++ml) {
        for (int nl = 0; nl < 16; ++nl) {
          const int col = 16 * tn + nl;
          y_rot[static_cast<size_t>(m0 + ml) * N + col] = acc_f32[ml][nl] * (unit * fitq_srow[col]);
        }
      }
    }
  }
}

}  // namespace crucible::fitq2_kernels
