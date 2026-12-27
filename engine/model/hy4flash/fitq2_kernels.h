// SPDX-License-Identifier: Apache-2.0
// Native gfx1151 Wave32 FITQ 2.0 kernels (rot_in=128, rot_out=1, output-major tiles)
// for Hy4.1-flash target dense projections, DFly2-LC, and SwiGLU LatentMoE.
// v2 optimized: half-wave v_permlanex16_b32 decode sharing, coalesced wave-LDS tile prefetch,
// windowed A streaming (<=128 VGPRs, 0 spills), Height=128 MoE prefill, ping-pong Gate+Up decode.
#pragma once

#include "gpu_slice1_kernels.h"
#include "../../fitq2/fitq2_swar.h"

#ifdef __HIPCC__
namespace crucible::hy4flash::compute {

template <int CodeId>
struct Fitq2Traits;

template <>
struct Fitq2Traits<fitq2::CODE_FQ2P5> {
  using Dec = fitq2::DecFq2p5;
  static constexpr int kWords = 20;
  static constexpr int kCentreX2 = 45;
  static constexpr uint32_t kUnitBits = 0x3E05617Au;
};
template <>
struct Fitq2Traits<fitq2::CODE_FQ3> {
  using Dec = fitq2::DecFq3;
  static constexpr int kWords = 24;
  static constexpr int kCentreX2 = 38;
  static constexpr uint32_t kUnitBits = 0x3E18A01Cu;
};
template <>
struct Fitq2Traits<fitq2::CODE_FQ3P5> {
  using Dec = fitq2::DecFq3p5;
  static constexpr int kWords = 28;
  static constexpr int kCentreX2 = 42;
  static constexpr uint32_t kUnitBits = 0x3E14F4B8u;
};
template <>
struct Fitq2Traits<fitq2::CODE_FQ4> {
  using Dec = fitq2::DecFq4;
  static constexpr int kWords = 32;
  static constexpr int kCentreX2 = 57;
  static constexpr uint32_t kUnitBits = 0x3DF62ACFu;
};
template <>
struct Fitq2Traits<fitq2::CODE_FQ5> {
  using Dec = fitq2::DecFq5;
  static constexpr int kWords = 40;
  static constexpr int kCentreX2 = 229;
  static constexpr uint32_t kUnitBits = 0x3D073D59u;
};
template <>
struct Fitq2Traits<fitq2::CODE_FQ6> {
  using Dec = fitq2::DecFq6;
  static constexpr int kWords = 48;
  static constexpr int kCentreX2 = 240;
  static constexpr uint32_t kUnitBits = 0x3D116618u;
};

using Fitq2F16x2 = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t Fitq2SwapWaveHalves(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true, true);
}

template <int CentreX2>
__device__ __forceinline__ void Fitq2UnpackCenteredF16x2(uint32_t q_u8x4, uint32_t& lo_out, uint32_t& hi_out) {
  constexpr uint16_t h0 = uint16_t(0xE400u | uint16_t(CentreX2 >> 1));
  constexpr uint32_t off0_u = uint32_t(h0) | (uint32_t(h0) << 16);
  const Fitq2F16x2 o0 = __builtin_bit_cast(Fitq2F16x2, off0_u);
  Fitq2F16x2 a = __builtin_bit_cast(Fitq2F16x2, __builtin_amdgcn_perm(0x64006400u, q_u8x4, 0x05010500u));
  Fitq2F16x2 b = __builtin_bit_cast(Fitq2F16x2, __builtin_amdgcn_perm(0x64006400u, q_u8x4, 0x05030502u));
  a = a + o0;
  b = b + o0;
  if constexpr ((CentreX2 & 1) != 0) {
    constexpr uint32_t off1_u = 0xB800B800u;  // -0.5h packed
    const Fitq2F16x2 o1 = __builtin_bit_cast(Fitq2F16x2, off1_u);
    a = a + o1;
    b = b + o1;
  }
  lo_out = __builtin_bit_cast(uint32_t, a);
  hi_out = __builtin_bit_cast(uint32_t, b);
}

__device__ __forceinline__ float Fitq2Dot2(uint32_t a_bits, uint32_t b_bits, float acc) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(Fitq2F16x2, a_bits),
                                __builtin_bit_cast(Fitq2F16x2, b_bits), acc, false);
}

// Half-wave WMMA B-fragment decoder: lanes 0..15 decode k=0..7, lanes 16..31 decode k=8..15,
// then 4 single-cycle v_permlanex16_b32 instructions assemble full 16-element GemmH16 in all 32 lanes!
template <int CodeId>
__device__ __forceinline__ GemmH16 Fitq2DecodeWmmaBFromLds(const uint32_t* wt, int lane16, int parity) {
  using Tr = Fitq2Traits<CodeId>;
  uint32_t a0, a1, h0, h1, h2, h3;
  Tr::Dec::decode_half(wt, lane16, parity, a0, a1);
  Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a0, h0, h1);
  Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a1, h2, h3);
  const uint32_t o0 = Fitq2SwapWaveHalves(h0);
  const uint32_t o1 = Fitq2SwapWaveHalves(h1);
  const uint32_t o2 = Fitq2SwapWaveHalves(h2);
  const uint32_t o3 = Fitq2SwapWaveHalves(h3);
  uint32_t bw[8] = {
      parity ? o0 : h0, parity ? o1 : h1, parity ? o2 : h2, parity ? o3 : h3,
      parity ? h0 : o0, parity ? h1 : o1, parity ? h2 : o2, parity ? h3 : o3,
  };
  return __builtin_bit_cast(GemmH16, bw);
}

// Single-tile cooperative wave loader (20..48 u32 = 1 or 2 coalesced b32 loads/lane).
template <int Words>
struct Fitq2SingleTileReg {
  uint32_t w0 = 0;
  uint32_t w1 = 0;

  __device__ __forceinline__ void Load(__amdgpu_buffer_rsrc_t rs, uint32_t tile_byte_off, int lane) {
    if constexpr (Words < 32) {
      w0 = (lane < Words) ? __builtin_amdgcn_raw_buffer_load_b32(rs, tile_byte_off + lane * 4, 0, 0) : 0u;
    } else {
      w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, tile_byte_off + lane * 4, 0, 0);
      if constexpr (Words > 32) {
        w1 = (lane + 32 < Words) ? __builtin_amdgcn_raw_buffer_load_b32(rs, tile_byte_off + (lane + 32) * 4, 0, 0) : 0u;
      }
    }
  }
  __device__ __forceinline__ void Store(uint32_t* wt, int lane) const {
    if constexpr (Words < 32) {
      if (lane < Words) wt[lane] = w0;
    } else {
      wt[lane] = w0;
      if constexpr (Words > 32) {
        if (lane + 32 < Words) wt[lane + 32] = w1;
      }
    }
  }
};

// Pure-FP32 input sign flip + 128-point FWHT + 1/sqrt(128) -> FP16.
__global__ void __launch_bounds__(256) Hy4Fitq2InputKernel(
    const float* __restrict__ src, int stride, const uint16_t* __restrict__ scale,
    int width, int x_pitch, bool packed, uint16_t* __restrict__ dst) {
  const int col = (blockIdx.x * 256 + threadIdx.x) * 4, row = blockIdx.y;
  if (col >= width) return;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = src[size_t(row) * stride + col + i] * Fp16ToFloat(scale[col + i]);
  Wht128Dpp(v);
  const int index = packed ? (col / 16 * x_pitch + row) * 16 + col % 16 : row * x_pitch + col;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float scaled = v[i] * kHadNorm;
    asm volatile("" : "+v"(scaled));
    dst[index + i] = __half_as_ushort(__float2half_rn(scaled));
  }
}

__global__ void __launch_bounds__(256) Hy4Fitq2OutputKernel(
    const float* __restrict__ partial, int rows, int y_pitch, int splits,
    Hy4DeviceLinear w, float unit, float* __restrict__ dst, int out_stride) {
  const int col = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
  if (col >= w.logical_out) return;
  float sum = 0.f;
  for (int s = 0; s < splits; ++s) sum += partial[(size_t(s) * rows + row) * y_pitch + col];
  dst[size_t(row) * out_stride + col] = sum * (unit * Fp16ToFloat(w.out_scale[col]));
}

// 8 adjacent output-major FITQ 2.0 tiles (128 K elements).
// Every supported codebook has 8 * kWords divisible by 32 (160..384 u32).
template <int CodeId>
struct Hy4Fitq2Chunk {
  static constexpr int kTileWords = Fitq2Traits<CodeId>::kWords;
  static constexpr int kWords = 8 * kTileWords;
  static constexpr int kBytes = kWords * 4;
  static constexpr int kFull128 = kBytes / 512;
  static constexpr int kRem = kBytes % 512;
  static constexpr bool kHas64 = kRem >= 256;
  static constexpr bool kHas32 = (kRem % 256) == 128;
  static_assert(kWords % 32 == 0 && (kRem % 128 == 0));

  U32x4 full[kFull128];
  HalfPair tail64;
  uint32_t tail32;

  __device__ __forceinline__ void Load(__amdgpu_buffer_rsrc_t rs, int lane, int step) {
    const unsigned base = unsigned(step) * kBytes;
#pragma unroll
    for (int i = 0; i < kFull128; ++i) full[i] = LoadB128<kCacheSlcDlc>(rs, base + lane * 16 + i * 512, 0);
    unsigned off = base + kFull128 * 512;
    if constexpr (kHas64) {
      tail64 = __builtin_amdgcn_raw_buffer_load_b64(rs, off + lane * 8, 0, kCacheSlcDlc);
      off += 256;
    }
    if constexpr (kHas32) {
      tail32 = __builtin_amdgcn_raw_buffer_load_b32(rs, off + lane * 4, 0, kCacheSlcDlc);
    }
  }
  __device__ __forceinline__ void Store(uint32_t* dst, int lane) const {
#pragma unroll
    for (int i = 0; i < kFull128; ++i) reinterpret_cast<U32x4*>(dst)[i * 32 + lane] = full[i];
    int woff = kFull128 * 128;
    if constexpr (kHas64) {
      reinterpret_cast<HalfPair*>(dst + woff)[lane] = tail64;
      woff += 64;
    }
    if constexpr (kHas32) {
      dst[woff + lane] = tail32;
    }
  }
};

// Decode GEMV body: wave owns 1 output tile (16 cols). Double-buffered across R=1..8.
template <int CodeId, int R, bool FusedOut>
__device__ __forceinline__ void Fitq2ChunkDot(
    Hy4DeviceLinear w, const uint16_t* xh, int rows, int b, int split, int splits,
    float* out, int out_stride, uint32_t* wt, uint32_t* xs) {
  using Tr = Fitq2Traits<CodeId>;
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int f = lane & 15, half = lane >> 4;
  const int n_tiles = w.out_dim >> 4;
  const int b_safe = min(b, n_tiles - 1);
  const int span = (w.in_dim >> 7) / splits, first = split * span;
  float acc[R]{};

  constexpr bool local = (R == 1);
  constexpr bool dbl = (R <= 8);
  const int loader = local ? 0 : wave;
  if constexpr (local) xs += wave * 64;

  const auto* input = reinterpret_cast<const HalfPair*>(xh + min(loader, rows - 1) * w.in_dim + first * 128);
  HalfPair activation{};
  if (loader < R) activation = input[lane];
  constexpr bool paired = (R == kHy4WideGemv);
  const int second = min(kVerifyRows, rows - 1 - loader) * (w.in_dim >> 2);
  HalfPair upper{};
  if constexpr (paired) upper = input[second + lane];

  Hy4Fitq2Chunk<CodeId> chunk, next;
  const int words = chunk.kWords;
  const auto* tile = w.tiles + (size_t(b_safe) * (w.in_dim >> 7) + first) * words;
  const auto rs = StreamRsrc(tile, uint32_t(span * words * sizeof(uint32_t)));
  chunk.Load(rs, lane, 0);
  if constexpr (dbl) {
    __builtin_amdgcn_sched_barrier(0);
    next.Load(rs, lane, 1);
    __builtin_amdgcn_sched_barrier(0);
  }

  for (int step = 0; step < span; ++step) {
    chunk.Store(wt, lane);
    if (loader < R) reinterpret_cast<HalfPair*>(xs)[loader * 32 + lane] = activation;
    if constexpr (paired) reinterpret_cast<HalfPair*>(xs)[(kVerifyRows + loader) * 32 + lane] = upper;
    if constexpr (local) GemmWaveSync();
    else GemmGroupSync();

    if (step + 1 < span && loader < R) {
      activation = input[(step + 1) * 32 + lane];
      if constexpr (paired) upper = input[second + (step + 1) * 32 + lane];
    }
    if constexpr (dbl) {
      chunk = next;
      next.Load(rs, lane, step + 2);
      __builtin_amdgcn_sched_barrier(0);
    } else {
      chunk.Load(rs, lane, step + 1);
    }

#pragma clang loop unroll_count(2)
    for (int t = 0; t < 8; ++t) {
      uint32_t a0, a1, w0, w1, w2, w3;
      Tr::Dec::decode_half(wt + t * Tr::kWords, f, half, a0, a1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a0, w0, w1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a1, w2, w3);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const U32x4 x4 = *reinterpret_cast<const U32x4*>(xs + r * 64 + t * 8 + half * 4);
        acc[r] = Fitq2Dot2(w0, x4.x, acc[r]);
        acc[r] = Fitq2Dot2(w1, x4.y, acc[r]);
        acc[r] = Fitq2Dot2(w2, x4.z, acc[r]);
        acc[r] = Fitq2Dot2(w3, x4.w, acc[r]);
      }
    }
    if constexpr (local) GemmWaveSync();
    else GemmGroupSync();
  }

  const int col = 16 * b + f;
  constexpr float unit = __builtin_bit_cast(float, Tr::kUnitBits);
  const float col_scale = (FusedOut && !half && col < w.logical_out)
                              ? (unit * Fp16ToFloat(w.out_scale[col]))
                              : 1.f;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float v = acc[r] + XorLane<16>(acc[r]);
    if (!half && r < rows && b < n_tiles) {
      if constexpr (FusedOut) {
        if (col < w.logical_out) out[size_t(r) * out_stride + col] = v * col_scale;
      } else {
        out[size_t(r) * out_stride + col] = v;
      }
    }
  }
}

template <int CodeId, int R, bool FusedOut>
__global__ void __launch_bounds__(256) Hy4Fitq2FastGemvKernel(
    Hy4DeviceLinear w, const uint16_t* __restrict__ xh, int rows, int splits,
    float* __restrict__ out, int out_stride) {
  alignas(16) __shared__ uint32_t weights[8][Hy4Fitq2Chunk<CodeId>::kWords];
  alignas(16) __shared__ uint32_t xs[(R > 8 ? R : 8) * 64];
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int b = blockIdx.x * 8 + wave;
  const int row = blockIdx.y * R, s = blockIdx.z;
  const int valid = min(R, rows - row);
  xh += size_t(row) * w.in_dim;
  out += FusedOut ? (size_t(row) * out_stride) : ((size_t(s) * rows + row) * out_stride);
  if constexpr (R == 1 || R == kHy4WideGemv) {
    Fitq2ChunkDot<CodeId, R, FusedOut>(w, xh, valid, b, s, splits, out, out_stride, weights[wave], xs);
  } else {
    switch (Hy4GemvRows(valid)) {
      case 1: Fitq2ChunkDot<CodeId, 1, FusedOut>(w, xh, valid, b, s, splits, out, out_stride, weights[wave], xs); break;
      case 2: Fitq2ChunkDot<CodeId, 2, FusedOut>(w, xh, valid, b, s, splits, out, out_stride, weights[wave], xs); break;
      case 4: Fitq2ChunkDot<CodeId, 4, FusedOut>(w, xh, valid, b, s, splits, out, out_stride, weights[wave], xs); break;
      default: Fitq2ChunkDot<CodeId, 8, FusedOut>(w, xh, valid, b, s, splits, out, out_stride, weights[wave], xs); break;
    }
  }
}

// Cooperative 4-wave weight-sharing Prefill WMMA (128 x 64 output tile per block):
// All 4 waves share kCols=4 column tiles (64 cols) and own 4 disjoint 32-row strips (128 rows total).
// Wave s decodes tk = phase*4 + s into double-buffered LDS s_w (16 KiB), so every decoded weight
// feeds 128 rows (8 WMMAs/decode, 4 WMMAs/afrag, 1 barrier per 4 K-tiles, ~105 VGPRs, 0 spills!).
template <int CodeId, int kCols = 4>
__global__ void __launch_bounds__(128) Hy4Fitq2SharedPrefillWmmaKernel(
    Hy4DeviceLinear w, const uint16_t* __restrict__ xh, int x_pitch, int rows,
    float* __restrict__ dst, int out_stride) {
  using Tr = Fitq2Traits<CodeId>;
  constexpr int kWaves = 4;
  constexpr int kBlocks = 2;  // 32 rows per wave -> 128 rows per block
  alignas(16) __shared__ uint4 s_w[2][kWaves][kCols][16][2];
  alignas(16) __shared__ uint32_t wt_lds[kWaves][Tr::kWords];

  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31, row = lane & 15, half = lane >> 4;
  const int n_tiles = w.out_dim >> 4, k_tiles = w.in_dim >> 4;
  const int tn0 = blockIdx.x * kCols;
  const int m0 = (blockIdx.y * kWaves + wave) * (16 * kBlocks);
  const int phases = (k_tiles + kWaves - 1) / kWaves;
  if (tn0 >= n_tiles) return;

  const uint32_t tile_bytes = uint32_t(Tr::kWords) * sizeof(uint32_t);
  const uint32_t col_bytes = uint32_t(k_tiles) * tile_bytes;
  __amdgpu_buffer_rsrc_t wrs[kCols];
#pragma unroll
  for (int j = 0; j < kCols; ++j) {
    const int tn = min(tn0 + j, n_tiles - 1);
    wrs[j] = StreamRsrc(w.tiles + size_t(tn) * k_tiles * Tr::kWords, col_bytes);
  }

  auto decode_phase = [&](int phase) {
    const int tk = phase * kWaves + wave;
    if (tk >= k_tiles) return;
    const uint32_t off = uint32_t(tk) * tile_bytes;
    uint32_t* wt = wt_lds[wave];
#pragma unroll
    for (int j = 0; j < kCols; j += 2) {
      Fitq2SingleTileReg<Tr::kWords> r0, r1;
      r0.Load(wrs[j], off, lane);
      r1.Load(wrs[j + 1], off, lane);
      r0.Store(wt, lane);
      GemmWaveSync();
      uint32_t a0, a1, u0, u1, u2, u3;
      Tr::Dec::decode_half(wt, row, half, a0, a1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a0, u0, u1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a1, u2, u3);
      s_w[phase & 1][wave][j][row][half] = make_uint4(u0, u1, u2, u3);
      GemmWaveSync();
      r1.Store(wt, lane);
      GemmWaveSync();
      Tr::Dec::decode_half(wt, row, half, a0, a1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a0, u0, u1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a1, u2, u3);
      s_w[phase & 1][wave][j + 1][row][half] = make_uint4(u0, u1, u2, u3);
      GemmWaveSync();
    }
  };

  const uint32_t xbytes = uint32_t(rows) * uint32_t(x_pitch) * sizeof(uint16_t);
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(xh), xbytes);
  uint32_t xo[kBlocks];
#pragma unroll
  for (int b = 0; b < kBlocks; ++b) {
    const int r = m0 + 16 * b + row;
    xo[b] = (r < rows) ? (uint32_t(r) * uint32_t(x_pitch) * 2u) : xbytes;
  }

  GemmF8 acc[kBlocks][kCols]{};
  decode_phase(0);
  for (int phase = 0; phase < phases; ++phase) {
    GemmGroupSync();
    if (phase + 1 < phases) decode_phase(phase + 1);
    if (m0 < rows) {
#pragma unroll
      for (int s = 0; s < kWaves; ++s) {
        const int tk = phase * kWaves + s;
        if (tk >= k_tiles) break;
        GemmH16 xs[kBlocks];
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) xs[b] = GemmAFragment<false>(xrs, xo[b], tk, nullptr, 0, 32);
#pragma unroll
        for (int j = 0; j < kCols; ++j) {
          const uint4 lo = s_w[phase & 1][s][j][row][0];
          const uint4 hi = s_w[phase & 1][s][j][row][1];
          const uint32_t bw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
          const GemmH16 bfrag = __builtin_bit_cast(GemmH16, bw);
#pragma unroll
          for (int b = 0; b < kBlocks; ++b)
            acc[b][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xs[b], bfrag, acc[b][j]);
        }
      }
    }
  }

  if (m0 >= rows) return;
  constexpr float unit = __builtin_bit_cast(float, Tr::kUnitBits);
#pragma unroll
  for (int j = 0; j < kCols; ++j) {
    const int tn = tn0 + j;
    const int col = 16 * tn + row;
    if (tn >= n_tiles || col >= w.logical_out) continue;
    const float sc = unit * Fp16ToFloat(w.out_scale[col]);
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
      if (m0 + 16 * b >= rows) break;
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int r = m0 + 16 * b + 2 * z + half;
        if (r < rows) dst[size_t(r) * out_stride + col] = acc[b][j][z] * sc;
      }
    }
  }
}

// Prefill & Batched-Verify WMMA (M >= 16):
// 4 waves/block (128 threads), 768 B wave-private LDS, half-wave v_permlanex16_b32 decode,
// software-pipelined tile preload + WINDOW=2 sliding A-fragment loader -> <= 128 VGPRs, 0 spills!
template <int CodeId, int RM, int RN>
__global__ void __launch_bounds__(128) Hy4Fitq2PrefillWmmaKernel(
    Hy4DeviceLinear w, const uint16_t* __restrict__ xh, int x_pitch, int rows,
    float* __restrict__ dst, int out_stride) {
  using Tr = Fitq2Traits<CodeId>;
  constexpr int kWin = (RM >= 2) ? 2 : 1;
  alignas(16) __shared__ uint32_t wt_lds[4][Tr::kWords];
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31, lane16 = lane & 15, parity = lane >> 4;
  const int n_tiles = w.out_dim >> 4, k_tiles = w.in_dim >> 4;
  const int tn0 = (blockIdx.x * 4 + wave) * RN;
  const int m0 = blockIdx.y * (16 * RM);
  if (tn0 >= n_tiles || m0 >= rows) return;

  uint32_t* wt = wt_lds[wave];
  const uint32_t tile_bytes = uint32_t(Tr::kWords) * sizeof(uint32_t);
  const uint32_t col_bytes = uint32_t(k_tiles) * tile_bytes;
  __amdgpu_buffer_rsrc_t wrs[RN];
  Fitq2SingleTileReg<Tr::kWords> cur[RN];
#pragma unroll
  for (int n = 0; n < RN; ++n) {
    const int tn = min(tn0 + n, n_tiles - 1);
    wrs[n] = StreamRsrc(w.tiles + size_t(tn) * k_tiles * Tr::kWords, col_bytes);
    cur[n].Load(wrs[n], 0u, lane);
  }

  const uint32_t xbytes = uint32_t(x_pitch) * uint32_t(w.in_dim) * sizeof(uint16_t);
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(xh), xbytes);
  const uint32_t astep = uint32_t(x_pitch) * 32u;
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = m0 + 16 * r + lane16;
    xo[r] = (row < rows) ? (uint32_t(row) * 32u) : xbytes;
  }

  GemmF8 acc[RN][RM]{};
  for (int tk = 0; tk < k_tiles; ++tk) {
    GemmH16 afr[kWin];
#pragma unroll
    for (int r = 0; r < kWin; ++r) afr[r] = GemmAFragment<false>(xrs, xo[r], tk, nullptr, 0, int(astep));
    asm volatile("" ::: "memory");

    const uint32_t next_off = uint32_t(tk + 1) * tile_bytes;
    GemmH16 bfrag[RN];
#pragma unroll
    for (int n = 0; n < RN; ++n) {
      cur[n].Store(wt, lane);
      if (tk + 1 < k_tiles) cur[n].Load(wrs[n], next_off, lane);
      GemmWaveSync();
      bfrag[n] = Fitq2DecodeWmmaBFromLds<CodeId>(wt, lane16, parity);
      GemmWaveSync();
    }

#pragma unroll
    for (int r = 0; r < RM; ++r) {
      if (m0 + 16 * r >= rows) break;
      const GemmH16 af = afr[r % kWin];
#pragma unroll
      for (int n = 0; n < RN; ++n)
        acc[n][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bfrag[n], acc[n][r]);
#if defined(__HIP_DEVICE_COMPILE__)
      if constexpr (RN == 2) asm volatile("" : : "v"(acc[0][r]), "v"(acc[1][r]) : "memory");
#endif
      if (r + kWin < RM) afr[r % kWin] = GemmAFragment<false>(xrs, xo[r + kWin], tk, nullptr, 0, int(astep));
    }
  }

  constexpr float unit = __builtin_bit_cast(float, Tr::kUnitBits);
#pragma unroll
  for (int n = 0; n < RN; ++n) {
    const int tn = tn0 + n;
    const int col = 16 * tn + lane16;
    if (tn >= n_tiles || col >= w.logical_out) continue;
    const float sc = unit * Fp16ToFloat(w.out_scale[col]);
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
      if (m0 + 16 * rm >= rows) break;
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int row = m0 + 16 * rm + 2 * z + parity;
        if (row < rows) dst[size_t(row) * out_stride + col] = acc[n][rm][z] * sc;
      }
    }
  }
}

// Ordered exact fallback for CRUCIBLE_EXACT=1.
__global__ void __launch_bounds__(128) Hy4Fitq2ExactGemvKernel(
    Hy4DeviceLinear w, const uint16_t* __restrict__ xh, int x_pitch, float* __restrict__ dst, int out_stride) {
  const int col = blockIdx.x * 128 + threadIdx.x, row = blockIdx.y;
  if (col >= w.logical_out) return;
  const int idx = fitq2::code_index_from_id(w.fitq2_code_id);
  const auto& meta = fitq2::kCodeTable[idx];
  const float centre = 0.5f * float(meta.centre_x2);
  const float unit = fitq2::bits_to_f32(meta.unit_bits);
  const int tn = col >> 4, f = col & 15, k_tiles = w.in_dim >> 4;
  const uint16_t* xr = xh + size_t(row) * x_pitch;
  float sum = 0.f;
  for (int tk = 0; tk < k_tiles; ++tk) {
    uint32_t a[4];
    fitq2::decode_row_by_id(w.fitq2_code_id, w.tiles + (size_t(tn) * k_tiles + tk) * meta.words_u32, f, a);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t v = a[i];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float q = float((v >> (8 * b)) & 0xFFu) - centre;
        sum += q * Hy4Half(xr[16 * tk + 4 * i + b]);
      }
    }
  }
  dst[size_t(row) * out_stride + col] = sum * (unit * Fp16ToFloat(w.out_scale[col]));
}

// -----------------------------------------------------------------------------
// FITQ 2.0 SwiGLU LatentMoE Kernels (uniform_fitq2: gate/up=fq2p5, down=fq3|fq3p5)
// -----------------------------------------------------------------------------

// Single-pass shared-xs fused gate + up + clamped SwiGLU decode GEMV!
// Loads xs ONCE per K-chunk and ping-pong prefetches gate[step] / up[step] / gate[step+1]!
template <int CodeId, int R>
__device__ __forceinline__ void Fitq2MoeGateUpDot(
    Hy4DeviceLinear wg, Hy4DeviceLinear wu, const uint16_t* __restrict__ x_latent_rot,
    const int* __restrict__ order, int first_row, int count, int b, float* __restrict__ gate_out,
    uint32_t* wt, uint32_t* xs) {
  using Tr = Fitq2Traits<CodeId>;
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int f = lane & 15, half = lane >> 4;
  constexpr int span = kLatentMoe >> 7;  // 12 chunks of 128

  int tok[R];
  int slot_id[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int s = (r < count) ? (order ? Hy4ReadUniformDesc(order, first_row + r) : (first_row + r))
                              : (order ? Hy4ReadUniformDesc(order, first_row) : first_row);
    slot_id[r] = s;
    tok[r] = s / kTopK;
  }

  constexpr bool local = (R == 1);
  const int loader = local ? 0 : wave;
  if constexpr (local) xs += wave * 64;
  const int load_tok = (loader < R) ? tok[loader] : tok[0];
  const auto* input = reinterpret_cast<const HalfPair*>(x_latent_rot + size_t(load_tok) * kLatentMoe);
  HalfPair activation{};
  if (loader < R) activation = input[lane];

  Hy4Fitq2Chunk<CodeId> cg, cu;
  const auto rsg = StreamRsrc(wg.tiles + size_t(b) * span * cg.kWords, uint32_t(span * cg.kWords * sizeof(uint32_t)));
  const auto rsu = StreamRsrc(wu.tiles + size_t(b) * span * cu.kWords, uint32_t(span * cu.kWords * sizeof(uint32_t)));
  cg.Load(rsg, lane, 0);
  __builtin_amdgcn_sched_barrier(0);
  cu.Load(rsu, lane, 0);
  __builtin_amdgcn_sched_barrier(0);

  float acc_g[R]{}, acc_u[R]{};
  for (int step = 0; step < span; ++step) {
    if (loader < R) reinterpret_cast<HalfPair*>(xs)[loader * 32 + lane] = activation;
    cg.Store(wt, lane);
    if constexpr (local) GemmWaveSync();
    else GemmGroupSync();

    if (step + 1 < span) {
      if (loader < R) activation = input[(step + 1) * 32 + lane];
      cg.Load(rsg, lane, step + 1);
      __builtin_amdgcn_sched_barrier(0);
    }

#pragma clang loop unroll_count(2)
    for (int t = 0; t < 8; ++t) {
      uint32_t a0, a1, w0, w1, w2, w3;
      Tr::Dec::decode_half(wt + t * Tr::kWords, f, half, a0, a1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a0, w0, w1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a1, w2, w3);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const U32x4 x4 = *reinterpret_cast<const U32x4*>(xs + r * 64 + t * 8 + half * 4);
        acc_g[r] = Fitq2Dot2(w0, x4.x, acc_g[r]);
        acc_g[r] = Fitq2Dot2(w1, x4.y, acc_g[r]);
        acc_g[r] = Fitq2Dot2(w2, x4.z, acc_g[r]);
        acc_g[r] = Fitq2Dot2(w3, x4.w, acc_g[r]);
      }
    }
    GemmWaveSync();
    cu.Store(wt, lane);
    GemmWaveSync();
    if (step + 1 < span) {
      cu.Load(rsu, lane, step + 1);
      __builtin_amdgcn_sched_barrier(0);
    }

#pragma clang loop unroll_count(2)
    for (int t = 0; t < 8; ++t) {
      uint32_t a0, a1, w0, w1, w2, w3;
      Tr::Dec::decode_half(wt + t * Tr::kWords, f, half, a0, a1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a0, w0, w1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a1, w2, w3);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const U32x4 x4 = *reinterpret_cast<const U32x4*>(xs + r * 64 + t * 8 + half * 4);
        acc_u[r] = Fitq2Dot2(w0, x4.x, acc_u[r]);
        acc_u[r] = Fitq2Dot2(w1, x4.y, acc_u[r]);
        acc_u[r] = Fitq2Dot2(w2, x4.z, acc_u[r]);
        acc_u[r] = Fitq2Dot2(w3, x4.w, acc_u[r]);
      }
    }
    if constexpr (local) GemmWaveSync();
    else GemmGroupSync();
  }

  const int col = 16 * b + f;
  constexpr float unit = __builtin_bit_cast(float, Tr::kUnitBits);
  const float sg = half ? 0.f : (unit * Fp16ToFloat(wg.out_scale[col]));
  const float su = half ? 0.f : (unit * Fp16ToFloat(wu.out_scale[col]));
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float gv = (acc_g[r] + XorLane<16>(acc_g[r])) * sg;
    const float uv = (acc_u[r] + XorLane<16>(acc_u[r])) * su;
    if (!half && r < count) gate_out[size_t(slot_id[r]) * kMoeInter + col] = SwiGate(gv, uv, true);
  }
}

template <int CodeId, int R>
__global__ void __launch_bounds__(256) Hy4Fitq2MoeGateUpFastGemvKernel(
    ExpertJob j, const uint16_t* __restrict__ x_latent_rot) {
  const RouteTile tile = (R == 1) ? RouteTile{Hy4ReadUniformDesc(j.ids, blockIdx.y), int(blockIdx.y), 1}
                                  : Hy4ReadUniformDesc(j.tiles, blockIdx.y);
  if (tile.count == 0) return;
  const auto wg = Hy4ReadUniformDesc(&j.experts[tile.id].gate, 0);
  const auto wu = Hy4ReadUniformDesc(&j.experts[tile.id].up, 0);
  alignas(16) __shared__ uint32_t weights[8][Hy4Fitq2Chunk<CodeId>::kWords], xs[8 * 64];
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), b = blockIdx.x * 8 + wave;
  if constexpr (R == 1) {
    Fitq2MoeGateUpDot<CodeId, 1>(wg, wu, x_latent_rot, nullptr, tile.first, 1, b, j.gate, weights[wave], xs);
  } else {
    switch (Hy4GemvRows(tile.count)) {
      case 1: Fitq2MoeGateUpDot<CodeId, 1>(wg, wu, x_latent_rot, j.order, tile.first, tile.count, b, j.gate, weights[wave], xs); break;
      case 2: Fitq2MoeGateUpDot<CodeId, 2>(wg, wu, x_latent_rot, j.order, tile.first, tile.count, b, j.gate, weights[wave], xs); break;
      case 4: Fitq2MoeGateUpDot<CodeId, 4>(wg, wu, x_latent_rot, j.order, tile.first, tile.count, b, j.gate, weights[wave], xs); break;
      default: Fitq2MoeGateUpDot<CodeId, 8>(wg, wu, x_latent_rot, j.order, tile.first, tile.count, b, j.gate, weights[wave], xs); break;
    }
  }
}

// Pack activated gate[slot * 1536] (or SwiGate(gate, up)) into expert-ordered FP16 for down_proj.
template <bool ComputeSwiGlu, bool Packed>
__global__ void __launch_bounds__(256) Hy4Fitq2PackDownKernel(ExpertJob j, const uint16_t* __restrict__ in_scale) {
  const int wave = blockIdx.x * 8 + (threadIdx.x >> 5), row = wave / (kLatentMoe / 128);
  if (row >= j.routes) return;
  const int slot = j.RouteIndex(row);
  const int d = (wave % (kLatentMoe / 128)) * 128 + (threadIdx.x & 31) * 4;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int off = slot * kMoeInter + d + i;
    const float val = ComputeSwiGlu ? SwiGate(j.gate[off], j.up[off], true) : j.gate[off];
    v[i] = val * Fp16ToFloat(in_scale[d + i]);
  }
  Wht128Dpp(v);
  const int dst_off = Packed ? (d / 16 * j.packed_pitch + row) * 16 + d % 16 : row * kLatentMoe + d;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float scaled = v[i] * kHadNorm;
    asm volatile("" : "+v"(scaled));
    j.packed[dst_off + i] = __half_as_ushort(__float2half_rn(scaled));
  }
}

// MoE down_proj decode GEMV: double-buffered, writes acc * (unit * s_row) directly to j.result!
template <int CodeId, int R>
__device__ __forceinline__ void Fitq2MoeDownDot(
    Hy4DeviceLinear w, const uint16_t* __restrict__ xh, const int* __restrict__ order,
    int first_row, int count, int b, float* __restrict__ dst, uint32_t* wt, uint32_t* xs) {
  using Tr = Fitq2Traits<CodeId>;
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int f = lane & 15, half = lane >> 4;
  constexpr int span = kLatentMoe >> 7;
  float acc[R]{};

  constexpr bool local = (R == 1);
  const int loader = local ? 0 : wave;
  if constexpr (local) xs += wave * 64;

  const auto* input = reinterpret_cast<const HalfPair*>(xh + size_t(min(loader, count - 1)) * kLatentMoe);
  HalfPair activation{};
  if (loader < R) activation = input[lane];

  Hy4Fitq2Chunk<CodeId> chunk, next;
  const auto* base_tile = w.tiles + size_t(b) * span * chunk.kWords;
  const auto rs = StreamRsrc(base_tile, uint32_t(span * chunk.kWords * sizeof(uint32_t)));
  chunk.Load(rs, lane, 0);
  __builtin_amdgcn_sched_barrier(0);
  next.Load(rs, lane, 1);
  __builtin_amdgcn_sched_barrier(0);

  for (int step = 0; step < span; ++step) {
    chunk.Store(wt, lane);
    if (loader < R) reinterpret_cast<HalfPair*>(xs)[loader * 32 + lane] = activation;
    if constexpr (local) GemmWaveSync();
    else GemmGroupSync();

    if (step + 1 < span && loader < R) activation = input[(step + 1) * 32 + lane];
    chunk = next;
    next.Load(rs, lane, step + 2);
    __builtin_amdgcn_sched_barrier(0);

#pragma clang loop unroll_count(2)
    for (int t = 0; t < 8; ++t) {
      uint32_t a0, a1, w0, w1, w2, w3;
      Tr::Dec::decode_half(wt + t * Tr::kWords, f, half, a0, a1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a0, w0, w1);
      Fitq2UnpackCenteredF16x2<Tr::kCentreX2>(a1, w2, w3);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const U32x4 x4 = *reinterpret_cast<const U32x4*>(xs + r * 64 + t * 8 + half * 4);
        acc[r] = Fitq2Dot2(w0, x4.x, acc[r]);
        acc[r] = Fitq2Dot2(w1, x4.y, acc[r]);
        acc[r] = Fitq2Dot2(w2, x4.z, acc[r]);
        acc[r] = Fitq2Dot2(w3, x4.w, acc[r]);
      }
    }
    if constexpr (local) GemmWaveSync();
    else GemmGroupSync();
  }

  const int col = 16 * b + f;
  constexpr float unit = __builtin_bit_cast(float, Tr::kUnitBits);
  const float sc = half ? 0.f : (unit * Fp16ToFloat(w.out_scale[col]));
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float v = (acc[r] + XorLane<16>(acc[r])) * sc;
    if (!half && r < count) {
      const int slot = order ? Hy4ReadUniformDesc(order, first_row + r) : (first_row + r);
      dst[size_t(slot) * kLatentMoe + col] = v;
    }
  }
}

template <int CodeId, int R>
__global__ void __launch_bounds__(256) Hy4Fitq2MoeDownFastGemvKernel(ExpertJob j) {
  const RouteTile tile = (R == 1) ? RouteTile{Hy4ReadUniformDesc(j.ids, blockIdx.y), int(blockIdx.y), 1}
                                  : Hy4ReadUniformDesc(j.tiles, blockIdx.y);
  if (tile.count == 0) return;
  const auto w = Hy4ReadUniformDesc(&j.experts[tile.id].down, 0);
  alignas(16) __shared__ uint32_t weights[8][Hy4Fitq2Chunk<CodeId>::kWords], xs[8 * 64];
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), b = blockIdx.x * 8 + wave;
  const uint16_t* xh = j.packed + size_t(tile.first) * kLatentMoe;
  if constexpr (R == 1) {
    Fitq2MoeDownDot<CodeId, 1>(w, xh, nullptr, tile.first, 1, b, j.result, weights[wave], xs);
  } else {
    switch (Hy4GemvRows(tile.count)) {
      case 1: Fitq2MoeDownDot<CodeId, 1>(w, xh, j.order, tile.first, tile.count, b, j.result, weights[wave], xs); break;
      case 2: Fitq2MoeDownDot<CodeId, 2>(w, xh, j.order, tile.first, tile.count, b, j.result, weights[wave], xs); break;
      case 4: Fitq2MoeDownDot<CodeId, 4>(w, xh, j.order, tile.first, tile.count, b, j.result, weights[wave], xs); break;
      default: Fitq2MoeDownDot<CodeId, 8>(w, xh, j.order, tile.first, tile.count, b, j.result, weights[wave], xs); break;
    }
  }
}

// Prefill MoE: pack latent into expert-ordered WMMA layout [kLatentMoe/16, pitch, 16] ONCE for gate + up!
__global__ void __launch_bounds__(256) Hy4Fitq2PackLatentWmmaKernel(
    ExpertJob j, const uint16_t* __restrict__ in_scale) {
  const int wave = blockIdx.x * 8 + (threadIdx.x >> 5), row = wave / (kLatentMoe / 128);
  if (row >= j.routes) return;
  const int slot = j.RouteIndex(row);
  const int d = (wave % (kLatentMoe / 128)) * 128 + (threadIdx.x & 31) * 4;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = j.latent[size_t(slot / kTopK) * j.latent_stride + d + i] * Fp16ToFloat(in_scale[d + i]);
  Wht128Dpp(v);
  const int dst_off = (d / 16 * j.packed_pitch + row) * 16 + d % 16;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float scaled = v[i] * kHadNorm;
    asm volatile("" : "+v"(scaled));
    j.packed[dst_off + i] = __half_as_ushort(__float2half_rn(scaled));
  }
}

// Fused Gate + Up + Clamped SwiGLU Prefill MoE WMMA (Height=64 -> RM=4, 0 PackLatent copy, 0 moe_up traffic!).
// Reads directly from MALL-resident row-major rotated latent [rows, 1536] via token lookup.
template <int CodeId, int Height = 64>
__global__ void __launch_bounds__(128) Hy4Fitq2MoeGateUpWmmaKernel(
    ExpertJob j, const uint16_t* __restrict__ x_latent_rot, int num_tokens) {
  using Tr = Fitq2Traits<CodeId>;
  constexpr int RM = Height / 16;
  constexpr int kWin = 2;
  alignas(16) __shared__ uint32_t wt_lds[4][Tr::kWords];
  const RouteTile tile = Hy4ReadUniformDesc(j.tiles, blockIdx.y);
  if (!tile.count) return;
  const auto wg = Hy4ReadUniformDesc(&j.experts[tile.id].gate, 0);
  const auto wu = Hy4ReadUniformDesc(&j.experts[tile.id].up, 0);
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31, lane16 = lane & 15, parity = lane >> 4;
  constexpr int k_tiles = kLatentMoe >> 4;
  const int tn = blockIdx.x * 4 + wave;

  uint32_t* wt = wt_lds[wave];
  const uint32_t tile_bytes = uint32_t(Tr::kWords) * sizeof(uint32_t);
  const uint32_t col_bytes = uint32_t(k_tiles) * tile_bytes;
  const auto rsg = StreamRsrc(wg.tiles + size_t(tn) * k_tiles * Tr::kWords, col_bytes);
  const auto rsu = StreamRsrc(wu.tiles + size_t(tn) * k_tiles * Tr::kWords, col_bytes);
  Fitq2SingleTileReg<Tr::kWords> cg, cu;
  cg.Load(rsg, 0u, lane);
  cu.Load(rsu, 0u, lane);

  const uint32_t xbytes = uint32_t(num_tokens) * uint32_t(kLatentMoe) * sizeof(uint16_t);
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(x_latent_rot), xbytes);
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int local_r = 16 * r + lane16;
    if (local_r < tile.count) {
      const int tok = j.order[tile.first + local_r] / kTopK;
      xo[r] = uint32_t(tok) * uint32_t(kLatentMoe * 2);
    } else {
      xo[r] = xbytes;
    }
  }

  GemmF8 acc_g[RM]{}, acc_u[RM]{};
  for (int tk = 0; tk < k_tiles; ++tk) {
    GemmH16 afr[kWin];
#pragma unroll
    for (int r = 0; r < kWin; ++r) afr[r] = GemmAFragment<false>(xrs, xo[r], tk, nullptr, 0, 32);
    asm volatile("" ::: "memory");

    const uint32_t next_off = uint32_t(tk + 1) * tile_bytes;
    cg.Store(wt, lane);
    if (tk + 1 < k_tiles) cg.Load(rsg, next_off, lane);
    GemmWaveSync();
    const GemmH16 bg = Fitq2DecodeWmmaBFromLds<CodeId>(wt, lane16, parity);
    GemmWaveSync();

    cu.Store(wt, lane);
    if (tk + 1 < k_tiles) cu.Load(rsu, next_off, lane);
    GemmWaveSync();
    const GemmH16 bu = Fitq2DecodeWmmaBFromLds<CodeId>(wt, lane16, parity);
    GemmWaveSync();

#pragma unroll
    for (int r = 0; r < RM; ++r) {
      if (16 * r >= tile.count) break;
      const GemmH16 af = afr[r % kWin];
      acc_g[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bg, acc_g[r]);
      acc_u[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bu, acc_u[r]);
#if defined(__HIP_DEVICE_COMPILE__)
      asm volatile("" : : "v"(acc_g[r]), "v"(acc_u[r]) : "memory");
#endif
      if (r + kWin < RM) afr[r % kWin] = GemmAFragment<false>(xrs, xo[r + kWin], tk, nullptr, 0, 32);
    }
  }

  constexpr float unit = __builtin_bit_cast(float, Tr::kUnitBits);
  const int col = 16 * tn + lane16;
  const float sg = unit * Fp16ToFloat(wg.out_scale[col]);
  const float su = unit * Fp16ToFloat(wu.out_scale[col]);
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    if (16 * rm >= tile.count) break;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int local_r = 16 * rm + 2 * z + parity;
      if (local_r < tile.count) {
        const int slot = j.order[tile.first + local_r];
        j.gate[size_t(slot) * kMoeInter + col] = SwiGate(acc_g[rm][z] * sg, acc_u[rm][z] * su, true);
      }
    }
  }
}

// Prefill grouped MoE WMMA:
// Height=128 (RM=8, RN=1) or Height=64 (RM=4, RN=2), half-wave v_permlanex16_b32 decode,
// wave-private LDS tile prefetch + windowed A streaming -> <= 128 VGPRs, 0 spills!
template <int CodeId, int Height>
__global__ void __launch_bounds__(128) Hy4Fitq2MoeWmmaKernel(ExpertJob j) {
  using Tr = Fitq2Traits<CodeId>;
  constexpr int RM = Height / 16;
  constexpr int RN = (Height >= 128) ? 1 : 2;
  constexpr int kWin = 2;
  alignas(16) __shared__ uint32_t wt_lds[4][Tr::kWords];
  const RouteTile tile = Hy4ReadUniformDesc(j.tiles, blockIdx.y);
  if (!tile.count) return;
  const auto w = j.Linear(tile.id);
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31, lane16 = lane & 15, parity = lane >> 4;
  constexpr int k_tiles = kLatentMoe >> 4;
  const int tn0 = (blockIdx.x * 4 + wave) * RN;

  uint32_t* wt = wt_lds[wave];
  const uint32_t tile_bytes = uint32_t(Tr::kWords) * sizeof(uint32_t);
  const uint32_t col_bytes = uint32_t(k_tiles) * tile_bytes;
  __amdgpu_buffer_rsrc_t wrs[RN];
  Fitq2SingleTileReg<Tr::kWords> cur[RN];
#pragma unroll
  for (int n = 0; n < RN; ++n) {
    wrs[n] = StreamRsrc(w.tiles + size_t(tn0 + n) * k_tiles * Tr::kWords, col_bytes);
    cur[n].Load(wrs[n], 0u, lane);
  }

  const uint32_t xbytes = uint32_t(j.packed_pitch) * uint32_t(kLatentMoe) * sizeof(uint16_t);
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(j.packed), xbytes);
  const uint32_t astep = uint32_t(j.packed_pitch) * 32u;
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int local_r = 16 * r + lane16;
    xo[r] = (local_r < tile.count) ? (uint32_t(tile.first + local_r) * 32u) : xbytes;
  }

  GemmF8 acc[RN][RM]{};
  for (int tk = 0; tk < k_tiles; ++tk) {
    GemmH16 afr[kWin];
#pragma unroll
    for (int r = 0; r < kWin; ++r) afr[r] = GemmAFragment<false>(xrs, xo[r], tk, nullptr, 0, int(astep));
    asm volatile("" ::: "memory");

    const uint32_t next_off = uint32_t(tk + 1) * tile_bytes;
    GemmH16 bfrag[RN];
#pragma unroll
    for (int n = 0; n < RN; ++n) {
      cur[n].Store(wt, lane);
      if (tk + 1 < k_tiles) cur[n].Load(wrs[n], next_off, lane);
      GemmWaveSync();
      bfrag[n] = Fitq2DecodeWmmaBFromLds<CodeId>(wt, lane16, parity);
      GemmWaveSync();
    }

#pragma unroll
    for (int r = 0; r < RM; ++r) {
      if (16 * r >= tile.count) break;
      const GemmH16 af = afr[r % kWin];
#pragma unroll
      for (int n = 0; n < RN; ++n)
        acc[n][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bfrag[n], acc[n][r]);
#if defined(__HIP_DEVICE_COMPILE__)
      asm volatile("" : : "v"(acc[0][r]) : "memory");
#endif
      if (r + kWin < RM) afr[r % kWin] = GemmAFragment<false>(xrs, xo[r + kWin], tk, nullptr, 0, int(astep));
    }
  }

  constexpr float unit = __builtin_bit_cast(float, Tr::kUnitBits);
#pragma unroll
  for (int n = 0; n < RN; ++n) {
    const int col = 16 * (tn0 + n) + lane16;
    const float sc = unit * Fp16ToFloat(w.out_scale[col]);
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
      if (16 * rm >= tile.count) break;
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int local_r = 16 * rm + 2 * z + parity;
        if (local_r < tile.count) {
          const int slot = j.order[tile.first + local_r];
          j.result[size_t(slot) * kLatentMoe + col] = acc[n][rm][z] * sc;
        }
      }
    }
  }
}

// Ordered exact MoE fallback for CRUCIBLE_EXACT=1.
__global__ void __launch_bounds__(128) Hy4Fitq2MoeExactKernel(
    ExpertJob j, const uint16_t* __restrict__ x_rot, bool use_latent_tok) {
  const int col = (blockIdx.x % (kLatentMoe / 128)) * 128 + threadIdx.x;
  const int slot = blockIdx.x / (kLatentMoe / 128);
  const int id = Hy4ReadUniformDesc(j.ids, slot);
  const auto w = j.Linear(id);
  const int idx = fitq2::code_index_from_id(w.fitq2_code_id);
  const auto& meta = fitq2::kCodeTable[idx];
  const float centre = 0.5f * float(meta.centre_x2);
  const float unit = fitq2::bits_to_f32(meta.unit_bits);
  const int tn = col >> 4, f = col & 15;
  constexpr int k_tiles = kLatentMoe >> 4;
  const uint16_t* xr = x_rot + size_t(use_latent_tok ? (slot / kTopK) : slot) * kLatentMoe;
  float sum = 0.f;
  for (int tk = 0; tk < k_tiles; ++tk) {
    uint32_t a[4];
    fitq2::decode_row_by_id(w.fitq2_code_id, w.tiles + (size_t(tn) * k_tiles + tk) * meta.words_u32, f, a);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t v = a[i];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float q = float((v >> (8 * b)) & 0xFFu) - centre;
        sum += q * Hy4Half(xr[16 * tk + 4 * i + b]);
      }
    }
  }
  j.result[size_t(slot) * kLatentMoe + col] = sum * (unit * Fp16ToFloat(w.out_scale[col]));
}

}  // namespace crucible::hy4flash::compute
#endif  // __HIPCC__
