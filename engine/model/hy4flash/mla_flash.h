// Expanded prefill. Reuse a slab of eight heads for at most 2048 keys.
// K and V are per head. The rotary key is shared and stays in the KV cache.
#pragma once

#include "mla_absorbed.h"

namespace crucible::hy4flash {
namespace mla_detail {

inline constexpr int kHeadSlab = 8, kQueryTile = 16, kKeyTile = 32;
static_assert(kHeadsSparse % kHeadSlab == 0 && kHeadsSwa % kHeadSlab == 0);

struct Slab {
  History history;
  Hy4DeviceSlot slot;
  uint16_t* expanded;
  int pitch, first_head, slot_row, chunk, rows, capacity;

  __device__ __forceinline__ uint16_t* Row(int head, int key) const {
    return expanded + (head * kIdxTokens + key) * pitch;
  }
};

// A chunk may start in the middle of a large pass. Its prior window can
// include both ring rows and earlier staged rows from that same pass.
struct SlabRange {
  Cache cache;
  int first_query, first_key, end;

  __device__ explicit __forceinline__ SlabRange(const Slab& slab)
      : cache(slab.history.ForSlot(slab.slot, slab.slot_row)), first_query(cache.first + slab.chunk),
        first_key(cache.source >= 0 ? 0 : max(0, first_query + 1 - kSwaWindow)),
        end(first_query + slab.rows) {}

  __device__ __forceinline__ bool Fits(const Slab& slab) const {
    return first_query >= 0 && end - first_key <= slab.capacity;
  }
};

// The checkpoint's F16 KV-B weights have more mantissa bits than BF16.
// Split the weight, not the latent: the cache already holds BF16-exact values.
struct ExpandWeight { Frag hi, lo; };
__device__ __forceinline__ ExpandWeight ExpandParts(Hy4DeviceVector w, int off) {
  if (w.bf16) return {Load16(w.bf16 + off), {}};
  using Float16 = float __attribute__((ext_vector_type(16)));
  Float16 weight;
  if (w.f16) {
    GemmH16 halves;
    __builtin_memcpy(&halves, w.f16 + off, sizeof(halves));
    weight = __builtin_convertvector(halves, Float16);
  } else {
    __builtin_memcpy(&weight, w.f32 + off, sizeof(weight));
  }
  Frag hi, lo;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    // After truncation, an F16 weight has at most three bits left.
    const uint16_t bits = __float_as_uint(weight[i]) >> 16;
    hi[i] = short(bits);
    lo[i] = short(__float_as_uint(weight[i] - Hy4Bf16(bits)) >> 16);
  }
  return {hi, lo};
}

// Stage 64 keys x 128 latent dims (4 waves, 4 barriers total) with BF16 software-prefetched weights.
inline constexpr int kExpandRows = 64, kExpandCols = 64, kExpandDepth = 128;
static_assert(kExpandWidth % kExpandCols == 0 && kKvLora % kExpandDepth == 0);
template <Hy4KvTier Tier, bool IsBf16>
__global__ void __launch_bounds__(128) Hy4MlaExpandWmmaKernel(Hy4DeviceVector w, Slab slab) {
  const SlabRange range(slab);
  const int key0 = blockIdx.x * kExpandRows, head = blockIdx.z;
  const int pos0 = range.first_key + key0;
  if (!range.Fits(slab) || pos0 >= range.end) return;
  const int tid = threadIdx.x, key = tid >> 1, lane = tid & 15, parity = (tid >> 4) & 1;
  alignas(16) __shared__ uint16_t latent[kExpandRows][kExpandDepth + 8];
  const bool valid = pos0 + key < range.end;
  const auto ref = valid ? range.cache.Row<Tier>(pos0 + key) : KvRef{};
  const int col = blockIdx.y * kExpandCols + (tid >> 5) * 16 + lane;
  const int base = ((slab.first_head + head) * kExpandWidth + col) * kKvLora;
  Acc acc[kExpandRows / 16] = {};
#pragma clang loop unroll_count(1)
  for (int d0 = 0; d0 < kKvLora; d0 += kExpandDepth) {
#pragma unroll 2
    for (int d = (tid & 1) * 8; d < kExpandDepth; d += 16)
      *reinterpret_cast<Pack8*>(&latent[key][d]) = valid ? ref.template Load<Tier>(d0 + d) : Pack8{};
    GemmGroupSync();
    if constexpr (IsBf16) {
      Frag w_cur = Load16(w.bf16 + base + d0);
#pragma unroll 2
      for (int d = 0; d < kExpandDepth; d += 16) {
        const Frag w_next = (d + 16 < kExpandDepth) ? Load16(w.bf16 + base + d0 + d + 16) : Frag{};
#pragma unroll
        for (int j = 0; j < kExpandRows / 16; ++j)
          acc[j] = Mma(Load16(latent[j * 16 + lane] + d), w_cur, acc[j]);
        w_cur = w_next;
      }
    } else {
#pragma unroll 2
      for (int d = 0; d < kExpandDepth; d += 16) {
        const auto weight = ExpandParts(w, base + d0 + d);
#pragma unroll
        for (int j = 0; j < kExpandRows / 16; ++j) {
          const Frag a = Load16(latent[j * 16 + lane] + d);
          acc[j] = Mma(a, weight.lo, acc[j]);
          acc[j] = Mma(a, weight.hi, acc[j]);
        }
      }
    }
    GemmGroupSync();
  }
#pragma unroll
  for (int j = 0; j < kExpandRows / 16; ++j) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = j * 16 + 2 * z + parity;
      if (pos0 + r < range.end) slab.Row(head, key0 + r)[col] = Hy4BfBits(acc[j][z]);
    }
  }
}

struct alignas(16) FlashShared {
  uint16_t q[kQueryTile][kQkHead + 8];
  uint16_t kv[kKeyTile][kQkHead + 8];  // K first, then V after the score barrier
  Tile<kKeyTile, 2> tile;
  float alpha[kQueryTile];
  unsigned nonfinite;
};
static_assert(sizeof(FlashShared) <= 30720 && kQkHead == kVHead);

__device__ __forceinline__ void LoadQueries(FlashShared& sm, MatrixRows q, int first, int n, int head) {
  const int tid = threadIdx.x, row = tid >> 3;
#pragma clang loop unroll_count(1)
  for (int d = (tid & 7) * 8; d < kQkHead; d += 64) {
    Pack8 v = {};
    if (row < n) {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = Hy4BfBits(q[first + row][head * kQkHead + d + i]);
    }
    *reinterpret_cast<Pack8*>(&sm.q[row][d]) = v;
  }
}

template <Hy4KvTier Tier, bool Value>
__device__ __forceinline__ void LoadExpanded(FlashShared& sm, const Slab& slab, const SlabRange& range,
                                             int head, int pos0, int end) {
  const int key = threadIdx.x >> 2, d0 = (threadIdx.x & 3) * 8, pos = pos0 + key;
  const bool valid = pos < end;
  const auto* src = valid ? slab.Row(head, pos - range.first_key) + (Value ? kNope : 0) : nullptr;
#pragma clang loop unroll_count(1)
  for (int d = d0; d < (Value ? kVHead : kNope); d += 32) {
    Pack8 x = valid ? *reinterpret_cast<const Pack8*>(src + d) : Pack8{};
    if constexpr (Value) {
      // A masked WMMA operand still multiplies by zero. Keep nonfinite V
      // out of that product, then flag only queries that can see this key.
      bool bad = false;
#pragma unroll
      for (int i = 0; i < 8; ++i) bad |= (x[i] & 0x7f80u) == 0x7f80u;
      if (bad) {
        atomicOr(&sm.nonfinite, 1u << key);
        x = Pack8{};
      }
    }
    *reinterpret_cast<Pack8*>(&sm.kv[key][d]) = x;
  }
  if constexpr (!Value) {
    const auto ref = valid ? range.cache.Row<Tier>(pos) : KvRef{};
#pragma unroll
    for (int d = d0; d < kRope; d += 32) {
      const Pack8 x = valid ? ref.template Load<Tier>(kKvLora + d) : Pack8{};
      *reinterpret_cast<Pack8*>(&sm.kv[key][kNope + d]) = x;
    }
  }
}

__device__ __forceinline__ void ScoreFlash(FlashShared& sm) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 15, parity = (threadIdx.x >> 4) & 1;
  const int key = (wave & 1) * 16 + lane, part = wave >> 1;
  Acc score = {};
#pragma clang loop unroll_count(2)
  for (int d = part * 128; d < part * 128 + 128; d += 16)
    score = Mma(Load16(sm.q[lane] + d), Load16(sm.kv[key] + d), score);
#pragma unroll
  for (int z = 0; z < 8; ++z) sm.tile.score[part][2 * z + parity][key] = score[z];
}

template <bool IsSparse, Hy4KvTier Tier>
__global__ void __launch_bounds__(128) Hy4MlaExpandedFlashWmmaKernel(
    Slab slab, Hy4DeviceVector sinks, MatrixRows q, MatrixRows gate, MatrixRows out) {
  const SlabRange range(slab);
  const int tile = (gridDim.x - 1 - blockIdx.x) * kQueryTile;
  const int n = min(kQueryTile, slab.rows - tile), head = blockIdx.y, h = slab.first_head + head;
  const int first_row = slab.slot_row + slab.chunk + tile;
  const int first_pos = range.first_query + tile, end = first_pos + n;
  const int start = IsSparse ? 0 : max(0, first_pos + 1 - kSwaWindow);
  const int tid = threadIdx.x, row = tid >> 3, col = tid & 7;
  if (!range.Fits(slab)) {
    // A stale graph bucket cannot hold this device position. Expose the
    // contract error without reading another head's keys or trapping the GPU.
    for (int i = tid; i < n * kVHead; i += 128)
      out[first_row + i / kVHead][h * kVHead + i % kVHead] = NAN;
    return;
  }
  __shared__ FlashShared sm;
  LoadQueries(sm, q, first_row, n, h);
  Acc acc[4] = {};
  // This kernel has no splits. Initialize the denominator with one zero-value sink.
  float peak = Read(sinks, h), denom = 1.f;
  for (int pos0 = start; pos0 < end; pos0 += kKeyTile) {
    LoadExpanded<Tier, false>(sm, slab, range, head, pos0, end);
    GemmGroupSync();
    ScoreFlash(sm);
    if (!tid) sm.nonfinite = 0;
    GemmGroupSync();
    float logits[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = col + 8 * i, distance = first_pos + row - (pos0 + c);
      const bool live = row < n && distance >= 0 && (IsSparse || distance < kSwaWindow);
      const float dot = sm.tile.score[0][row][c] + sm.tile.score[1][row][c];
      logits[i] = live ? dot * kAttentionScale : -INFINITY;
    }
    SoftmaxTile<32, 2, 8>(sm.tile, logits, peak, denom, sm.alpha);
    LoadExpanded<Tier, true>(sm, slab, range, head, pos0, end);
    GemmGroupSync();
    if (sm.nonfinite) {
      const int offset = first_pos + row - pos0;
      const int left = IsSparse ? 0 : max(0, offset - kSwaWindow + 1);
      if (offset >= 0 && left < 32 && (sm.nonfinite & (~0u << left) & (~0u >> max(0, 31 - offset))))
        denom = NAN;
    }
    ValueTile(acc, sm.tile, sm.kv, sm.alpha);
    GemmGroupSync();
  }
  if (!col) sm.alpha[row] = 1.f / denom;
  GemmGroupSync();
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = 2 * z + ((tid >> 4) & 1);
    if (r >= n) continue;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = h * kVHead + ValueColumn(i);
      out[first_row + r][d] = Gate(acc[i][z] * sm.alpha[r], gate[first_row + r][d]);
    }
  }
}

// 64-query x 32-key, 8-wave Expanded Flash WMMA kernel:
// ZERO score LDS, only 4 barriers per 32 keys, coalesced 128B K/V loads, 0 spills.
inline constexpr int kQueryTile64 = 64, kKeyTile32 = 32;

struct alignas(16) Flash64Shared {
  uint16_t q[kQueryTile64][kQkHead + 8];
  uint16_t kv[kKeyTile32][kQkHead + 8];
  uint16_t prob[4][16][kKeyTile32];
  float half_max[kQueryTile64][2];
  float half_sum[kQueryTile64][2];
  float denom[kQueryTile64];
};
static_assert(sizeof(Flash64Shared) <= 57344);

template <bool IsSparse, Hy4KvTier Tier>
__global__ void __launch_bounds__(256) Hy4MlaExpandedFlash64Kernel(
    Slab slab, Hy4DeviceVector sinks, MatrixRows q, MatrixRows gate, MatrixRows out,
    const uint16_t* o_in_scale = nullptr, uint16_t* xh_out = nullptr, int xh_pitch = 0) {
  const SlabRange range(slab);
  const int tile = (gridDim.x - 1 - blockIdx.x) * kQueryTile64;
  const int q_n = min(kQueryTile64, slab.rows - tile), head = blockIdx.y, h = slab.first_head + head;
  const int first_row = slab.slot_row + slab.chunk + tile;
  const int first_pos = range.first_query + tile, end = first_pos + q_n;
  const int start = IsSparse ? 0 : max(0, first_pos + 1 - kSwaWindow);
  const int tid = threadIdx.x;
  if (!range.Fits(slab)) {
    for (int i = tid; i < q_n * kVHead; i += 256)
      out[first_row + i / kVHead][h * kVHead + i % kVHead] = NAN;
    return;
  }

  __shared__ Flash64Shared sm;
  // Load 64 x 256 queries into sm.q ONCE (4 threads/row x 64 elems/thread)
  {
    const int qr = tid >> 2, qd0 = (tid & 3) * 64;
    if (qr < q_n) {
      const float* qsrc = q[first_row + qr] + h * kQkHead + qd0;
#pragma unroll
      for (int d = 0; d < 64; d += 8) {
        Pack8 v;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = Hy4BfBits(qsrc[d + i]);
        *reinterpret_cast<Pack8*>(&sm.q[qr][qd0 + d]) = v;
      }
    } else {
#pragma unroll
      for (int d = 0; d < 64; d += 8) *reinterpret_cast<Pack8*>(&sm.q[qr][qd0 + d]) = Pack8{};
    }
  }
  if (tid < kQueryTile64) sm.denom[tid] = 1.f;

  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int g = wave >> 1, sw = wave & 1;
  const int lane = tid & 15, parity = (tid >> 4) & 1;
  const int kr = tid >> 3, l8 = tid & 7;

  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kScaleLog2 = kAttentionScale * kLog2E;

  Acc acc[8]{};
  const float sink_val = Read(sinks, h) * kLog2E;
  float peak[8];
#pragma unroll
  for (int z = 0; z < 8; ++z) peak[z] = sink_val;

  auto load_k_regs = [&](int p0, Pack8 (&dst)[4]) {
    const int p = p0 + kr;
    const bool vld = p < end;
    const uint16_t* ksrc = vld ? slab.Row(head, p - range.first_key) : nullptr;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int d = c * 64 + l8 * 8;
      dst[c] = vld ? *reinterpret_cast<const Pack8*>(ksrc + d) : Pack8{};
    }
    const auto ref = vld ? range.cache.Row<Tier>(p) : KvRef{};
    dst[3] = vld ? ref.template Load<Tier>(kKvLora + l8 * 8) : Pack8{};
  };
  auto load_v_regs = [&](int p0, Pack8 (&dst)[4]) {
    const int p = p0 + kr;
    const bool vld = p < end;
    const uint16_t* vsrc = vld ? (slab.Row(head, p - range.first_key) + kNope) : nullptr;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = c * 64 + l8 * 8;
      dst[c] = vld ? *reinterpret_cast<const Pack8*>(vsrc + d) : Pack8{};
    }
  };
  auto store_kv_regs = [&](const Pack8 (&src)[4]) {
#pragma unroll
    for (int c = 0; c < 4; ++c)
      *reinterpret_cast<Pack8*>(&sm.kv[kr][c * 64 + l8 * 8]) = src[c];
  };

  Pack8 kv_reg[4];
  if (start < end) {
    load_k_regs(start, kv_reg);
    store_kv_regs(kv_reg);
  }
  GemmGroupSync();

  for (int pos0 = start; pos0 < end; pos0 += kKeyTile32) {
    // 1. Score 64x32 in registers (16 WMMAs/wave)
    float logits[8];
    {
      Acc sc{};
      const uint16_t* qp = sm.q[g * 16 + lane];
      const uint16_t* kp = sm.kv[sw * 16 + lane];
#pragma clang loop unroll_count(4)
      for (int d = 0; d < kQkHead; d += 16) sc = Mma(Load16(qp + d), Load16(kp + d), sc);
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int r = g * 16 + 2 * z + parity;
        const int dist = (first_pos + r) - (pos0 + sw * 16 + lane);
        const bool live = (r < q_n) && (dist >= 0) && (IsSparse || dist < kSwaWindow);
        logits[z] = live ? sc[z] * kScaleLog2 : -INFINITY;
        const float hmax = Reduce<16, true>(logits[z]);
        if (!lane) sm.half_max[r][sw] = hmax;
      }
    }
    GemmGroupSync();

    // 2. Issue Load V(pos0) into registers BEFORE Softmax so V fetches overlap with Softmax ALU!
    load_v_regs(pos0, kv_reg);
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = g * 16 + 2 * z + parity;
      const float next = fmaxf(peak[z], fmaxf(sm.half_max[r][0], sm.half_max[r][1]));
      const float old = (peak[z] == -INFINITY) ? 0.f : (peak[z] == next ? 1.f : exp2f(peak[z] - next));
      const float p = (logits[z] == -INFINITY) ? 0.f : (logits[z] == next ? 1.f : exp2f(logits[z] - next));
      sm.prob[g][2 * z + parity][sw * 16 + lane] = Hy4BfBits(p);
      const float hsum = Reduce<16, false>(p);
      if (!lane) sm.half_sum[r][sw] = hsum;
      if (!lane && !sw) sm.denom[r] *= old;
      peak[z] = next;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i][z] *= old;
    }
    store_kv_regs(kv_reg);
    GemmGroupSync();

    // 3. Issue Load K(pos0 + 32) into registers BEFORE Value WMMA so next K overlaps with 16 WMMAs!
    const bool has_next = (pos0 + kKeyTile32 < end);
    if (has_next) load_k_regs(pos0 + kKeyTile32, kv_reg);

    if (!lane && !sw) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int r = g * 16 + 2 * z + parity;
        sm.denom[r] += sm.half_sum[r][0] + sm.half_sum[r][1];
      }
    }
#pragma unroll
    for (int k = 0; k < kKeyTile32; k += 16) {
      const Frag ph = Load16(sm.prob[g][lane] + k);
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int d = sw * 128 + i * 16 + 2 * lane;
        Frag a, b;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const unsigned even = *reinterpret_cast<const unsigned*>(&sm.kv[k + 2 * j][d]);
          const unsigned odd = *reinterpret_cast<const unsigned*>(&sm.kv[k + 2 * j + 1][d]);
          reinterpret_cast<unsigned*>(&a)[j] = __builtin_amdgcn_perm(odd, even, 0x05040100u);
          reinterpret_cast<unsigned*>(&b)[j] = __builtin_amdgcn_perm(odd, even, 0x07060302u);
        }
        acc[i] = Mma(ph, a, acc[i]);
        acc[i + 1] = Mma(ph, b, acc[i + 1]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    GemmGroupSync();
    if (has_next) {
      store_kv_regs(kv_reg);
      GemmGroupSync();
    }
  }

  if (tid < kQueryTile64) sm.denom[tid] = 1.f / sm.denom[tid];
  GemmGroupSync();
  if (o_in_scale && xh_out) {
    // Fused Gate + o_proj in_scale + in-register 128-pt FWHT + (0,2,1,3) FP16 write directly into s.xh!
    // Eliminates l.attention FP32 write + read (15.1 GiB/4K) and Hy4Fitq2InputKernel across all 30 SWA layers.
    constexpr float kHadNorm = 0.08838834764831845f;
    const int blk_base = h * kVHead + sw * 128;
    const bool odd_l = (lane & 1) != 0;
    float s_in[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = blk_base + (i & ~1) * 16 + 2 * lane + (i & 1);
      s_in[i] = Fp16ToFloat(o_in_scale[d]);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = g * 16 + 2 * z + parity;
      if (r >= q_n) continue;
      const float inv = sm.denom[r];
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d = blk_base + (i & ~1) * 16 + 2 * lane + (i & 1);
        v[i] = Gate(acc[i][z] * inv, gate[first_row + r][d]) * s_in[i];
      }
      // 128-pt FWHT across 7 bits: b0 (i&1), b5 (i&2), b6 (i&4) in registers; b1..b4 across half-wave lanes 0..15!
      auto bfly = [](float& a, float& b) { const float s = a + b, d = a - b; a = s; b = d; };
      bfly(v[0], v[1]); bfly(v[2], v[3]); bfly(v[4], v[5]); bfly(v[6], v[7]);
      bfly(v[0], v[2]); bfly(v[1], v[3]); bfly(v[4], v[6]); bfly(v[5], v[7]);
      bfly(v[0], v[4]); bfly(v[1], v[5]); bfly(v[2], v[6]); bfly(v[3], v[7]);
#pragma unroll
      for (int step = 1; step <= 8; step <<= 1) {
        const bool hi = (lane & step) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float o = __shfl_xor(v[i], step);
          v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
      }
      uint16_t* xh_row = xh_out + size_t(first_row + r) * xh_pitch + blk_base;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float sc0 = v[2 * c] * kHadNorm;
        float sc1 = v[2 * c + 1] * kHadNorm;
        asm volatile("" : "+v"(sc0), "+v"(sc1));
        const uint16_t h0 = __half_as_ushort(__float2half_rn(sc0));
        const uint16_t h1 = __half_as_ushort(__float2half_rn(sc1));
        const uint16_t send = odd_l ? h0 : h1;
        const uint16_t recv = uint16_t(__shfl_xor(int(send), 1));
        const uint16_t out0 = odd_l ? recv : h0;
        const uint16_t out1 = odd_l ? h1 : recv;
        *reinterpret_cast<uint32_t*>(xh_row + c * 32 + 2 * lane) = uint32_t(out0) | (uint32_t(out1) << 16);
      }
    }
    return;
  }
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = g * 16 + 2 * z + parity;
    if (r >= q_n) continue;
    const float inv = sm.denom[r];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = h * kVHead + sw * 128 + (i & ~1) * 16 + 2 * lane + (i & 1);
      out[first_row + r][d] = Gate(acc[i][z] * inv, gate[first_row + r][d]);
    }
  }
}

template <bool IsSparse, Hy4KvTier Tier>
inline bool RunFlash(const Hy4DeviceAttention& a, int layer, int heads, const Hy4Pass& p, bool allow_fuse_o_xh) {
  const auto& l = p.workspace.layout;
  const auto w = Kvb(a, heads);
  const int pitch = int(l.expanded.stride_bytes / sizeof(uint16_t));
  if (pitch < kExpandWidth || l.expanded.bytes < kHeadSlab * kIdxTokens * l.expanded.stride_bytes)
    throw std::invalid_argument("Hy4.1: expanded MLA workspace is too small");
  constexpr int chunk_limit = IsSparse ? kIdxTokens : kIdxTokens - kSwaWindow;
  bool can_fuse = allow_fuse_o_xh && !p.exact_mode && !p.DecodeMath() && p.batch.rows >= kQueryTile64 &&
                  a.output.fitq2_code_id != 0 && a.output.in_scale != nullptr;
  if (can_fuse) {
    for (int s = 0; s < p.batch.slots; ++s) {
      const int count = p.batch.row_count[s];
      for (int chunk = 0; chunk < count; chunk += chunk_limit) {
        if (std::min(chunk_limit, count - chunk) < kQueryTile64) { can_fuse = false; break; }
      }
    }
  }
  const auto scratch = Hy4Scratch(p);
  const int xh_pitch = ((a.output.in_dim % 512 == 0) &&
                        (uint64_t(p.batch.rows) * uint64_t(a.output.in_dim + 16) * sizeof(uint16_t) <= scratch.xh_bytes))
                           ? (a.output.in_dim + 16)
                           : a.output.in_dim;
  const uint16_t* o_scale = can_fuse ? a.output.in_scale : nullptr;
  uint16_t* xh_dst = can_fuse ? scratch.xh : nullptr;
  for (int s = 0; s < p.batch.slots; ++s) {
    const int count = p.batch.row_count[s];
    for (int chunk = 0; chunk < count; chunk += chunk_limit) {
      const int n = std::min(chunk_limit, count - chunk);
      const int keys = IsSparse ? std::min(kIdxTokens, p.index_limit * kIdxGroup) : n + kSwaWindow - 1;
      const dim3 expand((keys + kExpandRows - 1) / kExpandRows, kExpandWidth / kExpandCols, kHeadSlab);
      const bool use64 = (n >= kQueryTile64);
      const dim3 flash(use64 ? ((n + kQueryTile64 - 1) / kQueryTile64) : ((n + kQueryTile - 1) / kQueryTile), kHeadSlab);
      for (int h = 0; h < heads; h += kHeadSlab) {
        const Slab slab{HistoryFor(p, layer), p.batch.slot[s], Hy4Ptr<uint16_t>(p, l.expanded),
                        pitch, h, p.batch.row_off[s], chunk, n, keys};
        if (w.bf16) Hy4MlaExpandWmmaKernel<Tier, true><<<expand, 128, 0, p.stream>>>(w, slab);
        else Hy4MlaExpandWmmaKernel<Tier, false><<<expand, 128, 0, p.stream>>>(w, slab);
        HIP_OK(hipGetLastError());
        if (use64) {
          Hy4MlaExpandedFlash64Kernel<IsSparse, Tier><<<flash, 256, 0, p.stream>>>(
              slab, a.sinks, RowsOf(p, l.query), RowsOf(p, l.gate), RowsOf(p, l.attention),
              o_scale, xh_dst, xh_pitch);
        } else {
          Hy4MlaExpandedFlashWmmaKernel<IsSparse, Tier><<<flash, 128, 0, p.stream>>>(
              slab, a.sinks, RowsOf(p, l.query), RowsOf(p, l.gate), RowsOf(p, l.attention));
        }
        HIP_OK(hipGetLastError());
      }
    }
  }
  return can_fuse;
}

// Only the newest writer to a ring slot commits. The stream orders this
// launch after every attention reader, including readers in later chunks.
__global__ void __launch_bounds__(256) Hy4CommitSwaRingKernel(Hy4BatchPlan batch, MatrixRows kv, int ring) {
  const int row = blockIdx.x, s = SlotOf(batch, row), local = row - batch.row_off[s];
  if (local < batch.row_count[s] - kSwaWindow) return;
  const auto& slot = batch.slot[s];
  const int index = (*slot.pos_dev + local) & (kSwaWindow - 1);
  uint16_t* dst = slot.swa[ring * kSwaWindow + index];
  for (int d = threadIdx.x; d < kKvWidth; d += 256) dst[d] = Hy4BfBits(kv[row][d]);
}

}  // namespace mla_detail

inline bool LaunchHy4MlaFlash(const Hy4DeviceAttention& a, int layer, const Hy4Pass& p,
                              bool allow_fuse_o_xh = false) {
  const int heads = mla_detail::HeadCount(layer, p);
  // index_limit bounds the group count, not the last ID. All 512 groups
  // fit. Larger or unknown bounds require the actual sparse selection.
  if (p.exact_mode || (Sparse(layer) && (p.index_limit <= 0 || p.index_limit > kGroups || p.batch.rows > kIdxTokens))) {
    LaunchHy4MlaAbsorbed(a, layer, p);
    return false;
  } else if (!Sparse(layer)) {
    return mla_detail::RunFlash<false, Hy4KvTier::kBf16>(a, layer, heads, p, allow_fuse_o_xh);
  } else if (p.paging.tier == Hy4KvTier::kBf16) {
    return mla_detail::RunFlash<true, Hy4KvTier::kBf16>(a, layer, heads, p, allow_fuse_o_xh);
  } else if (p.paging.tier == Hy4KvTier::kFp8Latent) {
    return mla_detail::RunFlash<true, Hy4KvTier::kFp8Latent>(a, layer, heads, p, allow_fuse_o_xh);
  } else {
    return mla_detail::RunFlash<true, Hy4KvTier::kQ8Latent>(a, layer, heads, p, allow_fuse_o_xh);
  }
}

inline void LaunchHy4CommitSwaRing(int ring, const Hy4Pass& p) {
  if (ring < 0 || ring >= kSwaLayers) throw std::invalid_argument("Hy4.1: invalid SWA ring");
  mla_detail::Hy4CommitSwaRingKernel<<<p.batch.rows, 256, 0, p.stream>>>(
      p.batch, mla_detail::RowsOf(p, p.workspace.layout.kv), ring);
  HIP_OK(hipGetLastError());
}

inline void LaunchHy4MlaOutput(const Hy4DeviceAttention& a, int layer, const Hy4Pass& p,
                               bool skip_input_rot = false) {
  const auto& l = p.workspace.layout;
  if (a.output.in_dim != mla_detail::HeadCount(layer, p) * kVHead || a.output.logical_out != kHidden)
    throw std::invalid_argument("Hy4.1: invalid attention output width");
  mla_detail::Linear(a.output, mla_detail::RowsOf(p, l.attention), mla_detail::RowsOf(p, l.branch), p, skip_input_rot);
}

}  // namespace crucible::hy4flash
