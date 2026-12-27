// Target MLA. Absorb W_K into the query and apply W_V once, after the softmax.
// A split shares each KV load between 16 heads, including at batch size one.
#pragma once

#include "../../exl3/kernels/exl3_gemm.h"
#include "mrope.h"

namespace crucible::hy4flash {
namespace mla_detail {

inline constexpr int kKvWidth = kKvLora + kRope, kExpandWidth = kNope + kVHead;
inline constexpr int kPartWidth = kKvLora + 2, kRotaryOffset = kKvLora + kKvLora / 32;
inline constexpr float kAttentionScale = 0.0625f;  // 1 / sqrt(256)
static_assert(kQkHead == 256 && kKvLora == 512 && kVHead == 256 && kIdxGroup == 4);

struct MatrixRows {
  float* data;
  int stride;
  __device__ __forceinline__ float* operator[](int row) const { return data + row * stride; }
};

inline MatrixRows RowsOf(const Hy4Pass& p, Hy4Region r) { return {Hy4Ptr(p, r), Hy4Stride(r)}; }

inline void Linear(const Hy4DeviceLinear& w, MatrixRows src, MatrixRows dst, const Hy4Pass& p,
                   bool skip_input_rot = false) {
  RunHy4TargetLinear(w, src.data, p.batch.rows, src.stride, dst.data, dst.stride, Hy4Scratch(p), p, skip_input_rot);
}

inline int HeadCount(int layer, const Hy4Pass& p) {
  if (p.batch.slots < 1 || p.batch.slots > kMaxBatchSlots || p.batch.rows < 1 || p.batch.rows > kMaxPrefillRows ||
      (p.batch.slots > 1 && p.batch.rows > kMaxBatchRows))
    throw std::invalid_argument("Hy4.1: invalid attention batch");
  if (layer < 0 || layer >= kLayers || !Hy4ValidTier(p.paging.tier) ||
      (p.exact_mode && (p.paging.tier != Hy4KvTier::kBf16 || p.paging.compact_index)))
    throw std::invalid_argument("Hy4.1: invalid attention layer or KV tier");
  return Sparse(layer) ? kHeadsSparse : kHeadsSwa;
}

// KV-B is dense, [head, key_nope + value, latent]. Its two slices have
// different orientations in absorbed attention. Neither is an EXL3 linear.
inline Hy4DeviceVector Kvb(const Hy4DeviceAttention& a, int heads) {
  const auto& w = a.kvb;
  if (w.in_dim != kKvLora || w.logical_out != heads * kExpandWidth || w.out_dim < w.logical_out)
    throw std::invalid_argument("Hy4.1: incompatible KV-B shape");
  if (w.exl3_k || !(w.weight_f32 || w.weight_f16 || w.weight_bf16) ||
      !(a.sinks.f32 || a.sinks.f16 || a.sinks.bf16))
    throw std::invalid_argument("Hy4.1: missing dense KV-B or attention sinks");
  return {w.weight_f32, w.weight_f16, w.weight_bf16};
}

__device__ __forceinline__ float Read(Hy4DeviceVector v, int i) {
  if (v.f32) return v.f32[i];
  return v.f16 ? Hy4Half(v.f16[i]) : Hy4Bf16(v.bf16[i]);
}

__device__ __forceinline__ float Gate(float v, float gate) { return v * (1.f / (1.f + expf(-gate))); }

__device__ __forceinline__ int SlotOf(const Hy4BatchPlan& b, int row) {
  return b.slots == 1 ? 0 : b.row_slot[row];
}

__device__ __forceinline__ uint8_t* Page(const Hy4DeviceSlot& slot, Hy4FlashKvPaging paging, int source, int pos) {
  const uint32_t id = slot.page_ids[pos >> kHy4FlashKvPageShift];
  return slot.tables->kv[source][Hy4FlashGpuSegment(id)] +
         paging.KvOffset(Hy4FlashLocalPage(id), pos & kHy4FlashKvPageMask);
}

template <int Width>
__device__ __forceinline__ void Normalize(float* x, const uint16_t* gain, bool exact, float* red) {
  const int tid = threadIdx.x;
  float sum = 0.f;
  if (exact) {
    if (!tid) {
#pragma clang loop unroll_count(8)
      for (int i = 0; i < Width; ++i) sum += x[i] * x[i];
      red[0] = sum;
    }
    __syncthreads();
    sum = red[0];
  } else {
#pragma unroll
    for (int i = tid; i < Width; i += 256) sum += x[i] * x[i];
    sum = BlockSum<256>(sum, red);
  }
  const float inv = 1.f / sqrtf(sum / float(Width) + 1e-5f);
#pragma unroll
  for (int i = tid; i < Width; i += 256) x[i] = x[i] * inv * Hy4Bf16(gain[i]);
}

__global__ void __launch_bounds__(256) Hy4MlaQueryNormKernel(MatrixRows query, const uint16_t* gain, bool exact) {
  __shared__ float red[8];
  Normalize<kQLora>(query[blockIdx.x], gain, exact, red);
}

// The reductions use complete waves, including the masked lanes. The DPP
// exchange stays inside a power-of-two subgroup and does not read LDS.
template <int Lanes, bool Maximum>
__device__ __forceinline__ float Reduce(float v) {
  const float other = XorLaneMov<Lanes / 2>(v);
  const float pair = Maximum ? fmaxf(v, other) : v + other;
  if constexpr (Lanes == 2) return pair;
  else return Reduce<Lanes / 2, Maximum>(pair);
}

template <Hy4KvTier Tier>
__device__ __forceinline__ void StoreKv(const float* x, uint8_t* dst) {
  const int tid = threadIdx.x;
  if constexpr (Tier == Hy4KvTier::kBf16) {
    for (int i = tid; i < kKvWidth; i += 256) reinterpret_cast<uint16_t*>(dst)[i] = Hy4BfBits(x[i]);
  } else {
    constexpr bool fp8 = Tier == Hy4KvTier::kFp8Latent;
#pragma unroll
    for (int i = tid; i < kKvLora; i += 256) {
      const float peak = Reduce<32, true>(fabsf(x[i]));
      const uint8_t code = Hy4ScaleCode(peak, fp8 ? 448.f : 127.f);
      if (!(i & 31)) dst[kKvLora + i / 32] = code;
      const float v = x[i] / Hy4Scale(code);
      if constexpr (fp8) dst[i] = Hy4EncodeFp8(v);
      else dst[i] = uint8_t(max(-127, min(127, __float2int_rn(v))));
    }
    if (tid < kRope) reinterpret_cast<uint16_t*>(dst + kRotaryOffset)[tid] = Fp16FromFloat(x[kKvLora + tid]);
  }
}

// The first block for a row normalizes the latent and rotates K. The remaining
// blocks rotate Q. Keep the FP32 latent and tail in the arena until ring commit.
template <Hy4KvTier Tier>
__global__ void __launch_bounds__(256) Hy4KvNormMRopeStoreKernel(
    Hy4BatchPlan batch, Hy4FlashKvPaging paging, MatrixRows query, MatrixRows kv, const uint16_t* gain,
    const Hy4Axes* axes, const double* inv_freq, int source, bool exact) {
  const int row = blockIdx.x, s = SlotOf(batch, row), tid = threadIdx.x;
  const auto& slot = batch.slot[s];
  const int base = batch.row_off[s], local = row - base;
  const auto a = Hy4RowAxes(slot, local, axes ? axes + base : nullptr);
  if (blockIdx.y) {
    const int h = (blockIdx.y - 1) * 8 + tid / 32;
    Hy4RotatePair(query[row] + h * kQkHead + kNope, tid & 31, a, inv_freq);
    return;
  }
  __shared__ float red[8];
  float* x = kv[row];
  Normalize<kKvLora>(x, gain, exact, red);
  if (tid < 32) Hy4RotatePair(x + kKvLora, tid, a, inv_freq);
  if (source < 0) return;
  __syncthreads();
  StoreKv<Tier>(x, Page(slot, paging, source, *slot.pos_dev + local));
}

using Pack8 = uint16_t __attribute__((ext_vector_type(8)));
using Frag = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));

// A staged SWA row must round exactly as if an earlier pass had committed it.
// For sparse attention even this pass's rows come from the actual page format.
struct KvRef {
  const uint8_t* bytes;
  const float* staged;

  __device__ __forceinline__ float Bf(int d) const {
    return Hy4Bf16(staged ? Hy4BfBits(staged[d]) : reinterpret_cast<const uint16_t*>(bytes)[d]);
  }

  template <Hy4KvTier Tier>
  __device__ __forceinline__ Pack8 Load(int d) const {
    Pack8 v;
    if constexpr (Tier == Hy4KvTier::kBf16) {
      if (!staged) return *reinterpret_cast<const Pack8*>(reinterpret_cast<const uint16_t*>(bytes) + d);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = Hy4BfBits(staged[d + i]);
    } else if (d < kKvLora) {
      const uint8_t sc = bytes[kKvLora + d / 32];
      const uint2 raw = *reinterpret_cast<const uint2*>(bytes + d);
      if constexpr (Tier == Hy4KvTier::kFp8Latent) {
        if (sc >= 10u && sc <= 239u) {
          const uint32_t base = uint32_t(sc - 7u) << 7;
          auto unpack4 = [&](uint32_t word, int off) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const uint32_t b = (word >> (k * 8)) & 0xffu;
              const uint32_t m = b & 127u;
              const uint32_t s = (b & 128u) << 8;
              uint32_t mag;
              if (m >= 8u && m < 127u) {
                mag = (m << 4) + base;
              } else if (m == 0u) {
                mag = 0u;
              } else if (m < 8u) {
                const int lz = __clz(m);
                mag = base + uint32_t((29 - lz) << 7) + ((m << (lz - 24)) & 0x70u);
              } else {
                mag = 0x7fc0u;
              }
              v[off + k] = uint16_t(s | mag);
            }
          };
          unpack4(raw.x, 0);
          unpack4(raw.y, 4);
        } else {
          const float scale = Hy4Scale(sc);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            v[i] = Hy4BfBits(Hy4Fp8(uint8_t(raw.x >> (i * 8))) * scale);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            v[4 + i] = Hy4BfBits(Hy4Fp8(uint8_t(raw.y >> (i * 8))) * scale);
        }
      } else {
        const float scale = Hy4Scale(sc);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          v[i] = Hy4BfBits(float(int8_t(raw.x >> (i * 8))) * scale);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          v[4 + i] = Hy4BfBits(float(int8_t(raw.y >> (i * 8))) * scale);
      }
    } else {
      const auto* pe = reinterpret_cast<const uint16_t*>(bytes + kRotaryOffset);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = Hy4BfBits(Hy4Half(pe[d - kKvLora + i]));
    }
    return v;
  }
};

struct Cache {
  Hy4DeviceSlot slot;
  Hy4FlashKvPaging paging;
  MatrixRows kv;
  int base, first, source, ring;

  template <Hy4KvTier Tier = Hy4KvTier::kBf16>
  __device__ __forceinline__ KvRef Row(int pos) const {
    if (Tier != Hy4KvTier::kBf16 || source >= 0) return {Page(slot, paging, source, pos), nullptr};
    if (pos >= first) return {nullptr, kv[base + pos - first]};
    return {reinterpret_cast<const uint8_t*>(slot.swa[ring * kSwaWindow + (pos & (kSwaWindow - 1))]), nullptr};
  }
};

struct History {
  MatrixRows kv;
  Hy4FlashKvPaging paging;
  int source, ring;
  const int32_t* groups;
  int group_stride;

  __device__ __forceinline__ Cache ForSlot(const Hy4DeviceSlot& slot, int base) const {
    return {slot, paging, kv, base, *slot.pos_dev, source, ring};
  }
};

inline History HistoryFor(const Hy4Pass& p, int layer) {
  const auto& l = p.workspace.layout;
  return {RowsOf(p, l.kv), p.paging, kSparseSource[layer], kSwaRing[layer],
          Sparse(layer) ? Hy4Ptr<int32_t>(p, l.index_groups) : nullptr, Hy4Stride(l.index_groups)};
}

struct Selection {
  Cache cache;
  const int32_t* ids;
  int pos, count;

  __device__ __forceinline__ int Token(int i) const {
    if (i >= count) return -1;
    if (!ids) return pos + 1 - count + i;
    const int group = ids[i / kIdxGroup];
    if (group < 0 || group > pos / kIdxGroup) return -1;
    const int token = group * kIdxGroup + i % kIdxGroup;
    return token <= pos ? token : -1;
  }
};

__device__ __forceinline__ Selection Select(const History& history, const Hy4BatchPlan& batch, int row) {
  const int s = SlotOf(batch, row);
  const auto cache = history.ForSlot(batch.slot[s], batch.row_off[s]);
  const int pos = cache.first + row - cache.base;
  const auto* ids = history.groups ? history.groups + row * history.group_stride : nullptr;
  const int count = ids ? min(pos / kIdxGroup, kIdxTopK) * kIdxGroup + pos % kIdxGroup + 1 : min(pos + 1, kSwaWindow);
  return {cache, ids, pos, count};
}

// Each lane owns a column of W_K. Pack the fast query and its rotary tail
// together, so a 16-head tile reads just 18 KiB and needs no query LDS.
template <bool Exact, int R>
__global__ void __launch_bounds__(128) Hy4MlaAbsorbQKernel(
    Hy4DeviceVector w, MatrixRows q, MatrixRows absorbed, int rows) {
  const int h = blockIdx.y, r0 = blockIdx.z * R, col = blockIdx.x * 128 + threadIdx.x;
  float sums[R] = {};
#pragma clang loop unroll_count(4)
  for (int d = 0; d < kNope; ++d) {
    const float weight = Read(w, (h * kExpandWidth + d) * kKvLora + col);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r0 + r < rows) sums[r] += q[r0 + r][h * kQkHead + d] * weight;
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (r0 + r >= rows) continue;
    if constexpr (Exact) {
      absorbed[r0 + r][h * kKvLora + col] = sums[r];
    } else {
      auto* dst = reinterpret_cast<uint16_t*>(absorbed[r0 + r]) + h * kKvWidth;
      dst[col] = Hy4BfBits(sums[r]);
      if (col < kRope) dst[kKvLora + col] = Hy4BfBits(q[r0 + r][h * kQkHead + kNope + col]);
    }
  }
}

// A wave reads 128 contiguous bytes of W_K per channel. Each lane owns two
// columns, so it can reuse each query element without splitting either sum.
template <int R, bool IsBf16 = false>
__global__ void __launch_bounds__(128) Hy4MlaAbsorbQF16Kernel(
    const uint16_t* w, MatrixRows q, MatrixRows absorbed, int rows) {
  const int h = blockIdx.z, r0 = blockIdx.y * R, tid = threadIdx.x;
  const int col = 2 * (blockIdx.x * 128 + tid);
  alignas(16) __shared__ float query[R][kQkHead];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = min(r0 + r, rows - 1);
    __builtin_memcpy(&query[r][2 * tid], q[row] + h * kQkHead + 2 * tid, 2 * sizeof(float));
  }
  constexpr int ahead = R == 1 ? 16 : 4, hint = R == 1 ? kCacheSlcDlc : kCacheDefault;
  static_assert(kNope % ahead == 0 && kRope <= 128);
  const auto* wk = w + h * kExpandWidth * kKvLora;
  const auto rs = StreamRsrc(reinterpret_cast<const uint32_t*>(wk), kNope * kKvLora * sizeof(uint16_t));
  auto load = [&](int d) {
    return __builtin_amdgcn_raw_buffer_load_b32(rs, (d * kKvLora + col) * sizeof(uint16_t), 0, hint);
  };
  uint32_t next[ahead];
#pragma unroll
  for (int i = 0; i < ahead; ++i) next[i] = load(i);
  GemmGroupSync();
  float sums[R][2]{};
#pragma clang loop unroll_count(1)
  for (int d = 0; d < kNope; d += ahead) {
#pragma unroll
    for (int i = 0; i < ahead; ++i) {
      const uint32_t pair = next[i];
      next[i] = load(d + ahead + i);
      const float lo = IsBf16 ? Hy4Bf16(uint16_t(pair)) : Hy4Half(uint16_t(pair));
      const float hi = IsBf16 ? Hy4Bf16(uint16_t(pair >> 16)) : Hy4Half(uint16_t(pair >> 16));
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float x = query[r][d + i];
        sums[r][0] += x * lo;
        sums[r][1] += x * hi;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (r0 + r >= rows) continue;
    auto* dst = reinterpret_cast<uint16_t*>(absorbed[r0 + r]) + h * kKvWidth;
    const uint16_t pair[2] = {Hy4BfBits(sums[r][0]), Hy4BfBits(sums[r][1])};
    __builtin_memcpy(dst + col, pair, sizeof(pair));
    if (!blockIdx.x && tid < kRope) dst[kKvLora + tid] = Hy4BfBits(query[r][kNope + tid]);
  }
}

__device__ __forceinline__ Frag Load16(const uint16_t* src) {
  Frag f;
  __builtin_memcpy(&f, src, sizeof(f));
  return f;
}

__device__ __forceinline__ Acc Mma(Frag a, Frag b, Acc c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

// Prefill BF16 WMMA Q absorption: [rows, 192] x [192, 512] per head (64x64 tile, 4 waves, 6 KiB LDS).
template <bool IsBf16>
__global__ void __launch_bounds__(128) Hy4MlaAbsorbQWmmaKernel(
    const uint16_t* w, MatrixRows q, MatrixRows absorbed, int rows, int h_offset = 0, int dst_byte_offset = 0) {
  const int h_local = blockIdx.z, h = h_offset + h_local, r0 = blockIdx.y * 64, c0 = blockIdx.x * 64;
  const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 15, parity = (tid >> 4) & 1;
  alignas(16) __shared__ uint16_t s_q[64][16 + 8];
  alignas(16) __shared__ uint16_t s_w[64][16 + 8];
  Acc acc[4]{};
  const int qr = tid >> 1, qd = (tid & 1) * 8;
  const int wd = tid >> 3, wc = (tid & 7) * 8;
  const int qrow = min(r0 + qr, rows - 1);
  const float* qsrc = q[qrow] + h * kQkHead;
  const uint16_t* wk = w + (h * kExpandWidth) * kKvLora + c0 + wc;
#pragma clang loop unroll_count(1)
  for (int d0 = 0; d0 < kNope; d0 += 16) {
    Pack8 qv;
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = Hy4BfBits(qsrc[d0 + qd + i]);
    *reinterpret_cast<Pack8*>(&s_q[qr][qd]) = qv;
    const Pack8 wv = *reinterpret_cast<const Pack8*>(wk + (d0 + wd) * kKvLora);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      s_w[wc + i][wd] = IsBf16 ? wv[i] : Hy4BfBits(Hy4Half(wv[i]));
    GemmGroupSync();
    const Frag bf = Load16(s_w[wave * 16 + lane]);
#pragma unroll
    for (int b = 0; b < 4; ++b) acc[b] = Mma(Load16(s_q[16 * b + lane]), bf, acc[b]);
    GemmGroupSync();
  }
  const int col = c0 + wave * 16 + lane;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = r0 + 16 * b + 2 * z + parity;
      if (r < rows) {
        auto* dst = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(absorbed[r]) + dst_byte_offset) +
                    h_local * kKvWidth;
        dst[col] = Hy4BfBits(acc[b][z]);
      }
    }
  }
  if (!blockIdx.x && r0 + qr < rows) {
    auto* dst = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(absorbed[r0 + qr]) + dst_byte_offset) +
                h_local * kKvWidth + kKvLora + (tid & 1) * 32;
    const float* rsrc = q[r0 + qr] + h * kQkHead + kNope + (tid & 1) * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) dst[i] = Hy4BfBits(rsrc[i]);
  }
}

// The exact path parallelizes independent logits, not their reductions. Each
// lane takes the rotary dot first, then adds the 512 channels in order.
__global__ void __launch_bounds__(128) Hy4MlaExactScoreKernel(
    Hy4BatchPlan batch, History history, MatrixRows q, MatrixRows absorbed, int first_row, int capacity, float* scores) {
  const int h = blockIdx.y, row = first_row + blockIdx.z, i = blockIdx.x * 128 + threadIdx.x;
  const auto keys = Select(history, batch, row);
  if (i >= keys.count) return;
  const int pos = keys.Token(i);
  float sum = -INFINITY;
  if (pos >= 0) {
    const auto src = keys.cache.Row(pos);
    const float* rope = q[row] + h * kQkHead + kNope;
    const float* query = absorbed[row] + h * kKvLora;
    sum = 0.f;
#pragma clang loop unroll_count(8)
    for (int d = 0; d < kRope; ++d) sum += rope[d] * src.Bf(kKvLora + d);
#pragma clang loop unroll_count(8)
    for (int d = 0; d < kKvLora; ++d) sum += query[d] * src.Bf(d);
  }
  scores[(blockIdx.z * gridDim.y + h) * capacity + i] = sum * kAttentionScale;
}

__global__ void __launch_bounds__(256) Hy4MlaAbsorbedExactKernel(
    Hy4BatchPlan batch, History history, Hy4DeviceVector sinks, MatrixRows absorbed,
    int first_row, int capacity, const float* scores) {
  const int h = blockIdx.x, row = first_row + blockIdx.y, d = threadIdx.x;
  const auto keys = Select(history, batch, row);
  const float* logits = scores + (blockIdx.y * gridDim.x + h) * capacity;
  float peak = Read(sinks, h), denom = 1.f, a = 0.f, b = 0.f;
  for (int i = 0; i < keys.count; ++i) {
    const int token = keys.Token(i);
    if (token < 0) continue;
    const auto src = keys.cache.Row(token);
    const float x = logits[i], next = fmaxf(peak, x);
    const float old = expf(peak - next), prob = expf(x - next);
    a = a * old + prob * src.Bf(d);
    b = b * old + prob * src.Bf(d + 256);
    denom = denom * old + prob;
    peak = next;
  }
  float* dst = absorbed[row] + h * kKvLora;
  dst[d] = a / denom;
  dst[d + 256] = b / denom;
}

// Scores and probabilities have disjoint lifetimes. The low part keeps the
// probability rounding error out of long FP32 value accumulations.
template <int BC, int Parts>
union alignas(16) Tile {
  float score[Parts][16][BC];
  struct {
    uint16_t hi[16][BC];
    uint16_t lo[16][BC];
  } prob;
};

template <int BC, int Parts, int Lanes>
__device__ __forceinline__ void SoftmaxTile(Tile<BC, Parts>& tile, float (&x)[BC / Lanes],
                                            float& peak, float& denom, float* alpha) {
  const int row = threadIdx.x / Lanes, col = threadIdx.x % Lanes;
  float next = peak;
#pragma unroll
  for (int i = 0; i < BC / Lanes; ++i) next = fmaxf(next, x[i]);
  next = Reduce<Lanes, true>(next);
  const float old = peak == -INFINITY ? 0.f : peak == next ? 1.f : __expf(peak - next);
  float add = 0.f;
  GemmGroupSync();  // Finish the score reads before overwriting the LDS union.
#pragma unroll
  for (int i = 0; i < BC / Lanes; ++i) {
    const float p = x[i] == -INFINITY ? 0.f : x[i] == next ? 1.f : __expf(x[i] - next);
    const uint16_t hi = Hy4BfBits(p);
    tile.prob.hi[row][col + i * Lanes] = hi;
    tile.prob.lo[row][col + i * Lanes] = Hy4BfBits(p - Hy4Bf16(hi));
    add += p;
  }
  add = Reduce<Lanes, false>(add);
  if (!col) alpha[row] = old;
  denom = denom * old + add;
  peak = next;
}

// Each wave owns 64 value channels. A pair of adjacent columns shares
// the same dword reads for the register transpose of V.
__device__ __forceinline__ int ValueColumn(int i) {
  return __builtin_amdgcn_readfirstlane(threadIdx.x >> 5) * 64 + (i & ~1) * 16 + 2 * (threadIdx.x & 15) + (i & 1);
}

template <int BC, int Parts, int Pitch>
__device__ __forceinline__ void ValueTile(Acc (&acc)[4], const Tile<BC, Parts>& tile,
                                          const uint16_t (&v)[BC][Pitch], const float* alpha) {
  const int col = threadIdx.x & 15, parity = (threadIdx.x >> 4) & 1;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const float old = alpha[2 * z + parity];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][z] *= old;
  }
#pragma unroll
  for (int k = 0; k < BC; k += 16) {
    const Frag ph = Load16(tile.prob.hi[col] + k);
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      const int d = ValueColumn(i);
      Frag a, b;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const unsigned even = *reinterpret_cast<const unsigned*>(&v[k + 2 * j][d]);
        const unsigned odd = *reinterpret_cast<const unsigned*>(&v[k + 2 * j + 1][d]);
        reinterpret_cast<unsigned*>(&a)[j] = __builtin_amdgcn_perm(odd, even, 0x05040100u);
        reinterpret_cast<unsigned*>(&b)[j] = __builtin_amdgcn_perm(odd, even, 0x07060302u);
      }
      acc[i] = Mma(ph, a, acc[i]);
      acc[i + 1] = Mma(ph, b, acc[i + 1]);
      __builtin_amdgcn_sched_barrier(0);
    }
  }
}

struct alignas(16) Sparse32Shared {
  uint16_t kv[16][kKvWidth + 8];
  float score[2][4][16][16];
  uint16_t prob[2][16][16];
  float alpha[2][16];
  int valid[16];
};
static_assert(sizeof(Sparse32Shared) <= 29696);

// 32-head single-pass sparse prefill attention:
// Reads & unpacks each 16-key FP8/Q8/BF16 KV tile ONCE for all 32 heads,
// scores heads 0..15 (waves 0..3) and 16..31 (waves 4..7) with balanced 9-WMMA waves,
// shares V LDS transpose across both head groups, and writes absorbed directly (4 barriers/tile).
template <Hy4KvTier Tier>
__global__ void __launch_bounds__(256) Hy4MlaSparse32PrefillKernel(
    Hy4BatchPlan batch, History history, Hy4DeviceVector sinks, MatrixRows absorbed) {
  const int row = blockIdx.x;
  const int h = threadIdx.x >> 4, col = threadIdx.x & 15;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int g_score = wave >> 2, w_sub = wave & 3;
  const int lane = threadIdx.x & 15, parity = (threadIdx.x >> 4) & 1;
  const auto keys = Select(history, batch, row);

  // Balanced query layout: each of the 4 sub-waves owns 128 latent + 16 rotary channels (9 WMMAs/wave).
  const auto* qsrc = reinterpret_cast<const uint16_t*>(absorbed[row]) + (g_score * 16 + lane) * kKvWidth;
  Frag query[9];
#pragma unroll
  for (int i = 0; i < 8; ++i) query[i] = Load16(qsrc + w_sub * 128 + i * 16);
  query[8] = Load16(qsrc + kKvLora + w_sub * 16);

  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kScaleLog2 = kAttentionScale * kLog2E;
  __shared__ Sparse32Shared sm;
  float peak[2] = {Read(sinks, h) * kLog2E, Read(sinks, 16 + h) * kLog2E};
  float denom[2] = {1.f, 1.f};
  Acc acc[2][4]{};

  for (int start = 0; start < keys.count; start += 16) {
    // Load 16 KV rows ONCE for all 32 heads!
    {
      const int key = threadIdx.x >> 4, l16 = threadIdx.x & 15;
      const int token = keys.Token(start + key);
      if (!l16) sm.valid[key] = token >= 0;
      const auto ref = token >= 0 ? keys.cache.Row<Tier>(token) : KvRef{};
#pragma unroll
      for (int d = l16 * 8; d < kKvWidth; d += 128)
        *reinterpret_cast<Pack8*>(&sm.kv[key][d]) = token >= 0 ? ref.template Load<Tier>(d) : Pack8{};
    }
    GemmGroupSync();

    // Score BOTH 16-head groups simultaneously across all 8 waves (9 WMMAs/wave, <=217 VGPRs -> 2 WGs/CU)!
    {
      Acc sc{};
      const uint16_t* kvp = sm.kv[lane];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        sc = Mma(query[i], Load16(kvp + w_sub * 128 + i * 16), sc);
      sc = Mma(query[8], Load16(kvp + kKvLora + w_sub * 16), sc);
#pragma unroll
      for (int z = 0; z < 8; ++z) sm.score[g_score][w_sub][2 * z + parity][lane] = sc[z];
    }
    GemmGroupSync();

    // Softmax for both head groups (prob is separate from score -> no extra barrier!)
    float log0 = -INFINITY, log1 = -INFINITY;
    if (sm.valid[col]) {
      const auto& s0 = sm.score[0];
      const auto& s1 = sm.score[1];
      log0 = (s0[0][h][col] + s0[1][h][col] + s0[2][h][col] + s0[3][h][col]) * kScaleLog2;
      log1 = (s1[0][h][col] + s1[1][h][col] + s1[2][h][col] + s1[3][h][col]) * kScaleLog2;
    }
    auto do_soft = [&](int g, float x) {
      const float next = Reduce<16, true>(fmaxf(peak[g], x));
      const float old = (peak[g] == -INFINITY) ? 0.f : (peak[g] == next ? 1.f : exp2f(peak[g] - next));
      const float p = (x == -INFINITY) ? 0.f : (x == next ? 1.f : exp2f(x - next));
      sm.prob[g][h][col] = Hy4BfBits(p);
      const float add = Reduce<16, false>(p);
      if (!col) sm.alpha[g][h] = old;
      denom[g] = denom[g] * old + add;
      peak[g] = next;
    };
    do_soft(0, log0);
    do_soft(1, log1);
    GemmGroupSync();

    // Rescale accumulators and apply ValueTile sharing V transpose across BOTH head groups!
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const float old = sm.alpha[g][2 * z + parity];
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i][z] *= old;
      }
    }
    const Frag p0 = Load16(sm.prob[0][lane]);
    const Frag p1 = Load16(sm.prob[1][lane]);
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      const int d = ValueColumn(i);
      Frag a, b;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const unsigned even = *reinterpret_cast<const unsigned*>(&sm.kv[2 * j][d]);
        const unsigned odd = *reinterpret_cast<const unsigned*>(&sm.kv[2 * j + 1][d]);
        reinterpret_cast<unsigned*>(&a)[j] = __builtin_amdgcn_perm(odd, even, 0x05040100u);
        reinterpret_cast<unsigned*>(&b)[j] = __builtin_amdgcn_perm(odd, even, 0x07060302u);
      }
      acc[0][i] = Mma(p0, a, acc[0][i]);
      acc[0][i + 1] = Mma(p0, b, acc[0][i + 1]);
      acc[1][i] = Mma(p1, a, acc[1][i]);
      acc[1][i + 1] = Mma(p1, b, acc[1][i + 1]);
      __builtin_amdgcn_sched_barrier(0);
    }
    GemmGroupSync();
  }

  if (!col) {
    sm.alpha[0][h] = 1.f / denom[0];
    sm.alpha[1][h] = 1.f / denom[1];
  }
  GemmGroupSync();
#pragma unroll
  for (int g = 0; g < 2; ++g) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int hh = g * 16 + 2 * z + parity;
      const float inv = sm.alpha[g][2 * z + parity];
      float* dst = absorbed[row] + hh * kKvLora;
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[ValueColumn(i)] = acc[g][i][z] * inv;
    }
  }
}

struct alignas(16) SplitShared {
  uint16_t kv[16][kKvWidth + 8];
  Tile<16, 4> tile;
  float alpha[16];
  int valid[16];
};
static_assert(sizeof(SplitShared) <= 23712);

template <Hy4KvTier Tier>
__device__ __forceinline__ void LoadSplitKv(SplitShared& sm, const Selection& keys, int start) {
  const int key = threadIdx.x >> 4, lane = threadIdx.x & 15;
  const int token = keys.Token(start + key);
  if (!lane) sm.valid[key] = token >= 0;
  const auto ref = token >= 0 ? keys.cache.Row<Tier>(token) : KvRef{};
#pragma unroll
  for (int d = lane * 8; d < kKvWidth; d += 128) {
    *reinterpret_cast<Pack8*>(&sm.kv[key][d]) = token >= 0 ? ref.template Load<Tier>(d) : Pack8{};
  }
}

// Four waves reduce independent 128-channel slices. Wave zero also scores
// the shared 64-channel rotary tail. All eight waves compute P times C.
__device__ __forceinline__ void ScoreSplit(SplitShared& sm, const Frag (&query)[12]) {
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int lane = threadIdx.x & 15, parity = (threadIdx.x >> 4) & 1;
  if (wave >= 4) return;
  Acc score = {};
#pragma unroll
  for (int i = 0; i < 8; ++i)
    score = Mma(query[i], Load16(sm.kv[lane] + wave * 128 + i * 16), score);
  if (!wave) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      score = Mma(query[8 + i], Load16(sm.kv[lane] + kKvLora + i * 16), score);
  }
#pragma unroll
  for (int z = 0; z < 8; ++z) sm.tile.score[wave][2 * z + parity][lane] = score[z];
}

template <Hy4KvTier Tier>
__global__ void __launch_bounds__(256) Hy4MlaAbsorbedSplitKernel(
    Hy4BatchPlan batch, History history, MatrixRows absorbed, int first_row, float* partial) {
  const int h0 = blockIdx.y * 16, row = first_row + blockIdx.z;
  const int h = threadIdx.x >> 4, col = threadIdx.x & 15;
  const auto keys = Select(history, batch, row);
  // A long sparse prefill reuses this query for up to 128 consecutive key tiles.
  const auto* src = reinterpret_cast<const uint16_t*>(absorbed[row]) + (h0 + col) * kKvWidth;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  Frag query[12];
  if (wave < 4) {
#pragma unroll
    for (int i = 0; i < 8; ++i) query[i] = Load16(src + wave * 128 + i * 16);
    if (!wave) {
#pragma unroll
      for (int i = 0; i < 4; ++i) query[8 + i] = Load16(src + kKvLora + i * 16);
    }
  }
  __shared__ SplitShared sm;
  float peak = -INFINITY, denom = 0.f;
  Acc acc[4] = {};
  for (int start = blockIdx.x * 16; start < keys.count; start += gridDim.x * 16) {
    LoadSplitKv<Tier>(sm, keys, start);
    GemmGroupSync();
    ScoreSplit(sm, query);
    GemmGroupSync();
    const auto& s = sm.tile.score;
    const float dot = s[0][h][col] + s[1][h][col] + s[2][h][col] + s[3][h][col];
    float logits[1] = {sm.valid[col] ? dot * kAttentionScale : -INFINITY};
    SoftmaxTile<16, 4, 16>(sm.tile, logits, peak, denom, sm.alpha);
    GemmGroupSync();
    ValueTile(acc, sm.tile, sm.kv, sm.alpha);
    GemmGroupSync();
  }
  const int stride = gridDim.x * kPartWidth;
  float* dst = partial + (blockIdx.z * gridDim.y * 16 + h0) * stride + blockIdx.x * kPartWidth;
  if (!col) {
    dst[h * stride] = peak;
    dst[h * stride + 1] = denom;
  }
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int hh = 2 * z + (h & 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[hh * stride + 2 + ValueColumn(i)] = acc[i][z];
  }
}

// No worker sees the sink. It has zero value and contributes one term to
// the denominator here, even when some splits have no active keys.
__global__ void __launch_bounds__(256) Hy4MlaAbsorbedMergeKernel(
    Hy4DeviceVector sinks, const float* partial, int splits, MatrixRows absorbed, int first_row) {
  const int h = blockIdx.x, row = first_row + blockIdx.y, d = threadIdx.x;
  const float* src = partial + (blockIdx.y * gridDim.x + h) * splits * kPartWidth;
  __shared__ float weights[16];
  __shared__ float norm;
  if (!d) {
    const float sink = Read(sinks, h);
    float peak = sink;
    for (int i = 0; i < splits; ++i) peak = fmaxf(peak, src[i * kPartWidth]);
    float denom = expf(sink - peak);
    for (int i = 0; i < splits; ++i) {
      const float* p = src + i * kPartWidth;
      weights[i] = p[1] > 0.f ? expf(p[0] - peak) : 0.f;
      denom += p[1] * weights[i];
    }
    norm = 1.f / denom;
  }
  __syncthreads();
  float a = 0.f, b = 0.f;
  for (int i = 0; i < splits; ++i) {
    const float* p = src + i * kPartWidth + 2;
    a += weights[i] * p[d];
    b += weights[i] * p[d + 256];
  }
  float* dst = absorbed[row] + h * kKvLora;
  dst[d] = a * norm;
  dst[d + 256] = b * norm;
}

// Eight waves share one FP32 latent tile. Each lane reuses its element for
// four adjacent outputs, but each output keeps the original lane + 32*k order.
inline constexpr int kValueCols = 4, kValueTile = 8 * kValueCols;
static_assert(kVHead % kValueTile == 0);

template <int R, bool IsBf16 = false>
__global__ void __launch_bounds__(256) Hy4MlaValueProjGateF16Kernel(
    const uint16_t* w, MatrixRows absorbed, MatrixRows gate, MatrixRows out, int rows) {
  const int h = blockIdx.y, r0 = blockIdx.z * R, lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int v0 = blockIdx.x * kValueTile + wave * kValueCols;
  const auto* src = w + (h * kExpandWidth + kNope + v0) * kKvLora + lane;
  alignas(16) __shared__ float latent[R][kKvLora];
  const int pair = 2 * threadIdx.x;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    // Pad only the last tile. No padded row reaches the gate or the output.
    const int row = min(r0 + r, rows - 1);
    __builtin_memcpy(&latent[r][pair], absorbed[row] + h * kKvLora + pair, 2 * sizeof(float));
  }
  GemmGroupSync();
  float sums[R][kValueCols]{};
#pragma clang loop unroll_count(4)
  for (int k = 0; k < kKvLora; k += 32) {
    float weight[kValueCols];
#pragma unroll
    for (int c = 0; c < kValueCols; ++c)
      weight[c] = IsBf16 ? Hy4Bf16(src[c * kKvLora + k]) : Hy4Half(src[c * kKvLora + k]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float x = latent[r][k + lane];
#pragma unroll
      for (int c = 0; c < kValueCols; ++c) sums[r][c] += x * weight[c];
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (r0 + r >= rows) continue;
#pragma unroll
    for (int c = 0; c < kValueCols; ++c) sums[r][c] = WaveSum(sums[r][c]);
    if (!lane) {
#pragma unroll
      for (int c = 0; c < kValueCols; ++c) {
        const int j = h * kVHead + v0 + c;
        out[r0 + r][j] = Gate(sums[r][c], gate[r0 + r][j]);
      }
    }
  }
}

// Prefill BF16 WMMA Value projection + Gate: [rows, 512] x [512, 256]^T per head (64x64 tile, 4 waves, 5 KiB LDS).
template <bool IsBf16>
__global__ void __launch_bounds__(128) Hy4MlaValueProjGateWmmaKernel(
    const uint16_t* w, MatrixRows absorbed, MatrixRows gate, MatrixRows out, int rows, int h_offset = 0) {
  const int h = h_offset + blockIdx.z, r0 = blockIdx.y * 64, v0 = blockIdx.x * 64;
  const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 15, parity = (tid >> 4) & 1;
  alignas(16) __shared__ uint16_t s_a[64][32 + 8];
  Acc acc[4]{};
  const int ar = tid >> 1, ak = (tid & 1) * 16;
  const int arow = min(r0 + ar, rows - 1);
  const float* asrc = absorbed[arow] + h * kKvLora;
  const int v = v0 + wave * 16 + lane;
  const uint16_t* wrow = w + (h * kExpandWidth + kNope + v) * kKvLora;
#pragma clang loop unroll_count(1)
  for (int k0 = 0; k0 < kKvLora; k0 += 32) {
#pragma unroll
    for (int g = 0; g < 16; g += 8) {
      Pack8 av;
#pragma unroll
      for (int i = 0; i < 8; ++i) av[i] = Hy4BfBits(asrc[k0 + ak + g + i]);
      *reinterpret_cast<Pack8*>(&s_a[ar][ak + g]) = av;
    }
    GemmGroupSync();
#pragma unroll
    for (int dk = 0; dk < 32; dk += 16) {
      Frag bf;
      if constexpr (IsBf16) {
        bf = Load16(wrow + k0 + dk);
      } else {
        const auto* p16 = wrow + k0 + dk;
#pragma unroll
        for (int i = 0; i < 16; ++i) bf[i] = short(Hy4BfBits(Hy4Half(p16[i])));
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) acc[b] = Mma(Load16(s_a[16 * b + lane] + dk), bf, acc[b]);
    }
    GemmGroupSync();
  }
#pragma unroll
  for (int b = 0; b < 4; ++b) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = r0 + 16 * b + 2 * z + parity;
      if (r < rows) {
        const int j = h * kVHead + v;
        out[r][j] = Gate(acc[b][z], gate[r][j]);
      }
    }
  }
}

template <bool Exact, int R>
__global__ void __launch_bounds__(256) Hy4MlaValueProjGateKernel(
    Hy4DeviceVector w, MatrixRows absorbed, MatrixRows gate, MatrixRows out, int rows) {
  const int h = blockIdx.y, r0 = blockIdx.z * R, lane = threadIdx.x & 31;
  const int v = Exact ? int(threadIdx.x) : int(blockIdx.x * 8 + threadIdx.x / 32);
  const int off = (h * kExpandWidth + kNope + v) * kKvLora;
  float sums[R] = {};
#pragma clang loop unroll_count(8)
  for (int d = Exact ? 0 : lane; d < kKvLora; d += Exact ? 1 : 32) {
    const float weight = Read(w, off + d);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r0 + r < rows) sums[r] += absorbed[r0 + r][h * kKvLora + d] * weight;
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (r0 + r >= rows) continue;
    const float sum = Exact ? sums[r] : WaveSum(sums[r]);
    const int j = h * kVHead + v;
    if (Exact || !lane) out[r0 + r][j] = Gate(sum, gate[r0 + r][j]);
  }
}

inline void RunExact(const Hy4Pass& p, int heads, History history, Hy4DeviceVector sinks,
                     MatrixRows query, MatrixRows absorbed) {
  // Reuse the split buffer for scalar logits. No score or key order depends on
  // the strip size. The sparse stride includes 256 B of bank padding.
  const auto region = p.workspace.layout.split_partials;
  float* scores = Hy4Ptr(p, region);
  const int count = history.source >= 0 ? kIdxTokens : kSwaWindow;
  const int width = count + (history.source >= 0 ? 64 : 0);
  const int strip = int(region.bytes / (heads * width * sizeof(float)));
  if (!strip) throw std::invalid_argument("Hy4.1: exact MLA workspace is too small");
  for (int first = 0; first < p.batch.rows; first += strip) {
    const int n = std::min(strip, p.batch.rows - first);
    Hy4MlaExactScoreKernel<<<dim3(count / 128, heads, n), 128, 0, p.stream>>>(
        p.batch, history, query, absorbed, first, width, scores);
    HIP_OK(hipGetLastError());
    Hy4MlaAbsorbedExactKernel<<<dim3(heads, n), 256, 0, p.stream>>>(
        p.batch, history, sinks, absorbed, first, width, scores);
    HIP_OK(hipGetLastError());
  }
}

template <Hy4KvTier Tier>
inline void RunSplits(const Hy4Pass& p, int heads, History history, Hy4DeviceVector sinks, MatrixRows absorbed) {
  // 32-head single-pass sparse prefill kernel: loads KV ONCE for all 32 heads, 0 idle waves, 0 merge kernel!
  if (!p.DecodeMath() && heads == kHeadsSparse && p.batch.rows >= 32) {
    Hy4MlaSparse32PrefillKernel<Tier><<<p.batch.rows, 256, 0, p.stream>>>(p.batch, history, sinks, absorbed);
    HIP_OK(hipGetLastError());
    return;
  }
  // The split count sets the softmax merge order. Use one-row geometry for
  // every decode slot, including the other rows of a speculative pass.
  const int groups = heads / 16, blocks = groups * (p.DecodeMath() ? 1 : p.batch.rows);
  const int splits = std::min(heads == kHeadsSparse ? 16 : 8, (64 + blocks - 1) / blocks);
  const auto region = p.workspace.layout.split_partials;
  float* partial = Hy4Ptr(p, region);
  const int strip = int(region.bytes / (heads * splits * kPartWidth * sizeof(float)));
  if (!strip) throw std::invalid_argument("Hy4.1: split MLA workspace is too small");
  for (int first = 0; first < p.batch.rows; first += strip) {
    const int n = std::min(strip, p.batch.rows - first);
    Hy4MlaAbsorbedSplitKernel<Tier><<<dim3(splits, groups, n), 256, 0, p.stream>>>(
        p.batch, history, absorbed, first, partial);
    HIP_OK(hipGetLastError());
    Hy4MlaAbsorbedMergeKernel<<<dim3(heads, n), 256, 0, p.stream>>>(sinks, partial, splits, absorbed, first);
    HIP_OK(hipGetLastError());
  }
}

template <bool Exact, int R>
inline void RunAbsorbed(const Hy4DeviceAttention& a, int layer, int heads, const Hy4Pass& p) {
  const auto& l = p.workspace.layout;
  const auto query = RowsOf(p, l.query), absorbed = RowsOf(p, l.absorbed);
  const auto history = HistoryFor(p, layer);
  const auto w = Kvb(a, heads);
  const int tiles = (p.batch.rows + R - 1) / R;
  if (!Exact && !w.f32 && p.batch.rows >= 32 && (w.bf16 || w.f16)) {
    const dim3 qgrid(kKvLora / 64, (p.batch.rows + 63) / 64, heads);
    if (w.bf16) Hy4MlaAbsorbQWmmaKernel<true><<<qgrid, 128, 0, p.stream>>>(w.bf16, query, absorbed, p.batch.rows);
    else Hy4MlaAbsorbQWmmaKernel<false><<<qgrid, 128, 0, p.stream>>>(w.f16, query, absorbed, p.batch.rows);
  } else if (!Exact && !w.f32 && w.bf16 && !(uintptr_t(w.bf16) % 4)) {
    Hy4MlaAbsorbQF16Kernel<R, true><<<dim3(kKvLora / 256, tiles, heads), 128, 0, p.stream>>>(
        w.bf16, query, absorbed, p.batch.rows);
  } else if (!Exact && !w.f32 && w.f16 && !(uintptr_t(w.f16) % 4)) {
    Hy4MlaAbsorbQF16Kernel<R, false><<<dim3(kKvLora / 256, tiles, heads), 128, 0, p.stream>>>(
        w.f16, query, absorbed, p.batch.rows);
  } else {
    Hy4MlaAbsorbQKernel<Exact, R><<<dim3(kKvLora / 128, heads, tiles), 128, 0, p.stream>>>(
        w, query, absorbed, p.batch.rows);
  }
  HIP_OK(hipGetLastError());
  if constexpr (Exact) {
    RunExact(p, heads, history, a.sinks, query, absorbed);
  } else if (!Sparse(layer) || p.paging.tier == Hy4KvTier::kBf16) {
    RunSplits<Hy4KvTier::kBf16>(p, heads, history, a.sinks, absorbed);
  } else if (p.paging.tier == Hy4KvTier::kFp8Latent) {
    RunSplits<Hy4KvTier::kFp8Latent>(p, heads, history, a.sinks, absorbed);
  } else {
    RunSplits<Hy4KvTier::kQ8Latent>(p, heads, history, a.sinks, absorbed);
  }
  const auto gate = RowsOf(p, l.gate), out = RowsOf(p, l.attention);
  if (!Exact && !w.f32 && p.batch.rows >= 32 && (w.bf16 || w.f16)) {
    const dim3 vgrid(kVHead / 64, (p.batch.rows + 63) / 64, heads);
    if (w.bf16) Hy4MlaValueProjGateWmmaKernel<true><<<vgrid, 128, 0, p.stream>>>(w.bf16, absorbed, gate, out, p.batch.rows);
    else Hy4MlaValueProjGateWmmaKernel<false><<<vgrid, 128, 0, p.stream>>>(w.f16, absorbed, gate, out, p.batch.rows);
  } else if (!Exact && !w.f32 && w.bf16) {
    Hy4MlaValueProjGateF16Kernel<R, true><<<dim3(kVHead / kValueTile, heads, tiles), 256, 0, p.stream>>>(
        w.bf16, absorbed, gate, out, p.batch.rows);
  } else if (!Exact && !w.f32 && w.f16) {
    Hy4MlaValueProjGateF16Kernel<R, false><<<dim3(kVHead / kValueTile, heads, tiles), 256, 0, p.stream>>>(
        w.f16, absorbed, gate, out, p.batch.rows);
  } else {
    Hy4MlaValueProjGateKernel<Exact, R><<<dim3(Exact ? 1 : kVHead / 8, heads, tiles), 256, 0, p.stream>>>(
        w, absorbed, gate, out, p.batch.rows);
  }
  HIP_OK(hipGetLastError());
}

}  // namespace mla_detail

inline void LaunchHy4MlaProject(const Hy4DeviceAttention& a, int layer, const double* inv_freq, const Hy4Pass& p) {
  using namespace mla_detail;
  const int heads = HeadCount(layer, p);
  const auto& l = p.workspace.layout;
  if (a.qa.in_dim != kHidden || a.qa.logical_out != kQLora || a.qb.in_dim != kQLora ||
      a.qb.logical_out != heads * kQkHead || a.kva.in_dim != kHidden || a.kva.logical_out != kKvWidth ||
      a.gate.in_dim != kHidden || a.gate.logical_out != heads * kVHead)
    throw std::invalid_argument("Hy4.1: incompatible attention projections");
  const auto x = RowsOf(p, l.normalized), q = RowsOf(p, l.query);
  const auto ql = RowsOf(p, l.q_latent), kv = RowsOf(p, l.kv);
  const bool share_x_rot = !p.exact_mode && a.qa.fitq2_code_id && a.kva.fitq2_code_id && a.gate.fitq2_code_id &&
                           a.qa.in_scale == a.kva.in_scale && a.qa.in_scale == a.gate.in_scale &&
                           (!p.DecodeMath() ? (p.batch.rows >= 64) : (p.batch.rows <= kVerifyRows));
  Linear(a.qa, x, ql, p);
  if (share_x_rot) {
    // Reuse rotated x in s.xh for kva and gate before qb overwrites s.xh!
    Linear(a.kva, x, kv, p, true);
    Linear(a.gate, x, RowsOf(p, l.gate), p, true);
  }
  Hy4MlaQueryNormKernel<<<p.batch.rows, 256, 0, p.stream>>>(ql, a.q_norm_bf16, p.exact_mode);
  HIP_OK(hipGetLastError());
  Linear(a.qb, ql, q, p);
  if (!share_x_rot) Linear(a.kva, x, kv, p);
  const auto rotate = [&]<Hy4KvTier Tier>() {
    Hy4KvNormMRopeStoreKernel<Tier><<<dim3(p.batch.rows, 1 + heads / 8), 256, 0, p.stream>>>(
        p.batch, p.paging, q, kv, a.kv_norm_bf16, p.axes, inv_freq, kSparseSource[layer], p.exact_mode);
    HIP_OK(hipGetLastError());
  };
  if (!Sparse(layer) || p.paging.tier == Hy4KvTier::kBf16) rotate.template operator()<Hy4KvTier::kBf16>();
  else if (p.paging.tier == Hy4KvTier::kFp8Latent) rotate.template operator()<Hy4KvTier::kFp8Latent>();
  else rotate.template operator()<Hy4KvTier::kQ8Latent>();
  if (!share_x_rot) Linear(a.gate, x, RowsOf(p, l.gate), p);
}

inline void LaunchHy4MlaAbsorbed(const Hy4DeviceAttention& a, int layer, const Hy4Pass& p) {
  const int heads = mla_detail::HeadCount(layer, p);
  if (p.exact_mode) mla_detail::RunAbsorbed<true, 1>(a, layer, heads, p);
  else if (p.batch.rows == 1) mla_detail::RunAbsorbed<false, 1>(a, layer, heads, p);
  else mla_detail::RunAbsorbed<false, 8>(a, layer, heads, p);
}

}  // namespace crucible::hy4flash
