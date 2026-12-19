// Cheblan/fastasfuck 12f365fb59add339fc897aec22cdb7c0b19692a3 kernels/draft2s.hip
constexpr int kBins = 4096;
constexpr int kThreads = 256;
constexpr int kGatherThreads = 256;

constexpr size_t align_up(size_t n, size_t align = 256) { return (n + align - 1) & ~(align - 1); }

__device__ __forceinline__ uint32_t order_key(float v) {
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ int32_t find_suffix_thr(const uint32_t *ghist, int32_t target, uint32_t *wave_sums,
                                                   int32_t *s_best, uint32_t *s_above) {
    if (threadIdx.x == 0) {
        *s_best = 0;
        *s_above = 0;
    }
    constexpr int kPer = kBins / kThreads;  // 16
    const int j = threadIdx.x;
    const int base = (kThreads - 1 - j) * kPer;
    uint32_t own = 0;
    for (int b = 0; b < kPer; ++b) own += ghist[base + b];

    const int lane = j % warpSize;
    const int wave = j / warpSize;
    uint32_t inc = own;
    for (int off = 1; off < warpSize; off <<= 1) {
        uint32_t o = (uint32_t)__shfl_up((int)inc, off);
        if (lane >= off) inc += o;
    }
    if (lane == warpSize - 1) wave_sums[wave] = inc;
    __syncthreads();
    uint32_t before = 0;
    for (int w = 0; w < wave; ++w) before += wave_sums[w];
    uint32_t suf_before = before + inc - own;
    if (suf_before < (uint32_t)target && suf_before + own >= (uint32_t)target) {
        uint32_t acc = suf_before;
        for (int b = kPer - 1; b >= 0; --b) {
            const uint32_t c = ghist[base + b];
            if (acc + c >= (uint32_t)target) {
                *s_best = base + b;
                *s_above = acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();
    return *s_best;
}

__global__ void __launch_bounds__(kThreads)
    preview_zero_kernel(uint32_t *__restrict__ hist1, uint32_t *__restrict__ hist2, int32_t *__restrict__ cnt_gt,
                        int32_t *__restrict__ cnt_eq, uint32_t *__restrict__ row_nan, int64_t T) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total_hist = T * kBins;
    for (int64_t i = tid; i < total_hist; i += (int64_t)gridDim.x * blockDim.x) {
        hist1[i] = 0u;
        hist2[i] = 0u;
    }
    if (tid < T) {
        cnt_gt[tid] = 0;
        cnt_eq[tid] = 0;
        row_nan[tid] = 0u;
    }
}

__global__ void __launch_bounds__(kThreads)
    preview_hist1_kernel(const float *__restrict__ scores, int64_t ld, int64_t n_valid, uint32_t *__restrict__ hist1,
                         uint32_t *__restrict__ row_nan) {
    __shared__ uint32_t lhist[kBins];
    for (int i = threadIdx.x; i < kBins; i += kThreads) lhist[i] = 0u;
    __syncthreads();

    const int64_t t = blockIdx.y;
    const float *row = scores + t * ld;
    const int64_t stride = (int64_t)gridDim.x * kThreads;
    uint32_t my_nan = 0u;
    for (int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x; i < n_valid; i += stride) {
        const float v = row[i];
        if (isnan(v)) {
            my_nan = 1u;
        } else {
            atomicAdd(&lhist[order_key(v) >> 20], 1u);
        }
    }
    if (__any(my_nan != 0u) && (threadIdx.x % warpSize) == 0) atomicOr(&row_nan[t], 1u);
    __syncthreads();
    uint32_t *ghist = hist1 + t * kBins;
    for (int i = threadIdx.x; i < kBins; i += kThreads) {
        const uint32_t c = lhist[i];
        if (c) atomicAdd(&ghist[i], c);
    }
}

__global__ void __launch_bounds__(kThreads)
    preview_thresh1_kernel(const uint32_t *__restrict__ hist1, int32_t M_cand, int32_t *__restrict__ thr1_out,
                           int32_t *__restrict__ need2_out, int32_t *__restrict__ gt1_out) {
    __shared__ uint32_t wave_sums[kThreads / 32];
    __shared__ int32_t s_best;
    __shared__ uint32_t s_above;
    const int t = blockIdx.x;
    const int32_t b1 = find_suffix_thr(hist1 + (int64_t)t * kBins, M_cand, wave_sums, &s_best, &s_above);
    if (threadIdx.x == 0) {
        thr1_out[t] = b1;
        gt1_out[t] = (int32_t)s_above;
        need2_out[t] = max(1, M_cand - (int32_t)s_above);
    }
}

__global__ void __launch_bounds__(kThreads)
    preview_hist2_kernel(const float *__restrict__ scores, int64_t ld, int64_t n_valid,
                         const int32_t *__restrict__ thr1_in, uint32_t *__restrict__ hist2) {
    __shared__ uint32_t lhist[kBins];
    for (int i = threadIdx.x; i < kBins; i += kThreads) lhist[i] = 0u;
    __syncthreads();

    const int64_t t = blockIdx.y;
    const uint32_t thr1 = (uint32_t)thr1_in[t];
    const float *row = scores + t * ld;
    const int64_t stride = (int64_t)gridDim.x * kThreads;
    for (int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x; i < n_valid; i += stride) {
        const float v = row[i];
        if (!isnan(v)) {
            const uint32_t k = order_key(v);
            if ((k >> 20) == thr1) {
                atomicAdd(&lhist[(k >> 8) & 0xFFFu], 1u);
            }
        }
    }
    __syncthreads();
    uint32_t *ghist = hist2 + t * kBins;
    for (int i = threadIdx.x; i < kBins; i += kThreads) {
        const uint32_t c = lhist[i];
        if (c) atomicAdd(&ghist[i], c);
    }
}

__global__ void __launch_bounds__(kThreads)
    preview_thresh2_kernel(const uint32_t *__restrict__ hist2, const int32_t *__restrict__ thr1_in,
                           const int32_t *__restrict__ need2_in, const int32_t *__restrict__ gt1_in, int32_t cap,
                           int32_t *__restrict__ thr24_out, int32_t *__restrict__ gt_total_out,
                           int32_t *__restrict__ cand_cnt_out) {
    __shared__ uint32_t wave_sums[kThreads / 32];
    __shared__ int32_t s_best;
    __shared__ uint32_t s_above;
    const int t = blockIdx.x;
    const uint32_t *ghist = hist2 + (int64_t)t * kBins;
    const int32_t b2 = find_suffix_thr(ghist, need2_in[t], wave_sums, &s_best, &s_above);
    if (threadIdx.x == 0) {
        const int32_t gt_tot = gt1_in[t] + (int32_t)s_above;
        const int32_t eq_tot = (int32_t)ghist[b2];
        thr24_out[t] = (thr1_in[t] << 12) | b2;
        gt_total_out[t] = gt_tot;
        cand_cnt_out[t] = min(cap, gt_tot + eq_tot);
    }
}

__global__ void __launch_bounds__(kThreads)
    preview_compact_kernel(const float *__restrict__ scores, int64_t ld, int64_t n_valid,
                           const int32_t *__restrict__ thr24_in, const int32_t *__restrict__ gt_total_in, int32_t cap,
                           int32_t *__restrict__ cand_idx, int32_t *__restrict__ cnt_gt, int32_t *__restrict__ cnt_eq) {
    const int64_t t = blockIdx.y;
    const uint32_t thr24 = (uint32_t)thr24_in[t];
    const int32_t gt_tot = gt_total_in[t];
    const float *row = scores + t * ld;
    int32_t *out = cand_idx + t * cap;
    int32_t *p_gt = cnt_gt + t;
    int32_t *p_eq = cnt_eq + t;
    const int64_t stride = (int64_t)gridDim.x * kThreads;
    for (int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x; i < n_valid; i += stride) {
        const float v = row[i];
        if (!isnan(v)) {
            const uint32_t k24 = order_key(v) >> 8;
            if (k24 > thr24) {
                const int32_t pos = atomicAdd(p_gt, 1);
                if (pos < cap) out[pos] = (int32_t)i;
            } else if (k24 == thr24) {
                const int32_t pos = gt_tot + atomicAdd(p_eq, 1);
                if (pos < cap) out[pos] = (int32_t)i;
            }
        }
    }
}

template <int MR, bool FUSE_HIST1, bool P16>
__global__ void __launch_bounds__(kThreads)
    draft2s_preview_q4_kernel(const uint16_t *__restrict__ x, const uint8_t *__restrict__ q,
                              const uint16_t *__restrict__ scale, const uint16_t *__restrict__ minv,
                              float *__restrict__ y, uint32_t *__restrict__ hist1, uint32_t *__restrict__ row_nan,
                              int64_t M, int64_t N) {
    constexpr int64_t K = 512;
    constexpr int G = 64;
    constexpr int64_t kChunks = K / 32;
    constexpr int64_t kGroups = K / G;
    __shared__ uint32_t lhist[FUSE_HIST1 ? kBins : 1];
    if constexpr (FUSE_HIST1) {
        for (int i = threadIdx.x; i < kBins; i += kThreads) lhist[i] = 0u;
        __syncthreads();
    }
    const int lane = threadIdx.x % warpSize;
    const int wave = threadIdx.x / warpSize;
    const int hw = lane >> 4;
    const int h = lane & 15;
    const int64_t n = (int64_t)blockIdx.x * 16 + wave * 2 + hw;
    const int64_t m0 = (int64_t)blockIdx.y * MR;
    const int rows = (int)((M - m0) < MR ? (M - m0) : MR);
    const int64_t k = (int64_t)h * 32;

    float acc[MR] = {};
    if (n < N) {
        uint4 u0[MR], u1[MR], u2[MR], u3[MR];
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (r < rows) {
                const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m0 + r) * K + k);
                u0[r] = xp[0];
                u1[r] = xp[1];
                u2[r] = xp[2];
                u3[r] = xp[3];
            }
        }
        uint4 lo;
        float s, mn;
        const int64_t c = k / 32;
        if constexpr (P16) {
            const int64_t p = n / 16, rr = n & 15;
            const uint8_t *tp = q + (p * kChunks + c) * 256;
            lo = reinterpret_cast<const uint4 *>(tp)[rr];
            s = bf16_bits_to_f32(scale[(p * kGroups + k / G) * 16 + rr]);
            mn = bf16_bits_to_f32(minv[(p * kGroups + k / G) * 16 + rr]);
        } else {
            const uint8_t *row = q + n * (K / 2);
            lo = reinterpret_cast<const uint4 *>(row)[c];
            s = bf16_bits_to_f32(scale[n * kGroups + k / G]);
            mn = bf16_bits_to_f32(minv[n * kGroups + k / G]);
        }
        const uint32_t words[4] = {lo.x, lo.y, lo.z, lo.w};
        uint32_t cp[16];
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const uint32_t b = (words[p / 4] >> (8 * (p % 4))) & 0xFFu;
            cp[p] = pack_bf16_pair_exact((float)(b & 0xFu), (float)(b >> 4));
        }
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (r < rows) {
                float dot = 0.f, xsum = 0.f;
                const uint32_t xw[16] = {u0[r].x, u0[r].y, u0[r].z, u0[r].w, u1[r].x, u1[r].y, u1[r].z, u1[r].w,
                                         u2[r].x, u2[r].y, u2[r].z, u2[r].w, u3[r].x, u3[r].y, u3[r].z, u3[r].w};
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    dot = dot2(xw[p], cp[p], dot);
                    xsum = dot2(xw[p], kOnePair, xsum);
                }
                acc[r] = fmaf(s, dot, fmaf(mn, xsum, 0.f));
            }
        }
    }

#pragma unroll
    for (int r = 0; r < MR; ++r) {
        for (int off = 8; off >= 1; off >>= 1) acc[r] += __shfl_xor(acc[r], off);
        if (n < N && r < rows && h == 0) {
            y[(m0 + r) * N + n] = acc[r];
            if constexpr (FUSE_HIST1) {
                if (isnan(acc[r])) atomicOr(&row_nan[m0 + r], 1u);
                else atomicAdd(&lhist[order_key(acc[r]) >> 20], 1u);
            }
        }
    }
    if constexpr (FUSE_HIST1) {
        __syncthreads();
        for (int i = threadIdx.x; i < kBins; i += kThreads) {
            const uint32_t c = lhist[i];
            if (c) atomicAdd(&hist1[i], c);
        }
    }
}

