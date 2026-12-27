// All target launches live in this non-RDC TU. Other plugin objects see
// only the host declarations and pass device addresses on the caller's stream.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "fitq2_kernels.h"
#include "decode_graph.h"
#include "indexer.h"
#include "mla_flash.h"

namespace crucible::hy4flash {
using namespace compute;

namespace {
void DenseLinear(Hy4DeviceLinear w, const float* x, int rows, int stride, float* y, int out_stride,
                 Hy4LinearScratch scratch, bool exact, Hy4Stream stream) {
  if (int(w.weight_f16 != nullptr) + int(w.weight_bf16 != nullptr) + int(w.weight_f32 != nullptr) != 1)
    throw std::invalid_argument("Hy4.1: select one dense weight format");
  const auto* weights = w.weight_f16 ? w.weight_f16 : w.weight_bf16;
  const bool tiled = !exact && weights && !(w.in_dim % 16) && !(uintptr_t(weights) % 32);
  if (tiled && rows >= 16 && (w.weight_bf16 || (scratch.partial && scratch.partial != x && scratch.partial != y &&
                                              scratch.partial_bytes >= rows * sizeof(float)))) {
    const dim3 grid((w.logical_out + 31) / 32, (rows + 15) / 16);
    if (w.weight_bf16) {
      Hy4RouterPrefillWmmaKernel<true><<<grid, 128, 0, stream>>>(w, x, rows, stride, y, out_stride, nullptr);
    } else {
      Hy4DenseScaleKernel<<<rows, 256, 0, stream>>>(x, stride, w.in_dim, scratch.partial);
      auto kernel = w.in_dim == kHidden && w.logical_out == kExperts ? Hy4RouterPrefillWmmaKernel<false, true>
                                                                    : Hy4RouterPrefillWmmaKernel<false>;
      kernel<<<grid, 128, 0, stream>>>(w, x, rows, stride, y, out_stride, scratch.partial);
    }
  } else if (!exact && w.in_dim >= 1024 && w.in_dim % 4 == 0 && (w.weight_f32 || w.logical_out <= 128)) {
    auto column = w.weight_f32 ? Hy4DenseColumnGemvKernel<true> : Hy4DenseColumnGemvKernel<false>;
    column<<<dim3(w.logical_out, rows), 256, 0, stream>>>(w, x, stride, y, out_stride);
  } else if (tiled) {
    const int blocks = (w.logical_out + 7) / 8;
    if (rows == 1) Hy4RouterF16GemvKernel<1><<<blocks, 256, 0, stream>>>(w, x, rows, stride, y, out_stride);
    else if (rows <= 4) Hy4RouterF16GemvKernel<4><<<blocks, 256, 0, stream>>>(w, x, rows, stride, y, out_stride);
    // Read each dense draft weight once for up to seven proposals. The same
    // wave reduction also covers the eight target rows during verification.
    else Hy4RouterF16GemvKernel<8><<<dim3(blocks, (rows + 7) / 8), 256, 0, stream>>>(w, x, rows, stride, y, out_stride);
  } else {
    Hy4DenseOrderedKernel<<<dim3((w.logical_out + 127) / 128, rows), 128, 0, stream>>>(w, x, stride, y, out_stride);
  }
}

template <int K>
void ProjectPacked(Hy4DeviceLinear w, int rows, Hy4LinearLayout layout, Hy4LinearScratch s, bool exact, Hy4Stream stream) {
  if (exact) {
    const dim3 grid((w.out_dim + 255) / 256, rows);
    Hy4Exl3GemvExact<K><<<grid, 128, 0, stream>>>(w, s.xh, s.partial, layout);
  } else if (layout.packed) {
    const dim3 grid(w.out_dim / 64, (rows + kHy4GemmRows - 1) / kHy4GemmRows, layout.splits);
    Exl3GemmJob job{w.tiles, reinterpret_cast<const __half*>(s.xh), s.partial, nullptr,
                    w.in_dim, layout.y_pitch, rows, layout.splits, K, layout.x_pitch, w.front_s};
    Hy4Exl3PrefillGemm<K><<<grid, 128, 0, stream>>>(job, w.out_dim);
  } else {
    const int splits = layout.splits;
    if constexpr (K == 6 || K == 8) {
      if (layout.paired) {
        Hy4Exl3FastGemv<K, kHy4WideGemv><<<dim3(w.out_dim / 128, 1, splits), 256, 0, stream>>>(
            w, s.xh, rows, splits, s.partial);
        return;
      }
    }
    const dim3 grid(w.out_dim / 128, (rows + 7) / 8, splits);
    if (rows == 1) Hy4Exl3FastGemv<K, 1><<<grid, 256, 0, stream>>>(w, s.xh, rows, splits, s.partial);
    else Hy4Exl3FastGemv<K, 8><<<grid, 256, 0, stream>>>(w, s.xh, rows, splits, s.partial);
  }
}

void PackedLinear(const Hy4DeviceLinear& w, const float* x, int rows, int stride, float* y, int out_stride,
                  Hy4LinearScratch s, bool exact, bool paired, Hy4Stream stream) {
  if (w.exl3_k < kMinExl3K || w.exl3_k > kMaxExl3K || !w.tiles || !w.in_scale || !w.out_scale ||
      w.in_dim % 128 || w.out_dim % 128 || (w.front_s && !FrontFitsShape(w.in_dim / 16, w.out_dim / 16, w.front_s)))
    throw std::invalid_argument("Hy4.1: invalid packed projection");
  const uint64_t input_bytes = uint64_t(rows) * w.in_dim * sizeof(uint16_t);
  const uint64_t output_bytes = uint64_t(rows) * w.out_dim * sizeof(float);
  if (!s.xh || !s.partial || s.xh_bytes < input_bytes || s.partial_bytes < output_bytes ||
      input_bytes >= (1ull << 31) || output_bytes >= (1ull << 31))
    throw std::invalid_argument("Hy4.1: invalid projection scratch extent");
  const bool packed = !exact && !paired && rows >= 16;
  // WMMA reads [I/16][pitch][16]. Exact GEMV reads row-major halves.
  const int pitch = packed ? Hy4ScratchPitch(rows, w.in_dim / 16, 32, s.xh_bytes)
                           : exact ? Hy4ScratchPitch(w.in_dim, rows, 2, s.xh_bytes) : w.in_dim;
  const int out = packed || exact ? Hy4ScratchPitch(w.out_dim, rows, 4, s.partial_bytes) : w.out_dim;
  const int splits = Hy4LinearSplits(w, paired ? kVerifyRows : rows, s.partial_bytes, exact);
  const Hy4LinearLayout layout{pitch, out, splits, packed, paired};
  Hy4LinearInputKernel<<<dim3((w.in_dim + 1023) / 1024, rows), 256, 0, stream>>>(
      x, stride, w.in_scale, w.in_dim, layout, s.xh);
  if (packed && w.exl3_k == 6 && !w.front_s && layout.splits == 1 && rows >= kHy4PairRows) {
    // A fused store must not overwrite packed rows that other blocks still read.
    const uintptr_t in_begin = uintptr_t(s.xh), out_begin = uintptr_t(y);
    const uint64_t in_extent = uint64_t(pitch) * w.in_dim * sizeof(uint16_t);
    const uint64_t out_extent = (uint64_t(rows - 1) * out_stride + w.logical_out) * sizeof(float);
    if (in_begin + in_extent <= out_begin || out_begin + out_extent <= in_begin) {
      // Adjacent blocks share the same columns. Limit the active rows as in PrefillHalfItemsOf.
      const int tiles = (rows + kHy4PairRows - 1) / kHy4PairRows;
      const int group = std::min(tiles, w.out_dim > 4096 ? 16 : 8);
      const dim3 grid(group, w.out_dim / 128, (tiles + group - 1) / group);
      Hy4Exl3PrefillK6OutKernel<<<grid, 128, 0, stream>>>(w, s.xh, pitch, rows, y, out_stride);
      return;
    }
  }
  switch (w.exl3_k) {
    case 3: ProjectPacked<3>(w, rows, layout, s, exact, stream); break;
    case 4: ProjectPacked<4>(w, rows, layout, s, exact, stream); break;
    case 5: ProjectPacked<5>(w, rows, layout, s, exact, stream); break;
    case 6: ProjectPacked<6>(w, rows, layout, s, exact, stream); break;
    case 7: ProjectPacked<7>(w, rows, layout, s, exact, stream); break;
    case 8: ProjectPacked<8>(w, rows, layout, s, exact, stream); break;
  }
  const dim3 grid((w.out_dim + 1023) / 1024, rows);
  Hy4LinearOutputKernel<<<grid, 256, 0, stream>>>(s.partial, rows, layout, w, y, out_stride);
}

template <int CodeId>
void ProjectFitq2(Hy4DeviceLinear w, int rows, int x_pitch, int splits, bool packed, bool paired,
                  Hy4LinearScratch s, float* y, int out_stride, Hy4Stream stream) {
  if (packed) {
    if (rows > 128) {
      constexpr int kWaves = 8, kCols = 4;
      const dim3 grid(((w.out_dim >> 4) + kCols - 1) / kCols, (rows + kWaves * 32 - 1) / (kWaves * 32));
      Hy4Fitq2SharedPrefillWmmaKernel<CodeId, kWaves, kCols><<<grid, kWaves * 32, 0, stream>>>(
          w, s.xh, x_pitch, rows, y, out_stride);
    } else if (rows >= 64) {
      constexpr int kWaves = 4, kCols = 4;
      const dim3 grid(((w.out_dim >> 4) + kCols - 1) / kCols, (rows + kWaves * 32 - 1) / (kWaves * 32));
      Hy4Fitq2SharedPrefillWmmaKernel<CodeId, kWaves, kCols><<<grid, kWaves * 32, 0, stream>>>(
          w, s.xh, x_pitch, rows, y, out_stride);
    } else {
      constexpr int rn = 2, rm = 2;
      const dim3 grid(((w.out_dim >> 4) + 4 * rn - 1) / (4 * rn), (rows + 16 * rm - 1) / (16 * rm));
      Hy4Fitq2PrefillWmmaKernel<CodeId, rm, rn><<<grid, 128, 0, stream>>>(w, s.xh, x_pitch, rows, y, out_stride);
    }
    return;
  }
  const int n_blks = (w.out_dim + 127) / 128;
  if (splits == 1) {
    if (paired) {
      Hy4Fitq2FastGemvKernel<CodeId, kHy4WideGemv, true><<<dim3(n_blks, 1, 1), 256, 0, stream>>>(
          w, s.xh, rows, 1, y, out_stride);
    } else if (rows == 1) {
      Hy4Fitq2FastGemvKernel<CodeId, 1, true><<<dim3(n_blks, 1, 1), 256, 0, stream>>>(w, s.xh, rows, 1, y, out_stride);
    } else {
      Hy4Fitq2FastGemvKernel<CodeId, 8, true><<<dim3(n_blks, (rows + 7) / 8, 1), 256, 0, stream>>>(
          w, s.xh, rows, 1, y, out_stride);
    }
    return;
  }
  if (paired) {
    Hy4Fitq2FastGemvKernel<CodeId, kHy4WideGemv, false><<<dim3(n_blks, 1, splits), 256, 0, stream>>>(
        w, s.xh, rows, splits, s.partial, w.out_dim);
  } else if (rows == 1) {
    Hy4Fitq2FastGemvKernel<CodeId, 1, false><<<dim3(n_blks, 1, splits), 256, 0, stream>>>(
        w, s.xh, rows, splits, s.partial, w.out_dim);
  } else {
    Hy4Fitq2FastGemvKernel<CodeId, 8, false><<<dim3(n_blks, (rows + 7) / 8, splits), 256, 0, stream>>>(
        w, s.xh, rows, splits, s.partial, w.out_dim);
  }
  const float unit = fitq2::bits_to_f32(Fitq2Traits<CodeId>::kUnitBits);
  Hy4Fitq2OutputKernel<<<dim3((w.logical_out + 255) / 256, rows), 256, 0, stream>>>(
      s.partial, rows, w.out_dim, splits, w, unit, y, out_stride);
}

int Fitq2LinearSplits(const Hy4DeviceLinear& w, int rows, uint64_t partial_bytes, bool exact) {
  if (exact || rows >= 16) return 1;
  const uint64_t one = uint64_t(rows) * w.out_dim * sizeof(float);
  const int blocks = w.in_dim / 128;
  const int n_blks = (w.out_dim + 127) / 128;
  const int target = std::min(16, (160 + n_blks - 1) / n_blks);
  for (int s = std::min(target, int(std::min<uint64_t>(16, partial_bytes / one))); s > 1; --s)
    if (blocks % s == 0 && blocks / s >= 2) return s;
  return 1;
}

void Fitq2Linear(const Hy4DeviceLinear& w, const float* x, int rows, int stride, float* y, int out_stride,
                 Hy4LinearScratch s, bool exact, bool paired, Hy4Stream stream, bool skip_input_rot = false) {
  if (!w.fitq2_code_id || !w.tiles || !w.in_scale || !w.out_scale || w.in_dim % 128 || w.out_dim % 16)
    throw std::invalid_argument("Hy4.1: invalid FITQ 2.0 projection");
  const uint64_t input_bytes = uint64_t(rows) * w.in_dim * sizeof(uint16_t);
  if (!s.xh || s.xh_bytes < input_bytes || input_bytes >= (1ull << 31))
    throw std::invalid_argument("Hy4.1: invalid FITQ 2.0 scratch extent");
  const bool packed = !exact && !paired && rows >= 16;
  const bool use_shared_wmma = packed && rows >= 64;
  // Pad power-of-two/512-multiple x_pitch by +16 halfs (+32 B) to eliminate 16-way L1/L2 cache-set thrashing!
  const int shared_pitch = ((w.in_dim % 512 == 0) && (uint64_t(rows) * uint64_t(w.in_dim + 16) * sizeof(uint16_t) <= s.xh_bytes))
                               ? (w.in_dim + 16)
                               : w.in_dim;
  const int x_pitch = use_shared_wmma ? shared_pitch
                                      : (packed ? Hy4ScratchPitch(rows, w.in_dim / 16, 32, s.xh_bytes) : w.in_dim);
  if (!skip_input_rot) {
    if (use_shared_wmma) {
      Hy4Fitq2InputKernel<true><<<dim3((w.in_dim + 1023) / 1024, rows), 256, 0, stream>>>(
          x, stride, w.in_scale, w.in_dim, x_pitch, false, s.xh);
    } else {
      Hy4Fitq2InputKernel<false><<<dim3((w.in_dim + 1023) / 1024, rows), 256, 0, stream>>>(
          x, stride, w.in_scale, w.in_dim, x_pitch, packed, s.xh);
    }
  }
  if (exact) {
    Hy4Fitq2ExactGemvKernel<<<dim3((w.logical_out + 127) / 128, rows), 128, 0, stream>>>(
        w, s.xh, x_pitch, y, out_stride);
    return;
  }
  const int splits = s.partial ? Fitq2LinearSplits(w, paired ? kVerifyRows : rows, s.partial_bytes, false) : 1;
  switch (w.fitq2_code_id) {
    case fitq2::CODE_FQ2P5: ProjectFitq2<fitq2::CODE_FQ2P5>(w, rows, x_pitch, splits, packed, paired, s, y, out_stride, stream); break;
    case fitq2::CODE_FQ3:   ProjectFitq2<fitq2::CODE_FQ3>(w, rows, x_pitch, splits, packed, paired, s, y, out_stride, stream); break;
    case fitq2::CODE_FQ3P5: ProjectFitq2<fitq2::CODE_FQ3P5>(w, rows, x_pitch, splits, packed, paired, s, y, out_stride, stream); break;
    case fitq2::CODE_FQ4:   ProjectFitq2<fitq2::CODE_FQ4>(w, rows, x_pitch, splits, packed, paired, s, y, out_stride, stream); break;
    case fitq2::CODE_FQ5:   ProjectFitq2<fitq2::CODE_FQ5>(w, rows, x_pitch, splits, packed, paired, s, y, out_stride, stream); break;
    case fitq2::CODE_FQ6:   ProjectFitq2<fitq2::CODE_FQ6>(w, rows, x_pitch, splits, packed, paired, s, y, out_stride, stream); break;
    default: throw std::invalid_argument("Hy4.1: unsupported FITQ 2.0 code_id");
  }
}

void Linear(const Hy4DeviceLinear& w, const float* x, int rows, int stride, float* y, int out_stride,
            Hy4LinearScratch s, bool exact, bool paired, Hy4Stream stream, bool skip_input_rot = false) {
  if (!x || !y || rows <= 0 || rows > kMaxPrefillLaunchRows || w.in_dim <= 0 || w.in_dim > kVocab ||
      w.out_dim <= 0 || w.out_dim > kVocab || w.logical_out <= 0 || w.logical_out > w.out_dim ||
      stride < w.in_dim || out_stride < w.logical_out)
    throw std::invalid_argument("Hy4.1: invalid input, output or projection stride");
  if (w.fitq2_code_id) Fitq2Linear(w, x, rows, stride, y, out_stride, s, exact, paired, stream, skip_input_rot);
  else if (w.exl3_k) PackedLinear(w, x, rows, stride, y, out_stride, s, exact, paired, stream);
  else DenseLinear(w, x, rows, stride, y, out_stride, s, exact, stream);
  HIP_OK(hipGetLastError());
}
}  // namespace

void RunHy4DeviceLinearTu(const Hy4DeviceLinear& w, const float* x, int rows, int stride, float* y, int out_stride,
                          Hy4LinearScratch s, bool exact, Hy4Stream stream) {
  Linear(w, x, rows, stride, y, out_stride, s, exact, false, stream);
}

void RunHy4TargetLinear(const Hy4DeviceLinear& w, const float* src, int rows, int stride, float* dst,
                        int out_stride, Hy4LinearScratch scratch, const Hy4Pass& p, bool skip_input_rot) {
  if (!src || !dst || rows <= 0 || stride < w.in_dim || out_stride < w.logical_out)
    throw std::invalid_argument("Hy4.1: invalid target projection");
  const bool decode = !p.exact_mode && p.DecodeMath();
  const bool wide = decode && rows > kVerifyRows && Hy4CanPairDecode(w, scratch.xh_bytes, scratch.partial_bytes);
  const int tile = !decode ? rows : wide ? kHy4WideGemv : kVerifyRows;
  for (int first = 0; first < rows;) {
    const int n = std::min(tile, rows - first);
    const bool pair = wide && n > kVerifyRows;
    Linear(w, src + size_t(first) * stride, n, stride, dst + size_t(first) * out_stride, out_stride,
           scratch, p.exact_mode, pair, p.stream, skip_input_rot && first == 0 && n == rows);
    first += n;
  }
}

void RunHy4MRopeTu(float* data, int rows, int heads, int dim, int stride, const double* freq,
                   const int32_t* pos, const Hy4Axes* axes, Hy4Stream stream) {
  if (!data || !freq || (!pos && !axes) || rows < 1 || heads < 1 || dim < kRope || int64_t(heads) * dim > stride)
    throw std::invalid_argument("Hy4.1: invalid rotary input");
  const dim3 grid(rows, (heads + 7) / 8);
  if (axes) Hy4MRopeAdjacentKernel<true><<<grid, 256, 0, stream>>>(data, heads, dim, stride, freq, pos, axes);
  else Hy4MRopeAdjacentKernel<false><<<grid, 256, 0, stream>>>(data, heads, dim, stride, freq, pos, axes);
  HIP_OK(hipGetLastError());
}

namespace {
int PassRows(const Hy4Pass& p) {
  if (!p.workspace.base || p.batch.rows <= 0 || p.batch.rows > p.workspace.layout.rows ||
      p.batch.rows > kMaxPrefillRows || p.batch.slots < 1 || p.batch.slots > kMaxBatchSlots ||
      (p.batch.slots > 1 && p.batch.rows > kMaxBatchRows))
    throw std::invalid_argument("Hy4.1: invalid workspace or batch");
  return p.batch.rows;
}

void Project(const Hy4Pass& p, const Hy4DeviceLinear& w, Hy4Region input, Hy4Region output) {
  RunHy4TargetLinear(w, Hy4Ptr(p, input), p.batch.rows, Hy4Stride(input), Hy4Ptr(p, output),
                     Hy4Stride(output), Hy4Scratch(p), p);
}

void FeedForward(const Hy4DeviceMlp& mlp, const Hy4Pass& p, Hy4Region gate, Hy4Region up, Hy4Region dst,
                 bool input_prerotated = false) {
  const int rows = PassRows(p);
  const int width = mlp.gate.logical_out;
  if (width != mlp.up.logical_out || width != mlp.down.in_dim || gate.stride_bytes != up.stride_bytes)
    throw std::invalid_argument("Hy4.1: inconsistent MLP widths");
  const bool fast_fitq2 = !p.exact_mode && !p.DecodeMath() && rows >= 64 &&
                          mlp.gate.fitq2_code_id && mlp.up.fitq2_code_id && mlp.down.fitq2_code_id &&
                          mlp.gate.in_scale == mlp.up.in_scale;
  if (fast_fitq2) {
    auto s = Hy4Scratch(p);
    Fitq2Linear(mlp.gate, Hy4Ptr(p, p.workspace.layout.normalized), rows, Hy4Stride(p.workspace.layout.normalized),
                Hy4Ptr(p, gate), Hy4Stride(gate), s, false, false, p.stream, input_prerotated);
    Fitq2Linear(mlp.up, Hy4Ptr(p, p.workspace.layout.normalized), rows, Hy4Stride(p.workspace.layout.normalized),
                Hy4Ptr(p, up), Hy4Stride(up), s, false, false, p.stream, true);
    const int sw_pitch = ((width % 512 == 0) && (uint64_t(rows) * uint64_t(width + 16) * sizeof(uint16_t) <= s.xh_bytes))
                             ? (width + 16)
                             : width;
    Hy4Fitq2SwiGluInputKernel<<<dim3((width + 1023) / 1024, rows), 256, 0, p.stream>>>(
        Hy4Ptr(p, gate), Hy4Ptr(p, up), Hy4Stride(gate), mlp.down.in_scale, width, sw_pitch, s.xh);
    HIP_OK(hipGetLastError());
    Fitq2Linear(mlp.down, Hy4Ptr(p, gate), rows, Hy4Stride(gate),
                Hy4Ptr(p, dst), Hy4Stride(dst), s, false, false, p.stream, true);
    HIP_OK(hipGetLastError());
    return;
  }
  const bool decode_share_rot = !p.exact_mode && p.DecodeMath() && rows <= kVerifyRows &&
                                mlp.gate.fitq2_code_id && mlp.up.fitq2_code_id &&
                                mlp.gate.in_scale == mlp.up.in_scale;
  if (decode_share_rot) {
    RunHy4TargetLinear(mlp.gate, Hy4Ptr(p, p.workspace.layout.normalized), rows, Hy4Stride(p.workspace.layout.normalized),
                       Hy4Ptr(p, gate), Hy4Stride(gate), Hy4Scratch(p), p, input_prerotated);
    RunHy4TargetLinear(mlp.up, Hy4Ptr(p, p.workspace.layout.normalized), rows, Hy4Stride(p.workspace.layout.normalized),
                       Hy4Ptr(p, up), Hy4Stride(up), Hy4Scratch(p), p, true);
    Hy4DenseSwiGluKernel<<<dim3((width + 255) / 256, rows), 256, 0, p.stream>>>(
        Hy4Ptr(p, gate), Hy4Ptr(p, up), Hy4Stride(gate), width);
    HIP_OK(hipGetLastError());
    Project(p, mlp.down, gate, dst);
    return;
  }
  Project(p, mlp.gate, p.workspace.layout.normalized, gate);
  Project(p, mlp.up, p.workspace.layout.normalized, up);
  Hy4DenseSwiGluKernel<<<dim3((width + 255) / 256, rows), 256, 0, p.stream>>>(
      Hy4Ptr(p, gate), Hy4Ptr(p, up), Hy4Stride(gate), width);
  HIP_OK(hipGetLastError());
  Project(p, mlp.down, gate, dst);
}
}  // namespace

void RunHy4EmbedTu(const Hy4DeviceWeights& w, const Hy4Pass& p) {
  if (!p.tokens || !w.embedding_bf16) throw std::invalid_argument("Hy4.1: missing token or embedding buffer");
  const auto s = p.workspace.layout.streams;
  Hy4EmbedKernel<<<dim3(kHidden / 256, PassRows(p)), 256, 0, p.stream>>>(
      w.embedding_bf16, p.tokens, Hy4Ptr(p, s), Hy4Stride(s));
  HIP_OK(hipGetLastError());
}

void RunHy4GatherHeadTu(const int32_t* ids, int count, float* saved, const Hy4Pass& p) {
  if (!saved || count <= 0 || count > p.batch.rows) throw std::invalid_argument("Hy4.1: invalid head gather");
  const auto x = p.workspace.layout.normalized;
  const int rows = PassRows(p);
  Hy4GatherHeadKernel<<<dim3(kHidden / 256, count), 256, 0, p.stream>>>(ids, Hy4Ptr(p, x), Hy4Stride(x), rows, saved);
  HIP_OK(hipGetLastError());
}

void RunHy4IhcPreTu(const Hy4DeviceIhc& hc, const uint16_t* norm, bool head, const Hy4Pass& p) {
  const int rows = PassRows(p);
  const auto& l = p.workspace.layout;
  const int splits = p.exact_mode || (!p.DecodeMath() && rows >= kHy4FlashMinRows) ? 1 : 4;
  const int cols = 1 + (head ? kHcMult : 2 * kHcMult);
  const auto* x = Hy4Ptr(p, l.streams);
  const int stride = Hy4Stride(l.streams);
  auto* part = Hy4Ptr(p, l.linear_partial);
  if (!hc.fn || !hc.base || !hc.scale || !norm) throw std::invalid_argument("Hy4.1: missing iHC pre weights");
  if (!p.exact_mode && !p.DecodeMath() && rows >= kHy4FlashMinRows) {
    if (head) {
      Hy4IhcFusedPreKernel<4, 1 + kHcMult><<<(rows + 3) / 4, 256, 0, p.stream>>>(
          x, stride, rows, hc.fn, hc.base, hc.scale, norm, nullptr,
          Hy4Ptr(p, l.normalized), Hy4Stride(l.normalized));
    } else {
      Hy4IhcFusedPreKernel<4, 1 + 2 * kHcMult><<<(rows + 3) / 4, 256, 0, p.stream>>>(
          x, stride, rows, hc.fn, hc.base, hc.scale, norm, Hy4Ptr(p, l.post),
          Hy4Ptr(p, l.normalized), Hy4Stride(l.normalized));
    }
    HIP_OK(hipGetLastError());
    return;
  }
  if (p.exact_mode) Hy4IhcOrderedKernel<<<rows, 32, 0, p.stream>>>(x, stride, hc.fn, cols, part);
  else if (rows == 1) Hy4IhcProjectTileKernel<1><<<dim3(cols, 1, splits), 256, 0, p.stream>>>(
      x, stride, rows, hc.fn, splits, part);
  else Hy4IhcProjectTileKernel<4><<<dim3(cols, (rows + 3) / 4, splits), 256, 0, p.stream>>>(
      x, stride, rows, hc.fn, splits, part);
  auto finalize = p.exact_mode ? Hy4IhcFinalizePreMixRmsNormKernel<true> : Hy4IhcFinalizePreMixRmsNormKernel<false>;
  finalize<<<rows, 256, 0, p.stream>>>(x, stride, part, splits, hc.base, hc.scale, norm,
      head ? nullptr : Hy4Ptr(p, l.post), Hy4Ptr(p, l.normalized), Hy4Stride(l.normalized));
  HIP_OK(hipGetLastError());
}

void RunHy4IhcPostTu(const uint16_t* norm, bool add_shared, const Hy4Pass& p) {
  if (!norm) throw std::invalid_argument("Hy4.1: missing output norm");
  const int rows = PassRows(p);
  const auto& l = p.workspace.layout;
  auto post = p.exact_mode ? (add_shared ? Hy4IhcPostNormResidualKernel<true, true> : Hy4IhcPostNormResidualKernel<false, true>)
                           : (add_shared ? Hy4IhcPostNormResidualKernel<true, false> : Hy4IhcPostNormResidualKernel<false, false>);
  post<<<rows, 256, 0, p.stream>>>(Hy4Ptr(p, l.streams), Hy4Stride(l.streams), Hy4Ptr(p, l.branch),
      Hy4Stride(l.branch), Hy4Ptr(p, l.shared), Hy4Stride(l.shared), norm, Hy4Ptr(p, l.post), Hy4Ptr(p, l.linear_partial));
  HIP_OK(hipGetLastError());
}

void RunHy4DenseMlpTu(const Hy4DeviceMlp& mlp, const Hy4Pass& p) {
  const auto& l = p.workspace.layout;
  FeedForward(mlp, p, l.dense_gate, l.dense_up, l.branch);
}

void RunHy4EngramMixTu(const Hy4DeviceEngram& w, const float* input, const Hy4Pass& p) {
  const int rows = PassRows(p);
  const auto& l = p.workspace.layout;
  if (!input || !p.tokens || !w.head_norm_f16 || !w.key_bias_f16 || !w.value_bias_f16 || !w.norm_key_f16 ||
      !w.norm_query_f16 || !w.branch_scales_f16 || !w.gamma_bf16)
    throw std::invalid_argument("Hy4.1: missing Engram inputs");
  auto heads = p.exact_mode ? Hy4EngramHeadsKernel<true> : Hy4EngramHeadsKernel<false>;
  heads<<<dim3(kEngramHeads / 8, rows), 256, 0, p.stream>>>(input, w.head_norm_f16, Hy4Ptr(p, l.engram_input),
                                                         Hy4Stride(l.engram_input));
  HIP_OK(hipGetLastError());
  Project(p, w.key, l.engram_input, l.engram_keys);
  Project(p, w.value, l.engram_input, l.engram_value);
  EngramParams args{w.key_bias_f16, w.value_bias_f16, w.norm_key_f16, w.norm_query_f16, w.branch_scales_f16,
                    w.gamma_bf16, p.tokens, Hy4Ptr(p, l.engram_keys), Hy4Ptr(p, l.engram_value), Hy4Ptr(p, l.streams),
                    Hy4Stride(l.engram_keys), Hy4Stride(l.engram_value), Hy4Stride(l.streams)};
  auto mix = p.exact_mode ? Hy4EngramMixKernel<true> : Hy4EngramMixKernel<false>;
  mix<<<dim3(rows, kHcMult), 256, 0, p.stream>>>(args);
  HIP_OK(hipGetLastError());
}

namespace {
template <int Height>
void RoutedProject(ExpertJob j, int capacity, int width, bool fuse, Hy4Stream stream) {
  constexpr bool packed = Height >= 32;
  const int blocks = j.routes * kLatentMoe / 1024;
  auto pack = j.kind == Projection::Down ? Hy4PackRoutesKernel<true, packed> : Hy4PackRoutesKernel<false, packed>;
  if (!fuse || j.kind != Projection::Down) pack<<<blocks, 256, 0, stream>>>(j);
  if constexpr (Height == 0) {
    Hy4MoeExactGemvKernel<true, false><<<j.routes * (kLatentMoe / 256), 128, 0, stream>>>(j);
  } else {
    if constexpr (packed) {
      constexpr int columns = Height == kHy4PairRows ? 128 : 64;
      const dim3 grid(kLatentMoe / columns, capacity);
      if (fuse && j.kind == Projection::Up) {
        Hy4RouteProjectKernel<4, kHy4PairRows, true><<<grid, 128, 0, stream>>>(j);
      } else {
        if (!width || width == 4) Hy4RouteProjectKernel<4, Height><<<grid, 128, 0, stream>>>(j);
        if (!width || width == 5) Hy4RouteProjectKernel<5, Height><<<grid, 128, 0, stream>>>(j);
      }
    } else {
      const dim3 grid(kLatentMoe / 128, capacity);
      if (!width || width == 4) Hy4MoeFastGemvKernel<4, Height><<<grid, 256, 0, stream>>>(j);
      if (!width || width == 5) Hy4MoeFastGemvKernel<5, Height><<<grid, 256, 0, stream>>>(j);
    }
    if (!width) Hy4MoeExactGemvKernel<false, packed><<<dim3(kLatentMoe / 256, capacity), 128, 0, stream>>>(j);
  }
  if constexpr (Height == kHy4PairRows) {
    if (!width) Hy4UnpackFallbackRoutesKernel<<<capacity, 128, 0, stream>>>(j);
  } else Hy4UnpackRoutesKernel<<<blocks, 256, 0, stream>>>(j);
  HIP_OK(hipGetLastError());
}

template <int Height>
void Experts(const Hy4DeviceMoe& moe, const Hy4Pass& p) {
  const auto& l = p.workspace.layout;
  const int routes = p.batch.rows * kTopK;
  auto* ids = Hy4Ptr<int>(p, l.route_ids);
  int* order = nullptr;
  RouteTile* tiles = nullptr;
  int capacity = routes;
  if constexpr (Height > 1) {
    const int active = std::min(routes, kExperts);
    capacity = active + (routes - active) / Height;
    if (routes * sizeof(int) + capacity * sizeof(RouteTile) > l.route_groups.bytes)
      throw std::invalid_argument("Hy4.1: insufficient route grouping scratch");
    order = Hy4Ptr<int>(p, l.route_groups);
    tiles = reinterpret_cast<RouteTile*>(order + routes);
    Hy4GroupRoutesKernel<<<1, 256, 0, p.stream>>>(ids, routes, Height, order, tiles, capacity);
  }
  auto* gate = Hy4Ptr(p, l.moe_gate);
  auto* up = Hy4Ptr(p, l.moe_up);
  auto* down = Hy4Ptr(p, l.moe_down);
  auto* latent = Hy4Ptr(p, l.latent);
  // The gate and up projections can have distinct input scales. Pack each
  // separately, then reuse the up buffer only after packing the activation.
  for (auto kind : {Projection::Gate, Projection::Up, Projection::Down}) {
    float* result = kind == Projection::Gate ? gate : kind == Projection::Up ? up : down;
    float* partial = kind == Projection::Down ? up : down;
    // Only a separate unpack can reuse the result for padded input. Paired
    // blocks write results while others still read the pack. Linear scratch
    // is idle between reduce and expand, and disjoint from all MoE buffers.
    constexpr bool paired = Height == kHy4PairRows;
    const auto bytes = paired ? l.linear_partial.bytes : l.moe_down.bytes;
    const int pitch = Height >= 32 ? Hy4ScratchPitch(routes, kLatentMoe / 16, 32, bytes) : routes;
    auto* packed = Hy4Ptr<uint16_t>(p, l.moe_packed);
    if (pitch != routes) packed = paired ? Hy4Ptr<uint16_t>(p, l.linear_partial) : reinterpret_cast<uint16_t*>(result);
    // A mixed bank still needs the FP32 up matrix for the fallback kernel.
    const bool fuse = paired && moe.uniform_k[int(Projection::Up)] == 4 && moe.uniform_k[int(Projection::Down)] &&
                      uint64_t(pitch) * kLatentMoe * sizeof(uint16_t) <= l.moe_up.bytes;
    if (fuse && kind == Projection::Down) packed = reinterpret_cast<uint16_t*>(up);
    ExpertJob j{moe.experts, ids, order, tiles, routes, pitch, kind, packed, partial, result,
                latent, Hy4Stride(l.latent), gate, up};
    RoutedProject<Height>(j, capacity, moe.uniform_k[int(kind)], fuse, p.stream);
  }
  Hy4MoeLatentCombineKernel<<<dim3(kLatentMoe / 256, p.batch.rows), 256, 0, p.stream>>>(
      down, Hy4Ptr(p, l.route_weights), latent, Hy4Stride(l.latent));
  HIP_OK(hipGetLastError());
}
}  // namespace

void Fitq2Experts(const Hy4DeviceMoe& moe, const Hy4Pass& p) {
  const auto& l = p.workspace.layout;
  const int rows = p.batch.rows, routes = rows * kTopK;
  auto* ids = Hy4Ptr<int>(p, l.route_ids);
  auto* gate = Hy4Ptr(p, l.moe_gate);
  auto* up = Hy4Ptr(p, l.moe_up);
  auto* down = Hy4Ptr(p, l.moe_down);
  auto* latent = Hy4Ptr(p, l.latent);
  const int gu_code = moe.uniform_fitq2[0];
  const int dn_code = moe.uniform_fitq2[2];
  // Shared k1536 input sign scale (same across all 512 experts and expand.in_scale!).
  const uint16_t* k1536_scale = moe.expand.in_scale;

  if (p.exact_mode) {
    auto* x_lat = Hy4Ptr<uint16_t>(p, l.linear_in);
    Hy4Fitq2InputKernel<<<dim3((kLatentMoe + 1023) / 1024, rows), 256, 0, p.stream>>>(
        latent, Hy4Stride(l.latent), k1536_scale, kLatentMoe, kLatentMoe, false, x_lat);
    const int blocks = routes * (kLatentMoe / 128);
    ExpertJob jg{moe.experts, ids, nullptr, nullptr, routes, routes, Projection::Gate,
                 nullptr, nullptr, gate, latent, Hy4Stride(l.latent), gate, up};
    Hy4Fitq2MoeExactKernel<<<blocks, 128, 0, p.stream>>>(jg, x_lat, true);
    ExpertJob ju = jg;
    ju.kind = Projection::Up;
    ju.result = up;
    Hy4Fitq2MoeExactKernel<<<blocks, 128, 0, p.stream>>>(ju, x_lat, true);
    ExpertJob jd = jg;
    jd.kind = Projection::Down;
    jd.packed = Hy4Ptr<uint16_t>(p, l.moe_packed);
    jd.result = down;
    Hy4Fitq2PackDownKernel<true, false><<<(routes * kLatentMoe) / 1024, 256, 0, p.stream>>>(jd, k1536_scale);
    Hy4Fitq2MoeExactKernel<<<blocks, 128, 0, p.stream>>>(jd, jd.packed, false);
    Hy4MoeLatentCombineKernel<<<dim3(kLatentMoe / 256, rows), 256, 0, p.stream>>>(
        down, Hy4Ptr(p, l.route_weights), latent, Hy4Stride(l.latent));
    HIP_OK(hipGetLastError());
    return;
  }

  const bool prefill = !p.verify && rows >= kHy4FlashMinRows;
  if (!prefill) {
    // Decode / verify path: rotate latent ONCE for both gate & up, fuse gate+up+SwiGLU!
    auto* x_lat = Hy4Ptr<uint16_t>(p, l.linear_in);
    Hy4Fitq2InputKernel<<<dim3((kLatentMoe + 1023) / 1024, rows), 256, 0, p.stream>>>(
        latent, Hy4Stride(l.latent), k1536_scale, kLatentMoe, kLatentMoe, false, x_lat);
    int* order = nullptr;
    RouteTile* tiles = nullptr;
    int capacity = routes;
    if (rows > 1) {
      const int active = std::min(routes, kExperts);
      capacity = active + (routes - active) / 8;
      if (routes * sizeof(int) + capacity * sizeof(RouteTile) > l.route_groups.bytes)
        throw std::invalid_argument("Hy4.1: insufficient route grouping scratch");
      order = Hy4Ptr<int>(p, l.route_groups);
      tiles = reinterpret_cast<RouteTile*>(order + routes);
      Hy4GroupRoutesKernel<<<1, 256, 0, p.stream>>>(ids, routes, 8, order, tiles, capacity);
    }
    ExpertJob j{moe.experts, ids, order, tiles, routes, routes, Projection::Gate,
                Hy4Ptr<uint16_t>(p, l.moe_packed), nullptr, down, latent, Hy4Stride(l.latent), gate, up};
    const dim3 grid(kLatentMoe / 128, capacity);
    if (rows == 1) {
      switch (gu_code) {
        case fitq2::CODE_FQ2P5: Hy4Fitq2MoeGateUpFastGemvKernel<fitq2::CODE_FQ2P5, 1><<<grid, 256, 0, p.stream>>>(j, x_lat); break;
        case fitq2::CODE_FQ3:   Hy4Fitq2MoeGateUpFastGemvKernel<fitq2::CODE_FQ3, 1><<<grid, 256, 0, p.stream>>>(j, x_lat); break;
        case fitq2::CODE_FQ3P5: Hy4Fitq2MoeGateUpFastGemvKernel<fitq2::CODE_FQ3P5, 1><<<grid, 256, 0, p.stream>>>(j, x_lat); break;
        case fitq2::CODE_FQ4:   Hy4Fitq2MoeGateUpFastGemvKernel<fitq2::CODE_FQ4, 1><<<grid, 256, 0, p.stream>>>(j, x_lat); break;
        default: throw std::invalid_argument("Hy4.1: unsupported FITQ 2.0 MoE gate_up code_id");
      }
    } else {
      switch (gu_code) {
        case fitq2::CODE_FQ2P5: Hy4Fitq2MoeGateUpFastGemvKernel<fitq2::CODE_FQ2P5, 8><<<grid, 256, 0, p.stream>>>(j, x_lat); break;
        case fitq2::CODE_FQ3:   Hy4Fitq2MoeGateUpFastGemvKernel<fitq2::CODE_FQ3, 8><<<grid, 256, 0, p.stream>>>(j, x_lat); break;
        case fitq2::CODE_FQ3P5: Hy4Fitq2MoeGateUpFastGemvKernel<fitq2::CODE_FQ3P5, 8><<<grid, 256, 0, p.stream>>>(j, x_lat); break;
        case fitq2::CODE_FQ4:   Hy4Fitq2MoeGateUpFastGemvKernel<fitq2::CODE_FQ4, 8><<<grid, 256, 0, p.stream>>>(j, x_lat); break;
        default: throw std::invalid_argument("Hy4.1: unsupported FITQ 2.0 MoE gate_up code_id");
      }
    }
    Hy4Fitq2PackDownKernel<false, false><<<(routes * kLatentMoe) / 1024, 256, 0, p.stream>>>(j, k1536_scale);
    if (rows == 1) {
      switch (dn_code) {
        case fitq2::CODE_FQ2P5: Hy4Fitq2MoeDownFastGemvKernel<fitq2::CODE_FQ2P5, 1><<<grid, 256, 0, p.stream>>>(j); break;
        case fitq2::CODE_FQ3:   Hy4Fitq2MoeDownFastGemvKernel<fitq2::CODE_FQ3, 1><<<grid, 256, 0, p.stream>>>(j); break;
        case fitq2::CODE_FQ3P5: Hy4Fitq2MoeDownFastGemvKernel<fitq2::CODE_FQ3P5, 1><<<grid, 256, 0, p.stream>>>(j); break;
        case fitq2::CODE_FQ4:   Hy4Fitq2MoeDownFastGemvKernel<fitq2::CODE_FQ4, 1><<<grid, 256, 0, p.stream>>>(j); break;
        default: throw std::invalid_argument("Hy4.1: unsupported FITQ 2.0 MoE down code_id");
      }
    } else {
      switch (dn_code) {
        case fitq2::CODE_FQ2P5: Hy4Fitq2MoeDownFastGemvKernel<fitq2::CODE_FQ2P5, 8><<<grid, 256, 0, p.stream>>>(j); break;
        case fitq2::CODE_FQ3:   Hy4Fitq2MoeDownFastGemvKernel<fitq2::CODE_FQ3, 8><<<grid, 256, 0, p.stream>>>(j); break;
        case fitq2::CODE_FQ3P5: Hy4Fitq2MoeDownFastGemvKernel<fitq2::CODE_FQ3P5, 8><<<grid, 256, 0, p.stream>>>(j); break;
        case fitq2::CODE_FQ4:   Hy4Fitq2MoeDownFastGemvKernel<fitq2::CODE_FQ4, 8><<<grid, 256, 0, p.stream>>>(j); break;
        default: throw std::invalid_argument("Hy4.1: unsupported FITQ 2.0 MoE down code_id");
      }
    }
    Hy4MoeLatentCombineKernel<<<dim3(kLatentMoe / 256, rows), 256, 0, p.stream>>>(
        down, Hy4Ptr(p, l.route_weights), latent, Hy4Stride(l.latent));
    HIP_OK(hipGetLastError());
    return;
  }

  // 1-wave register-only grouped prefill WMMA + deterministic FP16 down combine (halves down DRAM traffic)!
  auto* x_lat = Hy4Ptr<uint16_t>(p, l.linear_in);
  Hy4Fitq2InputKernel<true><<<dim3((kLatentMoe + 1023) / 1024, rows), 256, 0, p.stream>>>(
      latent, Hy4Stride(l.latent), k1536_scale, kLatentMoe, kLatentMoe, false, x_lat);

  constexpr int H_gu = 64;
  const int active = std::min(routes, kExperts);
  const int cap_gu = active + (routes - active) / H_gu;
  if (routes * sizeof(int) + cap_gu * sizeof(RouteTile) > l.route_groups.bytes)
    throw std::invalid_argument("Hy4.1: insufficient route grouping scratch");
  int* order = Hy4Ptr<int>(p, l.route_groups);
  RouteTile* tiles = reinterpret_cast<RouteTile*>(order + routes);
  Hy4GroupRoutesKernel<<<1, 256, 0, p.stream>>>(ids, routes, H_gu, order, tiles, cap_gu);

  auto* act_rot = Hy4Ptr<uint16_t>(p, l.moe_packed);
  ExpertJob j{moe.experts, ids, order, tiles, routes, routes, Projection::Down,
              act_rot, nullptr, down, latent, Hy4Stride(l.latent), gate, up};
  const dim3 gu_grid(kLatentMoe / 32, cap_gu);
  switch (gu_code) {
    case fitq2::CODE_FQ2P5: Hy4Fitq2MoePrefillKernel<fitq2::CODE_FQ2P5, false, 4, 4><<<gu_grid, 32, 0, p.stream>>>(j, x_lat); break;
    case fitq2::CODE_FQ3:   Hy4Fitq2MoePrefillKernel<fitq2::CODE_FQ3,   false, 4, 4><<<gu_grid, 32, 0, p.stream>>>(j, x_lat); break;
    case fitq2::CODE_FQ3P5: Hy4Fitq2MoePrefillKernel<fitq2::CODE_FQ3P5, false, 4, 4><<<gu_grid, 32, 0, p.stream>>>(j, x_lat); break;
    case fitq2::CODE_FQ4:   Hy4Fitq2MoePrefillKernel<fitq2::CODE_FQ4,   false, 4, 4><<<gu_grid, 32, 0, p.stream>>>(j, x_lat); break;
    default: throw std::invalid_argument("Hy4.1: unsupported FITQ 2.0 MoE gate_up WMMA code_id");
  }

  // Contiguous FP16 grouped act -> rotated FP16 (0,2,1,3) in l.moe_packed
  Hy4Fitq2MoeRotateGroupedKernel<<<dim3(kLatentMoe / 512, routes), 128, 0, p.stream>>>(
      reinterpret_cast<const uint16_t*>(gate), k1536_scale, act_rot, routes);

  // Down: deterministic FP16 write into down + vectorized FP16->FP32 latent combine (2x less DRAM!)
  const dim3 dn_grid(kLatentMoe / 64, cap_gu);
  switch (dn_code) {
    case fitq2::CODE_FQ2P5: Hy4Fitq2MoePrefillKernel<fitq2::CODE_FQ2P5, true, 4, 4><<<dn_grid, 32, 0, p.stream>>>(j, act_rot); break;
    case fitq2::CODE_FQ3:   Hy4Fitq2MoePrefillKernel<fitq2::CODE_FQ3,   true, 4, 4><<<dn_grid, 32, 0, p.stream>>>(j, act_rot); break;
    case fitq2::CODE_FQ3P5: Hy4Fitq2MoePrefillKernel<fitq2::CODE_FQ3P5, true, 4, 4><<<dn_grid, 32, 0, p.stream>>>(j, act_rot); break;
    case fitq2::CODE_FQ4:   Hy4Fitq2MoePrefillKernel<fitq2::CODE_FQ4,   true, 4, 4><<<dn_grid, 32, 0, p.stream>>>(j, act_rot); break;
    default: throw std::invalid_argument("Hy4.1: unsupported FITQ 2.0 MoE down WMMA code_id");
  }
  Hy4Fitq2MoeLatentCombineFp16Kernel<<<dim3((kLatentMoe / 4 + 255) / 256, rows), 256, 0, p.stream>>>(
      reinterpret_cast<const uint16_t*>(down), Hy4Ptr(p, l.route_weights), latent, Hy4Stride(l.latent));
  HIP_OK(hipGetLastError());
}

void RunHy4LatentMoeTu(const Hy4DeviceMoe& moe, const Hy4Pass& p) {
  const int rows = PassRows(p);
  const auto& l = p.workspace.layout;
  if (!moe.experts || !moe.correction_bias || moe.router.logical_out != kExperts ||
      moe.reduce.logical_out != kLatentMoe || moe.expand.in_dim != kLatentMoe)
    throw std::invalid_argument("Hy4.1: invalid latent MoE geometry");
  Project(p, moe.router, l.normalized, l.router_scores);
  Hy4MoeGateSigmoidTop16Kernel<<<rows, 32, 0, p.stream>>>(Hy4Ptr(p, l.router_scores), moe.correction_bias,
      Hy4Ptr<int>(p, l.route_ids), Hy4Ptr(p, l.route_weights));
  HIP_OK(hipGetLastError());
  const bool share_norm_rot = !p.exact_mode &&
                              (!p.DecodeMath() ? (rows >= 64) : (rows <= kVerifyRows)) &&
                              moe.reduce.fitq2_code_id && moe.shared.gate.fitq2_code_id &&
                              moe.reduce.in_scale == moe.shared.gate.in_scale;
  Project(p, moe.reduce, l.normalized, l.latent);
  if (share_norm_rot) {
    // s.xh still holds rotated l.normalized (0,2,1,3); run shared MLP now to reuse it with ZERO extra rotation!
    FeedForward(moe.shared, p, l.moe_gate, l.moe_up, l.shared, true);
  }
  if (moe.uniform_fitq2[0] && moe.uniform_fitq2[1] && moe.uniform_fitq2[2]) Fitq2Experts(moe, p);
  else if (p.exact_mode) Experts<0>(moe, p);
  else if (rows == 1) Experts<1>(moe, p);
  else if (rows < kHy4FlashMinRows || p.verify) Experts<8>(moe, p);
  else if (rows < kHy4WideRouteRows) Experts<32>(moe, p);
  else Experts<128>(moe, p);
  Project(p, moe.expand, l.latent, l.branch);
  if (!share_norm_rot) FeedForward(moe.shared, p, l.moe_gate, l.moe_up, l.shared, false);
}

namespace {
void CheckSequence(const Hy4Pass& p) {
  const int rows = PassRows(p);
  int end = 0;
  for (int s = 0; s < p.batch.slots; ++s) {
    const int n = p.batch.row_count[s];
    if (n <= 0 || n > rows - end || p.batch.row_off[s] != end || !p.batch.slot[s].pos_dev ||
        (p.verify && n > kVerifyRows))
      throw std::invalid_argument("Hy4.1: invalid packed sequence range");
    if (p.batch.slots > 1) {
      for (int i = end; i < end + n; ++i)
        if (p.batch.row_slot[i] != s) throw std::invalid_argument("Hy4.1: invalid slot map");
    }
    end += n;
  }
  if (end != rows || p.index_limit < 0 || p.index_limit > kMaxContext / kIdxGroup || !Hy4ValidTier(p.paging.tier))
    throw std::invalid_argument("Hy4.1: invalid attention pass");
  const auto g = ComputeHy4FlashPagedKvGeometry(p.paging.tier, p.paging.compact_index);
  if (g.kv_row_bytes != p.paging.kv_row_bytes || g.index_row_bytes != p.paging.index_row_bytes ||
      (p.exact_mode && (p.paging.tier != Hy4KvTier::kBf16 || p.paging.compact_index)))
    throw std::invalid_argument("Hy4.1: inconsistent KV format");
}
}  // namespace

void RunHy4MlaProjectTu(const Hy4DeviceAttention& a, int layer, const double* freq, const Hy4Pass& p) {
  CheckSequence(p);
  if (!freq || !a.q_norm_bf16 || !a.kv_norm_bf16) throw std::invalid_argument("Hy4.1: missing MLA gains or frequencies");
  LaunchHy4MlaProject(a, layer, freq, p);
}

void RunHy4CompressedIndexerTu(const Hy4DeviceIndexer& idx, int source, const double* freq, const Hy4Pass& p) {
  CheckSequence(p);
  LaunchHy4CompressedIndexer(idx, source, freq, p);
}

void RunHy4MlaAbsorbedTu(const Hy4DeviceAttention& a, int layer, const Hy4Pass& p) {
  CheckSequence(p);
  LaunchHy4MlaAbsorbed(a, layer, p);
}

void RunHy4MlaFlashTu(const Hy4DeviceAttention& a, int layer, const Hy4Pass& p) {
  CheckSequence(p);
  LaunchHy4MlaFlash(a, layer, p);
}

void RunHy4CommitSwaRingTu(int ring, const Hy4Pass& p) {
  CheckSequence(p);
  LaunchHy4CommitSwaRing(ring, p);
}

void RunHy4MlaOutputTu(const Hy4DeviceAttention& a, int layer, const Hy4Pass& p) {
  PassRows(p);
  LaunchHy4MlaOutput(a, layer, p);
}

void RunHy4LayerTu(const Hy4DeviceWeights& w, int layer, const Hy4PrefillPolicy& policy, const Hy4Pass& p) {
  if (layer < 0 || layer >= kLayers) throw std::invalid_argument("Hy4.1: invalid target layer");
  CheckSequence(p);
  const auto& l = w.layers[layer];
  const auto& a = l.attention;
  const bool sparse = Sparse(layer);
  const double* freq = sparse ? w.inv_freq_sparse : w.inv_freq_swa;
  RunHy4IhcPreTu(l.hc_attn, a.input_norm_bf16, false, p);
  RunHy4MlaProjectTu(a, layer, freq, p);
  if (sparse) RunHy4CompressedIndexerTu(l.indexer, kSparseSource[layer], freq, p);
  bool fused_o_xh = false;
  if (policy.expanded_flash && !p.exact_mode && !p.verify && p.batch.rows >= kHy4FlashMinRows) {
    CheckSequence(p);
    fused_o_xh = LaunchHy4MlaFlash(a, layer, p, true);
  } else {
    RunHy4MlaAbsorbedTu(a, layer, p);
  }
  if (!sparse) RunHy4CommitSwaRingTu(kSwaRing[layer], p);
  PassRows(p);
  LaunchHy4MlaOutput(a, layer, p, fused_o_xh);
  RunHy4IhcPostTu(a.post_norm_bf16, false, p);
  RunHy4IhcPreTu(l.hc_mlp, l.mlp_norm_bf16, false, p);
  if (layer == 0) RunHy4DenseMlpTu(l.dense, p);
  else RunHy4LatentMoeTu(l.moe, p);
  RunHy4IhcPostTu(l.output_norm_bf16, layer != 0, p);
}

}  // namespace crucible::hy4flash
