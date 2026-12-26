// SPDX-License-Identifier: Apache-2.0
// Crucible Rank-1 FITQ 2.0 Public Linear & Grouped-MoE Module Interface (`engine/fitq2/fitq2.h`).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fitq2_safetensors.h"
#include "kernels/fitq2_gemv.h"
#include "kernels/fitq2_wmma.h"

namespace crucible::fitq2_mod {

enum class Fitq2Mode : int32_t {
  kA16 = 0,  // Default on gfx1151: 0x6400 v_perm_b32 centered FP16 -> fdot2 / wmma_f32_16x16x16_f16_w32
  kA8 = 1,   // Dynamic per-128 INT8 -> sudot4 (v_dot4_i32_iu8) / wmma_i32_16x16x16_iu8_w32
};

enum class Fitq2Epilogue : int32_t {
  kStore = 0,
  kAddResidual = 1,
  kNemoClampedRelu2 = 2,
};

// Device/host POD view of a single FITQ 2.0 linear projection.
struct Fitq2MatrixView {
  const uint32_t* trellis_u32 = nullptr;  // Tile stream words (non-null for all trellis codes or repacked plain8)
  const uint8_t* plain8_u8 = nullptr;     // Optional raw U8 [N, K] row-major view for unrepacked plain8
  const uint16_t* suh_f16 = nullptr;      // [K] FP16 +-1.0 input RHT signs
  const uint16_t* svh_f16 = nullptr;      // [N] FP16 +-1.0 (or 0.0) output RHT signs
  const float* fitq_srow = nullptr;       // [N] FP32 positive per-row scales (applied pre-Hadamard)
  int32_t in_features = 0;                // K (multiple of 128)
  int32_t out_features = 0;               // N (multiple of 128)
  int32_t code_id = 0;                    // fitq2::CodeId
  int32_t words_u32 = 0;                  // u32 words per 16x16 tile
  int32_t centre_x2 = 0;                  // exact 2 * centre
  float unit = 1.0f;                      // IEEE-754 binary32 codebook unit
  fitq2_rt::Fitq2TileOrder tile_order = fitq2_rt::Fitq2TileOrder::kInputMajor;
};

// One NemoChonk ungated 2-matrix MoE expert: w1 [4096, 768] -> clamped_relu2 -> w2 [768, 4096].
struct Fitq2ExpertPairView {
  Fitq2MatrixView w1;
  Fitq2MatrixView w2;
};

static constexpr uint64_t kFitq2ExpertGroupMagic = 0x46495451324D4F45ULL;

static constexpr int32_t kFitq2MoeProfileHi4 = 0;
static constexpr int32_t kFitq2MoeProfileLo4 = 1;
static constexpr int32_t kFitq2MoeProfileTier8 = 2;  // "FITQ2MOE"

// Tagged expert-layer descriptor passed across NemoChonk's `ExpertTable` (`const uint8_t* const*`).
struct Fitq2ExpertGroupView {
  uint64_t magic = kFitq2ExpertGroupMagic;
  const Fitq2ExpertPairView* dev_experts = nullptr;   // Device array [num_experts]
  const Fitq2ExpertPairView* host_experts = nullptr;  // Host array [num_experts]
  int32_t num_experts = 512;
  int32_t latent_dim = 768;   // kLatent
  int32_t inner_dim = 4096;   // kInner
  Fitq2Mode mode = Fitq2Mode::kA16;

  // Scratch buffers in GPU UMA for up to max_slots = kChunk * kTop routes per dispatch:
  uint16_t* scratch_xh = nullptr;       // [max_slots * max(K, N)]
  int8_t* scratch_xq = nullptr;         // [max_slots * max(K, N)]
  float* scratch_xscale = nullptr;      // [max_slots * (max(K, N) / 128)]
  int32_t* scratch_xsum16 = nullptr;    // [max_slots * (max(K, N) / 16)]
  int32_t* scratch_xsum128 = nullptr;   // [max_slots * (max(K, N) / 128)]
  float* scratch_yrot = nullptr;        // [max_slots * max(K, N)]
  int32_t* scratch_group_slots = nullptr;  // [max_slots] route indices grouped by expert for WMMA
  int32_t* scratch_group_offs = nullptr;   // [num_experts + 1] CSR offsets for grouped WMMA
  int32_t* scratch_work = nullptr;         // Compact active experts + 32-row WMMA tile worklist
  int32_t max_slots = 0;
  int32_t code_profile = kFitq2MoeProfileTier8;
};

// Reusable GPU/host scratch workspace for standalone `LaunchFitq2Linear`.
struct Fitq2WorkspaceView {
  uint16_t* x_rot_f16 = nullptr;   // [max_m * max_k]
  int8_t* x_rot_i8 = nullptr;      // [max_m * max_k]
  float* x_scale = nullptr;        // [max_m * (max_k / 128)]
  int32_t* x_sum16 = nullptr;      // [max_m * (max_k / 16)]
  int32_t* x_sum128 = nullptr;     // [max_m * (max_k / 128)]
  float* y_rot = nullptr;          // [max_m * max_n]
};

inline Fitq2MatrixView MakeMatrixViewFromLoaded(const fitq2_rt::LoadedFitq2Linear& lin) {
  Fitq2MatrixView v{};
  if (lin.tile_order == fitq2_rt::Fitq2TileOrder::kOutputMajor && !lin.repacked.empty()) {
    v.trellis_u32 = lin.repacked.data();
    v.plain8_u8 = nullptr;
  } else {
    v.trellis_u32 = lin.raw_trellis_u32;
    v.plain8_u8 = lin.raw_plain8_u8;
  }
  v.suh_f16 = lin.suh_f16.data();
  v.svh_f16 = lin.svh_f16.data();
  v.fitq_srow = lin.fitq_srow.data();
  v.in_features = lin.in_features;
  v.out_features = lin.out_features;
  v.code_id = lin.code_id;
  v.words_u32 = lin.words_u32;
  v.centre_x2 = lin.centre_x2;
  v.unit = lin.unit;
  v.tile_order = lin.tile_order;
  return v;
}

// Host deterministic execution using the exact Wave32 GEMV (M <= 4 unless force_wmma) and WMMA (M >= 5)
// kernel emulators (identical 0x6400 FP16 centering, sudot4, pre-Hadamard unit*s_row, and 128-pt WHT).
inline void RunFitq2LinearHost(
    const Fitq2MatrixView& mat, const float* x_in, float* y_out, int M,
    Fitq2Mode mode = Fitq2Mode::kA16,
    Fitq2Epilogue epilogue = Fitq2Epilogue::kStore,
    bool force_wmma = false) {
  if (M <= 0) return;
  const int K = mat.in_features;
  const int N = mat.out_features;
  const bool use_wmma = force_wmma || (M > 4);
  std::vector<float> y_rot(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);

  if (mode == Fitq2Mode::kA16) {
    std::vector<uint16_t> xh(static_cast<size_t>(M) * static_cast<size_t>(K));
    fitq2_kernels::Fitq2RhtInA16Host(x_in, mat.suh_f16, xh.data(), M, K);
    if (!use_wmma) {
      for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = (M - m0 < 4) ? (M - m0) : 4;
        fitq2_kernels::Fitq2GemvA16Host(
            mat.trellis_u32, mat.plain8_u8, xh.data() + static_cast<size_t>(m0) * K,
            mat.fitq_srow, y_rot.data() + static_cast<size_t>(m0) * N,
            mc, K, N, mat.code_id, mat.words_u32, mat.centre_x2, mat.unit, mat.tile_order);
      }
    } else {
      fitq2_kernels::Fitq2WmmaA16Host(
          mat.trellis_u32, mat.plain8_u8, xh.data(), mat.fitq_srow, y_rot.data(),
          M, K, N, mat.code_id, mat.words_u32, mat.centre_x2, mat.unit, mat.tile_order);
    }
  } else {
    std::vector<int8_t> xq(static_cast<size_t>(M) * static_cast<size_t>(K));
    std::vector<float> xs(static_cast<size_t>(M) * static_cast<size_t>(K / 128));
    std::vector<int32_t> s16(static_cast<size_t>(M) * static_cast<size_t>(K / 16));
    std::vector<int32_t> s128(static_cast<size_t>(M) * static_cast<size_t>(K / 128));
    fitq2_kernels::Fitq2RhtInA8Host(x_in, mat.suh_f16, xq.data(), xs.data(), s16.data(), s128.data(), M, K);
    if (!use_wmma) {
      for (int m0 = 0; m0 < M; m0 += 4) {
        const int mc = (M - m0 < 4) ? (M - m0) : 4;
        fitq2_kernels::Fitq2GemvA8Host(
            mat.trellis_u32, mat.plain8_u8,
            xq.data() + static_cast<size_t>(m0) * K,
            xs.data() + static_cast<size_t>(m0) * (K / 128),
            s16.data() + static_cast<size_t>(m0) * (K / 16),
            mat.fitq_srow, y_rot.data() + static_cast<size_t>(m0) * N,
            mc, K, N, mat.code_id, mat.words_u32, mat.centre_x2, mat.unit, mat.tile_order);
      }
    } else {
      fitq2_kernels::Fitq2WmmaA8Host(
          mat.trellis_u32, mat.plain8_u8, xq.data(), xs.data(), s128.data(),
          mat.fitq_srow, y_rot.data(),
          M, K, N, mat.code_id, mat.words_u32, mat.centre_x2, mat.unit, mat.tile_order);
    }
  }
  fitq2_kernels::Fitq2RhtOutHost(y_rot.data(), mat.svh_f16, y_out, M, N, static_cast<int>(epilogue));
}

// Host execution of one NemoChonk ungated 2-matrix MoE expert (768 -> 4096 -> clamped_relu2 -> 768).
inline void RunFitq2MoeExpertHost(
    const Fitq2ExpertPairView& expert, const float* x_in, float* mid_buf, float* y_out, int M,
    Fitq2Mode mode = Fitq2Mode::kA16, bool force_wmma = false) {
  RunFitq2LinearHost(expert.w1, x_in, mid_buf, M, mode, Fitq2Epilogue::kNemoClampedRelu2, force_wmma);
  RunFitq2LinearHost(expert.w2, mid_buf, y_out, M, mode, Fitq2Epilogue::kStore, force_wmma);
}

// Modular HIP/CUDA kernel TU entry points (`fitq2_kernels_tu.hip`):
int LaunchFitq2LinearGpu(
    const Fitq2MatrixView& mat,
    const Fitq2WorkspaceView& ws,
    const float* d_x_in,
    float* d_y_out,
    int M,
    Fitq2Mode mode,
    Fitq2Epilogue epilogue,
    bool force_wmma = false,
    void* stream = nullptr);

int LaunchFitq2MoeStepGpu(
    const Fitq2ExpertGroupView& group,
    bool step_w2,
    const int* d_expert_ids,
    const float* d_in,
    float* d_out,
    int m_tokens,
    int top_k,
    void* stream = nullptr,
    bool chained_w2_xh = false,
    bool skip_csr = false);

int LaunchFitq2MoeExpertsGpu(
    const Fitq2ExpertGroupView& group,
    const int* d_expert_ids,
    const float* d_down,
    float* d_mid,
    float* d_out,
    int m_tokens,
    int top_k,
    void* stream = nullptr);

}  // namespace crucible::fitq2_mod
