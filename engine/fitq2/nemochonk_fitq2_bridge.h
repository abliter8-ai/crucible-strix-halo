// SPDX-License-Identifier: Apache-2.0
// Crucible `engine/model/nemochonk/` <-> `engine/fitq2/` Bridge (`nemochonk_fitq2_bridge.h`).
// Connects sharded GPTQModel EXL3-FITQ 2.0 NemoChonk packs (`3.15 bpw` & `1.90 bpw`) to Crucible's
// `nemochonk::Weights`, `gpu::Experts`, `mtp-s125-bf16-overlay.safetensors` (`IP575_DRAFT_OVERLAY`),
// `abliteration_edit.safetensors` (`CRUCIBLE_ABLATE`), and `kittyCart` FFI.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "fitq2.h"

namespace crucible::fitq2_nemo {

// Thread-safe host registry of live Fitq2NemoArena table handles so callers holding opaque
// `const uint8_t* const*` ExpertTable pointers never dereference non-host device memory.
inline std::mutex& Fitq2HandleRegistryMutex() {
  static std::mutex m;
  return m;
}
inline std::unordered_set<const uint8_t* const*>& Fitq2HandleRegistry() {
  static std::unordered_set<const uint8_t* const*> s;
  return s;
}
inline bool IsRegisteredFitq2TableHandle(const uint8_t* const* table) noexcept {
  if (!table) return false;
  std::lock_guard<std::mutex> lk(Fitq2HandleRegistryMutex());
  return Fitq2HandleRegistry().find(table) != Fitq2HandleRegistry().end();
}

inline fitq2_mod::Fitq2Mode ResolveFitq2RouteModeFromEnv() noexcept {
  const char* env = std::getenv("CRUCIBLE_FITQ2_ROUTE");
  if (!env || !*env) return fitq2_mod::Fitq2Mode::kA16;
  if ((env[0] == 'a' || env[0] == 'A') && env[1] == '8') return fitq2_mod::Fitq2Mode::kA8;
  return fitq2_mod::Fitq2Mode::kA16;
}

// Self-contained GPU/host allocation helper matching `nemochonk::Buffer` semantics without circular includes.
class Fitq2RawBuffer {
 public:
  Fitq2RawBuffer() = default;
  Fitq2RawBuffer(const Fitq2RawBuffer&) = delete;
  Fitq2RawBuffer& operator=(const Fitq2RawBuffer&) = delete;
  ~Fitq2RawBuffer() { Reset(); }

  void Allocate(size_t bytes) {
    if (!bytes) return;
    Reset();
#if defined(__HIPCC__)
    if (hipMalloc(reinterpret_cast<void**>(&ptr_), bytes) != hipSuccess) {
      throw std::runtime_error("fitq2_nemo: hipMalloc failed for expert arena");
    }
#elif defined(__CUDACC__)
    if (cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes) != cudaSuccess) {
      throw std::runtime_error("fitq2_nemo: cudaMalloc failed for expert arena");
    }
#else
    ptr_ = static_cast<uint8_t*>(::operator new(bytes, std::align_val_t{256}));
#endif
    size_ = bytes;
  }

  void Reset() noexcept {
    if (!ptr_) return;
#if defined(__HIPCC__)
    (void)hipFree(ptr_);
#elif defined(__CUDACC__)
    (void)cudaFree(ptr_);
#else
    ::operator delete(ptr_, std::align_val_t{256});
#endif
    ptr_ = nullptr;
    size_ = 0;
  }

  static void Upload(void* dst, const void* src, size_t bytes) {
    if (!bytes) return;
#if defined(__HIPCC__)
    if (hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice) != hipSuccess) {
      throw std::runtime_error("fitq2_nemo: hipMemcpy H2D failed");
    }
#elif defined(__CUDACC__)
    if (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      throw std::runtime_error("fitq2_nemo: cudaMemcpy H2D failed");
    }
#else
    std::memcpy(dst, src, bytes);
#endif
  }

  uint8_t* Data() const noexcept { return ptr_; }
  size_t Size() const noexcept { return size_; }

 private:
  uint8_t* ptr_ = nullptr;
  size_t size_ = 0;
};

// Holds all 28 target MoE layers + 1 MTP draft MoE layer (29 * 512 = 14,848 routed experts)
// compressed directly as output-major FITQ 2.0 tiles in UMA, plus shared scratch for grouped WMMA/GEMV.
class Fitq2NemoArena {
 public:
  static constexpr int kNemoMoeGroups = 29;  // 28 target 'E' blocks + 1 mtp_layers.0
  static constexpr int kNemoExperts = 512;
  static constexpr int kNemoLatent = 768;
  static constexpr int kNemoInner = 4096;
  static constexpr int kNemoMaxChunk = 512;  // Matches nemochonk::kChunk
  static constexpr int kNemoTopK = 10;       // Matches nemochonk::kTop

  explicit Fitq2NemoArena(fitq2_mod::Fitq2Mode mode = ResolveFitq2RouteModeFromEnv())
      : mode_(mode) {}

  ~Fitq2NemoArena() {
    std::lock_guard<std::mutex> lk(Fitq2HandleRegistryMutex());
    for (int g = 0; g < kNemoMoeGroups; ++g) {
      Fitq2HandleRegistry().erase(&table_ptrs_[static_cast<size_t>(g)]);
    }
  }

  fitq2_mod::Fitq2Mode Mode() const noexcept { return mode_; }

  void AllocateScratch(int max_chunk = kNemoMaxChunk) {
    const int max_slots = max_chunk * kNemoTopK;
    const size_t max_dim = kNemoInner;
    scratch_xh_.Allocate(static_cast<size_t>(max_slots) * max_dim * sizeof(uint16_t));
    scratch_xq_.Allocate(static_cast<size_t>(max_slots) * max_dim * sizeof(int8_t));
    scratch_xscale_.Allocate(static_cast<size_t>(max_slots) * (max_dim / 128) * sizeof(float));
    scratch_xsum16_.Allocate(static_cast<size_t>(max_slots) * (max_dim / 16) * sizeof(int32_t));
    scratch_xsum128_.Allocate(static_cast<size_t>(max_slots) * (max_dim / 128) * sizeof(int32_t));
    scratch_yrot_.Allocate(static_cast<size_t>(max_slots) * max_dim * sizeof(float));
    scratch_group_slots_.Allocate(static_cast<size_t>(max_slots) * sizeof(int32_t));
    scratch_group_offs_.Allocate(static_cast<size_t>(kNemoExperts + 1) * sizeof(int32_t));
    const size_t max_wtiles = static_cast<size_t>(max_slots / 32 + kNemoExperts + 16);
    const size_t work_ints = 4u + static_cast<size_t>(kNemoExperts) + 2u * max_wtiles;
    scratch_work_.Allocate(work_ints * sizeof(int32_t));
    max_slots_ = max_slots;
  }

  // Loads and uploads one 512-expert MoE group (`prefix` = "layers.1" or "mtp_layers.0").
  void LoadMoeGroup(fitq2_rt::Fitq2Checkpoint& ck, int group_idx, const std::string& prefix) {
    if (group_idx < 0 || group_idx >= kNemoMoeGroups) {
      throw std::runtime_error("fitq2_nemo: MoE group index out of range");
    }
    ck.PreloadAllShards();
    std::vector<fitq2_rt::LoadedFitq2Linear> w1_loaded(kNemoExperts);
    std::vector<fitq2_rt::LoadedFitq2Linear> w2_loaded(kNemoExperts);
    auto align256 = [](size_t n) { return (n + 255u) & ~size_t(255u); };

    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int nt = std::min(kNemoExperts, std::min(hw, 16));
    {
      std::string first_err;
      std::mutex err_mu;
      std::vector<std::thread> pool;
      pool.reserve(static_cast<size_t>(nt));
      for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&, t]() {
          try {
            for (int e = t; e < kNemoExperts; e += nt) {
              const std::string s1 = fitq2_rt::ResolveNemoChonkFitq2Stem(
                  ck, prefix + ".experts." + std::to_string(e) + ".w1");
              const std::string s2 = fitq2_rt::ResolveNemoChonkFitq2Stem(
                  ck, prefix + ".experts." + std::to_string(e) + ".w2");
              if (s1.empty() || s2.empty()) {
                throw std::runtime_error("fitq2_nemo: missing routed expert FITQ2 stem in " + prefix);
              }
              w1_loaded[static_cast<size_t>(e)] = fitq2_rt::LoadAndValidateFitq2Linear(ck, s1, /*repack_output_major=*/true);
              w2_loaded[static_cast<size_t>(e)] = fitq2_rt::LoadAndValidateFitq2Linear(ck, s2, /*repack_output_major=*/true);
            }
          } catch (const std::exception& ex) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (first_err.empty()) first_err = ex.what();
          }
        });
      }
      for (auto& th : pool) th.join();
      if (!first_err.empty()) throw std::runtime_error(first_err);
    }

    std::vector<size_t> exp_offs(static_cast<size_t>(kNemoExperts), 0);
    size_t slab_bytes = 0;
    for (int e = 0; e < kNemoExperts; ++e) {
      exp_offs[static_cast<size_t>(e)] = slab_bytes;
      const auto& a = w1_loaded[static_cast<size_t>(e)];
      const auto& b = w2_loaded[static_cast<size_t>(e)];
      slab_bytes += align256(a.repacked.size() * sizeof(uint32_t));
      slab_bytes += align256(a.suh_f16.size() * sizeof(uint16_t));
      slab_bytes += align256(a.svh_f16.size() * sizeof(uint16_t));
      slab_bytes += align256(a.fitq_srow.size() * sizeof(float));
      slab_bytes += align256(b.repacked.size() * sizeof(uint32_t));
      slab_bytes += align256(b.suh_f16.size() * sizeof(uint16_t));
      slab_bytes += align256(b.svh_f16.size() * sizeof(uint16_t));
      slab_bytes += align256(b.fitq_srow.size() * sizeof(float));
    }

    auto& slab = group_slabs_[static_cast<size_t>(group_idx)];
    slab.Allocate(slab_bytes);
    uint8_t* dev_base = slab.Data();

    auto& host_pairs = host_group_pairs_[static_cast<size_t>(group_idx)];
    host_pairs.resize(kNemoExperts);

#if defined(__HIPCC__) || defined(__CUDACC__)
    std::vector<uint8_t> host_staging(slab_bytes);
    uint8_t* host_base = host_staging.data();
#else
    uint8_t* host_base = dev_base;
#endif

    {
      std::vector<std::thread> pool;
      pool.reserve(static_cast<size_t>(nt));
      for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&, t]() {
          for (int e = t; e < kNemoExperts; e += nt) {
            size_t off = exp_offs[static_cast<size_t>(e)];
            auto stage = [&](const void* src, size_t nbytes) -> void* {
              std::memcpy(host_base + off, src, nbytes);
              void* dev_ptr = dev_base + off;
              off += align256(nbytes);
              return dev_ptr;
            };
            auto& a = w1_loaded[static_cast<size_t>(e)];
            auto& b = w2_loaded[static_cast<size_t>(e)];
            fitq2_mod::Fitq2ExpertPairView pv{};
            pv.w1 = fitq2_mod::MakeMatrixViewFromLoaded(a);
            pv.w1.trellis_u32 = static_cast<const uint32_t*>(stage(a.repacked.data(), a.repacked.size() * sizeof(uint32_t)));
            pv.w1.plain8_u8 = nullptr;
            pv.w1.suh_f16 = static_cast<const uint16_t*>(stage(a.suh_f16.data(), a.suh_f16.size() * sizeof(uint16_t)));
            pv.w1.svh_f16 = static_cast<const uint16_t*>(stage(a.svh_f16.data(), a.svh_f16.size() * sizeof(uint16_t)));
            pv.w1.fitq_srow = static_cast<const float*>(stage(a.fitq_srow.data(), a.fitq_srow.size() * sizeof(float)));
            std::vector<uint32_t>().swap(a.repacked);

            pv.w2 = fitq2_mod::MakeMatrixViewFromLoaded(b);
            pv.w2.trellis_u32 = static_cast<const uint32_t*>(stage(b.repacked.data(), b.repacked.size() * sizeof(uint32_t)));
            pv.w2.plain8_u8 = nullptr;
            pv.w2.suh_f16 = static_cast<const uint16_t*>(stage(b.suh_f16.data(), b.suh_f16.size() * sizeof(uint16_t)));
            pv.w2.svh_f16 = static_cast<const uint16_t*>(stage(b.svh_f16.data(), b.svh_f16.size() * sizeof(uint16_t)));
            pv.w2.fitq_srow = static_cast<const float*>(stage(b.fitq_srow.data(), b.fitq_srow.size() * sizeof(float)));
            std::vector<uint32_t>().swap(b.repacked);

            host_pairs[static_cast<size_t>(e)] = pv;
          }
        });
      }
      for (auto& th : pool) th.join();
    }

#if defined(__HIPCC__) || defined(__CUDACC__)
    Fitq2RawBuffer::Upload(dev_base, host_base, slab_bytes);
#endif

    auto& dev_desc_buf = group_desc_bufs_[static_cast<size_t>(group_idx)];
    dev_desc_buf.Allocate(kNemoExperts * sizeof(fitq2_mod::Fitq2ExpertPairView));
    Fitq2RawBuffer::Upload(dev_desc_buf.Data(), host_pairs.data(),
                           kNemoExperts * sizeof(fitq2_mod::Fitq2ExpertPairView));

    auto& gv = group_views_[static_cast<size_t>(group_idx)];
    gv.magic = fitq2_mod::kFitq2ExpertGroupMagic;
    gv.dev_experts = reinterpret_cast<const fitq2_mod::Fitq2ExpertPairView*>(dev_desc_buf.Data());
    gv.host_experts = host_pairs.data();
    gv.num_experts = kNemoExperts;
    gv.latent_dim = kNemoLatent;
    gv.inner_dim = kNemoInner;
    gv.mode = mode_;
    gv.scratch_xh = reinterpret_cast<uint16_t*>(scratch_xh_.Data());
    gv.scratch_xq = reinterpret_cast<int8_t*>(scratch_xq_.Data());
    gv.scratch_xscale = reinterpret_cast<float*>(scratch_xscale_.Data());
    gv.scratch_xsum16 = reinterpret_cast<int32_t*>(scratch_xsum16_.Data());
    gv.scratch_xsum128 = reinterpret_cast<int32_t*>(scratch_xsum128_.Data());
    gv.scratch_yrot = reinterpret_cast<float*>(scratch_yrot_.Data());
    gv.scratch_group_slots = reinterpret_cast<int32_t*>(scratch_group_slots_.Data());
    gv.scratch_group_offs = reinterpret_cast<int32_t*>(scratch_group_offs_.Data());
    gv.scratch_work = reinterpret_cast<int32_t*>(scratch_work_.Data());
    gv.max_slots = max_slots_;
    bool all_hi4 = true, all_lo4 = true;
    for (int e = 0; e < kNemoExperts; ++e) {
      for (int32_t cid : {host_pairs[static_cast<size_t>(e)].w1.code_id, host_pairs[static_cast<size_t>(e)].w2.code_id}) {
        if (cid != fitq2::CODE_FQ2P5 && cid != fitq2::CODE_FQ3 && cid != fitq2::CODE_FQ3P5 && cid != fitq2::CODE_FQ4) all_hi4 = false;
        if (cid != fitq2::CODE_FQ1P5 && cid != fitq2::CODE_FQ1P75 && cid != fitq2::CODE_FQ2 && cid != fitq2::CODE_FQ2P5) all_lo4 = false;
      }
    }
    gv.code_profile = all_hi4 ? fitq2_mod::kFitq2MoeProfileHi4 : (all_lo4 ? fitq2_mod::kFitq2MoeProfileLo4 : fitq2_mod::kFitq2MoeProfileTier8);

    // Store pointer to `gv` inside `table_ptrs_[group_idx]` so `Weights::Experts(group)` can return
    // `&table_ptrs_[group_idx]` (`const uint8_t* const*`), carrying the tagged `Fitq2ExpertGroupView*`!
    table_ptrs_[static_cast<size_t>(group_idx)] = reinterpret_cast<const uint8_t*>(&gv);
    {
      std::lock_guard<std::mutex> lk(Fitq2HandleRegistryMutex());
      Fitq2HandleRegistry().insert(&table_ptrs_[static_cast<size_t>(group_idx)]);
    }
  }

  const uint8_t* const* ExpertTableHandle(int group_idx) const noexcept {
    return &table_ptrs_[static_cast<size_t>(group_idx)];
  }

 private:
  fitq2_mod::Fitq2Mode mode_;
  int32_t max_slots_ = 0;
  std::array<Fitq2RawBuffer, kNemoMoeGroups> group_slabs_;
  std::array<Fitq2RawBuffer, kNemoMoeGroups> group_desc_bufs_;
  std::array<std::vector<fitq2_mod::Fitq2ExpertPairView>, kNemoMoeGroups> host_group_pairs_;
  std::array<fitq2_mod::Fitq2ExpertGroupView, kNemoMoeGroups> group_views_{};
  std::array<const uint8_t*, kNemoMoeGroups> table_ptrs_{};

  Fitq2RawBuffer scratch_xh_;
  Fitq2RawBuffer scratch_xq_;
  Fitq2RawBuffer scratch_xscale_;
  Fitq2RawBuffer scratch_xsum16_;
  Fitq2RawBuffer scratch_xsum128_;
  Fitq2RawBuffer scratch_yrot_;
  Fitq2RawBuffer scratch_group_slots_;
  Fitq2RawBuffer scratch_group_offs_;
  Fitq2RawBuffer scratch_work_;
};

// Inspects `table` (`const uint8_t* const*`) to check if it is a registered host Fitq2ExpertGroupView handle.
inline const fitq2_mod::Fitq2ExpertGroupView* FindRegisteredFitq2Group(const uint8_t* const* table) noexcept {
  if (!IsRegisteredFitq2TableHandle(table)) return nullptr;
  const auto* candidate = reinterpret_cast<const fitq2_mod::Fitq2ExpertGroupView*>(table[0]);
  return (candidate && candidate->magic == fitq2_mod::kFitq2ExpertGroupMagic) ? candidate : nullptr;
}

// Host-table unwrap helper (for registered arenas or explicit host unit-test table handles).
inline const fitq2_mod::Fitq2ExpertGroupView* UnwrapFitq2ExpertTable(const uint8_t* const* table) noexcept {
  if (const auto* reg = FindRegisteredFitq2Group(table)) return reg;
  if (!table || (reinterpret_cast<uintptr_t>(table) & 7u) != 0u || !table[0]) return nullptr;
  const auto* candidate = reinterpret_cast<const fitq2_mod::Fitq2ExpertGroupView*>(table[0]);
  if ((reinterpret_cast<uintptr_t>(candidate) & 7u) != 0u) return nullptr;
  return (candidate->magic == fitq2_mod::kFitq2ExpertGroupMagic) ? candidate : nullptr;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
inline bool TryLaunchFitq2NemoExpertStep(
    const uint8_t* const* table, bool step_w2, const int* d_ids, const float* d_in,
    float* d_out, int m_tokens, int top_k, void* stream = nullptr) {
  const auto* gv = FindRegisteredFitq2Group(table);
  if (!gv) return false;
  const int err = fitq2_mod::LaunchFitq2MoeStepGpu(*gv, step_w2, d_ids, d_in, d_out, m_tokens, top_k, stream);
  if (err != 0) {
    throw std::runtime_error("fitq2_nemo: LaunchFitq2MoeStepGpu failed with code " + std::to_string(err));
  }
  return true;
}

inline bool TryLaunchFitq2NemoExperts(
    const uint8_t* const* table, const int* d_ids, const float* d_down,
    float* d_mid, float* d_out, int m_tokens, int top_k, void* stream = nullptr) {
  const auto* gv = FindRegisteredFitq2Group(table);
  if (!gv) return false;
  const int err = fitq2_mod::LaunchFitq2MoeExpertsGpu(*gv, d_ids, d_down, d_mid, d_out, m_tokens, top_k, stream);
  if (err != 0) {
    throw std::runtime_error("fitq2_nemo: LaunchFitq2MoeExpertsGpu failed with code " + std::to_string(err));
  }
  return true;
}
#endif

inline void RunFitq2NemoExpertsCpu(
    const uint8_t* const* table, const int* host_ids, const float* down_row,
    float* mid_buf, float* out_buf, int top_k) {
  const auto* gv = UnwrapFitq2ExpertTable(table);
  if (!gv || !gv->host_experts) {
    throw std::runtime_error("fitq2_nemo: invalid CPU Fitq2ExpertGroupView table");
  }
  for (int r = 0; r < top_k; ++r) {
    const int exp_id = host_ids[r];
    fitq2_mod::RunFitq2MoeExpertHost(
        gv->host_experts[exp_id],
        down_row,
        mid_buf + static_cast<size_t>(r) * gv->inner_dim,
        out_buf + static_cast<size_t>(r) * gv->latent_dim,
        /*M=*/1,
        gv->mode);
  }
}

// Accurate UMA memory reservation for FITQ 2.0 sharded NemoChonk packs (`~36.4 GiB` @ 3.15 bpw,
// `~21.5 GiB` @ 1.90 bpw, plus workspace + paged KV budget).
inline uint64_t Fitq2NemoReservationBytes(const std::string& root, int context, bool vision) {
  fitq2_rt::Fitq2Checkpoint ck(root);
  const uint64_t shard_bytes = ck.TotalUniqueShardBytes();
  const uint64_t workspace_and_scratch = (1792ULL << 20);  // Workspace + GDP snapshots + FITQ2 MoE scratch
  const uint64_t kv_bytes = 6440ULL * static_cast<uint64_t>(context);
  const uint64_t vis_bytes = vision ? (1024ULL << 20) : 0ULL;
  return shard_bytes + workspace_and_scratch + kv_bytes + vis_bytes;
}

}  // namespace crucible::fitq2_nemo
