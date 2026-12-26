#pragma once
#include "loader.h"
#include "vision.h"
#include "../../fitq2/nemochonk_fitq2_bridge.h"
#include <charconv>
#include <array>
#include <cmath>
#include <deque>
#include <memory>
#include <new>
#ifdef __HIPCC__
#include "../../gfx1151/common.h"
#include "kernels/gdp.h"
#include "kernels/huffman_device.h"
#include "kernels/g64.h"
#include "overlay.h"
#include "hot_loader.h"
#include "draft_loader.h"
#endif

namespace crucible::nemochonk {
class Buffer {
 public:
  Buffer() = default;
  explicit Buffer(size_t bytes) { Allocate(bytes); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Allocate(size_t n) {
    Require(!ptr_ && n, "bad allocation request");
#ifdef __HIPCC__
    HIP_OK(hipMalloc(reinterpret_cast<void**>(&ptr_), n));
#else
    ptr_ = static_cast<uint8_t*>(::operator new(n, std::align_val_t{256}));
#endif
  }
  bool TryAllocate(size_t n) noexcept {
    if (ptr_ || !n) return false;
#ifdef __HIPCC__
    const hipError_t err = hipMalloc(reinterpret_cast<void**>(&ptr_), n);
    if (err != hipSuccess) {
      ptr_ = nullptr;
      (void)hipGetLastError();
      return false;
    }
    return ptr_ != nullptr;
#else
    ptr_ = static_cast<uint8_t*>(::operator new(n, std::align_val_t{256}, std::nothrow));
    return ptr_ != nullptr;
#endif
  }
  void Reset() {
    if (!ptr_) return;
#ifdef __HIPCC__
    HIP_OK(hipFree(ptr_));
#else
    ::operator delete(ptr_, std::align_val_t{256});
#endif
    ptr_ = nullptr;
  }
  ~Buffer() {
    if (!ptr_) return;
#ifdef __HIPCC__
    HIP_OK_CLEANUP(hipFree(ptr_));
#else
    ::operator delete(ptr_,std::align_val_t{256});
#endif
  }
  uint8_t* Data() const { return ptr_; }
  static void Upload(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpy(dst,src,bytes,hipMemcpyHostToDevice));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  static void Fetch(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpy(dst,src,bytes,hipMemcpyDeviceToHost));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  static void Copy(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpyAsync(dst,src,bytes,hipMemcpyDeviceToDevice,0));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  void Zero(size_t n) {
#ifdef __HIPCC__
    HIP_OK(hipMemsetAsync(ptr_,0,n,0));
#else
    std::memset(ptr_,0,n);
#endif
  }
 private:
  uint8_t* ptr_ = nullptr;
};

inline uint64_t Reservation(int context, bool exact = true, bool vision = false) {
  Require(context > 0 && context <= kNemoContext, "context outside 1..1048576");
  // Covers sizeof(Workspace) + kBank + gpu::kSnapshots (< 1280 MiB per forward.h:73).
  const uint64_t base = (exact ? kResident : kPackedResident) + kTables + (1280ULL<<20) + 262144 + 6440ULL*context;
  return vision ? base + kVisionResident + kVisionWorkspaceBytes : base;
}
// Admission at session creation covers only allocations after engine load.
// Unified dynamic paged KV pool shares physical pages across all 1..16 slots.
// Each additional slot holds O(1) GDP bank, eight verification states, draft
// anchor, prior logits, and a 64 KiB device page table (no static per-slot KV).
inline uint64_t AdditionalReservation(int context, int slots, bool resume, int cache_mib) {
  Require(context>0 && context<=kNemoContext && slots>=1 && slots<=kMaxSlots && cache_mib>=0,
          "invalid session memory plan");
  constexpr uint64_t mib=1ULL<<20;
  // Single-slot lookup also uses the packed pass. Each peer needs
  // 104.25 MiB beyond the previous four-row rollback bank.
  const uint64_t shared=(64 + (resume && slots>1 ? slots*32 : 0))*mib;
  // LookupIndex uses up to two 14-byte chains plus a four-byte token per
  // ring entry. Round up to a power of two and allow two bucket arrays.
  const uint64_t lookup=slots*(64ULL*context + mib);
  return cache_mib*mib + shared + lookup + uint64_t(slots-1)*(272*mib);
}
inline void CheckScales(const std::string& name, const uint8_t* src, size_t bytes) {
  if (name.ends_with(".qscale_weight")) {
    Require(bytes%4 == 0, "partial scale");
    for (size_t i = 0; i < bytes; i += 4) {
      uint32_t bits;
      std::memcpy(&bits,src+i,4);
      Require(bits && bits < 0x7f800000u && !(bits & 0x7fffffu), "expected positive power-of-two qscale");
    }
  } else if (name.ends_with(".weight_scale")) {
    Require(!std::memchr(src,255,bytes), "invalid UE8M0 scale");
  }
}

#ifdef __HIPCC__
// Build these before allocating the expert arenas. The largest transient pair
// (the BF16 head and its host encoding) never overlaps the full resident model.
struct LosslessMatrix {
  Buffer words, rows, table;
  kernels::huffman::View view{};

  void Load(std::span<const uint16_t> raw) {
    const auto packed = kernels::huffman::Pack(raw);
    words.Allocate(packed.words.size()*sizeof(uint32_t));
    rows.Allocate(packed.rows.size()*sizeof(kernels::huffman::Row));
    table.Allocate(sizeof(packed.table));
    Buffer::Upload(words.Data(),packed.words.data(),packed.words.size()*sizeof(uint32_t));
    Buffer::Upload(rows.Data(),packed.rows.data(),packed.rows.size()*sizeof(kernels::huffman::Row));
    Buffer::Upload(table.Data(),packed.table.data(),sizeof(packed.table));
    view = {reinterpret_cast<const uint32_t*>(words.Data()),
            reinterpret_cast<const kernels::huffman::Row*>(rows.Data()),
            reinterpret_cast<const uint32_t*>(table.Data()),unsigned(packed.words.size()),
            unsigned(packed.rows.size()),packed.escape_bits};
  }
};

struct GroupedMatrix {
  Buffer packed;
  kernels::g64::Matrix view{};

  kernels::g64::Matrix AllocateFormat(int n,int k,int format) {
    if (format>=4 && format<=8) return Allocate(n,k,format);
    namespace low=kernels::lowbit;
    Require(format==low::kQ2 || format==low::kQ3 || format==low::kQ3G16,"invalid imported matrix format");
    const auto bytes=low::ValueBytes(format,n*k);
    const auto scales=low::ScaleCount(format,n*k);
    packed.Allocate(bytes+2*scales);
    view={packed.Data(),scales ? reinterpret_cast<uint16_t*>(packed.Data()+bytes) : nullptr,
          n,k,false,low::CodeBits(format)};
    view.group=low::Group(format);
    return view;
  }

  kernels::g64::Matrix Allocate(int n, int k, int bits=8) {
    const size_t count=size_t(n)*k, bytes=count*bits/8;
    packed.Allocate(bytes+count/(bits==8 ? 32 : 16));
    view={packed.Data(),reinterpret_cast<uint16_t*>(packed.Data()+bytes),n,k,
          bits==8 && k==kWidth && n!=kVocab && n%128==0,bits};
    return view;
  }
};

struct ScaledMatrix {
  Buffer packed;
  kernels::Mx8Matrix view{};

  void Load(const uint16_t* w, const float* scales, int n, int k, int* bad) {
    const size_t count = size_t(n)*k;
    packed.Allocate(count+count/32);
    const bool striped = k==kInner;
    HIP_OK(kernels::PackMx8(w,scales,packed.Data(),packed.Data()+count,n,k,bad,nullptr,striped));
    view = {packed.Data(),packed.Data()+count,n,k,striped};
  }
};
#endif

struct NemoCapacityError : std::runtime_error { using std::runtime_error::runtime_error; };
class Weights {
 public:
  explicit Weights(const std::string& root, int context, bool exact=true, bool vision=false)
      : exact_(exact), vision_(vision) {
    if (fitq2_rt::IsFitq2CheckpointDir(root)) {
      InitFitq2Weights(root, context);
      return;
    }
    ValidateParams(ReadText(root + "/params.json"));
    auto schema = Schema(vision_);
    auto index = ParseIndex(ReadText(root + "/consolidated.safetensors.index.json"),schema);
    // Reject incomplete downloads before reserving tens of GiB. Stream checks the reopened files too.
#ifdef __HIPCC__
    std::unordered_map<std::string,uint64_t> offsets;
#endif
    std::array<uint64_t,4> sizes{};
    for (const auto& [key,t] : schema) sizes[index.at(key)] += t.Bytes();
    for (int i=0;i<4;++i) {
      File file(root + "/" + Shard(i));
      auto header = file.Header();
      Require(file.size-8-header.size() == sizes[i], "incomplete shard");
      for (const auto& e : ParseNemoHeader(header,schema,sizes[i])) {
        Require(index.at(e.name) == i, "wrong shard");
#ifdef __HIPCC__
        if (schema.at(e.name).dtype != "U8") offsets.emplace(e.name,8+header.size()+e.start);
#endif
      }
    }
    const auto need = Reservation(context, exact_, vision_);
#ifdef __HIPCC__
    size_t available = 0, total = 0;
    HIP_OK(hipMemGetInfo(&available,&total));
    if (available < need) throw NemoCapacityError("insufficient GPU memory for this context");
    DraftOverlay draft(exact_,schema);
    LearnedProjections learned(exact_);
    if (exact_) PackProjections(root,schema,index,offsets);
    else PackG64(root,schema,index,offsets,learned,draft);
    learned.Finish();
    SelectedExperts hot(exact_,schema);
    hot.Load(hot_,address_);
#else
    const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    Require(pages > 0 && page > 0 && uint64_t(pages)*page >= need, "insufficient host memory");
#endif
    Reserve(schema,index);
    Stream(root,schema,index,[&](const std::string& key, uint64_t offset, const uint8_t* src, size_t size) {
#ifdef __HIPCC__
      if (auto* trained=draft.Find(key,offset,size)) src=trained;
      if (CompactScales(key)) {
        Require(offset==0,"partial expert scale matrix");
        const std::span<const uint8_t> raw(src,size);
        const auto words=key.ends_with(".w2.weight_scale") ? kernels::expert_scales::Pack<true>(raw)
                                                          : kernels::expert_scales::Pack<false>(raw);
        StoreScales(key,words);
        return;
      }
#endif
      CheckScales(key,src,size);
#ifdef __HIPCC__
      // The 256-byte arena alignment leaves room for these expanded scalars.
      if (key.ends_with(".A_log") || key.ends_with(".dt_bias") || key.ends_with("_logit")) {
        std::array<float,kernels::kGdpHeads> expanded;
        for (size_t j=0;j<size/sizeof(uint16_t);++j)
          expanded[j] = kernels::format::Expand(reinterpret_cast<const uint16_t*>(src)[j]);
        Buffer::Upload(address_.at(key),expanded.data(),size*2);
        return;
      }
#endif
      Buffer::Upload(address_.at(key) + offset,src,size);
    });
    MakeTables();
#ifdef __HIPCC__
    draft.Finish();
    kernels::linear::StripeW2<><<<dim3(kLatent/16,kExperts,kMoe+1),256>>>(
        reinterpret_cast<uint8_t* const*>(tables_.Data()));
    HIP_OK(hipGetLastError());
    StackFilters();
#endif
  }
  const uint16_t* Bf(const std::string& key) const {
    return reinterpret_cast<const uint16_t*>(address_.at(key));
  }
  const float* Float(const std::string& key) const {
    return reinterpret_cast<const float*>(address_.at(key));
  }
  bool Mixed(int group) const { return mixed_[group]; }
  const uint8_t* const* Experts(int group) const {
    if (fitq2_arena_) return fitq2_arena_->ExpertTableHandle(group);
    return reinterpret_cast<const uint8_t* const*>(tables_.Data()) + group*4*kExperts;
  }
  bool HasVision() const noexcept { return vision_; }
#ifdef __HIPCC__
  kernels::Mx8Matrix Mx8(const std::string& key) const { return scaled_.at(key).view; }
  kernels::huffman::View Lossless(const std::string& key) const { return lossless_.at(key).view; }
  kernels::GdpWeights Gdp(int layer) const { return gdp_[layer]; }
  bool Exact() const { return exact_; }
  kernels::g64::Matrix Q8(const std::string& key) const { return grouped_.at(key).view; }
#endif
 private:
 public:
  bool HasFitq2Experts() const noexcept { return static_cast<bool>(fitq2_arena_); }

 private:
  static float Fp16BitsToF32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
      if (frac != 0) {
        const float v = std::ldexp(static_cast<float>(frac), -24);
        return (h & 0x8000u) ? -v : v;
      }
      bits = sign;
    } else if (exp == 31) {
      bits = sign | 0x7F800000u | (frac << 13);
    } else {
      bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
  }

  static std::string ResolvePlainFitq2Tensor(const fitq2_rt::Fitq2Checkpoint& ck, const std::string& meg_key) {
    auto check_pfx = [&](const std::string& rel) -> std::string {
      if (ck.Has(rel)) return rel;
      for (const char* pfx : {"model.language_model.", "language_model.model.", "model.", "language_model."}) {
        const std::string c = std::string(pfx) + rel;
        if (ck.Has(c)) return c;
      }
      return "";
    };
    auto resolve_block_sfx = [&](const std::string& base, const std::string& raw_sfx) -> std::string {
      std::string sfx = raw_sfx;
      const std::string disc = ".writer.discount.retention_logit";
      const size_t dpos = sfx.find(disc);
      if (dpos != std::string::npos) {
        sfx = sfx.substr(0, dpos) + ".writer.retention_logit" + sfx.substr(dpos + disc.size());
      }
      if (sfx.rfind("attention.", 0) == 0) {
        const std::string rest = sfx.substr(10);
        if (rest == "w_decay.weight") { if (auto h = check_pfx(base + "mixer.decay_proj.weight"); !h.empty()) return h; }
        else if (rest == "w_beta.weight") { if (auto h = check_pfx(base + "mixer.beta_proj.weight"); !h.empty()) return h; }
        else if (rest == "decay.A_log") { if (auto h = check_pfx(base + "mixer.A_log"); !h.empty()) return h; }
        else if (rest == "decay.dt_bias") { if (auto h = check_pfx(base + "mixer.dt_bias"); !h.empty()) return h; }
        else if (rest == "wq.weight") { if (auto h = check_pfx(base + "mixer.q_proj.weight"); !h.empty()) return h; }
        else if (rest == "wk.weight") { if (auto h = check_pfx(base + "mixer.k_proj.weight"); !h.empty()) return h; }
        else if (rest == "wv.weight") { if (auto h = check_pfx(base + "mixer.v_proj.weight"); !h.empty()) return h; }
        else if (rest == "wo_gate.weight") { if (auto h = check_pfx(base + "mixer.o_gate_proj.weight"); !h.empty()) return h; }
        else if (rest == "wo.weight") { if (auto h = check_pfx(base + "mixer.o_proj.weight"); !h.empty()) return h; }
        else if (rest.rfind("indexer.", 0) == 0) {
          if (auto h = check_pfx(base + "mixer.indexer_" + rest.substr(8)); !h.empty()) return h;
          if (auto h = check_pfx(base + "mixer." + rest); !h.empty()) return h;
        }
        if (auto h = check_pfx(base + "mixer." + rest); !h.empty()) return h;
      }
      if (sfx.rfind("shared_experts.", 0) == 0) {
        if (auto h = check_pfx(base + "ffn.shared_" + sfx.substr(15)); !h.empty()) return h;
        if (auto h = check_pfx(base + "ffn." + sfx); !h.empty()) return h;
      }
      if (sfx.rfind("ffn.ffn.", 0) == 0) {
        if (auto h = check_pfx(base + "ffn." + sfx.substr(8)); !h.empty()) return h;
      }
      if (sfx.rfind("routed_expert_", 0) == 0 || sfx == "gate.weight" || sfx == "router_biases" || sfx.rfind("shortcut_moe_", 0) == 0) {
        if (auto h = check_pfx(base + "ffn." + sfx); !h.empty()) return h;
      }
      return check_pfx(base + sfx);
    };
    const bool is_hf_layout =
        ck.Has("model.language_model.embed_tokens.weight") ||
        ck.Has("language_model.model.embed_tokens.weight") ||
        ck.Has("model.embed_tokens.weight") ||
        ck.Has("embed_tokens.weight") ||
        ck.Has("model.language_model.layers.0.mixer.A_log") ||
        ck.Has("layers.0.mixer.A_log");
    if (!(is_hf_layout && meg_key.rfind("layers.", 0) == 0)) {
      if (std::string hit = check_pfx(meg_key); !hit.empty()) return hit;
    }
    if (meg_key == "tok_embeddings.weight") {
      if (std::string hit = check_pfx("embed_tokens.weight"); !hit.empty()) return hit;
    } else if (meg_key == "output.weight") {
      if (std::string hit = check_pfx("lm_head.weight"); !hit.empty()) return hit;
    } else if (meg_key == "mtp_linear.weight") {
      if (std::string hit = check_pfx("mtp.fc.weight"); !hit.empty()) return hit;
    } else if (meg_key == "mtp_norm.weight") {
      if (std::string hit = check_pfx("mtp.norm.weight"); !hit.empty()) return hit;
    } else if (meg_key == "mtp_norm_e.weight") {
      if (std::string hit = check_pfx("mtp.pre_fc_norm_embedding.weight"); !hit.empty()) return hit;
    } else if (meg_key == "mtp_norm_h.weight") {
      if (std::string hit = check_pfx("mtp.pre_fc_norm_hidden.weight"); !hit.empty()) return hit;
    } else if (meg_key.rfind("layers.", 0) == 0) {
      const size_t dot2 = meg_key.find('.', 7);
      if (dot2 != std::string::npos) {
        int meg_layer = -1;
        const auto rc = std::from_chars(meg_key.data() + 7, meg_key.data() + dot2, meg_layer);
        if (rc.ec == std::errc{} && rc.ptr == meg_key.data() + dot2) {
          const int hf = fitq2_rt::NemoMegatronSublayerToHfBlock(meg_layer);
          if (hf >= 0) {
            const std::string sfx = meg_key.substr(dot2 + 1);
            if (std::string hit = resolve_block_sfx("layers." + std::to_string(hf) + ".", sfx); !hit.empty()) return hit;
          }
        }
      }
    } else if (meg_key.rfind("mtp_layers.0.", 0) == 0) {
      const std::string rest = meg_key.substr(13);
      if (std::string hit = resolve_block_sfx("mtp.layers.0.", rest); !hit.empty()) return hit;
      if (std::string hit = check_pfx("mtp." + rest); !hit.empty()) return hit;
    }
    return "";
  }

  uint8_t* AllocExtra(size_t bytes) {
    fitq2_extra_bufs_.emplace_back(Aligned(std::max<size_t>(bytes, 256)));
    return fitq2_extra_bufs_.back().Data();
  }

  void StorePlainTensor(const std::string& key, const void* src, size_t bytes,
                        bool expand_f16_to_f32 = false, bool src_is_f16 = false) {
#ifdef __HIPCC__
    if (expand_f16_to_f32) {
      const size_t n = bytes / sizeof(uint16_t);
      std::vector<float> expanded(n);
      const auto* p16 = reinterpret_cast<const uint16_t*>(src);
      for (size_t j = 0; j < n; ++j) {
        expanded[j] = src_is_f16 ? Fp16BitsToF32(p16[j]) : kernels::format::Expand(p16[j]);
      }
      uint8_t* dst = AllocExtra(n * sizeof(float));
      Buffer::Upload(dst, expanded.data(), n * sizeof(float));
      address_.emplace(key, dst);
      return;
    }
#else
    (void)expand_f16_to_f32;
#endif
    if (src_is_f16) {
      const size_t n = bytes / sizeof(uint16_t);
      std::vector<uint16_t> bf(n);
      const auto* p16 = reinterpret_cast<const uint16_t*>(src);
      for (size_t j = 0; j < n; ++j) bf[j] = fitq2_rt::F32ToBf16Bits(Fp16BitsToF32(p16[j]));
      uint8_t* dst = AllocExtra(bytes);
      Buffer::Upload(dst, bf.data(), bytes);
      address_.emplace(key, dst);
      return;
    }
    uint8_t* dst = AllocExtra(bytes);
    Buffer::Upload(dst, src, bytes);
    address_.emplace(key, dst);
  }

  static std::vector<uint16_t> LoadLinearBf16FromCk(fitq2_rt::Fitq2Checkpoint& ck, const std::string& stem, int n, int k) {
    const std::string fstem = fitq2_rt::ResolveNemoChonkFitq2Stem(ck, stem);
    if (!fstem.empty()) {
      const auto lin = fitq2_rt::LoadAndValidateFitq2Linear(ck, fstem, /*repack_output_major=*/false);
      Require(lin.out_features == n && lin.in_features == k, "FITQ2 tensor dimension mismatch");
      return fitq2_rt::DequantizeFitq2ToUnrotatedBf16(lin);
    }
    const std::string wname = ResolvePlainFitq2Tensor(ck, stem + ".weight");
    Require(!wname.empty(), "missing FITQ2 or plain weight tensor");
    const auto& ti = ck.Info(wname);
    Require((ti.dtype == "BF16" || ti.dtype == "F16") && ti.shape == std::vector<int64_t>({n, k}), "unexpected plain linear weight shape");
    std::vector<uint16_t> bf(static_cast<size_t>(n) * k);
    const auto* raw16 = reinterpret_cast<const uint16_t*>(ck.Data(wname));
    if (ti.dtype == "F16") {
      for (size_t i = 0; i < bf.size(); ++i) bf[i] = fitq2_rt::F32ToBf16Bits(Fp16BitsToF32(raw16[i]));
    } else {
      std::memcpy(bf.data(), raw16, bf.size() * sizeof(uint16_t));
    }
    const std::string qname = ResolvePlainFitq2Tensor(ck, stem + ".qscale_weight");
    if (!qname.empty()) {
      const auto* qs = reinterpret_cast<const float*>(ck.Data(qname));
      for (size_t i = 0; i < bf.size(); ++i) {
        const float v = fitq2_rt::Bf16BitsToF32(bf[i]) * qs[i / 32];
        bf[i] = fitq2_rt::F32ToBf16Bits(v);
      }
    }
    return bf;
  }

  void InitFitq2Weights(const std::string& root, int context) {
    fitq2_rt::Fitq2Checkpoint ck(root);
    ck.PreloadAllShards();
    const uint64_t need = fitq2_nemo::Fitq2NemoReservationBytes(root, context, vision_);
#ifdef __HIPCC__
    size_t available = 0, total = 0;
    HIP_OK(hipMemGetInfo(&available, &total));
    if (available < need) throw NemoCapacityError("insufficient GPU memory for this FITQ2 context");
#else
    const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    Require(pages > 0 && page > 0 && uint64_t(pages) * page >= need, "insufficient host memory for FITQ2");
#endif
    auto schema = Schema(vision_);
    // Reserve & upload non-linear, non-expert tensors (norms, embeddings, conv1d, router_biases, A_log, dt_bias, wide logits).
    for (const auto& [name, t] : schema) {
      if (!t.resident || name.find(".experts.") != std::string::npos || name.ends_with(".qscale_weight")) continue;
      if (t.dtype == "BF16" && t.shape.size() == 2 && name.ends_with(".weight") &&
          name != "tok_embeddings.weight" && !schema::IsVisionTensor(name)) {
        const std::string stem = name.substr(0, name.size() - 7);
        if (!fitq2_rt::ResolveNemoChonkFitq2Stem(ck, stem).empty()) continue;
      }
      const std::string resolved = ResolvePlainFitq2Tensor(ck, name);
      if (resolved.empty()) {
        if (name.rfind("layers.", 0) == 0 &&
            (name.ends_with(".attention.q_conv1d.weight") ||
             name.ends_with(".attention.k_conv1d.weight") ||
             name.ends_with(".attention.v_conv1d.weight"))) {
          const size_t dot2 = name.find('.', 7);
          const std::string merged_name = name.substr(0, dot2 + 1) + "attention.conv1d.weight";
          const std::string c_res = ResolvePlainFitq2Tensor(ck, merged_name);
          if (!c_res.empty()) {
            size_t cbytes = 0;
            const uint8_t* cptr = ck.Data(c_res, &cbytes);
            const size_t q_bytes = size_t(3072) * 4 * sizeof(uint16_t);
            const size_t k_bytes = size_t(9216) * 4 * sizeof(uint16_t);
            const size_t v_bytes = size_t(4608) * 4 * sizeof(uint16_t);
            Require(cbytes == q_bytes + k_bytes + v_bytes, "unexpected merged conv1d size in FITQ2 checkpoint");
            size_t off = 0, part_bytes = q_bytes;
            if (name.ends_with(".attention.k_conv1d.weight")) { off = q_bytes; part_bytes = k_bytes; }
            else if (name.ends_with(".attention.v_conv1d.weight")) { off = q_bytes + k_bytes; part_bytes = v_bytes; }
            Require(part_bytes == t.Bytes(), "unexpected sliced conv1d size in FITQ2 checkpoint");
            const bool c_f16 = (ck.Info(c_res).dtype == "F16");
            StorePlainTensor(name, cptr + off, part_bytes, false, c_f16);
            continue;
          }
        }
        // Vision tensors on text-only FITQ2 packs or optional tensors fail closed when resident vision=true.
        Require(!schema::IsVisionTensor(name), "missing vision tensor in FITQ2 checkpoint");
        continue;
      }
      size_t rbytes = 0;
      const uint8_t* ptr = ck.Data(resolved, &rbytes);
      Require(rbytes == t.Bytes(), "unexpected plain tensor size in FITQ2 checkpoint");
      const bool exp_f32 = name.ends_with(".A_log") || name.ends_with(".dt_bias") || name.ends_with("_logit");
      const bool is_f16 = (ck.Info(resolved).dtype == "F16");
      StorePlainTensor(name, ptr, rbytes, exp_f32, is_f16);
    }

#ifdef __HIPCC__
    if (!exact_) {
      Buffer source(kStage), error(sizeof(int));
      error.Zero(sizeof(int));
      int* bad = reinterpret_cast<int*>(error.Data());
      uint16_t* wdev = reinterpret_cast<uint16_t*>(source.Data());
      auto pack_bf16 = [&](const uint16_t* src, kernels::g64::Matrix dst, int first, int rows, int k) {
        const int step = int((kStage / 2) / k / 64) * 64;
        for (int i = 0; i < rows; i += step) {
          const int cur = std::min(rows - i, step);
          const size_t cnt = size_t(cur) * k;
          Buffer::Upload(wdev, src + size_t(i) * k, cnt * 2);
          const size_t off = size_t(first + i) * k;
          if (dst.bits == 8) {
            HIP_OK(kernels::g64::Pack<false>(wdev, {dst.values + off, dst.scales + off / 64, cur, k, dst.panel}, bad));
          } else {
            auto* extra = dst.values + size_t(dst.n) * k / 2 + off * (dst.bits - 4) / 8;
            HIP_OK(kernels::g64::PackLow(wdev, {dst.values + off / 2, dst.scales + off / 32, cur, k, false, dst.bits, 0, dst.row_major}, bad, extra));
          }
        }
      };
      for (size_t i = 0; i < kPattern.size(); ++i) if (kPattern[i] == 'M') {
        const std::string p = "layers." + std::to_string(i) + ".attention.";
        auto input = grouped_[p + "input"].AllocateFormat(kernels::kGdpInput, kWidth, 4);
        int first = 0;
        for (auto [part, rows] : {std::pair{"wq", 3072}, {"wk", 9216}, {"wv", 4608}, {"wo_gate", 1536}}) {
          auto bf = LoadLinearBf16FromCk(ck, p + part, rows, kWidth);
          pack_bf16(bf.data(), input, first, rows, kWidth);
          first += rows;
        }
        auto logits = grouped_[p + "logits"].Allocate(kernels::kGdpLogits, kWidth);
        auto b_dec = LoadLinearBf16FromCk(ck, p + "w_decay", 24, kWidth);
        auto b_bet = LoadLinearBf16FromCk(ck, p + "w_beta", 72, kWidth);
        std::vector<uint16_t> logits_bf;
        logits_bf.reserve(size_t(96) * kWidth);
        logits_bf.insert(logits_bf.end(), b_dec.begin(), b_dec.end());
        logits_bf.insert(logits_bf.end(), b_bet.begin(), b_bet.end());
        pack_bf16(logits_bf.data(), logits, 0, 96, kWidth);
      }
      {
        auto out_bf = LoadLinearBf16FromCk(ck, "output", kVocab, kWidth);
        constexpr int high = 65536;
        auto& head = grouped_["output"];
        head.Allocate(high, kWidth);
        head.view.panel = false;
        pack_bf16(out_bf.data(), head.view, 0, high, kWidth);
        auto& tail = grouped_["output_tail"];
        auto view = tail.Allocate(kVocab - high, kWidth, 6);
        tail.view.row_major = view.row_major = true;
        pack_bf16(out_bf.data() + size_t(high) * kWidth, view, 0, kVocab - high, kWidth);
      }
      for (const auto& [name, t] : schema) {
        if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[1] % 64 || !name.ends_with(".weight") ||
            name == "tok_embeddings.weight" || name == "output.weight" || schema::IsVisionTensor(name) ||
            name.find(".experts.") != std::string::npos) continue;
        const std::string key = name.substr(0, name.size() - 7);
        if (key.find(".attention.") != std::string::npos && key.find(".indexer.") == std::string::npos &&
            !key.ends_with(".attention.wo")) {
          // Skip all 6 GDP input/logit projections (wq/wk/wv/wo_gate/w_decay/w_beta already fused into input/logits).
          const auto dot1 = key.find('.');
          const auto dot2 = (dot1 != std::string::npos) ? key.find('.', dot1 + 1) : std::string::npos;
          if (dot1 == 6 && dot2 != std::string::npos) {
            const int lidx = std::stoi(key.substr(7, dot2 - 7));
            if (lidx >= 0 && size_t(lidx) < kPattern.size() && kPattern[size_t(lidx)] == 'M') continue;
          }
        }
        const int n = int(t.shape[0]), k = int(t.shape[1]);
        auto bf = LoadLinearBf16FromCk(ck, key, n, k);
        int pbits = ProjectionBits(key, n, k);
        if (pbits < 8 && (n % 32 != 0 || k % 512 != 0)) pbits = 8;
        auto dst = grouped_[key].AllocateFormat(n, k, pbits);
        pack_bf16(bf.data(), dst, 0, n, k);
      }
      int invalid = 0;
      Buffer::Fetch(&invalid, bad, sizeof(invalid));
      Require(!invalid, "invalid FITQ2 packed projection");
    } else {
      for (const auto& [name, t] : schema) {
        if (t.dtype != "BF16" || t.shape.size() != 2 || !name.ends_with(".weight") ||
            name == "tok_embeddings.weight" || schema::IsVisionTensor(name) ||
            name.find(".experts.") != std::string::npos) continue;
        const std::string key = name.substr(0, name.size() - 7);
        const int n = int(t.shape[0]), k = int(t.shape[1]);
        auto bf = LoadLinearBf16FromCk(ck, key, n, k);
        const std::string scale_key = key + ".qscale_weight";
        if (schema.contains(scale_key)) {
          Buffer src_b(bf.size() * 2), sc_b(bf.size() / 8), err_b(sizeof(int));
          err_b.Zero(sizeof(int));
          std::vector<float> ones(bf.size() / 32, 1.0f);
          Buffer::Upload(src_b.Data(), bf.data(), bf.size() * 2);
          Buffer::Upload(sc_b.Data(), ones.data(), ones.size() * sizeof(float));
          scaled_[key].Load(reinterpret_cast<uint16_t*>(src_b.Data()),
                            reinterpret_cast<float*>(sc_b.Data()), n, k,
                            reinterpret_cast<int*>(err_b.Data()));
        } else if (key == "output" || (k == kWidth && (n == 9216 || n == 4608 || n == kWidth || n == 1536))) {
          lossless_[key].Load(bf);
        } else {
          StorePlainTensor(name, bf.data(), bf.size() * sizeof(uint16_t), false);
        }
      }
    }
    StackFilters();
#else
    for (const auto& [name, t] : schema) {
      if (t.dtype != "BF16" || t.shape.size() != 2 || !name.ends_with(".weight") ||
          name == "tok_embeddings.weight" || schema::IsVisionTensor(name) ||
          name.find(".experts.") != std::string::npos) continue;
      const std::string key = name.substr(0, name.size() - 7);
      if (address_.contains(name)) continue;
      const int n = int(t.shape[0]), k = int(t.shape[1]);
      auto bf = LoadLinearBf16FromCk(ck, key, n, k);
      StorePlainTensor(name, bf.data(), bf.size() * sizeof(uint16_t), false);
      const std::string scale_key = key + ".qscale_weight";
      if (schema.contains(scale_key) && !address_.contains(scale_key)) {
        std::vector<float> ones(bf.size() / 32, 1.0f);
        StorePlainTensor(scale_key, ones.data(), ones.size() * sizeof(float), false);
      }
    }
#endif
    fitq2_arena_ = std::make_unique<fitq2_nemo::Fitq2NemoArena>();
    fitq2_arena_->AllocateScratch();
    int g = 0;
    for (size_t i = 1; i < kPattern.size(); ++i) {
      if (kPattern[i] == 'E') fitq2_arena_->LoadMoeGroup(ck, g++, "layers." + std::to_string(i - 1));
    }
    fitq2_arena_->LoadMoeGroup(ck, g, "mtp_layers.0");
  }

  const bool exact_;
  const bool vision_;
#ifdef __HIPCC__
  using Offsets = std::unordered_map<std::string,uint64_t>;
  // Preserve routing and index scores at eight bits. Pack the readout separately.
  // GDP output needs a finer scale than the concatenated input.
  static int ProjectionBits(const std::string& key,int n,int k) {
    if (key.starts_with("mtp")) return n%32==0 && k%512==0 && !key.ends_with(".gate") ? 4 : 8;
    if (!key.starts_with("layers.")) return 8;
    if (key.find(".attention.")!=std::string::npos && key.find(".indexer.")==std::string::npos) return 6;
    if (key.ends_with(".w1") || key.ends_with(".w2") || key.ends_with(".routed_expert_down_proj")) return 5;
    return 8;
  }
  void PackG64(const std::string& root, Layout& schema, const Index& index, const Offsets& offsets, LearnedProjections& learned, DraftOverlay& draft) {
    Buffer source(kStage), scales(kStage/16), error(sizeof(int));
    std::vector<uint16_t> raw(kStage/2);
    std::vector<float> qs(kStage/64);
    error.Zero(sizeof(int));
    auto* bad=reinterpret_cast<int*>(error.Data());
    auto* w=reinterpret_cast<uint16_t*>(source.Data());
    auto read=[&](const std::string& name, size_t start, size_t bytes, void* dst) {
      File file(root+"/"+Shard(index.at(name)));
      file.Read(offsets.at(name)+start,dst,bytes);
      schema.at(name).resident=false;
    };
    // Pack complete rows into the final allocation. The two heads share
    // one BF16 upload per slice, without a second read of the checkpoint.
    auto append=[&](const std::string& key, kernels::g64::Matrix dst, int first, int source_row=0) {
      const auto name=key+".weight", scale=key+".qscale_weight";
      const int n=std::min(dst.n-first,int(schema.at(name).shape[0])-source_row), k=dst.k;
      const int step=int(raw.size()/k/64)*64;
      for (int i=0;i<n;i+=step) {
        const int rows=std::min(n-i,step);
        const size_t start=size_t(source_row+i)*k, count=size_t(rows)*k;
        auto* trained=draft.Find(name,start*2,count*2);
        if (trained) {
          schema.at(name).resident=false;
          if (schema.contains(scale)) schema.at(scale).resident=false;
          Buffer::Upload(w,trained,count*2);
        } else {
          read(name,start*2,count*2,raw.data());
          Buffer::Upload(w,raw.data(),count*2);
        }
        // The drafter file already supplies the learned BF16 values.
        if (!trained && schema.contains(scale)) {
          // Match the official projection before requantizing. The BF16
          // source already carries the exponent, not an unscaled FP8 code.
          read(scale,start/8,count/8,qs.data());
          Buffer::Upload(scales.Data(),qs.data(),count/8);
          HIP_OK(kernels::PrepareDense(w,reinterpret_cast<float*>(scales.Data()),count,bad,nullptr));
        }
        const size_t offset=size_t(first+i)*k;
        if (dst.bits==8) {
          HIP_OK(kernels::g64::Pack<false>(w,{dst.values+offset,dst.scales+offset/64,rows,k,dst.panel},bad));
        } else {
          // Each slice starts at a panel boundary in both bit planes.
          auto* extra=dst.values+size_t(dst.n)*k/2+offset*(dst.bits-4)/8;
          HIP_OK(kernels::g64::PackLow(w,{dst.values+offset/2,dst.scales+offset/32,rows,k,false,dst.bits,0,dst.row_major},bad,extra));
        }
      }
      return n;
    };
    for (size_t i=0;i<kPattern.size();++i) if (kPattern[i]=='M') {
      const auto p="layers."+std::to_string(i)+".attention.";
      auto input=grouped_[p+"input"].AllocateFormat(kernels::kGdpInput,kWidth,learned.Format(p+"input",4));
      const bool imported=learned.Load<Buffer>(p+"input",input);
      int first=0;
      for (auto part:{"wq","wk","wv","wo_gate"}) {
        const auto key=p+part;
        if (imported) {
          const auto name=key+".weight";
          schema.at(name).resident=false;
          first+=int(schema.at(name).shape[0]);
          if (schema.contains(key+".qscale_weight")) schema.at(key+".qscale_weight").resident=false;
        } else first+=append(key,input,first);
      }
      Require(first==input.n,"incomplete GDP input");
      auto logits=grouped_[p+"logits"].Allocate(kernels::kGdpLogits,kWidth);
      const int beta_start=append(p+"w_decay",logits,0);
      append(p+"w_beta",logits,beta_start);
    }
    for (const auto& [name,t]:schema) {
      if (!t.resident || t.dtype!="BF16" || t.shape.size()!=2 || t.shape[1]%64 ||
          !name.ends_with(".weight") || name=="tok_embeddings.weight" || schema::IsVisionTensor(name)) continue;
      const auto key=name.substr(0,name.size()-7);
      if (key=="output") {
        constexpr int high=65536;
        auto& head=grouped_[key];
        head.Allocate(high,kWidth);
        head.view.panel=false;
        append(key,head.view,0);
        auto& tail=grouped_["output_tail"];
        auto view=tail.Allocate(kVocab-high,kWidth,6);
        tail.view.row_major=view.row_major=true;
        append(key,view,0,high);
        continue;
      }
      const int bits=ProjectionBits(key,t.shape[0],t.shape[1]);
      const int fmt=learned.Format(key,bits);
      Require(fmt==bits || (bits!=8 && (fmt==2 || fmt==3 || fmt==4 || fmt==kernels::lowbit::kQ3G16)),
              "unsupported change of width");
      auto dst=grouped_[key].AllocateFormat(t.shape[0],t.shape[1],fmt);
      if (learned.Load<Buffer>(key,dst)) {
        schema.at(name).resident=false;
        if (schema.contains(key+".qscale_weight")) schema.at(key+".qscale_weight").resident=false;
      } else append(key,dst,0);
    }
    int invalid;
    Buffer::Fetch(&invalid,bad,sizeof(invalid));
    Require(!invalid,"invalid projection weight or scale");
  }
  void PackProjections(const std::string& root, Layout& schema, const Index& index,
                       const std::unordered_map<std::string,uint64_t>& offsets) {
    const size_t max_count = size_t(kDenseWidth)*kWidth;
    Buffer source(max_count*2), scales(max_count/8), error(sizeof(int));
    error.Zero(sizeof(int));
    auto read = [&](const std::string& name, void* dst) {
      auto& t = schema.at(name);
      File file(root+"/"+Shard(index.at(name)));
      file.Read(offsets.at(name),dst,t.Bytes());
      t.resident = false;  // Stream still checks the header, but skips this payload.
    };
    for (const auto& [name,t] : schema) {
      if (!t.resident || t.dtype!="BF16" || t.shape.size()!=2 || !name.ends_with(".weight") ||
          schema::IsVisionTensor(name)) continue;
      const auto key = name.substr(0,name.size()-7);
      const auto scale = key+".qscale_weight";
      const int n = t.shape[0], k = t.shape[1];
      if (schema.contains(scale)) {
        std::vector<uint16_t> raw(size_t(n)*k);
        std::vector<float> qs(raw.size()/32);
        read(name,raw.data());
        read(scale,qs.data());
        Buffer::Upload(source.Data(),raw.data(),t.Bytes());
        Buffer::Upload(scales.Data(),qs.data(),qs.size()*sizeof(float));
        scaled_[key].Load(reinterpret_cast<uint16_t*>(source.Data()),reinterpret_cast<float*>(scales.Data()),
                          n,k,reinterpret_cast<int*>(error.Data()));
      } else if (key=="output" || (k==kWidth && (n==9216 || n==4608 || n==kWidth || n==1536))) {
        std::vector<uint16_t> raw(size_t(n)*k);
        read(name,raw.data());
        lossless_[key].Load(raw);
      }
    }
    int bad;
    Buffer::Fetch(&bad,error.Data(),sizeof(bad));
    Require(!bad,"invalid MXFP8 weight or scale");
  }
  void StackFilters() {
    filters_.Allocate(kGdp*kernels::kGdpChannels*4*sizeof(uint16_t));
    auto* dst = reinterpret_cast<uint16_t*>(filters_.Data());
    int layer = 0;
    for (size_t i=0;i<kPattern.size();++i) if (kPattern[i]=='M') {
      auto p = "layers."+std::to_string(i)+".attention.";
      gdp_[layer++] = {dst,Bf(p+"o_norm.weight"),Float(p+"decay.A_log"),Float(p+"decay.dt_bias")};
      for (auto [part,count] : {std::pair{"q",3072},{"k",9216},{"v",4608}}) {
        Buffer::Copy(dst,Bf(p+part+"_conv1d.weight"),count*4*sizeof(uint16_t));
        dst += count*4;
      }
    }
  }
  // The number of escape words depends on the matrix. Grow the scale
  // storage in slabs instead of scanning the checkpoint twice or making
  // one device allocation per expert. No matrix crosses a slab boundary.
  void StoreScales(const std::string& key, std::span<const uint32_t> words) {
    constexpr size_t slab=8<<20;
    const auto bytes=Aligned(words.size_bytes());
    Require(bytes<=slab,"oversized scale matrix");
    if (bytes>scale_free_) {
      scale_slabs_.emplace_back(slab);
      scale_free_=slab;
    }
    scale_free_-=bytes;
    auto* dest=scale_slabs_.back().Data()+scale_free_;
    Buffer::Upload(dest,words.data(),words.size_bytes());
    address_.emplace(key,dest);
  }
  std::deque<Buffer> scale_slabs_;
  size_t scale_free_=0;
  Buffer hot_;
  std::unordered_map<std::string,GroupedMatrix> grouped_;
  Buffer filters_;
  std::array<kernels::GdpWeights,kGdp> gdp_;
  std::unordered_map<std::string,ScaledMatrix> scaled_;
  std::unordered_map<std::string,LosslessMatrix> lossless_;
#endif
  bool CompactScales([[maybe_unused]] const std::string& key) const {
#ifdef __HIPCC__
    return !exact_ && key.ends_with(".weight_scale");
#else
    return false;
#endif
  }
  void Reserve(const Layout& schema, const Index& index) {
    std::array<uint64_t,4> sizes{};
    for (const auto& [key,t] : schema)
      if (t.resident && !CompactScales(key)) sizes[index.at(key)] += Aligned(t.Bytes());
    for (int i=0; i<4; ++i) if (sizes[i]) arenas_[i].Allocate(sizes[i]);
    for (const auto& [key,t] : schema) {
      if (!t.resident || CompactScales(key)) continue;
      auto i = index.at(key);
      sizes[i] -= Aligned(t.Bytes());
      address_.emplace(key,arenas_[i].Data()+sizes[i]);
    }
  }
  void MakeTables() {
    std::vector<const uint8_t*> pointers;
    auto group = [&](const std::string& prefix) {
      const auto first=pointers.size();
      for (const auto* name : {".w1.weight",".w1.weight_scale",".w2.weight",".w2.weight_scale"})
        for (int i=0;i<kExperts;++i)
          pointers.push_back(address_.at(prefix + ".experts." + std::to_string(i) + name));
      // W1 and W2 are always replaced together. Select the kernel once
      // per layer so untouched layers use the original register budget.
      for (size_t i=first;i<first+kExperts;++i)
        if (reinterpret_cast<uintptr_t>(pointers[i])&3u) mixed_[first/(4*kExperts)]=true;
    };
    for (size_t i=1;i<kPattern.size();++i)
      if (kPattern[i]=='E') group("layers." + std::to_string(i-1));
    group("mtp_layers.0");
    Require(pointers.size()*sizeof(void*) == kTables,"incorrect expert layout");
    tables_.Allocate(kTables);
    Buffer::Upload(tables_.Data(),pointers.data(),kTables);
  }
  std::array<Buffer,4> arenas_;
  std::unordered_map<std::string,uint8_t*> address_;
  Buffer tables_;
  std::array<bool,kMoe+1> mixed_{};
  std::unique_ptr<fitq2_nemo::Fitq2NemoArena> fitq2_arena_;
  std::deque<Buffer> fitq2_extra_bufs_;
};

// Resolve names only while loading. The forward pass uses the same typed
// schedule on CPU and GPU, with device views for the packed projections.
using BfWeight = const uint16_t*;
#ifdef __HIPCC__
using WideLogits = const float*;
using Quantized = kernels::g64::Matrix;
struct Scaled { kernels::Mx8Matrix mx; Quantized q8; int n; };
struct Plain { BfWeight bf; Quantized q8; };
using Lossless = kernels::huffman::View;
#else
using WideLogits = BfWeight;
using Plain = BfWeight;
struct Scaled { BfWeight weight; const float* scales; int n,k; };
using Lossless = BfWeight;
#endif
struct WideWeights { WideLogits read; BfWeight norm; };
struct DenseWeights { Scaled w1,w2; };
struct ExpertWeights {
  Plain gate,down;
  BfWeight norm;
  Plain up;
  const float* bias;
  const uint8_t* const* table;
  DenseWeights shared;
  bool mixed;
};
struct RecurrentWeights {
  Lossless q,k,v,gate;
  BfWeight decay,beta;
  Plain out;
#ifdef __HIPCC__
  kernels::GdpWeights params;
  Quantized input,logits;
#else
  BfWeight qc,kc,vc,log,bias,norm;
#endif
};
struct AttentionWeights {
  Scaled q,k,v,iq,out;
  Plain ik,iw;
  BfWeight q_norm,q_bias,k_norm,k_bias;
};
struct LayerWeights {
  WideWeights first,shortcut;
  WideLogits write,retention;
  RecurrentWeights recurrent;
  AttentionWeights attention;
  ExpertWeights experts;
  DenseWeights dense;
  int index;
};

struct WeightPlan {
  explicit WeightPlan(const Weights& w) : w_(w) {
    int gdp=0, dsa=0, moe=0;
    for (size_t i=0;i<layers.size();++i) {
      auto& l = layers[i];
      const char kind = kPattern[i];
      const auto p = "layers."+std::to_string(kind=='E' ? i-1 : i)+".";
      const auto branch = p+(kind=='E' || kind=='-' ? "ffn" : "attention");
      const auto conn = branch+"_connection.";
      l.first = {Logits(conn+"reader.read_logit"),w.Bf(branch+"_norm.weight")};
      if (i+1<layers.size() && kPattern[i+1]=='E')
        l.shortcut = {Logits(p+"shortcut_moe_reader.read_logit"),w.Bf(p+"shortcut_moe_pre_norm.weight")};
      l.write = Logits(conn+"writer.write_logit");
      l.retention = Logits(conn+"writer.discount.retention_logit");
      switch (kind) {
        case 'M': l.index=gdp++; l.recurrent=GdpLayer(p+"attention.",l.index); break;
        case '*': l.index=dsa++; l.attention=Attention(p+"attention."); break;
        case '-': l.dense=Dense(p+"ffn.ffn.",kDenseWidth); break;
        case 'E': l.experts=Experts(p,moe++); break;
      }
    }
    readout = {Logits("wide_residual_readout.read_logit"),w.Bf("norm.weight")};
    embedding = w.Bf("tok_embeddings.weight");
#ifdef __HIPCC__
    if (!w.Exact()) {
      target_head=w.Q8("output");
      target_tail=w.Q8("output_tail");
    } else head=View("output");
#else
    head=View("output");
#endif
    input = Mx("mtp_linear",kWidth,2*kWidth);
    embed_norm = w.Bf("mtp_norm_e.weight");
    hidden_norm = w.Bf("mtp_norm_h.weight");
    final_norm = w.Bf("mtp_norm.weight");
    const std::string p = "mtp_layers.0.";
    shortcut_norm = w.Bf(p+"shortcut_moe_pre_norm.weight");
    attention_norm = w.Bf(p+"attention_norm.weight");
    ffn_norm = w.Bf(p+"ffn_norm.weight");
    draft_attention = Attention(p+"attention.");
    draft_experts = Experts(p,kMoe);
    if (w.HasVision()) {
      vision.loaded = true;
      vision.patch_conv = w.Bf("vision_encoder.patch_conv.weight");
      vision.ln_pre = w.Bf("vision_encoder.ln_pre.weight");
      vision.pre_mm_projector_norm = w.Bf("pre_mm_projector_norm.weight");
      vision.patch_merger = w.Bf("patch_merger.merging_layer.weight");
      vision.adapter_w_in = w.Bf("vision_language_adapter.w_in.weight");
      vision.adapter_w_out = w.Bf("vision_language_adapter.w_out.weight");
      for (int i = 0; i < kVisionLayers; ++i) {
        const std::string lp = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
        vision.layers[i] = {
            w.Bf(lp + "attention_norm.weight"),
            w.Bf(lp + "ffn_norm.weight"),
            w.Bf(lp + "attention.wq.weight"),
            w.Bf(lp + "attention.wk.weight"),
            w.Bf(lp + "attention.wv.weight"),
            w.Bf(lp + "attention.wo.weight"),
            w.Bf(lp + "feed_forward.w1.weight"),
            w.Bf(lp + "feed_forward.w2.weight"),
            w.Bf(lp + "feed_forward.w3.weight"),
        };
      }
    }
  }
  std::array<LayerWeights,kPattern.size()> layers{};
  WideWeights readout;
  BfWeight embedding,embed_norm,hidden_norm,final_norm,shortcut_norm,attention_norm,ffn_norm;
  Lossless head{};
#ifdef __HIPCC__
  Quantized target_head{},target_tail{};
#endif
  Scaled input;
  AttentionWeights draft_attention;
  ExpertWeights draft_experts;
  VisionWeightsPlan vision;
 private:
  WideLogits Logits(const std::string& key) const {
#ifdef __HIPCC__
    return w_.Float(key);
#else
    return w_.Bf(key);
#endif
  }
  Lossless View(const std::string& key) const {
#ifdef __HIPCC__
    return w_.Lossless(key);
#else
    return w_.Bf(key+".weight");
#endif
  }
  Scaled Mx(const std::string& key, int n, int k=kWidth) const {
#ifdef __HIPCC__
    if (w_.Exact()) return {w_.Mx8(key),{},n};
    return {{},w_.Q8(key),n};
#else
    return {w_.Bf(key+".weight"),w_.Float(key+".qscale_weight"),n,k};
#endif
  }
  Plain Projection(const std::string& key) const {
#ifdef __HIPCC__
    if (!w_.Exact()) return {nullptr,w_.Q8(key)};
    return {w_.Bf(key+".weight"),{}};
#else
    return w_.Bf(key+".weight");
#endif
  }
  DenseWeights Dense(const std::string& p, int inner) const {
    return {Mx(p+"w1",inner),Mx(p+"w2",kWidth,inner)};
  }
  ExpertWeights Experts(const std::string& p, int index) const {
    return {Projection(p+"gate"),Projection(p+"routed_expert_down_proj"),
            w_.Bf(p+"routed_expert_norm.weight"),Projection(p+"routed_expert_up_proj"),
            w_.Float(p+"router_biases"),w_.Experts(index),Dense(p+"shared_experts.",kInner),w_.Mixed(index)};
  }
  RecurrentWeights GdpLayer(const std::string& p, int index) const {
#ifdef __HIPCC__
    if (!w_.Exact()) return {{},{},{},{},nullptr,nullptr,Projection(p+"wo"),w_.Gdp(index),
                              w_.Q8(p+"input"),w_.Q8(p+"logits")};
#endif
    return {View(p+"wq"),View(p+"wk"),View(p+"wv"),View(p+"wo_gate"),
            w_.Bf(p+"w_decay.weight"),w_.Bf(p+"w_beta.weight"),Projection(p+"wo"),
#ifdef __HIPCC__
            w_.Gdp(index),{},{}};
#else
            w_.Bf(p+"q_conv1d.weight"),w_.Bf(p+"k_conv1d.weight"),w_.Bf(p+"v_conv1d.weight"),
            w_.Bf(p+"decay.A_log"),w_.Bf(p+"decay.dt_bias"),w_.Bf(p+"o_norm.weight")};
#endif
  }
  AttentionWeights Attention(const std::string& p) const {
    const auto i=p+"indexer.";
    return {Mx(p+"wq",4096),Mx(p+"wk",256),Mx(p+"wv",256),Mx(i+"wq_b",512),Mx(p+"wo",kWidth,4096),
            Projection(i+"wk"),Projection(i+"weights_proj"),w_.Bf(i+"q_input_norm.weight"),
            w_.Bf(i+"q_input_norm.bias"),w_.Bf(i+"k_norm.weight"),w_.Bf(i+"k_norm.bias")};
  }
  const Weights& w_;
};
}  // namespace crucible::nemochonk
