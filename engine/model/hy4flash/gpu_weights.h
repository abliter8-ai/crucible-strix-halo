// Validate the selected checkpoint and plan its arenas before the first HIP allocation.
// Only the Engram projections live here. The SSD reader owns the token maps and tables.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef __HIPCC__
#include "../../gfx1151/pinned_buffer.h"
#endif
#include "kv_pool_layout.h"
#include "weights.h"

namespace crucible::hy4flash {
namespace weight_detail {

inline Hy4FlashConfig PackConfig(const std::filesystem::path& root) {
  const auto json = ReadConfig((root / "config.json").string());
  auto cfg = ParseConfig(json);
  Require(cfg.exl3 || cfg.fitq2, "EXL3 or FITQ 2.0 backbone");
  const config::Fields model(json);
  model.Number("image_start_token_id", 120118);
  model.Number("image_end_token_id", 120119);
  model.Number("image_newline_token_id", 120121);
  const config::Fields v(model.Get("vision_config"));
  v.Text("hidden_act", "gelu");
  v.Text("interpolate_mode", "bilinear");
  v.Text("projector_type", "rmsnorm_mlp_adapter");
  v.Number("rms_norm_eps", 1e-5);
  v.Number("max_image_size", kVitGrid * kVitPatch);
  v.Number("num_channels", 3);
  v.Number("num_key_value_heads", kVitHeads);
  v.Number("cat_extra_token", 0);
  v.Number("temporal_patch_size", 1);
  v.Flag("add_patchemb_bias", true);
  v.Flag("perceive_pre_norm", true);
  v.Flag("perceive_post_norm", false);
  if (v.Has("use_2d_rope")) v.Flag("use_2d_rope", false);
  if (model.Has("dfly_context_local_window") && model.Get("dfly_context_local_window") != "null")
    model.Number("dfly_context_local_window", 0);
  return cfg;
}

// ValidateWeights prefetches all indexed mul1 markers. If an external draft
// replaces the indexed one, or drafting is off, do not open draft-only shards.
// Check the selected names and shard ownership against the original index so
// that reading the retained headers directly cannot hide a bad index entry.
inline std::unique_ptr<st::Checkpoint> OpenBackbone(const std::filesystem::path& root, bool skip_draft) {
  auto indexed = std::make_unique<st::Checkpoint>(root.string());
  const auto& index = indexed->IndexMap();
  const auto draft = [](const auto& entry) { return entry.first.starts_with("model.dfly_layers."); };
  if (!skip_draft || std::none_of(index.begin(), index.end(), draft)) return indexed;

  std::unordered_set<std::string> shards;
  for (const auto& entry : index) if (!draft(entry)) shards.insert(entry.second);
  auto selected = std::make_unique<st::Checkpoint>(root.string(), st::Checkpoint::Unindexed{});
  for (const auto& file : shards) selected->AddFile(file);
  size_t retained = 0;
  for (const auto& [name, file] : index) {
    if (!shards.contains(file)) continue;
    Require(selected->Has(name) && selected->IndexMap().at(name) == file, name);
    ++retained;
  }
  Require(selected->IndexMap().size() == retained, "backbone shard index");
  return selected;
}

// The same binding walk sizes the allocations and fills them. Use one block per
// text layer, plus the embedding/head, vision and draft blocks, not one per tensor.
struct Layout {
  static constexpr bool kMeasure = true;
  std::vector<size_t> capacities;
  void Begin() { capacities.push_back(0); }
  const void* Put(size_t bytes, auto&&...) {
    capacities.back() += Hy4Align256(bytes);
    return nullptr;
  }
  const void* PutFitq2(size_t bytes, auto&&...) {
    capacities.back() += Hy4Align256(bytes);
    return nullptr;
  }
  std::pair<const void*, const void*> PutFitq2Split(size_t half_bytes, auto&&...) {
    capacities.back() += 2 * Hy4Align256(half_bytes);
    return {nullptr, nullptr};
  }
};

struct Fitq2BindContext {
  bool enabled = false;
  const std::unordered_map<std::string, int32_t>* manifest = nullptr;
  std::unordered_map<int, const uint16_t*> signs_gpu;
  std::array<float, kKvLora> signs_k512{};
};

inline uint16_t Fitq2F32ToBf16Bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline std::vector<uint16_t> DequantUnrotateKvb(const uint8_t* raw_streams, const uint16_t* s_row,
                                                int out_dim, int32_t code_id,
                                                const std::array<float, kKvLora>& signs_k512) {
  const int idx = fitq2::code_index_from_id(code_id);
  Require(idx >= 0, "FITQ2 kv_b code_id");
  const auto& meta = fitq2::kCodeTable[idx];
  const int words_u32 = meta.words_u32;
  const float centre = 0.5f * float(meta.centre_x2);
  const float unit = fitq2::bits_to_f32(meta.unit_bits);
  const int n_tiles = out_dim / 16;
  constexpr int k_tiles = kKvLora / 16;
  const auto* streams = reinterpret_cast<const uint32_t*>(raw_streams);
  std::vector<uint16_t> out(size_t(out_dim) * kKvLora);

  auto worker = [&](int tn_begin, int tn_end) {
    float block[16][kKvLora];
    uint8_t q[256];
    for (int tn = tn_begin; tn < tn_end; ++tn) {
      float row_scales[16];
      for (int f = 0; f < 16; ++f)
        row_scales[f] = unit * exl3_host::HalfBitsToF32(s_row[16 * tn + f]);
      for (int tk = 0; tk < k_tiles; ++tk) {
        const uint32_t* tp = streams + (size_t(tk) * n_tiles + tn) * words_u32;
        fitq2::decode_tile_u8(code_id, tp, q);
        for (int f = 0; f < 16; ++f) {
          const float sc = row_scales[f];
          for (int c = 0; c < 16; ++c)
            block[f][16 * tk + c] = (float(q[16 * f + c]) - centre) * sc;
        }
      }
      for (int f = 0; f < 16; ++f) {
        uint16_t* dst = out.data() + size_t(16 * tn + f) * kKvLora;
        for (int b = 0; b < kKvLora / 128; ++b) {
          float* seg = &block[f][128 * b];
          fitq2::hadamard128_f32(seg);
          for (int i = 0; i < 128; ++i)
            dst[128 * b + i] = Fitq2F32ToBf16Bits(seg[i] * signs_k512[128 * b + i]);
        }
      }
    }
  };

  const int n_threads = std::min(8, std::max(1, n_tiles / 64));
  if (n_threads <= 1) {
    worker(0, n_tiles);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
      const int b = (n_tiles * t) / n_threads;
      const int e = (n_tiles * (t + 1)) / n_threads;
      threads.emplace_back(worker, b, e);
    }
    for (auto& th : threads) th.join();
  }
  return out;
}

template <class Sink>
class Binder {
 public:
  Binder(st::Checkpoint& ck, Sink& sink, Fitq2BindContext* fitq2 = nullptr)
      : ck_(ck), sink_(sink), fitq2_(fitq2) {}

  void Target(Hy4DeviceWeights& w) {
    sink_.Begin();
    if (IsFitq2()) UploadFitq2Signs();
    w.embedding_bf16 = Half("model.embed_tokens.weight");
    w.norm_bf16 = Half("model.norm.weight");
    w.hc_head = Ihc("model.hc_head.hc_head_");
    w.lm_head = Linear("lm_head");
    w.inv_freq_sparse = Frequencies(1e7);
    w.inv_freq_swa = Frequencies(1e4);
    for (int i = 0; i < kLayers; ++i) {
      sink_.Begin();
      auto& layer = w.layers[i];
      const auto p = "model.layers." + std::to_string(i) + ".";
      layer.hc_attn = Ihc(p + "hc_attn_layer.hc_pre.hc_");
      layer.hc_mlp = Ihc(p + "hc_mlp_layer.hc_pre.hc_");
      layer.attention = Attention(p);
      layer.mlp_norm_bf16 = Half(p + "post_attention_layernorm.weight");
      if (Sparse(i)) layer.indexer = Indexer(p + "self_attn.compressed_indexer.");
      if (i == 0) {
        layer.dense = Mlp(p + "mlp.");
        layer.output_norm_bf16 = Half(p + "mlp.post_fc2_norm.weight");
      } else {
        layer.moe = Moe(p + "mlp.");
        layer.output_norm_bf16 = Half(p + "mlp.combine_output_norm.weight");
      }
      if (const int slot = kEngramSlot[i]; slot >= 0)
        w.engram[slot] = Engram(p + "engram_layer.");
    }
  }

  void Draft(Hy4DeviceDflyWeights& w) {
    sink_.Begin();
    const std::string p = "model.dfly_layers.";
    for (int i = 0; i < kDflyLayers; ++i) {
      const auto layer = p + std::to_string(i) + ".";
      w.layers[i].attention = Attention(layer);
      w.layers[i].mlp_norm_bf16 = Half(layer + "post_attention_layernorm.weight");
      w.layers[i].mlp = Mlp(layer + "mlp.");
    }
    const auto f = p + "mtp_fusion.";
    w.enorm_bf16 = Half(f + "enorm.weight");
    w.hnorm_bf16 = Half(f + "hnorm.weight");
    w.eh_proj = Linear(f + "eh_proj");
    w.fusion_gate[0] = Vector(f + "gate");
    w.fusion_gate[1] = Vector(f + "gate1");
    w.fusion_gate[2] = Vector(f + "gate2");
    w.final_norm_bf16 = Half(p + "final_norm.weight");
    const auto lc = p + "logit_correction.";
    w.embed_norm_bf16 = Half(lc + "embed_norm.weight");
    w.hidden_norm_bf16 = Half(lc + "hidden_norm.weight");
    w.correction = Mlp(lc);
    w.out_proj = Linear(lc + "out_proj");
    w.slot_scale = Vector(lc + "slot_scale");
    w.confidence = Linear(p + "confidence_head.proj");
    w.confidence_bias = Vector(p + "confidence_head.proj.bias");
  }

  void Vision(Hy4DeviceVisionWeights& w) {
    sink_.Begin();
    if (IsFitq2()) {
      w.patch = {DenseAsF16("vit.embeddings.patch_embedding.weight"), HalfF16("vit.embeddings.patch_embedding.bias")};
      w.position_bf16 = Half("vit.embeddings.position_embedding.weight");
      for (int i = 0; i < kVitLayers; ++i) {
        auto& layer = w.layers[i];
        const auto p = "vit.layers." + std::to_string(i) + ".";
        layer.input_norm_f16 = HalfF16(p + "input_layernorm.weight");
        layer.input_bias_f16 = HalfF16(p + "input_layernorm.bias");
        layer.mlp_norm_f16 = HalfF16(p + "post_attention_layernorm.weight");
        layer.mlp_bias_f16 = HalfF16(p + "post_attention_layernorm.bias");
        layer.q = {Linear(p + "self_attn.q_proj"), HalfF16(p + "self_attn.q_proj.bias")};
        layer.k = {Linear(p + "self_attn.k_proj"), HalfF16(p + "self_attn.k_proj.bias")};
        layer.v = {Linear(p + "self_attn.v_proj"), HalfF16(p + "self_attn.v_proj.bias")};
        layer.o = {Linear(p + "self_attn.o_proj"), HalfF16(p + "self_attn.o_proj.bias")};
        layer.up = {VitUpPadded(p + "mlp.dense_h_to_4h.weight"), HalfF16Padded(p + "mlp.dense_h_to_4h.bias", kVitInterPad)};
        layer.down = {VitDownPadded(p + "mlp.dense_4h_to_h.weight"), HalfF16(p + "mlp.dense_4h_to_h.bias")};
      }
      w.merge_norm_bf16 = Half("vit.perceive.norm.weight");
      w.merge_2x2 = {DenseAsF16("vit.perceive.proj.0.weight"), HalfF16("vit.perceive.proj.0.bias")};
      w.merge_1x1 = {DenseAsF16("vit.perceive.proj.2.weight"), HalfF16("vit.perceive.proj.2.bias")};
      w.newline_f16 = HalfF16("vit.perceive.image_newline");
      return;
    }
    w.patch = Affine("vit.embeddings.patch_embedding");
    // Keep the class slot. The position sampler uses indices 1..16384.
    w.position_bf16 = Half("vit.embeddings.position_embedding.weight");
    for (int i = 0; i < kVitLayers; ++i) {
      auto& layer = w.layers[i];
      const auto p = "vit.layers." + std::to_string(i) + ".";
      layer.input_norm_f16 = Half(p + "input_layernorm.weight");
      layer.input_bias_f16 = Half(p + "input_layernorm.bias");
      layer.mlp_norm_f16 = Half(p + "post_attention_layernorm.weight");
      layer.mlp_bias_f16 = Half(p + "post_attention_layernorm.bias");
      layer.q = Affine(p + "self_attn.q_proj");
      layer.k = Affine(p + "self_attn.k_proj");
      layer.v = Affine(p + "self_attn.v_proj");
      layer.o = Affine(p + "self_attn.o_proj");
      layer.up = Affine(p + "mlp.dense_h_to_4h", kVitInter);
      layer.down = Affine(p + "mlp.dense_4h_to_h");
    }
    w.merge_norm_bf16 = Half("vit.perceive.norm.weight");
    w.merge_2x2 = Affine("vit.perceive.proj.0");
    w.merge_1x1 = Affine("vit.perceive.proj.2");
    w.newline_f16 = Half("vit.perceive.image_newline");
  }

 private:
  st::Checkpoint& ck_;
  Sink& sink_;
  Fitq2BindContext* fitq2_ = nullptr;

  bool IsFitq2() const { return fitq2_ && fitq2_->enabled; }
  std::string ExactKey(const std::string& name) const {
    if (IsFitq2() && !ck_.Has(name) && ck_.Has(name + ".data")) return name + ".data";
    return name;
  }

  void UploadFitq2Signs() {
    for (int k : {512, 1024, 1536, 3072, 8192, 9216, 13824, 16384}) {
      const auto sign_tensor = "fitq2.signs.b128.k" + std::to_string(k) + ".bits";
      if (!ck_.Has(sign_tensor)) continue;
      if constexpr (Sink::kMeasure) {
        fitq2_->signs_gpu[k] = static_cast<const uint16_t*>(sink_.Put(size_t(k) * sizeof(uint16_t)));
      } else {
        std::vector<uint32_t> bits(static_cast<size_t>(k / 32));
        ck_.ReadBytes(sign_tensor, bits.data(), bits.size() * sizeof(uint32_t));
        std::vector<uint16_t> f16(static_cast<size_t>(k));
        for (int i = 0; i < k; ++i) {
          const bool neg = ((bits[i >> 5] >> (i & 31)) & 1u) != 0u;
          f16[i] = neg ? uint16_t(0xBC00u) : uint16_t(0x3C00u);
          if (k == kKvLora) fitq2_->signs_k512[i] = neg ? -1.f : 1.f;
        }
        fitq2_->signs_gpu[k] = static_cast<const uint16_t*>(sink_.Put(f16.size() * sizeof(uint16_t), f16.data()));
      }
    }
  }

  const uint16_t* SignGpu(int k) const {
    Require(fitq2_ && fitq2_->signs_gpu.contains(k), "FITQ2 sign table k=" + std::to_string(k));
    return fitq2_->signs_gpu.at(k);
  }

  int32_t Fitq2Code(const std::string& weight_name) const {
    Require(fitq2_ && fitq2_->manifest && fitq2_->manifest->contains(weight_name), "FITQ2 manifest " + weight_name);
    return fitq2_->manifest->at(weight_name);
  }

  const void* TensorRaw(const std::string& name, const Hy4DeviceLinear* packed = nullptr) {
    const auto& t = ck_.Info(name);
    return sink_.Put(t.end - t.begin, ck_, name, packed);
  }
  const void* Tensor(const std::string& name, const Hy4DeviceLinear* packed = nullptr) {
    return TensorRaw(ExactKey(name), packed);
  }
  const uint16_t* Half(const std::string& name) { return static_cast<const uint16_t*>(Tensor(name)); }
  const uint16_t* HalfRaw(const std::string& name) { return static_cast<const uint16_t*>(TensorRaw(name)); }
  const float* Float(const std::string& name) { return static_cast<const float*>(Tensor(name)); }

  const uint16_t* HalfF16(const std::string& name) {
    const auto key = ExactKey(name);
    const auto& t = ck_.Info(key);
    if (t.dtype == "F16") return static_cast<const uint16_t*>(TensorRaw(key));
    Require(t.dtype == "BF16", key);
    const size_t count = (t.end - t.begin) / sizeof(uint16_t);
    if constexpr (Sink::kMeasure) return static_cast<const uint16_t*>(sink_.Put(count * sizeof(uint16_t)));
    std::vector<uint16_t> buf(count);
    ck_.ReadBytes(key, buf.data(), buf.size() * sizeof(uint16_t));
    for (auto& v : buf) v = exl3_host::F32ToHalfBits(exl3_host::Bf16BitsToF32(v));
    return static_cast<const uint16_t*>(sink_.Put(buf.size() * sizeof(uint16_t), buf.data()));
  }

  const uint16_t* HalfF16Padded(const std::string& name, int padded) {
    const auto key = ExactKey(name);
    const auto& t = ck_.Info(key);
    Require(t.dtype == "BF16" || t.dtype == "F16", key);
    const size_t count = (t.end - t.begin) / sizeof(uint16_t);
    Require(int(count) <= padded, key);
    if constexpr (Sink::kMeasure) return static_cast<const uint16_t*>(sink_.Put(size_t(padded) * sizeof(uint16_t)));
    std::vector<uint16_t> buf(static_cast<size_t>(padded), 0);
    ck_.ReadBytes(key, buf.data(), count * sizeof(uint16_t));
    if (t.dtype == "BF16") {
      for (size_t i = 0; i < count; ++i) buf[i] = exl3_host::F32ToHalfBits(exl3_host::Bf16BitsToF32(buf[i]));
    }
    return static_cast<const uint16_t*>(sink_.Put(buf.size() * sizeof(uint16_t), buf.data()));
  }

  Hy4DeviceLinear DenseAsF16(const std::string& weight_name) {
    const auto key = ExactKey(weight_name);
    const auto& t = ck_.Info(key);
    const int out = int(t.shape[0]);
    const int in = int((t.end - t.begin) / st::DtypeBytes(t.dtype) / out);
    Hy4DeviceLinear l{in, out, out};
    l.weight_f16 = HalfF16(weight_name);
    return l;
  }

  Hy4DeviceLinear VitUpPadded(const std::string& weight_name) {
    const auto key = ExactKey(weight_name);
    const auto& t = ck_.Info(key);
    Require(t.dtype == "BF16" && t.shape == Shape{kVitInter, kVitDim}, key);
    Hy4DeviceLinear l{kVitDim, kVitInterPad, kVitInter};
    const size_t bytes = size_t(kVitInterPad) * kVitDim * sizeof(uint16_t);
    if constexpr (Sink::kMeasure) {
      l.weight_bf16 = static_cast<const uint16_t*>(sink_.Put(bytes));
      return l;
    }
    std::vector<uint16_t> buf(size_t(kVitInterPad) * kVitDim, 0);
    ck_.ReadBytes(key, buf.data(), size_t(kVitInter) * kVitDim * sizeof(uint16_t));
    l.weight_bf16 = static_cast<const uint16_t*>(sink_.Put(bytes, buf.data()));
    return l;
  }

  Hy4DeviceLinear VitDownPadded(const std::string& weight_name) {
    const auto key = ExactKey(weight_name);
    const auto& t = ck_.Info(key);
    Require(t.dtype == "BF16" && t.shape == Shape{kVitDim, kVitInter}, key);
    Hy4DeviceLinear l{kVitInterPad, kVitDim, kVitDim};
    const size_t bytes = size_t(kVitDim) * kVitInterPad * sizeof(uint16_t);
    if constexpr (Sink::kMeasure) {
      l.weight_bf16 = static_cast<const uint16_t*>(sink_.Put(bytes));
      return l;
    }
    std::vector<uint16_t> raw(size_t(kVitDim) * kVitInter);
    ck_.ReadBytes(key, raw.data(), raw.size() * sizeof(uint16_t));
    std::vector<uint16_t> buf(size_t(kVitDim) * kVitInterPad, 0);
    for (int r = 0; r < kVitDim; ++r)
      std::memcpy(buf.data() + size_t(r) * kVitInterPad, raw.data() + size_t(r) * kVitInter,
                  size_t(kVitInter) * sizeof(uint16_t));
    l.weight_bf16 = static_cast<const uint16_t*>(sink_.Put(bytes, buf.data()));
    return l;
  }

  const uint16_t* StackHalf(const std::vector<std::string>& names, bool to_f16) {
    size_t total = 0;
    for (const auto& n : names) {
      const auto& t = ck_.Info(ExactKey(n));
      Require(t.dtype == "BF16" || t.dtype == "F16", n);
      total += (t.end - t.begin) / sizeof(uint16_t);
    }
    if constexpr (Sink::kMeasure) return static_cast<const uint16_t*>(sink_.Put(total * sizeof(uint16_t)));
    std::vector<uint16_t> buf(total);
    size_t pos = 0;
    for (const auto& n : names) {
      const auto key = ExactKey(n);
      const auto& t = ck_.Info(key);
      const size_t cnt = (t.end - t.begin) / sizeof(uint16_t);
      ck_.ReadBytes(key, buf.data() + pos, cnt * sizeof(uint16_t));
      if (to_f16 && t.dtype == "BF16") {
        for (size_t i = 0; i < cnt; ++i) buf[pos + i] = exl3_host::F32ToHalfBits(exl3_host::Bf16BitsToF32(buf[pos + i]));
      }
      pos += cnt;
    }
    return static_cast<const uint16_t*>(sink_.Put(buf.size() * sizeof(uint16_t), buf.data()));
  }

  Hy4DeviceVector Vector(const std::string& name) {
    const auto key = ExactKey(name);
    const auto& type = ck_.Info(key).dtype;
    if (type == "F32") return {.f32 = static_cast<const float*>(TensorRaw(key))};
    if (type == "F16") return {.f16 = static_cast<const uint16_t*>(TensorRaw(key))};
    Require(type == "BF16", key);
    return {.bf16 = static_cast<const uint16_t*>(TensorRaw(key))};
  }

  Hy4DeviceLinear Linear(const std::string& p, int logical_out = 0) {
    const auto streams = p + ".weight.streams";
    if (IsFitq2() && ck_.Has(streams)) {
      const auto srow_key = p + ".weight.s_row";
      const int32_t code_id = Fitq2Code(p + ".weight");
      const int words_u32 = Fitq2WordsFromCode(code_id);
      const auto& srow_info = ck_.Info(srow_key);
      Require(srow_info.dtype == "F16" && srow_info.shape.size() == 1, srow_key);
      const int out = int(srow_info.shape[0]);
      Require(out > 0 && out % 16 == 0, srow_key);
      const auto& st_info = ck_.Info(streams);
      const uint64_t bytes = st_info.end - st_info.begin;
      const uint64_t denom = uint64_t(out / 16) * uint64_t(words_u32) * sizeof(uint32_t);
      Require(st_info.dtype == "U8" && bytes > 0 && bytes % denom == 0, streams);
      const int in = int(bytes / denom) * 16;
      auto l = Hy4Fitq2Shape(in, out, logical_out ? logical_out : out, code_id);
      l.tiles = static_cast<const uint32_t*>(sink_.PutFitq2(bytes, ck_, streams, l));
      l.in_scale = SignGpu(in);
      l.out_scale = HalfRaw(srow_key);
      return l;
    }
    const auto tile = p + ".trellis";
    if (ck_.Has(tile)) {
      const auto& s = ck_.Info(tile).shape;
      const int k = exl3_host::WidthCodeFromTrellisWords(s[2]);
      const int physical = int(s[1]) * 16;
      // Hy4Exl3Shape forces front_s=1 only for lm_head. Experts use engine order.
      auto l = Hy4Exl3Shape(int(s[0]) * 16, logical_out ? logical_out : physical, k);
      Require(l.out_dim == physical, tile);
      l.tiles = static_cast<const uint32_t*>(TensorRaw(tile, &l));
      l.in_scale = HalfRaw(p + ".suh");
      l.out_scale = HalfRaw(p + ".svh");
      return l;
    }
    // Preserve the native type, including official BF16 draft weights. Flatten
    // the input axes of OIHW convolutions without transposing the payload.
    const auto weight = ExactKey(p + ".weight");
    const auto& t = ck_.Info(weight);
    const int out = int(t.shape[0]);
    Require(!logical_out || out == logical_out, weight);
    const int in = int((t.end - t.begin) / st::DtypeBytes(t.dtype) / out);
    const auto values = Vector(p + ".weight");
    Hy4DeviceLinear l{in, out, out};
    l.weight_f16 = values.f16;
    l.weight_bf16 = values.bf16;
    l.weight_f32 = values.f32;
    return l;
  }

  Hy4DeviceLinear LinearKvb(const std::string& p) {
    const auto streams = p + ".weight.streams";
    if (!IsFitq2() || !ck_.Has(streams)) return Linear(p);
    const auto srow_key = p + ".weight.s_row";
    const int32_t code_id = Fitq2Code(p + ".weight");
    const int words_u32 = Fitq2WordsFromCode(code_id);
    const auto& srow_info = ck_.Info(srow_key);
    Require(srow_info.dtype == "F16" && srow_info.shape.size() == 1, srow_key);
    const int out = int(srow_info.shape[0]);
    const auto& st_info = ck_.Info(streams);
    const uint64_t st_bytes = st_info.end - st_info.begin;
    Require(st_bytes == uint64_t(kKvLora / 16) * uint64_t(out / 16) * uint64_t(words_u32) * sizeof(uint32_t), streams);
    Hy4DeviceLinear l{kKvLora, out, out};
    const size_t dense_bytes = size_t(out) * kKvLora * sizeof(uint16_t);
    if constexpr (Sink::kMeasure) {
      l.weight_bf16 = static_cast<const uint16_t*>(sink_.Put(dense_bytes));
      return l;
    }
    std::vector<uint8_t> raw_streams(st_bytes);
    ck_.ReadBytes(streams, raw_streams.data(), st_bytes);
    std::vector<uint16_t> s_row(static_cast<size_t>(out));
    ck_.ReadBytes(srow_key, s_row.data(), s_row.size() * sizeof(uint16_t));
    auto dense = DequantUnrotateKvb(raw_streams.data(), s_row.data(), out, code_id, fitq2_->signs_k512);
    l.weight_bf16 = static_cast<const uint16_t*>(sink_.Put(dense_bytes, dense.data()));
    return l;
  }

  Hy4DeviceMlp ExpertMlp(const std::string& p) {
    const auto gu_streams = p + "gate_up_proj.weight.streams";
    if (!IsFitq2() || !ck_.Has(gu_streams)) return Mlp(p);
    const auto gu_srow = p + "gate_up_proj.weight.s_row";
    const int32_t code_id = Fitq2Code(p + "gate_up_proj.weight");
    const int words_u32 = Fitq2WordsFromCode(code_id);
    const auto& srow_info = ck_.Info(gu_srow);
    Require(srow_info.dtype == "F16" && srow_info.shape == Shape{2 * kMoeInter}, gu_srow);
    const uint64_t half_bytes = uint64_t(kLatentMoe / 16) * uint64_t(kMoeInter / 16) * uint64_t(words_u32) * sizeof(uint32_t);
    const auto& st_info = ck_.Info(gu_streams);
    Require(st_info.dtype == "U8" && (st_info.end - st_info.begin) == 2 * half_bytes, gu_streams);
    auto gate = Hy4Fitq2Shape(kLatentMoe, kMoeInter, kMoeInter, code_id);
    auto up = Hy4Fitq2Shape(kLatentMoe, kMoeInter, kMoeInter, code_id);
    const auto [g_ptr, u_ptr] = sink_.PutFitq2Split(half_bytes, ck_, gu_streams, gate);
    gate.tiles = static_cast<const uint32_t*>(g_ptr);
    up.tiles = static_cast<const uint32_t*>(u_ptr);
    gate.in_scale = SignGpu(kLatentMoe);
    up.in_scale = SignGpu(kLatentMoe);
    const auto* srow_gpu = HalfRaw(gu_srow);
    gate.out_scale = srow_gpu;
    up.out_scale = srow_gpu ? (srow_gpu + kMoeInter) : nullptr;
    return {gate, up, Linear(p + "down_proj")};
  }

  Hy4DeviceAffine Affine(const std::string& p, int logical_out = 0) {
    return {Linear(p, logical_out), Half(p + ".bias")};
  }
  Hy4DeviceIhc Ihc(const std::string& p) {
    return {Float(p + "fn"), Float(p + "base"), Float(p + "scale")};
  }
  Hy4DeviceMlp Mlp(const std::string& p) {
    return {Linear(p + "gate_proj"), Linear(p + "up_proj"), Linear(p + "down_proj")};
  }
  Hy4DeviceMoe Moe(const std::string& p) {
    Hy4DeviceMoe m;
    m.router = Linear(p + "gate");
    m.correction_bias = Float(p + "gate.e_score_correction_bias");
    m.reduce = Linear(p + "routed_expert_down_proj");
    m.expand = Linear(p + "routed_expert_up_proj");
    m.shared = Mlp(p + "shared_experts.");
    std::array<Hy4DeviceMlp, kExperts> experts;
    for (int i = 0; i < kExperts; ++i) experts[i] = ExpertMlp(p + "experts." + std::to_string(i) + ".");
    m.uniform_k = {Hy4UniformExpertK(experts, &Hy4DeviceMlp::gate), Hy4UniformExpertK(experts, &Hy4DeviceMlp::up),
                   Hy4UniformExpertK(experts, &Hy4DeviceMlp::down)};
    m.uniform_fitq2 = {Hy4UniformExpertFitq2(experts, &Hy4DeviceMlp::gate),
                       Hy4UniformExpertFitq2(experts, &Hy4DeviceMlp::up),
                       Hy4UniformExpertFitq2(experts, &Hy4DeviceMlp::down)};
    m.experts = static_cast<const Hy4DeviceMlp*>(sink_.Put(sizeof(experts), experts.data()));
    return m;
  }
  Hy4DeviceAttention Attention(const std::string& layer) {
    const auto p = layer + "self_attn.";
    Hy4DeviceAttention a;
    a.input_norm_bf16 = Half(layer + "input_layernorm.weight");
    a.post_norm_bf16 = Half(p + "post_proj_norm.weight");
    a.qa = Linear(p + "q_a_proj");
    a.q_norm_bf16 = Half(p + "q_a_layernorm.weight");
    a.qb = Linear(p + "q_b_proj");
    a.kva = Linear(p + "kv_a_proj_with_mqa", kKvLora + kRope);
    a.kv_norm_bf16 = Half(p + "kv_a_layernorm.weight");
    a.kvb = LinearKvb(p + "kv_b_proj");
    a.gate = Linear(p + "linear_gate");
    a.output = Linear(p + "o_proj");
    a.sinks = Vector(p + "learnable_sink_param");
    return a;
  }
  Hy4DeviceIndexer Indexer(const std::string& p) {
    Hy4DeviceIndexer x;
    x.query = Linear(p + "query_projection");
    x.token_key = Linear(p + "token_key_projection");
    x.head_weight = Linear(p + "head_weight_projection");
    x.key_value = Linear(p + "key_value_projection");
    x.key_gate = Linear(p + "key_gate_projection");
    x.token_norm_bf16 = Half(p + "token_key_norm.weight");
    x.key_norm = Float(p + "key_norm.weight");
    x.intra_group_ape = Float(p + "intra_group_ape");
    return x;
  }
  Hy4DeviceEngram Engram(const std::string& p) {
    Hy4DeviceEngram e;
    if (IsFitq2()) {
      std::vector<std::string> key_w, key_b, head_n, nk, nq, br;
      for (int h = 0; h < kHcMult; ++h) {
        const auto s = std::to_string(h);
        key_w.push_back(p + "key_projs." + s + ".weight");
        key_b.push_back(p + "key_projs." + s + ".bias");
        nk.push_back(p + "norm_key." + s + ".weight");
        nq.push_back(p + "norm_query." + s + ".weight");
        br.push_back(p + "unified_per_hc_scales." + s);
      }
      for (int h = 0; h < kEngramHeads; ++h)
        head_n.push_back(p + "lookup_per_head_norms." + std::to_string(h) + ".weight");
      e.key = Hy4DeviceLinear{kEngramDim, kHcMult * kHidden, kHcMult * kHidden};
      e.key.weight_bf16 = StackHalf(key_w, false);
      e.value = Linear(p + "value_proj");
      e.head_norm_f16 = StackHalf(head_n, true);
      e.key_bias_f16 = StackHalf(key_b, true);
      e.value_bias_f16 = HalfF16(p + "value_proj.bias");
      e.norm_key_f16 = StackHalf(nk, true);
      e.norm_query_f16 = StackHalf(nq, true);
      e.branch_scales_f16 = StackHalf(br, true);
      e.gamma_bf16 = Half(p + "unified_pre_gamma");
      return e;
    }
    e.key = Linear(p + "key_proj");
    e.value = Linear(p + "value_proj");
    e.head_norm_f16 = Half(p + "head_norm.weight");
    e.key_bias_f16 = Half(p + "key_proj.bias");
    e.value_bias_f16 = Half(p + "value_proj.bias");
    e.norm_key_f16 = Half(p + "norm_key.weight");
    e.norm_query_f16 = Half(p + "norm_query.weight");
    e.branch_scales_f16 = Half(p + "branch_scales");
    e.gamma_bf16 = Half(p + "unified_pre_gamma");
    return e;
  }
  const double* Frequencies(double theta) {
    std::array<double, kRope / 2> freq;
    for (int i = 0; i < kRope / 2; ++i) freq[i] = std::pow(theta, -2.0 * i / kRope);
    return static_cast<const double*>(sink_.Put(sizeof(freq), freq.data()));
  }
};

using Block = std::unique_ptr<uint8_t, void (*)(uint8_t*)>;
inline constexpr size_t kStageBytes = 16u << 20;
static_assert(kStageBytes >= 128 * kVocab * kMaxExl3K / 8);

// Bound host staging to one raw strip and one pinned output strip, including
// the head. Batch adjacent tensors (notably expert scales) into a single DMA.
template <class Device>
class Upload {
 public:
  static constexpr bool kMeasure = false;
  Upload(Device& gpu, const Layout& layout) : gpu_(gpu), layout_(layout) {}

  void Begin() {
    FinishBlock();
    remaining_ = layout_.capacities.at(block_++);
    next_ = gpu_.Allocate(remaining_);
  }
  void Finish() {
    FinishBlock();
    Require(block_ == layout_.capacities.size(), "weight arena count");
  }
  const void* Put(size_t bytes, const void* data) {
    auto* dst = Reserve(bytes);
    const auto* src = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; i += kStageBytes) {
      const auto chunk = std::min(bytes - i, kStageBytes);
      std::memcpy(Stage(dst + i, chunk), src + i, chunk);
    }
    return dst;
  }
  const void* Put(size_t bytes, st::Checkpoint& ck, const std::string& name, const Hy4DeviceLinear* packed) {
    auto* dst = Reserve(bytes);
    if (packed) {
      Repack(ck, name, *packed, dst, bytes);
    } else {
      for (size_t i = 0; i < bytes; i += kStageBytes) {
        const auto chunk = std::min(bytes - i, kStageBytes);
        ck.ReadRange(name, i, Stage(dst + i, chunk), chunk);
      }
    }
    return dst;
  }
  // Transpose FITQ 2.0 streams from disk input_major [K/16, N/16, words_u32]
  // to device output_major [N/16, K/16, words_u32] using the existing 16 MiB staging buffer.
  const void* PutFitq2(size_t bytes, st::Checkpoint& ck, const std::string& name, const Hy4DeviceLinear& l) {
    auto* dst = Reserve(bytes);
    const int k_tiles = l.in_dim / 16;
    const int n_tiles = l.out_dim / 16;
    const size_t tile_bytes = size_t(Fitq2WordsFromCode(l.fitq2_code_id)) * sizeof(uint32_t);
    const size_t k_slab_bytes = size_t(n_tiles) * tile_bytes;
    const int step = std::min(k_tiles, int(kStageBytes / k_slab_bytes));
    Require(step > 0, name);
    for (int tk0 = 0; tk0 < k_tiles; tk0 += step) {
      const int rows_k = std::min(step, k_tiles - tk0);
      const size_t src_off = size_t(tk0) * k_slab_bytes;
      const size_t chunk_bytes = size_t(rows_k) * k_slab_bytes;
      ck.ReadRange(name, src_off, raw_.get(), chunk_bytes);
      const bool scatter = rows_k < k_tiles;
      if (scatter) Flush();
      uint8_t* host = scatter ? gpu_.Stage() : Stage(dst, bytes);
      for (int tk = 0; tk < rows_k; ++tk) {
        const uint8_t* src_k = raw_.get() + size_t(tk) * k_slab_bytes;
        for (int tn = 0; tn < n_tiles; ++tn) {
          std::memcpy(host + (size_t(tn) * rows_k + tk) * tile_bytes, src_k + size_t(tn) * tile_bytes, tile_bytes);
        }
      }
      if (scatter) {
        gpu_.CopyColumns(dst + size_t(tk0) * tile_bytes, size_t(k_tiles) * tile_bytes,
                         size_t(rows_k) * tile_bytes, n_tiles);
      }
    }
    return dst;
  }
  // Read fused gate_up_proj.weight.streams [K/16, 2*N/16, words_u32] once and emit
  // output_major gate [N/16, K/16, words_u32] and up [N/16, K/16, words_u32].
  std::pair<const void*, const void*> PutFitq2Split(size_t half_bytes, st::Checkpoint& ck, const std::string& name,
                                                    const Hy4DeviceLinear& half_shape) {
    Require(2 * half_bytes <= kStageBytes, name);
    auto* gate_dst = Reserve(half_bytes);
    auto* up_dst = Reserve(half_bytes);
    ck.ReadRange(name, 0, raw_.get(), 2 * half_bytes);
    const int k_tiles = half_shape.in_dim / 16;
    const int n_tiles = half_shape.out_dim / 16;
    const size_t tile_bytes = size_t(Fitq2WordsFromCode(half_shape.fitq2_code_id)) * sizeof(uint32_t);
    const size_t full_slab = size_t(2 * n_tiles) * tile_bytes;
    uint8_t* g_host = Stage(gate_dst, half_bytes);
    for (int tk = 0; tk < k_tiles; ++tk) {
      const uint8_t* src_k = raw_.get() + size_t(tk) * full_slab;
      for (int tn = 0; tn < n_tiles; ++tn)
        std::memcpy(g_host + (size_t(tn) * k_tiles + tk) * tile_bytes, src_k + size_t(tn) * tile_bytes, tile_bytes);
    }
    uint8_t* u_host = Stage(up_dst, half_bytes);
    for (int tk = 0; tk < k_tiles; ++tk) {
      const uint8_t* src_k = raw_.get() + size_t(tk) * full_slab + size_t(n_tiles) * tile_bytes;
      for (int tn = 0; tn < n_tiles; ++tn)
        std::memcpy(u_host + (size_t(tn) * k_tiles + tk) * tile_bytes, src_k + size_t(tn) * tile_bytes, tile_bytes);
    }
    return {gate_dst, up_dst};
  }

 private:
  Device& gpu_;
  const Layout& layout_;
  std::unique_ptr<uint8_t[]> raw_ = std::make_unique_for_overwrite<uint8_t[]>(kStageBytes);
  size_t block_ = 0, remaining_ = 0, staged_ = 0;
  uint8_t *next_ = nullptr, *pending_ = nullptr;

  uint8_t* Reserve(size_t bytes) {
    const size_t n = Hy4Align256(bytes);
    Require(n <= remaining_, "weight arena overflow");
    auto* dst = next_;
    next_ += n;
    remaining_ -= n;
    return dst;
  }
  void Flush() {
    if (staged_) gpu_.Copy(pending_, staged_);
    staged_ = 0;
  }
  void FinishBlock() {
    Require(!remaining_, "weight arena size");
    Flush();
  }
  uint8_t* Stage(uint8_t* dst, size_t bytes) {
    const size_t n = Hy4Align256(bytes);
    Require(n <= kStageBytes, "weight upload strip");
    if (staged_ + n > kStageBytes || (staged_ && pending_ + staged_ != dst)) Flush();
    if (!staged_) pending_ = dst;
    auto* p = gpu_.Stage() + staged_;
    staged_ += n;
    if (n != bytes) std::memset(p + bytes, 0, n - bytes);
    return p;
  }
  void Repack(st::Checkpoint& ck, const std::string& name, const Hy4DeviceLinear& l, uint8_t* dst, size_t bytes) {
    const size_t row_bytes = bytes / l.in_dim;
    const int step = int(kStageBytes / row_bytes / 128) * 128;
    Require(step > 0 && l.front_s <= 1, name);
    for (int i = 0; i < l.in_dim; i += step) {
      const int rows = std::min(step, l.in_dim - i);
      const size_t offset = i * row_bytes, n = rows * row_bytes;
      ck.ReadRange(name, offset, raw_.get(), n);
      // At S=1 each front strip is contiguous. Engine order instead stores
      // one strip per output tile column with a full input-column pitch.
      const bool scatter = !l.front_s && rows < l.in_dim;
      if (scatter) Flush();
      auto* host = reinterpret_cast<uint32_t*>(scatter ? gpu_.Stage() : Stage(dst + offset, n));
      if (l.front_s)
        exl3_host::RepackTrellisToFront(raw_.get(), rows, l.out_dim, l.exl3_k, l.front_s, host);
      else
        exl3_host::RepackTrellisToCrucible(raw_.get(), rows, l.out_dim, l.exl3_k, host);
      if (scatter) {
        const int columns = l.out_dim / 16;
        gpu_.CopyColumns(dst + offset / columns, bytes / columns, n / columns, columns);
      }
    }
  }
};

#ifdef __HIPCC__
struct HipDevice {
  std::vector<Block> blocks;
  PinnedBuffer<uint32_t, kStageBytes / sizeof(uint32_t)> pinned;
  uint8_t* Stage() { return reinterpret_cast<uint8_t*>(pinned.data()); }
  uint8_t* Allocate(size_t bytes) {
    uint8_t* p = nullptr;
    HIP_OK(hipMalloc(&p, bytes));
    blocks.push_back(Block(p, [](uint8_t* ptr) { HIP_OK_CLEANUP(hipFree(ptr)); }));
    return p;
  }
  // Blocking copies allow immediate reuse of the single staging buffer.
  void Copy(uint8_t* dst, size_t bytes) { HIP_OK(hipMemcpy(dst, Stage(), bytes, hipMemcpyHostToDevice)); }
  void CopyColumns(uint8_t* dst, size_t pitch, size_t width, int columns) {
    HIP_OK(hipMemcpy2D(dst, pitch, Stage(), width, width, columns, hipMemcpyHostToDevice));
  }
};
#endif
}  // namespace weight_detail

class Hy4GpuWeights {
 public:
  const Hy4FlashConfig config;
  // PlanArena uses the validated payload totals. DeviceBytes also accounts
  // for alignment, device expert descriptors, omitted markers and host maps.
  uint64_t text_bytes = 0, vision_bytes = 0, draft_bytes = 0;
  int head_k = 0;
  Hy4DeviceWeights target;
  Hy4DeviceVisionWeights vision;
  Hy4DeviceDflyWeights draft;

  explicit Hy4GpuWeights(const std::filesystem::path& root, std::filesystem::path mtp = {},
                         bool enable_draft = true, bool enable_vision = true)
      : config(weight_detail::PackConfig(root)),
        ck_(weight_detail::OpenBackbone(root, !enable_draft || !mtp.empty())) {
    if (config.fitq2) fitq2_manifest_ = ParseFitq2Manifest(root / "fitq_manifest.json");
    if (enable_draft && mtp.empty() && !ck_->Has("model.dfly_layers.final_norm.weight") &&
        !ck_->Has("model.dfly_layers.final_norm.weight.data")) {
      std::error_code error;
      if (std::filesystem::exists(root / "mtp.safetensors", error)) mtp = root / "mtp.safetensors";
      Require(!error, "mtp.safetensors status");
    }
    if (enable_draft && !mtp.empty()) {
      external_.emplace(mtp.has_parent_path() ? mtp.parent_path().string() : ".", st::Checkpoint::Unindexed{});
      external_->AddFile(mtp.filename().string());
    }
    const auto payload =
        ValidateWeights(*ck_, config, external_ ? &*external_ : nullptr, config.fitq2 ? &fitq2_manifest_ : nullptr);
    text_bytes = payload.text;
    vision_bytes = enable_vision ? payload.vision : 0;
    draft_bytes = enable_draft ? payload.draft : 0;
    Bind(layout_, target, vision, draft);
    head_k = target.lm_head.exl3_k;
  }

  st::Checkpoint& Checkpoint() { return *ck_; }
  const st::Checkpoint& Checkpoint() const { return *ck_; }
  uint64_t DeviceBytes() const {
    return std::accumulate(layout_.capacities.begin(), layout_.capacities.end(), uint64_t{0});
  }
  void Load();

 private:
  std::unique_ptr<st::Checkpoint> ck_;
  std::optional<st::Checkpoint> external_;
  std::unordered_map<std::string, int32_t> fitq2_manifest_;
  weight_detail::Layout layout_;
  std::vector<weight_detail::Block> blocks_;

  void Bind(auto& sink, Hy4DeviceWeights& t, Hy4DeviceVisionWeights& v, Hy4DeviceDflyWeights& d) {
    weight_detail::Fitq2BindContext fctx{config.fitq2, config.fitq2 ? &fitq2_manifest_ : nullptr};
    weight_detail::Binder backbone(*ck_, sink, &fctx);
    backbone.Target(t);
    if (vision_bytes) backbone.Vision(v);
    if (draft_bytes) weight_detail::Binder(external_ ? *external_ : *ck_, sink, &fctx).Draft(d);
  }
};

#ifdef __HIPCC__
inline void Hy4GpuWeights::Load() {
  Require(blocks_.empty(), "repeated GPU weight load");
  weight_detail::HipDevice gpu;
  weight_detail::Upload upload(gpu, layout_);
  Hy4DeviceWeights t;
  Hy4DeviceVisionWeights v;
  Hy4DeviceDflyWeights d;
  Bind(upload, t, v, d);
  upload.Finish();
  ck_->EvictAndReleaseAll();
  if (external_) external_->EvictAndReleaseAll();
  // Publish only complete descriptors. A failed upload frees its own blocks.
  blocks_ = std::move(gpu.blocks);
  target = t;
  vision = v;
  draft = d;
}
#endif

}  // namespace crucible::hy4flash
