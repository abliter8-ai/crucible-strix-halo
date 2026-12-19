// The trained drafter contains final BF16 tensors. Keep the original target,
// draft vocabulary and execution widths. No second model is resident.
#pragma once
#include "loader.h"
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <cmath>

namespace crucible::nemochonk {
class DraftOverlay {
  std::vector<uint8_t> data_;
  std::unordered_map<std::string,Entry> tensors_;
  size_t used_=0, expected_=0;
  const char* revision_=nullptr;
 public:
  DraftOverlay(bool exact,const Layout& schema) {
    const char* b=std::getenv("IP575_R3B");
    const char* d=std::getenv("IP575_R3D");
    const char* path=std::getenv("IP575_DRAFT_OVERLAY");
    const char* expected=std::getenv("IP575_DRAFT_OVERLAY_SHA256");
    Require(bool(b)+bool(d)+bool(path)<=1,"choose only one draft overlay");
    Require(!expected || path,"draft digest requires IP575_DRAFT_OVERLAY");
    if (!path && !b && !d) return;
    revision_=path ? "overlay" : d ? "r3d" : "r3b";
    if (!path) {
      path=d ? d : b;
      expected=d ? "18a4176ea28ab248274218098ff5a231de50a0f7fe6d4fa239d3bfdbf800e9b5"
                 : "8a2ceff2e4e43cec57a282a74ff3dae6bb02540d302603b3e547de98c279ad33";
    }
    Require(!exact && *path,"draft overlay disabled in exact mode or empty path");
    File file(path);
    constexpr size_t bf16_bytes=154179072;
    Require(file.size>=8+bf16_bytes && file.size<=8+kHeaderLimit+bf16_bytes+512*4,
            "invalid draft overlay file length");
    data_.resize(file.size);
    file.Read(0,data_.data(),data_.size());
    Sha256 digest;
    digest.Update(data_.data(),data_.size());
    const auto sha=digest.HexDigest();
    Require(!expected || sha==expected,"wrong draft overlay revision");
    uint64_t len=0;
    std::memcpy(&len,data_.data(),8);
    Require(len && len<=kHeaderLimit && len<=file.size-8,"invalid overlay header");
    const std::string_view header(reinterpret_cast<const char*>(data_.data()+8),len);
    const size_t base=8+len;
    expected_=file.size-base;
    auto entries=ParseNemoHeader(header,schema,expected_);
    std::unordered_set<std::string> required={
      "mtp_linear.weight","mtp_norm.weight","mtp_norm_e.weight","mtp_norm_h.weight",
      "mtp_layers.0.attention.wq.weight","mtp_layers.0.attention.wk.weight",
      "mtp_layers.0.attention.wv.weight","mtp_layers.0.attention.wo.weight",
      "mtp_layers.0.attention_norm.weight","mtp_layers.0.ffn_norm.weight",
      "mtp_layers.0.gate.weight","mtp_layers.0.routed_expert_down_proj.weight",
      "mtp_layers.0.routed_expert_norm.weight","mtp_layers.0.routed_expert_up_proj.weight",
      "mtp_layers.0.shared_experts.w1.weight","mtp_layers.0.shared_experts.w2.weight",
      "mtp_layers.0.shortcut_moe_pre_norm.weight"};
    Require(entries.size()==17 || entries.size()==18,"incomplete drafter");
    bool bias=false;
    for (auto& e:entries) {
      const auto& t=schema.at(e.name);
      Require(t.resident,"nonresident draft tensor");
      if (e.name=="mtp_layers.0.router_biases") {
        Require(!bias && t.dtype=="F32" && t.Bytes()==512*4,"invalid draft bias");
        bias=true;
        for (auto i=e.start;i<e.end;i+=4) {
          float x;
          std::memcpy(&x,data_.data()+base+i,4);
          Require(std::isfinite(x),"nonfinite draft bias");
        }
      } else {
        Require(t.dtype=="BF16" && required.erase(e.name)==1,"unexpected draft tensor");
        for (auto i=e.start;i<e.end;i+=2) {
          uint16_t x;
          std::memcpy(&x,data_.data()+base+i,2);
          Require((x & 0x7f80)!=0x7f80,"nonfinite draft weight");
        }
      }
      e.start+=base;
      e.end+=base;
      tensors_.emplace(e.name,e);
    }
    Require(required.empty() && expected_==bf16_bytes+size_t(bias)*2048,"incomplete draft payload");
    if (!b && !d) std::fprintf(stderr,"IP575 draft sha256=%s router_bias=%d\n",sha.c_str(),int(bias));
  }

  const uint8_t* Find(const std::string& name,size_t offset,size_t size) {
    if (tensors_.empty() || !name.starts_with("mtp_")) return nullptr;
    auto it=tensors_.find(name);
    if (it==tensors_.end()) return nullptr;
    const auto& e=it->second;
    Require(offset<=e.end-e.start && size<=e.end-e.start-offset,"drafter slice overrun");
    used_+=size;
    return data_.data()+e.start+offset;
  }

  void Finish() const {
    Require(used_==expected_,"unused or repeated drafter weights");
    if (used_) std::fprintf(stderr,"IP575 %s tensors=%zu bf16_bytes=%zu\n",revision_,tensors_.size(),used_-(tensors_.size()==18 ? 2048u : 0u));
  }
};
}  // namespace crucible::nemochonk
