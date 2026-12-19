// Test-only import of signed GSQ codes into the native Crucible Q4/Q5 allocation.
#pragma once
#include "loader.h"
#include "kernels/g64.h"
#include <cstdlib>
#include <cstdio>
#include <sstream>

namespace crucible::nemochonk {
class LearnedProjections {
  struct Entry {
    int rows, cols, bits;
    std::string digest;
  };
  std::string root_;
  std::unordered_map<std::string,Entry> entries_;
  int loaded_=0;
  size_t bytes_=0;

 public:
  explicit LearnedProjections(bool exact) {
    const char* dir=std::getenv("IP575_GSQ_DIR");
    if (!dir || !*dir) return;
    Require(!exact, "GSQ overlays are disabled in exact mode");
    root_=dir;
    std::istringstream index(ReadText(root_+"/index.txt"));
    std::string line;
    std::getline(index,line);
    Require(line=="IP575v1 9cd610c3f4de49ebdaed5ca745acee74757713d6", "GSQ revision mismatch");
    while (std::getline(index,line)) {
      Entry e{};
      std::string key,extra;
      std::istringstream row(line);
      Require((row>>key>>e.rows>>e.cols>>e.bits>>e.digest) && !(row>>extra), "bad GSQ index");
      Require(e.digest.size()==64 && entries_.emplace(key,e).second, "invalid or duplicate GSQ entry");
    }
    Require(!entries_.empty(), "empty GSQ overlay");
  }

  int Format(const std::string& key,int fallback) const {
    auto iter=entries_.find(key);
    return iter==entries_.end() ? fallback : iter->second.bits;
  }

  template<class DeviceBuffer>
  bool Load(const std::string& key, kernels::g64::Matrix dst) {
    auto iter=entries_.find(key);
    if (iter==entries_.end()) return false;
    const auto& e=iter->second;
    const bool input=key.ends_with(".attention.input");
    const bool attention=key.ends_with(".attention.wq") || key.ends_with(".attention.wk") ||
        key.ends_with(".attention.wv") || key.ends_with(".attention.wo");
    const bool ffn=key.ends_with(".w1") || key.ends_with(".w2") || key.ends_with(".routed_expert_down_proj");
    Require(key.starts_with("layers.") && e.bits==kernels::g64::LowFormat(dst)
            && (input || attention || ffn) && (dst.bits<=4 || (ffn && dst.bits==5)),
            "unsupported GSQ projection");
    Require(e.rows==dst.n && e.cols==dst.k && e.rows%32==0 && e.cols%512==0, "GSQ shape mismatch");
    namespace low=kernels::lowbit;
    const size_t count=size_t(dst.n)*dst.k, nb=count*dst.bits/8;
    const size_t nscale=count/low::Group(e.bits), scale_bytes=2*nscale;
    File file(root_+"/"+key+".bin");
    Require(file.size==nb+scale_bytes, "GSQ payload length");
    std::vector<uint8_t> data(file.size), native(low::ValueBytes(e.bits,count));
    file.Read(0,data.data(),data.size());
    Sha256 hash;
    hash.Update(data.data(),data.size());
    Require(hash.HexDigest()==e.digest, "GSQ checksum");
    for (size_t i=nb;i<data.size();i+=2) {
      const unsigned s=data[i]+(unsigned(data[i+1])<<8);
      Require((s&0x7f80)!=0x7f80, "invalid GSQ scale");
    }
    if (dst.bits<4) {
      // The input is row-major. The GPU uses tiled rows, with each G16
      // scale immediately after the corresponding six code bytes.
      const unsigned chunk=low::Chunk(e.bits,dst.k);
      for (int r=0;r<dst.n;++r) for (int j=0;j<dst.k;j+=chunk) {
        size_t src=size_t(r)*dst.k+j;
        size_t index=low::Tile(e.bits,r,j,dst.k);
        if (e.bits==low::kQ3G16) {
          for (unsigned k=0;k<chunk;k+=16) {
            uint8_t* out=native.data()+(index+k)/2;
            std::memcpy(out,data.data()+(src+k)/16*6,6);
            std::memcpy(out+6,data.data()+nb+(src+k)/8,2);
          }
        } else std::memcpy(native.data()+index*dst.bits/8,
                           data.data()+src*dst.bits/8,chunk*dst.bits/8);
      }
    } else {
    // A tile has 32 rows of 128 codes. Q5 stores the top byte of each
    // 40-bit word in a separate plane after all the 32-bit words.
    for (int r=0;r<dst.n;r+=32) for (int j=0;j<dst.k;j+=128) {
      for (int t=0;t<32;++t) {
        const size_t src=(size_t(r+t)*dst.k+j)/8;
        const size_t idx=(size_t(r)*dst.k+size_t(j)*32+t*128)/8;
        if (dst.bits==4) {
          std::memcpy(native.data()+4*idx,data.data()+4*src,64);
        } else {
          for (int i=0;i<16;++i) {
            std::memcpy(native.data()+4*(idx+i),data.data()+5*(src+i),4);
            native[count/2+idx+i]=data[5*(src+i)+4];
          }
        }
      }
    }
    }
    DeviceBuffer::Upload(dst.values,native.data(),native.size());
    if (dst.scales) DeviceBuffer::Upload(dst.scales,data.data()+nb,scale_bytes);
    ++loaded_;
    bytes_+=file.size;
    std::fprintf(stderr,"GSQ %s Q%d g%d values=%zu scales=%zu\n",key.c_str(),dst.bits,low::Group(e.bits),nb,scale_bytes);
    entries_.erase(iter);
    return true;
  }
  void Finish() const {
    Require(entries_.empty(), "unconsumed GSQ projection");
    if (loaded_) std::fprintf(stderr,"GSQ loaded=%d bytes=%zu\n",loaded_,bytes_);
  }
};
}  // namespace crucible::nemochonk
