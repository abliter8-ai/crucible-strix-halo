// Only designated decoder experts are replaced. No extra MXFP4 copy is retained.
#pragma once
#include "loader.h"
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace crucible::nemochonk {
struct SelectedExperts {
  struct Pair {
    std::string prefix, hash;
    unsigned bits;
  };
  static constexpr size_t elements=size_t(kLatent)*kInner;
  static constexpr size_t scale_bytes=elements/16;
  std::vector<Pair> pairs;
  std::string root;
  size_t bytes=0;

  SelectedExperts(bool exact, Layout& schema) {
    const char* dir=std::getenv("IP575_HOT_DIR");
    if (!dir) return;
    Require(!exact && *dir,"hot experts disabled for exact mode or empty path");
    root=dir;
    std::istringstream input(ReadText(root+"/hot.txt"));
    std::string line;
    std::getline(input,line);
    Require(line=="IP575hot1 9cd610c3f4de49ebdaed5ca745acee74757713d6","wrong hot expert revision");
    while (std::getline(input,line)) {
      unsigned layer,id,bits;
      std::string hash,extra;
      std::istringstream row(line);
      Require((row>>layer>>id>>bits>>hash) && !(row>>extra),"bad hot expert index");
      Require(layer<kPattern.size()-1 && kPattern[layer+1]=='E' && id<kExperts &&
              (bits==2 || bits==3) && hash.size()==64,"invalid expert location or width");
      auto prefix="layers."+std::to_string(layer)+".experts."+std::to_string(id);
      for (const char* name : {".w1.weight",".w1.weight_scale",".w2.weight",".w2.weight_scale"}) {
        auto& t=schema.at(prefix+name);
        Require(t.resident && t.dtype=="U8","duplicate or non-native expert");
        t.resident=false;
      }
      bytes+=2*(elements*bits/8+scale_bytes);
      pairs.push_back({prefix,hash,bits});
    }
    Require(!pairs.empty(),"empty hot expert selection");
  }

  template<class Buffer> void Load(Buffer& arena,std::unordered_map<std::string,uint8_t*>& address) const {
    if (pairs.empty()) return;
    arena.Allocate(bytes);
    size_t cursor=0;
    unsigned q2=0;
    std::vector<uint8_t> data;
    for (const auto& pair:pairs) {
      const size_t codes=elements*pair.bits/8;
      const size_t size=2*(codes+scale_bytes);
      File file(root+"/"+pair.prefix+".bin");
      Require(file.size==size,"wrong expert length");
      data.resize(size);
      file.Read(0,data.data(),size);
      Sha256 hash;
      hash.Update(data.data(),size);
      Require(hash.HexDigest()==pair.hash,"expert checksum mismatch");
      for (size_t start : {codes,2*codes+scale_bytes}) {
        for (size_t p=start;p<start+scale_bytes;p+=2)
          Require(((unsigned(data[p+1])<<8|data[p])&0x7f80u)!=0x7f80u,"nonfinite expert scale");
      }
      Buffer::Upload(arena.Data()+cursor,data.data(),size);
      for (const auto* suffix : {".w1.weight",".w2.weight"}) {
        auto* values=arena.Data()+cursor;
        // The aligned value pointers have two spare bits. Leave every
        // native pointer unchanged, including the drafter's own table.
        Require((reinterpret_cast<uintptr_t>(values)&3u)==0,"unaligned hot expert");
        address.emplace(pair.prefix+suffix,values+pair.bits);
        address.emplace(pair.prefix+suffix+"_scale",values+codes);
        cursor+=codes+scale_bytes;
      }
      q2+=pair.bits==2;
    }
    Require(cursor==bytes,"incomplete expert load");
    std::fprintf(stderr,"IP575 experts q2=%u q3=%zu native=%zu bytes=%zu\n",q2,
        pairs.size()-q2,kMoe*kExperts-pairs.size(),bytes);
  }
};
}  // namespace crucible::nemochonk
