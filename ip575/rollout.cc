// One cold C=1 greedy request per example. Capture the target's MTP input
// before head selection. Do not reconstruct hidden rows from a replay.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace rollout {
void capture(std::span<const int> tokens,int pos,const float* hidden);
}
#define IP575_ROLLOUT 1
#include "../engine/ffi/nemochonk_backend.cc"
#include "fq_fixture.h"

namespace rollout {
using namespace crucible::ffi;
using crucible::nemochonk::Require;
constexpr int width=3072, gen=256;
static_assert(sizeof(int)==4 && std::endian::native==std::endian::little);
static std::vector<uint16_t> rows;
static std::vector<int> seen;
static std::vector<float> work;
static int wanted=0;

void capture(std::span<const int> tokens,int pos,const float* hidden) {
  // A session can replay the completed tail when storing a prefix. It is
  // never valid to replace the rows produced during single-token decode.
  if (!wanted || int(seen.size())==wanted) return;
  Require(pos==int(seen.size()) && pos+int(tokens.size())<=wanted,"non-contiguous target states");
  work.resize(tokens.size()*width);
  crucible::nemochonk::Buffer::Fetch(work.data(),hidden,work.size()*sizeof(float));
  for (float value:work) {
    const auto x=std::bit_cast<uint32_t>(value);
    const uint16_t bf=(x+0x7fff+((x>>16)&1))>>16;
    Require((x&0x7f800000)!=0x7f800000 && (bf&0x7f80)!=0x7f80,"nonfinite hidden row");
    rows.push_back(bf);
  }
  seen.insert(seen.end(),tokens.begin(),tokens.end());
}

static void generate(SessionBackend& session,const std::vector<int>& prompt,const std::string& name) {
  OpenRequest r;
  r.ids=prompt;
  // The prediction after token 256 ensures its own target hidden row exists.
  // Discard that last prediction, keeping exactly 256 generated IDs and states.
  r.max_tokens=gen+1;
  r.spec=0;
  r.lookup=0;
  r.temperature=0;
  r.seed=7;
  r.default_stop=false;
  r.cache_control="bypass";
  seen.clear();
  rows.clear();
  wanted=int(prompt.size())+gen;
  rows.reserve(size_t(wanted)*width);
  std::vector<int> expected=prompt;
  bool done=false;
  auto accept=[&](const Events& events) {
    for (const auto& event:events) {
      if (event.kind==CRUCIBLE_EVENT_TOKEN) expected.push_back(event.token);
      else if (event.kind==CRUCIBLE_EVENT_DONE) {
        Require(!event.cached_tokens && !event.draft_proposed,"cached or speculative request");
        done=true;
      } else if (event.kind==CRUCIBLE_EVENT_ERROR) throw std::runtime_error(event.message);
    }
  };
  accept(session.Open(1,r));
  accept(session.Prefill(1,{},0,{}));
  Require(expected.size()==prompt.size()+1,"prefill did not predict one token");
  for (int i=0;i<gen && !done;++i) accept(session.Step({1}));
  Require(done && int(expected.size())==wanted+1,"short generation");
  expected.pop_back();
  Require(seen==expected && rows.size()==seen.size()*width,"misaligned target capture");
  const auto dst="/out/"+name+".part", temp=dst+".pending";
  Require(access(dst.c_str(),F_OK)!=0,"completed record already exists");
  std::ofstream out(temp,std::ios::binary|std::ios::trunc);
  out.write(reinterpret_cast<const char*>(seen.data()),seen.size()*sizeof(int));
  out.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(uint16_t));
  out.close();
  Require(bool(out) && std::rename(temp.c_str(),dst.c_str())==0,"cannot save rollout checkpoint");
  wanted=0;
}
}  // namespace rollout

int main(int argc,char** argv) try {
  using namespace rollout;
  if (argc==2 && std::string(argv[1])=="--fixture") return fq_fixture();
  Require(argc==1,"unexpected arguments");
  auto engine=LoadEngineBackend({"/model",16384,16,-1,14336});
  Require(engine->Info().hidden==width,"unexpected model");
  SessionConfig cfg;
  cfg.slot_resume=false;
  cfg.host_reserve_mib=14336;
  auto session=engine->CreateSession(cfg);
  std::string line;
  int count=0;
  while (std::getline(std::cin,line)) {
    std::istringstream input(line);
    std::string name;
    input>>name;
    Require(!name.empty() && name.size()<=48 && name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-")==std::string::npos,"invalid training alias");
    std::vector<int> prompt;
    for (int id;input>>id;) {
      Require(id>=0 && id<engine->Info().vocab,"out of range token");
      prompt.push_back(id);
    }
    Require(input.eof() && prompt.size()>=2 && prompt.size()+gen+1<=16384,"invalid prompt length");
    generate(*session,prompt,name);
    if (++count%10==0) std::fprintf(stderr,"rollouts %d\n",count);
  }
  Require(count>0 && std::cin.eof(),"empty or invalid stream");
  std::fprintf(stderr,"complete %d\n",count);
  return 0;
} catch(const std::exception& e) {
  std::fprintf(stderr,"rollout failure: %s\n",e.what());
  return 1;
}
