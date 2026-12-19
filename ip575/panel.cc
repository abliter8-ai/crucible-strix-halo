#define IP575_PANEL 1
// Build the upstream backend once. forward.h also defines device kernels.
#include "../engine/ffi/nemochonk_backend.cc"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace crucible::ffi;
using Clock = std::chrono::steady_clock;
// Flag sustained exact cycles in the greedy sequence. Inspect no prompt
// tokens and retain only the maximum span and period in the private log.
void CheckCycle(const std::vector<int>& ids) {
  int longest=0,period=0;
  for (int p=1;p<=64;++p) {
    int run=0;
    for (int i=p;i<int(ids.size());++i) {
      run=ids[i]==ids[i-p] ? run+1 : 0;
      if (run>=3*p && run+p>longest) {
        longest=run+p;
        period=p;
      }
    }
  }
  std::cerr << "IP575 cycle span=" << longest << " period=" << period << std::endl;
}
double Millis(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now()-t).count();
}
std::string Json(const std::string& s) {
  std::ostringstream o; o << '"';
  for (unsigned char c : s) { if (c == '\\' || c == '"') o << '\\'; if (c < 0x20) o << ' '; else o << c; }
  return o << '"', o.str();
}
std::vector<int32_t> Top20(const std::vector<float>& logits, std::vector<float>& lp) {
  lp.resize(logits.size());
  float mx = *std::max_element(logits.begin(), logits.end());
  double z = 0; for (float x : logits) z += std::exp(double(x - mx));
  const float lz = mx + std::log(z);
  for (size_t i=0; i<logits.size(); ++i) lp[i] = logits[i] - lz;
  std::vector<int32_t> ids(logits.size());
  for (size_t i=0; i<ids.size(); ++i) ids[i] = int32_t(i);
  const size_t n = std::min<size_t>(20, ids.size());
  std::partial_sort(ids.begin(), ids.begin()+n, ids.end(), [&](int a,int b){return lp[a]>lp[b];});
  ids.resize(n); return ids;
}
void EmitTop(std::ostream& out, const std::vector<float>& lp, const std::vector<int32_t>& top) {
  out << '{';
  for (size_t j=0;j<top.size();++j) { if(j) out<<','; out<<'"'<<top[j]<<'"'<<':'<<std::setprecision(9)<<lp[top[j]]; }
  out << '}';
}
struct Args { std::string checkpoint; int context=16384, max_gen=256; bool oracle=false,capture=false; };
Args Parse(int argc, char** argv) {
  Args a;
  for (int i=1;i<argc;++i) {
    std::string x=argv[i]; auto val=[&](const char* n){ if(i+1>=argc) throw std::runtime_error(std::string("missing ")+n); return std::string(argv[++i]); };
    if(x=="--checkpoint") a.checkpoint=val("--checkpoint");
    else if(x=="--context") a.context=std::stoi(val("--context"));
    else if(x=="--max-gen") a.max_gen=std::stoi(val("--max-gen"));
    else if(x=="--oracle") a.oracle=true;
    else if(x=="--capture") a.capture=true;
    else throw std::runtime_error("unknown option: "+x);
  }
  if(a.checkpoint.empty()) throw std::runtime_error("--checkpoint is required");
  if(a.context<2 || a.max_gen<1) throw std::runtime_error("invalid option value");
  return a;
}
void Oracle(crucible::nemochonk::Network& net, const std::vector<int32_t>& ids, std::ostream& out) {
  net.Reset();
  out << "\"prompt_lp\":[";
  size_t pos=0, scored=0;
  const bool audit=std::getenv("IP575_ACT_PCA")!=nullptr;
  std::ostringstream shortlist;
  size_t hits=0,top1=0,truth=0,kept=0;
  double mass=0;
  // The exact Huffman readout accepts at most four rows.
  const int kRows = net.PassRows()==crucible::nemochonk::kExactChunk ? 4 : crucible::nemochonk::kLookupRows;
  while (pos < ids.size()) {
    const size_t n = std::min<size_t>(kRows, ids.size()-pos);
    const auto chunk = std::span<const int>(ids.data()+pos,n);
    net.Target(chunk,int(pos),int(n));
    std::vector<float> reduced;
    if (audit) {
      (void)net.Logits(0);
      reduced.resize(n*crucible::nemochonk::kVocab);
      net.AuditRows(reduced.data(),int(n));
    }
    for (size_t row=0; row<n && pos+row+1<ids.size(); ++row) {
      auto logits=net.Logits(int(row)); std::vector<float> v(logits.begin(),logits.end()), lp;
      auto top=Top20(v,lp);
      const auto target=ids[pos+row+1];
      if (audit) {
        const float* selected=reduced.data()+row*v.size();
        std::vector<int32_t> ids_kept;
        ids_kept.reserve(crucible::nemochonk::kernels::act::cap);
        for (size_t j=0;j<v.size();++j) {
          if (selected[j]==-INFINITY) continue;
          if (!std::isfinite(selected[j]) || selected[j]!=v[j])
            throw std::runtime_error("shortlist scored a different target logit");
          ids_kept.push_back(j);
        }
        if (ids_kept.size()<size_t(net.Shortlist()) || ids_kept.size()>size_t(net.Shortlist()+512)) throw std::runtime_error("invalid shortlist");
        for (int id:top) hits+=std::isfinite(selected[id]);
        top1+=std::isfinite(selected[top.front()]);
        truth+=std::isfinite(selected[target]);
        kept+=ids_kept.size();
        double retain=0;
        for (int id:ids_kept) retain+=std::exp(double(lp[id]));
        mass+=retain;
        std::partial_sort(ids_kept.begin(),ids_kept.begin()+20,ids_kept.end(),[&](int a,int b) {
          return selected[a]==selected[b] ? a<b : selected[a]>selected[b];
        });
        ids_kept.resize(20);
        if (std::isfinite(selected[target]) && std::find(ids_kept.begin(),ids_kept.end(),target)==ids_kept.end())
          ids_kept.push_back(target);
        if (scored) shortlist << ',';
        shortlist << '{';
        for (size_t j=0;j<ids_kept.size();++j) {
          if (j) shortlist << ',';
          const auto id=ids_kept[j];
          shortlist << '"' << id << "\":" << std::setprecision(9) << lp[id]-std::log(retain);
        }
        shortlist << '}';
      }
      if (std::find(top.begin(),top.end(),target)==top.end()) top.push_back(target);
      if(scored++) out<<','; EmitTop(out,lp,top);
    }
    net.Commit(chunk,int(pos),false); pos += n;
  }
  net.Synchronize();
  out << ']';
  if (audit) out << ",\"shortlist_lp\":[" << shortlist.str() << "],\"recall\":[" << top1 << ',' << hits << ','
                 << truth << ',' << kept << ',' << std::setprecision(16) << mass << ']';
}
struct Result {
  std::vector<int> tokens;
  Event done;
  int steps=0;
  double prefill=0, decode=0;
};

Result RunDepth(SessionBackend& session, const std::vector<int>& ids, int count,
                int depth, int lookup) {
  OpenRequest r;
  r.ids=ids;
  r.max_tokens=count;
  r.spec=depth;
  r.lookup=lookup;
  r.default_stop=false;
  r.cache_control="bypass";
  Result result;
  auto record=[&](const Events& events) {
    for (const auto& event: events) {
      if (event.kind==CRUCIBLE_EVENT_TOKEN) result.tokens.push_back(event.token);
      else if (event.kind==CRUCIBLE_EVENT_DONE) result.done=event;
      else if (event.kind==CRUCIBLE_EVENT_ERROR) throw std::runtime_error(event.message);
    }
  };
  auto start=Clock::now();
  record(session.Open(1,r));
  record(session.Prefill(1,{},0,{}));
  result.prefill=Millis(start);
  if (result.tokens.size()!=1) throw std::runtime_error("expected first token");
  start=Clock::now();
  while (!result.done.kind) {
    if (++result.steps>count) throw std::runtime_error("decode stalled");
    record(depth || lookup ? session.VerifyStep({1}) : session.Step({1}));
  }
  result.decode=Millis(start);
  if (result.tokens.size()!=size_t(count) || result.done.cached_tokens)
    throw std::runtime_error("short or cached generation");
  return result;
}
} // namespace

int main(int argc, char** argv) try {
  const Args a=Parse(argc,argv);
  const auto start=Clock::now();
  std::unique_ptr<crucible::nemochonk::Network> net;
  std::unique_ptr<EngineBackend> engine;
  std::unique_ptr<SessionBackend> session;
  if (a.capture) {
    if (a.oracle || std::getenv("IP575_ACT_PCA")) throw std::runtime_error("capture mode conflict");
    std::string name;
    if (!(std::cin>>name) || name!="public-pca") throw std::runtime_error("expected public calibration input");
    std::vector<int> ids;
    int id;
    while (std::cin>>id) {
      if (id<0 || id>=crucible::nemochonk::kVocab) throw std::runtime_error("invalid calibration ID");
      ids.push_back(id);
    }
    if (!std::cin.eof() || ids.size()<512 || ids.size()>16384) throw std::runtime_error("invalid capture length");
    net=std::make_unique<crucible::nemochonk::Network>(a.checkpoint,a.context);
    net->Reset();
    for (size_t pos=0;pos<ids.size();) {
      const auto n=std::min<size_t>({512u,size_t(net->PassRows()),ids.size()-pos});
      std::span<const int> chunk(ids.data()+pos,n);
      net->Target(chunk,int(pos),0);
      std::vector<float> hidden(n*crucible::nemochonk::kWidth);
      net->CaptureRows(hidden.data(),int(n));
      std::cout.write(reinterpret_cast<const char*>(hidden.data()),hidden.size()*sizeof(float));
      net->Commit(chunk,int(pos),false);
      pos+=n;
    }
    net->Synchronize();
    return std::cout ? 0 : 1;
  }
  if (a.oracle) {
    net=std::make_unique<crucible::nemochonk::Network>(a.checkpoint,a.context);
    std::cout << '{';
  } else {
    engine=LoadEngineBackend({a.checkpoint,a.context,16,-1});
    SessionConfig config;
    config.slot_resume=false;
    session=engine->CreateSession(config);
  }
  std::cerr << "loaded_ms " << Millis(start) << std::endl;
  bool first=true;
  std::string line;
  while (std::getline(std::cin,line)) {
    std::istringstream in(line);
    std::string name;
    if (!(in>>name)) continue;
    std::vector<int> ids;
    int x;
    while (in>>x) {
      if (x<0 || x>=crucible::nemochonk::kVocab) throw std::runtime_error("invalid token");
      ids.push_back(x);
    }
    if (!in.eof() || ids.size()<2) throw std::runtime_error("invalid prompt");
    if (a.oracle) {
      if (!first) std::cout << ',';
      std::cout << Json(name) << ":{";
      Oracle(*net,ids,std::cout);
      std::cout << " ,\"ids\":[";
      for (size_t i=0;i<ids.size();++i) { if(i) std::cout<<','; std::cout<<ids[i]; }
      std::cout << "],\"gen\":[]}" << std::endl;
    } else {
      if (first) RunDepth(*session,ids,32,3,0);
      std::vector<int> plain;
      for (auto [depth,lookup] : {std::pair{0,0},{1,0},{2,0},{3,0},{4,0},{5,0},{0,7},{5,7}}) {
        auto result=RunDepth(*session,ids,a.max_gen,depth,lookup);
        if (!depth && !lookup) plain=result.tokens;
        const auto same=std::mismatch(plain.begin(),plain.end(),result.tokens.begin()).first-plain.begin();
        auto& e=result.done;
        std::cout << "speed " << name << " prompt " << ids.size() << " drafts " << depth
          << " tokens " << result.tokens.size()-1 << " steps " << result.steps
          << " ms " << std::fixed << std::setprecision(3) << result.decode
          << " prefill_ms " << result.prefill << " same0 " << same << " lookup " << lookup
          << " accepted " << e.draft_accepted << " proposed " << e.draft_proposed
          << " engine_ms " << e.decode_seconds*1000 << std::endl;
        if (!depth && !lookup) CheckCycle(plain);
      }
    }
    first=false;
  }
  if (a.oracle) std::cout << "}" << std::endl;
  return 0;
} catch (const std::exception& e) { std::cerr << "panel: " << e.what() << '\n'; return 2; }
