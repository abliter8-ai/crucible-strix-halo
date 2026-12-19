// Use values representable in both formats. The native and tagged tables
// must give the same answer when adjacent routes use different formats.
#include "engine/model/nemochonk/kernels/batch_decode.h"
#include "engine/model/nemochonk/kernels/panel.h"
#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace crucible::nemochonk::kernels;

static void check(hipError_t r) {
  if (r!=hipSuccess) throw std::runtime_error(hipGetErrorString(r));
}

struct Buffers {
  std::vector<void*> allocations;
  ~Buffers() { for (auto p:allocations) (void)hipFree(p); }
  template<class T> T* allocate(size_t n) {
    T* p{};
    check(hipMalloc(&p,n*sizeof(T)));
    allocations.push_back(p);
    return p;
  }
  template<class T> T* upload(const std::vector<T>& data) {
    auto p=allocate<T>(data.size());
    check(hipMemcpy(p,data.data(),data.size()*sizeof(T),hipMemcpyHostToDevice));
    return p;
  }
};

static constexpr int H=4096, L=768, E=512, T=10;

// Independently encode the MXFP4 reference, including its transposed W2.
static void pair(Buffers& mem,std::vector<uint8_t*>& plain,std::vector<uint8_t*>& mixed,
                 int bits,bool down) {
  const int k=down ? H:L, n=down ? L:H, off=down ? E*2:0;
  std::vector<int8_t> codes(k*n);
  std::vector<uint8_t> mx(k*n/2), es(k*n/32), values(k*n*bits/8);
  std::vector<uint16_t> scales(es.size()),plane(es.size());
  std::mt19937 rng(575+bits+down);
  for (size_t group=0;group<es.size();++group) {
    es[group]=121+rng()%3;
    const int sign=rng()%2 ? 1:-1;
    scales[group]=format::Bfloat(sign*format::Scale(es[group]));
    for (int j=0;j<32;++j) {
      size_t i=32*group+j;
      int q=codes[i]=int(rng()%(1<<bits))-(1<<(bits-1));
      constexpr int code[]={0,2,4,5,6};
      // Match the sign of a zero code times a negative BF16 scale.
      unsigned p=code[std::abs(q)]|((q<0)!=(sign<0) ? 8:0);
      unsigned b=i/2;
      if (down) b=(b&~0x7f80u)|((b&0x780u)<<4)|((b&0x7800u)>>4);
      mx[b]|=p<<((j&1)*4);
    }
  }
  auto compact=down ? expert_scales::Pack<true>(es) : expert_scales::Pack<false>(es);
  if (!lowbit::Pack(bits,codes.data(),scales.data(),0,n,n,k,values.data(),plane.data()))
    throw std::runtime_error("expert pack failed");
  auto w=mem.upload(mx);
  auto s=reinterpret_cast<uint8_t*>(mem.upload(compact));
  auto low=mem.upload(values)+bits;
  auto ls=reinterpret_cast<uint8_t*>(mem.upload(plane));
  for (int id=bits-2; id<E; id+=2) {
    plain[off+id]=w;
    plain[off+E+id]=s;
    mixed[off+id]=(id%4<2 ? low:w);
    mixed[off+E+id]=(id%4<2 ? ls:s);
  }
}

static std::vector<float> forward(ExpertTable table,int rows) {
  Buffers mem;
  const int slots=rows*T;
  std::vector<int> ids(slots);
  std::vector<float> inputs(rows*L);
  std::mt19937 rng(813);
  for (int i=0;i<slots;++i) ids[i]=(i%T+i/T)%13;
  for (auto& x:inputs) x=(int(rng()%17)-8)/32.f;
  auto d=mem.upload(ids);
  auto x=mem.upload(inputs);
  auto mid=mem.allocate<float>(slots*H);
  auto out=mem.allocate<float>(slots*L);
  auto tiles=mem.allocate<Tile>(slots);
  auto perm=mem.allocate<int>(slots), ordinal=mem.allocate<int>(slots);
  std::vector<float> observed;
  auto save=[&](float* device,size_t count) {
    const auto offset=observed.size();
    observed.resize(offset+count);
    check(hipMemcpy(observed.data()+offset,device,count*sizeof(float),hipMemcpyDeviceToHost));
  };
  if (rows>32) {
    auto act=mem.allocate<uint16_t>(1<<16);
    check(linear::InitActivationTable(act));
    check(GroupRoutes<false,128>(d,slots,tiles,perm,ordinal,nullptr));
    auto grouped=reinterpret_cast<uint16_t*>(out);
    auto packed=reinterpret_cast<uint16_t*>(mid);
    int bound=TileBound<128>(slots);
    linear::GroupInput<<<(slots*(L/8)+255)/256,256>>>(x,grouped,perm,slots);
    linear::PackedW1<true><<<dim3(H/128,bound),128>>>(table,tiles,grouped,packed,act,slots);
    std::vector<uint16_t> group(slots*H);
    std::vector<int> order(slots);
    check(hipMemcpy(order.data(),perm,slots*sizeof(int),hipMemcpyDeviceToHost));
    check(hipMemcpy(group.data(),packed,slots*H*sizeof(uint16_t),hipMemcpyDeviceToHost));
    observed.resize(slots*H);
    for(int r=0;r<slots;++r) for(int j=0;j<H;++j)
      observed[order[r]*H+j]=format::Expand(group[((j/64)*slots+r)*64+j%64]);
    linear::PackedW2<true><<<dim3(L/64,bound),128>>>(table,tiles,perm,packed,out,slots);
  } else {
    if (rows>4) check(GroupRoutes<true>(d,slots,tiles,perm,ordinal,nullptr));
    auto run=[&](float* in,float* dest,bool down) {
      if (rows>4) check(ExpertDecodeGrouped<true,2,true>(table,tiles,perm,slots,in,dest,down,!down,nullptr));
      else check(ExpertDecode<true,2,true>(table,d,rows,in,dest,down,!down,nullptr));
    };
    run(x,mid,false);
    save(mid,slots*H);
    check(PrepareInput(mid,mid,slots*H,true,nullptr));
    run(mid,out,true);
  }
  save(out,slots*L);
  return observed;
}

int main() try {
  Buffers mem;
  std::vector<uint8_t*> plain(4*E),mixed(4*E);
  for (bool down:{false,true}) for (int bits:{2,3}) pair(mem,plain,mixed,bits,down);
  auto base=mem.upload(plain), hot=mem.upload(mixed);
  for (int rows:{1,3,8,16,128}) {
    auto a=forward(base,rows), b=forward(hot,rows);
    if (!std::any_of(a.begin(),a.end(),[](float v){return v!=0;})) throw std::runtime_error("zero output");
    const size_t start=0;
    for (size_t j=start;j<a.size();++j) if (a[j]!=b[j]) {
      std::fprintf(stderr,"mismatch rows=%d index=%zu native=%g mixed=%g\n",rows,j,a[j],b[j]);
      return 1;
    }
    std::printf("PASS rows=%d values=%zu Q2/Q3/MXFP4\n",rows,a.size()-start);
  }
  return 0;
} catch (const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 2;}
