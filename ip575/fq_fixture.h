// Fixed synthetic groups expose the actual gfx1151 rounding, sign and scale choices.
#pragma once
static int fq_fixture() {
  using namespace crucible::nemochonk;
  namespace g64=kernels::g64;
  constexpr int n=32,k=512,N=n*k;
  std::vector<uint16_t> in(N);
  uint32_t seed=575;
  for (int i=0;i<N;++i) {
    seed=1664525u*seed+1013904223u;
    float x=std::ldexp(float(int(seed>>16)-32768),-17+(i/512)%8);
    if (i<64) x=0;
    else if (i<128) x=i%32==0 ? 1.f : i%32==1 ? -1.f : float(i%16-8)*.0625f;
    else if (i<256) x=i<192 ? .125f : -.125f;
    const auto v=std::bit_cast<uint32_t>(x);
    in[i]=(v+0x7fff+((v>>16)&1))>>16;
  }
  auto write=[](const char* path,const void* bytes,size_t size) {
    std::ofstream out(std::string("/out/")+path,std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes),size);
    out.close();
    Require(bool(out),"fixture write failed");
  };
  write("input.bf16",in.data(),N*2);
  Buffer src(N*2), codes(N), scales(N/16), error(4);
  Buffer::Upload(src.Data(),in.data(),N*2);
  const auto* x=reinterpret_cast<const uint16_t*>(src.Data());
  auto* bad=reinterpret_cast<int*>(error.Data());
  for (int bits:{4,8}) {
    error.Zero(4);
    g64::Matrix a{codes.Data(),reinterpret_cast<uint16_t*>(scales.Data()),n,k,false,bits,0,true};
    const auto result=bits==4 ? g64::PackLow(x,a,bad,nullptr) : g64::Pack<false>(x,a,bad);
    int status=1;
    Buffer::Fetch(&status,bad,4);
    Require(result==hipSuccess && !status,"fixture pack failed");
    std::vector<uint8_t> data(N+N/16);
    Buffer::Fetch(data.data(),codes.Data(),N*bits/8);
    Buffer::Fetch(data.data()+N*bits/8,scales.Data(),N*2/(bits==4 ? 32 : 64));
    write(bits==4 ? "q4.bin" : "q8.bin",data.data(),N*bits/8+N*2/(bits==4 ? 32 : 64));
  }
  return 0;
}
