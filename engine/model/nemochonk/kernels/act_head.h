// IP-575. The preview ranks candidates only. Their final scores use the
// native Q8 prefix and Q6 tail, with exactly the arithmetic of head_screen.h.
#pragma once
#include "head_screen.h"
namespace crucible::nemochonk::kernels::act {
using namespace screen;
constexpr int rank=512, group=64, cap=4608;
using Pair=__bf16 __attribute__((ext_vector_type(2)));
constexpr uint32_t kOnePair=0x3f803f80u;
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t x) { return format::Expand(x); }
__device__ __forceinline__ uint32_t pack_bf16_pair_exact(float l,float h) {
  return __builtin_amdgcn_perm(__float_as_uint(h),__float_as_uint(l),0x07060302u);
}
__device__ __forceinline__ float dot2(uint32_t a,uint32_t b,float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(Pair,a),__builtin_bit_cast(Pair,b),c,false);
}
#include "act_radix.inc"

struct Preview {
  uint16_t basis[rank*kScreenWidth];
  uint8_t codes[vocab*rank/2];
  uint16_t scale[vocab*rank/group],minimum[vocab*rank/group];
};
static_assert(sizeof(Preview)==78643200);
struct Workspace {
  Preview p;
  float hidden[max_rows*kScreenWidth];
  uint16_t xr[max_rows*rank];
  uint32_t h1[max_rows*kBins],h2[max_rows*kBins],nan[max_rows];
  int first[max_rows],need[max_rows],above[max_rows],threshold[max_rows];
  int greater[max_rows],count[max_rows],ng[max_rows],ne[max_rows],ids[max_rows*cap];
};

// Build one rank-64 strip at a time. Both extrema are rounded to the
// upstream BF16 affine representation before assigning 4-bit codes.
static __global__ void PackGroup(Preview* p,int strip,const float* dots) {
  const int v=blockIdx.x*blockDim.x+threadIdx.x;
  float lo=dots[v],hi=lo;
#pragma unroll 4
  for (int j=1;j<group;++j) { lo=fminf(lo,dots[j*vocab+v]); hi=fmaxf(hi,dots[j*vocab+v]); }
  const int i=v*(rank/group)+strip;
  const auto bs=format::Bfloat((hi-lo)/15.f), bm=format::Bfloat(lo);
  p->scale[i]=bs;
  p->minimum[i]=bm;
  const float s=format::Expand(bs),m=format::Expand(bm);
  auto code=[&](int j) {
    return s>0 ? int(fminf(15.f,fmaxf(0.f,rintf((dots[j*vocab+v]-m)/s)))) : 0;
  };
  for (int j=0;j<group;j+=2) p->codes[i*(group/2)+j/2]=code(j)|(code(j+1)<<4);
}

inline void Build(g64::Matrix hi,g64::Matrix lo,Workspace* w,const char* path,int target) {
  File basis(path);
  Require(basis.size==sizeof(w->p.basis),"wrong Act-PCA basis length");
  std::vector<uint16_t> e(rank*kScreenWidth);
  basis.Read(0,e.data(),basis.size);
  std::vector<float> expanded(e.size());
  for (size_t i=0;i<e.size();++i) {
    expanded[i]=format::Expand(e[i]);
    Require(std::isfinite(expanded[i]),"nonfinite PCA entry");
  }
  Buffer::Upload(w->p.basis,e.data(),basis.size);
  Buffer x(e.size()*sizeof(float)),out(size_t(group)*vocab*sizeof(float)),tmp(32*kScreenWidth*4);
  Buffer::Upload(x.Data(),expanded.data(),expanded.size()*sizeof(float));
  auto* dots=reinterpret_cast<float*>(out.Data());
  for (int strip=0;strip<rank/group;++strip) {
    for (int r=0;r<group;r+=8) {
      auto* h=reinterpret_cast<const float*>(x.Data())+(strip*group+r)*kScreenWidth;
      HIP_OK(g64::Readout(hi,lo,h,dots+r*vocab,8,reinterpret_cast<uint32_t*>(tmp.Data())));
    }
    PackGroup<<<vocab/256,256>>>(&w->p,strip,dots);
    HIP_OK(hipGetLastError());
  }
  Sha256 digest;
  digest.Update(reinterpret_cast<const uint8_t*>(e.data()),basis.size);
  std::fprintf(stderr,"IP575 lm_head_2s rank=%d shortlist=%d cap=%d preview_bytes=%zu workspace_bytes=%zu basis=%s\n",
               rank,target,target+512,sizeof(Preview),sizeof(Workspace),digest.HexDigest().c_str());
}

static __global__ void ReduceHidden(Workspace* w,const float* x) {
  const int r=blockIdx.y,t=threadIdx.x,lane=t%32,k=blockIdx.x*4+t/32;
  const int i=blockIdx.x*128+t;
  if (i<kScreenWidth) w->hidden[r*kScreenWidth+i]=x[r*kScreenWidth+i];
  float sum=0;
#pragma unroll 4
  for (int j=2*lane;j<kScreenWidth;j+=64) {
    auto u=x+r*kScreenWidth+j;
    const auto a=__builtin_amdgcn_perm(__float_as_uint(u[1]),__float_as_uint(u[0]),0x07060302u);
    const auto b=*reinterpret_cast<const uint32_t*>(w->p.basis+k*kScreenWidth+j);
    sum=dot2(a,b,sum);
  }
  sum=linear::Sum(sum);
  if (!lane) w->xr[r*rank+k]=format::Bfloat(sum);
}

static __global__ void Clear(float* y) {
  y[blockIdx.x*blockDim.x+threadIdx.x]=-INFINITY;
}
static __global__ void Gather(g64::Matrix hi,g64::Matrix lo,Workspace* w,float* y,int stride) {
  const int r=blockIdx.y,i=blockIdx.x*4+threadIdx.x/32;
  if (w->nan[r]) {
    if (!i && !(threadIdx.x%32)) y[r*vocab]=NAN;
    return;
  }
  if (i>=w->count[r]) return;
  const int id=w->ids[r*stride+i];
  const float score=screen::Score(hi,lo,w->hidden+r*kScreenWidth,id);
  if (!(threadIdx.x%32)) y[r*vocab+id]=score;
}
inline hipError_t Project(g64::Matrix hi,g64::Matrix lo,Workspace* w,const float* x,
                          float* rough,float* sparse,int rows,int target) {
  const int stride=target+512;
  if (!w || rows<1 || rows>max_rows || !g64::HeadShape(hi,lo) || hi.n+lo.n!=vocab)
    return hipErrorInvalidValue;
  ReduceHidden<<<dim3(rank/4,rows),128>>>(w,x);
  preview_zero_kernel<<<rows*kBins/kThreads,kThreads>>>(w->h1,w->h2,w->ng,w->ne,w->nan,rows);
  auto preview=[&]<int R>() {
    draft2s_preview_q4_kernel<R,R==1,false><<<vocab/16,kThreads>>>(w->xr,w->p.codes,w->p.scale,w->p.minimum,
                                                                   rough,w->h1,w->nan,rows,vocab);
  };
  switch (rows) {
    case 1:preview.template operator()<1>();break;
    case 2:preview.template operator()<2>();break;
    case 3:preview.template operator()<3>();break;
    case 4:preview.template operator()<4>();break;
    case 5:preview.template operator()<5>();break;
    case 6:preview.template operator()<6>();break;
    case 7:preview.template operator()<7>();break;
    default:preview.template operator()<8>();break;
  }
  const dim3 grid(256,rows);
  if (rows>1) preview_hist1_kernel<<<grid,kThreads>>>(rough,vocab,vocab,w->h1,w->nan);
  preview_thresh1_kernel<<<rows,kThreads>>>(w->h1,target,w->first,w->need,w->above);
  preview_hist2_kernel<<<grid,kThreads>>>(rough,vocab,vocab,w->first,w->h2);
  preview_thresh2_kernel<<<rows,kThreads>>>(w->h2,w->first,w->need,w->above,stride,w->threshold,w->greater,w->count);
  preview_compact_kernel<<<grid,kThreads>>>(rough,vocab,vocab,w->threshold,w->greater,stride,w->ids,w->ng,w->ne);
  Clear<<<rows*vocab/kThreads,kThreads>>>(sparse);
  Gather<<<dim3(stride/4,rows),128>>>(hi,lo,w,sparse,stride);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::act
