// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace crucible::nemochonk::gpu {
constexpr int kFusedRows=16;

// A 32-lane slice of the wide reader is one MX group. Round to BF16
// before computing its peak, exactly as InputKernel does. Attention also
// needs the unprepared version for the indexer. The extra blocks prepare
// the routed W1 result while the reader prepares the shared W1 input.
template<bool Two,bool Extra,bool Ablate=false>
__global__ void __launch_bounds__(256) WideMx(float* streams,k::WideRead a,k::WideRead b,k::WideWrite w,
                                              k::WideFactors factors,float* mx,float* mid,int rows) {
  if (blockIdx.x>=unsigned(rows)) {
    const int i=(blockIdx.x-rows)*256+threadIdx.x;
    mid[i]=k::format::Expand(k::linear::InputValue<false>(mid,i,true));
    return;
  }
  k::gdp_detail::WideBody<Two,Extra,false,0,Ablate>(streams,a,b,w,factors,[=](int r,float* y,size_t i,float value) {
    if (r || mx!=y) y[i]=value;
    if (!r) mx[i]=k::format::Expand(k::linear::InputBits<false>(k::format::Bfloat(value),true));
  });
}

inline void WideDecode(float* streams,k::WideRead a,k::WideRead b,k::WideWrite w,k::WideFactors factors,
                       float* mx,float* mid,int rows) {
  static_assert(kInner%256==0);
  const int blocks=rows+(mid ? rows*kTop*kInner/256 : 0);
  auto launch=[&]<bool Two,bool Extra>() {
    if (w.ablate.rank > 0) WideMx<Two,Extra,true><<<blocks,256>>>(streams,a,b,w,factors,mx,mid,rows);
    else WideMx<Two,Extra,false><<<blocks,256>>>(streams,a,b,w,factors,mx,mid,rows);
  };
  if (b.output) {
    if (w.extra) launch.template operator()<true,true>();
    else launch.template operator()<true,false>();
  } else if (w.extra) launch.template operator()<false,true>();
  else launch.template operator()<false,false>();
  HIP_OK(hipGetLastError());
}

// Independent projections occupy successive ranges of whole waves. Each
// wave calls the original dot, with the same row and the same FMA chains.
struct Projection {
  k::g64::Matrix w;
  float* y;
};
struct InputGrid {
  const float *x,*raw,*shortcut;
  Projection main,key,value,index,gate,down;
};

template<int Rows,int Bits,bool Round=true,bool Compact=false,bool Packed=false>
__device__ __forceinline__ bool LowRange(unsigned& wave,Projection p,const float* x,int rows=Rows) {
  constexpr int cols=k::g64::kLowCols<Bits,Rows,Packed>;
  const unsigned row=wave*cols;
  if (row<unsigned(p.w.n)) {
    k::g64::LowDot<Bits,Rows,Packed,Compact>(p.w,x,p.y,row,Rows<=6 ? Rows : rows,p.w.n,Round);
    return true;
  }
  wave-=p.w.n/cols;
  return false;
}

template<int Rows,bool Panel,bool Round>
__device__ __forceinline__ bool Q8Range(unsigned& wave,Projection p,const float* x,int rows=Rows) {
  constexpr int cols=Rows>4 || (Panel && Rows==4) ? 2 : 1;
  const unsigned row=wave*cols;
  if (row<unsigned(p.w.n)) {
    if constexpr (Rows>4) k::g64::BatchDot<8,Rows>(p.w,x,p.y,rows,p.w.n,Round,wave);
    else k::g64::Dot<Rows,false,Round,0,Panel,true>(p.w,x,p.y,row);
    return true;
  }
  wave-=p.w.n/cols;
  return false;
}

// Each wave belongs to exactly one physical projection. Q, K, V and
// the shortcut can have different formats, even on adjacent waves.
template<int R,bool Packed=false>
inline unsigned Waves(const Projection& p) {
  if (!p.w.n) return 0;
  unsigned waves=0;
  if (!k::g64::LowVisit(p.w,[&]<int F>() { waves=p.w.n/k::g64::kLowCols<F,R,Packed>; }))
    throw std::runtime_error("invalid fused projection format");
  return waves;
}

template<int R,bool Round=true,bool Compact=false,bool Packed=false>
__device__ __forceinline__ void ProjectWaves(unsigned wave,Projection p,const float* x,int rows) {
  auto run=[&]<int F>() { LowRange<R,F,Round,Compact,Packed>(wave,p,x,rows); };
  switch (k::lowbit::Format(p.w.bits,p.w.group)) {
    case 2: return run.template operator()<2>();
    case 3: return run.template operator()<3>();
    case 4: return run.template operator()<4>();
    case 5: return run.template operator()<5>();
    case 6: return run.template operator()<6>();
    case k::lowbit::kQ3G16: return run.template operator()<k::lowbit::kQ3G16>();
    default: __builtin_trap();
  }
}

struct WaveCounts { unsigned main,key,value; };

template<int Rows,bool Gdp,bool Draft>
__global__ void __launch_bounds__(k::linear::kNemoThreads) InputProjections(InputGrid p,int rows,WaveCounts w) {
  unsigned wave=blockIdx.x*k::linear::kWaves+threadIdx.x/32;
  if (wave<w.main) return ProjectWaves<Rows,true,false,(Gdp && Rows>6)>(wave,p.main,p.x,rows);
  wave-=w.main;
  if constexpr (Gdp) {
    if (Q8Range<Rows,false,true>(wave,p.index,p.raw,rows)) return;
  } else {
    if (wave<w.key) return ProjectWaves<Rows>(wave,p.key,p.x,rows);
    wave-=w.key;
    if (wave<w.value) return ProjectWaves<Rows>(wave,p.value,p.x,rows);
    wave-=w.value;
    if constexpr (Draft) {
      if (LowRange<Rows,4>(wave,p.index,p.raw,rows)) return;
    } else if (Q8Range<Rows,true,true>(wave,p.index,p.raw,rows)) return;
  }
  if (Q8Range<Rows,true,false>(wave,p.gate,p.shortcut,rows)) return;
  if (p.down.w.n) ProjectWaves<Rows,false,true>(wave,p.down,p.shortcut,rows);
}

template<class Launch> inline void DecodeWidth(int rows,Launch launch) {
  switch (rows) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    case 5: launch.template operator()<5>(); break;
    case 6: launch.template operator()<6>(); break;
    default:
      // A buffer descriptor masks loads beyond the last complete row.
      if (rows>=7 && rows<=8) launch.template operator()<8>();
      else if (rows>=9 && rows<=kFusedRows) launch.template operator()<16>();
      else throw std::runtime_error("invalid fused decode width");
  }
  HIP_OK(hipGetLastError());
}

template<bool Gdp,bool Draft=false>
inline void ProjectInput(InputGrid p,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    constexpr int panel=R>=4 ? 2 : 1;
    constexpr int index=Draft ? k::g64::kLowCols<4,R> : (Gdp && R<=4 ? 1 : panel);
    const WaveCounts w{Waves<R,(Gdp && R>6)>(p.main),Waves<R>(p.key),Waves<R>(p.value)};
    const unsigned waves=w.main+w.key+w.value+p.index.w.n/index+p.gate.w.n/panel+Waves<R>(p.down);
    if (waves%k::linear::kWaves) throw std::runtime_error("misaligned fused projection");
    InputProjections<R,Gdp,Draft><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(p,rows,w);
  });
}

// The recurrence and routing both use 512 threads per block. Only the
// first sequence owns the extra blocks, one per *row* in the whole pass.
struct Routing {
  vector_ops::Router router;
  float* down;
};
template<bool Save,bool Batch,bool Tree=false,bool Mapped=false>
__global__ void __launch_bounds__(512) ScanRoute(int rows,k::GdpWeights w,k::GdpRows io,
                                                 k::GdpState state,k::GdpState saved,
                                                 const k::GdpWindow* windows,int layer,Routing route,TreeFork fork,
                                                 k::GdpBankMap map={}) {
  if (blockIdx.x<k::kGdpHeads)
    k::gdp_detail::scan_body<512,Save,Batch,Tree,Mapped>(rows,w,io,state,(Mapped || Save) ? saved : state,windows,layer,fork,map);
  else if (!blockIdx.y) RouteRow(route.router,route.down,blockIdx.x-k::kGdpHeads);
}

// Reserve the leading Y rows for the expert kernel. Its physical X
// coordinate must not change: W2 uses it to rotate the input channels.
// W1 shares the grid with the preceding attention/GDP output projection;
// W2 with shared W1. Neither projection aliases the expert buffers.
struct ExpertGrid {
  k::ExpertTable table;
  const int* ids;
  const float* x;
  float* y;
  Scratch* scratch;
};

// Both projections reuse one route permutation. Keep the four-route
// register budget even for popular experts. Only the tail of the queue
// can contain groups that need a second set of weight loads.
template<bool Down,bool Mixed>
__device__ __forceinline__ void ExpertGroups(ExpertGrid e,int slots,int groups) {
  constexpr int K=Down ? kInner : kLatent, N=Down ? kLatent : kInner;
  auto run=[&](k::Tile tile) {
    k::linear::DecodeGroup<K,N,Down,4,2,true,Mixed>(e.table,tile,e.scratch->perm,e.x,e.y,!Down);
  };
  for (int i=blockIdx.y;i<slots;i+=groups) {
    const auto tile=e.scratch->tiles[i];
    if (!tile.span || tile.span>4) break;
    run(tile);
  }
  for (int i=slots-1-blockIdx.y;i>=0;i-=groups) {
    const auto tile=e.scratch->tiles[i];
    if (tile.span<=4) break;
    for (int j=0;j<tile.span;j+=4) {
      const int count=min(4,tile.span-j);
      run({tile.expert,tile.first+j,count,count});
    }
  }
}

// A mixed expert layer can still have an ordinary Q6 output or
// Q5 shared projection. Keep the per-expert tag and specialize its neighbor.
constexpr int kMixedStandard=-1;
template<int Rows,bool Down,int Native>
__global__ void __launch_bounds__(k::linear::kNemoThreads) ExpertProjection(ExpertGrid e,Projection p,const float* x,
                                                                          int rows,int groups) {
  if (blockIdx.y<unsigned(groups)) {
    const int slots=(Rows>6 ? rows : Rows)*kTop;
    using namespace k::linear;
    constexpr bool mixed=Native==0 || Native==kMixedStandard;
    if constexpr (Rows>1) ExpertGroups<Down,mixed>(e,slots,groups);
    else if constexpr (Down) ExpertBody<kCold,4096,768,true,false,true,2,true,mixed>(e.table,e.ids,e.x,e.y,false,slots);
    else ExpertBody<kCold,768,4096,false,false,false,2,true,mixed>(e.table,e.ids,e.x,e.y,true,slots);
    return;
  }
  unsigned wave=((blockIdx.y-groups)*gridDim.x+blockIdx.x)*k::linear::kWaves+threadIdx.x/32;
  constexpr int bits=Native==kMixedStandard ? (Down ? 5 : 6) : Native;
  if constexpr (bits) LowRange<Rows,bits,true,true>(wave,p,x,rows);
  else ProjectWaves<Rows,true,true>(wave,p,x,rows);
}

template<bool Down>
inline void ProjectExperts(ExpertGrid e,Projection p,const float* x,int rows,bool mixed) {
  if (fitq2_nemo::IsRegisteredFitq2TableHandle(e.table)) {
    fitq2_nemo::TryLaunchFitq2NemoExpertStep(e.table, Down, e.ids, e.x, e.y, rows, kTop, nullptr);
    HIP_OK(k::g64::Project<true>(p.w, x, p.y, rows, false, rows > 6));
    return;
  }
  DecodeWidth(rows,[&]<int R>() {
    constexpr int waves=k::linear::kWaves, blocks=(Down ? kLatent : kInner)/(waves*2);
    const int extra=Waves<R>(p)/waves;
    if constexpr (R>1 && !Down)
      HIP_OK(k::GroupRoutes<true>(e.ids,rows*kTop,e.scratch->tiles,e.scratch->perm,e.scratch->ordinal,nullptr));
    const int groups=R==1 ? kTop : R<=4 ? R*kTop : (rows*kTop+3)/4;
    const dim3 grid(blocks,groups+(extra+blocks-1)/blocks);
    auto run=[&]<int F>() {
      ExpertProjection<R,Down,F><<<grid,k::linear::kNemoThreads>>>(e,p,x,rows,groups);
    };
    constexpr int usual=Down ? 5 : 6;
    if (mixed && p.w.bits==usual) run.template operator()<kMixedStandard>();
    else if (!mixed && p.w.bits==usual) run.template operator()<usual>();
    else if (!mixed && p.w.bits==4) run.template operator()<4>();
    else run.template operator()<0>();
  });
}

template<int Rows,int Bits,bool Packed>
__global__ void __launch_bounds__(k::linear::kNemoThreads) OutputPair(
    const float* x,Projection shared,const float* mixture,Projection up,int rows) {
  unsigned wave=blockIdx.x*k::linear::kWaves+threadIdx.x/32;
  if (!LowRange<Rows,Bits,true,false,Packed>(wave,shared,x,rows))
    Q8Range<Rows,false,true>(wave,up,mixture,rows);
}

template<int Bits>
inline void ProjectPair(const float* x,Projection shared,const float* mixture,Projection up,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    const int waves=shared.w.n/k::g64::kLowCols<Bits,R>+up.w.n/(R>4 ? 2 : 1);
    OutputPair<R,Bits,false><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(x,shared,mixture,up,rows);
  });
}

// One block owns every output of one MX group. W1 retains its per-wave
// reduction, then one wave per row applies the shared activation in LDS.
template<int Rows,int F>
__global__ void __launch_bounds__((1024/k::g64::kLowCols<F,Rows>)) DenseActivated(
    k::g64::Matrix w,const float* x,float* out,int rows) {
  __shared__ float tile[Rows*32];
  const unsigned first=blockIdx.x*32;
  const unsigned col=first+(threadIdx.x/32)*k::g64::kLowCols<F,Rows>;
  k::g64::LowDot<F,Rows,false,true>(w,x,tile,col,Rows<=6 ? Rows : rows,32,true,first);
  __syncthreads();
  const int t=threadIdx.x;
  if (t<(Rows<=6 ? Rows : rows)*32) {
    const int col=(t/32)*kDenseWidth+first+t%32;
    const auto bits=k::linear::InputValue<true>(tile,t,true);
    if constexpr (Rows>6) k::g64::StoreDecodeBits(reinterpret_cast<uint16_t*>(out),col,bits);
    else out[col]=k::format::Expand(bits);
  }
}

inline void DenseInput(k::g64::Matrix w,const float* x,float* out,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    if (!k::g64::LowVisit(w,[&]<int F>() {
      constexpr int threads=1024/k::g64::kLowCols<F,R>;
      DenseActivated<R,F><<<kDenseWidth/32,threads>>>(w,x,out,rows);
    })) throw std::runtime_error("invalid dense W1 format");
  });
}

// The first reader consumes three identical embedding streams. It has no
// previous update or shortcut. The three FMAs still round separately.
__global__ void EmbedWide(float* streams,const uint16_t* embedding,const int* ids,k::WideRead first,
                          uint16_t* packed=nullptr) {
  constexpr int threads=vector_ops::kNormThreads, cols=kWidth/threads;
  const int t=threadIdx.x, row=blockIdx.x;
  const auto* src=embedding+(ids ? ids[row]*kWidth : 0);
  __shared__ float factors[3];
  if (t<3) factors[t]=RoundBf(k::gdp_detail::sigmoid(first.logits[t]));
  __syncthreads();
  float x[cols],sum=0;
#pragma unroll
  for (int j=0;j<cols;++j) {
    const int col=t+j*threads;
    const float value=UnpackBf(src[col]);
    float mixed=0;
#pragma unroll
    for (int s=0;s<3;++s) {
      streams[(row*3+s)*kWidth+col]=value;
      mixed=fmaf(value,factors[s],mixed);
    }
    x[j]=RoundBf(mixed);
    sum=fmaf(x[j],x[j],sum);
  }
  const float inv=1.f/sqrtf(vector_ops::Sum(sum)/kWidth+k::gdp_detail::kEps);
#pragma unroll
  for (int j=0;j<cols;++j) {
    const int col=t+j*threads;
    const float v=RoundBf(x[j]*inv*UnpackBf(first.norm[col]));
    first.output[row*kWidth+col]=v;
    if (packed) k::g64::StoreDecodeBits(packed,row*kWidth+col,k::format::Bfloat(v));
  }
}

struct WideFinish {
  float* streams;
  k::WideRead first,second;
  k::WideFactors factors;
  unsigned* done;
  uint16_t* packed=nullptr;
  k::WideAblate ablate{};
};

// Wide GDP consumes a packed projection input and raw decay/beta input.
// Both come from the same BF16 boundary in the residual reader.
template<bool Routed,bool Two,bool Ablate=false>
__global__ void __launch_bounds__(256) WideGdp(WideFinish finish,k::WideWrite w) {
  k::gdp_detail::WideBody<Two,Routed,false,0,Ablate>(finish.streams,finish.first,finish.second,w,finish.factors,
    [=](int r,float* y,size_t i,float v) {
      y[i]=v;
      if (!r && finish.packed) k::g64::StoreDecodeBits(finish.packed,i,k::format::Bfloat(v));
    });
}

template<bool Routed=true>
inline void ProjectWide(const float* x,Projection shared,const float* mixture,Projection up,int rows,WideFinish finish) {
  DecodeWidth(rows,[&]<int R>() {
    constexpr bool packed=R>6;
    if (!k::g64::LowVisit(shared.w,[&]<int F>() {
      if constexpr (Routed) {
        constexpr int waves=kWidth/k::g64::kLowCols<F,R,packed>+kWidth/(R>4 ? 2 : 1);
        OutputPair<R,F,packed><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(x,shared,mixture,up,rows);
      } else if constexpr (packed) {
        constexpr int waves=kWidth/k::g64::kLowCols<F,R,true>;
        OutputPair<R,F,packed><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(x,shared,nullptr,{},rows);
      } else {
        constexpr int waves=kWidth/k::g64::kLowCols<F,R,false>;
        k::g64::LowDecode<F,R,true><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(shared.w,x,shared.y);
      }
    })) throw std::runtime_error("invalid dense W2 format");
    HIP_OK(hipGetLastError());
    if constexpr (!packed) finish.packed=nullptr;
    const k::WideWrite w{shared.y,up.y,nullptr,nullptr,finish.ablate};
    const bool abl = finish.ablate.rank > 0;
    if (finish.second.output) {
      if (abl) WideGdp<Routed,true,true><<<rows,256>>>(finish,w);
      else WideGdp<Routed,true,false><<<rows,256>>>(finish,w);
    } else {
      if (abl) WideGdp<Routed,false,true><<<rows,256>>>(finish,w);
      else WideGdp<Routed,false,false><<<rows,256>>>(finish,w);
    }
  });
}
}  // namespace crucible::nemochonk::gpu
