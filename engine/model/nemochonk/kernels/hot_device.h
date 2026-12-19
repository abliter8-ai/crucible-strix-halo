// Expert code planes are tiled as in lowbit.h. Only values use tagged addresses.
#pragma once
#include "lowbit.h"

namespace crucible::nemochonk::kernels::linear {
struct HotPlane {
  const uint8_t* src;
  unsigned bits;
  __device__ __forceinline__ explicit HotPlane(const uint8_t* weight)
      : src(reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(weight)&~uintptr_t(3))),
        bits(unsigned(reinterpret_cast<uintptr_t>(weight)&3)) {}

  template<int K>
  __device__ __forceinline__ unsigned Eight(unsigned row,unsigned col) const {
    // All reads stay inside the 32-code group. In Q3 the four octets
    // start at bit 0, 24, 48 and 72 of three consecutive words.
    if (bits==2) {
      const unsigned i=lowbit::Tile(2,row,col,K)/8;
      return reinterpret_cast<const uint16_t*>(src)[i];
    }
    const unsigned i=lowbit::Tile(3,row,col,K)/32;
    const auto* w=reinterpret_cast<const uint32_t*>(src)+i*3;
    switch ((col>>3)&3) {
      case 0: return w[0];
      case 1: return (w[0]>>24)|(w[1]<<8);
      case 2: return (w[1]>>16)|(w[2]<<16);
      default: return w[2]>>8;
    }
  }

  __device__ __forceinline__ int Code(unsigned word, int i) const {
    const int shift=bits==2 ? 2 : 3;
    return int(word << (32-shift*(i+1))) >> (32-shift);
  }

  template<int K>
  __device__ __forceinline__ void ReadGroup(int at,const uint8_t* scale,U32x4 (&out)[4]) const {
    const auto s=format::Expand(reinterpret_cast<const uint16_t*>(scale)[at/32]);
#pragma unroll
    for (int p=0;p<4;++p) {
      const unsigned word=Eight<K>(at/K,at%K+p*8);
      uint16_t v[8];
#pragma unroll
      for (int j=0;j<8;++j) v[j]=format::Bfloat(float(Code(word,j))*s);
      out[p]=__builtin_bit_cast(U32x4,v);
    }
  }
};
}  // namespace crucible::nemochonk::kernels::linear
