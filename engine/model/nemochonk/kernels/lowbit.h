// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "formats.h"

#include <cstddef>
#include <cstring>

#ifdef __HIPCC__
#define NEMO_LOW __host__ __device__ inline
#else
#define NEMO_LOW inline
#endif

// Layout of the packed low formats, shared by the device kernels, the direct
// importer and the host reference. A format code names the code width and the
// number of weights per scale:
//
//   code  bits  group  bytes per 32 weights          bits per weight
//   2     2     32     8 codes + 2 scale             2.5
//   3     3     32     12 codes + 2 scale            3.5
//   19    3     16     2 x (6 codes + 2 scale)       4.0
//   4..6  4..6  32     fitted formats of g32.h       4.5 to 6.5
//
// Codes are two's complement, first weight in the lowest bits. A scale is a
// signed BF16 and a weight is code * scale. Rows are tiled in groups of 32 so
// that one row of one column chunk fills whole cache lines:
//   2:  16 codes = one 32-bit word, chunk of 256 weights = 64 bytes.
//   3:  32 codes = three 32-bit words, chunk of 512 weights = 192 bytes
//       (256 weights = 96 bytes when K is not a multiple of 512, as K = 768).
//   19: 16 codes and their scale = one 64-bit word (codes in bits 0..47,
//       scale in bits 48..63), chunk of 128 weights = 64 bytes. No scale plane.
namespace crucible::nemochonk::kernels::lowbit {
inline constexpr int kQ2 = 2, kQ3 = 3, kQ3G16 = 19;

NEMO_LOW constexpr bool Valid(int f) { return (f >= 2 && f <= 6) || f == kQ3G16; }
NEMO_LOW constexpr int CodeBits(int f) { return f == kQ3G16 ? 3 : f; }
NEMO_LOW constexpr int Group(int f) { return f == kQ3G16 ? 16 : 32; }
NEMO_LOW constexpr int Chunk(int f, int k) { return f == kQ2 ? 256 : f == kQ3 ? (k % 512 ? 256 : 512) : 128; }

// Format code of a matrix with this code width and scale group. Zero if the
// pair has no packed low layout (for example Q8, or two bits per 16).
NEMO_LOW constexpr int Format(int bits, int group) {
  if (bits == 3 && group == 16) return kQ3G16;
  if (group != 0 && group != 32) return 0;
  return bits >= 2 && bits <= 6 ? bits : 0;
}

// Bytes of the code planes of `count` weights. For 19 this includes the scales.
NEMO_LOW constexpr size_t ValueBytes(int f, size_t count) {
  return f == kQ2 ? count / 4 : f == kQ3 ? count / 8 * 3 : f == kQ3G16 ? count / 2 : count / 8 * f;
}
NEMO_LOW constexpr size_t ScaleCount(int f, size_t count) { return f == kQ3G16 ? 0 : count / 32; }
// Bits read per weight, scales included.
NEMO_LOW constexpr double BitsPerWeight(int f) { return f == kQ3G16 ? 4.0 : CodeBits(f) + 0.5; }

// Tiled position of a weight, in weights. 4 to 6 and 19 keep LowOffset of g32.h.
NEMO_LOW constexpr unsigned Tile(int f, unsigned row, unsigned j, int k) {
  const unsigned c = Chunk(f, k);
  return (row & ~31u) * k + (j / c) * (32 * c) + (row & 31) * c + j % c;
}

// One-token products take any K that is a multiple of 256. The batch and
// prompt products keep the K values of the fitted formats (multiples of 512).
NEMO_LOW constexpr bool Shape(int f, int first, int rows, int n, int k) {
  return Valid(f) && n > 0 && k > 0 && n % 32 == 0 && k % 256 == 0 && first >= 0 && rows > 0 &&
         first % 32 == 0 && rows % 32 == 0 && first + rows <= n && size_t(n) * k <= 0x7fffffffu;
}

NEMO_LOW constexpr bool FiniteScale(uint16_t s) { return (s & 0x7f80) != 0x7f80; }

namespace detail {
inline uint64_t Get(const uint8_t* p, int bytes) {
  uint64_t v = 0;
  std::memcpy(&v, p, bytes);
  return v;
}
inline void Put(uint8_t* p, uint64_t v, int bytes) { std::memcpy(p, &v, bytes); }
}  // namespace detail

// Host import: write GSQ codes and scales in the packed layout with no new
// fit. `codes` holds rows x k signed codes, row-major. `scales` holds one BF16
// per group of Group(f) weights in the same order. `values` and `plane`
// address the complete n x k matrix (plane is unused for 19); rows
// first..first+rows-1 are written and no other byte is touched. Returns false
// on a bad shape, a code outside the format or a nonfinite scale.
inline bool Pack(int f, const int8_t* codes, const uint16_t* scales, int first, int rows, int n, int k,
                 uint8_t* values, uint16_t* plane) {
  if (!Shape(f, first, rows, n, k) || !codes || !scales || !values || (f != kQ3G16 && !plane)) return false;
  const int bits = CodeBits(f), low = -(1 << (bits - 1)), high = (1 << (bits - 1)) - 1, group = Group(f);
  const unsigned mask = (1u << bits) - 1;
  const bool wide = f == 5 || f == 6;  // The fitted wide formats pack eight codes per 64-bit word.
  for (int r = 0; r < rows; ++r) {
    const unsigned row = first + r;
    const int8_t* c = codes + size_t(r) * k;
    const uint16_t* s = scales + size_t(r) * (k / group);
    for (int j = 0; j < k; ++j)
      if (c[j] < low || c[j] > high) return false;
    for (int g = 0; g < k / group; ++g)
      if (!FiniteScale(s[g])) return false;
    if (f != kQ3G16) std::memcpy(plane + size_t(row) * (k / 32), s, size_t(k / 32) * 2);
    for (int j = 0; j < k; j += 16) {
      const unsigned at = Tile(f, row, j, k);
      uint64_t word[2] = {0, 0};
      for (int t = 0; t < 16; ++t) {
        const uint64_t v = unsigned(c[j + t]) & mask;
        if (wide) word[t / 8] |= v << ((t & 7) * bits);
        else word[0] |= v << (t * bits);
      }
      if (f == kQ2) detail::Put(values + at / 16 * 4, word[0], 4);
      else if (f == kQ3) detail::Put(values + at / 32 * 12 + (j / 16 & 1) * 6, word[0], 6);
      else if (f == kQ3G16) detail::Put(values + at / 16 * 8, word[0] | uint64_t(s[j / 16]) << 48, 8);
      else if (f == 4) detail::Put(values + at / 16 * 8, word[0], 8);
      else {
        uint8_t* extra = values + size_t(n) * k / 2;
        for (int h = 0; h < 2; ++h) {
          detail::Put(values + (at / 8 + h) * 4, word[h], 4);
          detail::Put(extra + (at / 8 + h) * (bits - 4), word[h] >> 32, bits - 4);
        }
      }
    }
  }
  return true;
}

// Host reference: recover the signed codes and the BF16 scale of each group
// from the packed layout. The outputs have the shapes that Pack takes.
inline bool Unpack(int f, const uint8_t* values, const uint16_t* plane, int first, int rows, int n, int k,
                   int8_t* codes, uint16_t* scales) {
  if (!Shape(f, first, rows, n, k) || !codes || !scales || !values || (f != kQ3G16 && !plane)) return false;
  const int bits = CodeBits(f), group = Group(f);
  const unsigned mask = (1u << bits) - 1, sign = 1u << (bits - 1);
  const bool wide = f == 5 || f == 6;
  for (int r = 0; r < rows; ++r) {
    const unsigned row = first + r;
    int8_t* c = codes + size_t(r) * k;
    uint16_t* s = scales + size_t(r) * (k / group);
    if (f != kQ3G16) std::memcpy(s, plane + size_t(row) * (k / 32), size_t(k / 32) * 2);
    for (int j = 0; j < k; j += 16) {
      const unsigned at = Tile(f, row, j, k);
      uint64_t word[2] = {0, 0};
      if (f == kQ2) word[0] = detail::Get(values + at / 16 * 4, 4);
      else if (f == kQ3) word[0] = detail::Get(values + at / 32 * 12 + (j / 16 & 1) * 6, 6);
      else if (f == kQ3G16) {
        word[0] = detail::Get(values + at / 16 * 8, 8);
        s[j / 16] = uint16_t(word[0] >> 48);
      } else if (f == 4) word[0] = detail::Get(values + at / 16 * 8, 8);
      else {
        const uint8_t* extra = values + size_t(n) * k / 2;
        for (int h = 0; h < 2; ++h)
          word[h] = detail::Get(values + (at / 8 + h) * 4, 4) |
                    detail::Get(extra + (at / 8 + h) * (bits - 4), bits - 4) << 32;
      }
      for (int t = 0; t < 16; ++t) {
        const unsigned v = unsigned(wide ? word[t / 8] >> ((t & 7) * bits) : word[0] >> (t * bits)) & mask;
        c[j + t] = int8_t(int(v ^ sign) - int(sign));
      }
    }
  }
  return true;
}
}  // namespace crucible::nemochonk::kernels::lowbit
#undef NEMO_LOW
