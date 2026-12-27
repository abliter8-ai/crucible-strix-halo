// SPDX-License-Identifier: Apache-2.0
// Kernel-safe FITQ 2.0 POD types and FP16/BF16 IEEE-754 bit helpers (`engine/fitq2/kernels/fitq2_types.h`).
#pragma once

#include <cstdint>
#include <cstring>

#include "../fitq2_swar.h"

namespace crucible::fitq2_rt {

enum class Fitq2TileOrder : int32_t {
  kInputMajor = 0,   // GPTQModel / FITQ2 disk order: [K/16, N/16, words_u32] (or U8 [N, K] for plain8)
  kOutputMajor = 1,  // Crucible column-streaming order: [N/16, K/16, words_u32] (all 16 codes incl. plain8)
};

enum class Fitq2ContainerKind : int32_t {
  kNone = 0,
  kExl3Fitq2 = 1,      // GPTQModel EXL3-FITQ 2.0: <stem>.{trellis,suh,svh,fitq,fitq_srow}
  kManifestFitq2 = 2,  // Canonical FITQ 2.0: fitq_manifest.json + <stem>.{streams|q,s_row,out_signs} + signs
};

FITQ2_MHD float Fp16BitsToF32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  out = fitq2::bits_to_f32(bits);
  return out;
}

FITQ2_MHD uint16_t F32ToFp16Bits(float x) noexcept {
  uint32_t bits = 0;
  #if defined(__HIP_DEVICE_COMPILE__)
  bits = __builtin_bit_cast(uint32_t, x);
#else
  std::memcpy(&bits, &x, sizeof(uint32_t));
#endif
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;
  if (((bits >> 23) & 0xFFu) == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t half_bit = 1u << (shift - 1u);
    uint32_t hmant = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    if (rem > half_bit || (rem == half_bit && (hmant & 1u))) ++hmant;
    return static_cast<uint16_t>(sign | hmant);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFu);  // Clamp finite overflow to max normal FP16 (65504.0).
  }
  uint32_t hmant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
    ++hmant;
    if (hmant == 0x0400u) {
      hmant = 0;
      if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
      return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hmant);
}

FITQ2_MHD uint16_t F32ToBf16Bits(float x) noexcept {
  uint32_t bits = 0;
  #if defined(__HIP_DEVICE_COMPILE__)
  bits = __builtin_bit_cast(uint32_t, x);
#else
  std::memcpy(&bits, &x, sizeof(uint32_t));
#endif
  if (((bits >> 23) & 0xFFu) == 0xFFu) {
    return static_cast<uint16_t>((bits >> 16) | ((bits & 0x7FFFFFu) ? 0x0040u : 0u));
  }
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

FITQ2_MHD float Bf16BitsToF32(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  out = fitq2::bits_to_f32(bits);
  return out;
}

}  // namespace crucible::fitq2_rt
