# engine/fitq2/kernels: charter

Rank 1 (format/kernels). Zero-LDS Wave32 device primitives and GEMV/WMMA kernels
for FITQ 2.0 (`fq0p5..fq6` and `plain8`) on `gfx1151`.

## Contents

- `fitq2_types.h` — Shared POD tile layout enums and `__host__ __device__` FP16/BF16 converters.
- `fitq2_gemv.h` — `M=1..4` `A16` (`0x6400` + `fdot2`) and `A8` (`sudot4`) Wave32 GEMV
  kernels, SLC=1 buffer loads, and 128-wide DPP Walsh-Hadamard transforms.
- `fitq2_wmma.h` — `M >= 16` `A16` (`wmma_f32_16x16x16_f16_w32`) and `A8`
  (`wmma_i32_16x16x16_iu8_w32`) zero-LDS Wave32 WMMA kernels.

## Allowed includes

- Headers inside `engine/fitq2/kernels/`, `engine/gfx1151/`, and the leaves (`../fitq2_swar.h`).
- Never host safetensors parsing, `model/`, `runtime/`, `serve/`, or `cli/`.
