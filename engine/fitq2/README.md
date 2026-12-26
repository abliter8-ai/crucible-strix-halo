# Crucible `engine/fitq2` — Rank-1 FITQ 2.0 Linear & MoE Module (`gfx1151`)

`engine/fitq2` is Crucible's Rank-1 linear and grouped-MoE execution module for GPTQModel /
Morrowmake FITQ 2.0 checkpoints (`16` codes: `fq0p5..fq6` + `plain8`), engineered specifically for
AMD RDNA 3.5 (`gfx1151`, Radeon 8060S on Strix Halo, Wave32, 32 MiB MALL, 64 KiB LDS/CU).

## Why `fitq2` Resolves `engine/exl3`'s `128 KiB > 64 KiB` LDS Blocker

`engine/exl3/README.md` documents that 4-column `16x16` trellis lookup tables require `128 KiB`
of shared memory, exceeding `gfx1151`'s `64 KiB` LDS ceiling and forcing `exl3` to compute a slow
per-step LCG inside the inner loop. FITQ 2.0 replaces LCG/LUT codebooks with pure register-resident
`V=4` / `V=8` / `V=16` multiplier-shift SWAR decode (`fitq2_swar.h`, `__builtin_amdgcn_alignbit`),
consuming **`0` bytes of LDS** across both decode GEMV (`M=1..4`) and prefill/verify WMMA (`M >= 16`).

## `gfx1151` Silicon Optimizations

1. **32 MiB MALL Cache Preservation (`SLC=1` / `cachepolicy = 4`):**
   Streaming `.trellis` / `plain8` weight words (`21–36 GiB` across NemoChonk's 28+1 MoE layers)
   are loaded via `__builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, 4)` (`rsrc` word3
   `0x31004000`, `cachepolicy = 4` / `SLC=1` non-temporal hint), while rotated activations `x_rot`
   are read with `cachepolicy = 0`. Streaming MoE weights never evict hot rotated activations from
   Strix Halo's 32 MiB Infinity Cache / MALL (`~900 GB/s` across all 10 active experts per token).
2. **Bit-Exact `0x6400` `v_perm_b32` `u8x4 -> centered f16x2` Unpack (`A16` WMMA & GEMV):**
   Because IEEE-754 binary16 `0x6400 == 1024.0` places any `u8` (`0..255`) directly into the low 8
   mantissa bits with unit step `1.0`, `__builtin_amdgcn_perm(0x64006400u, q_u8x4, 0x05010500u)`
   and `0x05030502u` form two exact `f16x2` pairs `(1024.0 + q)` in 2 VALU instructions with zero
   scalar int-to-float conversions. Subtracting the integer floor `1024 + (centre_x2 >> 1)` first
   brings magnitudes into `[-128, +255]` (where FP16 ULP `<= 0.125`), and a second packed `f16x2`
   add of `-0.5 * (centre_x2 & 1)` yields **100% bit-exact** centered `f16x2` `(q - centre)` for all
   16 FITQ 2.0 codes (both integer and half-integer centres).
3. **Zero-LDS 6-VALU Wave32 DPP + `v_permlanex16_b32` Reductions:**
   GEMV inner reductions and `A8` dynamic per-128-block `amax` / `sum_a` reductions use four
   `v_add_f32_dpp` / `v_max_f32_dpp` steps (`quad_perm:[1,0,3,2]`, `quad_perm:[2,3,0,1]`,
   `row_half_mirror`, `row_mirror`) followed by `v_permlanex16_b32` (`0` bytes LDS, `0`
   `ds_bpermute` crossbar stalls).
4. **Equal-Throughput Dual `A16` & `A8` Paths + Zero-Transpose Wave32 WMMA:**
   On `gfx1151`, `v_wmma_f32_16x16x16_f16` and `v_wmma_i32_16x16x16_iu8` run at equal throughput
   (`1024` ops/clk/CU). Because FITQ 2.0 in-tile order `p = 16*f + k_local` stores all 16
   consecutive input channels of output column `f` contiguously, lane `lane & 15` decodes its exact
   16-element WMMA `B` fragment directly in registers (`0` LDS transpose bytes, `0` wave barriers):
   - **`A16` (`Fitq2Mode::kA16`, default on `gfx1151`):** `M=1..4` `v_dot2_f32_f16` GEMV and
     `M >= 16` `v_wmma_f32_16x16x16_f16` WMMA (zero dynamic `A8` activation quantization pass).
   - **`A8` (`Fitq2Mode::kA8`):** `M=1..4` `__builtin_amdgcn_sudot4` (`v_dot4_i32_iu8`) GEMV and
     `M >= 16` `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` WMMA (`a_signed=true, b_signed=false`),
     with exact integer centre correction `(2 * acc - centre_x2 * sum_a) * (0.5f * sx)`.
   - Both paths apply `unit * fitq_srow[n]` in FP32 **before** the 128-wide DPP output
     Walsh-Hadamard transform (`Wht128`) and final `* (1 / sqrt(128)) * svh[n]` sign flip.

## Module Layout

- `fitq2_safetensors.h` — Bounded sharded safetensors validator, loader, tile repacker, and
  NemoChonk HF-to-Megatron stem mapper (supports both GPTQModel EXL3-FITQ 2.0 `.trellis`/`.fitq`/
  `.fitq_srow`/`.suh`/`.svh` and standalone FITQ 2.0 `fitq_manifest.json` `.streams`/`.s_row`).
- `kernels/fitq2_gemv.h` — `M=1..4` `A16` (`0x6400` + `fdot2`) and `A8` (`sudot4`) Wave32 GEMV
  kernels + 128-wide DPP input/output RHT transforms (`gfx1151` + CUDA + portable C++20 host).
- `kernels/fitq2_wmma.h` — `M >= 16` `A16` (`wmma_f32_16x16x16_f16_w32`) and `A8`
  (`wmma_i32_16x16x16_iu8_w32`) zero-LDS Wave32 WMMA kernels (`gfx1151` + CUDA + host).
- `fitq2.h` — Public Rank-1 linear & grouped-MoE interface (`Fitq2MatrixView`, `Fitq2ExpertGroupView`,
  `LaunchFitq2Linear`, `LaunchFitq2MoeExperts`).
- `fitq2_kernels_tu.hip` — Standalone no-RDC modular HIP translation unit (`MODULAR_BUILD=1`,
  `0` symbol collisions under `tools/check_modular_hsaco.py`).
- `nemochonk_fitq2_bridge.h` — Seamless `engine/model/nemochonk/` bridge keeping `28 + 1` layers ×
  `512` routed experts compressed in UMA (`~36.4 GiB` at `3.15 bpw`, `~21.5 GiB` at `1.90 bpw`)
  while preserving `mtp-s125-bf16-overlay.safetensors`, `abliteration_edit.safetensors`, and
  `kittyCart` FFI.
