# abliter8-ai Build & Overlay Notes — NemoChonk GSQ-RCO (`v0.50.0`)

Branch: `abliter8/gsq-rco-v050` (based on upstream tag `v0.50.0`; previous `v0.49.0` branch kept at `abliter8/gsq-rco-v049`).
Companion repo & weights: [abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO) · [HF Crucible Overlays](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc) · [HF Collection](https://huggingface.co/collections/abliter8-ai/abliter8-ai-nanochonk-95b-a7b-gsq-rco).

## What This Branch Adds (13 modified files, +520 / -154; 7 new engine headers)

- **GSQ-RCO dense overlay loader (`overlay.h`, `weights.h`, `g32.h`, `g64.h`):** Enabled via `IP575_GSQ_DIR=/path/to/c4`.
- **Hot-128 low-bit (`Q3`/`Q2`) routed expert loader & kernels (`hot_loader.h`, `hot_device.h`, `lowbit.h`):** Enabled via `IP575_HOT_DIR=/path/to/w4-full`.
- **Generic MTP draft overlay loader (`draft_loader.h`):** Loads 17-tensor BF16 or 18-tensor (with FP32 router bias) speculative drafter overlays via `IP575_DRAFT_OVERLAY`.
- **Rollout capture & qualification harnesses (`ip575/`):** `rollout.cc`, `panel.cc`, `fq_fixture.h`, and `test_hot.hip`.

All additions on this branch are clean Apache-2.0 (the experimental `Act-PCA` / `act_radix.inc` screening code derived from AGPL-3.0 `fastasfuck` has been removed).

## Verified Results (AMD Strix Halo `gfx1151`)

- **Recommended for serving — `C4` + calibrated Depth-5 drafter (`c4-mtp-d5-s125`, `1.25×` `mtp_norm.weight`):** Fastest **and** highest quality on Strix Halo (native `MXFP4` routed experts untouched).
  - **59-prompt panel (`spec=5` + lookup):** **`100.07` tok/s** (**`2.831` tok/pass**, `28.29` ms/pass, **`1.898` GB/token**, `472/472` zero disagreements) — beats `r3b` (`99.99` tok/s) at every depth (`0, 3, 4, 5, 5+lookup`).
  - **`orig_prose` (`n=256`, `C=1`, `T=0`, `spec=5`, 3-run mean):** `106.00` tok/s lookup off / **`108.74` tok/s** `--lookup 7` (`3.110 tok/pass`, `1.781 GB/token`) vs `r3b` `106.80 / 108.69` and stock control `99.41 / 102.71`.
- **`C4` + `r3b` — Cold 8K / 512-output `C=1..8` (`120/120` complete, `0` errors / evictions):** `C=1 77.28`, `C=2 104.31` all-decode (`65.66` full window / `42.17` stream), `C=4 135.60` all-decode (`62.88` / `23.90`), `C=8` **`162.02` all-decode** (`61.60` / `13.11`).
- **Wave 4 static per-expert hot-dispatch (`engine/model/nemochonk/kernels/decode.h`):**
  - Removes mixed-format dispatch overhead inside the inner expert loop so native MXFP4 routes pay zero penalty.
  - **59-prompt panel (`W4` + `r3b`):** **`85.17 → 96.69` tok/s (`+13.54%`)**, `32.54 → 28.66` ms/pass (`−3.88` ms, `95.8%` of gap recovered), faster on `59/59` prompts, token-ID SHA-identical (`15,104/15,104`).
  - **`W4-opt` + `r3b` — Cold 8K / 512-output `C=1..8` (`96/96` complete, `0` errors / loops / evictions):** `C=1 76.97`, `C=2 102.15` all-decode (`62.60` full window / `41.40` stream), `C=4 132.19` all-decode (`59.67` / `22.83`), `C=8` **`156.92` all-decode** (`58.19` / `12.48`).
- **Experimental (research) — `Wave 4` + calibrated Depth-5 drafter (`w4-mtp-d5-s135`, `1.35×` `mtp_norm.weight`):** Sub-4-bit dequant overhead leaves `Wave 4` slightly slower than `C4` on Strix Halo; published for kernel/quant research.
  - **59-prompt panel:** **`97.52` tok/s** (`+0.85%` vs `r3b` `96.69`, `+14.5%` vs unoptimised `85.17`), **`2.859` tok/pass**, `29.32` ms/pass, `59/59` exact parity.

## Included Upstream Fix

- **Multi-turn NemoChonk KV prefix caching (`rust/crucible-server/src/cli/native_tokenizer.rs`):** Now included directly in upstream `v0.50.0` (originated in [jaedync/crucible-strix-halo#173](https://github.com/jaedync/crucible-strix-halo/pull/173), credit: `@Cheblan`). Fixes `cache_prefix_tokens` (strips trailing empty `[THINK][/THINK]` pair omitted from history) and enables `shared_prefix_tokens` (matches first `[INST]` token id `3`).

## Build (ROCm `gfx1151`)

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_ARCH=gfx1151 -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build build --target ip575_panel crucible_nemochonk_rollout
```
