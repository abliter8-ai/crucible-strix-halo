# abliter8-ai Build & Overlay Notes — NemoChonk GSQ-RCO (`v0.49.0`)

Branch: `abliter8/gsq-rco-v049` (based on upstream tag `v0.49.0`).
Companion repo & weights: [abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO) · [Hugging Face](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO).

## What This Branch Adds (13 modified files, +520 / -154; 7 new engine headers)

- **GSQ-RCO dense overlay loader (`overlay.h`, `weights.h`, `g32.h`, `g64.h`):** Enabled via `IP575_GSQ_DIR=/path/to/c4`.
- **Hot-128 low-bit (`Q3`/`Q2`) routed expert loader & kernels (`hot_loader.h`, `hot_device.h`, `lowbit.h`):** Enabled via `IP575_HOT_DIR=/path/to/w4-full`.
- **Generic MTP draft overlay loader (`draft_loader.h`):** Loads 17-tensor BF16 or 18-tensor (with FP32 router bias) speculative drafter overlays via `IP575_DRAFT_OVERLAY`.
- **Act-PCA head screening (`kernels/act_head.h`, `kernels/act_radix.inc`).**
- **Rollout capture & qualification harnesses (`ip575/`):** `rollout.cc`, `panel.cc`, `fq_fixture.h`, and `test_hot.hip`.

## Verified Pre-Depth-5 Results (`C4` + `r3b`, AMD Strix Halo `gfx1151`)

- **`orig_prose` (`n=256`, `C=1`, `T=0`, `spec=5`, 3-run mean):** **`106.79` tok/s** lookup off / **`108.67` tok/s** `--lookup 7` (`1.781 GB/token`, `3.036 tok/pass`) vs stock control `99.41 / 102.71`.
- **Cold 8K / 512-output `C=1..8` (`120/120` complete, `0` errors / evictions):** `C=1 77.28`, `C=2 104.31` all-decode (`65.66` full window / `42.17` stream), `C=4 135.60` all-decode (`62.88` / `23.90`), `C=8` **`162.02` all-decode** (`61.60` / `13.11`).

## Build (ROCm `gfx1151`)

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_ARCH=gfx1151 -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build build --target ip575_panel crucible_nemochonk_rollout
```

*Depth-5 trained drafter overlays and the Wave 4 packed-lookup low-bit kernel optimisation will land on this branch once live GPU benchmarks complete.*
