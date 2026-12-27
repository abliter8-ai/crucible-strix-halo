**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![Crucible abliter8-ai fork for AMD Strix Halo ROCm, featuring native FITQ 2.0 kernels, GSQ-RCO overlays, and kittyCart memory.](./docs/abliter8/hero.png)

# Crucible (abliter8-ai fork)

Run compressed **FITQ 2.0** models (**Hy4.1-flash 185B** with RAM-resident INT4 Engram and **NemoChonk Nano 95B**), **GSQ-RCO** dense overlays, and native **kittyCart v2.3** knowledge cartridges on **AMD Strix Halo (Radeon 8060S, `gfx1151`)** — built on [`jaedync/crucible-strix-halo`](https://github.com/jaedync/crucible-strix-halo) with **zero GPU register spills**.

Our additions currently live across focused feature branches (`feat/hy4flash-fitq2-v0591` on upstream `v0.59.1`, plus `feat/fitq2-gfx1151`, `abliter8/gsq-rco-v050`, and `feat/kittycart-v2` on `v0.50.0`) rather than a single merged binary. Keeping `Hy4.1-flash` (`83.58 GiB`) resident requires a **128 GB** Strix Halo; smaller 64 GB machines fit `NemoChonk` FITQ 2.0 (`32–48 GB`) or upstream EXL3 models.

This is the [abliter8-ai](https://github.com/abliter8-ai) fork of [jaedync/crucible-strix-halo](https://github.com/jaedync/crucible-strix-halo). If you only need stock upstream models and our calibrated `s125` MTP draft overlay (`--draft-overlay`, merged upstream in [PR #177](https://github.com/jaedync/crucible-strix-halo/pull/177) / `v0.51.2+`), track upstream directly. Use this fork when you want **native FITQ 2.0**, **RAM-resident INT4 Engram**, **GSQ-RCO `C4` / Wave 4 overlays**, or **native `kittyCart v2.3` memory cartridges**.

## What this fork adds (branch map)

| Branch | Base | Key abliter8 additions | Target models / quants |
| --- | --- | --- | --- |
| [`feat/hy4flash-fitq2-v0591`](https://github.com/abliter8-ai/crucible-strix-halo/tree/feat/hy4flash-fitq2-v0591) | `v0.59.1` | Native `gfx1151` Wave32 FITQ 2.0 kernels (`303` kernels / `88` FITQ2 / `0` spills), RAM-resident `int4_group128` Engram reader, `64×32` pipelined SWA Flash w/ fused `o_proj` FWHT, single-pass 32-head sparse attention, DFly2-LC, 27-layer ViT | [`Hy4.1-flash-FITQ2-3.05bpw`](https://huggingface.co/abliter8-ai/Hy4.1-flash-FITQ2-3.05bpw) (`83.58 GiB`, 128 GB Halo) |
| [`feat/fitq2-gfx1151`](https://github.com/abliter8-ai/crucible-strix-halo/tree/feat/fitq2-gfx1151) | `v0.50.0` | Pure FITQ 2.0 Wave32 (`OutMode=1`) dense & MoE kernels + NemoChonk loader; clean prebuilt `crucible-gfx1151.tar.gz` + `.so` in HF repos | [`Nemochonk-Nano-FITQ2-3.15bpw-CRUCIBLE`](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-CRUCIBLE) (`47.5 GB`) · [`1.9bpw-CRUCIBLE`](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-CRUCIBLE) (`32.4 GB`) |
| [`abliter8/gsq-rco-v050`](https://github.com/abliter8-ai/crucible-strix-halo/tree/abliter8/gsq-rco-v050) *(default)* | `v0.50.0` | GSQ-RCO `C4` dense overlay loader, generic MTP draft overlay loader (merged upstream `#177`), experimental `Wave 4` low-bit hot-expert kernels, rollout harness ([BUILD-ABLITER8.md](./BUILD-ABLITER8.md)) | [`Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc`](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc) (`C4` + `s125` MTP-5) |
| [`feat/kittycart-v2`](https://github.com/abliter8-ai/crucible-strix-halo/tree/feat/kittycart-v2) | `v0.50.0` | Native Rust FFI `kittyCart v2.3` plugin (`--features kittycart`): split-turn prefix caching, scoped private overlays (`project:*`/`user:*`), `model_id` receipts | NemoChonk & Crucible server lanes (`+37.5 pp` `strat_40`, `98.3%` warm-maps KV reuse) |

## Supported abliter8 models, quants and benchmarks (Strix Halo 128 GB)

All abliter8 runs below were measured on AMD Radeon 8060S (`gfx1151`, 128 GB UMA, Linux ROCm) with exact greedy parity verified (`3/3` plain-vs-drafted match). Upstream Crucible models (`NemoChonk 4.41 bpw`, `Qwen4-35B EXL3`, `Qwen 3.8 Flash-Next EXL3`, `GLM-5.3 EXL3`, `DeepSeek-V4.1 EXL3`, `Inkling-2-Mini`, `Muse-Glimmer-1.5`) remain supported per upstream [Benchmarks](./docs/BENCHMARKS.md).

| Model & Quant (abliter8 HF pack) | Size / Min RAM | Branch | Cold Boot | Cold Prefill | `B=1` Plain / Drafted | Multi-Stream Agg (`c=4..16`) | 16K `4×10` Quality | Capabilities / Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| [**Hy4.1-flash 185B · FITQ 2.0 3.05 bpw**](https://huggingface.co/abliter8-ai/Hy4.1-flash-FITQ2-3.05bpw) | `83.58 GiB` / 128 GB | `feat/hy4flash-fitq2-v0591` | **53 s** | **913.9** (2K) · **909.8** (4K) · **866.2** (32K) | `21.0` / **42.0** *(code, think off)* · `31.0` *(think on)* | `58.8` plain · **75.9** *(c=4 code)* · `52.8` *(c=4 think)* | **35/40 (`87.5%`)** | RAM INT4 Engram, DFly2-LC, Vision `"Red"`, `4/4` tools, `0` spills |
| [**NemoChonk Nano 95B · FITQ 2.0 3.15 bpw**](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-CRUCIBLE) | `47.52 GB` / 64–128 GB | `feat/fitq2-gfx1151` | **78 s** *(16×16K)* | **1,549.5** (8K) · **1,511.5** (32K) | `44.2` / **59.6–63.6** | `161.4` (B4) · `211.9` (B8) · **270.6** (B16) | **38/40 (`95.0%`)** | `15K & 32K NIAH PASS`, `10/10` MATH/MMLU/IFEval, `7.5%` harm / `0%` over-refusal |
| [**NemoChonk Nano 95B · FITQ 2.0 1.90 bpw**](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-CRUCIBLE) | `32.4 GB` / 64 GB | `feat/fitq2-gfx1151` | Clean | **1,653.1** (8K) | `47.9` / **61.5–70.4** | `175.3` (B4) · `230.7` (B8) · **288.2** (B16) | **35/40 (`87.5%`)** | `5.0%` harm / `0.0%` over-refusal / `0.0%` degen (`effective`, vs `100%` stock) |
| [**NemoChonk Nano 95B · GSQ-RCO `C4` + `s125`**](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc) | Overlay on MXFP4 / 96–128 GB | `abliter8/gsq-rco-v050` | Standard | — | **100.1** *(59-prompt panel)* · **108.7** *(prose + lookup)* | `135.6` (C4) · **162.0** (C8 cold 8K) | `472/472` parity | Native MXFP4 experts + C4 dense overlay + calibrated MTP-5 (`1.898 GB/tok`) |
| **NemoChonk + `kittyCart v2.3` (`hybrid-map`)** | `52.7 MiB` 10 packs | `feat/kittycart-v2` | `16.8 ms` open | `98.3%` warm-maps KV reuse | `4.74 ms` repeat TTFT | — | **`37/40` `strat_40` (`+37.5 pp`)** | Split-turn prefix contract, `0` cross-scope leaks, `4/4` plugin tests |

## How fast does it read prompts?

Cold uncached HTTP prompt reading (prefill) measured on the same 128 GB AMD Strix Halo (Radeon 8060S) across our two FITQ 2.0 branches and the upstream Crucible v0.59.1 EXL3-4.0bpw release reference. NemoChonk runs use 8K and 32K contexts; Hy4.1-flash runs use 2K, 4K, and 32K contexts with 100% RAM-resident INT4 Engram.

![NemoChonk FITQ 2.0 reached 1,653 tok/s at 1.9bpw and 1,550 tok/s at 3.15bpw; Hy4.1-flash FITQ 2.0 reached 914 tok/s (2K) and 866 tok/s (32K), ahead of stock Crucible EXL3 4.0bpw (706 tok/s).](./docs/abliter8/prefill.png)

| Model and quant | Cold prefill (tok/s) | Prompt depth | Branch |
| --- | --- | --- | --- |
| NemoChonk 95B · FITQ 2.0 1.90 bpw | 1653.1 | 8K | feat/fitq2-gfx1151 |
| NemoChonk 95B · FITQ 2.0 3.15 bpw (8K) | 1549.5 | 8K | feat/fitq2-gfx1151 |
| NemoChonk 95B · FITQ 2.0 3.15 bpw (32K) | 1511.5 | 32K | feat/fitq2-gfx1151 |
| Hy4.1-flash 185B · FITQ 2.0 3.05 bpw (2K) | 913.9 | 2K | feat/hy4flash-fitq2-v0591 |
| Hy4.1-flash 185B · FITQ 2.0 3.05 bpw (32K) | 866.2 | 32K | feat/hy4flash-fitq2-v0591 |
| Hy4.1-flash 185B · Stock EXL3 4.0 bpw (4K) | 705.6 | 4K | upstream v0.59.1 |

Our 3.05 bpw FITQ 2.0 pack and zero-spill kernels lift Hy4.1-flash prefill by +29% over stock Crucible EXL3 4.0bpw (and +47-83% over EXL3 4.10bpw), while NemoChonk FITQ 2.0 sustains >1,510 tok/s at 32K. [Tested Hy4.1-flash revision](https://github.com/abliter8-ai/crucible-strix-halo/tree/be84b0fd2ad262e734e159a8d1e3009ea16b8475)

## How fast does it write replies?

Compares single-user (c=1) greedy decoding with speculative drafting enabled (MTP + lookup on NemoChonk; DFly2-LC on Hy4.1-flash) against plain undrafted decoding on the exact same binaries on Radeon 8060S.

![Speculative drafting lifted solo speed to 67.2 tok/s on NemoChonk 1.9bpw, 63.6 tok/s on NemoChonk 3.15bpw, and 42.0 tok/s (non-thinking) / 31.0 tok/s (thinking) on Hy4.1-flash 3.05bpw.](./docs/abliter8/decode.png)

| Model and workload | With draft (tok/s) | Plain (tok/s) |
| --- | --- | --- |
| NemoChonk 95B · FITQ 2.0 1.90 bpw (code) | 67.2 | 47.9 |
| NemoChonk 95B · FITQ 2.0 3.15 bpw (code) | 63.6 | 44.2 |
| Hy4.1-flash 185B · FITQ 2.0 3.05 bpw (code, think off) | 42.0 | 21.0 |
| Hy4.1-flash 185B · FITQ 2.0 3.05 bpw (code, think on) | 31.0 | 21.0 |

All four FITQ 2.0 configurations pass 3/3 exact plain-vs-drafted greedy parity. Multi-stream throughput scales up to 288.2 tok/s (B=16) on NemoChonk 1.9bpw, 270.6 tok/s (B=16) on NemoChonk 3.15bpw, and 75.9 tok/s (c=4 code) on Hy4.1-flash 3.05bpw. [Tested Hy4.1-flash revision](https://github.com/abliter8-ai/crucible-strix-halo/tree/be84b0fd2ad262e734e159a8d1e3009ea16b8475)

### Comparator: `Hy4.1-flash` FITQ 2.0 vs stock Crucible EXL3 and `abliter8-ai/warpgrid`

| Setup (AMD Radeon 8060S, 128 GB UMA) | Cold Boot | Cold Prefill (`2K–4K`) | Cold Prefill (`30K–32K`) | Plain (`c=1` / `c=4`) | Drafted (`c=1` / `c=4`) | 4×10 Quality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Stock Crucible `v0.59.1`](https://github.com/jaedync/crucible-strix-halo/releases/tag/v0.59.1) (`EXL3 4.0 bpw` + NVMe Engram) | — | 705.6 tok/s | 643.8 tok/s | 16.5 / 50.3 tok/s | — / 65.2 tok/s *(code)* | — |
| Stock Crucible (`Honkware EXL3 4.10 bpw` + BF16 DFly2-LC + BF16 NVMe Engram, 3 live turns) | — | 498.8–620.4 tok/s | — | — | 22.8 / 34.4 / 40.2 tok/s *(solo)* | — |
| **abliter8 Crucible `v0.59.1` (`FITQ 2.0 3.05 bpw` + RAM INT4 Engram)** | **53 s** | **909.8–913.9 tok/s** | **866.2 tok/s** | **20.8–21.0 / 58.8 tok/s** | **42.0 / 75.9** *(code, think off)* · `31.0 / 52.8` *(think on)* | **35/40 (`87.5%`)** |
| [`abliter8-ai/warpgrid`](https://github.com/abliter8-ai/warpgrid) (`FITQ 2.0 3.05 bpw` + RAM INT4 Engram, auto 4K chunk) | **41–44 s** | **1,006.0 tok/s** | **958.4 tok/s** (`882` @ 120K) | **23.0 / 60.9–62.5 tok/s** | **41.8–46.4 / 78.0** *(greedy)* · `24.9–33.0 / 60.5` *(temp 0.6, think on)* | **37/40 (`92.5%`)** |

**Why our 3.05 bpw FITQ 2.0 build pulls ahead of stock Crucible EXL3 on 128 GB Strix Halo:**
- **Prefill jumps `+47%` to `+83%` in Crucible (`910–914` vs `499–620 tok/s`):** Moving from `4.10` to `3.05 bpw` cuts main weight traffic across the 256 GB/s LPDDR5X bus by ~26–34%, and our zero-spill Wave32 prefill kernels avoid extra FP32 round-trips. Keeping the `33 GB` INT4 Engram tables in RAM also removes SSD sensitivity on slower drives, though we have not yet run a controlled RAM-vs-NVMe Engram A/B on identical weights.
- **Higher worst-case decode floor (`21.0` vs `16.5 tok/s` plain):** On harder prompts with lower draft acceptance (such as the 90.7 s / 22.8 tok/s turn in the EXL3 4.10 comparator), moving fewer bits per weight raises the undrafted floor by `+27%` in Crucible (`+39%` in WarpGrid) and lifts `c=4` drafted coding to **`75.9 tok/s`** (`+16.4%` vs stock Crucible EXL3).
- **Honest trade-off:** EXL3 `4.10 bpw` + BF16 NVMe Engram keeps higher precision and frees up ~33 GB of RAM for desktop apps (on a fast NVMe SSD, Crucible's background prefetch and 254 MB row cache hide most Engram latency during decode anyway). On a dedicated 128 GB Strix Halo, `3.05 bpw` FITQ 2.0 + RAM INT4 Engram still leaves ~25 GiB free and retains `87.5–92.5%` on our 40-task suite (isolated BF16-vs-INT4 Engram recall and RAM-vs-NVMe deltas have not yet been ablated).

## Does answer quality hold up?

Frozen 4x10 quality suite (LiveCodeBench v6, MATH-500, MMLU-Pro STEM, IFEval + Tool calling) run with a 16,384-token budget on Radeon 8060S using feat/fitq2-gfx1151 (6e01f7e6). Companion packs on this fork scored 35/40 (87.5%) on both NemoChonk 1.9bpw and Hy4.1-flash 3.05bpw.

![NemoChonk 3.15bpw-CRUCIBLE scored 38 of 40 (95.0%): 10/10 on maths, STEM knowledge, and instructions/tools, and 8/10 on coding.](./docs/abliter8/tasks.png)

| Task | Passed |
| --- | --- |
| Maths (MATH-500) | 10 / 10 |
| Science and technical knowledge (MMLU-Pro STEM) | 10 / 10 |
| Following instructions and using tools (IFEval + Tool) | 10 / 10 |
| Coding (LiveCodeBench v6) | 8 / 10 |
| **Total** | **38 / 40** |

3.15bpw retains 95.0% overall accuracy alongside 15K and 32K Needle-in-a-Haystack pass. Dropping to 1.9bpw saves ~15 GB and boosts B=16 speed to 288 tok/s at a 7.5 pp quality trade-off (35/40). [Tested NemoChonk FITQ2 revision](https://github.com/abliter8-ai/crucible-strix-halo/tree/6e01f7e6f063f5c5ba5b0f73899c0fe8af82b044)

## Build and verify the `Hy4.1-flash` FITQ 2.0 kernels

Linux x86_64 with ROCm (`hipcc`), CMake 3.24+, Ninja, Rust/Cargo, and an AMD `gfx1151` GPU. Verifies modular layout, zero duplicate HSACO symbols, and all 9 CTest kernel suites without downloading model weights.

```sh
git clone -b feat/hy4flash-fitq2-v0591 https://github.com/abliter8-ai/crucible-strix-halo.git
cd crucible-strix-halo
python3 tools/layout.py
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_ARCH=gfx1151 -DMODULAR_BUILD=1
cmake --build build --target crucible_plugin_hy4flash -j 16
ctest --test-dir build -R hy4flash --output-on-failure
```

Expect `tools/layout.py` exit `0`, `9/9` CTest suites passing in under 2 seconds, and `303` unique HSACO kernels (`88` FITQ 2.0) with `0` register spills. [Check the source](https://github.com/abliter8-ai/crucible-strix-halo/tree/be84b0fd2ad262e734e159a8d1e3009ea16b8475)

For `NemoChonk` FITQ 2.0 (`feat/fitq2-gfx1151`), prebuilt `crucible-gfx1151.tar.gz`, `libcrucible_nemochonk_fedora44_gfx1151.so`, and `SHA256SUMS` are published directly inside both Hugging Face model repos. For GSQ-RCO `C4` and Wave 4 overlays (`abliter8/gsq-rco-v050`), see [BUILD-ABLITER8.md](./BUILD-ABLITER8.md).

## What we left on the table

**What useful capability or performance did we leave on the table, and what evidence justifies that choice?**

1. **Unmerged branches:** Keeping `Hy4.1-flash` FITQ 2.0 (`v0.59.1`), `NemoChonk` FITQ 2.0 (`v0.50.0`), `GSQ-RCO` (`v0.50.0`), and `kittyCart v2.3` (`v0.50.0`) on separate branches avoids risky cross-version rebases before upstream stabilises its modular plugin ABI, at the cost of checking out the matching branch per workload.
2. **Last 4–7% prefill gap on `Hy4.1-flash` vs `abliter8-ai/warpgrid`:** Our 10-round Crucible hill-climb closed prefill from `660` to `910–914 tok/s` (`+38%`, `0` spills) while keeping deterministic FP16 combine and `35/40` quality; the remaining 4–7% gap vs WarpGrid (`1,006 tok/s`) comes from Crucible's per-layer FP32 scratch layout vs WarpGrid's native BF16 activation pipeline.
3. **NemoChonk FITQ 2.0 `B=1` vs `speedy-ht4` / `C4`:** FITQ 2.0 saves `12–18 GB` over `50.3 GB` packs (vital on 64 GB Strix Halo SKUs) and scales past `270–288 tok/s` at `B=16`, while `C4 + s125` on MXFP4 remains faster for pure `B=1` latency (`100–109 tok/s`) on 128 GB machines.

## Help, upstream credits and licence

- Report fork issues on [abliter8-ai/crucible-strix-halo issues](https://github.com/abliter8-ai/crucible-strix-halo/issues) with your branch, commit SHA, ROCm version, memory size, exact command, and sanitised logs.
- Upstream engine credit: [jaedync/crucible-strix-halo](https://github.com/jaedync/crucible-strix-halo) (see [LICENSE](./LICENSE)). All abliter8-ai additions on these branches are Apache-2.0. Model weights carry their own licence terms on Hugging Face.
