# Crucible

Crucible is a native C++/HIP and Rust inference engine for AMD Strix Halo (`gfx1151`). Version `v0.59.1` accelerates [Hy4.1-flash](docs/HY4_FLASH_DESIGN.md) prefill and batched decode.

## abliter8 `Hy4.1-flash` FITQ 2.0 (`3.05 bpw`) Fork (`feat/hy4flash-fitq2-v0591`)

This branch adds native `gfx1151` Wave32 **FITQ 2.0** kernels and a 100% RAM-resident `int4_group128` Engram reader to Crucible `v0.59.1` (`303` compiled HSACO kernels, `88` FITQ 2.0 kernels, **`0` register spills**, `9/9` CTest pass, `3/3` exact plain-vs-DFly2-LC greedy parity, Vision `"Red"`, strict tool calling, and `35/40` = `87.5%` frozen 16K `4×10` quality on [`abliter8-ai/Hy4.1-flash-FITQ2-3.05bpw`](https://huggingface.co/abliter8-ai/Hy4.1-flash-FITQ2-3.05bpw)).

### How it compares against stock Crucible EXL3 and `abliter8-ai/warpgrid` (128 GB Strix Halo)

| Setup (AMD Radeon 8060S, 128 GB UMA) | Cold Boot | Cold Prefill (`2K–4K`) | Cold Prefill (`30K–32K`) | Plain Decode (`c=1` / `c=4`) | Drafted Decode (`c=1` / `c=4`) | 4×10 Quality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock Crucible `v0.59.1` (`EXL3 4.0 bpw` + NVMe Engram, release target) | — | 705.6 tok/s | 643.8 tok/s | 16.5 / 50.3 tok/s | — / 65.2 tok/s *(code)* | — |
| Stock Crucible (`Honkware EXL3 4.10 bpw` + BF16 DFly2-LC + BF16 NVMe Engram, 3 live turns) | — | 498.8–620.4 tok/s | — | — | **22.8 / 34.4 / 40.2 tok/s** *(solo)* | — |
| **This branch: abliter8 Crucible `v0.59.1` (`FITQ 2.0 3.05 bpw` + RAM INT4 Engram)** | **53 s** | **909.8–913.9 tok/s** | **866.2 tok/s** | **20.8–21.0 / 58.8 tok/s** | **42.0 / 75.9 tok/s** *(code, think off)* · `31.0 / 52.8` *(think on)* | **35/40 (`87.5%`)** |
| [`abliter8-ai/warpgrid`](https://github.com/abliter8-ai/warpgrid) (`FITQ 2.0 3.05 bpw` + RAM INT4 Engram, auto 4K chunk) | **41–44 s** | **1,006.0 tok/s** | **958.4 tok/s** (`882` @ 120K) | **23.0 / 60.9–62.5 tok/s** | **41.8–46.4 / 78.0 tok/s** *(code, think off)* · `24.9–33.0 / 60.5` *(temp 0.6, think on)* | **37/40 (`92.5%`)** |

**Why our `3.05 bpw` FITQ 2.0 build outperforms stock Crucible EXL3 on 128 GB Strix Halo:**

1. **Prefill jumps +47% to +83% in Crucible alone (`910–914` vs `499–620 tok/s`):** Moving from `4.10` to `3.05 bpw` cuts main weight traffic across the 256 GB/s LPDDR5X bus by ~26–34%, and dequantising FITQ 2.0 tiles directly in Wave32 registers avoids extra FP32 round-trips. Keeping the `33 GB` INT4 Engram tables resident in unified RAM also removes SSD sensitivity on slower drives, though we have not yet run a controlled RAM-vs-NVMe Engram A/B on identical weights.
2. **Higher worst-case decode floor (`21.0` plain vs `16.5 tok/s` plain):** In the independent 3-turn stock Crucible EXL3 4.10 bpw run (`14.0 s @ 40.2 tok/s`, `48.2 s @ 34.4 tok/s`, `90.7 s @ 22.8 tok/s`), lower draft acceptance on the hardest 90-second turn pulled drafted decode down to `22.8 tok/s`. Cutting weight bits from `4.10` to `3.05 bpw` lifts the **undrafted** floor by `+27%` in Crucible (`21.0 tok/s`) and `+39%` in WarpGrid (`23.0 tok/s`), keeping slow/hard turns faster and lifting 4-stream drafted coding to **`75.9 tok/s`** (`+16.4%` vs stock Crucible EXL3).
3. **The honest trade-off:** EXL3 `4.10 bpw` + BF16 NVMe Engram retains more weight bits per parameter and frees up ~33 GB of RAM for desktop apps (on a fast NVMe SSD, Crucible's background prefetch and 254 MB row cache hide most Engram lookup latency during decode anyway). On a dedicated 128 GB Strix Halo, FITQ 2.0 `3.05 bpw` + RAM INT4 Engram still leaves `~25 GiB` free alongside `4 × 262K` FP8 KV and wins on prompt reading and multi-stream throughput (isolated BF16-vs-INT4 Engram recall and RAM-vs-NVMe deltas have not yet been ablated).

---

| Model | Pack (bold = measured; default unless noted) | 16K prefill | 1 stream (T=0 / Normal T)<br>real-world use (tok/s) | Copy (T=0)\*<br>benchmaxxed to compare (tok/s) | Multi-stream (T=0 / Normal T)<br>aggregate tok/s |
|---|---|---:|---:|---:|---:|
| **[NemoChonk Nano (Mistral 5 Nano)](docs/models/nemochonk.md)**<br>MTP-5/3 · `v0.58.2` | **`full-k54`** + lossless native prefill (vision)<br>96 to 128 GB · 1M ctx | **3,472** | **91.6 / 84.9** | **135.8**<br>`--lookup 7` | **205.9 / 191.1**<br>8 streams |
| **[Qwen 4 35B](docs/models/qwen4.md)**<br>MTP-7 · `v0.58.2` | EXL3 **`4.08 HQ`**, `4.5`, `5.05 bpw`<br>64 to 128 GB · 1M ctx | **4,673** | **126.2 / 117.9** | **365.4**<br>`--lookup 7` | **513.4 / 467.7**<br>16 streams |
| **[Qwen 3.8 Flash Next](docs/models/flash-next.md)**<br>MTP-7 · `v0.58.2` | EXL3 `3.05`, **`4.05`**, `4.18 bpw`<br>96 to 128 GB · 524K ctx | **2,367** | **81.2 / 77.7** | **196.6**<br>`--lookup 7` | **177.3 / 170.7**<br>8 streams |
| **[GLM 5.3 Flash](docs/models/glm5.md)**<br>MTP-3 · `v0.58.2` | EXL3 `2.60 bpw` (default `glm5`), **`91 GB` (`2.32 bpw`, `glm5-91g`)** (vision)<br>128 GB · 1M ctx | **762** | **30.7 / 29.9** | **63.6**<br>`--lookup 7` | **48.7 / 47.4**<br>4 streams |
| **[DeepSeek V4.1 Flash](docs/models/deepseek.md)**<br>DSpark 5 · `v0.58.2` | EXL3 `1.68`, **`1.60`**, `1.55 bpw` (vision)<br>128 GB + 189 GiB NVMe · 1M ctx | **1,136** | **36.3 / 27.7** | **59.3**<br>`--lookup 7` | **84.0 / 72.7**<br>8 streams |

*\* Copy on `v0.58.2`. See [Inkling-2-Mini](docs/models/inkling2.md), [Muse-Glimmer-1.5-30B](docs/models/muse-glimmer.md) and [Benchmarks](docs/BENCHMARKS.md).*

## Install and serve

**Prebuilt release (recommended)** into `~/crucible` (SHA-256 verified). It downloads no model and lists the models that fit your machine:

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

**Choose, serve and update** in the install folder. The first `serve` downloads the model:

```sh
./crucible models
./crucible serve nemochonk   # 64 GB machine: ./crucible serve qwen4
./crucible update
```

**Build from source** on system ROCm 10.2 (~9 minutes for all plugins):

<!-- results:start clone -->
```sh
git clone --branch v0.59.1 https://github.com/jaedync/crucible-strix-halo.git
cd crucible-strix-halo
./crucible setup
```
<!-- results:end clone -->

[Setup](docs/QUICKSTART.md) · [Build](docs/BUILD.md) · [Service](docs/QUICKSTART.md#run-as-a-service) · [Docker](docs/DOCKER.md) · [Clients](docs/OPENAI_CLIENTS.md) · [Updates](docs/UPDATES.md)

## What you need

- **Hardware:** AMD Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`). Use 64 to 128 GB as shown above.
- **OS:** Linux x86_64 (`GLIBC >= 2.36`).
- **ROCm:** Builds use system ROCm 10.2. Releases can install it (`./crucible setup --private-runtime yes`).
- **GPU memory:** Two kernel parameters expose unified memory to the GPU ([setup steps](docs/QUICKSTART.md#gpu-memory-kernel-parameters)).
- **Disk:** 16 to 125 GB per model or 305 GiB for DeepSeek on NVMe. Reserve up to 200 GiB for KV cache.

## Greedy vs sampled

Greedy decoding (`T=0`) selects the most likely token at each step.
Normal T uses each model's vendor sampling preset.
Cold 16K prefill uses real non-repeating Crucible source code with cache bypass (`cached=0`).
Multi-stream rates report aggregate decode throughput across active streams.
See [Benchmarks](docs/BENCHMARKS.md) for prompts, sampling presets, power, and GPU clocks.

## Benchmarks

### Unified five-family sweep

<!-- results:start sweep -->
<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-c1-dark.svg"><img src="docs/img/sweep-decode-c1-light.svg" width="412" alt="Grouped bar chart: Single-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=1) 91.6 greedy / 84.9 sampled; Qwen4-35B (C=1) 126.2 greedy / 117.9 sampled; Flash-Next (C=1) 81.2 greedy / 77.7 sampled; GLM-5.3 (C=1) 30.7 greedy / 29.9 sampled; DeepSeek-V4.1 (C=1) 36.3 greedy / 27.7 sampled. v0.58.2, Dec 25, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-batch-dark.svg"><img src="docs/img/sweep-decode-batch-light.svg" width="412" alt="Grouped bar chart: Multi-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=8) 205.9 greedy / 191.1 sampled; Qwen4-35B (C=16) 513.4 greedy / 467.7 sampled; Flash-Next (C=8) 177.3 greedy / 170.7 sampled; GLM-5.3 (C=4) 48.7 greedy / 47.4 sampled; DeepSeek-V4.1 (C=8) 84.0 greedy / 72.7 sampled. v0.58.2, Dec 25, 2026."></picture>
</p>

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-prefill-16k-dark.svg"><img src="docs/img/sweep-prefill-16k-light.svg" width="412" alt="Bar chart: Cold 16K prefill throughput across five model families, in tokens per second: NemoChonk full-k54 3,472; Qwen4-35B 4.08 4,673; Flash-Next 4.05 2,367; GLM-5.3 91 GB 762; DeepSeek-V4.1 1.60 1,136. v0.58.2, Dec 25, 2026."></picture>
</p>

<sub>As of v0.58.2 (Dec 25, 2026): Radeon 8060S, ROCm 10.2, performance profile.</sub>
<!-- results:end sweep -->

Charts follow the 1 to 5 table order above.

[Chart data](docs/results.json) · [Benchmarks](docs/BENCHMARKS.md) · [Long context](docs/LONG_CONTEXT.md) · [History](docs/HISTORY.md) · [Rivals](docs/RIVALS.md)

`./crucible models` lists the repository, disk size and memory class of each model.

## Features

- Rust `crucible` server loads C++20 ROCm/HIP EXL3 and native MXFP4 plugins (`libcrucible_*.so`) in-process.
- Exact speculative decoding (MTP, DSpark, and DFlash2) verified by the target model ([Qwen4 limits](docs/QWEN4.md#batch-exactness)).
- Unified dynamic GPU KV pool with prefix sharing, LIFO pause and resume, SSD spill, and `/v1/crucible/kv-pool`.
- OpenAI Chat, OpenAI Responses (including Codex `namespace` tools), and Anthropic Messages APIs with vision, `--lora`, and up to 16 streams.
- [Kiln](https://github.com/jaedync/crucible-kiln): multi-model gateway and dashboard.

## Prime and abliterated modes

- **Prime mode (`<model>-prime`):** Built in and enabled by default on NemoChonk, Qwen 4 35B, and Flash Next, with no extra download. It widens active MoE experts during thinking and applies verified phase sampling, then returns to native routing for answers ([per-model guide](docs/PRIME.md)).
- **Abliterated mode (`--ablate <file>`):** Opt in and off by default. Pass a sidecar file to enable it. One process serves stock `<model>` and `<model>-ablit` (or `<model>-prime-ablit`) with isolated prefix caches ([sidecars and setup](docs/ABLITERATED.md)).

## Read more

- [NemoChonk](docs/models/nemochonk.md), [Qwen 4](docs/models/qwen4.md), [GLM 5.3](docs/models/glm5.md), [Why Crucible](docs/WHY_CRUCIBLE.md), [Architecture](docs/ARCHITECTURE.md), [Server](docs/SERVER.md), and [all documents](docs/README.md).
- [Changelog](CHANGELOG.md): changes and known limits for each release.
- [Security](SECURITY.md) and [remote access](docs/REMOTE_ACCESS.md). The server listens on `127.0.0.1` without TLS or a key; public binds require a key (`./crucible api-key`).
- [Updates](docs/UPDATES.md): update with `./crucible update` (`--check` reads GitHub only; automatic rollback on failure).

This is research software for one GPU architecture.

## Licenses

The engine uses Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
NemoChonk uses Mistral 5 Open-Weight. Qwen 4, Inkling, and Muse-Glimmer use Apache-2.0.
Flash Next uses Qwen Community 1.0. GLM 5.3 and DeepSeek use MIT. Hy4.1-flash uses Tencent HY.
See [model licenses](docs/THIRD_PARTY.md#model-weights). No weights are included.
