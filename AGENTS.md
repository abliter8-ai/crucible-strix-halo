# AGENTS.md — abliter8-ai/crucible-strix-halo

Guidance for coding and benchmarking agents working in this fork of [`jaedync/crucible-strix-halo`](https://github.com/jaedync/crucible-strix-halo).

## Active abliter8 branches

- `feat/hy4flash-fitq2-v0591` (base `v0.59.1`): Native `gfx1151` Wave32 FITQ 2.0 + RAM-resident `int4_group128` Engram + DFly2-LC for `Hy4.1-flash` (`303` kernels / `88` FITQ2 / `0` spills, `9/9` CTest).
- `feat/fitq2-gfx1151` (base `v0.50.0`): Pure FITQ 2.0 `OutMode=1` Wave32 kernels for `Mistral5-Nemochonk-Nano` (`3.15bpw` and `1.90bpw`).
- `abliter8/gsq-rco-v050` (default, base `v0.50.0`): GSQ-RCO `C4` dense overlay, Wave 4 hot-expert kernels, rollout harness ([BUILD-ABLITER8.md](./BUILD-ABLITER8.md)).
- `feat/kittycart-v2` (base `v0.50.0`): Native Rust FFI `kittyCart v2.3` plugin (`--features kittycart`).

## Verification gates before committing

1. `python3 tools/layout.py` must exit `0` after any file/header change.
2. `tools/check_modular_hsaco.py build/lib/libcrucible_*.so` must report `0` duplicate `__global__` symbols.
3. Inspect HSACO ELF notes (`llvm-readelf --notes`): every compiled kernel must have **0 register spills** (`priv == 0`, `vgpr_spill == 0`).
4. Run `ctest --test-dir build --output-on-failure` and `cargo test` for modified crates.
5. Never commit secrets, personal paths, or internal fleet addresses; run `gitleaks protect --staged --no-banner`.

## Model and runtime work

A successful load is the baseline. Match the exact device, workload, required features, input length, reply reserve and concurrency to the engine and weight format. Count shared memory once. Check revisions, hashes, tokenizer, draft heads and licence terms before downloading.

- Reproduce benchmark controls for comparisons. For normal use, verify the release card’s sampling, stopping rules, chat template and actual server behaviour. Keep supported tools, reasoning, audio and vision available. Test each through the intended interface.
- Evaluate credible hardware-specific engines alongside general runtimes. Separate engine gains from changes in quantisation. If a kernel is missing, identify the operation, shape, type, dispatch and build target. Check flags, drivers and upstream patches. When in scope, build or tune it, verify dispatch and compare correctness and speed to a reference.
- Inspect cache and recurrent state layout. Reserve working buffers, other requests and headroom. Test Q8 or FP8 cache against a reference where viable. Separate allocated capacity, actual input and tested recall. A short launch test sets no context ceiling.
- For mixtures of experts, measure routing during prompt processing and generation before fixing placement. Check how many fit, transfers, hit rates, stalls and contention. Consider CPU, GPU and NPU splits including their transfer costs.
- Compare plain decoding with supported multi-token prediction (MTP) and compatible draft heads such as DFlash or DSpark. Inspect the checkpoint, conversion and tokenizer first. Record acceptance, output agreement, memory and end-to-end speed.
- Repeat close results. Retest the best combination with required features together. Report time to first token, prompt and generation rates separately, peak memory, useful context and quality. For concurrent users, include queueing and latency per user alongside aggregate throughput.
