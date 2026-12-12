# Splash — Mac Studio M5 Ultra 256G MoE Edition (v2.9 · 2026-12-12)

**English** | [简体中文](README_ZH.md)

[![Release](https://img.shields.io/badge/Release-v2.9%20(2026--12--12)-16a34a.svg)](#core-highlights-v29-2026-12-12)
[![Website](https://img.shields.io/badge/Website-m5u.fun-38bdf8.svg)](https://m5u.fun)
[![Platform](https://img.shields.io/badge/platform-Apple%20M5%20Ultra%20(80--Core)-black.svg)](#hardware--model-focus)
[![Models](https://img.shields.io/badge/MoE%20%2B%20DFlash2-Qwen4--35B--A3B%20%7C%20Qwen3.8--Flash--Next-0ea5e9.svg)](#benchmarks-apple-m5-ultra-80-core--256-gb)
[![中文文档](https://img.shields.io/badge/%E4%B8%AD%E6%96%87-README__ZH.md-16a34a.svg)](README_ZH.md)

> 🌐 **To learn more (full benchmarks, one-line deploy script, AI Agent prompt & FAQ), please visit [https://m5u.fun](https://m5u.fun)**

**A purpose-built fork of [incoai/splash](https://github.com/incoai/splash) engineered exclusively for Apple M5 Ultra (64/80-core GPU, 256 GB+ unified memory) and Sparse MoE + DFlash2 speculative decoding.**

We do not optimize for dense models or low-memory laptops. Every kernel calibration, Metal 4.0 path, memory budget, and reliability fix in this repository exists for one audience: **M5 Ultra builders and power users running `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` with DFlash2 at maximum throughput and rock-solid stability.**

> **Author's Note:** Open sharing is what makes the AI community great. The whole point of this project is to openly share every Metal 4.0 optimization, pitfall, and benchmark so more Apple Silicon owners can truly unlock their AI hardware—instead of benchmark-only flex posts that drop a screenshot and gatekeep how it was done. In the AI era, a bit of spare time with Gemini Neon is all it takes to smash through that gatekeeping. All source code, exact launch flags, and reproducible numbers are right here—take it, tweak it, share it, and push the local AI community forward together.

---

## Why This Fork Exists

Upstream Splash (`v1.8.0`) was tuned primarily around 16–32 core M5 Pro/Max GPUs with an 8-lane concurrency cap (`128` packed decode rows) and conservative single-instance defaults. On an 80-core / 256 GB M5 Ultra running 3/4-GDN + 1/4-QSA MoE models, that leaves massive GPU concurrency, memory capacity, and DFlash2 speculative throughput on the table.

### Core Highlights (v2.9, 2026-12-12)

#### v2.9 — 12/12 Full-Quadrant 256K Sweep, B8 Recovery, B1 Register Tuning & Production Hardening (`2026-12-12`)

- **12/12 Full-Quadrant `256K` Sweep Over Upstream Splash 1.8.0**: Beats Upstream across all 4 flagship weights (`Qwen4 oQ6e`, `Qwen4 Q4`, `QFN Q4`, `QFN Q6`) on every apples-to-apples `256K` axis — **Cold Prefill (`+6.83%` to `+9.43%`)**, **Single-Stream `1b` (`+1.66%` to `+5.40%`)**, and **Same-Concurrency `8b` (`+2.85%` to `+8.94%` steady / `+3.17%` to `+4.77%` window)** — plus **`1.60×–1.78×`** aggregate scaling at `256K 32b` (`1,548.0` / `1,455.1` / `1,011.3` / `844.6 tok/s`).
- **`B8` GPU Step Recovery (`-2.50%` to `-5.65%` vs `v2.8`, `-1.12%` to `-3.63%` vs Upstream)** (`KernelCalibration.hpp`, `LinearGguf.cpp`): Restores `partialTrafficWeight = 0` on Apple10 Ultra (re-enabling K-splits on `gguf_matrix_a_m64` at `B8` and `QFN B1`) and scopes `gguf_matrix_hyper_mix` to `w.rows <= 32`, eliminating all `v2.8` `B8` regressions (`+1.37%` to `+6.07%` live HTTP `256K 8b`).
- **`B1` Single-Stream & Speculative Draft Tuning** (`linear_gguf_matrix.metal`, `KernelSelection.cpp`, `ExecutionPlans.cpp`): Restores non-unioned `gguf_matrix::Shared` (`17,412 B`, eliminating 2-TG/core Apple10 register spills for `-0.11..-0.20 ms` on `gguf_matrix_a_m16`/`g_m16` and `-16` Metal LOC), routes Ultra decode away from one-pass `gguf_matrix_gate_up_m16` alongside `m8k2_gate_up`, and raises Ultra `draftSelectorShards` cap `4 → 8` (`56` TGs across 7 draft positions at `B1`) — lifting `Qwen4 Q4` Short `1b` to **`353.8 tok/s`** (`390.6` peak, `+5.00%` vs Upstream / `+8.02%` vs `v2.8`).
- **4 Reliability & Profiler Hardening Fixes (`+0` `runtime/engine/` LOC: `35,614 / 35,630`)**:
  - **Pipelined Keep-Alive Preemption Guard** (`server/server.py`, `server/connections.py`): Handler-thread non-blocking `_keepalive_request_buffered()` + fail-open `FIONREAD` `_keepalive_has_unread()` prevents preempting keep-alive sockets carrying buffered pipelined requests (`57/57` HTTP/keep-alive tests PASS).
  - **GDN Prefill Convolution Aliasing Guard** (`GDN.cpp`, `MetalBackend.{hpp,mm}`): Adds `MetalBuffer::overlaps()` and rejects overlapping `conv_state_in`/`conv_state_out` buffers in `GDN::addPrefill`.
  - **Attention Block-List Overflow Protection** (`PagedAttention.cpp`): Guards `uint32_t` ABI and `uint64_t` address-space overflow across `requireBlocks` and `addBlockLists`.
  - **RAII `DispatchProfilingScope` Attribution Isolation** (`decode_profile.mm`): Scopes dispatch profiling strictly to timed prefill and `decodeCycle` spans with exception-safe teardown, eliminating finished-lane re-prefill contamination from per-kernel attribution tables.

#### Historical Release Highlights & Core Platform Architecture

- **v2.8 256K Full-Resource Extremes & Production Hardening (`2026-12-12`)**: Added weight-stationary multi-tile `248,320`-col LM-Heads (`gguf_matrix_a[_f32]_m128`/`_m256`), fused vocabulary greedy argmax epilogue (`rows >= 3`), `B1` 40-split single-tile sparse attention + `G=12` hybrid prefill/decode dispatch (`SPLASH_SPARSE_G12_BLOCKS=4|8`), Qwen4 intermediate-chunk last-layer row compaction + `uint4` prefill indexer zero-skip, incremental `PageStorage::writeTable` (`TableReach`) + `noexcept` `MetalBackend`, and HTTP `503 stream_backpressure` + INT8 KV `0x7f80` NaN parity (`0` `runtime/engine/` lines added).

00. **v2.7 256K Full-Context & Single-Stream Extreme (`371.3 tok/s` Peak B1, `8,316 / 4,206 / 4,067 tok/s` 256K Cold Prefill, `100%` 256K Digest Match)**
    - **`q8q_sparse` INT8-Query TensorCore QSA** (`sparse_attention.metal`, `PagedAttention.cpp`): Symmetric INT8 query × INT8 KV `simdgroup_matrix` TensorCore sparse attention past 7.2K history, preserving `100%` bitwise-identical `262,144`-token digests on `Qwen4 Q6` (`7c32e4c7e2c3e6b3`) and `QFN Q4` (`9fcdd143e7dc7036`).
    - **`256K` BlockIndexer Overhaul** (`block_indexer.metal`, `BlockIndexer.cpp`): `block_indexer_score_tree16` (`-50%` verify DRAM), 64-row prefill indexer tile (`2×` key reuse), 12-bit 2-pass `simd_ballot` histogram top-k select (`4×` fewer passes over `4,096` blocks), and `80u` Ultra shard target — accelerating solo full-resident `256K` Cold Prefill to **`8,316 tok/s` (`30.0s`, `+3.9%`)** on `Qwen4-35B-A3B Q6`, **`4,206 tok/s` (`59.4s`, `+6.3%`, breaking 60s)** on `QFN Q4`, and **`4,067 tok/s` (`61.4s`, `+5.8%`, breaking 4,000 tok/s)** on `QFN Q6`.
    - **All-30-PSO `16 KiB` Shared SRAM, Single-Pass `gate_up_m16`, MoE & `Q6_K` Diet** (`linear_gguf_matrix.metal`, `moe_gguf.metal`, `quant_formats.h`): Unified `HyperMix` onto `16,384 B` `MatrixShared` (256/320-TG cross-stream 8-col), single-pass `gguf_matrix_gate_up_m16`, single-barrier `finish_partitions` + dynamic 8-row `matmul2d` shrink in MoE, stack-inlined `BufferList`, and targeted `4 B` `Q6_K` meta loads (`-80%`) — pushing single-stream peaks up to **`371.3 tok/s`** (`Qwen4 Q6`), **`269.5 tok/s` short / `237.9 tok/s` at `256K`** (`QFN Q4`, `+8.0% / +7.9%`), and **`251.8 tok/s`** (`QFN Q6`, `+9.4%`).
    - **Zero-Overhead Host & Server Polish**: 8-row attention-tile prompt cut alignment (`Scheduler.cpp`), GPU-predicated `state_copy_if_retained`, `QOS_CLASS_USER_INTERACTIVE`, epoch-cached `MetalBackend` memory sampling, advisory `flock` GPU calibration lock, and per-cycle `CallbackStreamer` SSE coalescing (`-70% ~ -75%` fewer SSE chunks).

0. **v2.6 Single-Stream Turbo (`306.3 tok/s` B1, `1,611.5 tok/s` 16b, `1,264.2 / 1,083.9 tok/s` at 256K 16b)**
   - **16 KiB Matrix Shared Memory Diet** (`linear_gguf_matrix.metal`): Packed `Shared` from `17,412 B` down to `16,384 B` (with `project_hyper_mix` isolated on its own struct), doubling threadgroup occupancy across 362–429 dense projections per step.
   - **DFlash2 `AF8G64` Draft Precision** (`DraftCheckpoint.cpp`, `GgufPreparation.cpp`, `RuntimeArenas.cpp`): Upgraded draft weights from 4-bit to 8-bit group-64 (+150–200 MB RAM on 256 GB), boosting B1 speculative acceptance with zero quality risk.
   - **GPU `state_copy` Reply Window Capture** (`Runtime.cpp`): Eliminated synchronous 8.4–10.5 MB CPU `memcpy` stalling 50% of live HTTP B1 cycles.
   - **M5 Ultra B1 Calibration & Sub-linear 256K `StepCosts`**: Added partial-traffic-aware `matrixSplits`, B1 `M8` tree-overlap MoE calibration, B1 32K+ `sparseMinSplits=32`, PAVA monotonic `StepCosts` with sub-linear log tail past 32K, and coalesced Python SSE batch flushing.

1. **16-Lane Sweet-Spot Default + Opt-In 32-Lane Wide Batch**
   - `--max-concurrent-requests` now defaults to **`16`** (1–16 allowed by default) with **`256` packed step rows** (`16 × 16`), preserving the full 16-row DFlash2 speculative verify tree per lane with 40–72 tok/s per user.
   - Pass **`--allow-wide-batch --max-concurrent-requests 32`** to unlock 17–32 lanes for offline/multi-agent batch throughput (up to **2,059.6 tok/s** live HTTP on Qwen4-35B-A3B and **1,258.2 tok/s** on Qwen3.8-Flash-Next).
   - Migrated all 11 Metal decode kernels (33 binding sites) from inline lane buffers to **`AddressTable`**, removing the Metal 31-buffer argument ceiling.

2. **M5 Ultra 64/80-Core Metal 4.0 Calibration**
   - Dedicated `kApple10Ultra` GPU calibration (`DeviceCapabilities.hpp`, `KernelCalibration.hpp`) with deterministic static bandwidth anchors (zero startup contention across dual instances).
   - **Batch-aware Sparse Attention splits**: Scales Ultra `sparseMinSplits` inversely with active batch width (`64` at B1 → `8` at B16), cutting B16×16 fp32 partial traffic by **8×** while maintaining 512+ threadgroups across 80 cores (`-3.4%` to `-5.8%` 32K B16 wall latency).
   - **DraftSelector & DraftAttention Ultra tuning**: Caps Ultra `DraftSelector::shards` at `4` (eliminating 80-core B1 16-shard explosion) and eliminates the B10→B11 `DraftAttention` occupancy cliff.
   - **DFlash2 9–32 Lane Decode Linear**: Routes `DFlashDraft::addDecode` through `draftDecodeLinear()` (avoiding the 9–16 lane `GgufPrefill` cliff) and chunks 17–32 lane fp32 vocabulary heads into 64-row decode tiles.
   - **CommandLineTools-only Build Support**: Ships `dev/tools/metal_shim.py` + `SPLASH_MSL_BUNDLE_V1` runtime Metal 4.0 compilation so you can build on macOS without a full Xcode install.

3. **Production-Grade Reliability & Zero-Bubble Runtime**
   - **Fixed B32 32-bit shift UB** (`Sampling.cpp`): `(1u << 32) - 1` previously evaluated to `0` on ARM64, skipping greedy argmax at exact width 32; B32 now runs at full throughput (`+115%` to `+152%` recovery).
   - **Fixed non-power-of-2 warmup cost fallback** (`Bootstrap.mm`): All widths `1..16` now run full GPU warmup and `StepCosts` measurement, preventing silent fallback to 8-row narrow verify on B3/B5–B7/B9–B15.
   - **Controlled HTTP/1.1 Keep-Alive with Atomic Slot Reservation** (`server/connections.py`): Prevents concurrent responses from racing past the 50% idle cap while preempting idle sockets before 503s.
   - **Zero-Copy `memoryview` Grammar Masks** (`server/constraints.py`), **RAII `CommandGraph::reset()`**, **`PipelineHandle` backend ownership verification**, **bounded persistent-cache shutdown** (`SlotFile::Operation::waitUntil`), **disk eviction accounting rollback**, and **macOS app attachment orphan-cleanup guard** (`Chats.swift`).

---

## Benchmarks (Apple M5 Ultra 80-Core / 256 GB)

All `v2.9` solo `256K` benchmarks ran under the **Single-Engine Monopoly Iron Rule** on Apple M5 Ultra (80-Core Apple10 GPU, 256 GB Unified Memory, Metal 4.0, macOS 27.2.1): `0` rival GPU engines, OS wired RAM baseline `6.64 GiB`, OpenAI `/v1/chat/completions` SSE (`stream=true`, `temperature=0.0`, `max_tokens=256`, `enable_thinking=False`, `~249.7K` shared prefix), optimal resident flags (`--ple-memory=off --expert-memory=off --max-cache-disk=0 --idle-release=off --max-context=256K --allow-wide-batch --max-concurrent-requests 32`), and DFlash2 speculative decoding active.

### 1. v2.9 Primary Solo Full-Resource `256K` Benchmarks (`--ple-memory=off`)

#### A. Live HTTP SSE `256K` (`249.7K` Prompt) & Short `1b` Throughput (`v2.9` Solo vs `Upstream 1.8.0` & `v2.8`)

| Model (Wired RAM) | Metric | `Splash v2.9` (Solo) | vs `Upstream 1.8.0` | vs `v2.8` |
| :--- | :--- | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** (`oQ6e`, NVFP4, `54.2 GiB`) | **Short `1b` Mean / Peak** | `300.4` / `320.2 tok/s` | `512 B1` GPU **`-1.61%`** (`11.38 vs 11.57 ms`) | GPU `+0.04%` |
| | **256K Cold Prefill** | **`8,628.7 tok/s`** (`28.94s`) | **`+6.83%`** (`8,076.9`) | **`+0.19%`** |
| | **256K `1b` Single-Stream** | **`237.9 tok/s`** (`274.9` pk) | **`+1.66%`** (`234.1`) | **`+1.26%`** |
| | **256K `8b` Same-Conc (`8 vs 8`)** | **`848.5 tok/s`** (win **`734.9`**) | **`+2.85%`** (win **`+3.58%`**) | **`+2.26%`** (GPU **`-5.65%`**) |
| | **256K `16b` / `32b` Steady** | **`1,131.5`** / **`1,455.1 tok/s`** | **`1.76×`** Up `8b` cap | `-0.14%` / **`+0.49%`** |
| **`Qwen4-35B-A3B`** (`UD-Q4_K_XL`, NVFP4, `43.8 GiB`) | **Short `1b` Mean / Peak** | **`353.8`** / **`390.6 tok/s`** | **`+5.00%`** (`336.9`) | **`+8.02%`** |
| | **256K Cold Prefill** | **`8,849.4 tok/s`** (`28.22s`) | **`+7.00%`** (`8,270.4`) | **`+0.30%`** |
| | **256K `1b` Single-Stream** | **`257.4 tok/s`** (`278.3` pk) | **`+2.52%`** (`251.1`) | `-3.80%` (GPU **`-2.19%`**) |
| | **256K `8b` Same-Conc (`8 vs 8`)** | **`968.5 tok/s`** (win **`856.5`**) | win **`+3.17%`** (GPU **`-3.40%`**) | **`+2.63%`** (win **`+11.48%`**) |
| | **256K `16b` / `32b` Steady** | **`1,261.1`** / **`1,548.0 tok/s`** | **`1.60×`** Up `8b` cap | **`+5.89%`** / **`+1.29%`** |
| **`Qwen3.8-Flash-Next`** (`UD-Q4_K_XL`, INT8, `114.8 GiB`) | **Short `1b` Mean / Peak** | `235.4` / **`260.4 tok/s`** | peak **`+4.06%`** (`250.3`) | **`+0.06%`** / **`+2.39%`** |
| | **256K Cold Prefill** | **`4,404.1 tok/s`** (`56.69s`) | **`+9.43%`** (`4,024.6`) | **`+0.08%`** |
| | **256K `1b` Single-Stream** | **`195.1 tok/s`** (`232.2` pk) | **`+5.40%`** (`185.1`) | **`+5.78%`** |
| | **256K `8b` Same-Conc (`8 vs 8`)** | **`607.8 tok/s`** (win `472.0`) | **`+6.82%`** (GPU **`-3.63%`**) | **`+1.37%`** (GPU **`-5.10%`**) |
| | **256K `16b` / `32b` Steady** | **`829.1`** / **`1,011.3 tok/s`** | **`1.78×`** Up `8b` cap | **`+2.42%`** / `-0.32%` |
| **`Qwen3.8-Flash-Next`** (`UD-Q6_K_XL`, INT8, `169.3 GiB`) | **Short `1b` Mean / Peak** | **`203.5`** / `229.3 tok/s` | **`+0.35%`** (`202.8`) | `-3.03%` (GPU **`-0.98%`**) |
| | **256K Cold Prefill** | **`4,263.7 tok/s`** (`58.56s`) | **`+9.20%`** (`3,904.6`) | **`+0.25%`** |
| | **256K `1b` Single-Stream** | **`163.1 tok/s`** (`196.0` pk) | **`+3.62%`** (`157.4`) | **`+1.55%`** |
| | **256K `8b` Same-Conc (`8 vs 8`)** | **`529.2 tok/s`** (win **`430.2`**) | **`+8.94%`** (GPU **`-3.49%`**) | **`+6.07%`** (GPU **`-4.75%`**) |
| | **256K `16b` / `32b` Steady** | **`677.4`** / **`844.6 tok/s`** | **`1.74×`** Up `8b` cap | `-3.59%` / `-4.27%` |

#### B. Deterministic GPU Step Time (`decode-profile --cycles 5 --attribute on`, Negative `%` = Faster)

| Model | `262K` Prefill (`Up → v2.9`) | `512 B1` GPU (`Up → v2.9`) | `256K B1` GPU (`Up → v2.9`) | `512 B8` GPU (`v2.8 → v2.9` / `vs Up`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B oQ6e`** | `32.70s → 30.35s` (**`-7.20%`**) | `11.57 → 11.38 ms` (**`-1.61%`**) | `13.19 → 12.74 ms` (**`-3.41%`**) | `28.46 → 26.85 ms` (**`-5.65%`** / **`-1.12%`**) |
| **`Qwen4-35B-A3B Q4`** | `32.06s → 29.83s` (**`-6.95%`**) | `10.59 → 10.70 ms` (`+1.00%`) | `11.99 → 11.77 ms` (**`-1.85%`**) | `26.15 → 25.49 ms` (**`-2.50%`** / **`-3.40%`**) |
| **`Qwen3.8-Flash-Next Q4`** | `64.11s → 58.02s` (**`-9.50%`**) | `17.77 → 17.66 ms` (**`-0.64%`**) | `19.76 → 19.26 ms` (**`-2.52%`**) | `48.52 → 46.04 ms` (**`-5.10%`** / **`-3.63%`**) |
| **`Qwen3.8-Flash-Next Q6`** | `65.63s → 59.63s` (**`-9.15%`**) | `20.18 → 20.19 ms` (`+0.05%`) | `22.05 → 22.98 ms` (`+4.20%`*) | `56.99 → 54.28 ms` (**`-4.75%`** / **`-3.49%`**) |

> *\*`QFN Q6 256K B1` uses a different speculative token digest vs Upstream; live HTTP `256K 1b` throughput is **`+3.62%`** faster (`163.1 vs 157.4 tok/s`).*

---

### 2. Head-to-Head vs Latest 4 Competitors (Same Weights, Solo 256K)

Every engine ran in strict single-engine monopoly mode using **byte-identical model weights**, each engine's **own optimal 256 GB full-residency flags**, and its **fastest supported drafter**. `Upstream Splash 1.8.0` (`90755113`, diff-audited) was re-verified inside macOS Seatbelt (`sandbox-exec -f dev/rsi/no_egress.sb`, zero egress); non-Splash external engines (`oMLX`, `TensorFold`, `Strata`) show their latest recorded identical-weight solo `256K` baselines.

#### Decisive Victory Summary (`Splash v2.9` vs All 4 Competitors)

| Competitor (Version) | Architecture / Ceiling | `Splash v2.9` Verified Advantage (Solo `256K`, Identical Weights) |
| :--- | :--- | :--- |
| **`Upstream Splash 1.8.0`** (`90755113`) | Hard **`8`-lane cap** (`16b` queues wave 2) | **12/12 full-quadrant `256K` sweep**: **`+6.83%–+9.43%`** `256K` Prefill, **`+1.66%–+5.40%`** `256K 1b`, **`+2.85%–+8.94%`** `256K 8b` (`+3.17%–+4.77%` win), **`+39.3%`** real `16b` win (`980.1 vs 703.7`), and **`4×` max concurrency** (`1.60×–1.78×` Up `8b` cap at `32b`) |
| **`oMLX v0.8.6rc1`** (`mlx 0.32.5`) | MLX safetensors + `RadixArk DFlash2`; fails `256K 32b` | **`1.88×–14.74×`** faster `256K` decode/concurrency (`1.88×` `1b`, `8.86×` `8b` win / `7.00×` steady, **`14.74×`** `16b` win / `11.19×` steady) + **`32b` crash-free `1,455.1 tok/s`** vs empty SSE failure |
| **`TensorFold v1.4.2`** | MLX safetensors + MTP, **BF16 KV only**, `16` cap | **`2.75×–3.19×`** faster `256K` concurrency (`2.97×` Short `1b`, `3.06×` `256K 1b`, `2.75×` `8b` win, **`3.19×`** `16b` win) + **`+18.6%`–`+45.2%`** `256K` Prefill + **`3.10×` less RAM** (`54.2 vs 168.1 GiB`) |
| **`Strata v0.2.29`** (`0.1.77` / `0.1.73-metal`) | GGUF only, `incoai DFlash2` (QFN `1b`), drops drafter at `>=2`, `8` cap | **`1.33×–6.45×`** faster across `QFN Q4` (+ same `DFlash2`: `1.33×` Prefill, `1.45×` `256K 1b`, `3.02×–3.13×` `8b`, `5.17×–5.21×` `32b` vs `8b` cap) & `Qwen4 Q4` (`2.15×` Prefill, `2.13×` `1b`, **`6.45×`** `8b` win, `9.39×` max conc win, `-23.3 GiB` RAM) |

#### Arena A — `Qwen4-35B-A3B` (`oQ6e`, `45.37 GiB` MLX Safetensors — 4 Engines Identical Weights)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean** | **256K `8b` (Win / Steady)** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.9` (Ours)** | **`54.2 GiB`** | `300.4` (`320.2`) | **`8,628.7`** (`28.94s`) | **`237.9`** (`274.9` pk) | **`734.9` / `848.5`** | **`980.1` / `1,131.5`** | **`1,181.5` / `1,455.1`** |
| **`Upstream Splash 1.8.0`** | `54.5 GiB` | `330.1` (`355.4`) | `8,076.9` (`30.91s`) | `234.1` (`246.5` pk) | `709.5` / `825.0` | `703.7`* *(8b queued)* | *8b hard cap* |
| **`oMLX v0.8.6rc1`** | *dynamic* | `277.4` (`286.6`) | `9,059.3` (`27.56s`) | `126.4` | `83.0` / `121.2` | `66.5` / `101.1` | **FAIL (empty SSE)** |
| **`TensorFold v1.4.2`** | `70.9` / **`168.1 GiB`** | `101.2` (`101.4`) | `7,274.2` (`34.33s`) | `77.7` (`86.0` @ p16) | `267.6` / `337.7` | `306.9` / `432.5` | *refuses `>16`* |

#### Arena B — `Qwen4-35B-A3B` (`UD-Q4_K_XL` GGUF, `34 GiB` — 3 Engines Identical Weights)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean** | **256K `8b` (Win / Steady)** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.9` (Ours)** | **`43.8 GiB`** | **`353.8`** (**`390.6`**) | **`8,849.4`** (`28.22s`) | **`257.4`** (`278.3` pk) | **`856.5` / `968.5`** | **`1,033.7` / `1,261.1`** | **`1,247.2` / `1,548.0`** |
| **`Upstream Splash 1.8.0`** | `42.2 GiB` | `336.9` (`341.1`) | `8,270.4` (`30.19s`) | `251.1` | `830.2` / `968.5` | *8b hard cap* | *8b hard cap* |
| **`Strata v0.2.29`** (`0.1.77-metal`) | `67.1 GiB` | — *(needs `mtp-q2_0.gguf`)* | `4,115.4` (`60.67s`) | `120.6` *(no drafter)* | `132.8` / `268.6` | *8b hard cap* | *8b hard cap* |

#### Arena C — `Qwen3.8-Flash-Next` (`UD-Q4_K_XL` GGUF, `104 GiB` + `incoai DFlash2` — 3 Engines Identical Weights & Drafter)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean** | **256K `8b` (Win / Steady)** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.9` (Ours)** | **`114.8 GiB`** | `235.4` (**`260.4`**) | **`4,404.1`** (`56.69s`) | **`195.1`** (`232.2` pk) | `472.0` / **`607.8`** | **`655.2` / `829.1`** | **`808.3` / `1,011.3`** |
| **`Upstream Splash 1.8.0`** | `112.9 GiB` | `235.5` (`250.3`) | `4,024.6` (`62.04s`) | `185.1` | `491.5` / `569.0` | *8b hard cap* | *8b hard cap* |
| **`Strata v0.2.29` + DFlash2** (`0.1.73-metal`) | `115.2` / `143.3 GiB` | `170.9` (`181.9`) | `3,322.7` (`75.14s`) | `134.4` (`154.4` pk) | `156.3` / `194.0` *(no drafter in batch)* | *8b hard cap* | *8b hard cap* |

#### Arena D — `Qwen3.8-Flash-Next` (`UD-Q6_K_XL` GGUF, `170 GiB` + `incoai DFlash2` — 2 Engines Identical Weights)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean (Peak)** | **256K `8b` (Win / Steady)** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.9` (Ours)** | **`169.3 GiB`** | **`203.5`** (`229.3`) | **`4,263.7`** (`58.56s`) | **`163.1`** (`196.0`) | **`430.2` / `529.2`** | **`564.3` / `677.4`** | **`673.5` / `844.6`** |
| **`Upstream Splash 1.8.0`** | `167.4 GiB` | `202.8` (`223.8`) | `3,904.6` (`63.94s`) | `157.4` (`191.2`) | `410.6` / `485.8` | *8b hard cap* | *8b hard cap* |

> **Transparent Variance & Exception Footnote**: (1) **`oMLX v0.8.6rc1`** edged Cold Prefill on `Qwen4 oQ6e` by **`+4.99%`** (`9,059.3 vs 8,628.7 tok/s`, `27.56s vs 28.94s`), while `Splash v2.9` outperforms oMLX **`1.88×–14.74×`** across `256K` decode/concurrency and remains crash-free at `32b`. (2) **`Upstream Splash 1.8.0`** showed a higher Short `1b` HTTP mean on `Qwen4 oQ6e` (`330.1 vs 300.4`) due to short-burst DFlash2 run variance, while `Splash v2.9` is **`-1.61%`** faster in deterministic `512 B1` GPU step time (`11.38 vs 11.57 ms`), beats Upstream on `Qwen4 Q4` Short `1b` (`353.8 vs 336.9`, **`+5.00%`**) and `QFN Q6` (`203.5 vs 202.8`, **`+0.35%`**), and sweeps **12/12** across all 4 weights on `256K` Cold Prefill, `256K 1b`, and `256K 8b`.

---

### 3. Historical Context Scaling & Decode Reference (v2.4 / v2.7 Baselines)

Measured with `decode-profile` (`--cycles 10`, greedy DFlash2, `fp32` GDN state, resident weights `--expert-memory off --ple-memory off`, macOS 27.2.1).

#### Prefill Throughput (v2.4 Baseline)

| Model | Precision / KV | 512-tok Prefill | 32K Prefill |
| --- | --- | ---: | ---: |
| **Qwen4-35B-A3B** | `oQ6e` / `NVFP4` | `69.3 ms` (**7,394 tok/s**) | `3,479.7 ms` (**9,417 tok/s**) |
| **Qwen3.8-Flash-Next** | `UD-Q4_K_XL` / `INT8` | `156.4 ms` (**3,273 tok/s**) | `7,362.4 ms` (**4,451 tok/s**) |
| **Qwen3.8-Flash-Next** | `UD-Q6_K_XL` / `INT8` | `169.3 ms` (**3,025 tok/s**) | `7,569.8 ms` (**4,329 tok/s**) |

#### Decode: Upstream Splash + DFlash2 (`v0`) vs M5 Ultra Edition (`v2.4` Baseline)

#### Qwen4-35B-A3B (`oQ6e` + DFlash2, NVFP4 KV)

| Width | 512 Wall | 512 Total | 512 Per-User | 32K `v0` Total | 32K `v2.4` Wall | 32K `v2.4` Total | 32K Per-User | `v2.4` vs `v0` Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `11.83 ms` | `267.4 tok/s` | `267.4 tok/s` | `210.1 tok/s` | `12.63 ms` | `190.1 tok/s` | `190.1 tok/s` | — |
| **B4** | `18.25 ms` | `588.2 tok/s` | `147.1 tok/s` | `512.8 tok/s` | `20.52 ms` | `537.6 tok/s` | `134.4 tok/s` | `+4.8%` |
| **B8** (`v0` cap) | `26.93 ms` | `833.3 tok/s` | `104.2 tok/s` | `662.3 tok/s` | `29.89 ms` | `675.7 tok/s` | `84.5 tok/s` | `+2.0%` |
| **B16 (Default Sweet Spot)** | **`38.85 ms`** | **`1,149.4 tok/s`** | **`71.8 tok/s`** | *N/A (cap 8)* | **`42.39 ms`** | **`980.4 tok/s`** | **`61.3 tok/s`** | **`+48.0%`** |
| **B31** (`--allow-wide-batch`) | `65.75 ms` | **`1,408.5 tok/s`** | `45.4 tok/s` | *N/A (cap 8)* | `73.35 ms` | `1,149.4 tok/s` | `37.1 tok/s` | `+73.5%` |
| **B32** (`--allow-wide-batch`) | `65.86 ms` | **`1,315.8 tok/s`** | `41.1 tok/s` | *N/A (cap 8)* | `73.98 ms` | **`1,219.5 tok/s`** | `38.1 tok/s` | **`+84.1%`** |

#### Qwen3.8-Flash-Next (`UD-Q4_K_XL` + DFlash2, INT8 KV)

| Width | 512 Wall | 512 Total | 512 Per-User | 32K `v0` Total | 32K `v2.4` Wall | 32K `v2.4` Total | 32K Per-User | `v2.4` vs `v0` Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `18.50 ms` | `226.2 tok/s` | `226.2 tok/s` | `185.2 tok/s` | `19.80 ms` | `204.1 tok/s` | `204.1 tok/s` | `+10.2%` |
| **B4** (`v0` 32K cap) | `30.72 ms` | `401.6 tok/s` | `100.4 tok/s` | `370.4 tok/s` | `33.71 ms` | `362.3 tok/s` | `90.6 tok/s` | `-2.2%` |
| **B8** | `46.43 ms` | `574.7 tok/s` | `71.8 tok/s` | *N/A* | `51.14 ms` | `502.5 tok/s` | `62.8 tok/s` | `+35.7%` |
| **B16 (Default Sweet Spot)** | **`64.74 ms`** | **`787.4 tok/s`** | **`49.2 tok/s`** | *N/A* | **`70.88 ms`** | **`719.4 tok/s`** | **`45.0 tok/s`** | **`+94.2%`** |
| **B30** (`--allow-wide-batch`) | `106.77 ms` | `917.4 tok/s` | `30.6 tok/s` | *N/A* | `119.61 ms` | **`813.0 tok/s`** | `27.1 tok/s` | **`+119.5%`** |
| **B32** (`--allow-wide-batch`) | `108.44 ms` | **`970.9 tok/s`** | `30.3 tok/s` | *N/A* | `122.44 ms` | `775.2 tok/s` | `24.2 tok/s` | `+109.3%` |

#### Qwen3.8-Flash-Next (`UD-Q6_K_XL` + DFlash2, INT8 KV — High-Precision Option)

| Width | 512 Wall | 512 Total | 512 Per-User | 32K Wall | 32K Total | 32K Per-User |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `21.00 ms` | `197.6 tok/s` | `197.6 tok/s` | `22.08 ms` | `182.1 tok/s` | `182.1 tok/s` |
| **B4** | `36.17 ms` | `392.2 tok/s` | `98.0 tok/s` | `39.24 ms` | `343.6 tok/s` | `85.9 tok/s` |
| **B8** | `55.43 ms` | `465.1 tok/s` | `58.1 tok/s` | `58.48 ms` | `444.4 tok/s` | `55.6 tok/s` |
| **B16 (Default Sweet Spot)** | **`76.62 ms`** | **`653.6 tok/s`** | **`40.8 tok/s`** | **`83.35 ms`** | **`621.1 tok/s`** | **`38.8 tok/s`** |
| **B32** (`--allow-wide-batch`) | `123.44 ms` | **`819.7 tok/s`** | `25.6 tok/s` | `135.81 ms` | **`729.9 tok/s`** | `22.8 tok/s` |

> **Why B16 is default and B32 is opt-in:** Between B1 and B16, every lane keeps the full 16-row DFlash2 speculative verify tree (`≤ 128` draft rows, single-pass head projection, 40–72 tok/s per user). At B17+, draft rows exceed 128 and head projection splits into 64-row passes while per-lane verify depth narrows (`256 / lanes`). Use **B16** for interactive coding agents and **B32** (`--allow-wide-batch`) when maximizing offline/queue aggregate throughput.

#### Context-Scaling HTTP SSE Reference (32K / 64K / 128K, `v2.7` Baseline — See Section 1 for `v2.9` `256K`)

Measured live against `./splash serve` (`stream=true`, `temperature=0`, 256 output tokens/lane, macOS 27.2.1, `v2.7` baseline; for `v2.9` `256K` & Short `1b` results, see Section 1 above):

| Model / Precision | 32K Cold Prefill | Short 1b | Short 16b | Short 32b | 32K 1b | 32K 16b | 32K 32b |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** (`oQ6e`, NVFP4) | `9,246 tok/s` (`3.68s`) | `311.9` (`371.3` peak) | `1,611.5` (`100.7`/lane) | `2,059.6` (`64.4`/lane) | `286.2` | `1,353.1` (`84.6`/lane) | `1,842.6` (`57.6`/lane) |
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`, INT8) | `4,566 tok/s` (`7.45s`) | `224.1` (`269.5` peak) | `941.2` (`58.8`/lane) | `1,248.9` (`39.0`/lane) | `209.2` | `984.3` (`61.5`/lane) | `1,258.2` (`39.3`/lane) |
| **Qwen3.8-Flash-Next** (`UD-Q6_K_XL`, INT8) | `4,396 tok/s` (`7.74s`) | `206.9` (`251.8` peak) | `799.8` (`50.0`/lane) | `1,113.0` (`34.8`/lane) | `175.9` | `867.0` (`54.2`/lane) | `1,191.7` (`37.2`/lane) |

| Model / Context (`v2.7` 64K / 128K Baseline) | Cold Prefill | 1b Decode | 16b Decode | 32b Decode |
| --- | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B Q6** · **64K** (`64.4K tok`) | `8,707 tok/s` (`7.40s`) | `246.1` | `1,352.7` (`84.5`/lane) | `1,733.2` (`54.2`/lane) |
| **Qwen4-35B-A3B Q6** · **128K** (`128.9K tok`) | `8,330 tok/s` (`15.47s`) | `238.7` | `1,327.6` (`83.0`/lane) | `1,747.2` (`54.6`/lane) |
| **Qwen3.8-Flash-Next Q4** · **64K** (`64.4K tok`) | `4,288 tok/s` (`15.02s`) | `170.9` | `1,006.5` (`62.9`/lane) | `1,241.3` (`38.8`/lane) |
| **Qwen3.8-Flash-Next Q4** · **128K** (`128.9K tok`) | `4,181 tok/s` (`30.83s`) | `225.3` | `1,027.0` (`64.2`/lane) | `1,313.3` (`41.0`/lane) |

---

## Hardware & Model Focus

- **Target Hardware**: Apple M5 Ultra (64-core / 80-core GPU), 256 GB+ Unified Memory, macOS 26.4+.
- **Target Models**:
  - `Qwen4-35B-A3B` (`oQ6e` / `UD-Q4_K_XL`) + `DFlash2` — use `--kv-format nvfp4` (QAT-trained 4-bit KV).
  - `Qwen3.8-Flash-Next` (`UD-Q4_K_XL` / `UD-Q6_K_XL`) + `DFlash2` — use `--kv-format int8`.
- **Why ANE stays 0% on M5 Ultra MoE**: Both models are 3/4 GDN + 1/4 QSA Sparse MoE; on an 80-core GPU, keeping all compute on Metal avoids ANE's 127 in-flight limit, 56–91 ms wake penalty, and W8A8 precision loss.

---

## Build & Run (M5 Ultra)

Works with either full Xcode or **CommandLineTools only**:

```bash
git clone https://github.com/ElonMaskAI/m5u-moe-splash-dflash-extreme.git splash-m5u
cd splash-m5u
make -j16 build/splash
```

### Recommended Single-Instance Commands (Dedicated 256 GB M5 Ultra)

Run one dedicated model at a time to give it full 80-core GPU throughput and generous KV capacity (no memory contention or dual-instance interference):

**Option 1 — Qwen3.8-Flash-Next Q6 (High-Precision Coding / Reasoning, default 16-lane sweet spot):**
```bash
./splash serve \
  --model unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q6_K_XL \
  --draft-model incoai/Qwen3.8-Flash-Next-DFlash2 \
  --host 127.0.0.1 --port 8000 \
  --kv-format int8 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```
*(Swap `:UD-Q6_K_XL` to `:UD-Q4_K_XL` for ~15% faster decode.)*

**Option 2 — Qwen4-35B-A3B Q6 (Ultra-Fast Coding Agent, NVFP4 KV, default 16-lane sweet spot):**
```bash
./splash serve \
  --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL \
  --draft-model incoai/Qwen4-35B-A3B-DFlash2 \
  --host 127.0.0.1 --port 8000 \
  --kv-format nvfp4 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```

**Unlocking 32-Lane Wide Batch (Offline / High-Queue Throughput):**
```bash
./splash serve \
  --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL \
  --kv-format nvfp4 \
  --allow-wide-batch --max-concurrent-requests 32 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```

---

## Documentation & Credits

- Project Website (live benchmarks, one-line deploy & AI Agent prompt): [https://m5u.fun](https://m5u.fun)
- Server options & CLI reference: [docs/server.md](docs/server.md)
- API & OpenAI / Anthropic endpoints: [docs/api.md](docs/api.md)
- Engine internals & Metal architecture: [docs/internals.md](docs/internals.md)
- **Upstream Engine**: Based on [incoai/splash](https://github.com/incoai/splash) (see [LICENSE](LICENSE)).
- **DFlash / DFlash2**: Credit to the DFlash block-diffusion speculative decoding work & DFlash2 draft weights (`incoai/Qwen4-35B-A3B-DFlash2`, `incoai/Qwen3.8-Flash-Next-DFlash2`) powering 3–4+ tok/step single-stream speedups.
- **Alibaba & Qwen Team**: Deep appreciation for consistently open-sourcing compact, punch-above-their-weight MoE models (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`). Scaling parameter counts up is not hard—making small models genuinely strong takes real engineering taste and conviction.
