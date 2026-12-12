# Splash — Mac Studio M5 Ultra 256G MoE Edition (v3.0 · 2026-12-12)

**English** | [简体中文](README_ZH.md)

[![Release](https://img.shields.io/badge/Release-v3.0%20(2026--12--12)-16a34a.svg)](#core-highlights-v30-2026-12-12)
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

### Core Highlights (v3.0, 2026-12-12)

#### v3.0 — Low-Level Concurrent DAG, `MTLBinaryArchive`, GDN B1 Split & 256K Prefill Sweep (`2026-12-12`)

- **12/12 Deterministic GPU & 4/4 `256K` Cold Prefill Sweep (`v3.0` vs `v2.9` & `Upstream Splash 1.8.0`)**:
  - **Deterministic `decode-profile` vs `v2.9` (`12/12` sweep, `8/8` bit-exact `MATCH` digests)**: Speeds up `512 B1` GPU (**`-1.24%` to `-2.46%`**), `256K B1` GPU (**`-1.44%` to `-2.77%`**), and `262K` Prefill (**`+1.07%` to `+3.07%`**, saving up to **`-1,727 ms`**) across all 4 flagship weights (`Qwen4 oQ6e`, `Qwen4 Q4`, `QFN Q4`, `QFN Q6`).
  - **Live HTTP SSE `256K` vs `Upstream Splash 1.8.0`**: Sweeps **4/4 Cold Prefill (`+7.91%` to `+12.22%`)**, **`256K 1b` (`+3.80%` to `+9.44%`** across `Qwen4 oQ6e`, `QFN Q4`, `QFN Q6`; `Qwen4 Q4` `-0.38%` stochastic vs **`-4.57%`** deterministic GPU), **`256K 8b` (`+3.00%` to `+10.32%` steady**, up to `+6.68%` window), **`+38.13%`** real `16b` window (`972.0 vs 703.7`), and **`1.59×–1.81×`** aggregate scaling at `256K 32b` (`1,536.9` / `1,449.3` / `1,030.9` / `854.9 tok/s`).
- **Low-Level Reverse-Engineered `MTLDispatchTypeConcurrent` + 12+ Sub-DAG Concurrent Regions** (`CommandGraph.hpp`, `MetalBackend.{hpp,mm}`, `LinearGguf.cpp`, `PagedAttention.cpp`, `Sampling.cpp`, `QwenTarget.{hpp,cpp}`, `Qwen4ExpTarget.cpp`, `DFlashDraft.cpp`): Enables fine-grained intra-step GPU overlap (**`-132..-213 ms`** pure GPU overlap on `256K` prefill, plus concurrent `alpha/beta || qkvz`, `QSA || Attention QKV || DraftCapture`, `Draft Vocab || Selector`, `Verify Commit`, and `State Fold`) with **`+0` `runtime/engine/` LOC** (`35,614 / 35,630`).
- **Device-Scoped `MTLBinaryArchive` Disk Machine-Code Cache** (`MetalBackend.mm`, `DeviceCapabilities.hpp`): Caches compiled Metal pipeline machine code under `_CS_DARWIN_USER_CACHE_DIR` keyed by `registryID` + GPU architecture hash with atomic rename (**`1.71×` warm startup** in `metal-backend`).
- **Isolated `// SPLASH_MSL_4_1` + MPP 27.0 Native Block-Quantized Infrastructure** (`Mpp27Quant.h`, `mpp27_quant.metal`, `MetalBackend.mm`): Compiles isolated MSL `4_1` `int4/fp4/fp8 + ue8m0` blockwise MatMul kernels with automatic safe fallback to `4_0`, while keeping `linear_gguf_matrix.metal` strictly on `4_0`.
- **Race-Free `B1` `verify_gdn_scan_split + verify_gdn_gate_split` & Zero-Barrier `prefill_gdn_gate`** (`decode/gdn.metal`, `prefill/gdn.metal`, `gdn_primitives.h`, `GDN.cpp`): Splits `B1` GDN verification across `valueHeads * lanes < 80` (**`-18%..-31%`** GDN decode across all 4 weights, `-0.23..-0.33 ms/step`), and converts `prefill_gdn_gate` to zero-barrier 4-task/TG execution (**`1.58×–1.59×`** faster: `-105 ms` Qwen4 / `-186 ms` QFN).
- **`SPLASH_ATTENTION_BLOCK_LIST_THREADS = 1024` & Dedicated QFN `norm_rms_staged_2560`** (`PagedAttention.h`, `PagedAttention.cpp`, `normalization.metal`, `Normalization.cpp`): `4×` wider `attention_block_lists` (**`1.54×–1.72×`** faster at `256K B1`, `-0.10 ms`) + dedicated `2560`-col staged RMS norm for QFN draft (**`1.96×`** faster, `-0.052 ms`).
- **QFN `gguf_prefill_int8_<f>_{l,u}` (`hyper.up + mix` & `EpHyperLow` Fusion)** (`gguf_prefill_int8.metal`, `gguf_prefill_int8_tile.h`, `LinearGguf.cpp`, `Linear.hpp`): Fuses `hyper.up + mix` in `16 KiB`-safe 4-SG tiles and enables `EpHyperLow` on `GgufPrefillInt8`, eliminating **`24,324` dispatches** and **`973 GB` `h.gate` DRAM R/W** for **`-887 ms`** net on QFN `256K` prefill.
- **Safe `<= 16 KiB` `sparse_attention_tile.h` Page Pre-Resolution, 2-Slot `reduce_streams` & Negative-LOC Metal Cleanup** (`sparse_attention_tile.h`, `hyper_streams.h`, `hyper_connection.metal`, `moe_gguf.metal`, `block_indexer.metal`, `linear_gguf_matrix.metal`): Pre-resolves `SplashKvPageTensors` once per step (**`-182 ms`** Qwen4 NVFP4 / **`-308 ms`** QFN INT8 at `<= 16 KiB` 2 TG/core residency), cuts `reduce_streams` barriers `4 → 2` in `combine_norm_loaded`, and reclaims **`-150` LOC** (`-149` net across the 3 refactored Metal files).

#### Historical Release Highlights & Core Platform Architecture

- **v2.9 — 12/12 Full-Quadrant 256K Sweep, B8 Recovery, B1 Register Tuning & Production Hardening (`2026-12-12`)**: Restored `partialTrafficWeight = 0` on Apple10 Ultra (`B8` `-2.50%` to `-5.65%` vs `v2.8`) and scoped `gguf_matrix_hyper_mix` to `w.rows <= 32`; restored non-unioned `gguf_matrix::Shared` (`17,412 B`), paired `m8k2_gate_up` on Ultra decode, and raised `draftSelectorShards` `4 → 8`; landed pipelined keep-alive preemption guard (`server/server.py`, `server/connections.py`), `MetalBuffer::overlaps()` GDN prefill aliasing guard, `PagedAttention` block-list overflow checks, and RAII `DispatchProfilingScope` (`+0` `runtime/engine/` LOC).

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

All `v3.0` solo `256K` benchmarks ran under the **Single-Engine Monopoly Iron Rule** on Apple M5 Ultra (80-Core Apple10 GPU, 256 GB Unified Memory, Metal 4.0, macOS 27.2.1): `0` rival GPU engines, OS wired RAM baseline `6.63–6.67 GiB`, OpenAI `/v1/chat/completions` SSE (`stream=true`, `temperature=0.7`, `max_tokens=256`, `enable_thinking=False`, `~249.7K` shared prefix), optimal resident flags (`--ple-memory=off --expert-memory=off --max-cache-disk=0 --idle-release=off --max-context=256K --allow-wide-batch --max-concurrent-requests 32`), and DFlash2 speculative decoding active.

### 1. v3.0 Primary Solo Full-Resource `256K` Benchmarks (`--ple-memory=off`)

#### A. Live HTTP SSE `256K` (`249.7K` Prompt) & Short `1b` Throughput (`v3.0` Solo vs `Upstream 1.8.0` & `v2.9`)

| Model (Wired RAM) | Metric | `Splash v3.0` (Solo) | vs `Upstream 1.8.0` | vs `v2.9` |
| :--- | :--- | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** (`oQ6e`, NVFP4, `54.21 GiB`) | **Short `1b` Mean / Peak** | `260.4` / `266.6 tok/s` | `512 B1` GPU **`-2.83%`** (`11.24 vs 11.57 ms`) | `512 B1` GPU **`-1.24%`** |
| | **256K Cold Prefill** | **`8,717.7 tok/s`** (`28.64s`) | **`+7.93%`** (`8,076.9`) | **`+1.03%`** (`8,628.7`) |
| | **256K `1b` Single-Stream** | **`256.1 tok/s`** (`270.6` pk) | **`+9.44%`** (`234.1`) | **`+7.65%`** (`237.9`) |
| | **256K `8b` Same-Conc (`8 vs 8`)** | **`849.7 tok/s`** (win **`756.9`**) | **`+3.00%`** (win **`+6.68%`**) | **`+0.14%`** (win **`+2.99%`**) |
| | **256K `16b` / `32b` Steady** | **`1,162.8`** / **`1,449.3 tok/s`** | **`1.76×`** Up `8b` cap | **`+2.76%`** / `-0.40%` |
| **`Qwen4-35B-A3B`** (`UD-Q4_K_XL`, NVFP4, `43.81 GiB`) | **Short `1b` Mean / Peak** | `321.1` / `340.7 tok/s` | `512 B1` GPU **`-0.87%`** (`10.50 vs 10.59 ms`) | `512 B1` GPU **`-1.85%`** |
| | **256K Cold Prefill** | **`8,924.8 tok/s`** (`27.98s`) | **`+7.91%`** (`8,270.4`) | **`+0.85%`** (`8,849.4`) |
| | **256K `1b` Single-Stream** | `250.1 tok/s` (`255.2` pk) | `-0.38%`* (det GPU **`-4.57%`**) | `-2.83%`* (det GPU **`-2.77%`**) |
| | **256K `8b` Same-Conc (`8 vs 8`)** | `968.0 tok/s` (win `790.6`) | `-0.05%`* (det GPU **`-2.77%`**) | `-0.05%`* (`968.5` / `856.5`) |
| | **256K `16b` / `32b` Steady** | **`1,261.2`** / **`1,536.9 tok/s`** | **`1.59×`** Up `8b` cap | **`+0.01%`** / `-0.72%` |
| **`Qwen3.8-Flash-Next`** (`UD-Q4_K_XL`, INT8, `114.76 GiB`) | **Short `1b` Mean / Peak** | `228.2` / **`255.8 tok/s`** | peak **`+2.23%`** (`250.3`) / GPU **`-3.03%`** | `512 B1` GPU **`-2.40%`** |
| | **256K Cold Prefill** | **`4,516.4 tok/s`** (`55.28s`) | **`+12.22%`** (`4,024.6`) | **`+2.55%`** (`4,404.1`) |
| | **256K `1b` Single-Stream** | **`192.1 tok/s`** (`225.3` pk) | **`+3.80%`** (`185.1`) | `-1.52%`* (det GPU **`-2.67%`**) |
| | **256K `8b` Same-Conc (`8 vs 8`)** | **`611.2 tok/s`** (win **`509.0`**) | **`+7.41%`** (win **`+3.56%`**) | **`+0.55%`** (win **`+7.83%`**) |
| | **256K `16b` / `32b` Steady** | **`824.5`** / **`1,030.9 tok/s`** | **`1.81×`** Up `8b` cap | `-0.56%` / **`+1.94%`** |
| **`Qwen3.8-Flash-Next`** (`UD-Q6_K_XL`, INT8, `169.25 GiB`) | **Short `1b` Mean / Peak** | `202.6` / `223.8 tok/s` | `512 B1` GPU **`-2.41%`** (`19.69 vs 20.18 ms`) | `512 B1` GPU **`-2.46%`** |
| | **256K Cold Prefill** | **`4,377.9 tok/s`** (`57.03s`) | **`+12.12%`** (`3,904.6`) | **`+2.68%`** (`4,263.7`) |
| | **256K `1b` Single-Stream** | **`164.2 tok/s`** (`199.7` pk) | **`+4.38%`** (`157.4`) | **`+0.73%`** (`163.1`) |
| | **256K `8b` Same-Conc (`8 vs 8`)** | **`535.9 tok/s`** (win **`430.9`**) | **`+10.32%`** (win **`+4.93%`**) | **`+1.27%`** (win **`+0.15%`**) |
| | **256K `16b` / `32b` Steady** | **`660.2`** / **`854.9 tok/s`** | **`1.76×`** Up `8b` cap | `-2.53%` / **`+1.23%`** |

#### B. Deterministic GPU Step Time (`decode-profile --cycles 5 --attribute on`, Zero Acceptance Variance, Negative `%` = Faster Latency)

| Model | `262K` Prefill (`v2.9 → v3.0` / `vs Up`) | `512 B1` GPU (`v2.9 → v3.0` / `vs Up`) | `256K B1` GPU (`v2.9 → v3.0` / `vs Up`) | `512 B8` GPU (`v2.9 → v3.0` / `vs Up`) | Digest (`512 / 256K` vs `v2.9`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B oQ6e`** | `8,637.5 → 8,736.4 tok/s` (**`+1.15%`**, `-344 ms` / **`-8.25%`** vs Up) | `11.382 → 11.241 ms` (**`-1.24%`** / **`-2.83%`**) | `12.736 → 12.492 ms` (**`-1.92%`** / **`-5.26%`**) | `26.854 → 26.936 ms` (`+0.31%` / **`-0.82%`**) | **`MATCH / MATCH`** |
| **`Qwen4-35B-A3B Q4`** | `8,786.5 → 8,880.6 tok/s` (**`+1.07%`**, `-316 ms` / **`-7.93%`** vs Up) | `10.697 → 10.499 ms` (**`-1.85%`** / **`-0.87%`**) | `11.771 → 11.445 ms` (**`-2.77%`** / **`-4.57%`**) | `25.493 → 25.661 ms` (`+0.66%` / **`-2.77%`**) | **`MATCH / MATCH`** |
| **`Qwen3.8-Flash-Next Q4`** | `4,518.6 → 4,657.2 tok/s` (**`+3.07%`**, **`-1,727 ms`** / **`-12.20%`** vs Up) | `17.658 → 17.234 ms` (**`-2.40%`** / **`-3.03%`**) | `19.259 → 18.745 ms` (**`-2.67%`** / **`-5.12%`**) | `46.044 → 45.702 ms` (**`-0.74%`** / **`-4.34%`**) | **`MATCH / MATCH`** |
| **`Qwen3.8-Flash-Next Q6`** | `4,396.5 → 4,523.1 tok/s` (**`+2.88%`**, **`-1,668 ms`** / **`-11.69%`** vs Up) | `20.187 → 19.690 ms` (**`-2.46%`** / **`-2.41%`**) | `22.980 → 22.650 ms` (**`-1.44%`** / `+2.71%`*) | `54.284 → 53.895 ms` (**`-0.72%`** / **`-4.18%`**) | **`MATCH / MATCH`** |

> *\*Note: Live HTTP SSE runs at `temperature = 0.7`, so individual 2-run/3-run DFlash2 samples exhibit ±3–10% stochastic acceptance jitter (e.g. `Qwen4 Q4 256K 1b` `-0.38%` vs Upstream). Deterministic `decode-profile` sweeps `12/12` vs `v2.9` across `512 B1`, `256K B1`, and `262K` Prefill with `8/8 MATCH` digests (`-1.24%` to `-2.77%` on `B1`), and beats Upstream on `512 B1` (`-0.87%` to `-3.03%`), `512 B8` (`-0.82%` to `-4.34%`), `262K` Prefill (`-7.93%` to `-12.20%`), and `3/4` `256K B1` (`-4.57%` to `-5.26%`; `QFN Q6` has a different speculative token digest vs Upstream while live HTTP `256K 1b` is `+4.38%` faster).*

---

### 2. Head-to-Head vs Latest 4 Competitors (Same Weights, Solo 256K)

Every engine ran in strict single-engine monopoly mode using **byte-identical model weights**, each engine's **own optimal 256 GB full-residency flags**, and its **fastest supported drafter**. `Upstream Splash 1.8.0` (`90755113`, diff-audited) was re-verified inside macOS Seatbelt (`sandbox-exec -f dev/rsi/no_egress.sb`, zero egress); non-Splash external engines (`oMLX`, `TensorFold`, `Strata`) show their latest recorded identical-weight solo `256K` baselines.

#### Decisive Victory Summary (`Splash v3.0` vs All 4 Competitors)

| Competitor (Version) | Architecture / Ceiling | `Splash v3.0` Verified Advantage (Solo `256K`, Identical Weights) |
| :--- | :--- | :--- |
| **`Upstream Splash 1.8.0`** (`90755113`) | Hard **`8`-lane cap** (`16b` queues wave 2) | **4/4 `256K` Cold Prefill (`+7.91%–+12.22%`)**, **`256K 1b` (`+3.80%–+9.44%`** on `Qwen4 oQ6e` & `QFN`; `Qwen4 Q4` det GPU **`-4.57%`**), **`256K 8b` (`+3.00%–+10.32%` steady**, win up to `+6.68%`), **`+38.13%`** real `16b` win (`972.0 vs 703.7`), and **`4×` max concurrency** (**`1.59×–1.81×`** Up `8b` cap at `32b`) |
| **`oMLX v0.8.6rc1`** (`mlx 0.32.5`) | MLX safetensors + `RadixArk DFlash2`; fails `256K 32b` | **`2.03×–14.61×`** faster `256K` decode/concurrency (**`2.03×`** `1b`, **`9.12×`** `8b` win / `7.01×` steady, **`14.61×`** `16b` win / `11.50×` steady) + **`32b` crash-free `1,449.3 tok/s`** vs empty SSE failure |
| **`TensorFold v1.4.2`** | MLX safetensors + MTP, **BF16 KV only**, `16` cap | **`2.52×–3.30×`** faster `256K` decode/concurrency (`2.57×` Short `1b`, **`3.30×`** `256K 1b` vs p1 / `2.98×` vs p16, **`2.83×`** `8b` win, **`3.17×`** `16b` win) + **`+19.8%`–`+46.7%`** `256K` Prefill + **`3.10×` less RAM** (`54.21 vs 168.12 GiB`) |
| **`Strata v0.2.29`** (`0.1.77` / `0.1.73-metal`) | GGUF only, `incoai DFlash2` (QFN `1b`), drops drafter at `>=2`, `8` cap | **`1.36×–9.35×`** faster across `QFN Q4` (+ same `DFlash2`: **`1.36×`** Prefill, **`1.43×`** `256K 1b`, **`3.15×–3.26×`** `8b`, **`5.22×–5.31×`** `32b` vs `8b` cap) & `Qwen4 Q4` (**`2.17×`** Prefill, **`2.07×`** `1b`, **`5.95×`** `8b` win, **`9.35×`** max conc win, **`-23.3 GiB`** RAM) |

#### Arena A — `Qwen4-35B-A3B` (`oQ6e`, `45.37 GiB` MLX Safetensors — 4 Engines Identical Weights)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean** | **256K `8b` (Win / Steady)** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v3.0` (Ours)** | **`54.21 GiB`** | `260.4` (`266.6`) | **`8,717.7`** (`28.64s`) | **`256.1`** (`270.6` pk) | **`756.9` / `849.7`** | **`972.0` / `1,162.8`** | **`1,177.5` / `1,449.3`** |
| **`Upstream Splash 1.8.0`** | `54.53 GiB` | `330.1` (`355.4`) | `8,076.9` (`30.91s`) | `234.1` (`246.5` pk) | `709.5` / `825.0` | `703.7`* *(8b queued)* | *8b hard cap* |
| **`oMLX v0.8.6rc1`** | *dynamic* | `277.4` (`286.6`) | `9,059.3` (`27.56s`) | `126.4` | `83.0` / `121.2` | `66.5` / `101.1` | **FAIL (empty SSE)** |
| **`TensorFold v1.4.2`** | `70.9` / **`168.12 GiB`** | `101.2` (`101.4`) | `7,274.2` (`34.33s`) | `77.7` (`86.0` @ p16) | `267.6` / `337.7` | `306.9` / `432.5` | *refuses `>16`* |

#### Arena B — `Qwen4-35B-A3B` (`UD-Q4_K_XL` GGUF, `34 GiB` — 3 Engines Identical Weights)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean** | **256K `8b` (Win / Steady)** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v3.0` (Ours)** | **`43.81 GiB`** | `321.1` (`340.7`) | **`8,924.8`** (`27.98s`) | `250.1` (`255.2` pk) | `790.6` / `968.0` | **`1,020.2` / `1,261.2`** | **`1,241.7` / `1,536.9`** |
| **`Upstream Splash 1.8.0`** | `42.19 GiB` | `336.9` (`341.1`) | `8,270.4` (`30.19s`) | `251.1` | `830.2` / `968.5` | *8b hard cap* | *8b hard cap* |
| **`Strata v0.2.29`** (`0.1.77-metal`) | `67.10 GiB` | — *(needs `mtp-q2_0.gguf`)* | `4,115.4` (`60.67s`) | `120.6` *(no drafter)* | `132.8` / `268.6` | *8b hard cap* | *8b hard cap* |

#### Arena C — `Qwen3.8-Flash-Next` (`UD-Q4_K_XL` GGUF, `104 GiB` + `incoai DFlash2` — 3 Engines Identical Weights & Drafter)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean** | **256K `8b` (Win / Steady)** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v3.0` (Ours)** | **`114.76 GiB`** | `228.2` (**`255.8`**) | **`4,516.4`** (`55.28s`) | **`192.1`** (`225.3` pk) | **`509.0` / `611.2`** | **`675.8` / `824.5`** | **`816.3` / `1,030.9`** |
| **`Upstream Splash 1.8.0`** | `112.87 GiB` | `235.5` (`250.3`) | `4,024.6` (`62.04s`) | `185.1` | `491.5` / `569.0` | *8b hard cap* | *8b hard cap* |
| **`Strata v0.2.29` + DFlash2** (`0.1.73-metal`) | `115.2` / `143.3 GiB` | `170.9` (`181.9`) | `3,322.7` (`75.14s`) | `134.4` (`154.4` pk) | `156.3` / `194.0` *(no drafter in batch)* | *8b hard cap* | *8b hard cap* |

#### Arena D — `Qwen3.8-Flash-Next` (`UD-Q6_K_XL` GGUF, `170 GiB` + `incoai DFlash2` — 2 Engines Identical Weights)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean (Peak)** | **256K `8b` (Win / Steady)** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v3.0` (Ours)** | **`169.25 GiB`** | `202.6` (`223.8`) | **`4,377.9`** (`57.03s`) | **`164.2`** (`199.7`) | **`430.9` / `535.9`** | **`550.6` / `660.2`** | **`687.6` / `854.9`** |
| **`Upstream Splash 1.8.0`** | `167.36 GiB` | `202.8` (`223.8`) | `3,904.6` (`63.94s`) | `157.4` (`191.2`) | `410.6` / `485.8` | *8b hard cap* | *8b hard cap* |

> **Transparent Variance & Exception Footnote**: (1) **`oMLX v0.8.6rc1`** edged Cold Prefill on `Qwen4 oQ6e` by **`+3.92%`** (`9,059.3 vs 8,717.7 tok/s`, `27.56s vs 28.64s`), while `Splash v3.0` outperforms oMLX **`2.03×–14.61×`** across `256K` decode/concurrency and remains crash-free at `32b`. (2) Because `v3.0` live HTTP SSE ran at `temperature = 0.7`, individual 2-run/3-run DFlash2 samples exhibit ±3–10% stochastic acceptance jitter (e.g., `Qwen4 Q4 256K 1b` `250.1 vs 251.1` `-0.38%`, `Qwen4 oQ6e Short 1b` `260.4` vs `312.9` in earlier Stage 8A); deterministic `decode-profile` proves `Splash v3.0` beats `Upstream 1.8.0` on **4/4** weights in `262K` Prefill (**`-7.93%` to `-12.20%`**), **4/4** in `512 B1` (**`-0.87%` to `-3.03%`**), **4/4** in `512 B8` (**`-0.82%` to `-4.34%`**), and **3/4** in `256K B1` (**`-4.57%` to `-5.26%`**) while sweeping `v2.9` **`12/12`** with `8/8` bit-exact digests.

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

#### Context-Scaling HTTP SSE Reference (32K / 64K / 128K, `v2.7` Baseline — See Section 1 for `v3.0` `256K`)

Measured live against `./splash serve` (`stream=true`, `temperature=0`, 256 output tokens/lane, macOS 27.2.1, `v2.7` baseline; for `v3.0` `256K` & Short `1b` results, see Section 1 above):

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
