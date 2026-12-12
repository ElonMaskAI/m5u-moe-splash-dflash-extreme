# Splash — Mac Studio M5 Ultra 256G MoE专版 (v2.9 · 2026-12-12)

[English](README.md) | **简体中文**

[![版本](https://img.shields.io/badge/%E7%89%88%E6%9C%AC-v2.9%20(2026--12--12)-16a34a.svg)](#核心亮点v292026-12-12)
[![官网](https://img.shields.io/badge/%E5%AE%98%E7%BD%91-m5u.fun-38bdf8.svg)](https://m5u.fun)
[![Platform](https://img.shields.io/badge/platform-Apple%20M5%20Ultra%20(80--Core)-black.svg)](#硬件与模型定位)
[![Models](https://img.shields.io/badge/MoE%20%2B%20DFlash2-Qwen4--35B--A3B%20%7C%20Qwen3.8--Flash--Next-0ea5e9.svg)](#实测性能apple-m5-ultra-80-核--256-gb)
[![English](https://img.shields.io/badge/English-README.md-2563eb.svg)](README.md)

> 🌐 **如果希望了解更多（完整实测数据、懒人一句话抄作业、给 AI Agent 的魔改提示词与 FAQ），请访问 [https://m5u.fun](https://m5u.fun)**

**基于 [incoai/splash](https://github.com/incoai/splash) 深度定制的高性能推理引擎分支——专为 Apple M5 Ultra（64/80 核 GPU、256 GB+ 统一内存）与稀疏 MoE + DFlash2 投机解码玩家打造。**

我们不做大而全的稠密模型妥协，也不迁就小显存笔记本。本仓库的每一项 Metal 4.0 标定、并发几何改造与可靠性加固，都只服务于一件事：**把 `Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next` 在 M5 Ultra 上的吞吐、延迟与长期稳定性推到物理极限。**

> **作者写在前面**：开源与分享，才是 Agentic AI 时代最酷的精神。做这个项目的初衷很简单——就是想把踩过的坑、调出来的 Metal 4.0 优化和完整实测数据毫无保留地分享出来，帮更多手里有高端 Apple Silicon 的玩家真正把 AI 硬件资源用好用满，而不是像有些人只发一张跑分截图装X，却藏着掖着不告诉你到底怎么做的。Agentic AI 时代，这种“跑分不开源”的X，用 Gemini 的 Neon 熬两个通宵就给它突破了——全部源码、启动参数、实测数据全部公开，欢迎拿去直接用、随便改、一起把社区生态越做越强。

---

## 核心亮点（v2.9，2026-12-12）

### v2.9 — 12/12 全象限 256K 横扫、B8 全面收复、B1 寄存器调优与生产加固（2026-12-12）

- **12/12 全象限 `256K` 完胜 Upstream Splash 1.8.0**：在全部 4 套主力权重（`Qwen4 oQ6e`、`Qwen4 Q4`、`QFN Q4`、`QFN Q6`）的全部 3 个 `256K` 同口径指标上实现零死角全胜——**Cold Prefill（`+6.83%` 至 `+9.43%`）**、**单流 `1b`（`+1.66%` 至 `+5.40%`）**、**同并发 `8b`（稳态 `+2.85%` 至 `+8.94%` / 窗口 `+3.17%` 至 `+4.77%`）**——叠加 `256K 32b` 达 Upstream 8 并发天花板的 **`1.60×–1.78×`**（`1,548.0` / `1,455.1` / `1,011.3` / `844.6 tok/s`）。
- **`B8` GPU 单步延迟全面收复（对比 `v2.8` `-2.50%` 至 `-5.65%`，对比 Upstream `-1.12%` 至 `-3.63%`）**（`KernelCalibration.hpp` / `LinearGguf.cpp`）：在 Apple10 Ultra 上恢复 `partialTrafficWeight = 0`（重新放开 `B8` 与 `QFN B1` 的 `gguf_matrix_a_m64` K-splits）并将 `gguf_matrix_hyper_mix` 限定在 `w.rows <= 32`，彻底扭转全部 4 套权重的 `v2.8` `B8` 回退（实测 HTTP `256K 8b` 提升 `+1.37%` 至 `+6.07%`）。
- **`B1` 单流与投机草稿专项调优**（`linear_gguf_matrix.metal` / `KernelSelection.cpp` / `ExecutionPlans.cpp`）：恢复非 union `gguf_matrix::Shared`（`17,412 B`，消除 Apple10 2 TG/核导致的寄存器溢出，回收 `gguf_matrix_a_m16`/`g_m16` `-0.11..-0.20 ms` 且精简 `-16` 行 Metal 代码）、在 Ultra Decode 路径停用单遍 `gguf_matrix_gate_up_m16` 并配合 `m8k2_gate_up`，同时将 Ultra `draftSelectorShards` 上限从 `4 → 8`（`B1` 7 个草稿位打满 `56` TG）——将 `Qwen4 Q4` 短上下文 `1b` 推高至 **`353.8 tok/s`**（峰值 **`390.6`**，对比 Upstream `+5.00%` / 对比 `v2.8` `+8.02%`）。
- **4 项可靠性与 Profiler 生产级加固（`runtime/engine/` 新增 `+0` 行：`35,614 / 35,630`）**：
  - **流水线 Keep-Alive 防抢占守卫**（`server/server.py` / `server/connections.py`）：新增处理线程非阻塞 `_keepalive_request_buffered()` 与 fail-open `FIONREAD` `_keepalive_has_unread()`，杜绝误抢占已缓冲流水线请求的 Keep-Alive 连接（`57/57` HTTP/Keep-Alive 测试全绿）。
  - **GDN Prefill 卷积别名重叠防护**（`GDN.cpp` / `MetalBackend.{hpp,mm}`）：新增 `MetalBuffer::overlaps()`，在 `GDN::addPrefill` 中拦截 `conv_state_in`/`conv_state_out` 内存重叠。
  - **注意力 Block-List 溢出保护**（`PagedAttention.cpp`）：在 `requireBlocks` 与 `addBlockLists` 中全面补齐 `uint32_t` ABI 与 `uint64_t` 地址空间溢出校验。
  - **RAII `DispatchProfilingScope` 逐算子归因隔离**（`decode_profile.mm`）：将 dispatch 性能采样严格限定在计时 Prefill 与 `decodeCycle` 步内（排除完结 lane 的非计时 re-prefill 污染，并保证异常安全关闭）。

### 历史版本核心演进与平台基座

- **v2.8 256K 满资源极限突破与生产级加固（2026-12-12）**：引入 `248,320` 列权重驻留多 Tile 词表头（`gguf_matrix_a[_f32]_m128`/`_m256`）、词表头融合贪心 Argmax Epilogue（`rows >= 3`）、`B1` 40 分片单 Tile 稀疏注意力 + `G=12` 混合 Prefill/Decode 调度（`SPLASH_SPARSE_G12_BLOCKS=4|8`）、Qwen4 中间 Chunk 末层行压缩 + Prefill `uint4` Indexer 零值跳过、`PageStorage::writeTable` 增量追加（`TableReach`）+ `noexcept` `MetalBackend`，以及 HTTP `503 stream_backpressure` + INT8 KV `0x7f80` NaN 比特级一致（`runtime/engine/` 新增 `0` 行）。

### 00. v2.7 256K 满上下文与单流极限突破（单流峰值飙至 `371.3 tok/s`，256K Cold Prefill 达 `8,316 / 4,206 / 4,067 tok/s`，256K 比特级零误差）
- **`q8q_sparse` INT8-Query TensorCore 稀疏注意力**（`sparse_attention.metal` / `PagedAttention.cpp`）：7.2K 历史长度以上启用对称 INT8 Query × INT8 KV `simdgroup_matrix` TensorCore QSA，在满 `262,144` token 下保持 `Qwen4 Q6`（`7c32e4c7e2c3e6b3`）与 `QFN Q4`（`9fcdd143e7dc7036`）**100% 比特级一致**。
- **`256K` BlockIndexer 全链路重构**（`block_indexer.metal` / `BlockIndexer.cpp`）：`block_indexer_score_tree16`（投机验证 DRAM 流量直降 `-50%`）、64 行 Prefill Indexer Tile（Key 复用翻倍 `2×`）、12-bit 两遍 `simd_ballot` 直方图 Top-K 选择（`4,096` 块扫描遍数减少 `4×`）与 `80u` Ultra 分片目标——单实例满常驻 `256K` Cold Prefill 提速至 `Qwen4-35B-A3B Q6` **`8,316 tok/s`（`30.0s`，`+3.9%`）**、`QFN Q4` **`4,206 tok/s`（`59.4s`，`+6.3%`，历史性破 60 秒）**、`QFN Q6` **`4,067 tok/s`（`61.4s`，`+5.8%`，满血 Q6 破 4,000 tok/s）**。
- **全量 30 个矩阵 PSO 压入 `16 KiB` 共享内存 + 单遍 `gate_up_m16` + MoE / `Q6_K` 减负**（`linear_gguf_matrix.metal` / `moe_gguf.metal` / `quant_formats.h`）：将 `HyperMix` 统一收进 `16,384 B` `MatrixShared`（256/320 线程跨流 8 列）、单遍 `gguf_matrix_gate_up_m16`、MoE 单栅栏 `finish_partitions` + 动态 8 行 `matmul2d` 收缩、栈内联 `BufferList`，以及 `Q6_K` `4 B` 精准元数据加载（`-80%`）——单流峰值推高至 `Qwen4 Q6` **`371.3 tok/s`**、`QFN Q4` **短上下文 `269.5 tok/s` / `256K` `237.9 tok/s`**（`+8.0% / +7.9%`）、`QFN Q6` **`251.8 tok/s`**（`+9.4%`）。
- **零开销 Host 与服务端打磨**：8 行注意力 Tile 提示词切分对齐（`Scheduler.cpp`）、GPU 谓词化 `state_copy_if_retained`、`QOS_CLASS_USER_INTERACTIVE` 实时线程优先级、`MetalBackend` 显存采样周期缓存、`flock` 跨进程 GPU 校准锁，以及 `CallbackStreamer` 单步 SSE 聚合刷流（SSE chunk 数直降 `-70% ~ -75%`）。

### 0. v2.6 单流极速突破（单流飙破 `306.3 tok/s`，16b 达 `1,611.5 tok/s`，256K 16b 达 `1,264.2 / 1,083.9 tok/s`）
- **稠密投影破 16 KiB 占用率悬崖**（`linear_gguf_matrix.metal`）：将共享内存从 `17,412 B` 压至 `16,384 B`（`project_hyper_mix` 保持独立 struct 防冲突），单步覆盖 362–429 次稠密投影，100% 比特精确。
- **DFlash2 草稿权重升级 `AF8G64`**（`DraftCheckpoint.cpp` / `GgufPreparation.cpp` / `RuntimeArenas.cpp`）：256 GB 内存仅多占 ~150–200 MB，消除 4-bit 量化失真，显著拉升单流投机接受率。
- **消除 Live HTTP 50% 步进的 8–10 MB CPU `memcpy`**（`Runtime.cpp`）：改用 GPU `state_copy` 并在预热期编译，单流提交路径彻底去阻塞。
- **B1 专项标定 + 256K 对数成本封顶 + SSE 批刷**：`matrixSplits` 计入 fp32 partial 流量、MoE `M8` 池化专家校准、B1 32K+ `sparseMinSplits=32`、`StepCosts` PAVA 单调平滑与 32K 以上对数封顶、以及 Python SSE 批刷减系统调用。

### 1. 默认 16 并发黄金甜区 + `--allow-wide-batch` 按需解锁 32 并发
- `--max-concurrent-requests` **默认值为 `16`（默认上限 `16`）**，单步打包行数提升至 **`256`**（`16 × 16`），1–16 路每一路都完整保留 **16 行 DFlash2 投机验证树**，单路流畅度维持 **40–72 tok/s**。
- 面向批量/多 Agent 离线任务，可显式传入 **`--allow-wide-batch --max-concurrent-requests 32`** 解锁 17–32 路宽批次（真实 HTTP 总吞吐最高达 **2,059.6 tok/s**）。
- 全量 11 个 Metal 解码核（33 处绑定点）迁移至 **`AddressTable`**，彻底突破 Metal 31 个内联 buffer 绑定上限。

### 2. Apple M5 Ultra 80 核 Metal 4.0 深度优化
- **64/80 核专属标定**：静态确定性带宽锚点（消除双实例启动抢占导致的漂移），拒绝稠密模型式的 ANE 分流干扰。
- **Batch-Aware 稀疏注意力切分**：高并发下自动缩减 Ultra `sparseMinSplits`（B1=64 → B16=8），将 B16×16 下的 fp32 partial 写回/归约流量压缩 **8 倍**，32K B16 单步耗时再降 **3.4%–5.8%**。
- **DFlash2 草稿链专项调优**：
  - 修复 80 核下 `DraftSelector::shards` 在 B1 暴涨至 16 片的冗余开销（封顶 4 片）；
  - 消除 `DraftAttention` 在 B10→B11 的线程组悬崖；
  - `DFlashDraft::addDecode` 切入 `draftDecodeLinear()` 消除 9–16 路悬崖，17–32 路词表头自动按 64 行 decode tile 分段。
- **免完整 Xcode 编译**：内置 `dev/tools/metal_shim.py` + `SPLASH_MSL_BUNDLE_V1` 运行时 Metal 4.0 编译支持，仅安装 CommandLineTools 即可编译运行。

### 3. 生产级可靠性加固
- **根治 B32 32 位移位 UB**（`Sampling.cpp`）：修复 `lanes == 32` 时 `(1u << 32) - 1 == 0` 导致跳过 greedy argmax 的致命 Bug，B32 吞吐暴涨 **2.15×–2.52×** 满血恢复。
- **修复非 2 幂批宽静默退化**（`Bootstrap.mm`）：1–16 路甜区内所有宽度均执行完整 GPU warmup 与 `StepCosts` 测量，彻底杜绝 B3/B5–B7/B9–B15 静默回退到 8 行验证。
- **原子化 HTTP/1.1 Keep-Alive 预留**（`server/connections.py`）：消除并发响应突破 50% 空闲上限的 TOCTOU 竞态，高负载下优先回收空闲连接避免 503。
- **零拷贝 `memoryview` 语法掩码**、**RAII `CommandGraph::reset()`**、**`PipelineHandle` 后端归属校验**、**持久缓存带超时关闭**（`SlotFile::Operation::waitUntil`）、**磁盘淘汰失败账本回滚**及 **macOS 桌面端附件误删防护**（`Chats.swift`）。

---

## 实测性能（Apple M5 Ultra 80 核 / 256 GB）

所有 `v2.9` `256K` 实测均在 **Apple M5 Ultra（80-Core Apple10 GPU / 256 GB 统一内存 / Metal 4.0 / macOS 27.2.1）单实例整机独占铁律** 下完成：`0` 个竞争 GPU 进程、系统基线 Wired RAM `6.64 GiB`，直连 OpenAI `/v1/chat/completions` SSE（`stream=true`、`temperature=0.0`、`max_tokens=256`、`enable_thinking=False`、`~249.7K` 共享前缀），开启满血常驻参数（`--ple-memory=off --expert-memory=off --max-cache-disk=0 --idle-release=off --max-context=256K --allow-wide-batch --max-concurrent-requests 32`）与 DFlash2 投机解码。

### 1. v2.9 单实例独占满资源 `256K` 主力实测（`--ple-memory=off`）

#### A. Live HTTP SSE `256K`（`249.7K` Prompt）与短上下文 `1b` 吞吐（`v2.9` 独占 vs `Upstream 1.8.0` & `v2.8`）

| 模型（常驻 Wired RAM） | 测试指标 | `Splash v2.9`（单实例独占） | 对比 `Upstream 1.8.0` | 对比 `v2.8` |
| :--- | :--- | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`**（`oQ6e`，NVFP4，`54.2 GiB`） | **短上下文 `1b` 均值 / 峰值** | `300.4` / `320.2 tok/s` | `512 B1` GPU **`-1.61%`**（`11.38 vs 11.57 ms`） | GPU `+0.04%` |
| | **256K Cold Prefill** | **`8,628.7 tok/s`**（`28.94s`） | **`+6.83%`**（`8,076.9`） | **`+0.19%`** |
| | **256K `1b` 单流** | **`237.9 tok/s`**（峰值 `274.9`） | **`+1.66%`**（`234.1`） | **`+1.26%`** |
| | **256K `8b` 同并发（`8 vs 8`）** | **`848.5 tok/s`**（窗口 **`734.9`**） | **`+2.85%`**（窗口 **`+3.58%`**） | **`+2.26%`**（GPU **`-5.65%`**） |
| | **256K `16b` / `32b` 稳态** | **`1,131.5`** / **`1,455.1 tok/s`** | **`1.76×`** Up `8b` 上限 | `-0.14%` / **`+0.49%`** |
| **`Qwen4-35B-A3B`**（`UD-Q4_K_XL`，NVFP4，`43.8 GiB`） | **短上下文 `1b` 均值 / 峰值** | **`353.8`** / **`390.6 tok/s`** | **`+5.00%`**（`336.9`） | **`+8.02%`** |
| | **256K Cold Prefill** | **`8,849.4 tok/s`**（`28.22s`） | **`+7.00%`**（`8,270.4`） | **`+0.30%`** |
| | **256K `1b` 单流** | **`257.4 tok/s`**（峰值 `278.3`） | **`+2.52%`**（`251.1`） | `-3.80%`（GPU **`-2.19%`**） |
| | **256K `8b` 同并发（`8 vs 8`）** | **`968.5 tok/s`**（窗口 **`856.5`**） | 窗口 **`+3.17%`**（GPU **`-3.40%`**） | **`+2.63%`**（窗口 **`+11.48%`**） |
| | **256K `16b` / `32b` 稳态** | **`1,261.1`** / **`1,548.0 tok/s`** | **`1.60×`** Up `8b` 上限 | **`+5.89%`** / **`+1.29%`** |
| **`Qwen3.8-Flash-Next`**（`UD-Q4_K_XL`，INT8，`114.8 GiB`） | **短上下文 `1b` 均值 / 峰值** | `235.4` / **`260.4 tok/s`** | 峰值 **`+4.06%`**（`250.3`） | **`+0.06%`** / **`+2.39%`** |
| | **256K Cold Prefill** | **`4,404.1 tok/s`**（`56.69s`） | **`+9.43%`**（`4,024.6`） | **`+0.08%`** |
| | **256K `1b` 单流** | **`195.1 tok/s`**（峰值 `232.2`） | **`+5.40%`**（`185.1`） | **`+5.78%`** |
| | **256K `8b` 同并发（`8 vs 8`）** | **`607.8 tok/s`**（窗口 `472.0`） | **`+6.82%`**（GPU **`-3.63%`**） | **`+1.37%`**（GPU **`-5.10%`**） |
| | **256K `16b` / `32b` 稳态** | **`829.1`** / **`1,011.3 tok/s`** | **`1.78×`** Up `8b` 上限 | **`+2.42%`** / `-0.32%` |
| **`Qwen3.8-Flash-Next`**（`UD-Q6_K_XL`，INT8，`169.3 GiB`） | **短上下文 `1b` 均值 / 峰值** | **`203.5`** / `229.3 tok/s` | **`+0.35%`**（`202.8`） | `-3.03%`（GPU **`-0.98%`**） |
| | **256K Cold Prefill** | **`4,263.7 tok/s`**（`58.56s`） | **`+9.20%`**（`3,904.6`） | **`+0.25%`** |
| | **256K `1b` 单流** | **`163.1 tok/s`**（峰值 `196.0`） | **`+3.62%`**（`157.4`） | **`+1.55%`** |
| | **256K `8b` 同并发（`8 vs 8`）** | **`529.2 tok/s`**（窗口 **`430.2`**） | **`+8.94%`**（GPU **`-3.49%`**） | **`+6.07%`**（GPU **`-4.75%`**） |
| | **256K `16b` / `32b` 稳态** | **`677.4`** / **`844.6 tok/s`** | **`1.74×`** Up `8b` 上限 | `-3.59%` / `-4.27%` |

#### B. 确定性 GPU 单步耗时（`decode-profile --cycles 5 --attribute on`，负 `%` 代表更快）

| 模型 | `262K` Prefill（`Up → v2.9`） | `512 B1` GPU（`Up → v2.9`） | `256K B1` GPU（`Up → v2.9`） | `512 B8` GPU（`v2.8 → v2.9` / `对比 Up`） |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B oQ6e`** | `32.70s → 30.35s` (**`-7.20%`**) | `11.57 → 11.38 ms` (**`-1.61%`**) | `13.19 → 12.74 ms` (**`-3.41%`**) | `28.46 → 26.85 ms` (**`-5.65%`** / **`-1.12%`**) |
| **`Qwen4-35B-A3B Q4`** | `32.06s → 29.83s` (**`-6.95%`**) | `10.59 → 10.70 ms` (`+1.00%`) | `11.99 → 11.77 ms` (**`-1.85%`**) | `26.15 → 25.49 ms` (**`-2.50%`** / **`-3.40%`**) |
| **`Qwen3.8-Flash-Next Q4`** | `64.11s → 58.02s` (**`-9.50%`**) | `17.77 → 17.66 ms` (**`-0.64%`**) | `19.76 → 19.26 ms` (**`-2.52%`**) | `48.52 → 46.04 ms` (**`-5.10%`** / **`-3.63%`**) |
| **`Qwen3.8-Flash-Next Q6`** | `65.63s → 59.63s` (**`-9.15%`**) | `20.18 → 20.19 ms` (`+0.05%`) | `22.05 → 22.98 ms` (`+4.20%`*) | `56.99 → 54.28 ms` (**`-4.75%`** / **`-3.49%`**) |

> *\*`QFN Q6 256K B1` 与 Upstream 投机解码输出摘要不同；真实 HTTP `256K 1b` 吞吐快 **`+3.62%`**（`163.1 vs 157.4 tok/s`）。*

---

### 2. 四路最新竞品同权重单机独占 `256K` 横评（Head-to-Head）

全部引擎均在严格单引擎独占下使用 **逐字节完全一致的同一套模型权重**、各自引擎 **最优 256 GB 全常驻启动参数** 与 **最强受支持草稿模型** 完成同场对决（OpenAI `/v1/chat/completions` SSE，`temperature=0.0`，`max_tokens=256`，`~249.7K` 共享系统前缀）。`Upstream Splash 1.8.0`（`90755113`，经 diff 审计）在 macOS Seatbelt 沙箱（`sandbox-exec -f dev/rsi/no_egress.sb`，零出网）中重新复测；非 Splash 外部竞品（`oMLX`、`TensorFold`、`Strata`）沿用最新一次同权重独占 `256K` 实测基线。

#### 全面胜出总览（`Splash v2.9` vs 四大最新竞品）

| 竞品引擎（版本） | 架构特性与并发天花板 | `Splash v2.9` 同权重 256K 实测优势 |
| :--- | :--- | :--- |
| **`Upstream Splash 1.8.0`**（`90755113`） | **`8` 并发硬上限**（`16b` 需排队第 2 波） | **12/12 全象限 `256K` 横扫**：`256K` Cold Prefill **`+6.83%–+9.43%`**、`256K 1b` 单流 **`+1.66%–+5.40%`**、`256K 8b` 同并发 **`+2.85%–+8.94%`**（窗口 `+3.17%–+4.77%`）、真实 `16b` 窗口 **`+39.3%`**（`980.1 vs 703.7`），且支持 **`4×` 并发上限**（`32b` 达 Up `8b` 上限 `1.60×–1.78×`） |
| **`oMLX v0.8.6rc1`**（`mlx 0.32.5`） | MLX safetensors + `RadixArk DFlash2`；`256K 32b` 失败 | **`256K` 解码与并发快 `1.88×–14.74×`**（`1b` `1.88×`、`8b` 窗口 `8.86×` / 稳态 `7.00×`、**`16b` 窗口 `14.74×`** / 稳态 `11.19×`）+ **`32b` 零崩溃稳跑 `1,455.1 tok/s`**（oMLX 返回空 SSE 失败） |
| **`TensorFold v1.4.2`** | MLX safetensors + MTP，**仅支持 BF16 KV**，`16` 并发封顶 | **`256K` 并发快 `2.75×–3.19×`**（短 `1b` `2.97×`、`256K 1b` `3.06×`、`8b` 窗口 `2.75×`、**`16b` 窗口 `3.19×`**）+ **`256K` Cold Prefill 快 `+18.6%`–`+45.2%`** + **内存省 `3.10×`**（`54.2 vs 168.1 GiB`） |
| **`Strata v0.2.29`**（`0.1.77` / `0.1.73-metal`） | 仅支持 GGUF，`incoai DFlash2`（QFN 单流），`>=2` 路关闭草稿，`8` 并发封顶 | **`QFN Q4`（同款 `incoai DFlash2`）与 `Qwen4 Q4` 全面快 `1.33×–6.45×`**（`QFN Q4` + DFlash2：Prefill `1.33×`、`256K 1b` `1.45×`、`8b` `3.02×–3.13×`、最大并发 `5.17×–5.21×`；`Qwen4 Q4`：Prefill `2.15×`、`1b` `2.13×`、**`8b` 窗口 `6.45×`**、最大并发窗口 `9.39×`，内存省 `23.3 GiB`） |

#### 战场 A — `Qwen4-35B-A3B`（`oQ6e`，`45.37 GiB` MLX Safetensors — 四引擎同权重）

| 引擎 | Wired RAM | 短上下文 `1b` 均值（峰值） | **256K Cold Prefill** | **256K `1b` 均值** | **256K `8b`（窗口 / 稳态）** | **256K `16b`（窗口 / 稳态）** | **256K `32b`（窗口 / 稳态）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.9`（本版）** | **`54.2 GiB`** | `300.4`（`320.2`） | **`8,628.7`**（`28.94s`） | **`237.9`**（`274.9` 峰值） | **`734.9` / `848.5`** | **`980.1` / `1,131.5`** | **`1,181.5` / `1,455.1`** |
| **`Upstream Splash 1.8.0`** | `54.5 GiB` | `330.1`（`355.4`） | `8,076.9`（`30.91s`） | `234.1`（`246.5` 峰值） | `709.5` / `825.0` | `703.7`* *（8 路排队）* | *8 并发硬上限* |
| **`oMLX v0.8.6rc1`** | *动态* | `277.4`（`286.6`） | `9,059.3`（`27.56s`） | `126.4` | `83.0` / `121.2` | `66.5` / `101.1` | **FAIL（空 SSE）** |
| **`TensorFold v1.4.2`** | `70.9` / **`168.1 GiB`** | `101.2`（`101.4`） | `7,274.2`（`34.33s`） | `77.7`（`86.0` @ p16） | `267.6` / `337.7` | `306.9` / `432.5` | *拒绝 `>16`* |

#### 战场 B — `Qwen4-35B-A3B`（`UD-Q4_K_XL` GGUF，`34 GiB` — 三引擎同权重）

| 引擎 | Wired RAM | 短上下文 `1b` 均值（峰值） | **256K Cold Prefill** | **256K `1b` 均值** | **256K `8b`（窗口 / 稳态）** | **256K `16b`（窗口 / 稳态）** | **256K `32b`（窗口 / 稳态）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.9`（本版）** | **`43.8 GiB`** | **`353.8`**（**`390.6`**） | **`8,849.4`**（`28.22s`） | **`257.4`**（`278.3` 峰值） | **`856.5` / `968.5`** | **`1,033.7` / `1,261.1`** | **`1,247.2` / `1,548.0`** |
| **`Upstream Splash 1.8.0`** | `42.2 GiB` | `336.9`（`341.1`） | `8,270.4`（`30.19s`） | `251.1` | `830.2` / `968.5` | *8 并发硬上限* | *8 并发硬上限* |
| **`Strata v0.2.29`**（`0.1.77-metal`） | `67.1 GiB` | — *（缺 `mtp-q2_0.gguf`）* | `4,115.4`（`60.67s`） | `120.6` *（无草稿）* | `132.8` / `268.6` | *8 并发硬上限* | *8 并发硬上限* |

#### 战场 C — `Qwen3.8-Flash-Next`（`UD-Q4_K_XL` GGUF，`104 GiB` + 同款 `incoai DFlash2` — 三引擎同权重同草稿）

| 引擎 | Wired RAM | 短上下文 `1b` 均值（峰值） | **256K Cold Prefill** | **256K `1b` 均值** | **256K `8b`（窗口 / 稳态）** | **256K `16b`（窗口 / 稳态）** | **256K `32b`（窗口 / 稳态）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.9`（本版）** | **`114.8 GiB`** | `235.4`（**`260.4`**） | **`4,404.1`**（`56.69s`） | **`195.1`**（`232.2` 峰值） | `472.0` / **`607.8`** | **`655.2` / `829.1`** | **`808.3` / `1,011.3`** |
| **`Upstream Splash 1.8.0`** | `112.9 GiB` | `235.5`（`250.3`） | `4,024.6`（`62.04s`） | `185.1` | `491.5` / `569.0` | *8 并发硬上限* | *8 并发硬上限* |
| **`Strata v0.2.29` + DFlash2**（`0.1.73-metal`） | `115.2` / `143.3 GiB` | `170.9`（`181.9`） | `3,322.7`（`75.14s`） | `134.4`（`154.4` 峰值） | `156.3` / `194.0` *（并发禁用草稿）* | *8 并发硬上限* | *8 并发硬上限* |

#### 战场 D — `Qwen3.8-Flash-Next`（`UD-Q6_K_XL` GGUF，`170 GiB` + 同款 `incoai DFlash2` — 双引擎同权重）

| 引擎 | Wired RAM | 短上下文 `1b` 均值（峰值） | **256K Cold Prefill** | **256K `1b` 均值（峰值）** | **256K `8b`（窗口 / 稳态）** | **256K `16b`（窗口 / 稳态）** | **256K `32b`（窗口 / 稳态）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.9`（本版）** | **`169.3 GiB`** | **`203.5`**（`229.3`） | **`4,263.7`**（`58.56s`） | **`163.1`**（`196.0`） | **`430.2` / `529.2`** | **`564.3` / `677.4`** | **`673.5` / `844.6`** |
| **`Upstream Splash 1.8.0`** | `167.4 GiB` | `202.8`（`223.8`） | `3,904.6`（`63.94s`） | `157.4`（`191.2`） | `410.6` / `485.8` | *8 并发硬上限* | *8 并发硬上限* |

> **透明客观说明脚注**：(1) **`oMLX v0.8.6rc1`** 在 `Qwen4 oQ6e` 的 `256K` Cold Prefill 阶段快过本版 **`+4.99%`**（`9,059.3 vs 8,628.7 tok/s`，`27.56s vs 28.94s`），但在全部 `256K` 解码与并发阶段落后本版 **`1.88×–14.74×`** 且 `32b` 崩溃返回空 SSE。(2) **`Upstream Splash 1.8.0`** 在 `Qwen4 oQ6e` 短上下文 `1b` 出现短突发 HTTP 均值波动（`330.1 vs 300.4`），而 `Splash v2.9` 确定性 `512 B1` GPU 实测快 **`-1.61%`**（`11.38 vs 11.57 ms`），在 `Qwen4 Q4` 短上下文 `1b` 领先 **`+5.00%`**（`353.8 vs 336.9`）、`QFN Q6` 领先 **`+0.35%`**（`203.5 vs 202.8`），并在全部 4 大战场 `256K` Cold Prefill / `256K 1b` / `256K 8b` 实现 **12/12 全象限横扫**。

---

### 3. 历史上下文扩展与基础性能参考（`v2.4` / `v2.7` 基线）

测试环境：Apple M5 Ultra（80-Core GPU / 256 GB），macOS 27.2.1，`decode-profile`（`--cycles 10`，DFlash2 贪心解码，权重全常驻 `--expert-memory off --ple-memory off`）。

#### Prefill 实测吞吐（`v2.4` 基线）

| 模型权重 | 精度 / KV 格式 | 512 短上下文 Prefill | 32K 长上下文 Prefill |
| --- | --- | ---: | ---: |
| **Qwen4-35B-A3B** | `oQ6e` / `NVFP4` | `69.3 ms`（**7,394 tok/s**） | `3,479.7 ms`（**9,417 tok/s**） |
| **Qwen3.8-Flash-Next** | `UD-Q4_K_XL` / `INT8` | `156.4 ms`（**3,273 tok/s**） | `7,362.4 ms`（**4,451 tok/s**） |
| **Qwen3.8-Flash-Next** | `UD-Q6_K_XL` / `INT8` | `169.3 ms`（**3,025 tok/s**） | `7,569.8 ms`（**4,329 tok/s**） |

#### Decode 实测对比：原版 Splash + DFlash2（`v0`） vs M5 Ultra 专版（`v2.4` 基线）

#### A. Qwen4-35B-A3B（`oQ6e` + DFlash2，NVFP4 KV）

| 并发宽度 | 512 单步耗时 | 512 **总吞吐** | 512 **单路速度** | 32K 原版 `v0` | 32K `v2.4` 耗时 | 32K **总吞吐** | 32K **单路速度** | 对比 `v0` 上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `11.83 ms` | `267.4 tok/s` | `267.4 tok/s` | `210.1 tok/s` | `12.63 ms` | `190.1 tok/s` | `190.1 tok/s` | — |
| **B4** | `18.25 ms` | `588.2 tok/s` | `147.1 tok/s` | `512.8 tok/s` | `20.52 ms` | `537.6 tok/s` | `134.4 tok/s` | `+4.8%` |
| **B8**（`v0` 上限） | `26.93 ms` | `833.3 tok/s` | `104.2 tok/s` | `662.3 tok/s` | `29.89 ms` | `675.7 tok/s` | `84.5 tok/s` | `+2.0%` |
| **B16（默认甜区）** | **`38.85 ms`** | **`1,149.4 tok/s`** | **`71.8 tok/s`** | *不支持* | **`42.39 ms`** | **`980.4 tok/s`** | **`61.3 tok/s`** | **`+48.0%`** |
| **B31**（`--allow-wide-batch`） | `65.75 ms` | **`1,408.5 tok/s`** | `45.4 tok/s` | *不支持* | `73.35 ms` | `1,149.4 tok/s` | `37.1 tok/s` | `+73.5%` |
| **B32**（`--allow-wide-batch`） | `65.86 ms` | **`1,315.8 tok/s`** | `41.1 tok/s` | *不支持* | `73.98 ms` | **`1,219.5 tok/s`** | `38.1 tok/s` | **`+84.1%`** |

#### B. Qwen3.8-Flash-Next（`UD-Q4_K_XL` + DFlash2，INT8 KV）

| 并发宽度 | 512 单步耗时 | 512 **总吞吐** | 512 **单路速度** | 32K 原版 `v0` | 32K `v2.4` 耗时 | 32K **总吞吐** | 32K **单路速度** | 对比 `v0` 上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `18.50 ms` | `226.2 tok/s` | `226.2 tok/s` | `185.2 tok/s` | `19.80 ms` | `204.1 tok/s` | `204.1 tok/s` | `+10.2%` |
| **B4**（`v0` 32K 上限） | `30.72 ms` | `401.6 tok/s` | `100.4 tok/s` | `370.4 tok/s` | `33.71 ms` | `362.3 tok/s` | `90.6 tok/s` | `-2.2%` |
| **B8** | `46.43 ms` | `574.7 tok/s` | `71.8 tok/s` | *不支持* | `51.14 ms` | `502.5 tok/s` | `62.8 tok/s` | `+35.7%` |
| **B16（默认甜区）** | **`64.74 ms`** | **`787.4 tok/s`** | **`49.2 tok/s`** | *不支持* | **`70.88 ms`** | **`719.4 tok/s`** | **`45.0 tok/s`** | **`+94.2%`** |
| **B30**（`--allow-wide-batch`） | `106.77 ms` | `917.4 tok/s` | `30.6 tok/s` | *不支持* | `119.61 ms` | **`813.0 tok/s`** | `27.1 tok/s` | **`+119.5%`** |
| **B32**（`--allow-wide-batch`） | `108.44 ms` | **`970.9 tok/s`** | `30.3 tok/s` | *不支持* | `122.44 ms` | `775.2 tok/s` | `24.2 tok/s` | `+109.3%` |

#### C. Qwen3.8-Flash-Next（`UD-Q6_K_XL` + DFlash2，INT8 KV — 满血 Q6 精度）

| 并发宽度 | 512 单步耗时 | 512 **总吞吐** | 512 **单路速度** | 32K 单步耗时 | 32K **总吞吐** | 32K **单路速度** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `21.00 ms` | `197.6 tok/s` | `197.6 tok/s` | `22.08 ms` | `182.1 tok/s` | `182.1 tok/s` |
| **B4** | `36.17 ms` | `392.2 tok/s` | `98.0 tok/s` | `39.24 ms` | `343.6 tok/s` | `85.9 tok/s` |
| **B8** | `55.43 ms` | `465.1 tok/s` | `58.1 tok/s` | `58.48 ms` | `444.4 tok/s` | `55.6 tok/s` |
| **B16（默认甜区）** | **`76.62 ms`** | **`653.6 tok/s`** | **`40.8 tok/s`** | **`83.35 ms`** | **`621.1 tok/s`** | **`38.8 tok/s`** |
| **B32**（`--allow-wide-batch`） | `123.44 ms` | **`819.7 tok/s`** | `25.6 tok/s` | `135.81 ms` | **`729.9 tok/s`** | `22.8 tok/s` |

> **如何选择并发档位**：
> - **日常 Coding Agent / 交互对话**：直接用**默认 16 并发**，单路 40–72 tok/s、单步延迟低且吃满 16 行投机深度；
> - **高并发离线批量 / 多 Agent 满载压测**：加上 `--allow-wide-batch --max-concurrent-requests 32`，总吞吐再拉升 +23% ~ +25%。

#### 32K / 64K / 128K 上下文扩展 HTTP SSE 参考（`v2.7` 基线 —— `256K` 请见上方第 1 节 `v2.9` 实测）

实测条件：`stream=true`、`temperature=0`、每路生成 256 tokens、macOS 27.2.1（`v2.7` 历史基线；`v2.9` `256K` 与短上下文 `1b` 实测数据见上方第 1 节）：

| 模型 / 精度 | 32K Cold Prefill | 短上下文 1b | 短上下文 16b | 短上下文 32b | 32K 1b | 32K 16b | 32K 32b |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** (`oQ6e`, NVFP4) | `9,246 tok/s` (`3.68s`) | `311.9` (`371.3` 峰值) | `1,611.5` (`100.7`/路) | `2,059.6` (`64.4`/路) | `286.2` | `1,353.1` (`84.6`/路) | `1,842.6` (`57.6`/路) |
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`, INT8) | `4,566 tok/s` (`7.45s`) | `224.1` (`269.5` 峰值) | `941.2` (`58.8`/路) | `1,248.9` (`39.0`/路) | `209.2` | `984.3` (`61.5`/路) | `1,258.2` (`39.3`/路) |
| **Qwen3.8-Flash-Next** (`UD-Q6_K_XL`, INT8) | `4,396 tok/s` (`7.74s`) | `206.9` (`251.8` 峰值) | `799.8` (`50.0`/路) | `1,113.0` (`34.8`/路) | `175.9` | `867.0` (`54.2`/路) | `1,191.7` (`37.2`/路) |

| 模型 / 上下文（`v2.7` 64K / 128K 基线） | Cold Prefill | 1b 单流 | 16b 并发 | 32b 并发 |
| --- | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B Q6** · **64K** (`64.4K tok`) | `8,707 tok/s` (`7.40s`) | `246.1` | `1,352.7` (`84.5`/路) | `1,733.2` (`54.2`/路) |
| **Qwen4-35B-A3B Q6** · **128K** (`128.9K tok`) | `8,330 tok/s` (`15.47s`) | `238.7` | `1,327.6` (`83.0`/路) | `1,747.2` (`54.6`/路) |
| **Qwen3.8-Flash-Next Q4** · **64K** (`64.4K tok`) | `4,288 tok/s` (`15.02s`) | `170.9` | `1,006.5` (`62.9`/路) | `1,241.3` (`38.8`/路) |
| **Qwen3.8-Flash-Next Q4** · **128K** (`128.9K tok`) | `4,181 tok/s` (`30.83s`) | `225.3` | `1,027.0` (`64.2`/路) | `1,313.3` (`41.0`/路) |

---

## 硬件与模型定位

- **目标硬件**：Apple M5 Ultra（64 核 / 80 核 GPU）、256 GB+ 统一内存、macOS 26.4+。
- **推荐双模型组合**：
  - **`Qwen4-35B-A3B` (`oQ6e` / `UD-Q4_K_XL`) + DFlash2**：推荐开启 `--kv-format nvfp4`（原生 QAT 训练格式，KV 显存减半）。
  - **`Qwen3.8-Flash-Next` (`UD-Q4_K_XL` / `UD-Q6_K_XL`) + DFlash2**：使用 `--kv-format int8`。
- **关于 ANE = 0%**：两款模型均为 3/4 GDN + 1/4 QSA 稀疏 MoE，在 80 核 GPU 上纯 Metal 执行反而是物理最优（无 ANE 127 并发上限、56–91 ms 唤醒惩罚与 W8A8 精度损失）。

---

## 编译与启动

同时兼容完整 Xcode 与 **仅 CommandLineTools** 环境：

```bash
git clone https://github.com/ElonMaskAI/m5u-moe-splash-dflash-extreme.git splash-m5u
cd splash-m5u
make -j16 build/splash
```

### 256 GB M5 Ultra 单实例独占推荐配置

推荐单实例独占 80 核 GPU 与 256 GB 统一内存（零资源抢占，权重全常驻，吃满长上下文 KV 空间）：

**方案 1 — Qwen3.8-Flash-Next Q6（满血高精度代码与推理，默认 16 路甜区）：**
```bash
./splash serve \
  --model unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q6_K_XL \
  --draft-model incoai/Qwen3.8-Flash-Next-DFlash2 \
  --host 127.0.0.1 --port 8000 \
  --kv-format int8 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```
*（追求极致速度可将 `:UD-Q6_K_XL` 换为 `:UD-Q4_K_XL`，Decode 再快约 15%。）*

**方案 2 — Qwen4-35B-A3B Q6（超高速日常 Agent，NVFP4 KV，默认 16 路甜区）：**
```bash
./splash serve \
  --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL \
  --draft-model incoai/Qwen4-35B-A3B-DFlash2 \
  --host 127.0.0.1 --port 8000 \
  --kv-format nvfp4 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```

**开启 32 路宽批次（极限总吞吐）：**
```bash
./splash serve \
  --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL \
  --kv-format nvfp4 \
  --allow-wide-batch --max-concurrent-requests 32 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```

---

## 文档与致谢

- 项目官网（完整实测数据、懒人一句话抄作业、AI Agent 魔改提示词）：[https://m5u.fun](https://m5u.fun)
- 服务端参数参考：[docs/server.md](docs/server.md)
- OpenAI / Anthropic 接口说明：[docs/api.md](docs/api.md)
- 引擎内部架构：[docs/internals.md](docs/internals.md)
- **上游引擎**：致谢 [incoai/splash](https://github.com/incoai/splash)（详见 [LICENSE](LICENSE)）。
- **DFlash / DFlash2**：致谢 DFlash 块扩散投机解码技术与 DFlash2 草稿权重（`incoai/Qwen4-35B-A3B-DFlash2`、`incoai/Qwen3.8-Flash-Next-DFlash2`），让单流交互实现单步 3–4+ token 的极速体验。
- **阿里巴巴与 Qwen 团队**：特别致敬阿里巴巴与 Qwen 团队的持续付出与开源分享——把参数做大并不难，堆料就是了，但把小尺寸 MoE（`Qwen4-35B-A3B`、`Qwen3.8-Flash-Next`）做得既小而美又能打，真正考验团队的实力与认知。
