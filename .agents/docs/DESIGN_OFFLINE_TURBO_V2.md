# OfflineTurbo V2：离线超分全栈极限提速架构设计（Wave 1–Wave 4）

> **日期**：2026-12-10 · **基线**：`P3-D + M4`（SM8750 Direct C++ QNN ION + 400ms HTP Debounced Idle + `OfflineTurboPipeline`）  
> **目标平台**：Qualcomm Snapdragon 8 Elite（`SM8750` / Hexagon v79 8 MB VTCM / Adreno 830 / Oryon 8 核 / VPU 硬件 HEVC·HEIF）并向后兼容通用 arm64 Android 设备  
> **实施状态**：Wave 1 与 Wave 2 立即落地并上 `SM8750` 真机实测验收；Wave 3 与 Wave 4 列入离线训练/蒸馏实验室路线图。

---

## 1. 现状瓶颈解剖与 2024–2026 顶会前沿差距

### 1.1 SM8750 实测基线与 Mobile AI 2026 天花板对比

| 方案 / 模型 | 输入 → 输出 | 精度 / 架构 | 实测耗时 | 单 LR 像素耗时 | 关键瓶颈归因 |
| :--- | :--- | :--- | :-: | :-: | :--- |
| **MAI 2026 #1 AntYSP `LiteRF`** (`arXiv:2611.00963`) | `720×1280 → 2160×3840` (3×) | INT8 `W8A8` / 4×RepConv 32ch | `4.33 ms` (SM8850) | `4.7 ns/px` | 全帧零重叠 + 纯 INT8 HMX + 重参数单路 |
| **MAI 2026 #3 Z6 `RCENet`** (`arXiv:2611.00963`) | `720×1280 → 2160×3840` (3×) | INT8 `W8A8` / S2D + RepConv 32ch | `5.49 ms` (SM8850) | `6.0 ns/px` | Space-to-Depth 降 4× 特征面积 + QAT 裁剪 |
| 仓库 `uc_x2` (P3-D SM8750) | `480×704 → 960×1408` (2×) | `W8A16` QDQ / `T=256` | `30.0 ms` | `88.8 ns/px` | 同步 `B=1` + 重叠浪费 + 离线编码反压 |
| 仓库 `av3_x3` (P3-D SM8750) | `480×704 → 1440×2112` (3×) | `W8A16` QDQ / `T=192` | `46.0 ms` | `136.1 ns/px` | 63.6% 重叠冗余 + `W8A16` 半速 HMX |
| 仓库 `av3_x2` (P3-D SM8750) | `1200×1700 → 2400×3400` (2×) | `W8A16` QDQ / `T=256` (48 tiles) | `200.3 ms` | `98.2 ns/px` | 54.2% 重叠浪费 + 漫画四边留白未裁切 |
| 仓库 `cugan_x4` (P3-D SM8750) | `480×704 → 1920×2816` (4×) | 原生 `FP16` / `T=192` | `147.3 ms` | `435.9 ns/px` | `SEBlock` QDQ 屏障被迫退守 `FP16` |
| 仓库 `a6b_x4` (P3-D SM8750) | `480×704 → 1920×2816` (4×) | `W8A16` QDQ / `T=160` (24 tiles) | `402.7 ms` | `1,191.7 ns/px` | **81.8% 重叠浪费** + 6-RRDB 90 路 Concat 访存 |

### 1.2 源码审计定位的 6 项离线专属瓶颈

1. **Stage 3 编码墙与意外串行锁（`OfflineTurboPipeline.kt`）**：
   - `LARGE_WEBP_SERIALIZE_PIXELS = 8_000_000L` 将所有 `≥ 8 MP` 页面（几乎涵盖全部 2× `1200×1700` 与 4× 大图）锁在单把 `largeEncodeLock` 上串行编码；
   - `EhOfflinePrefetch` / `EhOfflineWebpEnc` / `EhOfflineCommit` 线程全量钉死在 `THREAD_PRIORITY_BACKGROUND`（EAS 绑小核）；
   - 默认仍采用 `libwebp method=2`，单张 8–16 MP 大图 CPU 编码耗时 `100–250 ms`，在 `MAX_IN_FLIGHT_ENCODES = 2` 下直接反压堵死 Stage 2 NPU。
2. **Tile 外边界填充与重叠冗余（`TilePlan.kt`）**：
   - 首块 `k=0` 使用 `srcStart = -effOverlapIn`，强行在图像物理左/上边缘外扩并丢弃 `overlapOut` 有效宽度；末块右/下物理边缘同样丢弃 `marginOut`；
   - 漫画页四周大面积纯白/纯黑页边跨格切分导致 `TILE_SOLID` 失配，被迫整块上 NPU。
3. **压缩包二次落盘写放大（`OfflineEnhanceService.kt`）**：
   - `.zip/.cbz/.7z` 每页均先解压写临时文件 `entry_*.src`，再由 `BitmapFactory.decodeFile` 读回并删除，平白翻倍 Flash I/O。
4. **跨页锚点缓存容量墙（`OfflineStaticAnchorCache`）**：
   - 仅 2 槽 RAM 锚点，交错排列的 CG 差分集（`A1, B1, A2, B2`）或跨多页重复背景完全失效；穿插单张动图会清空全部静态池与锚点缓存。
5. **QNN HTP 底层并发与长时温控短板（`sr_qnn.cpp`, `ImageEnhanceManager.kt`）**：
   - `contextCreateFromBinary` 未传 `QNN_CONTEXT_CONFIG_ASYNC_EXECUTION_QUEUE_DEPTH`（导致此前 `QnnGraph_executeAsync` 返回 `1000 NOT_SUPPORTED`），且未传 `PERSISTENT_BINARY` 与 `USE_EXTENDED_UDMA`；
   - 未利用 `QnnGraph.h` 规范的 **Batch Multiple (`B = 2/4`)** 批处理推理分摊权重读取与 FastRPC 往返；
   - 离线千页批处理沿用交互式 `Burst`（`0xA0 MAX_VOLTAGE_CORNER` + `rpcPollingTime = 9999` 忙等自旋），据 `POMACS 2026 (arXiv:2607.05475)` 与 `MLSys 2026 CORE`，CPU 轮询白耗 30% SoC 功耗，迅速触发 `THERMAL_STATUS_MODERATE` 跌落 `BALANCED` 并锁死 60 秒冷却。
6. **编码器格式单一导致 CPU 长期瓶颈**：
   - 99% 离线静态输出为不透明图像，但仍由 CPU 单线程/双线程跑 `libwebp` 软件压缩，未利用 Android `libjpeg-turbo` NEON SIMD 或 SM8750 高通硬件 VPU HEIF（`MediaCodec` HEVC Intra + `MediaMuxer(MUXER_OUTPUT_HEIF)`）。

---

## 2. 2024–2026 核心学术与工程支撑

- **移动端 4K NPU SR 与架构定律**：[MAI 2026 (`arXiv:2611.00963`)](https://arxiv.org/html/2611.00963)、[MAI 2025 (CVPRW'25)](https://openaccess.thecvf.com/content/CVPR2025W/MAI/papers/Ignatov_Quantized_Image_Super-Resolution_on_Mobile_NPUs_Mobile_AI_2025_Challenge_CVPRW_2025_paper.pdf)、[NTIRE 2026 ESR (`arXiv:2604.03198`)](https://arxiv.org/html/2604.03198)、[NTIRE 2026 Mobile Real-SR (`PLKSR-Rep`, `SRCHNet`)](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/papers/Li_The_First_Challenge_on_Mobile_Real-World_Image_Super-Resolution_at_NTIRE_CVPRW_2026_paper.pdf)、[ACCV 2024 `PlainUSR`](https://openaccess.thecvf.com/content/ACCV2024/papers/Wang_PlainUSR_Chasing_Faster_ConvNet_for_Efficient_Super-Resolution_ACCV_2024_paper.pdf)。
- **无损 INT8 / 低比特量化**：[CVPRW 2026 `Deploy-before-QAT`](https://openaccess.thecvf.com/content/CVPR2026W/MAI/papers/Nguyen_Efficient_INT8_Single-Image_Super-Resolution_via_Deployment-Aware_Quantization_and_Teacher-Guided_Training_CVPRW_2026_paper.pdf)、[NeurIPS 2024 `2DQuant`](https://proceedings.neurips.cc/paper_files/paper/2024/file/832b20b65f655587e9c0447860406a82-Paper-Conference.pdf)、[ICCV 2025 `Outlier-Aware PTQ`](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Outlier-Aware_Post-Training_Quantization_for_Image_Super-Resolution_ICCV_2025_paper.html)、[CVPR 2026 `Gradient Knows Best`](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_Gradient_Knows_Best_Mixed-Precision_Quantization_via_Gradient-Guided_Bit_Allocation_for_CVPR_2026_paper.html)。
- **动态分流与 CPU LUT 异构**：[WACV'25 / `arXiv:2608.15349` `ENAF`](https://arxiv.org/html/2608.15349v1)、[ECCV 2024 `PCSR`](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/00370.pdf)、[CVPR 2025 `AutoLUT`](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_AutoLUT_LUT-Based_Image_Super-Resolution_with_Automatic_Sampling_and_Adaptive_Residual_CVPR_2025_paper.html)、[ICCV 2025 `IM-LUT`](https://openaccess.thecvf.com/content/ICCV2025/html/Park_IM-LUT_Interpolation_Mixing_Look-Up_Tables_for_Image_Super-Resolution_ICCV_2025_paper.html)。
- **移动端 NPU 带宽、异构与温控 DVFS**：[MobiCom 2024 `FYE-SR`](https://pmc.ncbi.nlm.nih.gov/articles/PMC11931654/)、[POMACS 2026 (`arXiv:2607.05475`)](https://arxiv.org/html/2607.05475)、[OSDI 2026 `SERENO`](https://www.usenix.org/system/files/osdi26-xin.pdf)、[MLSys 2026 `CORE`](https://proceedings.mlsys.org/paper_files/paper/2026/file/136b9a13861308c8948cd308ccd02658-Paper-Conference.pdf)。
- **QNN HTP 官方 API 与图像编解码**：[ORT QNN EP 2.9 Docs](https://raw.githubusercontent.com/onnxruntime/onnxruntime-qnn/main/docs/execution_providers/QNN-ExecutionProvider.md)、`QnnContext.h` / `QnnGraph.h` / `QnnHtpGraph.h` / `QnnHtpPerfInfrastructure.h`、[PCS 2025 Codec Benchmark](https://fukushimalab.github.io/spcp/PCS2025_fukushima.pdf)。

---

## 3. 全栈六层正交架构

```mermaid
flowchart LR
  subgraph W1A["Wave 1A · 无锁解堵 & 零落盘预取"]
    S1["压缩包 <=16MiB 内存直解<br/>+ 动态大核优先级 (无阅读器时)"]
    S2["字节预算编码并发池 (<=128MiB)<br/>拆除 largeEncodeLock 串行锁"]
  end

  subgraph W1B["Wave 1B · 几何无损瘦身"]
    G1["TilePlan 外边界对齐<br/>(k=0 & 末块零外扩丢弃)"]
    G2["sr_tile.cpp NEON 0.05ms<br/>漫画四边纯色 Tight Content-ROI 裁剪"]
  end

  subgraph W1C["Wave 1C · 全画廊跨页复用 & 温控"]
    C1["K=64 全画廊 pHash 索引<br/>+ 磁盘锚点回读 (破 2-Slot 限制)"]
    C2["SustainedHigh DVFS 甜点<br/>(TURBO 0x80 + 零忙等自旋)"]
  end

  subgraph W2A["Wave 2A · QNN HTP 底层并发压榨"]
    Q1["3-Slot ION 环 + AsyncQueueDepth=3<br/>激活真 QnnGraph_executeAsync 流水"]
    Q2["PERSISTENT_BINARY + EXTENDED_UDMA<br/>+ Variable Batch (B=2/4 探测启用)"]
  end

  subgraph W2B["Wave 2B · 高速离线静态编码"]
    E1["不透明页高速编码:<br/>libjpeg-turbo SIMD / VPU 硬件 HEIF / WebP m=0"]
    E2["透明页自动走 native libwebp<br/>DirGalleryProvider 零重算全格式直读"]
  end

  S1 --> C1 --> G2 --> G1 --> Q1 --> Q2 --> C2 --> S2 --> E1 --> E2
```

---

## 4. Wave 1 详细工程设计（零重训立即落地）

### 4.1 拆除 Stage 1 / Stage 3 隐藏瓶颈（`OfflineTurboPipeline.kt` + `OfflineEnhanceService.kt`）

1. **字节预算动态并发信号量取代 `largeEncodeLock`**：
   - 删除 `largeEncodeLock` 全局串行锁；将 `ENCODE_WORKER_THREADS` 提升为 `min(4, max(2, availableProcessors / 2))`（SM8750 为 4 线程），`PREFETCH_QUEUE_CAPACITY` 增至 `2`，`OUTPUT_POOL_MAX_BYTES` 增至 `96 MiB`（`maxEntries = 4`），`SOURCE_POOL_MAX_BYTES` 增至 `32 MiB`（`maxEntries = 3`）；
   - 引入 `ByteBudgetGate(maxBytes = 128 MiB)`：每页按输出 Bitmap 字节数（至少 `4 MiB`、至多 `maxBytes` 封顶以防单张极限 `64 MP` 死锁）申请配额，编码释放 Bitmap 后立刻归还——保证两张 `16 MP`（`64 MB × 2 = 128 MB`）或四张 `6–8 MP` 大图**真正并行编码**，且峰值像素内存严格受控防 OOM。
2. **全流水线 Reader-First 动态大核提权**：
   - `EhOfflinePrefetch`、`EhOfflineWebpEnc`、`EhOfflineCommit` 及 `EhOfflineEnhanceWorker` 在每页开始时检查 `hasActiveReader()`：无活跃阅读器时设为 `THREAD_PRIORITY_DEFAULT`（全速 Oryon 大核）；检测到活跃阅读器立刻切回 `THREAD_PRIORITY_BACKGROUND` 礼让前台翻页。
3. **压缩包静态小页内存直解（免临时文件写放大）**：
   - 在 `OfflineEnhanceService.processArchiveSource` 中通过统一 `PrefetchedPageInput` 接口读取单页：仅解压一次至内存缓冲；若体积 `> 16 MiB` 或前 32 字节检出动图（GIF / Animated WebP），才落盘临时文件供 `mmap` 流式解码；常规静态页直接走 `InMemory(bytes)` 送 `BitmapFactory.decodeByteArray`，彻底消灭每页临时文件创建/落盘/读取/删除。

### 4.2 `TilePlan` 外边界对齐 + `sr_tile.cpp` NEON 漫画四边留白 Tight Content-ROI 裁剪

1. **`TilePlan.buildAxisSlices` 物理外边界零浪费**：
   - 对 `inputLen > tileSize` 轴，所有切片统一 `srcStart(k) = k * strideIn`：
     - 首块 `k = 0`：`srcStart = 0`, `dstStart = 0`, `validStart = 0`, `validLen = tileOutSize - marginOut`（比旧版多出完整 `+overlapOut` 有效宽度，与单块快路径 `srcStart = 0` 边界语义一致）；
     - 中间块 `k >= 1`：`srcStart = k * strideIn`, `dstStart = k * strideOut + marginOut`, `validStart = marginOut`, `validLen = tileOutSize - 2 * marginOut`；
     - 末块判定：`k * strideOut + tileOutSize >= outLen`，`dstStart = k * strideOut + marginOut`, `validLen = outLen - dstStart`（证明：`outLen > (k-1)*strideOut + tileOutSize` $\Rightarrow$ `validLen > 1.5 * overlapOut > overlapOut`，数学封闭无越界，2D Partition-of-Unity 恒等于 `1.0`）。
   - 同时为 `TilePlan.createForRoi(inputWidth, inputHeight, roiX, roiY, roiW, roiH, ...)` 提供子矩形排布入口：直接把 `srcX/Y` 平移至 `roiX/Y`、`dstX/Y` 平移至 `roiX*scale / roiY*scale`，无需分配裁剪临时 Bitmap。
2. **NEON `< 0.05 ms` 漫画四边留白检测与外框常数填充（`sr_tile.cpp`）**：
   - 新增 `sr_tile::detectTightContentRoiLocked` + `sr_tile::fillSolidMarginsLocked`：
     - 取左上角 `(0, 0)` 作为候选底色 `bgRgba`（允许各通道误差 `±2`，Alpha 误差 `±1`）；用 ARM64 NEON 从上/下/左/右四边向内扫描，定位紧致内容矩形 `[roiX0, roiY0, roiX1, roiY1]`；
     - 若整页均为纯色（`roiW <= 0 || roiH <= 0`）：直接全图 NEON 填充 `bgRgba` 返回（**`0` 次 NPU 调用**）；
     - 否则向外留 `2 px` 偶数安全边并比较 `TilePlan.createForRoi` 的 `tileCount` 与全图 `TilePlan.tileCount`：仅当严格省出 **`>= 1` 个 Tile** 时启用 ROI 路径（先填输出四周外框再跑裁剪网格，外框像素均为 `bgRgba`，模型边界 `clamp-to-edge` 精确命中同色背景，零接缝零画质损失）。

### 4.3 全画廊 `K=64` 感知哈希索引 + 磁盘锚点回读 + 动图窗口聚合

- 在 `OfflineStaticAnchorCache` 现有 2-Slot 热内存缓存外，维护轻量历史索引 `historyIndex`（上限 `K = 64`，每条仅存 `idx, w, h, scale, modelId, pHash64, coarse4x4Luma[16], outputFileName`）：
  - 当 2 个热 RAM 槽未命中时，扫描 `historyIndex` 中同 `(w, h, scale, modelId)` 且 `hamming(pHash64) <= 10`、`max(|coarseCur - coarseRef|) <= 18` 的最近候选；
  - 通过回调函数按需加载历史源图与已落盘的 `%08d.*` 增强图做精确 `TemporalFrameAnalyzer.analyzeDiff` 验证：若完全一致直接复制已落盘增强文件字节（`0 NPU + 0 编码`）；若脏块 `< 65%` 则提升进 `SLOT_RECENT` 并执行增量 CG-Diff 超分！
- 滑动窗口动静分离（仅在开启多页预取且非单页测试下安全启用）：第 1 页永远立即处理，其余页面支持把穿插的动图延后至每 16 页窗口末尾执行，避免单张动图反复清空静态 `OutputBitmapPool` 与 `OfflineStaticAnchorCache`。

### 4.4 长时批处理 `SustainedHigh` DVFS 温控甜点（`sr_qnn.cpp` + `ImageEnhanceManager.kt`）

- 在 `sr_qnn.cpp` 的 `HtpPerfProfile` 中新增 `SustainedHigh = 2`（将 `Burst` 顺延为 `3`；JNI 参数由 `boolean burstMode` 演进为 `int perfProfile`：`0=Balanced, 1=Burst, 2=SustainedHigh`）：
  - `SustainedHigh` 配置：`dcvsEnable = 0`, `powerMode = PERFORMANCE_MODE (0x10)`, `sleepLatency = 100`, `sleepDisable = 1`, `core/bus = TURBO (0x80)`, `rpcLat = 100`, **`rpcPol = 0`**（彻底消除 CPU 10 ms 忙等自旋功耗）, `hmxTo = 50000`, `HMX_V2 = hmxPickDefault=1`（随 TURBO 电压域协同不冲 MAX 红线）。
- `ImageEnhanceManager.resolveOfflinePerfModeForThermal()` 升级为三级平滑阶梯：
  - `THERMAL_STATUS_NONE`（常温无阅读器）：短队列/初始用 `burst`，当离线剩余页数较多或进入 `THERMAL_STATUS_LIGHT`（或 API 30+ `getThermalHeadroom(10) >= 0.72f`）平滑切换为 **`sustained_high`**；仅在 `>= THERMAL_STATUS_MODERATE` 才退至 `balanced`。

---

## 5. Wave 2 详细工程设计（QNN HTP 并发压榨 + 高速离线静态编码）

### 5.1 Direct C++ QNN HTP 异步队列 + 上下文优化 + Variable Batch 探测（`sr_qnn.cpp`）

1. **Context 创建配置升级（100% 遵循 `QnnContext.h` & `QnnHtpContext.h` ABI）**：
   - `QNN_CONTEXT_CONFIG_OPTION_PRIORITY = 1` (`HIGH = 200`)
   - `QNN_CONTEXT_CONFIG_ASYNC_EXECUTION_QUEUE_DEPTH = 4` (`{type = 0 (NUMERIC), depth = 3}`)
   - `QNN_CONTEXT_CONFIG_PERSISTENT_BINARY = 7` (`isPersistentBinary = 1`，将 `binData` 保留在 `NativeQnnSession` 内免除驱动二次拷贝)
   - `QNN_CONTEXT_CONFIG_OPTION_CUSTOM = 0` → `QNN_HTP_CONTEXT_CONFIG_OPTION_USE_EXTENDED_UDMA = 11` (`useExtendedUdma = true`)
   - 所有扩展配置按“全量组合 → 逐项降级 → 最小配置”容错重试，保证任何高通驱动版本绝不打开失败。
2. **3-Slot ION 环形队列 + 真 `QnnGraph_executeAsync` 流水**：
   - 将 `NativeQnnSession::kSlotCount` 从 `2` 升级至 `3`；
   - 按 `QnnGraph.h:918` 签名挂载 `v.graphExecuteAsync`，在 `asyncEnabled_` 为真时：
     - 连续向 HTP FIFO 投递 `Slot k` 与 `Slot k+1`（深度 2 在途），在 `Slot k` 正在 DSP 运算且 `Slot k+1` 已入队待命的同时，Host CPU 完成 `Slot k-1` 的 NEON 混成与 `Slot k+2` 的提取，真正消除 Tile 间 FastRPC 同步空泡；
     - 首次运行若 `graphExecuteAsync` 返回 `QNN_COMMON_ERROR_NOT_SUPPORTED (1000)`，自动原子置 `asyncEnabled_ = false` 并无缝回落 `NpuPipeWorker` 同步双缓冲路径。
3. **QNN HTP Variable Batch (`B = 2 / 4`) 懒探测批处理推理**：
   - 依据 `QnnGraph.h:682` Batch Multiple 规范：在单页 `dirtyNeuralCount >= 4` 时懒探测一次 `B = 2`（或 `B = 4`）ION 批缓冲（`dims[0] = B`）执行；若 SM8750 驱动支持且实测单 Tile 耗时严格快于 `B = 1`，即对剩余整批按 `B` 块打包提交（尾块 `< B` 走 `B = 1`）；若驱动返回 `UNSUPPORTED_FEATURE` 或验证未提速则永久标记 `batchProbeResult_ = 1` 零开销跳过。
4. **ORT 编译期参数增强（`OrtQnnUpscaler.kt`）与 `qnn-runtime` 升级评估**：
   - 编译期补充 `"extended_udma" to "1"`，并评估 `qnn-runtime:2.53.0` 与 `onnxruntime-android-qnn:1.29.0` 在 SM8750 上的兼容性与 16KB ELF 页对齐情况。

### 5.2 高速离线静态图像编码引擎（`OfflineFastImageEncoder` + `DirGalleryProvider`）

针对不透明静态输出（占离线任务 99%+），提供三级自适应高速编码引擎并将在 SM8750 上实测选定最优默认策略：

| 编码层级 | 产物格式 | 实现路径 | 预期 8–16 MP 编码耗时 | 画质 / 体积 / 兼容性 |
| :--- | :---: | :--- | :-: | :--- |
| **Fast SIMD JPEG**（默认不透明极速档） | `.jpg` | Android `Bitmap.compress(JPEG, 92)`（底层 `libjpeg-turbo` ARM64 NEON SIMD） | **`~10–25 ms`** | PSNR 44–46 dB（高于 WebP q90）；`DirGalleryProvider` **原生支持**，解码比 WebP 快 2–3× |
| **Hardware VPU HEIF**（可选/实测择优） | `.heic` | API 28+ `MediaCodec(image/vnd.android.heic / video/hevc)` + `EGL14 Surface` + `MediaMuxer(MUXER_OUTPUT_HEIF)` | **`~8–18 ms` (0% CPU)** | 体积比 WebP 再小 25%–35%；`DirGalleryProvider` 新增 `.heic` 扩展名原生 `BitmapFactory` 解码 |
| **Native `libwebp method=0/1`**（含透明通道及兜底） | `.webp` | `sr_anim.cpp` `nativeEncodeStaticWebp(q=90, method=0/1, thread=1)` | **`~35–75 ms`** | 完整保留 Alpha 透明通道，速度较原 `method=2` 提升 1.8×–2.8× |

> **向后兼容不变量**：
> - `OfflineEnhanceRecord` 与 `DirGalleryProvider` 均通过 `enhance_meta.json` 中的 `fileName`（`%08d.jpg` / `%08d.heic` / `%08d.webp` / `%08d.mp4`）零重算直读，旧版已生成的 `.webp` 产物 100% 兼容续跑与阅读；
> - `GalleryProvider2.SUPPORT_IMAGE_EXTENSIONS`（下载/原图保存链路）保持不动；仅在 `DirGalleryProvider.SUPPORT_LOCAL_READER_EXTENSIONS` 补充 `.heic`。

---

## 6. Wave 3 & Wave 4 后续演进路线图（离线实验室）

- **Wave 3（量化与动态路由）**：在 `tools/export_sr_onnx/` 新增 `Deploy-before-QAT W8A8` 流程（折叠后 3 阶段 QAT + 权重裁剪 + DCT 频域损失 + 尾部 `Min(x,255)`）攻克 `W8A8` 断层墙（HMX 2× 算力 + 50% VTCM）；去除 `Real-CUGAN` `SEBlock` FP16 屏障；在 `sr_tile.cpp` 集成 `Tier 1.5 CPU NEON AutoLUT` 并行吃单与重模型 `ENAF` 双模型分级路由。
- **Wave 4（领域蒸馏新架构）**：以 `APISR / Real-CUGAN / Anime 6B` 为教师，蒸馏出 NPU 亲和 `Space-to-Depth + RepConv / SPANV2` `W8A8` 极速学生族（`100–350 KB`），以及面向黑白漫的 `1-Channel Luma` 专模与彩图 `Y + 导向 UV` 解耦管线，冲击 `8–25 ms/页`。

---

## 7. SM8750 真机验收矩阵

| 验收维度 | 基准场景 | 验收门槛 |
| :--- | :--- | :--- |
| **常规漫画离线批处理** | 24 页 `1200×1700` 黑白+彩漫（含四边留白）`av3_x2` 2× | 端到端吞吐相对基线提升 **`≥ 2.0×–3.0×`**，编码反压归零 |
| **交错 CG 差分画集** | 20 页交错底图 `A1, B1, A2, B2, ...` `av3_x4` 4× | `K=64` 跨页索引命中率 **`≥ 70%`**，整包提速 **`≥ 4×`** |
| **重型模型离线批处理** | 12 页 `480×704` `a6b_x4` / `cugan_x4` 4× | 验证 `TilePlan` 外边界对齐 + 异步 QNN / Variable Batch + 高速编码收益 |
| **长时 100 页持续压力** | 100 页连续离线超分（测前 20 页 vs 末 20 页吞吐与温度） | `SustainedHigh` 无断崖掉速，0 OOM / 0 Native Crash |
| **画质与零重算直读** | 产物 Y-PSNR 对比 + `DirGalleryProvider` 打开超分区直读 | 留白 ROI 裁剪与旧全图 `PSNR ≥ 50 dB`；编码产物 `PSNR ≥ 43 dB`；超分区直读零重算、不触碰原图 |
| **构建与单测门禁** | JVM 单测 + `:app:assembleAppReleaseDebug` + `llvm-readelf` | 增强模块 JVM 单测 100% 通过；全部 arm64 `.so` `LOAD Align = 0x4000` (16KB) |

---

## 8. SM8750 真机实测验收结果（2026-12-10，PTP-AN70 / Hexagon v79 / Android 16）

### 8.1 QNN HTP 硬件特性实测结论（QAIRT 2.42.0 / core 2.32.0 / backend 5.41.0）

- **`QNN_CONTEXT_CONFIG_PERSISTENT_BINARY` + `QNN_HTP_CONTEXT_CONFIG_OPTION_INIT_ACCELERATION`**：SM8750 硬件原生支持并生效，热态 `contextCreateFromBinary` 降至 **`7 ms`**（`av3_x3` / `uc_x2`）、**`15–16 ms`**（`av3_x2` / `cugan_x4`）、**`21 ms`**（`av3_x4`）。
- **`QnnGraph_executeAsync`**：即使在 `contextCreateFromBinary` 传入 `QNN_CONTEXT_CONFIG_ASYNC_EXECUTION_QUEUE_DEPTH = 3` 成功创建上下文，Hexagon v79 HTP 对 ORT QNN EP 离线/在线编译图调用 `QnnGraph_executeAsync` 仍返回 `QNN_COMMON_ERROR_NOT_SUPPORTED (1000)`；已依据实测移除异步队列死代码与第 3 个多余 ION 槽位（节省 33% ION DMA 内存）。
- **Variable Batch `B = 2`**：SM8750 HTP 接受运行时 `dims[0] = 2`，但实测 6 款内置模型全部比 `2 × B=1` 略慢 **`0.3%–7.0%`**（如 `av3_x4`: `6158 µs vs 5744 µs`，`av3_x2`: `8704 µs vs 8312 µs`，`a6b_x4`: `31035 µs vs 30952 µs`），因 HTP O3 深度优先分块下 `B=1` 单 Tile 已打满 4×HVX+HMX 与 8 MB VTCM；已依据实测移除首帧 B=2 探针开销。
- **NEON 不透明度检测与零拷贝 `RefCountedBitmap` 锚点（真机剖析额外挖掘的两项关键提速）**：
  1. 对携带全 255 Alpha 通道的 RGBA PNG / `Bitmap.createBitmap`，在 `OrtQnnUpscaler` 入口通过 `NativeAnimBridge.isBitmapOpaque`（ARM64 NEON `vminvq_u8`）跳过标量 `unpremul + applyAlphaFromSrc` 路径，使 `av3_x4`（480×704）从 **`94.8 ms` 骤降至 `40.8 ms`（2.32×）**；
  2. `OfflineStaticAnchorCache` 升级为 `RefCountedBitmap` 引用计数共享输出 + `srcBitmap` 所有权零拷贝交换，并在 Stage 1 预计算 pHash/4×4 粗亮度，彻底消除 24 页 2400×3400 漫画在 Stage 2 NPU 线程上的 `~980 MB` 同步 `memcpy` 阻塞；
  3. `ImageEnhanceManager.resolveOfflinePerfMode()` 增加 2 秒温控缓存，仅在真实温控 `LIGHT` / `headroom ≥ 0.78` 时平滑降档至 `SustainedHigh`（避免冷机长批次被误降 30% 频率）。

### 8.2 单页 NPU 推理与 Tight Content-ROI 实测（对比 P3-D 基线）

| 模型 / 输入规格 | P3-D 基线 | Wave 1+2 实测（SM8750） | 变化 / 备注 |
| :--- | :-: | :-: | :--- |
| `uc_x2` (480×704 → 960×1408) | `30.0 ms` | **`14.3 ms`**（min `14 ms`） | **`2.10×`**（`-52.3%`，外边界对齐 9→6 tiles） |
| `av3_x3` (480×704 → 1440×2112) | `46.0 ms` | **`37.0 ms`**（`37,37,37,37`） | **`1.24×`**（`-19.6%`，15→12 tiles，0 抖动） |
| `av3_x4` (480×704 → 1920×2816, Burst) | `43.0 ms` | **`40.8 ms`**（min `40 ms`） | **`-5.1%`**（不透明 PNG 路径从 94.8→40.8 ms，`2.32×`）；`SustainedHigh` `52.3 ms` |
| `cugan_x4` (480×704 → 1920×2816) | `147.3 ms` | **`132.0 ms`**（`132,132,132,132`） | **`-10.4%`**（0 抖动） |
| `a6b_x4` (480×704 → 1920×2816) | `402.7 ms` | **`338.0 ms`**（min `335 ms`） | **`-16.1%`**（24→21 tiles） |
| `av3_x2` (1200×1700 留白漫画 → 2400×3400) | `200.3 ms` | **`147.5 ms`**（35 vs 48 tiles） | **`-26.4%`**，`ROI-vs-Full Y-PSNR = 60.57 dB` |

### 8.3 Stage 3 离线静态编码器真机横评（2400×3400 / 8.16 MP SR 输出）

| 编码档位 | 扩展名 | 编码耗时 | 解码耗时 | 文件大小 | Y-PSNR | 实测结论 |
| :--- | :---: | :-: | :-: | :-: | :-: | :--- |
| `LEGACY_WEBP_M2`（旧 M4 基线） | `.webp` | `289.3 ms` | `58.3 ms` | `452.7 KB` | `47.94 dB` | 慢 4.27×，旧版还有 `largeEncodeLock` 串行阻塞 |
| `FAST_WEBP_M1` | `.webp` | `319.3 ms` | `64.7 ms` | `516.4 KB` | `48.65 dB` | 略慢于 m=2（色度滤波权重） |
| `FAST_WEBP_M0`（透明图默认） | `.webp` | `239.7 ms` | `65.3 ms` | `532.3 KB` | `48.66 dB` | 透明图保留 Alpha 通道 |
| **`AUTO_FAST` SIMD JPEG q=92（默认）** | **`.jpg`** | **`67.7 ms`** | **`31.7 ms`** | `914.5 KB` | **`48.18 dB`** | **编码快 4.27×、阅读解码快 1.84×、PSNR 高于 WebP m=2** |
| `HARDWARE_HEIF`（`c2.qti.heic.encoder` + NEON YUV420） | `.heic` | **`59.7 ms`** | `75.3 ms` | **`257.5 KB`** | `42.76 dB` | 体积最小（-43% vs WebP），但每帧 Codec 实例开销高且解码较慢，保留为可选档 |

### 8.4 离线端到端批处理与零重算直读真机实测

| 场景 | 页数 & 规格 | 总耗时 | 均页耗时 / 吞吐 | 关键指标 |
| :--- | :--- | :-: | :-: | :--- |
| **24 页全独立留白漫画（`LEGACY_WEBP_M2`）** | 24p `1200×1700→2400×3400` `av3_x2` | `5171 ms` | `215.5 ms/p` (`4.64 p/s`) | `npu=3576ms, enc=6111ms, cgDiff=0, dup=0` |
| **24 页全独立留白漫画（`Wave 1+2 AUTO_FAST`）** | 24p `1200×1700→2400×3400` `av3_x2` | **`4677 ms`** | **`194.9 ms/p` (`5.13 p/s`)** | `npu=3555ms, enc=1520ms`（编码耗时 `-75.1%`），`ReaderCheck ok=true` |
| **20 页交错 CG 差分画集（A/B/C/D×5 交错）** | 20p `480×704→1920×2816` `av3_x4` | **`562 ms`** | **`28.1 ms/p` (`35.59 p/s`)** | **`dup=4, cgDiff=12, diskRecall=12`**（`K=64` 命中率 `100%`，`npu=236ms`） |
| **12 页重型模型 `cugan_x4`** | 12p `480×704→1920×2816` | **`2014 ms`** | **`167.8 ms/p` (`5.96 p/s`)** | `npu=1793ms, enc=435ms`（89% NPU 利用率） |
| **12 页重型模型 `a6b_x4`** | 12p `480×704→1920×2816` | **`5455 ms`** | **`454.6 ms/p` (`2.20 p/s`)** | `npu=5146ms, enc=561ms`（94.3% NPU 利用率） |
| **60 页连续压测（含复现页）** | 60p `1200×1700→2400×3400` `av3_x2` | **`5771 ms`** | **`96.2 ms/p` (`10.40 p/s`)** | `first20=212.2ms/p`, `last20=15.3ms/p`, `diskRecall=35`, **`thermal 0→0`** |
| **`DirGalleryProvider` 零重算直读检查** | `.jpg` & `.heic` 24p 目录 | — | — | **`.jpg` & `.heic` 均 `ok=true`、`metaPages=24/24`、`2400×3400` 完整解码** |

---

## 9. Wave 3 落地实施与 SM8750 真机实测验收（2026-12-10）

### 9.1 Wave 3A：Deploy-before-QAT `W8A8` 量化引擎与 Hexagon v79 硬件定律

在 `tools/export_sr_onnx/qat_w8a8_sr.py` 与 `prepare_builtin_models.py` 落地了完整的可复现 **Deploy-before-QAT `W8A8` 管线**（`SmoothQuant` 逐通道激活均衡 + `Tail-Skip` 末层特征范围对齐 + `LSQ/STE` 教师蒸馏 + `TensorQuantOverrides` 精确标定导出），并在 SM8750 Hexagon v79 实测出两项关键硬件定律：

1. **纯零屏障 `W8A8`（单 `EPContext` `direct_qnn_ion`）在 Hexagon v79 HMX 上相对 `W8A16`/`FP16` 提速高达 `2.35×–3.07×`**：
   - 实测探针：`suc_x2` `5.8 → 2.0 ms`（`0.33 ms/tile`）、`uc_x2` `14.8 → 5.5 ms`（`0.92 ms/tile`）、`compact_x2` `25.3 → 9.5 ms`（`1.58 ms/tile`）、`av3_x2` `202 → 66 ms`、`av3_x4` `45 → 14.3 ms`、`cugan_x4` `152 → 48 ms`、`a6b_x4` (`t192`) `405 → 143.8 ms`。
2. **单算子混合位宽禁令**：Hexagon v79 QNN HTP 要求单个 `Conv`/`PRelu` 输入与输出激活位宽一致（`U8→U8` 或 `U16→U16`）；`Conv(U8→U16)→PRelu(U16→U8)` 会触发 ORT 分区回退 CPU（耗时暴涨至 `335 ms`）。
3. **严格画质门禁分级升级策略**（拒绝为速度牺牲高画质模型精度）：
   - **已升级为 `qdq_w8a8_qat_nhwc_u8` 的 3 款内置模型**（均满足零色偏、渐变 `44.9–47.4 dB`、单 `EPContext` `direct_qnn_ion`）：
     - `animejanai_compact_x2_256.onnx`：`mean = 43.40 dB`（`gradient = 47.4 dB`、`flatMAE W/G/B = 0.21/0.28/0.38`），`650 KB`
     - `animejanai_hd_v3_ultracompact_x2.onnx`（动图默认）：`mean = 43.48 dB`（`gradient = 46.6 dB`、`flatMAE W/G/B = 0.58/0.61/1.05`），`333 KB`
     - `animejanai_hd_v3_suc_x2.onnx`：`mean = 41.56 dB`（`gradient = 44.9 dB`、`flatMAE W/G/B = 0.95/0.68/0.89`），`74 KB`
   - **保留高精度的模型**：`realesr_animevideov3_x2/x3/x4`（GAN 盲退化负预激活尖峰使 `W8A8` 上限在 `38.0–39.6 dB`）与 `apisr_rrdb` / `realesrgan_anime_6b` 保持 `W8A16`（`47.9–48.9 dB`）；`realcugan_conservative_x2/x3/x4`（`SEBlock` `W8A8` 存在 `23.5 dB` 网点最差块）保持 `NHWC FP16`，转由 Wave 3B **混合格式 `ENAF` + Tier 1.5** 提速 `1.2×–3.0×`。

### 9.2 Wave 3B：Tier 1.5 CPU NEON 边缘增强旁路 + 混合格式 `ENAF` 双模型动态分流

- **`sr_tile.cpp` 5 级 NEON 复杂度路由器（`probeAndExtractRoutedLocked`）**：在既有 NEON 亮度扫描中零额外访存完成 5 级分级：
  - `Tier 0 (kTileSolid)` 常数填充 → `Tier 1 (kTileSmooth)` NEON 双三次 → **`Tier 1.5 (kTileMildEdge)`**（严格低梯度门禁 `maxGrad ≤ 28 && maxSpan ≤ 18 && mildPx ≤ 2.5% && lapMean ≤ 2.2`，叠加无过冲局部极值钳位方向锐化，绝对屏蔽文字/线稿/网点）→ **`Tier 2 (kTileFastNeural)`**（离线重模型 `ENAF` 路由至同尺寸同倍率快速伴生会话，如 `2×` 路由至 `W8A8` `animejanai_compact_x2` `1.58 ms/tile`，`3×/4×` 路由至 `av3_x3/x4`）→ `Tier 3 (kTileNeural)` 重型主模型。
- **`sr_qnn.cpp` + `OrtQnnUpscaler.kt` 混合格式双会话执行**：支持重模型（`NHWC FP16` 或 `NHWC UINT8`）与快伴生模型（`NHWC UINT8`）在同一个 2-Slot ION 双缓冲流水线内逐块零拷贝切换并共享 `TilePlan` 2D 线性重叠融合，**无接缝、无额外内存拷贝**。

### 9.3 SM8750 真机实测对比（Wave 2 → Wave 3A+3B）

| 测试项目 / 模型 | Wave 2 基线 | Wave 3 实测（SM8750） | 实测提速 / 画质指标 |
| :--- | :-: | :-: | :--- |
| `suc_x2` (`480×704 → 960×1408`) | `5.8 ms` | **`2.0 ms`**（`0.33 ms/tile`） | **`2.90×`**（`W8A8 QAT 41.56 dB`, `74 KB`） |
| `uc_x2` (`480×704 → 960×1408`) | `14.8 ms`（P3-D `30.0 ms`） | **`5.5 ms`**（`0.92 ms/tile`） | **`2.69×`** vs W2 / **`5.45×`** vs P3-D（`W8A8 QAT 43.48 dB`） |
| `compact_x2` (`480×704 → 960×1408`) | `25.3 ms` | **`9.5 ms`**（`1.58 ms/tile`） | **`2.66×`**（`W8A8 QAT 43.40 dB`, `flatMAE 0.21/255`） |
| `compact_x2` (`1200×1700` 留白漫 `→ 2400×3400`) | `~158 ms` (`W8A16`) | **`63.3 ms`**（Tight-ROI 35 tiles） | **`2.50×`**（无留白全图 `77.3 ms`, `1.61 ms/tile`） |
| **24 页全独立 8.16 MP 漫画（`compact_x2`）** | `5080 ms` (`av3_x2`) | **`2551 ms`**（`106.3 ms/p`, **`9.41 p/s`**） | **`1.99×`** 端到端全链路（`dup=0, cgDiff=0`） |
| **24 页全独立 8.16 MP 漫画（`uc_x2`）** | `5080 ms` (`av3_x2`) | **`1773 ms`**（`73.9 ms/p`, **`13.54 p/s`**） | **`2.87×`** 端到端全链路（`npu=949ms`, `dup=0, cgDiff=0`） |
| **Tier 1.5 CPU NEON（`apisr_x2` `1200×1700`）** | `423.7 ms` | **`302.0 ms`**（`mildEdge=13`） | **`1.40×`**，**`Y-PSNR = 54.39 dB`** |
| **`ENAF` + Tier 1.5（`apisr_x2` `1200×1700`）** | `423.7 ms`（单 Tier 1.5 `303.7 ms`） | **`190.7 ms`**（`fast=12/20, mild=13`） | **`1.59×`**（综合 **`2.22×`**），`Y-PSNR = 38.07 dB` |
| **混合格式 `ENAF` + Tier 1.5（`cugan_x2` FP16 `1200×1700`）** | `595.5 ms`（单 Tier 1.5 `399.3 ms`） | **`199.7 ms`**（`fast=12/20, mild=13`） | **`2.00×`**（综合 **`2.98×`**），**`Y-PSNR = 40.43 dB`** |
| **混合格式 `ENAF` + Tier 1.5（`cugan_x4` FP16 `480×704`）** | `169.0 ms` | **`144.0 ms`**（`fast=3/12, mild=3`） | **`1.17×`**，**`Y-PSNR = 42.87 dB`**（12p 批处理 `155.2 ms/p`） |

---

## 10. Wave 4 落地实施与 SM8750 真机实测验收（2026-12-10）

### 10.1 硅片先行架构搜索与 Hexagon v79 硬件最优拓扑（`EhSR Turbo v4`）

在 RTX 5070 正式训练前，先在真实 **SM8750 Hexagon v79 (`QAIRT 2.42.0`)** 上对 34 种零屏障 `W8A8` 骨架（`FullRes` vs `S2D2` vs `S2D2 Two-Stage`、`C=32/48/64/80`、`Tile 192/256/384/512`、3 通道 RGB vs 1 通道 Luma）做了空权重硅片摸底，锁定 3 条核心硬件定律：

1. **`C=64` 为 Hexagon v79 HMX 吞吐甜点**：`C=64, B=12` (`538K` 参数) 跑 `1200×1700` 仅需 `18 ms`，而 `C=80, B=10` 触发 HMX 通道填充跳至 `25 ms`。
2. **两阶段 `S2D2 Two-Stage`（`4D Strided-Conv S2D(2) -> 10–12× EcbRepConv+ReLU(H/2×W/2) -> DepthToSpace(2) -> 1× 全分辨率细线条精修 + 折叠尾跳 -> DepthToSpace(S)`）全面碾压单阶段 `DepthToSpace(2S)`**：在 `4×` 上原生 `DepthToSpace(2) + DepthToSpace(4)` 比 `DepthToSpace(8)` 快 **`2.4×`**，同时在输出前以全分辨率结合原图 `x` 精修 1px 漫画细字与网点，消除 S2D 棋盘格相位伪影。
3. **1 通道灰度专模（`kBufFmtNhwcUint8Luma = 6`，`[1, H, W, 1] UINT8`）**：NEON `vrhaddq_u8` 零浮点单通道提取 + 1/3 ION DMA + `vst4q_u8` 灰度广播写回；配合 `< 0.2 ms` ARM64 NEON `nativeIsBitmapMonochrome` 检测器，在 `ehsr_v4` 家族下自动将黑白漫画页路由至内置伴生 `ehsr_v4_luma_x{2|3|4}`（对外模型选择器保持整洁，隐藏 `internal_luma` 伴生条目）。

### 10.2 真实高清二次元/漫画数据集与 RTX 5070 蒸馏训练管线（`tools/wave4_sr/`）

- **真实无损数据集（`5,366` 张高清 PNG，画师/话级严格隔离）**：
  - 彩色二次元：`PixivFE/artcnn-clean-stills` + `deepghs/danbooru2024-sfw` 经 Range 拉取的无损原图（`2,839` 训练 + `120` 封闭验证）
  - 官方高清日漫：`Vasyanator2/cleaned_manga_dataset`（GANMA! / Comic Walker，`2,099` 黑白训练 + `457` 彩漫训练 + `60` 跨话黑白验证 + `30` 跨话彩漫验证）
- **训练与蒸馏关键技术**：
  - 7 分支可重参数化 `EcbRepConv`（`3×3 + 1×1 + 1×1→3×3 + Identity + SobelX/Y + Laplacian`）采用**可微核空间融合**（训练加速 `2.25×` 且部署折叠误差 `0.00e+00`）
  - **零部署开销激活封顶正则**（`1e-3 * ReLU(f - 6.0)^2` + Fixup `id_scale=0.70` + `TF32 FP32` + `lr=3.5e-4`）彻底根除深层 `ReLU` 爆炸/死亡，同时将全层激活自然约束在 `[0, 6]` 量化友好区间
  - 混合真实退化（35% 清晰多核 + 45% JPEG/WebP 压缩 + 20% 强模糊/压缩）+ 冻结 `Real-CUGAN Conservative 2×/3×/4×` BF16 教师蒸馏 + Charbonnier / Sobel+Laplacian / 2D FFT 联合损失 + EMA
  - GPU `Deploy-before-QAT W8A8`（SmoothQuant + 后 ReLU 非负 `QUInt8 (lo=0, zp=0)` LSQ + `TensorQuantOverrides`）：6 款内置模型 `ORT W8A8 vs FP32` 保真度 **`42.37–46.74 dB`**，白/灰/黑平场漂移 **`0.00–0.29 / 255`**，6 模型合计仅增重 **`2.96 MiB`**。

### 10.3 真实未见验证集横向画质对比（`val_artcnn` 彩色插画 & `val_manga_bw` 黑白日漫）

| 倍率 & 评测集 | 模型 | Clean Y-PSNR | JPEG75 Y-PSNR | EdgeRatio | FlatMAE (W/G/B) | SM8750 实测速度 |
| :--- | :--- | :-: | :-: | :-: | :-: | :--- |
| `2×` 彩图 (`val_artcnn` N=20) | `Bicubic` / `compact_x2` / `av3_x2` / `cugan_x2` | `29.42` / `30.19` / `32.37` / `32.76 dB` | `28.57` / `29.19` / `31.17` / `31.63 dB` | `0.78–0.91` | `0.00–2.73` | `63` / `158` / `595 ms` |
| **`2×` 彩图 (`val_artcnn` N=20)** | **`ehsr_v4_rgb_x2` (`572 KB`, `Tile 384`)** | **`35.96 dB`**（**`+3.20 dB`** vs `cugan_x2`） | **`33.04 dB`**（**`+1.41 dB`** vs `cugan_x2`） | **`0.902`** | **`0.08/0.04/0.00`** | **`14.9 ms`** (`1200×1700`, **`10.6×`** vs `av3`) |
| `2×` 黑白漫 (`val_manga_bw` N=20) | `Bicubic` / `compact_x2` / `cugan_x2` / `av3_x2` | `22.75` / `23.47` / `24.81` / `25.10 dB` | `22.40` / `23.05` / `24.61` / `24.83 dB` | `0.67–0.77` | `0.00–2.73` | `63` / `595` / `158 ms` |
| **`2×` 黑白漫 (`val_manga_bw` N=20)** | **`ehsr_v4_luma_x2` (`464 KB`, `1-Ch`, `Tile 384`)** | **`28.54 dB`**（**`+3.44 dB`** vs `av3_x2`） | **`26.84 dB`**（**`+2.01 dB`** vs `av3_x2`） | **`0.895`** | **`0.00/0.00/0.00`** | **`12.2 ms`** (`1200×1700`, **`13.0×`** vs `av3`) |
| **`3×` 彩图 (`val_artcnn` N=16)** | **`ehsr_v4_rgb_x3` (`475 KB`, `Tile 256`)** | **`32.37 dB`**（vs `av3` `29.14` / `cugan` `30.51`） | **`29.99 dB`**（vs `av3` `28.28` / `cugan` `29.37`） | **`0.844`** | **`0.00/0.00/0.00`** | **`10.5 ms`** (`480×704`, **`3.9×`** vs `av3`) |
| **`3×` 黑白漫 (`val_manga_bw` N=16)** | **`ehsr_v4_luma_x3` (`465 KB`, `1-Ch`, `Tile 256`)** | **`24.94 dB`**（vs `av3` `22.76` / `cugan` `23.56`） | **`24.01 dB`**（vs `av3` `22.50` / `cugan` `23.25`） | **`0.732`** | **`0.02/0.00/0.01`** | **`5.0 ms`** (`480×704`, **`8.3×`** vs `av3`) |
| **`4×` 彩图 (`val_artcnn` N=16)** | **`ehsr_v4_rgb_x4` (`584 KB`, `Tile 256`)** | **`29.66 dB`**（vs `av3` `27.09` / `cugan` `28.60`） | **`27.62 dB`**（vs `av3` `26.31` / `cugan` `27.36`） | **`0.770`** | **`0.29/0.02/0.00`** | **`6.9 ms`** (`480×704`, **`6.5×`** vs `av3`) |
| **`4×` 黑白漫 (`val_manga_bw` N=16)** | **`ehsr_v4_luma_x4` (`467 KB`, `1-Ch`, `Tile 256`)** | **`22.38 dB`**（vs `av3` `20.26` / `cugan` `21.64`） | **`21.57 dB`**（vs `av3` `20.03` / `cugan` `21.21`） | **`0.654`** | **`0.23/0.00/0.00`** | **`5.8 ms`** (`480×704`, **`7.8×`** vs `av3`) |

### 10.4 SM8750 真机端到端批处理与实拍出图验收

- **6/6 模型 100% 单 `EPContext` `direct_qnn_ion`（`ionZeroCopy=1`）**：首次冷编译 `166–737 ms`，热加载 **`5–17 ms`**。
- **8/8 真实未见动漫/漫画图 SM8750 真机出图核验**：全部 `best_shift = (0, 0)`、黑白路由命中率 `100%`（`usedLuma == isMono`），相对双三次真机实测增益 **`+1.64 dB` 至 `+6.18 dB`**（如 `anime_color_x2_clean` 达 **`38.51 dB`**、`manga_bw_x3_clean` 达 **`25.05 dB` (`+5.73 dB`)**）。
- **端到端离线批处理（`OfflineTurboPipeline` + `AUTO_FAST` JPEG，全独立页 `dup=0, cgDiff=0` + `DirGalleryProvider` 零重算直读 `ok=true`）**：
  - **24 页黑白漫 `1200×1700 → 2400×3400`（8.16 MP）**：总耗时 **`1,692 ms`**（**`70.5 ms/p`, `14.18 p/s`**；其中 24 页总 NPU 仅 **`297 ms` = `12.4 ms/p`**，NPU 占比仅 `17.6%`，整条流水线已 100% 进入编码器上限！）
  - **24 页全彩图 `1200×1700 → 2400×3400`（8.16 MP）**：总耗时 **`1,903 ms`**（**`79.3 ms/p`, `12.61 p/s`**；总 NPU **`351 ms` = `14.6 ms/p`**）
  - **12 页黑白漫 `480×704 → 1920×2816`（4×, 5.4 MP）**：总耗时 **`240 ms`**（**`20.0 ms/p`, `50.00 p/s`**；总 NPU 仅 **`70 ms` = `5.8 ms/p`**，相对 Wave 2 `cugan_x4` 提速 **`8.4×`**、相对 `a6b_x4` 提速 **`22.7×`**！）
  - **12 页全彩图 `480×704 → 1920×2816`（4×, 5.4 MP）**：总耗时 **`370 ms`**（**`30.8 ms/p`, `32.43 p/s`**；总 NPU 仅 **`80 ms` = `6.7 ms/p`**）

---

## 11. Wave 5 落地实施与 SM8750 真机实测验收（2026-12-10）

### 11.1 瓶颈剖析与三位一体架构改造

Wave 4 将 `EhSR Turbo v4` 8.16 MP 单页 NPU 推理压至 `12.4–14.6 ms` 后，整条离线流水线 82% 以上耗时全部转移至非 NPU 环节：Stage 1 单线程 JPEG 解码 + 4 遍全图扫描、Stage 3 `Bitmap.compress(JPEG)` 编码及两次堆拷贝、`MAX_IN_FLIGHT_ENCODE_BYTES = 128 MiB` 限制 8.16 MP 并发编码至 3 槽。Wave 5 通过三项零损改造彻底打穿瓶颈：

1. **L2 分条无损本地缓存格式 `.ehimg`（`EHIMG1` + Planar Sub-Up + 官方 BSD-2-Clause `LZ4`，`app/src/main/cpp/sr_ehimg.cpp` + `lz4/` + `NativeEhimgBridge.kt`）**：
   - 32 字节定长头 + `64` 行 L2 缓存友好条带（每条带 `< 500 KiB`，常驻 Oryon L2 缓存）+ 每条带 4 字节小端负载长度（最高位 `0x80000000` 标记不可压缩条带零开销回退原始负载）。
   - ARM64 NEON 单遍打包与解包：黑白不透明自动选用 `Luma8`（`1 B/px`，`vrhaddq_u8`），彩色不透明自动选用 **`RGB24`（`3 B/px`，零色度子采样、100% 数学无损、零红蓝细线溢色）**，含透明通道选用 `RGBA32`（`4 B/px`）；`Luma8` 与 `RGB24` 启用 `kFlagPlanarSubUp`（`vld4q_u8 -> vsubq_u8 -> vst1q_u8` 平面化 + 垂直差分预测，搭配 `LZ4_compress_fast(..., accel=8)`），较交错 `RGB24` 体积再降 ~14–19% 且保持 100% 逐像素无损。
   - **C++ 零堆直写文件**：`OfflineTurboPipeline` 在本地目录通过 `StaticImageFileEncodeHook` 调用 `NativeEhimgBridge.encodeBitmapToFile` 直写临时文件 `.ehimg_%08d.tmp` 后原子重命名，彻底消除 `ByteArrayOutputStream` 堆分配与二次拷贝；`ExactDuplicate` 命中时直接复用已提交的 `.ehimg` 文件。
   - **阅读器零拷贝 `mmap` 解码与无感导出**：`DirGalleryProvider.SUPPORT_LOCAL_READER_EXTENSIONS` 新增 `.ehimg`，`DirGalleryProvider.decodePreEnhancedFileStream` 与 `Image.kt` 嗅探 8 字节魔数 `EHIMG1\0\0` 后通过 `mmap` + NEON 直接解压进 `ARGB_8888 Bitmap`（复用既有 `TILE_FULL` 单次 `glTexImage2D` 直传）；用户触发保存/导出时 `DirGalleryProvider.save()` 自动无损转码为标准 `.png`（实测 `pngDiffPx = 0`），不向外部暴露私有格式。
2. **Stage 1 三线程保序并行解码 + 单遍 NEON 融合探测（`sr_tile.cpp` `nativeProbeSourceBitmap`）**：
   - 将原先 4 遍全图扫（`isBitmapOpaque` + `isBitmapMonochrome` + `nativeComputeFrameSignature` + `computeCoarse4x4Luma`）融合为单遍无除法 ARM64 NEON 内核，单帧耗时从 `6.04 ms` 压降至 **`0.91 ms`**（**`6.64×`** 提速，四项结果 100% 逐位一致），并将 `knownMonochrome` 透传至 Stage 3，免去 8.16 MP 输出图的二次灰度扫描。
   - Stage 1 升级为 `resolveDecodeWorkerThreads()`（8 核 `3` 线程）有界 `ArrayDeque<Future>` 保序提交，彻底喂饱 NPU 队列；`MAX_IN_FLIGHT_ENCODE_BYTES` 提升至 `160 MiB`、`OUTPUT_POOL_MAX_BYTES` 提升至 `144 MiB`，确保 8.16 MP 全 4 编码线程满并发零阻塞。

### 11.2 SM8750 真机实测数据（真实未见动漫/漫画图集，`dup=0, cg=0, fb=0`）

#### 单核编解码与无损一致性微基准（`2400×3400` = `8.16 MP`，真实图）

| 格式 / 场景 | 单页体积 | 单核编码 (`1T`) | 阅读器解码 (`1T`) | 像素最大误差 (`diffPx / maxDiff`) |
| :--- | :-: | :-: | :-: | :-: |
| **`.ehimg` `Luma8 + SubUp + LZ4`**（黑白漫） | `3.21 MiB` (`9.69×`) | **`7.94 ms`**（`4.07×` vs JPG） | **`5.72 ms`**（`3.06×` vs JPG） | **`0 / 0`（100% 数学无损）** |
| **`.ehimg` `RGB24 + PlanarSubUp + LZ4`**（全彩图） | `8.37 MiB` (`3.72×`) | **`20.13 ms`**（`1.54×` vs JPG） | **`11.70 ms`**（`1.33×` vs JPG） | **`0 / 0`（100% 数学无损）** |
| **`.ehimg` `RGBA32 + LZ4`**（`512×512` 透明图） | `0.51 MiB` (`1.94×`) | **`0.69 ms`** | **`0.42 ms`** | **`0 / 0`（100% 数学无损）** |
| 对照：`SIMD JPEG q=92`（黑白 / 彩图） | `1.02` / `0.94 MiB` | `32.28` / `30.94 ms` | `17.49` / `15.54 ms` | 有损（YUV420 子采样 + DCT） |
| 对照：`WebP m0 q=90`（黑白 / 彩图） | `0.57` / `0.58 MiB` | `135.51` / `121.09 ms` | `35.35` / `36.07 ms` | 有损 |

#### 端到端离线批处理吞吐对比（SM8750 `direct_qnn_ion`）

| 评测集与模型 | Wave 4 基线 (`AUTO_FAST` JPG) | Wave 5 `SIMD JPEG`（3T 解码+融合探测） | Wave 5 `WebP m0` | **Wave 5 默认 `EHIMG1-LZ4`（无损）** | 相对 Wave 4 提速 / NPU 占比 |
| :--- | :-: | :-: | :-: | :-: | :--- |
| **24 页黑白漫 `1200×1700 → 2400×3400`** (`EhSR v4`) | `1,692 ms` (`14.18 p/s`) | `547 ms` (`43.88 p/s`) | `1,599 ms` (`15.01 p/s`) | **`397 ms` (`16.5 ms/p`, `60.45 p/s`)** | **`4.26×`**，NPU 占比 **`85.1%`**（`338 ms`），均重 `4.05 MiB/p` |
| **24 页全彩图 `1200×1700 → 2400×3400`** (`EhSR v4`) | `1,903 ms` (`12.61 p/s`) | `536 ms` (`44.78 p/s`) | `1,378 ms` (`17.42 p/s`) | **`477 ms` (`19.9 ms/p`, `50.31 p/s`)** | **`3.99×`**，NPU 占比 **`82.8%`**（`395 ms`），均重 `12.73 MiB/p` |
| **12 页黑白漫 `480×704 → 1920×2816` (`4×`)** (`EhSR v4`) | `240 ms` (`50.00 p/s`) | `217 ms` (`55.30 p/s`) | — | **`93 ms` (`7.8 ms/p`, `129.03 p/s`)** | **`2.58×`**，突破 **129 页/秒**，均重 `2.92 MiB/p` |
| **12 页全彩图 `480×704 → 1920×2816` (`4×`)** (`EhSR v4`) | `370 ms` (`32.43 p/s`) | `195 ms` (`61.54 p/s`) | — | **`150 ms` (`12.5 ms/p`, `80.00 p/s`)** | **`2.47×`**，达 **80 页/秒**，均重 `10.32 MiB/p` |
| **24 页全彩图 `1200×1700 → 2400×3400`** (`AnimeVideo v3 2×`) | — | `4,844 ms` (`4.95 p/s`) | — | **`4,595 ms` (`191.5 ms/p`, `5.22 p/s`)** | NPU 饱和度 **`97.6%`**（`4,483 ms`），编码 CPU 耗时降 `23%` |

- **真机阅读器与导出实测**：`GalleryActivity` `dir` 模式直开 24 页彩色与黑白 `.ehimg` 目录渲染清晰、无色偏/无错位/无 GL 报错；`DirGalleryProvider.save()` 无损转码 `.ehimg → .png` 实测 `pngDiffPx = 0`（`2400×3400` 逐像素完全一致）。

---

## 12. Wave 4.5 感知重训：全分辨率 `EhSRFullRes` + `Real-ESRGAN Anime 6B` 感知/GAN 蒸馏（2026-12-11）

### 12.1 动机与架构/训练升级（根治 4× 肉眼发糊问题）

真机肉眼对比发现 Wave 4 初版 `EhSR v4`（尤其是 `4×`）虽有较高 PSNR，但因纯像素 L1 回归、一阶轻量退化、`Real-CUGAN Conservative` 弱蒸馏与 `S2D(2)` 空间砍半，在真实低清压缩图上边缘发软（`EdgeRatio` 仅 `0.65–0.77`），肉眼观感明显弱于 `Real-ESRGAN Anime 6B` 与 `AnimeVideo v3`。Wave 4.5 对全部 6 款 `2× / 3× / 4×`（RGB + 1-Ch Luma）模型进行彻底感知重构：

1. **全分辨率 `EhSRFullRes`（取消 `S2D(2)` 空间砍半）**：
   - `2×`：`C=64, B=8, Tile 256`（`319–325 KB`）；`3×`：`C=64, B=10, Tile 192`（`400–412 KB`）；`4×`：`C=64, B=12, Tile 192`（`481–502 KB`），每 4 块周期残差跳连（`f = f + f0`）+ 7 分支 `EcbRepConv` 可微融合 + 折叠尾跳，全部 6 模型总重由 `2.96 MiB` 再降至 **`2.38 MiB`**。
2. **`Real-ESRGAN Anime 6B` 全倍率感知蒸馏 + Real-ESRGAN 二阶盲退化 + UNet-SN GAN**：
   - 教师统一升级为冻结 `RealESRGAN_x4plus_anime_6B.pth`（`4×` 直出；`3× / 2×` 由 `4×` 锐利输出经抗锯齿双三次超采样获得），因教师输出为确定性锐利映射，高权重（`0.65–0.70`）蒸馏彻底规避 L1 条件均值模糊。
   - 退化管线升级为 `20%` 干净 + `45%` 一阶压缩 + `35%` **Real-ESRGAN 二阶盲退化**（两次高斯/2D sinc 振铃滤波 + 中间随机尺度缩放 + 两次 JPEG/WebP 压缩 + 噪声）。
   - 两阶段训练：前 65% `Charbonnier + Sobel/Laplacian Edge + 4 层 VGG19 预激活感知损失`；后 35% 接入 Real-ESRGAN `UNetDiscriminatorSN`（`λ_gan = 0.03`）精修线条，并按感知综合指标选模（不再唯 PSNR 论）。
3. **残差链 `SmoothQuant` + 100% FP32 感知 `W8A8` QAT**：
   - 对残差链（`stem` + 每 4 块出口）统一正缩放将 `Concat([f, x])` 特征峰值对齐至 `1.0`，再以 100% 冻结锐利 FP32 EMA 模型为教师执行 `L1 + MSE + Edge + VGG19` 感知 QAT（`1,500` 步），6 款模型 `ORT W8A8 vs FP32 = 42.83–48.49 dB`，`edgeKeep ≈ 1.00`。

### 12.2 SM8750 真机实测与肉眼对比验收（2026-12-11）

| 模型（全系 100% 单 `EPContext` `direct_qnn_ion`） | 体积 / Tile | `W8A8 vs FP32` | 二阶盲退化 `EdgeRatio`（旧 v4 → AV3 → **v4.5** / A6B） | SM8750 单页稳态 | 较 `Anime 6B` / `AV3` 提速 |
| :--- | :-: | :-: | :-: | :-: | :--- |
| **`ehsr_v4_rgb_x4`**（彩图 4×, `480×704→1920×2816`） | `502 KB` / `192` | `46.75 dB` | `0.52–0.69` → `0.52–0.78` → **`0.64–0.95`** / `0.63–1.06` | **`12.0 ms`**（最快 `11 ms`） | **`30.6×`** vs A6B (`367 ms`) / **`3.50×`** vs AV3 (`42 ms`) |
| **`ehsr_v4_luma_x4`**（黑白 4×, `480×704→1920×2816`） | `481 KB` / `192` | `42.83 dB` | `0.60` → `0.56` → **`0.94`** / `0.99` | **`11.3 ms`**（最快 `9 ms`） | **`32.5×`** vs A6B / **`3.72×`** vs AV3 |
| **`ehsr_v4_rgb_x3`**（彩图 3×, `480×704→1440×2112`） | `412 KB` / `192` | `48.49 dB` | `0.53–0.67` → `0.55–0.77` → **`0.64–0.92`** / `0.65–0.93` | **`17.0 ms`** | **`2.7×`** vs AV3 3× |
| **`ehsr_v4_luma_x3`**（黑白 3×, `480×704→1440×2112`） | `400 KB` / `192` | `43.40 dB` | `0.75–0.79` → `0.69–0.73` → **`0.87–0.98`** / `0.90–0.96` | **`8.0 ms`** | **`5.8×`** vs AV3 3× |
| **`ehsr_v4_rgb_x2`**（彩图 2×, `1200×1700→2400×3400`） | `325 KB` / `256` | `47.56 dB` | `0.62–0.78` → `0.62–0.80` → **`0.74–0.99`** / `0.71–0.97` | **`31.3 ms`** | **`6.4×`** vs AV3 2× (`200 ms`) |
| **`ehsr_v4_luma_x2`**（黑白 2×, `1200×1700→2400×3400`） | `319 KB` / `256` | `47.41 dB` | `0.88–0.95` → `0.75–0.83` → **`0.95–1.15`** / `0.95–1.11` | **`29.0 ms`** | **`6.9×`** vs AV3 2× |

- **SM8750 真机实拍出图核验**：实机 NPU 4× 输出相对实机 `Anime 6B` `best_shift = (0, 0)`，零分块接缝与色偏，肉眼观感在动漫插画、彩漫日文对白与黑白日漫网点/细字上均显著超越旧 `EhSR v4` 与 `AnimeVideo v3`，逼近 `Real-ESRGAN Anime 6B` 教师。
- **Wave 5 (`.ehimg` 无损) 离线批处理端到端吞吐（全独立页 `dup=0, cg=0`）**：24 页 8.16 MP 彩图 **`754 ms` (`31.83 p/s`, NPU `89.8%`)**、24 页 8.16 MP 黑白漫 **`793 ms` (`30.26 p/s`, NPU `90.4%`)**、12 页 4× 黑白漫 **`169 ms` (`71.01 p/s`)**、12 页 4× 彩图 **`204 ms` (`58.82 p/s`)**。

### 12.3 Wave 6A（优化 1）：VTCM 分块几何寻优（`Tile 320 / 256` + `overlap = 10`）与在线阅读 `EnhanceDiskCache` 无损 `.ehimg` 升级（2026-12-11）

1. **零重训静态 Tile 无损重设与跨缝 PSNR 审计（`tools/wave4_sr/retarget_tile_wave4.py`）**：
   - `EhSRFullRes` 全图仅含 7 类空间尺寸无关算子（`Transpose / DequantizeLinear / Conv / Add / Concat / DepthToSpace / QuantizeLinear`），重设静态 `[1, T, T, C]` 形状并清理孤立 I/O 初始值后，与原 ONNX 内部像素 **`0` 比特漂移**（`bit_exact_interior_diff = 0`）。
   - 在 SM8750 Hexagon v79（`8 MB VTCM`）真机对 `Tile 192 / 224 / 256 / 320 / 384` 与 `overlap = 8 / 10 / 12 / 16` 执行三轮硅片横评：
     - `2×`：`Tile 384` 单层 `384²×64 = 9.44 MB > 8 MB VTCM` 触发 DDR Spill（`1200×1700` 回退至 `38–42 ms`），而 **`Tile 320, overlap = 10`**（`6.55 MB < 8 MB VTCM`）稳驻片上并将分块数从 `48` 减半至 **`24`**，`ehsr_v4_rgb_x2` 最快降至 **`24 ms`**（较 `31.3 ms` 提速 **`~23%`**），`ehsr_v4_luma_x2` 降至 **`26 ms`**；
     - `3× / 4×`：**`Tile 256, overlap = 10`** 稳驻 VTCM 并将 `480×704` 分块数从 `15` 骤降至 **`6`**（`-60%`），`ehsr_v4_rgb_x4` 与 `luma_x4` 最快双双突破个位数至 **`9 ms`**（较 `Real-ESRGAN Anime 6B` 提速 **`40.8×`**、较 `AnimeVideo v3 4×` 提速 **`4.67×`**），`ehsr_v4_luma_x3` 降至 **`5 ms`**，`ehsr_v4_rgb_x3` 降至 **`16 ms`**；
     - `overlap = 10` 与 `overlap = 8` 具有相同的分块数，同时接缝带 PSNR 提升 `+3.6~+5.1 dB`（全图相对整图单遍直出 PSNR 差 `≤ 0.03 dB`，接缝 `MAE = 0.019–0.140 / 255`）。
2. **在线阅读 `EnhanceDiskCache` 升级为无损 `EHIMG1-LZ4`（`sr_ehimg.cpp` + `NativeEhimgBridge.kt` + `EnhanceDiskCache.kt` + `GalleryProvider.java`）**：
   - `sr_ehimg.cpp` 新增 `kFmtAuto = 0` 单遍 ARM64 NEON 早退无损格式检测（严格 `A==255 && R==G==B` 自动走 `Luma8`，否则不透明走 `RGB24`、含透明走 `RGBA32`，100% 保证 `0` 像素误差）与 `nativeEncodeBitmapToStream`（`256 KiB` 定长分块流式写入 `DiskLruCache`，彻底消除 `8–15 MiB` Java 大 `ByteArray` 分配）。
   - 读取侧通过 `FileInputStream` `pread` 探测 + `ImageSizeGuard` 前置门禁 + `mmap` 零拷贝直解，并在 `GalleryProvider.tryLoadFromEnhanceDiskCacheAsync` 命中缓存解码期间临时提权至大核 `THREAD_PRIORITY_DEFAULT`，同时 100% 兼容既有 `.webp / .png / .mp4` 缓存条目，默认缓存上限扩至 `512–1536 MiB`。
   - SM8750 在线阅读器实测：`1920×2816 (4×)` 黑白页落盘仅 **`10.6–12.3 ms`**（`3.2 MiB`）、`1440×2112 (3×)` 黑白页落盘 **`6.0–7.2 ms`**（`1.5 MiB`）、`2400×3400 (8.16 MP)` 黑白页落盘 **`9.7–15.5 ms`**（`3.3 MiB`）且双页并发 `mmap` 回读仅 **`18.6 ms`**，在线预超分缓存由 WebP 有损升级为 **100% 数学无损**。
