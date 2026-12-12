# AnimTurbo V2：动图极速超分架构设计（三级异步流水线 · 视频编码帧间引擎 V2 · 全链路 Direct QNN ION + NEON）

> **状态**：设计定稿（待分阶段实施）  
> **创建日期**：2026-12-12  
> **前置基线**：Wave 1–6B（`direct_qnn_ion` + `W8A8` 超分引擎 + `Mp4AnimEncoder` 硬件 HEVC + `RifeVfiEngine` 双尺度光流补帧）  
> **关联文档**：[`DESIGN_ANIM_4X_QUALITY_PERF.md`](DESIGN_ANIM_4X_QUALITY_PERF.md) · [`DESIGN_M4_SPARSE_MOTION_QDQ.md`](DESIGN_M4_SPARSE_MOTION_QDQ.md) · [`DESIGN_OFFLINE_TURBO_V2.md`](DESIGN_OFFLINE_TURBO_V2.md)  
> **目标硬件**：骁龙 8 Elite (`SM8750`, Hexagon v79 HTP `8 MB VTCM` + Adreno 830 GLES 3.0 + Spectra 硬件 HEVC) 及通用 Android `arm64-v8a`（`QNN HTP → QNN GPU → ORT CPU` 自动降级）

---

## 1. 背景诊断：为什么 NPU 提速后动图仍有 `2×–3.5×` 提速空间

在静态图管线完成 Wave 1–6B（算子代数折叠、`direct_qnn_ion` 零拷贝、`W8A8` QAT、全链路 NEON 与三级流水线）后，单帧 NPU 网格推理耗时已从早期的 `150–400 ms` 降至 **`5–30 ms`**。源码审计表明，动图管线的**主导瓶颈已彻底从“网格 NPU 推理”转移至“串行帧流水线、全画幅 GL 上传、时域运动漏判以及 C++/VFI 标量与非零拷贝路径”**（在常见动图中占总耗时 **`55%–85%`**）：

| 瓶颈维度 | 源码现状定位 | 量化损耗根因 |
| :--- | :--- | :--- |
| **1. 帧级全串行阻塞** | `AnimatedPageUpscaler.kt` `while (true)` 单线程同步循环 | `CPU 解码 → 时序差分/BMC → HTP 超分 → RIFE 推理 → GL 纹理上传 → eglSwapBuffers → MediaCodec/Muxer 落盘` 严格串行；`2048×2048×139f -> 4K` 实测中仅 VFI 每帧新增的 `53.6 ms` 里 RIFE NPU 仅 `~8.7 ms`，其余 `~45 ms` 全是同步 GL 上传与硬件编码器排空阻塞 NPU |
| **2. GL 忽略脏矩形全量上传** | `Mp4AnimEncoder.kt` `HardwareMp4EncoderSession.addFrame` & `uploadBitmapToSlotLocked` | `AnimatedPageUpscaler` 已算出 `16 px` 对齐的 `dirtyRectX/Y/W/H`，但 `Mp4AnimEncoder` 完全未读取这 4 个参数，每帧（含 `128×128` 眨眼 `SingleTileRoi` 与同槽 `ReferenceSlotHit`）均调用 `GLUtils.texSubImage2D` 全量重传整张高分 Bitmap（4K 下单帧 `64 MiB`） |
| **3. 高帧率局部运动大量漏判** | `TemporalFrameAnalyzer.kt` `planFrame` & `sr_anim.cpp` `nativeEstimateBlockMotion` | ① 整帧绑定**单一 `bestSlotIdx`**，运动物体离开后新露出的静止背景（`Disocclusion`）无法回取 `Slot 0` 黄金背景帧，导致脏面积翻倍；<br/>② 仅搜 **`1×` 整像素位移**（`4×` 下对应 `4 px` 跳变），高帧率 `< 1.5 px/帧` 平滑摆动在线稿边缘残差超标被 `90%+` 拒掉；<br/>③ `dirtyTiles < 3` 或 `dirtyPercent < 8%` 不触发 BMC，`16×16` 交界块一刀切连坐，双局部运动超出单张 Atlas 四宫格后直接退化为 `4–6` 个网格 Tile；<br/>④ 原生 `30–60 fps`（`< 28 ms`）高帧率动图关闭 VFI 后对每一帧硬跑空间超分，缺乏分层双向 B 帧合成 |
| **4. ROI/Atlas 未走 ION 零拷贝 + 标量融合** | `OrtQnnUpscaler.kt` (`SingleTileRoi` / `MultiTileRoiAtlas`) + `sr_qnn.cpp` + `sr_tile.cpp` | 未接入 `nativeExecuteTileGrid`：经非 ION `DirectByteBuffer` 中转，触发输入/输出两次 `memcpy`（`4×` `256` 块单次输出拷贝 `3 MiB`），且 `nativeBlendRoiToBitmap` 逐子块重复锁图并退化为 `UINT8 -> FP32` **逐像素标量浮点循环** |
| **5. RIFE VFI 仍走 Java ORT (`O2`) + 标量 FP16** | `RifeVfiEngine.kt` + `sr_anim.cpp` (`nativePrepareRifeInput` / `Unpack`) | ① 编译优化仍为 `mode=2` 且走 Java `OrtSession` 而非 `direct_qnn_ion`；<br/>② `384×384` 双线性缩放与 FP16 转换全标量，`subdivs=3`（`t=1/3, 2/3`）对同一对源图重复做两次 6 通道缩放；<br/>③ `VfiGatePolicy.shouldInterpolatePair` 每帧重复跑第二次全图 `analyzeDiff` 并整图拷贝 `vfiPrevSrc` |
| **6. `TwoPass2x` 与 `sr_anim.cpp` 标量热点** | `sr_tile.cpp` `nativeApplyTwoPassPostRegion` + `sr_anim.cpp` 解码/签名/运动搜索 | ① 默认动图模型在 `Auto 3×/4×` 必经 `TwoPass2x`，其高分 Catmull-Rom 双三次融合与 Sobel 边缘图为**纯标量浮点 + 每帧 20+ 次 `std::vector` 分配**，且缺黑边 ROI 裁剪与单通道 `Luma` 路由；<br/>② `sr_anim.cpp` 叠白标量循环、每帧 2–3 次整图 `memcpy`、`computeSignature` 逐像素整数除法、GME/BMC 每帧堆分配 `curY/curA/refY/refA`（叠白后 `A≡255` 导致一半 SAD 算力纯浪费） |
| **7. 在线阅读源/缓存双拷贝** | `GalleryProvider.java` `scheduleAnimatedEnhanceFromDisk` | 在线动图先整文件读入 Java `byte[]`（最大 `64 MiB`）再拷贝进 C++ `std::vector`（未走本地文件 `mmap`），且编码完 `tempAnimFile` 后在工作线程同步流式拷贝进 `EnhanceDiskCache` 后才上屏 |

---

## 2. 硬性架构约束与乘算提速总架构

### 2.1 不可违背的红线（[`AGENTS.md`](../../AGENTS.md) 合规核验）

1. **锁定产品默认策略**：静态默认保持 `animevideo_v3`，动图默认保持 `animejanai_ultracompact`，`Auto (2×–4×)` 及手动 `2× / 3× / 4×` 策略不变，不弹模型切换提示；`TwoPass2x` 保留抗涂抹后处理，原生 `SinglePass` `3×/4×` 模型保持直出零后处理。
2. **100% 标准静态 Shape `.onnx` 分发**：严禁引入离线芯片绑定 `.dlc / .bin`；`rife_v4_25_lite_384.onnx` 与全部超分模型继续由端侧 ORT QNN `ep.context_enable=1` 在线编译缓存，支持 `QNN HTP → QNN GPU → ORT CPU` 自动降级。
3. **`O(1)` 帧流式内存不膨胀**：三级流水线严禁缓存无界高分帧队列；`ReferenceFrameRing` 维持 `≤ 48 MiB`（`K ∈ 1..4`），总内存峰值 **不高于现有实现**。
4. **阅读与存储契约不变**：保留 `libehviewer.so` 16KB 页对齐（`-Wl,-z,max-page-size=16384`）、`.mp4` `EHMP4M1\0` 36B 尾部元数据盒、`Mp4AnimPlayer` OES 零拷贝播放、`ImageView` 原地无跳动热替换、`ehviewer_enhanced/` 目录隔离及 `GalleryProvider2.save` 原图保存逻辑。

### 2.2 四层正交协同总架构（`AnimTurbo V2`）

整套方案由**完全正交的四个子系统（Wave A1–A4）**组成，单帧墙钟耗时从“四段串行求和”重构为“面积按局部运动缩减 + 三级硬件并行取最大值”：

$$T_{\text{frame}} \approx \max\Big(T_{\text{decode+probe}}^{\text{NEON}},\; T_{\text{analyze+SR}}^{\text{V2-Codec + ION}}(A_{\text{motion}}),\; T_{\text{GPU-VFI+HEVC}}^{\text{DirtySubTex}}(A_{\text{dirty}})\Big)$$

```mermaid
flowchart LR
  subgraph S1["Stage 1: CPU 预取解码线程 (3-Slot 1x 环)"]
    SRC["MappedAnimSource\n(本地 File/FD mmap 零拷贝)"]
    DEC["GIF / WebP 流式解码\n+ 单遍 NEON 叠白 & 判重\n+ 64-bit 签名 & 灰度探针"]
    SRC --> DEC
  end

  subgraph S2["Stage 2: 视频编码帧间引擎 V2 + Direct QNN HTP (NPU 线程)"]
    BFRAME{"原生高帧率 >=30fps\n平滑局部运动段?"}
    MREF["逐块多参考选择 (Slot 0 黄金背景 + 近期槽)\n+ TMVP 时域速度场投射"]
    SUBPEL["高分晶格亚像素 MC (1/2, 1/3, 1/4-pel)\n= refOut 1px 精确整像素平移 (零插值模糊)"]
    SPLIT["16x16 -> 8x8 交界四叉树分裂\n+ Switching OBMC 缝隙羽化"]
    PACK{"残差脏区打包路由"}
    ROI_ION["Single / DualSlidingRoi / MultiRoiAtlas\nsr_qnn.cpp ION 零拷贝 + NEON UINT8 融合"]
    GRID_ION["PartialGrid / FullKeyframe\nnativeExecuteTileGrid + TwoPass NEON"]
    BIBMC["真值 1x 校验双向合成 (Bi-BMC)\n仅失配小块补 1 次 Residual ROI"]

    BFRAME -->|"锚点帧 / 常规帧"| MREF --> SUBPEL --> SPLIT --> PACK
    BFRAME -->|"奇数非参考 B 帧"| BIBMC
    PACK -->|"0 残差"| OUT_SLOT["ReferenceFrameRing.refOut\n+ 精确 dirtyRect"]
    PACK -->|"1~2 紧致窗 / 四宫格"| ROI_ION --> OUT_SLOT
    PACK -->|"多块网格"| GRID_ION --> OUT_SLOT
    BIBMC --> OUT_SLOT
  end

  subgraph S3["Stage 3: 独立 EGL + 硬件 HEVC 编码线程"]
    RIFE["Direct QNN ION RIFE (O3)\n双槽 6 通道特征复用 + NEON FP16"]
    SUBTEX["GLES 3.0 GL_UNPACK_ROW_LENGTH\n仅上传 dirtyRect 子矩形 + FBO 槽间增量同步\n(上传完即刻释放 refOut 读锁)"]
    GPU["Adreno GLES3 光流 Warp / 直通着色器\n-> MediaCodec HEVC Surface -> MediaMuxer"]
    RIFE --> GPU
    SUBTEX --> GPU
  end

  DEC -->|"零拷贝乒乓引用"| BFRAME
  OUT_SLOT -->|"短读锁 (<0.5ms 上传脏区)"| SUBTEX
  DEC -->|"1x 源图对 (VFI 开启时)"| RIFE
```

### 2.3 量化提速目标（骁龙 8 Elite `SM8750` 热缓存基准）

| 典型动图场景 | 代表规格与配置 | 当前实测 / 基线特征 | `AnimTurbo V2` 目标 | 核心收益拆解 |
| :--- | :--- | :--- | :--- | :--- |
| **高分长视频型 WebP**<br/>（`Nyako 00000001.webp`） | `2048×2048 × 139f @ 24fps`<br/>`→ 4096×4096 (2×)`，`VFI=ON (48fps)` | `78.54 s`（VFI-OFF `71.14 s`） | **≤ `28–36 s`**<br/>（提速 **`2.2×–2.8×`**） | 三级流水重叠 GL/HEVC + GLES3 局部脏矩形上传 + ION ROI NEON + Direct-QNN RIFE |
| **高帧率局部人物运动**<br/>（Live2D / 角色摆动 / 局部循环） | `720p–1080p × 60f @ 30–60fps`<br/>`→ 2×`，静止背景 + 人物微动 | 亚像素位移全漏判 + 尾迹翻倍 + 逐帧硬跑超分 + 全画幅 GL 上传 | **耗时降至 `0.25×–0.42×`**<br/>（提速 **`2.4×–4.0×`**） | 逐块 `Slot 0` 背景复用 + 高分晶格 `1/s`-pel MC + `8×8` 边界分裂 + 真值校验分层 B 帧 + 局部 GL 上传 |
| **中小尺寸高频 GIF/贴图**<br/>（默认模型 `Auto -> 3×/4×`） | `480×640 × 24f @ 12–20fps`<br/>默认 `UltraCompact` `TwoPass2x` + `VFI=ON` | 30 块双遍推理 + 标量双三次/USM + `subdivs=3` 双倍 RIFE 采样 + 全图上传 | **耗时降至 `0.35×–0.48×`**<br/>（提速 **`2.1×–2.8×`**） | `TwoPass` NEON 后处理 & ROI 裁剪 + `1/4-pel` MC + RIFE 6 通道复用 & Direct QNN + 三级流水 |
| **眨眼/口型微动循环**<br/>（高时序冗余） | `640×640 × 20f`，局部小簇变化 + `ReferenceSlotHit` | NPU `< 1 ms`，`85%+` 耗时耗在全图 GL 上传、3 段式 ROI `memcpy` 与双倍差分 | **耗时降至 `0.30×–0.45×`**<br/>（提速 **`2.2×–3.3×`**） | 同槽 `0` 上传 / 局部 `glTexSubImage2D` + `sr_qnn.cpp` 单次锁图 ION ROI + 单遍融合解码探针 |

---

## 3. Wave A1 详细设计：三级零膨胀流式帧流水线与 GLES 3.0 局部脏区上传

### 3.1 零额外 4K Bitmap 的三级并发同步协议

现有实现为了处理单帧，在内存中同时持有了 **4 份 `1×` 源缓冲**（`srcBitmap`、`vfiPrevSrc`、`AnimDecoderCtx::whiteMattedRgba`、`AnimDecoderCtx::lastEmittedRgba`），却依然是单线程串行。Wave A1 将其收敛为 **3 槽 `1×` 源环 + 短锁交接独立 EGL 编码线程**：

1. **Stage 1（`EhAnimDecodePipe`，3 槽 `1×` `SourceFrameSlot` 环）**：
   - 预分配 `3` 张 `1×` `ARGB_8888` `Bitmap`（分别充当 `prevEmitted`、`inFlightNpu`、`prefetchNext`，总内存反而比原先 4 份缓冲**减少 `25%`**，且彻底消除 `copyOrShiftBitmap(curSrc1x, vfiPrevSrc)` 与 C++ 双重 `memcpy`）。
   - 新增 JNI `nativeAnimDecoderNextFrameFused(handle, prevBitmap, dstBitmap, outMeta, outSigAndFlags)`：在将解码帧叠白写入 `dstBitmap` 的**同一遍 NEON 寄存器流水**中，同步完成与 `prevBitmap` 的逐行字节相等性判重（`sameAsPrev`）、`16×16 → 8×8` 64-bit 感知哈希累加（无逐像素除法）以及 `isMonochrome` 单色检测。
2. **Stage 2 ↔ Stage 3 零 4K 拷贝、无竞争交接（Short-Hold Upload Fence）**：
   - **关键并发约束**：当画幅较大导致 `ReferenceFrameRing.maxSlots == 1` 或 `2` 时，Stage 2 下一帧可能会复用同一个 `RefSlot.refOut`。若 Stage 3 在后台异步读取 `refOut` 的同时 Stage 2 覆写 `refOut`，会产生撕裂帧；但若额外拷贝一张 4K `Bitmap` 又会多占 `64 MiB`。
   - **两阶段精确解耦**：Stage 3 编码线程耗时拆分为：
     - **阶段 3a（CPU → GPU 局部脏区纹理上传）**：落实 3.2 节局部上传后仅需 **`0.15–1.5 ms`**；
     - **阶段 3b（GPU VFI Warp 渲染 + `eglSwapBuffers` + `MediaCodec` 硬件编码排空 + `MediaMuxer` 写盘）**：占 **`5–40 ms`**，此阶段 **100% 运行在 GPU 纹理与编码器硬件队列上，不再访问 CPU 侧 `refOut` 内存**！
   - 因此，每个 `RefSlot` 仅需维护一个轻量级 `inFlightUploadLatch`：
     - 当 `maxSlots >= 3` 时，Stage 2 直接选取未处于 `uploading` 状态的空闲非黄金槽位，**`0.00 ms` 零等待全速并发**；
     - 当 `maxSlots <= 2` 时，Stage 3 一旦执行完阶段 3a（`glTexSubImage2D` 返回，驱动已完成像素读取）**立即释放 `inFlightUploadLatch`**，随后异步执行阶段 3b（RIFE GPU 着色器、`eglSwapBuffers`、`drainEncoder`、`writeSampleData`），与 Stage 2 下一帧的时序分析及 Hexagon NPU 超分 **95%+ 时间完全重叠**，且额外 4K 内存开销严格为 **`0 Bytes`**。

### 3.2 `EglEncoderSurface` GLES 3.0 局部脏矩形纹理上传与双槽一致性协议

修复 [Mp4AnimEncoder.kt](../../app/src/main/java/com/hippo/ehviewer/enhance/Mp4AnimEncoder.kt) 忽略 `dirtyX/Y/W/H` 的问题，同时严密处理 `EglEncoderSurface` 双乒乓纹理槽（`frameTexIds[0]` 与 `frameTexIds[1]`）的跨帧增量一致性：

1. **单槽原地局部更新（当本对帧无需 GPU VFI 过渡，即 `!vfiActive || subdivs <= 1`）**：
   - 不切换 `prevSlot`！直接绑定当前 `frameTexIds[prevSlot]`：
     - 若为 `ReferenceSlotHit` 且 `outSlotIdx == lastUploadedRefSlotIdx` 且该槽版本号未变：**跳过纹理上传（`0 Bytes`）**，直接重绘 quad 并提交新 PTS；
     - 若 `0 < dirtyW < logicalWidth || 0 < dirtyH < logicalHeight`：通过新增轻量 C++ 辅助函数 `nativeUploadBitmapSubRectGl(bitmap, dirtyX, dirtyY, dirtyW, dirtyH)`（内部使用 GLES 3.0 标准状态 `glPixelStorei(GL_UNPACK_ROW_LENGTH, info.stride / 4)` + `glPixelStorei(GL_UNPACK_SKIP_PIXELS, dirtyX)` + `glPixelStorei(GL_UNPACK_SKIP_ROWS, dirtyY)` + `glTexSubImage2D`；GLES 2.0 罕见降级设备自动回退紧致行缓冲），**仅向 GPU DMA 传输脏矩形像素**！
2. **双槽 GPU 内增量同步（当本对帧启用 GPU VFI，即 `subdivs > 1`，需同时保留 `prevSlot = H_{k-1}` 与 `altSlot = H_k`）**：
   - 注意：`altSlot` 上一次存放的是 $H_{k-2}$，与 $H_{k-1}$ 相差上一帧的脏矩形 $R_{k-1}$，而 $H_k$ 与 $H_{k-1}$ 相差本帧脏矩形 $R_k$。
   - 若 $|R_{k-1}| + |R_k| < 0.65 \times W \times H$：
     1. 先将 `frameTexIds[prevSlot]` 挂到预创建的轻量 `readFboId` 上，在 GPU 显存内部调用 `GLES20.glCopyTexSubImage2D(GL_TEXTURE_2D, 0, rPrev.x, rPrev.y, rPrev.x, rPrev.y, rPrev.w, rPrev.h)` 将 `altSlot` 补齐至 $H_{k-1}$（片上显存拷贝 `< 0.1 ms`，零 CPU 带宽）；
     2. 再从 CPU `curHighResBitmap` 仅上传本帧脏矩形 $R_k$ 到 `altSlot`！
   - 若脏区接近全图，则直接整帧 `glTexSubImage2D` 更新 `altSlot`。
   - 同步更新 `Mp4AnimEncoder.stats()` 真实统计 `rectPixels / canvasPixels`，使日志中的 `rectArea=%` 精确反映实际上传带宽占比。

---

## 4. Wave A2 详细设计：视频编码帧间引擎 V2（针对高帧率局部人物/物体运动）

在 [TemporalFrameAnalyzer.kt](../../app/src/main/java/com/hippo/ehviewer/enhance/TemporalFrameAnalyzer.kt) 与 [sr_anim.cpp](../../app/src/main/cpp/sr_anim.cpp) 中引入成熟视频编码器（HEVC / AV1）的五大帧间预测机制，同时严守超分“零累积模糊、真值残差兜底”准则：

### 4.1 逐块多参考帧选择（Per-Block Multi-Reference `ref_idx`）—— 消除遮挡显露伪脏区

- **数据结构升级**：将 `BlockMotionPlan` 从单一帧级 `refSlotIndex` 扩展为支持每 `8×8` 子块独立携带 `refSlotPerBlock: ByteArray`（取值 `0..K-1`）与高分晶格运动矢量 `(hrMvX: ShortArray, hrMvY: ShortArray)`。
- **两步零成本多参考扫描**：
  1. 先对最新输出槽 `latestIdx` 做 `8×8` 零位移快速差分；
  2. 对所有在 `latestIdx` 下为脏的 `8×8` 块，遍历 `ReferenceFrameRing` 中其余已填充槽位（优先 **`Slot 0` 黄金首帧**），测试 `MV = (0, 0)` 是否满足干净门禁（`isSubBlockCleanAtShift`）。
  - **物理意义**：运动角色走过静止背景时，其身后刚露出的背景块（`Disocclusion`）在 `latestIdx` 中被角色遮挡，但在 `Slot 0`（或前几帧槽位）中保存着**已经超分完毕的原装高清背景**。直接将该 `8×8` 块标记为 `(state = WARP_HIT, refSlot = hitSlot, hrMv = (0, 0), warpChainAge = hitSlot.age)`，**零 NPU 计算、零世代漂移**直接恢复背景！

### 4.2 高分晶格亚像素运动补偿（`1/s`-Pel Lattice MC = `refOut` `1 px` 精确整像素平移）

- **核心数学性质**：M4 早期仅允许 `1×` 源图整数位移 `(dx, dy)`，是因为担心在高分 `refOut` 上做双线性插值会涂抹线条。但实际上，当放大倍率为 $s \in \{2, 3, 4\}$ 时，**高分图 `refOut` 天然拥有比 `1×` 源图细 $s$ 倍的离散像素晶格**：
  - $s = 2$：`1×` 源图的 **`1/2-pel`（`0.5 px`）** 位移 $\equiv$ `refOut` 上的 **`1 px` 精确整数位移**；
  - $s = 3$：`1×` 源图的 **`1/3-pel`（`0.33 px`）** 位移 $\equiv$ `refOut` 上的 **`1 px` 精确整数位移**；
  - $s = 4$：`1×` 源图的 **`1/4-pel`（`0.25 px`）** 位移 $\equiv$ `refOut` 上的 **`1 px` 精确整数位移**。
- **搜索与防伪影门禁**：
  1. **整像素粗搜 + `TMVP` 时域速度场外推**：维护上一帧的宏块速度场 `prevHrMvX / prevHrMvY`。搜索起点优先测试 `{(0, 0), TMVP_projected, spatialMedian(L, T, TR), GME}`：若 `TMVP` 候选残差直接低于早停阈值（高帧率匀速摆动常见情况），**`1` 次评估即刻收敛**，无需再跑 16 点粗种子与 8 轮菱形搜索！
  2. **`1/s`-Pel 亚像素精搜**：当整像素最优解 `(dx_src, dy_src)` 残差未完全过门禁但处于合理近邻范围（`bestSad < 3.5 × cleanSadBudget`，典型如线条移动了 `0.5 px` 产生抗锯齿相位差）时，在 `(s·dx_src, s·dy_src)` 周围搜索 `±1..(s-1)` 高分像素的菱形邻域 `(hrDx, hrDy)`。
  3. **同域双三次无偏残差校验**：在 `1×` 源域对 `refSlot.anchorSrc` 按分数偏移 `(hrDx / s, hrDy / s)` 执行带过冲钳位的 4-tap Catmull-Rom 重采样，与 `curSrc` 执行严格的 RGB 峰值 + `2×2` Quad 均值残差门禁（与 `1×` 源图同域比对，消除超分模型自身的锐化对比度偏置）。
  4. **高分 `memcpy` 零模糊写回 + 漂移硬上限**：校验通过的块在 `refOut` 上仅执行 **纯整数像素 `(hrDx, hrDy)` 拷贝** + Switching OBMC 缝隙线性羽化（相邻块 `1 <= max(|ΔhrDx|, |ΔhrDy|) <= 3 * s` 时在 `2 * s` 像素窄带羽化，大跳变遮挡边界保持锐利切断）；`dstAnchorSrc` 在被 Warp 块处同步写入真实 `curSrc`，并将亚像素 Warp 的 `warpChainAge` 步进设为 `+2`（整像素为 `+1`，上限 `MAX_WARP_CHAIN_AGE = 12`，即亚像素最多连续传递 `6` 帧必强制触发一次 NPU 真值刷新，彻底锁死亚像素舍入误差）。

### 4.3 `16×16 → 8×8` 边界四叉树分裂、放开 BMC 触发盲区与 `DualSlidingRoi`

1. **解除 BMC 触发盲区**：将 [`planFrame`](../../app/src/main/java/com/hippo/ehviewer/enhance/TemporalFrameAnalyzer.kt) 中 BMC 门控从 `tileCount >= 4 && dirtyTiles >= 3 && dirtyPercent in 8..85` 放宽至 **`dirtyBlockCount >= 4 && dirtyPercent <= 85`**（零位移块早停 + `TMVP` 使小脏区 BMC 耗时 `< 0.12 ms`，一旦全部命中 `BlockMotionWarpOnly` 可直接把 `SingleTileRoi` 的 `1–2` 次 NPU 调用也省为 **`0` 次**）。
2. **`16×16 → 8×8` 运动边界分裂**：当 `16×16` 宏块压在运动角色轮廓线上，导致 4 个 `8×8` 子块中仅有 `1..3` 个通过 `(hrDx, hrDy)` 校验时，**不再连坐废弃整个 `16×16` 宏块**：
   - 通过校验的 `8×8` 子块保留 `WARP_HIT`（必要时对未过子块单独测试邻块 MV 或 `Slot 0` 静止背景）；
   - 仅将真正发生非刚性形变/新笔触的个别 `8×8` 子块标入 `residualDirty8x8`，使 NPU 重算区从“整个人物块”收敛为“轮廓变形细边”。
3. **`DualSlidingRoi`（双独立紧致滑动窗口）**：在 `SingleTileRoi`（1 次 NPU）与 `MultiTileRoiAtlas`（1 次 NPU，但单象限有效核心仅 `~50×50 px`）之后、`PartialGridTiles`（常退化为 `4–8` 次固定网格 NPU）之前，增加 **`DualSlidingRoi`（2 个独立滑动 `[T, T]` ROI 窗口 = `2` 次 NPU）** 档位：当残差聚类为 2 个中等尺寸局部运动区（如头部 `110×110` + 手部 `100×100`）且 `gridTiles.dirtyCount >= 3` 时，仅需 `2` 个 Tile 即可无损覆盖（节省 `33%–75%` NPU 块数）。

### 4.4 原生高帧率动图（`>= 30 fps`）真值校验分层 B 帧合成（Ground-Truth-Gated Bi-Directional B-Frame）

针对帧间隔 `delayMs <= 34 ms`（`>= 29.4 fps`，此时 VFI 默认直通不插帧）且非切镜的高帧率连续局部运动段，引入 `2` 帧微缓冲 **`(F_{2m}, F_{2m+1}, F_{2m+2})` 分层预测**：

1. **先超分偶数锚点帧 $F_{2m+2}$**：利用 Stage 1 已预取的 $F_{2m+1}$ 与 $F_{2m+2}$，当两者相对 $F_{2m}$ 均非场景切换（`dirtyPercent < 45%`）时，先对 $F_{2m+2}$ 执行常规帧间超分写入 `ReferenceFrameRing` 得到 $H_{2m+2}$（此时 $H_{2m}$ 与 $H_{2m+2}$ 均驻留在参考环中）。
2. **奇数非参考 B 帧 $F_{2m+1}$ 双向亚像素合成 + `1×` 真值裁判**：
   - 对真实原图 $F_{2m+1}$ 的每个脏 `8×8` 块，利用已知的锚点轨迹 $\pm \frac{1}{2} \text{MV}_{2m \to 2m+2}$ 作为预测起点，在 **前向参考 $H_{2m}$（L0）、后向参考 $H_{2m+2}$（L1）以及双向均值 $\frac{1}{2}(\text{L0} + \text{L1})$** 三种模式中择优匹配真实原图 $F_{2m+1}$（双向参考天然消除了单向预测的遮挡盲区：$F_{2m}$ 中被挡住的背景在 $F_{2m+2}$ 中可见，反之亦然，且无需调用 RIFE NPU！）；
   - **安全护栏（零果冻伪影、零误差累积）**：
     - 凡未通过真实 `1×` 原图 $F_{2m+1}$ RGB/Quad 残差门禁的 `8×8` 块，自动生成 `WriteMask` 并仅对该残差区补跑 `SingleTileRoi / MultiTileRoiAtlas`（若残差过大无法被 `<= 2` 个 Tile 覆盖，则无损回退常规超分）；
     - 奇数 B 帧属于**非参考帧（Non-Reference B-Frame）**，直接送入 Stage 3 编码器（按 `F_{2m+1} → F_{2m+2}` 严格单调 PTS 顺序输出），不污染 `ReferenceFrameRing` 锚点，误差传播链长恒为 **`0`**！

---

## 5. Wave A3 详细设计：Direct C++ QNN ION 全覆盖（ROI/Atlas + RIFE `O3`）与全链路 NEON

### 5.1 `sr_qnn.cpp` 原生零拷贝 `nativeExecuteRoiAtlas`

在 [sr_qnn.cpp](../../app/src/main/cpp/sr_qnn.cpp) 与 [NativeQnnBridge.kt](../../app/src/main/java/com/hippo/ehviewer/enhance/NativeQnnBridge.kt) 中新增 `nativeExecuteRoiAtlas`，彻底接管 `SingleTileRoi`、`DualSlidingRoi` 与 `MultiTileRoiAtlas`：
- **单次 JNI 锁图**：一次性 `AndroidBitmap_lockPixels` 锁定 `srcBitmap` 与 `dstBitmap`（避免 4 象限 Atlas 重复锁图 4 次及重复拷贝 `maskBlocks`）；
- **ROI 级 `SOLID / SMOOTH` 旁路**：对 `SingleTileRoi` / `DualSlidingRoi` 直接复用 `sr_tile::probeAndExtractRoutedLocked`，若局部眨眼/淡入块本身为纯色或零边缘平滑渐变，直接 CPU NEON 合成写回（**`0` 次 NPU 提交**）；
- **ION 零拷贝直通 + NEON `UINT8/LUMA` 融合**：直接将源像素或 4 象限图集提取入 `sess->inPtr[slot]`（`rpcmem` ION 共享内存），在 `DualSlidingRoi` 下复用双槽 ION 流水线并发执行第 1、2 个窗口，并编写 NEON 向量化的 `blendRoiLocked`（对 `kBufFmtNhwcUint8` 与 `kBufFmtNhwcUint8Luma` 直接用定点/向量指令完成边缘羽化与 `WriteMask` 混合写回，消灭 `3 MiB` 输出 `memcpy` 与 `UINT8 → FP32 → 标量像素` 转换）。

### 5.2 `RifeVfiEngine` 接入 Direct QNN HTP (`O3`) + 双槽 6 通道缓存 NEON 预处理

1. **编译与执行引擎升级**：
   - 将 [RifeVfiEngine.kt](../../app/src/main/java/com/hippo/ehviewer/enhance/RifeVfiEngine.kt) 的 QNN HTP 编译参数 `htp_graph_finalization_optimization_mode` 从 `"2"` 升级至 **`"3"`**（并在 `cacheKey` 中加入 `_o3` 后缀以触发平滑一次性在线重编译）；
   - 扩展 `sr_qnn.cpp` `mapQnnTensorToBufferFormat` 支持任意静态通道数 4D FP16 张量（`[1, 7, 384, 384] -> [1, 5, 384, 384]`），当 `_ctx.onnx` 为纯单节点 `EPContext` 时直接由 `NativeQnnSession` 通过 `rpcmem` ION 零拷贝与 `NpuPipeWorker` 执行（自动继承 400ms 防抖 Burst 投票与 `rpc_control_latency=100`，非单节点或降级设备平滑回退 `OrtSession`）。
2. **帧对 6 通道缓存 + ARM64 NEON FP16 向量化**：
   - 重写 [`nativePrepareRifeInput`](../../app/src/main/cpp/sr_anim.cpp)：采用 NEON 双线性行缩放 + `vcvt_f16_f32` 向量指令写入前 6 个 RGB 平面 `[c0..c5]`；当 `subdivs == 3`（`t = 1/3` 与 `t = 2/3` 共享同一对 `(prevSrc, curSrc)`）时，第二次推理跳过前 6 通道采样，仅用 `vdupq_n_u16(tsBits)` 填充第 7 通道 `c6`（耗时 `< 0.02 ms`）；
   - 重写 [`nativeUnpackRifeOutput`](../../app/src/main/cpp/sr_anim.cpp)：用 NEON `vld1q_u16` / `vst4q_u16` 交织打包 `RGBA16F` 光流纹理，并用 `vcvt_f32_f16` + `vabsq_f32` + `vmaxq_f32` 向量化统计 `meanAbsFlow / maxAbsFlow` 与 `R8` 遮挡掩膜；
   - **消除重复全图差分**：将 `planFrame` 已算出的相邻帧 `TemporalDiffResult` 透传给 `VfiGatePolicy.shouldInterpolatePair`（仅当 `lastEmittedSlot` 非前一帧锚点时才按需补算差分）。

### 5.3 `TwoPass2x` 与 `sr_anim.cpp` C++ 热路径全向量化

1. **`TwoPass2x` 提速包（[OrtQnnUpscaler.kt](../../app/src/main/java/com/hippo/ehviewer/enhance/OrtQnnUpscaler.kt) + [sr_tile.cpp](../../app/src/main/cpp/sr_tile.cpp)）**：
   - 在 `runTwoPassPlanIntoWithApi24Engine` 关键帧接入 `detectTightContentRoi` 纯色边距裁剪与 `resolveEffectiveSpecForBitmap` 单通道 `Luma` 伴生模型路由；
   - 将 `nativeApplyTwoPassPostRegion` 中的 20+ 个临时 `std::vector` 收敛至 `Workspace` 持有的持久化 `TwoPassPostScratch`（按高水位复用，零帧间 `malloc/free`），并将 `3×3` Sobel 梯度、膨胀及高分输出 `Catmull-Rom` 可分离双三次插值融合全部改写为 ARM64 NEON `float32x4_t` 4 像素并行核。
2. **`sr_anim.cpp` 时序内核向量化与内存池化**：
   - `compositeRgbaFrameOverWhite` 改写为 NEON `vld4q_u8` 16 像素批处理（`a==255` 快路径 + `vqaddq_u8` 预乘叠白）；
   - `nativeAnalyzeFrameDiff` 增加 `isOpaqueStream` 快路径（跳过恒不触发的 Alpha 分支），并用 NEON `vabdq_u8` + `vmaxvq_u8` + 整数 `2×2` Quad 累加替代内层浮点除法（比较改为整数乘法 `absSum >= thresh_q2`）；
   - 在 `AnimDecoderCtx`（或分析器复用的 Native Context）中持久化 `MotionSearchScratch`（仅保留 `curY, refY, dsCurY, dsRefY`，在已叠白流上彻底移除恒为 `255` 的 `curA / refA` 平面提取与一半的无效 SAD 计算），并对 `nativeApplyBlockMotionWarp` 的 OBMC 缝隙线性插值改用 NEON `vmull_u8 / vmlal_u8` 定点加权。

---

## 6. Wave A4 详细设计：在线阅读器 `mmap` 直读、异步缓存落盘与重模型加速对齐

1. **在线阅读器本地文件零拷贝 `mmap` 解码（[GalleryProvider.java](../../app/src/main/java/com/hippo/lib/glgallery/GalleryProvider.java)）**：
   - 在 `GalleryProvider` 新增可选钩子 `protected @Nullable File getPageLocalFileForEnhance(int index)`：`DirGalleryProvider`（本地目录文件）与 `EhGalleryProvider`（已下载落盘或 SpiderDiskCache 完整命中文件）直接返回只读 `File`，传入 `upscaleAnimatedToFileSync(outputFile, sourceBytes = null, sourceFile = localFile, ...)` 走 `MappedAnimSource::initFromFilePath` `mmap` 零拷贝读取，省去最大 `64 MiB` Java `byte[]` + `64 MiB` C++ `std::vector` 双份分配与拷贝；`ArchiveGalleryProvider` 压缩流继续保留 `readPageBytesFromDiskForPreEnhance` 内存流回退。
2. **先上屏热替换、后台异步提交 `EnhanceDiskCache`**：
   - 在 `scheduleAnimatedEnhanceFromDisk` 中，`tempAnimFile` 编码封装完成后：若当前页仍绑定在阅读器视口，立即将该文件移动为受引用保护的 staging 文件（或先通过同目录流/硬链接交付 `Mp4AnimPlayer` 首帧预热并调用 `deliverEnhancedImage` 完成原地无缝热替换），同时将 `EnhanceDiskCache.putFile(...)` 拷贝落盘任务卸载至已有的 `manager.submitDiskIo(...)` 后台线程池并在完成后清理临时文件，消除首屏热替换前的同步 Flash 写等待。
3. **重型模型在线动图开启 `Tier 1.5` 与 `ENAF` 路由**：
   - 在 `OrtQnnUpscaler.runPlanIntoWithApi24Engine` 中，当动图选用了 `HEAVY_ENAF_FAMILIES`（`Real-CUGAN`、`APISR`、`Anime 6B`）时，在线与离线统一允许启用 `Tier 1.5` NEON 方向性弱边缘旁路与 `ENAF` 快慢双会话路由（受 2-Slot / 4-Slot 会话容量保护，不挤占活跃模型）。

---

## 7. 分阶段实施路线与质量/性能验收门禁

四个阶段完全模块化，每完成一阶段均可独立跑通单测、编译与骁龙 8 Elite 真机 A/B 验收：

| 阶段 | 核心交付范围 | 涉及主要文件 | 验收标准（画质 + 速度 + 内存） |
| :---: | :--- | :--- | :--- |
| **Phase 1**<br/>（Wave A1） | 三级流式帧流水线（3-Slot `1×` 融合解码预取 + 短锁异步 EGL/HEVC 编码线程）+ GLES 3.0 `dirtyRect` 局部纹理上传与双槽 FBO 同步 | `AnimatedPageUpscaler.kt`<br/>`Mp4AnimEncoder.kt`<br/>`NativeAnimBridge.kt`<br/>`sr_anim.cpp` | • 全部动图与 MP4/VFI 单测 100% 通过<br/>• 局部运动动图 `rectArea < 25%`，`encodeWaitMs` 趋近 `0`<br/>• 4K 139 帧实机峰值 Java/Native Heap 不高于基线（无额外 4K Bitmap），总耗时下降 **`≥ 30%`** |
| **Phase 2**<br/>（Wave A2） | 视频编码帧间引擎 V2：逐块多参考 `Slot 0` 背景复用 + `TMVP` + 高分晶格 `1/s`-pel MC + `16×16→8×8` 边界分裂 + `DualSlidingRoi` + 原生高帧率真值校验分层 B 帧 | `TemporalFrameAnalyzer.kt`<br/>`AnimatedPageUpscaler.kt`<br/>`NativeAnimBridge.kt`<br/>`sr_anim.cpp` | • 新增单元测试覆盖：移动前景遮挡显露 `Slot 0` 命中、亚像素平移 `0` Tile 命中、交界 `8×8` 分裂、高帧率 B 帧真值失配自动回退 ROI<br/>• 对比逐帧全网格超分真值：**Y-PSNR `≥ 41.5 dB`**，静止背景帧间闪烁 `≤ 0.015`，无果冻/鬼影，高帧率局部运动 NPU Tile 数下降 **`50%–80%`** |
| **Phase 3**<br/>（Wave A3） | `sr_qnn.cpp` `nativeExecuteRoiAtlas` ION 零拷贝 + NEON `UINT8` ROI 融合；`RifeVfiEngine` 迁入 `direct_qnn_ion` (`O3`) + 6 通道缓存 NEON FP16；`TwoPass2x` 与 `sr_anim.cpp` 全向量化 | `sr_qnn.cpp`<br/>`sr_tile.cpp`<br/>`sr_anim.cpp`<br/>`OrtQnnUpscaler.kt`<br/>`RifeVfiEngine.kt` | • `libehviewer.so` 16KB 页对齐校验通过<br/>• ROI/Atlas 消除 `DirectByteBuffer` 双向 `memcpy`，NEON 与标量参考像素误差 `≤ 1 LSB`<br/>• RIFE `O3` 单 `EPContext` 在 SM8750 正常走 `direct_qnn_ion`，`TwoPass` `4×` 帧耗时下降 **`≥ 35%`** |
| **Phase 4**<br/>（Wave A4） | 在线 `GalleryProvider` 本地源文件 `mmap` 直读 + 首屏先行交付 & 异步 `EnhanceDiskCache` 落盘 + 在线重模型 `Tier 1.5 / ENAF` 对齐 | `GalleryProvider.java`<br/>`DirGalleryProvider.java`<br/>`EhGalleryProvider.java`<br/>`OrtQnnUpscaler.kt` | • `:app:testAppReleaseDebugUnitTest`、`:app:assembleAppReleaseDebug`、`:app:lintAppReleaseDebug` 全绿<br/>• 在线翻页快速取消、预加载去重、超分区隔离与原图保存零回归 |

---

## 5. 真机实测验收结果（Snapdragon 8 Elite / `SM8750`）

在已连接的骁龙 8 Elite（`SM8750`，ORT `1.29.0` / QNN HTP `direct_qnn_ion`）上完成 Phase 1–4 端到端热缓存实测验收：

- **`RifeVfiEngine` Direct QNN ION（`_o3` EPContext + 6 通道缓存零拷贝）**：冷编译一次生成 `*_o3` EPContext 后，热启动 `VFI session ready` 仅需 **`49–58 ms`**（`engine=direct_qnn_ion`），无需解包 `11.9 MiB` `.onnx`；`3×` VFI 双时间步 `6` 通道复用下平均 **`~29.5 ms/次`**。
- **`33.3 fps`（`30 ms/帧`）25 帧局部人物运动动图（`480×704 -> 960×1408`，含 `2×` VFI 输出 `50` 帧 HEVC `.mp4`）**：
  - 自动触发分层 B 帧微 GOP **`biB=12`**（全部 12 个奇数帧命中双向合成），NPU 推理分块由 `150` 降至 **`30`（`-80.0%`）**；
  - `decodeMs=8(wait=4ms)`、`analyzeMs=59ms`、**`inferMs=51ms`（均摊 `2.04 ms/帧`）**、`vfiMs=814ms`、`encodeWorkerMs=95ms`、**`encodeWaitMs=1ms`**、局部纹理脏区上传占比 **`rectArea=15.6%`**，总耗时 **`1048 ms`**（纯超分+编码部分仅 `~234 ms`）。
- **`16.7 fps`（`60 ms/帧`）12 帧局部运动 + `3×` 50fps 补帧（`480×640 -> 960×1280`，输出 `36` 帧）**：`tiles=17/72`（`-76.4%`）、`inferMs=30ms`、`vfiMs=708ms`、`encodeWaitMs=2ms`、`rectArea=23.5%`，总耗时 **`878 ms`**。
- **`20.0 fps`（`50 ms/帧`）16 帧双局部簇动图（`640×640 -> 1280×1280`，输出 `32` 帧）**：`tiles=22/144`（`-84.7%`）、`inferMs=37ms`、`vfiMs=557ms`、`encodeWaitMs=3ms`，总耗时 **`808 ms`**。
- **`33.3 fps` 17 帧 `4×` `TwoPass2x` 路径（`240×320 -> 960×1280`，输出 `34` 帧）**：自动触发 **`biB=8`**，`tiles=50/136`（`-63.2%`）、`decodeMs=1(wait=1ms)`、`inferMs=160ms`、`encodeWaitMs=1ms`、`rectArea=23.6%`，总耗时 **`970 ms`**；前台 `Mp4AnimPlayer` OES 硬件循环播放零崩溃、零 GL 错误。
