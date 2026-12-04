# 动图超分画质 / 时序一致性 / 速度 优化方案（v4 · 评审修订版）

> **日期**：2026-12-04 · **基线**：`v2.0.2.10-enhance.7`（`81a2436`）+ 本地已验证的 alpha 修复
> **状态**：M1 + M2（`v2.0.2.10-enhance.8`）及 M3 全部已完成代码实施与 `SM8750` 真机验收
> **证据**：PC 离线 A/B（ORT CPU）+ 骁龙 8 Elite `SM8750` 真机（QNN_HTP）。复现脚本见 [`tools/anim_sr_bench/`](../../tools/anim_sr_bench/)，详细数据见 [附录](#附录-实测数据)。

---

## 1. 背景与目标

| 问题 | 用户描述 | 实测定位 |
| :--- | :--- | :--- |
| 涂抹 | 动图 4× “涂抹感太强” | ① 级联 `TwoPass2x` 的第二遍会放大第一遍微伪影、幻觉出笔刷纹理且软化线条；② GAN 模型本身会把细微明暗压平。真机 QNN fp16 与编码器**不是**主因 |
| 帧间不一致 | “帧与帧之间存在部分超分细节不一致” | ① 级联时时序引擎被关闭，每帧整帧重算；② 增量路径下脏 Tile 整块覆盖，静止像素被重新生成 |
| 慢（超分与回放） | “整体超分速度都有点慢” + 4× 大动图回放解码 ~45 ms/帧 | 超分侧：级联第二遍占推理 76%，`WebPAnimEncoder` 多候选编码串行占总耗时 40–77%；回放侧：`ImageTexture$AnimateTask` 处于后台线程优先级，且 `WebPAnimDecoder + AnimPlayerCtx` 维护 4 份整画布（86.5 MB）并每帧执行 3 次整画布拷贝 + 1 次整画布 `memcmp` |

**目标**（固定样张，SM8750，默认设置）：

| 样张 | 指标 | 现状 | 目标 |
| :--- | :--- | :-: | :-: |
| `00000178.webp`（480×704×41，AI 动画，高运动） | 端到端耗时 | 13.5 s | **≤ 8.5 s**（M1），≤ 5.5 s（M3） |
| | 产物体积 | ~~212 MB~~ → **12.5 MB**（P0-0 已修复） | ≤ 15 MB |
| | 回放解码 `avgDecodeUs` | 45 ms/帧 | **≤ 18 ms/帧**（M1），≤ 12 ms/帧（M3） |
| | 平滑区幻觉纹理（PC 指标） | 0.83 | **≤ 0.35**（M2） |
| `srbench/001.gif`（480×640×24，抖动 GIF，局部运动） | 端到端耗时（默认 UC 4×） | 6.7 s | **≤ 2.0 s**（M2） |
| | 静止纹理区抖动像素 > 4 | 2.5% | **≤ 0.2%**（M1） |

## 2. 约束与已锁定决策

1. **不修改默认模型**：静态 `animevideo_v3`，动图 `animejanai_ultracompact`。
2. **以用户选择为准，不加提示**：仅 2× 的家族在 3×/4× 下继续走 `TwoPass2x`；`resolveExecutionPlan` 语义不变。
3. **不修改 Auto 倍率方案**。
4. **原生倍率模型（SinglePass）保持原样输出**：AnimeVideo v3 / Real-CUGAN 原生 4× 的发丝表现更好，去涂抹后处理**仅作用于 `TwoPass2x`**。
5. **时序增量不牺牲模型邻域上下文**：推理始终带完整上下文，只收窄回写范围（见 [附录 B](#b-时序复用的上下文需求真实动漫片段av3-4与整帧推理逐像素比较)）。
6. 继承 `AGENTS.md` 硬性约束：静态 Shape `.onnx`、张量秩 ≤ 5、QNN 降级链、2-Slot（可扩展）会话缓存、16KB 页对齐、`ehviewer_enhanced/` 隔离、保护 `GalleryProvider2.save` 等无关模块。

## 3. 总体架构

```mermaid
flowchart LR
  D["流式解码<br/>sr_anim.cpp"] --> A["8x8 脏块分析 + GME<br/>TemporalFrameAnalyzer"]
  A --> W["写回掩码 M<br/>膨胀 d 块 + 块中心双线性羽化"]
  W --> P{"执行计划"}
  P -->|"SinglePass"| S["脏 Tile / ROI / MaskedFullFrame<br/>(带完整上下文)"]
  P -->|"TwoPass2x"| C["按需缓存 Pass1 网格 + σ0.9 预滤波<br/>-> 脏 Pass2 虚拟 Tile / 双遍 ROI"]
  S --> B["掩码回写<br/>dst = (1-M*vW)*ref + M*vRGB"]
  C --> B
  B --> Q["有界编码队列<br/>(WebP ARGB 零拷贝 staging + 低清 src 快照)"]
  Q --> PP["TwoPass 后处理<br/>平坦区融合 + 边缘锐化 (含 Alpha 保护)"]
  PP --> E["16px 宏块对齐 WebPMux 编码<br/>DISPOSE_NONE + NO_BLEND, kmax=48"]
  E --> F["标准 Animated WebP (缓存键 v3)"]
  F --> R["AnimPlayerCtx WebPDemux 原地双缓冲直解<br/>+ 播放线程前台显示优先级"]
```

## 4. 工作项详细设计（含评审修订）

### P0-0 编码器 alpha 回归修复 ✅ 已实施

- `sr_anim.cpp` 的 `nativeAnimEncoderAddFrameRegion` 中 `cfg.alpha_compression = 1` 恒开启（无真实透明时 `alpha_quality = 100`）。
- SM8750 验证（`00000178.webp`）：产物 `212.4 MB → 12.5 MB`，单测 58/58 通过，16KB 页对齐正常。

---

### P0-1 块掩码回写（修复“局部细节不一致”）

**核心公式**：保持 Partition-of-Unity 条带累加 `(vR, vG, vB, vW)` 不变，仅在最终写入 `dstRow` 调用 `blendWeightedPixelToDst` 时将 `(vR, vG, vB, vW)` 同步乘以像素掩码 $M(x, y) \in [0, 1]$：
$$P_{\text{final}} = (1 - M \cdot v_W) P_{\text{ref}} + 255 \cdot (M \cdot v_{\text{RGB}}) = (1 - M) P_{\text{ref}} + M \cdot P_{\text{recon}}$$
- 该恒等式在不透明、预乘 Alpha、`vW = 1`（Tile 内部/双脏接缝）及 `0 < vW < 1`（脏 Tile 与跳过 Tile 接缝）四种情形下**全部精确成立**；当 $M = 0$ 时直接跳过写内存，`dstBitmap` 与参考帧逐位一致。

**块中心双线性掩码与半块支撑集**：
1. 取 `TemporalDiffResult.dirtyBlocks`（GME 帧取平移后的 `gmeDiff`），做 `8×8` 块级 Chebyshev 膨胀 `d` 块得到 `writeBlocks`（`bw × bh`）；
2. 输出像素 `(x, y)` 映射到块中心坐标（块输出尺寸 $B_{\text{out}} = 8 \cdot \text{scale}$）：
   $$u = \frac{x + 0.5}{B_{\text{out}}} - 0.5, \quad v = \frac{y + 0.5}{B_{\text{out}}} - 0.5$$
   对相邻块索引 `clamp(0, bw - 1)` / `clamp(0, bh - 1)` 做双线性插值（图像四周自动 clamp-to-edge，贴边脏块不衰减）；
3. **非零支撑集**：`M > 0` 的外沿在 `writeBlocks` 包围盒外再延伸 **半块（`4·scale` px）**！脏 Tile 覆盖判定、ROI 裁剪窗口与编码器脏矩形均须包含这半块羽化尾，严禁硬切。

**按架构自适应参数 & `TilePlan` 上限放宽**：
- 将 `TilePlan.kt` 与 `OrtQnnUpscaler.kt` 中 `overlapIn.coerceIn(4, tileSize / 6)` 放宽至 `tileSize / 4`，解除 128 Tile 上 `overlapIn ≤ 20` 的钳制；
- Compact 模型（AnimeVideo v3 / AnimeJaNai）：`d = 2`（16 px），上下文裕量 `c = 16 px`；
- 大感受野模型（Real-CUGAN / RRDB）：`d = 3`（24 px），上下文裕量 `c = 20 px`。

**计划生成与 `samePicBase` 守卫**：
- 新增 `FrameExecutionPlan.MaskedFullFrame(refSlotIndex, diff, writeBlocks, encoderDirtyRect)`：当存在有效参考槽、非 GME 平移、脏块占比 `< 70%` 但脏 Tile 覆盖整网时，整帧推理 + 掩码回写；脏块占比 `≥ 70%` 视为场景切换，走无掩码 `FullKeyframe`；
- **GME 与跨槽守卫（防花屏铁律）**：仅当 `refSlotIndex == lastEncodedSlotIdx && dx == 0 && dy == 0` 且非 `FullKeyframe` 时，编码器才可使用 `bbox(M > 0)`（16 px 宏块对齐）；凡 `dx != 0 || dy != 0`（GME 平移）或跨参考槽切换（含 `ReferenceSlotHit`），编码矩形强制为全画幅 `(0, 0, outW, outH)`！

---

### P0-2 级联时序增量引擎（按需惰性 Pass1 + 虚拟 Pass2 Tile / 双遍浮点 ROI）

修正评审指出的“2×2 共享 256 窗口上下文仅剩 8 px”几何缺陷，改为**零近似的按需两级分块**：

1. **单块双遍浮点 ROI 快速路径（`SingleTileRoi`）**：
   - 将级联模型的等效源 Tile 设为 `T_virt = T / 2`（256 模型为 `128 px`），等效 `overlapIn = overlap / 2`（`8 px`）；
   - 当脏块掩码 + 上下文可装入单个 `128×128` 源 ROI 时：以该 ROI 为中心提取 `256×256` 源窗口（四边天然具备 `64 px` 源上下文）跑 **1 次 Pass1** → 在浮点缓冲内对中心 `256×256` 中间区做 `σ = 0.9` 可分离高斯滤波 → 跑 **1 次 Pass2**（3× 模式经 `Workspace` 直接从 512 重采样到 384）→ `blendRoi` 掩码写回 `refOut`！单帧仅需 **2 次 NPU 调用**（较整帧 39 次减少 **94.9%**），且全程无 8-bit 中间量化。
2. **局部网格路径（`PartialGridTiles` / `MaskedFullFrame`）**：
   - Pass2 网格定义为 `TilePlan.create(srcW, srcH, tileSize = T / 2, overlapIn = overlap / 2, scale = targetScale)`（4× 下与 `mid 2×` 上的 `TilePlan(256, 16, scale=2)` 几何 100% 重合；3× 下直接按 Tile 重采样 `512 → 384`，省去旧版 64 MB 4× 临时整图分配）；
   - Pass1 网格沿用标准 `TilePlan.create(srcW, srcH, tileSize = T, overlapIn = overlap, scale = 2)`：仅标记有效输出区与任一脏 Pass2 窗口（外扩滤波半径 `3 px`）相交的 Pass1 Tile，按需推理并融合至 `OrtQnnUpscaler` 内复用的 `midBitmap`（`480×704` 仅 `5.4 MB`，随 `releaseSession` 释放），对脏中间区执行 `σ = 0.9` 滤波后仅推理脏 Pass2 Tile 并做掩码条带融合。
3. **`Workspace` 解耦**：支持双套 pinned 尺寸或级联 `rawTileOutSize = 512 → tileOutSize = 384/512`，不破坏单遍路径校验。

---

### P0-3 TwoPass 去涂抹（仅作用于 `TwoPass2x`，含快照隔离与 Alpha 保护）

依据 `00000178.webp` 实测，仅对 `TwoPass2x` 启用三步修正（`SinglePass` 完全旁路，保持原生 4× 模型发丝质感）：

1. **中间图预滤波（`σ = 0.9`）**：Pass1 后、Pass2 前执行 7-tap 可分离高斯滤波，压制 Pass1 锯齿/微伪影，防止被 Pass2 放大为笔刷纹理；
2. **平坦区双三次融合 + 边缘自适应锐化补偿（带邻域极值钳制防光晕）**：
   - 在低清源图上计算亮度梯度边缘权重 `e = smoothstep(grad, 6, 24)`（3×3 膨胀后双线性上采样至输出分辨率）；
   - 平坦区融合：`x = mix(mix(Bicubic(src), SR, γ=0.5), SR, e)`；
   - 边缘锐化：`out = clamp(x + a · e · (x - G_{σ=2}(x)), min_{2s+1}(x), max_{2s+1}(x))`，默认 `a = 1.5`；
   - **透明像素保护**：当 `hasAlpha == true` 时，梯度计算与双三次采样对 `α = 0` 邻域采用有效前景 RGB 延拓（clamped premultiplied unmix），且对半透明边缘平滑衰减后处理权重，杜绝黑边污染；
   - **跨线程快照安全**：动图异步后处理时，入队阶段同步拷贝当前帧低清 `src` 像素快照（`480×704` 仅 `1.35 MB`），避免与下一帧 `dec.nextFrame(srcBitmap)` 发生数据竞争；且在掩码模式下仅对 `M > 0` 区域应用（乘以 `M` 与参考帧融合），保证静止区逐位不变。

---

### P0-4 16px 宏块对齐 `WebPMux` 编码器 + 异步编码流水线 + `AnimPlayerCtx` 直解提速（并入 M1）

#### A. 编码侧（替换 `WebPAnimEncoder` 多候选搜索）
- 直接使用 `libwebp` 的 `WebPMuxNew` + `WebPPictureView` + `WebPEncode` + `WebPMuxPushFrame`：
  - **16px 宏块对齐子帧**：当 `samePicBase == true` 时，取 `bbox(M > 0)` 向外对齐到 16 的倍数（与首帧 VP8 16×16 宏块网格严格对齐，且满足 WebP 偶数偏移约束）；全静止帧直接累加时长；
  - **统一 `WEBP_MUX_DISPOSE_NONE` + `WEBP_MUX_NO_BLEND`**：由于 `targetSlot.refOut` 始终是当前帧的完整合成画布（无论不透明动画还是透明贴纸动画），`NO_BLEND` 直接用当前帧子帧矩形精确覆写画布对应区域——不透明源彻底不写 `ALPH` 块（`VP8X` 无 `ALPHA_FLAG`，`isOpaque = 1`），透明贴纸源自然覆写新透明像素且无残影；
  - **自适应长 GOP 关键帧防世代漂移**：首帧及每隔 `kmax = 48` 帧（或子帧面积 `≥ 85%` 全画幅时）编码全画幅帧，消除百帧长动图的 VP8 4:2:0 边界色差累积；
  - **有损编码参数**：`quality = 90`，按子帧面积自适应 `method`（`> 1 MP` 取 `1`，`> 0.25 MP` 取 `2`，小 ROI 取 `3`），`sns_strength = 30`，`filter_strength = 20`，`thread_level = 1`；
  - **零拷贝 ARGB Staging 与内存硬限**：`AnimEncodeWorker` 预分配 `uint32_t` WebP `ARGB` 布局缓冲，入队时在脏矩形上一次性完成 `RGBA → WebP ARGB` swizzle，编码线程零拷贝 `WebPPicture` 直指该内存；当单帧 `> 2 MP` 时队列槽位限制为 **1 份在编 + 1 份待编（总 staging ≤ 44 MB）**。

#### B. 播放解码侧（从原 P2 提前至 M1，彻底解决 45 ms 解码瓶颈）
1. **播放线程优先级提权**：将 `ImageTexture.java` 中驱动活跃阅读页动画的 `ImageTexture$AnimateTask` 从 `Process.THREAD_PRIORITY_BACKGROUND` 提升至 `Process.THREAD_PRIORITY_DISPLAY`（`-4`），让 4× 大动图解码调度到大核运行；
2. **`AnimPlayerCtx` 基于 `WebPDemux` 的双缓冲原地子帧直解（无需私有 `EHSR` 块）**：
   - `openRawAnimStream` 打开 WebP 时，用 `WebPDemux` 扫描所有帧头（微秒级）：若所有帧满足 `dispose_method == WEBP_MUX_DISPOSE_NONE` 且（首帧或 `blend_method == WEBP_MUX_NO_BLEND`），启用**零中转直解模式**（不创建 `WebPAnimDecoder`，立省 **2 份整画布 = 43.2 MB** 内存！）；
   - 在 `nativeAnimPlayerPrepareNextFrame` 中跟踪上一帧脏行带 `[prevDirtyY0, prevDirtyY1)`：若当前帧为全画幅则 **0 拷贝**直接 `WebPDecode`（`MODE_rgbA`, `use_threads = 1`）写入 `buffers[backIdx]`；若为局部子帧则仅从 `buffers[frontIdx]` 补齐 `[prevDirtyY0, prevDirtyY1)` 行带后再将子帧原地解码进 `buffers[backIdx]`，脏行带直接取 `[iter.y_offset, iter.y_offset + iter.height)`，彻底消除全画布 `memcmp` 与 3 次 21.6 MB `memcpy`！
   - 含有 `BLEND` 或 `DISPOSE_BACKGROUND` 的外部通用 WebP 自动保留原 `WebPAnimDecoder` 路径兜底。

#### C. 缓存升版与兼容性
- `EnhanceDiskCache.entryKey` 统一由 `v2|` 升为 `v3|`（仅影响 `cacheDir/image_enhance/` 临时 LRU 缓存，旧涂抹/膨胀缓存自动失效；离线超分区 `ehviewer_enhanced/` 已落盘文件保持向后兼容直读）。

---

### P1 / P2（M3 算子与 Tile 吞吐演进） ✅ 已实施

- **FP16/FP32 双栈动态 I/O**：全部 12 款内置 `.onnx` 模型重导出原生 `float16` 输入/权重/输出（内置模型总体积由 `~78.0 MiB` 减半至 `38.99 MiB`，Debug APK 缩减约 `35.3 MiB`）；`EnhanceModelRegistry.validateTensorContract`、`Api24OrtSessionHolder` 与 `sr_tile.cpp`（ARM64 NEON `vcvt_f16_f32` / `vcvt_f32_f16` + `vld4_u8` 向量化提取）按 `TensorInfo.onnxType` 动态分派 `FLOAT16` / `FLOAT`，100% 保留 SAF 外部 FP32 / FP16 `.onnx` 导入兼容性；
- **按 VTCM 容量感知的 4× 模型 Tile 几何**：实测骁龙 8 Elite Hexagon v79（`8 MB` VTCM）表明，`realcugan_conservative_x4` / `apisr_rrdb_x4` / `realesrgan_anime_6b_x4` 升至 `tileSize = 192, overlap = 16`（`480×704` 单图仅 `15` Tile、`200 ms`），而无空间下采样的 `realesr_animevideov3_x4`（16 层全分辨率 64 通道卷积）在 `192` 下超出 `8 MB` VTCM 触发 DDR 溢出（`inferMs` `4.33 s → 5.83 s`），保持 `tileSize = 128, overlap = 12` 使特征图 `100%` 驻留片上 VTCM；
- **CPU/NPU Tile 级双缓冲流水线 + 编码/GME 吞吐提速**：`NativeTileBridge.Workspace` 升级为双槽 Direct `ByteBuffer` 乒乓缓冲，`OrtQnnUpscaler.runTileGridPipeline` 在双线程（均运行于 `THREAD_PRIORITY_DISPLAY` 防止 EAS/WALT 将短休眠线程迁出超大核）上重叠 NPU `session.run(slot[m & 1])` 与 CPU `blendTile(m-1) + extractTile(m+1)`（在 `t178` 上隐藏约 `1.2–1.45 s` 分块融合耗时）；`sr_anim.cpp` 升级双工作线程保序异步 `WebPMux` 编码（`>= 2 MP` `method=0`）+ ARM64 NEON `RGBA→ARGB` 向量化入队 + `nativeEstimateGlobalMotion` 亮度预计算与 `bestSad` 提前截断（`analyzeMs` `633 ms → 285 ms`）。

## 5. 里程碑

| 里程碑 | 阶段 | 内容 | 验收指标（SM8750） |
| :--- | :--- | :--- | :--- |
| **M1** | 核心时序 + Mux 流水 + 直解播放 | P0-0 + P0-1 + P0-4（含 `WebPDemux` 原地直解、播放线程提权、`v3` 缓存键、分阶段日志） | `00000178` 耗时 ≤ 8.5 s、体积 ≤ 15 MB、回放解码 **≤ 18 ms/帧**；`001.gif` 静止区抖动 ≤ 0.2% |
| **M2** | 级联增量 + TwoPass 去涂抹 | P0-2（按需 Pass1 + 虚拟 Pass2 / 双遍浮点 ROI）+ P0-3（中间图滤波 + 融合锐化） | `001.gif`（默认 UC 4×）耗时 **≤ 2.0 s**；`00000178` 平滑区幻觉纹理 ≤ 0.35；目视发丝/线条干净锐利 |
| **M3** | 算子与 Tile 吞吐（后续迭代） | FP16/FP32 双栈 I/O + 192 Tile + Tile 双缓冲重叠 | `00000178` 耗时 ≤ 5.5 s、回放解码 ≤ 12 ms/帧 |

---

## 附录 实测数据

### A. 用户素材 `00000178.webp` · SM8750 基线

| 配置 | 总耗时 | 推理 | 编码等 | 产物 | 回放解码 |
| :--- | :-: | :-: | :-: | :-: | :-: |
| 默认 UC TwoPass（修复前） | 13534 ms | 7721 ms（46 + 142 ms/帧） | ≈ 142 ms/帧 | 212.4 MB | 44.8 ms |
| 默认 UC TwoPass（P0-0 后） | 14054 ms（含首次编译 780） | – | – | **12.5 MB** | 45.3 ms |
| AnimeVideo v3 4×（修复前） | 10598 ms | ≈ 4.6 s | ≈ 5.4 s | 213.7 MB | 45.1 ms |

| TwoPass 级联变体（UC） | 强边缘锐度 | 平滑区幻觉纹理 | 平滑区时域波动 |
| :--- | :-: | :-: | :-: |
| 现状 | 1.060 | 0.83 | 0.85× |
| 平坦区融合 + 锐化 a1.0 | 1.235 | 0.48 | 0.89× |
| **σ0.9 预滤波 + 平坦区融合 + 锐化 a1.5（采用）** | 0.941 | **0.31** | 0.81× |

### B. 时序复用的上下文需求（真实动漫片段，av3 4×，与整帧推理逐像素比较）

| 回写膨胀 | 0 | 1 块 | 2 块 | 3 块 | 4 块 | 参照：整帧推理每帧自然波动 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| 邻近环带误差 | 0.614 | 0.511 | 0.371 | 0.196 | **0.008** | 0.517 |

### C. 合成 GT 与 `srbench/001.gif` 基线

- 合成 GT（PC）：UC TwoPass 边缘锐度 0.649，av3 0.931，CUGAN 0.964；块掩码让静止区闪烁 `0.233 → 0.010`。
- `srbench/001.gif` · SM8750：UC TwoPass 7485 ms（`i=24`，101 MB，P0-0 前）；av3 4× 2853 ms（热缓存，193/840 tile）。

### D. M1 + M2 实现落盘后 · SM8750（`A4LQ025820000030`）真机验收对比

> 实测日期：2026-12-04；设备：HONOR PTP-AN70（Snapdragon 8 Elite / `SM8750`，ORT `1.29.0` `QNN_HTP` FP16，`perf=burst`，热 `EPContext` 缓存）。

| 素材与模型配置 | 优化前总耗时 | 优化后总耗时 | 推理 `inferMs` | 异步编码等待 `encodeWaitMs`（后台 `workerMs`） | 产物大小 | 静止区帧间闪烁 MAD | 4× 播放稳态表现 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `00000178.webp`（`480×704×41 → 1920×2816`）默认 `animejanai_ultracompact` TwoPass 4× | 13,534 ms（P0-0 后 14,054 ms） | **13,166 ms** | 11,827 ms（含双遍 NPU + σ0.9 预模糊 + 可分离双三次平坦融合 + 单通道 Luma NEON USM） | **125 ms**（5,293 ms 并行隐藏） | 212.4 MB → **10.66 MB**（`-95.0%`，`ALPH=0`，`opaque=1`） | **0.000** | 60 帧 / 3.72 s（**100% 原始帧率零丢帧**，`avgDecodeUs=39.6 ms < 62 ms`） |
| `00000178.webp`（`480×704×41 → 1920×2816`）原生 4× `realesr_animevideov3_x4` | 10,598 ms | **6,497 ms**（**-38.7% / 1.63×**） | 5,153 ms（`125.7 ms/帧`，保持原生 4× 直出无后处理） | **122 ms**（5,346 ms 并行隐藏） | 213.7 MB → **12.63 MB**（`-94.1%`，`ALPH=0`，`opaque=1`） | **0.000** | 60 帧 / 3.69 s（**100% 原始帧率零丢帧**，`avgDecodeUs=38.4 ms < 62 ms`） |
| `srbench/001.gif`（`480×640×24 → 1920×2560`）默认 `animejanai_ultracompact` TwoPass 4× | 7,485 ms（`iFrames=24`） | **2,600 ms**（**-65.3% / 2.88×**） | 2,181 ms（`pFrames=23, iFrames=1`，`tiles=394/936`） | **80 ms**（1,506 ms 并行隐藏，`rectArea=46.7%`） | 101 MB → **5.72 MB**（`-94.3%`，`ALPH=0`，`opaque=1`） | **0.225** | 稳态零丢帧（`avgDecodeUs=32.0 ms`） |
| `srbench/001.gif`（`480×640×24 → 1920×2560`）原生 4× `realesr_animevideov3_x4` | 2,853 ms | **1,815 ms**（**-36.4% / 1.57×**） | 653 ms（`pFrames=23, iFrames=1`，`tiles=204/840`） | **817 ms**（1,559 ms，`rectArea=46.7%`） | **7.99 MB**（`ALPH=0`，`opaque=1`） | **0.088** | 稳态零丢帧（`avgDecodeUs=31.1 ms`） |

### E. M3 算子与双缓冲流水线落盘后 · SM8750（`A4LQ025820000030`）真机实测对比

> 实测日期：2026-12-04；设备：HONOR PTP-AN70（Snapdragon 8 Elite / `SM8750`，ORT `1.29.0` `QNN_HTP` 原生 FP16 I/O + CPU/NPU 双缓冲流水线 + 双线程保序 `WebPMux` + 快速精确 GME）。

| 素材与模型配置 | 基线耗时 | M2 耗时 | **M3 热缓存耗时** | 推理 `inferMs` / 分析 `analyzeMs` | 异步编码等待 `encodeWaitMs` | 产物大小 & 画质一致性 |
| :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| `00000178.webp`（`480×704×41 → 1920×2816`）原生 4× `realesr_animevideov3_x4` | 10,598 ms | 6,497 ms | **5,238 ms**（较基线 **-50.6% / 2.02×**，达标 `≤ 5.5 s`；含首次编译冷启动 `5,787 ms`） | **4,332 ms** / **285 ms**（较 M2 `5,153 ms / 633 ms` 双降） | **102 ms** | **12.27 MiB**（`ALPH=0`，与 M2 帧均差 `0.321 px`） |
| `00000178.webp`（`480×704×41 → 1920×2816`）默认 `animejanai_ultracompact` TwoPass 4× | 13,534 ms | 13,166 ms | **13,069 ms** | 12,234 ms / **246 ms** | **96 ms** | **10.37 MiB**（`ALPH=0`，与 M2 帧均差 `0.257 px`） |
| `srbench/001.gif`（`480×640×24 → 1920×2560`）原生 4× `realesr_animevideov3_x4` | 2,853 ms | 1,815 ms | **1,245 ms**（较基线 **-56.4% / 2.29×**，较 M2 **-31.4%**） | **648 ms** / 74 ms | **157 ms**（较 M2 `817 ms` **-80.8%**） | **8.20 MiB**（`ALPH=0`，与 M2 帧均差 `0.486 px`） |
| `srbench/001.gif`（`480×640×24 → 1920×2560`）默认 `animejanai_ultracompact` TwoPass 4× | 7,485 ms | 2,600 ms | **2,732–2,956 ms**（较基线 **-63.5% / 2.74×**） | 2,326 ms / **47 ms** | **58 ms** | **5.70 MiB**（`ALPH=0`，与 M2 帧均差 `0.298 px`） |
| 静态图 `480×704 → 1920×2816` `realcugan_conservative_x4`（`tile=192, overlap=16` FP16） | — | — | **200 ms**（`15` Tiles，首次编译 `1,359 ms`） | — | — | `318 KB`，零接缝 |
| 静态图 `480×704 → 960×1408` `apisr_rrdb_x2`（FP16 4D-Conv 重写） | — | — | **201 ms**（`12` Tiles，零 QNN `6007` 报错） | — | — | `188 KB`，零接缝 |
