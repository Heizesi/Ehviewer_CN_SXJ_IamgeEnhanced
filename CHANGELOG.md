# Changelog

本文件记录 **EhViewer Enhanced**（基于 [`xiaojieonly/Ehviewer_CN_SXJ`](https://github.com/xiaojieonly/Ehviewer_CN_SXJ) `BiLi_PC_Gamer` 分支定制的端侧 AI 超分增强版）的全部版本变更历史。

上游原版 `Ehviewer_CN_SXJ` 的历史更新记录请参阅 [README.md#changelog](README.md#changelog) 与 [2025年及更早更新日志](feedauthor/year2025-life-broken-down.md)。

---

## [v2.0.2.10-enhance.18] - 2026-12-12

> `versionCode: 129` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.18)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1`–`enhance.17` 覆盖升级）

### `AnimTurbo V2`：三级零膨胀动图超分流水线、视频编码帧间引擎 V2 与全链路 Direct QNN ION 统一
- **三级 `O(1)` 异步帧流水线 & GLES 3.0 `dirtyRect` 显存增量同步（`AnimatedPageUpscaler.kt` + `Mp4AnimEncoder.kt` + `sr_anim.cpp`）**：
  - 源侧升级为 4 槽 `1×` 引用计数环 + `EhAnimDecodePipe` 预取线程，新增 `nativeAnimDecoderNextFrameFused` 原地 NEON 纯白底（`#FFFFFF`）融合解码，省去 `27 MiB` 冗余拷贝缓冲。
  - 编码侧引入 `EhAnimEncodePipe` 异步 EGL/HEVC 线程与 `RefSlot` 短时上传栅栏（**0 额外 4K CPU `Bitmap`**），配合 OpenGL ES 3.0 `GL_UNPACK_ROW_LENGTH` 局部脏区 `glTexSubImage2D` 上传、同槽 `0 B` 跳过及双槽 FBO `glCopyTexSubImage2D` 显存增量镜像同步。
- **视频编码级帧间运动引擎 V2（自动启用高帧率分层 B 帧微 GOP，`TemporalFrameAnalyzer.kt` + `sr_anim.cpp`）**：
  - 新增逐块多参考 `Slot 0` 黄金背景反遮挡恢复、`TMVP` 时序速度投影、`1/s`-pel 高分晶格亚像素运动补偿（`refOut` 整数精确平移 + `1×` 锚点 Q8 4-tap Catmull-Rom 锁步校验）、`16×16 → 8×8` 轮廓边界四叉树分裂与 `FrameExecutionPlan.DualSlidingRoi` 双滑窗路径。
  - 对 `>= 30 fps`（`delayMs <= 34 ms`）高帧率局部运动动图**自动无缝启用**带 `1×` 源帧真值门控的分层 B 帧微 GOP `(L0, B=F_{2m+1}, L1=F_{2m+2})`：奇数帧双向运动补偿合成，遇到眨眼/闪光等新增局部细节自动触发残差 ROI 修补，严格不污染 `ReferenceFrameRing`。
- **全链路 Direct QNN ION 零拷贝统一与 NEON 核加速（`sr_qnn.cpp` + `sr_tile.cpp` + `RifeVfiEngine.kt` + `OrtQnnUpscaler.kt`）**：
  - 新增 `nativeExecuteRoiAtlas`，单次锁图完成 `SingleTileRoi`、`DualSlidingRoi`（双缓冲 CPU/HTP 流水）与 `MultiTileRoiAtlas` 的 ION 共享内存直通推理与 `NHWC_UINT8 / LUMA8` NEON 写回。
  - `RifeVfiEngine` 光流补帧升级为 `htp_graph_finalization_optimization_mode=3` + **Direct QNN ION（`nativeOpenRifeSession` / `nativeExecuteRifePair`）**，免解包 `11.9 MiB` `.onnx` 热缓存秒开，并支持 `3×` 补帧第 2 时间步前 6 通道 RGB 零拷贝复用。
  - `TwoPass2x` 后处理缓冲 `thread_local` 池化并完成 Sobel/膨胀/双三次插值、帧差分与 GME 的 ARM64 NEON 向量化，补齐 `TwoPass2x` 单色 `Luma` 路由、紧致内容区裁剪与在线动图重模型 `Tier 1.5 / ENAF` 旁路（严格保留 2-Slot 在线会话上限）。
- **在线阅读器本地源文件 `mmap` 直读与视口先行交付（`GalleryProvider.java` + `DirGalleryProvider.java` + `EhGalleryProvider.java` + `EnhanceDiskCache.kt`）**：
  - 本地目录与已落盘画廊动图直传 `File` 走 `MappedAnimSource` `mmap` 零拷贝解码（免除最高 `64 MiB` Java `byte[]` 与 C++ 缓冲重复分配）；超分 `.mp4` 生成后即刻热替换当前阅读视口，并通过 `stagingFiles` 线性一致注册在后台线程异步落盘 `EnhanceDiskCache`。

### 验证结果
- **骁龙 8 Elite（`HONOR PTP-AN70 / SM8750`，`direct_qnn_ion`）真机热缓存实测**：
  - **`RifeVfiEngine` Direct QNN ION**：热缓存会话加载仅 **`49–58 ms`**，`3×` VFI 6 通道复用下平均 **`29.5 ms/次`**。
  - **`33.3 fps` 25 帧局部人物运动动图（`480×704 → 960×1408`，含 `2×` VFI 输出 `50` 帧 `66.7 fps` HEVC `.mp4`）**：自动命中 **`biB=12`** 分层 B 帧，NPU 分块由 `150` 降至 **`30`（`-80.0%`）**，`decodeWait = 4 ms`、**`inferMs = 51 ms`（均摊 `2.04 ms/帧`）**、**`encodeWait = 1 ms`**、局部脏区上传占比 **`rectArea = 15.6%`**，总耗时 **`1,048 ms`**（纯超分+编码部分仅 `~234 ms`）。
  - **`16.7 fps` 12 帧局部运动 + `3×` 50fps 补帧（`480×640 → 960×1280`，输出 `36` 帧）**：分块 **`17/72`（`-76.4%`）**，`inferMs = 30 ms`、`encodeWait = 2 ms`、`rectArea = 23.5%`，总耗时 **`878 ms`**。
  - **`20.0 fps` 16 帧双局部动态簇（`640×640 → 1280×1280`，输出 `32` 帧）**：分块 **`22/144`（`-84.7%`）**，`inferMs = 37 ms`、`encodeWait = 3 ms`，总耗时 **`808 ms`**。
  - **`33.3 fps` 17 帧 `4×` `TwoPass2x`（`240×320 → 960×1280`，输出 `34` 帧）**：自动命中 **`biB=8`**，分块 **`50/136`（`-63.2%`）**，`decodeWait = 1 ms`、`encodeWait = 1 ms`、`rectArea = 23.6%`，总耗时 **`970 ms`**；前台 `Mp4AnimPlayer` OES 硬件循环播放零崩溃、零 GL 错误。
  - 全套 `19` 个测试套件 / `111` 个增强、阅读器与版本 JVM 单测全部通过（新增 `AnimTurboV2Test`）；签名 Release APK 全部 AArch64 `.so` 通过 `0x4000`（16KB）页对齐与签名校验。

## [v2.0.2.10-enhance.17] - 2026-12-11

> `versionCode: 128` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.17)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1`–`enhance.16` 覆盖升级）

### Wave 6A：`EhSR Turbo v4.5` Hexagon v79 VTCM 分块几何寻优与在线阅读缓存无损 `.ehimg` 升级
- **`EhSR Turbo v4.5` 零重训 VTCM 分块几何寻优（`Tile 320 / 256` + `overlap = 10`）**：
  - 新增 `tools/wave4_sr/retarget_tile_wave4.py` 无损重设全卷积 QDQ ONNX 静态 Tile 尺寸并清理孤立 I/O 初始值，经 ORT 核验与原模型内部像素 **`0` 比特误差**（`bit_exact_interior_diff = 0`）。
  - 在骁龙 8 Elite（Hexagon v79 `8 MB VTCM`）真机完成 `Tile 192 / 224 / 256 / 320 / 384` 与 `overlap = 8 / 10 / 12 / 16` 三轮硅片横评：
    - **`2×` 锁定 `Tile 320, overlap = 10`**：规避全分辨率 `C=64` 在 `Tile 384`（单层 `9.44 MB > 8 MB VTCM`）触发的 DDR Spill，稳驻片上 VTCM 并将 `1200×1700` 分块数由 `48` 减半至 **`24`**；
    - **`3× / 4×` 锁定 `Tile 256, overlap = 10`**：稳驻片上 VTCM 并将 `480×704` 分块数由 `15` 骤降至 **`6`**（`-60%`）；
    - **`overlap = 10` 黄金重叠度**：与 `overlap = 8` 分块数完全一致，同时跨缝带 PSNR 高出 **`3.6–5.1 dB`**（接缝 `MAE = 0.019–0.140 / 255`，全图相对整图单遍直出 PSNR 差距 `≤ 0.03 dB`）。
- **在线阅读 `EnhanceDiskCache` 升级为 100% 数学无损极速 `.ehimg`（`sr_ehimg.cpp` + `NativeEhimgBridge.kt` + `EnhanceDiskCache.kt` + `GalleryProvider.java`）**：
  - `sr_ehimg.cpp` 新增 `kFmtAuto = 0` 单遍 ARM64 NEON 早退无损探测（全图严格 `A == 255 && R == G == B` 自动采用 `Luma8 1 B/px`，遇彩色像素早退切 `RGB24 3 B/px`，含透明像素早退切 `RGBA32 4 B/px`，`0` 像素误差）与 `nativeEncodeBitmapToStream`（`256 KiB` 定长分块直写 `DiskLruCache` 输出流，消除 `8–15 MiB` 大 `ByteArray` Java 堆分配）。
  - 读取侧采用 `FileInputStream` `pread` 32B 头探测 + `ImageSizeGuard` 前置门禁 + `mmap` 零拷贝直解，命中缓存解码期间临时将后台 I/O 线程提权至 `THREAD_PRIORITY_DEFAULT`，100% 向后兼容既有 `.webp / .png / .mp4` 缓存条目，并将默认在线磁盘缓存配额扩展至 `512–1536 MiB`。

### 验证结果
- **骁龙 8 Elite（`HONOR PTP-AN70 / SM8750`，`direct_qnn_ion`）真机实测**：
  - **`ehsr_v4_rgb_x4` & `ehsr_v4_luma_x4`**（`480×704 → 1920×2816`，`Tile 256, ov=10`，6 tiles）：单页最快双双突破个位数至 **`9 ms`**（较 `Real-ESRGAN Anime 6B` 提速 **`40.8×`**、较 `AnimeVideo v3 4×` 提速 **`4.67×`**）。
  - **`ehsr_v4_luma_x3` & `ehsr_v4_rgb_x3`**（`480×704 → 1440×2112`，`Tile 256, ov=10`，6 tiles）：单页最快降至 **`5 ms`**（原 `8.0 ms`）与 **`16 ms`**（原 `17.0 ms`）。
  - **`ehsr_v4_rgb_x2` & `ehsr_v4_luma_x2`**（`1200×1700 → 2400×3400`，`Tile 320, ov=10`，24 tiles）：单页最快降至 **`24 ms`**（原 `31.3 ms`，提速 **`~23%`**）与 **`26 ms`**（原 `29.0 ms`）。
  - **在线 `.ehimg` 无损缓存读写**：`1440×2112` 黑白页落盘 **`6.0–7.2 ms`**（`1.5 MiB`）、`1920×2816 (4×)` 黑白页落盘 **`10.6–12.3 ms`**（`3.2 MiB`）、`2400×3400 (8.16 MP)` 黑白页落盘 **`9.7–15.5 ms`**（`3.3 MiB`）且双页并发 `mmap` 回读 **`18.0–23.0 ms`**，彻底消除此前在线预超分 `WebP q92` 的二次有损压缩与 `120+ ms` 编码延迟。
  - 全套 `18` 个测试套件 / `105` 个增强、阅读器与版本 JVM 单测全部通过（新增 `EnhanceDiskCacheEhimgTest`）；签名 Release APK 全部 `18 / 18` 个 Android AArch64 `.so` 通过 `0x4000`（16KB）页对齐与签名校验。

## [v2.0.2.10-enhance.16] - 2026-12-11

> `versionCode: 127` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.16)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1`–`enhance.15` 覆盖升级）

### Wave 4.5 感知重训：全分辨率 `EhSR Turbo v4.5`（`Real-ESRGAN Anime 6B` 感知/GAN 蒸馏）
- **全分辨率 `EhSRFullRes` 架构升级（根治 4× 肉眼发糊，总体积再降 `19.5%` 至 `2.38 MiB`）**：
  - 取消 Wave 4 初版的 `S2D(2)` 空间砍半，全部 6 款 `2× / 3× / 4×`（RGB + 隐藏伴生 1-Ch Luma 黑白漫专模）切换为全分辨率 `EhSRFullRes`（`C=64`，`2×: B=8 / Tile 256`、`3×: B=10 / Tile 192 (overlap 12)`、`4×: B=12 / Tile 192 (overlap 16)`），新增每 4 块周期残差跳连（`f = f + f0`）+ 7 分支 `EcbRepConv` 可微融合 + 折叠尾跳 + 训练期激活封顶正则，6 模型总重由 `2.96 MiB` 降至 **`2.38 MiB`**（全系内置 18 款超分模型总计 `27.38 MiB`），保留既有 `ehsr_v4` / `ehsr_v4_luma` 家族 ID 兼容已有用户配置。
- **`Real-ESRGAN Anime 6B` 全倍率感知蒸馏 + Real-ESRGAN 二阶盲退化 + UNet-SN GAN**：
  - 教师统一升级为冻结 `RealESRGAN_x4plus_anime_6B.pth`（`4×` 直出，`3×/2×` 由 `4×` 锐利输出抗锯齿双三次下采样获得），高权重（`0.70`）蒸馏彻底消除纯 L1 条件均值模糊。
  - 退化管线升级为 `20%` 干净 + `45%` 一阶压缩 + `35%` **Real-ESRGAN 二阶盲退化**（两次高斯 / 2D circular windowed sinc 振铃滤波 + 中间尺度缩放 + 双重 JPEG/WebP 压缩 + 噪声）。
  - 两阶段训练：前 65% 采用 `Charbonnier + Sobel/Laplacian 边缘 + 4 层 VGG19 预激活感知损失`，后 35% 接入 `UNetDiscriminatorSN`（`λ_gan = 0.03`）精修动漫线条与日漫网点，并以感知综合指标选优。
- **残差链 `SmoothQuant` + 100% FP32 感知 `W8A8` QAT（`tools/wave4_sr/`）**：
  - 新增 `equalize_fullres_smoothquant` 对残差骨架（`stem` + 每 4 块出口）统一缩放以将 `Concat([f, x])` 特征峰值对齐至 `1.0`；随后 1,500 步 `LSQ/STE` W8A8 QAT **100% 监督于冻结锐利 FP32 EMA 模型**（`L1 + 1.5*MSE + 0.35*Edge + 0.12*VGG19`），防止量化微调回退模糊；6 款模型 `ORT W8A8 vs FP32 = 42.83–48.49 dB`，`edgeKeep ≈ 1.00`。
  - 新增 `tools/wave4_sr/visual_compare_v45.py` 六列肉眼画质对比拼图工具，同步更新 `manifest.json`、`THIRD_PARTY_NOTICES.md`、`EnhanceModelRegistryTest.kt` 与 `DESIGN_OFFLINE_TURBO_V2.md`。

### 验证结果
- **骁龙 8 Elite（`HONOR PTP-AN70 / SM8750`，100% 单 `EPContext` `direct_qnn_ion`）真机实测与肉眼验收**：
  - **`ehsr_v4_rgb_x4`**（彩图 4×, `480×704 → 1920×2816`, `502 KB` / `Tile 192`）：单页稳态 **`12.0 ms`**（最快 `11 ms`，较 `Anime 6B` 提速 **`30.6×`**、较 `AnimeVideo v3` 提速 **`3.50×`**），二阶盲退化 `EdgeRatio` 由旧 v4 `0.52–0.69` 跃升至 **`0.64–0.95`**（`W8A8 vs FP32: 46.75 dB`）。
  - **`ehsr_v4_luma_x4`**（黑白 4×, `480×704 → 1920×2816`, `481 KB` / `Tile 192`）：单页稳态 **`11.3 ms`**（最快 `9 ms`，较 `Anime 6B` 提速 **`32.5×`**、较 `AnimeVideo v3` 提速 **`3.72×`**），二阶盲退化 `EdgeRatio` 由 `0.60` 跃升至 **`0.94`**（逼近 `Anime 6B` `0.99`）。
  - **`ehsr_v4_rgb_x3` / `luma_x3`**（`480×704 → 1440×2112`, `Tile 192`）：单页稳态 **`17.0 ms` / `8.0 ms`**（较 `AnimeVideo v3 3×` 提速 **`2.7×` / `5.8×`**，`W8A8 vs FP32: 48.49 / 43.40 dB`）。
  - **`ehsr_v4_rgb_x2` / `luma_x2`**（`1200×1700 → 2400×3400`, `Tile 256`）：单页稳态 **`31.3 ms` / `29.0 ms`**（较 `AnimeVideo v3 2×` 提速 **`6.4×` / `6.9×`**，`W8A8 vs FP32: 47.56 / 47.41 dB`）。
  - **实拍出图核验与 Wave 5 `.ehimg` 离线端到端吞吐（全独立页 `dup=0, cg=0`）**：4× 实机输出相对 `Anime 6B` `best_shift = (0, 0)`、零接缝与色偏，观感在动漫插画、彩漫对白与黑白日漫网点细字上显著超越旧 `EhSR v4` 与 `AnimeVideo v3`；24 页 8.16 MP 彩图 **`754 ms` (`31.83 p/s`, NPU `89.8%`)**、24 页 8.16 MP 黑白漫 **`793 ms` (`30.26 p/s`, NPU `90.4%`)**、12 页 4× 黑白漫 **`169 ms` (`71.01 p/s`)**、12 页 4× 彩图 **`204 ms` (`58.82 p/s`)**。
  - 全套 `17` 个测试套件 / `102` 个增强、阅读器与版本 JVM 单测全部通过（0 失败，0 跳过）；签名 Release APK 全部 AArch64 `.so` 通过 `0x4000`（16KB）页对齐与签名校验。

## [v2.0.2.10-enhance.15] - 2026-12-11

> `versionCode: 126` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.15)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1`–`enhance.14` 覆盖升级）

### Wave 5 离线无损极速编码格式（`.ehimg` RGB24/Luma8 + Planar Sub-Up + LZ4）与三线程并行解码重构
- **L2 缓存分条无损本地缓存格式 `.ehimg`（`sr_ehimg.cpp` + BSD-2-Clause `lz4 v1.10.0` + `NativeEhimgBridge.kt`）**：
  - 采用 32 字节 `EHIMG1\0\0` 定长头 + `64` 行 L2 缓存友好条带 + 不可压缩条带 `0x80000000` 零开销回退原始负载。
  - ARM64 NEON 单遍打包与解包：黑白不透明自动选用 `Luma8`（`1 B/px`），彩色不透明自动选用 **`RGB24`（`3 B/px`，无色度子采样、100% 数学无损、零红蓝细线溢色）**，透明图选用 `RGBA32`（`4 B/px`）；`Luma8` / `RGB24` 启用 `kFlagPlanarSubUp`（`vld4q_u8 → vsubq_u8 → vst1q_u8` 平面化垂直差分 + `LZ4_compress_fast(..., accel=8)`），兼顾 100% 逐像素无损与约 14–19% 体积压缩。
  - `OfflineFastImageEncoder` 默认切换至 `FAST_EHIMG_LZ4`，本地目录通过 `StaticImageFileEncodeHook` C++ 零 Java 堆直写临时文件并原子重命名，消除 `ByteArrayOutputStream` 堆分配与二次拷贝。
- **Stage 1 三线程保序并行解码 + 单遍 NEON 融合探测（`sr_tile.cpp` + `OfflineTurboPipeline.kt`）**：
  - 新增无除法 ARM64 NEON `nativeProbeSourceBitmap`，将不透明检测、黑白检测、`dHash` 感知签名与 `4×4` 粗粒度亮度 4 遍全图扫描融合为单遍（SM8750 实测 `6.04 ms → 0.91 ms`，提速 **`6.64×`**，四项结果 100% 逐位一致），并透传 `knownMonochrome` 免去输出图二次扫描。
  - Stage 1 升级为 `3` 线程有界保序并发解码（附无锁原子状态机 `PendingDecodeTask`，确保暂停/取消时零临时文件与 Bitmap 泄漏），并将 `MAX_IN_FLIGHT_ENCODE_BYTES` 提升至 `160 MiB`、`OUTPUT_POOL_MAX_BYTES` 提升至 `144 MiB`，释放 8.16 MP 全 4 编码线程满并发。
  - 修复 `OfflineStaticAnchorCache` 在 `.ehimg`/本地直写路径下的 `K=64` 历史锚点召回 `OneShotValue` 未完成潜在死锁、历史 `ExactDuplicate` 回退及 `slots[0] == null` 超预算驱逐边界。
- **阅读器 `mmap` 零拷贝直读与无感 PNG 导出（`DirGalleryProvider.java` + `Image.kt`）**：
  - `SUPPORT_LOCAL_READER_EXTENSIONS` 新增 `.ehimg`，阅读器自动嗅探 `EHIMG1\0\0` 后经 `mmap` + NEON 直接解压进 `ARGB_8888 Bitmap` 走 `TILE_FULL` 单次 `glTexImage2D` 渲染；用户触发保存/分享图片时 `DirGalleryProvider.save()` 自动无损转码导出标准 `.png`（实测 `pngDiffPx = 0`）。

### 验证结果
- **骁龙 8 Elite（`HONOR PTP-AN70 / SM8750`，`direct_qnn_ion`，真实未见漫画/动漫图集 `dup=0, cg=0, fb=0`）真机实测**：
  - 单核 `2400×3400`（8.16 MP）编解码与无损核验：`Luma8` 编码 **`7.94 ms`** / `mmap` 解码 **`5.72 ms`**（`3.21 MiB`，较 JPEG 编码快 `4.07×`、解码快 `3.06×`）；`RGB24` 编码 **`20.13 ms`** / `mmap` 解码 **`11.70 ms`**（`8.37 MiB`，较 JPEG 编码快 `1.54×`、解码快 `1.33×`）；`LUMA8 / RGB24 / RGBA32` 及 `.ehimg → .png` 导出全部实测 **`diffPx = 0 / maxDiff = 0`**（100% 数学无损）。
  - 端到端离线批处理（`EhSR Turbo v4`）：
    - **24 页黑白漫 `1200×1700 → 2400×3400`（8.16 MP）**：总耗时 **`397 ms`**（**`16.5 ms/p`, `60.45 p/s`**，NPU 占比 **`85.1%`**，较 Wave 4 `1,692 ms` 再提速 **`4.26×`**，均重 `4.05 MiB/p`）
    - **24 页全彩图 `1200×1700 → 2400×3400`（8.16 MP）**：总耗时 **`477 ms`**（**`19.9 ms/p`, `50.31 p/s`**，NPU 占比 **`82.8%`**，较 Wave 4 `1,903 ms` 再提速 **`3.99×`**，均重 `12.73 MiB/p`）
    - **12 页黑白漫 `480×704 → 1920×2816`（4×）**：总耗时 **`93 ms`**（**`7.8 ms/p`, `129.03 p/s`**，较 Wave 4 再提速 **`2.58×`**）
    - **12 页全彩图 `480×704 → 1920×2816`（4×）**：总耗时 **`150 ms`**（**`12.5 ms/p`, `80.00 p/s`**，较 Wave 4 再提速 **`2.47×`**）
    - **24 页全彩图（`AnimeVideo v3 2×`）**：总耗时 **`4,595 ms`**（NPU 饱和度 **`97.6%`**，编码 CPU 耗时降 `23%`）
  - 全套 `93 / 93` 增强与离线流水线 JVM 单测通过；签名 Release APK 全部 AArch64 `.so` 通过 `0x4000`（16KB）页对齐与签名校验。

## [v2.0.2.10-enhance.14] - 2026-12-10

> `versionCode: 125` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.14)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1`–`enhance.13` 覆盖升级）

### OfflineTurbo V2 全栈离线极速架构（Wave 1–Wave 4）与 Hexagon 原生 `EhSR Turbo v4` 模型族
- **Wave 4 Hexagon v79 原生超分模型族 `EhSR Turbo v4`（6 款 `W8A8` 模型共 `2.96 MiB`）+ 1 通道黑白漫灰度引擎**：
  - **硅片先行架构重写**：在 SM8750 真机摸底 34 种骨架后锁定 `C=64` + 两阶段 `S2D2 Two-Stage`（`4D Strided-Conv S2D(2) → 10–12× EcbRepConv+ReLU → DepthToSpace(2) → 1× 全分辨率细线条精修 + 折叠尾跳 → DepthToSpace(S)`），原生覆盖 `2×`（`Tile 384`）、`3×`（`Tile 256`）、`4×`（`Tile 256`），训练期采用 7 分支可重参数化 `EcbRepConv` + 零部署开销激活封顶正则，在 `5,366` 张真实无损高清二次元插画（`ArtCNN/Danbooru2024`）与官方日漫原页（`GANMA!/Comic Walker`）上经冻结 `Real-CUGAN Conservative` 教师蒸馏与 GPU Deploy-before-QAT `W8A8` 导出（`ORT W8A8 vs FP32 = 42.37–46.74 dB`）。
  - **1 通道黑白漫灰度加速引擎（`kBufFmtNhwcUint8Luma = 6`）**：`sr_tile.cpp` / `sr_qnn.cpp` 新增 ARM64 NEON 零浮点单通道提取（`vrhaddq_u8`）、1/3 ION DMA 零拷贝传输、灰度广播写回（`vst4q_u8`）及 `< 0.2 ms` 黑白页检测器（`nativeIsBitmapMonochrome`）；`ehsr_v4` 在在线阅读与离线批处理下对黑白漫自动零感路由至隐藏伴生模型 `ehsr_v4_luma_x{2|3|4}`。
- **Wave 3 Deploy-before-QAT `W8A8` 量化升级 + Tier 1.5 / 混合格式 `ENAF` 动态分流**：
  - 新增 `tools/export_sr_onnx/qat_w8a8_sr.py`（SmoothQuant + Tail-Skip 对齐 + LSQ/STE + `TensorQuantOverrides`），将 3 款 `AnimeJaNai V3`（`Compact / UltraCompact / SUC`）无损升级为纯零屏障 `qdq_w8a8_qat_nhwc_u8`（单 `EPContext` `direct_qnn_ion` 提速 **`2.66×–2.90×`**）。
  - `sr_tile.cpp` / `sr_qnn.cpp` / `OrtQnnUpscaler.kt` 实现单遍 NEON 5 级复杂度路由、`Tier 1.5` 无过冲方向锐化 CPU 旁路，以及离线重型模型（`APISR RRDB` / `Real-CUGAN` / `Anime 6B`）同流水线**混合格式（`FP16`/`UINT8`）`ENAF` 双模型逐块动态分流**（`cugan_x2` 综合提速 **`2.98×`**、`apisr_x2` 综合提速 **`2.22×`**）。
- **Wave 1–2 `OfflineTurboPipeline` 端到端全链路加速**：
  - 新增 `nativeDetectTightContentRoi` + `nativeFillSolidMargins` 漫画留白紧致内容区 ROI 裁切与纯色边缘直填、全画廊 `K=64` 历史 pHash 锚点召回与 CG 差分增量复用、有界字节预算并发编码门控（4 线程编码池 + `AUTO_FAST` SIMD JPEG / 快速 WebP / 可选硬件 HEIF）及 `DirGalleryProvider` `.jpg/.webp/.heic` 零重算直读。

### 验证结果
- **未见真实数据集横向画质实测（`val_artcnn` 彩色插画 & `val_manga_bw` 官方日漫）**：
  - `ehsr_v4_rgb_x2`：`Clean 35.96 dB` / `JPEG75 33.04 dB`（较 `Real-CUGAN 2×` `+3.20 / +1.41 dB`、较 `AnimeVideo v3 2×` `+3.59 / +1.87 dB`）
  - `ehsr_v4_luma_x2`：`Clean 28.54 dB` / `JPEG75 26.84 dB`（较 `AnimeVideo v3 2×` `+3.44 / +2.01 dB`，白/灰/黑平场漂移 `0.00/0.00/0.00`）
  - `ehsr_v4_rgb_x3` / `luma_x3`：`Clean 32.37 dB` / `24.94 dB`；`ehsr_v4_rgb_x4` / `luma_x4`：`Clean 29.66 dB` / `22.38 dB`（全倍率均超越 `AnimeVideo v3` 与 `Real-CUGAN 保守版`）
- **骁龙 8 Elite（`HONOR PTP-AN70 / SM8750`，`direct_qnn_ion`）真机实测**：
  - 单页稳态：`ehsr_v4_rgb_x2` `1200×1700 → 2400×3400` **`14.9 ms`**（`luma_x2` **`12.2 ms`**）、`rgb_x3` **`10.5 ms`**（`luma_x3` **`5.0 ms`**）、`rgb_x4` **`6.9 ms`**（`luma_x4` **`5.8 ms`**）；6/6 模型 100% 单 `EPContext`，热加载 `5–17 ms`，8/8 真实未见图 `best_shift = (0, 0)`。
  - 离线端到端批处理（全独立页 `dup=0, cgDiff=0`）：24 页 8.16 MP 黑白漫 **`1,692 ms` (`14.18 p/s`, NPU `297 ms`)**、24 页 8.16 MP 全彩漫 **`1,903 ms` (`12.61 p/s`, NPU `351 ms`)**、12 页 4× 5.4 MP 黑白漫 **`240 ms` (`50.00 p/s`, NPU `70 ms`)**、12 页 4× 全彩图 **`370 ms` (`32.43 p/s`, NPU `80 ms`)**。
  - 全套增强与阅读器集成 JVM 单测通过；签名 Release APK 全部 `18 / 18` 个 AArch64 `.so` 通过 `0x4000`（16KB）页对齐校验。

## [v2.0.2.10-enhance.13] - 2026-12-10

> `versionCode: 124` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.13)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1`–`enhance.12` 覆盖升级）

### 深度算子重写、直连 QNN HTP 零拷贝引擎与端到端低延迟优化（P0 + P1 + P2 + P3-D）
- **P0/P1 全系 12 款内置模型算子代数重写与 NHWC 量化升级（模型总体积 `36.57 MiB → 25.04 MiB`，`-31.5%`）**：
  - **6 款 `SRVGGNetCompact`（`AnimeVideo v3` 2×/3×/4×、`AnimeJaNai Compact / UltraCompact / SUC`）**：将 4×→2×/3× 尾部重采样及 `NearestUpsample + Add` 全局残差代数折叠进末层卷积与 `DepthToSpace`，消除高分辨率 `Resize / AveragePool / Add` 节点与巨额中间特征缓冲，全面升级为 `W8A16` QDQ + NHWC `UINT8` 直输直出（`realesr_animevideov3_x4` 在折叠高分缓冲后升级至 `192` Tile 驻留片上 VTCM）。
  - **3 款 `RRDBNet`（`Real-ESRGAN Anime 6B` 4×、`APISR RRDB` 2×/4×）**：将 `NearestUpsample(2) + Conv3×3` 代数等价重写为 4 路非对称填充 `Conv2×2 + DepthToSpace(2)`（削减 55.6% 上采样 MAC 并消除 `Resize` 缓冲），4× 型号收紧至 `160` Tile 并升级为 `W8A16` QDQ + NHWC `UINT8` 直输直出；3 款 `Real-CUGAN 保守版` 同步升级为原生 NHWC `FP16`。
  - **EPContext 与编译配置增强**：`OrtQnnUpscaler` 开启 `htp_graph_finalization_optimization_mode=3` 与 `vtcm_mb=8`，支持 NHWC `UINT8 / FP16 / FP32` 张量动态契约识别，100% 兼容用户通过 SAF 导入的外部 NCHW/NHWC `.onnx` 模型。
- **P2 原生 C++ QNN HTP 直连推理引擎（`sr_qnn.cpp` + `NativeQnnBridge`）**：
  - 通过 `dlopen` 直连 APK 内置 `libQnnHtp.so` / `libQnnSystem.so` 与 `/vendor/lib64/libcdsprpc.so`（`rpcmem` ION/DMA-BUF 共享内存 + `QnnMem_register` 零拷贝），直接复读 ORT 在线编译落盘的 QNN Context Binary（无需离线预编译 `.dlc/.bin`），并保持失败自动回退 ORT QNN/CPU 路径。
  - 将完整静态/局部网格分块循环（`SOLID/SMOOTH` 探针旁路 + ARM64 NEON NHWC `UINT8/FP16` 提取 + 乒乓 ION 双缓冲 `NpuPipeWorker` + 融合写回）整体下沉至 C++，消除每分块跨 JNI 与 ORT 调度开销。
- **P3-D 阅读器端到端低延迟与资源协同**：
  - **400ms 防抖 HTP Idle 回落**：`NpuPipeWorker` 以 `condition_variable::wait_until` 实现 `400 ms` 延迟回落，连续翻页/预加载与动图帧间保持热 Burst 零 FastRPC DCVS 抖动，空闲满 `400 ms` 自动降回 `Idle` 省电；在 `trimMemory`、`releaseSession`、`close` 时立即回落 `Idle`。
  - **静态输出 Bitmap 复用池（`EnhanceBitmapPool`）**：72 MiB / 4 槽精确尺寸 LRU 池搭配独立 `Image.createPooled(bitmap, recycler)` 生命周期回调，消除连续翻页大 Bitmap 分配与 GC 抖动，动图超分前及 `onTrimMemory` 时自动清池。
  - **异步预加载原生 `libwebp` 落盘**：`EnhanceDiskCache.putBitmap` 接入 `nativeEncodeStaticWebp(q=92, m=1)`，`GalleryProvider.executePreloadEnhanceJob` 将预加载落盘异步移交至 3 线程 `diskIoExecutor`（`Semaphore(2)` 限流 + 去重），释放 NPU 线程背靠背连跑。
  - **静态图零中转直传单纹理 GL 上传（`TILE_FULL`）**：`image.c` 新增 `uploadBitmapTexImage` 直接由 `AndroidBitmap_lockPixels` 零拷贝提交 `glTexImage2D`，对未裁切且宽高 `<= min(GL_MAX_TEXTURE_SIZE, 4096)` 的静态 `ARGB_8888` 图单次上传（超长条漫与裁切双页自动回落多 Tile）。

### 验证结果
- **JVM 单元测试与构建校验**：新增 `NativeQnnBridgeTest` 并扩展 `EnhanceModelRegistryTest`、`ImageLifecycleTest`，全套增强/阅读器/版本单测全部通过；签名 Release APK 全部 `18 / 18` 个 AArch64 `arm64-v8a` `.so` 通过 `0x4000`（16KB）ELF 页对齐与签名校验。
- **实机量化验证（骁龙 8 Elite `HONOR PTP-AN70 / SM8750`，`direct_qnn_ion`，4 页连续突发 `preloadCount=3`）**：
  - **`AnimeVideo v3 4×`（`480×704 → 1920×2816`，15t）**：稳态 **`43.0 ms`**（4 页端到端连跑+落盘仅 `195 ms`）。
  - **`AnimeVideo v3 2×`（`1200×1700 → 2400×3400`，48t）**：稳态 **`200.3 ms`**（最快 `200 ms`，4 页连跑 `886 ms`）。
  - **`AnimeVideo v3 3×`（`480×704 → 1440×2112`，15t）**：稳态 **`46.0 ms`**（最快 `45 ms`，4 页连跑 `206 ms`）。
  - **`AnimeJaNai UltraCompact 2×`（`480×704 → 960×1408`，12t）**：稳态 **`30.0 ms`**（4 页连跑 `143 ms`）。
  - **`Real-CUGAN Conservative 4×`（`480×704 → 1920×2816`，15t）**：稳态 **`147.3 ms`**（最快 `146 ms`）。
  - **`APISR RRDB 2×` / `4×` & `Real-ESRGAN Anime 6B 4×`（`480×704`）**：`APISR 2×` 稳态 **`116.3 ms`**，`Anime 6B 4×` 最快 **`391 ms`**（稳态 `402.7 ms`），`APISR 4×` 最快 **`404 ms`**。
  - **防抖与渲染**：8/8 模型突发期 `Idle` 回落严格 `0` 次、末页结束后 `401–404 ms` 精确回落 `Idle`；静态 `TILE_FULL` 实时渲染与缓存画质正常，`glErr=0`。

## [v2.0.2.10-enhance.12] - 2026-12-10

> `versionCode: 123` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.12)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1`–`enhance.11` 覆盖升级）

### 稳定性与内存修复（大批量 2000+ 张长时离线超分防崩溃）
- **根治 `libwebp` 原生内存永久泄漏与大缓冲峰值（`sr_anim.cpp`）**：
  - 修复 `nativeEncodeStaticWebp` 与 `encodeTightArgbToMemory` 在调用 `WebPEncode` 后未调用 `WebPPictureFree(&pic)` 导致每张 2K–4K 图片永久泄漏 `9–40 MiB` 内部 YUV/YUVA 平面内存的致命问题（2000+ 张场景累计泄漏可达十数 GB）。
  - 不透明静图新增 NEON 快速 Alpha 探测（`scanAnyTransparentPixelFast`）与 `WebPPictureImportRGBX` 直入 YUV420 路径，省去 `4 B/px`（4K 单路 `64 MiB`）中间 ARGB 拷贝；含透明通道静图在 `WebPPictureARGBToYUVA` 后立即释放临时 `argb` 缓冲再编码。
- **收紧 `OfflineTurboPipeline` 并发内存峰值并修复锚点复用失效与内存回调联动**：
  - 将 `PREFETCH_QUEUE_CAPACITY` 调整为 `1`、`MAX_IN_FLIGHT_ENCODES` 调整为 `2`、`OUTPUT_POOL_MAX_BYTES` 降至 `64 MiB`、`SOURCE_POOL_MAX_BYTES` 降至 `24 MiB`、`OfflineStaticAnchorCache` 上限降至 `64 MiB`；Stage 2 改为先申请 `inFlightEncodes` 许可再分配 `dstBmp`（同时存活输出 Bitmap 严格 `<= 2`），并对 `>= 8 MP` 大图 WebP 编码串行化。
  - 修复 `OfflineStaticAnchorCache.recordCompletedPage` 在 `FullPage` 场景切换时销毁 `slots[1]` 并置空 `slots[0]` 导致每页重复分配 `30–48 MiB` Bitmap 的 Bug，改为双槽交换原地复写像素，并补齐 OOM 保护与 `trim()`。
  - 进入动图超分前排空静图编码并主动释放静态 `anchorCache / outputPool / sourcePool`；接入 `ImageEnhanceManager.onTrimMemory` 回调实现系统内存告急时即时释放闲置池；`BoundedBitmapPool` 新增 `trim()` 与 `closed` 防关闭后回池泄漏；`StaticWebpFastEncoder` 原生编码大图失败不再回退 `ByteArrayOutputStream` 压爆 Java 堆，单页编解码 OOM 优雅回退原图；修复 `prefetchThread` 暂停中断时未捕获 `InterruptedException` 隐患。
- **`OrtQnnUpscaler` Workspace LRU 复用、QNN 会话收敛与温控/Trim 协同**：
  - 将单实例 `workspace` 升级为 `2/3-Slot` LRU `workspaceCache`，避免 `Auto` 模式在 `2×/3×/4×` 间切换时反复丢弃并重建 `DirectByteBuffer`；在线/离线会话上限收敛为 `2 / 3` 槽，加载新 `perfMode` 会话前淘汰同模型旧 `perfMode` 槽位，补齐 `upscalePlanInto` 超阈 `cascadeMidBitmap` 回收，并将 `runTileGridPipeline` 的 `future.get()` 改为不可中断等待 NPU 线程结束以防并发释放 UAF。
  - `ImageEnhanceManager.resolveOfflinePerfModeForThermal` 引入 `60 s` 温控迟滞避免 `burst ↔ balanced` 频繁抖动；离线批处理期间 `onTrimMemory` 改为保留 `1` 个活跃会话并清理离线缓存池/多余会话/闲置 RIFE 会话，消除“误杀活跃会话 → 下一页立刻重建”的恶性循环。
- **C++ JNI `std::bad_alloc` 防护、MP4 EGL/Muxer 泄漏修复与超分区缩略图有界化**：
  - `sr_tile.cpp` 全部动态分配 JNI 入口与 `sr_anim.cpp` 差分/运动估计入口统一加装 `ScopedBitmapUnlock` RAII 守卫与 `try/catch (std::bad_alloc)`，杜绝内存不足穿透 JNI 触发 `SIGABRT`。
  - 修复 `Mp4AnimEncoder` 中 `activeMuxer.stop()` 抛异常泄漏 `MediaMuxer`、以及 `EglEncoderSurface.close()` 误对进程全局 `EGL_DEFAULT_DISPLAY` 调用 `eglTerminate` 的问题（改为 `EGL14.eglReleaseThread()` 并保护构造失败路径）。
  - `OfflineEnhanceAdapter` 缩略图缓存由无上限 `HashMap` 改为 `8 MiB` `LruCache` 并去重并发解码，在 `OfflineEnhanceScene.onDestroyView` 解绑并释放。

### 验证结果
- **JVM 单元测试与构建校验**：扩展 `OfflineTurboPipelineTest` 覆盖锚点双槽原地复写、Bitmap 池 `trim/close` 守卫、并发输出上限 + 编码 OOM 回退 + `onTrimMemory` 协同及温控迟滞，全套增强/阅读器/版本单测全部通过；签名 Release APK 全部 `arm64-v8a` `.so` 均通过 `0x4000`（16KB）ELF 页对齐与签名校验。

## [v2.0.2.10-enhance.11] - 2026-12-07

> `versionCode: 122` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.11)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1`–`enhance.10` 覆盖升级）

### 核心特性与架构升级（硬件 MP4 视频管线 + 双尺度 NPU 光流智能补帧）
- **在线与离线统一硬件 HEVC/AVC `.mp4` 视频编码 + `GL_TEXTURE_EXTERNAL_OES` 零拷贝播放**：
  - 源侧 `sr_anim.cpp` 升级 `MappedAnimSource`（`mmap` 文件/FD 零拷贝流式读取）并在解码阶段将透明通道统一合成至纯白底（`#FFFFFF`），保留 WebP `ANMF` `>= 1 ms` 原始帧间隔精度，彻底消除 4K 多帧长动图 Java 堆大字节数组分配引发的 OOM 崩溃与帧率失真。
  - 新增 `Mp4AnimEncoder`：在线（`EnhanceDiskCache` `v4|` 缓存键）与离线（`ehviewer_enhanced/00000001.mp4`）统一优先采用硬件 **H.265 / HEVC (`video/hevc`)**（自动降级硬件 **H.264 / AVC (`video/avc`)**）+ Headless `EGL14` `createInputSurface()` GPU 直喂（附 BT.709 YUV420 兜底），保留 `1 ms` 精度 VFR 时间戳并在文件末尾追加 36B 标准 ISO-BMFF `free` `EHMP4M1\0` 逻辑尺寸/循环元数据盒（精确兼容 `3×` 奇尺寸 1px 裁剪）。
  - 新增 `Mp4AnimPlayer` + `ImageTexture.OesVideoTile`：基于 `ParcelFileDescriptor` + 硬件 `MediaCodec` + `GL_TEXTURE_EXTERNAL_OES` 零拷贝渲染，首帧就绪后无黑闪原地热替换（`replaceImageTextureInPlace` 完整保留缩放与平移），离屏 `stop()` 即时释放硬件解码器并保留末帧；1× 未增强 GIF/WebP 继续走原生 `AnimPlayerCtx` 双缓冲预览。
- **双尺度流引导 NPU 智能补帧（`Practical-RIFE v4.25-lite`，最高 60fps，默认开启 + 极简单开关）**：
  - 新增导出脚本 `export_rife_vfi.py` 与内置静态 Shape FP16 光流模型 `rife_v4_25_lite_384.onnx`（`[1,7,384,384] -> [1,5,384,384]`，`11.35 MiB`，`scale_list=(32,16,8,4,1)`，张量秩 `<= 4`），由 `RifeVfiEngine` 经 `QNN_HTP → QNN_GPU → ORT_CPU` + `EPContext` 原子在线编译缓存在 `1×` 源图对上推理归一化双向 UV 光流与遮挡融合掩膜。
  - `Mp4AnimEncoder.EglEncoderSurface` 升级 OpenGL ES 3.0 双槽高分纹理 + `GL_RGBA16F` 光流 + `GL_R8` 掩膜着色器反向 Warp（附 C++ `nativeWarpBlendHighResBitmaps` 兜底），直接在 GPU 端合成 `2×–4×` 中间帧送入硬件编码器，实现 **0 额外超分推理、0 额外 4K CPU Bitmap**。
  - 内置 `VfiGatePolicy` 四重二次元/CG 防伪影门控：自适应区间（`< 28 ms` 高帧率直通；`28..54 ms` `2×`；`55..110 ms` `3×`；`111..160 ms` `2×`；`> 160 ms` 刻意停顿帧保持静止）、`8×8` 脏块占比 + 64-bit 感知哈希硬切镜门控与 `meanAbsFlow <= 0.18` 异常回退、`loopCount != 1` 首尾循环闭合桥接，以及 `|vfi=1` 磁盘缓存与离线 `enhance_meta.json` 隔离。
  - 在阅读设置、阅读器增强快捷菜单（支持阅读中在线无感切换动图补帧且不重算静态页）及离线批量超分弹窗同步提供极简开关「动图智能补帧（最高 60fps）」（默认开启）及中英文案。

### 验证结果
- **JVM 单元测试与构建校验**：新增 `RifeVfiEngineTest` 并扩展 `AnimatedPageUpscalerTest` / `ReaderEnhanceIntegrationTest`，全套 `77 / 77` 用例通过；`lib/arm64-v8a/*.so` 全部满足 `0x4000`（16KB）ELF 页对齐。
- **实机量化验证（骁龙 8 Elite `HONOR PTP-AN70 / SM8750`，Android 16）**：
  - **RIFE NPU 会话性能**：首次冷编译 `3,329 ms`（生成 `14 MiB` `_ctx_qnn.bin`），热缓存加载仅 **`38–40 ms`**，单帧 `QNN_HTP` 光流推理+门控仅 **`~8.7 ms`**。
  - **极限 `4096×4096` 压力测试（`00000001.webp`，`2048×2048 × 139f @ 24fps`）**：VFI 关 `71.14 s`（`139f @ 24.00fps`，`19.43 MiB`） vs VFI 开 **`78.54 s`（`277f @ 47.82fps`，`dt = 20.83 ± 0.37 ms`，`22.96 MiB`）**——新增 `138` 帧 4K×4K 补帧总耗时仅增加 **`+7.40 s`（`+10.4%`）**，4K Sobel 线条锐度保留率达真实超分关键帧的 **`98.3%`**（传统 50/50 混帧仅 `88.0%`），相邻帧视觉跳变降低 **`31.7%`**，4K@48fps 实时播放全程 `O(1)` 内存（Java `201.9 MB` / Native `228.0 MB`）零崩溃。
  - **奇数帧抽帧真值测试（`768×768 -> 1536×1536` 高动态窗口，`17f @ 20fps -> 33f @ 40fps`）**：VFI 仅增 `+767 ms`（`1.72 s -> 2.48 s`，比 33 帧直接跑 2× 超分快 `28.9%`），合成帧达到 **`22.56 dB` PSNR / `0.7619` SSIM / `96.0%` 边缘锐度**（较不补帧 **`+3.88 dB` PSNR / `+0.1232` SSIM**，较 50/50 线性混帧 **`+1.56 dB` PSNR / `+0.1110` SSIM / `+10.4%` 锐度**）；`40 fps`（`25 ms < 28 ms`）源在开启补帧时自动 `vfi=0` 零开销直通。

## [v2.0.2.10-enhance.10] - 2026-12-04

> `versionCode: 121` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.10)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1`–`enhance.9` 覆盖升级）

### 性能与架构升级（M4 里程碑）
- **M4-1 空域内容复杂度自适应旁路 + 静态多脏簇图集（`MultiTileRoiAtlas`）**：
  - `sr_tile.cpp` / `NativeTileBridge` 新增全窗口 `T×T` 单遍探针 `nativeProbeAndExtractIfNeural`（`< 2 μs` 锐利笔触提前退出，漫画网点与淡草稿零漏判）与 `nativeSynthesizeBypassTile`（`TILE_SOLID` 常数直填 + `TILE_SMOOTH` 可分离 Catmull-Rom NEON 双三次），在 CPU/NPU 双缓冲流水线中完全隐藏合成开销。
  - `TemporalFrameAnalyzer` 新增 `MultiTileRoiAtlas`（`1×2 / 2×1 / 2×2` 静态张量拼装，内切分缝强制保留 `g >= 16..20 px` 真实邻域隔离带），单次 NPU 调用即可完成 2–4 个离散局部运动脏簇超分。
- **M4-2 `16×16` 宏块运动估计与切换式 OBMC Warp**：
  - `sr_anim.cpp` 新增 `nativeEstimateBlockMotion`（零运动早停、MVP 邻块中值预测、对数粗种子 + `LDSP/SDSP ±24 px` 菱形搜索、NEON `vabdq_u8` SAD、RGB/Quad 抗抖动及高对比笔触 `0.75×` 亚像素防错位门禁）与 `nativeApplyBlockMotionWarp`（`1..3 px` 异动平滑线性羽化、`> 3 px` 遮挡悬崖硬切防重影）。
  - 严格同步平移 `anchorSrc` 与 `refOut` 根除多帧累积漂移，搭配 `MAX_WARP_CHAIN_AGE = 12` 周期刷新上限与 16px 对齐并集 `encoderDirtyRect`。
- **M4-3 拓扑感知静态 ONNX QDQ（`W8A16`）+ 原生 `FP16` 混合模型矩阵**：
  - 新增 `quantize_sr_qdq.py`（二次元 6 模态抗锯齿校准集 + `PSNR >= 44 dB` 画质门禁），将直筒无分叉 `SRVGGNetCompact` 全系 6 款模型（`AnimeVideo v3` 2×/3×/4×、`AnimeJaNai Compact / UltraCompact / SUC`）升级为 Hexagon HMX 定点 `W8A16` QDQ（模型体积缩减 `-46.5%`，推理提速 `7.7%–17.6%`），同时保留含跨层 `SEBlock` / 多路 `Concat` 的 `Real-CUGAN` 与 `RRDBNet` 原生 `FP16` 峰值流水；12 款内置资产合计降至 **`36.57 MiB`**，EPContext 缓存键升至 `_htp_v2`。
- **M4-4 纯离线特化加速引擎（`OfflineTurboPipeline`）**：
  - 重构 `OfflineEnhanceService` 接入三级有界异步流水线（顺序预取 + `inBitmap` 源图池 ∥ 满载 NPU + `128 MiB` `OutputBitmapPool` ∥ 双线程原生 `libwebp method=2` `nativeEncodeStaticWebp`）。
  - 新增双槽 `OfflineStaticAnchorCache`（100% 重复页 **0 NPU + 0 编码** 直接克隆 WebP 字节；CG 差分集跨页局部增量超分）、保序 Group Commit 批量检查点（首页立即刷盘保直读，后续每 `8` 页 / `1.5 s` 合并持久化）、阅读优先动态礼让（Reader-First QoS）、离线 `4-Slot` 会话驻留及温控档位感知。

### 验证结果
- **JVM 单元测试**：增强、阅读器、离线特化流水线、宏块运动补偿与图集分流套件全部通过；全部 `18/18` 个 `arm64-v8a` `.so` 通过 `0x4000`（16KB）ELF 页对齐校验。
- **实机验证（骁龙 8 Elite `HONOR PTP-AN70 / SM8750`）**：
  - `00000178.webp`（41 帧 AI 高运动 4×）：默认 `UltraCompact` TwoPass 4× 热缓存耗时由 `13.07 s` 降至 **`11.10 s`（`-15.1%`）**，`AnimeVideo v3` 原生 4× 降至 **`5.05 s`**（回放解码 `8.96 ms/帧`）。
  - `cel_motion_16f.webp`（16 帧 2D 赛璐璐角色平移+眨眼 4×）：`16×16` BMC+OBMC 命中 `15/15` P 帧，跳过 **`55.5%`** 分块（`249/560`），`AnimeVideo v3` 4× 端到端仅 **`1.05 s`**。
  - 静态图 `480×704`：`APISR RRDB 2×` 降至 **`177 ms`**，`Real-CUGAN 4×` **`201 ms`**；`1200×1700` 漫图 2× **`482 ms`**（纯色旁路零接缝、网点零误判）。
  - 纯离线 `OfflineTurboPipeline`（12 页 `1920×2816` 4× CG 差分+重复包）：服务内耗时仅 **`845 ms`（均摊 `70.4 ms/页`，提速 `~4.4×`）**。

## [v2.0.2.10-enhance.9] - 2026-12-04

> `versionCode: 120` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.9)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1`–`enhance.8` 覆盖升级）

### 性能与体积优化（M3 里程碑）
- **12 款内置 `.onnx` 模型原生 FP16 化与安装包瘦身**：
  - 扩展 `export_sr_2x.py` / `prepare_builtin_models.py`，将全部 12 款内置模型重导出为原生 `float16` 输入/权重/输出（含 `apisr_rrdb_x2` 6D `PixelUnshuffle` → `float16` 4D 跨步卷积重写），内置模型总体积由 `~78.0 MiB` 减半至 **`38.99 MiB`**，APK 安装包体积大幅缩减约 **`35 MiB`**。
  - 根据 Hexagon v79（`8 MB` VTCM）片上存储特性差异化配置 4× 模型分块：`Real-CUGAN Conservative 4×`、`APISR RRDB 4×`、`Real-ESRGAN Anime 6B 4×` 升级至 **`192` Tile（`overlap=16`）**（`480×704` 单图仅 15 块、`200 ms`），平铺卷积架构 `AnimeVideo v3 4×` 保持 `128` Tile 使特征图 100% 驻留片上 VTCM。
- **FP16/FP32 动态双栈 I/O 与 ARM64 NEON 加速**：
  - `EnhanceModelRegistry`、`OrtQnnUpscaler`（`Api24OrtSessionHolder`）与 `NativeTileBridge` 动态分派 `FLOAT16` / `FLOAT`，100% 保留 SAF 导入外部 FP32 / FP16 `.onnx` 模型兼容性。
  - `sr_tile.cpp` 引入 `vld4_u8` 向量化提取与 `vcvt_f16_f32` / `vcvt_f32_f16` 硬件半精度转换，分块重叠条带累加保持 FP32 精度。
- **CPU/NPU 分块双缓冲流水线 + 双线程保序异步编码 + 快速精确 GME**：
  - `NativeTileBridge.Workspace` 升级双槽 Direct `ByteBuffer` 乒乓缓冲，在双 `THREAD_PRIORITY_DISPLAY` 线程上并行重叠 NPU 推理与 CPU 分块提取/融合。
  - `sr_anim.cpp` 升级双工作线程按帧序号保序提交 `WebPMux`（`>= 2 MP` `method=0`）、ARM64 NEON `RGBA→ARGB` 向量化入队，以及 `nativeEstimateGlobalMotion` 亮度预计算 + `bestSad` 提前截断。

### 验证结果
- **JVM 单元测试**：`60 / 60` 用例全部通过（含 FP16/FP32 张量契约与 `192` Tile 4× 融合几何校验）。
- **实机验证（骁龙 8 Elite `HONOR PTP-AN70 / SM8750`）**：
  - 41 帧 `480×704 → 1920×2816` 动图：原生 4× `AnimeVideo v3` 热缓存端到端耗时降至 **`5.24 s`（较基线 `10.60 s` 提速 `2.02×`）**，首次在线编译冷启动 `5.79 s`；产物 `12.27 MiB`（`ALPH=0`，与 M2 像素均差仅 `0.32 px`）。
  - 24 帧局部运动 `480×640 → 1920×2560` GIF：`AnimeVideo v3` 4× 耗时降至 **`1.25 s`（较基线 `2.85 s` 提速 `2.29×`）**。
  - 静态图 `480×704`：`Real-CUGAN Conservative 4×`（`192` Tile）仅 **`200 ms`**，`APISR RRDB 2×`（FP16 4D-Conv）仅 **`201 ms`**（零 QNN `6007` 报错）。

## [v2.0.2.10-enhance.8] - 2026-12-04

> `versionCode: 119` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.8)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1`–`enhance.7` 覆盖升级）

### 画质与性能优化
- **`TwoPass2x` 4× 抗涂抹与虚拟分块时序复用**：
  - 为 2× 轻量模型（如默认动图模型 `AnimeJaNai UltraCompact`）的 3×/4× `TwoPass2x` 级联打通完整时序增量管线（小范围运动走 2 次浮点直传 `nativeExtractSubTilePlanarBlurred`，局部网格按需运行 Pass 1 子集 + 复用 `cascadeMidBitmap` + 虚拟 `128×128` Pass 2）。
  - 针对 `TwoPass2x` 二遍级联引入 `σ=0.9` 中间图滤波 + 可分离 Catmull-Rom 双三次平坦区融合（`γ=0.5`）+ 单通道 Luma 对称折叠 ARM64 NEON 边缘自适应 USM（`amount=1.5, σ=2.0`）与 `(2s+1)` 极值防振铃钳制，消除油画涂抹感；`AnimeVideo v3`、`Real-CUGAN` 等原生 4× `SinglePass` 模型保持原始直出细节。
- **膨胀块级双线性时序写回掩膜（`WriteMask`）**：
  - 全画幅 Tile / ROI 推理完整保留邻域上下文，仅在写回参考帧时按模型架构感受野膨胀 `d=2/3` 块并做块中心双线性羽化（`>=70%` 脏块切镜自动回退整帧刷新），消除帧间静止区域纹理闪烁；`TilePlan` 重叠上限放宽至 `tileSize / 4`。
- **双槽异步 `WebPMux` 直接子帧编码 + `WebPDemux` 零中转双缓冲播放**：
  - 移除多候选同步重编码的 `WebPAnimEncoder`，改用双槽 C++ 异步工作线程直接封装 16px 宏块对齐的 `DISPOSE_NONE + NO_BLEND` 子帧，修复不透明动画误写原始 `ALPH` 平面导致的体积膨胀，编码耗时与 NPU 推理并行隐藏。
  - `AnimPlayerCtx` 对全帧 `DISPOSE_NONE` 且无 Alpha 混合的 WebP 跳过 `WebPAnimDecoder` 直接 `WebPDecode` 进双缓冲（1920×2816 立省 `43.2 MB` 画布内存），并将活跃页 `ImageTexture$AnimateTask` 提权至 `THREAD_PRIORITY_DISPLAY`。
- **缓存升版**：`EnhanceDiskCache` 缓存键升至 `v3|`，自动淘汰旧版涂抹/膨胀临时缓存（离线超分区 `ehviewer_enhanced/` 已落盘文件保持兼容直读）。

### 验证结果
- **JVM 单元测试**：全部套件与新增 `WriteMask`、`TwoPass2x` 时序复用、`TilePlan` `tileSize/4` 用例通过。
- **实机验证（骁龙 8 Elite `HONOR PTP-AN70 / SM8750`）**：
  - 41 帧 480×704 → 1920×2816 动图：默认 `UltraCompact` TwoPass 4× 体积由 `212.4 MB` 降至 **`10.66 MB`（`-95.0%`）**、静止区闪烁 `0.000`、发丝细节清晰无涂抹；原生 4× `AnimeVideo v3` 端到端耗时由 `10.60 s` 降至 **`6.50 s`（`-38.7%`）**，100% 原速流畅播放零丢帧。
  - 24 帧局部运动 480×640 → 1920×2560 GIF：默认 `UltraCompact` TwoPass 4× 耗时由 `7.49 s` 降至 **`2.60 s`（提速 `2.88×`）**，`AnimeVideo v3` 4× 由 `2.85 s` 降至 **`1.82 s`**。

## [v2.0.2.10-enhance.7] - 2026-12-04

> `versionCode: 118` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.7)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1/.2/.3/.4/.5/.6` 覆盖升级）

### 修复与优化
- **解除高帧数动图超分限制**：在 `EnhanceConfig.kt`（`ImageSizeGuard`）移除 `MAX_ANIMATED_FRAMES = 180` 与 `MAX_ANIMATED_TOTAL_OUTPUT_PIXELS = 240_000_000L` 跳过阈值，保留单帧防 OOM 硬上限（`16,777,216` 像素 / `8192 px`）与 `64 MiB` 动图容器流保护，使长帧多帧动图可正常完成超分与播放。
- **Native GIF `O(1)` 帧内存流式解码**：重构 `sr_anim.cpp` GIF 解码管线（`probeGifStreamMetadata` + `reopenGifStream` + `decodeNextGifFrameStreaming`，基于 `DGifGetRecordType` / `DGifGetLine` 逐帧读取并合成），替代 `DGifSlurp` 全量预分配驻留；`NativeAnimBridge.kt` 同步提供惰性 `LazySyntheticGifDecoderSession` 测试回退。
- **文档体系与交接手册同步**：补齐并同步 `.agents/docs/{ARCHITECTURE.md,DESIGN_IMAGE_ENHANCE_2X.md,IMPLEMENTATION_PLAN.md,HANDOFF.md}` 与 `AGENTS.md`。

### 验证结果
- **JVM 单元测试**：`12` 个测试套件 / `58` 个用例全部通过（新增无帧数上限回归用例与惰性 GIF 流验证）。
- **实机验证（骁龙 8 Elite `HONOR PTP-AN70 / SM8750`）**：`240` 帧 GIF 与 `200` 帧 WebP `480×640 → 1920×2560`（4× `TwoPass2x`，`QNN_HTP`）均全量完成超分与循环播放，稳态 `25 fps` 零丢帧、局部脏行上传 `24.9%`、`dumpsys gfxinfo` 零卡顿（`0 (0.00%)` Janky / `0` Missed Vsync / `0` 崩溃 / `0` GL 错误）。

## [v2.0.2.10-enhance.6] - 2026-12-03

> `versionCode: 117` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.6)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1/.2/.3/.4/.5` 覆盖升级）

### 修复与性能优化
- **P0：单纹理 `TILE_FULL` 直传与连续脏行带 `glTexSubImage2D` 局部上传（消除 4× 动图撕裂）**：
  - 在 `GLES20Canvas` 与 `ImageTexture` 探测设备 `GLES20.GL_MAX_TEXTURE_SIZE`，对使用原生动图播放器的动图启用单个无边框 `TILE_FULL` 整图纹理（回收时直接释放不回池），消除 4× 大尺寸动图跨 Tile 交错上传导致的画面撕裂
  - 在 `sr_anim.cpp` `nativeAnimPlayerUploadGl` 精确追踪前后帧变化的连续脏行范围 `[dirtyY0, dirtyY1)`，仅上传脏行并集区间，大幅降低 1080p/2K 级动图每帧 GL 带宽
- **P1：Native `-O3` 双缓冲 `AnimPlayerCtx` 与精确 PTS 调度（消除卡顿掉帧）**：
  - 新增 `AnimPlayerCtx` / `NativeAnimBridge.AnimPlayerSession` 独立后台预解码缓冲与双缓冲发布（`PREMULTIPLIED` `MODE_rgbA` + 容器不透明度识别），将非降采样原生 GIF / Animated WebP 及超分产物接入原生播放器，摆脱 `ImageDecoder` / `AnimatedImageDrawable` 软件 Canvas 反复拷贝
  - 重构 `ImageTexture.AnimateRunnable` 为绝对 PTS 截止时间调度循环（预解码下一帧 -> 精确等待 -> 原位发布）
  - 兜底 `Drawable` 动图路径通过 `prepareFrameForRender()` 收敛为每帧仅绘制一次快照（多 Tile 复用）且默认轮询延迟改为 33 ms
- **P2：`libwebp` 关键帧 GOP 收紧与不透明动图编码优化**：
  - `>= 1920×1080` 输出自动收敛 `kmin = 7, kmax = 12`（其余 `kmin = 9, kmax = 17`），控制循环回跳重解码开销；无 Alpha 帧时自动关闭 `alpha_compression` 减小体积与解码负担

### 验证结果
- **JVM 单元测试**：`12` 个测试套件 / `57` 个用例全部通过（新增 `InMemoryAnimPlayerSession`、`TILE_FULL` 单纹理与 `prepareFrameForRender()` 回归测试）
- **实机验证（骁龙 8 Gen 3 `SM8650`）**：`480×640 → 1920×2560`（4×）稳态 `20.00 fps` 零丢帧、局部 ROI 仅上传 `29.1%` 脏行、`avgUploadUs ~2.1 ms`、`dumpsys gfxinfo` 零卡顿（`0` Janky / `0` Missed Vsync / `0` 崩溃 / `0` GL 错误）

## [v2.0.2.10-enhance.5] - 2026-12-03

> `versionCode: 116` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.5)（`applicationId: com.xjs.ehviewer.enhanced`，保持同一签名可从 `v2.0.2.10-enhance.1/.2/.3/.4` 覆盖升级）

### 修复与体验优化
- **离线超分真暂停与逐页断点续跑**：
  - 将原先中止即清空产物的 `CANCELLED` 状态重构为可恢复的 `PAUSED`（`已暂停 (done/total)`），兼容迁移旧版持久化记录与异常中断任务
  - 每完成 1 页即原子化增量写入增强产物、`enhance_meta.json` 与 `.thumb` 封面；暂停时完整保留已完成页，点击继续仅处理未完成页，不重复推理
- **部分产物可随时预览**：只要对应 `outputDirUri` 已生成至少 1 张超分图（含 `PAUSED` / `RUNNING` / `FAILED` 状态），在超分区单击卡片即可直接打开阅读器查看当前已超分页面
- **超分区交互对齐下载页**：
  - 接入长按多选与底部 `FabLayout`（全选 / 继续 / 暂停 / 删除）批量操作，多选模式下自动屏蔽卡片快捷按钮误触
  - 移除单卡垃圾桶按钮，将删除统一收口至长按多选批量确认，并严格限制仅清理 `ehviewer_enhanced/` 产物，绝不修改或误删原始下载原图
- **批量进度弹窗同步优化**：下载页离线超分弹窗负按钮改为「暂停」，支持直接暂停批次并保留已完成进度

## [v2.0.2.10-enhance.4] - 2026-12-03

> `versionCode: 115` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.4)

### 新增与增强

- **静态图 / 动图超分模型独立配置**：
  - 在 **设置 → 阅读** 与阅读器快捷菜单中拆分 `静态图模型`（`modelId`，默认 `animevideo_v3`）与 `动图模型`（`animatedModelId`，默认 `animejanai_ultracompact`）。
  - 推理层采用 **2-Slot LRU ORT/QNN 会话缓存**，同时常驻静图与动图会话，减少翻页切换开销。
  - 统一对旧版本遗留偏好中的 spec ID（如 `animevideo_v3_x2`）执行家族 ID 归一化（`EnhanceModelRegistry.normalizeFamilyOrModelId`），避免覆盖升级后 `isEnhanceJobStale` 误丢弃已超分结果。
- **智能自适应倍率（Auto 2×–4×）与手动多倍率档位**：
  - 支持 **智能自适应（默认）** 及 **手动固定 `2× / 3× / 4×`** 档位，静态图与动图遵循统一倍率策略与多级防 OOM/像素预算降级。
  - 对仅含 4× 权重的模型支持原生 2×/3× 重采样回落；对 2× 轻量动图模型支持 TwoPass2× 直出 4×。
- **内置 7 大模型家族共 12 款静态 Shape `.onnx` 模型**：
  - 全量打包进 APK（`app/src/main/assets/enhance_models/`，启用 `noCompress += 'onnx'`），涵盖：
    - `AnimeVideo v3`（2× / 3× / 4×）
    - `Real-CUGAN 保守版`（2× / 3× / 4×）
    - `APISR RRDB`（2× / 4×）
    - `Real-ESRGAN Anime 6B`（4×）
    - `AnimeJaNai HD V3 Compact` / `UltraCompact` / `SuperUltraCompact`（2×）
  - 保留 SAF 外部标准静态 Shape `.onnx` 导入支持。
- **手动离线批量超分与侧边栏「超分区」**：
  - 在 **下载页** 长按进入多选操作栏，点击 **批量超分**（`@id/fab_enhance`）可选择倍率与静/动图模型并启动前台服务（`OfflineEnhanceService`）后台处理，弹窗实时展示进度并支持一键前往超分区或后台运行。
  - 超分产物与元数据 `enhance_meta.json` 独立写入下载目录下的 `ehviewer_enhanced/` 子目录，并在侧边栏 **超分区**（`OfflineEnhanceScene`）集中展示管理。
  - 从超分区打开画廊阅读时由 `DirGalleryProvider` 直出预超分页面与倍率/模型元数据，**零在线 NPU 重算**；在超分区执行删除仅清理 `ehviewer_enhanced/` 产物，原始下载画廊与原图文件完整保留。
- **阅读器实时超分状态角标**：
  - 阅读器右上角新增 `@id/enhance_badge`（如 `超分 4×`、`超分 2×`），可在设置与阅读菜单中独立开关角标显示及是否附加具体模型名称（如 `超分 2× · APISR RRDB（手绘细节锐利）`）。

### 修复与兼容性

- **修复高通 QNN HTP / GPU 6D 张量构图失败（错误码 `6007`）**：
  - PyTorch `nn.PixelUnshuffle(2)` 导出 ONNX 时会生成 `6D Reshape -> Transpose -> Reshape` 子图导致 QNN `ComposeGraph` 失败。在 `tools/export_sr_onnx/export_sr_2x.py` 新增 `rewrite_6d_pixel_unshuffle_to_conv` 与 `MAX_QNN_TENSOR_RANK = 5` 契约校验，将其重写为数值完全等价的 4D 跨步卷积（CPU ORT `max_abs_diff = 0.000e+00`），重导后的 `apisr_rrdb_x2.onnx` 已在骁龙 8 Elite (`SM8750`) `QNN_HTP` 验证通过。

---

## [v2.0.2.10-enhance.3] - 2026-12-03

> `versionCode: 114` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.3)

### 新增与优化

- **视频编码思想动图 2× 时序超分引擎（`TemporalFrameAnalyzer` + `sr_anim.cpp` / `sr_tile.cpp`）**：
  - 格式自适应 `8×8` 抗抖动块差分，针对 GIF 调色板抖动与 WebP 压缩差异分别设定 `2×2` Quad 均值/峰值判定阈值，仅在真实变化宏块更新锚点像素。
  - Golden + 近期参考环（`ReferenceFrameRing`，`≤ 48 MiB` 预算、`K ≤ 4`），基于 64 位感知签名实现零 NPU 推理复用（`ReferenceSlotHit`）。
  - `4× → 1×` 粗精搜索全局整数平移补偿（GME）、跨边界动态单 Tile `ROI` 快路径，以及 4 通道 2D 单位分解局部网格融合（`nativeBlendPartialGridTile`）消除分块接缝。
- **Native `-O3` 编译与增量脏区编码**：对 `libwebp`、`sr_tile.cpp`、`sr_anim.cpp` 启用 `-O3`，持久复用 `WebPPicture` 仅对脏矩形区域进行增量 Swizzle 与编码。
- **放宽多帧高清动图容器上限**：新增 `ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES = 64 MiB`，与静态图 `10 MiB` 上限分离，避免 `> 10 MiB` 多帧高清动图在预读或解码阶段被误降采样/跳过。

---

## [v2.0.2.10-enhance.2] - 2026-12-02

> `versionCode: 113` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.2)

### 修复

- **修复主界面自动检查更新启动崩溃（`NumberFormatException: For input string: "10-enhance"`）**：
  - 重构 `AppHelper.compareVersion`，支持 `-enhance.N`、`-rc.N`、`-alpha/-beta`、`v` 前缀与 `+build` 等分段版本号比较，对 `null` / 空串 / 异常格式兜底。
- **应用内更新链路切换**：将 `R.array.update_metadata` 指向 `Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced`，加固 `AppUpdater` 与 `UpdateDialog` 异常处理并支持直接跳转发布页或 APK 下载地址。

---

## [v2.0.2.10-enhance.1] - 2026-12-02

> `versionCode: 112` · [GitHub Release](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.1)

### 初始增强版发布

- **端侧 2× NPU 在线超分**：集成 **ONNX Runtime 1.29.0 + Qualcomm QNN Execution Provider (`libQnnHtp.so`)**，支持 `QNN HTP (NPU) -> QNN GPU -> ORT CPU` 自动降级、`ADSP_LIBRARY_PATH` 自动注入与 `ep.context_enable=1` 端侧编译缓存。
- **GL 原地无缝热替换与向后预超分**：阅读过程采用原图先显 + 后台 NPU 超分 + GL 纹理原地热替换，不重置用户缩放与滚动位置；按 `preloadCount` 向后预超分并持久化至 `EnhanceDiskCache`；内置 `realesr-animevideov3-x2` 与 `2x-AnimeJaNai Compact`，支持 SAF 导入外部 `.onnx`。
- **独立并存与 16KB 页对齐**：`applicationId = "com.xjs.ehviewer.enhanced"` 与原版 `com.xjs.ehviewer` 同机并存，仅构建 `arm64-v8a` 且所有 Android 原生 `.so` 满足 `0x4000` 16KB 页对齐。
