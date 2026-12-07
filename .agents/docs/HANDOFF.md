# EhViewer Enhanced 项目交接文档（Handoff Guide）

> **生成日期**：2026-12-07  
> **当前分支**：`BiLi_PC_Gamer`（远端：`https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced.git`）  
> **最新 Release**：[`EhViewer Enhanced v2.0.2.10-enhance.11`](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases/tag/v2.0.2.10-enhance.11)（`versionCode: 122`，Tag `v2.0.2.10-enhance.11`）  
> **包名与并存策略**：`applicationId = "com.xjs.ehviewer.enhanced"`（Debug 带 `.debug` 后缀），与上游原版 `com.xjs.ehviewer` 同机并存。

---

## 1. 项目概况与当前基线快照

本项目基于 [`xiaojieonly/Ehviewer_CN_SXJ`](https://github.com/xiaojieonly/Ehviewer_CN_SXJ)（`BiLi_PC_Gamer` 分支）定制，目标是在保持原有浏览、下载、本地归档阅读功能完好无损的前提下，为阅读器与下载库增加 **端侧 2×–4× AI 画面清晰度增强（Qualcomm Hexagon NPU 优先）** 能力。

### 1.1 当前发布工件与分支同步状态

- **最新签名 Release APK（已上传至 GitHub Release）**：
  - 文件名：`EhViewer-Enhanced-v2.0.2.10-enhance.11-arm64-v8a.apk`
  - 大小：`134,687,753` bytes（`128.45 MiB`）
  - APK SHA-256：`b248fca1dc32f7a01029ac24cd178eda361da32d3457eb0d1a703236f42e8b85`
  - 签名证书 SHA-256：`26a1655a65dfc688b052ee382bbc2b2e373426fecc0eb411df1bb58ca17eb12f`（沿用与 `enhance.1`–`enhance.10` 一致的证书，支持直接覆盖升级）
- **分支与文档状态**：
  - `BiLi_PC_Gamer` 主干功能代码、`.agents/docs/*`、`AGENTS.md`、`CHANGELOG.md`、`README.md` 与 `feedauthor/update.json` 已同步至 `v2.0.2.10-enhance.11`（`versionCode 122`）。
  - 注意：本地工作区若留存未合入的并行草案目录/草稿文件（如待评审方案），切勿随版本发布误提交。

### 1.2 增强版迭代版本速查（`enhance.1` → `enhance.11`）

| Release Tag | `versionCode` | Commit | 核心交付内容 | 主要实测硬件 |
| :--- | :---: | :---: | :--- | :--- |
| `v2.0.2.10-enhance.1` | `112` | `2f95453` | ONNX Runtime 1.29.0 + QNN HTP/GPU/CPU 2× NPU 在线超分、EPContext 在线编译缓存、`mOriginCache`、GL 原地无闪烁热替换、向后仅磁盘预超分、`arm64-v8a` 16KB 页对齐 | 骁龙 8 Elite (`SM8750`) |
| `v2.0.2.10-enhance.2` | `113` | `d140cd4` | 修复 `AppHelper.compareVersion` 对 `-enhance.N` 后缀解析崩溃问题；应用内更新元数据对接本仓库 `feedauthor/update.json` | JVM 单测 |
| `v2.0.2.10-enhance.3` | `114` | `131cf83` | 视频编码思想动图时序超分引擎（`TemporalFrameAnalyzer`、`8×8` 去抖差分、`ReferenceFrameRing K≤4`、GME、跨缝 ROI、`sr_tile.cpp` 局部融合、`sr_anim.cpp` `-O3` 增量编码）、动图容器上限放宽至 `64 MiB` | 骁龙 8 Elite (`SM8750`) |
| `v2.0.2.10-enhance.4` | `115` | `20d7953` | 静/动图模型独立配置、2-Slot LRU 会话缓存、`Auto 2×–4×` + 手动 `2×/3×/4×`、7 大家族 12 款内置 `.onnx` 模型、6D `PixelUnshuffle` → 4D 卷积重写解决 QNN `6007` 报错、离线批量超分与侧边栏「超分区」、阅读器右上角 `@id/enhance_badge` | 骁龙 8 Elite (`SM8750`) |
| `v2.0.2.10-enhance.5` | `116` | `cba15fc` | 离线超分 `PAUSED` 真暂停、每页原子检查点断点续跑、`>= 1` 页即单击零重算预览、超分区长按多选 `FabLayout`（全选/继续/暂停/隔离删除）、下载页弹窗负按钮改为「暂停」 | 骁龙 8 Elite (`SM8750`) |
| `v2.0.2.10-enhance.6` | `117` | `bcfe801` | 解决 480p 动图 4× 播放撕裂与卡顿：P0 `TILE_FULL` 单纹理直传 + `[dirtyY0, dirtyY1)` `glTexSubImage2D`；P1 Native `-O3` 双缓冲 `AnimPlayerCtx` + 精确 PTS + `Drawable` 单次绘制兜底；P2 `libwebp` GOP 收紧与不透明关 `alpha_compression` | 骁龙 8 Gen 3 (`SM8650`, 8 Elite 于 `enhance.7` 补测) |
| `v2.0.2.10-enhance.7` | `118` | `81a2436` | 解除动图高帧数/累计输出像素跳过上限、`sr_anim.cpp` `O(1)` 帧内存逐帧流式 GIF 解码、全套架构/设计/交接文档同步 | 骁龙 8 Elite (`SM8750`) |
| `v2.0.2.10-enhance.8` | `119` | `9ae5274` | `TwoPass2x` 虚拟分块时序复用 + 去涂抹（σ0.9 滤波 + 双三次平坦融合 + Luma NEON USM，原生 4× 保持直出）、`WriteMask` 膨胀块掩膜写回、双槽异步 `WebPMux` 子帧编码（零 `ALPH` 膨胀）+ `WebPDemux` 双缓冲直解、`v3|` 缓存升版 | 骁龙 8 Elite (`SM8750`) |
| `v2.0.2.10-enhance.9` | `120` | `02b0e16` | M3 原生 FP16 12 模型矩阵（模型减半至 `38.99 MiB`，Release APK 降至 `119.37 MiB`）、FP16/FP32 双栈动态 I/O、VTCM 感知 4× 分块（`192`/`128`）、CPU/NPU 双缓冲流水线、双线程保序 `WebPMux` + 快速精确 GME（`00000178.webp` 降至 `5.24 s`） | 骁龙 8 Elite (`SM8750`) |
| `v2.0.2.10-enhance.10` | `121` | `6c1129e` | M4 空域复杂度旁路（`SOLID/SMOOTH`）+ 多脏簇 `MultiTileRoiAtlas`、`16×16` 菱形宏块运动估计与切换式 OBMC Warp、拓扑混合 `W8A16` QDQ（6 款 `SRVGG`）+ 原生 `FP16`（6 款 `UpCunet/RRDB`）（总资产 `36.57 MiB`）、纯离线特化流水线 `OfflineTurboPipeline`（三级异步 + `OutputBitmapPool` + 双线程原生 `libwebp` + CG 差分/重复页增量复用 + 保序批量检查点） | 骁龙 8 Elite (`SM8750`) |
| `v2.0.2.10-enhance.11` | `122` | `v2.0.2.10-enhance.11` | 在线与离线统一硬件 HEVC/AVC `.mp4` 流式视频编码（`#FFFFFF` 白底透明合成、`1 ms` VFR PTS、36B `EHMP4M1\0` 奇尺寸裁剪盒）+ `Mp4AnimPlayer` / `OesVideoTile` `GL_TEXTURE_EXTERNAL_OES` 零拷贝播放；内置 `Practical-RIFE v4.25-lite`（`rife_v4_25_lite_384.onnx`）双尺度 `QNN_HTP` 光流 + GLES 3.0 双槽高分纹理 GPU 反向 Warp 智能补帧（最高 60fps，默认开启 + 极简单开关，四重防伪影门控与首尾循环桥接） | 骁龙 8 Elite (`SM8750`) |

---

## 2. 核心文档阅读顺序

新接手开发者或 AI Agent 建议按以下顺序查阅仓库文档（注意：**`docs/` 为上游 GitHub Pages 静态页，禁止向 `docs/` 写入研发文档**）：

1. **[`AGENTS.md`](../../AGENTS.md)**：硬性架构约束、工程防踩坑清单、常用 Gradle 构建与单测命令。
2. **[`.agents/docs/ARCHITECTURE.md`](ARCHITECTURE.md)**：全链路阅读器 + 超分 + 离线批处理 + 更新系统源码地图与存储目录总览。
3. **[`.agents/docs/DESIGN_IMAGE_ENHANCE_2X.md`](DESIGN_IMAGE_ENHANCE_2X.md)**（v2.0）：完整架构设计、QNN EPContext 原子缓存、多倍率执行计划、动图时序与 GL 双缓冲无撕裂播放、离线断点续跑状态机、12 款内置模型清单与真机数据。
4. **[`.agents/docs/IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md)**：Phase 0–9 完整执行与验收台账；Phase 0–4 另有详细报告 [`PHASE0_REPORT.md`](PHASE0_REPORT.md)–[`PHASE4_REPORT.md`](PHASE4_REPORT.md)。
5. **[`CHANGELOG.md`](../../CHANGELOG.md)** / **[`README.md`](../../README.md)** / **[`app/src/main/assets/enhance_models/THIRD_PARTY_NOTICES.md`](../../app/src/main/assets/enhance_models/THIRD_PARTY_NOTICES.md)**：发版日志、用户说明与第三方模型开源许可声明。

---

## 3. 已交付子系统与关键源码入口

### 3.1 在线阅读超分与 GL 原地热替换
- **统一拦截层**：[`GalleryProvider.java`](../../app/src/main/java/com/hippo/lib/glgallery/GalleryProvider.java) 统一覆盖 `EhGalleryProvider`、`DirGalleryProvider`、`ArchiveGalleryProvider` 三种阅读源，持有 `mImageCache` + 旁路原图缓存 `mOriginCache`（16–24 MB）与 `NotifyTask`（入队 `obtain`、`onGLIdle` `finally` / `stop` `release`）。
- **调度与核心门面**：[`ImageEnhanceManager.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/ImageEnhanceManager.kt)（60s 空闲与 `onTrimMemory` 回收）、[`EnhanceScheduler.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceScheduler.kt)（单并发动态优先级 `current > +1 > -1 > bound > isPreload`、Tile 级可中断、`generation` 隔离）、[`EnhanceDiskCache.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceDiskCache.kt)（`cacheDir/image_enhance/`，`v4|galleryKey|p=idx|m=model|s=scale`，静图 `.webp` + 动图 `.mp4`）。
- **NPU 会话引擎**：[`OrtQnnUpscaler.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/OrtQnnUpscaler.kt)（2-Slot LRU 同时常驻静/动图会话、`tmp_{uuid}/` 保持 `.onnx`/`.bin` 原名原子移入 `noBackupFilesDir/enhance_qnn_cache/`、`QNN_HTP → QNN_GPU → ORT_CPU` 降级）、[`QnnRuntimeEnv.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/QnnRuntimeEnv.kt)（API 24/31 守卫、`ADSP_LIBRARY_PATH` 注入）。
- **GL 热替换与角标 UI**：[`ImageView.java`](../../app/src/main/java/com/hippo/lib/glgallery/ImageView.java) `replaceImageTextureInPlace`（保持 `mDst`、`SCALE_MIN = 0.02f`、不打断淡入动画）、[`GalleryActivity.java`](../../app/src/main/java/com/hippo/ehviewer/ui/GalleryActivity.java)（`@id/enhance_badge` 与 `GalleryMenuHelper`）。

### 3.2 内置 12 模型矩阵、多倍率路由与导出工具链
- **模型家族与执行计划**：[`app/src/main/assets/enhance_models/manifest.json`](../../app/src/main/assets/enhance_models/manifest.json)（`schemaVersion: 2`，7 大家族 12 模型）、[`EnhanceModelRegistry.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceModelRegistry.kt)（`normalizeFamilyOrModelId` 兼容旧版 spec ID 归一化、`resolveExecutionPlan` 路由原生 `SinglePass` / 重采样 `SinglePass` / `TwoPass2x` 级联 3×/4×、`OptLevel.NO_OPT` 校验外部 `.onnx` `≤ 100 MB`）、[`EnhanceConfig.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceConfig.kt)（`ImageSizeGuard` 智能自适应倍率与防 OOM 逐级降级）。
- **离线导出脚本**：[`tools/export_sr_onnx/export_sr_2x.py`](../../tools/export_sr_onnx/export_sr_2x.py)、`prepare_builtin_models.py` 与光流补帧导出脚本 [`tools/export_sr_onnx/export_rife_vfi.py`](../../tools/export_sr_onnx/export_rife_vfi.py)（导出内置 `rife_v4_25_lite_384.onnx`，`[1,7,384,384] → [1,5,384,384]` FP16，`scale_list=(32,16,8,4,1)`），提供 `Scale4xTo2xWrapper`、`Scale4xTo3xWrapper`、`rewrite_6d_pixel_unshuffle_to_conv`（解决 QNN `ComposeGraph` 6007）及 `MAX_QNN_TENSOR_RANK = 5` 校验。

### 3.3 动图时序超分、双尺度光流智能补帧与硬件 MP4 / OES 零拷贝播放引擎
- **编码与补帧侧（白底合成 + 时序去冗 + Practical-RIFE 双尺度补帧 + 硬件 HEVC/AVC MP4 流式封装）**：[`sr_anim.cpp`](../../app/src/main/cpp/sr_anim.cpp)（`MappedAnimSource` `mmap` 源流解码 + 透明像素 `#FFFFFF` 白底合成 + `nativePrepareRifeInput` / `nativeUnpackRifeOutput` / `nativeWarpBlendHighResBitmaps`）、[`TemporalFrameAnalyzer.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/TemporalFrameAnalyzer.kt)、[`RifeVfiEngine.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/RifeVfiEngine.kt)（`VfiGatePolicy` 四重防伪影门控 + `Practical-RIFE v4.25-lite` QNN HTP/GPU/CPU 光流引擎）、[`AnimatedPageUpscaler.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/AnimatedPageUpscaler.kt)（双尺度流引导补帧与首尾循环闭合桥接）、[`sr_tile.cpp`](../../app/src/main/cpp/sr_tile.cpp)、[`Mp4AnimEncoder.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/Mp4AnimEncoder.kt)（在线与离线统一输出 `.mp4`：硬件 `video/hevc` 优先 → 自动降级 `video/avc`、Headless `EGL14` OpenGL ES 3.0 双槽高分纹理 + `GL_RGBA16F` 光流 GPU 反向 Warp + BT.709 YUV420 兜底、`1 ms` 精度 VFR PTS、末尾 36B ISO-BMFF `free` `EHMP4M1\0` 逻辑尺寸与循环元数据盒；在线磁盘缓存通过 `|vfi=1` 键后缀隔离补帧开关状态）。
- **解码渲染侧（超分 `.mp4` OES 零拷贝 + 1× 原图双缓冲预览）**：[`Mp4AnimPlayer.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/Mp4AnimPlayer.kt)（`ParcelFileDescriptor` 零堆驻留、`MediaExtractor` + 硬件 `MediaCodec` 单调递增 PTS 无缝循环、离屏 `stop()` 即时释放硬件解码器并保留末帧）、[`GLES20Canvas.java`](../../app/src/main/java/com/hippo/lib/glview/glrenderer/GLES20Canvas.java) + [`ImageTexture.java`](../../app/src/main/java/com/hippo/lib/glview/image/ImageTexture.java)（`OesVideoTile` `GL_TEXTURE_EXTERNAL_OES` 首帧就绪无黑闪热替换、`computeOesSubRectMatrix` 缩放平移与 `3×` 奇尺寸 1px 裁剪；1× 原生 GIF/WebP 继续由 `sr_anim.cpp` `AnimPlayerCtx` + `TILE_FULL` 局部脏行带播放）。

### 3.4 离线批量超分、断点续跑与超分区
- **队列与前台服务**：[`OfflineEnhanceRecord.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/offline/OfflineEnhanceRecord.kt)、[`OfflineEnhanceManager.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/offline/OfflineEnhanceManager.kt)（`filesDir/offline_enhance/index.json`、`PAUSED` 状态与旧 `CANCELLED`/`RUNNING` 迁移、`ehviewer_enhanced/` 目录生命管理）、[`OfflineEnhanceService.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/offline/OfflineEnhanceService.kt)（`executeCheckpointedPageLoop` 逐页检查点与 `writeUniFileBytesAtomic`）。
- **UI 与零重算阅读**：[`DownloadBatchActions.kt`](../../app/src/main/java/com/hippo/ehviewer/ui/scene/download/part/DownloadBatchActions.kt)、[`OfflineEnhanceScene.kt`](../../app/src/main/java/com/hippo/ehviewer/ui/scene/enhance/OfflineEnhanceScene.kt) / `OfflineEnhanceAdapter.kt`（对齐下载页长按多选 `FabLayout`，已生成 `>= 1` 页即可点击阅读）、[`DirGalleryProvider.java`](../../app/src/main/java/com/hippo/ehviewer/gallery/DirGalleryProvider.java)（识别 `enhance_meta.json` 走 `notifyPreEnhancedPageSucceed`）。

### 3.5 应用内更新与版本比较
- [`AppHelper.kt`](../../app/src/main/java/com/hippo/util/AppHelper.kt)（`compareVersion`）、`AppUpdater.kt`、`UpdateDialog.kt`、[`feedauthor/update.json`](../../feedauthor/update.json)。

---

## 4. 本地开发、测试、构建与标准发版 SOP

### 4.1 环境与工具链路径（当前工作站已配妥）

| 组件 | 路径 / 说明 |
| :--- | :--- |
| **JDK 21** | `C:\Program Files\Microsoft\jdk-21.0.13.103-hotspot`（PowerShell 执行 Gradle 前设置 `$env:JAVA_HOME`） |
| **Android SDK** | `C:\Android\Sdk`（见 `local.properties`）；验签工具：`C:\Android\Sdk\build-tools\37.0.0\apksigner.bat` |
| **Python 导出与分析环境** | `C:\ProgramData\miniconda3\envs\ehviewer-sr\python.exe` |
| **GitHub CLI** | `C:\Program Files\GitHub CLI\gh.exe`（已登录账号 `Heizesi`） |
| **Release 签名配置** | `keystore/keystore.properties` 与 `.jks` 密钥文件位于本地 `keystore/`（已 `.gitignore`，**严禁读取打印或提交任何密钥/口令**） |

### 4.2 日常测试与构建命令

```powershell
# 1) 设置 Java 21
$env:JAVA_HOME="C:\Program Files\Microsoft\jdk-21.0.13.103-hotspot"

# 2) 运行全部增强/阅读器/版本模块 JVM 单测（当前共 14 个套件 / 77 个用例）
# 注：不使用无过滤的全量 testAppReleaseDebugUnitTest，因上游遗留 Robolectric 4.2.1 目标 SDK 限制会导致 8 个旧测试初始化报错
.\gradlew.bat :app:testAppReleaseDebugUnitTest --tests "com.hippo.ehviewer.enhance.*" --tests "com.hippo.lib.glgallery.*" --tests "com.hippo.util.AppHelperVersionTest"

# 3) 构建 Debug 与已签名 Release APK
.\gradlew.bat :app:assembleAppReleaseDebug :app:assembleAppReleaseRelease

# 4) 运行 Lint（checkReleaseBuilds=false 已在 app/build.gradle 配置以绕开上游 7 条既有错误，需核查改动文件无新增 Warning/Error）
.\gradlew.bat :app:lintAppReleaseDebug
```

### 4.3 发版标准检查清单（Release SOP）

1. **同步 4 处版本与更新信息**：
   - `app/build.gradle`：递增 `versionCode` 与 `versionName`（如 `"2.0.2.10-enhance.7"`）；
   - `feedauthor/update.json`：更新 `version`、`versionCode`、`fileDownloadUrl`（文件名格式 `EhViewer-Enhanced-v{versionName}-arm64-v8a.apk`）、`title` 与 `content`；
   - `CHANGELOG.md`：在顶部追加对应版本章节；
   - `README.md`：同步特性说明与近期更新日志摘要。
2. **全量回归与制品验收**：
   - 跑通上述 Gradle 单元测试（确保 `--rerun-tasks` 或代码改动后 0 失败、0 跳过）并构建 `app-appRelease-release.apk`。
   - 校验签名证书一致性：`apksigner.bat verify --verbose --print-certs app\build\outputs\apk\appRelease\release\app-appRelease-release.apk` 确认 SHA-256 为 `26a1655a65dfc688b052ee382bbc2b2e373426fecc0eb411df1bb58ca17eb12f`。
   - 校验 Release APK 内 `lib/arm64-v8a/*.so` 全部满足 ELF `PT_LOAD` `p_align >= 0x4000`（16KB 页对齐）。
3. **提交与发布**：
   - `git add` 指定改动文件并 `git commit`、创建 Annotated Tag `v{versionName}`，先后推送分支 `BiLi_PC_Gamer` 与标签至 `origin`。
   - 复制并重命名安装包为 `EhViewer-Enhanced-v{versionName}-arm64-v8a.apk`，计算字节数与 SHA-256 后运行 `gh.exe release create` 发布并回查 `state == "uploaded"` 与线上 `digest`。

---

## 5. 关键防踩坑清单（Non-Obvious Gotchas）

1. **`GLES20Canvas` 预乘混合 vs `WebPAnimDecoder` 输出格式**：`GLES20Canvas` 全局启用预乘 Alpha 混合 `glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)`，因此 `sr_anim.cpp` 的 `AnimPlayerCtx` **必须使用 `MODE_rgbA` 预乘输出**；改用非预乘 `MODE_RGBA` 会导致半透明边缘黑边或发暗。
2. **`TILE_FULL` 必须严格门控在 `hasNativeAnimPlayer()`**：`app/src/main/cpp/image.c` 的 `nativeTexImage` 硬性拦截 `width * height > 512 * 512`。`ImageTexture` 中 `TILE_FULL` 仅允许用于 `image.hasNativeAnimPlayer()`（走 `sr_anim.cpp` 自己的 GL 上传），且 `Tile.free()` 时必须直接调用 `super.recycle()` 释放显存，**不可归还至 `sSmallFreeTileHead` / `sLargeFreeTileHead` 纹理池**。
3. **动画 WebP 直接子帧编码与零中转直解契约**：`sr_anim.cpp` 的 `AnimEncoderCtx` 采用双槽 C++ 异步工作线程 + `WebPMux` 直接封装 16px 宏块对齐的 `WEBP_MUX_DISPOSE_NONE + WEBP_MUX_NO_BLEND` 子帧（首帧及每 `kmax=48` 帧或 `>=85%` 面积刷新全画幅；单帧合并兜底补 `16×16` 保持块以维持 `num_frames >= 2`），不透明源严禁写入 `ALPH` 块。播放侧 `tryOpenDirectWebpPlayer` 检测到全帧 `DISPOSE_NONE` 且无 Alpha 混合时跳过 `WebPAnimDecoder`，直接 `WebPDecode` 写入双缓冲并按 `[prevDirtyY0, prevDirtyY1)` 补齐局部背景；外部含 `BLEND` / `DISPOSE_BACKGROUND` 的通用 WebP 仍走 `WebPAnimDecoder`（`MODE_rgbA`）兜底。
4. **QNN HTP 5D 张量上限与 `EPContext` 原名搬运约束**：
   - 所有 `.onnx` 节点/中间张量秩不可超过 `5`，PyTorch `PixelUnshuffle(r)` 必须先经过 `export_sr_2x.py` 的 `rewrite_6d_pixel_unshuffle_to_conv` 转为 4D 跨步卷积，否则 QNN `ComposeGraph` 报 `6007`。
   - `ep.context_embed_mode=0` 下 `_ctx.onnx` 会硬编码配套 `.bin` 的编译期相对文件名；必须在 `tmp_{uuid}/` 子目录内直接按最终文件名编译完成后再原名 `renameTo` 移入 `enhance_qnn_cache/`。
5. **Android `Preference` 类型与 Direct `ByteBuffer` 契约**：
   - `com.hippo.preference.ListPreference` 仅支持字符串存储，`Settings.java` 中整型枚举项必须用 `getIntFromStr` / `putIntToStr`。
   - ART 虚拟机对 `ByteBuffer.asFloatBuffer()` 视图调用 `GetDirectBufferAddress()` 返回 `NULL`，所有传入 `sr_tile.cpp` 的 JNI 参数必须直接是原生字节序 `java.nio.ByteBuffer`。
6. **真机 `adb` 联调提示**：
   - 通过 `run-as` 改写 `shared_prefs/com.xjs.ehviewer.enhanced.debug_preferences.xml` 前必须先 `am force-stop`，否则存活进程会回写覆盖；直接 `am start ...GalleryActivity` 测试手势前应设 `guide_gallery=false` 避免引导遮罩拦截触摸；高日志量机型运行前建议先 `adb logcat -G 16M` 防止关键 `EhEnhance` / `SrAnimBridge` 日志被系统进程冲刷丢失。
7. **边界红线**：始终保留 `GalleryProvider2.save` 等原图下载逻辑不变；任何离线产物删改必须严格限定在 `<DownloadLocation>/ehviewer_enhanced/`，禁止误删原始下载画廊。

---

## 6. 待跟进事项与后续迭代建议

1. **当前发布状态**：
   - `enhance.1`–`enhance.11` 已全部完成开发、单元测试、16KB 页对齐与高通骁龙 `SM8650` / `SM8750` 真机验收并发布（含 `v2.0.2.10-enhance.11` 硬件 HEVC/AVC `.mp4` + `GL_TEXTURE_EXTERNAL_OES` 零拷贝播放与 `Practical-RIFE v4.25-lite` 双尺度 NPU 光流智能补帧）。
2. **后续演进方向参考**：
   - **内置模型按需/分包下载机制**：内置模型 FP16 化后 Release 安装包已由 `157.88 MiB` 降至 `119.37 MiB`；远期若继续扩容高体积模型，可考虑主包仅留轻量默认模型、其余模型包按家族云端按需下载。
