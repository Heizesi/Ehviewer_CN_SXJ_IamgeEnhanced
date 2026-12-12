# AGENTS.md — EhViewer Image Enhanced Workspace Guide

本仓库基于 `Ehviewer_CN_SXJ`（分支 `BiLi_PC_Gamer`）fork，目标是在不破坏既有浏览、下载、本地归档阅读能力的前提下，为阅读器与下载库增加**端侧 2×–4× 画面清晰度增强（主 NPU 在线/离线推理）**能力。

---

## 1. 仓库速览

- **应用标识**：`namespace = "com.hippo.ehviewer"`，`applicationId = "com.xjs.ehviewer.enhanced"`（Debug 带 `.debug` 后缀，与上游 `com.xjs.ehviewer` 并存）
- **构建环境**：AGP `9.5.2` / Kotlin `2.2.10` / Java `21` / `compileSdk 35` / `minSdk 23` / `targetSdk 30` / Flavor：`appRelease`
- **原生层**：CMake (`app/src/main/cpp/CMakeLists.txt`) 构建 `libehviewer.so`（已开启 16KB 页对齐 `-Wl,-z,max-page-size=16384`）
- **文档边界**：
  - `docs/` 为上游 GitHub Pages 赞助静态页，**不要往 `docs/` 写入开发/设计文档**。
  - 本项目所有架构说明、详细设计与迭代计划统一维护在 `.agents/docs/` 下。

### 核心文档索引（按需阅读）

- 阅读器现有架构与源码地图：[`.agents/docs/ARCHITECTURE.md`](.agents/docs/ARCHITECTURE.md)
- 2× NPU 在线图像增强完整设计方案：[`.agents/docs/DESIGN_IMAGE_ENHANCE_2X.md`](.agents/docs/DESIGN_IMAGE_ENHANCE_2X.md)
- 分阶段实施计划与验收清单：[`.agents/docs/IMPLEMENTATION_PLAN.md`](.agents/docs/IMPLEMENTATION_PLAN.md)
- 项目交接与开发发版手册：[`.agents/docs/HANDOFF.md`](.agents/docs/HANDOFF.md)
- 动图超分画质 / 时序一致性 / 速度优化实施方案（M1–M3）：[`.agents/docs/DESIGN_ANIM_4X_QUALITY_PERF.md`](.agents/docs/DESIGN_ANIM_4X_QUALITY_PERF.md)
- M4 稀疏分块 · 宏块运动补偿 · 拓扑混合 QDQ · 纯离线特化流水线设计：[`.agents/docs/DESIGN_M4_SPARSE_MOTION_QDQ.md`](.agents/docs/DESIGN_M4_SPARSE_MOTION_QDQ.md)
- 离线极速超分 V2 / `.ehimg` 无损格式 / `EhSR` 感知蒸馏演进记录（Wave 1–6A）：[`.agents/docs/DESIGN_OFFLINE_TURBO_V2.md`](.agents/docs/DESIGN_OFFLINE_TURBO_V2.md)
- `AnimTurbo V2` 动图极速超分架构设计（三级异步流水线 · 视频编码帧间引擎 V2 · 全链路 Direct QNN ION + NEON）：[`.agents/docs/DESIGN_ANIM_TURBO_V2.md`](.agents/docs/DESIGN_ANIM_TURBO_V2.md)

---

## 2. 图像增强功能硬性架构约束（修改前必读）

以下 6 条为已锁定的产品与架构决策，除非用户明确变更，**不得违背**：

1. **智能自适应多倍率（`Auto 2×–4×` + 手动 `2× / 3× / 4×`）**：模型与管线统一采用 `Auto（2×–4×）` 或手动固定 `2× / 3× / 4×` 倍率，静态图与动图共用统一倍率策略与防 OOM 降级上限（不做任意浮点滑块倍率）。
2. **主 NPU 推理**：首选 Qualcomm Hexagon NPU（骁龙 8 Elite / Hexagon v79），经由 **ONNX Runtime + QNN Execution Provider (`libQnnHtp.so`)** 执行，并支持 `QNN HTP (NPU) → QNN GPU → ORT CPU` 自动降级；`OrtQnnUpscaler` 通过 2-Slot LRU 会话缓存分别复用静图/动图模型会话。
3. **禁止离线芯片预编译（保持可迁移性）**：统一分发和加载**标准静态 Shape `.onnx` 模型**（全部节点输入/输出/value_info 张量秩须 `<= 5` 以避免 QNN `ComposeGraph` 6007 报错，如 `export_sr_2x.py` 将 6D `PixelUnshuffle` 重写为 4D 跨步卷积），不提交芯片绑定的预编译 `.dlc/.bin`；端侧通过 ORT QNN `ep.context_enable=1` 在首次运行时在线编译并缓存到本地私有目录。
4. **静/动图模型独立可选**：所有内置/外部导入模型遵循统一 `.onnx` 输入输出契约，用户可在设置及阅读器快捷菜单中分别为静态图（`modelId`）与动图（`animatedModelId`）切换模型；旧版 spec ID 需在配置更新与调度判旧阶段统一归一化为家族 ID（`EnhanceModelRegistry.normalizeFamilyOrModelId`）。
5. **不做文字框检测**：不引入 OCR / DBNet 等文字检测与图文分区流水线；通过挑选对细笔画保守的二次元超分模型（如 `AnimeVideo v3`、`Real-CUGAN 保守版`、`APISR RRDB`、`AnimeJaNai` 系列）与 FP16 推理保障文字清晰度。
6. **在线无感替换 + 离线批量增强**：阅读时采用**原图先显 + 后台 NPU 增强 + GL 原地无缝热替换**（可选显示右上角 `@id/enhance_badge` 倍率与模型名称），不得阻塞翻页或导致缩放/滚动跳动；同时支持在下载页长按发起离线批量超分并在侧边栏**超分区**管理/零重算直读与隔离删除产物（`ehviewer_enhanced/`）。

---

## 3. 代码库关键工程规范与防踩坑清单

- **统一拦截层**：所有阅读源（在线 `EhGalleryProvider`、本地目录 `DirGalleryProvider`、压缩包 `ArchiveGalleryProvider`）均继承自 `com.hippo.lib.glgallery.GalleryProvider` 并汇流至 `notifyPageSucceed(int, Image)`。增强管线应从 `GalleryProvider` 统一接入，避免在三个 Provider 中重复拷贝逻辑。
- **动图流式时序超分、双尺度光流智能补帧与硬件 MP4 / OES 零拷贝播放**：多帧动图（GIF / Animated WebP，含本地压缩包内动图流）与静态图遵循统一的倍率配置（含 2× 模型的 TwoPass2× 4× 路径）及 `preloadCount` 向后预超分策略；超分推理与渲染均采用 **`O(1)` 帧内存流式处理**（不限总帧数与累计输出像素）：源侧通过 `sr_anim.cpp` `MappedAnimSource`（`mmap` 文件/FD 零拷贝读取）复用 `gif/dgif_lib.c` 按帧流式解码与 `WebPAnimDecoder`，对透明像素统一**合成至纯白底（`#FFFFFF`）**后进入视频编码思想时序超分引擎（`TemporalFrameAnalyzer`：`8×8` 格式自适应抗抖动块差分、`WriteMask` 膨胀块中心双线性写回掩膜、`ReferenceFrameRing` `≤ 48 MiB` `K ≤ 4` 黄金+近期参考环、`GME` 整数平移补偿、`16×16` OBMC 宏块运动补偿、跨缝单块/多簇 `ROI`、`TwoPass2x` 按需 Pass 1 + 虚拟分块 Pass 2 + σ=0.9 中间图滤波/平坦区双三次融合/单通道 Luma NEON USM 抗涂抹（原生 4× 模型保持直出不做后处理）及 `sr_tile.cpp` 2D 单位分解局部网格融合）。智能补帧（默认开启 `frameInterpolation = true`，极简布尔开关）采用**双尺度流引导高分合成（0 额外超分推理、0 额外 4K Bitmap）**：`RifeVfiEngine` 基于内置 `[1,7,384,384] → [1,5,384,384]` FP16 静态 Shape `Practical-RIFE v4.25-lite`（`rife_v4_25_lite_384.onnx`，QNN HTP → QNN GPU → ORT CPU + EPContext 在线缓存）在 `1×` 源图对上推理归一化双向光流与遮挡融合掩膜，结合 `VfiGatePolicy` 四重二次元防伪影门控（`<28 ms` 高帧率直通、`28..54 ms` 2×、`55..110 ms` 3×、`111..160 ms` 2×、`>160 ms` 停顿直通；`8×8` 脏块占比 + 64-bit 感知哈希切镜门控与 `meanAbsFlow ≤ 0.18` 光流异常回退；`loopCount != 1` 首尾循环闭合桥接；`|vfi=1` 磁盘缓存与离线 `enhance_meta.json` 隔离），由 `Mp4AnimEncoder` 的 `EglEncoderSurface`（OpenGL ES 3.0 双槽高分纹理 + `GL_RGBA16F` 光流 + `GL_R8` 掩膜着色器反向 Warp，附 C++ `nativeWarpBlendHighResBitmaps` 兜底）直接在 GPU 合成高分中间帧并送入硬件 **H.265 / HEVC (`video/hevc`)**（自动降级 **H.264 / AVC (`video/avc`)**）编码器，保留 `1 ms` 精度 VFR 时间戳并在末尾追加 36B 标准 ISO-BMFF `free` `EHMP4M1\0` 逻辑尺寸/循环次数元数据盒流式封装为 **`.mp4`**，分别写入在线 `EnhanceDiskCache`（`v4|` 缓存键，`MAX_ANIMATED_SOURCE_BYTES = 64 MiB` 与静态 `10 MiB` 分离）与离线 `ehviewer_enhanced/00000001.mp4`。渲染播放侧：超分 `.mp4` 通过 `Mp4AnimPlayer`（按需硬件 `MediaCodec` + `MediaExtractor` 单调递增 PTS 无缝循环，离屏 `stop()` 即刻释放硬件解码器并保留 `SurfaceTexture` 末帧）零拷贝解码至 `ImageTexture.OesVideoTile`（`GL_TEXTURE_EXTERNAL_OES` + `Mp4AnimPlayer.computeOesSubRectMatrix` 组合顶向下翻转、缩放平移子矩形与 `3×` 奇尺寸 1px 裁剪）；未增强 1× 原生 GIF/WebP 预览继续走 `NativeAnimBridge.openAnimPlayer` 双缓冲 `AnimPlayerCtx` + `TILE_FULL` 局部脏行带上传。`GalleryProvider.ImageCache` 必须落实源图尺寸/像素安全阈值，防止放大后单页膨胀引发频繁驱逐或 OOM。
- **GL 原地替换不得重置阅读状态**：`ImageView.setImageTexture()` 默认会触发 300ms 淡入动画并重置 `mScaleOffsetDirty`（清空用户缩放与偏移）。热替换增强图必须走专用的原地替换路径，保持屏幕显示区域 `mDst` 不变。
- **16KB 页对齐**：任何新增 C/C++ 代码编入 `libehviewer.so` 或新增 `.so` 均须保留 `-Wl,-z,max-page-size=16384`，并核查第三方 AAR 内的 native 库对齐情况。
- **Native 打包与 ABI 策略**：本 fork 仅构建 **`arm64-v8a`**（修改 `app/build.gradle` 的 `abiFilters "arm64-v8a"`），以匹配骁龙 8 Elite 与 QNN HTP 64 位原生库；运行时仍须按 `QNN HTP (NPU) → QNN GPU → ORT CPU` 降级兼容非高通 arm64 设备，且需注入 `ADSP_LIBRARY_PATH` 并保障原生库落盘可读。
- **内置与外置模型**：APK 默认内置 7 大超分模型家族共 12 个拓扑感知混合精度 `.onnx` 超分模型（`36.57 MiB`：6 款直筒 `SRVGGNetCompact` — `AnimeVideo v3` 2×/3×/4×(`128` VTCM 驻留) 与 `AnimeJaNai Compact / UltraCompact / SuperUltraCompact` 2× — 采用 `W8A16` QDQ 定点权重；6 款多分支 `UpCunet/RRDBNet` — `Real-CUGAN 保守版` 2×/3×/4×(`192`)、`APISR RRDB` 2×/4×(`192`)、`Real-ESRGAN Anime 6B` 4×(`192`) — 保持原生 FP16）以及 1 款内置 `Practical-RIFE v4.25-lite` 静态 Shape FP16 光流补帧模型（`rife_v4_25_lite_384.onnx`，`11.35 MiB`，全部张量秩 `<= 4`），运行时支持 **FP16/FP32 双栈动态 I/O**、**零边缘 `SOLID/SMOOTH` 复杂度自适应旁路** 与 **CPU/NPU 双缓冲分块流水线**，并完整兼容通过 SAF 导入外部标准静态 Shape FP32 / FP16 / QDQ `.onnx`。
- **离线批量超分与超分区隔离**：`OfflineEnhanceManager` / `OfflineEnhanceService` 通过 `OfflineTurboPipeline`（三级异步流水线 + `OutputBitmapPool` + 双线程原生 `libwebp` 高速编码 + 双槽 `OfflineStaticAnchorCache` CG 差分/重复页增量复用 + 保序批量检查点 + 阅读优先 QoS + 4-Slot 会话扩容）将离线超分产物、`.thumb` 与 `enhance_meta.json` 写入下载目录下的 `ehviewer_enhanced/` 子目录；支持 `PAUSED` 真暂停、断点续跑、已生成 `>= 1` 页即可单击零重算直读，以及 `OfflineEnhanceScene` 对齐下载页的长按多选 `FabLayout`（全选 / 继续 / 暂停 / 隔离删除）。阅读与删除产物均严禁修改或误删原始下载画廊与原图文件。
- **高清原图默认策略**：默认开启 **智能自适应（`auto`）** 并按防 OOM 像素硬上限自动选择或降级倍率；设置页同时提供可选的 `短边 ≥ 1080px / 1440px 自动跳过` 省电档位。
- **本地化资源**：默认 `app/src/main/res/values/strings.xml` 为英文，`values-zh-rCN/strings.xml` 为简体中文，新增文案至少同步维护这两份文件。
- **保护既有功能**：不得修改下载保存原图（`GalleryProvider2.save`）、Cookie/代理、爬虫解析、数据库 Schema 等无关模块。

---

## 4. 常用构建与测试命令

在仓库根目录执行（Windows PowerShell 使用 `.\gradlew.bat`）：

```powershell
# 运行 JVM 单元测试（快速回归）
.\gradlew.bat :app:testAppReleaseDebugUnitTest

# 构建 Debug APK
.\gradlew.bat :app:assembleAppReleaseDebug

# 运行 Lint 检查
.\gradlew.bat :app:lintAppReleaseDebug
```

> 每次修改代码后，至少运行受影响模块的单元测试并验证 `:app:assembleAppReleaseDebug` 可正常编译；真机 NPU 性能与画质验收须在目标设备（骁龙 8 Elite）上实际运行确认，严禁仅凭代码推断宣称真机已验证。
