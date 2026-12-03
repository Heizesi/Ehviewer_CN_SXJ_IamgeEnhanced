# AGENTS.md — EhViewer Image Enhanced Workspace Guide

本仓库基于 `Ehviewer_CN_SXJ`（分支 `BiLi_PC_Gamer`）fork，目标是在不破坏既有浏览、下载、本地归档阅读能力的前提下，为阅读器增加**端侧 2× 画面清晰度增强（主 NPU 在线推理）**能力。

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

---

## 2. 图像增强功能硬性架构约束（修改前必读）

以下 6 条为已锁定的产品与架构决策，除非用户明确变更，**不得违背**：

1. **固定 2× 放大**：模型与管线统一采用固定 2× 超分倍率，不做任意动态倍率切换。
2. **主 NPU 推理**：首选 Qualcomm Hexagon NPU（骁龙 8 Elite / Hexagon v79），经由 **ONNX Runtime + QNN Execution Provider (`libQnnHtp.so`)** 执行，并支持 `QNN HTP (NPU) → QNN GPU → ORT CPU` 自动降级。
3. **禁止离线芯片预编译（保持可迁移性）**：统一分发和加载**标准静态 Shape `.onnx` 模型**，不提交芯片绑定的预编译 `.dlc/.bin`；端侧通过 ORT QNN `ep.context_enable=1` 在首次运行时在线编译并缓存到本地私有目录。
4. **模型可选**：所有内置/外部导入模型遵循统一 `.onnx` 输入输出契约，用户可在设置及阅读器快捷菜单中切换模型。
5. **不做文字框检测**：不引入 OCR / DBNet 等文字检测与图文分区流水线；通过挑选对细笔画保守的 2× 二次元超分模型（如 `realesr-animevideov3-x2`、`2x-AnimeJaNai`、`Real-CUGAN conservative`）与 FP16 推理保障文字清晰度。
6. **在线处理**：阅读过程中实时在线触发，采用**原图先显 + 后台 NPU 增强 + GL 原地无缝热替换**，不得阻塞翻页或导致缩放/滚动跳动。

---

## 3. 代码库关键工程规范与防踩坑清单

- **统一拦截层**：所有阅读源（在线 `EhGalleryProvider`、本地目录 `DirGalleryProvider`、压缩包 `ArchiveGalleryProvider`）均继承自 `com.hippo.lib.glgallery.GalleryProvider` 并汇流至 `notifyPageSucceed(int, Image)`。增强管线应从 `GalleryProvider` 统一接入，避免在三个 Provider 中重复拷贝逻辑。
- **动图流式时序超分与 OOM 保护**：按用户明确变更，多帧动图（GIF / Animated WebP，含本地压缩包内动图流）与静态图同样执行固定 2× 增强及一致的 `preloadCount` 向后预超分策略；动图通过原生流式解码/编码（`sr_anim.cpp` 复用 `gif/dgif_lib.c` + `libwebp` 并以 `-O3` 编译持久 `WebPPicture` 增量区域编码）结合视频编码思想（`TemporalFrameAnalyzer`：`8×8` 格式自适应抗抖动块差分、`ReferenceFrameRing` `≤ 48 MiB` `K ≤ 4` 黄金+近期参考环、`GME` 整数平移补偿、跨缝单块动态 `ROI` 及 `sr_tile.cpp` 2D 单位分解局部网格融合），输出 2× Animated WebP 写入 `EnhanceDiskCache`（多帧容器字节上限 `MAX_ANIMATED_SOURCE_BYTES = 64 MiB` 与静态 `10 MiB` `MAX_UNSCALED_SOURCE_BYTES` 分离，同时受单帧 `64 MB` / `8192px`、`MAX_ANIMATED_FRAMES = 180` 及累计输出像素 `240M` 防线保护）。`GalleryProvider.ImageCache` 必须落实源图尺寸/像素安全阈值，防止 2× 后单页膨胀引发频繁驱逐或 OOM。
- **GL 原地替换不得重置阅读状态**：`ImageView.setImageTexture()` 默认会触发 300ms 淡入动画并重置 `mScaleOffsetDirty`（清空用户缩放与偏移）。热替换增强图必须走专用的原地替换路径，保持屏幕显示区域 `mDst` 不变。
- **16KB 页对齐**：任何新增 C/C++ 代码编入 `libehviewer.so` 或新增 `.so` 均须保留 `-Wl,-z,max-page-size=16384`，并核查第三方 AAR 内的 native 库对齐情况。
- **Native 打包与 ABI 策略**：本 fork 仅构建 **`arm64-v8a`**（修改 `app/build.gradle` 的 `abiFilters "arm64-v8a"`），以匹配骁龙 8 Elite 与 QNN HTP 64 位原生库；运行时仍须按 `QNN HTP (NPU) → QNN GPU → ORT CPU` 降级兼容非高通 arm64 设备，且需注入 `ADSP_LIBRARY_PATH` 并保障原生库落盘可读。
- **内置与外置模型**：APK 默认内置 2 个轻量 2× 模型（`realesr-animevideov3-x2` + `2x-AnimeJaNai Compact`），并支持通过 SAF 导入外部标准静态 Shape 2× `.onnx`。
- **高清原图默认策略**：默认对所有未超 64 MB 输出防 OOM 硬上限的静态图执行固定 2× 增强；设置页提供可选的 `短边 ≥ 1080px / 1440px 自动跳过` 省电档位。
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
