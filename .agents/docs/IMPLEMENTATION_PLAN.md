# 2×–4× NPU 图像增强功能分阶段实施计划

本文档跟踪 `DESIGN_IMAGE_ENHANCE_2X.md`（v2.0，同步至 `v2.0.2.10-enhance.7` / `versionCode 118`）的落地步骤、交付物与已锁定决策。每个阶段完成后须更新状态，并保持主分支随时可编译。

---

## 已确认的设计决策（2026-12-02 初版锁定 → 2026-12-03 v2.0 演进）

1. **APK ABI 范围**：**仅构建 `arm64-v8a`**（`app/build.gradle` 收敛 `ndk.abiFilters` 为 `"arm64-v8a"` 并开启 `useLegacyPackaging = true` 保障 FastRPC 落盘读取与全部 ARM64 `.so` 16KB 页对齐）。
2. **全量内置模型矩阵 + SAF 外置扩展**：由初期 2 个 2× 模型演进为 **APK 内置 7 大模型家族共 12 个静态 Shape `.onnx` 模型**（支持 `2× / 3× / 4×`、`6D PixelUnshuffle → 4D 跨步卷积` `rank <= 5` 契约校验），静态图（`modelId`）与动图（`animatedModelId`）模型支持独立选择，同时保留 SAF 导入外部合规 `.onnx`（`≤ 100 MB`）。
3. **智能自适应多倍率（Auto 2×–4×）与高清原图策略**：阅读器与离线批处理统一采用 `scaleMode = "auto"`（依据分辨率与防 OOM 硬边界在 `2× / 3× / 4×` 间自适应）或手动锁定 `2× / 3× / 4×`，默认不按分辨率阈值跳过（可选 `短边 ≥ 1080px / 1440px` 省电跳过），且与磁盘向后预超分（`preloadCount`）共用防 OOM 守卫。
4. **动图无撕裂时序管线与离线超分区隔离**：动图采用 `TemporalFrameAnalyzer` + `sr_anim.cpp` 流式编解码、Native `-O3` 双缓冲 `AnimPlayerCtx`、`TILE_FULL` 单纹理与脏行带 `glTexSubImage2D` 局部上传；离线批量超分产物隔离存于 `ehviewer_enhanced/` 并支持真暂停逐页断点续跑与超分区直读/隔离删除。

---

## 分阶段执行路线图

### Phase 0：依赖验证与模型资产准备（状态：`done`）

**目标**：收敛 ABI 至 `arm64-v8a`、打通 Maven 依赖、验证 AAR 内 QNN 原生库与 16KB 对齐、准备 2 个内置标准静态 Shape 2× `.onnx` 模型。

- [x] 将 `app/build.gradle` 的 `ndk.abiFilters` 收敛为 `"arm64-v8a"`，引入 `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0` 与配套 `com.qualcomm.qti:qnn-runtime:2.42.0`，配置 `packaging { jniLibs { useLegacyPackaging = true } }` 并排除无用的 `libQnnDsp*`（保留 `V68~V81` HTP 与 `libQnnGpu.so`）；在 `app/src/main/AndroidManifest.xml` 加入 `<uses-sdk tools:overrideLibrary="ai.onnxruntime" />` 并移除 `ai.onnxruntime.TelemetryInitializer`。
- [x] 执行 Gradle 同步与打包，核查 APK 内 `lib/arm64-v8a/` 全部 24 个 `.so`，并用 `llvm-readelf -h -l` 实测全部 18 个 **ARM64 ELF** `.so`（含 `libehviewer.so`、`libimage.so`、`libonnxruntime.so`、`libonnxruntime4j_jni.so`、`libQnnHtp*.so`、`libQnnGpu.so`、`libQnnSystem.so` 等）的 `PT_LOAD` 段均满足 16KB (`0x4000`) 对齐；6 个 `*Skel.so` 为 `Qualcomm Hexagon` DSP ELF。
- [x] 在 `tools/export_sr_onnx/` 建立可复现的 PyTorch → 静态 Shape (`1×3×256×256`) ONNX 导出与数值一致性校验脚本（`export_sr_2x.py`、`prepare_builtin_models.py`、`README.md`）。
- [x] 导出并校验 2 个内置模型权重（`realesr_animevideov3_x2_256.onnx` `2,498,231 B` `max_diff=3.800e-06` 与 `animejanai_compact_x2_256.onnx` `2,412,415 B` `max_diff=2.563e-06`）至 `app/src/main/assets/enhance_models/`，核查上游许可条款（`BSD-3-Clause` 与 `CC-BY-NC-SA-4.0`），生成 `manifest.json` 与 `THIRD_PARTY_NOTICES.md`。
- [x] **验收**：`:app:assembleAppReleaseDebug` 编译打包成功（`app-appRelease-debug.apk` `97,408,666` bytes），49 个纯 JVM 单测全部通过（注：8 个上游既有 `robolectric:4.2.1` 测试因基线 `targetSdkVersion=30 > maxSdkVersion=28` 在初始化阶段报错），阶段报告已归档至 `.agents/docs/PHASE0_REPORT.md`。

---

### Phase 1：Native Tile 桥接与 ORT + QNN 推理引擎（状态：`done`）

**目标**：完成脱离 UI 的独立 2× 超分核心引擎与完整 JVM 单测。

- [x] 新增 `app/src/main/cpp/sr_tile.cpp` 并接入 `app/src/main/cpp/CMakeLists.txt`（保持 `-Wl,-z,max-page-size=16384`），实现 `nativeAllocStripBuffer`、`nativeFreeStripBuffer`、`nativeExtractTileToNchwFloat` 与 `nativeBlendTileRowStripToBitmap`：
  - 校验 `ANDROID_BITMAP_FORMAT_RGBA_8888` 并严格按字节行距 `info.stride` 寻址；
  - 支持 Premultiplied Alpha 往返处理（不透明图走无分支快路径）；
  - 使用原生侧复用 `colOverlap` + `rowStrip` 在 FP32 域完成 `32px` 重叠带双线性羽化融合（消除四角二次混合偏差）；
  - JNI 参数统一使用原生字节序 `java.nio.ByteBuffer`（禁用 `.asFloatBuffer()` 视图对象）。
- [x] 新增 `com.hippo.ehviewer.enhance` 核心类（12 个 Kotlin 文件）：
  - `EnhanceLog.kt`、`EnhanceConfig.kt`（含 `ImageSizeGuard`）、`EnhanceBackend.kt`、`EnhanceModelSpec.kt`、`EnhanceDiagnostics.kt`
  - `TilePlan.kt`（默认 `T=256 / O=16 / S=224`，输出 `32px` 精确重叠带与边界 Clamp 计算，小图单块快路径）
  - `NativeTileBridge.kt`（Direct `ByteBuffer` 复用与非 `ARGB_8888` / `HARDWARE` 位图前置转换）
  - `QnnRuntimeEnv.kt`（ABI 检测、`SDK_INT >= 24` 守卫、`ADSP_LIBRARY_PATH` 注入、`.so` 可用性探测；对 `Build.SOC_MODEL` / `Build.SOC_MANUFACTURER` 严格加 `Build.VERSION_CODES.S` 守卫以兼容 `minSdkVersion 23`）
  - `EnhanceModelRegistry.kt`（内置资产解包、SAF 导入前置 `≤ 100 MB` 检查、`OptLevel.NO_OPT` 纯 CPU 轻量 2× 静态 Shape 校验）
  - `OrtQnnUpscaler.kt`（Pinned Direct `ByteBuffer` `OnnxTensor` 零拷贝复用 + QNN HTP FP16 + 独立临时子目录 `tmp_{uuid}/` 保持原名原子落盘的 EPContext 缓存 + `HTP → GPU → CPU` 三级降级）
  - `EnhanceScheduler.kt`（单并发 NPU 调度器、支持 `initStartPage` 初始化与 `onUpdateCurrentIndex` 动态排序、保留所有已绑定页不设硬距离丢弃、Tile 级取消、异常隔离与 `onFinally` 单次保证）
  - `ImageEnhanceManager.kt`（单例门面、活跃 `GalleryProvider` 计数归零空闲 60s 释放 Session + `onTrimMemory`）
- [x] 编写单元测试：`TilePlanTest`（3 用例）、`EnhanceSchedulerTest`（4 用例）、`EnhanceModelRegistryTest`（4 用例）、`ImageSizeGuardTest`（3 用例）。
- [x] **验收**：`.\gradlew.bat :app:testAppReleaseDebugUnitTest --tests "com.hippo.ehviewer.enhance.*" --rerun-tasks :app:assembleAppReleaseDebug :app:lintReportAppReleaseDebug` 全部通过（14/14 用例 PASS；Phase 1 文件 Lint 0 Error / 0 Warning；`libehviewer.so` 保持 `0x4000` 16KB 对齐且 4 个 JNI 符号导出完整），阶段报告已归档至 `.agents/docs/PHASE1_REPORT.md`。

---

### Phase 2：阅读器管线集成与 GL 原地热替换（状态：`done`）

**目标**：打通三种阅读源（在线 / 本地目录 / 压缩包）的在线 2× 增强与无闪烁原地替换。

- [x] 完整修复 `app/src/main/java/com/hippo/lib/image/Image.kt`：
  - 修复 `isRecycled` 为动态 getter（`@Volatile mObtainedDrawable` + `get() = mObtainedDrawable == null`）；
  - 修复 L171 `release()` 条件写反（`mReferences <= 0 && !isRecycled`）；
  - 重命名 L33 构造回调属性 `val release` 为 `private val onRelease` 消除与 `fun release()` 同名遮蔽；
  - 新增 `wasDownsampled: Boolean`（已降采样超大图跳过 2× 超分）与 `@Synchronized` 保护的 `withSoftwareBitmap` 安全像素读取方法，并完成 Robolectric `ImageLifecycleTest` 验证。
- [x] 改造 `ImageTexture.Uploader` 与 `GalleryPageView`：为 `ImageTexture.recycle()` 补充 `mRecycled` 原子幂等守卫，扩展 `UploadCallback`（`onTextureReady` / `onTextureCancelled`），在 `GalleryPageView` 托管 `mPendingEnhancedTexture`，确保 `unbindImage()`、`onUnbind()` 及 `GalleryActivity.onDestroy -> clearUploader()` 均回收未上传纹理及其 `ImageWrapper` 引用。
- [x] 改造 `ImageView.java` / `PagerLayoutManager.java` / `ScrollLayoutManager.java` / `GalleryView.java` / `GalleryPageView.java` / `SimpleAdapter.java`：
  - 新增 `ImageView.replaceImageTextureInPlace`（将 `SCALE_MIN` 放宽至 `0.02f`，不重播/不打断首帧 `mAlphaAnimation`，保持 `mDst` 不变，同宽高比跳过 `requestLayout`）；
  - 热替换时同步折算 `PagerLayoutManager.mScaleValue` 与运行中的 `SmoothScaler`，并在 `PagerLayoutManager` / `ScrollLayoutManager` 实现 `collectBoundPageIndices`；
  - `SimpleAdapter` 新增 `onPageEnhanced`、`onRefreshBoundPages` 并支持静默重拉标记，避免切换模型时 `onPageWait` 清空当前页闪黑屏。
- [x] 改造 `GalleryProvider.java`（及 `ImageWrapper.java`）：
  - 在 `ImageWrapper` 记录 `enhancedModelId` / `wasDownsampled()`，在 `GalleryProvider` 增加 `16~24 MB` `mOriginCache` 近期原图旁路缓存（供切模型/关开关零等待回切并杜绝 4× 叠加）；
  - `NotifyTask`（`TYPE_SUCCEED` / `TYPE_ENHANCED` / `TYPE_REFRESH_BOUND`）入队 `obtain()` / `onGLIdle` `finally` 或 `stop()` 单次 `release()`，增强投递先 `obtain()` 再入 `mImageCache`；
  - 动态扩展增强开启下 `ImageCache` 上限并强制单图输出 `≤ min(64 MB, maxSize / 2)`；在 `cancelRequest` / `stop` 取消任务并维护 `ImageEnhanceManager` 活跃计数。
- [x] 改造 `GalleryActivity.java`、`EhApplication.java` 与编译提示文案（`values/strings.xml`、`values-zh-rCN/strings.xml`）：`onCreateView` 取得 `startPage` 时立即初始化调度器 `currentIndex`，`onUpdateCurrentIndex` 实时同步优先级，`onResume` 感知配置变更热刷新；`EhApplication` 挂载 `ImageEnhanceManager` 预加载与 `onTrimMemory`。
- [x] **验收**：`ImageLifecycleTest`（2 用例）+ `ReaderEnhanceIntegrationTest`（2 用例）+ Phase 1 全套单测共 `18 / 18` 用例通过（单测 `testImplementation` 升级 `robolectric:4.14.1` + `backport-util-concurrent:3.1` + `--add-opens` 适配 JDK 21，不影响生产 APK），Debug APK 编译打包通过，Phase 1 & 2 文件 Lint `0` 新增 Error / Warning，阶段报告已归档至 `.agents/docs/PHASE2_REPORT.md`。

---

### Phase 3：设置项、模型管理与阅读器快捷交互（状态：`done`）

**目标**：提供清晰的开关、模型切换、外部导入、缓存清理与诊断查看能力。

- [x] 扩展 `Settings.java` 新增增强相关持久化读写接口（其中 `image_enhance_skip_high_res_threshold` 严格使用 `getIntFromStr` / `putIntToStr` 默认 `"0"`，匹配 `com.hippo.preference.ListPreference` 的字符串存储类型），并在 `Settings.initialize` 与各 Setter 中同步更新 `ImageEnhanceManager`。
- [x] 更新 `app/src/main/res/xml/read_settings.xml`（使用 `androidx.preference.PreferenceCategory` 分组）与 `ReadFragment.java`（开关、模型选择、SAF 导入外部 `.onnx`、NPU 性能档位、高清跳过阈值、状态展示、清理缓存与自定义模型删除且删除当前模型后自动回退默认模型）。
- [x] 更新 `app/src/main/res/layout/dialog_gallery_menu.xml` 与 `GalleryActivity.GalleryMenuHelper`（快捷开关 + `CuteSpinner` 显式使用 `R.layout.item_cute_spinner_item` 适配深色阅读主题；`readingFullscreen` 变更触发 `recreate()` 时跳过冗余热刷新）。
- [x] 补齐 `values/strings.xml`、`values-zh-rCN/strings.xml` 与 `values/arrays.xml` 文案资源。
- [x] **验收**：`SettingsEnhanceConfigTest`（4 用例）及 Phase 1/2/3 全套单测共 `22 / 22` 用例通过，Debug APK 编译打包通过，`:app:lintReportAppReleaseDebug` 检查确认 Phase 1–3 文件 `0` 新增 Error / Warning（仅保留 7 个上游既有 Error），阶段报告已归档至 `.agents/docs/PHASE3_REPORT.md`。

---

### Phase 4：骁龙 8 Elite 真机验证与性能/画质调优（状态：`done`）

**目标**：在目标真机上实测 NPU 命中、耗时、功耗、内存稳定性与文字清晰度。

- [x] 在骁龙 8 Elite 真机（`HONOR PTP-AN70 / SM8750`，Android 16 API 36，`arm64-v8a`）安装 APK，通过诊断弹窗与 Logcat 验证 `QNN_HTP (FP16)` 命中（`backend=QNN_HTP`，零回退）及首次在线编译（`1475–1571 ms` `< 10 s`）/ 二次 EPContext 缓存加载耗时（`125–138 ms` `< 500 ms`）。
- [x] 使用含密集小号中日文对话（`10–14 px`）、平涂、网点、`32px` 重叠拼缝渐变与透明边缘的测试集在真机完成 `animevideo_v3_x2`、`animejanai_compact_x2` 与 SAF 导入 `realesr_animevideov3_x2_512` 对比评测，确认小号中日文零乱码、`animevideo_v3_x2` 清晰度达 `2.10× Bicubic`、拼缝不可见且透明图 `alpha=0` 零黑边。
- [x] 验证 55 页连续快速翻页（`55/55` 页全数超分，峰值 `TOTAL PSS = 370.2 MB` 零 OOM）、条漫长图（同屏 8 条 `600×360` + `600×2400` 均增强且无滚动跳动）、边界拦截（GIF `ANIMATED_IMAGE`、4600×4600 `SKIPPED_TOO_LARGE_SIDE`、`≥1080px` `SKIPPED_HIGH_RES_THRESHOLD`）、ZIP 压缩包阅读源、阅读内快捷开关/切模型热切换（零 `4×` 叠加）、60s 空闲 Session 自动释放与 `onTrimMemory(15 / 40)` 内存回收、自定义模型删除自动回退与缓存清理 UI。
- [x] 基于 `SM8750` 实测数据对比 `256` vs `512` Tile 与 `burst` vs `balanced` 性能模式，确认并锁定最优默认参数（`tileSize=256`, `overlap=16`, `perfMode=burst`, 默认 `animevideo_v3_x2`），同步清洗 `ADSP_LIBRARY_PATH` 分隔符并完成终版单测（`22 / 22` PASS）、Debug/Release 编译、Lint 与 16KB 对齐复查；真机验收报告已归档至 `.agents/docs/PHASE4_REPORT.md`。

---

### Phase 5：版本号比较修复与应用内更新链路适配（`v2.0.2.10-enhance.2` / 状态：`done`）

**目标**：修复 `2.0.2.10-enhance.*` 版本后缀引发的启动检查更新崩溃并对接本仓库发布源。

- [x] 重构 `app/src/main/java/com/hippo/util/AppHelper.kt` 的 `AppHelper.compareVersion`，支持 `v` 前缀、`+build`、`-enhance.N` 与 `-alpha/-beta/-rc` 等分段后缀比较及畸形输入兜底。
- [x] 将 `R.array.update_metadata`（`app/src/main/res/values/arrays.xml`）及 `feedauthor/update.json` 指向 `Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced`，加固 `AppUpdater.kt` 与 `UpdateDialog.kt` 下载更新逻辑（commit `d140cd4`）。
- [x] **验收**：新增 `AppHelperVersionTest`（3 用例），单测累计 `25 / 25` PASS。

---

### Phase 6：视频编码思想动图时序超分引擎与 64 MiB 容器适配（`v2.0.2.10-enhance.3` / 状态：`done`）

**目标**：大幅降低动图帧间冗余 NPU 推理次数与编码耗时，解决高清动图容器 `> 10 MiB` 误降采样问题。

- [x] 新增 `TemporalFrameAnalyzer.kt`、`NativeAnimBridge.kt`、`AnimatedPageUpscaler.kt`、`app/src/main/cpp/sr_anim.cpp` 及 `sr_tile.cpp` 局部融合路径，实现：
  - 格式自适应 `8×8` 抗抖动块差分（GIF `2×2` Quad 均值去 Bayer 抖动 + 像素峰值/透明边缘触发）与无漂移 `anchorSrc`；
  - `ReferenceFrameRing`（`≤ 48 MiB`, `K ≤ 4` 黄金 + 近期参考环）与 64-bit 帧签名快速去重/姿态复用；
  - 全局整数平移估计（GME）、跨缝单块动态 `ROI`（`SingleTileRoi`）与 2D 单位分解局部网格融合（`PartialGridTiles`）；
  - 为 `libwebp`、`sr_tile.cpp`、`sr_anim.cpp` 启用 `-O3` 编译，持久复用 `WebPPicture` 仅对脏区域 Swizzle 编码。
- [x] 分离动图容器阈值 `ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES = 64 MiB` 与静态图 `10 MiB`，打通 `ArchiveGalleryProvider`、`DirGalleryProvider`、`EhGalleryProvider`、`GalleryProvider` 与 `Image.decodeAnimatedSourceBytes`。
- [x] **验收**：新增 `TemporalAnimatedUpscalerTest` 等用例，单测累计 `38 / 38` PASS（commit `131cf83`）；在骁龙 8 Elite (`SM8750`) 上实测 4 组样张减少 `61.1%–93.9%` NPU 切片调用，PSNR 维持 `40.42–47.63 dB`。

---

### Phase 7：多模型全量内置、Auto 2×–4× 自适应、离线超分区与阅读角标（`v2.0.2.10-enhance.4` / 状态：`done`）

**目标**：实现静/动图模型独立可选、2×–4× 智能自适应倍率、下载页批量离线超分/侧边栏超分区及阅读器角标。

- [x] **工具链 QNN 6D 修复与全 12 模型打包**：在 `tools/export_sr_onnx/export_sr_2x.py` 实现 `rewrite_6d_pixel_unshuffle_to_conv`（6D `PixelUnshuffle` → 等价 4D 跨步卷积，`max_abs_diff = 0.000e+00`）与 `MAX_QNN_TENSOR_RANK = 5` 校验（根治 QNN 6007 报错）；导出 7 大家族共 12 个 `.onnx`（`AnimeVideo v3` 2×/3×/4×、`Real-CUGAN Conservative` 2×/3×/4×、`APISR RRDB` 2×/4×、`Real-ESRGAN Anime 6B` 4×、`AnimeJaNai Compact / UltraCompact / SuperUltraCompact` 2×）并更新 `manifest.json` (`schemaVersion: 2`) 与 `THIRD_PARTY_NOTICES.md`。
- [x] **双模型与多倍率执行计划**：扩展 `Settings.java`、`EnhanceConfig.kt`（`scaleMode = "auto" / "2" / "3" / "4"`、`modelId`、`animatedModelId`、`showReaderBadge*`）、`EnhanceModelRegistry.resolveExecutionPlan`（`SinglePass` 重采样 + `TwoPass2x` 级联）与 `normalizeFamilyOrModelId`；`OrtQnnUpscaler` 扩展 2-Slot LRU 会话缓存；`EnhanceDiskCache` 升级为 `v2|...|s={scale}`。
- [x] **离线批量超分与超分区 (`ehviewer_enhanced/`)**：新增 `OfflineEnhanceRecord.kt`、`OfflineEnhanceManager.kt`、`OfflineEnhanceService.kt`、`OfflineEnhanceScene.kt`、`OfflineEnhanceAdapter.kt`，集成至下载页多选 `DownloadBatchActions.kt` 与侧边栏 `@id/nav_enhanced`；`DirGalleryProvider` 解析 `enhance_meta.json` 走 `notifyPreEnhancedPageSucceed` 零重算直读。
- [x] **阅读器角标与设置重构**：在 `activity_gallery.xml`、`GalleryActivity.java`、`dialog_gallery_menu.xml`、`ReadFragment.java` 添加 `@id/enhance_badge`、双模型与倍率控制项。
- [x] **验收**：单测累计 `51 / 51` PASS（commit `20d7953`）；骁龙 8 Elite (`SM8750`) 上验证 `apisr_rrdb_x2` QNN_HTP 零 6007 报错、离线超分区直读零重算及隔离删除。

---

### Phase 8：离线超分真暂停断点续跑与超分区多选对齐下载页（`v2.0.2.10-enhance.5` / 状态：`done`）

**目标**：修复暂停即清空已完成页的问题，对齐下载页多选操作体验，支持未完成任务已生成页预览。

- [x] 重构 `OfflineEnhanceRecord.kt` 与 `OfflineEnhanceManager.kt`：引入可恢复 `PAUSED` 状态并自动兼容旧记录 `CANCELLED` 及异常遗留 `RUNNING / QUEUED` 状态恢复为 `PAUSED`；`OfflineEnhanceService.executeCheckpointedPageLoop` 每页原子写入输出、`enhance_meta.json` 与 `.thumb`，继续时跳过已完成非空页不重复计算。
- [x] 改造 `OfflineEnhanceScene.kt`、`OfflineEnhanceAdapter.kt`、`DownloadBatchActions.kt`：支持已生成 `>= 1` 页即单击阅读（含暂停/运行/失败态）；引入 `MyEasyRecyclerView` 长按多选与 `FabLayout`（全选 / 继续 / 暂停 / 隔离删除）；批量进度弹窗负按钮改为「暂停」。
- [x] **验收**：新增断点续跑与状态迁移单测，全部 `12` 套件 / `54 / 54` 用例 PASS（commit `cba15fc`）；在骁龙 8 Elite (`SM8750`) 实测 8 页画廊 `4/8` 暂停、直读预览 `1/4`、续跑至 `8/8` 及隔离删除不伤原图通过。

---

### Phase 9：高倍超分动图无撕裂播放与编码优化（`v2.0.2.10-enhance.6` / 状态：`done`）

**目标**：彻底解决 480p 动图超分 4×（`1920×2560`）后播放画面撕裂与卡顿掉帧。

- [x] **P0（单纹理 `TILE_FULL` + 脏行带 `glTexSubImage2D`）**：在 `GLES20Canvas` 与 `ImageTexture` 探测 `GL_MAX_TEXTURE_SIZE`，对 `hasNativeAnimPlayer()` 动图启用无边框整图单纹理 `TILE_FULL = 2`（回收直接 `super.recycle()` 不入池），并在 `sr_anim.cpp` `nativeAnimPlayerUploadGl` 按前后帧连续变化行区间 `[dirtyY0, dirtyY1)` 执行 `glTexSubImage2D` 局部上传与跳帧并集合并。
- [x] **P1（Native `-O3` 双缓冲 `AnimPlayerCtx` + 精确 PTS 调度）**：在 `sr_anim.cpp` 与 `NativeAnimBridge.kt` 抽出共享 `RawAnimStreamState`（`MODE_rgbA` 预乘 + 容器不透明判定）并实现无锁后台预解码 + `<1 µs` 互斥切换的 `AnimPlayerCtx`；在 `Image.kt`、`ImageWrapper.java` 与 `ImageTexture.AnimateRunnable.doRun()` 接入原生播放器与绝对 PTS 调度；兜底 `Drawable` 路径通过 `prepareFrameForRender()` 收敛为每脏帧绘制一次且默认间隔调整为 `33 ms`。
- [x] **P2（`libwebp` GOP 收紧与不透明编码优化）**：`>= 1920×1080` 输出设 `kmin = 7, kmax = 12`（其余 `9 / 17`），无透明帧自动关闭 `alpha_compression`。（**2026-12-04 回退**：`WebPAnimEncoder` 会为不透明源的混合子帧自生成 alpha，关闭压缩会写入原始 ALPH，产物膨胀约 15 倍，现改为恒开启，见 [`DESIGN_ANIM_4X_QUALITY_PERF.md`](DESIGN_ANIM_4X_QUALITY_PERF.md) §2.4 / P0-0。）
- [x] **验收**：在 `ImageLifecycleTest.kt` 新增 `InMemoryAnimPlayerSession`、`TILE_FULL` 单纹理与 `prepareFrameForRender()` 3 项回归测试，`12` 套件 / `57 / 57` 用例 `--rerun-tasks` 全部通过（commit `bcfe801`）；因骁龙 8 Elite 开发机暂不在本机，于骁龙 8 Gen 3 (`HONOR DNP-AN00 / SM8650`, `AX2CUT5513013693`) 实测 `480×640 → 1920×2560`（4×）通过：全幅测试 20.00 fps 零丢帧（`avgUploadUs = 2.18 ms`）、局部 ROI 仅上传 `29.1%` 脏行（`avgUploadUs = 2.09 ms`）、`dumpsys gfxinfo` 零卡顿（`0` Janky / `0` Missed Vsync / `0` 崩溃 / `0` GL 错误）；Release APK 全部 24 个 `arm64-v8a` `.so` 均满足 16KB 页对齐（`PT_LOAD >= 0x4000`）。

---

### Phase 10：取消动图高帧数限制与 GIF `O(1)` 流式解码（`v2.0.2.10-enhance.7` / 状态：`done`）

**目标**：移除高帧数动图超分跳过上限，并将 GIF 解码从全量预分配重构成 `O(1)` 帧内存逐帧流式解码，保证长帧动图在 4× 超分与播放期间不卡顿、不 OOM。

- [x] **取消高帧数/累计像素跳过阈值**：在 `EnhanceConfig.kt`（`ImageSizeGuard`）移除 `MAX_ANIMATED_FRAMES = 180` 与 `MAX_ANIMATED_TOTAL_OUTPUT_PIXELS = 240_000_000L` 限制，保留单帧 `16,777,216` 像素 / `8192 px` 防 OOM 硬边界与 `64 MiB` 容器流限额。
- [x] **GIF `O(1)` 流式解码重构**：在 `sr_anim.cpp` 使用 `probeGifStreamMetadata`、`reopenGifStream` 与 `decodeNextGifFrameStreaming`（基于 `DGifGetRecordType` / `DGifGetLine` 逐帧读取并合成当前画布），替代 `DGifSlurp` 全帧驻留；`NativeAnimBridge.kt` 同步新增惰性 `LazySyntheticGifDecoderSession` 测试回退。
- [x] **文档与交接手册同步**：补全项目交接文档 `.agents/docs/HANDOFF.md`，同步 `.agents/docs/{ARCHITECTURE.md,DESIGN_IMAGE_ENHANCE_2X.md,IMPLEMENTATION_PLAN.md}` 与 `AGENTS.md`。
- [x] **验收**：扩展 `ImageSizeGuardTest.kt` 与 `AnimatedPageUpscalerTest.kt`，`12` 套件 / `58 / 58` JVM 单测通过；在骁龙 8 Elite (`HONOR PTP-AN70 / SM8750`, `A4LQ025820000030`) 实测 `240` 帧 GIF（`123.8 MB`）与 `200` 帧 WebP（`78.4 MB`）`480×640 → 1920×2560`（4× `TwoPass2x`, `QNN_HTP`）全量超分及循环缩放播放，稳态 `25 fps` 零丢帧、局部脏行上传 `24.9%`、`dumpsys gfxinfo` `0 (0.00%)` Janky、`0` 崩溃、`0` GL 错误。

---

### Phase 11：4× 动图画质去涂抹、时序块掩膜防闪烁与异步 Mux 编解码提速（`v2.0.2.10-enhance.8` / 状态：`done`）

**目标**：解决 4× 动图 `TwoPass2x` 涂抹油画感、帧间静止细节闪烁、200+ MB ALPH 体积膨胀以及编码/回放解码串行阻塞问题（详见 [`DESIGN_ANIM_4X_QUALITY_PERF.md`](DESIGN_ANIM_4X_QUALITY_PERF.md)）。

- [x] **膨胀块掩膜写回（`WriteMask`）与 `TilePlan` 重叠上限放宽**：`TemporalFrameAnalyzer` 按模型家族感受野半径生成膨胀 `d=2/3` 块的块中心双线性写回掩膜 `M`（全画幅 Tile 推理保留完整邻域上下文，仅收窄写回范围，`>=70%` 切镜自动回退不掩膜），`TilePlan` 重叠上限由 `tileSize/6` 放宽至 `tileSize/4`，`sr_tile.cpp` 全部融合入口支持 `BlockMaskSampler` 零开销快速路径。
- [x] **`TwoPass2x` 虚拟分块增量推理 + 抗涂抹流水线（仅限 `TwoPass2x`，原生 4× 保持直出）**：`OrtQnnUpscaler` 实现 `upscalePlanInto` 与 `runTwoPassPlanIntoWithApi24Engine`（`SingleTileRoi` 2 次浮点直传 + `nativeExtractSubTilePlanarBlurred`；局部网格按需 Pass 1 + 复用 `cascadeMidBitmap` + `nativeBlurBitmapRegion(σ=0.9)` + 虚拟 `128×128` Pass 2 + `nativeApplyTwoPassPostRegion` 可分离双三次平坦区融合 `γ=0.5` 与单通道 Luma 对称折叠 ARM64 NEON USM `a=1.5, σ=2.0` + `(2s+1)` 邻域极值防振铃钳制）。
- [x] **双槽异步 `WebPMux` 直接子帧编码 + `WebPDemux` 零中转双缓冲直解 + `v3|` 缓存升版**：`sr_anim.cpp` 以双槽 C++ 工作线程直接编码 16px 宏块对齐 `DISPOSE_NONE + NO_BLEND` 子帧（不透明源零 `ALPH` 块，`encodeWaitMs` 降至 `80–125 ms`）；`AnimPlayerCtx` 对 `DISPOSE_NONE + NO_BLEND` WebP 跳过 `WebPAnimDecoder` 直解入双缓冲（立省 `43.2 MB` 内存）并提升 `ImageTexture$AnimateTask` 至 `THREAD_PRIORITY_DISPLAY`；`EnhanceDiskCache` 缓存键升至 `v3|`。
- [x] **验收**：新增 `WriteMask`、`TwoPass2x` 时序复用与 `TilePlan` `tileSize/4` 单测，JVM 单测全绿，`libehviewer.so` 全部 `PT_LOAD` 保持 `0x4000`（16KB 对齐）；在骁龙 8 Elite (`SM8750`, `A4LQ025820000030`) 实测 `00000178.webp`（41 帧 4×：默认 UC 体积 `212.4 MB → 10.66 MB`、静止区闪烁 `0.000`、发丝细节锐利无涂抹；`animevideo_v3` 4× 耗时 `10.60 s → 6.50 s`）与 `001.gif`（24 帧 4×：默认 UC 耗时 `7.49 s → 2.60 s` 提速 **2.88×**，`animevideo_v3` `2.85 s → 1.82 s`）全部通过。

---

### Phase 12：M3 原生 FP16/FP32 双栈 I/O、VTCM 感知分块与 CPU/NPU 双缓冲流水线（状态：`done`）

**目标**：实施 [`DESIGN_ANIM_4X_QUALITY_PERF.md`](DESIGN_ANIM_4X_QUALITY_PERF.md) M3 里程碑，在不牺牲画质与外部 SAF FP32 `.onnx` 兼容性的前提下，压缩内置模型包体积并将高分辨率动图超分吞吐推进至 `00000178.webp <= 5.5 s`。

- [x] **12 款内置模型原生 FP16 重导出与 VTCM 感知 4× 分块**：扩展 `export_sr_2x.py`（`--fp16`、`rewrite_6d_pixel_unshuffle_to_conv` 自适应 `float16/float32` 权重、ORT CPU vs FP32 PyTorch 数值校验）与 `prepare_builtin_models.py`；`realcugan_conservative_x4` / `apisr_rrdb_x4` / `realesrgan_anime_6b_x4` 升至 `tileSize=192, overlap=16`，平铺卷积 `realesr_animevideov3_x4` 保持 `tileSize=128, overlap=12` 以 100% 驻留 Hexagon v79 `8 MB` VTCM；内置模型总体积由 `~78.0 MiB` 降至 `38.99 MiB`。
- [x] **FP16/FP32 动态双栈 I/O 与 ARM64 NEON 加速**：`EnhanceModelRegistry.validateTensorContract` 同时支持 `FLOAT` 与 `FLOAT16`；`Api24OrtSessionHolder` 动态绑定 `OnnxJavaType.FLOAT16 / FLOAT`；`sr_tile.cpp` 实现 `vld4_u8` + `vcvt_f16_f32` / `vcvt_f32_f16` 零拷贝 Direct `ByteBuffer` 半精度读写（保留 FP32 重叠条带累加精度）。
- [x] **CPU/NPU 双缓冲乒乓流水线 + 双线程保序异步编码 + 快速精确 GME**：`NativeTileBridge.Workspace` 引入 2-Slot `BufferSlot`，`OrtQnnUpscaler.runTileGridPipeline`（配合 `EhEnhanceWorker` 与 `EhEnhanceNpuPipe` 双 `THREAD_PRIORITY_DISPLAY`）并行重叠 NPU 推理与 CPU 提取/融合；`sr_anim.cpp` 升级 2 工作线程按 `seq` 保序提交 `WebPMux`、ARM64 NEON `RGBA→ARGB` 向量化及 `nativeEstimateGlobalMotion` 亮度预计算 + `bestSad` 提前截断。
- [x] **验收**：`60 / 60` JVM 单测通过，Debug APK 体积降至 `128.35 MiB`，全部 18 个 AArch64 `.so` 16KB 页对齐（`0x4000`）；在骁龙 8 Elite (`SM8750`, `A4LQ025820000030`) 实测 `00000178.webp` `realesr_animevideov3_x4` 热缓存端到端耗时 **`5,238 ms`**（较基线提速 **2.02×**，达标 `<= 5.5 s`）、`001.gif` **`1,245 ms`**（提速 **2.29×**）、`realcugan_conservative_x4` 192-Tile 静态图 **`200 ms`**、`apisr_rrdb_x2` FP16 4D-Conv **`201 ms`**（零 `6007` 报错），与 M2 产物像素均差 `< 0.5 px` 且 `ALPH = 0`。
