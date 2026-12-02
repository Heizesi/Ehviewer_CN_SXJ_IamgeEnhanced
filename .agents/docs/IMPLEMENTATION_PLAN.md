# 2× NPU 图像增强功能分阶段实施计划

本文档跟踪 `DESIGN_IMAGE_ENHANCE_2X.md`（v1.2）的落地步骤、交付物与已锁定决策。每个阶段完成后须更新状态，并保持主分支随时可编译。

---

## 已确认的设计决策（2026-12-02 锁定）

1. **APK ABI 范围**：**仅构建 `arm64-v8a`**（将 `app/build.gradle` 的 `ndk.abiFilters` 收敛为 `"arm64-v8a"`，适配骁龙 8 Elite 及现代 64 位 Android 设备，QNN 打包最干净且包体最小）。
2. **默认内置模型组合**：APK 内置 2 个精选轻量 2× 模型（`realesr-animevideov3-x2` 约 2.5MB + `2x-AnimeJaNai Compact` 约 2.5MB），同时支持从手机本地 SAF 导入任意满足契约的标准 2× `.onnx`（体积上限 `100 MB`）。
3. **默认高清原图策略**：默认不做分辨率跳过（全部未降采样的静态图按固定 2× 执行，受硬性 `min(64 MB, mImageCache.maxSize() / 2)` 与单边 `8192 px` 防 OOM 上限保护），同时在设置页提供可选的 `短边 ≥ 1080px / 1440px 自动跳过` 省电档位。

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
