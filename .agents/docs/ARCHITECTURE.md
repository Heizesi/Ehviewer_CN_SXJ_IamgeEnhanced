# EhViewer 阅读器既有架构与源码地图

本文档基于当前仓库（分支 `BiLi_PC_Gamer`，基线版本 `2.0.2.10-enhance.7` / `versionCode 118`）源码核查整理，供后续 Agent 会话快速定位阅读、端侧超分、离线批处理、设置、更新与原生层入口。

---

## 1. 整体技术栈与构建配置

| 项目 | 当前配置（事实来源） |
| :--- | :--- |
| 构建插件 | AGP `9.5.2`，Kotlin `2.2.10`，Java `21`（`build.gradle`、`app/build.gradle`） |
| SDK 版本 | `compileSdk 35`、`minSdkVersion 23`、`targetSdkVersion 30` |
| 包名 / Flavor | `namespace = com.hippo.ehviewer`，`applicationId = com.xjs.ehviewer.enhanced`（Debug 后缀 `.debug`，与上游 `com.xjs.ehviewer` 同机并存），有效 flavor `appRelease` |
| ABI 与 Native 打包 | `ndk.abiFilters "arm64-v8a"`；`packaging.jniLibs.useLegacyPackaging = true`（确保 FastRPC 可读 `nativeLibraryDir` 下的 `.so`），并排除不使用的 `libQnnDsp*.so` |
| AI 推理运行时 | `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0` + `com.qualcomm.qti:qnn-runtime:2.42.0`（Manifest 移除 `ai.onnxruntime.TelemetryInitializer` 并加 `<uses-sdk tools:overrideLibrary="ai.onnxruntime" />`） |
| Native 构建 | CMake（`app/src/main/cpp/CMakeLists.txt`）构建 `libehviewer.so`（集成 `image.c`、`sr_tile.cpp`、`sr_anim.cpp`、`-O3` 编译 `libwebp`/`gif`）及 `jni/image/CMakeLists.txt` 构建 `libimage.so`，全量 ARM64 ELF `.so` 满足 `-Wl,-z,max-page-size=16384`（`0x4000` 16KB 页对齐） |
| 内存策略 | `AndroidManifest.xml` 开启 `android:largeHeap="true"` 与 `android:hardwareAccelerated="true"`；`noCompress += 'onnx'` |

---

## 2. 阅读器、端侧超分与离线批处理全链路数据流

```mermaid
flowchart LR
    subgraph Sources["三种阅读数据源"]
        EH["EhGalleryProvider\n(SpiderQueen + SpiderDen)"]
        DIR["DirGalleryProvider\n(本地文件夹 / enhance_meta.json 零重算直读)"]
        ARC["ArchiveGalleryProvider\n(7z/zip/rar 压缩包 / 动图字节流)"]
    end

    DEC["Image.kt\n静图软件 Bitmap / 动图 Native AnimPlayerSession\n(容器上限 64 MiB vs 静图 10 MiB)"]
    GP["GalleryProvider\nnotifyPageSucceed / notifyPreEnhancedPageSucceed\nmImageCache + mOriginCache + EnhanceDiskCache (v2)"]
    MGR["ImageEnhanceManager / EnhanceScheduler\nOrtQnnUpscaler (2-Slot LRU, QNN_HTP->GPU->CPU)\nAnimatedPageUpscaler + TemporalFrameAnalyzer"]
    SA["SimpleAdapter / GalleryPageView\nonPageEnhanced + mPendingEnhancedTexture"]
    ITEX["ImageTexture\n静图 512/256 Tile\n原生动图 TILE_FULL 单纹理 + 精确 PTS 调度"]
    IV["GalleryPageView / ImageView\nreplaceImageTextureInPlace + @id/enhance_badge"]
    GL["Native GL 上传\nsr_anim.cpp nativeAnimPlayerUploadGl ([dirtyY0,dirtyY1) glTexSubImage2D)\nimage.c nativeTexImage (Tile 上传)"]

    EH --> DEC
    DIR -->|普通图| DEC
    DIR -->|含 enhance_meta.json| GP
    ARC --> DEC
    DEC --> GP
    GP -->|1. 原图先显| SA
    GP -->|2. 后台 NPU 超分 / 向后预超分| MGR
    MGR -->|3. 热替换结果| GP
    GP -->|onPageEnhanced| SA
    SA --> ITEX
    ITEX --> GL
    SA --> IV
```

### 关键源码位置与职责

1. **阅读器宿主：`app/src/main/java/com/hippo/ehviewer/ui/GalleryActivity.java`**
   - 根据 Intent Action 构造三种 `GalleryProvider2`：`ACTION_EH` → `EhGalleryProvider`、`ACTION_DIR` → `DirGalleryProvider`、`Intent.ACTION_VIEW` → `ArchiveGalleryProvider`。
   - **生命周期与调度同步**：`onCreateView` 拿到 `startPage` 后立即调用 `ImageEnhanceManager.initStartPage(...)`，`onUpdateCurrentIndex(index)` 实时更新调度优先队列；`onResume` 感知配置变化热刷新（`readingFullscreen` 引发 `recreate()` 时跳过旧实例冗余刷新）。
   - **右上角超分角标与快捷菜单**：布局 `app/src/main/res/layout/activity_gallery.xml` 内置 `@id/enhance_badge`（依据 `Settings` 显示倍率与可选模型名称）；点击中上区唤出 `GalleryMenuHelper`（`dialog_gallery_menu.xml`），可独立开关增强、选择 `auto / 2× / 3× / 4×` 倍率、分别切换**静态图模型**与**动图模型**、开关角标与角标模型名。
   - **长按菜单**：`showPageDialog(int page)` 提供刷新、分享、保存等，刷新触发 `removeCache` + `forceRequest`。

2. **统一页面提供、双缓存与增强拦截点：`app/src/main/java/com/hippo/lib/glgallery/GalleryProvider.java`**
   - **统一汇流与热替换**：覆盖三种数据源，统一由 `notifyPageSucceed(int index, Image image)` 派发；离线超分区预超分产物走 `notifyPreEnhancedPageSucceed(index, image, modelId, scale)`，跳过 `maybeScheduleEnhance` 直接展示并显示角标。
   - **双内存缓存**：
     - `mImageCache`（LRU）：开启增强时动态扩展至 `clamp(totalMem / 16, 48MB, min(appMax / 4, 256MB))`；仍过滤动图（`!value.getAnimated()`）以避免巨型动图驻留 LRU，回收时 `entryRemoved` 调用 `release()`。
     - `mOriginCache`（旁路缓存，`16~24 MB` LRU）：保留近期非降采样静态原图 `ImageWrapper`，供阅读内切模型 A → B 或关开关零等待回切并防止 2× 叠加 4×（动画通过 `mDisplayedPages` 状态追踪实现切模型/回切）。
   - **引用计数与并发保护**：投递增强前先 `origWrapper.obtain()` 再入缓存；`NotifyTask`（`TYPE_SUCCEED` / `TYPE_ENHANCED` / `TYPE_REFRESH_BOUND`）入队前 `obtain()`、`onGLIdle` `finally` 或 `stop()` 取消时 `release()`；维护 `mEnhanceGeneration`（切配置/关页即作废旧任务）与向后预超分 `scheduleLookaheadPreEnhance()`（仅读磁盘已有静态与动图原图，结果落盘 `EnhanceDiskCache`，不向 `mImageCache` 塞入视口外大位图或动图对象）。

3. **三大数据源子类**
   - `EhGalleryProvider.java` → `SpiderQueen`（`DECODE_THREAD_NUM = 2`，解码 `Image.decode((FileInputStream) is, false)`，支持 `mPreloadNumber` 网络预载与磁盘预超分回调 `onGalleryDataReady`）。
   - `DirGalleryProvider.java` → 后台读取本地目录；若目录含 `enhance_meta.json`，按页解析 `PageEnhanceMeta` 直接以原分辨率解码静态 WebP（`inScaled = false`）或动图（`Image.decodeAnimatedPreScaled`）并调用 `notifyPreEnhancedPageSucceed`，实现零在线 NPU 重算。
   - `ArchiveGalleryProvider.java` → `A7ZipArchive` 解压解码；对压缩包内 GIF / Animated WebP 通过 `Image.decodeAnimatedSourceBytes(bytes)` 保留原生多帧播放与超分支持。

4. **图像对象与 Native 动图播放器：`app/src/main/java/com/hippo/lib/image/Image.kt`**
   - **生命周期与安全修复（已完成）**：
     - `isRecycled` 已重构为动态计算属性（`mNativeAnimPlayer == null && mObtainedDrawable == null`）；
     - `release()` 修正为 `!isRecycled` 时回收，`onRelease` 回调参数重命名消除同名遮蔽；
     - 新增 `wasDownsampled: Boolean`（记录降采样，避免已降采样超大图浪费 NPU）与 `@Synchronized withSoftwareBitmap(...)` 锁保护。
   - **动静图差异化容器阈值与原生播放器接入**：
     - 动图源容器字节上限放宽至 `ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES = 64 MiB`，静态图保持 `10 MiB`（`MAX_UNSCALED_SOURCE_BYTES`）。
     - 未降采样 GIF / Animated WebP 与 `decodeAnimatedPreScaled(bytes)` 优先通过 `NativeAnimBridge.openAnimPlayer(bytes)` 打开 C++ 双缓冲 `AnimPlayerSession`（失败时自动回退 Android `ImageDecoder` / `AnimatedImageDrawable`）；`Drawable` 兜底路径新增 `prepareFrameForRender()` 使每脏帧仅 `Canvas.draw` 一次并把默认轮询间隔从 `10 ms` 调优至 `33 ms`。

5. **GL 渲染、单纹理直传与原地热替换**
   - `GLES20Canvas.java`：使用预乘混合 `glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)`；构造时查询 `GLES20.GL_MAX_TEXTURE_SIZE` 并同步至 `ImageTexture.updateMaxGlTextureSize(...)`。
   - `ImageTexture.java`：
     - 静态图与未走 Native 播放器的图保持 512×512 (`TILE_LARGE`) / 256×256 (`TILE_SMALL`) 分块切片上传（`UPLOAD_TILE_LIMIT = 4ms`）。
     - `image.hasNativeAnimPlayer()` 且宽高 `<= sMaxGlTextureSize` 时启用无边框整图单纹理 `TILE_FULL = 2`（消除 4× 大动图跨 Tile 交错撕裂；注意 `image.c` `nativeTexImage` 对非 NativeAnim 路径仍有 `width * height > 512 * 512` 拦截，故 `TILE_FULL` 严格限定为 `hasNativeAnimPlayer()`）；`Tile.free()` 对 `TILE_FULL` 直接 `super.recycle()` 不入 Tile 池。
     - `AnimateRunnable.doRun()` 对 Native 播放器执行“预解码下一帧 `prepareNextAnimFrame()` → 基于绝对 PTS 截止时间 sleep → 原位指针交换 `publishAnimFrame()`”；`syncFrame()` 期间调 `prepareFrameForRender()` 保证 `Drawable` 兜底路径多 Tile 共享同一帧快照。
   - `SimpleAdapter.java` / `GalleryPageView.java`：`onPageEnhanced` 托管 `mPendingEnhancedTexture` 完成后台 GL 上传后原地替换；`unbind`/`onDestroy` 自动清理未上传纹理。
   - `ImageView.java` (`com.hippo.lib.glgallery.ImageView`)：`replaceImageTextureInPlace` 保持屏幕区域 `mDst` 不变、按 `oldW / newW` 折算 `mScale` 并同步 `PagerLayoutManager`（`SCALE_MIN = 0.02f`），不重播/打断淡入动画，同宽高比不触发 `requestLayout()`。

6. **端侧超分与原生编解码核心**
   - `app/src/main/java/com/hippo/ehviewer/enhance/`：共 17 个 Kotlin 核心类（`EnhanceConfig`/`ImageSizeGuard`、`EnhanceModelSpec`、`EnhanceModelRegistry`、`OrtQnnUpscaler`、`TilePlan`、`NativeTileBridge`、`NativeAnimBridge`、`QnnRuntimeEnv`、`EnhanceScheduler`、`EnhanceDiskCache`、`AnimatedImageDetector`、`AnimatedPageUpscaler`、`TemporalFrameAnalyzer`、`EnhanceDiagnostics`、`EnhanceBackend`、`EnhanceLog`、`ImageEnhanceManager`）及 `enhance/offline/` 3 个离线批处理类（`OfflineEnhanceRecord`、`OfflineEnhanceManager`、`OfflineEnhanceService`）。
   - `app/src/main/cpp/sr_tile.cpp`：Direct `ByteBuffer` RGBA8888↔NCHW FP32、`32px` 对称双条带线性融合与 `nativeBlendPartialGridTile` / `nativeBlendRoiToBitmap` 2D 单位分解局部网格融合。
   - `app/src/main/cpp/sr_anim.cpp`（`-O3` 编译，复用 `gif/dgif_lib.c` + `libwebp`）：共享 `RawAnimStreamState` 流式解码器、增量区域 `WebPPicture` 编码器（`>=1080p` 收紧 `kmin=7, kmax=12` 及 `alpha_compression` 恒开启——不透明源亦会因混合子帧产生 alpha）、以及零拷贝双缓冲 `AnimPlayerCtx` + `[dirtyY0, dirtyY1)` `glTexSubImage2D` 局部上传与帧率/耗时统计日志（tag `SrAnimBridge`）。

7. **离线批量超分与侧边栏「超分区」**
   - 下载页批处理：`ui/scene/download/part/DownloadBatchActions.kt`（长按多选 `fab_enhance` 发起批处理，弹窗支持配置倍率/模型、「暂停」与后台运行）。
   - 超分区 UI：`ui/scene/enhance/OfflineEnhanceScene.kt`、`OfflineEnhanceAdapter.kt`（导航菜单 `@id/nav_enhanced`，支持单卡暂停/继续、已生成 `>= 1` 页即单击阅读、长按多选 `FabLayout` 全选/继续/暂停/隔离删除 `ehviewer_enhanced/` 产物而不触碰原图）。

8. **应用内版本更新链路**
   - `app/src/main/java/com/hippo/util/AppHelper.kt`（`compareVersion` 支持 `-enhance.N` 等后缀解析）、`updater/AppUpdater.kt`、`ui/dialog/UpdateDialog.kt`、`feedauthor/update.json`、`res/values/arrays.xml`（`R.array.update_metadata` 指向 `Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced`）。

---

## 3. 设置与存储目录地图

- **持久化配置 (`app/src/main/java/com/hippo/ehviewer/Settings.java` & `ReadFragment.java` / `res/xml/read_settings.xml`)**：
  - `image_enhance_enabled`（`boolean`, 默认 `false`）
  - `image_enhance_scale_mode`（`String`: `"auto"` / `"2"` / `"3"` / `"4"`, 默认 `"auto"`）
  - `image_enhance_model_id`（`String`, 默认 `"animevideo_v3"`）
  - `image_enhance_anim_model_id`（`String`, 默认 `"animejanai_ultracompact"`）
  - `image_enhance_show_badge`（`boolean`, 默认 `true`）
  - `image_enhance_show_badge_model`（`boolean`, 默认 `false`）
  - `image_enhance_perf_mode`（`String`: `"burst"` / `"balanced"`, 默认 `"burst"`）
  - `image_enhance_skip_high_res_threshold`（`String` via `getIntFromStr`/`putIntToStr`: `"0"` / `"1080"` / `"1440"`, 默认 `"0"`）
  - `image_enhance_preload_count`（`String` via `getIntFromStr`/`putIntToStr`: `0..50`, 默认 `"5"`）
- **应用目录**：
  - `context.filesDir/enhance_models/{builtin,custom}/`：按需解压的内置 `.onnx` 模型、SAF 导入外部 `.onnx` 及 `custom_models.json`。
  - `context.noBackupFilesDir/enhance_qnn_cache/`：端侧 QNN HTP 在线编译 `EPContext` 缓存（`{cacheKey}_ctx.onnx` + 外部 `.bin`）。
  - `context.cacheDir/image_enhance/`：`EnhanceDiskCache` 磁盘缓存（Key `v2|{galleryKey}|p={index}|m={modelId}|s={scale}`，容量 `clamp(readCacheSize * 2, 320 MB, 1024 MB)`）。
  - `context.filesDir/offline_enhance/index.json`：离线批量超分持久化队列与任务状态索引。
  - `<DownloadLocation>/ehviewer_enhanced/<gid>_<sanitizedTitle>/`：离线超分隔离产物（`%08d.webp`、`.thumb`、`enhance_meta.json`），与原始下载目录完全隔离。
