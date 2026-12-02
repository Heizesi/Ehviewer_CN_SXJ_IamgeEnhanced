# Phase 2 阶段开发报告：阅读器管线集成与 GL 原地热替换

> **交付日期**：2026-12-02  
> **阶段状态**：已完成并通过 Phase 2 全部自动化验证（`com.hippo.ehviewer.enhance.*` + `ReaderEnhanceIntegrationTest` 共 `18 / 18` 用例 PASS + Debug APK 编译打包通过 + Phase 1 & 2 改动文件 Lint `0` 新增 Error / Warning）

---

## 1. 本阶段新增与修改文件清单

| 类型 | 文件路径 | 说明 |
| :--- | :--- | :--- |
| 解码生命周期 | [`app/src/main/java/com/hippo/lib/image/Image.kt`](../../app/src/main/java/com/hippo/lib/image/Image.kt) | 修复 `isRecycled` 动态 getter、`release()` 条件写反、`onRelease` 同名遮蔽；新增 `wasDownsampled`、`BitmapAccessor` / `withSoftwareBitmap` 与 `screenWidth/Height == 0` 防护 |
| 图像元数据 | [`app/src/main/java/com/hippo/lib/glview/image/ImageWrapper.java`](../../app/src/main/java/com/hippo/lib/glview/image/ImageWrapper.java) | 新增 `mEnhancedModelId` / `isEnhanced()` / `wasDownsampled()` / `withSoftwareBitmap()` |
| GL 纹理上传 | [`app/src/main/java/com/hippo/lib/glview/image/ImageTexture.java`](../../app/src/main/java/com/hippo/lib/glview/image/ImageTexture.java) | 为 `recycle()` 补充 `mRecycled` 原子幂等守卫；扩展 `Uploader.UploadCallback`（`onTextureReady` / `onTextureCancelled`）与 `removeTexture` / `clear()` 取消通知 |
| GL 视图替换 | [`app/src/main/java/com/hippo/lib/glgallery/ImageView.java`](../../app/src/main/java/com/hippo/lib/glgallery/ImageView.java) | 将 `SCALE_MIN` 放宽至 `0.02f`；实现 `replaceImageTextureInPlace()` 原地无缝替换（保持 `mDst`、不中断首帧淡入、同宽高比跳过 `requestLayout`） |
| 页面宿主 | [`app/src/main/java/com/hippo/lib/glgallery/GalleryPageView.java`](../../app/src/main/java/com/hippo/lib/glgallery/GalleryPageView.java) | 托管 `mPendingEnhancedTexture` 与 `mPendingUploader`，解绑时自动取消/回收，提供 `replaceImageInPlace()` |
| 布局同步 | [`app/src/main/java/com/hippo/lib/glgallery/GalleryView.java`](../../app/src/main/java/com/hippo/lib/glgallery/GalleryView.java) | 新增 `onPageTextureReplaced()` 与 `collectBoundPageIndices()` 抽象钩子及转发入口 |
| 翻页布局 | [`app/src/main/java/com/hippo/lib/glgallery/PagerLayoutManager.java`](../../app/src/main/java/com/hippo/lib/glgallery/PagerLayoutManager.java) | 热替换同步折算 `mScaleValue` 与运行中 `SmoothScaler`；实现 `collectBoundPageIndices()` |
| 条漫布局 | [`app/src/main/java/com/hippo/lib/glgallery/ScrollLayoutManager.java`](../../app/src/main/java/com/hippo/lib/glgallery/ScrollLayoutManager.java) | 实现 `collectBoundPageIndices()`（优先屏内可见切条） |
| 适配器联动 | [`app/src/main/java/com/hippo/lib/glgallery/SimpleAdapter.java`](../../app/src/main/java/com/hippo/lib/glgallery/SimpleAdapter.java) | 新增 `onPageEnhanced`（先后台上传完再原地替换）、`onRefreshBoundPages` 与静默重拉防闪屏守卫 |
| 统一阅读源 | [`app/src/main/java/com/hippo/lib/glgallery/GalleryProvider.java`](../../app/src/main/java/com/hippo/lib/glgallery/GalleryProvider.java) | 统一拦截在线/目录/压缩包阅读；实现 `mOriginCache`（16–24 MB）、动态 `ImageCache` 上限、`NotifyTask` 引用计数保护、`cancelRequest`/`stop`/`onEnhanceConfigChanged` |
| 引擎门面 | [`app/src/main/java/com/hippo/ehviewer/enhance/ImageEnhanceManager.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/ImageEnhanceManager.kt) | 补充可测构造函数与 `shutdownForTest()` 测试清理钩子 |
| 应用生命周期 | [`app/src/main/java/com/hippo/ehviewer/EhApplication.java`](../../app/src/main/java/com/hippo/ehviewer/EhApplication.java) | 启动预加载模型目录，联动 `onTrimMemory()` 释放空闲 ORT Session |
| 阅读器宿主 | [`app/src/main/java/com/hippo/ehviewer/ui/GalleryActivity.java`](../../app/src/main/java/com/hippo/ehviewer/ui/GalleryActivity.java) | `onCreateView` 初始化 `startPage` 调度优先级、`onUpdateCurrentIndex` 实时追踪、`onResume` 感知配置变更热刷新 |
| 中英文文案 | [`app/src/main/res/values/strings.xml`](../../app/src/main/res/values/strings.xml) / [`app/src/main/res/values-zh-rCN/strings.xml`](../../app/src/main/res/values-zh-rCN/strings.xml) | 新增 `image_enhance_compiling_toast` 首次在线编译轻量提示文案 |
| 测试配置 | [`app/build.gradle`](../../app/build.gradle) | 单测 `testOptions` 补充 JDK 21 `--add-opens` 并更新 `testImplementation` 至 `robolectric:4.14.1` + `backport-util-concurrent:3.1`（不影响生产 APK 依赖） |
| 单测 1 | [`app/src/test/java/com/hippo/ehviewer/enhance/ImageLifecycleTest.kt`](../../app/src/test/java/com/hippo/ehviewer/enhance/ImageLifecycleTest.kt) | Robolectric 验证 `Image.kt` 动态回收、计数归零、`onRelease` 回调、`withSoftwareBitmap` 与 `ImageTexture.recycle` / `Uploader.clear` |
| 单测 2 | [`app/src/test/java/com/hippo/lib/glgallery/ReaderEnhanceIntegrationTest.kt`](../../app/src/test/java/com/hippo/lib/glgallery/ReaderEnhanceIntegrationTest.kt) | Robolectric 验证 `ImageView.replaceImageTextureInPlace`（1×↔2× `mDst` 不变与 `SCALE_MIN=0.02f`）与 `GalleryProvider` `mOriginCache` 零重放大回切及 `stop()` 清理 |

---

## 2. 关键工程设计与风险排查结论

1. **`Image.kt` 缺陷根除与读写线程隔离**：
   - 将 `mObtainedDrawable` 标记为 `@Volatile`，使 `isRecycled`（`mObtainedDrawable == null`）保持无锁精确语义，避免推理线程执行 `withSoftwareBitmap` 期间阻塞 UI/GL 线程读取 `isRecycled`；同时 `recycle()` 与 `withSoftwareBitmap()` 共用 `@Synchronized` 互斥，且外部持 `origWrapper.obtain()` 保护，杜绝异步超分期间发生 `Bitmap.recycle()` 崩溃。
   - 修复 `release()` 中 `mReferences <= 0 && !isRecycled` 反条件与构造回调 `onRelease` 同名遮蔽 Bug。
2. **GL 原地热替换零闪烁与防泄漏时序**：
   - `SimpleAdapter.onPageEnhanced` 先创建 `ImageTexture` 并通过 `GalleryPageView.setPendingEnhancedTexture` 挂入 `ImageTexture.Uploader` 分帧上传；待 `UploadCallback.onTextureReady` 在 GL 线程触发后再校验页码与挂起句柄一致并调用 `replaceImageInPlace`，最后回收旧纹理，避免半截上传白块闪烁。
   - 若用户快速翻页或退出阅读器（`unbindImage` / `Uploader.clear()`），`UploadCallback.onTextureCancelled` 与 `ImageTexture.recycle()` 的原子幂等守卫保证 `mTiles` 与 `ImageWrapper` 引用必定释放且绝不二次入池。
   - `ImageView.replaceImageTextureInPlace` 保持 `mDst` 不变、不打断首帧 `mAlphaAnimation`、同宽高比免 `requestLayout()`，并联动折算 `PagerLayoutManager.mScaleValue` 与 `SmoothScaler`，同时放宽 `SCALE_MIN` 至 `0.02f`。
3. **统一 `GalleryProvider` 拦截与严格引用计数安全**：
   - 任何存入 `mImageCache` 或 `mOriginCache` 的逻辑均先 `wrapper.obtain()` 再插入并在 `finally` 中 `release()`，消除 `LruCache.put()` 触发 `trimToSize()` 同步驱逐自杀的隐患；`OriginCache`（16–24 MB）对单张大于上限的图片直接跳过，防止一张大图清空最近数页原图缓存。
   - `NotifyTask`（`TYPE_SUCCEED` / `TYPE_ENHANCED` / `TYPE_REFRESH_BOUND`）通过 `AtomicBoolean mConsumed` 确保无论正常 `onGLIdle` 完成还是 `GalleryProvider.stop()` 提前中止，携带的 `ImageWrapper` 引用均精确释放一次。

---

## 3. 验证记录（均为最后一次代码修改后重跑实测）

- **执行命令**：
  ```powershell
  $env:JAVA_HOME = 'C:\Program Files\Microsoft\jdk-21.0.13.103-hotspot'
  .\gradlew.bat :app:testAppReleaseDebugUnitTest --tests "com.hippo.ehviewer.enhance.*" --tests "com.hippo.lib.glgallery.ReaderEnhanceIntegrationTest" --rerun-tasks :app:assembleAppReleaseDebug :app:lintReportAppReleaseDebug --console=plain
  ```
- **JVM + Robolectric 测试结果（`18 / 18` 通过，`0` 失败 / `0` 跳过）**：
  - `com.hippo.ehviewer.enhance.TilePlanTest`：`tests=3, failures=0, errors=0`
  - `com.hippo.ehviewer.enhance.EnhanceSchedulerTest`：`tests=4, failures=0, errors=0`
  - `com.hippo.ehviewer.enhance.EnhanceModelRegistryTest`：`tests=4, failures=0, errors=0`
  - `com.hippo.ehviewer.enhance.ImageSizeGuardTest`：`tests=3, failures=0, errors=0`
  - `com.hippo.ehviewer.enhance.ImageLifecycleTest`：`tests=2, failures=0, errors=0`
  - `com.hippo.lib.glgallery.ReaderEnhanceIntegrationTest`：`tests=2, failures=0, errors=0`
- **APK 与 Android Lint 审计**：
  - 产物：[`app/build/outputs/apk/appRelease/debug/app-appRelease-debug.apk`](../../app/build/outputs/apk/appRelease/debug/app-appRelease-debug.apk)（`97,595,126` bytes）。
  - `lintReportAppReleaseDebug`：`Lint found 7 errors, 920 warnings and 2 hints`，与 Phase 1 末完全一致（新增/修改文件 **`0` 新增 Error / Warning**）。

> **验证边界说明**：本阶段完成核心阅读器/GL 管线集成与 JVM/Robolectric 单元与集成测试验证；全局设置页开关、模型切换/SAF 导入 UI 与阅读器快捷弹窗将在 **Phase 3** 实现，骁龙 8 Elite 真机端到端流畅度、画质与 NPU 性能实测将在 **Phase 4** 进行。
