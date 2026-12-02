# EhViewer 阅读器既有架构与源码地图

本文档基于对当前仓库（分支 `BiLi_PC_Gamer`，版本 `2.0.2.10`）源码的逐行核查整理，供后续 Agent 会话快速定位阅读、解码、渲染、设置与原生层入口。

---

## 1. 整体技术栈与构建配置

| 项目 | 当前配置（事实来源） |
| :--- | :--- |
| 构建插件 | AGP `9.5.2`，Kotlin `2.2.10`，Java `21`（`build.gradle`、`app/build.gradle`） |
| SDK 版本 | `compileSdk 35`、`minSdkVersion 23`、`targetSdkVersion 30` |
| 包名 / Flavor | `namespace = com.hippo.ehviewer`，`applicationId = com.xjs.ehviewer`，单一有效 flavor `appRelease` |
| ABI 配置 | `abiFilters "armeabi-v7a", "arm64-v8a", "x86", "x86_64"`（`app/build.gradle:41`） |
| Native 构建 | CMake (`app/src/main/cpp/CMakeLists.txt`)，主库 `libehviewer.so`，已启用 `-Wl,-z,max-page-size=16384` |
| 内存策略 | `AndroidManifest.xml` 已开启 `android:largeHeap="true"` 与 `android:hardwareAccelerated="true"` |

---

## 2. 阅读器图像全链路数据流

```mermaid
flowchart LR
    subgraph Sources["三种阅读数据源"]
        EH["EhGalleryProvider\n(SpiderQueen + SpiderDen)"]
        DIR["DirGalleryProvider\n(本地文件夹)"]
        ARC["ArchiveGalleryProvider\n(7z/zip/rar 压缩包)"]
    end

    DEC["Image.decode(stream, hardware=false)\n软件 BitmapDrawable (ARGB_8888)"]
    GP["GalleryProvider\nnotifyPageSucceed(index, Image)\nImageCache (LRU 32~128MB)"]
    SA["SimpleAdapter\nonPageSucceed(index, ImageWrapper)"]
    UP["ImageTexture + Uploader\n(512x512 Tile 切片上传 GL 纹理)"]
    GPV["GalleryPageView / ImageView\n(GLView 渲染 + 缩放/平移状态)"]
    JNI["cpp/image.c\nnativeTexImage -> glTexImage2D"]

    EH --> DEC
    DIR --> DEC
    ARC --> DEC
    DEC --> GP
    GP -->|GLRoot.addOnGLIdleListener| SA
    SA --> UP
    SA --> GPV
    UP --> JNI
    GPV --> JNI
```

### 关键源码位置与职责

1. **阅读器宿主：`app/src/main/java/com/hippo/ehviewer/ui/GalleryActivity.java`**
   - 根据 Intent Action 构造三种 `GalleryProvider2`：`ACTION_EH` → `EhGalleryProvider`、`ACTION_DIR` → `DirGalleryProvider`、`Intent.ACTION_VIEW` → `ArchiveGalleryProvider`（`buildProvider()`, L246–265）。
   - 持有 `GLRootView`、`GalleryView`、`GalleryProvider2`、`GalleryAdapter`（继承 `SimpleAdapter`）。
   - **快捷菜单入口**：点击屏幕中上区域触发 `onTapMenuArea()` → `GalleryMenuHelper`（L1161–1332），加载 `app/src/main/res/layout/dialog_gallery_menu.xml`。
   - **当前页更新**：`onUpdateCurrentIndex(int index)`（L777）实时回调当前阅读页码。
   - **长按菜单**：`showPageDialog(int page)`（L1126）提供刷新、分享、保存、另存为，其中“刷新”调用 `mGalleryProvider.removeCache(page)` + `mGalleryProvider.forceRequest(page)`。

2. **统一页面提供与内存缓存：`app/src/main/java/com/hippo/lib/glgallery/GalleryProvider.java`**
   - 持有 `ImageCache extends LruCache<Integer, ImageWrapper>`（L228–262）：
     - 容量：`clamp(OSUtils.getTotalMemory() / 16, 32MB, 128MB)`。
     - 计费：`sizeOf = width * height * 4`（按 ARGB_8888 字节数）。
     - 过滤：动图（`value.getAnimated()`）不入缓存。
     - 回收：被驱逐时在 `entryRemoved` 中调用 `oldValue.release()`。
   - **单一汇流点**：`notifyPageSucceed(int index, Image image)`（L125–129）包装为 `ImageWrapper`、写入 `mImageCache`，并通过 `mGLRoot.addOnGLIdleListener(...)` 投递到 GL 线程回调 `Listener.onPageSucceed`。
   - **请求流**：`request(index)` 先查 `mImageCache`，命中直接通知，未命中调用子类 `onRequest(index)`；离开可见/预载窗口时由 `SimpleAdapter.onUnbind` 调用 `cancelRequest(index)`。

3. **三大子类与解码线程**
   - `EhGalleryProvider.java` → 委托 `SpiderQueen.java`（L1811 `SpiderDecoder`，2 条后台解码线程 `DECODE_THREAD_NUM = 2`，解码 `Image.decode((FileInputStream) is, false)`，支持网络预载 `mPreloadNumber`）。
   - `DirGalleryProvider.java` → 单后台线程（L228 `Image.decode((FileInputStream) is, false)`）。
   - `ArchiveGalleryProvider.java` → 解压线程 + 解码线程（L277 `Image.decode(BitmapDrawable.createFromStream(stream, null), false)`）。

4. **图像对象与已知细节：`app/src/main/java/com/hippo/lib/image/Image.kt`**
   - Android 9+ 使用 `ImageDecoder.decodeDrawable`，`hardware = false` 强制 `ALLOCATOR_SOFTWARE`（因 `glgallery` 需通过 `AndroidBitmap_lockPixels` 拷贝像素到 OpenGL 纹理）。
   - **自带降采样逻辑（L43–66）**：单文件 > 10MB 或宽高均大于屏幕分辨率时设置 `targetSampleSize`。小图/常规漫画页（宽或高 ≤ 屏幕尺寸）`sampleSize = 1`，保留原始分辨率。
   - **已有工厂方法**：`Image.create(bitmap: Bitmap): Image?`（L280）可直接用任意软件 `Bitmap` 构造 `Image` 对象。
   - **⚠️ 源码隐患（必须注意）**：
     - L126 `val isRecycled = mObtainedDrawable == null` 是**构造时求值一次的只读字段**，而非动态 getter（`get() = mObtainedDrawable == null`），导致 `recycle()` 后 `image.isRecycled` 仍返回 `false`。
     - L171 `fun release()` 内条件写反为 `if (mReferences <= 0 && isRecycled) recycle()`，导致引用计数归零时未回收已释放引用对象（需改为 `!isRecycled`）。
     - L33 构造参数 `val release: () -> Unit? = {}` 与 L169 成员函数 `fun release()` 同名遮蔽，致使 L145 `recycle()` 末尾的 `release()` 调用命中成员函数而非外部释放回调（需重命名构造回调参数）。
     - 在图像增强异步读取 Bitmap 时，必须一并修复上述三处缺陷并增加像素读取与 `recycle()` 之间的 `@Synchronized` 互斥保护，防止使用已回收 `Bitmap` 崩溃。

5. **GL 渲染与布局管理**
   - `SimpleAdapter.java`：`onBind` 调用 `mProvider.request(index)`，`onUnbind` 调用 `mProvider.cancelRequest(index)`，`onPageSucceed` 创建 `ImageTexture`、加入 `ImageTexture.Uploader` 并调用 `page.setImage(imageTexture)`。
   - `ImageTexture.java`：将图像按 512×512（Large）或 256×256（Small）切分为 OpenGL Tile 纹理；`Uploader` 在 `onGLIdle` 中每帧最多花 `4ms`（`UPLOAD_TILE_LIMIT`）渐进上传纹理块。
   - `ImageView.java`（`com.hippo.lib.glgallery.ImageView`）：
     - `setImageTexture(ImageTexture)`（L189–230）会启动 300ms `AlphaAnimation(0 → 1)`、置位 `mScaleOffsetDirty = true`（重置用户缩放和平移）、并在宽高变化时触发 `requestLayout()`。
     - `onMeasure`（L113–149）仅依赖宽高比 `ratio = mTextureWidth / mTextureHeight`。因此 2× 放大保持宽高比不变时，测量尺寸理论上完全一致。
   - `PagerLayoutManager.java`：同时维护 `mPrevious`、`mCurrent`、`mNext` 3 页。
   - `ScrollLayoutManager.java`：维护可见屏上下各 `RESERVATION = 1.0f` 屏缓冲页面。

6. **原生 JNI 层：`app/src/main/cpp/image.c` & `Native.kt`**
   - `Native.initialize()` 在 `EhApplication.onCreate()` 加载 `libehviewer.so`。
   - `image.c` 通过 `AndroidBitmap_lockPixels` + 静态 1MB `tile_buffer`（512×512×4）拷贝像素并调用 `glTexImage2D` / `glTexSubImage2D`。

---

## 3. 设置与存储体系

- **配置持久化**：`app/src/main/java/com/hippo/ehviewer/Settings.java`（基于 `PreferenceManager.getDefaultSharedPreferences`），所有读写方法采用静态 `getXxx()` / `putXxx()` 风格。
- **阅读设置页**：`app/src/main/java/com/hippo/ehviewer/ui/fragment/ReadFragment.java` + `app/src/main/res/xml/read_settings.xml`（参考近期新增的 `ReadingRefreshRate.java` 与 `reading_refresh_rate` 接入方式）。
- **应用目录管理**：`app/src/main/java/com/hippo/ehviewer/AppConfig.java` 提供 `getFilesDir(name)`（私有持久目录）与 `getTempDir()`（缓存目录）。
- **应用生命周期与内存回收**：`EhApplication.java`（`onCreate()` 初始化、`onTrimMemory(int level)` 在 `TRIM_MEMORY_RUNNING_LOW` 以上释放缓存）。
