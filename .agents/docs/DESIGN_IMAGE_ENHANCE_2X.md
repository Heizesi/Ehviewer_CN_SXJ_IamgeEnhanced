# EhViewer 端侧 2×–4× 图像清晰度增强（主 NPU 在线/离线推理）详细设计方案

> **版本**：v2.0（同步至 `v2.0.2.10-enhance.7` / `versionCode 118` 全部实装与验收结果）  
> **目标仓库**：`Ehviewer_CN_SXJ_IamgeEnhanced`（基线 `2.0.2.10` / `BiLi_PC_Gamer`）  
> **硬件策略**：仅构建 `arm64-v8a`；首选高通骁龙 Hexagon HTP NPU（已在 **骁龙 8 Elite `SM8750`** 与 **骁龙 8 Gen 3 `SM8650`** 实机验证），并支持 `QNN HTP (NPU) → QNN GPU → ORT CPU` 自动平滑降级。

---

## 1. 需求规格与硬性边界

| 编号 | 核心需求 | 现行设计落点 |
| :---: | :--- | :--- |
| 1 | **智能自适应多倍率（`Auto 2×–4×` + 手动 `2× / 3× / 4×`）** | 默认 `scaleMode = "auto"`：`shortEdge < 600 && pixels <= 480_000 → 4×`、`shortEdge < 960 && pixels <= 1_200_000 → 3×`、其余 `2×`；亦支持手动锁定 `2 / 3 / 4`，按防 OOM 上限 `desiredScale downTo 2` 自动降级（不做任意浮点滑块）。 |
| 2 | **主 NPU 推理与双槽会话缓存** | 使用 **ONNX Runtime 1.29.0 + QNN EP（`libQnnHtp.so`）** 在 Hexagon NPU 执行；降级链：`QNN_HTP → QNN_GPU → ORT_CPU`。`OrtQnnUpscaler` 通过 **2-Slot LRU 会话缓存（`MAX_CACHED_SESSIONS = 2`）** 同时常驻静态图与动图模型会话，避免切换重编译。 |
| 3 | **禁止离线预编译 + 全图 `rank <= 5` 契约** | 统一分发标准静态 Shape `.onnx` 模型（全部中间/IO 张量秩 `<= 5`，如 `export_sr_2x.py` 自动将 6D `PixelUnshuffle` 重写为等价 4D 跨步卷积以规避 QNN `ComposeGraph` 6007 报错）；端侧首次加载时通过 `ep.context_enable=1` 在线编译并缓存至 App 私有无备份目录。 |
| 4 | **静/动图模型独立可选 + 家族归一化** | 设置页与阅读快捷菜单分别维护静态图（`modelId`）与动图（`animatedModelId`）；内置 7 大家族共 **12 款**静态 Shape `.onnx` + 支持 SAF 导入自定义 `.onnx`；`EnhanceModelRegistry.normalizeFamilyOrModelId` 统一兼容旧版 spec ID 迁移。 |
| 5 | **不做文字框检测** | 不引入 OCR / DBNet 分区流水线；选用对细笔画保守的二次元模型（`AnimeVideo v3`、`Real-CUGAN 保守版`、`APISR RRDB`、`AnimeJaNai` 系列）与 FP16 推理保证文字与网点清晰度。 |
| 6 | **在线无感替换 + 离线批量增强** | 阅读时采用**原图先显 + 后台优先级 NPU 超分 + GL 原地热替换 + 右上角 `@id/enhance_badge` 角标**，不阻塞翻页且不重置缩放/滚动；同时支持在下载页多选发起**离线批量超分**并在侧边栏 **超分区**（`OfflineEnhanceScene`）管理、断点续跑、部分产物预览、零重算直读与隔离删除（`ehviewer_enhanced/`）。 |

### 非目标与安全硬上限（明确排除）

- 不引入扩散模型（SD / SinSR / AdcSR）在线推理（对小字易产生幻觉且功耗/耗时过高）。
- 不修改或删除原始下载画廊与原图保存（`SpiderDen`、`GalleryProvider2.save` 保持原始文件，离线删除仅清理 `ehviewer_enhanced/`）。
- 单帧静态/动图均受硬性防 OOM 边界约束：`outputPixels <= 16_777_216`（64 MB `ARGB_8888`）、单边 `<= 8192 px`、`outputBytes <= mImageCache.maxSize() / 2`（开启全局缓存上限传参时）；多帧动图源容器受 `MAX_ANIMATED_SOURCE_BYTES = 64 MiB`（与静态图 `10 MiB` 分离）降采样阈值保护，超分编解码与原生 `AnimPlayerCtx` 播放均按 **`O(1)` 帧内存逐帧流式处理，不设总帧数与累计输出像素跳过限制**。

---

## 2. 总体架构与数据流

### 2.1 分层模块架构

```mermaid
flowchart TB
    subgraph UI["UI 与配置层"]
        RF["ReadFragment / read_settings.xml\n(总开关、Auto/2-4x 倍率、静/动图模型、角标、预加载、SAF导入、诊断)"]
        GM["GalleryActivity.GalleryMenuHelper\n(阅读内快捷配置 + 右上角 @id/enhance_badge)"]
        DL["DownloadBatchActions\n(下载页多选批量超分 + 进度/暂停弹窗)"]
        OZ["OfflineEnhanceScene / Adapter\n(侧边栏超分区：状态、直读预览、长按多选暂停/继续/隔离删除)"]
        ST["Settings.java\n(9 项 SharedPreferences 持久化 + 实时同步)"]
    end

    subgraph Reader["阅读器管线层"]
        GP["GalleryProvider\n(统一汇流 + mImageCache/mOriginCache + NotifyTask 引用保活)"]
        DIR["DirGalleryProvider\n(识别 enhance_meta.json 走 notifyPreEnhancedPageSucceed 零重算直读)"]
        SA["SimpleAdapter / GalleryPageView\n(onPageEnhanced + mPendingEnhancedTexture 托管 + 静默重拉)"]
        IT["ImageTexture + GLES20Canvas\n(GL_MAX_TEXTURE_SIZE 探测 / 动图 TILE_FULL 单纹理 / 精确 PTS 调度)"]
        IV["ImageView\n(replaceImageTextureInPlace 不重播淡入/不重置缩放偏移)"]
    end

    subgraph Enhance["图像增强与离线核心层 com.hippo.ehviewer.enhance"]
        MGR["ImageEnhanceManager (单例)\n生命周期 / 家族plan路由 / 活跃计数 / 内存回收"]
        REG["EnhanceModelRegistry\n12 Builtin + Custom + NO_OPT 2x-4x校验 + normalizeFamilyOrModelId"]
        SCH["EnhanceScheduler\n单并发 NPU 队列 / 当前页优先 / isPreload 抢占 / unbind 取消"]
        ENG["OrtQnnUpscaler\n2-Slot LRU Session Cache + QNN HTP/GPU/CPU + tmp_{uuid} 原子缓存"]
        ANIM["AnimatedPageUpscaler + TemporalFrameAnalyzer\n8x8 去抖差分 / ReferenceRing(K<=4) / GME / SingleTileRoi"]
        CACHE["EnhanceDiskCache\n磁盘 v2 缓存 (静图 WebP Q92 / 动图 Animated WebP Q88)"]
        OFF["OfflineEnhanceManager / OfflineEnhanceService\n前台服务逐页检查点断点续跑 + ehviewer_enhanced/ 隔离产物"]
    end

    subgraph Native["Native C++ 与运行时层"]
        TILE["libehviewer.so (sr_tile.cpp)\nRGBA8888↔NCHW FP32 / 32px双条带融合 / 2D 局部网格融合"]
        SANIM["libehviewer.so (sr_anim.cpp, -O3)\ngif/libwebp 流式解码 / GOP调优增量编码 / 双缓冲 AnimPlayerCtx + glTexSubImage2D"]
        ORT["onnxruntime-android-qnn:1.29.0 + qnn-runtime:2.42.0"]
    end

    RF --> ST
    GM --> ST
    ST --> MGR
    DL --> OFF
    OZ --> OFF
    OFF --> MGR
    OFF -.写出 ehviewer_enhanced/.-> DIR
    DIR --> GP
    GP -->|原图先显 / 离线预增强直显| SA
    GP -->|后台在线 & 磁盘 lookahead| MGR
    MGR --> SCH
    SCH --> ENG
    MGR --> ANIM
    ANIM --> ENG
    ANIM --> SANIM
    ENG --> TILE
    ENG --> ORT
    MGR --> REG
    GP <--> CACHE
    GP -->|onPageEnhanced| SA
    SA --> IT
    IT --> SANIM
    IT --> IV
```

### 2.2 在线阅读渐进式热替换时序

```mermaid
sequenceDiagram
    participant GV as GalleryView / SimpleAdapter
    participant GP as GalleryProvider
    participant SCH as EnhanceScheduler
    participant NPU as OrtQnnUpscaler / AnimatedPageUpscaler
    participant IT as ImageTexture / ImageView (GL)

    GV->>GP: request(index)
    GP-->>GV: (若命中 mImageCache 且 modelId/scale 匹配，或命中 EnhanceDiskCache v2) 直接返回
    GP->>GP: 原图解码完成 notifyPageSucceed(index, origImage)
    Note over GP: 1) 先 origWrapper.obtain() 再入 mImageCache/mOriginCache<br/>2) NotifyTask 入队 obtain()，onGLIdle finally release()
    GP->>GV: onPageSucceed(index, origWrapper)
    GV->>IT: 立即渲染原图 (0ms 阻塞; 若原图是动图则走原生 AnimPlayerCtx)

    opt 增强开关开启 && 非降采样 && 满足 ImageSizeGuard 多倍率/帧数/像素阈值
        GP->>SCH: submit(generation, index, priority)
        SCH->>NPU: resolveExecutionPlan(family, resolvedScale) 并串行推理（支持 SinglePass / TwoPass2x）
        NPU-->>SCH: 目标倍率 ARGB_8888 位图或 Animated WebP 字节流
        SCH->>GP: onEnhancedReady(generation, index, enhancedImage)
        Note over GP: 产物写入 EnhanceDiskCache (v2); 静图入 mImageCache，保留 mOriginCache<br/>动图由 Image.decodeAnimatedPreScaled 打开原生双缓冲 AnimPlayerSession
        GP->>GV: onPageEnhanced(index, enhancedWrapper)
        GV->>IT: 静态图 Tile 预上传 / 动图 TILE_FULL 单纹理初始化
        GV->>IT: replaceImageTextureInPlace(enhancedTexture) + 更新 @id/enhance_badge
        Note over IT: 保持 mDst 与当前缩放平移不变；同宽高比不触发 requestLayout；<br/>4× 动图按精确 PTS 驱动并仅 glTexSubImage2D 上传脏行带
    end
```

---

## 3. 核心模块详细设计

### 3.1 包与文件规划

```text
app/src/main/
├── java/com/hippo/ehviewer/enhance/
│   ├── EnhanceConfig.kt              # 运行期不可变配置（enabled、modelId、animatedModelId、scaleMode、showReaderBadge*、perfMode 等）& ImageSizeGuard
│   ├── EnhanceBackend.kt             # 后端枚举：QNN_HTP, QNN_GPU, ORT_CPU, DISABLED
│   ├── EnhanceModelSpec.kt           # 模型规格 & EnhanceModelFamily & ModelExecutionPlan (SinglePass / TwoPass2x)
│   ├── EnhanceModelRegistry.kt       # 12 内置模型管理、SAF 导入、CPU NO_OPT 2x–4x 契约校验、resolveExecutionPlan 与 normalizeFamilyOrModelId
│   ├── QnnRuntimeEnv.kt              # ABI / API 24 & 31 SoC 探测、ADSP_LIBRARY_PATH 注入、QNN .so 可用性检查
│   ├── OrtQnnUpscaler.kt             # 2-Slot LRU ORT Session 缓存、EPContext tmp_{uuid} 原子落盘、HTP->GPU->CPU 降级、TwoPass2x
│   ├── TilePlan.kt                   # 纯算法：分块坐标、Edge Clamp、输出侧 32px/36px/48px 重叠裁切与权重计算
│   ├── NativeTileBridge.kt           # Direct ByteBuffer JNI 桥接 (sr_tile.cpp)
│   ├── NativeAnimBridge.kt           # JNI 桥接 (sr_anim.cpp)：流式编解码 + AnimPlayerSession (+ JVM 测试用 InMemoryAnimPlayerSession)
│   ├── AnimatedImageDetector.kt      # GIF87a/89a 与 WebP VP8X ANIM 头探测及画布尺寸/帧结构解析
│   ├── TemporalFrameAnalyzer.kt      # 8x8 去抖块差分、ReferenceFrameRing (<=48MiB, K<=4)、GME 全局平移、SingleTileRoi
│   ├── AnimatedPageUpscaler.kt       # 动图流式超分主调度（支持 2x/3x/4x 及 TwoPass2x）
│   ├── EnhanceDiskCache.kt           # 基于 SimpleDiskCache 的 v2 持久化增强缓存 (静/动图 + findBestCachedScale)
│   ├── EnhanceScheduler.kt           # 单线程优先级队列（current > +1 > -1 > bound > isPreload）、Tile 级取消与 generation 隔离
│   ├── EnhanceDiagnostics.kt         # 诊断快照（后端、模型、缓存体积、最近耗时、跳过原因计数）
│   ├── EnhanceLog.kt                 # 统一 EhEnhance 日志封装
│   ├── ImageEnhanceManager.kt        # 全局门面单例（活跃 Provider 计数、60s 空闲回收、onTrimMemory）
│   └── offline/
│       ├── OfflineEnhanceRecord.kt   # OfflineEnhanceStatus、任务 JSON 模型与 enhance_meta.json 序列化/解析
│       ├── OfflineEnhanceManager.kt  # filesDir/offline_enhance/index.json 持久化队列、ehviewer_enhanced/ 生命周期、真暂停/继续/隔离删除
│       └── OfflineEnhanceService.kt  # 前台服务与可断点续跑逐页检查点循环 executeCheckpointedPageLoop
├── java/com/hippo/ehviewer/ui/scene/enhance/
│   ├── OfflineEnhanceScene.kt        # 侧边栏「超分区」场景（全部暂停/继续、部分产物直接阅读、长按多选 FabLayout 批量控制）
│   └── OfflineEnhanceAdapter.kt      # 超分区列表卡片适配器
├── cpp/
│   ├── sr_tile.cpp                   # JNI DirectByteBuffer NCHW/RGBA 互转、双条带 FP32 线性融合、局部网格与动态 ROI 融合
│   └── sr_anim.cpp                   # (-O3) gif/libwebp 共享流式解码、GOP/alpha 优化编码器、双缓冲 AnimPlayerCtx + glTexSubImage2D
└── assets/enhance_models/
    ├── manifest.json                 # schemaVersion=2，含 7 大家族 12 个模型定义与 SHA-256
    ├── THIRD_PARTY_NOTICES.md        # 上游模型作者、来源 URL 与开源协议说明
    └── *.onnx                        # 12 个标准静态 Shape .onnx 模型文件
```

---

### 3.2 ONNX Runtime + QNN EP、双槽会话缓存与多倍率执行计划

#### 3.2.1 Gradle 依赖、Manifest 与 16KB 页对齐

- **依赖**：`com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0` + `com.qualcomm.qti:qnn-runtime:2.42.0`。
- **Manifest 适配**：保持 `minSdkVersion 23`，声明 `<uses-sdk tools:overrideLibrary="ai.onnxruntime" />` 并通过 `tools:node="remove"` 移除 `ai.onnxruntime.TelemetryInitializer`（禁止遥测和主线程抢先加载）。
- **ABI 与落盘**：仅构建 `arm64-v8a`，启用 `packaging.jniLibs.useLegacyPackaging = true` 以保证 `nativeLibraryDir` 实体 `.so` 存在（供 Hexagon FastRPC 与 `ADSP_LIBRARY_PATH` 读取，同时避免非 ARM64 ELF 的 `*Skel.so` 在未压缩打包时触发 16KB Zip 检查误报）。全部 ARM64 ELF `.so`（含 `libehviewer.so`、`libimage.so`、`libonnxruntime.so`、`libQnn*.so`，共 24 个包内库中的全部 ARM64 库）均校验 `PT_LOAD` `Align == 0x4000`。

#### 3.2.2 2-Slot LRU 会话缓存与 EPContext 原子缓存

- **2-Slot LRU（`MAX_CACHED_SESSIONS = 2`）**：`OrtQnnUpscaler` 以 `LinkedHashMap(4, 0.75f, true)` 缓存最近使用的 2 个 `{modelKey}|{perfMode}` `OrtSessionHolder`，使得用户同时启用不同的静态图模型与动图模型时互不驱逐。
- **独立临时子目录原子写保护**：`ep.context_embed_mode="0"` 下 ORT 会把编译时外部 `.bin` 的文件名硬编码进 `_ctx.onnx` 元数据。`OrtQnnUpscaler` 在 `noBackupFilesDir/enhance_qnn_cache/tmp_{uuid}/` 下直接用**最终文件名** `{cacheKey}_ctx.onnx` 编译生成（`cacheKey = {id}_{shaPrefix8}_{soc}_{ort}_fp16_v1`），成功后保持原文件名原子 `renameTo` 移出。
- **三级降级链与 API 守卫**：所有 `ai.onnxruntime.*` 类访问守卫在 `SDK_INT >= 24`；`Build.SOC_MODEL` / `SOC_MANUFACTURER` 守卫在 `SDK_INT >= 31`。依次探测 `QNN_HTP (FP16)` → `QNN_GPU (FP16)` → `ORT_CPU (4 threads)`。

#### 3.2.3 智能自适应倍率与执行计划路由（`ImageSizeGuard` + `resolveExecutionPlan`）

1. **倍率决策 (`ImageSizeGuard.desiredScaleFor` + `evaluate`)**：
   - `scaleMode == "auto"` 时：`shortEdge < 600 && pixels <= 480_000 → 4×`；`shortEdge < 960 && pixels <= 1_200_000 → 3×`；其余 `2×`。
   - 从 `desiredScale downTo 2` 逐级检查单帧硬安全边界（`outSide <= 8192`、`outPixels <= 16_777_216`、以及传入缓存上限时 `outBytes <= maxCacheBytes / 2`），命中最高安全倍率，避免单帧 OOM；不再对多帧动图设置总帧数或累计像素上限。
2. **执行计划路由 (`EnhanceModelRegistry.resolveExecutionPlan`)**：
   - `SinglePass(spec, targetScale)`：家族具备目标 `targetScale` 原生 `.onnx` 时直接推理；若目标为 `2× / 3×` 且家族仅含 `4×` 权重（如 `Real-ESRGAN Anime 6B`），允许由 `4×` 模型经原生重采样生成 `2× / 3×`。
   - `TwoPass2x(model2x, targetScale)`：目标为 `3× / 4×` 且家族仅含 `2×` 权重（如 `AnimeJaNai UltraCompact`、`Compact`）时，连续执行两轮 `2×`（若 `targetScale == 3` 且 `4×` 中间缓冲 `<= 64 MB`，则先级联 `4×` 再 `Bitmap.createScaledBitmap(..., 3W, 3H, true)`；超上限则直接基于 `2×` 居中放缩以守住 64 MB 红线）。
3. **磁盘缓存升级 (`EnhanceDiskCache`)**：Key 升级为 `v2|{galleryKey}|p={index}|m={modelId}|s={scale}`，提供 `findBestCachedScale` 在 `auto` 模式下优先按 `4 -> 3 -> 2` 查找命中缓存的可用倍率。

---

### 3.3 多倍率 Tile 分块与 C++ JNI 零 GC 加速（`sr_tile.cpp`）

- **默认静态 Tile 几何**：
  - `2×` 模型：`tileSize = 256, overlapIn = 16, overlapOut = 32`（`effectiveStep = 224`）
  - `3×` 模型：`tileSize = 192, overlapIn = 12, overlapOut = 36`
  - `4×` 模型：`tileSize = 128, overlapIn = 12, overlapOut = 48`
  - `PageUpscaler.resolveTileGeometry` 按模型实际 `tileSize` 与 `targetScale` 动态约束 `overlapIn in 4..(tileSize/6)`（偶数对齐）且 `overlapOut = overlapIn * outScale`。
- **Direct `ByteBuffer` & Premultiplied Alpha**：固定使用原生字节序 `java.nio.ByteBuffer`（禁用 `.asFloatBuffer()` 以防 `GetDirectBufferAddress()` 返回 `NULL`）；读取严格按 `AndroidBitmap_getInfo.stride` 寻址；含透明通道图片提取前先反预乘，写回前双线性采样原 Alpha 再重做预乘，彻底杜绝黑边。
- **FP32 轻量双条带与局部网格融合**：`colOverlapBuf` + `rowStripBuf` 在 FP32 域对称线性加权（权重恒合 1）；动图局部更新通过 `nativeBlendPartialGridTile`（维护 4 通道 `(wR, wG, wB, W)`）与 `nativeBlendRoiToBitmap` 实现任意 L 形/孤立脏块无接缝融合。

---

### 3.4 阅读器管线集成与 GL 原地无闪烁热替换

- **拦截点与双缓存**：`GalleryProvider` 统一拦截所有阅读源，新增 `mOriginCache`（`16~24 MB` LRU 近期静态原图旁路缓存）与 `ImageWrapper.enhancedModelId` / `enhancedScale`；`NotifyTask` 入队前 `obtain()`、消费/取消 `finally release()`；`ImageEnhanceManager.updateConfig` 归一化 `modelId`/`animatedModelId` 为家族 ID，避免旧版本地配置触发 `isEnhanceJobStale` 误重算。
- **调度策略 (`EnhanceScheduler`)**：单工作线程动态优先级：`currentIndex > currentIndex + 1 > currentIndex - 1 > 其余已绑定页(|idx - cur|)`（不对矮切条漫设置硬距离丢弃）`> isPreload`（向后仅磁盘已有静态/动图预超分）。
- **GL 原地热替换**：`SimpleAdapter` 经 `mPendingEnhancedTexture` 预上传完成后调用 `GalleryPageView.replaceImageInPlace` → `ImageView.replaceImageTextureInPlace`（`SCALE_MIN = 0.02f`，保持 `mDst`、不重播或打断 `mAlphaAnimation`、同宽高比免 `requestLayout`、同步更新 `PagerLayoutManager` / `SmoothScaler`）并刷新右上角 `@id/enhance_badge`（显示 `超分 N×` 及可选家族名）。
- **内存与生命周期保护**：`Image.kt` 已修复 `isRecycled` 动态属性、`release()` 条件及 `onRelease` 回调遮蔽，引入 `wasDownsampled` 与 `@Synchronized withSoftwareBitmap`；活跃 `GalleryProvider` 计数归零 60s 后释放 ORT Session，并在 `EhApplication.onTrimMemory` 触发急停释放。

---

### 3.5 高倍超分动图无撕裂播放与编码优化（`enhance.6` P0 / P1 / P2）

实测早期 480p 动图超分 4×（`1920×2560`）直接沿用旧架构会产生两大症结：
1. **跨 Tile 交错撕裂**：`1920×2560` 被 `ImageTexture` 切分成约 20 个 `512×512` Tile，`Uploader` 在 `UPLOAD_TILE_LIMIT = 4ms` 限制下每帧仅上传部分 Tile，导致同一帧上部分为 T+1 帧、下部分仍为 T 帧；
2. **解码与主/GL 线程卡顿**：`AnimatedImageDrawable` 默认按 10 ms（100 Hz）轮询唤醒且每个 Tile 上传都会重走一次软件 `Canvas.draw` 全图拷贝。

针对此问题实施三层闭环修复：

1. **P0 — 单纹理 `TILE_FULL` 直传与连续脏行带 `glTexSubImage2D` 局部上传**
   - `GLES20Canvas` 构造阶段及 `ImageTexture` 构造阶段查询 `GLES20.GL_MAX_TEXTURE_SIZE` 并同步 `ImageTexture.updateMaxGlTextureSize(...)`。
   - 当 `image.hasNativeAnimPlayer()` 且图像宽高均 `<= sMaxGlTextureSize` 时，`ImageTexture` 创建单个 `borderSize = 0` 的 `TILE_FULL = 2` 整图纹理（注意 `image.c` `nativeTexImage` 保留 `width * height <= 512 * 512` 守卫，故 `TILE_FULL` 严格限定在原生动图播放器路径）；`Tile.free()` 对 `TILE_FULL` 直接调用 `invalidate(); super.recycle();` 释放 GL 纹理，不回收到 `sSmallFreeTileHead`/`sLargeFreeTileHead` 纹理池。
   - `sr_anim.cpp` 的 `nativeAnimPlayerUploadGl` 在完整 `TILE_FULL` 模式下首帧用 `glTexImage2D` 分配显存，后续仅针对 `pendingDirtyY0..pendingDirtyY1` 连续变化行带执行单次 `glTexSubImage2D(GL_TEXTURE_2D, 0, 0, y0, imgW, y1 - y0, GL_RGBA, GL_UNSIGNED_BYTE, bandPtr)`；若中间某次 Publish 尚未被 GL 消费，`pendingDirtyY0/Y1` 取并集保留。

2. **P1 — Native `-O3` 双缓冲 `AnimPlayerCtx` 与精确 PTS 调度**
   - 在 `sr_anim.cpp` 抽取共享 `RawAnimStreamState`（通过 `WEBP_FF_FORMAT_FLAGS & ALPHA_FLAG` 与 `isGifStreamFullyOpaque` 判定容器级 `isOpaque`；因 `GLES20Canvas` 使用预乘混合 `GL_ONE, GL_ONE_MINUS_SRC_ALPHA`，WebP 严格选用 `MODE_rgbA` 预乘 RGBA 输出）。
   - `AnimPlayerCtx` 持有独立后台预解码缓冲与 `buffers[2]` 前后双缓冲：`nativeAnimPlayerPrepareNextFrame` 在无锁后台线程完成下一帧解码并用 `memcmp` 找出紧凑脏行 `[y0, y1)`（若全一致则标记无需脏传且 `publishFrame` 返回 `false`），`nativeAnimPlayerPublishFrame` 仅以 `<1 µs` 互斥切换 `frontIdx ^= 1`；通过 `WebPAnimDecoderReset` / GIF 状态重置支持零重新分配无限循环回绕，有限循环到末尾返回 `-1`。
   - `ImageTexture.AnimateRunnable.doRun()` 对 `hasNativeAnimPlayer()` 走精确 PTS 节拍循环（先 `prepareNextAnimFrame()` → 基于 `nextDeadlineNs` 休眠 → `publishAnimFrame()` 仅在有真实像素变化时 `invalidateSelf()`）；`finally` 在状态竞态时支持无缝重启线程。
   - 非原生播放器兜底的 `Drawable` 路径：默认调度延迟由 `10 ms` 调优至 `33 ms`；`ImageTexture.syncFrame()` 新增 `mImage.prepareFrameForRender()`，确保同一帧即使被拆成多个 Tile 也仅执行一次 `Canvas.draw` 快照拷贝。

3. **P2 — `libwebp` 关键帧 GOP 与无透明通道优化 (`sr_anim.cpp`)**
   - `nativeAnimEncoderOpen` 对 `width * height >= 1920 * 1080` 的高清输出收敛 GOP 为 `kmin = 7, kmax = 12`（其余 `kmin = 9, kmax = 17`，满足 `libwebp` `kmax > kmin && kmin >= kmax / 2 + 1` 校验），抑制大尺寸动图循环回绕重解码尖峰。
   - `AnimEncoderCtx` 跟踪全序列是否出现真实透明像素（`anyAlphaSeen`），仅用于选择 `alpha_quality`（有真实透明 `90`，否则 `100` 无损）；`cfg.alpha_compression` **恒为 `1`**。原因：即使源完全不透明，`WebPAnimEncoder` 也会在有损混合子帧上把与上一画布相同的像素置为透明，从而自生成 alpha 平面。`enhance.6` 曾对不透明源设 `alpha_compression = 0`，导致每个非关键帧写入未压缩的原始 ALPH（1920×2816 约 5.4 MB/帧）。`00000178.webp` 在 SM8750 上的产物因此达到 212 MB，回放解码 45 ms/帧。该问题于 2026-12-04 修复。

---

### 3.6 时序动图引擎 (`AnimatedPageUpscaler` + `TemporalFrameAnalyzer`)

保留并适配 `2× / 3× / 4×` 全倍率动图流式编码优化：
- **格式自适应 `8×8` 抗抖动块差分**（`nativeAnalyzeFrameDiff`）：GIF 激活 `2×2` Quad 均差抵消 Bayer 抖动并叠加像素峰值 / `|ΔA| >= 2` 精准保护；对比基准始终锚定产生当前槽位输出图的 `anchorSrc`，杜绝 P 帧漂移。
- **有限内存参考帧环（`ReferenceFrameRing`）**：预算 `<= 48 MiB`（`K <= 4`），槽位 `0` 锁定 Golden 首帧、其余槽位环形淘汰，凭 64-bit 签名排序 + 精确 `8×8` 核验实现连续去重（`CoalesceWithPrevious`）与姿态复用（`ReferenceSlotHit`）。
- **相机平移估计 (`GME`) 与跨缝单块 ROI / 局部网格融合**：单 pass 模式下支持 `[−32, +32]` 整数平移补偿与跨边界 `SingleTileRoi`；`TwoPass2x` 4× 路径自动退回 `FullKeyframe` 保障跨级联画质一致性。
- **持久 `WebPPicture` `-O3` 增量编码**：仅对脏边界子区域做 Premul RGBA → Straight ARGB 转换。

---

### 3.7 手动离线批量超分、断点续跑与「超分区」隔离设计

1. **目录与持久化契约**
   - 队列索引：`filesDir/offline_enhance/index.json`（由 `OfflineEnhanceManager` 管理）。
   - 输出根目录：`<DownloadLocation>/ehviewer_enhanced/`，每个画廊写入独立子目录 `<gid>_<sanitizedTitle>/`，含 `%08d.webp`（未过 Guard 降级保留原图扩展名）、`.thumb` 封面与 `enhance_meta.json`（含配置头 `scaleMode / staticModelId / animatedModelId` 及每页 `{fileName, modelId, scale, enhanced}`）。
2. **状态机与断点续跑（`OfflineEnhanceService.executeCheckpointedPageLoop`）**
   - 支持状态：`QUEUED`、`RUNNING`、`PAUSED`、`COMPLETED`、`FAILED`（兼容迁移历史记录 `CANCELLED` 及异常强杀遗留 `RUNNING / QUEUED` 为可恢复 `PAUSED`）。
   - 启动时清理残余 `.tmp` 文件并比对 `enhance_meta.json` 配置头：配置未变时直接复用非空已完成页并跳过，仅对剩余页按序执行静/动图超分；每完成 1 页立即通过 `writeUniFileBytesAtomic` 原子落盘并刷新 `enhance_meta.json` 与 `.thumb`；收到暂停立即刷盘并保存 `PAUSED (completed/total)`，支持后续无损续跑。
3. **交互与安全隔离（`DownloadBatchActions`、`OfflineEnhanceScene`、`DirGalleryProvider`）**
   - 下载页长按多选点击 `@id/fab_enhance` 弹窗可选倍率与静/动图模型并实时展示进度，弹窗负按钮语义统一为 **「暂停」**。
   - **超分区（`@id/nav_enhanced`）**：对齐下载页长按多选与底部 `FabLayout`（全选 / 继续 / 暂停 / 删除）；只要输出目录中已有 `>= 1` 张输出页（含暂停/运行/失败态），单击卡片即可通过 `DirGalleryProvider` 读取 `enhance_meta.json` 零重算直出超分图与角标；删除确认仅清理 `ehviewer_enhanced/` 下对应目录与索引记录，严禁触碰原始下载画廊与原图。

---

### 3.8 应用内更新与分段版本号比较

- `AppHelper.compareVersion(v1, v2)` 解析 `v` 前缀、点分主版本号、`+build` 构建号与 `-enhance.N` / `-alpha/-beta/-rc` 等多段后缀（扩展缀排序高于无后缀基准，预发布缀低于正式版），修复启动检查 `2.0.2.10-enhance.*` 时抛出 `NumberFormatException` 的崩溃。
- `res/values/arrays.xml` `R.array.update_metadata`、`AppUpdater.kt`、`UpdateDialog.kt` 接入本仓库 `feedauthor/update.json`。

---

## 4. 全量内置模型矩阵与离线导出规范

### 4.1 统一 `.onnx` 模型契约

`EnhanceModelRegistry.validateModel` 校验流程：
1. 拒绝 `> 100 MB` 外部文件；
2. 纯 CPU `OptLevel.NO_OPT` 快速解析计算图元信息，不触发 QNN 编译；
3. 支持 **FP16/FP32 双栈动态 I/O**：强制单输入 `FLOAT` 或 `FLOAT16` `[1, 3, H, H]`（`64 <= H <= 1024`，拒绝动态维度）→ 单输出 `FLOAT` 或 `FLOAT16` `[1, 3, s*H, s*H]`（`s in 2..4`），且导出工具链保证全图节点与 `value_info` 张量秩 **`<= 5` (`MAX_QNN_TENSOR_RANK`)**。

### 4.2 内置模型资产清单（APK `assets/enhance_models/manifest.json` `schemaVersion: 2`，全 7 家族 12 模型）

| 家族 ID (`familyId`) | 模型 ID (`id`) | 倍率 | 输入 Tile / 重叠 | 资产文件名 & 大小 | 推荐用途 | 协议 |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `animevideo_v3` *(默认静图)* | `animevideo_v3_x2` | `2×` | `256` / `16` | `realesr_animevideov3_x2_256.onnx` (`1,255,380 B`) | 静/动通用 | `BSD-3-Clause` |
| `animevideo_v3` | `realesr_animevideov3_x3` | `3×` | `192` / `12` | `realesr_animevideov3_x3.onnx` (`1,255,752 B`) | 静/动通用 | `BSD-3-Clause` |
| `animevideo_v3` | `realesr_animevideov3_x4` | `4×` | `128` / `12` | `realesr_animevideov3_x4.onnx` (`1,252,654 B`) | 静/动通用（驻留 8MB VTCM） | `BSD-3-Clause` |
| `realcugan_conservative` | `realcugan_conservative_x2` | `2×` | `256` / `16` | `realcugan_conservative_x2.onnx` (`2,597,883 B`) | 静图漫画 | `MIT` |
| `realcugan_conservative` | `realcugan_conservative_x3` | `3×` | `192` / `12` | `realcugan_conservative_x3.onnx` (`2,601,323 B`) | 静图漫画 | `MIT` |
| `realcugan_conservative` | `realcugan_conservative_x4` | `4×` | `192` / `16` | `realcugan_conservative_x4.onnx` (`2,843,876 B`) | 静图漫画 | `MIT` |
| `apisr_rrdb` | `apisr_rrdb_x2` | `2×` | `256` / `16` | `apisr_rrdb_x2.onnx` (`9,058,715 B`) | 手绘/压损线稿 | `MIT` |
| `apisr_rrdb` | `apisr_rrdb_x4` | `4×` | `192` / `16` | `apisr_rrdb_x4.onnx` (`9,047,990 B`) | 手绘/压损线稿 | `MIT` |
| `realesrgan_anime_6b` | `realesrgan_anime_6b_x4` | `4×` | `192` / `16` | `realesrgan_anime_6b_x4.onnx` (`9,047,990 B`) | 彩图/CG | `BSD-3-Clause` |
| `animejanai_compact` | `animejanai_compact_x2` | `2×` | `256` / `16` | `animejanai_compact_x2_256.onnx` (`1,211,108 B`) | 静/动纹理 | `CC-BY-NC-SA-4.0` |
| `animejanai_ultracompact` *(默认动图)* | `animejanai_hd_v3_ultracompact_x2` | `2×` | `256` / `16` | `animejanai_hd_v3_ultracompact_x2.onnx` (`615,362 B`) | 动图高速 | `CC-BY-NC-SA-4.0` |
| `animejanai_suc` | `animejanai_hd_v3_suc_x2` | `2×` | `256` / `16` | `animejanai_hd_v3_suc_x2.onnx` (`96,190 B`) | 极致轻量动图 | `CC-BY-NC-SA-4.0` |
| *(SAF 自定义导入)* | *(动态 ID)* | `2×–4×` | `64..1024` | `files/enhance_models/custom/*.onnx` (`≤ 100 MB`) | 用户自选 | — |

### 4.3 配套导出工具链（`tools/export_sr_onnx/`）

- `export_sr_2x.py` & `prepare_builtin_models.py`：支持 PyTorch `.pth` via `spandrel` 导出 **opset 17 + `ir_version <= 9` + `onnxsim`** 静态 Shape `.onnx`：
  - `Scale4xTo2xWrapper`（`AvgPool2d(2, 2)`）与 `Scale4xTo3xWrapper`（双线性 `0.75×` 重采样）使原生 4× 紧凑视频网络导出标准 2×/3× 模型；
  - `rewrite_6d_pixel_unshuffle_to_conv` 自动探测并重写 `Reshape(6D) → Transpose[0,1,3,5,2,4] → Reshape(4D)` 为数学等价的 `Conv(kernel=r, stride=r)` 4D 算子（CPU ORT 验证 `max_abs_diff = 0.000e+00`），配合 `MAX_QNN_TENSOR_RANK = 5` 校验彻底根治 `apisr_rrdb_x2` 在 QNN `ComposeGraph` 失败（错误码 `6007`）；
  - 全数模型经 ORT CPU 数值一致性与 `verify_onnx_contract` 核验。

---

## 5. 设置持久化与 UI 交互设计

### 5.1 `Settings.java` 新增配置项（全 9 项）

| Key | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `image_enhance_enabled` | `boolean` | `false` | 端侧超分总开关（默认关闭） |
| `image_enhance_scale_mode` | `String` | `"auto"` | 目标倍率档位：`"auto"`（2×–4× 自适应）/ `"2"` / `"3"` / `"4"` |
| `image_enhance_model_id` | `String` | `"animevideo_v3"` | 静态图模型家族或自定义模型 ID |
| `image_enhance_anim_model_id` | `String` | `"animejanai_ultracompact"` | 动图模型家族或自定义模型 ID |
| `image_enhance_show_badge` | `boolean` | `true` | 是否显示阅读器右上角 `@id/enhance_badge` 状态角标 |
| `image_enhance_show_badge_model` | `boolean` | `false` | 角标内是否附加显示模型家族名（需同时开启角标总开关） |
| `image_enhance_perf_mode` | `String` | `"burst"` | NPU 性能档位：`burst`（极速）/ `balanced`（均衡控温） |
| `image_enhance_skip_high_res_threshold` | **`String`** (`getIntFromStr`) | `"0"` | 省电跳过高分阈值（短边 `0` / `1080` / `1440`） |
| `image_enhance_preload_count` | **`String`** (`getIntFromStr`) | `"5"` | 向后仅磁盘预超分数量（`0..50`） |

### 5.2 核心交互入口

- **设置 → 阅读（`ReadFragment` / `read_settings.xml`）**：总开关、放大倍率、静态图模型、动图模型、角标开关、角标模型名开关、导入外部 `.onnx`、NPU 性能模式、跳过高分阈值、向后预超分数量，以及状态/诊断/清缓存/删模型（删除当前在用静态或动图自定义模型时自动回退各自默认值）。
- **阅读器快捷菜单（`GalleryActivity.GalleryMenuHelper` / `dialog_gallery_menu.xml`）**：总开关 + 放大倍率下拉 + 静态图/动图双 `CuteSpinner` + 角标开关 + 角标模型名开关；确认后非 `recreate()` 路径直接热刷新可见与缓存页。
- **右上角角标（`@id/enhance_badge`）**：显示 `超分 4×` 或 `超分 4× · AnimeJaNai Ultra（动图高速）`。
- **下载页批量超分与侧边栏超分区（`@id/nav_enhanced`）**：长按下载项触发批量配置并启动 `OfflineEnhanceService`；侧边栏 **超分区** 查看进度与状态，支持单卡暂停/继续、部分产物直接阅读与长按多选批量操作。

---

## 6. 关键风险与缓解矩阵

| 风险 | 严峻度 | 现行缓解措施 |
| :--- | :---: | :--- |
| FastRPC 找不到 Skel / 16KB 页对齐与 Skel 冲突 | 高 | 开启 `useLegacyPackaging = true` 落盘 `nativeLibraryDir`，注入 `ADSP_LIBRARY_PATH`；全部 ARM64 ELF `.so` 校验 `Align == 0x4000` |
| ONNX 含 6D `PixelUnshuffle` 导致 QNN 构图 6007 报错 | 高 | `export_sr_2x.py` 将 6D `PixelUnshuffle` 重写为 4D 跨步卷积并强校验 `rank <= 5` |
| `ep.context_embed_mode=0` 临时改名导致缓存失效 | 高 | `tmp_{uuid}/` 内按最终文件名编译完成后再原名原子移入 `enhance_qnn_cache/` |
| 480p 动图 4× 超分跨 Tile 撕裂与软件 Canvas 卡顿 | 高 | `TILE_FULL` 单纹理 + `AnimPlayerCtx` 双缓冲精确 PTS + `glTexSubImage2D` `[y0, y1)` 脏行带 + `kmin=7, kmax=12` |
| `image.c` `nativeTexImage` `512×512` 尺寸拦截误伤 | 中高 | `ImageTexture` 严格限定仅 `image.hasNativeAnimPlayer()` 路径使用 `TILE_FULL` |
| 离线超分暂停丢进度或误删原始下载 | 高 | `PAUSED` 状态 + 逐页检查点持久化 `enhance_meta.json`；删除严格隔离在 `ehviewer_enhanced/` |
| 异步增强读取已回收 `Bitmap` / `NotifyTask` 竞态 | 高 | `Image.kt` 动态 `isRecycled` / `onRelease` / `withSoftwareBitmap`；`NotifyTask` 成对 `obtain/release`；`mOriginCache` 旁路保活 |

---

## 7. 自动化测试与真机验收数据

### 7.1 JVM 单元测试矩阵（共 12 套件 / 58 用例全部通过）

1. `AnimatedImageDetectorTest` (3 用例)：GIF / Animated WebP 容器头识别、画布宽高解析、JVM 载荷边界。
2. `AnimatedPageUpscalerTest` (3 用例)：多帧解码→编码闭环、帧取消、300 帧高帧数 GIF 无跳过全量超分与 `64 MiB` 容器门槛检查。
3. `EnhanceModelRegistryTest` (5 用例)：12 模型/7 家族清单解析、旧 alias 归一化、`resolveExecutionPlan`（原生/重采样/TwoPass2x）、`2×–4×` 张量契约、`epCache` Key 与清理。
4. `EnhanceSchedulerTest` (6 用例)：`startPage` 初始化、当前页优先、同屏条漫不丢弃、`isPreload` 抢占/修剪、取消与 `generation` 隔离。
5. `ImageLifecycleTest` (5 用例，Robolectric)：`Image.kt` 回收与去遮蔽、`InMemoryAnimPlayerSession` 脏行合并/相同帧抑制/循环与有限循环、`TILE_FULL` 单纹理释放不入池、兜底 `Drawable` 每脏帧单次 `draw` 快照。
6. `ImageSizeGuardTest` (5 用例)：`auto` 分档（`4× / 3× / 2×`）、多倍率防 OOM 逐级降级、动静容器字节门槛与 500 帧 4× / 300 帧高累积像素动图放行校验。
7. `OfflineEnhanceManagerTest` (5 用例)：入队去重、`PAUSED` 真暂停、旧 `CANCELLED`/`RUNNING` 迁移、`executeCheckpointedPageLoop` 跳过已完成页断点续跑与配置变更清理、隔离删除。
8. `SettingsEnhanceConfigTest` (5 用例)：全 9 项配置快照、字符串数值 Preference 兼容与归一化。
9. `TemporalAnimatedUpscalerTest` (8 用例)：GIF `2×2` 去抖 vs 尖锐/腮红敏感度、`ReferenceFrameRing` 多槽复用、`SingleTileRoi`、`PartialGridTiles`、GME 平移补偿与中断释放。
10. `TilePlanTest` (4 用例)：`2× / 3× / 4×` 分块坐标、Clamp 补边、输出重叠权重恒合 1。
11. `ReaderEnhanceIntegrationTest` (6 用例)：`GalleryProvider` 三源汇流、双缓存、`mOriginCache` 切模型不 4× 叠加、`DirGalleryProvider` 读取 `enhance_meta.json` 零重算直读、`preloadCount` 动图向后预超分。
12. `AppHelperVersionTest` (3 用例)：`2.0.2.10-enhance.*` 后缀与预发布版本号比较与畸形输入兜底。

### 7.2 骁龙 8 Elite (`HONOR PTP-AN70 / SM8750`) 实测记录（`enhance.1`–`enhance.5`）

- **NPU 编译与推理**：`QNN_HTP (FP16)` 命中无回退，首次在线编译 `1475–1571 ms`，二次 `EPContext` 加载 `125–138 ms`；55 页连续快速翻页全数超分，峰值 `TOTAL PSS = 370.2 MB` 零 OOM；`apisr_rrdb_x2` 重写后 4D 跨步卷积构图成功并零 6007 报错。
- **时序动图 2× 编码加速实测（`SM8750`, `QNN_HTP`, `cacheHit=true`）**：

| 测试动画样张 | 分辨率变化 / 帧数 | 命中路径分布 | NPU 切片数 / 基准 | 端到端耗时 | 输出体积 | 全帧对齐 PSNR (`min` / `avg`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `001_talking_dither.gif`（Bayer 抖动 + 跨接缝说话） | `640×640 → 1280×1280` (`20` 帧) | `i=1, roi=2, refHits=10, skippedDup=7` | **`11 / 180`** (**-93.9%**) | **`330 ms`** | `51,634 B` | **`47.53 dB` / `47.63 dB`** (`13` 帧) |
| `002_camera_pan.webp`（垂直平移） | `512×640 → 1024×1280` (`12` 帧) | `i=1, p=11, gme=11` | **`42 / 108`** (**-61.1%**) | **`957 ms`** | `994,868 B` | **`40.42 dB` / `40.85 dB`** (`12` 帧) |
| `003_alpha_sticker.gif`（透明通道） | `384×384 → 768×768` (`9` 帧) | `i=1, roi=2, refHits=6` | **`6 / 36`** (**-83.3%**) | **`121 ms`** | `42,490 B` | **`43.92 dB` / `43.94 dB`** |
| `004_dual_corner.webp`（双角局部融合） | `640×640 → 1280×1280` (`10` 帧) | `i=1, p=2, refHits=7` | **`13 / 90`** (**-85.6%**) | **`427 ms`** | `155,668 B` | **`45.37 dB` / `45.40 dB`** (`10` 帧) |

- **离线断点续跑实测（`SM8750`）**：8 页混合画廊超分至 `4/8` 点击暂停 → 保留 `已暂停 (4/8)` 与 4 页产物 + `enhance_meta.json`；超分区单击卡片直接从阅读器零重算预览 `1/4`（角标 `超分 2×`）；点击继续仅处理第 `5–8` 页至完成；批量删除仅清理 `ehviewer_enhanced/`，原始 8 个原图完整保留。

### 7.3 骁龙 8 Gen 3 (`HONOR DNP-AN00 / SM8650`, `AX2CUT5513013693`) 实测记录（`enhance.6`）

*(注：因骁龙 8 Elite 开发机不在本机，4× 动图播放撕裂与卡顿修复专项于本机连接的骁龙 8 Gen 3 设备实测验收。)*

| 测试用例 (`animejanai_hd_v3_ultracompact_x2`, TwoPass 2× → 4×, `QNN_HTP`) | 采样规模 | 实测帧率 / 丢帧 | `avgDecodeUs` / `avgUploadUs` | 脏行上传比 (`dirtyRows`) | `dumpsys gfxinfo` & 稳定性 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `01_sweep.gif`（`480×640 → 1920×2560`, 24 帧 20 fps 全高运动） | `uploads=1320`（含双击缩放拖拽） | **20.00 fps** (`0` 丢帧) | `29.8 ms` / **`2.18 ms`** | `100%`（全高移动预期） | `122` 帧, **`0 (0.00%)` Janky**, `99th=6ms`, **`0` Missed Vsync** |
| `02_partial_roi.webp`（`480×640 → 1920×2560`, 24 帧 20 fps 局部运动） | `uploads=660`（含翻页交互） | **20.00 fps** (`0` 丢帧) | `21.3 ms` / **`2.09 ms`** | **`491,139 / 1,689,600` (`29.1%`)** | `106` 帧, **`0 (0.00%)` Janky**, `99th=5ms`, **`0` Missed Vsync** |

- QNN HTP 首次编译落盘上下文二进制 `1,028,096 B`，`logcat -b crash`、`AndroidRuntime:E`、`GLES20Canvas` 均录得 **0 崩溃、0 GL 错误**。

### 7.4 骁龙 8 Elite (`HONOR PTP-AN70 / SM8750`, `A4LQ025820000030`) 高帧数 4× 实测记录（`enhance.7`）

在骁龙 8 Elite 上加载含 **240 帧 GIF**（超原 `180` 帧上限且 4× 累计输出像素 `1.18B` 超原 `240M` 上限）与 **200 帧 WebP**（局部运动）测试画廊，`QNN_HTP` 首次在线编译 `animejanai_hd_v3_ultracompact_x2` 仅 `initMs=834`（缓存 `992,709 B`）：

| 测试用例 (`480×640 → 1920×2560`, 25 fps, TwoPass 2× → 4×) | 编码 / 超分表现 (`QNN_HTP`) | 播放采样规模 | 实测帧率 / 丢帧 | `avgDecodeUs` / `avgUploadUs` | 脏行上传比 (`dirtyRows`) | `dumpsys gfxinfo` & 稳定性 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `01_highframe_240f.gif`（`240` 帧全高运动 + GIF 流式循环） | `frames=240, encoded=240, refHits=9, tiles=2079/2160, 123,846,480 B, durationMs=57797`（单 Pass: `40 ms` / `160 ms`） | `uploads=1920`（`8` 轮循环，含缩放拖拽） | **25.00 fps** (`0` 丢帧) | `15.4 ms` / **`4.96 ms`** | `98.0%` | `193` 帧, **`0 (0.00%)` Janky**, `99th=5ms`, **`0` Missed Vsync** |
| `02_partial_roi_200f.webp`（`200` 帧局部中心运动 + 角标 `超分 4×`） | `frames=200, encoded=200, refHits=9, tiles=1719/1800, 78,437,984 B, durationMs=52800` | `uploads=300`（跨 200 帧循环） | **24.5–25.0 fps** (`0` 丢帧) | `19.1 ms` / **`2.32 ms`** | **`190,899 / 768,000` (`24.9%`)** | `53` 帧, **`0 (0.00%)` Janky**, `99th=5ms`, **`0` Missed Vsync** |

- 内存与稳定性：1× `480×640` GIF 流式播放阶段跨 `5+` 轮 240 帧循环零报错（`decoded=1260`）；4× 切换并长期播放期间峰值 `TOTAL PSS = 673.9 MB`（`Native Heap = 404.5 MB`），回落稳定态 `TOTAL PSS = 511.2 MB`，`logcat` 录得 **0 警告、0 崩溃、0 GL 错误**。
