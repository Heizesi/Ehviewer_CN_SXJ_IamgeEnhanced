# EhViewer 端侧 2× 图像清晰度增强（主 NPU 在线推理）详细设计方案

> **版本**：v1.2（已结合源码逐行审阅修正全部实施细节）  
> **目标仓库**：`Ehviewer_CN_SXJ_IamgeEnhanced`（基线 `2.0.2.10` / `BiLi_PC_Gamer`）  
> **目标硬件**：高通骁龙 8 Elite（SM8750 / Hexagon v79 NPU + Adreno 830 GPU），仅构建 `arm64-v8a`，并兼容非高通 arm64 Android 设备平滑降级。

---

## 1. 需求规格与硬性边界

| 编号 | 核心需求 | 设计落点 |
| :---: | :--- | :--- |
| 1 | **固定比例放大 2×** | 推理管线固定按 `scale = 2` 输出 `2W × 2H`（不做动态任意倍率），输入输出尺寸契约统一 |
| 2 | **主 NPU 推理** | 使用 **ONNX Runtime + QNN Execution Provider（HTP 后端 `libQnnHtp.so`）** 在 Hexagon NPU 上执行；降级链：`QNN HTP (NPU) → QNN GPU (Adreno) → ORT CPU` |
| 3 | **禁止离线预编译，保证可迁移性** | 统一加载标准静态 Shape `.onnx` 模型；首次加载时由 QNN EP 在端侧在线编译并通过 `ep.context_enable=1` 缓存至 App 私有缓存目录，后续秒加载 |
| 4 | **模型可选** | 内置模型清单 + 支持用户导入外部标准 2× `.onnx`；阅读设置页与阅读器快捷菜单均可即时切换 |
| 5 | **不做文字框检测** | 不引入 OCR / DBNet 分区流水线；通过**保守型二次元 2× 模型**（如 `realesr-animevideov3-x2`、`2x-AnimeJaNai`、`Real-CUGAN conservative`）+ **FP16 推理**保证文字锐利不断笔、无色带 |
| 6 | **在线处理** | 阅读时自动在线增强，采用**原图零等待先显 + 后台优先级 NPU 推理 + GL 原地无缝热替换**，翻页不卡顿、缩放不重置 |

### 非目标（明确排除）

- 不引入扩散模型（SD / SinSR / AdcSR）在线推理（对小字易产生鬼画符幻觉，且体积与耗时不匹配阅读器翻页体验）。
- 不修改原图下载、本地原文件落盘（`SpiderDen`、`GalleryProvider2.save` 默认仍保存原始文件，确保不污染下载库）。
- 不允许将长动图全部帧解压常驻内存；超过安全帧数/累计像素阈值（`MAX_ANIMATED_FRAMES = 180` 或累计输出像素 `> 240M`）的动图自动跳过，保证翻页与内存稳定性。

---

## 2. 总体架构与数据流

### 2.1 分层模块架构

新增独立业务包 `com.hippo.ehviewer.enhance`，与既有 `glgallery` / `spider` 保持松耦合：

```mermaid
flowchart TB
    subgraph UI["UI 与配置层"]
        RF["ReadFragment / read_settings.xml\n(总开关、模型选择、导入、缓存清理、状态诊断)"]
        GM["GalleryActivity.GalleryMenuHelper\n(阅读内快捷开关 + 模型下拉切换)"]
        ST["Settings.java\n(SharedPreferences 持久化)"]
    end

    subgraph Reader["阅读器管线层 (最小侵入)"]
        GP["GalleryProvider\n(统一汇流点 + mImageCache/mOriginCache 双缓存 + NotifyTask 引用保护)"]
        SA["SimpleAdapter\n(onPageEnhanced + 静默重载防闪屏)"]
        GL["GalleryPageView / ImageView\n(replaceImageTextureInPlace + 待上传纹理托管)"]
    end

    subgraph Enhance["图像增强核心层 com.hippo.ehviewer.enhance"]
        MGR["ImageEnhanceManager (单例)\n生命周期 / 活跃 Provider 计数 / 模型热切换 / 内存响应"]
        REG["EnhanceModelRegistry\n内置资产 + 外部导入 .onnx + NO_OPT 轻校验"]
        SCH["EnhanceScheduler\n单并发 NPU 队列 / 当前页优先 / unbind 取消"]
        ENG["OrtQnnUpscaler\nORT Session + QNN HTP/GPU/CPU + 临时子目录原子缓存"]
        TILE["TileUpscalePipeline\n固定 Tile 切分 / FP32 条带 32px 羽化 / 防 OOM 边界"]
    end

    subgraph Native["Native 加速层"]
        CPP["libehviewer.so (sr_tile.cpp)\nRGBA8888↔NCHW FP32 + 预乘 Alpha + 零 GC 条带融合"]
        ORT["onnxruntime-android-qnn + qnn-runtime\nlibonnxruntime.so + libQnnHtp.so / libQnnGpu.so"]
    end

    RF --> ST
    GM --> ST
    ST --> MGR
    GP -->|1. 原图先显| SA
    GP -->|2. 提交增强任务| MGR
    MGR --> SCH
    SCH --> ENG
    ENG --> TILE
    TILE --> CPP
    ENG --> ORT
    MGR --> REG
    SCH -->|3. 增强完成| GP
    GP -->|4. onPageEnhanced| SA
    SA --> GL
```

### 2.2 在线阅读渐进式热替换时序

```mermaid
sequenceDiagram
    participant GV as GalleryView / SimpleAdapter
    participant GP as GalleryProvider
    participant SCH as EnhanceScheduler
    participant NPU as OrtQnnUpscaler (HTP NPU)
    participant IV as ImageView (GL)

    GV->>GP: request(index)
    GP-->>GV: (若 mImageCache 命中增强图且 modelId 匹配) NotifyTask(obtain->onGLIdle->release)
    Note over GP: 缓存未命中时走原解码流程
    GP->>GP: 解码完成 notifyPageSucceed(index, origImage)
    Note over GP: 1) 先 origWrapper.obtain() 保活再写入 mImageCache/mOriginCache<br/>2) NotifyTask 入队前 image.obtain()，onGLIdle finally release()
    GP->>GV: onPageSucceed(index, origWrapper)
    GV->>IV: 立即渲染原图 (0ms 额外等待)

    opt 增强开关开启 && 非降采样 && 满足内存、帧数与尺寸安全阈值
        GP->>SCH: submit(generation, index, priority)
        Note over SCH: 若页面 unbind 触发 cancelRequest(index)<br/>立即从队列移除/丢弃结果并 release()
        SCH->>NPU: upscale2x(静态帧或流式逐帧 GIF/WebP) [串行单并发]
        NPU-->>SCH: 2W x 2H ARGB_8888 位图或 2× Animated WebP
        SCH->>GP: onEnhancedReady(generation, index, enhancedImage)
        Note over GP: 结果同步写入 EnhanceDiskCache；静态图写入 mImageCache<br/>静态原图保留在 mOriginCache，动图保留 mDisplayedPages 以便零等待回切/切模型
        GP->>GV: onPageEnhanced(index, enhancedWrapper)
        GV->>GV: ImageTexture.Uploader 后台预上传 GL Tile (页面托管 pendingTexture)
        GV->>IV: replaceImageTextureInPlace(enhancedTexture)
        Note over IV: 保持 mDst 不变、按 oldW/newW 折算 mScale 并同步 PagerLayoutManager<br/>不启动/不打断首帧淡入、同宽高比不触发 requestLayout、不跳滚动位置
    end
```

---

## 3. 核心模块详细设计

### 3.1 包与文件规划

```text
app/src/main/
├── java/com/hippo/ehviewer/enhance/
│   ├── EnhanceConfig.kt              # 运行期不可变配置快照（开关、modelId、性能模式、安全上限）
│   ├── EnhanceBackend.kt             # 枚举：QNN_HTP, QNN_GPU, ORT_CPU, DISABLED
│   ├── EnhanceModelSpec.kt           # 模型元数据（id、显示名、来源、tileSize、overlap、sha256、文件路径）
│   ├── EnhanceModelRegistry.kt       # 内置模型解包（assets→files）+ 外部 .onnx 导入校验 + 列表查询
│   ├── QnnRuntimeEnv.kt              # 骁龙/ABI 探测、ADSP_LIBRARY_PATH 注入、QNN .so 可用性检查
│   ├── OrtQnnUpscaler.kt             # ONNX Runtime Session 管理、QNN EP 配置、EPContext 缓存、Tile 推理执行
│   ├── TilePlan.kt                   # 纯算法类（便于 JVM 单测）：切块坐标、clamp/reflect padding、融合权重计算
│   ├── NativeTileBridge.kt           # JNI 桥接声明（Direct ByteBuffer），调用 sr_tile.cpp
│   ├── EnhanceScheduler.kt           # 优先级单线程推理调度器（当前页 > 下一页 > 上一页，支持取消与 generation 隔离）
│   ├── EnhanceDiagnostics.kt         # 轻量诊断指标（当前后端、模型名、编译/缓存状态、最近耗时 ms、错误原因）
│   └── ImageEnhanceManager.kt        # 对外门面单例（由 EhApplication 初始化，维护活跃 Provider 计数与内存响应）
├── cpp/
│   └── sr_tile.cpp                   # JNI 像素打包（RGBA8888 ↔ NCHW FP32，ByteBuffer）与 FP32 条带 32px 羽化写回
└── assets/enhance_models/
    ├── manifest.json                     # 内置模型清单描述（含 sha256 与许可署名）
    ├── realesr_animevideov3_x2_256.onnx  # 内置模型 1：默认极速均衡 (~2.5MB)
    └── animejanai_compact_x2_256.onnx    # 内置模型 2：文字/线条保真 (~2.5MB)
```

> **开发语言约定**：新增 `com.hippo.ehviewer.enhance` 模块全部使用 **Kotlin** 编写（项目已配 Kotlin `2.2.10` 且近期新模块均已迁移 Kotlin），对外向 Java 调用方（`GalleryProvider`、`GalleryActivity`、`Settings`）暴露 `@JvmStatic` / 清晰 Java 互操作接口。

---

### 3.2 ONNX Runtime + QNN EP 推理引擎设计（`OrtQnnUpscaler`）

#### 3.2.1 依赖与打包策略

1. **Gradle 依赖**（`app/build.gradle`）：
   - 引入 Maven Central 官方包：`com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0` 与高通配套运行时 **`com.qualcomm.qti:qnn-runtime:2.42.0`**（Phase 0 已实测拉取，避免向 Git 仓库直接提交数十 MB 闭源 `.so`）。
   - **Manifest 兼容与遥测移除（`app/src/main/AndroidManifest.xml`）**：`onnxruntime-android-qnn:1.29.0` 声明 `minSdkVersion=24` 并附带冷启动 `ContentProvider` `ai.onnxruntime.TelemetryInitializer`（内含微软 1DS 遥测联网并会在主线程提前 `loadLibrary("onnxruntime")`）。项目基线保持 `minSdkVersion 23`，通过 `<uses-sdk tools:overrideLibrary="ai.onnxruntime" />` 允许合并，并用 `<provider android:name="ai.onnxruntime.TelemetryInitializer" ... tools:node="remove" />` 移除该遥测组件（配合运行时 API ≥ 24 守卫实现无遥测、不拖慢冷启动、API 23 设备零崩溃）。
2. **ABI 策略（已锁定）**：
   - `onnxruntime-android-qnn` 与 Hexagon HTP 仅支持 **`arm64-v8a`**。
   - **最终配置**：将 `app/build.gradle` 中的 `ndk.abiFilters` 收敛为仅构建 **`"arm64-v8a"`**，移除 `armeabi-v7a / x86 / x86_64`，并在 `packaging.jniLibs` 排除代码不使用的旧版 DSP 库（`**/libQnnDsp.so`、`**/libQnnDspV66Skel.so`、`**/libQnnDspV66Stub.so`），保留 `V68~V81` 全部 HTP 世代与 `libQnnGpu.so` 以兼顾骁龙 888~8 Elite 跨代可迁移性。
   - 非高通 arm64 设备在运行时通过三级降级链（`QNN HTP → QNN GPU → ORT CPU`）平滑兼容，不崩溃。
3. **Android 端 FastRPC 原生库落盘与 16KB 页对齐（关键避坑点）**：
   - 现有 CMake 实际构建产出 **`libehviewer.so`**（[CMakeLists.txt](../../app/src/main/cpp/CMakeLists.txt)）与 **`libimage.so`**（[jni/image/CMakeLists.txt](../../app/src/main/cpp/jni/image/CMakeLists.txt)）两个库，二者均已启用 `-Wl,-z,max-page-size=16384`。
   - QNN HTP 通过 FastRPC 加载 `libQnnHtpV79Skel.so`，要求 `.so` 真实存在于文件系统 `applicationInfo.nativeLibraryDir` 中；同时需注意 `libQnnHtpV79Skel.so` 为 **Hexagon DSP 架构 ELF**（非 ARM64 Linux ELF），若以未压缩方式打包入 APK `lib/arm64-v8a/`，可能触发 Android 16KB APK Zip 对齐检查工具告警。
   - 在 `app/build.gradle` 中配置 `packaging { jniLibs { useLegacyPackaging = true } }`（使原生库在 APK 内压缩打包、安装时解压落盘至 `nativeLibraryDir`），既一举满足 FastRPC 路径读取，又规避 Hexagon Skel 文件的未压缩 APK 页对齐误报；Phase 0 仍须用 `llvm-readelf -l` 对所有 **ARM64 ELF** `.so`（`libehviewer.so`、`libimage.so`、`libonnxruntime.so`、`libQnn*.so`）逐一验证 `PT_LOAD` `Align == 0x4000`。
   - 在首次创建 QNN Session 前，通过 `QnnRuntimeEnv.ensureAdspLibraryPath(context)` 调用 `android.system.Os.setenv("ADSP_LIBRARY_PATH", "${nativeLibDir};/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/vendor/dsp/cdsp", true)`。

#### 3.2.2 在线编译与本地 EPContext 缓存机制（零离线预编译）

为了满足“**绝不提前编译，完全保留 `.onnx` 可迁移性**”，同时避免每次打开 App 都等待数秒图编译：

1. **缓存目录与命名规则**：
   - 存放路径：`context.noBackupFilesDir/enhance_qnn_cache/`（避免被 Android 自动云备份拖慢，且可在设置页一键清理）。
   - **API 23+ SoC 标识获取（`minSdkVersion 23` 兼容）**：
     ```kotlin
     val rawSoc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
         Build.SOC_MODEL
     } else {
         "${Build.HARDWARE}_${Build.BOARD}"
     }
     ```
     严禁无版本判断直接访问 `Build.SOC_MODEL` / `Build.SOC_MANUFACTURER`（API 31 引入，低版本设备抛 `NoSuchFieldError` 且触发 `lint { abortOnError true }` 失败）。
   - 缓存键（Cache Key）：
     ```text
     {modelId}_{modelSha256Prefix8}_{sanitizedSocModel}_{ortVersion}_fp16_v1
     ```
   - 缓存文件：`{cacheKey}_ctx.onnx`（与同目录下由 ORT 自动生成的外部二进制权重 `*.bin` 配套）。
   - **缓存失效自愈**：模型文件更新（sha256 变化）、换机/系统迁移（`sanitizedSocModel` 变化）、App 升级 ORT 版本时自动命中新 Key 并清理旧缓存；若加载缓存 `_ctx.onnx` 抛出 `OrtException`，自动删除该 Key 对应的 `.onnx` 与关联 `.bin` 后回退重新编译原始 `.onnx`。
2. **Session 创建两阶段流程与临时子目录原子写保护**：
   - **重要约束（`ep.context_embed_mode="0"`）**：外部权重模式下，ORT 会在生成的 `{cacheKey}_ctx.onnx` 内部 `EPContext` 节点 `ep_cache_context` 属性中**硬编码编译时外部 `.bin` 的相对文件名**。因此**绝不能**将文件先编译为 `{cacheKey}_ctx.tmp.onnx` 再改名，否则改名后阶段 B 加载会因找不到旧前缀 `.bin` 必败！
   - **正确原子写做法**：先在独立临时子目录 `enhance_qnn_cache/tmp_{uuid}/{cacheKey}_ctx.onnx` 中用**最终文件名**执行编译，编译成功并关闭临时 Session/验证非空后，将临时子目录中的 `{cacheKey}_ctx.onnx` 与全部配套 `*.bin` **保持原文件名不变**原子移动（`renameTo`）到 `enhance_qnn_cache/` 根目录，再清理临时子目录。
   - **阶段 A（缓存未命中，首次在线编译）**：
     ```kotlin
     val tmpDir = File(cacheDir, "tmp_${UUID.randomUUID()}").apply { mkdirs() }
     val tmpCtxOnnxFile = File(tmpDir, "${cacheKey}_ctx.onnx")
     val sessionOptions = OrtSession.SessionOptions().apply {
         setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
         addConfigEntry("ep.context_enable", "1")
         addConfigEntry("ep.context_embed_mode", "0") // 外部 .bin，规避多分区 embed_mode=1 已知 bug
         addConfigEntry("ep.context_file_path", tmpCtxOnnxFile.absolutePath)
         addQnn(mapOf(
             "backend_path" to "libQnnHtp.so",
             "htp_performance_mode" to perfMode, // "burst" 或 "balanced"
             "enable_htp_fp16_precision" to "1",
             "htp_graph_finalization_optimization_mode" to "2" // 兼顾首次编译速度与推理效率
         ))
     }
     // 编译并落盘至 tmpDir；成功后将 .onnx 与配套 .bin 保持原名移入 cacheDir，若需直接推理可直接返回此 session
     val session = env.createSession(rawOnnxFile.absolutePath, sessionOptions)
     ```
   - **阶段 B（缓存已命中，后续秒加载）**：
     ```kotlin
     val sessionOptions = OrtSession.SessionOptions().apply {
         // 加载 EPContext 模型时无需再开启生成，直接挂 QNN HTP 后端加载
         addQnn(mapOf(
             "backend_path" to "libQnnHtp.so",
             "htp_performance_mode" to perfMode,
             "enable_htp_fp16_precision" to "1"
         ))
     }
     val session = env.createSession(ctxOnnxFile.absolutePath, sessionOptions)
     ```

#### 3.2.3 三级执行后端自动降级链

`OrtQnnUpscaler.loadModel()` 先检查 `Build.VERSION.SDK_INT >= Build.VERSION_CODES.N`（API 24）——若低于 API 24 直接返回 `EnhanceBackend.DISABLED`，绝不加载 `ai.onnxruntime.*` 类或 `libonnxruntime.so`；API 24+ 按顺序尝试初始化，直到成功，并将实际生效后端写入 `EnhanceDiagnostics`：

1. **Tier 1：`QNN_HTP`（主路径 — 骁龙 Hexagon NPU）**
   - 条件：`arm64-v8a` + `libQnnHtp.so` 存在 + 高通平台探测（API 31+ 检查 `Build.SOC_MANUFACTURER`，API 23~30 回退检查 `Build.HARDWARE` / `Build.BOARD` 含 `qcom`/`sm`/`kona`/`lahaina` 等，或允许安全尝试探测并捕获 `OrtException`）。
   - 精度：`enable_htp_fp16_precision = "1"`（保持二次元平滑色块与细笔画文字，无 INT8 色带）。
2. **Tier 2：`QNN_GPU`（次选 — 骁龙 Adreno GPU）**
   - 触发场景：某外部导入 `.onnx` 包含 HTP 不支持的算子导致图编译失败或性能异常。
   - 配置：`backend_path = "libQnnGpu.so"`，`precision_mode = "fp16"`（如该版本 QNN 支持）。
3. **Tier 3：`ORT_CPU`（兜底 — XNNPACK / 多线程 CPU）**
   - 触发场景：非高通芯片或 QNN 驱动异常。
   - 配置：`setIntraOpNumThreads(4)`；在 UI 状态中明确标注“当前运行在 CPU 兜底模式（耗时较高）”，避免用户误以为是 NPU 性能。

---

### 3.3 固定 Tile 分块算法与 C++ JNI 零 GC 加速

#### 3.3.1 静态 Shape 契约与数学闭合的分块策略

由于 QNN HTP 要求静态输入 Shape 且任意漫画页长宽比多变（单页、跨页双开、条漫长图），统一采用 **固定 Tile 分块推理**：

- **默认静态输入规格**：`[1, 3, 256, 256]`（FP32, NCHW, RGB 归一化到 `[0.0, 1.0]`）→ 输出 `[1, 3, 512, 512]`（固定 2×）。
- **为什么默认选 `256×256` 而非 `512×512`**：
  1. 手机端漫画常见宽 `720~1080`，`256` 切块在边界处的无效填充浪费比 `512` 小得多；
  2. 单个 Tile 在 NPU 上的中间特征图激活更小，更易驻留 Hexagon VTCM 高速片上内存，单位像素吞吐往往更高；
  3. 切换不同 Tile 尺寸的模型时，`TilePlan` 直接从 ONNX `session.inputInfo` 动态读取 `tileSize = inputShape[2]`（支持 `128 / 256 / 512` 任意正方形静态模型）。
- **重叠裁切与数学闭合的 32px 线性羽化融合（`TilePlan.kt`）**：
  - 设输入 Tile 边长 $T$（默认 256），输入单侧扩边像素 $O$（默认 16），输入有效步长 $S = T - 2O = 224$（对应输出有效步长 $2S = 448$，输出 Tile 边长 $2T = 512$，输出单侧重叠带宽度 $2O = 32\text{ px}$）。
  - **切块坐标（行主序 `(ty, tx)` 遍历）**：
    - 第 $k$ 块在输入空间覆盖 $[kS - O,\; kS - O + T)$（超出 $[0, W) \times [0, H)$ 处做 **Edge Clamp 镜像钳位**，彻底杜绝黑边伪影），一直生成到满足 $2 \cdot (kS + T - O) \ge 2W$（即 $448k + 464 \ge 2W$）为止。
    - 对每块 NPU 输出 $2T \times 2T$（$512 \times 512$）：
      - 在与相邻块相接的**内侧边缘**，统一丢弃最外圈 $O = 16\text{ px}$ 卷积边界感受野失真带，保留内部有效区 $[16, 496)$（宽 $480\text{ px}$）；
      - 例如 Tile 0 输出 $[-32, 480)$ 裁为 $[0, 464)$，Tile 1 输出 $[416, 928)$ 裁为 $[432, 912)$ —— 两者在输出空间**严格重叠 $[432, 464)$，宽度精确为 $2O = 32\text{ px}$**！
      - 图像最外边界侧（左 $0$、上 $0$、右 $2W$、下 $2H$）直接裁去扩边部分。
      - 在 $32\text{ px}$ 重叠带上采用对称线性权重：对于重叠带内第 $i \in [0, 31]$ 个像素，新块权重 $w(i) = (i + 0.5) / 32.0$，前块权重 $1 - w(i)$，**任意像素总权重严格等于 `1.0`**。
  - **FP32 轻量条带融合（消除四角二次混合偏差，且不分配整图 Float 缓冲）**：
    - 4 块交汇的角落在直接在 `RGBA_8888` `uint8` 上做逐块覆盖混合时会产生 `uint8` 多次舍入与左/上邻块二次加权（破坏权重和 `1.0`）。
    - 因此 `sr_tile.cpp` 采用**按行主序的 FP32 双条带融合**：
      1. **块内水平融合**：复用 `colOverlapBuf`（`32 × 2T × 3` FP32 ≈ `192 KB`），当前 Tile 的左 `32px` 与上一 Tile 暂存的右 `32px` 在 FP32 域加权合并，同时将当前 Tile 的右 `32px` 写入 `colOverlapBuf`；此时整行已合成为水平无接缝的 FP32 条带。
      2. **行间垂直融合**：复用单个输出宽度条带 `rowStripBuf`（`2W × 32 × 3` FP32，常见漫画宽 `1080~2560` 时 `< 1 MB`，极端 `8192` 宽上限也仅 `3 MB`），上 `32px` 与上一 Tile 行留在 `rowStripBuf` 的底 `32px` 在 FP32 域加权合并后一次性写入 `dstBitmap`，同时将当前行底 `32px` 存入 `rowStripBuf`；中间非重叠行直接写入 `dstBitmap`。
  - **极小图快路径**：若原图宽高均 $\le T$，只需 1 次 NPU 调用（右下角 Edge Clamp 补齐至 $T \times T$，输出直接裁取 $2W \times 2H$），无重叠与条带拼接开销。

#### 3.3.2 Native C++ 零 GC 像素桥接（`app/src/main/cpp/sr_tile.cpp`）

直接编入现有 `libehviewer.so`（共享 `-Wl,-z,max-page-size=16384` 与 `jnigraphics`），复用原生内存与 `DirectByteBuffer`（输入 `256*256*3*4 = 768 KB`，输出 `512*512*3*4 = 3 MB`，另加 `< 3.2 MB` 原生侧条带复用缓冲）：

1. **Direct `ByteBuffer` 契约（关键避坑）**：
   - Android ART 虚拟机上，`ByteBuffer.allocateDirect(...).asFloatBuffer()` 返回的视图对象调用 `env->GetDirectBufferAddress()` 会返回 **`NULL`**。
   - 因此 `NativeTileBridge` 的 JNI 方法参数必须直接声明为 **`java.nio.ByteBuffer`**（通过 `ByteOrder.nativeOrder()` 分配）；推理输出侧直接传 `onnxTensor.byteBuffer`（ORT `OnnxTensor` 原生 Direct `ByteBuffer`），在 C++ 侧通过 `reinterpret_cast<float*>(env->GetDirectBufferAddress(buf))` 零拷贝访问。
2. **Bitmap 格式校验、Byte Stride 与透明通道（Premultiplied Alpha）处理**：
   - Kotlin 侧进入桥接前确保源图为 `Bitmap.Config.ARGB_8888`（若遇 `RGB_565`、`ALPHA_8` 或 Android 13+ 10-bit 图，先轻量 `copy(Bitmap.Config.ARGB_8888, false)`）；输出图创建为 `ARGB_8888`。
   - `sr_tile.cpp` 内部通过 `AndroidBitmap_getInfo` **强制校验 `info.format == ANDROID_BITMAP_FORMAT_RGBA_8888`**，并严格按字节行跨距 **`info.stride`** 寻址（禁止硬编码 `width * 4`）。
   - **预乘 Alpha 正确性**：
     - 当 `!srcBitmap.hasAlpha()`（绝大多数漫画扫描页）时，走无分支快路径：`uint8 RGB → float / 255.0f`，写回时 Alpha 固定 `255`；
     - 当 `srcBitmap.hasAlpha() == true`（透明贴纸/PNG）时，Android `RGBA_8888` 存储预乘 RGB：提取前先对 `A > 0` 像素做反预乘（`rgb_straight = rgb_premul / (A / 255.0f)`）再送入 SR 模型；写回 `dstBitmap` 时对原图 Alpha 做双线性 2× 采样得到 `A_out`，再重做预乘写回 `RGBA_8888`，避免透明边缘出现黑圈或白晕。
3. **核心 JNI 接口**：
   - `nativeExtractTileToNchwFloat(srcBitmap: Bitmap, dstByteBuffer: ByteBuffer, srcX: Int, srcY: Int, tileSize: Int, unpremultiplyAlpha: Boolean)`
   - `nativeBlendTileRowStripToBitmap(srcByteBuffer: ByteBuffer, srcBitmap: Bitmap?, dstBitmap: Bitmap, tileSize: Int, overlapOut: Int, dstX: Int, dstY: Int, validX0: Int, validY0: Int, validW: Int, validH: Int, hasLeftOverlap: Boolean, hasTopOverlap: Boolean, keepRightOverlap: Boolean, keepBottomOverlap: Boolean, applyAlphaFromSrc: Boolean, stripHandle: Long)`（`stripHandle` 托管复用的 `colOverlapBuf` + `rowStripBuf` C++ 结构体，空闲释放或 Session 销毁时释放）。
- **收益**：消除 Java 堆临时 `IntArray`/`FloatArray` 分配与 GC 掉帧，前后处理总耗时压低至 **< 5 ms/页**。

---

### 3.4 阅读器管线集成与 GL 原地无闪烁热替换

#### 3.4.1 统一接入点：`GalleryProvider`（含引用保活与 `mOriginCache` 双缓存）

在 `com.hippo.lib.glgallery.GalleryProvider` 中接入（自动覆盖在线阅读 `EhGalleryProvider`、本地文件夹 `DirGalleryProvider`、压缩包 `ArchiveGalleryProvider`）：

1. **缓存元数据与近期原图旁路缓存**：
   - 直接在 `ImageWrapper` 中增加只读属性 `String enhancedModelId`（原图为 `null`，增强图记录产出它的 `modelId`）。不使用独立的 `SparseArray`，确保长按页面「刷新」执行 `removeCache(page)` 时元数据自然同步失效。
   - 在 `GalleryProvider` 维护主显示缓存 `mImageCache`（LRU）之外，新增一个极轻量的**近期原图旁路缓存 `mOriginCache`**（`16~24 MB` LRU，仅保留最近 3~5 页静态非降采样原图 `ImageWrapper` 引用；`stop()` 时一并 `evictAll()`）。
   - **旁路缓存核心价值**：
     - **阅读内切换模型 A → B**：直接从 `mOriginCache` 取原图喂给 `EnhanceScheduler` 用模型 B 推理，**彻底杜绝从 `mImageCache` 取出 2× 图再放大成 4×**，且无需重新解码或重新解压 7z/RAR；
     - **阅读内关闭增强**：若命中 `mOriginCache`，直接发 `onPageEnhanced(index, origWrapper)` 原地切回原图，零等待、零闪黑；
     - **未命中 `mOriginCache` 需重拉解码时**：通过 `mSilentReloadIndices` 标记静默重拉，令 `SimpleAdapter.onPageWait` 跳过清屏动作，保留当前纹理直至新图就绪后再原地替换。
2. **引用计数安全时序（严禁先入 LRU 后 obtain）**：
   - 在 `GalleryProvider.notifyPageSucceed(int index, Image image)` 中：
     1. 构造 `ImageWrapper origWrapper = new ImageWrapper(image)`；
     2. 若符合增强条件，**必须在 `mImageCache.add(...)` 之前先执行 `origWrapper.obtain()`** 并将 `origWrapper` 存入 `mOriginCache` / 投递给 `EnhanceScheduler`（若跳过增强或入队失败则立即 `release()`，任务结束无论成功/取消/异常均在 `finally` 中 `release()`）——防止 `LruCache.put()` 触发 `trimToSize()` 同步驱逐刚加入的条目并立刻 `recycle()`！
     3. **`NotifyTask` 引用计数保护**：`notify(TYPE_SUCCEED / TYPE_ENHANCED, ...)` 将 `NotifyTask` 投递给 `GLRoot.addOnGLIdleListener` 前，必须对携带的 `ImageWrapper` 执行 `image.obtain()`；在 `NotifyTask.onGLIdle` 回调 `mListener` 后（包裹 `try ... finally`）执行 `image.release()`；在 `GalleryProvider.stop()` 或 `GLRoot` 销毁前取消未执行的 `NotifyTask` 时也释放已 `obtain` 的引用，消除后台投递与 GL 线程消费窗口期内的 `Bitmap.recycle()` 崩溃。
3. **命中缓存与翻页取消 / Generation 机制**：
   - `GalleryProvider.request(index)` 命中 `mImageCache` 时：先正常通知显示；若增强已开启、当前 `wrapper.enhancedModelId` 与选中模型不一致、且满足增强条件，优先取 `mOriginCache` 中的原图补提交增强任务（未命中 `mOriginCache` 且原图已被替换过时，触发静默重拉解码）。
   - `GalleryProvider` 持有唯一 `providerId` 与 `AtomicLong mEnhanceGeneration`：
     - `onCancelRequest(index)` 同步通知 `EnhanceScheduler.cancel(providerId, index)`；
     - `stop()` 时递增 `mEnhanceGeneration` 并取消本 `providerId` 下全部挂起任务，清理 `mImageCache` 与 `mOriginCache`；
     - 阅读器快捷菜单确认修改增强开关或模型后，调用 `mGalleryProvider.onEnhanceConfigChanged()`（注意：若同时因更改全屏模式触发了 `Activity.recreate()`，则跳过在即将销毁的实例上触发刷新），递增 `mEnhanceGeneration` 并原地刷新可见与缓存页，**无需退出重进阅读器**。

#### 3.4.2 调度优先级策略（`EnhanceScheduler`）

- 维护**单工作线程**（`Process.THREAD_PRIORITY_DEFAULT`，避免与 NPU 抢锁或多线程并发推理撑爆内存/触发热降频）。
- 维护由 `GalleryActivity` 实时同步的当前页码：
  - **初始化时机修复**：`GalleryActivity.onCreateView` 拿到 `startPage` 后**立即初始化调度器的 `currentIndex = startPage`**（防止首帧 `GalleryView.fill()` 早于 `onUpdateCurrentIndex()` 触发解码请求时产生优先级错位），后续由 `onUpdateCurrentIndex(index)` 实时更新。
- 队列出队规则（动态重排）：
  1. **最高优先级**：`index == currentIndex`（正在看的当前页）；
  2. **次高优先级**：`index == currentIndex + 1`（即将翻到的下一页）；
  3. **第三优先级**：`index == currentIndex - 1`（上一页）；
  4. **其余已绑定页**：按 `|index - currentIndex|` 升序。**不设置硬编码的 `|index - currentIndex| > 3` 自动丢弃阈值**（条漫 `ScrollLayoutManager` 常见 `720×300` 矮切条，单屏加缓冲窗可同时存在 6~10 个 `index`，硬丢弃会导致下半屏条漫无法增强）；统一由 `SimpleAdapter.onUnbind -> cancelRequest(index)` 精准取消离开缓冲窗的任务。
- **Tile 级可中断**：在一页的多个 Tile 推理循环之间检查 `cancelled || generationChanged`，用户快速连续翻页时，单个正在算的旧页在当前 Tile 完成后（~10ms 内）立即中止，瞬间让出 NPU 给新当前页。

#### 3.4.3 GL 原地无缝热替换（零闪烁、不丢缩放、无纹理泄漏）

现有 `ImageView.setImageTexture()` 会导致 300ms 闪烁与缩放重置，因此增加一条专用路径：

1. `GalleryProvider.Listener` 新增默认回调：
   ```java
   default void onPageEnhanced(int index, ImageWrapper image) {
       onPageSucceed(index, image);
   }
   ```
   并在 `GalleryProvider.NotifyTask` 中增加 `TYPE_ENHANCED = 5`。
2. `SimpleAdapter` 与 `GalleryPageView` 协同（托管待上传纹理防泄漏）：
   - `GalleryPageView` 新增 `mPendingEnhancedTexture` 字段，在 `unbindImage()` / `onUnbind()` 时同时清理并 `recycle()` 尚未替换上去的 `mPendingEnhancedTexture`；`ImageTexture.Uploader` 条目附带清理/取消回调，确保 `GalleryActivity.onDestroy -> mGalleryAdapter.clearUploader()` 时任何还在上传队列里的纹理也必定调用 `recycle()` 释放 `ImageWrapper` 引用与 GL 纹理。
   - `SimpleAdapter.onPageEnhanced(int index, ImageWrapper image)`：
     - 查找当前绑定页面 `GalleryPageView page = findPageByIndex(index)`；
     - 若 `page == null`（该页已滑出视野），仅保留在 `mImageCache` 中；
     - 若 `page != null` 且 `image.obtain()` 成功：创建 `ImageTexture enhancedTexture = new ImageTexture(image)`，绑定到 `page.setPendingEnhancedTexture(enhancedTexture)` 后提交给 `mUploader.addTextureWithReadyCallback(enhancedTexture, ...)`：**先在 GL Idle 后台将 2× 纹理块全部上传完毕**，再校验 `page.getIndex() == index && page.consumePendingIfMatch(enhancedTexture)` 后调用 `page.replaceImageInPlace(enhancedTexture)`（否则立即 `enhancedTexture.recycle()`）。
3. `ImageView.replaceImageTextureInPlace(ImageTexture newTexture)` 与缩放状态同步：
   - **最小缩放下限放宽**：将 `ImageView.SCALE_MIN` 从 `0.1f` 放宽至 `0.02f`（避免分屏/小窗或超宽跨页图 2× 后 `mScale` 折半低于 `0.1f` 触发手势夹紧跳大）。
   - 若当前 `mImageTexture == null` 或 `mScaleOffsetDirty == true`，退化走常规 `setImageTexture(newTexture)`；
   - 否则：
     - 解绑旧纹理回调并保存 `oldW = mTextureWidth`、`oldH = mTextureHeight`、`oldRatio = (float) oldW / oldH`；
     - 替换 `mImageTexture = newTexture`、`mTextureWidth = newTexture.getWidth()`、`mTextureHeight = newTexture.getHeight()`，绑定新回调并 `newTexture.start()`；
     - **保持屏幕矩形 `mDst` 完全不变**，按新纹理分辨率折算内部缩放因子：`mScale = mScale * ((float) oldW / mTextureWidth)`；
     - **不重启也不强行打断正在播放的 `mAlphaAnimation`**（若首帧淡入尚未结束让其自然完播，避免闪跳），**不置位 `mScaleOffsetDirty`**；
     - 若宽高比差值 `|newRatio - oldRatio| < 0.01f`，**不调用 `requestLayout()`**（彻底避免 `ScrollLayoutManager` 滚动位置跳动）；
     - 仅置位 `mPositionInRootDirty = true` 并 `invalidate()` 重绘，同时回调宿主通知 **`PagerLayoutManager` 同步折算其缓存的 `mScaleValue`（若当前页正在执行双击 `SmoothScaler` 动画，同步折算动画 `mStartScale / mEndScale / mLastScale` 或重算目标比例）**，随后安全回收旧 `ImageTexture`。

#### 3.4.4 内存与 OOM 安全边界 + `Image.kt` 完整修复

1. **修复 [Image.kt](../../app/src/main/java/com/hippo/lib/image/Image.kt) 已知缺陷（Phase 2 前置必修）**：
   - 将 L126 `val isRecycled = mObtainedDrawable == null` 修复为动态计算属性 `val isRecycled: Boolean get() = mObtainedDrawable == null`；
   - 修复 L171 `release()` 条件写反 Bug：`if (mReferences <= 0 && isRecycled)` 修正为 `if (mReferences <= 0 && !isRecycled) recycle()`（与 `ImageWrapper` 及缩略图 `ImageBitmapHelper` 对齐）；
   - 将 L33 构造属性 `val release: () -> Unit? = {}` 重命名为 `private val onRelease: () -> Unit? = {}`，修复 L145 `recycle()` 末尾调用 `release()` 时命中自身 `fun release()` 成员函数而非回调的遮蔽问题；
   - 新增 `val wasDownsampled: Boolean`（记录 `ImageDecoder` / `BitmapFactory` 解码阶段是否因 `sampleSize > 1` 触发过降采样——**已降采样的超大图跳过 2× 超分**，避免先缩半再花 NPU 算力放大回去）；
   - 新增 `@Synchronized` 保护的 `fun withSoftwareBitmap(action: (Bitmap) -> T): T?`（仅对非动图、非硬件纹理、未回收且为 `BitmapDrawable` 时在 `Image` 锁保护下安全读取像素，防止读写期间并发 `recycle()`）；
   - 新增 `Image.decodeAnimatedPreScaled(bytes)`（`DirectByteBuffer` + `ALLOCATOR_SOFTWARE` 原尺寸解码 2× Animated WebP 避免二次降采样）与 `Image.decodeAnimatedSourceBytes(bytes)`（供 `ArchiveGalleryProvider` 保留压缩包内 GIF / Animated WebP 多帧播放），并修复 `updateBitmap()` 透明帧清底与 `setBounds`。
2. **动态缓存上限与防 OOM 尺寸安全边界**：
   - 原 `GalleryProvider.ImageCache` 上限固定为 `clamp(totalMem / 16, 32MB, 128MB)`。在开启增强时（`AndroidManifest.xml` 已启用 `android:largeHeap="true"`，且目标包仅构建 `arm64-v8a`），可将 `ImageCache` 上限动态放宽至 `clamp(totalMem / 16, 48MB, min(OSUtils.getAppMaxMemory() / 4, 256MB))`；
   - **硬防 OOM 保护（不可绕过）**：
     - 解码阶段已降采样（`image.wasDownsampled == true` 或文件超过 `10 MiB` 原尺寸阈值）直接跳过；
     - 2× 输出单帧总像素 `(2W) * (2H) > 16_777_216`（即单张输出 `ARGB_8888` > `64 MB`，等效 `4096×4096`）、输出字节数 **`> mImageCache.maxSize() / 2`**（防止低内存设备单图刚进 `LruCache.put()` 就触发 `trimToSize()` 自我驱逐）、或输出单边 `> 8192 px` → **自动跳过增强**；
     - **动图专项保护**：多帧 GIF / Animated WebP 通过 `sr_anim.cpp`（复用 `gif/dgif_lib.c` + `libwebp` `WebPAnimDecoder`/`WebPAnimEncoder`）每次仅持有一帧源码与一帧 2× 画面（并合并连续相同帧跳过重复 NPU 推理），且受 **`MAX_ANIMATED_FRAMES = 180` 帧** 与 **全序列累计输出像素 `≤ 240_000_000` (`SKIPPED_TOO_MANY_FRAMES`)** 双重约束。
   - **高清原图默认策略**：设置默认值为 `"0"`（不按分辨率跳过，全部未降采样图片执行固定 2×，仅受上述硬上限保护）；同时提供可选省电档位：`短边 ≥ 1080px 自动跳过` / `短边 ≥ 1440px 自动跳过`。
3. **生命周期与内存压力响应**：
   - `ImageEnhanceManager` 维护活跃 `GalleryProvider` 计数（`onProviderStarted()` / `onProviderStopped()`）：仅当活跃计数归零（真正退出阅读器而非配置变更 `recreate()`）并持续空闲 60 秒后，在后台释放 ORT Session 与原生条带/Direct 缓冲；
   - 在 `EhApplication.onTrimMemory(level)` 中联动通知 `ImageEnhanceManager.onTrimMemory(level)`：`level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND`（或 `TRIM_MEMORY_RUNNING_CRITICAL`）时立即触发缓存与 Session 清理。
4. **独立 2× 磁盘缓存与仅磁盘向后预超分（`EnhanceDiskCache` + `AnimatedImageDetector` + `AnimatedPageUpscaler`）**：
   - **独立磁盘缓存目录（`cacheDir/image_enhance`，容量 `clamp(readCacheSize * 2, 320 MB, 1024 MB)`）**：静态 2× 结果以 WebP Q92 编码、动图 2× 结果以 Multi-frame Animated WebP Q88 编码落盘至 `EnhanceDiskCache`（key 为 `v1|{galleryKey}|p={index}|m={modelId}`），与原图缓存 `cache/image` 及下载目录完全隔离，不篡改原图文件；再次打开同一页时经由 `EnhanceDiskCache.decodeImage` 直接无降采样解码（静图 `inScaled = false, ARGB_8888`，动图 `Image.decodeAnimatedPreScaled`），不重复耗费 NPU 算力。
   - **仅限磁盘已有原图的向后预超分（静图与动图策略一致）**：当 `currentIndex` 推进、画廊数据就绪或 `SpiderQueen` 将后续页面下载落盘时，扫描 `(currentIndex .. currentIndex + preloadCount]` 窗口内**已在本地磁盘**（下载目录 / 原图缓存 / 本地文件夹 / 本地压缩包）的静态与多帧动图页面（经 `AnimatedImageDetector.isAnimatedGifOrWebp` 与 `ImageSizeGuard`、`wouldImageDecodeDownsample` 校验），以低优先级（`isPreload = true`，绑定其它页到达时让路并支持切片级抢占；若当前已在预超分同一页则允许其落盘完成再秒命中缓存）完成 2× 推理并写入 `EnhanceDiskCache` 后立即释放临时位图，**不向 `GalleryProvider.mImageCache` 写入视口外位图或动图对象**；内存与原图网络预载仍完全沿用 `PagerLayoutManager` / `ScrollLayoutManager` 与 `SpiderQueen` 既有机制。

#### 3.4.5 动图视频编码思想时序超分优化（`TemporalFrameAnalyzer` + `sr_anim.cpp` + `sr_tile.cpp`）

针对连续帧画面存在大量静态背景、循环姿态（眨眼/张嘴 ping-pong）、GIF 调色板/有序抖动以及相机整数平移的痛点，借鉴视频编码（I/P 帧、参考帧环、宏块去抖差分、全局运动估计 GME、子区域增量编码）重构动图超分管线：

1. **抗抖动 `8×8` 宏块差分 & 无漂移 Anchor 基准**：
   - 原生 C++ (`nativeAnalyzeFrameDiff`) 按 `8×8` 源码宏块结合 **2×2 四像素均差（抵消 GIF Bayer 抖动）** + **像素峰值触发（保留 `1 px` 高光/细笔画/字母变化）** + **Alpha 边缘精确触发（`|ΔA| ≥ 2`）**；按容器格式自适应阈值（`AnimHeader.FORMAT_GIF` 抗抖动，`FORMAT_WEBP` 高保真）；
   - 对比基准始终为产生当前槽位 `2×` 输出的 `anchorSrc`，且仅在重新推理的核心脏区同步刷新 `anchorSrc`，将 P 帧累计误差严格锁在单步阈值内，无需周期性强制重刷 I 帧。
2. **内存受限多参考帧环（`ReferenceFrameRing`，`Golden + Recent Ring`）**：
   - 按 `MAX_REF_CACHE_BYTES = 48 MiB`（`bytesPerSlot = 20 × W × H`，槽位数 `K ∈ [1, 4]`）惰性分配，槽位 `0` 长期锁定 Golden Base 首帧，槽位 `1..K-1` 环形维护最近状态；
   - 基于 `16×16` 加权亮度+透明度 64-bit 帧签名快速排序，对所有 `K ≤ 4` 候选槽位执行精确 `8×8` 核验并在全匹配时立即终止（解决小区域变化指纹碰撞）：连续一致走 `CoalesceWithPrevious`（`0` NPU 推理），命中历史姿态走 `ReferenceSlotHit`（`0` NPU 推理直接复用 2× 位图）。
3. **相机整数平移全局运动估计（`GME`, `nativeEstimateGlobalMotion`）**：
   - 当相对上一帧脏块超过 `35%` 且 `TilePlan.tileCount ≥ 4` 时，先在 `4×` 盒滤波下采样亮度图粗搜，再回全分辨率做 `[−32, +32]` 整数 `±3 px` 精搜；仅当新位移将脏 Grid Tile 数削减 `≥ 2` 且 `≥ 25%` 时采纳；
   - 以精确整数像素 `memmove`（`nativeCopyOrShiftBitmap`）同步平移 `anchorSrc` `(dx, dy)` 与 `refOut` `(2dx, 2dy)`（零重采样模糊、严格平移等变），仅对新暴露边缘（含 `16 px` 感受野保护）与前景残差跑 NPU。
4. **单块动态 ROI 快速路径 & 二维单位分解局部网格融合（`sr_tile.cpp`）**：
   - **单块动态 ROI（`SingleTileRoi`）**：即使局部运动横跨静态 `256×256` 网格十字接缝，只要外扩 `16 px` 羽化与 `16 px` 感受野边界仍能装入单块 `tileSize × tileSize`，即通过 `nativeBlendRoiToBitmap` 仅跑 **1 次 NPU 切片**并按非边缘侧 `32 px` 线性斜坡羽化回贴；
   - **2D Partition-of-Unity 局部网格融合（`PartialGridTiles`）**：多处分散脏区仅对与脏块外扩 `overlapIn` 相交的 Tile 执行 NPU，未选中 Tile 耗时 `0` 次 NPU 推理；`sr_tile.cpp` 在 `SrStripContext` 维护 4 通道 `(wR, wG, wB, W)` 行/列条带并在像素 flush 阶段混合 `(1 - V_W) * C_ref + V_RGB`，支持任意 L 形、棋盘格与 T 型接缝无缝叠加（包括透明通道预乘往返）。
5. **零分配增量 WebP 编码与 `-O3` 原生编解码加速**：
   - `AnimEncoderCtx` 在打开编码会话时预分配持久 `WebPPicture`，后续 P 帧经 `nativeAnimEncoderAddFrameRegion` 仅对更新子矩形做 Premultiplied RGBA → Straight ARGB 转换，同时 `libwebp`、`sr_tile.cpp`、`sr_anim.cpp` 启用 `-O3` 编译，并依据脏区域面积自动选择 `cfg.method = 0 / 1`。

---

## 4. 模型可选机制与离线导出规范

### 4.1 统一 `.onnx` 模型契约

任何内置或用户自行导入的 `.onnx` 模型，导入校验器（`EnhanceModelRegistry.validateModel`）先进行基础防护，再通过 ORT 读取元信息校验：

1. **导入前置防护**：读取 SAF `OpenableColumns.SIZE`（或流拷贝计数器），拒绝超过 `100 MB` 的异常大文件（防止误选大型文件撑爆私有存储）；
2. **轻量会话校验（严禁挂载 QNN EP）**：校验阶段统一使用 `OrtSession.SessionOptions().apply { setOptimizationLevel(OptLevel.NO_OPT) }` 在纯 CPU 上瞬间解析计算图元信息，**绝不触发 HTP 图编译或阻塞 UI**；
3. **输入输出契约校验**：
   - 输入数量为 `1`，输出数量为 `1`；
   - 输入 Tensor 类型为 `FLOAT`（FP32），维度为 4D `[1, 3, H, W]`，且 `H == W` 为正整数静态维度（如 `256` 或 `512`，拒绝动态维度 `-1`）；
   - 输出 Tensor 类型为 `FLOAT`，维度为 `[1, 3, 2*H, 2*W]`（严格校验固定 2×）；
   - 数值范围约定为 RGB `[0.0, 1.0]`。

> 校验不通过时，删除临时文件并明确向用户提示具体原因（例如：“该模型放大倍率为 4×，当前仅支持固定 2× 模型”或“该模型输入为动态尺寸，请导出静态 Shape 如 1×3×256×256”）。

### 4.2 首批可选模型池（已锁定）

| 模型 ID | 显示名称 | 分发方式 | 来源架构 | 输入/输出 Shape | 体积 | 适用特点 |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| `animevideo_v3_x2` | **AnimeVideo v3 (极速均衡)** | **APK 内置（默认）** | `realesr-animevideov3` (`SRVGGNetCompact` + 尾部 `AvgPool2d(2,2)` 精确 2×) | `1×3×256×256` → `1×3×512×512` | 2.38 MiB (2,498,231 B) | 默认首选；`BSD-3-Clause`，纯 3×3 卷积 + PReLU + DepthToSpace + AveragePool，常规文字与二次元线条极稳 |
| `animejanai_compact_x2` | **AnimeJaNai Compact (文字/线条保真)** | **APK 内置** | `2x-AnimeJaNai HD V3 Compact` (原生 2×) | `1×3×256×256` → `1×3×512×512` | 2.30 MiB (2,412,415 B) | 动漫/漫画社区高口碑权重（`CC-BY-NC-SA-4.0`），对细小文字笔画和网点更保守、涂抹感极低 |
| `realcugan_conservative_x2` | **Real-CUGAN 保守模式 (细节保留)** | 外置按需导入 | `Real-CUGAN up2x-latest-conservative` | `1×3×256×256` → `1×3×512×512` | ~4–6 MB | 原生 2× 动漫模型，保守档不破坏细笔画；可通过导出脚本生成后自行导入 |
| *(用户导入)* | 用户自定义模型名 | 外部 SAF 导入 | 任意满足 §4.1 契约的 2× `.onnx` | 动态识别静态 `H×W` | ≤ 100 MB | 通过系统文件选择器（SAF `ACTION_OPEN_DOCUMENT`）拷贝至 `files/enhance_models/custom/` |

> **APK 体积与开源合规**：安装包 `assets/enhance_models/` 内置上述 2 个核心轻量模型（合计约 `4.68 MiB`），同时开放「导入本地 `.onnx` 模型」入口。Phase 0 已核查上游许可条款：`realesr-animevideov3` 为 **`BSD-3-Clause`**，`2x-AnimeJaNai_HD_V3_Compact` 为 **`CC-BY-NC-SA-4.0`**（非商用 + 相同方式共享），完整署名声明已随包内置于 `assets/enhance_models/THIRD_PARTY_NOTICES.md` 与 `manifest.json`。

### 4.3 配套离线导出脚本规范（`tools/export_sr_onnx/`）

为保证模型导出可复现且 QNN HTP 零算子兼容问题，已在仓库新增 `tools/export_sr_onnx/` 目录：
- 提供 `export_sr_2x.py` 与 `prepare_builtin_models.py` 将官方 `.pth` 转为 **opset 17 + `ir_version <= 9` + 单文件无外部 `.data` + 静态 `[1, 3, 256, 256]` + `onnxsim` 简化** 的标准 `.onnx`（对官方 `realesr-animevideov3` 这类原生 4× 紧凑视频模型支持 `--allow-4x-downsample` 在尾部拼接 `AvgPool2d(2, 2)` 导出标准 2× 输出，对应 `realesr-animevideov3-x2` 语义）；
- 明确检查算子集：避免动态控制流算子（`If` / `Loop` / `Scan` / `NonZero`），在导出脚本中自带 `onnxruntime` CPU 数值一致性自检（PyTorch 输出 vs ONNX 输出最大误差 `< 1e-4`）。

---

## 5. 设置持久化与 UI 交互设计

### 5.1 `Settings.java` 新增配置项

| Key | 存储类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `image_enhance_enabled` | `boolean` | `false` | 2× 画面增强总开关（默认关闭，用户主动开启） |
| `image_enhance_model_id` | `String` | `"animevideo_v3_x2"` | 当前选中的模型 ID（删除当前选中的自定义模型时自动回退为 `"animevideo_v3_x2"`） |
| `image_enhance_perf_mode` | `String` | `"burst"` | NPU 性能档位：`burst`（极速）/ `balanced`（均衡控温） |
| `image_enhance_skip_high_res_threshold` | **`String`** | **`"0"`** | 可选跳过高清阈值（短边像素：`"0"` / `"1080"` / `"1440"`）；因项目 `com.hippo.preference.ListPreference` 固定以 `persistString` 存储，`Settings.java` 必须使用 **`getIntFromStr` / `putIntToStr`** 读写，避免 `ClassCastException` |
| `image_enhance_preload_count` | **`String`** | **`"5"`** | 向后预超分数量（`0 / 3 / 5 / 10 / 20 / 50`，仅扫描本地磁盘已有静态与动图原图并写入 `EnhanceDiskCache`；同样使用 `getIntFromStr` / `putIntToStr` 读写） |

### 5.2 全局设置页（`ReadFragment` / `read_settings.xml`）

在「设置 → 阅读」页面底部新增 `androidx.preference.PreferenceCategory`（「画面增强 (2× AI 超分)」，兼容 [BasePreferenceFragmentCompat.java](../../app/src/main/java/com/hippo/ehviewer/ui/fragment/BasePreferenceFragmentCompat.java) 的 `PreferenceGroup` 递归样式遍历）：
1. **启用 2× 画面清晰度增强**（`com.hippo.preference.SwitchPreference`）
2. **增强模型选择**（`com.hippo.preference.ListPreference`，动态列出内置模型 + 用户已导入的外部模型）
3. **导入外部 `.onnx` 模型**（`androidx.preference.Preference`，通过 `ActivityResultContracts.OpenDocument` 拉起 SAF 文件选择器，自动校验并加入模型列表）
4. **NPU 性能模式**（`com.hippo.preference.ListPreference`：极速 `burst` / 均衡控温 `balanced`）
5. **跳过已高清图片阈值**（`com.hippo.preference.ListPreference`：不限制 `"0"` / 短边 ≥ 1080px `"1080"` / 短边 ≥ 1440px `"1440"`）
6. **向后预超分数量（仅限磁盘已有原图）**（`com.hippo.preference.ListPreference`：`0 / 3 / 5 / 10 / 20 / 50`，默认 `5`）
7. **运行状态与模型 / 缓存管理**（`androidx.preference.Preference`，摘要实时展示后端、`ep_cache`、超分磁盘图缓存与最近耗时；点击弹出选项：查看完整运行诊断信息、清理 NPU 编译缓存、清理超分图片磁盘缓存或删除已导入自定义模型；删除当前激活模型时自动回退默认模型 `"animevideo_v3_x2"`）

### 5.3 阅读器内快捷菜单（`GalleryActivity` / `dialog_gallery_menu.xml`）

在阅读器内点击屏幕中上唤出的菜单中新增两项紧凑控件（参考现有 `SwitchCompat` + `CuteSpinner` 风格）：
1. **2× 画面清晰度增强**（`SwitchCompat`）
2. **增强模型**（`CuteSpinner`，仅在开关打开时可用，动态填充全部可用模型；构造动态 `ArrayAdapter` 时必须显式传入 `R.layout.item_cute_spinner_item` 与 `androidx.appcompat.R.layout.support_simple_spinner_dropdown_item`，确保深色/纯黑阅读主题下文字对比度正常）

**交互反馈约定**：
- 在阅读器菜单点击「确定」更改开关或切换模型后：若同时因 `readingFullscreen` 变更触发 `recreate()`，则跳过在旧实例上的冗余刷新（由新 Activity 实例直接按新配置加载）；否则立即触发 `mGalleryProvider.onEnhanceConfigChanged()`，优先利用 `mOriginCache` 原地无缝热切换，**用户当场看到清晰度变化，无需退出重进阅读器**。
- **首次在线编译提示**：当某模型尚未生成本地 QNN EPContext 缓存时，后台线程启动编译，弹出一次轻量 `Toast`（如「正在为当前芯片初始化 NPU 模型缓存，首次需数秒…」），**期间原图正常浏览不阻塞**；编译完成后自动对当前页补做增强并原地切换。

---

## 6. 关键风险与缓解矩阵

| 风险 | 严重度 | 缓解策略 |
| :--- | :---: | :--- |
| `onnxruntime-android-qnn` AAR 内缺特定 Hexagon v79 Skel/Stub 库 | 高 | Phase 0 优先引入高通官方 `com.qualcomm.qti:qnn-runtime` 配套 AAR 并实查解包 `.so` 列表与骁龙 8 Elite 真机日志，文档化精确版本 |
| Android FastRPC 找不到 Skel 库导致 HTP 初始化失败 | 高 | 开启 `useLegacyPackaging = true` 保证 `.so` 落盘 `nativeLibraryDir`，并调用 `Os.setenv("ADSP_LIBRARY_PATH", ...)`；失败自动降级 `QNN_GPU → ORT_CPU` 并记录诊断原因 |
| 16KB 页对齐与 Hexagon Skel / 第三方 `.so` 冲突 | 中高 | `useLegacyPackaging = true` 规避非 ARM64 Skel 文件未压缩 APK 告警；Phase 0 使用 `llvm-readelf -l` 核查全部 ARM64 `.so`（含 `libehviewer.so`、`libimage.so`、`libonnxruntime.so`、`libQnn*.so`）的 `PT_LOAD` `Align == 0x4000` |
| `ep.context_embed_mode=0` 临时改名导致缓存加载必败 | 高 | 在 `tmp_{uuid}/` 临时子目录用**最终文件名**编译生成，完成后保持 `.onnx` 与 `.bin` 原名不变原子移入正式缓存目录 |
| API 23~30 访问 `Build.SOC_MODEL` 崩溃或 Lint 拦截 | 高 | 严格加 `Build.VERSION.SDK_INT >= Build.VERSION_CODES.S` 守卫，低版本回退 `Build.HARDWARE` + `Build.BOARD` |
| `NotifyTask` 或缓存驱逐导致异步读取已回收 `Bitmap` | 高 | 完整修复 `Image.kt`（动态 `isRecycled`、L171 反向条件、L33 `release` 同名遮蔽、锁互斥）；`NotifyTask` 入队 `obtain` / 出队 `release`；先 `obtain` 后 `mImageCache.add` |
| 切模型/关开关导致黑屏转圈或 4× 重复叠加 | 高 | 维护 `16~24 MB` 轻量 `mOriginCache` 保留近期原图供零等待回切/重推理；未命中时静默重载不清空当前纹理 |
| Tile 拼接接缝 / 四角二次混叠 / 透明边黑晕 | 中 | `32px` 重叠区在 C++ 侧用 `colOverlapBuf` + `rowStripBuf` 做 FP32 双线性权重（精确合一），`ByteBuffer` 传参并支持 Premultiplied Alpha 往返转换 |
| 热替换闪烁、缩放失步或待上传纹理泄漏 | 中 | 托管 `mPendingEnhancedTexture` 确保 `unbind`/`onDestroy` 回收；`SCALE_MIN` 降至 `0.02f`；同步 `PagerLayoutManager.mScaleValue` 与 `SmoothScaler`；不重播首帧淡入、同宽高比不触发 `requestLayout` |
| 大图/长条漫 2× 导致缓存击穿或 OOM | 高 | 跳过 `wasDownsampled` 大图；硬上限 `≤ 64 MB`、`≤ mImageCache.maxSize()/2` 且单边 `≤ 8192 px`；动态扩展 arm64 `largeHeap` 缓存上限；Provider 计数归零 60s 释放 Session |

---

## 7. 测试与验收标准

### 7.1 自动化 JVM 单元测试（`app/src/test/java/com/hippo/ehviewer/enhance/`）

1. **`TilePlanTest`**：覆盖小图（`< 256`）、整除尺寸（`512×512`）、非整除任意尺寸（`723×1019`）、极窄长条漫（`600×3200`）的 Tile 数量、重叠区域 `32px` 覆盖完整性（四角及内部任意输出像素权重和精确为 `1.0`）、边界 Clamp 安全性。
2. **`EnhanceSchedulerTest`**：验证 `startPage` 初始化优先级、当前页插队、同屏多条漫页不被误丢弃、`onUnbind/cancel` 取消、切换模型后 `generation` 隔离、异常不杀死工作线程。
3. **`EnhanceModelRegistryTest`**：验证内置清单解析、`NO_OPT` 校验逻辑、外部模型 2× 静态 Shape 校验（拒绝 4×、拒绝动态维、拒绝超 `100 MB`、拒绝损坏文件）、API < 31 / ≥ 31 兼容缓存 Key 计算与失效判定。
4. **`ImageSizeGuardTest`、`AnimatedPageUpscalerTest` & `TemporalAnimatedUpscalerTest`**：验证动图（含帧数 `MAX_ANIMATED_FRAMES = 180` 与总输出像素 `240M` 保护）、`wasDownsampled` 跳过、`min(64MB, cacheMaxSize/2)` 与 `8192px` 防 OOM 边界、GIF `2×2` Bayer 抖动去重 vs 高反差/渐变腮红触发、`ReferenceFrameRing` 多槽复用、跨接缝 `SingleTileRoi`、L 形/棋盘格 `PartialGridTiles` 融合、`GME` 整数平移补偿与中断回收。
5. **`ImageLifecycleTest`（Robolectric）**：验证 `Image.kt` 动态 `isRecycled`、`release()` 计数归零正确回收、不与 `onRelease` lambda 冲突（注意因上游 `app/build.gradle` 使用 `robolectric:4.2.1` 而 `targetSdkVersion=30`，新 Robolectric 测试须显式标注 `@Config(sdk = [28], manifest = Config.NONE)`，并使用 `--tests "com.hippo.ehviewer.enhance.*"` 验证新增增强单测）。

### 7.2 骁龙 8 Elite 真机验收指标（手动实测）

| 验收项 | 验收标准 |
| :--- | :--- |
| **NPU 命中验证** | 诊断信息确认生效后端为 `QNN_HTP (FP16)`，Logcat 无频繁 CPU 回退算子告警 |
| **首次在线编译 & 二次缓存命中** | 首次加载单个 2.5MB 模型编译 `< 10 s` 且不卡 UI；重启 App 二次加载命中 EPContext 缓存 `< 500 ms` |
| **在线推理耗时** | 骁龙 8 Elite 上 `540×760 → 1080×1520` 单页端到端 `< 250 ms`；`720×1024 → 1440×2048` 单页 `< 450 ms`（预载页翻页时接近 0ms 感知延迟） |

### 7.3 骁龙 8 Elite (`SM8750`, `QNN_HTP`, `cacheHit=true`) 时序动图实测数据（2026-12-03）

| 测试动画样张 | 分辨率变化 / 帧数 | 命中路径分布 | NPU 切片数 / 基准 | 实测端到端耗时 | 输出体积 | 全帧时间戳对齐 PSNR (`min` / `avg`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `001_talking_dither.gif`（含 Bayer 抖动 + 跨接缝 80×80 说话循环） | `640×640 → 1280×1280` (`20` 帧) | `i=1, roi=2, refHits=10, skippedDup=7` | **`11 / 180`** (**-93.9%**) | **`330 ms`** | `51,634 B` | **`47.53 dB` / `47.63 dB`** (`13` 输出帧) |
| `002_camera_pan.webp`（垂直平移 `dy=-4 px/帧`） | `512×640 → 1024×1280` (`12` 帧) | `i=1, p=11, gme=11` | **`42 / 108`** (**-61.1%**) | **`957 ms`** | `994,868 B` | **`40.42 dB` / `40.85 dB`** (`12` 输出帧) |
| `003_alpha_sticker.gif`（透明通道 + 摆动徽章 + 姿态复用） | `384×384 → 768×768` (`9` 帧) | `i=1, roi=2, refHits=6` | **`6 / 36`** (**-83.3%**) | **`121 ms`** | `42,490 B` | **`43.92 dB` / `43.94 dB`**（叠白底，透明率 `68%`） |
| `004_dual_corner.webp`（双角独立变化触发非 GME 局部网格融合） | `640×640 → 1280×1280` (`10` 帧) | `i=1, p=2, refHits=7` | **`13 / 90`** (**-85.6%**) | **`427 ms`** | `155,668 B` | **`45.37 dB` / `45.40 dB`** (`10` 输出帧) |
| **视觉与文字质量** | 用含密集小号中日文对话的二次元漫画页对比：`2x-AnimeJaNai` / `realesr-animevideov3` 清晰度明显提升、无鬼画符乱码、渐变天空无明显色带、透明图无黑边、Tile 拼接处肉眼无接缝 |
| **交互无感体验** | 翻页模式（左到右/右到左）与条漫模式（上到下，含单屏多矮条图）热替换无闪烁、不丢缩放比例、不跳滚动条；阅读内切模型/关开关无黑屏转圈、无 4× 叠加；连续快速翻阅 50 页无 OOM、退出阅读 60s 后 Native 内存回落 |
| **可迁移与降级** | 关闭增强或换至无 QNN 设备（如模拟器/非高通机型）正常阅读零崩溃；外部导入合规 `.onnx` 可直接切换生效 |
