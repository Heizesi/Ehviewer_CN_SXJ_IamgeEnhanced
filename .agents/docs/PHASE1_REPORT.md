# Phase 1 阶段开发报告：Native Tile 桥接与 ORT + QNN 推理引擎

> **交付日期**：2026-12-02  
> **阶段状态**：已完成并通过 Phase 1 全部自动化门禁（`com.hippo.ehviewer.enhance.*` 14/14 单元测试通过 + Debug APK 编译打包通过 + `libehviewer.so` 16KB 页对齐与 4 个 JNI 符号验证通过 + Phase 1 文件 Lint `0 Error / 0 Warning`）

---

## 1. 本阶段新增与修改文件清单

| 类型 | 文件路径 | 说明 |
| :--- | :--- | :--- |
| 构建配置 | [`app/src/main/cpp/CMakeLists.txt`](../../app/src/main/cpp/CMakeLists.txt) | 将 `sr_tile.cpp` 编入 `libehviewer.so`（保留 `-Wl,-z,max-page-size=16384` 与 `jnigraphics`） |
| Native C++ | [`app/src/main/cpp/sr_tile.cpp`](../../app/src/main/cpp/sr_tile.cpp) | `SrStripContext`、`nativeAllocStripBuffer`、`nativeFreeStripBuffer`、`nativeExtractTileToNchwFloat`、`nativeBlendTileRowStripToBitmap` |
| 日志兼容 | [`app/src/main/java/com/hippo/ehviewer/enhance/EnhanceLog.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceLog.kt) | 兼容纯 JVM 单测的 `android.util.Log` 安全包装 |
| 后端枚举 | [`app/src/main/java/com/hippo/ehviewer/enhance/EnhanceBackend.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceBackend.kt) | `QNN_HTP` / `QNN_GPU` / `ORT_CPU` / `DISABLED` 与中英文显示标签 |
| 配置守卫 | [`app/src/main/java/com/hippo/ehviewer/enhance/EnhanceConfig.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceConfig.kt) | `EnhanceConfig` 配置快照与 `ImageSizeGuard`（动图/降采样跳过、64 MB / 8192 px / 半缓存防 OOM 上限与可选短边阈值） |
| 模型元数据 | [`app/src/main/java/com/hippo/ehviewer/enhance/EnhanceModelSpec.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceModelSpec.kt) | `ModelSource`（`BUILTIN` / `CUSTOM`）与 `EnhanceModelSpec` |
| 诊断统计 | [`app/src/main/java/com/hippo/ehviewer/enhance/EnhanceDiagnostics.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceDiagnostics.kt) | 线程安全运行时状态统计与 `EnhanceDiagnosticsSnapshot` |
| 分块几何 | [`app/src/main/java/com/hippo/ehviewer/enhance/TilePlan.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/TilePlan.kt) | 行主序 `(ty, tx)` 分块、小图单块快路径、Edge Clamp 坐标及严格 `32px` 对称线性融合几何 |
| JNI 桥接 | [`app/src/main/java/com/hippo/ehviewer/enhance/NativeTileBridge.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/NativeTileBridge.kt) | Native 库懒加载、Direct `ByteBuffer` `Workspace` 复用、`HARDWARE` / 非 `ARGB_8888` 位图转换 |
| 环境探测 | [`app/src/main/java/com/hippo/ehviewer/enhance/QnnRuntimeEnv.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/QnnRuntimeEnv.kt) | API 24+/31+ 守卫、ARM64 探测、`ADSP_LIBRARY_PATH` 注入、`libQnnHtp.so` / `libQnnGpu.so` 检测 |
| 模型管理 | [`app/src/main/java/com/hippo/ehviewer/enhance/EnhanceModelRegistry.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceModelRegistry.kt) | `manifest.json` 解析、内置模型按需解包 SHA-256 校验、SAF `≤ 100 MB` 导入与纯 CPU `NO_OPT` 2× 静态 Shape 契约验证、EPContext 缓存管理 |
| 推理引擎 | [`app/src/main/java/com/hippo/ehviewer/enhance/OrtQnnUpscaler.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/OrtQnnUpscaler.kt) | Pinned Direct `ByteBuffer` `OnnxTensor` 零拷贝推理、两阶段 `tmp_{uuid}/` 原子 EPContext 缓存及 `QNN_HTP → QNN_GPU → ORT_CPU` 自动降级 |
| 并发调度 | [`app/src/main/java/com/hippo/ehviewer/enhance/EnhanceScheduler.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceScheduler.kt) | 单工作线程、基于 `startPage` / `currentIndex` 的动态优先级重排、保留远距条漫切条、Tile 级取消与 `onFinally` 单次回调保障 |
| 单例门面 | [`app/src/main/java/com/hippo/ehviewer/enhance/ImageEnhanceManager.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/ImageEnhanceManager.kt) | Java 友好单例门面、`GalleryProvider` 活跃计数与 60s 空闲释放、`onTrimMemory` 清理联动 |
| 单元测试 1 | [`app/src/test/java/com/hippo/ehviewer/enhance/TilePlanTest.kt`](../../app/src/test/java/com/hippo/ehviewer/enhance/TilePlanTest.kt) | 验证多尺寸 Tile 覆盖与 FP32 双条带混合权重和（含四角交汇点精确等于 `1.0`） |
| 单元测试 2 | [`app/src/test/java/com/hippo/ehviewer/enhance/EnhanceSchedulerTest.kt`](../../app/src/test/java/com/hippo/ehviewer/enhance/EnhanceSchedulerTest.kt) | 验证 `initStartPage`、`onUpdateCurrentIndex` 插队、远距条漫不丢弃、Tile 级取消、`generation` 隔离与异常恢复 |
| 单元测试 3 | [`app/src/test/java/com/hippo/ehviewer/enhance/EnhanceModelRegistryTest.kt`](../../app/src/test/java/com/hippo/ehviewer/enhance/EnhanceModelRegistryTest.kt) | 验证真实资产 SHA-256、2× 静态契约拒绝/通过规则、`100 MB` 导入上限、EPContext 缓存键与过期清理 |
| 单元测试 4 | [`app/src/test/java/com/hippo/ehviewer/enhance/ImageSizeGuardTest.kt`](../../app/src/test/java/com/hippo/ehviewer/enhance/ImageSizeGuardTest.kt) | 验证动图/降采样跳过、`64 MB` / `8192px` / 半缓存防 OOM 边界与 `String` 短边阈值解析 |

---

## 2. 关键工程实现与防踩坑落地情况

1. **C++ Zero-GC 桥接与 FP32 双条带无偏混合（[`sr_tile.cpp`](../../app/src/main/cpp/sr_tile.cpp)）**：
   - JNI 接口直接接收原生字节序 `java.nio.ByteBuffer`（通过 `GetDirectBufferAddress` + 容量校验），规避 Android ART 下 `.asFloatBuffer()` 返回 `NULL` 的陷阱。
   - 读写 `Bitmap` 时强制检查 `ANDROID_BITMAP_FORMAT_RGBA_8888` 并严格使用 `info.stride` 字节跨距寻址；透明图开启 Premultiplied Alpha 往返（提取前反预乘，写回时对原图 Alpha 做 2× 双线性采样后重预乘），常规不透明漫画页走无分支快路径（写固定 `A=255`）。
   - 行主序 `(ty, tx)` 遍历中复用 `colOverlap` 与 `rowStrip` FP32 缓冲，对 `32px` 重叠区与四角 4 块交汇像素在 FP32 域执行张量积加权后**单次量化写回 `RGBA_8888`**，避免 `uint8` 多次舍入与邻块二次混叠偏差。

2. **ORT 1.29.0 零拷贝 `OnnxTensor` 复用与 EPContext 原子缓存（[`OrtQnnUpscaler.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/OrtQnnUpscaler.kt)）**：
   - 反编译验证 `ai.onnxruntime.OnnxTensor.getByteBuffer()` 每次都会分配新 Java 堆 `ByteBuffer`。本引擎改为在会话期将复用的 Direct `ByteBuffer` 包装为 `inputTensor` 与 **Pinned `outputTensor`**，调用 `session.run(inputs, pinnedOutputs)` 直接原地写入输出 Direct 内存并立即 `.close()` `Result`（`ownedByResult == false` 不销毁复用张量），单 Tile 推理零 3 MB 堆分配（同时保留不支持 Pinned Output 时的 `.floatBuffer` 安全回退）。
   - `ep.context_embed_mode="0"` 下先在独立临时子目录 `noBackupFilesDir/enhance_qnn_cache/tmp_{uuid}/{cacheKey}_ctx.onnx` 编译并关闭编译 Session 落盘 `.bin`，保持 `.onnx` 与伴生 `.bin` **原文件名不变**移入正式缓存目录再加载阶段 B 运行时 Session；若缓存损坏则自动清除该 Key 关联文件并自愈重编译。
   - 运行时严格按 `QNN_HTP (FP16) → QNN_GPU → ORT_CPU (4 线程)` 自动降级，并按 `(modelId, sha256, perfMode)` 复用或热切换 Session。

3. **`minSdkVersion 23` 与 Android Lint 零告警隔离**：
   - 在 [`QnnRuntimeEnv.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/QnnRuntimeEnv.kt) 中将 `Build.SOC_MODEL` / `Build.SOC_MANUFACTURER` 隔离到 `@RequiresApi(Build.VERSION_CODES.S)` 内部对象并回退 `${Build.HARDWARE}_${Build.BOARD}`；
   - 在 [`EnhanceModelRegistry.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceModelRegistry.kt) 与 [`OrtQnnUpscaler.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/OrtQnnUpscaler.kt) 中引入 API 1+ 可见的 `OrtSessionHolder` 接口并配合显式 `Build.VERSION.SDK_INT >= Build.VERSION_CODES.N` 分支守卫（API 23 返回 `EnhanceBackend.DISABLED`），经完整 Android Lint 扫描确认 Phase 1 全部分支 `NewApi` 错误清零。

---

## 3. 验证记录（均为最后一次代码修改后重跑实测）

- **执行命令**：
  ```powershell
  $env:JAVA_HOME = 'C:\Program Files\Microsoft\jdk-21.0.13.103-hotspot'
  .\gradlew.bat :app:testAppReleaseDebugUnitTest --tests "com.hippo.ehviewer.enhance.*" --rerun-tasks :app:assembleAppReleaseDebug :app:lintReportAppReleaseDebug --console=plain
  ```
- **JVM 单元测试结果（`14 / 14` 通过，`0` 失败 / `0` 跳过）**：
  - `com.hippo.ehviewer.enhance.TilePlanTest`：`tests=3, failures=0, errors=0, skipped=0`（`2.027s`）
  - `com.hippo.ehviewer.enhance.EnhanceSchedulerTest`：`tests=4, failures=0, errors=0, skipped=0`（`0.013s`）
  - `com.hippo.ehviewer.enhance.EnhanceModelRegistryTest`：`tests=4, failures=0, errors=0, skipped=0`（`0.324s`）
  - `com.hippo.ehviewer.enhance.ImageSizeGuardTest`：`tests=3, failures=0, errors=0, skipped=0`（`0.002s`）
- **Android Lint 检查结果**：
  - `lint-results-appReleaseDebug.txt` 中匹配 `enhance` / `sr_tile` 的告警与错误条数为 **`0`**（全工程剩余 7 个 Error 均为 `StageActivity.java`、`themes.xml`、`EhDrawerLayout.java` 上游既有基线问题）。
- **APK 与 Native 二进制静态审计**：
  - 产物：[`app/build/outputs/apk/appRelease/debug/app-appRelease-debug.apk`](../../app/build/outputs/apk/appRelease/debug/app-appRelease-debug.apk)（`97,584,358` bytes）。
  - `llvm-readelf -l` 验证 `lib/arm64-v8a/libehviewer.so` 的 3 个 `PT_LOAD` 段对齐均为 `0x4000`（16KB 页对齐 **PASS**）。
  - `llvm-readelf --dyn-syms` 验证 `.dynsym` 完整导出：
    - `Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeAllocStripBuffer`
    - `Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeFreeStripBuffer`
    - `Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeExtractTileToNchwFloat`
    - `Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeBlendTileRowStripToBitmap`

> **验证边界说明**：本阶段完成 CMake/Kotlin 编译、JVM 单测（含双条带数值混合、资产 SHA-256 与契约校验、调度器并发测试）、Android Lint 及 `libehviewer.so` ELF 静态审计；阅读器 UI/GL 接入将在 Phase 2 完成，骁龙 8 Elite 真机 NPU (`QNN_HTP`) 命中率与单页端到端耗时将在 Phase 4 实机实测。
