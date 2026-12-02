# Phase 0 阶段开发报告：依赖验证与内置模型资产准备

> **交付日期**：2026-12-02  
> **阶段状态**：已完成并通过 Phase 0 验收门禁（`:app:assembleAppReleaseDebug` 编译打包通过 + 全部 `arm64-v8a` ARM64 `.so` 16KB 对齐校验通过 + 双内置 `.onnx` 数值误差 `< 1e-4`）

---

## 1. 本阶段新增与修改文件清单

| 类型 | 文件路径 | 说明 |
| :--- | :--- | :--- |
| 构建配置 | [`app/build.gradle`](../../app/build.gradle) | `abiFilters` 收敛为 `"arm64-v8a"`；启用 `packaging.jniLibs.useLegacyPackaging = true` 并排除不用的 `libQnnDsp*`；引入 `onnxruntime-android-qnn:1.29.0` + `qnn-runtime:2.42.0` |
| 清单配置 | [`app/src/main/AndroidManifest.xml`](../../app/src/main/AndroidManifest.xml) | 添加 `<uses-sdk tools:overrideLibrary="ai.onnxruntime" />` 维持 `minSdkVersion 23` 基线；移除冷启动遥测 `ai.onnxruntime.TelemetryInitializer` |
| 忽略配置 | [`.gitignore`](../../.gitignore) | 忽略 `tools/export_sr_onnx/.cache_weights/` 与 Python 缓存目录 |
| 导出脚本 | [`tools/export_sr_onnx/export_sr_2x.py`](../../tools/export_sr_onnx/export_sr_2x.py) | Spandrel 加载 + `dynamo=False` opset 17 静态导出 + `onnxsim` 简化 + `ir_version<=9` / HTP 算子检查 + ORT CPU 误差验证 |
| 资产制备 | [`tools/export_sr_onnx/prepare_builtin_models.py`](../../tools/export_sr_onnx/prepare_builtin_models.py) | 一键下载权重、校验 SHA-256、导出内置模型并生成 `manifest.json` |
| 工具说明 | [`tools/export_sr_onnx/README.md`](../../tools/export_sr_onnx/README.md) | 导出环境说明与命令行用法 |
| 内置模型 1 | [`app/src/main/assets/enhance_models/realesr_animevideov3_x2_256.onnx`](../../app/src/main/assets/enhance_models/realesr_animevideov3_x2_256.onnx) | 默认内置模型（`2,498,231` bytes） |
| 内置模型 2 | [`app/src/main/assets/enhance_models/animejanai_compact_x2_256.onnx`](../../app/src/main/assets/enhance_models/animejanai_compact_x2_256.onnx) | 文字/线条保真模型（`2,412,415` bytes） |
| 模型清单 | [`app/src/main/assets/enhance_models/manifest.json`](../../app/src/main/assets/enhance_models/manifest.json) | 内置模型元数据与 SHA-256 清单（`1,964` bytes） |
| 开源声明 | [`app/src/main/assets/enhance_models/THIRD_PARTY_NOTICES.md`](../../app/src/main/assets/enhance_models/THIRD_PARTY_NOTICES.md) | `BSD-3-Clause` 与 `CC-BY-NC-SA-4.0` 上游署名与许可文本（`3,111` bytes） |

---

## 2. Maven 依赖、Manifest 兼容与遥测清理

1. **版本锁定**：
   - `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0`
   - `com.qualcomm.qti:qnn-runtime:2.42.0`（与 ORT `1.29.0` POM 声明精确一致）
2. **`minSdkVersion 23` 兼容与遥测剥离**：
   - 实测发现 `onnxruntime-android-qnn:1.29.0` 的 AAR Manifest 声明了 `minSdkVersion="24"` 并注册了 `ai.onnxruntime.TelemetryInitializer`。经反编译其字节码确认，该 `ContentProvider` 仅在冷启动时执行 `System.loadLibrary("onnxruntime")` 并初始化微软 1DS 遥测上传，与 `OrtEnvironment` 推理完全无关。
   - 在 `AndroidManifest.xml` 中增加 `<uses-sdk tools:overrideLibrary="ai.onnxruntime" />` 并使用 `tools:node="remove"` 移除 `TelemetryInitializer` 后，已核查 `app/build/intermediates/merged_manifests/appReleaseDebug/processAppReleaseDebugManifest/AndroidManifest.xml`，确认合并结果维持 `minSdkVersion="23"` / `targetSdkVersion="30"` 且不含 `TelemetryInitializer`（既阻断微软遥测，又避免未开启增强时冷启动加载 24 MB `.so`）。

---

## 3. 内置模型导出与 CPU 数值一致性验证

执行 `C:\ProgramData\miniconda3\envs\ehviewer-sr\python.exe tools/export_sr_onnx/prepare_builtin_models.py` 实测结果如下：

| 模型 ID | 源文件（SHA-256 校验） | 输入 → 输出 Shape | IR / Opset | 体积 (bytes) | 导出 SHA-256 | ORT CPU 最大绝对误差 | 算子直方图 |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `animevideo_v3_x2` | `realesr-animevideov3.pth` (`b8a83768...a18b75d`, 4× + 尾部 `AvgPool2d(2,2)`) | `1×3×256×256` → `1×3×512×512` (`FLOAT`) | `8 / 17` | `2,498,231` | `9d1b1d97cd1ceff73f1089f26701ecf3ff6f075cc1260027dcec447e3469b1f8` | `3.800e-06`（均值 `3.969e-07`） | `Conv×18, PRelu×17, DepthToSpace×1, Resize(nearest)×1, Add×1, AveragePool×1, Constant×1` |
| `animejanai_compact_x2` | `2x_AnimeJaNai_HD_V3_Compact.pth` (`af7307ee...36e4c8f`, 原生 2×) | `1×3×256×256` → `1×3×512×512` (`FLOAT`) | `8 / 17` | `2,412,415` | `52cf3b11d7ce844b0321906d94a08f97d769e668f035fe36dd5b38a50a3bc9d4` | `2.563e-06`（均值 `3.071e-07`） | `Conv×18, PRelu×17, DepthToSpace×1, Resize(nearest)×1, Add×1, Constant×1` |

> **开源许可核查提示**：
> - `animevideo_v3_x2` 来自 `xinntao/Real-ESRGAN`，为 **`BSD-3-Clause`**；
> - `animejanai_compact_x2` 来自 `the-database/mpv-AnimeJaNai`，为 **`CC-BY-NC-SA-4.0`**（要求**非商用**与**相同方式共享**，仅技术性格式转换为 `.onnx`）。

---

## 4. APK 产物与 16KB 页对齐实测审计

- **产物路径**：`app/build/outputs/apk/appRelease/debug/app-appRelease-debug.apk`
- **APK 体积**：`97,408,666` bytes（包含 `V68/V69/V73/V75/V79/V81` 全代 Hexagon HTP 库、`libQnnHtpPrepare.so` 与 `libonnxruntime.so`，确保换机可迁移）
- **ABI 检查**：仅包含 `['arm64-v8a']`（已彻底移除 `armeabi-v7a`、`x86`、`x86_64`）
- **Assets 检查**：`enhance_models/` 下 4 份文件（两份 `.onnx`、`manifest.json`、`THIRD_PARTY_NOTICES.md`）全部打入 APK。
- **Native `.so` 16KB 对齐审计（`llvm-readelf -h -l` 逐库实测）**：

| 库文件名 | APK 内未压缩体积 (bytes) | Zip 存储方式 | ELF Machine | `PT_LOAD` Align | 16KB 对齐状态 |
| :--- | :---: | :---: | :--- | :--- | :---: |
| `libehviewer.so` | `34,560` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000` | **PASS** |
| `libimage.so` | `974,712` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000` | **PASS** |
| `libonnxruntime.so` | `23,990,744` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000` | **PASS** |
| `libonnxruntime4j_jni.so` | `83,152` | `DEFLATED` | `AArch64` | `0x4000, 0x4000` | **PASS** |
| `libQnnHtp.so` | `2,642,248` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000, 0x4000` | **PASS** |
| `libQnnHtpPrepare.so` | `83,686,128` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000, 0x4000` | **PASS** |
| `libQnnSystem.so` | `2,689,368` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000, 0x4000` | **PASS** |
| `libQnnGpu.so` | `6,366,528` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000, 0x4000` | **PASS** |
| `libQnnHtpV68Stub.so` | `631,696` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000, 0x4000` | **PASS** |
| `libQnnHtpV69Stub.so` | `631,712` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000, 0x4000` | **PASS** |
| `libQnnHtpV73Stub.so` | `638,216` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000, 0x4000` | **PASS** |
| `libQnnHtpV75Stub.so` | `638,216` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000, 0x4000` | **PASS** |
| `libQnnHtpV79Stub.so` | `638,216` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000, 0x4000` | **PASS** |
| `libQnnHtpV81Stub.so` | `714,272` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000, 0x4000` | **PASS** |
| `liba7zip-extract-lite.so` | `82,376` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000` | **PASS** |
| `libp7zip-extract-lite.so` | `1,321,464` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000` | **PASS** |
| `libconscrypt_jni.so` | `2,103,592` | `DEFLATED` | `AArch64` | `0x4000, 0x4000` | **PASS** |
| `libdatastore_shared_counter.so` | `7,112` | `DEFLATED` | `AArch64` | `0x4000, 0x4000, 0x4000` | **PASS** |
| `libQnnHtpV68Skel.so` | `9,122,632` | `DEFLATED` | `Qualcomm Hexagon` | `0x1000, 0x1000` | `N/A (DSP Skel)` |
| `libQnnHtpV69Skel.so` | `10,333,568` | `DEFLATED` | `Qualcomm Hexagon` | `0x1000, 0x1000` | `N/A (DSP Skel)` |
| `libQnnHtpV73Skel.so` | `16,316,880` | `DEFLATED` | `Qualcomm Hexagon` | `0x1000, 0x1000` | `N/A (DSP Skel)` |
| `libQnnHtpV75Skel.so` | `16,320,864` | `DEFLATED` | `Qualcomm Hexagon` | `0x1000, 0x1000` | `N/A (DSP Skel)` |
| `libQnnHtpV79Skel.so` | `16,141,624` | `DEFLATED` | `Qualcomm Hexagon` | `0x1000, 0x1000` | `N/A (DSP Skel)` |
| `libQnnHtpV81Skel.so` | `17,148,408` | `DEFLATED` | `Qualcomm Hexagon` | `0x1000, 0x1000` | `N/A (DSP Skel)` |

---

## 5. 构建与测试验证结果

- **JDK 21 构建命令**：`$env:JAVA_HOME = 'C:\Program Files\Microsoft\jdk-21.0.13.103-hotspot'; .\gradlew.bat :app:assembleAppReleaseDebug :app:testAppReleaseDebugUnitTest`
  - **`:app:assembleAppReleaseDebug`**：编译打包成功（生成 `app-appRelease-debug.apk`）。
  - **`:app:testAppReleaseDebugUnitTest`（57 用例：49 通过，8 基线失败）**：
    - 9 个纯 JVM 测试套件（`ComicInfoParserTest`、`GalleryDetailUrlParserTest`、`GalleryPageUrlParserTest`、`ArchiverZipExtractTest`、`DownloadTorrentFileNameTest`、`SpiderInfoTest`、`StringUtilsTest`、`NaturalComparatorTest`、`PathNaturalComparatorTest`）共 **49 个用例全部通过**。
    - 8 个上游既有 Robolectric 测试套件（`MSQLiteBuilderTest`、`EhTagDatabaseTest`、`GalleryListParserTest`、`GalleryPageApiParserTest`、`GalleryPageParserTest`、`TorrentParserTest`、`HostsTest`、`CookieRepositoryTest`）在初始化阶段均因同一基线配置问题失败：`Package targetSdkVersion=30 > maxSdkVersion=28`（原因：上游 `app/build.gradle` 原生使用仅支持到 API 28 的 `robolectric:4.2.1` 而 `targetSdkVersion` 为 `30`），与 Phase 0 改动无关。
