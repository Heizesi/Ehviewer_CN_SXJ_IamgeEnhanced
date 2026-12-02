# Phase 4 阶段开发与真机验收报告：骁龙 8 Elite (`SM8750`) 验证与调优

> **交付日期**：2026-12-02  
> **测试机型**：`HONOR PTP-AN70`（Serial：`A4LQ025820000030`，SoC：`QTI SM8750 / sun`，Hexagon v79 NPU，Android 16 / API 36，`arm64-v8a`，`1280×2800` @ `560 dpi`）  
> **阶段状态**：已完成全部真机性能、画质、UI、边界、压力与内存生命周期验证，并完成终版构建与回归验收

---

## 1. Phase 4 工程加固与诊断增强

| 文件 | 改动说明 |
| :--- | :--- |
| [`app/src/main/java/com/hippo/ehviewer/enhance/QnnRuntimeEnv.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/QnnRuntimeEnv.kt) | 新增 `resolveQnnLibraryPath` / `resolveQnnHtpPath` / `resolveQnnGpuPath` 将 `backend_path` 解析至 `nativeLibraryDir` 完整路径；清洗系统预置 `ADSP_LIBRARY_PATH` 首尾多余 `;` 消除 `;;` 冗余分隔符 |
| [`app/src/main/java/com/hippo/ehviewer/enhance/OrtQnnUpscaler.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/OrtQnnUpscaler.kt) | 统一向 QNN EP 传入解析后的 `libQnnHtp.so` / `libQnnGpu.so` 完整路径；输出结构化 `Session ready` 与 `Upscaled` 日志；补充仅在 `BuildConfig.DEBUG` 且存在 `externalCacheDir/enhance_debug_dump` 目录时于计时之后写出的无损 PNG 转储钩子（日常无额外 I/O、不污染耗时测量） |
| [`app/src/main/java/com/hippo/ehviewer/enhance/ImageEnhanceManager.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/ImageEnhanceManager.kt) | 在 `evaluatePageGuard` 触发跳过时记录包含源图尺寸、`animated` / `downsampled` 标记与 `GuardSkipReason` 的日志 |

---

## 2. 真机 NPU 命中、首次编译与推理性能实测 (`SM8750`)

### 2.1 在线编译与 EPContext 二次加载耗时

| 模型 | Tile × Scale | 性能模式 | 首次在线编译 (`cacheHit=false`) | 二次冷启命中 (`cacheHit=true`) | 私有 EPContext 缓存体积 | 生效后端 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `animevideo_v3_x2`（内置默认） | `256 → 512` | `burst` | **`1571 ms`**（目标 `< 10 s`） | **`134–161 ms`**（热切 **`94 ms`**） | `2,115,000 B` (`2.02 MiB`) | `QNN_HTP` (FP16) |
| `animejanai_compact_x2`（内置） | `256 → 512` | `burst` | **`1475 ms`**（目标 `< 10 s`） | **`125–126 ms`**（热切 **`100 ms`**） | `1,697,213 B` (`1.62 MiB`) | `QNN_HTP` (FP16) |
| `realesr_animevideov3_x2_512`（SAF 外部导入） | `512 → 1024` | `burst` | **`3261 ms`** | **`155 ms`** | `3,712,463 B` (`3.54 MiB`) | `QNN_HTP` (FP16) |

- **关键确认**：`EhEnhance` Logcat 与全局设置诊断弹窗均实证命中 `QNN_HTP`（`soc=SM8750, ort=1.29.0`），`no_backup/enhance_qnn_cache/` 正确持久化了 `.onnx` + `*_qnn.bin` 外部上下文文件，**零算子回退 CPU 告警**。

### 2.2 分辨率耗时与 `256` vs `512` / `burst` vs `balanced` 参数对比实测

| 原图分辨率 → 2× 输出 | `animevideo_v3_x2` (`256`, `burst`) | `animejanai_compact_x2` (`256`, `burst`) | `animevideo_v3_x2` (`256`, `balanced`) | `realesr_v3_512` (`512`, `burst`) |
| :--- | :---: | :---: | :---: | :---: |
| `512×512 → 1024×1024` | `145–148 ms`（9 tiles） | **`95–112 ms`**（9 tiles） | `229 ms`（9 tiles） | `112 ms`（1 tile） |
| `540×760 → 1080×1520` | **`171–182 ms`**（12 tiles） | **`132–136 ms`**（12 tiles） | `258 ms`（12 tiles） | `257–270 ms`（4 tiles） |
| `720×1024 → 1440×2048` | **`289–308 ms`**（20 tiles） | **`207–234 ms`**（20 tiles） | `557 ms`（20 tiles） | `379–414 ms`（6 tiles） |
| `723×1019 → 1446×2038` | **`314 ms`**（20 tiles） | **`210 ms`**（20 tiles） | — | `442 ms`（6 tiles） |
| `900×1280 → 1800×2560` | **`404 ms`**（24 tiles） | **`292–308 ms`**（24 tiles） | `655 ms`（24 tiles） | `527 ms`（6 tiles） |
| `1200×1600 → 2400×3200` | `780 ms`（48 tiles） | — | — | — |
| 条漫短图 `600×360 → 1200×720` | **`84–105 ms`**（6 tiles） | — | — | — |
| 条漫长图 `600×2400 → 1200×4800` | **`644 ms`**（33 tiles） | — | — | — |

### 2.3 实测参数调优结论

1. **默认 Tile 尺寸锁定 `256×256`（不改大至 `512`）**：在 `540×760`、`720×1024`、`900×1280` 等常见漫画宽高下，`256×256` 切片比 `512×512` **推理快 `23%–36%`**、首次编译耗时**减半（`1571 ms` vs `3261 ms`）**、编译缓存体积缩小 **`43%`**。原因是 `512×512` 切片在非 512 整数倍页面上的边缘 Padding 冗余与 Hexagon v79 VTCM 内存压力更高，仅在严格 `512×512` 单图上略占优势。
2. **Overlap 保持 `16 px`（输出 `32 px`）**：兼顾接缝消除与重叠区冗余开销（典型页仅占 ~10% 额外算力）。
3. **默认性能模式保持 `burst`**：`burst` 模式下 `540×760` (`171–182 ms` < `250 ms`) 与 `720×1024` (`289–308 ms` < `450 ms`) 均稳定优于目标指标，`balanced` 作为省电控温档位比 `burst` 慢 `1.4×–1.9×`，供用户在设置页按需切换。

---

## 3. 画质、接缝与 Alpha 边缘验收

通过真机无损导出的 `10` 张 `QNN_HTP FP16` 2× PNG 与原始图 `Bicubic 2×` 对比（使用 Python 量化分析脚本 + `1:1` 局部放大拼接图肉眼核查）：

1. **密集小号中日文与漫画线条**：
   - `10–14 px` 日文复杂汉字（`鬱・鑑・響・魔・護`）及中文小字气泡对白均笔画完整、**无鬼画符或粘连涂抹**，网点与细斜线保留完整。
   - 漫画对白框区域的 Tenengard 边缘梯度能量对比：`Bicubic 2× = 391.43`，`animevideo_v3_x2 = 821.85`（**`2.10×`** on `01_manga`，`2.07×` on `02_manga`），线条与文字边缘显著更锐利；`animejanai_compact_x2` 为 `356.99`（`0.91×`），走保守抗振铃路线，适合自带柔和阴影风格，两款模型各有侧重且均可随时秒切。
2. **Tile 拼接与渐变平滑度**：
   - 在非整除样张 `03_seam_grad_723x1019 → 1446×2038` 中，横跨 `x=480..512` 与 `y=480..512`（即 `(256, 256)` 重叠边界与交叉斜线、文字区）视觉检查**完全无缝、无亮度台阶或色带**。
3. **透明通道（Premultiplied Alpha 往返）**：
   - `04_alpha_512x512 → 1024×1024` 统计显示 `zeroAlphaPixels = 609,380` 区域 **`maxRGB_where_alpha0 = 0`**，半透明羽化边缘 `featheredPixels = 146,976` 均值亮度（`199.46` / `196.90`）与不透明边缘主体（`194.09` / `190.76`）平滑衔接，白底/棋盘格合成下**零黑晕边**。

---

## 4. 全功能边界、多阅读源、压测与内存生命周期验收

| 验收项 | 实测路径与验证证据 | 结果 |
| :--- | :--- | :---: |
| **边界拦截（动图 / 超大图 / 阈值跳过）** | `boundary_set/` 在阈值 `0` 下：`320x320.gif` 触发 `ANIMATED_IMAGE` 跳过，`4600x4600.jpg` 触发 `SKIPPED_TOO_LARGE_SIDE` 跳过，`540x760` (`171 ms`) 与 `1200x1600` (`780 ms`) 正常增强；切至 `短边 ≥ 1080 px` 阈值后，`1200x1600` 精准触发 `SKIPPED_HIGH_RES_THRESHOLD` 跳过 | PASS |
| **压缩包阅读源** | 通过 `ArchiveGalleryProvider` 打开 `archive_test.zip`，全部 4 页按预期命中 `QNN_HTP` 完成 2× 增强（`155–349 ms`） | PASS |
| **长条漫竖屏模式** | 在菜单切为 `从上至下` 打开 `webtoon_set/`，同一屏幕内的多张 `600×360` 短切条（8 张全部命中 `84–105 ms`/条）与 `600×2400` 长图（`644 ms`）均逐一增强完毕且无互抢取消或滚动条跳动 | PASS |
| **阅读内快捷开关 / 切模型** | 通过阅读器弹窗开关 2× 增强（`OFF → ON`）及互切内置模型，日志证实 `mOriginCache` 将第 4 页还原为 `900×1280` 后再增强为 `1800×2560`，无黑屏转圈且无 `4×` 叠加 | PASS |
| **SAF 导入 / 诊断 / 删退回 / 清缓存** | 系统 SAF 成功导入 `realesr_animevideov3_x2_512.onnx` 并自动选中；完整诊断弹窗准确展示 `SM8750`、`Hexagon NPU (FP16)`、命中率、切片耗时与页数统计；删除当前激活自定义模型后设置自动回退至 `animevideo_v3_x2` 并清除对应 `.onnx` 与缓存；清理缓存后目录清空且 UI 刷新为 `0 B` | PASS |
| **55 页连续快速翻页压测** | `stress55_set/`（55 页 + 双击缩放交互）连续翻阅至 `55/55` 页，日志确认 **`55 / 55` 页全部完成超分**（单页稳态 `185–213 ms`），峰值内存 `Dalvik Heap = 18.1 MB`、`Native Heap = 186.8 MB`、`Graphics = 64.5 MB`、`TOTAL PSS = 370.2 MB`，零 OOM / 零 ANR / 零崩溃 | PASS |
| **空闲 60s 释放 & `onTrimMemory`** | 返回非阅读态等待 63s，日志准时触发 `Idle timeout reached (60s with 0 active readers); releasing ORT session`，进程 `TOTAL PSS` 由 `259.9 MB` 降至 `193.7 MB`（`Graphics` 降 `31.7 MB`、`Native Heap` 降 `6.2 MB`）；`am send-trim-memory` 触发 `level=15 (RUNNING_CRITICAL)` 与 `level=40 (BACKGROUND)` 均立即释放 ORT Session | PASS |

---

## 5. 最终回归构建、Lint 与 16KB 对齐复查（终版代码后实测）

- **全套单元测试（`22 / 22` PASS，`0` 失败 / `0` 跳过）**：
  - `TilePlanTest` (3)、`EnhanceSchedulerTest` (4)、`EnhanceModelRegistryTest` (4)、`ImageSizeGuardTest` (3)、`ImageLifecycleTest` (2)、`SettingsEnhanceConfigTest` (4)、`ReaderEnhanceIntegrationTest` (2)。
- **Debug & Release 构建**：
  - [`app/build/outputs/apk/appRelease/debug/app-appRelease-debug.apk`](../../app/build/outputs/apk/appRelease/debug/app-appRelease-debug.apk)（`97,615,458` B）与 `app/build/outputs/apk/appRelease/release/app-appRelease-release-unsigned.apk`（`88,150,467` B，含 `:app:lintVitalAppReleaseRelease`）均编译打包成功。
- **Android Lint（`:app:lintReportAppReleaseDebug`）**：
  - 维持上游基线 `7 errors, 920 warnings, 2 hints`，Phase 1–4 全部新增与修改文件 **`0` 新增 Error / Warning**。
- **16KB 页对齐核查（`llvm-readelf.exe -l`）**：
  - 终版 `arm64-v8a/libehviewer.so` 全部 3 个 `PT_LOAD` 段均满足 `Align = 0x4000`。
- **终版重装真机冒烟 & 设备清理**：
  - 已将终版 Debug APK 重装至 `A4LQ025820000030` 实测确认清洗后 `ADSP_LIBRARY_PATH` 无 `;;` 且 `QNN_HTP` 首图 `174 ms` / 次图 `308 ms` 正常生效，随后清除测试目录 `/sdcard/Download/ehviewer_phase4_test` 与临时截图。
