# Phase 3 阶段开发报告：设置项、模型管理与阅读器快捷交互

> **交付日期**：2026-12-02  
> **阶段状态**：已完成并通过 Phase 3 自动化验证（`com.hippo.ehviewer.enhance.*` + `ReaderEnhanceIntegrationTest` 共 `22 / 22` 用例 PASS + Debug APK 编译打包通过 + Phase 1–3 改动文件 Android Lint `0` 新增 Error / Warning）

---

## 1. 本阶段新增与修改文件清单

| 类型 | 文件路径 | 说明 |
| :--- | :--- | :--- |
| 后端本地化 | [`app/src/main/java/com/hippo/ehviewer/enhance/EnhanceBackend.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceBackend.kt) | 新增 `@JvmOverloads localizedLabel(locale)`，便于 Java 设置页/诊断弹窗直接获取中英文后端名称 |
| 模型元数据 | [`app/src/main/java/com/hippo/ehviewer/enhance/EnhanceModelSpec.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/EnhanceModelSpec.kt) | 补充 `@JvmOverloads localizedNameForLocale` 与 `localizedDescriptionForLocale` |
| 引擎门面 | [`app/src/main/java/com/hippo/ehviewer/enhance/ImageEnhanceManager.kt`](../../app/src/main/java/com/hippo/ehviewer/enhance/ImageEnhanceManager.kt) | 删除自定义模型且命中当前配置或激活 Session 时自动回退 `DEFAULT_MODEL_ID` 并异步释放 ORT Session；新增 `resetForTest()` |
| 配置持久化 | [`app/src/main/java/com/hippo/ehviewer/Settings.java`](../../app/src/main/java/com/hippo/ehviewer/Settings.java) | 新增 `KEY_IMAGE_ENHANCE_*` 4 项读写接口（`image_enhance_skip_high_res_threshold` 严格使用 `getIntFromStr` / `putIntToStr`）、`getImageEnhanceConfig()`、`syncImageEnhanceConfig()` 与 `deleteCustomImageEnhanceModel()`，并在 `initialize()` 及各 Setter 实时同步至 `ImageEnhanceManager` |
| 设置页布局 | [`app/src/main/res/xml/read_settings.xml`](../../app/src/main/res/xml/read_settings.xml) | 底部新增 `androidx.preference.PreferenceCategory`（「画面增强 (2× AI 超分)」），包含总开关、模型选择、SAF 导入、NPU 性能模式、跳过高清阈值与运行状态/管理入口 |
| 全局设置页 | [`app/src/main/java/com/hippo/ehviewer/ui/fragment/ReadFragment.java`](../../app/src/main/java/com/hippo/ehviewer/ui/fragment/ReadFragment.java) | 实现 `ListPreference` 首次未持久化空值初始化兜底、模型动态列表与失效回退、`ActivityResultContracts.OpenDocument` 后台线程 SAF 导入 `.onnx`、运行状态摘要刷新、完整诊断弹窗、NPU 编译缓存清理及自定义模型删除 |
| 阅读器菜单布局 | [`app/src/main/res/layout/dialog_gallery_menu.xml`](../../app/src/main/res/layout/dialog_gallery_menu.xml) | 底部新增 `SwitchCompat`（`@id/image_enhance_enabled`）与 `CuteSpinner`（`@id/image_enhance_model`） |
| 阅读器宿主 | [`app/src/main/java/com/hippo/ehviewer/ui/GalleryActivity.java`](../../app/src/main/java/com/hippo/ehviewer/ui/GalleryActivity.java) | 在 `GalleryMenuHelper` 中动态填充 `CuteSpinner`（显式使用 `R.layout.item_cute_spinner_item` 适配深色/纯黑主题），点击确定后持久化配置并触发 `mGalleryProvider.onEnhanceConfigChanged()` 原地热切换；`readingFullscreen` 变化触发 `recreate()` 时跳过冗余热刷新 |
| 选项数组 | [`app/src/main/res/values/arrays.xml`](../../app/src/main/res/values/arrays.xml) | 新增 `image_enhance_perf_mode_*` 与 `image_enhance_skip_high_res_*` 选项及键值数组 |
| 中英文文案 | [`app/src/main/res/values/strings.xml`](../../app/src/main/res/values/strings.xml) / [`app/src/main/res/values-zh-rCN/strings.xml`](../../app/src/main/res/values-zh-rCN/strings.xml) | 同步补齐全部英文与简体中文文案 |
| 单元测试 | [`app/src/test/java/com/hippo/ehviewer/enhance/SettingsEnhanceConfigTest.kt`](../../app/src/test/java/com/hippo/ehviewer/enhance/SettingsEnhanceConfigTest.kt) | Robolectric 验证默认配置加载、字符串格式高清阈值兼容防 `ClassCastException`、跨冷启动持久化同步、以及删除当前启用自定义模型后自动回退默认模型并清理对应 EP 缓存 |

---

## 2. 关键工程实现与防踩坑细节

1. **上游 `com.hippo.preference.ListPreference` 首次无默认摘要与 `String` 存储类型适配**：
   - 上游 `ListPreference.onSetInitialValue()` 忽略了 XML `defaultValue`（首次未写入 `SharedPreferences` 时 `mValue` 为 `null`，导致摘要 `%s` 渲染为空），且内部统一调用 `persistString(value)`。
   - 解决方案：`Settings.java` 中 `image_enhance_skip_high_res_threshold` 统一通过 `getIntFromStr` / `putIntToStr` 读写（`SettingsEnhanceConfigTest` 已覆测）；`ReadFragment` 绑定与 `onResume()` 时显式调用 `setValue(...)`、`setEntries(...)` 与 `setChecked(...)` 对齐当前配置。
2. **`Settings` ↔ `ImageEnhanceManager` 冷启动与实时双端同步**：
   - `Settings.initialize(context)` 在应用冷启动阶段立即调用 `syncImageEnhanceConfig()`，保证 `EhApplication.onCreate()` 初始化后 `ImageEnhanceManager` 即持有持久化配置。
   - 全局设置页（`ReadFragment`）通过 `OnPreferenceChangeListener` 在变更前写入 `Settings` 并同步 `ImageEnhanceManager`；当用户从 `GalleryActivity` 快捷弹窗切回 `ReadFragment` 或从设置页返回阅读器时，`onResume()` 双向刷新状态。
3. **后台线程 SAF 导入、模型删退回与深色主题阅读器菜单适配**：
   - SAF `.onnx` 导入（`ActivityResultContracts.OpenDocument`）、清理 NPU 编译缓存及删除自定义模型文件均卸载至 `IoThreadPoolExecutor` 执行，完成后经 `SimpleHandler` 回到主线程（校验 `isAdded()`）更新列表并弹出反馈。
   - 若删除了当前选中的自定义模型，`Settings.deleteCustomImageEnhanceModel()` 与 `ImageEnhanceManager.deleteCustomModel()` 协同将选中项自动回退至 `animevideo_v3_x2` 并释放对应 ORT Session。
   - `GalleryMenuHelper` 动态构建 `ArrayAdapter` 时显式指定 `R.layout.item_cute_spinner_item` 与 `androidx.appcompat.R.layout.support_simple_spinner_dropdown_item`，保障浅色/深色/纯黑阅读主题下文字对比度；同时在 `readingFullscreen` 切换导致 `recreate()` 时跳过旧实例上的冗余 `onEnhanceConfigChanged()`。

---

## 3. 验证记录（最后一次代码修改后重跑实测）

- **执行命令**：
  ```powershell
  $env:JAVA_HOME = 'C:\Program Files\Microsoft\jdk-21.0.13.103-hotspot'
  .\gradlew.bat :app:testAppReleaseDebugUnitTest --tests "com.hippo.ehviewer.enhance.*" --tests "com.hippo.lib.glgallery.ReaderEnhanceIntegrationTest" --rerun-tasks :app:assembleAppReleaseDebug :app:lintReportAppReleaseDebug --console=plain
  ```
- **JVM + Robolectric 单元测试结果（`22 / 22` 通过，`0` 失败 / `0` 错误 / `0` 跳过）**：
  - `com.hippo.ehviewer.enhance.TilePlanTest`：`tests=3, failures=0, errors=0, skipped=0`
  - `com.hippo.ehviewer.enhance.EnhanceSchedulerTest`：`tests=4, failures=0, errors=0, skipped=0`
  - `com.hippo.ehviewer.enhance.EnhanceModelRegistryTest`：`tests=4, failures=0, errors=0, skipped=0`
  - `com.hippo.ehviewer.enhance.ImageSizeGuardTest`：`tests=3, failures=0, errors=0, skipped=0`
  - `com.hippo.ehviewer.enhance.ImageLifecycleTest`：`tests=2, failures=0, errors=0, skipped=0`
  - `com.hippo.ehviewer.enhance.SettingsEnhanceConfigTest`：`tests=4, failures=0, errors=0, skipped=0`
  - `com.hippo.lib.glgallery.ReaderEnhanceIntegrationTest`：`tests=2, failures=0, errors=0, skipped=0`
- **APK 构建与 Android Lint 审计**：
  - Debug APK 产物：[`app/build/outputs/apk/appRelease/debug/app-appRelease-debug.apk`](../../app/build/outputs/apk/appRelease/debug/app-appRelease-debug.apk)（`97,613,813` bytes）。
  - Android Lint（`:app:lintReportAppReleaseDebug`）：`7 errors, 920 warnings and 2 hints`，与 Phase 1/2 末基线完全持平；**Phase 3 全部新增/修改代码与 XML 资源（含最初发现并已即时修复的 `[PluralsCandidate]` 告警）`0` 新增 Error / Warning**（剩余 7 个 Error 均为未修改的上游历史问题：`StageActivity.java`、`themes.xml`、`EhDrawerLayout.java`）。

> **验证边界说明**：本阶段已完成设置持久化、模型生命周期同步、UI 布局编译与 Android Lint 全量静态检查以及 JVM/Robolectric 单测回归；全局设置页交互界面操作、SAF 选文件导入 `.onnx` 真机交互、阅读器快捷弹窗实景热切换以及骁龙 8 Elite NPU 实测将在 **Phase 4** 真机验收中进行。
