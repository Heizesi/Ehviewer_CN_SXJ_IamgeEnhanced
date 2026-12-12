# EhViewer Enhanced（端侧 NPU 超分增强版）

[![Release](https://img.shields.io/github/v/release/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced?include_prereleases&label=EhViewer%20Enhanced)](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases)

基于 [`xiaojieonly/Ehviewer_CN_SXJ`](https://github.com/xiaojieonly/Ehviewer_CN_SXJ)（`BiLi_PC_Gamer` 分支）构建的 **Android 端侧 AI 画质增强版**：在不破坏原有浏览、下载、本地归档阅读体验的前提下，集成 **ONNX Runtime + Qualcomm QNN Hexagon NPU** 引擎，支持静态图与多帧动图的 **2×–4× 智能自适应在线/离线清晰度增强**。

![Icon](fastlane/metadata/android/en-US/images/icon.png)

> [!NOTE]
> **项目定位与上游声明**：本仓库为端侧超分增强衍生分支（包名 `com.xjs.ehviewer.enhanced`），可与上游原版 `Ehviewer_CN_SXJ`（`com.xjs.ehviewer`）同机并存。请仅从对应仓库的 GitHub Releases 下载安装包。

---

## 核心增强特性 (EhViewer Enhanced)

- **主 NPU 端侧推理，兼容多后端降级**：
  - 基于 **ONNX Runtime 1.29.0 + Qualcomm QNN Hexagon NPU (`libQnnHtp.so`)**，首启经 ORT `ep.context_enable=1` 在线编译缓存（开启 `opt=3` 与 `8 MB VTCM`），随后由原生 C++ **Direct QNN + ION/rpcmem 零拷贝引擎（`sr_qnn.cpp`）** 直连 Hexagon HTP 执行整页乒乓双缓冲推理与 `400ms` 防抖 Idle 省电回落，支持 `Direct QNN HTP → ORT QNN HTP → QNN GPU → ORT CPU` 自动降级。
  - 统一加载标准静态 Shape `.onnx` 模型（无芯片绑定离线 `.dlc/.bin`），保持多机型迁移能力。
- **阅读无感原地替换 + 向后预超分**：
  - 采用 **原图先显 + 后台异步超分 + OpenGL 零中转单纹理直传（`<=4096px` `TILE_FULL`）原地无缝热替换**，搭配 `72 MiB` 静态输出 Bitmap 复用池，不阻塞翻页，也不会重置当前的缩放比例与滚动偏移。
  - 按 `preloadCount` 对磁盘已缓存页面执行向后预超分，并通过无损极速 `.ehimg`（`EHIMG1-LZ4`）异步流式落盘至 `EnhanceDiskCache`（`mmap` 零拷贝回读），NPU 连续推理零阻塞。
- **静态图 / 动图模型独立选择 + 视频编码级动图时序超分、60fps 智能补帧与硬件 MP4 / OES 零拷贝播放**：
  - 设置与阅读器快捷菜单支持分别配置 **静态图模型** 与 **动图模型**，搭配 **2-Slot LRU 会话缓存**（离线批处理自动扩至 **3-Slot**，配合 3-Slot Workspace LRU 与 60s 温控迟滞）减少切换与内存开销；全管线内置零边缘守卫的 **纯色/平滑分块复杂度自适应旁路**。
  - 动图（GIF / Animated WebP，支持 `≤ 64 MiB` 容器与归档流）采用 **`AnimTurbo V2` 三级 `O(1)` 异步流水线**（4 槽 `1×` `mmap` 原地 NEON 白底融合预取 ∥ 全链路 **Direct QNN ION 零拷贝推理** ∥ 独立 EGL/HEVC 异步编码线程 + GLES 3.0 `dirtyRect` 局部纹理上传与双槽 FBO 显存增量同步），通过视频编码帧间引擎 V2 执行 `8×8` 抗抖动差分、逐块黄金背景反遮挡恢复、`TMVP` 速度投影、`1/s`-pel 高分亚像素运动补偿、`16×16→8×8` 轮廓四叉树分裂、跨缝单/双滑窗 ROI（`SingleTileRoi` / `DualSlidingRoi`）、多脏簇图集（`MultiTileRoiAtlas`）及 **`>= 30 fps` 自动启用的真值门控分层 B 帧微 GOP**。
  - 默认开启 **双尺度 NPU 光流智能补帧（`Practical-RIFE v4.25-lite`，最高 60fps，极简单开关）**：升级 **Direct QNN ION + `O3` 图优化 + 6 通道缓存零拷贝复用**（SM8750 热加载 `49–58 ms`），在 `1×` 源图对上推理双向光流与遮挡掩膜（内置四重防伪影门控与首尾循环桥接），由 OpenGL ES 3.0 双槽高分纹理着色器直接在 GPU 反向 Warp 合成 `2×–4×` 中间帧（**0 额外超分推理、0 额外 4K Bitmap**），在线与离线统一经硬件 **H.265 / HEVC**（自动降级 **H.264 / AVC**）流式封装为 `.mp4`，并由 `Mp4AnimPlayer` + `GL_TEXTURE_EXTERNAL_OES` 零拷贝无撕裂播放。
- **智能自适应倍率（`2× / 3× / 4×`）**：
  - 默认 **智能自适应（Auto 2×–4×）** 根据原图尺寸、防 OOM 像素预算与模型能力自动匹配倍率（小图最高 4×、中高分辨率 2×–3×），亦可在设置或阅读菜单手动锁定 `2×`、`3×`、`4×`。
- **手动离线批量超分（`OfflineTurboPipeline V2`）与「超分区」**：
  - 在 **下载页** 长按选中画廊后点击 **批量超分** 按钮，由纯离线特化三级异步流水线（3 线程保序并行 `inBitmap` 解码 + 单遍 NEON 融合探测 + 漫画留白紧致内容区 ROI 裁切 ∥ 满载 NPU + `OutputBitmapPool` + `ENAF` 双模型动态分流 / `Tier 1.5` 旁路 ∥ 4 线程 C++ 零堆直写 `.ehimg` 无损 `RGB24/Luma8 + Planar Sub-Up + LZ4` 编码）驱动，内置全画廊 `K=64` 历史 pHash 锚点召回、**CG 差分画集局部增量超分 & 重复页零重算复用**、保序批量检查点与阅读器活跃自动礼让（Reader-First QoS）。
  - 产物与 `enhance_meta.json` 独立保存于下载目录 `ehviewer_enhanced/` 下，并在侧边栏 **超分区** 中统一管理；从超分区阅读**直出预超分图片（`.ehimg` `mmap` 零拷贝直读 / `.jpg/.webp/.heic/.mp4`）、零在线重算**，保存/导出 `.ehimg` 时自动无损转码 `.png`，删除产物时**不会删除原始下载画廊及原图**。
- **阅读器实时超分角标**：
  - 阅读器右上角支持展示当前页的超分倍率（如 `超分 4×`），并可按需开启展示具体使用的模型名称。

---

## 内置模型矩阵（8 大可见家族共 18 款超分模型 + 1 款 RIFE 光流补帧模型全量打包于 APK）

APK 已内置 8 大用户可选超分家族共 **18 款静态 Shape `.onnx` 超分模型**（`27.38 MiB`，含 6 款 Wave 4.5 全分辨率感知蒸馏 `EhSR Turbo v4.5` 彩图/1通道黑白漫 `W8A8` 模型、3 款 `AnimeJaNai V3` `W8A8` QAT 模型、6 款 `SRVGG/RRDB` `W8A16` NHWC `UINT8` 模型与 3 款 `Real-CUGAN` 原生 NHWC `FP16` 模型）以及 **1 款内置 `Practical-RIFE v4.25-lite`（`384×384` 原生 `FP16`，`11.35 MiB`）光流补帧模型**（全部通过 `rank <= 5` QNN HTP 契约校验），同时支持在设置中通过系统文件选择器导入自定义标准静态 Shape NCHW/NHWC FP32 / FP16 / QDQ `.onnx` 超分模型：

| 模型家族 | 档位 / 资产 | 适用场景 | 开源协议 |
| :--- | :--- | :--- | :--- |
| **EhSR Turbo v4.5（Wave 4.5 Anime-6B 感知蒸馏）** | 2× (`Tile 320`) / 3× & 4× (`Tile 256`, `ov=10`) + 内置 1-Ch 黑白漫专模 | 全分辨率 Hexagon v79 `W8A8` 极速感知蒸馏模型（二阶盲退化 + VGG19/GAN），黑白漫自动切 1 通道专模，4× 观感逼近 Anime 6B 且提速 40×+ | Apache-2.0 |
| **AnimeVideo v3**（默认静图） | 2× / 3× / 4× | 推理快，漫图线条、网点与对白文字均衡 | BSD-3-Clause |
| **Real-CUGAN 保守版** | 2× / 3× / 4× | 对细小日漫笔画保守，极低振铃伪影（离线支持混合 `ENAF` 提速） | MIT |
| **APISR RRDB** | 2× / 4× | 6-RRDB 网络，擅长重建手绘线稿与修复压缩伪影（离线支持 `ENAF` 提速） | MIT |
| **Real-ESRGAN Anime 6B** | 4×（支持端侧重采样 2×/3×） | 高画质彩色插画 / CG 细节精修 | BSD-3-Clause |
| **AnimeJaNai HD V3 Compact** | 2× (`W8A8` QAT) | 动漫纹理、暗部网点与细笔画保真，兼任 2× `ENAF` 快伴生 | CC-BY-NC-SA-4.0 |
| **AnimeJaNai UltraCompact**（默认动图） | 2× (`W8A8` QAT) | ~0.3 MB 轻量高速，专为多帧动图流畅超分优化 | CC-BY-NC-SA-4.0 |
| **AnimeJaNai SuperUltraCompact** | 2× (`W8A8` QAT) | ~74 KB 极致轻量，适合百帧级高频动图批处理 | CC-BY-NC-SA-4.0 |
> 完整模型清单、SHA-256 与上游来源见 [`app/src/main/assets/enhance_models/THIRD_PARTY_NOTICES.md`](app/src/main/assets/enhance_models/THIRD_PARTY_NOTICES.md)。

---

## Download（下载、并存升级与数据迁移）

- **EhViewer Enhanced 官方发布页**：[GitHub Releases (`Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced`)](https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced/releases)
- **完整版本更新日志**：[CHANGELOG.md](CHANGELOG.md)
- **安装说明（仅 `arm64-v8a`，支持 16KB 页对齐）**：
  - **覆盖升级**：所有 `EhViewer Enhanced` 发布版本（`v2.0.2.10-enhance.1` 及之后）包名均为 `com.xjs.ehviewer.enhanced` 且共用同一发布签名，直接覆盖安装即可保留全部设置与超分区数据。
  - **与原版并存及迁移**：可与原版 `com.xjs.ehviewer` 同机安装并存；如需迁移原版数据，可在原版 **设置 → 高级 → 导出数据** 后，在本版 **设置 → 高级 → 导入数据**，再登录 Cookie 并于 **设置 → 下载 → 下载路径** 重新授权原下载目录。

<details>
<summary>上游原版 Ehviewer_CN_SXJ 渠道与交流信息（点击展开）</summary>

- 上游仓库：[https://github.com/xiaojieonly/Ehviewer_CN_SXJ](https://github.com/xiaojieonly/Ehviewer_CN_SXJ)
- [常见问题汇总](https://github.com/xiaojieonly/Ehviewer_CN_SXJ/blob/BiLi_PC_Gamer/feedauthor/EhviewerIssue.md)
- [支持原作者（要饭嘛不寒掺）](https://github.com/xiaojieonly/Ehviewer_CN_SXJ/blob/BiLi_PC_Gamer/feedauthor/support.md)
- 上游作者通知频道：Telegram群 https://telegram.me/+WyclP8pPlk-JfbwS / Telegram通知群 https://telegram.me/Ehviewer_xiaojieonly_channel / X 账号 https://x.com/Sherloc21784244

</details>

---

# Changelog

完整更新记录请参阅 [CHANGELOG.md](CHANGELOG.md)。近期版本摘要：

## 2026/12/12
### EhViewer Enhanced v2.0.2.10-enhance.18
- **`AnimTurbo V2` 三级零膨胀动图流水线 & GLES 3.0 局部脏区上传**：4 槽 `1×` 原地 NEON 白底融合预取线程 + 独立 EGL/HEVC 异步编码线程 + `RefSlot` 短时上传栅栏（`0` 额外 4K `Bitmap`）+ `dirtyRect` 局部纹理上传与双槽 FBO 显存增量同步，解码与编码等待压至 `1–4 ms`，在线本地动图走 `mmap` 零拷贝直读并支持视口即时热替换与异步 `EnhanceDiskCache` 落盘
- **视频编码级帧间引擎 V2（高帧率局部运动自动启用分层 B 帧）**：新增逐块黄金背景反遮挡恢复、`TMVP` 速度投影、`1/s`-pel 亚像素运动补偿、`16×16→8×8` 轮廓分裂、`DualSlidingRoi` 双滑窗及 `>=30fps` 自动启用的真值门控分层 B 帧微 GOP
- **全链路 Direct QNN ION 统一与骁龙 8 Elite (`SM8750`) 实测**：单/双滑窗与多簇 ROI 单次锁图直通 ION，`RifeVfiEngine` 升级 `O3` + Direct QNN ION（热启动 **`49–58 ms`**、6 通道复用 **`29.5 ms/次`**）；33fps 25 帧局部运动动图自动命中 `biB=12`、NPU 分块 **`30/150`（`-80%`）**、`inferMs = 51 ms`（`2.04 ms/帧`）、`rectArea = 15.6%`，输出 50 帧 `66.7fps` HEVC 总耗时 **`1,048 ms`**（纯超分+编码仅 `~234 ms`）

## 2026/12/11
### EhViewer Enhanced v2.0.2.10-enhance.17
- **`EhSR Turbo v4.5` Hexagon v79 VTCM 分块几何寻优（0 画质损失）**：经 SM8750 8 MB VTCM 三轮硅片横评，将 `2×` 升级至 **`Tile 320, overlap = 10`**（`1200×1700` 分块 `48 → 24` 减半）、`3× / 4×` 升级至 **`Tile 256, overlap = 10`**（`480×704` 分块 `15 → 6` 减少 60%），重设静态形状 `0` 比特漂移、全图 PSNR 差距 `≤ 0.03 dB`；真机 `rgb_x4 / luma_x4` 最快双双突破 **`9 ms`**（较 `Anime 6B` 提速 **`40.8×`**）、`luma_x3` 降至 **`5 ms`**、`rgb_x2` 降至 **`24 ms`**（提速 `~23%`）
- **在线阅读缓存 `EnhanceDiskCache` 升级 100% 数学无损极速 `.ehimg`**：`sr_ehimg.cpp` 新增 `FMT_AUTO` 单遍 NEON 早退无损探测（黑白自动 `Luma8`、彩图 `RGB24`、透明 `RGBA32`）与 `256 KiB` 定长分块流式写入（零大 `ByteArray` 分配），读取侧采用 `pread` + `ImageSizeGuard` + `mmap` 零拷贝大核直解并兼容既有缓存，消除在线预加载 `WebP q92` 二次有损压缩与 `120+ ms` 编码开销（8.16 MP 黑白页落盘低至 `9.7–15.5 ms`、并发回读 `18–23 ms`）

### EhViewer Enhanced v2.0.2.10-enhance.16
- **Wave 4.5 全分辨率感知重构 `EhSR Turbo v4.5`（6 模型总重再降至 `2.38 MiB`）**：取消 `S2D(2)` 空间砍半，全部 `2×/3×/4×` 彩图与 1 通道黑白漫专模升级为全分辨率 `EhSRFullRes`（`C=64, B=8/10/12`，`Tile 256/192/192`）与每 4 块周期残差跳连，根治低清压缩图 4× 肉眼发糊问题并保持旧 `ehsr_v4` 配置无缝兼容
- **`Real-ESRGAN Anime 6B` 全倍率感知蒸馏 + 二阶盲退化 + UNet-SN GAN + 感知 W8A8 QAT**：引入 35% Real-ESRGAN 二阶盲退化（双阶段高斯/2D sinc 振铃滤波 + 双重压缩）、4 层 VGG19 与 `UNetDiscriminatorSN` GAN 精修，搭配残差链 `SmoothQuant` 与 100% 冻结 FP32 感知 QAT（6 款模型 `W8A8 vs FP32 = 42.83–48.49 dB`）
- **骁龙 8 Elite (`SM8750`) 真机实测**：`ehsr_v4_rgb_x4` / `luma_x4` 单页稳态 **`12.0 ms` / `11.3 ms`**（较 `Anime 6B` 提速 **`30.6×`–`32.5×`**、较 `AnimeVideo v3` 提速 **`3.5×`–`3.7×`**），二阶盲退化 `EdgeRatio` 显著超越旧 `EhSR v4` 与 `AnimeVideo v3` 并逼近 `Anime 6B`；搭配 Wave 5 `.ehimg` 无损离线批处理达 **`31.83 p/s`**（24 页 8.16 MP 彩图 `754 ms`）与 **`71.01 p/s`**（12 页 4× 黑白漫 `169 ms`）

### EhViewer Enhanced v2.0.2.10-enhance.15
- **Wave 5 无损极速本地格式 `.ehimg`（`RGB24/Luma8 + Planar Sub-Up + LZ4`）**：`sr_ehimg.cpp` + 官方 BSD-2-Clause `LZ4` 实现 L2 缓存分条 100% 数学无损本地缓存，黑白自动 `Luma8`、彩色自动 `RGB24`（无色度子采样、零红蓝细线溢色），C++ 零堆直写文件并支持阅读器 `mmap` 零拷贝直读；保存/导出图片时自动无损转码标准 `.png`（实测 `0` 像素误差）
- **Stage 1 三线程保序解码 + 单遍 NEON 融合探测**：`nativeProbeSourceBitmap` 将 4 遍全图扫描合为单遍无除法 NEON（`6.04 ms → 0.91 ms`，提速 `6.64×`），配合 3 线程并行解码与 `160 MiB` 4 线程满并发编码扩容，同步加固 `K=64` 历史直写召回与暂停清理边界
- **骁龙 8 Elite (`SM8750`) 离线端到端实测**：`EhSR Turbo v4` 24 页 8.16 MP 黑白漫 **`397 ms`（`60.45 p/s`，较 Wave 4 再提速 `4.26×`，NPU 占比 `85.1%`）**、24 页 8.16 MP 全彩图 **`477 ms`（`50.31 p/s`，提速 `3.99×`，100% 无损）**、12 页 4× 黑白漫 **`93 ms`（`129.03 p/s`）**、12 页 4× 彩图 **`150 ms`（`80.00 p/s`）**

## 2026/12/10
### EhViewer Enhanced v2.0.2.10-enhance.14
- **Wave 4 Hexagon v79 原生超分家族 `EhSR Turbo v4` + 1 通道黑白漫灰度引擎**：新增 6 款专为 Hexagon v79 打造的 `S2D2 Two-Stage + EcbRepConv` `W8A8` 蒸馏模型（`2× Tile 384 / 3× & 4× Tile 256` 彩图 + 隐藏伴生 1 通道黑白漫专模，共 `2.96 MiB`），配合 `< 0.2 ms` ARM64 NEON 黑白页检测自动切换 1/3 ION DMA 灰度通道；在未见真实动漫与日漫测试集上全倍率画质超越 `AnimeVideo v3` 与 `Real-CUGAN 保守版`（`2×` 彩图 `35.96 dB`、黑白漫 `28.54 dB`）
- **OfflineTurbo V2 全栈离线极速流水线（Wave 1–3）**：落地漫画留白紧致内容区 ROI 裁切、全画廊 `K=64` 历史 pHash 锚点增量复用、4 线程自适应 SIMD JPEG/WebP 编码、3 款 `AnimeJaNai V3` Deploy-before-QAT `W8A8` 升级（`2.66×–2.90×` 提速）与重型模型 `Tier 1.5` NEON 旁路 + 混合格式 `ENAF` 双模型动态分流
- **骁龙 8 Elite (`SM8750`) 真机实测**：`EhSR Turbo v4` 单页 `1200×1700 2×` 彩图 **`14.9 ms`** / 黑白漫 **`12.2 ms`**，`480×704 4×` 仅 **`5.8–6.9 ms`**；24 页 8.16 MP 离线全链路批处理达 **`14.18 p/s`（`1,692 ms`，NPU 仅 `297 ms`）**，12 页 4× 5.4 MP 达 **`50.00 p/s`（`240 ms`）**

### EhViewer Enhanced v2.0.2.10-enhance.13
- **原生 C++ QNN HTP 零拷贝直连引擎（P2）**：`sr_qnn.cpp` 通过 `dlopen` 直连 `libQnnHtp.so` + `rpcmem` ION 零拷贝共享内存直接执行 ORT 在线生成的 Context Binary，整页分块探针、NEON NHWC 提取、双缓冲乒乓推理与融合全部下沉 C++，保持自动降级 ORT/CPU 兜底
- **全系 12 模型算子深度重写与 NHWC 量化（P0/P1）**：6 款 `SRVGG` 完成尾部重采样与残差代数折叠、3 款 `RRDB`（`Anime 6B / APISR`）将上采样重写为 4×`Conv2×2 + DepthToSpace` 并升级 `W8A16` QDQ NHWC `UINT8` 直输直出、3 款 `Real-CUGAN` 升级 NHWC `FP16`，内置超分模型总体积由 `36.57 MiB` 降至 **`25.04 MiB`**（`-31.5%`）
- **端到端低延迟与阅读器协同（P3-D）**：新增 `400 ms` 防抖 HTP Idle 省电回落（突发期 0 次 DCVS 抖动）、`72 MiB` 静态输出 `EnhanceBitmapPool` 复用、预加载原生 `libwebp` 异步落盘及 `<=4096px` 静态图零拷贝单纹理 `TILE_FULL` GL 上传；骁龙 8 Elite (`SM8750`) 实测 `av3_x4` 稳态 **`43.0 ms`**（4 页连跑 `195 ms`）、`av3_x2` 1200×1700 **`200.3 ms`**、`cugan_x4` **`147.3 ms`**、`uc_x2` **`30.0 ms`**、`a6b_x4` 最快 **`391 ms`**

### EhViewer Enhanced v2.0.2.10-enhance.12
- **根治 2000+ 张大批量长时离线超分内存泄漏与崩溃**：修复 `sr_anim.cpp` 静/动图 `libwebp` 编码遗漏 `WebPPictureFree` 导致的每图 `9–40 MiB` 原生内存永久泄漏，不透明静图新增零中间缓冲 `WebPPictureImportRGBX` 直编路径
- **离线管线与 NPU 会话内存收敛**：`OfflineTurboPipeline` 改为先申请许可再分配输出 Bitmap（并发上限降至 `2`）、修复 `OfflineStaticAnchorCache` 切页逐页销毁重建 Bug、混有动图前自动排空并释放静态池并接入 `onTrimMemory` 降载；`OrtQnnUpscaler` 新增 `Workspace` LRU 复用消除 `Auto` 倍率切换 `DirectByteBuffer` 堆积，收敛 QNN 会话至 `2/3-Slot` 并加入 `60 s` 温控迟滞与中断安全等待
- **原生 OOM / EGL / UI 缓存加固**：补齐 `sr_tile.cpp` 与 `sr_anim.cpp` JNI `std::bad_alloc` 防护与 RAII 解锁守卫，修复 `Mp4AnimEncoder` 的 `MediaMuxer` 异常释放与 `EGL_DEFAULT_DISPLAY` 误销毁问题，超分区列表缩略图改为 `8 MiB` 有界 `LruCache`

## 2026/12/07
### EhViewer Enhanced v2.0.2.10-enhance.11
- **统一硬件 HEVC/AVC `.mp4` 视频管线与 `GL_TEXTURE_EXTERNAL_OES` 零拷贝播放**：在线与离线动图超分统一升级硬件 `video/hevc`（自动降级 `video/avc`）流式封装 `.mp4`（白底透明合成、`1 ms` 精度 VFR 时间戳、36B `EHMP4M1\0` 奇尺寸逻辑裁剪盒）与硬件 `MediaCodec` + OES 零拷贝无黑闪热替换播放，根治 4K 长帧动图内存暴涨崩溃与体积膨胀（`4096×4096` 139 帧产物仅 `19.43 MiB`）
- **双尺度 NPU 光流智能补帧（`Practical-RIFE v4.25-lite`，最高 60fps，默认开启 + 极简单开关）**：内置 `rife_v4_25_lite_384.onnx`（`QNN_HTP` 热缓存加载仅 `38–40 ms`、单帧光流 `~8.7 ms`）+ OpenGL ES 3.0 双槽高分纹理 GPU 反向 Warp（**0 额外超分推理、0 额外 4K Bitmap**），搭配四重防伪影门控（自动跳过 `<28 ms` 高帧率、`>160 ms` 停顿与硬切镜，支持首尾循环桥接）
- **骁龙 8 Elite (`SM8750`) 真机量化验证**：`4096×4096` `24→48fps`（277 帧，`22.96 MiB`）总耗时仅 `+10.4%`、4K 线条锐度保留率 **`98.3%`**、相邻帧跳变 `-31.7%`；奇数帧抽帧真值测试较不补帧 **`+3.88 dB` PSNR / `+0.1232` SSIM**，较 50/50 线性混帧锐度提升 **`+10.4%`**

## 2026/12/04
### EhViewer Enhanced v2.0.2.10-enhance.10
- **M4 空域复杂度旁路、多脏簇 Atlas 与 `16×16` 宏块运动补偿 Warp**：全窗口纯色/平滑块直出融合（漫画网点零误判），2–4 离散小脏簇单次 NPU 拼图，2D 图层运动帧跳过最高 `55.5%` 分块（`cel_motion_16f` 4× 仅 `1.05 s`）
- **拓扑感知 `W8A16` QDQ + 原生 `FP16` 混合模型矩阵**：`AnimeVideo v3` 与 `AnimeJaNai` 全系 6 款模型升级 Hexagon HMX 定点 `W8A16` QDQ（体积缩减 `-46.5%`、推理再提速 `8%–18%`），`Real-CUGAN / RRDB` 保持峰值原生 `FP16`（内置资产总计降至 `36.57 MiB`）
- **纯离线特化引擎 `OfflineTurboPipeline`**：三级异步流水线 + `OutputBitmapPool` + 双线程原生 `libwebp` 高速编码 + 双槽 **CG 差分集/重复页增量复用** + 保序批量检查点 + 阅读优先 QoS，骁龙 8 Elite (`SM8750`) 实测 12 页 4× CG 差分包仅 **`0.85 s`（提速 `~4.4×`）**

### EhViewer Enhanced v2.0.2.10-enhance.9
- **M3 原生 FP16 内置模型矩阵与双栈动态 I/O**：全部 12 款内置模型重导出原生 FP16（模型总体积减半至 `38.99 MiB`，APK 缩减约 `35 MiB`），运行时动态分派 `FLOAT16 / FLOAT`，完整兼容外部导入 FP32 / FP16 `.onnx` 模型
- **VTCM 感知 4× 分块与 CPU/NPU 双缓冲流水线**：`Real-CUGAN / APISR / Anime 6B` 4× 升级 `192` 分块，`AnimeVideo v3` 4× 驻留 `8 MB` VTCM；双槽 Direct `ByteBuffer` 并行重叠 NPU 推理与 ARM64 NEON 提取融合
- **双线程保序异步 `WebPMux` 编码与快速精确 GME**：骁龙 8 Elite (`SM8750`) 实测 41 帧 4× 动图热缓存超分降至 **`5.24 s`（提速 `2.02×`）**、24 帧 GIF 降至 **`1.25 s`（提速 `2.29×`）**

### EhViewer Enhanced v2.0.2.10-enhance.8
- **动图 4× 画质去涂抹与 `TwoPass2x` 虚拟分块时序复用**：为 2× 模型 4× 级联打通时序 ROI/局部网格复用，并引入 `σ=0.9` 中间图滤波、可分离双三次平坦融合与单通道 Luma NEON 边缘自适应 USM 消除涂抹感（原生 4× 模型保持原始锐利直出）
- **膨胀块双线性写回掩膜（`WriteMask`）**：保留完整 Tile 邻域上下文的同时收窄参考帧写回范围，根治静止背景帧间细节闪烁
- **双槽异步 `WebPMux` 子帧编码 + `WebPDemux` 零中转双缓冲直解**：修复不透明动图 `ALPH` 块体积膨胀（41 帧 4× 产物 `212 MB → 10.66 MB`），局部运动 4× 超分提速最高 `2.88×`，回放省去 `43.2 MB` 中转画布；缓存键升至 `v3`

### EhViewer Enhanced v2.0.2.10-enhance.7
- **解除高帧数动图超分限制**：移除原 `MAX_ANIMATED_FRAMES = 180` 与 `240M` 累计输出像素跳过限制，保留单帧防 OOM 硬边界与 `64 MiB` 容器上限
- **Native GIF `O(1)` 帧内存流式解码**：重构 `sr_anim.cpp` 为逐帧流式读取（替代 `DGifSlurp` 全量预分配），显著压低长帧 GIF 内存峰值；并在骁龙 8 Elite (`SM8750`) 实测通过 240 帧 GIF / 200 帧 WebP 4× 无撕裂流畅播放
- **工程文档与交接体系同步**：更新全套架构、设计与交接文档（`.agents/docs/` 与 `AGENTS.md`）

## 2026/12/03
### EhViewer Enhanced v2.0.2.10-enhance.6
- **P0 单纹理 `TILE_FULL` + 脏行带 `glTexSubImage2D`**：依据 `GL_MAX_TEXTURE_SIZE` 对原生动图启用整图单纹理直传与局部脏行上传，彻底消除 4× 超分动图跨 Tile 上传导致的画面撕裂
- **P1 Native `-O3` 双缓冲 `AnimPlayerCtx` + 精确 PTS 调度**：接管原生 GIF / Animated WebP 及超分产物解码渲染，消除软件 Canvas 拷贝卡顿；兜底 `Drawable` 路径每帧仅绘制一次快照
- **P2 `libwebp` 关键帧 GOP 与 Alpha 压缩优化**：`>= 1080p` 产物收敛 `kmin=7, kmax=12`，无透明动画关闭冗余 `alpha_compression`

### EhViewer Enhanced v2.0.2.10-enhance.5
- **离线超分暂停/断点续跑**：重构离线超分状态与逐页持久化流水线，暂停任务改为完整保留已完成页面与 `enhance_meta.json` 增量进度，继续时自动跳过已验证完成页不重复推理
- **部分产物直接阅读**：只要已生成至少 1 张超分图像，在超分区单击卡片（含暂停/运行中/失败状态）即可直接进入阅读器浏览当前已完成页
- **超分区长按多选与隔离删除**：对齐下载页引入长按多选及 `FabLayout`（全选 / 继续 / 暂停 / 删除），删除操作统一移至长按多选批量确认并严格隔离于 `ehviewer_enhanced/`
- **批量进度弹窗同步**：下载页离线超分进度弹窗按钮调整为「暂停」并实时同步暂停/完成状态

### EhViewer Enhanced v2.0.2.10-enhance.4
- **静/动图模型独立配置与 2-Slot LRU 缓存**：支持在设置与阅读快捷菜单分别指定静态图与动图模型；归一化旧版偏好中遗留的 spec ID，避免升级后超分缓存失效。
- **智能自适应倍率（Auto 2×–4×）与手动 2×/3×/4× 档位**：依据原图分辨率与 OOM 安全阈值自动选择最优倍率，动图与静图遵循统一倍率策略。
- **12 款模型全量内置 APK & QNN HTP 6D→4D 卷积兼容修复**：打包 7 大家族共 12 个静态 Shape `.onnx` 模型；修复 `apisr_rrdb_x2` 因 6D `PixelUnshuffle` 导致 QNN `ComposeGraph` 6007 报错的问题并在骁龙 8 Elite 真机验证通过。
- **离线批量超分与「超分区」**：下载页多选新增 `批量超分` 前台任务，结果独立存放在 `ehviewer_enhanced/`；侧边栏 `超分区` 支持零重算直读预超分画廊与隔离删除（不伤及原始下载）。
- **阅读器超分状态角标**：右上角实时展示 `超分 2×/3×/4×` 及可选具体模型名称。

## 2026/12/03
### EhViewer Enhanced v2.0.2.10-enhance.3
- 新增基于视频编码思想的动图 2× 时序超分引擎（`8×8` 抗抖动块差分、`K≤4` 黄金+近期参考环、GME 全局平移补偿、动态单 Tile ROI 与 2D 单位分解局部融合）。
- 启用 Native `-O3` 与持久 `WebPPicture` 增量脏区编码，降低多帧动图超分耗时与输出体积。
- 修复 `> 10 MiB` 多帧动图容器被误降采样/跳过的问题（动图容器上限放宽至 `64 MiB`）。

## 2026/12/02
### EhViewer Enhanced v2.0.2.10-enhance.2
- 修复进入主界面触发自动检查更新时因 `2.0.2.10-enhance.1` 后缀导致的 `NumberFormatException` 崩溃；更新检查元数据指向本仓库并强化异常兜底。

## 2026/12/02
### EhViewer Enhanced v2.0.2.10-enhance.1
- 发布首个端侧 2× NPU 在线超分版本（ONNX Runtime 1.29.0 + QNN HTP/GPU/CPU 降级、GL 无缝原地热替换、向后预超分磁盘缓存、`arm64-v8a` 16KB 页对齐与独立并存包配置）。

---

<details>
<summary>上游原版 Ehviewer_CN_SXJ 历史版本更新日志（2.0.2.9 及更早，点击展开）</summary>

## 2026/12/01
### 新版发布2.0.2.9
- 改进 GLRootView 与 GalleryActivity 中的 EGL 显示初始化与错误处理
- 为目录获取方法增加 sContext 空值检查
- 增加分页分割检查与复制方法，改进状态管理
- 更新下载超时设置并改进相关界面处理
- 重构 DownloadsScene 与 DownloadPaginationController 的分页处理

## 2026/11/02
### 新版发布2.0.2.7
- 添加本地导入筛选功能
- 修复导入本地画廊信息时可能崩溃的问题
- 新增从 CBOR 格式读取本地画廊的功能
- 汞齐 ：avoid leaking the buffer global ref in create stream helpers (#2878)

## 2026/10/21
### 新版发布2.0.2.6 
- 表站图床host过期，紧急修复

## 2026/10/01
### 新版发布2.0.2.5 国庆节快乐~
- 为 Gallery_Tags 增加 LOCATION 标签分类，并同步更新相关数据库处理
- 改进 SpiderInfo 解析并增强 RestoreDownloadPreference 功能
- 添加阅读刷新率设置功能
- 重构下载页，新增下载归档导入、批量操作、选择监听器、搜索控制器及分页控制器
- 修复阅读进度重置功能 by: Mios-dream
- 添加本地相册导入功能
- 修复归档解压因文件名超长导致的导入失败

## 2026/09/01
### 新版发布2.0.2.4
- 更新Gradle插件和Gradle包装器版本
- 增强异常处理，捕获 NoSuchElementException 以避免潜在的错误
- 添加读取画廊信息头的功能，优化内存处理并增强异常捕获
- 添加封面图像对话框功能，优化下载服务通知和动画效果
- 重构SelectItemWithIconAdapter为Kotlin并删除旧Java实现
- 更新归档下载功能，重构下载管理器为Kotlin，添加新服务和进度通知，添加暂停继续下载功能
- 在更新对话框中增加支持链接与赞助按钮
- 猫尾草: 抽离下载信息监听器接口

## 2026/08/01
### 新版发布2.0.2.3
- 修复页码显示延迟的问题 / 添加重置阅读进度功能以更新UI
- 更新 AboutFragment / 增强图像解码错误处理 / 添加获取可编辑评论的功能

## 2026/08/01
### 新版发布2.0.2.2
- 修复了浏览历史未正确保存的问题
- 修复评论时输入框被键盘遮挡的问题

## 2026/07/01
### 新版发布2.0.2.1
- 修复底部导航栏导致的页面遮蔽与浏览自动下载问题
- 实现 WiFi 下载迁移、多语言支持与“阅读时同步下载”功能

## 2026/06/01
### 新版发布2.0.1.8
- jsoup 调整、`SpiderDen` 线程安全重构、`ArchiverDownloadCompleter` 及小米系统后台优化

## 2026/05/01
### 新版发布2.0.1.7
- 修复 SpiderInfo 读取 OOM、升级 JDK 至 21 / Gradle 9.3.1 / AGP 9.1.1、修复图片搜索与按标签搜索

## 2026/04/01
### 新版发布2.0.1.6
- 排行榜跳转、EGL 初始化回退、`Target` 解析及 Kotlin 迁移

## 2026/03/01
### 新版发布2.0.1.5
- `BitmapUtils` 溢出修复、VPN 检测及登录流程异常优化

## 2026/02/01
### 新版发布2.0.1.4
- 适配 Android `targetSdkVersion 30` 文件管理权限与 WebView/Cookie 登录优化

## 2026/01/01 - 2026/01/05
### 新版发布2.0.1.0 - 2.0.1.2
- 回归旧版解码并引入 `libwebp`、16KB 页大小设备适配、下载分类与文件大小排序

- [2025年更新日志-人生的不起落落落落](feedauthor/year2025-life-broken-down.md)  
- [2024年更新日志-感谢大家的支持](feedauthor/year2024-thanks.md)  
- [2023年更新日志-时间过的好快](feedauthor/year2023-boom.md)  
- [2022年更新日志-成长](feedauthor/year2022-growing-up.md)  
- [2021年更新日志-艰难起步](feedauthor/year2021-step-begin.md)  
- [2020年更新日志-爱与痛的开始](feedauthor/year2020-love-begin.md)  

</details>

---

# Screenshot

![screenshot-01](fastlane/metadata/android/en-US/images/phoneScreenshots/1.png)

---

# Build

构建需要 **JDK 21** 与 Android NDK / CMake（仅构建 `arm64-v8a` ABI）：

**Windows (PowerShell)**:

```powershell
git clone https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced.git
cd Ehviewer_CN_SXJ_IamgeEnhanced
.\gradlew.bat :app:assembleAppReleaseDebug
```

**Linux / macOS**:

```bash
git clone https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced.git
cd Ehviewer_CN_SXJ_IamgeEnhanced
./gradlew :app:assembleAppReleaseDebug
```

生成的 APK 位于 `app/build/outputs/apk/appRelease/` 目录下（Debug / Release 对应子目录）。

---

# Thanks

- 感谢上游项目作者与维护者 [`xiaojieonly/Ehviewer_CN_SXJ`](https://github.com/xiaojieonly/Ehviewer_CN_SXJ)（[感谢名单](https://github.com/xiaojieonly/Ehviewer_CN_SXJ/blob/BiLi_PC_Gamer/feedauthor/thankyou.md)）
- 感谢 EhViewer 奠基人 [Hippo/seven332](https://github.com/seven332)

本项目使用了以下开源项目与 AI 模型（端侧模型版权声明详见 [`THIRD_PARTY_NOTICES.md`](app/src/main/assets/enhance_models/THIRD_PARTY_NOTICES.md)）：

- [ONNX Runtime](https://github.com/microsoft/onnxruntime) & [Qualcomm AI Engine Direct (QNN)](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk)
- [Real-ESRGAN (`realesr-animevideov3` / `RealESRGAN_x4plus_anime_6B`)](https://github.com/xinntao/Real-ESRGAN)
- [Real-CUGAN (`ailab`)](https://github.com/bilibili/ailab/tree/main/Real-CUGAN)
- [APISR (`Kiteretsu77/APISR`)](https://github.com/Kiteretsu77/APISR)
- [AnimeJaNai (`the-database/mpv-upscale-2x_animejanai`)](https://github.com/the-database/mpv-upscale-2x_animejanai)
- [libwebp](https://chromium.googlesource.com/webm/libwebp) / [giflib](http://giflib.sourceforge.net) / [libjpeg-turbo](http://libjpeg-turbo.virtualgl.org/) / [libpng](http://www.libpng.org/pub/png/libpng.html)
- [AOSP](http://source.android.com/) / [android-advancedrecyclerview](https://github.com/h6ah4i/android-advancedrecyclerview) / [greenDAO](https://github.com/greenrobot/greenDAO) / [jsoup](https://github.com/jhy/jsoup) / [okhttp](https://github.com/square/okhttp) / [ShowcaseView](https://github.com/amlcurran/ShowcaseView)

## 状态

[![Alt](https://repobeats.axiom.co/api/embed/e6becb5b041dae430dff7f85581aa1f91975d416.svg "Repobeats analytics image")](https://github.com/xiaojieonly/Ehviewer_CN_SXJ/pulse)
