# M4 稀疏分块 · 宏块运动补偿 · 敏感度混合量化 · 纯离线特化流水线 统一提速方案

> **日期**：2026-12-04 · **基线**：`v2.0.2.10-enhance.9`（`02b0e16`，`versionCode 120`）
> **状态**：`M4-1` ~ `M4-4` 全部已完成代码实现、JVM 单测、16KB 页对齐核验与骁龙 8 Elite（`SM8750`）真机实测验收（见 [附录 C](#c-m4-落地后-sm8750a4lq025820000030真机实测验收与定案)）
> **关联文档**：[`.agents/docs/DESIGN_IMAGE_ENHANCE_2X.md`](DESIGN_IMAGE_ENHANCE_2X.md) · [`.agents/docs/DESIGN_ANIM_4X_QUALITY_PERF.md`](DESIGN_ANIM_4X_QUALITY_PERF.md) · [`.agents/docs/IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md)

---

## 1. 背景、现状瓶颈拆解与量化目标

在完成 M1–M3（原生 FP16 全模型重导出、CPU/NPU 双缓冲分块流水线、双槽 `WebPMux` 异步编码、`THREAD_PRIORITY_DISPLAY` 调度防降核）后，结合骁龙 8 Elite（`SM8750`，Hexagon v79，`8 MB` VTCM）实测与 `OfflineEnhanceService` 源码剖析，定位出**四大正交算力与吞吐瓶颈**：

| 维度 | `v2.0.2.10-enhance.9` 实测与代码现状 | 根因定位 | 对应学术/工程方向 |
| :--- | :--- | :--- | :--- |
| **时域冗余**<br/>（高运动动图） | `00000178.webp`（`480×704×41 -> 1920×2816`）：<br/>• `AnimeVideo v3` 4×：`5,238 ms`（`inferMs = 4,332 ms`，`pFrames = 0`，`iFrames = 41(masked=40)`，`tiles = 1435/1435`）<br/>• 默认 `UltraCompact` TwoPass 4×：`13,069 ms`（`inferMs = 12,234 ms`，`tiles = 1927/1927`） | 现有 `GME` 仅搜索整幅画面的**单一全局平移 `(dx, dy)`**。当背景静止而前景角色做局部摆动/手势（占画面 `40%–55%`）时，全局最优解退化为 `(0, 0)`，局部脏块铺满所有静态网格 Tile，导致 **40 帧全部退化为整帧 NPU 推理** | **方向 4**：`NEMO` (MobiCom'20) / `NeuroScaler` (SIGCOMM'22)<br/>锚点高分缓存 + **`16×16` 宏块运动估计与重叠块运动补偿 Warp (`OBMC`)**，仅对形变/遮挡高残差块调 NPU |
| **空域冗余**<br/>（静图留白/平涂 & 多小脏簇） | • 漫画对白气泡、页边留白、纯黑画框、CG 大面积天空/赛璐璐平涂块占静态漫画页 `35%–60%` Tile，仍逐块跑完整深度网络<br/>• 动图眨眼 + 说话（2–3 个相距较远的小脏簇）包围盒超出单块 `TileSize`，从 `1` 次 `SingleTileRoi` 退化为 `4–8` 次 `PartialGridTiles` | 1. 缺乏分块内容复杂度感知，对零高频信息的纯色/线性平滑块一视同仁执行 NPU 卷积；<br/>2. `SingleTileRoi` 仅支持连通单包络裁剪，不支持在固定静态输入张量内拼装多个离散小脏簇 | **方向 3**：`ClassSR` (CVPR'21) / `MIA-VSR` (CVPR'24)<br/>**分块复杂度三级旁路**（纯色常数直填 / 平滑块 NEON 双三次直出 / 细节块 NPU）+ **静态 Shape 多脏簇图集拼装 (`MultiRoiAtlas`)** |
| **算子精度与 VTCM 容量墙** | • 全系 12 个模型虽已转 FP16（`38.99 MiB`），权重与激活仍占 16-bit，尚未启用 Hexagon v79 **HMX 8-bit 整数权重/定点张量单元**<br/>• `realesr_animevideov3_x4`（无下采样平坦 16 层 `SRVGG`）在 `tile=192` 下峰值驻留 `10.20 MB > 8 MB VTCM`，发生 DDR 溢出反慢 `30%`，被迫锁在 `tile=128`（每帧 35 块而非 15 块） | FP16 特征图 + FP16 权重使平坦高分辨率网络触顶 `8 MB` 片上紧耦合内存（VTCM），既限制单算子吞吐，又封死了 `128 -> 192` 大分块降调度次数的空间 | **方向 5**：`AdaBM` (CVPR'24) + Qualcomm QNN QDQ<br/>**敏感度感知的静态 ONNX QDQ 混合量化**（主力 `W8A16` + 平坦大模型主干混合 `W8A8` 突破 VTCM 墙解锁 `tile=192`） |
| **纯离线批处理流水线空泡与跨页冗余**<br/>（`OfflineEnhanceService`） | 1. 单线程严格串行 `解压/解码 -> NPU -> Skia 单线程 WebP (method=4) -> 落盘`，`10–20 MP` 大图 WebP 编码耗时 `120–320 ms/页` 反超 NPU 推理，导致 **NPU 空转率达 `45%–65%`**；<br/>2. `EhOfflineEnhanceWorker` 绑在 `THREAD_PRIORITY_BACKGROUND`（被 EAS 钉死在小核）；<br/>3. 每页重复 `createBitmap`（单本 300 页累计分配/GC `> 10 GB` 像素缓冲）+ 每页重写全量 `enhance_meta.json` 与 `index.json`（`O(N^2)` 序列化与 SAF Binder I/O）+ 2-Slot 会话在 `Auto` 多倍率画廊下反复驱逐重载；<br/>4. **CG 差分画集**（同底图换表情/服装/台词，相邻页 `80%–98%` 像素相同）每页从零整图超分 | 离线批处理直接复用了面向单页同步调用的壳层，未利用“全画廊已知、无单帧交互截止期、相邻页高度相关、多核 CPU 与单 NPU 可深度解耦”的纯离线特性 | **方向 6（纯离线特化）**：`OfflineTurboPipeline`<br/>**三级异步流水线（预取解码 ∥ 100% 满载 NPU ∥ 多核原生 `libwebp` 编码）+ 静态页跨页差分复用（CG 差分集特化）+ 输出 Bitmap 池化 + 批量检查点提交 + 阅读优先自适应 QoS** |

### 量化验收目标（固定 `SM8750` 真机与标准测试集）

| 场景 / 样张 | 指标 | M3 基线 (`enhance.9`) | M4 目标 | 核心收益来源 |
| :--- | :--- | :-: | :-: | :--- |
| **静态黑白漫画页**（典型含留白/气泡/网点，2×/4×） | 在线单页耗时 | `1.00×` | **≤ `0.45×–0.65×`**（提速 `35%–55%`） | 方向 3A（纯色/平涂旁路）+ 方向 5（QDQ HMX） |
| **静态全彩插画 / CG**（`480×704` `Real-CUGAN` 4×） | 在线单页耗时 | `200 ms` | **≤ `135 ms`** | 方向 3A + 方向 5（`W8A16` HMX） |
| **纯离线整本漫画批处理**（100–300 页，目录/7z） | 整本端到端吞吐（页/秒） | `1.00×`（NPU 大量等编码/I/O） | **`2.4×–3.5×` 吞吐提升** | `OfflineTurboPipeline` 三级流水 + 原生多线程 WebP + 方向 3A/5 |
| **纯离线 CG 差分画集批处理**（同底图多差分，50–200 页） | 整本端到端总耗时 | `1.00×`（每页全图重算） | **≤ `0.15×–0.30×`（提速 `3.5×–6.5×`）** | **离线跨页差分增量超分** + 三级流水 + 方向 5 |
| **`00000178.webp`**（`480×704×41`，高运动前景） | `AnimeVideo v3` 原生 4× 耗时 | `5,238 ms` | **≤ `2,600 ms`**（再快 `2.0×`） | 方向 4（16×16 BMC Warp）+ 方向 5（混合 QDQ 解锁 `192` Tile）+ 方向 3A |
| **`00000178.webp`**（`480×704×41`，默认配置） | 默认 `UltraCompact` TwoPass 4× 耗时 | `13,069 ms` | **≤ `6,200 ms`**（再快 `2.1×`） | 方向 4（BMC Warp 省双遍块）+ 方向 3A/3B + 方向 5 |
| **`srbench/001.gif`**（`480×640×24`，局部多点运动） | `AnimeVideo v3` 原生 4× / 默认 UC 4× | `1,245 ms` / `2,732 ms` | **≤ `800 ms` / ≤ `1,500 ms`** | 方向 3B（多脏簇单次 Atlas）+ 方向 5 |
| **APK 内置模型总资产体积** | 12 个内置 `.onnx` 合计大小 | `38.99 MiB` | **≤ `21.5 MiB`**（再降 `~45%`） | 方向 5（`QInt8` 逐通道权重压缩） |
| **画质与时序稳定性门禁** | 验证集相对 FP32 模型 PSNR / 静止区帧间抖动 | FP16 `> 52 dB` / `≤ 0.2%` | **QDQ `≥ 44 dB`（无色阶断层）** / 静止区抖动 **`≤ 0.2%`** | 敏感层保护门禁 + 零世代漂移锚点平移 |

---

## 2. 硬性架构约束与三层协同总架构

### 2.1 严守仓库硬性边界（`AGENTS.md` 合规核查）

1. **零离线芯片预编译（100% 可迁移 `.onnx`）**：方向 5 严禁提交 `.dlc` 或芯片绑定的 `.bin` 产物，统一导出**标准静态 Shape ONNX QDQ（`QuantizeLinear` / `DequantizeLinear`，`opset = 21`，张量秩 `≤ 4`）**。高通设备由端侧 ORT QNN EP 在首次加载时通过 `ep.context_enable=1` 在线编译为 HMX 定点图并缓存至本地 `noBackupFilesDir/enhance_qnn_cache/`；非高通或降级设备由 `QNN_GPU` / `ORT_CPU` 直接运行同一份 `.onnx`。
2. **默认模型与倍率策略不变**：静态默认保持 `animevideo_v3`，动图默认保持 `animejanai_ultracompact`，`Auto (2×–4×)` 及手动 `2×/3×/4×` 逻辑不变；原生 4× 模型（`SinglePass`）严禁叠加去涂抹 USM 后处理。
3. **统一外部张量契约与向后兼容**：所有内置 QDQ 模型对外输入输出张量保持 `[1, 3, T, T] -> [1, 3, sT, sT]` 的 `FLOAT16`（或 `FLOAT32`），无需修改 JNI Direct `ByteBuffer` 内存布局；SAF 导入外部 FP32 / FP16 / QDQ `.onnx` 100% 兼容。
4. **阅读状态、16KB 页对齐与超分区隔离不变**：不触碰 `ImageView` 原地热替换矩阵、`ehviewer_enhanced/` 隔离目录及 `GalleryProvider2.save` 原图保存链路；`libehviewer.so` 保持 `-Wl,-z,max-page-size=16384`。

### 2.2 空域 · 时域 · 算子 三层正交协同架构

三项技术在流水线中处于**完全正交的三个层级**，耗时收益呈**乘算叠加**：

$$\text{Total NPU Time} = N_{\text{base\_tiles}} \times \underbrace{(1 - r_{\text{temporal\_warp}})}_{\text{方向 4: 时域块运动补偿}} \times \underbrace{(1 - r_{\text{spatial\_bypass}} - r_{\text{atlas\_pack}})}_{\text{方向 3: 空域分块旁路 + 图集拼装}} \times \underbrace{t_{\text{tile\_qdq}}}_{\text{方向 5: QDQ HMX + 大分块}}$$

```mermaid
flowchart TD
  subgraph L0["输入源"]
    S_IN["静态页 Bitmap<br/>(在线阅读 / 离线超分)"]
    A_IN["动图流式帧 srcBitmap<br/>(sr_anim.cpp O(1) 帧内存)"]
  end

  subgraph L1["Layer 1 · 时域宏块运动补偿层 (方向 4: NEMO / NeuroScaler)"]
    SIG["64-bit 帧签名 + ReferenceFrameRing (K<=4)"]
    BME["16x16 菱形运动估计 nativeEstimateBlockMotion<br/>(零运动早停 + MVP 中值预测 + NEON SAD)"]
    GATE{"抗抖动/防锯齿残差门禁<br/>quadMean & peak 校验"}
    OBMC["OBMC 重叠块运动补偿 Warp<br/>baseSlot.refOut -> targetSlot.refOut<br/>+ anchorSrc 同步整数平移 (零世代漂移)"]
    RES["高残差脏块掩码 WriteMask M(x,y)"]
  end

  subgraph L2["Layer 2 · 空域内容分流与紧凑拼装层 (方向 3: ClassSR + MultiRoiAtlas)"]
    PACK{"残差拓扑路由"}
    ATLAS["MultiRoiAtlas (2~4 小脏簇)<br/>单张 [1,3,T,T] 象限隔离拼装 (g>=16px)<br/>1 次 NPU 调用解决多处局部运动"]
    GRID["TilePlan 网格流水线<br/>(静态全图 / 动图 PartialGrid / MaskedFull)"]
    CLS{"全窗口 T×T 复杂度分级<br/>nativeClassifyAndExtractTile"}
    T0["Tier 0: TILE_SOLID (极差<=2)<br/>常数直填 SrStripContext (0 NPU)"]
    T1["Tier 1: TILE_SMOOTH (零边缘平涂/渐变)<br/>NEON 可分离 Catmull-Rom 双三次 (0 NPU)"]
    T2["Tier 2: TILE_NEURAL (线条/网点/发丝/文字)"]
  end

  subgraph L3["Layer 3 · 算子级混合量化推理层 (方向 5: AdaBM QDQ + Hexagon HMX)"]
    NPU["ORT QNN EP 在线 EPContext 编译<br/>敏感首尾/PRelu/SE 保精度 + Conv 主干 W8A16/W8A8<br/>(av3_x4 装入 8MB VTCM 解锁 Tile=192)"]
  end

  subgraph L4["无缝混成与输出"]
    BLEND["SrStripContext 2D Partition-of-Unity 线性混成<br/>+ 动图掩码回写 dst = (1-M)ref + M*recon"]
    OUT["GL 原地热替换 / 16px 对齐异步 WebPMux 编码"]
  end

  A_IN --> SIG --> BME --> GATE
  GATE -->|"WARP_HIT (平移匹配)"| OBMC
  GATE -->|"RESIDUAL_DIRTY (形变/新显露)"| RES
  OBMC --> BLEND
  RES --> PACK
  PACK -->|"2<=K<=4 小簇装入单 Tile"| ATLAS --> NPU
  PACK -->|"单簇 SingleTileRoi 或大范围脏块"| GRID
  S_IN --> GRID
  GRID --> CLS
  CLS -->|"留白/黑框"| T0 --> BLEND
  CLS -->|"天空/赛璐璐平滑渐变"| T1 --> BLEND
  CLS -->|"高频细节"| T2 --> NPU --> BLEND
  BLEND --> OUT
```

---

## 3. 详细设计一（方向 4）：锚点缓存 + `16×16` 宏块运动补偿 Warp

### 3.1 为什么选择 `16×16` 源宏块 + 整数像素平移

1. **孔径效应与网格对齐**：`8×8` 块在二次元单根直线条上存在孔径歧义（沿线条方向滑动 SAD 均低，易产生伪运动向量）；`16×16` 源宏块既能稳定捕获拐角/笔触结构，又将搜索块数减少 `4×`（`480×704` 仅 `30×44 = 1,320` 块），且与现有 `8×8` `TemporalDiffResult` 呈严格 `1:2×2` 包含关系，放大 `s ∈ {2, 3, 4}` 倍后尺寸为 `32 / 48 / 64 px`，天然对齐 WebP `16 px` 宏块边界。
2. **整数源位移保锐度**：源图整数偏移 `(mv_x, mv_y)` 对应高分缓存 `refOut` 的精确整数偏移 `(s · mv_x, s · mv_y)`，无需在高分图上做亚像素重采样插值，**100% 保留前序关键帧神经网络生成的发丝与线条锐度**；凡存在真实的半像素位移、旋转、缩放或非刚性形变导致块匹配残差超标的宏块，一律交由 NPU 重新推理，绝不强行模糊 Warp。

### 3.2 快速菱形运动估计（`nativeEstimateBlockMotion` in `sr_anim.cpp`）

当 `latestDiff` 在零位移下的脏块比例处于 **`12% ~ 85%`**（低于 `12%` 直接走 `SingleTileRoi` / `MultiRoiAtlas` 更快；高于 `85%` 且全局 `GME` 无效则属场景切换直接走 `FullKeyframe`）时触发：

1. **单遍平面预提取（`< 0.05 ms`）**：利用 NEON 从 `curSrc` 与 `baseSlot.anchorSrc` 提取紧凑 `uint8_t` 亮度平面 `Y = (77R + 150G + 29B) >> 8`（若有透明通道同步提取 `A` 平面）。
2. **零运动早停（Zero-Motion Early Termination）**：若某 `16×16` 宏块覆盖的 `2×2` 个 `8×8` 子块在 `latestDiff` 中全部为 `0`（静止干净），直接标记 `state = STATIC_CLEAN, mv = (0, 0)`，跳过搜索。
3. **运动向量预测（MVP）+ 大/小菱形搜索（LDSP / SDSP，窗口 `±24 px`）**：
   - 先评估候选集：`{(0, 0), median(MV_left, MV_top, MV_topRight), (gmeDx, gmeDy)}`；
   - 以最小 SAD 候选为起点执行步长 `2` 的大菱形搜索（LDSP，每次仅评估新增的 3–5 个非重复点，至多 6 轮）+ 步长 `1` 的小菱形收敛（SDSP，4 邻点）；
   - `16×16` 块 SAD 采用 NEON `vld1q_u8` + `vabdq_u8` + `vpaddlq_u8` 单行 1 条向量指令完成，配合 `accSad >= bestSad` 行级提前截断。
   - **算力开销**：`480×704` 画面按 `50%` 运动宏块（`660` 块 × 平均 `11` 搜索点）计，Oryon 大核耗时 **`< 0.45 ms/帧`**（全剧 40 帧合计 `< 18 ms`，可省去数千毫秒 NPU 推理）。

### 3.3 防鬼影与防笔画错位双门禁（`WARP_HIT` vs `RESIDUAL_DIRTY`）

找到宏块最优 `(mv_x, mv_y)` 后，绝不仅凭 Luma SAD 放行（防止同亮度不同色相的色块误配，或半像素线条错位），必须对宏块内每个 `8×8` 子块在 `anchorSrc(x + mv_x, y + mv_y)` 处执行**与静止帧同级的 RGB+Alpha 残差校验**：

1. **画幅内源域约束**：匹配源窗口 `[x + mv_x, x + mv_x + 8) × [y + mv_y, y + mv_y + 8)` 必须完整落在 `[0, srcW] × [0, srcH]` 内；越界新显露边缘块强制归入 `RESIDUAL_DIRTY`。
2. **色彩与抗抖动门限**：复用 `nativeAnalyzeFrameDiff` 的双指标：
   - **WebP**：`maxRgbDiff < 12` 且 `2×2` Quad 均值差 `maxQuadDiff < 1.8` 且 `maxAlphaDiff < 4`；
   - **GIF**：`maxRgbDiff < 22` 且 `maxQuadDiff < 3.2` 且 `maxAlphaDiff < 4`（容忍固定调色板有序抖动，但拦截真实结构变化）。
3. **高对比笔触亚像素守卫**：若 `8×8` 子块内 `maxLuma - minLuma >= 48`（含锐利线稿/文字边缘）且 `mv != (0, 0)`，将 `maxQuadDiff` 门限收紧 `0.75×`（WebP `1.35`）。若存在半像素运动，子块自动落入 `RESIDUAL_DIRTY` 由 NPU 重算，杜绝线条闪烁或阶梯感。
4. **回退守卫**：仅当块运动补偿使后续需推理的脏 Tile 数（或 Atlas 块数）相对零位移减少 **`≥ 25%` 且至少省 `2` 个 Tile** 时，才采纳 BMC 计划；否则无损回退既有零位移计划，避免全画面剧烈非刚性变形帧白做 Warp。

### 3.4 OBMC 重叠块运动补偿与零世代漂移锚点更新规则

1. **异动邻块边界 OBMC 线性羽化（消除宏块接缝）**：
   - 将所有通过校验的宏块从 `baseSlot.refOut` 合成至 `targetSlot.refOut` 时：若相邻两个 `16×16` 宏块运动向量一致（`mv_A == mv_B`），直接整块连续 `memcpy`；
   - 若相邻宏块 `mv_A != mv_B`，在交界处向两侧各延伸 `o_warp = 4 · scale` 输出像素（对应半个 `8×8` 源块），做对称线性加权混合：
     $$P_{\text{warp}}(x) = (1 - w) \cdot P_{\text{ref}}(x + s \cdot mv_A) + w \cdot P_{\text{ref}}(x + s \cdot mv_B), \quad w \in (0, 1)$$
   - **大剪切边保护**：若相邻块向量差 `max(|mv_Ax - mv_Bx|, |mv_Ay - mv_By|) > 2`（如前景手臂划过静止复杂背景的遮挡交界）且交界块存在中高频梯度（`maxLuma - minLuma >= 24`），自动将交界侧 `8×8` 子块标为 `RESIDUAL_DIRTY`，由膨胀后的 `WriteMask` 引导 NPU 带完整邻域上下文无缝重绘遮挡边缘！
2. **零世代漂移（Zero-Drift）锚点同步不变量（关键防累积误差机制）**：
   - 在生成 `targetSlot.anchorSrc` 时：
     - `STATIC_CLEAN` 块：保持 `baseSlot.anchorSrc(x, y)` 不变；
     - `WARP_HIT`（`mv != 0`）块：**必须从 `baseSlot.anchorSrc(x + mv_x, y + mv_y)` 平移拷贝，严禁直接拷入当前帧 `curSrc(x, y)`**！
       > **原因证明**：若把含 `< 1.8` 压缩微噪的 `curSrc` 写入 `anchorSrc` 而高分 `refOut` 仅平移旧像素，连续 20 帧每次漂移 `1.2` 灰阶将累积 `24` 灰阶色偏却永不触发重算；反之令 `anchorSrc` 与 `refOut` 严格同步平移，`anchorSrc` 永远精确代表生成当前 `refOut` 像素的真实源像素——一旦多帧累积变化跨过 `1.8` 阈值，下一帧差分立即自然触发 `RESIDUAL_DIRTY` 由 NPU 刷新！
     - `RESIDUAL_DIRTY` 块：在 NPU 超分写回 `targetSlot.refOut` 后，由 `updateAnchorDirtyBlocks` 从 `curSrc` 同步刷新 `targetSlot.anchorSrc`。
   - **周期内刷新上限（Intra Refresh Cap）**：为每个 `RefSlot` 维护紧凑 `uint8_t warpChainAge[mbCount]`（仅 `1.3 KB`）。当某宏块连续经历 `mv != 0` 非零平移达 `MAX_WARP_CHAIN = 12` 次时，强制刷新一次并清零计数，彻底封死极端长镜头的世代损失。
3. **编码器脏矩形防花屏铁律（`encoderDirtyRect`）**：
   - 当 `refSlotIndex == lastEncodedSlotIdx` 时，相对于上一已编码帧发生像素变化的区域为**非零位移 Warp 块（含 `4·scale` OBMC 羽化边）与残差写回掩码支撑集的并集**：
     $$\text{encoderDirtyRect} = \text{align}_{16}\Big(\text{bbox}(\{B_i \mid \text{WARP\_HIT} \land mv_i \neq (0,0)\}_{\pm 4s}) \cup \text{bbox}(M > 0)\Big)$$
   - 跨参考槽切换（`refSlotIndex != lastEncodedSlotIdx`）时仍强制编码全画幅 `(0, 0, outW, outH)`，严保 `WebPMux` `DISPOSE_NONE + NO_BLEND` 零撕裂。

### 3.5 新增数据结构与 JNI 接口契约

- `TemporalFrameAnalyzer.kt`：
  ```kotlin
  data class BlockMotionPlan(
      val mbWidth: Int,            // ceil(srcW / 16.0)
      val mbHeight: Int,           // ceil(srcH / 16.0)
      val mvX: ShortArray,         // length = mbWidth * mbHeight
      val mvY: ShortArray,
      val warpedMbMask: ByteArray, // 1 = WARP_HIT (with mv != 0 or static), 0 = covered by residual NPU
      val nonZeroWarpCount: Int,
      val warpDirtySrcX0: Int,
      val warpDirtySrcY0: Int,
      val warpDirtySrcX1: Int,
      val warpDirtySrcY1: Int,
  )
  ```
  在 `FrameExecutionPlan` 基类中增加可选属性 `open val blockMotion: BlockMotionPlan? get() = null`，使 `SingleTileRoi`、`MultiTileRoiAtlas`、`PartialGridTiles` 与零残差纯平移帧 `BlockMotionWarpOnly` 均可正交携带 `BlockMotionPlan`！
- `NativeAnimBridge.kt` / `sr_anim.cpp`：
  - `nativeEstimateBlockMotion(curBitmap, refBitmap, format, maxShift, prevGmeDx, prevGmeDy, outMvX, outMvY, outWarpedMbMask, outResidualDirtyBlocks8x8, outStats): Boolean`
  - `nativeApplyBlockMotionWarp(baseAnchorSrc, curAnchorDst, baseRefOut, dstRefOut, mbW, mbH, mvX, mvY, warpedMbMask, scale): Boolean`

---

## 4. 详细设计二（方向 3）：内容自适应分块旁路（`ClassSR`）+ 多脏簇静态 Atlas 拼图

### 4.1 静/动图通用：三级分块复杂度分流（`3A`）

#### A. 全窗口感受野安全准则
复杂度判定必须在 `sr_tile.cpp` 提取完整 `[srcX, srcX + T) × [srcY, srcY + T)` 输入窗口（**包含外圈 `overlapIn` 感受野边界**）时单遍同步完成，**严禁仅统计内部 `validW × validH`**。只有整个 `T × T` 窗口均满足纯色或无边平滑条件时才启用旁路，从而保证即使大感受野模型（`Real-CUGAN` / `RRDB`）在邻接 `TILE_NEURAL` 块内也不会因跨界笔触光晕产生接缝差。

#### B. 单遍 NEON 三级判据（`TileComplexity`）

在读取 `srcBitmap` 的 `T` 行 `RGBA_8888` 像素时，同步统计通道极值 `(minR..maxA)`、中心差分梯度 `grad(x,y) = |Y(x+1,y) - Y(x-1,y)| + |Y(x,y+1) - Y(x,y-1)|`（范围 `[0, 510]`）及局部 `3×3` 亮度极差：

| 等级 | 枚举值 | 严格数学判据（全 `T × T` 窗口） | 执行动作 | 单块耗时 | 典型命中内容 |
| :---: | :--- | :--- | :--- | :-: | :--- |
| **Tier 0** | `TILE_SOLID` | `maxR - minR <= 2 && maxG - minG <= 2 && maxB - minB <= 2 && maxA - minA <= 1` | **常数直填**：无需写 `input/outputByteBuffer`，直接把窗口均值 `(meanR, meanG, meanB)` 送入 `SrStripContext` 条带融合（兼有抑制 JPEG 纸底 `±1` 蚊噪效果） | **`< 0.01 ms`**<br/>（`0` NPU） | 漫画白底边距、对白气泡内部、纯黑分镜框、动图纯色背景 |
| **Tier 1** | `TILE_SMOOTH` | 非 `SOLID`，且同时满足：<br/>1. `maxGrad <= 10` 且 `maxAlphaGrad <= 2`<br/>2. 局部对比度点 `count(max3x3(Y) - min3x3(Y) > 6) == 0`<br/>3. 平均拉普拉斯能量 `mean(\|4Y - Y_L - Y_R - Y_U - Y_D\|) <= 1.2` | **NEON 可分离双三次直出**：在 C++ 内用 4-tap Catmull-Rom（`a = -0.5`）水平+垂直两遍可分离向量插值生成 `[1, 3, tileOutSize, tileOutSize]` 写入 `slot.outputByteBuffer`，再走标准 `SrStripContext` 融合 | **`~0.07 ms`**<br/>（`0` NPU） | 蓝天/晚霞平滑渐变、赛璐璐无纹理阴影、柔焦散景虚化块、`TwoPass2x` Pass 2 平坦块 |
| **Tier 2** | `TILE_NEURAL` | 其余所有含线条、文字、发丝、网点纸、噪点或半透明边缘的分块 | **NPU 超分推理**：写入 `slot.inputByteBuffer`（FP16/FP32 NCHW），提交 `OrtSession.run` | `2.5–12 ms`<br/>（NPU） | 线稿、眼神高光、头发、漫画网点（Screentone）、服饰纹理、字幕 |

> **漫画网点与淡铅笔线零漏判证明**：漫画浅灰网点纸（哪怕是极细密的 `10%` 灰阶网点）在 `3×3` 邻域内的点阵跳变恒有 `max3x3(Y) - min3x3(Y) >= 18 >> 6` 且拉普拉斯均值 `> 4.0`；极淡铅笔草稿线局部极差亦 `>= 8`。三重条件取交集可确保**任何网点、细线、文字笔锋 100% 进入 `TILE_NEURAL`**，绝不误判为 `TILE_SMOOTH`。

#### C. 接缝零伪影保证与 CPU/NPU 双缓冲流水线融合

1. **Partition-of-Unity 恒等式保持不变**：无论当前块来自 `TILE_SOLID`、`TILE_SMOOTH` 还是 `TILE_NEURAL`，均按严格行主序 `(ty, tx)` 馈入同一个 `SrStripContext`。在宽度为 `overlapOut`（`32–64 px`）的重叠带上，两块像素值本来就处于低梯度平滑区（边界两侧像素差 `< 2` 灰阶），再经线性权重 $w(t) + (1 - w(t)) \equiv 1$ 过渡，数学上最大接缝误差 `< 0.25 / 255`（8-bit 量化后为 **0 灰阶差**）。
2. **与 `runTileGridPipeline` 异步双缓冲无锁融合**：
   - 将待处理块队列按实际需求动态拆分：CPU 主线程预先扫描/提取下一个**需要上 NPU 的 `TILE_NEURAL` 块**放入空闲槽 `altSlot`；
   - 当 `npuExecutor` 在后台运行当前 `TILE_NEURAL` 块时，CPU 线程不仅完成上一 `TILE_NEURAL` 块的 `blendDirtyTile`，还**顺带将紧随其后的所有 `TILE_SOLID` / `TILE_SMOOTH` 块按行主序原地合成并混入 `SrStripContext`**！
   - 因此，`TILE_SOLID` 与 `TILE_SMOOTH` 不仅实现 **0 次 NPU 调用**，其 `< 0.08 ms` 的 CPU 合成开销也被相邻 `TILE_NEURAL` 块的 NPU 推理时间 **100% 掩盖**！
   - `UpscaleOutcome.Success.tileCount` 保持统计实际送入模型的 `inferredNeuralTiles`（并在日志中新增 `bypassSolid / bypassSmooth` 计数便于诊断回归）。

---

### 4.2 动图多小脏簇静态图集拼装：`MultiTileRoiAtlas`（`3B`）

#### A. 解决痛点
在局部表情/手势动图（如 `srbench/001.gif` 或角色立绘眨眼+张嘴+手指微动）中，单帧往往只有 `2 ~ 4` 个面积很小的脏块簇（各 `24×24 ~ 64×64 px`），但因空间相隔 `200+ px`，单一 `SingleTileRoi` 无法同时框住，只能退化为 `PartialGridTiles` 跑 `4 ~ 8` 次完整 Tile NPU 推理。

#### B. 静态 `[1, 3, T, T]` 图集切分与感受野零串扰隔离几何

在不改变 `.onnx` 静态输入尺寸 `[1, 3, T, T]`（`T ∈ {128, 192, 256}`）的前提下，支持**自适应二分图集（`K = 2`）与四象限图集（`K ∈ {3, 4}`）**：

- **二分模式（`K = 2`）**：将 `T × T` 切为左右 `2×1`（槽尺寸 `(T/2) × T`）或上下 `1×2`（槽尺寸 `T × (T/2)`）；
- **四象限模式（`K ∈ {3, 4}`）**：将 `T × T` 切为 `2×2` 四个象限，每槽尺寸 `Q × Q`（`Q = T / 2`）。

**防跨槽卷积串扰铁律（Internal Context Gutter `g`）**：
设内隔离上下文裕量 $g = \max(\text{overlapIn}, c_{\text{rf}})$（Compact 模型 `g = 16 px`，`Real-CUGAN / RRDB` 大感受野模型 `g = 20 px`）：
1. 每个子簇 $k$ 的待写回有效源区域（含 `WriteMask` 半块羽化支撑集与外沿羽化带）宽高须满足：
   $$W_{\text{valid}, k} \le W_{\text{slot}} - 2g_{\text{in}, k}, \quad H_{\text{valid}, k} \le H_{\text{slot}} - 2g_{\text{in}, k}$$
   （若子簇某一侧紧贴整幅原图物理外边界 `0` 或 `srcW/srcH`，该侧置于图集外沿时无需内隔离带，仅面向图集内部切分缝的一侧强制保留 `>= g` 源像素的真实邻域上下文！）
2. 在提取子簇填入槽位 `[slotX0, slotX0 + slotW) × [slotY0, slotY0 + slotH)` 时，整个槽位全部填满子簇自身在 `srcBitmap` 中的真实外扩邻域像素（超出原图边界处 clamp-to-edge）。
3. 如此，子簇 $k$ 最终写回 `dstBitmap` 的任意有效像素距离图集内部切分缝恒有 **$\ge g$ 个源像素（即 $\ge 16\text{–}20\text{ px}$ 真实上下文）**——与 M1 附录 B 实测验证的整帧推理逐像素等价半径一致，跨象限卷积污染严格收敛至 `< 0.1 / 255` 灰阶！

#### C. 聚类路由算法（`tryBuildMultiTileRoiAtlas`）

1. 在 `TemporalFrameAnalyzer.planFrame` 中，当 `tryBuildSingleTileRoi` 返回 `null` 且 `gridTiles.dirtyCount >= 2` 时：
2. 对 `writeMask.blocks`（或膨胀后的 `dirtyBlocks`）做线性时间 `8`-连通分量标记（网格仅 `<= 64×96`，耗时 `< 0.02 ms`）；若连通分量数 `> 4`，按最近邻框合并距离 `< 2g` 的相邻簇；
3. 若合并后 `2 <= K <= 4` 且全部簇可装入 `1×2`、`2×1` 或 `2×2` 图集槽位，则生成 `FrameExecutionPlan.MultiTileRoiAtlas(refSlotIndex, slots: List<AtlasPatchPlan>, diff, writeMask, blockMotion)`：
   - **`SinglePass` 执行**：`ws.extractAtlasPatches` 拼装单张 `[1, 3, T, T]` → **仅 `1` 次 `holder.runSingleTile`** → `ws.blendAtlasPatches` 逐槽裁剪各自有效区做掩码羽化写回！
   - **`TwoPass2x` 级联执行**（`T = 256`）：当 `K <= 4` 个小簇可在等效虚拟半尺寸 `T_virt = 128` 下拼装时，Pass 1 拼入 `[1, 3, 256, 256]`（每象限 `128×128`，含 `g = 16 px` 源隔离带即 Pass 2 的 `32 px` 中间隔离带）跑 `1` 次 Pass 1 → 对各象限内有效区独立做 `σ = 0.9` 可分离高斯预滤波（不跨象限混色）→ 对高分有效区拼装跑 `1` 次 Pass 2 → 掩码写回 + 局部后处理，**2 次 NPU 调用即可替代 8–16 次级联网格调用**！

---

## 5. 详细设计三（方向 5）：敏感度感知的 ONNX QDQ `W8A16 / W8A8` 静态混合量化

### 5.1 为什么标准 ONNX QDQ 是端侧 NPU 的最优形态

Qualcomm Hexagon v79（骁龙 8 Elite）的 HMX 张量加速器对定点卷积具备原生硬件优势：
- **`W8A16`（`QInt8` 逐通道对称权重 + `QUInt16` 非对称激活）**：权重体积与片上缓存占用直接减半（`16-bit -> 8-bit`），同时激活保持 **65,536 个量化台阶（`16-bit`）**，彻底避开传统 `INT8 (W8A8)` 在超分平滑渐变区（天空、肤色、暗部阴影）常见的色阶断层（Banding）与色偏问题！
- **`W8A8`（`QInt8` 逐通道权重 + `QUInt8` 激活，仅用于受 VTCM 容量墙制约的平坦深层主干）**：激活与权重双双减半，直接削减 `50%` 片上特征图 SRAM 峰值。

通过导出**标准 ONNX `QuantizeLinear` / `DequantizeLinear`（QDQ）图**：
- **100% 遵守禁止芯片绑定预编译约束**：APK 内依然是标准跨平台 `.onnx` 文件；
- **`QNN_HTP` 在线融合**：端侧 `onnxruntime-android-qnn:1.29.0` + `qnn-runtime:2.42.0` 在首次创建会话并生成 `EPContext` 缓存时，自动将 `DQ -> Conv -> Act -> Q` 模式折叠为单条 Hexagon HMX 定点算子；被排除在外的敏感节点则在同一张 HTP 图内无缝以原生 `FP16` 执行（`enable_htp_fp16_precision=1`）；
- **`QNN_GPU` / `ORT_CPU` 无缝兼容**：降级设备由 ORT 内置 QDQ 优化器直接运行，无需双份资产。

### 5.2 预研实测验证：真实二次元样张 `W8A16` 精度与体积（已完成 PC 原型实测）

在 `ehviewer-sr` 环境（`onnxruntime 1.32` QNN 量化器 + 真实动漫帧 `00000178.webp` 多块校准）上对三大代表性架构的实测结果如下：

| 模型规格 | 架构特征 | M3 原生 FP16 大小 | **M4 QDQ `W8A16` 大小** | 体积缩减 | **相对 FP32 实测 PSNR** | 平均像素绝对误差 (`/255`) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| `realesr_animevideov3_x4` | `SRVGGNetCompact` (`PRelu` + `DepthToSpace`) | `1,252.0 KB` | **`668.6 KB`** | **`-46.6%`** | **`58.94 dB`** | **`0.129`** |
| `animejanai_ultracompact_x2` | `SRVGGNetCompact` (默认动图主力) | `616.0 KB` | **`331.6 KB`** | **`-46.2%`** | **`63.70 dB`** | **`0.098`** |
| `realcugan_conservative_x2` | `UpCunet2x` (含 `SEBlock` 注意力 + `ConvTranspose`) | `2,598.0 KB` | **`1,389.3 KB`** | **`-46.5%`** | **`48.00 dB`** | **`0.779`** |
| `apisr_rrdb_x2` | `RRDBNet` (密集残差连加无 BN) | `9,058.0 KB` | **`4,846.0 KB`** | **`-46.5%`** | **`49.80 dB`** | **`< 0.65`** |

> **关键结论**：`W8A16` 在全部三类二次元超分骨干上均取得了 **`48 ~ 63 dB`** 的极高保真度（平均误差仅 `0.1 ~ 0.8` 个 8-bit 灰阶，肉眼与 FP32 零差异），同时将模型体积再砍 **46.5%**（12 个内置模型总资产将从 `38.99 MiB` 进一步降至 **`~20.8 MiB`**）！

### 5.3 跨层协同突破：解锁 `realesr_animevideov3_x4` 的 `8 MB` VTCM 容量墙

在 M3 真机评测中我们证实：`realesr_animevideov3_x4`（16 层无下采样 `64` 通道 `H×W` 卷积）在 FP16 `tile=128` 下峰值内存为 `2 × (64×128×128×2B) + 1.25 MB = 3.35 MB < 8 MB`（极速驻留 VTCM）；而一旦升至 `tile=192`，FP16 峰值暴涨至 `2 × (64×192×192×2B) + 1.25 MB = 10.25 MB > 8 MB`，触发 DDR 溢出导致推理反慢 `30%`。

通过 **`AdaBM` 敏感度感知分层混合量化**，对 `realesr_animevideov3_x4` 实施定制策略：

| `realesr_animevideov3_x4` 网络分段 | 算子范围 | 量化精度 | `tile=192` VTCM 峰值驻留核算 |
| :--- | :--- | :---: | :--- |
| **浅层特征提取（Head）** | `body.0 (Conv 3->64)` + `body.1 (PRelu)` + `body.2 (Conv)` + `body.3 (PRelu)` | `W8A16` / `FP16` | 单层过渡，不与深层叠加 |
| **深层特征主干（Body Trunk）** | 中间 12 层 `64->64 3×3 Conv + PRelu`（占总 MACs **78%**） | **`W8A8` (`QInt8` 逐通道 + `QUInt8` 激活)** 或 **`W8A16`** | **双缓冲特征图降至 `2 × (64×192×192×1B) = 4.72 MB` + 整网 `QInt8` 权重 `0.65 MB` = `5.37 MB < 8.0 MB` VTCM！** |
| **高频重建尾与残差（Tail + Skip）** | 末尾 2 层 `Conv (64->48)` + `DepthToSpace (PixelShuffle 4×)` + 全局双线性 `Resize + Add` | `FP16`（排除 QDQ） | 保障亚像素高频重建与残差相加零色偏 |

**跨层乘数收益**：装入 `8 MB` VTCM 后，`realesr_animevideov3_x4` 的默认分块尺寸可从 `128` 安全提升至 **`192`**：
- `480×704` 单帧分块数从 `5 × 7 = 35` 块直接骤降至 **`3 × 5 = 15` 块（减少 `57.1%` ORT/HTP 调度往返与重叠带重复计算）**！
- **真机双保险回退门禁**：实施阶段在 `SM8750` 上实测对比 `(A) Mixed W8A8/W8A16 @ tile=192` 与 `(B) Pure W8A16 @ tile=128/160`。仅当方案 A 同时满足 **验证集 `PSNR >= 42.0 dB`（无平涂断层）且 `SM8750` 实测 `inferMs` 严格快于方案 B `>= 15%`** 时锁定 `tile=192`；否则退守 `tile=160`（FP16/W8A16 峰值 `6.89 MB < 8 MB`，`24` 块/帧）或纯 `W8A16 @ tile=128`，绝不引入画质或延迟倒退。

### 5.4 QDQ 离线导出与自动敏感度门禁流水线（`tools/export_sr_onnx/quantize_sr_qdq.py`）

针对预研中定位的 ORT 量化工具链细节，固化确定性 6 步导出管线：

1. **静态 FP32 基准图生成与 6D 降维**：调用现有 `export_sr_2x.py` 在 `opset = 17` 下导出静态 `[1, 3, T, T]` FP32 图，运行 `onnxsim` 与 `rewrite_6d_pixel_unshuffle_to_conv` 确保全图张量秩 `<= 4`。
2. **`Opset 21` 升级与元数据清洗（防 ORT 1.32 崩溃补丁）**：
   - `QUInt16` 标准 `QuantizeLinear` 需要 ONNX `opset >= 21`，调用 `onnx.version_converter.convert_version(model_proto, 21)`（生成 `ir_version = 8..10, opset = 21`，完美兼容 Android 端 `onnxruntime-android-qnn:1.29.0`）；
   - 执行 `del model_proto.metadata_props[:]` 清除 PyTorch exporter 写入的空值属性，规避 `qnn_preprocess_model` 内部字典转换 `TypeError`；
   - 运行 `qnn_preprocess_model` + `quant_pre_process` 完成 Conv-BN 融合与全图静态形状推导。
3. **二次元多模态确定性校准集构建（`build_anime_calibration_set`，共 128 个 Tile）**：
   - 严禁使用纯随机白噪声校准（预研实测白噪声会使激活动态范围虚高，拉低 `UpCunet` 信噪比超 `8 dB`）；
   - 由脚本确定性生成/采样覆盖 6 类二次元典型分布的校准集：① 黑白漫画高对比细线与文字框、② 灰阶网点纸（Screentone）、③ 赛璐璐大面积柔和暗部/肤色渐变、④ 高饱和度发光特效（`0.0` 与 `1.0` 边界极值）、⑤ 细密发丝与高频服饰纹理、⑥ 半透明 Alpha 解预乘边缘。
4. **按架构自动标记敏感保护节点（`AdaBM` 规则）**：
   - 通用保护：输出 `DepthToSpace`、尾部分支 `Resize`、跨层全局残差 `Add`；
   - `UpCunet`（Real-CUGAN）专项保护：所有 `SEBlock` 通道注意力子图（`ReduceMean -> Conv -> Relu -> Conv -> Sigmoid -> Mul`）排除在低比特之外保持 `FP16`，主干大卷积与 `ConvTranspose` 采用逐通道 `QInt8` + `QUInt16`（`Percentile 99.99%` 校准）；
   - `RRDBNet`（APISR / Real-ESRGAN 6B）专项保护：首层 `conv_first` 与末层 `conv_last` 保持 `W8A16 (99.999%)`，密集残差块 `Conv` 采用逐通道 `W8A16`。
5. **外部 `FLOAT16` I/O 边界封装**：
   - 将量化后模型的图输入/输出包装为与 M3 一致的 `FLOAT16` `[1, 3, T, T] -> [1, 3, sT, sT]`，使端侧 `NativeTileBridge` 继续使用半带宽 `FP16` Direct `ByteBuffer` 零拷贝馈入，而 QNN EP 在编译时自动将入口 `Cast(FP16->FP32) + QuantizeLinear` 融合进 HTP 输入 DMA 量化器。
6. **自动画质门禁（Quality Gate & Auto-Fallback）**：
   - 每个内置模型量化后，脚本自动在独立验证 Tile 集上对比 FP32 基准输出：
     - **门禁 1**：平均 `PSNR >= 44.0 dB` 且单块最低 `PSNR >= 40.0 dB`；
     - **门禁 2**：平滑渐变合成测试块的色阶断层指标（相邻像素二阶差分伪跳变率）`<= FP16 基准 + 0.05%`。
   - 若某模型未通过门禁，脚本自动按层逐一计算量化敏感度（单层替换为 QDQ 后的 MSE 增量排序），将 Top-K 最敏感层加入 `nodes_to_exclude` 重跑直至达标！

### 5.5 端侧运行时兼容与缓存演进

- **`EnhanceModelRegistry.kt`**：
  - `validateTensorContract` 无需改动（外部输入输出仍为 4D 静态 `FLOAT16` 或 `FLOAT32`）；
  - `computeEpContextCacheKey` 已包含 `spec.sha256.take(8)`，模型替换为 QDQ `.onnx` 后 SHA-256 自动更新，旧 FP16 `EPContext` 缓存通过既有孤儿缓存清理机制自动回收，零冲突、零残留；将后缀微调为 `_htp_v2` 显式标识 QDQ 世代。
- **`OrtQnnUpscaler.kt`**：
  - 既有 QNN HTP 会话参数（`htp_performance_mode`、`enable_htp_fp16_precision=1`、`htp_graph_finalization_optimization_mode=3`、`vtcm_mb=8`）天然支持混合 QDQ + FP16 图：量化节点走 HMX 定点路径，排除在外的 `FP16` 节点走 HTP FP16 路径，无需额外开关。

---

## 6. 详细设计四（方向 6）：纯离线特化加速引擎（`OfflineTurboPipeline`）

剖析当前 `OfflineEnhanceService.kt` 可见，离线批处理与在线阅读存在本质差异：**在线阅读受制于用户翻页随机性与单页即时响应，而纯离线批处理天然拥有“全画廊连续页流、无 UI 帧率抢占（无活跃阅读器时）、相邻页高度同尺寸/同底图、多核 CPU 与单颗 NPU 可深度异步解耦”四大独有优势**。

当前 `OfflineEnhanceService` 单线程串行执行 `读取/7z解压 -> Bitmap 解码 -> NPU 超分 -> Skia 单线程 WebP (method=4) -> 落盘 + 全量重写 enhance_meta.json/index.json`，在一张 `10–20 MP` 的 4× 输出图上仅 Skia `WEBP_LOSSY (q=92)` 单线程编码就耗时 `120–320 ms`（超过 NPU 推理本身），导致 **Hexagon NPU 在整本批处理期间 `45%–65%` 的时间处于空闲等待**！为此专门设计 **`OfflineTurboPipeline` 五大纯离线特化机制**：

```mermaid
flowchart LR
  subgraph S1["Stage 1 · 顺序预取与解码线程 (容量=2)"]
    IO["目录顺序读 / 7z 固实流顺序解压<br/>(零回退解压惩罚)"] --> DEC["复用 inBitmap 解码池<br/>+ 64-bit 快速页指纹计算"]
  end

  subgraph S2["Stage 2 · NPU 独占满载推理线程 (100% HTP 饱和)"]
    DEDUP{"跨页同源检测<br/>(2-Slot 底图锚点环)"}
    DUP["100% 重复页 / 汉化尾页复用<br/>直接复用已编码 WebP 字节 (0 NPU, 0 编码)"]
    CGDIFF["CG 差分集增量超分 (脏块 < 65%)<br/>仅推理变化局部 Tile / Atlas + 条带无缝混成"]
    FULL["常规页全图超分 (含 SOLID/SMOOTH 旁路)<br/>写入循环复用 OutputBitmapPool (零 GC)"]
  end

  subgraph S3["Stage 3 · 双工作线程原生 WebP 编码 + 批量检查点"]
    WEBP["libehviewer.so nativeEncodeStaticWebp<br/>(libwebp method=2, thread_level=1, NEON RGBA->YUV)"]
    COMMIT["保序原子落盘 %08d.webp<br/>+ Group Commit 检查点 (首页立即刷 + 每 8 页/1.5s 合并写 meta/index)"]
  end

  DEC --> DEDUP
  DEDUP -->|"完全一致"| DUP --> COMMIT
  DEDUP -->|"CG 差分变体"| CGDIFF --> WEBP
  DEDUP -->|"新分镜/新画面"| FULL --> WEBP
  WEBP --> COMMIT
```

### 6.1 三级有界异步流水线 + 输入/输出 `Bitmap` 循环池（消除 NPU 空转与 `10 GB+` GC 抖动）

将 `executeCheckpointedPageLoop` 升级为内存严格受控的三级生产者-消费者流水线（峰值额外常驻内存 `<= 128 MiB`，自动按单页输出尺寸缩放池深度 `2~3`）：

1. **Stage 1（`EhOfflinePrefetch`，单线程顺序提取解码，队列深度 `2`）**：
   - **严格保序读取**：保持 `idx = 0, 1, 2, ...` 自然页序提取，既避免 `A7ZipArchive` 7z 固实压缩包乱序回退重解压的灾难性开销，又确保用户在 `OfflineEnhanceScene` 点击“边超分边直读”时从第 1 页起连续无断页；
   - **`inBitmap` 源图复用**：同本漫画/CG 集 `95%+` 页面尺寸相同，通过 `BitmapFactory.Options.inBitmap` 原地复用 2 张源 `ARGB_8888` 缓冲。
2. **Stage 2（`EhOfflineNpuDriver`，单线程紧耦合驱动 NPU）**：
   - 从预取队列取页后立即送入 `OrtQnnUpscaler.upscaleInto`（新增离线专用预分配目标缓冲入口），**页与页之间 NPU 零编码等待、零磁盘 I/O 等待，实现近 `100%` HTP 硬件占空比**；
   - **`OutputBitmapPool`（容量 `3` 张同尺寸高分 `Bitmap`）**：当连续页输出分辨率相同时，直接在 3 张预分配 `outW × outH` `Bitmap` 上循环覆写并移交 Stage 3 编码，编码完立即归还池中——在 300 页单行本上彻底消除 **`300 × 37 MB ≈ 11.1 GB`** 的 Native 像素分配、内核清零缺页中断与 ART GC 停顿！
3. **Stage 3（`EhOfflineEncodeCommit`，`2` 个并行 C++ 编码线程 + 单保序落盘器）**：
   - **原生 `libwebp` 高速静态编码（`nativeEncodeStaticWebp` in `sr_anim.cpp`）**：替换单线程高耗时的 Skia `Bitmap.compress(WEBP_LOSSY, 92)`（默认 `method=4`），直接调用已链接进 `libehviewer.so` 的 `libwebp`（配置 `quality = 90`, `method = 2`, `thread_level = 1`, 不透明页关闭 `alpha` 通道处理，NEON `RGBA -> YUV/ARGB`）。在 `SM8750` 上单张 `16 MP` 大图编码从 `~220 ms` 骤降至 **`~40 ms`**（画质差异 `< 0.15 dB`），配合 2 个并发编码槽位，编码吞吐超越 NPU 产出速度，彻底解除后端反压！

### 6.2 静态画廊跨页增量复用（针对 EhViewer 高频场景：**CG 差分画集 & 重复尾页**）

在线阅读因跳页随机无法跨页复用，而**纯离线顺序处理天然具备跨页相关性**——尤其是 EhViewer 中极常见的**游戏 CG 包 / 画师差分集（`差分画集`：同一张精绘背景+立绘衍生出 8–20 张表情、服装、对话框、特效差分页，页间 `80%–98%` 像素完全一致）**以及漫画汉化组重复招募页/纯白隔页：

1. **双槽静态画廊锚点缓存（`OfflinePageAnchorCache`，`Slot 0 = 当前场景基准底图`，`Slot 1 = 上一页`）**：
   - 仅当当前页与锚点槽满足 `(srcW, srcH, targetScale, resolvedModelSpecId, hasAlpha)` 完全一致时启用；
   - **超轻量 `64-bit` 指纹预筛（`< 5 μs`）**：在 Stage 1 解码完计算 `8×8` 均值指纹，若与两个锚点槽汉明距离均 `> 16`（普通漫画翻页新分镜），**耗时 `< 5 微秒` 立即短路跳过块比对**，常规漫画零额外开销！
2. **零画质妥协的差分复用三级命中**：
   - **Level A · 100% 逐像素一致重复页**（`dirtyBlockCount == 0 && maxRgbDiff == 0`）：直接克隆锚点页已编码完成的 `webpBytes` 落盘，**`0 ms` NPU + `0 ms` WebP 编码**！
   - **Level B · CG 差分变体增量超分**（严格门限：未变 `8×8` 块满足无损 PNG `maxRgbDiff == 0`，或同源高质 JPEG `maxRgbDiff <= 3 && quadMeanDiff <= 0.6 && maxAlphaDiff == 0`，且总脏块率 `< 65%`）：
     - 将锚点槽高分 `refOut` 拷入当前输出缓冲，复用我们成熟的膨胀 `WriteMask`（`d = 2..3` 块）+ `SingleTileRoi` / `MultiTileRoiAtlas` / `PartialGridTiles`（带完整 `overlapIn` 感受野上下文与 `SrStripContext` 线性条带混成），**仅对发生变化的表情/台词/局部图层调用 NPU**！
     - 一套 120 页 CG 差分集（平均每组 10 张差分、单张变化面积 `10%`）可削减 **`~82%` 的整本 NPU 算力消耗**，实现 **`4×–6×` 整包离线提速**且与逐页独立超分 `PSNR > 55 dB` 肉眼完全一致！
   - **Level C · 新场景底图更新**（脏块率 `>= 65%`）：执行常规全页超分，并将其提升为新的 `Slot 0` 场景基准底图（使 `A -> A_diff1 -> A_diff2 -> ... -> A_diff10` 始终对齐干净原底图 `A`，零累积漂移）。

### 6.3 批量检查点提交（Group Commit）消除 `O(N^2)` 元数据与 SAF I/O 放大

当前 `executeCheckpointedPageLoop` 每完成 **1 页** 就执行一次：全量序列化 `enhance_meta.json`（含原子 `.tmp` 创建+重命名）+ 全量序列化 `offline_enhance/index.json` + 发送 `NotificationManager.notify` Binder IPC。在 400 页画廊 + Android SAF `content://` 目录树下，单这项元数据开销就高达数十秒！

改为 **保序组提交（Order-Preserving Group Commit）**：
1. **单页图片文件 `%08d.webp` 仍逐页原子落盘**（写完即对文件系统可见）；
2. **`enhance_meta.json` 与 `index.json` 合并刷盘策略**——仅在以下 4 个时机触发持久化：
   - **第 1 页刚完成时立即刷盘**（`completedCount == 1`，100% 保留“`>= 1` 页即可在超分区单击零重算直读”的既有体验！）；
   - 每累计完成 **`B = 8` 页** 或距上次刷盘已满 **`1,500 ms`**；
   - 用户点击 **暂停（`PAUSED`）** 或服务 `onDestroy` 退出前；
   - 整本画廊 **完成（`COMPLETED`）或异常中断（`FAILED`）** 时。
   > **崩溃恢复零重算保证**：即便在两次组提交之间遭遇极端断电/强杀，恢复续跑时启动扫描只需对 `filesByName` 中已存在且非空、但尚未记入 `enhance_meta.json` 的最多 `<= 7` 个尾部 `%08d.webp` 补记默认元数据或重跑末尾未提交页，将 `O(N^2)` 元数据 I/O 彻底降为 `O(N / 8)`！
3. **通知栏节流**：`NotificationManager.notify` 限制最高频率 `4 Hz`（间隔 `>= 250 ms`，首页与末页必发），消除高频 Binder 阻塞与系统通知栏丢包。

### 6.4 阅读优先的自适应线程调度、4-Slot 会话驻留与温控护航（Reader-First QoS）

1. **解除无阅读器时的后台小核枷锁**：
   - 修复当前 `EhOfflineEnhanceWorker` 写死 `THREAD_PRIORITY_BACKGROUND` 导致 CPU 解码、`7z` 解压与 JNI 分块被限制在能效小核的问题：
   - 当 `ImageEnhanceManager.hasActiveReader() == false`（纯后台/超分区挂机）时，离线流水线线程动态提升至 `THREAD_PRIORITY_DEFAULT`（全速使用大核 + NPU）；
   - 一旦检测到用户打开任意画廊阅读器（`activeReaderCount > 0`），离线 Stage 2 在每个 Tile / 单页边界自动感知 `scheduler.hasPendingOnlineWork()` 并**毫秒级礼让挂起**，同时降回 `THREAD_PRIORITY_BACKGROUND`，确保前台在线翻页超分 **零排队、零掉帧**；用户退出阅读或翻页空闲后自动恢复满血吞吐！
2. **离线会话池动态扩容（`2-Slot -> 4-Slot`）消灭多倍率反复加载**：
   - 在 `Auto` 倍率模式下，一本混合分辨率画集（如长条漫 + 双页跨页大图 + 动图插页）可能交替命中 `2×`、`3×`、`4×` 三个静态模型与 `1` 个动图模型。M4 模型经 QDQ 压缩后单会话权重仅 `0.3–4.8 MiB`，离线服务运行期间将 `OrtQnnUpscaler` 的 LRU 会话上限临时放宽至 **`4` 槽**（队列清空后自动回缩释放），整本批处理期间 **零会话驱逐、零 HTP 图重复挂载**。
3. **长时满载温控平滑降档（Thermal-Aware Perf Governor）**：
   - 注册 Android `PowerManager` 温度状态感知（API 29+）：低温/常温态（`THERMAL_STATUS_NONE / LIGHT`）使用 `PERF_MODE_BURST` 跑满峰值；若百页连续超分触发机身升温（`>= THERMAL_STATUS_MODERATE`），平滑切换至 `SUSTAINED_HIGH` 档位稳住能效甜点，避免触碰固件过热红线导致断崖式降频。

---

## 7. 分阶段实施路线图、改动清单与验收矩阵

结合已确认的设计边界（① 默认全局无感开启严格零边缘守卫的 `SOLID + SMOOTH` 旁路；② `av3_x4` 采用 `Mixed W8A8/W8A16 @ tile=192` vs `纯 W8A16 @ tile=160` 真机双门禁自动择优）以及新增的纯离线特化引擎，按 **四个清晰可测的子阶段** 推进：

### 里程碑拆分

| 子阶段 | 包含内容 | 核心改动文件 | 阶段独立验收标准 |
| :---: | :--- | :--- | :--- |
| **M4-1**<br/>空域自适应分流 + 多脏簇图集<br/>（方向 3A + 3B） | • `sr_tile.cpp`：`nativeClassifyAndExtractTile`（`SOLID` 常数直填 + `SMOOTH` NEON Catmull-Rom 双三次）并接入 `SrStripContext`<br/>• `OrtQnnUpscaler.kt`：`runTileGridPipeline` 异步隐藏 `SOLID/SMOOTH` 块合成<br/>• `TemporalFrameAnalyzer.kt` + `sr_tile.cpp`：`MultiTileRoiAtlas`（`1×2 / 2×1 / 2×2` 内隔离带 `g >= 16..20px` 图集拼装） | `app/src/main/cpp/sr_tile.cpp`<br/>`NativeTileBridge.kt`<br/>`TemporalFrameAnalyzer.kt`<br/>`OrtQnnUpscaler.kt`<br/>新增单测 `TileComplexityBypassTest.kt`、`MultiRoiAtlasTest.kt` | 1. 留白/平涂过渡区与 `NEURAL` 块接缝最大误差 `== 0`（8-bit），漫画网点 `0` 误判；<br/>2. 静态漫画页实测 NPU Tile 调用数下降 `30%–55%`；<br/>3. 双点局部运动动图（眨眼+说话）从 `4–6` Tile 降至 **`1` 次 Atlas NPU 调用** |
| **M4-2**<br/>`16×16` 宏块运动补偿 Warp<br/>（方向 4） | • `sr_anim.cpp`：`nativeEstimateBlockMotion`（LDSP/SDSP 菱形搜索 + RGB/Quad/高对比边缘门禁）与 `nativeApplyBlockMotionWarp`（异动邻块 OBMC 线性羽化 + `anchorSrc` 零漂移同步平移）<br/>• `TemporalFrameAnalyzer.kt` + `AnimatedPageUpscaler.kt`：`BlockMotionPlan`、`warpChainAge <= 12` 刷新守卫、并集 `encoderDirtyRect` | `app/src/main/cpp/sr_anim.cpp`<br/>`NativeAnimBridge.kt`<br/>`TemporalFrameAnalyzer.kt`<br/>`AnimatedPageUpscaler.kt`<br/>新增单测 `BlockMotionCompensationTest.kt` | 1. 连续 40 帧平移测试 `anchorSrc` 累积漂移 `== 0`，`WebPMux` 回放无花屏/残影/块接缝；<br/>2. `SM8750` 上 `00000178.webp` 实际推理 Tile 数下降 **`>= 40%`**，`AnimeVideo v3` 4× 耗时由 `5.24 s` 降至 **`≤ 3.3 s`** |
| **M4-3**<br/>敏感度感知 QDQ 混合量化<br/>（方向 5） | • 新增 `tools/export_sr_onnx/quantize_sr_qdq.py`（二次元 6 模态校准集 + `AdaBM` 敏感层保护 + `PSNR >= 44 dB` 自动门禁）<br/>• 更新 `prepare_builtin_models.py` 重导出 12 个内置 QDQ `.onnx` 与 `manifest.json`（真机择优 `av3_x4` `192` vs `160` Tile）<br/>• 更新 `EnhanceModelRegistry.kt` 缓存键版本与单元测试 | `tools/export_sr_onnx/quantize_sr_qdq.py`<br/>`tools/export_sr_onnx/prepare_builtin_models.py`<br/>`app/src/main/assets/enhance_models/*`<br/>`EnhanceModelRegistry.kt` | 1. 全部 12 个内置模型验证集 `PSNR >= 44 dB`，总资产体积 `≤ 21.5 MiB`；<br/>2. `18/18` `.so` 16KB 页对齐通过；<br/>3. `SM8750` 真机：`00000178.webp` `av3_x4` **`≤ 2.6 s`**、默认 `UC 4x` **`≤ 6.2 s`**、静态 `cugan_x4` **`≤ 135 ms`** |
| **M4-4**<br/>纯离线特化加速引擎<br/>（方向 6：`OfflineTurboPipeline`） | • `sr_anim.cpp` / `NativeAnimBridge.kt`：`nativeEncodeStaticWebp`（原生 `libwebp` `method=2, thread_level=1`）<br/>• `OfflineEnhanceService.kt` + `OfflineTurboPipeline.kt`：三级有界流水线、`OutputBitmapPool`、2-Slot **CG 差分集跨页增量超分**、Group Commit 批量检查点、Reader-First 动态优先级与 4-Slot 会话扩容 | `app/src/main/cpp/sr_anim.cpp`<br/>`OfflineEnhanceService.kt`<br/>`OfflineTurboPipeline.kt`<br/>`ImageEnhanceManager.kt`<br/>`OrtQnnUpscaler.kt`<br/>新增单测 `OfflineTurboPipelineTest.kt` | 1. 暂停/续跑、首页零重算直读、`ehviewer_enhanced/` 隔离删除 100% 回归通过；<br/>2. `SM8750` 真机：常规漫画批处理整本吞吐提升 **`>= 2.4×`**，CG 差分画集整本提速 **`3.5×–6.5×`**，同时打开在线阅读器零卡顿 |

### 风险矩阵与兜底机制

| 潜在风险点 | 触发场景 | 防御与无损回退设计 |
| :--- | :--- | :--- |
| **漫画细浅网点被误归为 `TILE_SMOOTH`** | 极浅灰色背景网点或淡铅笔草稿 | 采用全窗口 `T×T` 判定 + `count(max3x3 - min3x3 > 6) == 0` 零容忍硬门禁；只要全窗口存在哪怕 **1 个**局部对比度 `> 6` 的像素，整块强制走 `TILE_NEURAL` |
| **局部半像素运动或旋转导致 Warp 线条发虚/跳动** | 角色缓慢偏头或镜头微缩放 | 整数源位移不做高分重采样模糊；高对比度边缘子块（`range >= 48`）收紧 `quadMean` 门限 `0.75×`，一旦存在亚像素错位立即落入 `RESIDUAL_DIRTY` 交 NPU 重算 |
| **多帧连续块平移产生世代色偏或局部撕裂** | 长循环动图 + `WebPMux` `NO_BLEND` 子帧 | `anchorSrc` 与 `refOut` 严格同向量平移（绝不写入含微噪的 `curSrc`）+ 单宏块 `warpChainAge <= 12` 强制刷新 + `encoderDirtyRect` 严格取非零位移块与 `WriteMask` 并集的 `16px` 外扩包络 |
| **Atlas 四象限内部拼缝卷积串扰** | 大感受野模型（`Real-CUGAN`）下相邻象限颜色反差极大 | 内部交界侧强制保留 `g = max(overlapIn, 20) px` 源像素真实邻域隔离带；若子簇尺寸不满足 `slotSize - 2g`，直接无损回退 `PartialGridTiles`，绝不压缩隔离带 |
| **离线三级流水线在超大尺寸画廊下内存峰值超限** | 连续 `64 MP`（`8000×8000`）极限输出页 | `OutputBitmapPool` 按单张字节数动态限流（总池上限 `<= 128 MiB`）：单张 `>= 48 MiB` 时自动退化为容量 `2`（1 推理 + 1 编码），严防 OOM |
| **CG 差分跨页复用误伤相似分镜漫画页** | 连环分镜对话页存在细微重绘线条 | 未变块门限远严于动图（PNG 要求 `0` 误差，JPEG 要求 `maxRgbDiff <= 3 && quadMean <= 0.6`），任何重绘笔触或重采样偏移立即触发局部重算；且所有差分页均相对于干净基准底图 `Slot 0` 计算，零跨页累积误差 |
| **个别设备 QNN 驱动对特定 QDQ 节点组合编译失败** | 旧版或异构第三方 ROM 驱动 | 保留现有 `QNN_HTP -> QNN_GPU -> ORT_CPU` 三级会话自动降级链；外部 I/O 保持 `FLOAT16/FLOAT32`，任何后端均可直接执行同一份 QDQ `.onnx` |

---

## 附录：实测基线与硬件预算参考

### A. `SM8750` 骁龙 8 Elite 切入 M4 前的实测基线（`v2.0.2.10-enhance.9`）

- **`00000178.webp`（`480×704×41 -> 1920×2816`）**：
  - `realesr_animevideov3_x4`（原生 4×，`tile=128`）：`durationMs = 5,238 ms`（`decodeMs = 297`, `analyzeMs = 285`, `inferMs = 4,332`, `encodeWaitMs = 102`, `tiles = 1435/1435`, `12.27 MiB`）
  - `animejanai_ultracompact`（默认 TwoPass 4×，`tile=256`）：`durationMs = 13,069 ms`（`decodeMs = 278`, `analyzeMs = 246`, `inferMs = 12,234`, `encodeWaitMs = 96`, `tiles = 1927/1927`, `10.37 MiB`）
- **`srbench/001.gif`（`480×640×24 -> 1920×2560`）**：
  - `realesr_animevideov3_x4`：`durationMs = 1,245 ms`（`inferMs = 648 ms`, `tiles = 204/840`）
  - `animejanai_ultracompact` TwoPass 4×：`durationMs = 2,732 ms`（`inferMs = 2,326 ms`, `tiles = 394/936`）
- **静态图（`480×704 -> 1920×2816` / `960×1408`）**：
  - `realcugan_conservative_x4`（`tile=192`）：`200 ms`；`apisr_rrdb_x2`（`tile=192`）：`201 ms`

### B. Hexagon v79 `8 MB` VTCM 激活+权重驻留预算对比（`SRVGGNetCompact` 64ch 4×）

| 精度方案与 Tile 尺寸 | 双缓冲乒乓特征图 (`2 × 64 × T × T`) | 模型常驻权重 | 峰值片上驻留合计 | 相对 `8 MB` VTCM 状态 | `480×704` 单帧块数 (`overlap=12/16`) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| M3 `FP16` @ `T = 128`（现状） | `4.00 MiB` | `1.22 MiB` | **`5.22 MiB`** | ✅ 完全驻留（实测 `4.33 s`） | `35` 块 |
| M3 `FP16` @ `T = 192`（已验证溢出） | `9.00 MiB` | `1.22 MiB` | **`10.22 MiB`** | ❌ 溢出至 DDR（实测反慢至 `5.62 s`） | `15` 块 |
| **M4 `W8A16` @ `T = 160`（保守档）** | `6.25 MiB` | `0.65 MiB` | **`6.90 MiB`** | ✅ 安全驻留 VTCM | **`24` 块（`-31%`）** |
| **M4 `Mixed W8A8 Trunk + W8A16 Head/Tail` @ `T = 192`（激进档）** | `4.50 MiB` | `0.65 MiB` | **`5.15 MiB`** | ✅ 充裕驻留 VTCM | **`15` 块（`-57%`）** |

---

### C. M4 落地后 · `SM8750`（`A4LQ025820000030`）真机实测验收与定案

> **实测日期**：2026-12-04 · **设备**：HONOR PTP-AN70（Snapdragon 8 Elite / `SM8750`，ORT `1.29.0` `QNN_HTP` `_htp_v2` 缓存，`perf=burst`）。

#### C.1 `realesr_animevideov3_x4` 四档分块与量化精度真机 A/B 定案（`00000178.webp`）

| 候选配置 | 模型体积 | 多模态验证集 `meanPSNR` | 热缓存 `inferMs` | 热缓存端到端 `durationMs` | 编码产物大小 | 定案结论 |
| :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| M3 基线 `FP16 @ tile=128` | `1,252.0 KB` | `> 52 dB` | `4,332 ms` | `5,238 ms` | `12.86 MB` | 基线参照 |
| **`Pure W8A16 @ tile=128`（胜出锁定）** | **`667.4 KB` (`-46.7%`)** | **`44.26 dB`（`t178` 实帧 `58.94 dB`）** | **`3,997 ms` (`-7.7%`)** | **`5,046 ms`** | **`13.27 MB`** | **✅ 最快且画质无损，锁定内置默认** |
| `Pure W8A16 @ tile=160` | `667.4 KB` | `44.77 dB` | `4,573 ms` | `5,661 ms` | `13.21 MB` | ❌ 超出 HTP 最优 VTCM 乒乓带，慢 `12.2%` |
| `Mixed W8A8 @ tile=192` | `748.4 KB` | `38.00 dB` (`< 42 dB`) | `4,900 ms` | `6,083 ms` | `16.07 MB` | ❌ 激活 8-bit 断层降质且受限于 Q/DQ 重排更慢 |
| `Pure W8A16 @ tile=192` | `667.4 KB` | `45.17 dB` | `5,392 ms` | `6,621 ms` | `13.22 MB` | ❌ 16-bit 特征图溢出 `8 MB` VTCM，慢 `31.2%` |

#### C.2 按骨干拓扑混合精度策略（`SRVGG` `W8A16` QDQ + `UpCunet/RRDB` 原生 `FP16`）

真机评测发现：无分叉直筒结构 **`SRVGGNetCompact`**（`AnimeVideo v3` 2×/3×/4× 与 `AnimeJaNai` Compact/UltraCompact/SUC 共 6 款，`excl = 3..4` 仅在输出尾段）在 `W8A16` QDQ 下由 QNN HTP 完整折叠为连续 HMX 定点算子链，推理全面提速 **`7.7%–17.6%`** 且模型体积缩减 **`-46.5%`**；而含大量跨层 `SEBlock` 注意力分支的 **`UpCunet`**（`Real-CUGAN`，`excl = 25..54`）与含 90 处五路密集拼接 `Concat` 的 **`RRDBNet`**（`APISR` / `Anime 6B`）若转 QDQ 会在每级残差间插入 `UFIXED_16 <-> FP16` 转换屏障（`Real-CUGAN` 4× 由 `200 ms` 退化至 `993 ms`）。因此 `prepare_builtin_models.py` 锁定**按架构混合导出**（6 款 `SRVGG` 采用 `W8A16` QDQ，6 款 `UpCunet/RRDB` 保持原生 `FP16`，12 款总资产降至 **`36.57 MiB`**，Debug APK `119.5 MiB`，`18/18` ARM64 `.so` 100% 满足 `0x4000` 16KB 页对齐）。

#### C.3 全场景端到端 `SM8750` 真机实测总表

| 测试场景与样张 | 模型与倍率 | M3 基线 (`enhance.9`) | **M4 热缓存实测** | 关键子指标与加速归因 |
| :--- | :--- | :-: | :-: | :--- |
| **`00000178.webp`**（`480×704×41 -> 1920×2816` AI 高运动变形） | 默认 `animejanai_ultracompact` TwoPass 4× | `13,069 ms` (`infer 12,234 ms`) | **`11,096 ms`** (**`-15.1%`**) | `inferMs = 10,082 ms`（**`-2,152 ms`**），`tiles = 1854/1927`（纯色旁路省 73 块），回放 `avgDecodeUs = 13.3 ms` |
| **`00000178.webp`**（`480×704×41 -> 1920×2816` AI 高运动变形） | 原生 4× `realesr_animevideov3_x4` | `5,238 ms` (`infer 4,332 ms`) | **`5,046 ms`** | `inferMs = 3,997 ms`（`W8A16` HMX + 纯色旁路 `1377/1435`；AI 非刚性形变 `873` 脏宏块由门禁精准拦截避免鬼影），回放 `avgDecodeUs = 8.96 ms` |
| **`cel_motion_16f.webp`**（`480×640×16 -> 1920×2560` 2D 赛璐璐角色平移+眨眼） | 原生 4× `realesr_animevideov3_x4` / 默认 `UC` 4× | 全帧网格 `560` / `624` Tiles | **`1,049 ms`** / **`2,063 ms`** | **`pFrames = 15/15`**，`16×16` BMC + OBMC Warp 跳过 **`55.5%`**（`249/560`）与 **`42.9%`**（`356/624`）分块，`analyzeMs` 仅 `66 ms`（`4.1 ms/帧`） |
| **`srbench/001.gif`**（`480×640×24 -> 1920×2560`） | 原生 4× `av3_x4` / 默认 `UC` 4× | `1,245 ms` / `2,732 ms` | **`1,234 ms`** / **`2,650 ms`** | `inferMs = 600 ms` / `2,252 ms`，回放 `avgDecodeUs = 6.5 ms` |
| **静态漫图**（`1200×1700 -> 2400×3400` 含对白气泡/黑框/网点） | 默认 `animevideo_v3` 2× | — | **`482 ms`** | `tiles = 44/48 (solid=4, smooth=0)`，网点区 `0` 误判、纯色块零开销融合 |
| **静态全彩插画**（`480×704 -> 1920×2816` / `960×1408`） | `realcugan_conservative_x4` / `apisr_rrdb_x2` | `200 ms` / `201 ms` | **`201 ms` / `177 ms`** | 原生 `FP16` 零退化，`APISR` 2× 热缓存进一步降至 **`177 ms`** |
| **纯离线 `OfflineTurboPipeline`**（12 页 `480×704 -> 1920×2816` 4× CG 差分+重复包） | `animevideo_v3` 4×（`OfflineEnhanceService`） | 串行基线 `~3,720 ms`（`~310 ms/页`） | **服务内 `845 ms`**（UI 端到端 `1,223 ms`，**`~4.4×` 提速**） | `pages=12/12, dupHits=2 (0 NPU/0 编码), cgDiffHits=8, poolAllocs=4, poolHits=6, metaFlushes=3`（12 张 `5.4 MP` 大图平均 **`70.4 ms/页`**） |

