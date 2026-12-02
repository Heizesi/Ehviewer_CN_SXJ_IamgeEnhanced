# EhViewer 2× SR ONNX 模型导出与资产工具

本目录提供可复现的 PyTorch (`.pth`) → 标准静态 Shape ONNX (`.onnx`) 导出与数值一致性校验工具，供 Phase 0 生成 APK 内置模型以及后续扩展外置模型（如 `Real-CUGAN conservative`）使用。

## 推荐 Python 环境

本机使用预装 `torch 2.15.0+cpu`、`onnx 1.23.2`、`onnxruntime 1.32.0`、`onnxsim`、`spandrel 0.4.2` 的 Conda 环境：

```powershell
C:\ProgramData\miniconda3\envs\ehviewer-sr\python.exe
```

## 1. 一键准备与校验内置模型

从仓库根目录运行：

```powershell
C:\ProgramData\miniconda3\envs\ehviewer-sr\python.exe tools/export_sr_onnx/prepare_builtin_models.py
```

脚本会执行以下动作：
1. 下载上游原始 `.pth` / `.zip` 权重到 `tools/export_sr_onnx/.cache_weights/`（已在 `.gitignore` 中忽略）；
2. 校验 `realesr-animevideov3.pth` (`b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d`) 与 `2x_AnimeJaNai_HD_V3_Compact` (`af7307eee19e5982a8014dd0e4650d3bde2e25aa78d2105a4bdfd947636e4c8f`) 权重 SHA-256；
3. 导出为 `opset 17`、`ir_version <= 9`、单文件（无外部 `.data`）、静态 `[1, 3, 256, 256] -> [1, 3, 512, 512]` 的 `.onnx` 至 `app/src/main/assets/enhance_models/`（其中 `realesr-animevideov3` 尾部拼接 `AvgPool2d(2, 2)` 精确下采样至 2×）；
4. 用 `onnxruntime` CPU 后端执行数值一致性验证（要求最大绝对误差 `< 1e-4`）；
5. 生成 `app/src/main/assets/enhance_models/manifest.json`（含文件体积、SHA-256 与上游许可元数据，配套署名见 `THIRD_PARTY_NOTICES.md`）。

## 2. 导出任意自定义 2× `.pth` 模型（供 SAF 导入）

```powershell
C:\ProgramData\miniconda3\envs\ehviewer-sr\python.exe tools/export_sr_onnx/export_sr_2x.py `
  --input path\to\model_2x.pth `
  --output path\to\model_2x_256.onnx `
  --tile-size 256
```

导出的 `.onnx` 满足 App 端侧导入契约（单输入 `FLOAT [1, 3, 256, 256]`、单输出 `FLOAT [1, 3, 512, 512]`、RGB `[0.0, 1.0]`），可直接通过系统文件选择器导入 EhViewer。如需将原生 4× 模型按尾部 2×2 平均池化下采样导出为 2×，可追加 `--allow-4x-downsample`。
