# Third-Party Model Weights & Notices (`enhance_models`)

EhViewer bundles the following pre-trained neural super-resolution model weights converted to ONNX format (`[1, 3, 256, 256] -> [1, 3, 512, 512]`).

---

## 1. `realesr_animevideov3_x2_256.onnx` (`animevideo_v3_x2`)

- **Upstream Project**: Real-ESRGAN (`xinntao/Real-ESRGAN`)
- **Source Release**: <https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0> (`realesr-animevideov3.pth`)
- **Export Note**: Technical conversion to static ONNX with a trailing `AvgPool2d(2, 2)` downsample to match the fixed 2x contract (consistent with upstream `realesr-animevideov3-x2` usage).
- **License**: **BSD-3-Clause**

```text
BSD 3-Clause License

Copyright (c) 2021, Xintao Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## 2. `animejanai_compact_x2_256.onnx` (`animejanai_compact_x2`)

- **Upstream Project**: `mpv-AnimeJaNai` / `2x_AnimeJaNai_HD_V3_Compact` (`the-database`)
- **Source Release**: <https://github.com/the-database/mpv-AnimeJaNai/releases/tag/3.0.0> (`2x_AnimeJaNai_HD_V3_ModelsOnly.zip`)
- **License**: **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC-BY-NC-SA-4.0)**
- **Full License Text**: <https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode>
- **Attribution & Terms Notice**:
  - Attributed to `the-database` (<https://github.com/the-database/mpv-AnimeJaNai>).
  - Licensed for **NonCommercial** use only; any redistribution or adapted material derived from this model must preserve attribution and share under `CC-BY-NC-SA-4.0`.
  - Only technical format conversion from PyTorch `.pth` to static FP32 `.onnx` (no retraining or weight alteration) was performed.
