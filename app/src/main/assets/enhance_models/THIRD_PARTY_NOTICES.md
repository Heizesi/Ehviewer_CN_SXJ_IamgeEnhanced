# Third-Party Notices for Built-in Super-Resolution Models

All `.onnx` models under `app/src/main/assets/enhance_models/` are converted directly
from upstream public PyTorch checkpoints into standard static-shape ONNX models
(`input: [1, 3, T, T]` float32 `[0, 1]`, `output: [1, 3, s*T, s*T]` float32 `[0, 1]`).

## AnimeVideo v3 (BSD-3-Clause)

- Author / Upstream: Xintao Wang (xinntao/Real-ESRGAN)
- Homepage: https://github.com/xinntao/Real-ESRGAN
- Source URL: `https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth`

## Real-CUGAN Conservative (MIT)

- Author / Upstream: bilibili / ailab
- Homepage: https://github.com/bilibili/ailab/tree/main/Real-CUGAN
- Source URL: `https://huggingface.co/spaces/ASesYusuf1/r44alc6g4n/resolve/a6d817d217ae0e14c8caf6d4eae764f32ca434d0/weights_v3/up2x-latest-conservative.pth`

## APISR RRDB (MIT)

- Author / Upstream: Boyang Wang et al. (Kiteretsu77)
- Homepage: https://github.com/Kiteretsu77/APISR
- Source URL: `https://github.com/Kiteretsu77/APISR/releases/download/v0.1.0/2x_APISR_RRDB_GAN_generator.pth`

## Real-ESRGAN Anime 6B (BSD-3-Clause)

- Author / Upstream: Xintao Wang (xinntao/Real-ESRGAN)
- Homepage: https://github.com/xinntao/Real-ESRGAN
- Source URL: `https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth`

## AnimeJaNai Compact (CC-BY-NC-SA-4.0)

- Author / Upstream: the-database (mpv-AnimeJaNai)
- Homepage: https://github.com/the-database/mpv-upscale-2x_animejanai
- Source URL: `https://github.com/the-database/mpv-upscale-2x_animejanai/releases/download/3.0.0/2x_AnimeJaNai_HD_V3_ModelsOnly.zip`

## AnimeJaNai UltraCompact (CC-BY-NC-SA-4.0)

- Author / Upstream: the-database (mpv-AnimeJaNai)
- Homepage: https://github.com/the-database/mpv-upscale-2x_animejanai
- Source URL: `https://github.com/the-database/mpv-upscale-2x_animejanai/releases/download/3.0.0/2x_AnimeJaNai_HD_V3_ModelsOnly.zip`

## AnimeJaNai SuperUltra (CC-BY-NC-SA-4.0)

- Author / Upstream: the-database (mpv-AnimeJaNai)
- Homepage: https://github.com/the-database/mpv-upscale-2x_animejanai
- Source URL: `https://github.com/the-database/mpv-upscale-2x_animejanai/releases/download/3.0.0/2x_AnimeJaNai_HD_V3_ModelsOnly.zip`

## Model Artifact Inventory

- `realesr_animevideov3_x2_256.onnx` (`animevideo_v3_x2`): scale=2x, tile=256, overlap=16, size=2498231 bytes, sha256=`9d1b1d97cd1ceff73f1089f26701ecf3ff6f075cc1260027dcec447e3469b1f8`
- `realesr_animevideov3_x3.onnx` (`realesr_animevideov3_x3`): scale=3x, tile=192, overlap=12, size=2498603 bytes, sha256=`fc0306e249fcef53e064c755b6f8c3703ff1fe51773d072595d5efe1d05d7180`
- `realesr_animevideov3_x4.onnx` (`realesr_animevideov3_x4`): scale=4x, tile=128, overlap=12, size=2495505 bytes, sha256=`f234b1ba205503076c5e4f6e318e685cd8d742e16bd1f850b5542329d3df155f`
- `realcugan_conservative_x2.onnx` (`realcugan_conservative_x2`): scale=2x, tile=256, overlap=16, size=5165415 bytes, sha256=`9d1375aa372609a94385a8bd50ef35e367fd51989fcdea186460e0617662c247`
- `realcugan_conservative_x3.onnx` (`realcugan_conservative_x3`): scale=3x, tile=192, overlap=12, size=5172315 bytes, sha256=`2cc71fc17dbb29db7da1d265841b62c563c22254ae5dcaf565b3bd704452756a`
- `realcugan_conservative_x4.onnx` (`realcugan_conservative_x4`): scale=4x, tile=128, overlap=12, size=5655842 bytes, sha256=`ece0c99d8a9d4e29f0a5b66c4e5b1d6519cdce7cb0ac02301c624121b92fa2bb`
- `apisr_rrdb_x2.onnx` (`apisr_rrdb_x2`): scale=2x, tile=256, overlap=16, size=18005077 bytes, sha256=`be7d722d162e58926892ad94e060b8344e28d88830413c98597cb195d073ba6e`
- `apisr_rrdb_x4.onnx` (`apisr_rrdb_x4`): scale=4x, tile=128, overlap=12, size=17983694 bytes, sha256=`f4d25d0eb1d4ebb4575d799cd813b230867b23ced4283905f16539258ead3c99`
- `realesrgan_anime_6b_x4.onnx` (`realesrgan_anime_6b_x4`): scale=4x, tile=128, overlap=12, size=17983694 bytes, sha256=`b7ea666a91a61a7237c4291b871dac7819373b2211ff82a86c522f24387d3e54`
- `animejanai_compact_x2_256.onnx` (`animejanai_compact_x2`): scale=2x, tile=256, overlap=16, size=2412415 bytes, sha256=`52cf3b11d7ce844b0321906d94a08f97d769e668f035fe36dd5b38a50a3bc9d4`
- `animejanai_hd_v3_ultracompact_x2.onnx` (`animejanai_hd_v3_ultracompact_x2`): scale=2x, tile=256, overlap=16, size=1224796 bytes, sha256=`23739d907d6fa9d4b0bb3b3a07a1d877c33e61bb5b9f83024e5a8832c20c290a`
- `animejanai_hd_v3_suc_x2.onnx` (`animejanai_hd_v3_suc_x2`): scale=2x, tile=256, overlap=16, size=186518 bytes, sha256=`106885b68ce28fcac9135f2eb290180e1efa7c7844f658f5fee74f688d13fb7f`
