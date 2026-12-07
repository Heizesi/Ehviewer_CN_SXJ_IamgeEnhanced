# Third-Party Notices for Built-in Super-Resolution Models

All `.onnx` models under `app/src/main/assets/enhance_models/` are converted directly
from upstream public PyTorch checkpoints into standard static-shape ONNX models
(`W8A16` QDQ for contiguous `SRVGGNetCompact` trunks and native `FP16` for multi-branch
`UpCunet` / `RRDBNet`; external I/O: `[1, 3, T, T]` float16 `[0, 1]` -> `[1, 3, s*T, s*T]` float16 `[0, 1]`).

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

## Practical-RIFE v4.25-lite Frame Interpolation (MIT)

- Author / Upstream: Zhewei Huang (hzwer/Practical-RIFE)
- Homepage: https://github.com/hzwer/Practical-RIFE
- Source URL: `https://huggingface.co/Bash2X/RIFE-Models/resolve/main/RIFE_v4.25.lite.zip`

## Model Artifact Inventory

- `realesr_animevideov3_x2_256.onnx` (`animevideo_v3_x2`): scale=2x, tile=256, overlap=16, size=693524 bytes, sha256=`b6fd7b8c51d6e6505eee4a96b19870c01b01401fe91227c6d161d3a1ce68cc06`
- `realesr_animevideov3_x3.onnx` (`realesr_animevideov3_x3`): scale=3x, tile=192, overlap=12, size=693578 bytes, sha256=`4c91950532310f70eab860cc527ffe3c62f43b0c884bc2b345e74914e911f3a3`
- `realesr_animevideov3_x4.onnx` (`realesr_animevideov3_x4`): scale=4x, tile=128, overlap=12, size=683417 bytes, sha256=`ccca1575624d5d6ae12b97c2b896be731f68c09122ae81830633d30c1c12abc9`
- `realcugan_conservative_x2.onnx` (`realcugan_conservative_x2`): scale=2x, tile=256, overlap=16, size=2597883 bytes, sha256=`273681d10173611fed201ee91ca2b19ab0908b61229dbfc6ad27e5b491efbdd3`
- `realcugan_conservative_x3.onnx` (`realcugan_conservative_x3`): scale=3x, tile=192, overlap=12, size=2601323 bytes, sha256=`1c9bd871ad5584298238b4056fb0c5ab5c93ad72ea6f03c20eec0927338787db`
- `realcugan_conservative_x4.onnx` (`realcugan_conservative_x4`): scale=4x, tile=192, overlap=16, size=2843876 bytes, sha256=`20177c0e4fd92eb192b92541b33e993449a25fa2b8eacd1098e96d621c71db5d`
- `apisr_rrdb_x2.onnx` (`apisr_rrdb_x2`): scale=2x, tile=256, overlap=16, size=9058715 bytes, sha256=`9a16031e2f6c04ea93c3d90651b20ea04b00831740c5773ba308903326f98e89`
- `apisr_rrdb_x4.onnx` (`apisr_rrdb_x4`): scale=4x, tile=192, overlap=16, size=9047990 bytes, sha256=`bebfbf19cc8106b5ccbed09e82ac03a86b5e9348ad2209a47f03625497a82301`
- `realesrgan_anime_6b_x4.onnx` (`realesrgan_anime_6b_x4`): scale=4x, tile=192, overlap=16, size=9047990 bytes, sha256=`a85752da0ffa73e4f2db613a619fa1ea87c10610648f640607d06783dcb4e356`
- `animejanai_compact_x2_256.onnx` (`animejanai_compact_x2`): scale=2x, tile=256, overlap=16, size=662041 bytes, sha256=`6f7a387a228f6a75936bfaf6cc7fa376fae6c80c47d7d9a663fdf36ac0d1e2ba`
- `animejanai_hd_v3_ultracompact_x2.onnx` (`animejanai_hd_v3_ultracompact_x2`): scale=2x, tile=256, overlap=16, size=338426 bytes, sha256=`d493718acb6cc98b9514df35fae0e5dc9c7143f7350b1073a14a9e4d7272a198`
- `animejanai_hd_v3_suc_x2.onnx` (`animejanai_hd_v3_suc_x2`): scale=2x, tile=256, overlap=16, size=72659 bytes, sha256=`360dd7184be996c2ab9d951871a89df64ae44a902733ce31a5b9459f1b21017c`
- `rife_v4_25_lite_384.onnx` (`rife_v4_25_lite_384`): VFI flow+mask `[1, 7, 384, 384] -> [1, 5, 384, 384]` float16, size=11904300 bytes, sha256=`a631e1bd2a6737c196b63f2682abe15f29394afa50361fbd5f476cd4fb8985bf`
