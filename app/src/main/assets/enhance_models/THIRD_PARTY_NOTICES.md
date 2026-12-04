# Third-Party Notices for Built-in Super-Resolution Models

All `.onnx` models under `app/src/main/assets/enhance_models/` are converted directly
from upstream public PyTorch checkpoints into standard static-shape FP16 ONNX models
(`input: [1, 3, T, T]` float16 `[0, 1]`, `output: [1, 3, s*T, s*T]` float16 `[0, 1]`).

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

- `realesr_animevideov3_x2_256.onnx` (`animevideo_v3_x2`): scale=2x, tile=256, overlap=16, size=1255380 bytes, sha256=`c00541c03d7665f4b697864446084e5c2839ef31bed2d5fa657771d1d5739308`
- `realesr_animevideov3_x3.onnx` (`realesr_animevideov3_x3`): scale=3x, tile=192, overlap=12, size=1255752 bytes, sha256=`f0db5be2035c7556bd85debb85e10d30dc81a818cd6998d5d8e4b96613876f61`
- `realesr_animevideov3_x4.onnx` (`realesr_animevideov3_x4`): scale=4x, tile=128, overlap=12, size=1252654 bytes, sha256=`9bf24be72ed1611c4fe6a40163c51c4e7e1a9c6bff9fc751753a77cc3d303503`
- `realcugan_conservative_x2.onnx` (`realcugan_conservative_x2`): scale=2x, tile=256, overlap=16, size=2597883 bytes, sha256=`273681d10173611fed201ee91ca2b19ab0908b61229dbfc6ad27e5b491efbdd3`
- `realcugan_conservative_x3.onnx` (`realcugan_conservative_x3`): scale=3x, tile=192, overlap=12, size=2601323 bytes, sha256=`1c9bd871ad5584298238b4056fb0c5ab5c93ad72ea6f03c20eec0927338787db`
- `realcugan_conservative_x4.onnx` (`realcugan_conservative_x4`): scale=4x, tile=192, overlap=16, size=2843876 bytes, sha256=`20177c0e4fd92eb192b92541b33e993449a25fa2b8eacd1098e96d621c71db5d`
- `apisr_rrdb_x2.onnx` (`apisr_rrdb_x2`): scale=2x, tile=256, overlap=16, size=9058715 bytes, sha256=`9a16031e2f6c04ea93c3d90651b20ea04b00831740c5773ba308903326f98e89`
- `apisr_rrdb_x4.onnx` (`apisr_rrdb_x4`): scale=4x, tile=192, overlap=16, size=9047990 bytes, sha256=`bebfbf19cc8106b5ccbed09e82ac03a86b5e9348ad2209a47f03625497a82301`
- `realesrgan_anime_6b_x4.onnx` (`realesrgan_anime_6b_x4`): scale=4x, tile=192, overlap=16, size=9047990 bytes, sha256=`a85752da0ffa73e4f2db613a619fa1ea87c10610648f640607d06783dcb4e356`
- `animejanai_compact_x2_256.onnx` (`animejanai_compact_x2`): scale=2x, tile=256, overlap=16, size=1211108 bytes, sha256=`34bd7b41a24b30d5dc9033d1642673e8a3ff099c3fb353097c3558e254d2d73a`
- `animejanai_hd_v3_ultracompact_x2.onnx` (`animejanai_hd_v3_ultracompact_x2`): scale=2x, tile=256, overlap=16, size=615362 bytes, sha256=`8c09e58e09c979529affa952a8a958ae8ae98ec2b4bb30af3b73bdbfb526ecb3`
- `animejanai_hd_v3_suc_x2.onnx` (`animejanai_hd_v3_suc_x2`): scale=2x, tile=256, overlap=16, size=96190 bytes, sha256=`fbf762f9b5d819ee46a4c99e3af0510c4fe40e112ad10bff8749d52e60d0069e`
