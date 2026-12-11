# Third-Party Notices for Built-in Super-Resolution Models

All `.onnx` models under `app/src/main/assets/enhance_models/` are converted directly
from upstream public PyTorch checkpoints into standard static-shape ONNX models
(`W8A16` QDQ with QNN-native `NHWC UINT8` I/O for `SRVGGNetCompact` and `RRDBNet`, and
native `NHWC FP16` for multi-branch `UpCunet`; zero chip-bound precompiled binaries).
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



## EhSR Turbo v4.5 (Apache-2.0)

- Distilled with Real-ESRGAN Anime 6B (BSD-3-Clause) + VGG19 perceptual & UNet-SN GAN losses under 2nd-order blind degradation on curated ArtCNN/Danbooru2024 & Cleaned Manga datasets.

## Model Artifact Inventory

- `realesr_animevideov3_x2_256.onnx` (`animevideo_v3_x2`): scale=2x, tile=256, overlap=16, size=686889 bytes, sha256=`bd696fab417485131595ebb93e5679cd4a6357000d4c2c853f7b369e80d7f1d4`
- `realesr_animevideov3_x3.onnx` (`realesr_animevideov3_x3`): scale=3x, tile=192, overlap=12, size=723130 bytes, sha256=`5c68c6270a892b6d54d813d65944f8bf154394023956818ed7c5508a99f22cce`
- `realesr_animevideov3_x4.onnx` (`realesr_animevideov3_x4`): scale=4x, tile=192, overlap=16, size=773867 bytes, sha256=`0167ba3be6c692ae09b07ed85a26042030447f8ea9c3b9678d85bfab0dc661f6`
- `realcugan_conservative_x2.onnx` (`realcugan_conservative_x2`): scale=2x, tile=256, overlap=16, size=2598031 bytes, sha256=`19482cb4b541368a04f27fe8b9a8bc0f3934970745e337dbda98e9e90c640ffc`
- `realcugan_conservative_x3.onnx` (`realcugan_conservative_x3`): scale=3x, tile=192, overlap=12, size=2601471 bytes, sha256=`25da76f18dba5b999f6aaf41b1be4c2d6408f8b6f26b9930e8d89ab8738bc357`
- `realcugan_conservative_x4.onnx` (`realcugan_conservative_x4`): scale=4x, tile=192, overlap=16, size=2844029 bytes, sha256=`7f05fb73a7faea400b819e34fedfb89b64fc7f77cb48924a4ec51347875300c6`
- `apisr_rrdb_x2.onnx` (`apisr_rrdb_x2`): scale=2x, tile=256, overlap=16, size=4962864 bytes, sha256=`9fb99375b104758b0d06a9536651290425a14a106b165b8017146eecdb88b6ef`
- `apisr_rrdb_x4.onnx` (`apisr_rrdb_x4`): scale=4x, tile=160, overlap=16, size=4955392 bytes, sha256=`d009088585f6e6d0f49bf2f0801dc17a5705544d3d8d1a981f51652623832538`
- `realesrgan_anime_6b_x4.onnx` (`realesrgan_anime_6b_x4`): scale=4x, tile=160, overlap=16, size=4983817 bytes, sha256=`93e76003af19e293288e7d16c81b40291fdd2ed78679bfbbfb1bd9bcafc2e326`
- `animejanai_compact_x2_256.onnx` (`animejanai_compact_x2`): scale=2x, tile=256, overlap=16, size=666015 bytes, sha256=`a781b9d246ae8e6217f3da845d254ab2c25618790898daca53e22db282295006`
- `animejanai_hd_v3_ultracompact_x2.onnx` (`animejanai_hd_v3_ultracompact_x2`): scale=2x, tile=256, overlap=16, size=341020 bytes, sha256=`90f734ee2546cece7809665a802077803b83723f4af36d85e6239b9d548e878c`
- `animejanai_hd_v3_suc_x2.onnx` (`animejanai_hd_v3_suc_x2`): scale=2x, tile=256, overlap=16, size=75630 bytes, sha256=`5d4bd4ab8633cc861f843c71c658eb4e1184f5efafc6cd6196e15196342d50d0`
- `ehsr_v4_rgb_x2.onnx` (`ehsr_v4_rgb_x2`): scale=2x, tile=320, overlap=10, size=332524 bytes, sha256=`de7f13d48e4fc250498bb5542a24aed9f96bb9780611399f3a1df96cd450811d`
- `ehsr_v4_rgb_x3.onnx` (`ehsr_v4_rgb_x3`): scale=3x, tile=256, overlap=10, size=421525 bytes, sha256=`ac72d5e3778300850629a4b128c68b358bad4cc838cdec4e4b9ee47ae9ec31cd`
- `ehsr_v4_rgb_x4.onnx` (`ehsr_v4_rgb_x4`): scale=4x, tile=256, overlap=10, size=513601 bytes, sha256=`be11b0b112876a73e258863f3e39dedd84bd96800d427007c59f473266ad8679`
- `ehsr_v4_luma_x2.onnx` (`ehsr_v4_luma_x2`): scale=2x, tile=320, overlap=10, size=326340 bytes, sha256=`91b5bc87abb1feac2f3211337205a4b9a9d4453981b09f91ad0b990af12c4718`
- `ehsr_v4_luma_x3.onnx` (`ehsr_v4_luma_x3`): scale=3x, tile=256, overlap=10, size=409047 bytes, sha256=`74e17ec4165feb056e56a9725681228ac22e3b42331ea96cb456dc843b8dd1eb`
- `ehsr_v4_luma_x4.onnx` (`ehsr_v4_luma_x4`): scale=4x, tile=256, overlap=10, size=492311 bytes, sha256=`3e738670fa91d2f1a86810527f77d7d42f541e16336459cdfa4969629ef0a9e1`
