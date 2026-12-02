/*
 * Copyright 2026 EhViewer Image Enhanced Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <android/bitmap.h>
#include <android/log.h>
#include <jni.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "ehviewer.h"
#include "gif/gif_lib.h"
#include "webp/decode.h"
#include "webp/demux.h"
#include "webp/encode.h"
#include "webp/mux.h"

#define LOG_TAG "SrAnimBridge"

namespace {

enum class AnimFormat {
    GIF,
    WEBP,
};

struct GifMemoryReader {
    const uint8_t *data = nullptr;
    size_t size = 0;
    size_t pos = 0;
};

int gifReadFromMemory(GifFileType *gif, GifByteType *buf, int length) {
    if (gif == nullptr || gif->UserData == nullptr || buf == nullptr || length <= 0) {
        return 0;
    }
    auto *reader = static_cast<GifMemoryReader *>(gif->UserData);
    if (reader->pos >= reader->size) {
        return 0;
    }
    const size_t avail = reader->size - reader->pos;
    const size_t toRead = std::min(static_cast<size_t>(length), avail);
    std::memcpy(buf, reader->data + reader->pos, toRead);
    reader->pos += toRead;
    return static_cast<int>(toRead);
}

bool isGifBytes(const uint8_t *data, size_t size) {
    return size >= 6 &&
           (std::memcmp(data, "GIF87a", 6) == 0 || std::memcmp(data, "GIF89a", 6) == 0);
}

bool isWebpBytes(const uint8_t *data, size_t size) {
    return size >= 12 &&
           std::memcmp(data, "RIFF", 4) == 0 &&
           std::memcmp(data + 8, "WEBP", 4) == 0;
}

int scanNetscapeLoopCount(const ExtensionBlock *blocks, int count) {
    if (blocks == nullptr || count <= 1) {
        return -1;
    }
    for (int i = 0; i + 1 < count; ++i) {
        const ExtensionBlock &app = blocks[i];
        if (app.Function == APPLICATION_EXT_FUNC_CODE &&
            app.ByteCount == 11 &&
            app.Bytes != nullptr &&
            (std::memcmp(app.Bytes, "NETSCAPE2.0", 11) == 0 ||
             std::memcmp(app.Bytes, "ANIMEXTS1.0", 11) == 0)) {
            const ExtensionBlock &sub = blocks[i + 1];
            if (sub.Function == CONTINUE_EXT_FUNC_CODE &&
                sub.ByteCount >= 3 &&
                sub.Bytes != nullptr &&
                sub.Bytes[0] == 1) {
                return static_cast<int>(sub.Bytes[1]) | (static_cast<int>(sub.Bytes[2]) << 8);
            }
        }
    }
    return -1;
}

int extractGifLoopCount(const GifFileType *gif) {
    if (gif == nullptr) {
        return 0;
    }
    for (int i = 0; i < gif->ImageCount; ++i) {
        const SavedImage &img = gif->SavedImages[i];
        const int found = scanNetscapeLoopCount(img.ExtensionBlocks, img.ExtensionBlockCount);
        if (found >= 0) {
            return found;
        }
    }
    const int trailing = scanNetscapeLoopCount(gif->ExtensionBlocks, gif->ExtensionBlockCount);
    return trailing >= 0 ? trailing : 0;
}

void cleanupTrailingBrokenGifImages(GifFileType *gif) {
    if (gif == nullptr) {
        return;
    }
    while (gif->ImageCount > 0) {
        SavedImage &last = gif->SavedImages[gif->ImageCount - 1];
        if (last.RasterBits != nullptr) {
            break;
        }
        gif->ImageCount--;
        if (last.ImageDesc.ColorMap != nullptr) {
            GifFreeMapObject(last.ImageDesc.ColorMap);
            last.ImageDesc.ColorMap = nullptr;
        }
        GifFreeExtensions(&last.ExtensionBlockCount, &last.ExtensionBlocks);
    }
}

bool readFrameGcb(const SavedImage &frame, GraphicsControlBlock *outGcb) {
    if (outGcb == nullptr) {
        return false;
    }
    outGcb->DisposalMode = DISPOSAL_UNSPECIFIED;
    outGcb->UserInputFlag = false;
    outGcb->DelayTime = 0;
    outGcb->TransparentColor = NO_TRANSPARENT_COLOR;

    bool found = false;
    for (int i = 0; i < frame.ExtensionBlockCount; ++i) {
        const ExtensionBlock &eb = frame.ExtensionBlocks[i];
        if (eb.Function == GRAPHICS_EXT_FUNC_CODE && eb.Bytes != nullptr && eb.ByteCount >= 4) {
            if (DGifExtensionToGCB(static_cast<size_t>(eb.ByteCount), eb.Bytes, outGcb) == GIF_OK) {
                found = true;
            }
        }
    }
    return found;
}

void zeroFillCanvasRect(uint8_t *canvas, int canvasWidth, int left, int top, int width, int height) {
    if (width <= 0 || height <= 0) {
        return;
    }
    const size_t rowBytes = static_cast<size_t>(width) * 4U;
    const size_t stride = static_cast<size_t>(canvasWidth) * 4U;
    for (int y = 0; y < height; ++y) {
        uint8_t *row = canvas + static_cast<size_t>(top + y) * stride + static_cast<size_t>(left) * 4U;
        std::memset(row, 0, rowBytes);
    }
}

bool scanAnyTransparentPixel(const uint8_t *rgba, int width, int height, size_t stride) {
    for (int y = 0; y < height; ++y) {
        const uint8_t *row = rgba + static_cast<size_t>(y) * stride;
        for (int x = 0; x < width; ++x) {
            if (row[static_cast<size_t>(x) * 4U + 3U] < 255U) {
                return true;
            }
        }
    }
    return false;
}

struct AnimDecoderCtx {
    AnimFormat format = AnimFormat::GIF;
    int width = 0;
    int height = 0;
    int frameCount = 0;
    int loopCount = 0;
    int frameIndex = 0;
    int emittedDistinctFrames = 0;
    bool hasLastEmitted = false;
    bool lastHasAlpha = false;
    std::vector<uint8_t> rawBytes;
    std::vector<uint8_t> canvasRgba;
    std::vector<uint8_t> prevBackupRgba;
    std::vector<uint8_t> lastEmittedRgba;

    // GIF state
    GifMemoryReader gifReader{};
    GifFileType *gifFile = nullptr;
    int prevDisposal = DISPOSAL_UNSPECIFIED;
    int prevLeft = 0;
    int prevTop = 0;
    int prevWidth = 0;
    int prevHeight = 0;

    // WebP state
    WebPAnimDecoder *webpDec = nullptr;
    int prevTimestampMs = 0;

    ~AnimDecoderCtx() {
        if (gifFile != nullptr) {
            DGifCloseFile(gifFile);
            gifFile = nullptr;
        }
        if (webpDec != nullptr) {
            WebPAnimDecoderDelete(webpDec);
            webpDec = nullptr;
        }
    }
};

struct AnimEncoderCtx {
    int width = 0;
    int height = 0;
    WebPAnimEncoder *enc = nullptr;
    std::vector<uint8_t> straightRgbaBuf;

    ~AnimEncoderCtx() {
        if (enc != nullptr) {
            WebPAnimEncoderDelete(enc);
            enc = nullptr;
        }
    }
};

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimDecoderOpen(
        JNIEnv *env,
        jclass,
        jbyteArray rawBytes,
        jintArray outHeader) {
    if (rawBytes == nullptr || outHeader == nullptr) {
        return 0;
    }
    const jsize rawLen = env->GetArrayLength(rawBytes);
    const jsize headerLen = env->GetArrayLength(outHeader);
    if (rawLen < 12 || headerLen < 4) {
        return 0;
    }

    auto ctx = std::make_unique<AnimDecoderCtx>();
    ctx->rawBytes.resize(static_cast<size_t>(rawLen));
    env->GetByteArrayRegion(rawBytes, 0, rawLen, reinterpret_cast<jbyte *>(ctx->rawBytes.data()));
    if (env->ExceptionCheck()) {
        return 0;
    }

    if (isGifBytes(ctx->rawBytes.data(), ctx->rawBytes.size())) {
        ctx->format = AnimFormat::GIF;
        ctx->gifReader.data = ctx->rawBytes.data();
        ctx->gifReader.size = ctx->rawBytes.size();
        ctx->gifReader.pos = 0;

        int gifErr = 0;
        ctx->gifFile = DGifOpen(&ctx->gifReader, &gifReadFromMemory, &gifErr);
        if (ctx->gifFile == nullptr) {
            LOGW("animDecoderOpen: DGifOpen failed err=%d", gifErr);
            return 0;
        }
        if (DGifSlurp(ctx->gifFile) == GIF_ERROR) {
            cleanupTrailingBrokenGifImages(ctx->gifFile);
        }
        if (ctx->gifFile->SWidth <= 0 || ctx->gifFile->SHeight <= 0 ||
            ctx->gifFile->SWidth > 16384 || ctx->gifFile->SHeight > 16384 ||
            ctx->gifFile->ImageCount < 2) {
            LOGW("animDecoderOpen: unsupported GIF %dx%d frames=%d",
                 ctx->gifFile->SWidth, ctx->gifFile->SHeight, ctx->gifFile->ImageCount);
            return 0;
        }
        ctx->width = ctx->gifFile->SWidth;
        ctx->height = ctx->gifFile->SHeight;
        ctx->frameCount = ctx->gifFile->ImageCount;
        ctx->loopCount = extractGifLoopCount(ctx->gifFile);
    } else if (isWebpBytes(ctx->rawBytes.data(), ctx->rawBytes.size())) {
        ctx->format = AnimFormat::WEBP;
        WebPData webpData{};
        webpData.bytes = ctx->rawBytes.data();
        webpData.size = ctx->rawBytes.size();

        WebPAnimDecoderOptions decOpts{};
        if (!WebPAnimDecoderOptionsInit(&decOpts)) {
            return 0;
        }
        decOpts.color_mode = MODE_rgbA;
        decOpts.use_threads = 1;

        ctx->webpDec = WebPAnimDecoderNew(&webpData, &decOpts);
        if (ctx->webpDec == nullptr) {
            LOGW("animDecoderOpen: WebPAnimDecoderNew failed");
            return 0;
        }
        WebPAnimInfo info{};
        if (!WebPAnimDecoderGetInfo(ctx->webpDec, &info)) {
            return 0;
        }
        if (info.canvas_width == 0 || info.canvas_height == 0 ||
            info.canvas_width > 16384U || info.canvas_height > 16384U ||
            info.frame_count < 2U) {
            LOGW("animDecoderOpen: unsupported WebP %ux%u frames=%u",
                 info.canvas_width, info.canvas_height, info.frame_count);
            return 0;
        }
        ctx->width = static_cast<int>(info.canvas_width);
        ctx->height = static_cast<int>(info.canvas_height);
        ctx->frameCount = static_cast<int>(info.frame_count);
        ctx->loopCount = static_cast<int>(std::min<uint32_t>(
                info.loop_count, static_cast<uint32_t>(std::numeric_limits<int>::max())));
    } else {
        return 0;
    }

    const uint64_t canvasBytes64 =
            static_cast<uint64_t>(ctx->width) * static_cast<uint64_t>(ctx->height) * 4ULL;
    if (canvasBytes64 == 0ULL || canvasBytes64 > 256ULL * 1024ULL * 1024ULL) {
        return 0;
    }
    const size_t canvasBytes = static_cast<size_t>(canvasBytes64);
    if (ctx->format == AnimFormat::GIF) {
        ctx->canvasRgba.assign(canvasBytes, 0U);
    }
    ctx->lastEmittedRgba.resize(canvasBytes);

    jint header[4] = {
            static_cast<jint>(ctx->width),
            static_cast<jint>(ctx->height),
            static_cast<jint>(ctx->frameCount),
            static_cast<jint>(ctx->loopCount),
    };
    env->SetIntArrayRegion(outHeader, 0, 4, header);
    if (env->ExceptionCheck()) {
        return 0;
    }

    return reinterpret_cast<jlong>(ctx.release());
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimDecoderNextFrame(
        JNIEnv *env,
        jclass,
        jlong handle,
        jobject dstBitmap,
        jintArray outFrameMeta) {
    if (handle == 0 || dstBitmap == nullptr || outFrameMeta == nullptr) {
        return JNI_FALSE;
    }
    if (env->GetArrayLength(outFrameMeta) < 3) {
        return JNI_FALSE;
    }

    auto *ctx = reinterpret_cast<AnimDecoderCtx *>(handle);
    if (ctx->frameIndex >= ctx->frameCount) {
        return JNI_FALSE;
    }

    const uint8_t *frameRgba = nullptr;
    int delayMs = 100;

    if (ctx->format == AnimFormat::GIF) {
        const int idx = ctx->frameIndex;
        const SavedImage &frame = ctx->gifFile->SavedImages[idx];
        if (frame.RasterBits == nullptr) {
            return JNI_FALSE;
        }

        if (idx > 0) {
            if (ctx->prevDisposal == DISPOSE_BACKGROUND) {
                zeroFillCanvasRect(
                        ctx->canvasRgba.data(),
                        ctx->width,
                        ctx->prevLeft,
                        ctx->prevTop,
                        ctx->prevWidth,
                        ctx->prevHeight);
            } else if (ctx->prevDisposal == DISPOSE_PREVIOUS &&
                       ctx->prevBackupRgba.size() == ctx->canvasRgba.size()) {
                std::memcpy(ctx->canvasRgba.data(), ctx->prevBackupRgba.data(), ctx->canvasRgba.size());
            }
        }

        GraphicsControlBlock gcb{};
        readFrameGcb(frame, &gcb);
        delayMs = gcb.DelayTime * 10;
        if (delayMs <= 10) {
            delayMs = 100;
        }

        if (gcb.DisposalMode == DISPOSE_PREVIOUS) {
            ctx->prevBackupRgba = ctx->canvasRgba;
        }

        const int fLeft = frame.ImageDesc.Left;
        const int fTop = frame.ImageDesc.Top;
        const int fW = frame.ImageDesc.Width;
        const int fH = frame.ImageDesc.Height;
        const int x0 = std::max(0, fLeft);
        const int y0 = std::max(0, fTop);
        const int x1 = (fW > 0) ? std::min(ctx->width, fLeft + fW) : x0;
        const int y1 = (fH > 0) ? std::min(ctx->height, fTop + fH) : y0;

        ctx->prevDisposal = gcb.DisposalMode;
        ctx->prevLeft = x0;
        ctx->prevTop = y0;
        ctx->prevWidth = std::max(0, x1 - x0);
        ctx->prevHeight = std::max(0, y1 - y0);

        const ColorMapObject *cmap = frame.ImageDesc.ColorMap != nullptr
                ? frame.ImageDesc.ColorMap
                : ctx->gifFile->SColorMap;
        const size_t canvasStride = static_cast<size_t>(ctx->width) * 4U;

        if (cmap != nullptr && cmap->Colors != nullptr && fW > 0 && fH > 0) {
            for (int y = y0; y < y1; ++y) {
                const uint8_t *srcRow = frame.RasterBits +
                                        static_cast<size_t>(y - fTop) * static_cast<size_t>(fW);
                uint8_t *dstRow = ctx->canvasRgba.data() + static_cast<size_t>(y) * canvasStride;
                for (int x = x0; x < x1; ++x) {
                    const int colorIdx = static_cast<int>(srcRow[x - fLeft]);
                    if (gcb.TransparentColor >= 0 && colorIdx == gcb.TransparentColor) {
                        continue;
                    }
                    uint8_t *px = dstRow + static_cast<size_t>(x) * 4U;
                    if (colorIdx >= 0 && colorIdx < cmap->ColorCount) {
                        const GifColorType &c = cmap->Colors[colorIdx];
                        px[0] = c.Red;
                        px[1] = c.Green;
                        px[2] = c.Blue;
                        px[3] = 255U;
                    } else {
                        px[0] = 0U;
                        px[1] = 0U;
                        px[2] = 0U;
                        px[3] = 255U;
                    }
                }
            }
        }

        ctx->frameIndex++;
        frameRgba = ctx->canvasRgba.data();
    } else {
        if (!WebPAnimDecoderHasMoreFrames(ctx->webpDec)) {
            return JNI_FALSE;
        }
        uint8_t *decodedPtr = nullptr;
        int timestampMs = 0;
        if (!WebPAnimDecoderGetNext(ctx->webpDec, &decodedPtr, &timestampMs) ||
            decodedPtr == nullptr) {
            LOGW("animDecoderNextFrame: WebPAnimDecoderGetNext failed at frame=%d", ctx->frameIndex);
            return JNI_FALSE;
        }
        delayMs = timestampMs - ctx->prevTimestampMs;
        ctx->prevTimestampMs = timestampMs;
        if (delayMs <= 10) {
            delayMs = 100;
        }
        ctx->frameIndex++;
        frameRgba = decodedPtr;
    }

    const size_t frameBytes = static_cast<size_t>(ctx->width) * static_cast<size_t>(ctx->height) * 4U;
    const bool isLastSourceFrame = (ctx->frameIndex >= ctx->frameCount);
    bool sameAsPrev = false;
    if (ctx->hasLastEmitted && !(ctx->emittedDistinctFrames == 1 && isLastSourceFrame)) {
        sameAsPrev = (std::memcmp(frameRgba, ctx->lastEmittedRgba.data(), frameBytes) == 0);
    }

    bool hasAlpha = ctx->lastHasAlpha;
    if (!sameAsPrev) {
        ctx->emittedDistinctFrames++;
        ctx->hasLastEmitted = true;
        std::memcpy(ctx->lastEmittedRgba.data(), frameRgba, frameBytes);
        hasAlpha = scanAnyTransparentPixel(
                frameRgba, ctx->width, ctx->height, static_cast<size_t>(ctx->width) * 4U);
        ctx->lastHasAlpha = hasAlpha;

        AndroidBitmapInfo dstInfo{};
        if (AndroidBitmap_getInfo(env, dstBitmap, &dstInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
            dstInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            static_cast<int>(dstInfo.width) != ctx->width ||
            static_cast<int>(dstInfo.height) != ctx->height ||
            dstInfo.stride < dstInfo.width * 4U) {
            LOGE("animDecoderNextFrame: dstBitmap mismatch %ux%u fmt=%d",
                 dstInfo.width, dstInfo.height, dstInfo.format);
            return JNI_FALSE;
        }

        void *dstPixels = nullptr;
        if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
            dstPixels == nullptr) {
            return JNI_FALSE;
        }

        const size_t srcStride = static_cast<size_t>(ctx->width) * 4U;
        auto *dstBase = static_cast<uint8_t *>(dstPixels);
        if (dstInfo.stride == srcStride) {
            std::memcpy(dstBase, frameRgba, frameBytes);
        } else {
            for (int y = 0; y < ctx->height; ++y) {
                std::memcpy(
                        dstBase + static_cast<size_t>(y) * dstInfo.stride,
                        frameRgba + static_cast<size_t>(y) * srcStride,
                        srcStride);
            }
        }
        AndroidBitmap_unlockPixels(env, dstBitmap);
    }

    jint meta[3] = {
            static_cast<jint>(delayMs),
            sameAsPrev ? 1 : 0,
            hasAlpha ? 1 : 0,
    };
    env->SetIntArrayRegion(outFrameMeta, 0, 3, meta);
    return JNI_TRUE;
}

JNIEXPORT void JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimDecoderClose(
        JNIEnv *,
        jclass,
        jlong handle) {
    if (handle != 0) {
        delete reinterpret_cast<AnimDecoderCtx *>(handle);
    }
}

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimEncoderOpen(
        JNIEnv *,
        jclass,
        jint width,
        jint height,
        jint loopCount) {
    if (width <= 0 || height <= 0 || width > 16383 || height > 16383) {
        return 0;
    }
    WebPAnimEncoderOptions encOpts{};
    if (!WebPAnimEncoderOptionsInit(&encOpts)) {
        return 0;
    }
    encOpts.anim_params.loop_count = std::max(0, static_cast<int>(loopCount));
    encOpts.anim_params.bgcolor = 0;
    encOpts.minimize_size = 0;
    encOpts.allow_mixed = 0;

    WebPAnimEncoder *enc = WebPAnimEncoderNew(width, height, &encOpts);
    if (enc == nullptr) {
        LOGW("animEncoderOpen: WebPAnimEncoderNew failed (%dx%d)", width, height);
        return 0;
    }

    auto ctx = std::make_unique<AnimEncoderCtx>();
    ctx->width = static_cast<int>(width);
    ctx->height = static_cast<int>(height);
    ctx->enc = enc;
    return reinterpret_cast<jlong>(ctx.release());
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimEncoderAddFrame(
        JNIEnv *env,
        jclass,
        jlong handle,
        jobject frameBitmap,
        jint timestampMs,
        jint quality) {
    if (handle == 0 || frameBitmap == nullptr) {
        return JNI_FALSE;
    }
    auto *ctx = reinterpret_cast<AnimEncoderCtx *>(handle);

    AndroidBitmapInfo srcInfo{};
    if (AndroidBitmap_getInfo(env, frameBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        static_cast<int>(srcInfo.width) != ctx->width ||
        static_cast<int>(srcInfo.height) != ctx->height ||
        srcInfo.stride < srcInfo.width * 4U) {
        LOGE("animEncoderAddFrame: bitmap mismatch %ux%u vs %dx%d fmt=%d",
             srcInfo.width, srcInfo.height, ctx->width, ctx->height, srcInfo.format);
        return JNI_FALSE;
    }

    WebPConfig cfg{};
    if (!WebPConfigInit(&cfg)) {
        return JNI_FALSE;
    }
    cfg.quality = static_cast<float>(std::clamp(static_cast<int>(quality), 1, 100));
    cfg.method = 1;
    cfg.thread_level = 1;
    cfg.alpha_quality = 90;

    WebPPicture pic{};
    if (!WebPPictureInit(&pic)) {
        return JNI_FALSE;
    }
    pic.width = ctx->width;
    pic.height = ctx->height;
    pic.use_argb = 1;

    void *srcPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, frameBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcPixels == nullptr) {
        WebPPictureFree(&pic);
        return JNI_FALSE;
    }

    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);
    const bool hasAlpha = scanAnyTransparentPixel(
            srcBase, ctx->width, ctx->height, static_cast<size_t>(srcInfo.stride));

    int imported = 0;
    if (!hasAlpha) {
        imported = WebPPictureImportRGBX(&pic, srcBase, static_cast<int>(srcInfo.stride));
    } else {
        const size_t straightStride = static_cast<size_t>(ctx->width) * 4U;
        const size_t neededBytes = straightStride * static_cast<size_t>(ctx->height);
        if (ctx->straightRgbaBuf.size() < neededBytes) {
            ctx->straightRgbaBuf.resize(neededBytes);
        }
        // Android RGBA_8888 bitmaps store premultiplied RGB; convert back to straight RGBA for libwebp.
        for (int y = 0; y < ctx->height; ++y) {
            const uint8_t *sRow = srcBase + static_cast<size_t>(y) * srcInfo.stride;
            uint8_t *dRow = ctx->straightRgbaBuf.data() + static_cast<size_t>(y) * straightStride;
            for (int x = 0; x < ctx->width; ++x) {
                const uint8_t *sp = sRow + static_cast<size_t>(x) * 4U;
                uint8_t *dp = dRow + static_cast<size_t>(x) * 4U;
                const uint8_t a = sp[3];
                if (a == 0U) {
                    dp[0] = 0U;
                    dp[1] = 0U;
                    dp[2] = 0U;
                    dp[3] = 0U;
                } else if (a == 255U) {
                    dp[0] = sp[0];
                    dp[1] = sp[1];
                    dp[2] = sp[2];
                    dp[3] = 255U;
                } else {
                    const uint32_t halfA = static_cast<uint32_t>(a) / 2U;
                    dp[0] = static_cast<uint8_t>(std::min<uint32_t>(
                            255U, (static_cast<uint32_t>(sp[0]) * 255U + halfA) / a));
                    dp[1] = static_cast<uint8_t>(std::min<uint32_t>(
                            255U, (static_cast<uint32_t>(sp[1]) * 255U + halfA) / a));
                    dp[2] = static_cast<uint8_t>(std::min<uint32_t>(
                            255U, (static_cast<uint32_t>(sp[2]) * 255U + halfA) / a));
                    dp[3] = a;
                }
            }
        }
        imported = WebPPictureImportRGBA(
                &pic, ctx->straightRgbaBuf.data(), static_cast<int>(straightStride));
        if (imported) {
            WebPCleanupTransparentArea(&pic);
        }
    }

    AndroidBitmap_unlockPixels(env, frameBitmap);

    if (!imported) {
        LOGE("animEncoderAddFrame: WebPPictureImport failed");
        WebPPictureFree(&pic);
        return JNI_FALSE;
    }

    const int ok = WebPAnimEncoderAdd(ctx->enc, &pic, static_cast<int>(timestampMs), &cfg);
    if (!ok) {
        LOGE("animEncoderAddFrame: WebPAnimEncoderAdd failed err=%d msg=%s",
             pic.error_code, WebPAnimEncoderGetError(ctx->enc));
    }
    WebPPictureFree(&pic);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jbyteArray JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimEncoderFinish(
        JNIEnv *env,
        jclass,
        jlong handle,
        jint endTimestampMs) {
    if (handle == 0) {
        return nullptr;
    }
    auto *ctx = reinterpret_cast<AnimEncoderCtx *>(handle);

    if (!WebPAnimEncoderAdd(ctx->enc, nullptr, static_cast<int>(endTimestampMs), nullptr)) {
        LOGE("animEncoderFinish: flush failed msg=%s", WebPAnimEncoderGetError(ctx->enc));
        return nullptr;
    }

    WebPData webpData{};
    WebPDataInit(&webpData);
    if (!WebPAnimEncoderAssemble(ctx->enc, &webpData) ||
        webpData.bytes == nullptr ||
        webpData.size == 0 ||
        webpData.size > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        LOGE("animEncoderFinish: WebPAnimEncoderAssemble failed size=%zu msg=%s",
             webpData.size, WebPAnimEncoderGetError(ctx->enc));
        WebPDataClear(&webpData);
        return nullptr;
    }

    jbyteArray outArr = env->NewByteArray(static_cast<jsize>(webpData.size));
    if (outArr != nullptr) {
        env->SetByteArrayRegion(
                outArr,
                0,
                static_cast<jsize>(webpData.size),
                reinterpret_cast<const jbyte *>(webpData.bytes));
    }
    WebPDataClear(&webpData);
    return outArr;
}

JNIEXPORT void JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimEncoderClose(
        JNIEnv *,
        jclass,
        jlong handle) {
    if (handle != 0) {
        delete reinterpret_cast<AnimEncoderCtx *>(handle);
    }
}

} // extern "C"
