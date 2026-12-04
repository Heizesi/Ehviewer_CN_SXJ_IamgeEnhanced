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
#include <GLES2/gl2.h>
#include <jni.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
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

bool probeGifStreamMetadata(
        const uint8_t *data,
        size_t size,
        int *outWidth,
        int *outHeight,
        int *outFrameCount,
        int *outLoopCount,
        bool *outIsOpaque) {
    if (data == nullptr || size < 13U || !isGifBytes(data, size)) {
        return false;
    }
    const int sWidth = static_cast<int>(data[6]) | (static_cast<int>(data[7]) << 8);
    const int sHeight = static_cast<int>(data[8]) | (static_cast<int>(data[9]) << 8);
    if (sWidth <= 0 || sHeight <= 0) {
        return false;
    }

    const uint8_t packed = data[10];
    size_t pos = 13U;
    if ((packed & 0x80U) != 0U) {
        const size_t gctBytes = 3U * (size_t(1) << ((packed & 0x07U) + 1U));
        if (pos + gctBytes > size) {
            return false;
        }
        pos += gctBytes;
    }

    int frameCount = 0;
    int loopCount = 0;
    bool isOpaque = true;
    bool pendingHasTrans = false;
    int pendingDisposal = DISPOSAL_UNSPECIFIED;

    while (pos < size) {
        const uint8_t sep = data[pos++];
        if (sep == 0x3BU) {
            break;
        }
        if (sep == 0x21U) {
            if (pos >= size) {
                break;
            }
            const uint8_t extLabel = data[pos++];
            bool isFirstSub = true;
            bool isNetscapeExt = false;
            while (pos < size) {
                const uint8_t blockLen = data[pos++];
                if (blockLen == 0U) {
                    break;
                }
                if (pos + blockLen > size) {
                    pos = size;
                    break;
                }
                if (extLabel == 0xF9U && isFirstSub && blockLen >= 4U) {
                    pendingHasTrans = (data[pos] & 0x01U) != 0U;
                    pendingDisposal = (data[pos] >> 2U) & 0x07U;
                } else if (extLabel == 0xFFU) {
                    if (isFirstSub && blockLen == 11U &&
                        (std::memcmp(data + pos, "NETSCAPE2.0", 11) == 0 ||
                         std::memcmp(data + pos, "ANIMEXTS1.0", 11) == 0)) {
                        isNetscapeExt = true;
                    } else if (isNetscapeExt && !isFirstSub && blockLen >= 3U && data[pos] == 1U) {
                        loopCount = static_cast<int>(data[pos + 1]) |
                                    (static_cast<int>(data[pos + 2]) << 8);
                        isNetscapeExt = false;
                    }
                }
                pos += blockLen;
                isFirstSub = false;
            }
        } else if (sep == 0x2CU) {
            if (pos + 9U > size) {
                break;
            }
            const int fLeft = static_cast<int>(data[pos]) | (static_cast<int>(data[pos + 1]) << 8);
            const int fTop = static_cast<int>(data[pos + 2]) | (static_cast<int>(data[pos + 3]) << 8);
            const int fW = static_cast<int>(data[pos + 4]) | (static_cast<int>(data[pos + 5]) << 8);
            const int fH = static_cast<int>(data[pos + 6]) | (static_cast<int>(data[pos + 7]) << 8);
            const uint8_t localPacked = data[pos + 8];
            pos += 9U;

            if ((localPacked & 0x80U) != 0U) {
                const size_t lctBytes = 3U * (size_t(1) << ((localPacked & 0x07U) + 1U));
                if (pos + lctBytes > size) {
                    break;
                }
                pos += lctBytes;
            }
            if (pos >= size) {
                break;
            }
            pos++; // LZW minimum code size

            bool subOk = false;
            while (pos < size) {
                const uint8_t blockLen = data[pos++];
                if (blockLen == 0U) {
                    subOk = true;
                    break;
                }
                if (pos + blockLen > size) {
                    break;
                }
                pos += blockLen;
            }
            if (!subOk) {
                break;
            }

            if (frameCount == 0) {
                if (fLeft > 0 || fTop > 0 ||
                    (static_cast<int64_t>(fLeft) + fW) < sWidth ||
                    (static_cast<int64_t>(fTop) + fH) < sHeight) {
                    isOpaque = false;
                }
            }
            if (pendingHasTrans || pendingDisposal == DISPOSE_BACKGROUND) {
                isOpaque = false;
            }
            pendingHasTrans = false;
            pendingDisposal = DISPOSAL_UNSPECIFIED;
            frameCount++;
        } else {
            break;
        }
    }

    *outWidth = sWidth;
    *outHeight = sHeight;
    *outFrameCount = frameCount;
    *outLoopCount = loopCount;
    *outIsOpaque = isOpaque;
    return true;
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

struct RawAnimStreamState {
    AnimFormat format = AnimFormat::GIF;
    int width = 0;
    int height = 0;
    int frameCount = 0;
    int loopCount = 0;
    int completedLoops = 0;
    int frameIndex = 0;
    bool isOpaque = false;
    std::vector<uint8_t> rawBytes;
    std::vector<uint8_t> canvasRgba;
    std::vector<uint8_t> prevBackupRgba;

    // GIF state
    GifMemoryReader gifReader{};
    GifFileType *gifFile = nullptr;
    std::vector<GifPixelType> gifFrameRaster;
    int prevDisposal = DISPOSAL_UNSPECIFIED;
    int prevLeft = 0;
    int prevTop = 0;
    int prevWidth = 0;
    int prevHeight = 0;

    // WebP state
    WebPAnimDecoder *webpDec = nullptr;
    int prevTimestampMs = 0;

    ~RawAnimStreamState() {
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

struct AnimDecoderCtx {
    RawAnimStreamState stream{};
    int emittedDistinctFrames = 0;
    bool hasLastEmitted = false;
    bool lastHasAlpha = false;
    std::vector<uint8_t> lastEmittedRgba;
};

struct AnimPlayerCtx {
    RawAnimStreamState stream{};
    int firstFrameDelayMs = 100;
    std::mutex swapMutex;
    std::vector<uint8_t> buffers[2];
    int frontIdx = 0;
    uint64_t frontSeq = 1;
    uint64_t uploadedSeq = 0;
    int pendingDirtyY0 = 0;
    int pendingDirtyY1 = 0;

    // Staging fields mutated only by background decode thread.
    bool hasStaged = false;
    int stagedDelayMs = 100;
    int stagedDirtyY0 = 0;
    int stagedDirtyY1 = 0;

    std::vector<uint8_t> tileScratch;
    uint64_t statDecoded = 0;
    uint64_t statPublished = 0;
    uint64_t statUploads = 0;
    uint64_t statDirtyRows = 0;
    uint64_t statDecodeUs = 0;
    uint64_t statUploadUs = 0;
    uint64_t statMaxUploadUs = 0;
};

struct AnimEncoderCtx {
    int width = 0;
    int height = 0;
    WebPAnimEncoder *enc = nullptr;
    WebPPicture pic{};
    bool picAllocated = false;
    bool hasPicInitialized = false;
    bool anyAlphaSeen = false;

    ~AnimEncoderCtx() {
        if (picAllocated) {
            WebPPictureFree(&pic);
            picAllocated = false;
        }
        if (enc != nullptr) {
            WebPAnimEncoderDelete(enc);
            enc = nullptr;
        }
    }
};

bool reopenGifStream(RawAnimStreamState *stream) {
    if (stream == nullptr || stream->rawBytes.empty()) {
        return false;
    }
    if (stream->gifFile != nullptr) {
        DGifCloseFile(stream->gifFile);
        stream->gifFile = nullptr;
    }
    stream->gifReader.data = stream->rawBytes.data();
    stream->gifReader.size = stream->rawBytes.size();
    stream->gifReader.pos = 0U;
    int gifErr = 0;
    stream->gifFile = DGifOpen(&stream->gifReader, &gifReadFromMemory, &gifErr);
    if (stream->gifFile == nullptr) {
        LOGW("reopenGifStream: DGifOpen failed err=%d", gifErr);
        return false;
    }
    return true;
}

bool decodeNextGifFrameStreaming(
        RawAnimStreamState *stream,
        GraphicsControlBlock *outGcb,
        GifImageDesc *outDesc,
        const ColorMapObject **outCmap) {
    if (stream == nullptr || stream->gifFile == nullptr ||
        outGcb == nullptr || outDesc == nullptr || outCmap == nullptr) {
        return false;
    }

    outGcb->DisposalMode = DISPOSAL_UNSPECIFIED;
    outGcb->UserInputFlag = false;
    outGcb->DelayTime = 0;
    outGcb->TransparentColor = NO_TRANSPARENT_COLOR;

    GifRecordType recType = UNDEFINED_RECORD_TYPE;
    while (DGifGetRecordType(stream->gifFile, &recType) != GIF_ERROR) {
        switch (recType) {
            case EXTENSION_RECORD_TYPE: {
                int extFunc = 0;
                GifByteType *extData = nullptr;
                if (DGifGetExtension(stream->gifFile, &extFunc, &extData) == GIF_ERROR) {
                    return false;
                }
                if (extData != nullptr) {
                    if (extFunc == GRAPHICS_EXT_FUNC_CODE && extData[0] >= 4) {
                        DGifExtensionToGCB(static_cast<size_t>(extData[0]), &extData[1], outGcb);
                    }
                    while (extData != nullptr) {
                        if (DGifGetExtensionNext(stream->gifFile, &extData) == GIF_ERROR) {
                            return false;
                        }
                    }
                }
                break;
            }
            case IMAGE_DESC_RECORD_TYPE: {
                if (DGifGetImageDesc(stream->gifFile) == GIF_ERROR) {
                    return false;
                }
                *outDesc = stream->gifFile->Image;
                *outCmap = (outDesc->ColorMap != nullptr)
                        ? outDesc->ColorMap
                        : stream->gifFile->SColorMap;
                const int fW = outDesc->Width;
                const int fH = outDesc->Height;
                if (fW < 0 || fH < 0) {
                    return false;
                }
                const uint64_t imgPixels = static_cast<uint64_t>(fW) * static_cast<uint64_t>(fH);
                if (imgPixels > 256ULL * 1024ULL * 1024ULL) {
                    return false;
                }
                stream->gifFrameRaster.resize(static_cast<size_t>(imgPixels));
                if (imgPixels == 0ULL) {
                    GifByteType *dummy = nullptr;
                    do {
                        if (DGifGetCodeNext(stream->gifFile, &dummy) == GIF_ERROR) {
                            return false;
                        }
                    } while (dummy != nullptr);
                } else if (outDesc->Interlace) {
                    static constexpr int kInterlaceOffsets[4] = {0, 4, 2, 1};
                    static constexpr int kInterlaceJumps[4] = {8, 8, 4, 2};
                    for (int pass = 0; pass < 4; ++pass) {
                        for (int y = kInterlaceOffsets[pass]; y < fH; y += kInterlaceJumps[pass]) {
                            if (DGifGetLine(
                                    stream->gifFile,
                                    stream->gifFrameRaster.data() +
                                            static_cast<size_t>(y) * static_cast<size_t>(fW),
                                    fW) == GIF_ERROR) {
                                return false;
                            }
                        }
                    }
                } else {
                    if (DGifGetLine(
                            stream->gifFile,
                            stream->gifFrameRaster.data(),
                            static_cast<int>(imgPixels)) == GIF_ERROR) {
                        return false;
                    }
                }
                return true;
            }
            case TERMINATE_RECORD_TYPE:
            default:
                return false;
        }
    }
    return false;
}

bool openRawAnimStream(JNIEnv *env, jbyteArray rawBytes, RawAnimStreamState *outStream) {
    if (rawBytes == nullptr || outStream == nullptr) {
        return false;
    }
    const jsize rawLen = env->GetArrayLength(rawBytes);
    if (rawLen < 12) {
        return false;
    }

    outStream->rawBytes.resize(static_cast<size_t>(rawLen));
    env->GetByteArrayRegion(
            rawBytes, 0, rawLen, reinterpret_cast<jbyte *>(outStream->rawBytes.data()));
    if (env->ExceptionCheck()) {
        return false;
    }

    if (isGifBytes(outStream->rawBytes.data(), outStream->rawBytes.size())) {
        outStream->format = AnimFormat::GIF;
        int probedW = 0;
        int probedH = 0;
        int probedFrames = 0;
        int probedLoop = 0;
        bool probedOpaque = false;
        if (!probeGifStreamMetadata(
                outStream->rawBytes.data(),
                outStream->rawBytes.size(),
                &probedW,
                &probedH,
                &probedFrames,
                &probedLoop,
                &probedOpaque) ||
            probedW <= 0 || probedH <= 0 ||
            probedW > 16384 || probedH > 16384 ||
            probedFrames < 2) {
            LOGW("openRawAnimStream: unsupported GIF %dx%d frames=%d",
                 probedW, probedH, probedFrames);
            return false;
        }
        if (!reopenGifStream(outStream)) {
            return false;
        }
        outStream->width = probedW;
        outStream->height = probedH;
        outStream->frameCount = probedFrames;
        outStream->loopCount = probedLoop;
        outStream->isOpaque = probedOpaque;
    } else if (isWebpBytes(outStream->rawBytes.data(), outStream->rawBytes.size())) {
        outStream->format = AnimFormat::WEBP;
        WebPData webpData{};
        webpData.bytes = outStream->rawBytes.data();
        webpData.size = outStream->rawBytes.size();

        WebPAnimDecoderOptions decOpts{};
        if (!WebPAnimDecoderOptionsInit(&decOpts)) {
            return false;
        }
        decOpts.color_mode = MODE_rgbA;
        decOpts.use_threads = 1;

        outStream->webpDec = WebPAnimDecoderNew(&webpData, &decOpts);
        if (outStream->webpDec == nullptr) {
            LOGW("openRawAnimStream: WebPAnimDecoderNew failed");
            return false;
        }
        WebPAnimInfo info{};
        if (!WebPAnimDecoderGetInfo(outStream->webpDec, &info)) {
            return false;
        }
        if (info.canvas_width == 0 || info.canvas_height == 0 ||
            info.canvas_width > 16384U || info.canvas_height > 16384U ||
            info.frame_count < 2U) {
            LOGW("openRawAnimStream: unsupported WebP %ux%u frames=%u",
                 info.canvas_width, info.canvas_height, info.frame_count);
            return false;
        }
        outStream->width = static_cast<int>(info.canvas_width);
        outStream->height = static_cast<int>(info.canvas_height);
        outStream->frameCount = static_cast<int>(info.frame_count);
        outStream->loopCount = static_cast<int>(std::min<uint32_t>(
                info.loop_count, static_cast<uint32_t>(std::numeric_limits<int>::max())));
        const WebPDemuxer *demux = WebPAnimDecoderGetDemuxer(outStream->webpDec);
        const uint32_t flags = (demux != nullptr)
                ? WebPDemuxGetI(demux, WEBP_FF_FORMAT_FLAGS)
                : ALPHA_FLAG;
        outStream->isOpaque = ((flags & ALPHA_FLAG) == 0U);
    } else {
        return false;
    }

    const uint64_t canvasBytes64 =
            static_cast<uint64_t>(outStream->width) * static_cast<uint64_t>(outStream->height) * 4ULL;
    if (canvasBytes64 == 0ULL || canvasBytes64 > 256ULL * 1024ULL * 1024ULL) {
        return false;
    }
    if (outStream->format == AnimFormat::GIF) {
        outStream->canvasRgba.assign(static_cast<size_t>(canvasBytes64), 0U);
    }
    return true;
}

bool decodeRawAnimNextFrame(
        RawAnimStreamState *stream,
        bool allowLoop,
        const uint8_t **outFrameRgba,
        int *outDelayMs) {
    if (stream == nullptr || outFrameRgba == nullptr || outDelayMs == nullptr) {
        return false;
    }

    if (stream->frameIndex >= stream->frameCount) {
        if (!allowLoop) {
            return false;
        }
        if (stream->loopCount > 0 && stream->completedLoops + 1 >= stream->loopCount) {
            return false;
        }
        stream->completedLoops++;
        stream->frameIndex = 0;
        stream->prevTimestampMs = 0;
        if (stream->format == AnimFormat::WEBP) {
            WebPAnimDecoderReset(stream->webpDec);
        } else {
            if (!reopenGifStream(stream)) {
                return false;
            }
            std::memset(stream->canvasRgba.data(), 0, stream->canvasRgba.size());
            stream->prevDisposal = DISPOSAL_UNSPECIFIED;
            stream->prevLeft = 0;
            stream->prevTop = 0;
            stream->prevWidth = 0;
            stream->prevHeight = 0;
            stream->prevBackupRgba.clear();
        }
    }

    const uint8_t *frameRgba = nullptr;
    int delayMs = 100;

    if (stream->format == AnimFormat::GIF) {
        const int idx = stream->frameIndex;
        if (idx > 0) {
            if (stream->prevDisposal == DISPOSE_BACKGROUND) {
                zeroFillCanvasRect(
                        stream->canvasRgba.data(),
                        stream->width,
                        stream->prevLeft,
                        stream->prevTop,
                        stream->prevWidth,
                        stream->prevHeight);
            } else if (stream->prevDisposal == DISPOSE_PREVIOUS &&
                       stream->prevBackupRgba.size() == stream->canvasRgba.size()) {
                std::memcpy(
                        stream->canvasRgba.data(),
                        stream->prevBackupRgba.data(),
                        stream->canvasRgba.size());
            }
        }

        GraphicsControlBlock gcb{};
        GifImageDesc frameDesc{};
        const ColorMapObject *cmap = nullptr;
        if (!decodeNextGifFrameStreaming(stream, &gcb, &frameDesc, &cmap)) {
            return false;
        }

        delayMs = gcb.DelayTime * 10;
        if (delayMs <= 10) {
            delayMs = 100;
        }

        if (gcb.DisposalMode == DISPOSE_PREVIOUS) {
            stream->prevBackupRgba = stream->canvasRgba;
        }

        const int fLeft = frameDesc.Left;
        const int fTop = frameDesc.Top;
        const int fW = frameDesc.Width;
        const int fH = frameDesc.Height;
        const int x0 = std::max(0, fLeft);
        const int y0 = std::max(0, fTop);
        const int x1 = (fW > 0) ? std::min(stream->width, fLeft + fW) : x0;
        const int y1 = (fH > 0) ? std::min(stream->height, fTop + fH) : y0;

        stream->prevDisposal = gcb.DisposalMode;
        stream->prevLeft = x0;
        stream->prevTop = y0;
        stream->prevWidth = std::max(0, x1 - x0);
        stream->prevHeight = std::max(0, y1 - y0);

        const size_t canvasStride = static_cast<size_t>(stream->width) * 4U;

        if (cmap != nullptr && cmap->Colors != nullptr && fW > 0 && fH > 0 &&
            stream->gifFrameRaster.size() >= static_cast<size_t>(fW) * static_cast<size_t>(fH)) {
            for (int y = y0; y < y1; ++y) {
                const uint8_t *srcRow = stream->gifFrameRaster.data() +
                                        static_cast<size_t>(y - fTop) * static_cast<size_t>(fW);
                uint8_t *dstRow = stream->canvasRgba.data() + static_cast<size_t>(y) * canvasStride;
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

        stream->frameIndex++;
        frameRgba = stream->canvasRgba.data();
    } else {
        if (!WebPAnimDecoderHasMoreFrames(stream->webpDec)) {
            return false;
        }
        uint8_t *decodedPtr = nullptr;
        int timestampMs = 0;
        if (!WebPAnimDecoderGetNext(stream->webpDec, &decodedPtr, &timestampMs) ||
            decodedPtr == nullptr) {
            LOGW("decodeRawAnimNextFrame: WebPAnimDecoderGetNext failed at frame=%d",
                 stream->frameIndex);
            return false;
        }
        delayMs = timestampMs - stream->prevTimestampMs;
        stream->prevTimestampMs = timestampMs;
        if (delayMs <= 10) {
            delayMs = 100;
        }
        stream->frameIndex++;
        frameRgba = decodedPtr;
    }

    *outFrameRgba = frameRgba;
    *outDelayMs = delayMs;
    return true;
}

void logAnimPlayerStats(const AnimPlayerCtx *ctx, const char *phase) {
    if (ctx == nullptr || ctx->statUploads == 0ULL) {
        return;
    }
    const uint64_t avgDecUs = ctx->statDecoded > 0ULL ? (ctx->statDecodeUs / ctx->statDecoded) : 0ULL;
    const uint64_t avgUpUs = ctx->statUploadUs / ctx->statUploads;
    const uint64_t fullRows = ctx->statUploads * static_cast<uint64_t>(ctx->stream.height);
    LOGI("AnimPlayer stats (%s): %dx%d opaque=%d decoded=%llu published=%llu uploads=%llu "
         "dirtyRows=%llu/%llu avgDecodeUs=%llu avgUploadUs=%llu maxUploadUs=%llu",
         phase,
         ctx->stream.width,
         ctx->stream.height,
         ctx->stream.isOpaque ? 1 : 0,
         static_cast<unsigned long long>(ctx->statDecoded),
         static_cast<unsigned long long>(ctx->statPublished),
         static_cast<unsigned long long>(ctx->statUploads),
         static_cast<unsigned long long>(ctx->statDirtyRows),
         static_cast<unsigned long long>(fullRows),
         static_cast<unsigned long long>(avgDecUs),
         static_cast<unsigned long long>(avgUpUs),
         static_cast<unsigned long long>(ctx->statMaxUploadUs));
}

bool lockReadableRgbaBitmap(
        JNIEnv *env,
        jobject bitmap,
        AndroidBitmapInfo *outInfo,
        void **outPixels) {
    if (bitmap == nullptr || outInfo == nullptr || outPixels == nullptr) {
        return false;
    }
    if (AndroidBitmap_getInfo(env, bitmap, outInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        outInfo->format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        outInfo->width == 0 ||
        outInfo->height == 0 ||
        outInfo->stride < outInfo->width * 4U) {
        return false;
    }
    if (AndroidBitmap_lockPixels(env, bitmap, outPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        *outPixels == nullptr) {
        return false;
    }
    return true;
}

bool swizzleAndroidRgbaToWebpArgbRegion(
        const uint8_t *srcBase,
        uint32_t srcStride,
        WebPPicture *pic,
        int x0,
        int y0,
        int x1,
        int y1) {
    if (pic == nullptr || pic->argb == nullptr || x0 >= x1 || y0 >= y1) {
        return false;
    }
    bool anyAlpha = false;
    const int argbStride = pic->argb_stride;
    for (int y = y0; y < y1; ++y) {
        const uint8_t *sRow = srcBase + static_cast<size_t>(y) * srcStride;
        uint32_t *dRow = pic->argb + static_cast<size_t>(y) * static_cast<size_t>(argbStride);
        for (int x = x0; x < x1; ++x) {
            const uint8_t *sp = sRow + static_cast<size_t>(x) * 4U;
            const uint8_t a = sp[3];
            if (a == 255U) {
                dRow[x] = 0xFF000000U |
                          (static_cast<uint32_t>(sp[0]) << 16U) |
                          (static_cast<uint32_t>(sp[1]) << 8U) |
                          static_cast<uint32_t>(sp[2]);
            } else if (a == 0U) {
                anyAlpha = true;
                dRow[x] = 0U;
            } else {
                anyAlpha = true;
                const uint32_t halfA = static_cast<uint32_t>(a) / 2U;
                const uint32_t r = std::min<uint32_t>(
                        255U, (static_cast<uint32_t>(sp[0]) * 255U + halfA) / a);
                const uint32_t g = std::min<uint32_t>(
                        255U, (static_cast<uint32_t>(sp[1]) * 255U + halfA) / a);
                const uint32_t b = std::min<uint32_t>(
                        255U, (static_cast<uint32_t>(sp[2]) * 255U + halfA) / a);
                dRow[x] = (static_cast<uint32_t>(a) << 24U) | (r << 16U) | (g << 8U) | b;
            }
        }
    }
    return anyAlpha;
}

inline int pixelLuma(const uint8_t *px) {
    return (77 * static_cast<int>(px[0]) +
            150 * static_cast<int>(px[1]) +
            29 * static_cast<int>(px[2])) >> 8;
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimDecoderOpen(
        JNIEnv *env,
        jclass,
        jbyteArray rawBytes,
        jintArray outHeader) {
    if (outHeader == nullptr || env->GetArrayLength(outHeader) < 4) {
        return 0;
    }
    const jsize headerLen = env->GetArrayLength(outHeader);
    auto ctx = std::make_unique<AnimDecoderCtx>();
    if (!openRawAnimStream(env, rawBytes, &ctx->stream)) {
        return 0;
    }

    const size_t canvasBytes =
            static_cast<size_t>(ctx->stream.width) * static_cast<size_t>(ctx->stream.height) * 4U;
    ctx->lastEmittedRgba.resize(canvasBytes);

    jint header[5] = {
            static_cast<jint>(ctx->stream.width),
            static_cast<jint>(ctx->stream.height),
            static_cast<jint>(ctx->stream.frameCount),
            static_cast<jint>(ctx->stream.loopCount),
            static_cast<jint>(ctx->stream.format == AnimFormat::GIF ? 1 : 2),
    };
    const jsize writeLen = headerLen >= 5 ? 5 : 4;
    env->SetIntArrayRegion(outHeader, 0, writeLen, header);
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
    const uint8_t *frameRgba = nullptr;
    int delayMs = 100;
    if (!decodeRawAnimNextFrame(&ctx->stream, false, &frameRgba, &delayMs) || frameRgba == nullptr) {
        return JNI_FALSE;
    }

    const size_t frameBytes =
            static_cast<size_t>(ctx->stream.width) * static_cast<size_t>(ctx->stream.height) * 4U;
    const bool isLastSourceFrame = (ctx->stream.frameIndex >= ctx->stream.frameCount);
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
                frameRgba, ctx->stream.width, ctx->stream.height,
                static_cast<size_t>(ctx->stream.width) * 4U);
        ctx->lastHasAlpha = hasAlpha;

        AndroidBitmapInfo dstInfo{};
        if (AndroidBitmap_getInfo(env, dstBitmap, &dstInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
            dstInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            static_cast<int>(dstInfo.width) != ctx->stream.width ||
            static_cast<int>(dstInfo.height) != ctx->stream.height ||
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

        const size_t srcStride = static_cast<size_t>(ctx->stream.width) * 4U;
        auto *dstBase = static_cast<uint8_t *>(dstPixels);
        if (dstInfo.stride == srcStride) {
            std::memcpy(dstBase, frameRgba, frameBytes);
        } else {
            for (int y = 0; y < ctx->stream.height; ++y) {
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
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimPlayerOpen(
        JNIEnv *env,
        jclass,
        jbyteArray rawBytes,
        jintArray outHeader) {
    if (outHeader == nullptr || env->GetArrayLength(outHeader) < 6) {
        return 0;
    }

    auto ctx = std::make_unique<AnimPlayerCtx>();
    if (!openRawAnimStream(env, rawBytes, &ctx->stream)) {
        return 0;
    }

    const int w = ctx->stream.width;
    const int h = ctx->stream.height;
    const size_t canvasBytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4U;
    ctx->buffers[0].resize(canvasBytes);
    ctx->buffers[1].resize(canvasBytes);

    const uint8_t *firstPtr = nullptr;
    int firstDelay = 100;
    if (!decodeRawAnimNextFrame(&ctx->stream, true, &firstPtr, &firstDelay) || firstPtr == nullptr) {
        return 0;
    }
    std::memcpy(ctx->buffers[0].data(), firstPtr, canvasBytes);
    ctx->firstFrameDelayMs = firstDelay;
    ctx->frontIdx = 0;
    ctx->frontSeq = 1ULL;
    ctx->uploadedSeq = 0ULL;
    ctx->pendingDirtyY0 = 0;
    ctx->pendingDirtyY1 = h;

    jint header[6] = {
            static_cast<jint>(w),
            static_cast<jint>(h),
            static_cast<jint>(ctx->stream.frameCount),
            static_cast<jint>(ctx->stream.loopCount),
            ctx->stream.isOpaque ? 1 : 0,
            static_cast<jint>(firstDelay),
    };
    env->SetIntArrayRegion(outHeader, 0, 6, header);
    if (env->ExceptionCheck()) {
        return 0;
    }
    return reinterpret_cast<jlong>(ctx.release());
}

JNIEXPORT jint JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimPlayerPrepareNextFrame(
        JNIEnv *,
        jclass,
        jlong handle) {
    if (handle == 0) {
        return -1;
    }
    auto *ctx = reinterpret_cast<AnimPlayerCtx *>(handle);
    if (ctx->hasStaged) {
        return static_cast<jint>(ctx->stagedDelayMs);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint8_t *framePtr = nullptr;
    int delayMs = 100;
    if (!decodeRawAnimNextFrame(&ctx->stream, true, &framePtr, &delayMs) || framePtr == nullptr) {
        return -1;
    }

    const int w = ctx->stream.width;
    const int h = ctx->stream.height;
    const size_t rowBytes = static_cast<size_t>(w) * 4U;
    const size_t canvasBytes = rowBytes * static_cast<size_t>(h);
    const int curFront = ctx->frontIdx;
    const int backIdx = curFront ^ 1;
    const uint8_t *frontBase = ctx->buffers[curFront].data();

    int y0 = 0;
    while (y0 < h &&
           std::memcmp(
                   frontBase + static_cast<size_t>(y0) * rowBytes,
                   framePtr + static_cast<size_t>(y0) * rowBytes,
                   rowBytes) == 0) {
        ++y0;
    }

    int y1 = 0;
    if (y0 < h) {
        int r = h - 1;
        while (r > y0 &&
               std::memcmp(
                       frontBase + static_cast<size_t>(r) * rowBytes,
                       framePtr + static_cast<size_t>(r) * rowBytes,
                       rowBytes) == 0) {
            --r;
        }
        y1 = r + 1;
    } else {
        y0 = h;
        y1 = 0;
    }

    std::memcpy(ctx->buffers[backIdx].data(), framePtr, canvasBytes);
    ctx->stagedDelayMs = delayMs;
    ctx->stagedDirtyY0 = y0;
    ctx->stagedDirtyY1 = y1;
    ctx->hasStaged = true;

    const auto t1 = std::chrono::steady_clock::now();
    const auto elapsedUs = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    ctx->statDecoded++;
    ctx->statDecodeUs += elapsedUs;
    return static_cast<jint>(delayMs);
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimPlayerPublishFrame(
        JNIEnv *,
        jclass,
        jlong handle) {
    if (handle == 0) {
        return JNI_FALSE;
    }
    auto *ctx = reinterpret_cast<AnimPlayerCtx *>(handle);
    std::lock_guard<std::mutex> lock(ctx->swapMutex);
    if (!ctx->hasStaged) {
        return JNI_FALSE;
    }
    ctx->hasStaged = false;
    ctx->frontIdx ^= 1;
    ctx->statPublished++;
    if (ctx->stagedDirtyY0 < ctx->stagedDirtyY1) {
        ctx->pendingDirtyY0 = std::min(ctx->pendingDirtyY0, ctx->stagedDirtyY0);
        ctx->pendingDirtyY1 = std::max(ctx->pendingDirtyY1, ctx->stagedDirtyY1);
        ctx->frontSeq++;
        return JNI_TRUE;
    }
    return JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimPlayerUploadGl(
        JNIEnv *,
        jclass,
        jlong handle,
        jboolean init,
        jint offsetX,
        jint offsetY,
        jint width,
        jint height) {
    if (handle == 0 || width <= 0 || height <= 0) {
        return;
    }
    auto *ctx = reinterpret_cast<AnimPlayerCtx *>(handle);
    bool shouldLogPeriodic = false;
    {
        std::lock_guard<std::mutex> lock(ctx->swapMutex);
        const auto t0 = std::chrono::steady_clock::now();
        const int imgW = ctx->stream.width;
        const int imgH = ctx->stream.height;
        const uint8_t *frontBase = ctx->buffers[ctx->frontIdx].data();
        const size_t imgStride = static_cast<size_t>(imgW) * 4U;

        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);

        if (offsetX == 0 && offsetY == 0 && width == imgW && height == imgH) {
            if (init == JNI_TRUE) {
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, imgW, imgH, 0,
                             GL_RGBA, GL_UNSIGNED_BYTE, frontBase);
                ctx->pendingDirtyY0 = imgH;
                ctx->pendingDirtyY1 = 0;
                ctx->uploadedSeq = ctx->frontSeq;
                ctx->statUploads++;
                ctx->statDirtyRows += static_cast<uint64_t>(imgH);
            } else if (ctx->uploadedSeq != ctx->frontSeq && ctx->pendingDirtyY0 < ctx->pendingDirtyY1) {
                const int y0 = std::clamp(ctx->pendingDirtyY0, 0, imgH);
                const int y1 = std::clamp(ctx->pendingDirtyY1, y0, imgH);
                const int hBand = y1 - y0;
                if (hBand > 0) {
                    const uint8_t *bandPtr = frontBase + static_cast<size_t>(y0) * imgStride;
                    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, y0, imgW, hBand,
                                    GL_RGBA, GL_UNSIGNED_BYTE, bandPtr);
                    ctx->statUploads++;
                    ctx->statDirtyRows += static_cast<uint64_t>(hBand);
                }
                ctx->pendingDirtyY0 = imgH;
                ctx->pendingDirtyY1 = 0;
                ctx->uploadedSeq = ctx->frontSeq;
            }
        } else {
            const size_t tileBytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4U;
            ctx->tileScratch.assign(tileBytes, 0U);
            const int x0 = std::max(0, static_cast<int>(offsetX));
            const int y0 = std::max(0, static_cast<int>(offsetY));
            const int x1 = std::min(imgW, static_cast<int>(offsetX) + static_cast<int>(width));
            const int y1 = std::min(imgH, static_cast<int>(offsetY) + static_cast<int>(height));
            if (x0 < x1 && y0 < y1) {
                const size_t copyRowBytes = static_cast<size_t>(x1 - x0) * 4U;
                const size_t dstStride = static_cast<size_t>(width) * 4U;
                const int dstX0 = x0 - static_cast<int>(offsetX);
                const int dstY0 = y0 - static_cast<int>(offsetY);
                for (int y = y0; y < y1; ++y) {
                    std::memcpy(
                            ctx->tileScratch.data() +
                                    static_cast<size_t>(dstY0 + (y - y0)) * dstStride +
                                    static_cast<size_t>(dstX0) * 4U,
                            frontBase + static_cast<size_t>(y) * imgStride +
                                    static_cast<size_t>(x0) * 4U,
                            copyRowBytes);
                }
            }
            if (init == JNI_TRUE) {
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0,
                             GL_RGBA, GL_UNSIGNED_BYTE, ctx->tileScratch.data());
            } else {
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height,
                                GL_RGBA, GL_UNSIGNED_BYTE, ctx->tileScratch.data());
            }
            ctx->pendingDirtyY0 = imgH;
            ctx->pendingDirtyY1 = 0;
            ctx->uploadedSeq = ctx->frontSeq;
            ctx->statUploads++;
            ctx->statDirtyRows += static_cast<uint64_t>(std::max(0, y1 - y0));
        }

        const auto t1 = std::chrono::steady_clock::now();
        const auto elapsedUs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
        ctx->statUploadUs += elapsedUs;
        if (elapsedUs > ctx->statMaxUploadUs) {
            ctx->statMaxUploadUs = elapsedUs;
        }
        shouldLogPeriodic = (ctx->statUploads > 0ULL && (ctx->statUploads % 60ULL) == 0ULL);
    }
    if (shouldLogPeriodic) {
        logAnimPlayerStats(ctx, "periodic");
    }
}

JNIEXPORT void JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimPlayerClose(
        JNIEnv *,
        jclass,
        jlong handle) {
    if (handle != 0) {
        auto *ctx = reinterpret_cast<AnimPlayerCtx *>(handle);
        logAnimPlayerStats(ctx, "close");
        delete ctx;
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
    const int64_t pixels = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    encOpts.anim_params.loop_count = std::max(0, static_cast<int>(loopCount));
    encOpts.anim_params.bgcolor = 0;
    encOpts.minimize_size = 0;
    encOpts.kmin = (pixels >= 1920LL * 1080LL) ? 7 : 9;
    encOpts.kmax = (pixels >= 1920LL * 1080LL) ? 12 : 17;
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
    if (!WebPPictureInit(&ctx->pic)) {
        return 0;
    }
    ctx->pic.width = ctx->width;
    ctx->pic.height = ctx->height;
    ctx->pic.use_argb = 1;
    if (!WebPPictureAlloc(&ctx->pic)) {
        LOGW("animEncoderOpen: WebPPictureAlloc failed (%dx%d)", width, height);
        return 0;
    }
    ctx->picAllocated = true;
    return reinterpret_cast<jlong>(ctx.release());
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimEncoderAddFrameRegion(
        JNIEnv *env,
        jclass,
        jlong handle,
        jobject frameBitmap,
        jint timestampMs,
        jint quality,
        jint dirtyX,
        jint dirtyY,
        jint dirtyW,
        jint dirtyH) {
    if (handle == 0 || frameBitmap == nullptr) {
        return JNI_FALSE;
    }
    auto *ctx = reinterpret_cast<AnimEncoderCtx *>(handle);
    if (!ctx->picAllocated) {
        return JNI_FALSE;
    }

    AndroidBitmapInfo srcInfo{};
    void *srcPixels = nullptr;
    if (!lockReadableRgbaBitmap(env, frameBitmap, &srcInfo, &srcPixels) ||
        static_cast<int>(srcInfo.width) != ctx->width ||
        static_cast<int>(srcInfo.height) != ctx->height) {
        if (srcPixels != nullptr) {
            AndroidBitmap_unlockPixels(env, frameBitmap);
        }
        LOGE("animEncoderAddFrameRegion: bitmap mismatch %ux%u vs %dx%d fmt=%d",
             srcInfo.width, srcInfo.height, ctx->width, ctx->height, srcInfo.format);
        return JNI_FALSE;
    }

    int x0 = 0;
    int y0 = 0;
    int x1 = ctx->width;
    int y1 = ctx->height;
    if (ctx->hasPicInitialized) {
        if (dirtyW <= 0 || dirtyH <= 0) {
            x0 = 0;
            x1 = 0;
            y0 = 0;
            y1 = 0;
        } else {
            x0 = std::max(0, static_cast<int>(dirtyX));
            y0 = std::max(0, static_cast<int>(dirtyY));
            x1 = std::min(ctx->width, static_cast<int>(dirtyX) + static_cast<int>(dirtyW));
            y1 = std::min(ctx->height, static_cast<int>(dirtyY) + static_cast<int>(dirtyH));
            if (x0 >= x1 || y0 >= y1) {
                x0 = 0;
                x1 = 0;
                y0 = 0;
                y1 = 0;
            }
        }
    }

    const bool regionAlpha = swizzleAndroidRgbaToWebpArgbRegion(
            static_cast<const uint8_t *>(srcPixels),
            srcInfo.stride,
            &ctx->pic,
            x0,
            y0,
            x1,
            y1);
    if (regionAlpha) {
        ctx->anyAlphaSeen = true;
    }
    AndroidBitmap_unlockPixels(env, frameBitmap);
    ctx->hasPicInitialized = true;

    WebPConfig cfg{};
    if (!WebPConfigInit(&cfg)) {
        return JNI_FALSE;
    }
    const int64_t dirtyArea = static_cast<int64_t>(x1 - x0) * static_cast<int64_t>(y1 - y0);
    cfg.quality = static_cast<float>(std::clamp(static_cast<int>(quality), 1, 100));
    cfg.method = (dirtyArea > 512LL * 512LL) ? 0 : 1;
    cfg.thread_level = 1;
    cfg.alpha_compression = ctx->anyAlphaSeen ? 1 : 0;
    cfg.alpha_quality = ctx->anyAlphaSeen ? 90 : 100;

    const int ok = WebPAnimEncoderAdd(ctx->enc, &ctx->pic, static_cast<int>(timestampMs), &cfg);
    if (!ok) {
        LOGE("animEncoderAddFrameRegion: WebPAnimEncoderAdd failed err=%d msg=%s",
             ctx->pic.error_code, WebPAnimEncoderGetError(ctx->enc));
    }
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimEncoderAddFrame(
        JNIEnv *env,
        jclass cls,
        jlong handle,
        jobject frameBitmap,
        jint timestampMs,
        jint quality) {
    if (handle == 0) {
        return JNI_FALSE;
    }
    auto *ctx = reinterpret_cast<AnimEncoderCtx *>(handle);
    return Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimEncoderAddFrameRegion(
            env, cls, handle, frameBitmap, timestampMs, quality, 0, 0, ctx->width, ctx->height);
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

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeComputeFrameSignature(
        JNIEnv *env,
        jclass,
        jobject bitmap) {
    AndroidBitmapInfo info{};
    void *pixels = nullptr;
    if (!lockReadableRgbaBitmap(env, bitmap, &info, &pixels)) {
        return 0L;
    }

    const int w = static_cast<int>(info.width);
    const int h = static_cast<int>(info.height);
    const uint32_t stride = info.stride;
    const auto *base = static_cast<const uint8_t *>(pixels);

    uint64_t cellSum[256]{};
    uint32_t cellCount[256]{};
    for (int y = 0; y < h; ++y) {
        const int cy = (y * 16) / h;
        const uint8_t *row = base + static_cast<size_t>(y) * stride;
        for (int x = 0; x < w; ++x) {
            const int cx = (x * 16) / w;
            const int idx = cy * 16 + cx;
            const uint8_t *px = row + static_cast<size_t>(x) * 4U;
            const int val = (pixelLuma(px) * 3 + static_cast<int>(px[3])) >> 2;
            cellSum[idx] += static_cast<uint64_t>(val);
            cellCount[idx]++;
        }
    }
    AndroidBitmap_unlockPixels(env, bitmap);

    uint32_t q16[256]{};
    for (int i = 0; i < 256; ++i) {
        q16[i] = cellCount[i] > 0 ? static_cast<uint32_t>(cellSum[i] / cellCount[i]) : 0U;
    }

    // Quantize 16x16 grid into 8x8 cells + horizontal/row relative comparison bits.
    uint32_t q8[64]{};
    uint32_t globalSum = 0U;
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            const int b0 = (r * 2) * 16 + (c * 2);
            const uint32_t v = (q16[b0] + q16[b0 + 1] + q16[b0 + 16] + q16[b0 + 17]) >> 2U;
            q8[r * 8 + c] = v;
            globalSum += v;
        }
    }
    const uint32_t globalMean = globalSum / 64U;

    uint64_t sig = 0ULL;
    for (int r = 0; r < 8; ++r) {
        uint32_t rowMin = 255U;
        uint32_t rowMax = 0U;
        uint32_t rowSum = 0U;
        for (int c = 0; c < 8; ++c) {
            const uint32_t v = q8[r * 8 + c];
            rowMin = std::min(rowMin, v);
            rowMax = std::max(rowMax, v);
            rowSum += v;
        }
        const uint32_t rowMean = rowSum / 8U;
        const bool useRowMean = (rowMax - rowMin) >= 4U;
        const uint32_t thresh = useRowMean ? rowMean : globalMean;
        for (int c = 0; c < 8; ++c) {
            if (q8[r * 8 + c] >= thresh) {
                sig |= (1ULL << static_cast<unsigned>(r * 8 + c));
            }
        }
    }
    return static_cast<jlong>(sig);
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnalyzeFrameDiff(
        JNIEnv *env,
        jclass,
        jobject curBitmap,
        jobject refBitmap,
        jint format,
        jint dx,
        jint dy,
        jint rfMargin,
        jbyteArray outDirtyBlocks,
        jintArray outStats) {
    if (outDirtyBlocks == nullptr || outStats == nullptr) {
        return JNI_FALSE;
    }
    AndroidBitmapInfo curInfo{};
    AndroidBitmapInfo refInfo{};
    void *curPixels = nullptr;
    void *refPixels = nullptr;
    if (!lockReadableRgbaBitmap(env, curBitmap, &curInfo, &curPixels)) {
        return JNI_FALSE;
    }
    if (!lockReadableRgbaBitmap(env, refBitmap, &refInfo, &refPixels)) {
        AndroidBitmap_unlockPixels(env, curBitmap);
        return JNI_FALSE;
    }

    const int w = static_cast<int>(curInfo.width);
    const int h = static_cast<int>(curInfo.height);
    if (static_cast<int>(refInfo.width) != w || static_cast<int>(refInfo.height) != h) {
        AndroidBitmap_unlockPixels(env, refBitmap);
        AndroidBitmap_unlockPixels(env, curBitmap);
        return JNI_FALSE;
    }

    const int bw = (w + 7) / 8;
    const int bh = (h + 7) / 8;
    const int totalBlocks = bw * bh;
    if (env->GetArrayLength(outDirtyBlocks) < totalBlocks || env->GetArrayLength(outStats) < 6) {
        AndroidBitmap_unlockPixels(env, refBitmap);
        AndroidBitmap_unlockPixels(env, curBitmap);
        return JNI_FALSE;
    }

    const bool isGif = (format == 1);
    const int peakHard = isGif ? 28 : 16;
    const int peakSoft = isGif ? 18 : 10;
    const float quadMaxThresh = isGif ? 10.0f : 6.0f;
    const float quadMeanThresh = isGif ? 3.5f : 2.0f;
    const int margin = std::max(0, static_cast<int>(rfMargin));

    const auto *curBase = static_cast<const uint8_t *>(curPixels);
    const auto *refBase = static_cast<const uint8_t *>(refPixels);
    const uint32_t curStride = curInfo.stride;
    const uint32_t refStride = refInfo.stride;

    std::vector<int8_t> dirtyMask(static_cast<size_t>(totalBlocks), 0);
    int dirtyCount = 0;
    int minPxX = w;
    int minPxY = h;
    int maxPxX = 0;
    int maxPxY = 0;

    for (int by = 0; by < bh; ++by) {
        const int y0 = by * 8;
        const int y1 = std::min(h, y0 + 8);
        const bool exposedY = (dy != 0) &&
                ((dy > 0 && y0 < dy + margin) || (dy < 0 && y1 > h + dy - margin));

        for (int bx = 0; bx < bw; ++bx) {
            const int x0 = bx * 8;
            const int x1 = std::min(w, x0 + 8);
            const bool exposedX = (dx != 0) &&
                    ((dx > 0 && x0 < dx + margin) || (dx < 0 && x1 > w + dx - margin));

            bool blockDirty = exposedY || exposedX;
            if (!blockDirty) {
                const size_t rowBytes = static_cast<size_t>(x1 - x0) * 4U;
                bool bytesIdentical = true;
                for (int y = y0; y < y1; ++y) {
                    const uint8_t *cRow = curBase + static_cast<size_t>(y) * curStride + static_cast<size_t>(x0) * 4U;
                    const uint8_t *rRow = refBase + static_cast<size_t>(y - dy) * refStride + static_cast<size_t>(x0 - dx) * 4U;
                    if (std::memcmp(cRow, rRow, rowBytes) != 0) {
                        bytesIdentical = false;
                        break;
                    }
                }

                if (!bytesIdentical) {
                    int softPeakCount = 0;
                    int quadCount = 0;
                    float sumQuadDiff = 0.0f;
                    float maxQuadDiff = 0.0f;

                    for (int qy = y0; qy < y1 && !blockDirty; qy += 2) {
                        const int qy1 = std::min(y1, qy + 2);
                        for (int qx = x0; qx < x1 && !blockDirty; qx += 2) {
                            const int qx1 = std::min(x1, qx + 2);
                            int sumDR = 0;
                            int sumDG = 0;
                            int sumDB = 0;
                            int validCount = 0;

                            for (int py = qy; py < qy1; ++py) {
                                const uint8_t *cRow = curBase + static_cast<size_t>(py) * curStride;
                                const uint8_t *rRow = refBase + static_cast<size_t>(py - dy) * refStride;
                                for (int px = qx; px < qx1; ++px) {
                                    const uint8_t *cp = cRow + static_cast<size_t>(px) * 4U;
                                    const uint8_t *rp = rRow + static_cast<size_t>(px - dx) * 4U;
                                    const int ca = cp[3];
                                    const int ra = rp[3];
                                    if (ca == 0 && ra == 0) {
                                        continue;
                                    }
                                    if (std::abs(ca - ra) >= 2) {
                                        blockDirty = true;
                                        break;
                                    }
                                    const int dr = static_cast<int>(cp[0]) - static_cast<int>(rp[0]);
                                    const int dg = static_cast<int>(cp[1]) - static_cast<int>(rp[1]);
                                    const int db = static_cast<int>(cp[2]) - static_cast<int>(rp[2]);
                                    const int pxMax = std::max(std::abs(dr), std::max(std::abs(dg), std::abs(db)));
                                    if (pxMax >= peakHard) {
                                        blockDirty = true;
                                        break;
                                    }
                                    if (pxMax >= peakSoft && ++softPeakCount >= 2) {
                                        blockDirty = true;
                                        break;
                                    }
                                    sumDR += dr;
                                    sumDG += dg;
                                    sumDB += db;
                                    validCount++;
                                }
                                if (blockDirty) break;
                            }

                            if (!blockDirty && validCount > 0) {
                                const float invV = 1.0f / static_cast<float>(validCount);
                                const float qR = static_cast<float>(std::abs(sumDR)) * invV;
                                const float qG = static_cast<float>(std::abs(sumDG)) * invV;
                                const float qB = static_cast<float>(std::abs(sumDB)) * invV;
                                const float qDiff = std::max(qR, std::max(qG, qB));
                                maxQuadDiff = std::max(maxQuadDiff, qDiff);
                                sumQuadDiff += qDiff;
                                quadCount++;
                            }
                        }
                    }

                    if (!blockDirty && quadCount > 0) {
                        const float meanQuad = sumQuadDiff / static_cast<float>(quadCount);
                        if (maxQuadDiff >= quadMaxThresh || meanQuad >= quadMeanThresh) {
                            blockDirty = true;
                        }
                    }
                }
            }

            if (blockDirty) {
                dirtyMask[static_cast<size_t>(by * bw + bx)] = 1;
                dirtyCount++;
                minPxX = std::min(minPxX, x0);
                minPxY = std::min(minPxY, y0);
                maxPxX = std::max(maxPxX, x1);
                maxPxY = std::max(maxPxY, y1);
            }
        }
    }

    AndroidBitmap_unlockPixels(env, refBitmap);
    AndroidBitmap_unlockPixels(env, curBitmap);

    env->SetByteArrayRegion(
            outDirtyBlocks,
            0,
            static_cast<jsize>(totalBlocks),
            reinterpret_cast<const jbyte *>(dirtyMask.data()));
    jint stats[6] = {
            static_cast<jint>(dirtyCount),
            static_cast<jint>(dirtyCount > 0 ? minPxX : 0),
            static_cast<jint>(dirtyCount > 0 ? minPxY : 0),
            static_cast<jint>(dirtyCount > 0 ? maxPxX : 0),
            static_cast<jint>(dirtyCount > 0 ? maxPxY : 0),
            static_cast<jint>(totalBlocks),
    };
    env->SetIntArrayRegion(outStats, 0, 6, stats);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeEstimateGlobalMotion(
        JNIEnv *env,
        jclass,
        jobject curBitmap,
        jobject refBitmap,
        jint maxShift,
        jintArray outMotion) {
    if (outMotion == nullptr || env->GetArrayLength(outMotion) < 4) {
        return JNI_FALSE;
    }
    AndroidBitmapInfo curInfo{};
    AndroidBitmapInfo refInfo{};
    void *curPixels = nullptr;
    void *refPixels = nullptr;
    if (!lockReadableRgbaBitmap(env, curBitmap, &curInfo, &curPixels)) {
        return JNI_FALSE;
    }
    if (!lockReadableRgbaBitmap(env, refBitmap, &refInfo, &refPixels)) {
        AndroidBitmap_unlockPixels(env, curBitmap);
        return JNI_FALSE;
    }

    const int w = static_cast<int>(curInfo.width);
    const int h = static_cast<int>(curInfo.height);
    const int limitShift = std::clamp(static_cast<int>(maxShift), 4, 64);
    if (static_cast<int>(refInfo.width) != w || static_cast<int>(refInfo.height) != h ||
        w <= limitShift * 2 + 16 || h <= limitShift * 2 + 16) {
        AndroidBitmap_unlockPixels(env, refBitmap);
        AndroidBitmap_unlockPixels(env, curBitmap);
        jint zeroOut[4] = {0, 0, 0, 0};
        env->SetIntArrayRegion(outMotion, 0, 4, zeroOut);
        return JNI_TRUE;
    }

    const auto *curBase = static_cast<const uint8_t *>(curPixels);
    const auto *refBase = static_cast<const uint8_t *>(refPixels);
    const uint32_t curStride = curInfo.stride;
    const uint32_t refStride = refInfo.stride;

    // 4x box-downsample into compact luma+alpha buffers for rapid coarse motion search.
    const int dw = w / 4;
    const int dh = h / 4;
    const size_t dsCount = static_cast<size_t>(dw) * static_cast<size_t>(dh);
    std::vector<uint8_t> curY(dsCount), curA(dsCount), refY(dsCount), refA(dsCount);

    for (int cy = 0; cy < dh; ++cy) {
        const int sy0 = cy * 4;
        for (int cx = 0; cx < dw; ++cx) {
            const int sx0 = cx * 4;
            int cYS = 0, cAS = 0, rYS = 0, rAS = 0;
            for (int oy = 0; oy < 4; ++oy) {
                const uint8_t *cRow = curBase + static_cast<size_t>(sy0 + oy) * curStride + static_cast<size_t>(sx0) * 4U;
                const uint8_t *rRow = refBase + static_cast<size_t>(sy0 + oy) * refStride + static_cast<size_t>(sx0) * 4U;
                for (int ox = 0; ox < 4; ++ox) {
                    const uint8_t *cp = cRow + static_cast<size_t>(ox) * 4U;
                    const uint8_t *rp = rRow + static_cast<size_t>(ox) * 4U;
                    cYS += pixelLuma(cp);
                    cAS += cp[3];
                    rYS += pixelLuma(rp);
                    rAS += rp[3];
                }
            }
            const size_t idx = static_cast<size_t>(cy) * static_cast<size_t>(dw) + static_cast<size_t>(cx);
            curY[idx] = static_cast<uint8_t>(cYS >> 4);
            curA[idx] = static_cast<uint8_t>(cAS >> 4);
            refY[idx] = static_cast<uint8_t>(rYS >> 4);
            refA[idx] = static_cast<uint8_t>(rAS >> 4);
        }
    }

    const int coarseMax = (limitShift + 3) / 4;
    const int cx0 = coarseMax;
    const int cx1 = dw - coarseMax;
    const int cy0 = coarseMax;
    const int cy1 = dh - coarseMax;

    int best1Cdx = 0, best1Cdy = 0;
    int best2Cdx = 0, best2Cdy = 0;
    uint64_t best1Sad = std::numeric_limits<uint64_t>::max();
    uint64_t best2Sad = std::numeric_limits<uint64_t>::max();

    for (int cdy = -coarseMax; cdy <= coarseMax; ++cdy) {
        for (int cdx = -coarseMax; cdx <= coarseMax; ++cdx) {
            uint64_t sad = 0ULL;
            for (int cy = cy0; cy < cy1; ++cy) {
                const size_t cOff = static_cast<size_t>(cy) * static_cast<size_t>(dw);
                const size_t rOff = static_cast<size_t>(cy - cdy) * static_cast<size_t>(dw);
                for (int cx = cx0; cx < cx1; ++cx) {
                    const size_t ci = cOff + static_cast<size_t>(cx);
                    const size_t ri = rOff + static_cast<size_t>(cx - cdx);
                    sad += static_cast<uint64_t>(
                            std::abs(static_cast<int>(curY[ci]) - static_cast<int>(refY[ri])) +
                            std::abs(static_cast<int>(curA[ci]) - static_cast<int>(refA[ri])));
                }
            }
            if (sad < best1Sad) {
                best2Sad = best1Sad;
                best2Cdx = best1Cdx;
                best2Cdy = best1Cdy;
                best1Sad = sad;
                best1Cdx = cdx;
                best1Cdy = cdy;
            } else if (sad < best2Sad) {
                best2Sad = sad;
                best2Cdx = cdx;
                best2Cdy = cdy;
            }
        }
    }

    auto evalFineSad = [&](int dx, int dy) -> uint64_t {
        uint64_t sad = 0ULL;
        const int xEnd = w - limitShift;
        const int yEnd = h - limitShift;
        for (int y = limitShift; y < yEnd; y += 2) {
            const uint8_t *cRow = curBase + static_cast<size_t>(y) * curStride;
            const uint8_t *rRow = refBase + static_cast<size_t>(y - dy) * refStride;
            for (int x = limitShift; x < xEnd; x += 2) {
                const uint8_t *cp = cRow + static_cast<size_t>(x) * 4U;
                const uint8_t *rp = rRow + static_cast<size_t>(x - dx) * 4U;
                sad += static_cast<uint64_t>(
                        std::abs(pixelLuma(cp) - pixelLuma(rp)) +
                        std::abs(static_cast<int>(cp[3]) - static_cast<int>(rp[3])));
            }
        }
        return sad;
    };

    const uint64_t zeroSad = evalFineSad(0, 0);
    int bestDx = 0;
    int bestDy = 0;
    uint64_t bestSad = zeroSad;

    const int centersX[2] = {best1Cdx * 4, best2Cdx * 4};
    const int centersY[2] = {best1Cdy * 4, best2Cdy * 4};
    for (int cIdx = 0; cIdx < 2; ++cIdx) {
        for (int oy = -3; oy <= 3; ++oy) {
            const int dy = std::clamp(centersY[cIdx] + oy, -limitShift, limitShift);
            for (int ox = -3; ox <= 3; ++ox) {
                const int dx = std::clamp(centersX[cIdx] + ox, -limitShift, limitShift);
                const uint64_t s = evalFineSad(dx, dy);
                if (s < bestSad ||
                    (s == bestSad && (std::abs(dx) + std::abs(dy)) < (std::abs(bestDx) + std::abs(bestDy)))) {
                    bestSad = s;
                    bestDx = dx;
                    bestDy = dy;
                }
            }
        }
    }

    AndroidBitmap_unlockPixels(env, refBitmap);
    AndroidBitmap_unlockPixels(env, curBitmap);

    const uint64_t maxJint = static_cast<uint64_t>(std::numeric_limits<jint>::max());
    jint out[4] = {
            static_cast<jint>(bestDx),
            static_cast<jint>(bestDy),
            static_cast<jint>(std::min(zeroSad, maxJint)),
            static_cast<jint>(std::min(bestSad, maxJint)),
    };
    env->SetIntArrayRegion(outMotion, 0, 4, out);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeCopyOrShiftBitmap(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jobject dstBitmap,
        jint shiftX,
        jint shiftY) {
    AndroidBitmapInfo srcInfo{};
    AndroidBitmapInfo dstInfo{};
    void *srcPixels = nullptr;
    void *dstPixels = nullptr;
    const bool sameBitmap = env->IsSameObject(srcBitmap, dstBitmap) == JNI_TRUE;

    if (!lockReadableRgbaBitmap(env, srcBitmap, &srcInfo, &srcPixels)) {
        return JNI_FALSE;
    }
    if (!sameBitmap) {
        if (!lockReadableRgbaBitmap(env, dstBitmap, &dstInfo, &dstPixels)) {
            AndroidBitmap_unlockPixels(env, srcBitmap);
            return JNI_FALSE;
        }
    } else {
        dstInfo = srcInfo;
        dstPixels = srcPixels;
    }

    const int w = static_cast<int>(srcInfo.width);
    const int h = static_cast<int>(srcInfo.height);
    if (static_cast<int>(dstInfo.width) != w || static_cast<int>(dstInfo.height) != h) {
        if (!sameBitmap) AndroidBitmap_unlockPixels(env, dstBitmap);
        AndroidBitmap_unlockPixels(env, srcBitmap);
        return JNI_FALSE;
    }

    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);
    auto *dstBase = static_cast<uint8_t *>(dstPixels);
    const uint32_t srcStride = srcInfo.stride;
    const uint32_t dstStride = dstInfo.stride;
    const int sx = static_cast<int>(shiftX);
    const int sy = static_cast<int>(shiftY);

    if (sx == 0 && sy == 0) {
        if (!sameBitmap) {
            const size_t rowBytes = static_cast<size_t>(w) * 4U;
            for (int y = 0; y < h; ++y) {
                std::memcpy(
                        dstBase + static_cast<size_t>(y) * dstStride,
                        srcBase + static_cast<size_t>(y) * srcStride,
                        rowBytes);
            }
        }
    } else {
        const int dstX0 = std::max(0, sx);
        const int dstX1 = std::min(w, w + sx);
        const int dstY0 = std::max(0, sy);
        const int dstY1 = std::min(h, h + sy);
        const int copyW = std::max(0, dstX1 - dstX0);
        const int srcX0 = dstX0 - sx;
        const size_t copyBytes = static_cast<size_t>(copyW) * 4U;

        if (copyW > 0 && dstY0 < dstY1) {
            if (sy > 0) {
                for (int y = dstY1 - 1; y >= dstY0; --y) {
                    std::memmove(
                            dstBase + static_cast<size_t>(y) * dstStride + static_cast<size_t>(dstX0) * 4U,
                            srcBase + static_cast<size_t>(y - sy) * srcStride + static_cast<size_t>(srcX0) * 4U,
                            copyBytes);
                }
            } else {
                for (int y = dstY0; y < dstY1; ++y) {
                    std::memmove(
                            dstBase + static_cast<size_t>(y) * dstStride + static_cast<size_t>(dstX0) * 4U,
                            srcBase + static_cast<size_t>(y - sy) * srcStride + static_cast<size_t>(srcX0) * 4U,
                            copyBytes);
                }
            }
        }

        // Clear exposed horizontal/vertical borders cleanly.
        const size_t fullRowBytes = static_cast<size_t>(w) * 4U;
        for (int y = 0; y < h; ++y) {
            uint8_t *row = dstBase + static_cast<size_t>(y) * dstStride;
            if (y < dstY0 || y >= dstY1 || copyW <= 0) {
                std::memset(row, 0, fullRowBytes);
            } else {
                if (dstX0 > 0) {
                    std::memset(row, 0, static_cast<size_t>(dstX0) * 4U);
                }
                if (dstX1 < w) {
                    std::memset(
                            row + static_cast<size_t>(dstX1) * 4U,
                            0,
                            static_cast<size_t>(w - dstX1) * 4U);
                }
            }
        }
    }

    if (!sameBitmap) AndroidBitmap_unlockPixels(env, dstBitmap);
    AndroidBitmap_unlockPixels(env, srcBitmap);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeCopyBitmapRegion(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jobject dstBitmap,
        jint rectX,
        jint rectY,
        jint rectW,
        jint rectH) {
    if (env->IsSameObject(srcBitmap, dstBitmap) == JNI_TRUE) {
        return JNI_TRUE;
    }
    AndroidBitmapInfo srcInfo{};
    AndroidBitmapInfo dstInfo{};
    void *srcPixels = nullptr;
    void *dstPixels = nullptr;
    if (!lockReadableRgbaBitmap(env, srcBitmap, &srcInfo, &srcPixels)) {
        return JNI_FALSE;
    }
    if (!lockReadableRgbaBitmap(env, dstBitmap, &dstInfo, &dstPixels)) {
        AndroidBitmap_unlockPixels(env, srcBitmap);
        return JNI_FALSE;
    }

    const int w = static_cast<int>(srcInfo.width);
    const int h = static_cast<int>(srcInfo.height);
    if (static_cast<int>(dstInfo.width) != w || static_cast<int>(dstInfo.height) != h) {
        AndroidBitmap_unlockPixels(env, dstBitmap);
        AndroidBitmap_unlockPixels(env, srcBitmap);
        return JNI_FALSE;
    }

    const int x0 = std::clamp(static_cast<int>(rectX), 0, w);
    const int y0 = std::clamp(static_cast<int>(rectY), 0, h);
    const int x1 = std::clamp(static_cast<int>(rectX) + static_cast<int>(rectW), x0, w);
    const int y1 = std::clamp(static_cast<int>(rectY) + static_cast<int>(rectH), y0, h);
    if (x0 < x1 && y0 < y1) {
        const size_t rowBytes = static_cast<size_t>(x1 - x0) * 4U;
        const auto *srcBase = static_cast<const uint8_t *>(srcPixels);
        auto *dstBase = static_cast<uint8_t *>(dstPixels);
        for (int y = y0; y < y1; ++y) {
            std::memcpy(
                    dstBase + static_cast<size_t>(y) * dstInfo.stride + static_cast<size_t>(x0) * 4U,
                    srcBase + static_cast<size_t>(y) * srcInfo.stride + static_cast<size_t>(x0) * 4U,
                    rowBytes);
        }
    }

    AndroidBitmap_unlockPixels(env, dstBitmap);
    AndroidBitmap_unlockPixels(env, srcBitmap);
    return JNI_TRUE;
}

} // extern "C"
