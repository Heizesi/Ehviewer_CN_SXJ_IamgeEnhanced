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
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define SR_ANIM_USE_NEON 1
#else
#define SR_ANIM_USE_NEON 0
#endif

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

inline int normalizeAnimDelayMs(AnimFormat fmt, int rawMs) {
    if (fmt == AnimFormat::GIF) {
        return (rawMs <= 10) ? 100 : rawMs;
    }
    return (rawMs <= 0) ? 100 : rawMs;
}

jbyteArray allocByteArraySafe(JNIEnv *env, const uint8_t *src, size_t size) {
    if (env == nullptr || src == nullptr || size == 0 ||
        size > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        return nullptr;
    }
    jbyteArray out = env->NewByteArray(static_cast<jsize>(size));
    if (env->ExceptionCheck() || out == nullptr) {
        env->ExceptionClear();
        LOGE("allocByteArraySafe: NewByteArray(%zu) failed (Java heap OOM)", size);
        return nullptr;
    }
    env->SetByteArrayRegion(
            out,
            0,
            static_cast<jsize>(size),
            reinterpret_cast<const jbyte *>(src));
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return nullptr;
    }
    return out;
}

struct MappedAnimSource {
    std::vector<uint8_t> ownedBytes;
    const uint8_t *viewPtr = nullptr;
    size_t viewSize = 0;
#if defined(_WIN32)
    HANDLE winFile = INVALID_HANDLE_VALUE;
    HANDLE winMapping = nullptr;
    void *winMapBase = nullptr;
#else
    void *mmapBase = nullptr;
    size_t mmapLen = 0;
#endif

    MappedAnimSource() = default;
    MappedAnimSource(const MappedAnimSource &) = delete;
    MappedAnimSource &operator=(const MappedAnimSource &) = delete;

    const uint8_t *data() const { return viewPtr; }
    size_t size() const { return viewSize; }
    bool empty() const { return viewPtr == nullptr || viewSize == 0U; }

    void reset() {
#if defined(_WIN32)
        if (winMapBase != nullptr) {
            UnmapViewOfFile(winMapBase);
            winMapBase = nullptr;
        }
        if (winMapping != nullptr) {
            CloseHandle(winMapping);
            winMapping = nullptr;
        }
        if (winFile != INVALID_HANDLE_VALUE) {
            CloseHandle(winFile);
            winFile = INVALID_HANDLE_VALUE;
        }
#else
        if (mmapBase != nullptr && mmapBase != MAP_FAILED && mmapLen > 0U) {
            munmap(mmapBase, mmapLen);
        }
        mmapBase = nullptr;
        mmapLen = 0U;
#endif
        std::vector<uint8_t>().swap(ownedBytes);
        viewPtr = nullptr;
        viewSize = 0U;
    }

    ~MappedAnimSource() {
        reset();
    }

    bool initFromByteArray(JNIEnv *env, jbyteArray rawBytes) {
        reset();
        if (env == nullptr || rawBytes == nullptr) {
            return false;
        }
        const jsize rawLen = env->GetArrayLength(rawBytes);
        if (rawLen < 12) {
            return false;
        }
        try {
            ownedBytes.resize(static_cast<size_t>(rawLen));
        } catch (const std::bad_alloc &) {
            LOGE("MappedAnimSource: bad_alloc resizing %d bytes", static_cast<int>(rawLen));
            return false;
        }
        env->GetByteArrayRegion(
                rawBytes, 0, rawLen, reinterpret_cast<jbyte *>(ownedBytes.data()));
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            reset();
            return false;
        }
        viewPtr = ownedBytes.data();
        viewSize = ownedBytes.size();
        return true;
    }

#if !defined(_WIN32)
    bool initFromFd(int fd, int64_t offset, int64_t length) {
        reset();
        if (fd < 0 || offset < 0) {
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 12) {
            return false;
        }
        const int64_t fileSize = static_cast<int64_t>(st.st_size);
        if (offset >= fileSize) {
            return false;
        }
        const int64_t availLen = (length > 0 && offset + length <= fileSize)
                ? length
                : (fileSize - offset);
        if (availLen < 12 || static_cast<uint64_t>(availLen) > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / 2U)) {
            return false;
        }
        const long pageSizeLong = sysconf(_SC_PAGESIZE);
        const int64_t pageSize = (pageSizeLong > 0) ? static_cast<int64_t>(pageSizeLong) : 4096LL;
        const int64_t alignedOffset = (offset / pageSize) * pageSize;
        const size_t delta = static_cast<size_t>(offset - alignedOffset);
        const size_t totalMapLen = delta + static_cast<size_t>(availLen);
        void *mapped = mmap(nullptr, totalMapLen, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(alignedOffset));
        if (mapped == MAP_FAILED || mapped == nullptr) {
            LOGW("MappedAnimSource::initFromFd mmap failed len=%zu", totalMapLen);
            return false;
        }
        mmapBase = mapped;
        mmapLen = totalMapLen;
        viewPtr = static_cast<const uint8_t *>(mapped) + delta;
        viewSize = static_cast<size_t>(availLen);
        return true;
    }
#endif

    bool initFromFilePath(const char *path) {
        reset();
        if (path == nullptr || path[0] == '\0') {
            return false;
        }
#if defined(_WIN32)
        HANDLE hf = CreateFileA(
                path,
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                nullptr);
        if (hf == INVALID_HANDLE_VALUE) {
            return false;
        }
        LARGE_INTEGER fsize{};
        if (!GetFileSizeEx(hf, &fsize) || fsize.QuadPart < 12LL) {
            CloseHandle(hf);
            return false;
        }
        HANDLE hmap = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (hmap == nullptr) {
            CloseHandle(hf);
            return false;
        }
        void *base = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
        if (base == nullptr) {
            CloseHandle(hmap);
            CloseHandle(hf);
            return false;
        }
        winFile = hf;
        winMapping = hmap;
        winMapBase = base;
        viewPtr = static_cast<const uint8_t *>(base);
        viewSize = static_cast<size_t>(fsize.QuadPart);
        return true;
#else
        const int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return false;
        }
        const bool ok = initFromFd(fd, 0, -1);
        close(fd);
        return ok;
#endif
    }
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
    MappedAnimSource source{};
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

void compositeRgbaFrameOverWhite(
        const uint8_t *srcRgba,
        uint8_t *dstRgba,
        int width,
        int height,
        bool srcPremultiplied) {
    const size_t pixelCount = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (srcPremultiplied) {
        // WebPAnimDecoder outputs premultiplied MODE_rgbA: out = min(255, src_p + (255 - a)).
        for (size_t i = 0; i < pixelCount; ++i) {
            const uint8_t *s = srcRgba + i * 4U;
            uint8_t *d = dstRgba + i * 4U;
            const uint32_t a = s[3];
            if (a == 255U) {
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
                d[3] = 255U;
            } else if (a == 0U) {
                d[0] = 255U;
                d[1] = 255U;
                d[2] = 255U;
                d[3] = 255U;
            } else {
                const uint32_t addWhite = 255U - a;
                d[0] = static_cast<uint8_t>(std::min<uint32_t>(255U, static_cast<uint32_t>(s[0]) + addWhite));
                d[1] = static_cast<uint8_t>(std::min<uint32_t>(255U, static_cast<uint32_t>(s[1]) + addWhite));
                d[2] = static_cast<uint8_t>(std::min<uint32_t>(255U, static_cast<uint32_t>(s[2]) + addWhite));
                d[3] = 255U;
            }
        }
    } else {
        // GIF canvas stores unpremultiplied RGBA: out = (src * a + 255 * (255 - a) + 127) / 255.
        for (size_t i = 0; i < pixelCount; ++i) {
            const uint8_t *s = srcRgba + i * 4U;
            uint8_t *d = dstRgba + i * 4U;
            const uint32_t a = s[3];
            if (a == 255U) {
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
                d[3] = 255U;
            } else if (a == 0U) {
                d[0] = 255U;
                d[1] = 255U;
                d[2] = 255U;
                d[3] = 255U;
            } else {
                const uint32_t whiteTerm = 255U * (255U - a) + 127U;
                d[0] = static_cast<uint8_t>((static_cast<uint32_t>(s[0]) * a + whiteTerm) / 255U);
                d[1] = static_cast<uint8_t>((static_cast<uint32_t>(s[1]) * a + whiteTerm) / 255U);
                d[2] = static_cast<uint8_t>((static_cast<uint32_t>(s[2]) * a + whiteTerm) / 255U);
                d[3] = 255U;
            }
        }
    }
}

struct AnimDecoderCtx {
    RawAnimStreamState stream{};
    int emittedDistinctFrames = 0;
    bool hasLastEmitted = false;
    bool lastHasAlpha = false;
    std::vector<uint8_t> whiteMattedRgba;
    std::vector<uint8_t> lastEmittedRgba;
};

struct DirectFrameMeta {
    int x0 = 0;
    int y0 = 0;
    int w = 0;
    int h = 0;
    int durationMs = 100;
    bool isFullCanvas = false;
};

struct AnimPlayerCtx {
    RawAnimStreamState stream{};
    WebPDemuxer *directDemux = nullptr;
    std::vector<DirectFrameMeta> directFrames; // 1-based [1..frameCount]
    int directNextFrame = 1;
    int prevDirtyY0 = 0;
    int prevDirtyY1 = 0;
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
    uint64_t statSkipped = 0;
    uint64_t statPublished = 0;
    uint64_t statUploads = 0;
    uint64_t statDirtyRows = 0;
    uint64_t statDecodeUs = 0;
    uint64_t statUploadUs = 0;
    uint64_t statMaxUploadUs = 0;

    ~AnimPlayerCtx() {
        if (directDemux != nullptr) {
            WebPDemuxDelete(directDemux);
            directDemux = nullptr;
        }
    }
};

struct MuxStagingSlot {
    int seq = 0;
    int x0 = 0;
    int y0 = 0;
    int w = 0;
    int h = 0;
    int timestampMs = 0;
    int quality = 90;
    bool hasAlpha = false;
    std::vector<uint32_t> argb;
};

struct PendingMuxFrame {
    bool valid = false;
    WebPMemoryWriter writer{};
    int x0 = 0;
    int y0 = 0;
    int w = 0;
    int h = 0;
    int timestampMs = 0;

    void clear() {
        if (valid) {
            WebPMemoryWriterClear(&writer);
            valid = false;
        }
    }
};

struct AnimEncoderCtx {
    static constexpr int kMaxStagingSlots = 2;
    static constexpr int kNumEncodeWorkers = 2;
    static constexpr size_t kMaxReadyCompressed = 4U;
    static constexpr int kMaxGopFrames = 48;

    int width = 0;
    int height = 0;
    int loopCount = 0;
    int maxActiveSlots = kMaxStagingSlots;
    WebPMux *mux = nullptr;
    FILE *outFile = nullptr;
    uint64_t streamBytesWritten = 0;
    bool streamAnyAlpha = false;

    // Producer-side state (single NPU thread).
    int queuedFrames = 0;
    int framesSinceKeyframe = 0;
    std::vector<uint32_t> firstFramePatch16;
    bool firstPatchHasAlpha = false;

    // Async encode worker synchronization & 2-slot pool.
    std::mutex mtx;
    std::condition_variable cvProducer;
    std::condition_variable cvWorker;
    MuxStagingSlot slots[kMaxStagingSlots];
    bool slotBusy[kMaxStagingSlots] = {false, false};
    std::deque<int> jobQueue;
    bool stopWorker = false;
    bool workerFailed = false;
    std::thread workerThreads[kNumEncodeWorkers];

    // Ordered commit state protected by mtx.
    std::map<int, PendingMuxFrame> readyFrames;
    int nextCommitSeq = 0;
    PendingMuxFrame pendingEncoded{};
    int pushedFrames = 0;
    uint64_t statEncodeWorkerUs = 0;
    uint64_t statEncodeWaitUs = 0;
    uint64_t statRectPixels = 0;
    uint64_t statCanvasPixels = 0;

    void shutdownWorker() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stopWorker = true;
        }
        cvWorker.notify_all();
        for (auto &th : workerThreads) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    ~AnimEncoderCtx() {
        shutdownWorker();
        for (auto &kv : readyFrames) {
            kv.second.clear();
        }
        readyFrames.clear();
        pendingEncoded.clear();
        if (outFile != nullptr) {
            std::fclose(outFile);
            outFile = nullptr;
        }
        if (mux != nullptr) {
            WebPMuxDelete(mux);
            mux = nullptr;
        }
    }
};

bool reopenGifStream(RawAnimStreamState *stream) {
    if (stream == nullptr || stream->source.empty()) {
        return false;
    }
    if (stream->gifFile != nullptr) {
        DGifCloseFile(stream->gifFile);
        stream->gifFile = nullptr;
    }
    stream->gifReader.data = stream->source.data();
    stream->gifReader.size = stream->source.size();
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

bool initRawAnimStreamFromLoadedSource(RawAnimStreamState *outStream) {
    if (outStream == nullptr || outStream->source.size() < 12U) {
        return false;
    }

    if (isGifBytes(outStream->source.data(), outStream->source.size())) {
        outStream->format = AnimFormat::GIF;
        int probedW = 0;
        int probedH = 0;
        int probedFrames = 0;
        int probedLoop = 0;
        bool probedOpaque = false;
        if (!probeGifStreamMetadata(
                outStream->source.data(),
                outStream->source.size(),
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
    } else if (isWebpBytes(outStream->source.data(), outStream->source.size())) {
        outStream->format = AnimFormat::WEBP;
        WebPData webpData{};
        webpData.bytes = outStream->source.data();
        webpData.size = outStream->source.size();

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

bool openRawAnimStream(JNIEnv *env, jbyteArray rawBytes, RawAnimStreamState *outStream) {
    if (rawBytes == nullptr || outStream == nullptr) {
        return false;
    }
    if (!outStream->source.initFromByteArray(env, rawBytes)) {
        return false;
    }
    if (!initRawAnimStreamFromLoadedSource(outStream)) {
        outStream->source.reset();
        return false;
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

        delayMs = normalizeAnimDelayMs(AnimFormat::GIF, gcb.DelayTime * 10);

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
        delayMs = normalizeAnimDelayMs(AnimFormat::WEBP, timestampMs - stream->prevTimestampMs);
        stream->prevTimestampMs = timestampMs;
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
    LOGI("AnimPlayer stats (%s): %dx%d opaque=%d decoded=%llu skipped=%llu published=%llu uploads=%llu "
         "dirtyRows=%llu/%llu avgDecodeUs=%llu avgUploadUs=%llu maxUploadUs=%llu",
         phase,
         ctx->stream.width,
         ctx->stream.height,
         ctx->stream.isOpaque ? 1 : 0,
         static_cast<unsigned long long>(ctx->statDecoded),
         static_cast<unsigned long long>(ctx->statSkipped),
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

struct ScopedBitmapUnlock {
    JNIEnv *env = nullptr;
    jobject bitmap = nullptr;
    bool locked = false;

    ScopedBitmapUnlock() = default;
    ScopedBitmapUnlock(JNIEnv *e, jobject bmp) : env(e), bitmap(bmp), locked(bmp != nullptr) {}
    ScopedBitmapUnlock(const ScopedBitmapUnlock &) = delete;
    ScopedBitmapUnlock &operator=(const ScopedBitmapUnlock &) = delete;

    void unlock() {
        if (locked && env != nullptr && bitmap != nullptr) {
            AndroidBitmap_unlockPixels(env, bitmap);
        }
        locked = false;
    }

    ~ScopedBitmapUnlock() {
        unlock();
    }
};

bool scanAnyTransparentPixelFast(const uint8_t *rgba, int width, int height, uint32_t stride) {
    for (int y = 0; y < height; ++y) {
        const uint8_t *row = rgba + static_cast<size_t>(y) * stride;
        int x = 0;
#if defined(__aarch64__)
        for (; x + 16 <= width; x += 16) {
            const uint8x16x4_t px = vld4q_u8(row + static_cast<size_t>(x) * 4U);
            if (vminvq_u8(px.val[3]) < 255U) {
                return true;
            }
        }
#endif
        for (; x < width; ++x) {
            if (row[static_cast<size_t>(x) * 4U + 3U] < 255U) {
                return true;
            }
        }
    }
    return false;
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

bool swizzleAndroidRgbaRectToTightArgb(
        const uint8_t *srcBase,
        uint32_t srcStride,
        int x0,
        int y0,
        int rw,
        int rh,
        uint32_t *dstArgb) {
    bool anyAlpha = false;
    for (int r = 0; r < rh; ++r) {
        const uint8_t *sRow = srcBase + static_cast<size_t>(y0 + r) * srcStride +
                              static_cast<size_t>(x0) * 4U;
        uint32_t *dRow = dstArgb + static_cast<size_t>(r) * static_cast<size_t>(rw);
        int c = 0;
#if defined(__aarch64__)
        for (; c + 16 <= rw; c += 16) {
            const uint8x16x4_t rgba = vld4q_u8(sRow + static_cast<size_t>(c) * 4U);
            if (vminvq_u8(rgba.val[3]) == 255U) {
                uint8x16x4_t bgra;
                bgra.val[0] = rgba.val[2];
                bgra.val[1] = rgba.val[1];
                bgra.val[2] = rgba.val[0];
                bgra.val[3] = rgba.val[3];
                vst4q_u8(reinterpret_cast<uint8_t *>(dRow + c), bgra);
                continue;
            }
            for (int k = 0; k < 16; ++k) {
                const uint8_t *sp = sRow + static_cast<size_t>(c + k) * 4U;
                const uint8_t a = sp[3];
                if (a == 255U) {
                    dRow[c + k] = 0xFF000000U |
                                  (static_cast<uint32_t>(sp[0]) << 16U) |
                                  (static_cast<uint32_t>(sp[1]) << 8U) |
                                  static_cast<uint32_t>(sp[2]);
                } else if (a == 0U) {
                    anyAlpha = true;
                    dRow[c + k] = 0U;
                } else {
                    anyAlpha = true;
                    const uint32_t halfA = static_cast<uint32_t>(a) / 2U;
                    const uint32_t cr = std::min<uint32_t>(
                            255U, (static_cast<uint32_t>(sp[0]) * 255U + halfA) / a);
                    const uint32_t cg = std::min<uint32_t>(
                            255U, (static_cast<uint32_t>(sp[1]) * 255U + halfA) / a);
                    const uint32_t cb = std::min<uint32_t>(
                            255U, (static_cast<uint32_t>(sp[2]) * 255U + halfA) / a);
                    dRow[c + k] = (static_cast<uint32_t>(a) << 24U) | (cr << 16U) | (cg << 8U) | cb;
                }
            }
        }
#endif
        for (; c < rw; ++c) {
            const uint8_t *sp = sRow + static_cast<size_t>(c) * 4U;
            const uint8_t a = sp[3];
            if (a == 255U) {
                dRow[c] = 0xFF000000U |
                          (static_cast<uint32_t>(sp[0]) << 16U) |
                          (static_cast<uint32_t>(sp[1]) << 8U) |
                          static_cast<uint32_t>(sp[2]);
            } else if (a == 0U) {
                anyAlpha = true;
                dRow[c] = 0U;
            } else {
                anyAlpha = true;
                const uint32_t halfA = static_cast<uint32_t>(a) / 2U;
                const uint32_t cr = std::min<uint32_t>(
                        255U, (static_cast<uint32_t>(sp[0]) * 255U + halfA) / a);
                const uint32_t cg = std::min<uint32_t>(
                        255U, (static_cast<uint32_t>(sp[1]) * 255U + halfA) / a);
                const uint32_t cb = std::min<uint32_t>(
                        255U, (static_cast<uint32_t>(sp[2]) * 255U + halfA) / a);
                dRow[c] = (static_cast<uint32_t>(a) << 24U) | (cr << 16U) | (cg << 8U) | cb;
            }
        }
    }
    return anyAlpha;
}

bool encodeTightArgbToMemory(
        uint32_t *argb,
        int rw,
        int rh,
        int quality,
        bool hasAlpha,
        bool isFirstKeyframe,
        WebPMemoryWriter *outWriter) {
    WebPPicture pic{};
    if (!WebPPictureInit(&pic)) {
        return false;
    }
    pic.use_argb = 1;
    pic.width = rw;
    pic.height = rh;
    pic.argb = argb;
    pic.argb_stride = rw;
    WebPMemoryWriterInit(outWriter);
    pic.writer = WebPMemoryWrite;
    pic.custom_ptr = outWriter;

    WebPConfig cfg{};
    if (!WebPConfigInit(&cfg)) {
        WebPMemoryWriterClear(outWriter);
        return false;
    }
    const int64_t area = static_cast<int64_t>(rw) * static_cast<int64_t>(rh);
    int cleanQ = std::clamp(quality, 1, 100);
    if (cleanQ >= 82) {
        if (area >= 12000000LL) {
            cleanQ = std::min(cleanQ, 82);
        } else if (area >= 6000000LL) {
            cleanQ = std::min(cleanQ, 85);
        }
    }
    cfg.quality = static_cast<float>(cleanQ);
    cfg.method = (area >= 2000000LL) ? 0 : ((area > 1000000LL) ? 1 : ((area > 250000LL) ? 2 : 3));
    cfg.sns_strength = 30;
    cfg.filter_strength = (cleanQ >= 88 && area >= 1500000LL) ? 0 : 20;
    cfg.filter_sharpness = 3;
    cfg.partitions = (area >= 500000LL) ? 2 : 0;
    cfg.thread_level = 0;
    cfg.use_sharp_yuv = (isFirstKeyframe && area <= 2200000LL) ? 1 : 0;
    cfg.alpha_compression = hasAlpha ? 1 : 0;
    cfg.alpha_quality = 90;

    const bool ok = WebPValidateConfig(&cfg) && WebPEncode(&cfg, &pic);
    const WebPEncodingError errCode = pic.error_code;
    WebPPictureFree(&pic);
    if (!ok) {
        LOGE("encodeTightArgbToMemory: WebPEncode failed %dx%d err=%d", rw, rh, errCode);
        WebPMemoryWriterClear(outWriter);
        return false;
    }
    return true;
}

inline void writeLE16(uint8_t *dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFU);
    dst[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
}

inline void writeLE24(uint8_t *dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFU);
    dst[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
}

inline void writeLE32(uint8_t *dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFU);
    dst[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    dst[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
    dst[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
}

inline uint32_t readLE32(const uint8_t *src) {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8U) |
           (static_cast<uint32_t>(src[2]) << 16U) |
           (static_cast<uint32_t>(src[3]) << 24U);
}

bool writeStreamWebpHeader(
        FILE *fp,
        int width,
        int height,
        int loopCount,
        uint64_t totalFileBytes,
        bool hasAlpha) {
    if (fp == nullptr || width <= 0 || height <= 0) {
        return false;
    }
    uint8_t hdr[44];
    const uint32_t riffPayload = (totalFileBytes >= 8ULL)
            ? static_cast<uint32_t>(totalFileBytes - 8ULL)
            : 36U;
    const uint32_t vp8xFlags = ANIMATION_FLAG | (hasAlpha ? ALPHA_FLAG : 0U);
    std::memcpy(hdr + 0, "RIFF", 4);
    writeLE32(hdr + 4, riffPayload);
    std::memcpy(hdr + 8, "WEBP", 4);
    std::memcpy(hdr + 12, "VP8X", 4);
    writeLE32(hdr + 16, 10U);
    writeLE32(hdr + 20, vp8xFlags);
    writeLE24(hdr + 24, static_cast<uint32_t>(width - 1));
    writeLE24(hdr + 27, static_cast<uint32_t>(height - 1));
    std::memcpy(hdr + 30, "ANIM", 4);
    writeLE32(hdr + 34, 6U);
    writeLE32(hdr + 38, 0U);
    writeLE16(hdr + 42, static_cast<uint16_t>(std::clamp(loopCount, 0, 65535)));
    return std::fwrite(hdr, 1U, sizeof(hdr), fp) == sizeof(hdr);
}

bool writeStreamAnmfChunk(
        FILE *fp,
        const uint8_t *webpBytes,
        size_t webpSize,
        int x0,
        int y0,
        int rw,
        int rh,
        int durationMs,
        uint64_t *ioTotalBytes,
        bool *ioAnyAlpha) {
    if (fp == nullptr || webpBytes == nullptr || webpSize < 20U ||
        rw <= 0 || rh <= 0 || ioTotalBytes == nullptr || ioAnyAlpha == nullptr ||
        !isWebpBytes(webpBytes, webpSize)) {
        return false;
    }

    const uint8_t *alphChunk = nullptr;
    size_t alphPayload = 0U;
    const uint8_t *imgChunk = nullptr;
    size_t imgPayload = 0U;
    bool frameAlpha = false;

    size_t pos = 12U;
    while (pos + 8U <= webpSize) {
        const uint8_t *ch = webpBytes + pos;
        const uint32_t cLen = readLE32(ch + 4);
        if (static_cast<size_t>(cLen) > webpSize - (pos + 8U)) {
            return false;
        }
        if (std::memcmp(ch, "ALPH", 4) == 0) {
            alphChunk = ch;
            alphPayload = static_cast<size_t>(cLen);
            frameAlpha = true;
        } else if (std::memcmp(ch, "VP8 ", 4) == 0) {
            imgChunk = ch;
            imgPayload = static_cast<size_t>(cLen);
        } else if (std::memcmp(ch, "VP8L", 4) == 0) {
            imgChunk = ch;
            imgPayload = static_cast<size_t>(cLen);
            if (cLen >= 5U && (ch[8U + 4U] & 0x10U) != 0U) {
                frameAlpha = true;
            }
        }
        const size_t step = 8U + static_cast<size_t>(cLen) + (static_cast<size_t>(cLen) & 1U);
        if (step > webpSize - pos) {
            break;
        }
        pos += step;
    }
    if (imgChunk == nullptr) {
        return false;
    }

    const size_t alphDisk = (alphChunk != nullptr) ? (8U + alphPayload + (alphPayload & 1U)) : 0U;
    const size_t imgDisk = 8U + imgPayload + (imgPayload & 1U);
    const uint64_t anmfPayload64 =
            16ULL + static_cast<uint64_t>(alphDisk) + static_cast<uint64_t>(imgDisk);
    const uint64_t anmfDisk64 = 8ULL + anmfPayload64;
    if (*ioTotalBytes + anmfDisk64 > 0xFFFFFFFEULL) {
        LOGE("writeStreamAnmfChunk: RIFF 4GiB container limit exceeded");
        return false;
    }

    uint8_t anmfHdr[24];
    std::memcpy(anmfHdr + 0, "ANMF", 4);
    writeLE32(anmfHdr + 4, static_cast<uint32_t>(anmfPayload64));
    writeLE24(anmfHdr + 8, static_cast<uint32_t>((x0 & ~1) / 2));
    writeLE24(anmfHdr + 11, static_cast<uint32_t>((y0 & ~1) / 2));
    writeLE24(anmfHdr + 14, static_cast<uint32_t>(rw - 1));
    writeLE24(anmfHdr + 17, static_cast<uint32_t>(rh - 1));
    writeLE24(anmfHdr + 20, static_cast<uint32_t>(std::clamp(durationMs, 1, 0x00FFFFFF)));
    anmfHdr[23] = 0x02U; // WEBP_MUX_NO_BLEND | WEBP_MUX_DISPOSE_NONE

    if (std::fwrite(anmfHdr, 1U, sizeof(anmfHdr), fp) != sizeof(anmfHdr)) {
        return false;
    }
    const uint8_t zeroPad = 0U;
    if (alphChunk != nullptr) {
        const size_t rawAlphLen = 8U + alphPayload;
        if (std::fwrite(alphChunk, 1U, rawAlphLen, fp) != rawAlphLen) {
            return false;
        }
        if ((alphPayload & 1U) != 0U && std::fwrite(&zeroPad, 1U, 1U, fp) != 1U) {
            return false;
        }
    }
    const size_t rawImgLen = 8U + imgPayload;
    if (std::fwrite(imgChunk, 1U, rawImgLen, fp) != rawImgLen) {
        return false;
    }
    if ((imgPayload & 1U) != 0U && std::fwrite(&zeroPad, 1U, 1U, fp) != 1U) {
        return false;
    }

    *ioTotalBytes += anmfDisk64;
    if (frameAlpha) {
        *ioAnyAlpha = true;
    }
    return true;
}

int findFreeStagingSlotLocked(const AnimEncoderCtx *ctx) {
    for (int i = 0; i < ctx->maxActiveSlots; ++i) {
        if (!ctx->slotBusy[i]) {
            return i;
        }
    }
    return -1;
}

bool pushPendingMuxFrame(AnimEncoderCtx *ctx, int nextTimestampMs) {
    if (!ctx->pendingEncoded.valid) {
        return true;
    }
    const int dur = std::clamp(nextTimestampMs - ctx->pendingEncoded.timestampMs, 1, 0x00FFFFFF);
    if (ctx->outFile != nullptr) {
        const bool ok = writeStreamAnmfChunk(
                ctx->outFile,
                ctx->pendingEncoded.writer.mem,
                ctx->pendingEncoded.writer.size,
                ctx->pendingEncoded.x0,
                ctx->pendingEncoded.y0,
                ctx->pendingEncoded.w,
                ctx->pendingEncoded.h,
                dur,
                &ctx->streamBytesWritten,
                &ctx->streamAnyAlpha);
        ctx->pendingEncoded.clear();
        if (!ok) {
            LOGE("pushPendingMuxFrame: streaming ANMF file write failed");
            return false;
        }
        ctx->pushedFrames++;
        return true;
    }

    WebPMuxFrameInfo info{};
    info.bitstream.bytes = ctx->pendingEncoded.writer.mem;
    info.bitstream.size = ctx->pendingEncoded.writer.size;
    info.x_offset = ctx->pendingEncoded.x0;
    info.y_offset = ctx->pendingEncoded.y0;
    info.duration = dur;
    info.id = WEBP_CHUNK_ANMF;
    info.dispose_method = WEBP_MUX_DISPOSE_NONE;
    info.blend_method = WEBP_MUX_NO_BLEND;

    const WebPMuxError err = WebPMuxPushFrame(ctx->mux, &info, 1);
    ctx->pendingEncoded.clear();
    if (err != WEBP_MUX_OK) {
        LOGE("pushPendingMuxFrame: WebPMuxPushFrame failed err=%d", static_cast<int>(err));
        return false;
    }
    ctx->pushedFrames++;
    return true;
}

void runMuxEncodeWorkerLoop(AnimEncoderCtx *ctx) {
    for (;;) {
        int slotIdx = -1;
        bool aborted = false;
        {
            std::unique_lock<std::mutex> lock(ctx->mtx);
            ctx->cvWorker.wait(lock, [&] { return !ctx->jobQueue.empty() || ctx->stopWorker; });
            if (ctx->jobQueue.empty()) {
                return;
            }
            slotIdx = ctx->jobQueue.front();
            ctx->jobQueue.pop_front();
            aborted = ctx->workerFailed;
        }

        const auto t0 = std::chrono::steady_clock::now();
        MuxStagingSlot &slot = ctx->slots[slotIdx];
        const int seq = slot.seq;
        const int sx0 = slot.x0;
        const int sy0 = slot.y0;
        const int sw = slot.w;
        const int sh = slot.h;
        const int sts = slot.timestampMs;
        const bool isFirstKey = (seq == 0);

        WebPMemoryWriter writer{};
        bool ok = !aborted;
        if (ok) {
            ok = encodeTightArgbToMemory(
                    slot.argb.data(),
                    sw,
                    sh,
                    slot.quality,
                    slot.hasAlpha,
                    isFirstKey,
                    &writer);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const auto us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());

        {
            std::lock_guard<std::mutex> lock(ctx->mtx);
            ctx->slotBusy[slotIdx] = false;
            ctx->statEncodeWorkerUs += us;
            if (!ok || ctx->workerFailed) {
                if (ok) {
                    WebPMemoryWriterClear(&writer);
                }
                ctx->workerFailed = true;
            } else {
                PendingMuxFrame encoded{};
                encoded.valid = true;
                encoded.writer = writer;
                encoded.x0 = sx0;
                encoded.y0 = sy0;
                encoded.w = sw;
                encoded.h = sh;
                encoded.timestampMs = sts;
                ctx->readyFrames[seq] = encoded;

                while (!ctx->workerFailed) {
                    auto it = ctx->readyFrames.find(ctx->nextCommitSeq);
                    if (it == ctx->readyFrames.end()) {
                        break;
                    }
                    if (!pushPendingMuxFrame(ctx, it->second.timestampMs)) {
                        it->second.clear();
                        ctx->readyFrames.erase(it);
                        ctx->workerFailed = true;
                        break;
                    }
                    ctx->pendingEncoded = it->second;
                    it->second.valid = false;
                    ctx->readyFrames.erase(it);
                    ctx->nextCommitSeq++;
                }
            }
        }
        ctx->cvProducer.notify_all();
    }
}

bool decodeWebpFragmentIntoCanvas(
        const WebPIterator &iter,
        int canvasW,
        int canvasH,
        uint8_t *canvasPtr) {
    const size_t stride = static_cast<size_t>(canvasW) * 4U;
    const size_t canvasBytes = stride * static_cast<size_t>(canvasH);
    const size_t outOffset =
            static_cast<size_t>(iter.y_offset) * stride + static_cast<size_t>(iter.x_offset) * 4U;
    if (outOffset >= canvasBytes) {
        return false;
    }
    WebPDecoderConfig decCfg{};
    if (!WebPInitDecoderConfig(&decCfg)) {
        return false;
    }
    const int64_t fragArea = static_cast<int64_t>(iter.width) * static_cast<int64_t>(iter.height);
    decCfg.options.use_threads = 1;
    if (fragArea >= 1500000LL) {
        decCfg.options.no_fancy_upsampling = 1;
        decCfg.options.bypass_filtering = 1;
    }
    decCfg.output.colorspace = (iter.has_alpha != 0) ? MODE_rgbA : MODE_RGBA;
    decCfg.output.is_external_memory = 1;
    decCfg.output.u.RGBA.rgba = canvasPtr + outOffset;
    decCfg.output.u.RGBA.stride = static_cast<int>(stride);
    decCfg.output.u.RGBA.size = canvasBytes - outOffset;
    const VP8StatusCode status = WebPDecode(iter.fragment.bytes, iter.fragment.size, &decCfg);
    WebPFreeDecBuffer(&decCfg.output);
    return status == VP8_STATUS_OK;
}

bool tryOpenDirectWebpPlayerFromLoadedSource(AnimPlayerCtx *ctx) {
    if (ctx == nullptr || ctx->stream.source.size() < 12U ||
        !isWebpBytes(ctx->stream.source.data(), ctx->stream.source.size())) {
        return false;
    }

    WebPData webpData{ctx->stream.source.data(), ctx->stream.source.size()};
    WebPDemuxer *dmux = WebPDemux(&webpData);
    if (dmux == nullptr) {
        return false;
    }

    const uint32_t w = WebPDemuxGetI(dmux, WEBP_FF_CANVAS_WIDTH);
    const uint32_t h = WebPDemuxGetI(dmux, WEBP_FF_CANVAS_HEIGHT);
    const uint32_t frameCount = WebPDemuxGetI(dmux, WEBP_FF_FRAME_COUNT);
    const uint32_t loopCount = WebPDemuxGetI(dmux, WEBP_FF_LOOP_COUNT);
    const uint32_t flags = WebPDemuxGetI(dmux, WEBP_FF_FORMAT_FLAGS);
    const uint64_t canvasBytes64 = static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 4ULL;
    if (w == 0U || h == 0U || w > 16384U || h > 16384U || frameCount < 2U ||
        canvasBytes64 == 0ULL || canvasBytes64 > 256ULL * 1024ULL * 1024ULL) {
        WebPDemuxDelete(dmux);
        return false;
    }

    // Verify every frame uses DISPOSE_NONE and direct overwrite (NO_BLEND or opaque fragment)
    // and frame 1 covers the full canvas so we can decode straight into buffers[0..1] with
    // zero WebPAnimDecoder intermediate canvases and build a compact per-frame table for PTS skip.
    std::vector<DirectFrameMeta> frameTable(static_cast<size_t>(frameCount) + 1U);
    WebPIterator iter{};
    bool eligible = false;
    if (WebPDemuxGetFrame(dmux, 1, &iter)) {
        eligible = (iter.x_offset == 0 && iter.y_offset == 0 &&
                    static_cast<uint32_t>(iter.width) == w &&
                    static_cast<uint32_t>(iter.height) == h);
        while (eligible) {
            if (iter.dispose_method != WEBP_MUX_DISPOSE_NONE) {
                eligible = false;
                break;
            }
            if (iter.frame_num > 1 && iter.blend_method == WEBP_MUX_BLEND && iter.has_alpha != 0) {
                eligible = false;
                break;
            }
            if (iter.x_offset < 0 || iter.y_offset < 0 ||
                static_cast<uint32_t>(iter.x_offset + iter.width) > w ||
                static_cast<uint32_t>(iter.y_offset + iter.height) > h) {
                eligible = false;
                break;
            }
            if (iter.frame_num >= 1 && static_cast<uint32_t>(iter.frame_num) <= frameCount) {
                DirectFrameMeta meta{};
                meta.x0 = iter.x_offset;
                meta.y0 = iter.y_offset;
                meta.w = iter.width;
                meta.h = iter.height;
                meta.durationMs = normalizeAnimDelayMs(AnimFormat::WEBP, iter.duration);
                meta.isFullCanvas = (iter.x_offset == 0 && iter.y_offset == 0 &&
                                     static_cast<uint32_t>(iter.width) == w &&
                                     static_cast<uint32_t>(iter.height) == h);
                frameTable[static_cast<size_t>(iter.frame_num)] = meta;
            }
            if (!WebPDemuxNextFrame(&iter)) {
                break;
            }
        }
        WebPDemuxReleaseIterator(&iter);
    }

    if (!eligible) {
        WebPDemuxDelete(dmux);
        return false;
    }

    const size_t canvasBytes = static_cast<size_t>(canvasBytes64);
    ctx->buffers[0].resize(canvasBytes);
    ctx->buffers[1].resize(canvasBytes);

    WebPIterator firstIter{};
    if (!WebPDemuxGetFrame(dmux, 1, &firstIter)) {
        WebPDemuxDelete(dmux);
        return false;
    }
    const bool decodedOk = decodeWebpFragmentIntoCanvas(
            firstIter, static_cast<int>(w), static_cast<int>(h), ctx->buffers[0].data());
    const int firstDelay = normalizeAnimDelayMs(AnimFormat::WEBP, firstIter.duration);
    WebPDemuxReleaseIterator(&firstIter);
    if (!decodedOk) {
        WebPDemuxDelete(dmux);
        return false;
    }

    ctx->stream.format = AnimFormat::WEBP;
    ctx->stream.width = static_cast<int>(w);
    ctx->stream.height = static_cast<int>(h);
    ctx->stream.frameCount = static_cast<int>(frameCount);
    ctx->stream.loopCount = static_cast<int>(
            std::min<uint32_t>(loopCount, static_cast<uint32_t>(std::numeric_limits<int>::max())));
    ctx->stream.isOpaque = ((flags & ALPHA_FLAG) == 0U);
    ctx->directDemux = dmux;
    ctx->directFrames = std::move(frameTable);
    ctx->directNextFrame = 2;
    ctx->prevDirtyY0 = 0;
    ctx->prevDirtyY1 = static_cast<int>(h);
    ctx->firstFrameDelayMs = firstDelay;
    ctx->frontIdx = 0;
    ctx->frontSeq = 1ULL;
    ctx->uploadedSeq = 0ULL;
    ctx->pendingDirtyY0 = 0;
    ctx->pendingDirtyY1 = static_cast<int>(h);
    return true;
}

bool finalizeOpenedAnimPlayer(JNIEnv *env, std::unique_ptr<AnimPlayerCtx> *ctxPtr, jintArray outHeader, jlong *outHandle) {
    AnimPlayerCtx *ctx = ctxPtr->get();
    if (!tryOpenDirectWebpPlayerFromLoadedSource(ctx)) {
        if (!initRawAnimStreamFromLoadedSource(&ctx->stream)) {
            return false;
        }
        const int w = ctx->stream.width;
        const int h = ctx->stream.height;
        const size_t canvasBytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4U;
        ctx->buffers[0].resize(canvasBytes);
        ctx->buffers[1].resize(canvasBytes);

        const uint8_t *firstPtr = nullptr;
        int firstDelay = 100;
        if (!decodeRawAnimNextFrame(&ctx->stream, true, &firstPtr, &firstDelay) || firstPtr == nullptr) {
            return false;
        }
        std::memcpy(ctx->buffers[0].data(), firstPtr, canvasBytes);
        ctx->firstFrameDelayMs = firstDelay;
        ctx->frontIdx = 0;
        ctx->frontSeq = 1ULL;
        ctx->uploadedSeq = 0ULL;
        ctx->pendingDirtyY0 = 0;
        ctx->pendingDirtyY1 = h;
    }

    jint header[6] = {
            static_cast<jint>(ctx->stream.width),
            static_cast<jint>(ctx->stream.height),
            static_cast<jint>(ctx->stream.frameCount),
            static_cast<jint>(ctx->stream.loopCount),
            ctx->stream.isOpaque ? 1 : 0,
            static_cast<jint>(ctx->firstFrameDelayMs),
    };
    env->SetIntArrayRegion(outHeader, 0, 6, header);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return false;
    }
    *outHandle = reinterpret_cast<jlong>(ctxPtr->release());
    return true;
}

bool finalizeOpenedAnimDecoder(JNIEnv *env, std::unique_ptr<AnimDecoderCtx> *ctxPtr, jintArray outHeader, jlong *outHandle) {
    AnimDecoderCtx *ctx = ctxPtr->get();
    if (!initRawAnimStreamFromLoadedSource(&ctx->stream)) {
        return false;
    }
    const size_t canvasBytes =
            static_cast<size_t>(ctx->stream.width) * static_cast<size_t>(ctx->stream.height) * 4U;
    ctx->whiteMattedRgba.resize(canvasBytes);
    ctx->lastEmittedRgba.resize(canvasBytes);

    jint header[5] = {
            static_cast<jint>(ctx->stream.width),
            static_cast<jint>(ctx->stream.height),
            static_cast<jint>(ctx->stream.frameCount),
            static_cast<jint>(ctx->stream.loopCount),
            static_cast<jint>(ctx->stream.format == AnimFormat::GIF ? 1 : 2),
    };
    const jsize headerLen = env->GetArrayLength(outHeader);
    const jsize writeLen = headerLen >= 5 ? 5 : 4;
    env->SetIntArrayRegion(outHeader, 0, writeLen, header);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return false;
    }
    *outHandle = reinterpret_cast<jlong>(ctxPtr->release());
    return true;
}

jint prepareNextAnimPlayerFrameInternal(AnimPlayerCtx *ctx, int lagMs) {
    if (ctx == nullptr) {
        return -1;
    }
    if (ctx->hasStaged) {
        return static_cast<jint>(ctx->stagedDelayMs);
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (ctx->directDemux != nullptr) {
        if (ctx->directNextFrame > ctx->stream.frameCount) {
            if (ctx->stream.loopCount > 0 &&
                ctx->stream.completedLoops + 1 >= ctx->stream.loopCount) {
                return -1;
            }
            ctx->stream.completedLoops++;
            ctx->directNextFrame = 1;
        }

        // PTS-synchronized overdue frame skipping: if decode fell behind wall-clock PTS,
        // skip expired frames within the current loop whenever a reachable landing frame
        // completely covers all skipped intermediate rectangles (always true for full-canvas
        // frames and GOP keyframes -> 100% artifact-free real-time catch-up).
        static constexpr int kMaxConsecutiveSkips = 6;
        int skippedDurationMs = 0;
        const int startFrame = ctx->directNextFrame;
        if (lagMs > 0 &&
            startFrame < ctx->stream.frameCount &&
            ctx->directFrames.size() > static_cast<size_t>(ctx->stream.frameCount)) {
            int bestFrame = startFrame;
            int bestSkippedMs = 0;
            int accMs = 0;
            int ux0 = ctx->stream.width;
            int uy0 = ctx->stream.height;
            int ux1 = 0;
            int uy1 = 0;
            const int maxCand = std::min(ctx->stream.frameCount, startFrame + kMaxConsecutiveSkips);
            for (int f = startFrame; f < maxCand; ++f) {
                const DirectFrameMeta &curMeta = ctx->directFrames[static_cast<size_t>(f)];
                if (accMs + curMeta.durationMs > lagMs) {
                    break;
                }
                accMs += curMeta.durationMs;
                ux0 = std::min(ux0, curMeta.x0);
                uy0 = std::min(uy0, curMeta.y0);
                ux1 = std::max(ux1, curMeta.x0 + curMeta.w);
                uy1 = std::max(uy1, curMeta.y0 + curMeta.h);

                const DirectFrameMeta &nextMeta = ctx->directFrames[static_cast<size_t>(f + 1)];
                const bool coversSkipped = nextMeta.isFullCanvas ||
                        (nextMeta.x0 <= ux0 &&
                         nextMeta.y0 <= uy0 &&
                         nextMeta.x0 + nextMeta.w >= ux1 &&
                         nextMeta.y0 + nextMeta.h >= uy1);
                if (coversSkipped) {
                    bestFrame = f + 1;
                    bestSkippedMs = accMs;
                }
            }
            if (bestFrame > startFrame) {
                ctx->statSkipped += static_cast<uint64_t>(bestFrame - startFrame);
                ctx->directNextFrame = bestFrame;
                skippedDurationMs = bestSkippedMs;
            }
        }

        WebPIterator iter{};
        if (!WebPDemuxGetFrame(ctx->directDemux, ctx->directNextFrame, &iter)) {
            return -1;
        }
        const int w = ctx->stream.width;
        const int h = ctx->stream.height;
        const size_t rowBytes = static_cast<size_t>(w) * 4U;
        const int curFront = ctx->frontIdx;
        const int backIdx = curFront ^ 1;
        const bool isFullCanvas =
                (iter.x_offset == 0 && iter.y_offset == 0 && iter.width == w && iter.height == h);
        if (!isFullCanvas && ctx->prevDirtyY0 < ctx->prevDirtyY1) {
            const int cy0 = std::clamp(ctx->prevDirtyY0, 0, h);
            const int cy1 = std::clamp(ctx->prevDirtyY1, cy0, h);
            if (cy0 < cy1) {
                std::memcpy(
                        ctx->buffers[backIdx].data() + static_cast<size_t>(cy0) * rowBytes,
                        ctx->buffers[curFront].data() + static_cast<size_t>(cy0) * rowBytes,
                        static_cast<size_t>(cy1 - cy0) * rowBytes);
            }
        }

        const bool ok = decodeWebpFragmentIntoCanvas(iter, w, h, ctx->buffers[backIdx].data());
        const int delayMs = normalizeAnimDelayMs(AnimFormat::WEBP, iter.duration);
        const int y0 = std::clamp(iter.y_offset, 0, h);
        const int y1 = std::clamp(iter.y_offset + iter.height, y0, h);
        WebPDemuxReleaseIterator(&iter);
        if (!ok) {
            return -1;
        }

        ctx->directNextFrame++;
        ctx->stagedDelayMs = skippedDurationMs + delayMs;
        ctx->stagedDirtyY0 = y0;
        ctx->stagedDirtyY1 = y1;
        ctx->hasStaged = true;

        const auto t1 = std::chrono::steady_clock::now();
        const auto elapsedUs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
        ctx->statDecoded++;
        ctx->statDecodeUs += elapsedUs;
        return static_cast<jint>(ctx->stagedDelayMs);
    }

    const uint8_t *framePtr = nullptr;
    int delayMs = 100;
    if (!decodeRawAnimNextFrame(&ctx->stream, true, &framePtr, &delayMs) || framePtr == nullptr) {
        return -1;
    }
    int skippedDurationMs = 0;
    int skips = 0;
    while (lagMs >= skippedDurationMs + delayMs &&
           skips < 4 &&
           ctx->stream.frameIndex < ctx->stream.frameCount) {
        skippedDurationMs += delayMs;
        const uint8_t *nextPtr = nullptr;
        int nextDelay = 100;
        if (!decodeRawAnimNextFrame(&ctx->stream, false, &nextPtr, &nextDelay) || nextPtr == nullptr) {
            break;
        }
        framePtr = nextPtr;
        delayMs = nextDelay;
        skips++;
        ctx->statSkipped++;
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
    ctx->stagedDelayMs = skippedDurationMs + delayMs;
    ctx->stagedDirtyY0 = y0;
    ctx->stagedDirtyY1 = y1;
    ctx->hasStaged = true;

    const auto t1 = std::chrono::steady_clock::now();
    const auto elapsedUs = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    ctx->statDecoded++;
    ctx->statDecodeUs += elapsedUs;
    return static_cast<jint>(ctx->stagedDelayMs);
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimDecoderOpen(
        JNIEnv *env,
        jclass,
        jbyteArray rawBytes,
        jintArray outHeader) {
    if (rawBytes == nullptr || outHeader == nullptr || env->GetArrayLength(outHeader) < 4) {
        return 0;
    }
    try {
        auto ctx = std::make_unique<AnimDecoderCtx>();
        if (!ctx->stream.source.initFromByteArray(env, rawBytes)) {
            return 0;
        }
        jlong handle = 0;
        return finalizeOpenedAnimDecoder(env, &ctx, outHeader, &handle) ? handle : 0;
    } catch (const std::bad_alloc &) {
        LOGE("nativeAnimDecoderOpen: bad_alloc");
        return 0;
    }
}

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimDecoderOpenFile(
        JNIEnv *env,
        jclass,
        jstring filePath,
        jintArray outHeader) {
    if (filePath == nullptr || outHeader == nullptr || env->GetArrayLength(outHeader) < 4) {
        return 0;
    }
    const char *utf = env->GetStringUTFChars(filePath, nullptr);
    if (utf == nullptr) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return 0;
    }
    std::string pathCopy(utf);
    env->ReleaseStringUTFChars(filePath, utf);
    try {
        auto ctx = std::make_unique<AnimDecoderCtx>();
        if (!ctx->stream.source.initFromFilePath(pathCopy.c_str())) {
            return 0;
        }
        jlong handle = 0;
        return finalizeOpenedAnimDecoder(env, &ctx, outHeader, &handle) ? handle : 0;
    } catch (const std::bad_alloc &) {
        LOGE("nativeAnimDecoderOpenFile: bad_alloc");
        return 0;
    }
}

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimDecoderOpenFd(
        JNIEnv *env,
        jclass,
        jint fd,
        jlong offset,
        jlong length,
        jintArray outHeader) {
#if defined(_WIN32)
    (void) env;
    (void) fd;
    (void) offset;
    (void) length;
    (void) outHeader;
    return 0;
#else
    if (fd < 0 || outHeader == nullptr || env->GetArrayLength(outHeader) < 4) {
        return 0;
    }
    try {
        auto ctx = std::make_unique<AnimDecoderCtx>();
        if (!ctx->stream.source.initFromFd(static_cast<int>(fd), static_cast<int64_t>(offset), static_cast<int64_t>(length))) {
            return 0;
        }
        jlong handle = 0;
        return finalizeOpenedAnimDecoder(env, &ctx, outHeader, &handle) ? handle : 0;
    } catch (const std::bad_alloc &) {
        LOGE("nativeAnimDecoderOpenFd: bad_alloc");
        return 0;
    }
#endif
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
    try {
        if (!decodeRawAnimNextFrame(&ctx->stream, false, &frameRgba, &delayMs) || frameRgba == nullptr) {
            return JNI_FALSE;
        }
    } catch (const std::bad_alloc &) {
        LOGE("nativeAnimDecoderNextFrame: bad_alloc");
        return JNI_FALSE;
    }

    const size_t frameBytes =
            static_cast<size_t>(ctx->stream.width) * static_cast<size_t>(ctx->stream.height) * 4U;
    const uint8_t *mattedPtr = frameRgba;
    if (!ctx->stream.isOpaque) {
        compositeRgbaFrameOverWhite(
                frameRgba,
                ctx->whiteMattedRgba.data(),
                ctx->stream.width,
                ctx->stream.height,
                ctx->stream.format == AnimFormat::WEBP);
        mattedPtr = ctx->whiteMattedRgba.data();
    }

    const bool isLastSourceFrame = (ctx->stream.frameIndex >= ctx->stream.frameCount);
    bool sameAsPrev = false;
    if (ctx->hasLastEmitted && !(ctx->emittedDistinctFrames == 1 && isLastSourceFrame)) {
        sameAsPrev = (std::memcmp(mattedPtr, ctx->lastEmittedRgba.data(), frameBytes) == 0);
    }

    constexpr bool hasAlpha = false;
    if (!sameAsPrev) {
        ctx->emittedDistinctFrames++;
        ctx->hasLastEmitted = true;
        ctx->lastHasAlpha = false;
        std::memcpy(ctx->lastEmittedRgba.data(), mattedPtr, frameBytes);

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
            std::memcpy(dstBase, mattedPtr, frameBytes);
        } else {
            for (int y = 0; y < ctx->stream.height; ++y) {
                std::memcpy(
                        dstBase + static_cast<size_t>(y) * dstInfo.stride,
                        mattedPtr + static_cast<size_t>(y) * srcStride,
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
    if (rawBytes == nullptr || outHeader == nullptr || env->GetArrayLength(outHeader) < 6) {
        return 0;
    }
    try {
        auto ctx = std::make_unique<AnimPlayerCtx>();
        if (!ctx->stream.source.initFromByteArray(env, rawBytes)) {
            return 0;
        }
        jlong handle = 0;
        return finalizeOpenedAnimPlayer(env, &ctx, outHeader, &handle) ? handle : 0;
    } catch (const std::bad_alloc &) {
        LOGE("nativeAnimPlayerOpen: bad_alloc");
        return 0;
    }
}

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimPlayerOpenFile(
        JNIEnv *env,
        jclass,
        jstring filePath,
        jintArray outHeader) {
    if (filePath == nullptr || outHeader == nullptr || env->GetArrayLength(outHeader) < 6) {
        return 0;
    }
    const char *utf = env->GetStringUTFChars(filePath, nullptr);
    if (utf == nullptr) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return 0;
    }
    std::string pathCopy(utf);
    env->ReleaseStringUTFChars(filePath, utf);
    try {
        auto ctx = std::make_unique<AnimPlayerCtx>();
        if (!ctx->stream.source.initFromFilePath(pathCopy.c_str())) {
            return 0;
        }
        jlong handle = 0;
        return finalizeOpenedAnimPlayer(env, &ctx, outHeader, &handle) ? handle : 0;
    } catch (const std::bad_alloc &) {
        LOGE("nativeAnimPlayerOpenFile: bad_alloc");
        return 0;
    }
}

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimPlayerOpenFd(
        JNIEnv *env,
        jclass,
        jint fd,
        jlong offset,
        jlong length,
        jintArray outHeader) {
#if defined(_WIN32)
    (void) env;
    (void) fd;
    (void) offset;
    (void) length;
    (void) outHeader;
    return 0;
#else
    if (fd < 0 || outHeader == nullptr || env->GetArrayLength(outHeader) < 6) {
        return 0;
    }
    try {
        auto ctx = std::make_unique<AnimPlayerCtx>();
        if (!ctx->stream.source.initFromFd(static_cast<int>(fd), static_cast<int64_t>(offset), static_cast<int64_t>(length))) {
            return 0;
        }
        jlong handle = 0;
        return finalizeOpenedAnimPlayer(env, &ctx, outHeader, &handle) ? handle : 0;
    } catch (const std::bad_alloc &) {
        LOGE("nativeAnimPlayerOpenFd: bad_alloc");
        return 0;
    }
#endif
}

JNIEXPORT jint JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimPlayerPrepareNextFrame(
        JNIEnv *,
        jclass,
        jlong handle) {
    if (handle == 0) {
        return -1;
    }
    try {
        return prepareNextAnimPlayerFrameInternal(reinterpret_cast<AnimPlayerCtx *>(handle), 0);
    } catch (const std::bad_alloc &) {
        LOGE("nativeAnimPlayerPrepareNextFrame: bad_alloc");
        return -1;
    }
}

JNIEXPORT jint JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimPlayerPrepareNextFrameWithLag(
        JNIEnv *,
        jclass,
        jlong handle,
        jint lagMs) {
    if (handle == 0) {
        return -1;
    }
    try {
        return prepareNextAnimPlayerFrameInternal(
                reinterpret_cast<AnimPlayerCtx *>(handle),
                std::max(0, static_cast<int>(lagMs)));
    } catch (const std::bad_alloc &) {
        LOGE("nativeAnimPlayerPrepareNextFrameWithLag: bad_alloc");
        return -1;
    }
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
    ctx->prevDirtyY0 = ctx->stagedDirtyY0;
    ctx->prevDirtyY1 = ctx->stagedDirtyY1;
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
            try {
                ctx->tileScratch.assign(tileBytes, 0U);
            } catch (const std::bad_alloc &) {
                LOGE("nativeAnimPlayerUploadGl: bad_alloc %zu", tileBytes);
                return;
            }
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
    WebPMux *mux = WebPMuxNew();
    if (mux == nullptr) {
        return 0;
    }
    if (WebPMuxSetCanvasSize(mux, static_cast<int>(width), static_cast<int>(height)) != WEBP_MUX_OK) {
        WebPMuxDelete(mux);
        return 0;
    }
    WebPMuxAnimParams animParams{};
    animParams.bgcolor = 0U;
    animParams.loop_count = std::max(0, static_cast<int>(loopCount));
    if (WebPMuxSetAnimationParams(mux, &animParams) != WEBP_MUX_OK) {
        WebPMuxDelete(mux);
        return 0;
    }

    try {
        auto ctx = std::make_unique<AnimEncoderCtx>();
        ctx->width = static_cast<int>(width);
        ctx->height = static_cast<int>(height);
        ctx->loopCount = animParams.loop_count;
        ctx->maxActiveSlots = (static_cast<int64_t>(width) * static_cast<int64_t>(height) >= 8000000LL)
                ? 1
                : AnimEncoderCtx::kMaxStagingSlots;
        ctx->mux = mux;
        for (int i = 0; i < ctx->maxActiveSlots; ++i) {
            ctx->workerThreads[i] = std::thread(runMuxEncodeWorkerLoop, ctx.get());
        }
        return reinterpret_cast<jlong>(ctx.release());
    } catch (...) {
        WebPMuxDelete(mux);
        return 0;
    }
}

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimEncoderOpenFile(
        JNIEnv *env,
        jclass,
        jstring outPath,
        jint width,
        jint height,
        jint loopCount) {
    if (outPath == nullptr || width <= 0 || height <= 0 || width > 16383 || height > 16383) {
        return 0;
    }
    const char *utf = env->GetStringUTFChars(outPath, nullptr);
    if (utf == nullptr) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return 0;
    }
    std::string pathStr(utf);
    env->ReleaseStringUTFChars(outPath, utf);

    FILE *fp = std::fopen(pathStr.c_str(), "wb");
    if (fp == nullptr) {
        LOGE("nativeAnimEncoderOpenFile: fopen failed for %s", pathStr.c_str());
        return 0;
    }
    const int cleanLoops = std::clamp(static_cast<int>(loopCount), 0, 65535);
    if (!writeStreamWebpHeader(fp, static_cast<int>(width), static_cast<int>(height), cleanLoops, 44ULL, false)) {
        std::fclose(fp);
        return 0;
    }

    try {
        auto ctx = std::make_unique<AnimEncoderCtx>();
        ctx->width = static_cast<int>(width);
        ctx->height = static_cast<int>(height);
        ctx->loopCount = cleanLoops;
        ctx->maxActiveSlots = (static_cast<int64_t>(width) * static_cast<int64_t>(height) >= 8000000LL)
                ? 1
                : AnimEncoderCtx::kMaxStagingSlots;
        ctx->outFile = fp;
        ctx->streamBytesWritten = 44ULL;
        ctx->streamAnyAlpha = false;
        for (int i = 0; i < ctx->maxActiveSlots; ++i) {
            ctx->workerThreads[i] = std::thread(runMuxEncodeWorkerLoop, ctx.get());
        }
        return reinterpret_cast<jlong>(ctx.release());
    } catch (...) {
        std::fclose(fp);
        return 0;
    }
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

    const bool isFirstFrame = (ctx->queuedFrames == 0);
    if (!isFirstFrame && (dirtyW <= 0 || dirtyH <= 0)) {
        if (ctx->queuedFrames >= 2) {
            return JNI_TRUE;
        }
        // Hold-frame sentinel when a static dithered source coalesced to 1 frame:
        // emit a tiny top-left patch so WebPMux preserves ANMF/ANIM chunks (num_frames >= 2).
        const int pw = std::min(16, ctx->width);
        const int ph = std::min(16, ctx->height);
        if (ctx->firstFramePatch16.size() != static_cast<size_t>(pw * ph)) {
            return JNI_FALSE;
        }
        int slotIdx = -1;
        {
            const auto wt0 = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lock(ctx->mtx);
            ctx->cvProducer.wait(lock, [&] {
                return ctx->workerFailed ||
                       (findFreeStagingSlotLocked(ctx) >= 0 &&
                        ctx->readyFrames.size() < AnimEncoderCtx::kMaxReadyCompressed);
            });
            const auto wt1 = std::chrono::steady_clock::now();
            ctx->statEncodeWaitUs += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(wt1 - wt0).count());
            if (ctx->workerFailed) {
                return JNI_FALSE;
            }
            slotIdx = findFreeStagingSlotLocked(ctx);
            ctx->slotBusy[slotIdx] = true;
        }
        MuxStagingSlot &slot = ctx->slots[slotIdx];
        slot.seq = ctx->queuedFrames;
        slot.x0 = 0;
        slot.y0 = 0;
        slot.w = pw;
        slot.h = ph;
        slot.timestampMs = static_cast<int>(timestampMs);
        slot.quality = static_cast<int>(quality);
        slot.hasAlpha = ctx->firstPatchHasAlpha;
        try {
            slot.argb = ctx->firstFramePatch16;
        } catch (const std::bad_alloc &) {
            std::lock_guard<std::mutex> lock(ctx->mtx);
            ctx->slotBusy[slotIdx] = false;
            ctx->cvProducer.notify_all();
            return JNI_FALSE;
        }
        {
            std::lock_guard<std::mutex> lock(ctx->mtx);
            ctx->statRectPixels += static_cast<uint64_t>(pw) * static_cast<uint64_t>(ph);
            ctx->statCanvasPixels += static_cast<uint64_t>(ctx->width) * static_cast<uint64_t>(ctx->height);
            ctx->jobQueue.push_back(slotIdx);
        }
        ctx->queuedFrames++;
        ctx->framesSinceKeyframe++;
        ctx->cvWorker.notify_one();
        return JNI_TRUE;
    }

    int x0 = 0;
    int y0 = 0;
    int x1 = ctx->width;
    int y1 = ctx->height;
    if (!isFirstFrame) {
        const int rawX0 = std::max(0, static_cast<int>(dirtyX));
        const int rawY0 = std::max(0, static_cast<int>(dirtyY));
        const int rawX1 = std::min(ctx->width, static_cast<int>(dirtyX) + static_cast<int>(dirtyW));
        const int rawY1 = std::min(ctx->height, static_cast<int>(dirtyY) + static_cast<int>(dirtyH));
        if (rawX0 >= rawX1 || rawY0 >= rawY1) {
            return JNI_TRUE;
        }
        x0 = rawX0 & ~15;
        y0 = rawY0 & ~15;
        x1 = std::min(ctx->width, (rawX1 + 15) & ~15);
        y1 = std::min(ctx->height, (rawY1 + 15) & ~15);
        const int64_t rectArea = static_cast<int64_t>(x1 - x0) * static_cast<int64_t>(y1 - y0);
        const int64_t canvasArea = static_cast<int64_t>(ctx->width) * static_cast<int64_t>(ctx->height);
        if (ctx->framesSinceKeyframe >= AnimEncoderCtx::kMaxGopFrames ||
            rectArea * 100LL >= canvasArea * 85LL) {
            x0 = 0;
            y0 = 0;
            x1 = ctx->width;
            y1 = ctx->height;
            ctx->framesSinceKeyframe = 0;
        } else {
            ctx->framesSinceKeyframe++;
        }
    } else {
        ctx->framesSinceKeyframe = 0;
    }

    const int rw = x1 - x0;
    const int rh = y1 - y0;
    int slotIdx = -1;
    {
        const auto wt0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(ctx->mtx);
        ctx->cvProducer.wait(lock, [&] {
            return ctx->workerFailed ||
                   (findFreeStagingSlotLocked(ctx) >= 0 &&
                    ctx->readyFrames.size() < AnimEncoderCtx::kMaxReadyCompressed);
        });
        const auto wt1 = std::chrono::steady_clock::now();
        ctx->statEncodeWaitUs += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(wt1 - wt0).count());
        if (ctx->workerFailed) {
            return JNI_FALSE;
        }
        slotIdx = findFreeStagingSlotLocked(ctx);
        ctx->slotBusy[slotIdx] = true;
    }

    AndroidBitmapInfo srcInfo{};
    void *srcPixels = nullptr;
    if (!lockReadableRgbaBitmap(env, frameBitmap, &srcInfo, &srcPixels) ||
        static_cast<int>(srcInfo.width) != ctx->width ||
        static_cast<int>(srcInfo.height) != ctx->height) {
        if (srcPixels != nullptr) {
            AndroidBitmap_unlockPixels(env, frameBitmap);
        }
        {
            std::lock_guard<std::mutex> lock(ctx->mtx);
            ctx->slotBusy[slotIdx] = false;
        }
        ctx->cvProducer.notify_all();
        LOGE("animEncoderAddFrameRegion: bitmap mismatch %ux%u vs %dx%d fmt=%d",
             srcInfo.width, srcInfo.height, ctx->width, ctx->height, srcInfo.format);
        return JNI_FALSE;
    }

    MuxStagingSlot &slot = ctx->slots[slotIdx];
    slot.seq = ctx->queuedFrames;
    slot.x0 = x0;
    slot.y0 = y0;
    slot.w = rw;
    slot.h = rh;
    slot.timestampMs = static_cast<int>(timestampMs);
    slot.quality = static_cast<int>(quality);
    try {
        slot.argb.resize(static_cast<size_t>(rw) * static_cast<size_t>(rh));
        if (isFirstFrame) {
            const int pw = std::min(16, ctx->width);
            const int ph = std::min(16, ctx->height);
            ctx->firstFramePatch16.resize(static_cast<size_t>(pw) * static_cast<size_t>(ph));
        }
    } catch (const std::bad_alloc &) {
        AndroidBitmap_unlockPixels(env, frameBitmap);
        {
            std::lock_guard<std::mutex> lock(ctx->mtx);
            ctx->slotBusy[slotIdx] = false;
        }
        ctx->cvProducer.notify_all();
        LOGE("animEncoderAddFrameRegion: bad_alloc staging %dx%d", rw, rh);
        return JNI_FALSE;
    }
    slot.hasAlpha = swizzleAndroidRgbaRectToTightArgb(
            static_cast<const uint8_t *>(srcPixels),
            srcInfo.stride,
            x0,
            y0,
            rw,
            rh,
            slot.argb.data());

    if (isFirstFrame) {
        const int pw = std::min(16, ctx->width);
        const int ph = std::min(16, ctx->height);
        ctx->firstPatchHasAlpha = swizzleAndroidRgbaRectToTightArgb(
                static_cast<const uint8_t *>(srcPixels),
                srcInfo.stride,
                0,
                0,
                pw,
                ph,
                ctx->firstFramePatch16.data());
    }
    AndroidBitmap_unlockPixels(env, frameBitmap);

    {
        std::lock_guard<std::mutex> lock(ctx->mtx);
        ctx->statRectPixels += static_cast<uint64_t>(rw) * static_cast<uint64_t>(rh);
        ctx->statCanvasPixels += static_cast<uint64_t>(ctx->width) * static_cast<uint64_t>(ctx->height);
        ctx->jobQueue.push_back(slotIdx);
    }
    ctx->queuedFrames++;
    ctx->cvWorker.notify_one();
    return JNI_TRUE;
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

JNIEXPORT void JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimEncoderGetStats(
        JNIEnv *env,
        jclass,
        jlong handle,
        jlongArray outStats) {
    if (handle == 0 || outStats == nullptr || env->GetArrayLength(outStats) < 4) {
        return;
    }
    auto *ctx = reinterpret_cast<AnimEncoderCtx *>(handle);
    jlong vals[4] = {0, 0, 0, 0};
    {
        std::lock_guard<std::mutex> lock(ctx->mtx);
        vals[0] = static_cast<jlong>(ctx->statEncodeWorkerUs);
        vals[1] = static_cast<jlong>(ctx->statEncodeWaitUs);
        vals[2] = static_cast<jlong>(ctx->statRectPixels);
        vals[3] = static_cast<jlong>(ctx->statCanvasPixels);
    }
    env->SetLongArrayRegion(outStats, 0, 4, vals);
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
    const auto wt0 = std::chrono::steady_clock::now();
    ctx->shutdownWorker();
    const auto wt1 = std::chrono::steady_clock::now();
    ctx->statEncodeWaitUs += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(wt1 - wt0).count());

    if (ctx->workerFailed || ctx->mux == nullptr) {
        LOGE("animEncoderFinish: async encode worker failed or file-mode encoder");
        return nullptr;
    }
    if (!pushPendingMuxFrame(ctx, static_cast<int>(endTimestampMs))) {
        return nullptr;
    }

    // Free ARGB staging vectors BEFORE assembling WebPMux (-64..128 MB native peak).
    for (int i = 0; i < AnimEncoderCtx::kMaxStagingSlots; ++i) {
        std::vector<uint32_t>().swap(ctx->slots[i].argb);
    }

    WebPData webpData{};
    WebPDataInit(&webpData);
    const WebPMuxError err = WebPMuxAssemble(ctx->mux, &webpData);
    // Free compressed frame list in WebPMux BEFORE allocating Java byte[] (-100+ MB native peak).
    WebPMuxDelete(ctx->mux);
    ctx->mux = nullptr;

    if (err != WEBP_MUX_OK ||
        webpData.bytes == nullptr ||
        webpData.size == 0 ||
        webpData.size > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        LOGE("animEncoderFinish: WebPMuxAssemble failed err=%d size=%zu",
             static_cast<int>(err), webpData.size);
        WebPDataClear(&webpData);
        return nullptr;
    }

    jbyteArray outArr = allocByteArraySafe(env, webpData.bytes, webpData.size);
    WebPDataClear(&webpData);
    return outArr;
}

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeAnimEncoderFinishToFile(
        JNIEnv *,
        jclass,
        jlong handle,
        jint endTimestampMs) {
    if (handle == 0) {
        return -1L;
    }
    auto *ctx = reinterpret_cast<AnimEncoderCtx *>(handle);
    const auto wt0 = std::chrono::steady_clock::now();
    ctx->shutdownWorker();
    const auto wt1 = std::chrono::steady_clock::now();
    ctx->statEncodeWaitUs += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(wt1 - wt0).count());

    for (int i = 0; i < AnimEncoderCtx::kMaxStagingSlots; ++i) {
        std::vector<uint32_t>().swap(ctx->slots[i].argb);
    }

    if (ctx->workerFailed || ctx->outFile == nullptr) {
        LOGE("animEncoderFinishToFile: worker failed or non-file encoder");
        return -1L;
    }
    if (!pushPendingMuxFrame(ctx, static_cast<int>(endTimestampMs)) || ctx->pushedFrames < 2) {
        LOGE("animEncoderFinishToFile: flush failed or pushedFrames=%d < 2", ctx->pushedFrames);
        return -1L;
    }
    if (std::fseek(ctx->outFile, 0L, SEEK_SET) != 0 ||
        !writeStreamWebpHeader(
                ctx->outFile,
                ctx->width,
                ctx->height,
                ctx->loopCount,
                ctx->streamBytesWritten,
                ctx->streamAnyAlpha) ||
        std::fflush(ctx->outFile) != 0) {
        LOGE("animEncoderFinishToFile: header patch/flush failed");
        return -1L;
    }
    std::fclose(ctx->outFile);
    ctx->outFile = nullptr;
    return static_cast<jlong>(ctx->streamBytesWritten);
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
    ScopedBitmapUnlock curGuard(env, curBitmap);
    if (!lockReadableRgbaBitmap(env, refBitmap, &refInfo, &refPixels)) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock refGuard(env, refBitmap);

    const int w = static_cast<int>(curInfo.width);
    const int h = static_cast<int>(curInfo.height);
    if (static_cast<int>(refInfo.width) != w || static_cast<int>(refInfo.height) != h) {
        return JNI_FALSE;
    }

    const int bw = (w + 7) / 8;
    const int bh = (h + 7) / 8;
    const int totalBlocks = bw * bh;
    if (env->GetArrayLength(outDirtyBlocks) < totalBlocks || env->GetArrayLength(outStats) < 6) {
        return JNI_FALSE;
    }
    try {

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

    refGuard.unlock();
    curGuard.unlock();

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
    } catch (const std::bad_alloc &) {
        LOGE("nativeAnalyzeFrameDiff: bad_alloc %dx%d", w, h);
        return JNI_FALSE;
    }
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
    ScopedBitmapUnlock curGuard(env, curBitmap);
    if (!lockReadableRgbaBitmap(env, refBitmap, &refInfo, &refPixels)) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock refGuard(env, refBitmap);

    const int w = static_cast<int>(curInfo.width);
    const int h = static_cast<int>(curInfo.height);
    const int limitShift = std::clamp(static_cast<int>(maxShift), 4, 64);
    if (static_cast<int>(refInfo.width) != w || static_cast<int>(refInfo.height) != h ||
        w <= limitShift * 2 + 16 || h <= limitShift * 2 + 16) {
        refGuard.unlock();
        curGuard.unlock();
        jint zeroOut[4] = {0, 0, 0, 0};
        env->SetIntArrayRegion(outMotion, 0, 4, zeroOut);
        return JNI_TRUE;
    }
    try {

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

    const size_t fullCount = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::vector<uint8_t> curFineY(fullCount), curFineA(fullCount), refFineY(fullCount), refFineA(fullCount);
    for (int y = 0; y < h; ++y) {
        const uint8_t *cRow = curBase + static_cast<size_t>(y) * curStride;
        const uint8_t *rRow = refBase + static_cast<size_t>(y) * refStride;
        const size_t rowOff = static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int x = 0; x < w; ++x) {
            const uint8_t *cp = cRow + static_cast<size_t>(x) * 4U;
            const uint8_t *rp = rRow + static_cast<size_t>(x) * 4U;
            curFineY[rowOff + static_cast<size_t>(x)] = static_cast<uint8_t>(pixelLuma(cp));
            curFineA[rowOff + static_cast<size_t>(x)] = cp[3];
            refFineY[rowOff + static_cast<size_t>(x)] = static_cast<uint8_t>(pixelLuma(rp));
            refFineA[rowOff + static_cast<size_t>(x)] = rp[3];
        }
    }

    auto evalFineSad = [&](int dx, int dy, uint64_t cutoff) -> uint64_t {
        uint64_t sad = 0ULL;
        const int xEnd = w - limitShift;
        const int yEnd = h - limitShift;
        for (int y = limitShift; y < yEnd; y += 2) {
            const size_t cOff = static_cast<size_t>(y) * static_cast<size_t>(w);
            const size_t rOff = static_cast<size_t>(y - dy) * static_cast<size_t>(w);
            for (int x = limitShift; x < xEnd; x += 2) {
                const size_t ci = cOff + static_cast<size_t>(x);
                const size_t ri = rOff + static_cast<size_t>(x - dx);
                sad += static_cast<uint64_t>(
                        std::abs(static_cast<int>(curFineY[ci]) - static_cast<int>(refFineY[ri])) +
                        std::abs(static_cast<int>(curFineA[ci]) - static_cast<int>(refFineA[ri])));
            }
            if (sad > cutoff) {
                return sad;
            }
        }
        return sad;
    };

    const uint64_t zeroSad = evalFineSad(0, 0, std::numeric_limits<uint64_t>::max());
    int bestDx = 0;
    int bestDy = 0;
    uint64_t bestSad = zeroSad;
    const int gridSpan = limitShift * 2 + 1;
    std::vector<uint8_t> visited(static_cast<size_t>(gridSpan * gridSpan), 0U);
    visited[static_cast<size_t>(limitShift * gridSpan + limitShift)] = 1U;

    const int centersX[2] = {best1Cdx * 4, best2Cdx * 4};
    const int centersY[2] = {best1Cdy * 4, best2Cdy * 4};
    for (int cIdx = 0; cIdx < 2; ++cIdx) {
        for (int oy = -3; oy <= 3; ++oy) {
            const int dy = std::clamp(centersY[cIdx] + oy, -limitShift, limitShift);
            for (int ox = -3; ox <= 3; ++ox) {
                const int dx = std::clamp(centersX[cIdx] + ox, -limitShift, limitShift);
                const size_t vIdx = static_cast<size_t>((dy + limitShift) * gridSpan + (dx + limitShift));
                if (visited[vIdx] != 0U) {
                    continue;
                }
                visited[vIdx] = 1U;
                const uint64_t s = evalFineSad(dx, dy, bestSad);
                if (s < bestSad ||
                    (s == bestSad && (std::abs(dx) + std::abs(dy)) < (std::abs(bestDx) + std::abs(bestDy)))) {
                    bestSad = s;
                    bestDx = dx;
                    bestDy = dy;
                }
            }
        }
    }

    refGuard.unlock();
    curGuard.unlock();

    const uint64_t maxJint = static_cast<uint64_t>(std::numeric_limits<jint>::max());
    jint out[4] = {
            static_cast<jint>(bestDx),
            static_cast<jint>(bestDy),
            static_cast<jint>(std::min(zeroSad, maxJint)),
            static_cast<jint>(std::min(bestSad, maxJint)),
    };
    env->SetIntArrayRegion(outMotion, 0, 4, out);
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeEstimateGlobalMotion: bad_alloc %dx%d", w, h);
        return JNI_FALSE;
    }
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

namespace {

inline int median3Int(int a, int b, int c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

bool isSubBlockCleanAtShift(
        const uint8_t *curBase,
        uint32_t curStride,
        const uint8_t *refBase,
        uint32_t refStride,
        const uint8_t *curYPlane,
        int w,
        int x0,
        int y0,
        int x1,
        int y1,
        int dx,
        int dy,
        bool isGif) {
    int minY = 255;
    int maxY = 0;
    for (int y = y0; y < y1; ++y) {
        const uint8_t *yr = curYPlane + static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int x = x0; x < x1; ++x) {
            const int v = yr[x];
            if (v < minY) minY = v;
            if (v > maxY) maxY = v;
        }
    }
    const bool sharpStroke = (dx != 0 || dy != 0) && ((maxY - minY) >= 48);
    const int peakHard = sharpStroke ? (isGif ? 22 : 12) : (isGif ? 28 : 16);
    const int peakSoft = sharpStroke ? (isGif ? 14 : 8) : (isGif ? 18 : 10);
    const float tighten = sharpStroke ? 0.75f : 1.0f;
    const float quadMaxThresh = (isGif ? 9.0f : 5.2f) * tighten;
    const float quadMeanThresh = (isGif ? 3.2f : 1.8f) * tighten;

    int softPeakCount = 0;
    int quadCount = 0;
    float sumQuadDiff = 0.0f;
    float maxQuadDiff = 0.0f;

    for (int qy = y0; qy < y1; qy += 2) {
        const int qy1 = std::min(y1, qy + 2);
        for (int qx = x0; qx < x1; qx += 2) {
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
                        return false;
                    }
                    const int dr = static_cast<int>(cp[0]) - static_cast<int>(rp[0]);
                    const int dg = static_cast<int>(cp[1]) - static_cast<int>(rp[1]);
                    const int db = static_cast<int>(cp[2]) - static_cast<int>(rp[2]);
                    const int pxMax = std::max(std::abs(dr), std::max(std::abs(dg), std::abs(db)));
                    if (pxMax >= peakHard) {
                        return false;
                    }
                    if (pxMax >= peakSoft && ++softPeakCount >= 2) {
                        return false;
                    }
                    sumDR += dr;
                    sumDG += dg;
                    sumDB += db;
                    validCount++;
                }
            }
            if (validCount > 0) {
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

    if (quadCount > 0) {
        const float meanQuad = sumQuadDiff / static_cast<float>(quadCount);
        if (maxQuadDiff >= quadMaxThresh || meanQuad >= quadMeanThresh) {
            return false;
        }
    }
    return true;
}

} // namespace

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeEstimateBlockMotion(
        JNIEnv *env,
        jclass,
        jobject curBitmap,
        jobject refBitmap,
        jint format,
        jint maxShift,
        jbyteArray zeroDiffDirtyBlocks,
        jbyteArray warpChainAges,
        jshortArray outMvX,
        jshortArray outMvY,
        jbyteArray outWarpedMbMask,
        jbyteArray outResidualDirty8x8,
        jintArray outStats) {
    if (zeroDiffDirtyBlocks == nullptr || outMvX == nullptr || outMvY == nullptr ||
        outWarpedMbMask == nullptr || outResidualDirty8x8 == nullptr || outStats == nullptr) {
        return JNI_FALSE;
    }

    AndroidBitmapInfo curInfo{};
    AndroidBitmapInfo refInfo{};
    void *curPixels = nullptr;
    void *refPixels = nullptr;
    if (!lockReadableRgbaBitmap(env, curBitmap, &curInfo, &curPixels)) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock curGuard(env, curBitmap);
    if (!lockReadableRgbaBitmap(env, refBitmap, &refInfo, &refPixels)) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock refGuard(env, refBitmap);

    const int w = static_cast<int>(curInfo.width);
    const int h = static_cast<int>(curInfo.height);
    const int bw = (w + 7) / 8;
    const int bh = (h + 7) / 8;
    const int total8 = bw * bh;
    const int mbW = (w + 15) / 16;
    const int mbH = (h + 15) / 16;
    const int totalMb = mbW * mbH;

    if (static_cast<int>(refInfo.width) != w || static_cast<int>(refInfo.height) != h ||
        env->GetArrayLength(zeroDiffDirtyBlocks) < total8 ||
        env->GetArrayLength(outResidualDirty8x8) < total8 ||
        env->GetArrayLength(outMvX) < totalMb ||
        env->GetArrayLength(outMvY) < totalMb ||
        env->GetArrayLength(outWarpedMbMask) < totalMb ||
        env->GetArrayLength(outStats) < 10) {
        return JNI_FALSE;
    }
    try {
    std::vector<int8_t> zeroDirty(static_cast<size_t>(total8), 0);
    env->GetByteArrayRegion(zeroDiffDirtyBlocks, 0, total8, reinterpret_cast<jbyte *>(zeroDirty.data()));
    std::vector<uint8_t> ages(static_cast<size_t>(totalMb), 0U);
    if (warpChainAges != nullptr && env->GetArrayLength(warpChainAges) >= totalMb) {
        env->GetByteArrayRegion(warpChainAges, 0, totalMb, reinterpret_cast<jbyte *>(ages.data()));
    }
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return JNI_FALSE;
    }

    const int limit = std::clamp(static_cast<int>(maxShift), 4, 48);
    const bool isGif = (format == 1);
    const auto *curBase = static_cast<const uint8_t *>(curPixels);
    const auto *refBase = static_cast<const uint8_t *>(refPixels);
    const uint32_t curStride = curInfo.stride;
    const uint32_t refStride = refInfo.stride;

    const size_t pxCount = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::vector<uint8_t> curY(pxCount), curA(pxCount), refY(pxCount), refA(pxCount);
    for (int y = 0; y < h; ++y) {
        const uint8_t *cRow = curBase + static_cast<size_t>(y) * curStride;
        const uint8_t *rRow = refBase + static_cast<size_t>(y) * refStride;
        const size_t rOff = static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int x = 0; x < w; ++x) {
            const uint8_t *cp = cRow + static_cast<size_t>(x) * 4U;
            const uint8_t *rp = rRow + static_cast<size_t>(x) * 4U;
            curY[rOff + static_cast<size_t>(x)] = static_cast<uint8_t>(pixelLuma(cp));
            curA[rOff + static_cast<size_t>(x)] = cp[3];
            refY[rOff + static_cast<size_t>(x)] = static_cast<uint8_t>(pixelLuma(rp));
            refA[rOff + static_cast<size_t>(x)] = rp[3];
        }
    }

    std::vector<jshort> mvX(static_cast<size_t>(totalMb), 0);
    std::vector<jshort> mvY(static_cast<size_t>(totalMb), 0);
    // 0 = STATIC_CLEAN, 1 = WARP_HIT (mv != 0), 2 = RESIDUAL_DIRTY
    std::vector<int8_t> mbState(static_cast<size_t>(totalMb), 0);
    std::vector<int8_t> resDirty(static_cast<size_t>(total8), 0);

    constexpr int kLdspOffsets[8][2] = {
        {0, -2}, {1, -1}, {2, 0}, {1, 1},
        {0, 2}, {-1, 1}, {-2, 0}, {-1, -1}
    };
    constexpr int kSdspOffsets[4][2] = {
        {0, -1}, {1, 0}, {0, 1}, {-1, 0}
    };
    constexpr uint8_t kMaxWarpChainAge = 12U;

    for (int mby = 0; mby < mbH; ++mby) {
        const int y0 = mby * 16;
        const int y1 = std::min(h, y0 + 16);
        const int mbHPx = y1 - y0;
        for (int mbx = 0; mbx < mbW; ++mbx) {
            const int mbi = mby * mbW + mbx;
            const int x0 = mbx * 16;
            const int x1 = std::min(w, x0 + 16);
            const int mbWPx = x1 - x0;

            bool anySubDirtyAtZero = false;
            for (int sy = 0; sy < 2; ++sy) {
                const int by = mby * 2 + sy;
                if (by >= bh) continue;
                for (int sx = 0; sx < 2; ++sx) {
                    const int bx = mbx * 2 + sx;
                    if (bx >= bw) continue;
                    if (zeroDirty[static_cast<size_t>(by * bw + bx)] != 0) {
                        anySubDirtyAtZero = true;
                    }
                }
            }

            if (!anySubDirtyAtZero) {
                mbState[static_cast<size_t>(mbi)] = 0;
                continue;
            }

            // Force periodic refresh if this block has warped >= 12 consecutive times or sits on a tiny sliver.
            if (ages[static_cast<size_t>(mbi)] >= kMaxWarpChainAge || mbWPx < 8 || mbHPx < 8) {
                mbState[static_cast<size_t>(mbi)] = 2;
                for (int sy = 0; sy < 2; ++sy) {
                    const int by = mby * 2 + sy;
                    if (by >= bh) continue;
                    for (int sx = 0; sx < 2; ++sx) {
                        const int bx = mbx * 2 + sx;
                        if (bx >= bw) continue;
                        resDirty[static_cast<size_t>(by * bw + bx)] =
                                zeroDirty[static_cast<size_t>(by * bw + bx)];
                    }
                }
                continue;
            }

            const int minDx = std::max(-limit, x1 - w);
            const int maxDx = std::min(limit, x0);
            const int minDy = std::max(-limit, y1 - h);
            const int maxDy = std::min(limit, y0);

            auto blockSad = [&](int dx, int dy, uint32_t cutoff) -> uint32_t {
                uint32_t sad = 0U;
                for (int y = y0; y < y1; ++y) {
                    const size_t cOff = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x0);
                    const size_t rOff = static_cast<size_t>(y - dy) * static_cast<size_t>(w) + static_cast<size_t>(x0 - dx);
#if defined(__aarch64__)
                    if (mbWPx == 16) {
                        const uint8x16_t cy = vld1q_u8(curY.data() + cOff);
                        const uint8x16_t ry = vld1q_u8(refY.data() + rOff);
                        const uint8x16_t ca = vld1q_u8(curA.data() + cOff);
                        const uint8x16_t ra = vld1q_u8(refA.data() + rOff);
                        sad += vaddlvq_u8(vabdq_u8(cy, ry)) + vaddlvq_u8(vabdq_u8(ca, ra));
                        if (sad >= cutoff) return sad;
                        continue;
                    }
#endif
                    for (int lx = 0; lx < mbWPx; ++lx) {
                        sad += static_cast<uint32_t>(
                                std::abs(static_cast<int>(curY[cOff + lx]) - static_cast<int>(refY[rOff + lx])) +
                                std::abs(static_cast<int>(curA[cOff + lx]) - static_cast<int>(refA[rOff + lx])));
                    }
                    if (sad >= cutoff) return sad;
                }
                return sad;
            };

            int bestDx = 0;
            int bestDy = 0;
            uint32_t bestSad = blockSad(0, 0, std::numeric_limits<uint32_t>::max());

            auto tryCand = [&](int rawDx, int rawDy) {
                const int dx = std::clamp(rawDx, minDx, maxDx);
                const int dy = std::clamp(rawDy, minDy, maxDy);
                const uint32_t s = blockSad(dx, dy, bestSad);
                if (s < bestSad ||
                    (s == bestSad && (std::abs(dx) + std::abs(dy)) < (std::abs(bestDx) + std::abs(bestDy)))) {
                    bestSad = s;
                    bestDx = dx;
                    bestDy = dy;
                }
            };

            if (mbx > 0) {
                tryCand(mvX[static_cast<size_t>(mbi - 1)], mvY[static_cast<size_t>(mbi - 1)]);
            }
            if (mby > 0) {
                tryCand(mvX[static_cast<size_t>(mbi - mbW)], mvY[static_cast<size_t>(mbi - mbW)]);
                if (mbx > 0) {
                    const int trIdx = (mbx + 1 < mbW) ? (mbi - mbW + 1) : (mbi - mbW);
                    const int medX = median3Int(
                            mvX[static_cast<size_t>(mbi - 1)],
                            mvX[static_cast<size_t>(mbi - mbW)],
                            mvX[static_cast<size_t>(trIdx)]);
                    const int medY = median3Int(
                            mvY[static_cast<size_t>(mbi - 1)],
                            mvY[static_cast<size_t>(mbi - mbW)],
                            mvY[static_cast<size_t>(trIdx)]);
                    tryCand(medX, medY);
                }
            }

            // Logarithmic coarse seed probes (±16, ±8, ±4) prevent trapping in local minima on fine line-art/textures
            constexpr int kCoarseSeeds[16][2] = {
                {8, 0}, {-8, 0}, {0, 8}, {0, -8},
                {8, 8}, {-8, 8}, {8, -8}, {-8, -8},
                {16, 0}, {-16, 0}, {0, 16}, {0, -16},
                {16, 16}, {-16, 16}, {16, -16}, {-16, -16}
            };
            for (const auto &seed : kCoarseSeeds) {
                if (bestSad == 0U) break;
                const int nx = seed[0];
                const int ny = seed[1];
                if (nx < minDx || nx > maxDx || ny < minDy || ny > maxDy) continue;
                tryCand(nx, ny);
            }
            if (bestSad > 0U) {
                const int cx4 = bestDx;
                const int cy4 = bestDy;
                constexpr int kStep4[8][2] = {
                    {4, 0}, {-4, 0}, {0, 4}, {0, -4},
                    {4, 4}, {-4, 4}, {4, -4}, {-4, -4}
                };
                for (const auto &s4 : kStep4) {
                    const int nx = cx4 + s4[0];
                    const int ny = cy4 + s4[1];
                    if (nx < minDx || nx > maxDx || ny < minDy || ny > maxDy) continue;
                    tryCand(nx, ny);
                }
            }

            // Large Diamond Search (up to 8 rounds)
            for (int iter = 0; iter < 8 && bestSad > 0U; ++iter) {
                const int cx = bestDx;
                const int cy = bestDy;
                for (const auto &off : kLdspOffsets) {
                    const int nx = cx + off[0];
                    const int ny = cy + off[1];
                    if (nx < minDx || nx > maxDx || ny < minDy || ny > maxDy) continue;
                    const uint32_t s = blockSad(nx, ny, bestSad);
                    if (s < bestSad) {
                        bestSad = s;
                        bestDx = nx;
                        bestDy = ny;
                    }
                }
                if (bestDx == cx && bestDy == cy) {
                    break;
                }
            }

            // Small Diamond 1-pixel refinement
            if (bestSad > 0U) {
                const int cx = bestDx;
                const int cy = bestDy;
                for (const auto &off : kSdspOffsets) {
                    const int nx = cx + off[0];
                    const int ny = cy + off[1];
                    if (nx < minDx || nx > maxDx || ny < minDy || ny > maxDy) continue;
                    const uint32_t s = blockSad(nx, ny, bestSad);
                    if (s < bestSad) {
                        bestSad = s;
                        bestDx = nx;
                        bestDy = ny;
                    }
                }
            }

            bool warpAccepted = (bestDx != 0 || bestDy != 0);
            if (warpAccepted) {
                for (int sy = 0; sy < 2 && warpAccepted; ++sy) {
                    const int by = mby * 2 + sy;
                    if (by >= bh) continue;
                    const int sy0 = by * 8;
                    const int sy1 = std::min(h, sy0 + 8);
                    for (int sx = 0; sx < 2; ++sx) {
                        const int bx = mbx * 2 + sx;
                        if (bx >= bw) continue;
                        const int sx0 = bx * 8;
                        const int sx1 = std::min(w, sx0 + 8);
                        if (!isSubBlockCleanAtShift(
                                    curBase, curStride, refBase, refStride, curY.data(), w,
                                    sx0, sy0, sx1, sy1, bestDx, bestDy, isGif)) {
                            warpAccepted = false;
                            break;
                        }
                    }
                }
            }

            if (warpAccepted) {
                mvX[static_cast<size_t>(mbi)] = static_cast<jshort>(bestDx);
                mvY[static_cast<size_t>(mbi)] = static_cast<jshort>(bestDy);
                mbState[static_cast<size_t>(mbi)] = 1;
            } else {
                mbState[static_cast<size_t>(mbi)] = 2;
                for (int sy = 0; sy < 2; ++sy) {
                    const int by = mby * 2 + sy;
                    if (by >= bh) continue;
                    for (int sx = 0; sx < 2; ++sx) {
                        const int bx = mbx * 2 + sx;
                        if (bx >= bw) continue;
                        resDirty[static_cast<size_t>(by * bw + bx)] =
                                zeroDirty[static_cast<size_t>(by * bw + bx)];
                    }
                }
            }
        }
    }

    int resCount = 0;
    int minResX = w, minResY = h, maxResX = 0, maxResY = 0;
    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            if (resDirty[static_cast<size_t>(by * bw + bx)] != 0) {
                resCount++;
                minResX = std::min(minResX, bx * 8);
                minResY = std::min(minResY, by * 8);
                maxResX = std::max(maxResX, std::min(w, (bx + 1) * 8));
                maxResY = std::max(maxResY, std::min(h, (by + 1) * 8));
            }
        }
    }

    int nonZeroWarpCount = 0;
    int warpMinX = w, warpMinY = h, warpMaxX = 0, warpMaxY = 0;
    for (int mby = 0; mby < mbH; ++mby) {
        for (int mbx = 0; mbx < mbW; ++mbx) {
            const size_t mbi = static_cast<size_t>(mby * mbW + mbx);
            if (mbState[mbi] == 1) {
                nonZeroWarpCount++;
                warpMinX = std::min(warpMinX, std::max(0, mbx * 16 - 4));
                warpMinY = std::min(warpMinY, std::max(0, mby * 16 - 4));
                warpMaxX = std::max(warpMaxX, std::min(w, (mbx + 1) * 16 + 4));
                warpMaxY = std::max(warpMaxY, std::min(h, (mby + 1) * 16 + 4));
            }
        }
    }

    refGuard.unlock();
    curGuard.unlock();

    env->SetShortArrayRegion(outMvX, 0, totalMb, mvX.data());
    env->SetShortArrayRegion(outMvY, 0, totalMb, mvY.data());
    env->SetByteArrayRegion(
            outWarpedMbMask, 0, totalMb, reinterpret_cast<const jbyte *>(mbState.data()));
    env->SetByteArrayRegion(
            outResidualDirty8x8, 0, total8, reinterpret_cast<const jbyte *>(resDirty.data()));

    jint stats[10] = {
        static_cast<jint>(resCount),
        static_cast<jint>(resCount > 0 ? minResX : 0),
        static_cast<jint>(resCount > 0 ? minResY : 0),
        static_cast<jint>(resCount > 0 ? maxResX : 0),
        static_cast<jint>(resCount > 0 ? maxResY : 0),
        static_cast<jint>(nonZeroWarpCount),
        static_cast<jint>(nonZeroWarpCount > 0 ? warpMinX : 0),
        static_cast<jint>(nonZeroWarpCount > 0 ? warpMinY : 0),
        static_cast<jint>(nonZeroWarpCount > 0 ? warpMaxX : 0),
        static_cast<jint>(nonZeroWarpCount > 0 ? warpMaxY : 0),
    };
    env->SetIntArrayRegion(outStats, 0, 10, stats);
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeEstimateBlockMotion: bad_alloc %dx%d", w, h);
        return JNI_FALSE;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeApplyBlockMotionWarp(
        JNIEnv *env,
        jclass,
        jobject baseAnchorBitmap,
        jobject dstAnchorBitmap,
        jobject baseRefOutBitmap,
        jobject dstRefOutBitmap,
        jint mbW,
        jint mbH,
        jint scale,
        jshortArray mvXArr,
        jshortArray mvYArr,
        jbyteArray warpedMbMaskArr) {
    if (mvXArr == nullptr || mvYArr == nullptr || warpedMbMaskArr == nullptr ||
        mbW <= 0 || mbH <= 0 || scale < 2 || scale > 4) {
        return JNI_FALSE;
    }
    const int totalMb = mbW * mbH;
    if (env->GetArrayLength(mvXArr) < totalMb ||
        env->GetArrayLength(mvYArr) < totalMb ||
        env->GetArrayLength(warpedMbMaskArr) < totalMb) {
        return JNI_FALSE;
    }

    std::vector<jshort> mvX;
    std::vector<jshort> mvY;
    std::vector<int8_t> state;
    try {
        mvX.resize(static_cast<size_t>(totalMb));
        mvY.resize(static_cast<size_t>(totalMb));
        state.resize(static_cast<size_t>(totalMb));
    } catch (const std::bad_alloc &) {
        LOGE("nativeApplyBlockMotionWarp: bad_alloc mv buffers");
        return JNI_FALSE;
    }
    env->GetShortArrayRegion(mvXArr, 0, totalMb, mvX.data());
    env->GetShortArrayRegion(mvYArr, 0, totalMb, mvY.data());
    env->GetByteArrayRegion(warpedMbMaskArr, 0, totalMb, reinterpret_cast<jbyte *>(state.data()));
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return JNI_FALSE;
    }

    // 1) Shift/copy baseAnchor -> dstAnchor in exact lockstep with refOut (zero generation drift).
    {
        const bool sameAnchor = env->IsSameObject(baseAnchorBitmap, dstAnchorBitmap) == JNI_TRUE;
        AndroidBitmapInfo aSrcInfo{}, aDstInfo{};
        void *aSrcPx = nullptr;
        void *aDstPx = nullptr;
        if (!lockReadableRgbaBitmap(env, baseAnchorBitmap, &aSrcInfo, &aSrcPx)) {
            return JNI_FALSE;
        }
        if (!sameAnchor) {
            if (!lockReadableRgbaBitmap(env, dstAnchorBitmap, &aDstInfo, &aDstPx)) {
                AndroidBitmap_unlockPixels(env, baseAnchorBitmap);
                return JNI_FALSE;
            }
        } else {
            aDstInfo = aSrcInfo;
            aDstPx = aSrcPx;
        }

        const int w = static_cast<int>(aSrcInfo.width);
        const int h = static_cast<int>(aSrcInfo.height);
        if (static_cast<int>(aDstInfo.width) != w || static_cast<int>(aDstInfo.height) != h) {
            if (!sameAnchor) AndroidBitmap_unlockPixels(env, dstAnchorBitmap);
            AndroidBitmap_unlockPixels(env, baseAnchorBitmap);
            return JNI_FALSE;
        }

        std::vector<uint8_t> anchorCopy;
        const uint8_t *srcAnchorBase = static_cast<const uint8_t *>(aSrcPx);
        uint32_t srcAnchorStride = aSrcInfo.stride;
        if (sameAnchor) {
            srcAnchorStride = static_cast<uint32_t>(w) * 4U;
            try {
                anchorCopy.resize(static_cast<size_t>(srcAnchorStride) * static_cast<size_t>(h));
            } catch (const std::bad_alloc &) {
                AndroidBitmap_unlockPixels(env, baseAnchorBitmap);
                LOGE("nativeApplyBlockMotionWarp: bad_alloc anchorCopy");
                return JNI_FALSE;
            }
            for (int y = 0; y < h; ++y) {
                std::memcpy(
                        anchorCopy.data() + static_cast<size_t>(y) * srcAnchorStride,
                        static_cast<const uint8_t *>(aSrcPx) + static_cast<size_t>(y) * aSrcInfo.stride,
                        srcAnchorStride);
            }
            srcAnchorBase = anchorCopy.data();
        }

        auto *dstAnchorBase = static_cast<uint8_t *>(aDstPx);
        for (int mby = 0; mby < mbH; ++mby) {
            const int y0 = mby * 16;
            const int y1 = std::min(h, y0 + 16);
            for (int mbx = 0; mbx < mbW; ++mbx) {
                const size_t mbi = static_cast<size_t>(mby * mbW + mbx);
                const int dx = (state[mbi] == 1) ? static_cast<int>(mvX[mbi]) : 0;
                const int dy = (state[mbi] == 1) ? static_cast<int>(mvY[mbi]) : 0;
                const int x0 = mbx * 16;
                const int x1 = std::min(w, x0 + 16);
                const size_t copyBytes = static_cast<size_t>(x1 - x0) * 4U;
                const int sx0 = std::clamp(x0 - dx, 0, w - (x1 - x0));
                for (int y = y0; y < y1; ++y) {
                    const int sy = std::clamp(y - dy, 0, h - 1);
                    std::memcpy(
                            dstAnchorBase + static_cast<size_t>(y) * aDstInfo.stride + static_cast<size_t>(x0) * 4U,
                            srcAnchorBase + static_cast<size_t>(sy) * srcAnchorStride + static_cast<size_t>(sx0) * 4U,
                            copyBytes);
                }
            }
        }

        if (!sameAnchor) AndroidBitmap_unlockPixels(env, dstAnchorBitmap);
        AndroidBitmap_unlockPixels(env, baseAnchorBitmap);
    }

    // 2) Warp baseRefOut -> dstRefOut with OBMC linear feathering across differing-MV boundaries.
    const bool sameRef = env->IsSameObject(baseRefOutBitmap, dstRefOutBitmap) == JNI_TRUE;
    AndroidBitmapInfo rSrcInfo{}, rDstInfo{};
    void *rSrcPx = nullptr;
    void *rDstPx = nullptr;
    if (!lockReadableRgbaBitmap(env, baseRefOutBitmap, &rSrcInfo, &rSrcPx)) {
        return JNI_FALSE;
    }
    if (!sameRef) {
        if (!lockReadableRgbaBitmap(env, dstRefOutBitmap, &rDstInfo, &rDstPx)) {
            AndroidBitmap_unlockPixels(env, baseRefOutBitmap);
            return JNI_FALSE;
        }
    } else {
        rDstInfo = rSrcInfo;
        rDstPx = rSrcPx;
    }

    const int outW = static_cast<int>(rSrcInfo.width);
    const int outH = static_cast<int>(rSrcInfo.height);
    if (static_cast<int>(rDstInfo.width) != outW || static_cast<int>(rDstInfo.height) != outH) {
        if (!sameRef) AndroidBitmap_unlockPixels(env, dstRefOutBitmap);
        AndroidBitmap_unlockPixels(env, baseRefOutBitmap);
        return JNI_FALSE;
    }

    std::vector<uint8_t> refCopy;
    const uint8_t *srcRefBase = static_cast<const uint8_t *>(rSrcPx);
    uint32_t srcRefStride = rSrcInfo.stride;
    if (sameRef) {
        srcRefStride = static_cast<uint32_t>(outW) * 4U;
        try {
            refCopy.resize(static_cast<size_t>(srcRefStride) * static_cast<size_t>(outH));
        } catch (const std::bad_alloc &) {
            AndroidBitmap_unlockPixels(env, baseRefOutBitmap);
            LOGE("nativeApplyBlockMotionWarp: bad_alloc refCopy");
            return JNI_FALSE;
        }
        for (int y = 0; y < outH; ++y) {
            std::memcpy(
                    refCopy.data() + static_cast<size_t>(y) * srcRefStride,
                    static_cast<const uint8_t *>(rSrcPx) + static_cast<size_t>(y) * rSrcInfo.stride,
                    srcRefStride);
        }
        srcRefBase = refCopy.data();
    }

    auto *dstRefBase = static_cast<uint8_t *>(rDstPx);
    const int mbOut = 16 * scale;
    for (int mby = 0; mby < mbH; ++mby) {
        const int oy0 = mby * mbOut;
        const int oy1 = std::min(outH, oy0 + mbOut);
        if (oy0 >= oy1) continue;
        for (int mbx = 0; mbx < mbW; ++mbx) {
            const size_t mbi = static_cast<size_t>(mby * mbW + mbx);
            const int dxOut = ((state[mbi] == 1) ? static_cast<int>(mvX[mbi]) : 0) * scale;
            const int dyOut = ((state[mbi] == 1) ? static_cast<int>(mvY[mbi]) : 0) * scale;
            const int ox0 = mbx * mbOut;
            const int ox1 = std::min(outW, ox0 + mbOut);
            if (ox0 >= ox1) continue;
            const size_t copyBytes = static_cast<size_t>(ox1 - ox0) * 4U;
            const int sox0 = std::clamp(ox0 - dxOut, 0, outW - (ox1 - ox0));
            for (int oy = oy0; oy < oy1; ++oy) {
                const int soy = std::clamp(oy - dyOut, 0, outH - 1);
                std::memcpy(
                        dstRefBase + static_cast<size_t>(oy) * rDstInfo.stride + static_cast<size_t>(ox0) * 4U,
                        srcRefBase + static_cast<size_t>(soy) * srcRefStride + static_cast<size_t>(sox0) * 4U,
                        copyBytes);
            }
        }
    }

    // OBMC feather pass across vertical & horizontal seams with differing motion vectors
    const int fHalf = 2 * scale;
    const int fSpan = 2 * fHalf;
    const float invSpan = 1.0f / static_cast<float>(fSpan);

    for (int mby = 0; mby < mbH; ++mby) {
        const int oy0 = mby * mbOut;
        const int oy1 = std::min(outH, oy0 + mbOut);
        for (int mbx = 1; mbx < mbW; ++mbx) {
            const size_t iL = static_cast<size_t>(mby * mbW + (mbx - 1));
            const size_t iR = static_cast<size_t>(mby * mbW + mbx);
            const int srcDxL = (state[iL] == 1) ? static_cast<int>(mvX[iL]) : 0;
            const int srcDyL = (state[iL] == 1) ? static_cast<int>(mvY[iL]) : 0;
            const int srcDxR = (state[iR] == 1) ? static_cast<int>(mvX[iR]) : 0;
            const int srcDyR = (state[iR] == 1) ? static_cast<int>(mvY[iR]) : 0;
            const int mvJumpX = std::max(std::abs(srcDxL - srcDxR), std::abs(srcDyL - srcDyR));
            // Switching OBMC: feather smooth motion fields (1..3 source px delta); keep crisp block boundary on occlusion cliffs (>3 px).
            if (mvJumpX == 0 || mvJumpX > 3) continue;
            const int dxL = srcDxL * scale;
            const int dyL = srcDyL * scale;
            const int dxR = srcDxR * scale;
            const int dyR = srcDyR * scale;
            const int seamX = mbx * mbOut;
            for (int oy = oy0; oy < oy1; ++oy) {
                const int syL = std::clamp(oy - dyL, 0, outH - 1);
                const int syR = std::clamp(oy - dyR, 0, outH - 1);
                const uint8_t *rL = srcRefBase + static_cast<size_t>(syL) * srcRefStride;
                const uint8_t *rR = srcRefBase + static_cast<size_t>(syR) * srcRefStride;
                uint8_t *dRow = dstRefBase + static_cast<size_t>(oy) * rDstInfo.stride;
                for (int t = 0; t < fSpan; ++t) {
                    const int ox = seamX - fHalf + t;
                    if (ox < 0 || ox >= outW) continue;
                    const int sxL = std::clamp(ox - dxL, 0, outW - 1);
                    const int sxR = std::clamp(ox - dxR, 0, outW - 1);
                    const float wR = (static_cast<float>(t) + 0.5f) * invSpan;
                    const float wL = 1.0f - wR;
                    const uint8_t *pL = rL + static_cast<size_t>(sxL) * 4U;
                    const uint8_t *pR = rR + static_cast<size_t>(sxR) * 4U;
                    uint8_t *dp = dRow + static_cast<size_t>(ox) * 4U;
                    dp[0] = static_cast<uint8_t>(wL * pL[0] + wR * pR[0] + 0.5f);
                    dp[1] = static_cast<uint8_t>(wL * pL[1] + wR * pR[1] + 0.5f);
                    dp[2] = static_cast<uint8_t>(wL * pL[2] + wR * pR[2] + 0.5f);
                    dp[3] = static_cast<uint8_t>(wL * pL[3] + wR * pR[3] + 0.5f);
                }
            }
        }
    }

    for (int mby = 1; mby < mbH; ++mby) {
        const int seamY = mby * mbOut;
        for (int mbx = 0; mbx < mbW; ++mbx) {
            const size_t iT = static_cast<size_t>((mby - 1) * mbW + mbx);
            const size_t iB = static_cast<size_t>(mby * mbW + mbx);
            const int srcDxT = (state[iT] == 1) ? static_cast<int>(mvX[iT]) : 0;
            const int srcDyT = (state[iT] == 1) ? static_cast<int>(mvY[iT]) : 0;
            const int srcDxB = (state[iB] == 1) ? static_cast<int>(mvX[iB]) : 0;
            const int srcDyB = (state[iB] == 1) ? static_cast<int>(mvY[iB]) : 0;
            const int mvJumpY = std::max(std::abs(srcDxT - srcDxB), std::abs(srcDyT - srcDyB));
            if (mvJumpY == 0 || mvJumpY > 3) continue;
            const int dxT = srcDxT * scale;
            const int dyT = srcDyT * scale;
            const int dxB = srcDxB * scale;
            const int dyB = srcDyB * scale;
            const int ox0 = mbx * mbOut;
            const int ox1 = std::min(outW, ox0 + mbOut);
            for (int t = 0; t < fSpan; ++t) {
                const int oy = seamY - fHalf + t;
                if (oy < 0 || oy >= outH) continue;
                const int syT = std::clamp(oy - dyT, 0, outH - 1);
                const int syB = std::clamp(oy - dyB, 0, outH - 1);
                const uint8_t *rT = srcRefBase + static_cast<size_t>(syT) * srcRefStride;
                const uint8_t *rB = srcRefBase + static_cast<size_t>(syB) * srcRefStride;
                uint8_t *dRow = dstRefBase + static_cast<size_t>(oy) * rDstInfo.stride;
                const float wB = (static_cast<float>(t) + 0.5f) * invSpan;
                const float wT = 1.0f - wB;
                for (int ox = ox0; ox < ox1; ++ox) {
                    const int sxT = std::clamp(ox - dxT, 0, outW - 1);
                    const int sxB = std::clamp(ox - dxB, 0, outW - 1);
                    const uint8_t *pT = rT + static_cast<size_t>(sxT) * 4U;
                    const uint8_t *pB = rB + static_cast<size_t>(sxB) * 4U;
                    uint8_t *dp = dRow + static_cast<size_t>(ox) * 4U;
                    dp[0] = static_cast<uint8_t>(wT * pT[0] + wB * pB[0] + 0.5f);
                    dp[1] = static_cast<uint8_t>(wT * pT[1] + wB * pB[1] + 0.5f);
                    dp[2] = static_cast<uint8_t>(wT * pT[2] + wB * pB[2] + 0.5f);
                    dp[3] = static_cast<uint8_t>(wT * pT[3] + wB * pB[3] + 0.5f);
                }
            }
        }
    }

    if (!sameRef) AndroidBitmap_unlockPixels(env, dstRefOutBitmap);
    AndroidBitmap_unlockPixels(env, baseRefOutBitmap);
    return JNI_TRUE;
}

JNIEXPORT jbyteArray JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeEncodeStaticWebp(
        JNIEnv *env,
        jclass,
        jobject bitmap,
        jint quality,
        jint method,
        jint threadLevel) {
    AndroidBitmapInfo info{};
    void *pixels = nullptr;
    if (!lockReadableRgbaBitmap(env, bitmap, &info, &pixels)) {
        return nullptr;
    }
    const int w = static_cast<int>(info.width);
    const int h = static_cast<int>(info.height);
    if (w <= 0 || h <= 0 || w > 16383 || h > 16383) {
        AndroidBitmap_unlockPixels(env, bitmap);
        return nullptr;
    }
    const auto *srcBase = static_cast<const uint8_t *>(pixels);
    const bool hasAlpha = scanAnyTransparentPixelFast(srcBase, w, h, info.stride);

    WebPPicture pic{};
    if (!WebPPictureInit(&pic)) {
        AndroidBitmap_unlockPixels(env, bitmap);
        return nullptr;
    }
    pic.width = w;
    pic.height = h;

    if (!hasAlpha) {
        // Lossy opaque fast path: import RGBA_8888 directly into YUV420 (1.5 B/px)
        // without allocating an intermediate 4 B/px ARGB staging buffer.
        pic.use_argb = 0;
        pic.colorspace = WEBP_YUV420;
        const bool imported = WebPPictureImportRGBX(
                &pic,
                srcBase,
                static_cast<int>(info.stride)) != 0;
        AndroidBitmap_unlockPixels(env, bitmap);
        if (!imported) {
            WebPPictureFree(&pic);
            LOGE("nativeEncodeStaticWebp: WebPPictureImportRGBX failed %dx%d err=%d",
                 w, h, pic.error_code);
            return nullptr;
        }
    } else {
        std::vector<uint32_t> argb;
        try {
            argb.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
        } catch (const std::bad_alloc &) {
            AndroidBitmap_unlockPixels(env, bitmap);
            LOGE("nativeEncodeStaticWebp: bad_alloc %dx%d", w, h);
            return nullptr;
        }
        swizzleAndroidRgbaRectToTightArgb(srcBase, info.stride, 0, 0, w, h, argb.data());
        AndroidBitmap_unlockPixels(env, bitmap);

        pic.use_argb = 1;
        pic.argb = argb.data();
        pic.argb_stride = w;
        // Convert to YUVA and drop the temporary 4 B/px ARGB staging vector before WebPEncode.
        const bool converted = WebPPictureARGBToYUVA(&pic, WEBP_YUV420A) != 0;
        std::vector<uint32_t>().swap(argb);
        pic.argb = nullptr;
        pic.argb_stride = 0;
        if (!converted) {
            WebPPictureFree(&pic);
            LOGE("nativeEncodeStaticWebp: WebPPictureARGBToYUVA failed %dx%d err=%d",
                 w, h, pic.error_code);
            return nullptr;
        }
    }

    WebPMemoryWriter writer{};
    WebPMemoryWriterInit(&writer);
    pic.writer = WebPMemoryWrite;
    pic.custom_ptr = &writer;

    WebPConfig cfg{};
    if (!WebPConfigInit(&cfg)) {
        WebPPictureFree(&pic);
        WebPMemoryWriterClear(&writer);
        return nullptr;
    }
    const int64_t area = static_cast<int64_t>(w) * static_cast<int64_t>(h);
    cfg.quality = static_cast<float>(std::clamp(static_cast<int>(quality), 1, 100));
    cfg.method = std::clamp(static_cast<int>(method), 0, 4);
    cfg.thread_level = (threadLevel > 0) ? 1 : 0;
    cfg.partitions = (area >= 500000LL) ? 2 : 0;
    cfg.sns_strength = 40;
    cfg.filter_strength = 20;
    cfg.filter_sharpness = 2;
    cfg.alpha_compression = hasAlpha ? 1 : 0;
    cfg.alpha_quality = 92;

    const bool encodedOk = WebPValidateConfig(&cfg) && WebPEncode(&cfg, &pic) && writer.size > 0;
    // Release libwebp internal YUV/YUVA planes BEFORE allocating the Java output byte[].
    WebPPictureFree(&pic);
    if (!encodedOk) {
        WebPMemoryWriterClear(&writer);
        return nullptr;
    }

    jbyteArray out = allocByteArraySafe(env, writer.mem, writer.size);
    WebPMemoryWriterClear(&writer);
    return out;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeIsBitmapOpaque(
        JNIEnv *env,
        jclass,
        jobject bitmap) {
    AndroidBitmapInfo info{};
    void *pixels = nullptr;
    if (!lockReadableRgbaBitmap(env, bitmap, &info, &pixels)) {
        return JNI_FALSE;
    }
    const int w = static_cast<int>(info.width);
    const int h = static_cast<int>(info.height);
    const bool hasAlpha = (w > 0 && h > 0)
            ? scanAnyTransparentPixelFast(static_cast<const uint8_t *>(pixels), w, h, info.stride)
            : true;
    AndroidBitmap_unlockPixels(env, bitmap);
    return hasAlpha ? JNI_FALSE : JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeRgbaBitmapToYuv420(
        JNIEnv *env,
        jclass,
        jobject bitmap,
        jint encWidth,
        jint encHeight,
        jobject yBuf,
        jint yRowStride,
        jint yPixelStride,
        jobject uBuf,
        jint uRowStride,
        jint uPixelStride,
        jobject vBuf,
        jint vRowStride,
        jint vPixelStride) {
    if (bitmap == nullptr || yBuf == nullptr || uBuf == nullptr || vBuf == nullptr ||
        encWidth <= 0 || encHeight <= 0 || (encWidth & 1) != 0 || (encHeight & 1) != 0) {
        return JNI_FALSE;
    }

    auto *yPlane = static_cast<uint8_t *>(env->GetDirectBufferAddress(yBuf));
    auto *uPlane = static_cast<uint8_t *>(env->GetDirectBufferAddress(uBuf));
    auto *vPlane = static_cast<uint8_t *>(env->GetDirectBufferAddress(vBuf));
    const jlong yCap = env->GetDirectBufferCapacity(yBuf);
    const jlong uCap = env->GetDirectBufferCapacity(uBuf);
    const jlong vCap = env->GetDirectBufferCapacity(vBuf);
    if (yPlane == nullptr || uPlane == nullptr || vPlane == nullptr ||
        yCap <= 0 || uCap <= 0 || vCap <= 0 ||
        yRowStride <= 0 || uRowStride <= 0 || vRowStride <= 0 ||
        yPixelStride <= 0 || uPixelStride <= 0 || vPixelStride <= 0) {
        return JNI_FALSE;
    }

    const int chromaW = encWidth / 2;
    const int chromaH = encHeight / 2;
    const jlong minYCap = static_cast<jlong>(encHeight - 1) * yRowStride +
                          static_cast<jlong>(encWidth - 1) * yPixelStride + 1LL;
    const jlong minUCap = static_cast<jlong>(chromaH - 1) * uRowStride +
                          static_cast<jlong>(chromaW - 1) * uPixelStride + 1LL;
    const jlong minVCap = static_cast<jlong>(chromaH - 1) * vRowStride +
                          static_cast<jlong>(chromaW - 1) * vPixelStride + 1LL;
    if (yCap < minYCap || uCap < minUCap || vCap < minVCap) {
        return JNI_FALSE;
    }

    AndroidBitmapInfo info{};
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        info.width == 0 || info.height == 0) {
        return JNI_FALSE;
    }
    void *pixels = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        pixels == nullptr) {
        return JNI_FALSE;
    }

    const auto *srcBase = static_cast<const uint8_t *>(pixels);
    const int srcW = static_cast<int>(info.width);
    const int srcH = static_cast<int>(info.height);
    const size_t srcStride = info.stride;

    auto sampleWhiteMattedRgb = [&](int x, int y, int &outR, int &outG, int &outB) {
        const int sx = (x < srcW) ? x : (srcW - 1);
        const int sy = (y < srcH) ? y : (srcH - 1);
        const uint8_t *p = srcBase + static_cast<size_t>(sy) * srcStride + static_cast<size_t>(sx) * 4U;
        const int a = static_cast<int>(p[3]);
        if (a >= 255) {
            outR = p[0];
            outG = p[1];
            outB = p[2];
        } else {
            // Android Bitmap RGBA_8888 pixels are premultiplied.
            const int addWhite = 255 - a;
            outR = std::min(255, static_cast<int>(p[0]) + addWhite);
            outG = std::min(255, static_cast<int>(p[1]) + addWhite);
            outB = std::min(255, static_cast<int>(p[2]) + addWhite);
        }
    };

    // ITU-R BT.709 limited-range (Y in [16..235], Cb/Cr in [16..240]) 2x2 chroma box filter.
    const bool exactDims = (srcW == encWidth && srcH == encHeight);
#if defined(__aarch64__)
    const bool neonStrideOk = exactDims && yPixelStride == 1 &&
            ((uPixelStride == 1 && vPixelStride == 1) ||
             (uPixelStride == 2 && vPixelStride == 2 &&
              (vPlane == uPlane + 1 || uPlane == vPlane + 1)));
    const uint8x8_t vYr = vdup_n_u8(47U);
    const uint8x8_t vYg = vdup_n_u8(157U);
    const uint8x8_t vYb = vdup_n_u8(16U);
    const uint16x8_t v128u = vdupq_n_u16(128U);
    const uint8x16_t v16u8 = vdupq_n_u8(16U);
    const uint8x16_t v235u8 = vdupq_n_u8(235U);
    const int16x8_t v128s = vdupq_n_s16(128);
    const int16x8_t v16s = vdupq_n_s16(16);
    const int16x8_t v240s = vdupq_n_s16(240);
#endif

    for (int cy = 0; cy < chromaH; ++cy) {
        const int y0 = cy * 2;
        const int y1 = y0 + 1;
        uint8_t *yRow0 = yPlane + static_cast<size_t>(y0) * static_cast<size_t>(yRowStride);
        uint8_t *yRow1 = yPlane + static_cast<size_t>(y1) * static_cast<size_t>(yRowStride);
        uint8_t *uRow = uPlane + static_cast<size_t>(cy) * static_cast<size_t>(uRowStride);
        uint8_t *vRow = vPlane + static_cast<size_t>(cy) * static_cast<size_t>(vRowStride);

        int cx = 0;
#if defined(__aarch64__)
        if (neonStrideOk) {
            const uint8_t *sRow0 = srcBase + static_cast<size_t>(y0) * srcStride;
            const uint8_t *sRow1 = srcBase + static_cast<size_t>(y1) * srcStride;
            const bool nv12 = (uPixelStride == 2 && vRow == uRow + 1);
            const bool nv21 = (uPixelStride == 2 && uRow == vRow + 1);
            for (; cx + 8 <= chromaW; cx += 8) {
                const int xBase = cx * 2;
                const uint8x16x4_t p0 = vld4q_u8(sRow0 + static_cast<size_t>(xBase) * 4U);
                const uint8x16x4_t p1 = vld4q_u8(sRow1 + static_cast<size_t>(xBase) * 4U);
                // Only take opaque fast path if all 32 pixels have alpha == 255
                if (vminvq_u8(vminq_u8(p0.val[3], p1.val[3])) != 255U) {
                    for (int k = 0; k < 8; ++k) {
                        const int ckk = cx + k;
                        const int x0 = ckk * 2;
                        const int x1 = x0 + 1;
                        int r00, g00, b00, r10, g10, b10, r01, g01, b01, r11, g11, b11;
                        sampleWhiteMattedRgb(x0, y0, r00, g00, b00);
                        sampleWhiteMattedRgb(x1, y0, r10, g10, b10);
                        sampleWhiteMattedRgb(x0, y1, r01, g01, b01);
                        sampleWhiteMattedRgb(x1, y1, r11, g11, b11);
                        yRow0[x0] = static_cast<uint8_t>(std::clamp(((47 * r00 + 157 * g00 + 16 * b00 + 128) >> 8) + 16, 16, 235));
                        yRow0[x1] = static_cast<uint8_t>(std::clamp(((47 * r10 + 157 * g10 + 16 * b10 + 128) >> 8) + 16, 16, 235));
                        yRow1[x0] = static_cast<uint8_t>(std::clamp(((47 * r01 + 157 * g01 + 16 * b01 + 128) >> 8) + 16, 16, 235));
                        yRow1[x1] = static_cast<uint8_t>(std::clamp(((47 * r11 + 157 * g11 + 16 * b11 + 128) >> 8) + 16, 16, 235));
                        const int rAvg = (r00 + r10 + r01 + r11 + 2) >> 2;
                        const int gAvg = (g00 + g10 + g01 + g11 + 2) >> 2;
                        const int bAvg = (b00 + b10 + b01 + b11 + 2) >> 2;
                        uRow[static_cast<size_t>(ckk) * static_cast<size_t>(uPixelStride)] =
                                static_cast<uint8_t>(std::clamp(((-26 * rAvg - 87 * gAvg + 112 * bAvg + 128) >> 8) + 128, 16, 240));
                        vRow[static_cast<size_t>(ckk) * static_cast<size_t>(vPixelStride)] =
                                static_cast<uint8_t>(std::clamp(((112 * rAvg - 102 * gAvg - 10 * bAvg + 128) >> 8) + 128, 16, 240));
                    }
                    continue;
                }
                // Row 0 Luma (16 pixels)
                uint16x8_t y0Lo = vmlal_u8(v128u, vget_low_u8(p0.val[0]), vYr);
                y0Lo = vmlal_u8(y0Lo, vget_low_u8(p0.val[1]), vYg);
                y0Lo = vmlal_u8(y0Lo, vget_low_u8(p0.val[2]), vYb);
                uint16x8_t y0Hi = vmlal_u8(v128u, vget_high_u8(p0.val[0]), vYr);
                y0Hi = vmlal_u8(y0Hi, vget_high_u8(p0.val[1]), vYg);
                y0Hi = vmlal_u8(y0Hi, vget_high_u8(p0.val[2]), vYb);
                uint8x16_t yOut0 = vminq_u8(vqaddq_u8(vcombine_u8(vshrn_n_u16(y0Lo, 8), vshrn_n_u16(y0Hi, 8)), v16u8), v235u8);
                vst1q_u8(yRow0 + xBase, yOut0);

                // Row 1 Luma (16 pixels)
                uint16x8_t y1Lo = vmlal_u8(v128u, vget_low_u8(p1.val[0]), vYr);
                y1Lo = vmlal_u8(y1Lo, vget_low_u8(p1.val[1]), vYg);
                y1Lo = vmlal_u8(y1Lo, vget_low_u8(p1.val[2]), vYb);
                uint16x8_t y1Hi = vmlal_u8(v128u, vget_high_u8(p1.val[0]), vYr);
                y1Hi = vmlal_u8(y1Hi, vget_high_u8(p1.val[1]), vYg);
                y1Hi = vmlal_u8(y1Hi, vget_high_u8(p1.val[2]), vYb);
                uint8x16_t yOut1 = vminq_u8(vqaddq_u8(vcombine_u8(vshrn_n_u16(y1Lo, 8), vshrn_n_u16(y1Hi, 8)), v16u8), v235u8);
                vst1q_u8(yRow1 + xBase, yOut1);

                // 2x2 Chroma box average (8 chroma pixels)
                int16x8_t rAvg = vreinterpretq_s16_u16(vrshrq_n_u16(vaddq_u16(vpaddlq_u8(p0.val[0]), vpaddlq_u8(p1.val[0])), 2));
                int16x8_t gAvg = vreinterpretq_s16_u16(vrshrq_n_u16(vaddq_u16(vpaddlq_u8(p0.val[1]), vpaddlq_u8(p1.val[1])), 2));
                int16x8_t bAvg = vreinterpretq_s16_u16(vrshrq_n_u16(vaddq_u16(vpaddlq_u8(p0.val[2]), vpaddlq_u8(p1.val[2])), 2));

                // Cb = clamp(((-26*r - 87*g + 112*b + 128) >> 8) + 128, 16, 240)
                int16x8_t cb = vmlaq_n_s16(v128s, bAvg, 112);
                cb = vmlsq_n_s16(cb, rAvg, 26);
                cb = vmlsq_n_s16(cb, gAvg, 87);
                cb = vminq_s16(vmaxq_s16(vaddq_s16(vshrq_n_s16(cb, 8), v128s), v16s), v240s);
                uint8x8_t cb8 = vqmovun_s16(cb);

                // Cr = clamp(((112*r - 102*g - 10*b + 128) >> 8) + 128, 16, 240)
                int16x8_t cr = vmlaq_n_s16(v128s, rAvg, 112);
                cr = vmlsq_n_s16(cr, gAvg, 102);
                cr = vmlsq_n_s16(cr, bAvg, 10);
                cr = vminq_s16(vmaxq_s16(vaddq_s16(vshrq_n_s16(cr, 8), v128s), v16s), v240s);
                uint8x8_t cr8 = vqmovun_s16(cr);

                if (nv12) {
                    uint8x8x2_t uv = {{cb8, cr8}};
                    vst2_u8(uRow + static_cast<size_t>(cx) * 2U, uv);
                } else if (nv21) {
                    uint8x8x2_t vu = {{cr8, cb8}};
                    vst2_u8(vRow + static_cast<size_t>(cx) * 2U, vu);
                } else {
                    vst1_u8(uRow + cx, cb8);
                    vst1_u8(vRow + cx, cr8);
                }
            }
        }
#endif
        for (; cx < chromaW; ++cx) {
            const int x0 = cx * 2;
            const int x1 = x0 + 1;
            int r00, g00, b00;
            int r10, g10, b10;
            int r01, g01, b01;
            int r11, g11, b11;
            sampleWhiteMattedRgb(x0, y0, r00, g00, b00);
            sampleWhiteMattedRgb(x1, y0, r10, g10, b10);
            sampleWhiteMattedRgb(x0, y1, r01, g01, b01);
            sampleWhiteMattedRgb(x1, y1, r11, g11, b11);

            const int luma00 = std::clamp(((47 * r00 + 157 * g00 + 16 * b00 + 128) >> 8) + 16, 16, 235);
            const int luma10 = std::clamp(((47 * r10 + 157 * g10 + 16 * b10 + 128) >> 8) + 16, 16, 235);
            const int luma01 = std::clamp(((47 * r01 + 157 * g01 + 16 * b01 + 128) >> 8) + 16, 16, 235);
            const int luma11 = std::clamp(((47 * r11 + 157 * g11 + 16 * b11 + 128) >> 8) + 16, 16, 235);

            yRow0[static_cast<size_t>(x0) * static_cast<size_t>(yPixelStride)] = static_cast<uint8_t>(luma00);
            yRow0[static_cast<size_t>(x1) * static_cast<size_t>(yPixelStride)] = static_cast<uint8_t>(luma10);
            yRow1[static_cast<size_t>(x0) * static_cast<size_t>(yPixelStride)] = static_cast<uint8_t>(luma01);
            yRow1[static_cast<size_t>(x1) * static_cast<size_t>(yPixelStride)] = static_cast<uint8_t>(luma11);

            const int rAvg = (r00 + r10 + r01 + r11 + 2) >> 2;
            const int gAvg = (g00 + g10 + g01 + g11 + 2) >> 2;
            const int bAvg = (b00 + b10 + b01 + b11 + 2) >> 2;
            const int cb = std::clamp(((-26 * rAvg - 87 * gAvg + 112 * bAvg + 128) >> 8) + 128, 16, 240);
            const int cr = std::clamp(((112 * rAvg - 102 * gAvg - 10 * bAvg + 128) >> 8) + 128, 16, 240);
            uRow[static_cast<size_t>(cx) * static_cast<size_t>(uPixelStride)] = static_cast<uint8_t>(cb);
            vRow[static_cast<size_t>(cx) * static_cast<size_t>(vPixelStride)] = static_cast<uint8_t>(cr);
        }
    }
    AndroidBitmap_unlockPixels(env, bitmap);
    return JNI_TRUE;
}

namespace {

inline uint16_t float32ToFp16Bits(float value) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h = static_cast<__fp16>(value);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(uint16_t));
    return bits;
#else
    uint32_t fbits = 0;
    std::memcpy(&fbits, &value, sizeof(uint32_t));
    const uint32_t sign = (fbits >> 16U) & 0x8000U;
    int32_t exp = static_cast<int32_t>((fbits >> 23U) & 0xFFU) - 127 + 15;
    uint32_t mant = fbits & 0x007FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000U) >> static_cast<uint32_t>(1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000U) >> 13U));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U) | ((mant + 0x00001000U) >> 13U));
#endif
}

inline float fp16BitsToFloat32(uint16_t bits) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(uint16_t));
    return static_cast<float>(h);
#else
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16U;
    const uint32_t exp = (bits >> 10U) & 0x1FU;
    const uint32_t mant = bits & 0x03FFU;
    uint32_t fbits = 0;
    if (exp == 0U) {
        if (mant == 0U) {
            fbits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14 + 127;
            while ((m & 0x0400U) == 0U) {
                m <<= 1U;
                --e;
            }
            m &= 0x03FFU;
            fbits = sign | (static_cast<uint32_t>(e) << 23U) | (m << 13U);
        }
    } else if (exp == 31U) {
        fbits = sign | 0x7F800000U | (mant << 13U);
    } else {
        fbits = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
    }
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(float));
    return out;
#endif
}

inline void sampleBilinearRgb01(
        const uint8_t *base,
        int width,
        int height,
        size_t stride,
        float fx,
        float fy,
        float &outR,
        float &outG,
        float &outB) {
    const float cx = std::clamp(fx, 0.0f, static_cast<float>(width - 1));
    const float cy = std::clamp(fy, 0.0f, static_cast<float>(height - 1));
    const int x0 = static_cast<int>(cx);
    const int y0 = static_cast<int>(cy);
    const int x1 = std::min(x0 + 1, width - 1);
    const int y1 = std::min(y0 + 1, height - 1);
    const float wx = cx - static_cast<float>(x0);
    const float wy = cy - static_cast<float>(y0);
    const float w00 = (1.0f - wx) * (1.0f - wy);
    const float w10 = wx * (1.0f - wy);
    const float w01 = (1.0f - wx) * wy;
    const float w11 = wx * wy;

    const uint8_t *row0 = base + static_cast<size_t>(y0) * stride;
    const uint8_t *row1 = base + static_cast<size_t>(y1) * stride;
    const uint8_t *p00 = row0 + static_cast<size_t>(x0) * 4U;
    const uint8_t *p10 = row0 + static_cast<size_t>(x1) * 4U;
    const uint8_t *p01 = row1 + static_cast<size_t>(x0) * 4U;
    const uint8_t *p11 = row1 + static_cast<size_t>(x1) * 4U;

    constexpr float kInv255 = 1.0f / 255.0f;
    outR = (p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11) * kInv255;
    outG = (p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11) * kInv255;
    outB = (p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11) * kInv255;
}

} // namespace

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativePrepareRifeInput(
        JNIEnv *env,
        jclass,
        jobject img0Bitmap,
        jobject img1Bitmap,
        jint netSize,
        jfloat timestep,
        jobject dstDirectBuf,
        jboolean dstIsFp16) {
    if (img0Bitmap == nullptr || img1Bitmap == nullptr || dstDirectBuf == nullptr || netSize < 32) {
        return JNI_FALSE;
    }
    void *dstRaw = env->GetDirectBufferAddress(dstDirectBuf);
    const jlong dstCap = env->GetDirectBufferCapacity(dstDirectBuf);
    const size_t planePixels = static_cast<size_t>(netSize) * static_cast<size_t>(netSize);
    const size_t elemBytes = (dstIsFp16 == JNI_TRUE) ? sizeof(uint16_t) : sizeof(float);
    if (dstRaw == nullptr || dstCap < static_cast<jlong>(7U * planePixels * elemBytes)) {
        return JNI_FALSE;
    }

    AndroidBitmapInfo info0{};
    AndroidBitmapInfo info1{};
    if (AndroidBitmap_getInfo(env, img0Bitmap, &info0) != ANDROID_BITMAP_RESULT_SUCCESS ||
        AndroidBitmap_getInfo(env, img1Bitmap, &info1) != ANDROID_BITMAP_RESULT_SUCCESS ||
        info0.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        info1.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        info0.width == 0 || info0.height == 0 ||
        info1.width == 0 || info1.height == 0) {
        return JNI_FALSE;
    }

    const bool sameObj = env->IsSameObject(img0Bitmap, img1Bitmap) == JNI_TRUE;
    void *px0 = nullptr;
    void *px1 = nullptr;
    if (AndroidBitmap_lockPixels(env, img0Bitmap, &px0) != ANDROID_BITMAP_RESULT_SUCCESS || px0 == nullptr) {
        return JNI_FALSE;
    }
    if (sameObj) {
        px1 = px0;
    } else if (AndroidBitmap_lockPixels(env, img1Bitmap, &px1) != ANDROID_BITMAP_RESULT_SUCCESS || px1 == nullptr) {
        AndroidBitmap_unlockPixels(env, img0Bitmap);
        return JNI_FALSE;
    }

    const auto *b0 = static_cast<const uint8_t *>(px0);
    const auto *b1 = static_cast<const uint8_t *>(px1);
    const int w0 = static_cast<int>(info0.width);
    const int h0 = static_cast<int>(info0.height);
    const int w1 = static_cast<int>(info1.width);
    const int h1 = static_cast<int>(info1.height);
    const float scaleX0 = static_cast<float>(w0) / static_cast<float>(netSize);
    const float scaleY0 = static_cast<float>(h0) / static_cast<float>(netSize);
    const float scaleX1 = static_cast<float>(w1) / static_cast<float>(netSize);
    const float scaleY1 = static_cast<float>(h1) / static_cast<float>(netSize);
    const float clampedTs = std::clamp(static_cast<float>(timestep), 0.0f, 1.0f);

    if (dstIsFp16 == JNI_TRUE) {
        auto *dst = static_cast<uint16_t *>(dstRaw);
        uint16_t *c0 = dst + 0U * planePixels;
        uint16_t *c1 = dst + 1U * planePixels;
        uint16_t *c2 = dst + 2U * planePixels;
        uint16_t *c3 = dst + 3U * planePixels;
        uint16_t *c4 = dst + 4U * planePixels;
        uint16_t *c5 = dst + 5U * planePixels;
        uint16_t *c6 = dst + 6U * planePixels;
        const uint16_t tsBits = float32ToFp16Bits(clampedTs);

        for (int y = 0; y < netSize; ++y) {
            const float fy0 = (static_cast<float>(y) + 0.5f) * scaleY0 - 0.5f;
            const float fy1 = (static_cast<float>(y) + 0.5f) * scaleY1 - 0.5f;
            const size_t rowOff = static_cast<size_t>(y) * static_cast<size_t>(netSize);
            for (int x = 0; x < netSize; ++x) {
                const float fx0 = (static_cast<float>(x) + 0.5f) * scaleX0 - 0.5f;
                const float fx1 = (static_cast<float>(x) + 0.5f) * scaleX1 - 0.5f;
                float r0, g0, bl0, r1, g1, bl1;
                sampleBilinearRgb01(b0, w0, h0, info0.stride, fx0, fy0, r0, g0, bl0);
                sampleBilinearRgb01(b1, w1, h1, info1.stride, fx1, fy1, r1, g1, bl1);
                const size_t idx = rowOff + static_cast<size_t>(x);
                c0[idx] = float32ToFp16Bits(r0);
                c1[idx] = float32ToFp16Bits(g0);
                c2[idx] = float32ToFp16Bits(bl0);
                c3[idx] = float32ToFp16Bits(r1);
                c4[idx] = float32ToFp16Bits(g1);
                c5[idx] = float32ToFp16Bits(bl1);
                c6[idx] = tsBits;
            }
        }
    } else {
        auto *dst = static_cast<float *>(dstRaw);
        float *c0 = dst + 0U * planePixels;
        float *c1 = dst + 1U * planePixels;
        float *c2 = dst + 2U * planePixels;
        float *c3 = dst + 3U * planePixels;
        float *c4 = dst + 4U * planePixels;
        float *c5 = dst + 5U * planePixels;
        float *c6 = dst + 6U * planePixels;

        for (int y = 0; y < netSize; ++y) {
            const float fy0 = (static_cast<float>(y) + 0.5f) * scaleY0 - 0.5f;
            const float fy1 = (static_cast<float>(y) + 0.5f) * scaleY1 - 0.5f;
            const size_t rowOff = static_cast<size_t>(y) * static_cast<size_t>(netSize);
            for (int x = 0; x < netSize; ++x) {
                const float fx0 = (static_cast<float>(x) + 0.5f) * scaleX0 - 0.5f;
                const float fx1 = (static_cast<float>(x) + 0.5f) * scaleX1 - 0.5f;
                float r0, g0, bl0, r1, g1, bl1;
                sampleBilinearRgb01(b0, w0, h0, info0.stride, fx0, fy0, r0, g0, bl0);
                sampleBilinearRgb01(b1, w1, h1, info1.stride, fx1, fy1, r1, g1, bl1);
                const size_t idx = rowOff + static_cast<size_t>(x);
                c0[idx] = r0;
                c1[idx] = g0;
                c2[idx] = bl0;
                c3[idx] = r1;
                c4[idx] = g1;
                c5[idx] = bl1;
                c6[idx] = clampedTs;
            }
        }
    }

    if (!sameObj) {
        AndroidBitmap_unlockPixels(env, img1Bitmap);
    }
    AndroidBitmap_unlockPixels(env, img0Bitmap);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeUnpackRifeOutput(
        JNIEnv *env,
        jclass,
        jobject srcModelOutBuf,
        jboolean srcIsFp16,
        jint netSize,
        jobject dstFlowRgba16fBuf,
        jobject dstMaskR8Buf,
        jfloatArray outFlowStats) {
    if (srcModelOutBuf == nullptr || dstFlowRgba16fBuf == nullptr || dstMaskR8Buf == nullptr ||
        outFlowStats == nullptr || netSize < 32 || env->GetArrayLength(outFlowStats) < 2) {
        return JNI_FALSE;
    }
    const void *srcRaw = env->GetDirectBufferAddress(srcModelOutBuf);
    auto *dstFlow = static_cast<uint16_t *>(env->GetDirectBufferAddress(dstFlowRgba16fBuf));
    auto *dstMask = static_cast<uint8_t *>(env->GetDirectBufferAddress(dstMaskR8Buf));
    const jlong srcCap = env->GetDirectBufferCapacity(srcModelOutBuf);
    const jlong flowCap = env->GetDirectBufferCapacity(dstFlowRgba16fBuf);
    const jlong maskCap = env->GetDirectBufferCapacity(dstMaskR8Buf);

    const size_t planePixels = static_cast<size_t>(netSize) * static_cast<size_t>(netSize);
    const size_t srcElemBytes = (srcIsFp16 == JNI_TRUE) ? sizeof(uint16_t) : sizeof(float);
    if (srcRaw == nullptr || dstFlow == nullptr || dstMask == nullptr ||
        srcCap < static_cast<jlong>(5U * planePixels * srcElemBytes) ||
        flowCap < static_cast<jlong>(planePixels * 4U * sizeof(uint16_t)) ||
        maskCap < static_cast<jlong>(planePixels)) {
        return JNI_FALSE;
    }

    double sumMag = 0.0;
    float maxMag = 0.0f;

    if (srcIsFp16 == JNI_TRUE) {
        const auto *src = static_cast<const uint16_t *>(srcRaw);
        const uint16_t *du0P = src + 0U * planePixels;
        const uint16_t *dv0P = src + 1U * planePixels;
        const uint16_t *du1P = src + 2U * planePixels;
        const uint16_t *dv1P = src + 3U * planePixels;
        const uint16_t *maskP = src + 4U * planePixels;

        for (size_t i = 0; i < planePixels; ++i) {
            const uint16_t b0 = du0P[i];
            const uint16_t b1 = dv0P[i];
            const uint16_t b2 = du1P[i];
            const uint16_t b3 = dv1P[i];
            dstFlow[i * 4U + 0U] = b0;
            dstFlow[i * 4U + 1U] = b1;
            dstFlow[i * 4U + 2U] = b2;
            dstFlow[i * 4U + 3U] = b3;

            const float m = std::clamp(fp16BitsToFloat32(maskP[i]), 0.0f, 1.0f);
            dstMask[i] = static_cast<uint8_t>(m * 255.0f + 0.5f);

            const float mag0 = std::max(std::fabs(fp16BitsToFloat32(b0)), std::fabs(fp16BitsToFloat32(b1)));
            const float mag1 = std::max(std::fabs(fp16BitsToFloat32(b2)), std::fabs(fp16BitsToFloat32(b3)));
            const float mag = 0.5f * (mag0 + mag1);
            if (std::isfinite(mag)) {
                sumMag += static_cast<double>(mag);
                if (mag > maxMag) maxMag = mag;
            } else {
                return JNI_FALSE;
            }
        }
    } else {
        const auto *src = static_cast<const float *>(srcRaw);
        const float *du0P = src + 0U * planePixels;
        const float *dv0P = src + 1U * planePixels;
        const float *du1P = src + 2U * planePixels;
        const float *dv1P = src + 3U * planePixels;
        const float *maskP = src + 4U * planePixels;

        for (size_t i = 0; i < planePixels; ++i) {
            const float f0 = du0P[i];
            const float f1 = dv0P[i];
            const float f2 = du1P[i];
            const float f3 = dv1P[i];
            if (!std::isfinite(f0) || !std::isfinite(f1) || !std::isfinite(f2) || !std::isfinite(f3)) {
                return JNI_FALSE;
            }
            dstFlow[i * 4U + 0U] = float32ToFp16Bits(f0);
            dstFlow[i * 4U + 1U] = float32ToFp16Bits(f1);
            dstFlow[i * 4U + 2U] = float32ToFp16Bits(f2);
            dstFlow[i * 4U + 3U] = float32ToFp16Bits(f3);

            const float m = std::clamp(maskP[i], 0.0f, 1.0f);
            dstMask[i] = static_cast<uint8_t>(m * 255.0f + 0.5f);

            const float mag = 0.5f * (std::max(std::fabs(f0), std::fabs(f1)) + std::max(std::fabs(f2), std::fabs(f3)));
            sumMag += static_cast<double>(mag);
            if (mag > maxMag) maxMag = mag;
        }
    }

    jfloat stats[2] = {
            static_cast<jfloat>(sumMag / static_cast<double>(planePixels)),
            maxMag,
    };
    env->SetFloatArrayRegion(outFlowStats, 0, 2, stats);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeAnimBridge_nativeWarpBlendHighResBitmaps(
        JNIEnv *env,
        jclass,
        jobject bmp0,
        jobject bmp1,
        jobject flowRgba16fBuf,
        jobject maskR8Buf,
        jint netSize,
        jobject dstBitmap) {
    if (bmp0 == nullptr || bmp1 == nullptr || dstBitmap == nullptr ||
        flowRgba16fBuf == nullptr || maskR8Buf == nullptr || netSize < 32) {
        return JNI_FALSE;
    }
    const auto *flow16 = static_cast<const uint16_t *>(env->GetDirectBufferAddress(flowRgba16fBuf));
    const auto *mask8 = static_cast<const uint8_t *>(env->GetDirectBufferAddress(maskR8Buf));
    const size_t planePixels = static_cast<size_t>(netSize) * static_cast<size_t>(netSize);
    if (flow16 == nullptr || mask8 == nullptr ||
        env->GetDirectBufferCapacity(flowRgba16fBuf) < static_cast<jlong>(planePixels * 4U * sizeof(uint16_t)) ||
        env->GetDirectBufferCapacity(maskR8Buf) < static_cast<jlong>(planePixels)) {
        return JNI_FALSE;
    }

    AndroidBitmapInfo i0{}, i1{}, idst{};
    if (AndroidBitmap_getInfo(env, bmp0, &i0) != ANDROID_BITMAP_RESULT_SUCCESS ||
        AndroidBitmap_getInfo(env, bmp1, &i1) != ANDROID_BITMAP_RESULT_SUCCESS ||
        AndroidBitmap_getInfo(env, dstBitmap, &idst) != ANDROID_BITMAP_RESULT_SUCCESS ||
        i0.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        i1.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        idst.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        i0.width != idst.width || i0.height != idst.height ||
        i1.width != idst.width || i1.height != idst.height ||
        idst.width == 0 || idst.height == 0) {
        return JNI_FALSE;
    }

    void *p0 = nullptr;
    void *p1 = nullptr;
    void *pdst = nullptr;
    if (AndroidBitmap_lockPixels(env, bmp0, &p0) != ANDROID_BITMAP_RESULT_SUCCESS || p0 == nullptr) {
        return JNI_FALSE;
    }
    const bool same01 = env->IsSameObject(bmp0, bmp1) == JNI_TRUE;
    if (same01) {
        p1 = p0;
    } else if (AndroidBitmap_lockPixels(env, bmp1, &p1) != ANDROID_BITMAP_RESULT_SUCCESS || p1 == nullptr) {
        AndroidBitmap_unlockPixels(env, bmp0);
        return JNI_FALSE;
    }
    if (AndroidBitmap_lockPixels(env, dstBitmap, &pdst) != ANDROID_BITMAP_RESULT_SUCCESS || pdst == nullptr) {
        if (!same01) AndroidBitmap_unlockPixels(env, bmp1);
        AndroidBitmap_unlockPixels(env, bmp0);
        return JNI_FALSE;
    }

    const int outW = static_cast<int>(idst.width);
    const int outH = static_cast<int>(idst.height);
    const auto *b0 = static_cast<const uint8_t *>(p0);
    const auto *b1 = static_cast<const uint8_t *>(p1);
    auto *bdst = static_cast<uint8_t *>(pdst);

    // Pre-decode 384x384 FP16 flow to FP32 scratch (~2.3 MiB) once so 4K bilinear upsampling does zero repeated FP16 conversions.
    std::vector<float> flowFp32;
    try {
        flowFp32.resize(planePixels * 4U);
    } catch (const std::bad_alloc &) {
        AndroidBitmap_unlockPixels(env, dstBitmap);
        if (!same01) AndroidBitmap_unlockPixels(env, bmp1);
        AndroidBitmap_unlockPixels(env, bmp0);
        return JNI_FALSE;
    }
    for (size_t i = 0; i < planePixels * 4U; ++i) {
        flowFp32[i] = fp16BitsToFloat32(flow16[i]);
    }

    const float scaleFx = static_cast<float>(netSize) / static_cast<float>(outW);
    const float scaleFy = static_cast<float>(netSize) / static_cast<float>(outH);
    const float outWf = static_cast<float>(outW);
    const float outHf = static_cast<float>(outH);
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int y = 0; y < outH; ++y) {
        const float nfy = std::clamp((static_cast<float>(y) + 0.5f) * scaleFy - 0.5f, 0.0f, static_cast<float>(netSize - 1));
        const int fy0 = static_cast<int>(nfy);
        const int fy1 = std::min(fy0 + 1, netSize - 1);
        const float wy = nfy - static_cast<float>(fy0);
        uint8_t *dstRow = bdst + static_cast<size_t>(y) * idst.stride;

        for (int x = 0; x < outW; ++x) {
            const float nfx = std::clamp((static_cast<float>(x) + 0.5f) * scaleFx - 0.5f, 0.0f, static_cast<float>(netSize - 1));
            const int fx0 = static_cast<int>(nfx);
            const int fx1 = std::min(fx0 + 1, netSize - 1);
            const float wx = nfx - static_cast<float>(fx0);

            const float w00 = (1.0f - wx) * (1.0f - wy);
            const float w10 = wx * (1.0f - wy);
            const float w01 = (1.0f - wx) * wy;
            const float w11 = wx * wy;

            const size_t idx00 = static_cast<size_t>(fy0 * netSize + fx0);
            const size_t idx10 = static_cast<size_t>(fy0 * netSize + fx1);
            const size_t idx01 = static_cast<size_t>(fy1 * netSize + fx0);
            const size_t idx11 = static_cast<size_t>(fy1 * netSize + fx1);

            const float *f00 = &flowFp32[idx00 * 4U];
            const float *f10 = &flowFp32[idx10 * 4U];
            const float *f01 = &flowFp32[idx01 * 4U];
            const float *f11 = &flowFp32[idx11 * 4U];

            const float du0 = f00[0] * w00 + f10[0] * w10 + f01[0] * w01 + f11[0] * w11;
            const float dv0 = f00[1] * w00 + f10[1] * w10 + f01[1] * w01 + f11[1] * w11;
            const float du1 = f00[2] * w00 + f10[2] * w10 + f01[2] * w01 + f11[2] * w11;
            const float dv1 = f00[3] * w00 + f10[3] * w10 + f01[3] * w01 + f11[3] * w11;
            const float mask = (mask8[idx00] * w00 + mask8[idx10] * w10 + mask8[idx01] * w01 + mask8[idx11] * w11) * kInv255;

            float r0, g0, bl0, r1, g1, bl1;
            sampleBilinearRgb01(b0, outW, outH, i0.stride, static_cast<float>(x) + du0 * outWf, static_cast<float>(y) + dv0 * outHf, r0, g0, bl0);
            sampleBilinearRgb01(b1, outW, outH, i1.stride, static_cast<float>(x) + du1 * outWf, static_cast<float>(y) + dv1 * outHf, r1, g1, bl1);

            const float invMask = 1.0f - mask;
            uint8_t *outPx = dstRow + static_cast<size_t>(x) * 4U;
            outPx[0] = static_cast<uint8_t>(std::clamp((r0 * mask + r1 * invMask) * 255.0f + 0.5f, 0.0f, 255.0f));
            outPx[1] = static_cast<uint8_t>(std::clamp((g0 * mask + g1 * invMask) * 255.0f + 0.5f, 0.0f, 255.0f));
            outPx[2] = static_cast<uint8_t>(std::clamp((bl0 * mask + bl1 * invMask) * 255.0f + 0.5f, 0.0f, 255.0f));
            outPx[3] = 255U;
        }
    }

    AndroidBitmap_unlockPixels(env, dstBitmap);
    if (!same01) AndroidBitmap_unlockPixels(env, bmp1);
    AndroidBitmap_unlockPixels(env, bmp0);
    return JNI_TRUE;
}

} // extern "C"
