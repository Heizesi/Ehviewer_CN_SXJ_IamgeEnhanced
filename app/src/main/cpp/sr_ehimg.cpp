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
#include <fcntl.h>
#include <jni.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define EHIMG_USE_NEON 1
#else
#define EHIMG_USE_NEON 0
#endif

#include "lz4/lz4.h"

#define LOG_TAG "SrEhimgCodec"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)

namespace {

constexpr uint8_t kMagic[8] = {'E', 'H', 'I', 'M', 'G', '1', 0, 0};
constexpr size_t kHeaderSize = 32;
constexpr uint32_t kFmtAuto = 0U;
constexpr uint32_t kFmtLuma8 = 1U;
constexpr uint32_t kFmtRgb24 = 2U;
constexpr uint32_t kFmtRgba32 = 3U;
constexpr uint32_t kDefaultStripHeight = 64U;
constexpr uint32_t kRawStripFlag = 0x80000000U;
constexpr uint32_t kMaxDim = 16384U;
constexpr uint64_t kMaxPixels = 64ULL * 1024ULL * 1024ULL;
constexpr uint32_t kFlagPlanarSubUp = 1U;
constexpr int kLz4Accel = 8;
struct EhimgHeader {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t pixelFormat = 0;
    uint32_t stripHeight = 0;
    uint32_t stripCount = 0;
    uint32_t flags = 0;
};

static inline uint32_t readLe32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8U) |
           (static_cast<uint32_t>(p[2]) << 16U) |
           (static_cast<uint32_t>(p[3]) << 24U);
}

static inline void writeLe32(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    p[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
    p[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
}

static inline uint32_t bppForFormat(uint32_t fmt) {
    switch (fmt) {
        case kFmtLuma8: return 1U;
        case kFmtRgb24: return 3U;
        case kFmtRgba32: return 4U;
        default: return 0U;
    }
}

static bool parseHeader(const uint8_t *buf, size_t len, EhimgHeader *out) {
    if (!buf || len < kHeaderSize || !out) return false;
    if (std::memcmp(buf, kMagic, sizeof(kMagic)) != 0) return false;
    const uint32_t w = readLe32(buf + 8);
    const uint32_t h = readLe32(buf + 12);
    const uint32_t fmt = readLe32(buf + 16);
    const uint32_t sh = readLe32(buf + 20);
    const uint32_t sc = readLe32(buf + 24);
    const uint32_t flags = readLe32(buf + 28);
    if (w == 0 || h == 0 || w > kMaxDim || h > kMaxDim) return false;
    if (static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > kMaxPixels) return false;
    if (bppForFormat(fmt) == 0U) return false;
    if (sh == 0 || sh > h) return false;
    const uint32_t expectedStrips = (h + sh - 1U) / sh;
    if (sc != expectedStrips) return false;
    if ((flags & ~kFlagPlanarSubUp) != 0U) return false;
    out->width = w;
    out->height = h;
    out->pixelFormat = fmt;
    out->stripHeight = sh;
    out->stripCount = sc;
    out->flags = flags;
    return true;
}

static void serializeHeader(const EhimgHeader &hdr, uint8_t out[kHeaderSize]) {
    std::memcpy(out, kMagic, sizeof(kMagic));
    writeLe32(out + 8, hdr.width);
    writeLe32(out + 12, hdr.height);
    writeLe32(out + 16, hdr.pixelFormat);
    writeLe32(out + 20, hdr.stripHeight);
    writeLe32(out + 24, hdr.stripCount);
    writeLe32(out + 28, hdr.flags);
}

struct ScopedBitmapLock {
    JNIEnv *env = nullptr;
    jobject bitmap = nullptr;
    AndroidBitmapInfo info{};
    void *pixels = nullptr;
    bool locked = false;

    bool lock(JNIEnv *e, jobject bmp) {
        if (!e || !bmp) return false;
        if (AndroidBitmap_getInfo(e, bmp, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
            info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            info.width == 0 || info.height == 0 ||
            info.stride < info.width * 4U) {
            return false;
        }
        if (AndroidBitmap_lockPixels(e, bmp, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS || !pixels) {
            return false;
        }
        env = e;
        bitmap = bmp;
        locked = true;
        return true;
    }

    void unlock() {
        if (locked && env && bitmap) {
            AndroidBitmap_unlockPixels(env, bitmap);
        }
        locked = false;
    }

    ~ScopedBitmapLock() { unlock(); }
};

static inline void packStripFromRgba(
        const uint8_t *srcBase,
        uint32_t srcStride,
        uint32_t width,
        uint32_t y0,
        uint32_t rows,
        uint32_t pixelFormat,
        uint32_t flags,
        uint8_t *dstStrip,
        uint8_t *prevLineBuf) {
    const bool planarSubUp = (flags & kFlagPlanarSubUp) != 0U;
    if (pixelFormat == kFmtLuma8) {
        if (planarSubUp && prevLineBuf) {
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t *src = srcBase + static_cast<size_t>(y0 + r) * srcStride;
                uint8_t *dst = dstStrip + static_cast<size_t>(r) * width;
                uint32_t x = 0;
                if (r == 0) {
#if EHIMG_USE_NEON
                    for (; x + 16U <= width; x += 16U) {
                        const uint8x16x4_t rgba = vld4q_u8(src + static_cast<size_t>(x) * 4U);
                        const uint8x16_t y = vrhaddq_u8(vrhaddq_u8(rgba.val[0], rgba.val[2]), rgba.val[1]);
                        vst1q_u8(prevLineBuf + x, y);
                        vst1q_u8(dst + x, y);
                    }
#endif
                    for (; x < width; ++x) {
                        const uint8_t *p = src + static_cast<size_t>(x) * 4U;
                        const uint8_t y = static_cast<uint8_t>((static_cast<uint32_t>(p[0]) +
                                                                static_cast<uint32_t>(p[1]) * 2U +
                                                                static_cast<uint32_t>(p[2]) + 2U) >> 2U);
                        prevLineBuf[x] = y;
                        dst[x] = y;
                    }
                } else {
#if EHIMG_USE_NEON
                    for (; x + 16U <= width; x += 16U) {
                        const uint8x16x4_t rgba = vld4q_u8(src + static_cast<size_t>(x) * 4U);
                        const uint8x16_t y = vrhaddq_u8(vrhaddq_u8(rgba.val[0], rgba.val[2]), rgba.val[1]);
                        const uint8x16_t prev = vld1q_u8(prevLineBuf + x);
                        vst1q_u8(prevLineBuf + x, y);
                        vst1q_u8(dst + x, vsubq_u8(y, prev));
                    }
#endif
                    for (; x < width; ++x) {
                        const uint8_t *p = src + static_cast<size_t>(x) * 4U;
                        const uint8_t y = static_cast<uint8_t>((static_cast<uint32_t>(p[0]) +
                                                                static_cast<uint32_t>(p[1]) * 2U +
                                                                static_cast<uint32_t>(p[2]) + 2U) >> 2U);
                        const uint8_t prev = prevLineBuf[x];
                        prevLineBuf[x] = y;
                        dst[x] = static_cast<uint8_t>(y - prev);
                    }
                }
            }
            return;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t *src = srcBase + static_cast<size_t>(y0 + r) * srcStride;
            uint8_t *dst = dstStrip + static_cast<size_t>(r) * width;
            uint32_t x = 0;
#if EHIMG_USE_NEON
            for (; x + 16U <= width; x += 16U) {
                const uint8x16x4_t rgba = vld4q_u8(src + static_cast<size_t>(x) * 4U);
                const uint8x16_t y = vrhaddq_u8(vrhaddq_u8(rgba.val[0], rgba.val[2]), rgba.val[1]);
                vst1q_u8(dst + x, y);
            }
#endif
            for (; x < width; ++x) {
                const uint8_t *p = src + static_cast<size_t>(x) * 4U;
                dst[x] = static_cast<uint8_t>((static_cast<uint32_t>(p[0]) +
                                               static_cast<uint32_t>(p[1]) * 2U +
                                               static_cast<uint32_t>(p[2]) + 2U) >> 2U);
            }
        }
    } else if (pixelFormat == kFmtRgb24) {
        if (planarSubUp && prevLineBuf) {
            const size_t planeBytes = static_cast<size_t>(width) * static_cast<size_t>(rows);
            uint8_t *planeR = dstStrip;
            uint8_t *planeG = dstStrip + planeBytes;
            uint8_t *planeB = dstStrip + planeBytes * 2U;
            uint8_t *prevR = prevLineBuf;
            uint8_t *prevG = prevLineBuf + width;
            uint8_t *prevB = prevLineBuf + static_cast<size_t>(width) * 2U;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t *src = srcBase + static_cast<size_t>(y0 + r) * srcStride;
                const size_t rowOff = static_cast<size_t>(r) * width;
                uint8_t *dR = planeR + rowOff;
                uint8_t *dG = planeG + rowOff;
                uint8_t *dB = planeB + rowOff;
                uint32_t x = 0;
                if (r == 0) {
#if EHIMG_USE_NEON
                    for (; x + 16U <= width; x += 16U) {
                        const uint8x16x4_t rgba = vld4q_u8(src + static_cast<size_t>(x) * 4U);
                        vst1q_u8(prevR + x, rgba.val[0]);
                        vst1q_u8(prevG + x, rgba.val[1]);
                        vst1q_u8(prevB + x, rgba.val[2]);
                        vst1q_u8(dR + x, rgba.val[0]);
                        vst1q_u8(dG + x, rgba.val[1]);
                        vst1q_u8(dB + x, rgba.val[2]);
                    }
#endif
                    for (; x < width; ++x) {
                        const uint8_t *p = src + static_cast<size_t>(x) * 4U;
                        prevR[x] = p[0]; dR[x] = p[0];
                        prevG[x] = p[1]; dG[x] = p[1];
                        prevB[x] = p[2]; dB[x] = p[2];
                    }
                } else {
#if EHIMG_USE_NEON
                    for (; x + 16U <= width; x += 16U) {
                        const uint8x16x4_t rgba = vld4q_u8(src + static_cast<size_t>(x) * 4U);
                        const uint8x16_t pR = vld1q_u8(prevR + x);
                        const uint8x16_t pG = vld1q_u8(prevG + x);
                        const uint8x16_t pB = vld1q_u8(prevB + x);
                        vst1q_u8(prevR + x, rgba.val[0]);
                        vst1q_u8(prevG + x, rgba.val[1]);
                        vst1q_u8(prevB + x, rgba.val[2]);
                        vst1q_u8(dR + x, vsubq_u8(rgba.val[0], pR));
                        vst1q_u8(dG + x, vsubq_u8(rgba.val[1], pG));
                        vst1q_u8(dB + x, vsubq_u8(rgba.val[2], pB));
                    }
#endif
                    for (; x < width; ++x) {
                        const uint8_t *p = src + static_cast<size_t>(x) * 4U;
                        const uint8_t cR = p[0], cG = p[1], cB = p[2];
                        dR[x] = static_cast<uint8_t>(cR - prevR[x]); prevR[x] = cR;
                        dG[x] = static_cast<uint8_t>(cG - prevG[x]); prevG[x] = cG;
                        dB[x] = static_cast<uint8_t>(cB - prevB[x]); prevB[x] = cB;
                    }
                }
            }
            return;
        }
        const size_t dstRowBytes = static_cast<size_t>(width) * 3U;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t *src = srcBase + static_cast<size_t>(y0 + r) * srcStride;
            uint8_t *dst = dstStrip + static_cast<size_t>(r) * dstRowBytes;
            uint32_t x = 0;
#if EHIMG_USE_NEON
            for (; x + 16U <= width; x += 16U) {
                const uint8x16x4_t rgba = vld4q_u8(src + static_cast<size_t>(x) * 4U);
                uint8x16x3_t rgb;
                rgb.val[0] = rgba.val[0];
                rgb.val[1] = rgba.val[1];
                rgb.val[2] = rgba.val[2];
                vst3q_u8(dst + static_cast<size_t>(x) * 3U, rgb);
            }
#endif
            for (; x < width; ++x) {
                const uint8_t *p = src + static_cast<size_t>(x) * 4U;
                uint8_t *d = dst + static_cast<size_t>(x) * 3U;
                d[0] = p[0];
                d[1] = p[1];
                d[2] = p[2];
            }
        }
    } else {
        const size_t rowBytes = static_cast<size_t>(width) * 4U;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t *src = srcBase + static_cast<size_t>(y0 + r) * srcStride;
            uint8_t *dst = dstStrip + static_cast<size_t>(r) * rowBytes;
            std::memcpy(dst, src, rowBytes);
        }
    }
}

static inline void unpackStripToRgba(
        const uint8_t *srcStrip,
        uint32_t width,
        uint32_t y0,
        uint32_t rows,
        uint32_t pixelFormat,
        uint32_t flags,
        uint8_t *dstBase,
        uint32_t dstStride,
        uint8_t *prevLineBuf) {
    const bool planarSubUp = (flags & kFlagPlanarSubUp) != 0U;
    if (pixelFormat == kFmtLuma8) {
#if EHIMG_USE_NEON
        const uint8x16_t vAlpha = vdupq_n_u8(255U);
#endif
        if (planarSubUp && prevLineBuf) {
            for (uint32_t r = 0; r < rows; ++r) {
                const uint8_t *src = srcStrip + static_cast<size_t>(r) * width;
                uint8_t *dst = dstBase + static_cast<size_t>(y0 + r) * dstStride;
                uint32_t x = 0;
                if (r == 0) {
#if EHIMG_USE_NEON
                    for (; x + 16U <= width; x += 16U) {
                        const uint8x16_t y = vld1q_u8(src + x);
                        vst1q_u8(prevLineBuf + x, y);
                        uint8x16x4_t rgba;
                        rgba.val[0] = y; rgba.val[1] = y; rgba.val[2] = y; rgba.val[3] = vAlpha;
                        vst4q_u8(dst + static_cast<size_t>(x) * 4U, rgba);
                    }
#endif
                    for (; x < width; ++x) {
                        const uint8_t y = src[x];
                        prevLineBuf[x] = y;
                        uint8_t *d = dst + static_cast<size_t>(x) * 4U;
                        d[0] = y; d[1] = y; d[2] = y; d[3] = 255U;
                    }
                } else {
#if EHIMG_USE_NEON
                    for (; x + 16U <= width; x += 16U) {
                        const uint8x16_t diff = vld1q_u8(src + x);
                        const uint8x16_t prev = vld1q_u8(prevLineBuf + x);
                        const uint8x16_t y = vaddq_u8(diff, prev);
                        vst1q_u8(prevLineBuf + x, y);
                        uint8x16x4_t rgba;
                        rgba.val[0] = y; rgba.val[1] = y; rgba.val[2] = y; rgba.val[3] = vAlpha;
                        vst4q_u8(dst + static_cast<size_t>(x) * 4U, rgba);
                    }
#endif
                    for (; x < width; ++x) {
                        const uint8_t y = static_cast<uint8_t>(src[x] + prevLineBuf[x]);
                        prevLineBuf[x] = y;
                        uint8_t *d = dst + static_cast<size_t>(x) * 4U;
                        d[0] = y; d[1] = y; d[2] = y; d[3] = 255U;
                    }
                }
            }
            return;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t *src = srcStrip + static_cast<size_t>(r) * width;
            uint8_t *dst = dstBase + static_cast<size_t>(y0 + r) * dstStride;
            uint32_t x = 0;
#if EHIMG_USE_NEON
            for (; x + 16U <= width; x += 16U) {
                const uint8x16_t y = vld1q_u8(src + x);
                uint8x16x4_t rgba;
                rgba.val[0] = y; rgba.val[1] = y; rgba.val[2] = y; rgba.val[3] = vAlpha;
                vst4q_u8(dst + static_cast<size_t>(x) * 4U, rgba);
            }
#endif
            for (; x < width; ++x) {
                const uint8_t y = src[x];
                uint8_t *d = dst + static_cast<size_t>(x) * 4U;
                d[0] = y; d[1] = y; d[2] = y; d[3] = 255U;
            }
        }
    } else if (pixelFormat == kFmtRgb24) {
#if EHIMG_USE_NEON
        const uint8x16_t vAlpha = vdupq_n_u8(255U);
#endif
        if (planarSubUp && prevLineBuf) {
            const size_t planeBytes = static_cast<size_t>(width) * static_cast<size_t>(rows);
            const uint8_t *planeR = srcStrip;
            const uint8_t *planeG = srcStrip + planeBytes;
            const uint8_t *planeB = srcStrip + planeBytes * 2U;
            uint8_t *prevR = prevLineBuf;
            uint8_t *prevG = prevLineBuf + width;
            uint8_t *prevB = prevLineBuf + static_cast<size_t>(width) * 2U;
            for (uint32_t r = 0; r < rows; ++r) {
                const size_t rowOff = static_cast<size_t>(r) * width;
                const uint8_t *sR = planeR + rowOff;
                const uint8_t *sG = planeG + rowOff;
                const uint8_t *sB = planeB + rowOff;
                uint8_t *dst = dstBase + static_cast<size_t>(y0 + r) * dstStride;
                uint32_t x = 0;
                if (r == 0) {
#if EHIMG_USE_NEON
                    for (; x + 16U <= width; x += 16U) {
                        const uint8x16_t cR = vld1q_u8(sR + x);
                        const uint8x16_t cG = vld1q_u8(sG + x);
                        const uint8x16_t cB = vld1q_u8(sB + x);
                        vst1q_u8(prevR + x, cR);
                        vst1q_u8(prevG + x, cG);
                        vst1q_u8(prevB + x, cB);
                        uint8x16x4_t rgba;
                        rgba.val[0] = cR; rgba.val[1] = cG; rgba.val[2] = cB; rgba.val[3] = vAlpha;
                        vst4q_u8(dst + static_cast<size_t>(x) * 4U, rgba);
                    }
#endif
                    for (; x < width; ++x) {
                        const uint8_t cR = sR[x], cG = sG[x], cB = sB[x];
                        prevR[x] = cR; prevG[x] = cG; prevB[x] = cB;
                        uint8_t *d = dst + static_cast<size_t>(x) * 4U;
                        d[0] = cR; d[1] = cG; d[2] = cB; d[3] = 255U;
                    }
                } else {
#if EHIMG_USE_NEON
                    for (; x + 16U <= width; x += 16U) {
                        const uint8x16_t cR = vaddq_u8(vld1q_u8(sR + x), vld1q_u8(prevR + x));
                        const uint8x16_t cG = vaddq_u8(vld1q_u8(sG + x), vld1q_u8(prevG + x));
                        const uint8x16_t cB = vaddq_u8(vld1q_u8(sB + x), vld1q_u8(prevB + x));
                        vst1q_u8(prevR + x, cR);
                        vst1q_u8(prevG + x, cG);
                        vst1q_u8(prevB + x, cB);
                        uint8x16x4_t rgba;
                        rgba.val[0] = cR; rgba.val[1] = cG; rgba.val[2] = cB; rgba.val[3] = vAlpha;
                        vst4q_u8(dst + static_cast<size_t>(x) * 4U, rgba);
                    }
#endif
                    for (; x < width; ++x) {
                        const uint8_t cR = static_cast<uint8_t>(sR[x] + prevR[x]);
                        const uint8_t cG = static_cast<uint8_t>(sG[x] + prevG[x]);
                        const uint8_t cB = static_cast<uint8_t>(sB[x] + prevB[x]);
                        prevR[x] = cR; prevG[x] = cG; prevB[x] = cB;
                        uint8_t *d = dst + static_cast<size_t>(x) * 4U;
                        d[0] = cR; d[1] = cG; d[2] = cB; d[3] = 255U;
                    }
                }
            }
            return;
        }
        const size_t srcRowBytes = static_cast<size_t>(width) * 3U;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t *src = srcStrip + static_cast<size_t>(r) * srcRowBytes;
            uint8_t *dst = dstBase + static_cast<size_t>(y0 + r) * dstStride;
            uint32_t x = 0;
#if EHIMG_USE_NEON
            for (; x + 16U <= width; x += 16U) {
                const uint8x16x3_t rgb = vld3q_u8(src + static_cast<size_t>(x) * 3U);
                uint8x16x4_t rgba;
                rgba.val[0] = rgb.val[0]; rgba.val[1] = rgb.val[1]; rgba.val[2] = rgb.val[2]; rgba.val[3] = vAlpha;
                vst4q_u8(dst + static_cast<size_t>(x) * 4U, rgba);
            }
#endif
            for (; x < width; ++x) {
                const uint8_t *s = src + static_cast<size_t>(x) * 3U;
                uint8_t *d = dst + static_cast<size_t>(x) * 4U;
                d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = 255U;
            }
        }
    } else {
        const size_t rowBytes = static_cast<size_t>(width) * 4U;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t *src = srcStrip + static_cast<size_t>(r) * rowBytes;
            uint8_t *dst = dstBase + static_cast<size_t>(y0 + r) * dstStride;
            std::memcpy(dst, src, rowBytes);
        }
    }
}

template <typename SinkFn>
static bool encodeBitmapToSink(
        const uint8_t *srcPixels,
        uint32_t srcStride,
        uint32_t width,
        uint32_t height,
        uint32_t pixelFormat,
        SinkFn &&sink) {
    const uint32_t bpp = bppForFormat(pixelFormat);
    if (!srcPixels || width == 0 || height == 0 || width > kMaxDim || height > kMaxDim || bpp == 0U) {
        return false;
    }
    const uint32_t stripH = std::min(kDefaultStripHeight, height);
    const uint32_t stripCount = (height + stripH - 1U) / stripH;
    const uint32_t flags = (pixelFormat == kFmtRgb24 || pixelFormat == kFmtLuma8) ? kFlagPlanarSubUp : 0U;
    EhimgHeader hdr{width, height, pixelFormat, stripH, stripCount, flags};

    uint8_t hdrBytes[kHeaderSize];
    serializeHeader(hdr, hdrBytes);
    if (!sink(hdrBytes, kHeaderSize)) return false;

    const size_t maxRawStrip = static_cast<size_t>(stripH) * static_cast<size_t>(width) * bpp;
    const int maxCompCap = LZ4_compressBound(static_cast<int>(maxRawStrip));
    if (maxCompCap <= 0) return false;

    try {
        std::vector<uint8_t> rawBuf(maxRawStrip);
        std::vector<uint8_t> compBuf(static_cast<size_t>(maxCompCap));
        std::vector<uint8_t> prevLine((flags & kFlagPlanarSubUp) ? static_cast<size_t>(width) * bpp : 0U);

        for (uint32_t s = 0; s < stripCount; ++s) {
            const uint32_t y0 = s * stripH;
            const uint32_t rows = std::min(stripH, height - y0);
            const size_t rawLen = static_cast<size_t>(rows) * static_cast<size_t>(width) * bpp;

            packStripFromRgba(
                    srcPixels, srcStride, width, y0, rows, pixelFormat, flags,
                    rawBuf.data(), prevLine.empty() ? nullptr : prevLine.data());

            const int compLen = LZ4_compress_fast(
                    reinterpret_cast<const char *>(rawBuf.data()),
                    reinterpret_cast<char *>(compBuf.data()),
                    static_cast<int>(rawLen),
                    maxCompCap,
                    kLz4Accel);

            uint8_t tagBytes[4];
            if (compLen > 0 && static_cast<size_t>(compLen) < rawLen) {
                writeLe32(tagBytes, static_cast<uint32_t>(compLen));
                if (!sink(tagBytes, 4U) || !sink(compBuf.data(), static_cast<size_t>(compLen))) {
                    return false;
                }
            } else {
                writeLe32(tagBytes, static_cast<uint32_t>(rawLen) | kRawStripFlag);
                if (!sink(tagBytes, 4U) || !sink(rawBuf.data(), rawLen)) {
                    return false;
                }
            }
        }
        return true;
    } catch (const std::bad_alloc &) {
        LOGE("encodeBitmapToSink: bad_alloc");
        return false;
    }
}

static bool decodeBufferIntoRgba(
        const uint8_t *data,
        size_t len,
        uint8_t *dstPixels,
        uint32_t dstStride,
        uint32_t dstW,
        uint32_t dstH) {
    EhimgHeader hdr{};
    if (!parseHeader(data, len, &hdr)) {
        return false;
    }
    if (hdr.width != dstW || hdr.height != dstH) {
        return false;
    }
    const uint32_t bpp = bppForFormat(hdr.pixelFormat);
    const size_t maxRawStrip = static_cast<size_t>(hdr.stripHeight) * static_cast<size_t>(hdr.width) * bpp;

    try {
        std::vector<uint8_t> rawBuf(maxRawStrip);
        std::vector<uint8_t> prevLine((hdr.flags & kFlagPlanarSubUp) ? static_cast<size_t>(hdr.width) * bpp : 0U);
        size_t pos = kHeaderSize;
        for (uint32_t s = 0; s < hdr.stripCount; ++s) {
            if (pos + 4U > len) return false;
            const uint32_t tag = readLe32(data + pos);
            pos += 4U;
            const bool isRaw = (tag & kRawStripFlag) != 0U;
            const size_t payloadLen = static_cast<size_t>(tag & ~kRawStripFlag);
            if (pos + payloadLen > len) return false;

            const uint32_t y0 = s * hdr.stripHeight;
            const uint32_t rows = std::min(hdr.stripHeight, hdr.height - y0);
            const size_t expectedRaw = static_cast<size_t>(rows) * static_cast<size_t>(hdr.width) * bpp;

            const uint8_t *stripPixels = nullptr;
            if (isRaw) {
                if (payloadLen != expectedRaw) return false;
                stripPixels = data + pos;
            } else {
                const int dec = LZ4_decompress_safe(
                        reinterpret_cast<const char *>(data + pos),
                        reinterpret_cast<char *>(rawBuf.data()),
                        static_cast<int>(payloadLen),
                        static_cast<int>(expectedRaw));
                if (dec != static_cast<int>(expectedRaw)) {
                    LOGW("decodeBufferIntoRgba: LZ4 strip %u failed (dec=%d exp=%zu)", s, dec, expectedRaw);
                    return false;
                }
                stripPixels = rawBuf.data();
            }
            pos += payloadLen;

            unpackStripToRgba(
                    stripPixels, hdr.width, y0, rows, hdr.pixelFormat, hdr.flags,
                    dstPixels, dstStride, prevLine.empty() ? nullptr : prevLine.data());
        }
        return true;
    } catch (const std::bad_alloc &) {
        LOGE("decodeBufferIntoRgba: bad_alloc");
        return false;
    }
}

static bool decodeFdIntoRgba(
        int fd,
        uint8_t *dstPixels,
        uint32_t dstStride,
        uint32_t dstW,
        uint32_t dstH) {
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kHeaderSize)) {
        return false;
    }
    const size_t fileSize = static_cast<size_t>(st.st_size);
    void *mapped = mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped != MAP_FAILED) {
        madvise(mapped, fileSize, MADV_SEQUENTIAL);
        const bool ok = decodeBufferIntoRgba(
                static_cast<const uint8_t *>(mapped), fileSize, dstPixels, dstStride, dstW, dstH);
        munmap(mapped, fileSize);
        return ok;
    }
    // Fallback if fd is not mmap-able: read whole file via pread
    try {
        std::vector<uint8_t> buf(fileSize);
        size_t totalRead = 0;
        while (totalRead < fileSize) {
            const ssize_t n = pread(fd, buf.data() + totalRead, fileSize - totalRead, static_cast<off_t>(totalRead));
            if (n <= 0) return false;
            totalRead += static_cast<size_t>(n);
        }
        return decodeBufferIntoRgba(buf.data(), buf.size(), dstPixels, dstStride, dstW, dstH);
    } catch (const std::bad_alloc &) {
        return false;
    }
}

static std::string jstringToStr(JNIEnv *env, jstring s) {
    if (!s) return {};
    const char *c = env->GetStringUTFChars(s, nullptr);
    if (!c) return {};
    std::string out(c);
    env->ReleaseStringUTFChars(s, c);
    return out;
}

/**
 * Bit-exact lossless pixel format detector with NEON early-exit:
 * - Returns kFmtRgba32 immediately upon seeing any alpha != 255 (when !knownOpaque).
 * - Returns kFmtRgb24 immediately when knownOpaque && any pixel has R != G || G != B.
 * - Returns kFmtLuma8 iff every pixel satisfies A == 255 && R == G == B (0 bit error on Luma8 roundtrip).
 */
static uint32_t detectLosslessPixelFormat(
        const uint8_t *srcBase,
        uint32_t srcStride,
        uint32_t width,
        uint32_t height,
        bool knownOpaque) {
    bool stillMono = true;
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t *row = srcBase + static_cast<size_t>(y) * srcStride;
        uint32_t x = 0;
#if EHIMG_USE_NEON
        if (stillMono) {
            for (; x + 16U <= width; x += 16U) {
                const uint8x16x4_t rgba = vld4q_u8(row + static_cast<size_t>(x) * 4U);
                if (!knownOpaque && vminvq_u8(rgba.val[3]) != 255U) {
                    return kFmtRgba32;
                }
                const uint8x16_t diff = vorrq_u8(
                        veorq_u8(rgba.val[0], rgba.val[1]),
                        veorq_u8(rgba.val[1], rgba.val[2]));
                if (vmaxvq_u8(diff) != 0U) {
                    stillMono = false;
                    if (knownOpaque) {
                        return kFmtRgb24;
                    }
                    x += 16U;
                    break;
                }
            }
        }
        if (!stillMono && !knownOpaque) {
            for (; x + 16U <= width; x += 16U) {
                const uint8x16x4_t rgba = vld4q_u8(row + static_cast<size_t>(x) * 4U);
                if (vminvq_u8(rgba.val[3]) != 255U) {
                    return kFmtRgba32;
                }
            }
        }
#endif
        for (; x < width; ++x) {
            const uint8_t *p = row + static_cast<size_t>(x) * 4U;
            if (!knownOpaque && p[3] != 255U) {
                return kFmtRgba32;
            }
            if (stillMono && (p[0] != p[1] || p[1] != p[2])) {
                stillMono = false;
                if (knownOpaque) {
                    return kFmtRgb24;
                }
            }
        }
        if (!stillMono && knownOpaque) {
            return kFmtRgb24;
        }
    }
    return stillMono ? kFmtLuma8 : kFmtRgb24;
}

static inline uint32_t resolveEffectiveFormat(
        uint32_t requestedFormat,
        const uint8_t *pixels,
        uint32_t stride,
        uint32_t width,
        uint32_t height,
        bool knownOpaque) {
    if (requestedFormat == kFmtAuto) {
        return detectLosslessPixelFormat(pixels, stride, width, height, knownOpaque);
    }
    return requestedFormat;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeEhimgBridge_nativeEncodeBitmapToFile(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jstring outPathObj,
        jint pixelFormat) {
    const uint32_t reqFmt = static_cast<uint32_t>(pixelFormat);
    if (!srcBitmap || !outPathObj || (reqFmt != kFmtAuto && bppForFormat(reqFmt) == 0U)) {
        return -1L;
    }
    const std::string outPath = jstringToStr(env, outPathObj);
    if (outPath.empty()) return -1L;

    ScopedBitmapLock lock;
    if (!lock.lock(env, srcBitmap)) return -1L;
    const uint32_t effFmt = resolveEffectiveFormat(
            reqFmt,
            static_cast<const uint8_t *>(lock.pixels),
            lock.info.stride,
            lock.info.width,
            lock.info.height,
            /*knownOpaque=*/false);

    FILE *fp = std::fopen(outPath.c_str(), "wb");
    if (!fp) return -1L;

    std::vector<char> ioBuf;
    try {
        ioBuf.resize(256U * 1024U);
        std::setvbuf(fp, ioBuf.data(), _IOFBF, ioBuf.size());
    } catch (const std::bad_alloc &) {
    }

    int64_t writtenTotal = 0;
    const bool ok = encodeBitmapToSink(
            static_cast<const uint8_t *>(lock.pixels),
            lock.info.stride,
            lock.info.width,
            lock.info.height,
            effFmt,
            [&](const uint8_t *ptr, size_t n) -> bool {
                if (std::fwrite(ptr, 1, n, fp) != n) return false;
                writtenTotal += static_cast<int64_t>(n);
                return true;
            });
    lock.unlock();

    const bool flushOk = (std::fflush(fp) == 0);
    const bool closeOk = (std::fclose(fp) == 0);
    if (!ok || !flushOk || !closeOk) {
        std::remove(outPath.c_str());
        return -1L;
    }
    return static_cast<jlong>(writtenTotal);
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeEhimgBridge_nativeEncodeBitmapToStream(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jobject outStreamObj,
        jint pixelFormat,
        jboolean knownOpaque) {
    const uint32_t reqFmt = static_cast<uint32_t>(pixelFormat);
    if (!srcBitmap || !outStreamObj || (reqFmt != kFmtAuto && bppForFormat(reqFmt) == 0U)) {
        return JNI_FALSE;
    }
    jclass streamCls = env->GetObjectClass(outStreamObj);
    if (!streamCls) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return JNI_FALSE;
    }
    const jmethodID midWrite = env->GetMethodID(streamCls, "write", "([BII)V");
    env->DeleteLocalRef(streamCls);
    if (!midWrite || env->ExceptionCheck()) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return JNI_FALSE;
    }

    constexpr size_t kChunkCap = 256U * 1024U;
    std::vector<uint8_t> stageBuf;
    try {
        stageBuf.resize(kChunkCap);
    } catch (const std::bad_alloc &) {
        return JNI_FALSE;
    }
    jbyteArray jChunk = env->NewByteArray(static_cast<jsize>(kChunkCap));
    if (!jChunk || env->ExceptionCheck()) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return JNI_FALSE;
    }

    ScopedBitmapLock lock;
    if (!lock.lock(env, srcBitmap)) {
        env->DeleteLocalRef(jChunk);
        return JNI_FALSE;
    }
    const uint32_t effFmt = resolveEffectiveFormat(
            reqFmt,
            static_cast<const uint8_t *>(lock.pixels),
            lock.info.stride,
            lock.info.width,
            lock.info.height,
            knownOpaque == JNI_TRUE);

    size_t staged = 0;
    int64_t writtenTotal = 0;
    auto flushStaged = [&]() -> bool {
        if (staged == 0) return true;
        env->SetByteArrayRegion(
                jChunk, 0, static_cast<jsize>(staged),
                reinterpret_cast<const jbyte *>(stageBuf.data()));
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return false;
        }
        env->CallVoidMethod(outStreamObj, midWrite, jChunk, 0, static_cast<jint>(staged));
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return false;
        }
        writtenTotal += static_cast<int64_t>(staged);
        staged = 0;
        return true;
    };

    bool ok = encodeBitmapToSink(
            static_cast<const uint8_t *>(lock.pixels),
            lock.info.stride,
            lock.info.width,
            lock.info.height,
            effFmt,
            [&](const uint8_t *ptr, size_t n) -> bool {
                size_t off = 0;
                while (off < n) {
                    const size_t avail = kChunkCap - staged;
                    const size_t copyN = std::min(avail, n - off);
                    std::memcpy(stageBuf.data() + staged, ptr + off, copyN);
                    staged += copyN;
                    off += copyN;
                    if (staged == kChunkCap && !flushStaged()) {
                        return false;
                    }
                }
                return true;
            });
    lock.unlock();

    if (ok) {
        ok = flushStaged();
    }
    env->DeleteLocalRef(jChunk);
    return (ok && writtenTotal >= static_cast<int64_t>(kHeaderSize)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jbyteArray JNICALL
Java_com_hippo_ehviewer_enhance_NativeEhimgBridge_nativeEncodeBitmapToBytes(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jint pixelFormat) {
    const uint32_t reqFmt = static_cast<uint32_t>(pixelFormat);
    if (!srcBitmap || (reqFmt != kFmtAuto && bppForFormat(reqFmt) == 0U)) {
        return nullptr;
    }
    ScopedBitmapLock lock;
    if (!lock.lock(env, srcBitmap)) return nullptr;
    const uint32_t effFmt = resolveEffectiveFormat(
            reqFmt,
            static_cast<const uint8_t *>(lock.pixels),
            lock.info.stride,
            lock.info.width,
            lock.info.height,
            /*knownOpaque=*/false);

    std::vector<uint8_t> outBytes;
    try {
        outBytes.reserve(static_cast<size_t>(lock.info.width) * static_cast<size_t>(lock.info.height) / 2U + 4096U);
    } catch (const std::bad_alloc &) {
    }
    const bool ok = encodeBitmapToSink(
            static_cast<const uint8_t *>(lock.pixels),
            lock.info.stride,
            lock.info.width,
            lock.info.height,
            effFmt,
            [&](const uint8_t *ptr, size_t n) -> bool {
                try {
                    outBytes.insert(outBytes.end(), ptr, ptr + n);
                    return true;
                } catch (const std::bad_alloc &) {
                    return false;
                }
            });
    lock.unlock();
    if (!ok || outBytes.empty()) return nullptr;

    jbyteArray arr = env->NewByteArray(static_cast<jsize>(outBytes.size()));
    if (!arr || env->ExceptionCheck()) {
        env->ExceptionClear();
        return nullptr;
    }
    env->SetByteArrayRegion(arr, 0, static_cast<jsize>(outBytes.size()),
                            reinterpret_cast<const jbyte *>(outBytes.data()));
    return arr;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeEhimgBridge_nativeProbeFdHeader(
        JNIEnv *env,
        jclass,
        jint fd,
        jintArray outMeta3) {
    if (fd < 0 || !outMeta3 || env->GetArrayLength(outMeta3) < 3) {
        return JNI_FALSE;
    }
    uint8_t raw[kHeaderSize];
    const ssize_t n = pread(fd, raw, kHeaderSize, 0);
    if (n != static_cast<ssize_t>(kHeaderSize)) return JNI_FALSE;
    EhimgHeader hdr{};
    if (!parseHeader(raw, kHeaderSize, &hdr)) return JNI_FALSE;
    const jint meta[3] = {
            static_cast<jint>(hdr.width),
            static_cast<jint>(hdr.height),
            static_cast<jint>(hdr.pixelFormat)};
    env->SetIntArrayRegion(outMeta3, 0, 3, meta);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeEhimgBridge_nativeProbeFileHeader(
        JNIEnv *env,
        jclass,
        jstring pathObj,
        jintArray outMeta3) {
    if (!pathObj || !outMeta3 || env->GetArrayLength(outMeta3) < 3) {
        return JNI_FALSE;
    }
    const std::string path = jstringToStr(env, pathObj);
    if (path.empty()) return JNI_FALSE;
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return JNI_FALSE;
    uint8_t raw[kHeaderSize];
    const ssize_t n = pread(fd, raw, kHeaderSize, 0);
    close(fd);
    if (n != static_cast<ssize_t>(kHeaderSize)) return JNI_FALSE;
    EhimgHeader hdr{};
    if (!parseHeader(raw, kHeaderSize, &hdr)) return JNI_FALSE;
    const jint meta[3] = {
            static_cast<jint>(hdr.width),
            static_cast<jint>(hdr.height),
            static_cast<jint>(hdr.pixelFormat)};
    env->SetIntArrayRegion(outMeta3, 0, 3, meta);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeEhimgBridge_nativeProbeBytesHeader(
        JNIEnv *env,
        jclass,
        jbyteArray bytesArr,
        jintArray outMeta3) {
    if (!bytesArr || !outMeta3 || env->GetArrayLength(outMeta3) < 3) {
        return JNI_FALSE;
    }
    const jsize len = env->GetArrayLength(bytesArr);
    if (len < static_cast<jsize>(kHeaderSize)) return JNI_FALSE;
    uint8_t raw[kHeaderSize];
    env->GetByteArrayRegion(bytesArr, 0, static_cast<jsize>(kHeaderSize), reinterpret_cast<jbyte *>(raw));
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return JNI_FALSE;
    }
    EhimgHeader hdr{};
    if (!parseHeader(raw, kHeaderSize, &hdr)) return JNI_FALSE;
    const jint meta[3] = {
            static_cast<jint>(hdr.width),
            static_cast<jint>(hdr.height),
            static_cast<jint>(hdr.pixelFormat)};
    env->SetIntArrayRegion(outMeta3, 0, 3, meta);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeEhimgBridge_nativeDecodeFdIntoBitmap(
        JNIEnv *env,
        jclass,
        jint fd,
        jobject dstBitmap) {
    if (fd < 0 || !dstBitmap) return JNI_FALSE;
    ScopedBitmapLock lock;
    if (!lock.lock(env, dstBitmap)) return JNI_FALSE;
    const bool ok = decodeFdIntoRgba(
            fd,
            static_cast<uint8_t *>(lock.pixels),
            lock.info.stride,
            lock.info.width,
            lock.info.height);
    lock.unlock();
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeEhimgBridge_nativeDecodeFileIntoBitmap(
        JNIEnv *env,
        jclass,
        jstring pathObj,
        jobject dstBitmap) {
    if (!pathObj || !dstBitmap) return JNI_FALSE;
    const std::string path = jstringToStr(env, pathObj);
    if (path.empty()) return JNI_FALSE;
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return JNI_FALSE;
    ScopedBitmapLock lock;
    if (!lock.lock(env, dstBitmap)) {
        close(fd);
        return JNI_FALSE;
    }
    const bool ok = decodeFdIntoRgba(
            fd,
            static_cast<uint8_t *>(lock.pixels),
            lock.info.stride,
            lock.info.width,
            lock.info.height);
    lock.unlock();
    close(fd);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeEhimgBridge_nativeDecodeBytesIntoBitmap(
        JNIEnv *env,
        jclass,
        jbyteArray bytesArr,
        jobject dstBitmap) {
    if (!bytesArr || !dstBitmap) return JNI_FALSE;
    const jsize len = env->GetArrayLength(bytesArr);
    if (len < static_cast<jsize>(kHeaderSize)) return JNI_FALSE;
    ScopedBitmapLock lock;
    if (!lock.lock(env, dstBitmap)) return JNI_FALSE;

    jbyte *bytes = env->GetByteArrayElements(bytesArr, nullptr);
    if (!bytes) {
        lock.unlock();
        return JNI_FALSE;
    }
    const bool ok = decodeBufferIntoRgba(
            reinterpret_cast<const uint8_t *>(bytes),
            static_cast<size_t>(len),
            static_cast<uint8_t *>(lock.pixels),
            lock.info.stride,
            lock.info.width,
            lock.info.height);
    env->ReleaseByteArrayElements(bytesArr, bytes, JNI_ABORT);
    lock.unlock();
    return ok ? JNI_TRUE : JNI_FALSE;
}

}  // extern "C"
