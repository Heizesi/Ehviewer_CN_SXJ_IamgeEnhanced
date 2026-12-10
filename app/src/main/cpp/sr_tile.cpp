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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define SR_USE_NEON 1
#else
#define SR_USE_NEON 0
#endif

#define LOG_TAG "SrTileBridge"
#include "ehviewer.h"

namespace {

constexpr float kInv255 = 1.0f / 255.0f;

struct SrStripContext {
    int maxOutputWidth = 0;
    int tileOutSize = 0;
    int overlapOut = 0;
    std::vector<float> colOverlap;
    std::vector<float> rowStrip;
    std::vector<float> colOverlap4;
    std::vector<float> prevRowStrip4;
    std::vector<float> nextRowStrip4;
    std::vector<float> weights;

    bool ensureCapacity(int neededWidth, int neededTileOutSize, int neededOverlapOut) {
        if (neededWidth <= 0 || neededTileOutSize <= 0 || neededOverlapOut < 0) {
            return false;
        }
        bool resized = false;
        if (neededWidth > maxOutputWidth) {
            maxOutputWidth = neededWidth;
            resized = true;
        }
        if (neededTileOutSize > tileOutSize) {
            tileOutSize = neededTileOutSize;
            resized = true;
        }
        if (neededOverlapOut != overlapOut) {
            overlapOut = neededOverlapOut;
            weights.resize(static_cast<size_t>(overlapOut));
            if (overlapOut > 0) {
                const float invOverlap = 1.0f / static_cast<float>(overlapOut);
                for (int i = 0; i < overlapOut; ++i) {
                    weights[static_cast<size_t>(i)] = (static_cast<float>(i) + 0.5f) * invOverlap;
                }
            }
            resized = true;
        }
        if (resized && overlapOut > 0) {
            const size_t colFloats =
                    static_cast<size_t>(tileOutSize) * static_cast<size_t>(overlapOut) * 3U;
            if (colOverlap.size() < colFloats) {
                colOverlap.resize(colFloats, 0.0f);
            }
            const size_t rowFloats =
                    static_cast<size_t>(maxOutputWidth) * static_cast<size_t>(overlapOut) * 3U;
            if (rowStrip.size() < rowFloats) {
                rowStrip.resize(rowFloats, 0.0f);
            }
        }
        return true;
    }

    bool ensurePartialCapacity(int neededWidth, int neededTileOutSize, int neededOverlapOut) {
        if (!ensureCapacity(neededWidth, neededTileOutSize, neededOverlapOut)) {
            return false;
        }
        if (overlapOut > 0) {
            const size_t colFloats4 =
                    static_cast<size_t>(tileOutSize) * static_cast<size_t>(overlapOut) * 4U;
            if (colOverlap4.size() < colFloats4) {
                colOverlap4.resize(colFloats4, 0.0f);
            }
            const size_t rowFloats4 =
                    static_cast<size_t>(maxOutputWidth) * static_cast<size_t>(overlapOut) * 4U;
            if (prevRowStrip4.size() < rowFloats4) {
                prevRowStrip4.resize(rowFloats4, 0.0f);
            }
            if (nextRowStrip4.size() < rowFloats4) {
                nextRowStrip4.resize(rowFloats4, 0.0f);
            }
        }
        return true;
    }

    void resetPartialPass() {
        std::fill(colOverlap4.begin(), colOverlap4.end(), 0.0f);
        std::fill(prevRowStrip4.begin(), prevRowStrip4.end(), 0.0f);
        std::fill(nextRowStrip4.begin(), nextRowStrip4.end(), 0.0f);
    }
};

inline int clampInt(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

inline uint8_t floatToUint8(float v) {
    const float clamped = clamp01(v) * 255.0f + 0.5f;
    const int iv = static_cast<int>(clamped);
    return static_cast<uint8_t>(clampInt(iv, 0, 255));
}

inline float fp16ToFp32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 fh;
    std::memcpy(&fh, &h, sizeof(uint16_t));
    return static_cast<float>(fh);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
    uint32_t exp = (h >> 10U) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            exp = 1U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1U;
                --exp;
            }
            mant &= 0x03FFU;
            bits = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13U);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

inline uint16_t fp32ToFp16(float f) {
#if defined(__aarch64__)
    const __fp16 fh = static_cast<__fp16>(f);
    uint16_t h = 0U;
    std::memcpy(&h, &fh, sizeof(uint16_t));
    return h;
#else
    uint32_t bits = 0U;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16U) & 0x8000U);
    const int exp = static_cast<int>((bits >> 23U) & 0xFFU) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFU;
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant = (mant | 0x00800000U) >> static_cast<unsigned>(1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000U) >> 13U));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U | (mant != 0U ? 0x0200U : 0U));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10U) | ((mant + 0x00001000U) >> 13U));
#endif
}

inline void convertFp16RowToFp32(const uint16_t *src, float *dst, int count) {
    int i = 0;
#if SR_USE_NEON
    for (; i + 8 <= count; i += 8) {
        const uint16x8_t h = vld1q_u16(src + i);
        const float32x4_t lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h)));
        const float32x4_t hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h)));
        vst1q_f32(dst + i, lo);
        vst1q_f32(dst + i + 4, hi);
    }
#endif
    for (; i < count; ++i) {
        dst[i] = fp16ToFp32(src[i]);
    }
}

inline void convertFp32RowToFp16(const float *src, uint16_t *dst, int count) {
    int i = 0;
#if SR_USE_NEON
    for (; i + 8 <= count; i += 8) {
        const float32x4_t lo = vld1q_f32(src + i);
        const float32x4_t hi = vld1q_f32(src + i + 4);
        const uint16x8_t h = vcombine_u16(
                vreinterpret_u16_f16(vcvt_f16_f32(lo)),
                vreinterpret_u16_f16(vcvt_f16_f32(hi)));
        vst1q_u16(dst + i, h);
    }
#endif
    for (; i < count; ++i) {
        dst[i] = fp32ToFp16(src[i]);
    }
}

inline void loadPlanarRowFp32(
        const void *srcRaw,
        size_t planePixels,
        size_t rowOffset,
        int count,
        bool srcIsFp16,
        float *bufR,
        float *bufG,
        float *bufB,
        const float **outR,
        const float **outG,
        const float **outB) {
    if (!srcIsFp16) {
        const auto *base = static_cast<const float *>(srcRaw);
        *outR = base + rowOffset;
        *outG = base + planePixels + rowOffset;
        *outB = base + planePixels * 2U + rowOffset;
        return;
    }
    const auto *base16 = static_cast<const uint16_t *>(srcRaw);
    convertFp16RowToFp32(base16 + rowOffset, bufR, count);
    convertFp16RowToFp32(base16 + planePixels + rowOffset, bufG, count);
    convertFp16RowToFp32(base16 + planePixels * 2U + rowOffset, bufB, count);
    *outR = bufR;
    *outG = bufG;
    *outB = bufB;
}

inline uint8_t sampleBilinearAlpha(
        const uint8_t *srcBase,
        uint32_t srcStride,
        int srcWidth,
        int srcHeight,
        int dstX,
        int dstY,
        float invScaleX = 0.5f,
        float invScaleY = 0.5f) {
    // Map output pixel center (dstX + 0.5, dstY + 0.5) back to source pixel coords.
    float fx = (static_cast<float>(dstX) + 0.5f) * invScaleX - 0.5f;
    float fy = (static_cast<float>(dstY) + 0.5f) * invScaleY - 0.5f;
    if (fx < 0.0f) fx = 0.0f;
    if (fy < 0.0f) fy = 0.0f;
    const float maxFx = static_cast<float>(srcWidth - 1);
    const float maxFy = static_cast<float>(srcHeight - 1);
    if (fx > maxFx) fx = maxFx;
    if (fy > maxFy) fy = maxFy;

    const int x0 = static_cast<int>(std::floor(fx));
    const int y0 = static_cast<int>(std::floor(fy));
    const int x1 = (x0 + 1 < srcWidth) ? (x0 + 1) : x0;
    const int y1 = (y0 + 1 < srcHeight) ? (y0 + 1) : y0;
    const float wx = fx - static_cast<float>(x0);
    const float wy = fy - static_cast<float>(y0);

    const uint8_t *row0 = srcBase + static_cast<size_t>(y0) * srcStride;
    const uint8_t *row1 = srcBase + static_cast<size_t>(y1) * srcStride;
    const float a00 = static_cast<float>(row0[static_cast<size_t>(x0) * 4U + 3U]);
    const float a10 = static_cast<float>(row0[static_cast<size_t>(x1) * 4U + 3U]);
    const float a01 = static_cast<float>(row1[static_cast<size_t>(x0) * 4U + 3U]);
    const float a11 = static_cast<float>(row1[static_cast<size_t>(x1) * 4U + 3U]);

    const float top = a00 + (a10 - a00) * wx;
    const float bot = a01 + (a11 - a01) * wx;
    const int aOut = clampInt(static_cast<int>(top + (bot - top) * wy + 0.5f), 0, 255);
    return static_cast<uint8_t>(aOut);
}

inline void blendWeightedPixelToDst(
        uint8_t *outPx,
        float vR,
        float vG,
        float vB,
        float vW,
        bool applyAlphaFromSrc,
        const uint8_t *srcBase,
        uint32_t srcStride,
        int srcImgW,
        int srcImgH,
        int dstXGlobal,
        int dstYGlobal,
        float invScaleX = 0.5f,
        float invScaleY = 0.5f) {
    if (vW <= 0.0f) {
        return;
    }
    const float wClamped = vW > 1.0f ? 1.0f : vW;
    const float oneMinusW = 1.0f - wClamped;

    if (!applyAlphaFromSrc) {
        const float rOut = oneMinusW * static_cast<float>(outPx[0]) + clamp01(vR) * 255.0f;
        const float gOut = oneMinusW * static_cast<float>(outPx[1]) + clamp01(vG) * 255.0f;
        const float bOut = oneMinusW * static_cast<float>(outPx[2]) + clamp01(vB) * 255.0f;
        outPx[0] = static_cast<uint8_t>(clampInt(static_cast<int>(rOut + 0.5f), 0, 255));
        outPx[1] = static_cast<uint8_t>(clampInt(static_cast<int>(gOut + 0.5f), 0, 255));
        outPx[2] = static_cast<uint8_t>(clampInt(static_cast<int>(bOut + 0.5f), 0, 255));
        outPx[3] = 255U;
        return;
    }

    const uint8_t aNew = sampleBilinearAlpha(
            srcBase, srcStride, srcImgW, srcImgH, dstXGlobal, dstYGlobal, invScaleX, invScaleY);
    const int aOut = clampInt(
            static_cast<int>(
                    oneMinusW * static_cast<float>(outPx[3]) + wClamped * static_cast<float>(aNew) + 0.5f),
            0,
            255);
    if (aOut == 0) {
        outPx[0] = 0U;
        outPx[1] = 0U;
        outPx[2] = 0U;
        outPx[3] = 0U;
        return;
    }
    const float aNewF = static_cast<float>(aNew);
    const float rOut = oneMinusW * static_cast<float>(outPx[0]) + clamp01(vR) * aNewF;
    const float gOut = oneMinusW * static_cast<float>(outPx[1]) + clamp01(vG) * aNewF;
    const float bOut = oneMinusW * static_cast<float>(outPx[2]) + clamp01(vB) * aNewF;
    outPx[0] = static_cast<uint8_t>(clampInt(static_cast<int>(rOut + 0.5f), 0, aOut));
    outPx[1] = static_cast<uint8_t>(clampInt(static_cast<int>(gOut + 0.5f), 0, aOut));
    outPx[2] = static_cast<uint8_t>(clampInt(static_cast<int>(bOut + 0.5f), 0, aOut));
    outPx[3] = static_cast<uint8_t>(aOut);
}

struct BlockMaskSampler {
    bool enabled = false;
    int bw = 0;
    int bh = 0;
    int blockOutSize = 0;
    float invBlock = 0.0f;
    std::vector<uint8_t> data;

    struct RowState {
        const uint8_t *r0 = nullptr;
        const uint8_t *r1 = nullptr;
        float wy = 0.0f;
    };

    bool init(JNIEnv *env, jbyteArray maskArr, jint maskBw, jint maskBh, jint blkOut) {
        if (maskArr == nullptr || maskBw <= 0 || maskBh <= 0 || blkOut <= 0) {
            enabled = false;
            return true;
        }
        const jsize len = env->GetArrayLength(maskArr);
        const int64_t needed = static_cast<int64_t>(maskBw) * static_cast<int64_t>(maskBh);
        if (needed <= 0 || needed > static_cast<int64_t>(len)) {
            return false;
        }
        bw = static_cast<int>(maskBw);
        bh = static_cast<int>(maskBh);
        blockOutSize = static_cast<int>(blkOut);
        invBlock = 1.0f / static_cast<float>(blockOutSize);
        data.resize(static_cast<size_t>(needed));
        env->GetByteArrayRegion(
                maskArr,
                0,
                static_cast<jsize>(needed),
                reinterpret_cast<jbyte *>(data.data()));
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return false;
        }
        enabled = true;
        return true;
    }

    RowState prepareRow(int dstYGlobal) const {
        RowState st{};
        if (!enabled) return st;
        const float fy = (static_cast<float>(dstYGlobal) + 0.5f) * invBlock - 0.5f;
        const int iy = static_cast<int>(std::floor(fy));
        const int by0 = clampInt(iy, 0, bh - 1);
        const int by1 = clampInt(iy + 1, 0, bh - 1);
        st.r0 = data.data() + static_cast<size_t>(by0) * static_cast<size_t>(bw);
        st.r1 = data.data() + static_cast<size_t>(by1) * static_cast<size_t>(bw);
        st.wy = fy - static_cast<float>(iy);
        return st;
    }

    inline float sample(const RowState &row, int dstXGlobal) const {
        if (!enabled) return 1.0f;
        const float fx = (static_cast<float>(dstXGlobal) + 0.5f) * invBlock - 0.5f;
        const int ix = static_cast<int>(std::floor(fx));
        const int bx0 = clampInt(ix, 0, bw - 1);
        const int bx1 = clampInt(ix + 1, 0, bw - 1);
        const uint8_t m00 = row.r0[bx0];
        const uint8_t m10 = row.r0[bx1];
        const uint8_t m01 = row.r1[bx0];
        const uint8_t m11 = row.r1[bx1];
        if ((m00 | m10 | m01 | m11) == 0U) {
            return 0.0f;
        }
        if ((m00 != 0U) && (m10 != 0U) && (m01 != 0U) && (m11 != 0U)) {
            return 1.0f;
        }
        const float wx = fx - static_cast<float>(ix);
        const float f00 = m00 != 0U ? 1.0f : 0.0f;
        const float f10 = m10 != 0U ? 1.0f : 0.0f;
        const float f01 = m01 != 0U ? 1.0f : 0.0f;
        const float f11 = m11 != 0U ? 1.0f : 0.0f;
        const float top = f00 + (f10 - f00) * wx;
        const float bot = f01 + (f11 - f01) * wx;
        return clamp01(top + (bot - top) * row.wy);
    }
};

struct ScopedBitmapUnlock {
    JNIEnv *env = nullptr;
    jobject bitmap = nullptr;
    bool locked = false;

    ScopedBitmapUnlock() = default;
    ScopedBitmapUnlock(JNIEnv *e, jobject bmp) : env(e), bitmap(bmp), locked(bmp != nullptr) {}
    ScopedBitmapUnlock(const ScopedBitmapUnlock &) = delete;
    ScopedBitmapUnlock &operator=(const ScopedBitmapUnlock &) = delete;

    void lock(JNIEnv *e, jobject bmp) {
        env = e;
        bitmap = bmp;
        locked = (bmp != nullptr);
    }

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

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeAllocStripBuffer(
        JNIEnv *,
        jclass,
        jint maxOutputWidth,
        jint tileOutSize,
        jint overlapOut) {
    try {
        auto *ctx = new SrStripContext();
        if (!ctx->ensureCapacity(maxOutputWidth, tileOutSize, overlapOut)) {
            delete ctx;
            return 0;
        }
        return reinterpret_cast<jlong>(ctx);
    } catch (const std::bad_alloc &) {
        LOGE("nativeAllocStripBuffer: bad_alloc");
        return 0;
    }
}

JNIEXPORT void JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeFreeStripBuffer(
        JNIEnv *,
        jclass,
        jlong handle) {
    if (handle != 0) {
        auto *ctx = reinterpret_cast<SrStripContext *>(handle);
        delete ctx;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeExtractTileToNchwFloat(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jobject dstByteBuffer,
        jint srcX,
        jint srcY,
        jint tileSize,
        jboolean unpremultiplyAlpha,
        jboolean dstIsFp16) {
    if (srcBitmap == nullptr || dstByteBuffer == nullptr || tileSize <= 0) {
        return JNI_FALSE;
    }

    const bool writeFp16 = (dstIsFp16 == JNI_TRUE);
    const jlong elemBytes = static_cast<jlong>(writeFp16 ? sizeof(uint16_t) : sizeof(float));
    void *dstRaw = env->GetDirectBufferAddress(dstByteBuffer);
    const jlong dstCapacity = env->GetDirectBufferCapacity(dstByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileSize) * static_cast<jlong>(tileSize) * 3LL * elemBytes;
    if (dstRaw == nullptr || dstCapacity < requiredBytes) {
        LOGE("extractTile: invalid DirectByteBuffer addr=%p cap=%lld need=%lld",
             dstRaw, static_cast<long long>(dstCapacity), static_cast<long long>(requiredBytes));
        return JNI_FALSE;
    }

    AndroidBitmapInfo srcInfo{};
    if (AndroidBitmap_getInfo(env, srcBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS) {
        LOGE("extractTile: AndroidBitmap_getInfo failed");
        return JNI_FALSE;
    }
    if (srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        srcInfo.width == 0 ||
        srcInfo.height == 0 ||
        srcInfo.stride < srcInfo.width * 4U) {
        LOGE("extractTile: unsupported bitmap format=%d size=%ux%u stride=%u",
             srcInfo.format, srcInfo.width, srcInfo.height, srcInfo.stride);
        return JNI_FALSE;
    }

    void *srcPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, srcBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcPixels == nullptr) {
        LOGE("extractTile: AndroidBitmap_lockPixels failed");
        return JNI_FALSE;
    }
    ScopedBitmapUnlock srcGuard(env, srcBitmap);
    try {
    const int srcW = static_cast<int>(srcInfo.width);
    const int srcH = static_cast<int>(srcInfo.height);
    const uint32_t srcStride = srcInfo.stride;
    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);

    const size_t planePixels = static_cast<size_t>(tileSize) * static_cast<size_t>(tileSize);
    auto *dstR32 = writeFp16 ? nullptr : static_cast<float *>(dstRaw);
    float *dstG32 = writeFp16 ? nullptr : (dstR32 + planePixels);
    float *dstB32 = writeFp16 ? nullptr : (dstG32 + planePixels);
    auto *dstR16 = writeFp16 ? static_cast<uint16_t *>(dstRaw) : nullptr;
    uint16_t *dstG16 = writeFp16 ? (dstR16 + planePixels) : nullptr;
    uint16_t *dstB16 = writeFp16 ? (dstG16 + planePixels) : nullptr;

    const bool contiguousX = (srcX >= 0 && srcX + tileSize <= srcW);
    std::vector<int> clampedX;
    if (!contiguousX) {
        clampedX.resize(static_cast<size_t>(tileSize));
        for (int tx = 0; tx < tileSize; ++tx) {
            clampedX[static_cast<size_t>(tx)] = clampInt(srcX + tx, 0, srcW - 1);
        }
    }

    std::vector<float> tmpRowBuf;
    if (writeFp16) {
        tmpRowBuf.resize(static_cast<size_t>(tileSize) * 3U);
    }

    if (unpremultiplyAlpha == JNI_FALSE) {
        for (int ty = 0; ty < tileSize; ++ty) {
            const int sy = clampInt(srcY + ty, 0, srcH - 1);
            const uint8_t *row = srcBase + static_cast<size_t>(sy) * srcStride;
            const size_t rowOffset = static_cast<size_t>(ty) * static_cast<size_t>(tileSize);

#if SR_USE_NEON
            if (contiguousX) {
                const uint8_t *srcPtr = row + static_cast<size_t>(srcX) * 4U;
                int tx = 0;
                if (writeFp16) {
                    uint16_t *outR16 = dstR16 + rowOffset;
                    uint16_t *outG16 = dstG16 + rowOffset;
                    uint16_t *outB16 = dstB16 + rowOffset;
                    for (; tx + 8 <= tileSize; tx += 8) {
                        const uint8x8x4_t rgba = vld4_u8(srcPtr + static_cast<size_t>(tx) * 4U);
                        const uint16x8_t r16 = vmovl_u8(rgba.val[0]);
                        const uint16x8_t g16 = vmovl_u8(rgba.val[1]);
                        const uint16x8_t b16 = vmovl_u8(rgba.val[2]);
                        const float32x4_t rLo = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))), kInv255);
                        const float32x4_t rHi = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16))), kInv255);
                        const float32x4_t gLo = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))), kInv255);
                        const float32x4_t gHi = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))), kInv255);
                        const float32x4_t bLo = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))), kInv255);
                        const float32x4_t bHi = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16))), kInv255);
                        vst1q_u16(outR16 + tx, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(rLo)), vreinterpret_u16_f16(vcvt_f16_f32(rHi))));
                        vst1q_u16(outG16 + tx, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(gLo)), vreinterpret_u16_f16(vcvt_f16_f32(gHi))));
                        vst1q_u16(outB16 + tx, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(bLo)), vreinterpret_u16_f16(vcvt_f16_f32(bHi))));
                    }
                    for (; tx < tileSize; ++tx) {
                        const uint8_t *px = srcPtr + static_cast<size_t>(tx) * 4U;
                        outR16[tx] = fp32ToFp16(static_cast<float>(px[0]) * kInv255);
                        outG16[tx] = fp32ToFp16(static_cast<float>(px[1]) * kInv255);
                        outB16[tx] = fp32ToFp16(static_cast<float>(px[2]) * kInv255);
                    }
                } else {
                    float *outR = dstR32 + rowOffset;
                    float *outG = dstG32 + rowOffset;
                    float *outB = dstB32 + rowOffset;
                    for (; tx + 8 <= tileSize; tx += 8) {
                        const uint8x8x4_t rgba = vld4_u8(srcPtr + static_cast<size_t>(tx) * 4U);
                        const uint16x8_t r16 = vmovl_u8(rgba.val[0]);
                        const uint16x8_t g16 = vmovl_u8(rgba.val[1]);
                        const uint16x8_t b16 = vmovl_u8(rgba.val[2]);
                        vst1q_f32(outR + tx, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))), kInv255));
                        vst1q_f32(outR + tx + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16))), kInv255));
                        vst1q_f32(outG + tx, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))), kInv255));
                        vst1q_f32(outG + tx + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))), kInv255));
                        vst1q_f32(outB + tx, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))), kInv255));
                        vst1q_f32(outB + tx + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16))), kInv255));
                    }
                    for (; tx < tileSize; ++tx) {
                        const uint8_t *px = srcPtr + static_cast<size_t>(tx) * 4U;
                        outR[tx] = static_cast<float>(px[0]) * kInv255;
                        outG[tx] = static_cast<float>(px[1]) * kInv255;
                        outB[tx] = static_cast<float>(px[2]) * kInv255;
                    }
                }
                continue;
            }
#endif
            float *outR = writeFp16 ? tmpRowBuf.data() : (dstR32 + rowOffset);
            float *outG = writeFp16 ? (tmpRowBuf.data() + tileSize) : (dstG32 + rowOffset);
            float *outB = writeFp16 ? (tmpRowBuf.data() + static_cast<size_t>(tileSize) * 2U) : (dstB32 + rowOffset);
            for (int tx = 0; tx < tileSize; ++tx) {
                const int sx = contiguousX ? (srcX + tx) : clampedX[static_cast<size_t>(tx)];
                const uint8_t *px = row + static_cast<size_t>(sx) * 4U;
                outR[tx] = static_cast<float>(px[0]) * kInv255;
                outG[tx] = static_cast<float>(px[1]) * kInv255;
                outB[tx] = static_cast<float>(px[2]) * kInv255;
            }
            if (writeFp16) {
                convertFp32RowToFp16(outR, dstR16 + rowOffset, tileSize);
                convertFp32RowToFp16(outG, dstG16 + rowOffset, tileSize);
                convertFp32RowToFp16(outB, dstB16 + rowOffset, tileSize);
            }
        }
    } else {
        for (int ty = 0; ty < tileSize; ++ty) {
            const int sy = clampInt(srcY + ty, 0, srcH - 1);
            const uint8_t *row = srcBase + static_cast<size_t>(sy) * srcStride;
            const size_t rowOffset = static_cast<size_t>(ty) * static_cast<size_t>(tileSize);
            float *outR = writeFp16 ? tmpRowBuf.data() : (dstR32 + rowOffset);
            float *outG = writeFp16 ? (tmpRowBuf.data() + tileSize) : (dstG32 + rowOffset);
            float *outB = writeFp16 ? (tmpRowBuf.data() + static_cast<size_t>(tileSize) * 2U) : (dstB32 + rowOffset);
            for (int tx = 0; tx < tileSize; ++tx) {
                const int sx = contiguousX ? (srcX + tx) : clampedX[static_cast<size_t>(tx)];
                const uint8_t *px = row + static_cast<size_t>(sx) * 4U;
                const uint8_t a = px[3];
                if (a == 0) {
                    outR[tx] = 0.0f;
                    outG[tx] = 0.0f;
                    outB[tx] = 0.0f;
                } else if (a == 255) {
                    outR[tx] = static_cast<float>(px[0]) * kInv255;
                    outG[tx] = static_cast<float>(px[1]) * kInv255;
                    outB[tx] = static_cast<float>(px[2]) * kInv255;
                } else {
                    const float invA = 1.0f / static_cast<float>(a);
                    outR[tx] = clamp01(static_cast<float>(px[0]) * invA);
                    outG[tx] = clamp01(static_cast<float>(px[1]) * invA);
                    outB[tx] = clamp01(static_cast<float>(px[2]) * invA);
                }
            }
            if (writeFp16) {
                convertFp32RowToFp16(outR, dstR16 + rowOffset, tileSize);
                convertFp32RowToFp16(outG, dstG16 + rowOffset, tileSize);
                convertFp32RowToFp16(outB, dstB16 + rowOffset, tileSize);
            }
        }
    }

    srcGuard.unlock();
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeExtractTileToNchwFloat: bad_alloc");
        return JNI_FALSE;
    }
}

namespace {

constexpr jint kTileError = -1;
constexpr jint kTileNeural = 0;
constexpr jint kTileSolid = 1;
constexpr jint kTileSmooth = 2;

void extractLockedRectToPlanarSlot(
        const uint8_t *srcBase,
        uint32_t srcStride,
        int srcW,
        int srcH,
        int cropSrcX,
        int cropSrcY,
        void *dstRaw,
        int canvasSize,
        int slotX,
        int slotY,
        int slotW,
        int slotH,
        bool unpremultiply,
        bool writeFp16) {
    const size_t planePixels = static_cast<size_t>(canvasSize) * static_cast<size_t>(canvasSize);
    auto *dstR32 = writeFp16 ? nullptr : static_cast<float *>(dstRaw);
    float *dstG32 = writeFp16 ? nullptr : (dstR32 + planePixels);
    float *dstB32 = writeFp16 ? nullptr : (dstG32 + planePixels);
    auto *dstR16 = writeFp16 ? static_cast<uint16_t *>(dstRaw) : nullptr;
    uint16_t *dstG16 = writeFp16 ? (dstR16 + planePixels) : nullptr;
    uint16_t *dstB16 = writeFp16 ? (dstG16 + planePixels) : nullptr;

    const bool contiguousX = (cropSrcX >= 0 && cropSrcX + slotW <= srcW);
    std::vector<int> clampedX;
    if (!contiguousX) {
        clampedX.resize(static_cast<size_t>(slotW));
        for (int lx = 0; lx < slotW; ++lx) {
            clampedX[static_cast<size_t>(lx)] = clampInt(cropSrcX + lx, 0, srcW - 1);
        }
    }

    std::vector<float> tmpRowBuf;
    if (writeFp16) {
        tmpRowBuf.resize(static_cast<size_t>(slotW) * 3U);
    }

    for (int ly = 0; ly < slotH; ++ly) {
        const int sy = clampInt(cropSrcY + ly, 0, srcH - 1);
        const uint8_t *row = srcBase + static_cast<size_t>(sy) * srcStride;
        const size_t rowOffset =
                static_cast<size_t>(slotY + ly) * static_cast<size_t>(canvasSize) +
                static_cast<size_t>(slotX);

#if SR_USE_NEON
        if (!unpremultiply && contiguousX) {
            const uint8_t *srcPtr = row + static_cast<size_t>(cropSrcX) * 4U;
            int lx = 0;
            if (writeFp16) {
                uint16_t *outR16 = dstR16 + rowOffset;
                uint16_t *outG16 = dstG16 + rowOffset;
                uint16_t *outB16 = dstB16 + rowOffset;
                for (; lx + 8 <= slotW; lx += 8) {
                    const uint8x8x4_t rgba = vld4_u8(srcPtr + static_cast<size_t>(lx) * 4U);
                    const uint16x8_t r16 = vmovl_u8(rgba.val[0]);
                    const uint16x8_t g16 = vmovl_u8(rgba.val[1]);
                    const uint16x8_t b16 = vmovl_u8(rgba.val[2]);
                    const float32x4_t rLo = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))), kInv255);
                    const float32x4_t rHi = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16))), kInv255);
                    const float32x4_t gLo = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))), kInv255);
                    const float32x4_t gHi = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))), kInv255);
                    const float32x4_t bLo = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))), kInv255);
                    const float32x4_t bHi = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16))), kInv255);
                    vst1q_u16(outR16 + lx, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(rLo)), vreinterpret_u16_f16(vcvt_f16_f32(rHi))));
                    vst1q_u16(outG16 + lx, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(gLo)), vreinterpret_u16_f16(vcvt_f16_f32(gHi))));
                    vst1q_u16(outB16 + lx, vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(bLo)), vreinterpret_u16_f16(vcvt_f16_f32(bHi))));
                }
                for (; lx < slotW; ++lx) {
                    const uint8_t *px = srcPtr + static_cast<size_t>(lx) * 4U;
                    outR16[lx] = fp32ToFp16(static_cast<float>(px[0]) * kInv255);
                    outG16[lx] = fp32ToFp16(static_cast<float>(px[1]) * kInv255);
                    outB16[lx] = fp32ToFp16(static_cast<float>(px[2]) * kInv255);
                }
            } else {
                float *outR = dstR32 + rowOffset;
                float *outG = dstG32 + rowOffset;
                float *outB = dstB32 + rowOffset;
                for (; lx + 8 <= slotW; lx += 8) {
                    const uint8x8x4_t rgba = vld4_u8(srcPtr + static_cast<size_t>(lx) * 4U);
                    const uint16x8_t r16 = vmovl_u8(rgba.val[0]);
                    const uint16x8_t g16 = vmovl_u8(rgba.val[1]);
                    const uint16x8_t b16 = vmovl_u8(rgba.val[2]);
                    vst1q_f32(outR + lx, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))), kInv255));
                    vst1q_f32(outR + lx + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16))), kInv255));
                    vst1q_f32(outG + lx, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))), kInv255));
                    vst1q_f32(outG + lx + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))), kInv255));
                    vst1q_f32(outB + lx, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))), kInv255));
                    vst1q_f32(outB + lx + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16))), kInv255));
                }
                for (; lx < slotW; ++lx) {
                    const uint8_t *px = srcPtr + static_cast<size_t>(lx) * 4U;
                    outR[lx] = static_cast<float>(px[0]) * kInv255;
                    outG[lx] = static_cast<float>(px[1]) * kInv255;
                    outB[lx] = static_cast<float>(px[2]) * kInv255;
                }
            }
            continue;
        }
#endif
        float *outR = writeFp16 ? tmpRowBuf.data() : (dstR32 + rowOffset);
        float *outG = writeFp16 ? (tmpRowBuf.data() + slotW) : (dstG32 + rowOffset);
        float *outB = writeFp16 ? (tmpRowBuf.data() + static_cast<size_t>(slotW) * 2U) : (dstB32 + rowOffset);
        for (int lx = 0; lx < slotW; ++lx) {
            const int sx = contiguousX ? (cropSrcX + lx) : clampedX[static_cast<size_t>(lx)];
            const uint8_t *px = row + static_cast<size_t>(sx) * 4U;
            if (!unpremultiply) {
                outR[lx] = static_cast<float>(px[0]) * kInv255;
                outG[lx] = static_cast<float>(px[1]) * kInv255;
                outB[lx] = static_cast<float>(px[2]) * kInv255;
            } else {
                const uint8_t a = px[3];
                if (a == 0U) {
                    outR[lx] = 0.0f;
                    outG[lx] = 0.0f;
                    outB[lx] = 0.0f;
                } else if (a == 255U) {
                    outR[lx] = static_cast<float>(px[0]) * kInv255;
                    outG[lx] = static_cast<float>(px[1]) * kInv255;
                    outB[lx] = static_cast<float>(px[2]) * kInv255;
                } else {
                    const float invA = 1.0f / static_cast<float>(a);
                    outR[lx] = clamp01(static_cast<float>(px[0]) * invA);
                    outG[lx] = clamp01(static_cast<float>(px[1]) * invA);
                    outB[lx] = clamp01(static_cast<float>(px[2]) * invA);
                }
            }
        }
        if (writeFp16) {
            convertFp32RowToFp16(outR, dstR16 + rowOffset, slotW);
            convertFp32RowToFp16(outG, dstG16 + rowOffset, slotW);
            convertFp32RowToFp16(outB, dstB16 + rowOffset, slotW);
        }
    }
}

void fillPlanarConstantColor(
        void *dstRaw,
        int tileOutSize,
        bool writeFp16,
        float cR,
        float cG,
        float cB) {
    const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
    const float r = clamp01(cR);
    const float g = clamp01(cG);
    const float b = clamp01(cB);
    if (writeFp16) {
        auto *dst16 = static_cast<uint16_t *>(dstRaw);
        const uint16_t hR = fp32ToFp16(r);
        const uint16_t hG = fp32ToFp16(g);
        const uint16_t hB = fp32ToFp16(b);
#if SR_USE_NEON
        const uint16x8_t vR = vdupq_n_u16(hR);
        const uint16x8_t vG = vdupq_n_u16(hG);
        const uint16x8_t vB = vdupq_n_u16(hB);
        uint16_t *pR = dst16;
        uint16_t *pG = dst16 + planePixels;
        uint16_t *pB = dst16 + planePixels * 2U;
        size_t i = 0;
        for (; i + 8 <= planePixels; i += 8) {
            vst1q_u16(pR + i, vR);
            vst1q_u16(pG + i, vG);
            vst1q_u16(pB + i, vB);
        }
        for (; i < planePixels; ++i) {
            pR[i] = hR;
            pG[i] = hG;
            pB[i] = hB;
        }
#else
        std::fill(dst16, dst16 + planePixels, hR);
        std::fill(dst16 + planePixels, dst16 + planePixels * 2U, hG);
        std::fill(dst16 + planePixels * 2U, dst16 + planePixels * 3U, hB);
#endif
    } else {
        auto *dst32 = static_cast<float *>(dstRaw);
        std::fill(dst32, dst32 + planePixels, r);
        std::fill(dst32 + planePixels, dst32 + planePixels * 2U, g);
        std::fill(dst32 + planePixels * 2U, dst32 + planePixels * 3U, b);
    }
}

inline void catmullRomWeights(float t, float *w) {
    const float t2 = t * t;
    const float t3 = t2 * t;
    w[0] = -0.5f * t + t2 - 0.5f * t3;
    w[1] = 1.0f - 2.5f * t2 + 1.5f * t3;
    w[2] = 0.5f * t + 2.0f * t2 - 1.5f * t3;
    w[3] = -0.5f * t2 + 0.5f * t3;
}

} // namespace

JNIEXPORT jint JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeProbeAndExtractIfNeural(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jobject dstInputByteBuffer,
        jint srcX,
        jint srcY,
        jint tileSize,
        jboolean unpremultiplyAlpha,
        jboolean dstIsFp16,
        jfloatArray outSolidRgb) {
    if (srcBitmap == nullptr || dstInputByteBuffer == nullptr || tileSize < 8) {
        return kTileError;
    }

    const bool writeFp16 = (dstIsFp16 == JNI_TRUE);
    const jlong elemBytes = static_cast<jlong>(writeFp16 ? sizeof(uint16_t) : sizeof(float));
    void *dstRaw = env->GetDirectBufferAddress(dstInputByteBuffer);
    const jlong dstCapacity = env->GetDirectBufferCapacity(dstInputByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileSize) * static_cast<jlong>(tileSize) * 3LL * elemBytes;
    if (dstRaw == nullptr || dstCapacity < requiredBytes) {
        return kTileError;
    }

    AndroidBitmapInfo srcInfo{};
    if (AndroidBitmap_getInfo(env, srcBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        srcInfo.width == 0 || srcInfo.height == 0 ||
        srcInfo.stride < srcInfo.width * 4U) {
        return kTileError;
    }

    void *srcPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, srcBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcPixels == nullptr) {
        return kTileError;
    }
    ScopedBitmapUnlock srcGuard(env, srcBitmap);
    try {
    const int srcW = static_cast<int>(srcInfo.width);
    const int srcH = static_cast<int>(srcInfo.height);
    const uint32_t srcStride = srcInfo.stride;
    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);
    const bool unpremul = (unpremultiplyAlpha == JNI_TRUE);
    const bool contiguousX = (srcX >= 0 && srcX + tileSize <= srcW);

    std::vector<int> clampedX;
    if (!contiguousX) {
        clampedX.resize(static_cast<size_t>(tileSize));
        for (int tx = 0; tx < tileSize; ++tx) {
            clampedX[static_cast<size_t>(tx)] = clampInt(srcX + tx, 0, srcW - 1);
        }
    }

    uint8_t minR = 255U, maxR = 0U;
    uint8_t minG = 255U, maxG = 0U;
    uint8_t minB = 255U, maxB = 0U;
    uint8_t minA = 255U, maxA = 0U;
    uint64_t sumR = 0ULL, sumG = 0ULL, sumB = 0ULL;
    uint64_t lapSum = 0ULL;

    std::vector<uint8_t> lumaRows(static_cast<size_t>(tileSize) * 3U, 0U);
    bool earlyNeural = false;

    for (int ty = 0; ty < tileSize && !earlyNeural; ++ty) {
        const int sy = clampInt(srcY + ty, 0, srcH - 1);
        const uint8_t *row = srcBase + static_cast<size_t>(sy) * srcStride;
        uint8_t *yRow = lumaRows.data() + static_cast<size_t>(ty % 3) * static_cast<size_t>(tileSize);

        for (int tx = 0; tx < tileSize; ++tx) {
            const int sx = contiguousX ? (srcX + tx) : clampedX[static_cast<size_t>(tx)];
            const uint8_t *px = row + static_cast<size_t>(sx) * 4U;
            const uint8_t r = px[0];
            const uint8_t g = px[1];
            const uint8_t b = px[2];
            const uint8_t a = px[3];

            if (r < minR) minR = r;
            if (r > maxR) maxR = r;
            if (g < minG) minG = g;
            if (g > maxG) maxG = g;
            if (b < minB) minB = b;
            if (b > maxB) maxB = b;
            if (a < minA) minA = a;
            if (a > maxA) maxA = a;

            if (unpremul && static_cast<int>(maxA) - static_cast<int>(minA) > 1) {
                earlyNeural = true;
                break;
            }
            sumR += r;
            sumG += g;
            sumB += b;
            yRow[tx] = static_cast<uint8_t>(
                    (77U * static_cast<uint32_t>(r) +
                     150U * static_cast<uint32_t>(g) +
                     29U * static_cast<uint32_t>(b) + 128U) >> 8U);
        }

        if (!earlyNeural && ty >= 2) {
            const uint8_t *yPrev = lumaRows.data() + static_cast<size_t>((ty - 2) % 3) * static_cast<size_t>(tileSize);
            const uint8_t *yCur = lumaRows.data() + static_cast<size_t>((ty - 1) % 3) * static_cast<size_t>(tileSize);
            const uint8_t *yNext = yRow;
            for (int tx = 1; tx < tileSize - 1; ++tx) {
                const int c = static_cast<int>(yCur[tx]);
                const int l = static_cast<int>(yCur[tx - 1]);
                const int r = static_cast<int>(yCur[tx + 1]);
                const int u = static_cast<int>(yPrev[tx]);
                const int d = static_cast<int>(yNext[tx]);
                const int grad = std::abs(r - l) + std::abs(d - u);
                if (grad > 10) {
                    earlyNeural = true;
                    break;
                }
                int mn = c;
                int mx = c;
                const int n8[8] = {
                    static_cast<int>(yPrev[tx - 1]), u, static_cast<int>(yPrev[tx + 1]),
                    l, r,
                    static_cast<int>(yNext[tx - 1]), d, static_cast<int>(yNext[tx + 1])
                };
                for (int k = 0; k < 8; ++k) {
                    if (n8[k] < mn) mn = n8[k];
                    if (n8[k] > mx) mx = n8[k];
                }
                if (mx - mn > 6) {
                    earlyNeural = true;
                    break;
                }
                lapSum += static_cast<uint64_t>(std::abs(4 * c - l - r - u - d));
            }
        }
    }

    if (!earlyNeural) {
        if (unpremul && maxA == 0U) {
            srcGuard.unlock();
            if (outSolidRgb != nullptr && env->GetArrayLength(outSolidRgb) >= 3) {
                const jfloat zeros[3] = {0.0f, 0.0f, 0.0f};
                env->SetFloatArrayRegion(outSolidRgb, 0, 3, zeros);
            }
            return kTileSolid;
        }
        const bool alphaUniform = !unpremul || (minA == maxA && (minA == 255U || minA > 0U));
        if (alphaUniform &&
            static_cast<int>(maxR) - static_cast<int>(minR) <= 2 &&
            static_cast<int>(maxG) - static_cast<int>(minG) <= 2 &&
            static_cast<int>(maxB) - static_cast<int>(minB) <= 2) {
            const double totalPx = static_cast<double>(tileSize) * static_cast<double>(tileSize);
            const double denom = (unpremul && minA < 255U) ? (totalPx * static_cast<double>(minA)) : (totalPx * 255.0);
            const jfloat rgb[3] = {
                clamp01(static_cast<float>(static_cast<double>(sumR) / denom)),
                clamp01(static_cast<float>(static_cast<double>(sumG) / denom)),
                clamp01(static_cast<float>(static_cast<double>(sumB) / denom)),
            };
            srcGuard.unlock();
            if (outSolidRgb != nullptr && env->GetArrayLength(outSolidRgb) >= 3) {
                env->SetFloatArrayRegion(outSolidRgb, 0, 3, rgb);
            }
            return kTileSolid;
        }

        const uint64_t interiorCount =
                static_cast<uint64_t>(tileSize - 2) * static_cast<uint64_t>(tileSize - 2);
        // Mean Laplacian <= 1.2 guarantees zero fine texture or halftone screentone dots.
        if ((!unpremul || minA == 255U) && lapSum * 5ULL <= interiorCount * 6ULL) {
            srcGuard.unlock();
            return kTileSmooth;
        }
    }

    extractLockedRectToPlanarSlot(
            srcBase,
            srcStride,
            srcW,
            srcH,
            srcX,
            srcY,
            dstRaw,
            tileSize,
            0,
            0,
            tileSize,
            tileSize,
            unpremul,
            writeFp16);
    srcGuard.unlock();
    return kTileNeural;
    } catch (const std::bad_alloc &) {
        LOGE("nativeProbeAndExtractIfNeural: bad_alloc");
        return kTileError;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeSynthesizeBypassTile(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jobject dstOutputByteBuffer,
        jint srcX,
        jint srcY,
        jint tileSize,
        jint tileOutSize,
        jboolean unpremultiplyAlpha,
        jboolean dstIsFp16,
        jint mode,
        jfloat solidR,
        jfloat solidG,
        jfloat solidB) {
    if (dstOutputByteBuffer == nullptr || tileSize <= 0 || tileOutSize <= 0) {
        return JNI_FALSE;
    }
    const bool writeFp16 = (dstIsFp16 == JNI_TRUE);
    const jlong elemBytes = static_cast<jlong>(writeFp16 ? sizeof(uint16_t) : sizeof(float));
    void *dstRaw = env->GetDirectBufferAddress(dstOutputByteBuffer);
    const jlong dstCapacity = env->GetDirectBufferCapacity(dstOutputByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileOutSize) * static_cast<jlong>(tileOutSize) * 3LL * elemBytes;
    if (dstRaw == nullptr || dstCapacity < requiredBytes) {
        return JNI_FALSE;
    }

    if (mode == kTileSolid) {
        fillPlanarConstantColor(dstRaw, tileOutSize, writeFp16, solidR, solidG, solidB);
        return JNI_TRUE;
    }
    if (mode != kTileSmooth || srcBitmap == nullptr) {
        return JNI_FALSE;
    }

    AndroidBitmapInfo srcInfo{};
    if (AndroidBitmap_getInfo(env, srcBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        srcInfo.width == 0 || srcInfo.height == 0 ||
        srcInfo.stride < srcInfo.width * 4U) {
        return JNI_FALSE;
    }
    void *srcPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, srcBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcPixels == nullptr) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock srcGuard(env, srcBitmap);
    try {
    const int srcW = static_cast<int>(srcInfo.width);
    const int srcH = static_cast<int>(srcInfo.height);
    const uint32_t srcStride = srcInfo.stride;
    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);
    const bool unpremul = (unpremultiplyAlpha == JNI_TRUE);

    const float ratio = static_cast<float>(tileSize) / static_cast<float>(tileOutSize);
    std::vector<int> ixLut(static_cast<size_t>(tileOutSize) * 4U);
    std::vector<float> wxLut(static_cast<size_t>(tileOutSize) * 4U);
    for (int u = 0; u < tileOutSize; ++u) {
        const float fx = static_cast<float>(srcX) + (static_cast<float>(u) + 0.5f) * ratio - 0.5f;
        const int ix = static_cast<int>(std::floor(fx));
        const float tx = fx - static_cast<float>(ix);
        float w[4];
        catmullRomWeights(tx, w);
        for (int k = 0; k < 4; ++k) {
            ixLut[static_cast<size_t>(u) * 4U + static_cast<size_t>(k)] = clampInt(ix - 1 + k, 0, srcW - 1);
            wxLut[static_cast<size_t>(u) * 4U + static_cast<size_t>(k)] = w[k];
        }
    }

    // 4-row ring cache of horizontally interpolated planar RGB rows [4][3][tileOutSize].
    const size_t rowFloats = static_cast<size_t>(tileOutSize);
    std::vector<float> hRing(4U * 3U * rowFloats, 0.0f);
    int cachedSy[4] = {-999999, -999999, -999999, -999999};

    auto getHorizRow = [&](int sy, int ringSlot) -> const float * {
        const int clampedSy = clampInt(sy, 0, srcH - 1);
        float *slotBase = hRing.data() + static_cast<size_t>(ringSlot) * 3U * rowFloats;
        if (cachedSy[ringSlot] == clampedSy) {
            return slotBase;
        }
        cachedSy[ringSlot] = clampedSy;
        float *rOut = slotBase;
        float *gOut = slotBase + rowFloats;
        float *bOut = slotBase + rowFloats * 2U;
        const uint8_t *sRow = srcBase + static_cast<size_t>(clampedSy) * srcStride;

        for (int u = 0; u < tileOutSize; ++u) {
            const int *ix = ixLut.data() + static_cast<size_t>(u) * 4U;
            const float *wx = wxLut.data() + static_cast<size_t>(u) * 4U;
            float accR = 0.0f, accG = 0.0f, accB = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const uint8_t *p = sRow + static_cast<size_t>(ix[k]) * 4U;
                float pr = static_cast<float>(p[0]) * kInv255;
                float pg = static_cast<float>(p[1]) * kInv255;
                float pb = static_cast<float>(p[2]) * kInv255;
                if (unpremul) {
                    const uint8_t a = p[3];
                    if (a == 0U) {
                        pr = 0.0f; pg = 0.0f; pb = 0.0f;
                    } else if (a < 255U) {
                        const float scaleA = 255.0f / static_cast<float>(a);
                        pr = clamp01(pr * scaleA);
                        pg = clamp01(pg * scaleA);
                        pb = clamp01(pb * scaleA);
                    }
                }
                accR += wx[k] * pr;
                accG += wx[k] * pg;
                accB += wx[k] * pb;
            }
            rOut[u] = accR;
            gOut[u] = accG;
            bOut[u] = accB;
        }
        return slotBase;
    };

    const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
    auto *dstR32 = writeFp16 ? nullptr : static_cast<float *>(dstRaw);
    float *dstG32 = writeFp16 ? nullptr : (dstR32 + planePixels);
    float *dstB32 = writeFp16 ? nullptr : (dstG32 + planePixels);
    auto *dstR16 = writeFp16 ? static_cast<uint16_t *>(dstRaw) : nullptr;
    uint16_t *dstG16 = writeFp16 ? (dstR16 + planePixels) : nullptr;
    uint16_t *dstB16 = writeFp16 ? (dstG16 + planePixels) : nullptr;
    std::vector<float> tmpOutRow;
    if (writeFp16) {
        tmpOutRow.resize(rowFloats * 3U);
    }

    for (int v = 0; v < tileOutSize; ++v) {
        const float fy = static_cast<float>(srcY) + (static_cast<float>(v) + 0.5f) * ratio - 0.5f;
        const int iy = static_cast<int>(std::floor(fy));
        const float ty = fy - static_cast<float>(iy);
        float wy[4];
        catmullRomWeights(ty, wy);

        const float *rows[4];
        for (int k = 0; k < 4; ++k) {
            const int sy = iy - 1 + k;
            rows[k] = getHorizRow(sy, ((sy % 4) + 4) % 4);
        }

        const size_t outOff = static_cast<size_t>(v) * rowFloats;
        float *outR = writeFp16 ? tmpOutRow.data() : (dstR32 + outOff);
        float *outG = writeFp16 ? (tmpOutRow.data() + rowFloats) : (dstG32 + outOff);
        float *outB = writeFp16 ? (tmpOutRow.data() + rowFloats * 2U) : (dstB32 + outOff);

        for (int c = 0; c < 3; ++c) {
            float *dstC = (c == 0) ? outR : ((c == 1) ? outG : outB);
            const size_t cOff = static_cast<size_t>(c) * rowFloats;
            const float *r0 = rows[0] + cOff;
            const float *r1 = rows[1] + cOff;
            const float *r2 = rows[2] + cOff;
            const float *r3 = rows[3] + cOff;
            int u = 0;
#if SR_USE_NEON
            const float32x4_t zero = vdupq_n_f32(0.0f);
            const float32x4_t one = vdupq_n_f32(1.0f);
            for (; u + 4 <= tileOutSize; u += 4) {
                float32x4_t acc = vmulq_n_f32(vld1q_f32(r0 + u), wy[0]);
                acc = vfmaq_n_f32(acc, vld1q_f32(r1 + u), wy[1]);
                acc = vfmaq_n_f32(acc, vld1q_f32(r2 + u), wy[2]);
                acc = vfmaq_n_f32(acc, vld1q_f32(r3 + u), wy[3]);
                vst1q_f32(dstC + u, vminq_f32(one, vmaxq_f32(zero, acc)));
            }
#endif
            for (; u < tileOutSize; ++u) {
                dstC[u] = clamp01(wy[0] * r0[u] + wy[1] * r1[u] + wy[2] * r2[u] + wy[3] * r3[u]);
            }
        }

        if (writeFp16) {
            convertFp32RowToFp16(outR, dstR16 + outOff, tileOutSize);
            convertFp32RowToFp16(outG, dstG16 + outOff, tileOutSize);
            convertFp32RowToFp16(outB, dstB16 + outOff, tileOutSize);
        }
    }

    srcGuard.unlock();
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeSynthesizeBypassTile: bad_alloc");
        return JNI_FALSE;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeExtractAtlasPatchesToNchw(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jobject dstByteBuffer,
        jint tileSize,
        jintArray patchRects,
        jint patchCount,
        jboolean unpremultiplyAlpha,
        jboolean dstIsFp16) {
    if (srcBitmap == nullptr || dstByteBuffer == nullptr || patchRects == nullptr ||
        tileSize <= 0 || patchCount <= 0) {
        return JNI_FALSE;
    }

    const jsize rectLen = env->GetArrayLength(patchRects);
    if (rectLen < patchCount * 6) {
        return JNI_FALSE;
    }
    try {
    std::vector<jint> rects(static_cast<size_t>(patchCount) * 6U);
    env->GetIntArrayRegion(patchRects, 0, patchCount * 6, rects.data());
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return JNI_FALSE;
    }

    const bool writeFp16 = (dstIsFp16 == JNI_TRUE);
    const jlong elemBytes = static_cast<jlong>(writeFp16 ? sizeof(uint16_t) : sizeof(float));
    void *dstRaw = env->GetDirectBufferAddress(dstByteBuffer);
    const jlong dstCapacity = env->GetDirectBufferCapacity(dstByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileSize) * static_cast<jlong>(tileSize) * 3LL * elemBytes;
    if (dstRaw == nullptr || dstCapacity < requiredBytes) {
        return JNI_FALSE;
    }

    AndroidBitmapInfo srcInfo{};
    if (AndroidBitmap_getInfo(env, srcBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        srcInfo.width == 0 || srcInfo.height == 0 ||
        srcInfo.stride < srcInfo.width * 4U) {
        return JNI_FALSE;
    }

    void *srcPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, srcBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcPixels == nullptr) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock srcGuard(env, srcBitmap);
    // Zero-initialize background canvas in case fewer than 4 quadrants are occupied (e.g., K=3).
    std::memset(dstRaw, 0, static_cast<size_t>(requiredBytes));

    const int srcW = static_cast<int>(srcInfo.width);
    const int srcH = static_cast<int>(srcInfo.height);
    const uint32_t srcStride = srcInfo.stride;
    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);
    const bool unpremul = (unpremultiplyAlpha == JNI_TRUE);

    for (int i = 0; i < patchCount; ++i) {
        const size_t base = static_cast<size_t>(i) * 6U;
        const int slotX = rects[base + 0U];
        const int slotY = rects[base + 1U];
        const int slotW = rects[base + 2U];
        const int slotH = rects[base + 3U];
        const int cropSrcX = rects[base + 4U];
        const int cropSrcY = rects[base + 5U];
        if (slotX < 0 || slotY < 0 || slotW <= 0 || slotH <= 0 ||
            slotX + slotW > tileSize || slotY + slotH > tileSize) {
            srcGuard.unlock();
            return JNI_FALSE;
        }
        extractLockedRectToPlanarSlot(
                srcBase,
                srcStride,
                srcW,
                srcH,
                cropSrcX,
                cropSrcY,
                dstRaw,
                tileSize,
                slotX,
                slotY,
                slotW,
                slotH,
                unpremul,
                writeFp16);
    }

    srcGuard.unlock();
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeExtractAtlasPatchesToNchw: bad_alloc");
        return JNI_FALSE;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeBlendTileRowStripToBitmap(
        JNIEnv *env,
        jclass,
        jobject srcByteBuffer,
        jobject srcBitmap,
        jobject dstBitmap,
        jint tileOutSize,
        jint overlapOut,
        jint dstX,
        jint dstY,
        jint validX0,
        jint validY0,
        jint validW,
        jint validH,
        jboolean hasLeftOverlap,
        jboolean hasTopOverlap,
        jboolean keepRightOverlap,
        jboolean keepBottomOverlap,
        jboolean applyAlphaFromSrc,
        jlong stripHandle,
        jbyteArray maskBlocks,
        jint maskBw,
        jint maskBh,
        jint blockOutSize,
        jboolean srcIsFp16) {
    if (srcByteBuffer == nullptr || dstBitmap == nullptr || tileOutSize <= 0 ||
        validW <= 0 || validH <= 0 || overlapOut < 0 ||
        validX0 < 0 || validY0 < 0 ||
        validX0 + validW > tileOutSize || validY0 + validH > tileOutSize) {
        return JNI_FALSE;
    }

    try {
    BlockMaskSampler mask{};
    if (!mask.init(env, maskBlocks, maskBw, maskBh, blockOutSize)) {
        return JNI_FALSE;
    }

    const bool needStrip =
            (hasLeftOverlap == JNI_TRUE) || (hasTopOverlap == JNI_TRUE) ||
            (keepRightOverlap == JNI_TRUE) || (keepBottomOverlap == JNI_TRUE);
    if (needStrip && overlapOut <= 0) {
        return JNI_FALSE;
    }

    const int emitW = (keepRightOverlap == JNI_TRUE) ? (validW - overlapOut) : validW;
    const int emitH = (keepBottomOverlap == JNI_TRUE) ? (validH - overlapOut) : validH;
    if (emitW < 0 || emitH < 0) {
        return JNI_FALSE;
    }
    if ((hasLeftOverlap == JNI_TRUE && emitW < overlapOut) ||
        (hasTopOverlap == JNI_TRUE && emitH < overlapOut)) {
        if ((hasLeftOverlap == JNI_TRUE && validW < overlapOut) ||
            (hasTopOverlap == JNI_TRUE && validH < overlapOut)) {
            return JNI_FALSE;
        }
    }

    const bool readFp16 = (srcIsFp16 == JNI_TRUE);
    const jlong elemBytes = static_cast<jlong>(readFp16 ? sizeof(uint16_t) : sizeof(float));
    const void *srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
    const jlong srcCapacity = env->GetDirectBufferCapacity(srcByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileOutSize) * static_cast<jlong>(tileOutSize) * 3LL * elemBytes;
    if (srcRaw == nullptr || srcCapacity < requiredBytes) {
        LOGE("blendTile: invalid DirectByteBuffer addr=%p cap=%lld need=%lld",
             srcRaw, static_cast<long long>(srcCapacity), static_cast<long long>(requiredBytes));
        return JNI_FALSE;
    }

    AndroidBitmapInfo dstInfo{};
    if (AndroidBitmap_getInfo(env, dstBitmap, &dstInfo) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return JNI_FALSE;
    }
    if (dstInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        dstInfo.width == 0 ||
        dstInfo.height == 0 ||
        dstInfo.stride < dstInfo.width * 4U) {
        return JNI_FALSE;
    }

    const int dstW = static_cast<int>(dstInfo.width);
    const int dstH = static_cast<int>(dstInfo.height);
    if (dstX < 0 || dstY < 0 || dstX + emitW > dstW || dstY + emitH > dstH) {
        LOGE("blendTile: dst bounds mismatch dst=(%d,%d) emit=(%d,%d) img=(%d,%d)",
             dstX, dstY, emitW, emitH, dstW, dstH);
        return JNI_FALSE;
    }
    if (keepBottomOverlap == JNI_TRUE && dstX + emitW > dstW) {
        return JNI_FALSE;
    }

    SrStripContext *ctx = nullptr;
    if (needStrip) {
        if (stripHandle == 0) {
            return JNI_FALSE;
        }
        ctx = reinterpret_cast<SrStripContext *>(stripHandle);
        if (!ctx->ensureCapacity(dstW, tileOutSize, overlapOut)) {
            return JNI_FALSE;
        }
    }

    AndroidBitmapInfo srcInfo{};
    void *srcPixels = nullptr;
    ScopedBitmapUnlock srcGuard;
    if (applyAlphaFromSrc == JNI_TRUE) {
        if (srcBitmap == nullptr ||
            AndroidBitmap_getInfo(env, srcBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
            srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            srcInfo.width == 0 || srcInfo.height == 0 ||
            srcInfo.stride < srcInfo.width * 4U ||
            AndroidBitmap_lockPixels(env, srcBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
            srcPixels == nullptr) {
            return JNI_FALSE;
        }
        srcGuard.lock(env, srcBitmap);
    }

    void *dstPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        dstPixels == nullptr) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock dstGuard(env, dstBitmap);

    const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
    std::vector<float> fp16RowScratch;
    if (readFp16) {
        fp16RowScratch.resize(static_cast<size_t>(validW) * 3U);
    }

    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);
    auto *dstBase = static_cast<uint8_t *>(dstPixels);
    const int srcImgW = static_cast<int>(srcInfo.width);
    const int srcImgH = static_cast<int>(srcInfo.height);
    const uint32_t srcStride = srcInfo.stride;
    const uint32_t dstStride = dstInfo.stride;

    const int rowStripWidth = ctx != nullptr ? ctx->maxOutputWidth : dstW;
    const float *weights = (ctx != nullptr && !ctx->weights.empty()) ? ctx->weights.data() : nullptr;
    const float invScaleX = (applyAlphaFromSrc == JNI_TRUE && dstW > 0)
            ? (static_cast<float>(srcImgW) / static_cast<float>(dstW))
            : 0.5f;
    const float invScaleY = (applyAlphaFromSrc == JNI_TRUE && dstH > 0)
            ? (static_cast<float>(srcImgH) / static_cast<float>(dstH))
            : 0.5f;

    for (int r = 0; r < validH; ++r) {
        const BlockMaskSampler::RowState maskRow = mask.prepareRow(dstY + r);
        const size_t srcRowBase =
                static_cast<size_t>(validY0 + r) * static_cast<size_t>(tileOutSize) +
                static_cast<size_t>(validX0);
        const float *rowR = nullptr;
        const float *rowG = nullptr;
        const float *rowB = nullptr;
        loadPlanarRowFp32(
                srcRaw,
                planePixels,
                srcRowBase,
                validW,
                readFp16,
                readFp16 ? fp16RowScratch.data() : nullptr,
                readFp16 ? (fp16RowScratch.data() + validW) : nullptr,
                readFp16 ? (fp16RowScratch.data() + static_cast<size_t>(validW) * 2U) : nullptr,
                &rowR,
                &rowG,
                &rowB);

        const bool writingToDst = (r < emitH);
        const bool blendTopRow = (hasTopOverlap == JNI_TRUE) && (r < overlapOut);
        uint8_t *dstRow = writingToDst
                ? (dstBase + static_cast<size_t>(dstY + r) * dstStride + static_cast<size_t>(dstX) * 4U)
                : nullptr;
        float *topStripRow = blendTopRow
                ? (ctx->rowStrip.data() +
                   (static_cast<size_t>(r) * static_cast<size_t>(rowStripWidth) + static_cast<size_t>(dstX)) * 3U)
                : nullptr;
        float *saveBottomRow = !writingToDst
                ? (ctx->rowStrip.data() +
                   (static_cast<size_t>(r - emitH) * static_cast<size_t>(rowStripWidth) + static_cast<size_t>(dstX)) * 3U)
                : nullptr;
        const float *leftColRow = (hasLeftOverlap == JNI_TRUE)
                ? (ctx->colOverlap.data() +
                   static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 3U)
                : nullptr;

        const float wy = blendTopRow ? weights[r] : 1.0f;
        const float oneMinusWy = 1.0f - wy;

        std::vector<float> tmpRight;
        if (keepRightOverlap == JNI_TRUE && emitW < overlapOut) {
            tmpRight.resize(static_cast<size_t>(overlapOut) * 3U);
            for (int k = 0; k < overlapOut; ++k) {
                const size_t sIdx = static_cast<size_t>(emitW + k);
                tmpRight[static_cast<size_t>(k) * 3U + 0U] = clamp01(rowR[sIdx]);
                tmpRight[static_cast<size_t>(k) * 3U + 1U] = clamp01(rowG[sIdx]);
                tmpRight[static_cast<size_t>(k) * 3U + 2U] = clamp01(rowB[sIdx]);
            }
        }

        for (int xLocal = 0; xLocal < emitW; ++xLocal) {
            const size_t sIdx = static_cast<size_t>(xLocal);
            float hr = clamp01(rowR[sIdx]);
            float hg = clamp01(rowG[sIdx]);
            float hb = clamp01(rowB[sIdx]);

            if (hasLeftOverlap == JNI_TRUE && xLocal < overlapOut) {
                const float wx = weights[xLocal];
                const float oneMinusWx = 1.0f - wx;
                const size_t cIdx = static_cast<size_t>(xLocal) * 3U;
                hr = leftColRow[cIdx + 0U] * oneMinusWx + hr * wx;
                hg = leftColRow[cIdx + 1U] * oneMinusWx + hg * wx;
                hb = leftColRow[cIdx + 2U] * oneMinusWx + hb * wx;
            }

            if (writingToDst) {
                float vr = hr;
                float vg = hg;
                float vb = hb;
                if (blendTopRow) {
                    const size_t tIdx = static_cast<size_t>(xLocal) * 3U;
                    vr = topStripRow[tIdx + 0U] * oneMinusWy + hr * wy;
                    vg = topStripRow[tIdx + 1U] * oneMinusWy + hg * wy;
                    vb = topStripRow[tIdx + 2U] * oneMinusWy + hb * wy;
                }

                uint8_t *outPx = dstRow + static_cast<size_t>(xLocal) * 4U;
                if (mask.enabled) {
                    const float m = mask.sample(maskRow, dstX + xLocal);
                    if (m > 0.0f) {
                        blendWeightedPixelToDst(
                                outPx,
                                m * clamp01(vr),
                                m * clamp01(vg),
                                m * clamp01(vb),
                                m,
                                applyAlphaFromSrc == JNI_TRUE,
                                srcBase,
                                srcStride,
                                srcImgW,
                                srcImgH,
                                dstX + xLocal,
                                dstY + r,
                                invScaleX,
                                invScaleY);
                    }
                } else if (applyAlphaFromSrc == JNI_FALSE) {
                    outPx[0] = floatToUint8(vr);
                    outPx[1] = floatToUint8(vg);
                    outPx[2] = floatToUint8(vb);
                    outPx[3] = 255;
                } else {
                    const uint8_t aOut = sampleBilinearAlpha(
                            srcBase, srcStride, srcImgW, srcImgH, dstX + xLocal, dstY + r, invScaleX, invScaleY);
                    if (aOut == 0) {
                        outPx[0] = 0;
                        outPx[1] = 0;
                        outPx[2] = 0;
                        outPx[3] = 0;
                    } else if (aOut == 255) {
                        outPx[0] = floatToUint8(vr);
                        outPx[1] = floatToUint8(vg);
                        outPx[2] = floatToUint8(vb);
                        outPx[3] = 255;
                    } else {
                        const float aScale = static_cast<float>(aOut);
                        outPx[0] = static_cast<uint8_t>(clampInt(static_cast<int>(clamp01(vr) * aScale + 0.5f), 0, aOut));
                        outPx[1] = static_cast<uint8_t>(clampInt(static_cast<int>(clamp01(vg) * aScale + 0.5f), 0, aOut));
                        outPx[2] = static_cast<uint8_t>(clampInt(static_cast<int>(clamp01(vb) * aScale + 0.5f), 0, aOut));
                        outPx[3] = aOut;
                    }
                }
            } else {
                const size_t bIdx = static_cast<size_t>(xLocal) * 3U;
                saveBottomRow[bIdx + 0U] = hr;
                saveBottomRow[bIdx + 1U] = hg;
                saveBottomRow[bIdx + 2U] = hb;
            }
        }

        if (keepRightOverlap == JNI_TRUE) {
            float *dstColRow = ctx->colOverlap.data() +
                               static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 3U;
            if (!tmpRight.empty()) {
                std::copy(tmpRight.begin(), tmpRight.end(), dstColRow);
            } else {
                for (int k = 0; k < overlapOut; ++k) {
                    const size_t sIdx = static_cast<size_t>(emitW + k);
                    const size_t dIdx = static_cast<size_t>(k) * 3U;
                    dstColRow[dIdx + 0U] = clamp01(rowR[sIdx]);
                    dstColRow[dIdx + 1U] = clamp01(rowG[sIdx]);
                    dstColRow[dIdx + 2U] = clamp01(rowB[sIdx]);
                }
            }
        }
    }

    dstGuard.unlock();
    srcGuard.unlock();
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeBlendTileRowStripToBitmap: bad_alloc");
        return JNI_FALSE;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeBlendRoiToBitmap(
        JNIEnv *env,
        jclass,
        jobject srcByteBuffer,
        jobject srcBitmap,
        jobject dstBitmap,
        jint tileOutSize,
        jint overlapOut,
        jint dstX,
        jint dstY,
        jint validX0,
        jint validY0,
        jint validW,
        jint validH,
        jboolean featherLeft,
        jboolean featherTop,
        jboolean featherRight,
        jboolean featherBottom,
        jboolean applyAlphaFromSrc,
        jbyteArray maskBlocks,
        jint maskBw,
        jint maskBh,
        jint blockOutSize,
        jboolean srcIsFp16) {
    if (srcByteBuffer == nullptr || dstBitmap == nullptr || tileOutSize <= 0 ||
        overlapOut < 0 || validW <= 0 || validH <= 0 ||
        validX0 < 0 || validY0 < 0 ||
        validX0 + validW > tileOutSize || validY0 + validH > tileOutSize) {
        return JNI_FALSE;
    }

    try {
    BlockMaskSampler mask{};
    if (!mask.init(env, maskBlocks, maskBw, maskBh, blockOutSize)) {
        return JNI_FALSE;
    }

    const bool readFp16 = (srcIsFp16 == JNI_TRUE);
    const jlong elemBytes = static_cast<jlong>(readFp16 ? sizeof(uint16_t) : sizeof(float));
    const void *srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
    const jlong srcCapacity = env->GetDirectBufferCapacity(srcByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileOutSize) * static_cast<jlong>(tileOutSize) * 3LL * elemBytes;
    if (srcRaw == nullptr || srcCapacity < requiredBytes) {
        return JNI_FALSE;
    }

    AndroidBitmapInfo dstInfo{};
    if (AndroidBitmap_getInfo(env, dstBitmap, &dstInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        dstInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        dstInfo.width == 0 || dstInfo.height == 0 ||
        dstInfo.stride < dstInfo.width * 4U) {
        return JNI_FALSE;
    }
    const int dstW = static_cast<int>(dstInfo.width);
    const int dstH = static_cast<int>(dstInfo.height);
    if (dstX < 0 || dstY < 0 || dstX + validW > dstW || dstY + validH > dstH) {
        return JNI_FALSE;
    }

    AndroidBitmapInfo srcInfo{};
    void *srcPixels = nullptr;
    ScopedBitmapUnlock srcGuard;
    if (applyAlphaFromSrc == JNI_TRUE) {
        if (srcBitmap == nullptr ||
            AndroidBitmap_getInfo(env, srcBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
            srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            srcInfo.width == 0 || srcInfo.height == 0 ||
            srcInfo.stride < srcInfo.width * 4U ||
            AndroidBitmap_lockPixels(env, srcBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
            srcPixels == nullptr) {
            return JNI_FALSE;
        }
        srcGuard.lock(env, srcBitmap);
    }

    void *dstPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        dstPixels == nullptr) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock dstGuard(env, dstBitmap);

    const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
    std::vector<float> fp16RowScratch;
    if (readFp16) {
        fp16RowScratch.resize(static_cast<size_t>(validW) * 3U);
    }

    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);
    auto *dstBase = static_cast<uint8_t *>(dstPixels);
    const int srcImgW = static_cast<int>(srcInfo.width);
    const int srcImgH = static_cast<int>(srcInfo.height);
    const uint32_t srcStride = srcInfo.stride;
    const uint32_t dstStride = dstInfo.stride;
    const float invScaleX = (applyAlphaFromSrc == JNI_TRUE && dstW > 0)
            ? (static_cast<float>(srcImgW) / static_cast<float>(dstW))
            : 0.5f;
    const float invScaleY = (applyAlphaFromSrc == JNI_TRUE && dstH > 0)
            ? (static_cast<float>(srcImgH) / static_cast<float>(dstH))
            : 0.5f;
    const float invOverlap = overlapOut > 0 ? (1.0f / static_cast<float>(overlapOut)) : 0.0f;

    for (int r = 0; r < validH; ++r) {
        const BlockMaskSampler::RowState maskRow = mask.prepareRow(dstY + r);
        float wy = 1.0f;
        if (overlapOut > 0) {
            if (featherTop == JNI_TRUE && r < overlapOut) {
                wy = std::min(wy, (static_cast<float>(r) + 0.5f) * invOverlap);
            }
            if (featherBottom == JNI_TRUE && r >= validH - overlapOut) {
                const int d = (validH - 1) - r;
                wy = std::min(wy, (static_cast<float>(d) + 0.5f) * invOverlap);
            }
        }

        const size_t srcRowBase =
                static_cast<size_t>(validY0 + r) * static_cast<size_t>(tileOutSize) +
                static_cast<size_t>(validX0);
        const float *rowR = nullptr;
        const float *rowG = nullptr;
        const float *rowB = nullptr;
        loadPlanarRowFp32(
                srcRaw,
                planePixels,
                srcRowBase,
                validW,
                readFp16,
                readFp16 ? fp16RowScratch.data() : nullptr,
                readFp16 ? (fp16RowScratch.data() + validW) : nullptr,
                readFp16 ? (fp16RowScratch.data() + static_cast<size_t>(validW) * 2U) : nullptr,
                &rowR,
                &rowG,
                &rowB);
        uint8_t *dstRow = dstBase + static_cast<size_t>(dstY + r) * dstStride + static_cast<size_t>(dstX) * 4U;

        for (int x = 0; x < validW; ++x) {
            float wx = 1.0f;
            if (overlapOut > 0) {
                if (featherLeft == JNI_TRUE && x < overlapOut) {
                    wx = std::min(wx, (static_cast<float>(x) + 0.5f) * invOverlap);
                }
                if (featherRight == JNI_TRUE && x >= validW - overlapOut) {
                    const int d = (validW - 1) - x;
                    wx = std::min(wx, (static_cast<float>(d) + 0.5f) * invOverlap);
                }
            }

            const float w = wx * wy * (mask.enabled ? mask.sample(maskRow, dstX + x) : 1.0f);
            if (w <= 0.0f) {
                continue;
            }
            const size_t sIdx = static_cast<size_t>(x);
            const float cR = clamp01(rowR[sIdx]);
            const float cG = clamp01(rowG[sIdx]);
            const float cB = clamp01(rowB[sIdx]);

            blendWeightedPixelToDst(
                    dstRow + static_cast<size_t>(x) * 4U,
                    w * cR,
                    w * cG,
                    w * cB,
                    w,
                    applyAlphaFromSrc == JNI_TRUE,
                    srcBase,
                    srcStride,
                    srcImgW,
                    srcImgH,
                    dstX + x,
                    dstY + r,
                    invScaleX,
                    invScaleY);
        }
    }

    dstGuard.unlock();
    srcGuard.unlock();
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeBlendRoiToBitmap: bad_alloc");
        return JNI_FALSE;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeResetPartialStripPass(
        JNIEnv *,
        jclass,
        jlong stripHandle,
        jint dstWidth,
        jint tileOutSize,
        jint overlapOut) {
    if (stripHandle == 0) {
        return JNI_FALSE;
    }
    try {
        auto *ctx = reinterpret_cast<SrStripContext *>(stripHandle);
        if (!ctx->ensurePartialCapacity(dstWidth, tileOutSize, overlapOut)) {
            return JNI_FALSE;
        }
        ctx->resetPartialPass();
        return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeResetPartialStripPass: bad_alloc");
        return JNI_FALSE;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeBlendPartialGridTile(
        JNIEnv *env,
        jclass,
        jobject srcByteBuffer,
        jobject srcBitmap,
        jobject dstBitmap,
        jint tileOutSize,
        jint overlapOut,
        jint dstX,
        jint dstY,
        jint validX0,
        jint validY0,
        jint validW,
        jint validH,
        jboolean hasLeftOverlap,
        jboolean hasTopOverlap,
        jboolean keepRightOverlap,
        jboolean keepBottomOverlap,
        jboolean isDirty,
        jboolean,
        jboolean,
        jboolean isLastInRow,
        jboolean applyAlphaFromSrc,
        jlong stripHandle,
        jbyteArray maskBlocks,
        jint maskBw,
        jint maskBh,
        jint blockOutSize,
        jboolean srcIsFp16) {
    if (dstBitmap == nullptr || tileOutSize <= 0 || overlapOut < 0 ||
        validW <= 0 || validH <= 0 || validX0 < 0 || validY0 < 0 ||
        validX0 + validW > tileOutSize || validY0 + validH > tileOutSize) {
        return JNI_FALSE;
    }

    try {
    BlockMaskSampler mask{};
    if (!mask.init(env, maskBlocks, maskBw, maskBh, blockOutSize)) {
        return JNI_FALSE;
    }

    const bool needStrip =
            (hasLeftOverlap == JNI_TRUE) || (hasTopOverlap == JNI_TRUE) ||
            (keepRightOverlap == JNI_TRUE) || (keepBottomOverlap == JNI_TRUE);
    if (needStrip && (overlapOut <= 0 || stripHandle == 0)) {
        return JNI_FALSE;
    }
    if ((hasLeftOverlap == JNI_TRUE && validW < overlapOut) ||
        (hasTopOverlap == JNI_TRUE && validH < overlapOut)) {
        return JNI_FALSE;
    }

    const int emitW = (keepRightOverlap == JNI_TRUE) ? (validW - overlapOut) : validW;
    const int emitH = (keepBottomOverlap == JNI_TRUE) ? (validH - overlapOut) : validH;
    if (emitW < 0 || emitH < 0) {
        return JNI_FALSE;
    }

    const bool readFp16 = (srcIsFp16 == JNI_TRUE);
    const jlong elemBytes = static_cast<jlong>(readFp16 ? sizeof(uint16_t) : sizeof(float));
    const void *srcRaw = nullptr;
    const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
    if (isDirty == JNI_TRUE) {
        if (srcByteBuffer == nullptr) {
            return JNI_FALSE;
        }
        srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
        const jlong srcCapacity = env->GetDirectBufferCapacity(srcByteBuffer);
        const jlong requiredBytes =
                static_cast<jlong>(planePixels) * 3LL * elemBytes;
        if (srcRaw == nullptr || srcCapacity < requiredBytes) {
            return JNI_FALSE;
        }
    }

    AndroidBitmapInfo dstInfo{};
    if (AndroidBitmap_getInfo(env, dstBitmap, &dstInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        dstInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        dstInfo.width == 0 || dstInfo.height == 0 ||
        dstInfo.stride < dstInfo.width * 4U) {
        return JNI_FALSE;
    }
    const int dstW = static_cast<int>(dstInfo.width);
    const int dstH = static_cast<int>(dstInfo.height);
    if (dstX < 0 || dstY < 0 || dstX + emitW > dstW || dstY + emitH > dstH) {
        return JNI_FALSE;
    }

    SrStripContext *ctx = nullptr;
    if (needStrip) {
        ctx = reinterpret_cast<SrStripContext *>(stripHandle);
        if (!ctx->ensurePartialCapacity(dstW, tileOutSize, overlapOut)) {
            return JNI_FALSE;
        }
    }

    AndroidBitmapInfo srcInfo{};
    void *srcPixels = nullptr;
    ScopedBitmapUnlock srcGuard;
    if (applyAlphaFromSrc == JNI_TRUE) {
        if (srcBitmap == nullptr ||
            AndroidBitmap_getInfo(env, srcBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
            srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            srcInfo.width == 0 || srcInfo.height == 0 ||
            srcInfo.stride < srcInfo.width * 4U ||
            AndroidBitmap_lockPixels(env, srcBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
            srcPixels == nullptr) {
            return JNI_FALSE;
        }
        srcGuard.lock(env, srcBitmap);
    }

    void *dstPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        dstPixels == nullptr) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock dstGuard(env, dstBitmap);

    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);
    auto *dstBase = static_cast<uint8_t *>(dstPixels);
    const int srcImgW = static_cast<int>(srcInfo.width);
    const int srcImgH = static_cast<int>(srcInfo.height);
    const uint32_t srcStride = srcInfo.stride;
    const uint32_t dstStride = dstInfo.stride;
    const float invScaleX = (applyAlphaFromSrc == JNI_TRUE && dstW > 0)
            ? (static_cast<float>(srcImgW) / static_cast<float>(dstW))
            : 0.5f;
    const float invScaleY = (applyAlphaFromSrc == JNI_TRUE && dstH > 0)
            ? (static_cast<float>(srcImgH) / static_cast<float>(dstH))
            : 0.5f;
    const int rowStripWidth = ctx != nullptr ? ctx->maxOutputWidth : dstW;
    const float *weights = (ctx != nullptr && !ctx->weights.empty()) ? ctx->weights.data() : nullptr;

    if (isDirty == JNI_TRUE) {
        std::vector<float> fp16RowScratch;
        if (readFp16) {
            fp16RowScratch.resize(static_cast<size_t>(validW) * 3U);
        }
        std::vector<float> tmpRight4;

        for (int r = 0; r < validH; ++r) {
            const BlockMaskSampler::RowState maskRow = mask.prepareRow(dstY + r);
            const size_t srcRowBase =
                    static_cast<size_t>(validY0 + r) * static_cast<size_t>(tileOutSize) +
                    static_cast<size_t>(validX0);
            const float *rowR = nullptr;
            const float *rowG = nullptr;
            const float *rowB = nullptr;
            loadPlanarRowFp32(
                    srcRaw,
                    planePixels,
                    srcRowBase,
                    validW,
                    readFp16,
                    readFp16 ? fp16RowScratch.data() : nullptr,
                    readFp16 ? (fp16RowScratch.data() + validW) : nullptr,
                    readFp16 ? (fp16RowScratch.data() + static_cast<size_t>(validW) * 2U) : nullptr,
                    &rowR,
                    &rowG,
                    &rowB);
            const bool writingToDst = (r < emitH);
            const bool blendTopRow = (hasTopOverlap == JNI_TRUE) && (r < overlapOut);
            uint8_t *dstRow = writingToDst
                    ? (dstBase + static_cast<size_t>(dstY + r) * dstStride + static_cast<size_t>(dstX) * 4U)
                    : nullptr;
            const float *prevTopRow4 = blendTopRow
                    ? (ctx->prevRowStrip4.data() +
                       (static_cast<size_t>(r) * static_cast<size_t>(rowStripWidth) + static_cast<size_t>(dstX)) * 4U)
                    : nullptr;
            float *nextBottomRow4 = !writingToDst
                    ? (ctx->nextRowStrip4.data() +
                       (static_cast<size_t>(r - emitH) * static_cast<size_t>(rowStripWidth) + static_cast<size_t>(dstX)) * 4U)
                    : nullptr;
            const float *leftColRow4 = (hasLeftOverlap == JNI_TRUE)
                    ? (ctx->colOverlap4.data() + static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 4U)
                    : nullptr;

            float wy = 1.0f;
            if (blendTopRow) {
                wy = weights[r];
            } else if (!writingToDst && overlapOut > 0) {
                wy = 1.0f - weights[r - emitH];
            }

            if (keepRightOverlap == JNI_TRUE && emitW < overlapOut) {
                tmpRight4.resize(static_cast<size_t>(overlapOut) * 4U);
                for (int k = 0; k < overlapOut; ++k) {
                    const float w = (1.0f - weights[k]) * wy;
                    const size_t sIdx = static_cast<size_t>(emitW + k);
                    const size_t tIdx = static_cast<size_t>(k) * 4U;
                    tmpRight4[tIdx + 0U] = w * clamp01(rowR[sIdx]);
                    tmpRight4[tIdx + 1U] = w * clamp01(rowG[sIdx]);
                    tmpRight4[tIdx + 2U] = w * clamp01(rowB[sIdx]);
                    tmpRight4[tIdx + 3U] = w;
                }
            }

            for (int xLocal = 0; xLocal < emitW; ++xLocal) {
                const float wx = (hasLeftOverlap == JNI_TRUE && xLocal < overlapOut)
                        ? weights[xLocal]
                        : 1.0f;
                const float w = wx * wy;
                const size_t sIdx = static_cast<size_t>(xLocal);
                float vR = w * clamp01(rowR[sIdx]);
                float vG = w * clamp01(rowG[sIdx]);
                float vB = w * clamp01(rowB[sIdx]);
                float vW = w;

                if (hasLeftOverlap == JNI_TRUE && xLocal < overlapOut) {
                    const size_t cIdx = static_cast<size_t>(xLocal) * 4U;
                    vR += leftColRow4[cIdx + 0U];
                    vG += leftColRow4[cIdx + 1U];
                    vB += leftColRow4[cIdx + 2U];
                    vW += leftColRow4[cIdx + 3U];
                }

                if (writingToDst) {
                    if (blendTopRow) {
                        const size_t tIdx = static_cast<size_t>(xLocal) * 4U;
                        vR += prevTopRow4[tIdx + 0U];
                        vG += prevTopRow4[tIdx + 1U];
                        vB += prevTopRow4[tIdx + 2U];
                        vW += prevTopRow4[tIdx + 3U];
                    }
                    const float m = mask.enabled ? mask.sample(maskRow, dstX + xLocal) : 1.0f;
                    if (m > 0.0f) {
                        blendWeightedPixelToDst(
                                dstRow + static_cast<size_t>(xLocal) * 4U,
                                m * vR,
                                m * vG,
                                m * vB,
                                m * vW,
                                applyAlphaFromSrc == JNI_TRUE,
                                srcBase,
                                srcStride,
                                srcImgW,
                                srcImgH,
                                dstX + xLocal,
                                dstY + r,
                                invScaleX,
                                invScaleY);
                    }
                } else {
                    const size_t bIdx = static_cast<size_t>(xLocal) * 4U;
                    nextBottomRow4[bIdx + 0U] = vR;
                    nextBottomRow4[bIdx + 1U] = vG;
                    nextBottomRow4[bIdx + 2U] = vB;
                    nextBottomRow4[bIdx + 3U] = vW;
                }
            }

            if (keepRightOverlap == JNI_TRUE) {
                float *dstColRow4 = ctx->colOverlap4.data() +
                                    static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 4U;
                if (!tmpRight4.empty()) {
                    std::copy(tmpRight4.begin(), tmpRight4.end(), dstColRow4);
                } else {
                    for (int k = 0; k < overlapOut; ++k) {
                        const float w = (1.0f - weights[k]) * wy;
                        const size_t sIdx = static_cast<size_t>(emitW + k);
                        const size_t dIdx = static_cast<size_t>(k) * 4U;
                        dstColRow4[dIdx + 0U] = w * clamp01(rowR[sIdx]);
                        dstColRow4[dIdx + 1U] = w * clamp01(rowG[sIdx]);
                        dstColRow4[dIdx + 2U] = w * clamp01(rowB[sIdx]);
                        dstColRow4[dIdx + 3U] = w;
                    }
                }
            }
        }
    } else if (needStrip) {
        // Skipped tile: contributes 0 of its own NPU pixels, but must flush any overlapping
        // top/left border contributions into dstBitmap and forward left bottom-corner strips.
        for (int r = 0; r < emitH; ++r) {
            const bool checkTop = (hasTopOverlap == JNI_TRUE) && (r < overlapOut);
            if (!checkTop && hasLeftOverlap != JNI_TRUE) {
                if (r >= overlapOut) {
                    break;
                }
                continue;
            }
            const BlockMaskSampler::RowState maskRow = mask.prepareRow(dstY + r);
            const int xLimit = checkTop ? emitW : std::min(emitW, overlapOut);
            uint8_t *dstRow = dstBase + static_cast<size_t>(dstY + r) * dstStride + static_cast<size_t>(dstX) * 4U;
            const float *prevTopRow4 = checkTop
                    ? (ctx->prevRowStrip4.data() +
                       (static_cast<size_t>(r) * static_cast<size_t>(rowStripWidth) + static_cast<size_t>(dstX)) * 4U)
                    : nullptr;
            const float *leftColRow4 = (hasLeftOverlap == JNI_TRUE)
                    ? (ctx->colOverlap4.data() + static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 4U)
                    : nullptr;

            for (int xLocal = 0; xLocal < xLimit; ++xLocal) {
                float vR = 0.0f;
                float vG = 0.0f;
                float vB = 0.0f;
                float vW = 0.0f;
                if (checkTop) {
                    const size_t tIdx = static_cast<size_t>(xLocal) * 4U;
                    vR += prevTopRow4[tIdx + 0U];
                    vG += prevTopRow4[tIdx + 1U];
                    vB += prevTopRow4[tIdx + 2U];
                    vW += prevTopRow4[tIdx + 3U];
                }
                if (hasLeftOverlap == JNI_TRUE && xLocal < overlapOut) {
                    const size_t cIdx = static_cast<size_t>(xLocal) * 4U;
                    vR += leftColRow4[cIdx + 0U];
                    vG += leftColRow4[cIdx + 1U];
                    vB += leftColRow4[cIdx + 2U];
                    vW += leftColRow4[cIdx + 3U];
                }
                if (vW > 0.0f) {
                    const float m = mask.enabled ? mask.sample(maskRow, dstX + xLocal) : 1.0f;
                    if (m > 0.0f) {
                        blendWeightedPixelToDst(
                                dstRow + static_cast<size_t>(xLocal) * 4U,
                                m * vR,
                                m * vG,
                                m * vB,
                                m * vW,
                                applyAlphaFromSrc == JNI_TRUE,
                                srcBase,
                                srcStride,
                                srcImgW,
                                srcImgH,
                                dstX + xLocal,
                                dstY + r,
                                invScaleX,
                                invScaleY);
                    }
                }
            }
        }

        if (keepBottomOverlap == JNI_TRUE && hasLeftOverlap == JNI_TRUE) {
            const int xCopy = std::min(emitW, overlapOut);
            for (int r = emitH; r < validH; ++r) {
                const float *leftColRow4 =
                        ctx->colOverlap4.data() + static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 4U;
                float *nextBottomRow4 =
                        ctx->nextRowStrip4.data() +
                        (static_cast<size_t>(r - emitH) * static_cast<size_t>(rowStripWidth) + static_cast<size_t>(dstX)) * 4U;
                std::copy(leftColRow4, leftColRow4 + static_cast<size_t>(xCopy) * 4U, nextBottomRow4);
            }
        }

        if (keepRightOverlap == JNI_TRUE) {
            std::fill(ctx->colOverlap4.begin(), ctx->colOverlap4.end(), 0.0f);
        }
    }

    if (ctx != nullptr && isLastInRow == JNI_TRUE) {
        ctx->prevRowStrip4.swap(ctx->nextRowStrip4);
        std::fill(ctx->nextRowStrip4.begin(), ctx->nextRowStrip4.end(), 0.0f);
        std::fill(ctx->colOverlap4.begin(), ctx->colOverlap4.end(), 0.0f);
    }

    dstGuard.unlock();
    srcGuard.unlock();
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeBlendPartialGridTile: bad_alloc");
        return JNI_FALSE;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeResampleTilePlanarChw(
        JNIEnv *env,
        jclass,
        jobject srcByteBuffer,
        jint srcTileOutSize,
        jboolean srcIsFp16,
        jobject dstByteBuffer,
        jint dstTileOutSize) {
    if (srcByteBuffer == nullptr || dstByteBuffer == nullptr ||
        srcTileOutSize <= 0 || dstTileOutSize <= 0) {
        return JNI_FALSE;
    }

    const bool readFp16 = (srcIsFp16 == JNI_TRUE);
    const jlong srcElemBytes = static_cast<jlong>(readFp16 ? sizeof(uint16_t) : sizeof(float));
    const void *srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
    void *dstRaw = env->GetDirectBufferAddress(dstByteBuffer);
    const jlong srcCapacity = env->GetDirectBufferCapacity(srcByteBuffer);
    const jlong dstCapacity = env->GetDirectBufferCapacity(dstByteBuffer);
    const jlong srcBytes =
            static_cast<jlong>(srcTileOutSize) * static_cast<jlong>(srcTileOutSize) * 3LL * srcElemBytes;
    const jlong dstBytes =
            static_cast<jlong>(dstTileOutSize) * static_cast<jlong>(dstTileOutSize) * 3LL * static_cast<jlong>(sizeof(float));
    if (srcRaw == nullptr || dstRaw == nullptr || srcCapacity < srcBytes || dstCapacity < dstBytes) {
        return JNI_FALSE;
    }

    auto *dst = static_cast<float *>(dstRaw);
    const size_t srcPlane = static_cast<size_t>(srcTileOutSize) * static_cast<size_t>(srcTileOutSize);
    const size_t dstPlane = static_cast<size_t>(dstTileOutSize) * static_cast<size_t>(dstTileOutSize);

    if (srcTileOutSize == dstTileOutSize) {
        if (readFp16) {
            if (srcRaw == dstRaw) {
                return JNI_FALSE;
            }
            convertFp16RowToFp32(
                    static_cast<const uint16_t *>(srcRaw),
                    dst,
                    static_cast<int>(srcPlane * 3U));
        } else if (srcRaw != dstRaw) {
            const auto *src = static_cast<const float *>(srcRaw);
            std::copy(src, src + srcPlane * 3U, dst);
        }
        return JNI_TRUE;
    }

    if (srcRaw == dstRaw) {
        return JNI_FALSE;
    }

    try {
    std::vector<float> srcPlaneBuf;
    if (readFp16) {
        srcPlaneBuf.resize(srcPlane);
    }

    // Exact 2x2 box average when downsampling 4x -> 2x.
    if (srcTileOutSize == dstTileOutSize * 2) {
        for (int c = 0; c < 3; ++c) {
            const float *sp = nullptr;
            if (readFp16) {
                convertFp16RowToFp32(
                        static_cast<const uint16_t *>(srcRaw) + static_cast<size_t>(c) * srcPlane,
                        srcPlaneBuf.data(),
                        static_cast<int>(srcPlane));
                sp = srcPlaneBuf.data();
            } else {
                sp = static_cast<const float *>(srcRaw) + static_cast<size_t>(c) * srcPlane;
            }
            float *dp = dst + static_cast<size_t>(c) * dstPlane;
            for (int y = 0; y < dstTileOutSize; ++y) {
                const float *r0 = sp + static_cast<size_t>(y * 2) * static_cast<size_t>(srcTileOutSize);
                const float *r1 = r0 + static_cast<size_t>(srcTileOutSize);
                float *dr = dp + static_cast<size_t>(y) * static_cast<size_t>(dstTileOutSize);
                for (int x = 0; x < dstTileOutSize; ++x) {
                    const int sx = x * 2;
                    dr[x] = 0.25f * (r0[sx] + r0[sx + 1] + r1[sx] + r1[sx + 1]);
                }
            }
        }
        return JNI_TRUE;
    }

    const float ratio = static_cast<float>(srcTileOutSize) / static_cast<float>(dstTileOutSize);
    std::vector<int> x0Lut(static_cast<size_t>(dstTileOutSize));
    std::vector<int> x1Lut(static_cast<size_t>(dstTileOutSize));
    std::vector<float> wxLut(static_cast<size_t>(dstTileOutSize));
    for (int x = 0; x < dstTileOutSize; ++x) {
        float fx = (static_cast<float>(x) + 0.5f) * ratio - 0.5f;
        fx = std::max(0.0f, std::min(fx, static_cast<float>(srcTileOutSize - 1)));
        const int x0 = static_cast<int>(fx);
        const int x1 = std::min(x0 + 1, srcTileOutSize - 1);
        x0Lut[static_cast<size_t>(x)] = x0;
        x1Lut[static_cast<size_t>(x)] = x1;
        wxLut[static_cast<size_t>(x)] = fx - static_cast<float>(x0);
    }

    for (int c = 0; c < 3; ++c) {
        const float *sp = nullptr;
        if (readFp16) {
            convertFp16RowToFp32(
                    static_cast<const uint16_t *>(srcRaw) + static_cast<size_t>(c) * srcPlane,
                    srcPlaneBuf.data(),
                    static_cast<int>(srcPlane));
            sp = srcPlaneBuf.data();
        } else {
            sp = static_cast<const float *>(srcRaw) + static_cast<size_t>(c) * srcPlane;
        }
        float *dp = dst + static_cast<size_t>(c) * dstPlane;
        for (int y = 0; y < dstTileOutSize; ++y) {
            float fy = (static_cast<float>(y) + 0.5f) * ratio - 0.5f;
            fy = std::max(0.0f, std::min(fy, static_cast<float>(srcTileOutSize - 1)));
            const int y0 = static_cast<int>(fy);
            const int y1 = std::min(y0 + 1, srcTileOutSize - 1);
            const float wy = fy - static_cast<float>(y0);

            const float *r0 = sp + static_cast<size_t>(y0) * static_cast<size_t>(srcTileOutSize);
            const float *r1 = sp + static_cast<size_t>(y1) * static_cast<size_t>(srcTileOutSize);
            float *dr = dp + static_cast<size_t>(y) * static_cast<size_t>(dstTileOutSize);
            for (int x = 0; x < dstTileOutSize; ++x) {
                const int x0 = x0Lut[static_cast<size_t>(x)];
                const int x1 = x1Lut[static_cast<size_t>(x)];
                const float wx = wxLut[static_cast<size_t>(x)];
                const float top = r0[x0] + (r0[x1] - r0[x0]) * wx;
                const float bot = r1[x0] + (r1[x1] - r1[x0]) * wx;
                dr[x] = top + (bot - top) * wy;
            }
        }
    }
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeResampleTilePlanarChw: bad_alloc");
        return JNI_FALSE;
    }
}

namespace {

int buildGaussianKernel1D(float sigma, std::vector<float> *outKernel) {
    if (sigma <= 0.05f) {
        outKernel->assign(1U, 1.0f);
        return 0;
    }
    const int radius = clampInt(static_cast<int>(std::ceil(3.0f * sigma)), 1, 8);
    const int size = 2 * radius + 1;
    outKernel->resize(static_cast<size_t>(size));
    const float inv2Sigma2 = 1.0f / (2.0f * sigma * sigma);
    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        const float w = std::exp(-static_cast<float>(i * i) * inv2Sigma2);
        (*outKernel)[static_cast<size_t>(i + radius)] = w;
        sum += w;
    }
    const float invSum = sum > 0.0f ? (1.0f / sum) : 1.0f;
    for (float &w : *outKernel) {
        w *= invSum;
    }
    return radius;
}

inline float cubicHermite(float A, float B, float C, float D, float t) {
    const float a = -0.5f * A + 1.5f * B - 1.5f * C + 0.5f * D;
    const float b = A - 2.5f * B + 2.0f * C - 0.5f * D;
    const float c = -0.5f * A + 0.5f * C;
    const float d = B;
    return ((a * t + b) * t + c) * t + d;
}

inline void sampleBicubicRgb(
        const uint8_t *srcBase,
        uint32_t srcStride,
        int srcW,
        int srcH,
        float fx,
        float fy,
        bool unpremultiplyAlpha,
        float *outRgb) {
    const int ix = static_cast<int>(std::floor(fx));
    const int iy = static_cast<int>(std::floor(fy));
    const float tx = fx - static_cast<float>(ix);
    const float ty = fy - static_cast<float>(iy);

    float colR[4];
    float colG[4];
    float colB[4];
    for (int m = -1; m <= 2; ++m) {
        const int sy = clampInt(iy + m, 0, srcH - 1);
        const uint8_t *row = srcBase + static_cast<size_t>(sy) * srcStride;
        float pxR[4];
        float pxG[4];
        float pxB[4];
        for (int n = -1; n <= 2; ++n) {
            const int sx = clampInt(ix + n, 0, srcW - 1);
            const uint8_t *p = row + static_cast<size_t>(sx) * 4U;
            float r = static_cast<float>(p[0]);
            float g = static_cast<float>(p[1]);
            float b = static_cast<float>(p[2]);
            if (unpremultiplyAlpha) {
                const uint8_t a = p[3];
                if (a == 0U) {
                    r = 0.0f;
                    g = 0.0f;
                    b = 0.0f;
                } else if (a < 255U) {
                    const float invA = 255.0f / static_cast<float>(a);
                    r = std::min(255.0f, r * invA);
                    g = std::min(255.0f, g * invA);
                    b = std::min(255.0f, b * invA);
                }
            }
            pxR[n + 1] = r;
            pxG[n + 1] = g;
            pxB[n + 1] = b;
        }
        colR[m + 1] = cubicHermite(pxR[0], pxR[1], pxR[2], pxR[3], tx);
        colG[m + 1] = cubicHermite(pxG[0], pxG[1], pxG[2], pxG[3], tx);
        colB[m + 1] = cubicHermite(pxB[0], pxB[1], pxB[2], pxB[3], tx);
    }
    outRgb[0] = std::max(0.0f, std::min(255.0f, cubicHermite(colR[0], colR[1], colR[2], colR[3], ty)));
    outRgb[1] = std::max(0.0f, std::min(255.0f, cubicHermite(colG[0], colG[1], colG[2], colG[3], ty)));
    outRgb[2] = std::max(0.0f, std::min(255.0f, cubicHermite(colB[0], colB[1], colB[2], colB[3], ty)));
}

} // namespace

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeExtractSubTilePlanarBlurred(
        JNIEnv *env,
        jclass,
        jobject srcByteBuffer,
        jint srcSize,
        jboolean srcIsFp16,
        jint cropX,
        jint cropY,
        jobject dstByteBuffer,
        jint dstSize,
        jboolean dstIsFp16,
        jfloat sigma) {
    if (srcByteBuffer == nullptr || dstByteBuffer == nullptr || srcSize <= 0 || dstSize <= 0) {
        return JNI_FALSE;
    }
    const bool readFp16 = (srcIsFp16 == JNI_TRUE);
    const bool writeFp16 = (dstIsFp16 == JNI_TRUE);
    const jlong srcElemBytes = static_cast<jlong>(readFp16 ? sizeof(uint16_t) : sizeof(float));
    const jlong dstElemBytes = static_cast<jlong>(writeFp16 ? sizeof(uint16_t) : sizeof(float));
    const void *srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
    void *dstRaw = env->GetDirectBufferAddress(dstByteBuffer);
    const jlong srcCap = env->GetDirectBufferCapacity(srcByteBuffer);
    const jlong dstCap = env->GetDirectBufferCapacity(dstByteBuffer);
    const jlong srcBytes =
            static_cast<jlong>(srcSize) * static_cast<jlong>(srcSize) * 3LL * srcElemBytes;
    const jlong dstBytes =
            static_cast<jlong>(dstSize) * static_cast<jlong>(dstSize) * 3LL * dstElemBytes;
    if (srcRaw == nullptr || dstRaw == nullptr || srcCap < srcBytes || dstCap < dstBytes || srcRaw == dstRaw) {
        return JNI_FALSE;
    }

    const size_t srcPlane = static_cast<size_t>(srcSize) * static_cast<size_t>(srcSize);
    const size_t dstPlane = static_cast<size_t>(dstSize) * static_cast<size_t>(dstSize);
    auto *dst32 = writeFp16 ? nullptr : static_cast<float *>(dstRaw);
    auto *dst16 = writeFp16 ? static_cast<uint16_t *>(dstRaw) : nullptr;
    try {
    std::vector<float> srcRowTmp(readFp16 ? static_cast<size_t>(srcSize) : 0U);
    std::vector<float> dstRowTmp(writeFp16 ? static_cast<size_t>(dstSize) : 0U);

    std::vector<float> kernel;
    const int radius = buildGaussianKernel1D(sigma, &kernel);
    if (radius == 0) {
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < dstSize; ++y) {
                const int sy = clampInt(cropY + y, 0, srcSize - 1);
                const float *sr = nullptr;
                if (readFp16) {
                    convertFp16RowToFp32(
                            static_cast<const uint16_t *>(srcRaw) +
                                    static_cast<size_t>(c) * srcPlane +
                                    static_cast<size_t>(sy) * static_cast<size_t>(srcSize),
                            srcRowTmp.data(),
                            srcSize);
                    sr = srcRowTmp.data();
                } else {
                    sr = static_cast<const float *>(srcRaw) +
                         static_cast<size_t>(c) * srcPlane +
                         static_cast<size_t>(sy) * static_cast<size_t>(srcSize);
                }
                float *dr = writeFp16
                        ? dstRowTmp.data()
                        : (dst32 + static_cast<size_t>(c) * dstPlane + static_cast<size_t>(y) * static_cast<size_t>(dstSize));
                for (int x = 0; x < dstSize; ++x) {
                    const int sx = clampInt(cropX + x, 0, srcSize - 1);
                    dr[x] = clamp01(sr[sx]);
                }
                if (writeFp16) {
                    convertFp32RowToFp16(
                            dr,
                            dst16 + static_cast<size_t>(c) * dstPlane + static_cast<size_t>(y) * static_cast<size_t>(dstSize),
                            dstSize);
                }
            }
        }
        return JNI_TRUE;
    }

    const int extH = dstSize + 2 * radius;
    std::vector<float> hTmp(static_cast<size_t>(extH) * static_cast<size_t>(dstSize));
    for (int c = 0; c < 3; ++c) {
        for (int ey = 0; ey < extH; ++ey) {
            const int sy = clampInt(cropY + ey - radius, 0, srcSize - 1);
            const float *sr = nullptr;
            if (readFp16) {
                convertFp16RowToFp32(
                        static_cast<const uint16_t *>(srcRaw) +
                                static_cast<size_t>(c) * srcPlane +
                                static_cast<size_t>(sy) * static_cast<size_t>(srcSize),
                        srcRowTmp.data(),
                        srcSize);
                sr = srcRowTmp.data();
            } else {
                sr = static_cast<const float *>(srcRaw) +
                     static_cast<size_t>(c) * srcPlane +
                     static_cast<size_t>(sy) * static_cast<size_t>(srcSize);
            }
            float *hr = hTmp.data() + static_cast<size_t>(ey) * static_cast<size_t>(dstSize);
            for (int x = 0; x < dstSize; ++x) {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k) {
                    const int sx = clampInt(cropX + x + k, 0, srcSize - 1);
                    acc += kernel[static_cast<size_t>(k + radius)] * clamp01(sr[sx]);
                }
                hr[x] = acc;
            }
        }
        for (int y = 0; y < dstSize; ++y) {
            float *dr = writeFp16
                    ? dstRowTmp.data()
                    : (dst32 + static_cast<size_t>(c) * dstPlane + static_cast<size_t>(y) * static_cast<size_t>(dstSize));
            for (int x = 0; x < dstSize; ++x) {
                float acc = 0.0f;
                for (int k = -radius; k <= radius; ++k) {
                    const float *hr = hTmp.data() + static_cast<size_t>(y + radius + k) * static_cast<size_t>(dstSize);
                    acc += kernel[static_cast<size_t>(k + radius)] * hr[x];
                }
                dr[x] = clamp01(acc);
            }
            if (writeFp16) {
                convertFp32RowToFp16(
                        dr,
                        dst16 + static_cast<size_t>(c) * dstPlane + static_cast<size_t>(y) * static_cast<size_t>(dstSize),
                        dstSize);
            }
        }
    }
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeExtractSubTilePlanarBlurred: bad_alloc");
        return JNI_FALSE;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeBlurBitmapRegion(
        JNIEnv *env,
        jclass,
        jobject bitmap,
        jint rectX,
        jint rectY,
        jint rectW,
        jint rectH,
        jfloat sigma) {
    if (bitmap == nullptr) {
        return JNI_FALSE;
    }
    if (sigma <= 0.05f || rectW <= 0 || rectH <= 0) {
        return JNI_TRUE;
    }
    AndroidBitmapInfo info{};
    void *pixels = nullptr;
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        info.width == 0 || info.height == 0 ||
        AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        pixels == nullptr) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock bmpGuard(env, bitmap);
    try {
    const int imgW = static_cast<int>(info.width);
    const int imgH = static_cast<int>(info.height);
    const uint32_t stride = info.stride;
    const int x0 = clampInt(rectX, 0, imgW);
    const int y0 = clampInt(rectY, 0, imgH);
    const int x1 = clampInt(rectX + rectW, x0, imgW);
    const int y1 = clampInt(rectY + rectH, y0, imgH);
    const int rw = x1 - x0;
    const int rh = y1 - y0;
    if (rw <= 0 || rh <= 0) {
        bmpGuard.unlock();
        return JNI_TRUE;
    }

    std::vector<float> kernel;
    const int radius = buildGaussianKernel1D(sigma, &kernel);
    const int ringRows = 2 * radius + 1;
    const int extW = rw + 2 * radius;
    const int rowFloats = rw * 3;
    std::vector<int> clampedX(static_cast<size_t>(extW));
    for (int i = 0; i < extW; ++i) {
        clampedX[static_cast<size_t>(i)] = clampInt(x0 - radius + i, 0, imgW - 1);
    }
    std::vector<float> srcRowF(static_cast<size_t>(extW) * 3U, 0.0f);
    std::vector<float> hRing(static_cast<size_t>(ringRows) * static_cast<size_t>(rowFloats), 0.0f);
    std::vector<float> vAcc(static_cast<size_t>(rowFloats), 0.0f);
    std::vector<const float *> ringPtrs(static_cast<size_t>(ringRows), nullptr);
    auto *base = static_cast<uint8_t *>(pixels);

    auto computeHRow = [&](int srcY, float *dstHRow) {
        const int cy = clampInt(srcY, 0, imgH - 1);
        const uint8_t *row = base + static_cast<size_t>(cy) * stride;
        for (int i = 0; i < extW; ++i) {
            const uint8_t *p = row + static_cast<size_t>(clampedX[static_cast<size_t>(i)]) * 4U;
            srcRowF[static_cast<size_t>(i) * 3U + 0U] = static_cast<float>(p[0]);
            srcRowF[static_cast<size_t>(i) * 3U + 1U] = static_cast<float>(p[1]);
            srcRowF[static_cast<size_t>(i) * 3U + 2U] = static_cast<float>(p[2]);
        }
        const float w0 = kernel[0];
        const float *s0 = srcRowF.data();
        for (int j = 0; j < rowFloats; ++j) {
            dstHRow[j] = w0 * s0[j];
        }
        for (int k = 1; k < ringRows; ++k) {
            const float wk = kernel[static_cast<size_t>(k)];
            const float *sk = srcRowF.data() + static_cast<size_t>(k) * 3U;
            for (int j = 0; j < rowFloats; ++j) {
                dstHRow[j] += wk * sk[j];
            }
        }
    };

    for (int y = y0 - radius; y < y0 + radius; ++y) {
        const int slot = ((y - (y0 - radius)) % ringRows + ringRows) % ringRows;
        computeHRow(y, hRing.data() + static_cast<size_t>(slot) * static_cast<size_t>(rowFloats));
    }

    for (int y = y0; y < y1; ++y) {
        const int nextY = y + radius;
        const int nextSlot = ((nextY - (y0 - radius)) % ringRows + ringRows) % ringRows;
        computeHRow(nextY, hRing.data() + static_cast<size_t>(nextSlot) * static_cast<size_t>(rowFloats));

        for (int k = -radius; k <= radius; ++k) {
            const int slot = (((y + k) - (y0 - radius)) % ringRows + ringRows) % ringRows;
            ringPtrs[static_cast<size_t>(k + radius)] =
                    hRing.data() + static_cast<size_t>(slot) * static_cast<size_t>(rowFloats);
        }
        const float w0 = kernel[0];
        const float *r0 = ringPtrs[0];
        for (int j = 0; j < rowFloats; ++j) {
            vAcc[j] = w0 * r0[j];
        }
        for (int k = 1; k < ringRows; ++k) {
            const float wk = kernel[static_cast<size_t>(k)];
            const float *rk = ringPtrs[static_cast<size_t>(k)];
            for (int j = 0; j < rowFloats; ++j) {
                vAcc[j] += wk * rk[j];
            }
        }

        uint8_t *outRow = base + static_cast<size_t>(y) * stride + static_cast<size_t>(x0) * 4U;
        for (int i = 0; i < rw; ++i) {
            uint8_t *px = outRow + static_cast<size_t>(i) * 4U;
            const int aMax = static_cast<int>(px[3]);
            px[0] = static_cast<uint8_t>(clampInt(static_cast<int>(vAcc[static_cast<size_t>(i) * 3U + 0U] + 0.5f), 0, aMax));
            px[1] = static_cast<uint8_t>(clampInt(static_cast<int>(vAcc[static_cast<size_t>(i) * 3U + 1U] + 0.5f), 0, aMax));
            px[2] = static_cast<uint8_t>(clampInt(static_cast<int>(vAcc[static_cast<size_t>(i) * 3U + 2U] + 0.5f), 0, aMax));
        }
    }

    bmpGuard.unlock();
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeBlurBitmapRegion: bad_alloc");
        return JNI_FALSE;
    }
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeApplyTwoPassPostRegion(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jobject dstBitmap,
        jint rectX,
        jint rectY,
        jint rectW,
        jint rectH,
        jfloat flatGamma,
        jfloat usmAmount,
        jfloat usmSigma,
        jboolean hasAlpha,
        jbyteArray maskBlocks,
        jint maskBw,
        jint maskBh,
        jint blockOutSize) {
    if (srcBitmap == nullptr || dstBitmap == nullptr) {
        return JNI_FALSE;
    }
    if (rectW <= 0 || rectH <= 0 || (flatGamma >= 0.999f && usmAmount <= 0.001f)) {
        return JNI_TRUE;
    }

    BlockMaskSampler mask{};
    try {
    if (!mask.init(env, maskBlocks, maskBw, maskBh, blockOutSize)) {
        return JNI_FALSE;
    }

    AndroidBitmapInfo srcInfo{};
    AndroidBitmapInfo dstInfo{};
    void *srcPixels = nullptr;
    void *dstPixels = nullptr;
    if (AndroidBitmap_getInfo(env, srcBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        AndroidBitmap_getInfo(env, dstBitmap, &dstInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        dstInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        srcInfo.width == 0 || srcInfo.height == 0 ||
        dstInfo.width == 0 || dstInfo.height == 0) {
        return JNI_FALSE;
    }
    if (AndroidBitmap_lockPixels(env, srcBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcPixels == nullptr) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock srcGuard(env, srcBitmap);
    if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        dstPixels == nullptr) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock dstGuard(env, dstBitmap);

    const int srcW = static_cast<int>(srcInfo.width);
    const int srcH = static_cast<int>(srcInfo.height);
    const int dstW = static_cast<int>(dstInfo.width);
    const int dstH = static_cast<int>(dstInfo.height);
    const uint32_t srcStride = srcInfo.stride;
    const uint32_t dstStride = dstInfo.stride;
    const int scale = std::max(1, dstW / std::max(1, srcW));

    const int x0 = clampInt(rectX, 0, dstW);
    const int y0 = clampInt(rectY, 0, dstH);
    const int x1 = clampInt(rectX + rectW, x0, dstW);
    const int y1 = clampInt(rectY + rectH, y0, dstH);
    const int rw = x1 - x0;
    const int rh = y1 - y0;
    if (rw <= 0 || rh <= 0) {
        dstGuard.unlock();
        srcGuard.unlock();
        return JNI_TRUE;
    }

    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);
    auto *dstBase = static_cast<uint8_t *>(dstPixels);
    const bool alphaGuard = (hasAlpha == JNI_TRUE);
    const float invScaleX = static_cast<float>(srcW) / static_cast<float>(dstW);
    const float invScaleY = static_cast<float>(srcH) / static_cast<float>(dstH);

    // 1) Preload unpremultiplied source RGB + 3x3 dilated Sobel edge weight map on the needed source window.
    const bool doUsm = usmAmount > 0.001f && usmSigma > 0.05f;
    std::vector<float> usmKernel;
    const int blurR = doUsm ? buildGaussianKernel1D(usmSigma, &usmKernel) : 0;
    const int clampR = doUsm ? clampInt(scale, 2, 6) : 0;
    const int padR = std::max(blurR, clampR);
    const int extW = rw + 2 * padR;
    const int ringRows = 2 * padR + 1;
    const float cleanGamma = clamp01(flatGamma);

    const int sx0 = clampInt((x0 - padR) / scale - 4, 0, srcW - 1);
    const int sy0 = clampInt((y0 - padR) / scale - 4, 0, srcH - 1);
    const int sx1 = clampInt((x1 + padR + scale - 1) / scale + 4, sx0 + 1, srcW);
    const int sy1 = clampInt((y1 + padR + scale - 1) / scale + 4, sy0 + 1, srcH);
    const int sw = sx1 - sx0;
    const int sh = sy1 - sy0;

    std::vector<float> srcRgb(static_cast<size_t>(sw) * static_cast<size_t>(sh) * 3U, 0.0f);
    std::vector<float> srcLuma(static_cast<size_t>(sw) * static_cast<size_t>(sh), 0.0f);
    std::vector<uint8_t> srcOpaque(static_cast<size_t>(sw) * static_cast<size_t>(sh), 1U);
    for (int j = 0; j < sh; ++j) {
        const uint8_t *row = srcBase + static_cast<size_t>(sy0 + j) * srcStride;
        float *rgbOut = srcRgb.data() + static_cast<size_t>(j) * static_cast<size_t>(sw) * 3U;
        for (int i = 0; i < sw; ++i) {
            const uint8_t *p = row + static_cast<size_t>(sx0 + i) * 4U;
            float r = static_cast<float>(p[0]);
            float g = static_cast<float>(p[1]);
            float b = static_cast<float>(p[2]);
            const uint8_t a = p[3];
            if (alphaGuard) {
                srcOpaque[static_cast<size_t>(j) * static_cast<size_t>(sw) + static_cast<size_t>(i)] =
                        (a >= 240U) ? 1U : 0U;
                if (a == 0U) {
                    r = 0.0f;
                    g = 0.0f;
                    b = 0.0f;
                } else if (a < 255U) {
                    const float invA = 255.0f / static_cast<float>(a);
                    r = std::min(255.0f, r * invA);
                    g = std::min(255.0f, g * invA);
                    b = std::min(255.0f, b * invA);
                }
            }
            rgbOut[static_cast<size_t>(i) * 3U + 0U] = r;
            rgbOut[static_cast<size_t>(i) * 3U + 1U] = g;
            rgbOut[static_cast<size_t>(i) * 3U + 2U] = b;
            srcLuma[static_cast<size_t>(j) * static_cast<size_t>(sw) + static_cast<size_t>(i)] =
                    0.299f * r + 0.587f * g + 0.114f * b;
        }
    }

    std::vector<float> edgeRaw(static_cast<size_t>(sw) * static_cast<size_t>(sh), 0.0f);
    for (int j = 0; j < sh; ++j) {
        const int jm1 = std::max(0, j - 1);
        const int jp1 = std::min(sh - 1, j + 1);
        for (int i = 0; i < sw; ++i) {
            const int im1 = std::max(0, i - 1);
            const int ip1 = std::min(sw - 1, i + 1);
            if (alphaGuard) {
                const uint8_t allOpaque =
                        srcOpaque[jm1 * sw + im1] & srcOpaque[jm1 * sw + i] & srcOpaque[jm1 * sw + ip1] &
                        srcOpaque[j * sw + im1] & srcOpaque[j * sw + i] & srcOpaque[j * sw + ip1] &
                        srcOpaque[jp1 * sw + im1] & srcOpaque[jp1 * sw + i] & srcOpaque[jp1 * sw + ip1];
                if (allOpaque == 0U) {
                    edgeRaw[static_cast<size_t>(j) * static_cast<size_t>(sw) + static_cast<size_t>(i)] = 0.0f;
                    continue;
                }
            }
            const float p00 = srcLuma[jm1 * sw + im1];
            const float p10 = srcLuma[jm1 * sw + i];
            const float p20 = srcLuma[jm1 * sw + ip1];
            const float p01 = srcLuma[j * sw + im1];
            const float p21 = srcLuma[j * sw + ip1];
            const float p02 = srcLuma[jp1 * sw + im1];
            const float p12 = srcLuma[jp1 * sw + i];
            const float p22 = srcLuma[jp1 * sw + ip1];
            const float gx = (-p00 + p20) + 2.0f * (-p01 + p21) + (-p02 + p22);
            const float gy = (-p00 - 2.0f * p10 - p20) + (p02 + 2.0f * p12 + p22);
            const float grad = 0.25f * std::sqrt(gx * gx + gy * gy);
            edgeRaw[static_cast<size_t>(j) * static_cast<size_t>(sw) + static_cast<size_t>(i)] =
                    clamp01((grad - 6.0f) * (1.0f / 18.0f));
        }
    }

    std::vector<float> edgeDil(static_cast<size_t>(sw) * static_cast<size_t>(sh), 0.0f);
    for (int j = 0; j < sh; ++j) {
        const int jm1 = std::max(0, j - 1);
        const int jp1 = std::min(sh - 1, j + 1);
        for (int i = 0; i < sw; ++i) {
            const int im1 = std::max(0, i - 1);
            const int ip1 = std::min(sw - 1, i + 1);
            float mx = 0.0f;
            for (int yy = jm1; yy <= jp1; ++yy) {
                for (int xx = im1; xx <= ip1; ++xx) {
                    mx = std::max(mx, edgeRaw[static_cast<size_t>(yy) * static_cast<size_t>(sw) + static_cast<size_t>(xx)]);
                }
            }
            edgeDil[static_cast<size_t>(j) * static_cast<size_t>(sw) + static_cast<size_t>(i)] = mx;
        }
    }

    // 2) Precompute horizontal lookup tables once for extW and rw (eliminates per-pixel std::floor / cubic / sdiv).
    std::vector<int> extDstX(static_cast<size_t>(extW));
    std::vector<int> extEdgeIx(static_cast<size_t>(extW));
    std::vector<int> extEdgeIx1(static_cast<size_t>(extW));
    std::vector<float> extEdgeWx(static_cast<size_t>(extW));
    std::vector<int> extNearSx(static_cast<size_t>(extW));
    std::vector<int> bicOff0(static_cast<size_t>(extW));
    std::vector<int> bicOff1(static_cast<size_t>(extW));
    std::vector<int> bicOff2(static_cast<size_t>(extW));
    std::vector<int> bicOff3(static_cast<size_t>(extW));
    std::vector<float> bicWx(static_cast<size_t>(extW) * 4U);

    for (int i = 0; i < extW; ++i) {
        const int gx = clampInt(x0 - padR + i, 0, dstW - 1);
        extDstX[static_cast<size_t>(i)] = gx;
        const float fx = std::max(0.0f, std::min(static_cast<float>(srcW - 1),
                                                 (static_cast<float>(gx) + 0.5f) * invScaleX - 0.5f));
        const float lx = std::max(0.0f, std::min(static_cast<float>(sw - 1), fx - static_cast<float>(sx0)));
        const int ix = static_cast<int>(lx);
        extEdgeIx[static_cast<size_t>(i)] = ix;
        extEdgeIx1[static_cast<size_t>(i)] = std::min(ix + 1, sw - 1);
        extEdgeWx[static_cast<size_t>(i)] = lx - static_cast<float>(ix);
        extNearSx[static_cast<size_t>(i)] = clampInt(static_cast<int>(fx + 0.5f) - sx0, 0, sw - 1);

        const int bix = static_cast<int>(std::floor(fx));
        const float btx = fx - static_cast<float>(bix);
        const float t2 = btx * btx;
        const float t3 = t2 * btx;
        bicWx[static_cast<size_t>(i) * 4U + 0U] = -0.5f * t3 + t2 - 0.5f * btx;
        bicWx[static_cast<size_t>(i) * 4U + 1U] = 1.5f * t3 - 2.5f * t2 + 1.0f;
        bicWx[static_cast<size_t>(i) * 4U + 2U] = -1.5f * t3 + 2.0f * t2 + 0.5f * btx;
        bicWx[static_cast<size_t>(i) * 4U + 3U] = 0.5f * t3 - 0.5f * t2;
        bicOff0[static_cast<size_t>(i)] = clampInt(bix - 1 - sx0, 0, sw - 1) * 3;
        bicOff1[static_cast<size_t>(i)] = clampInt(bix + 0 - sx0, 0, sw - 1) * 3;
        bicOff2[static_cast<size_t>(i)] = clampInt(bix + 1 - sx0, 0, sw - 1) * 3;
        bicOff3[static_cast<size_t>(i)] = clampInt(bix + 2 - sx0, 0, sw - 1) * 3;
    }

    std::vector<int> maskBx0(mask.enabled ? static_cast<size_t>(rw) : 1U, 0);
    std::vector<int> maskBx1(mask.enabled ? static_cast<size_t>(rw) : 1U, 0);
    std::vector<float> maskWx(mask.enabled ? static_cast<size_t>(rw) : 1U, 0.0f);
    int maskMinBx = 0;
    int maskMaxBx = -1;
    if (mask.enabled) {
        maskMinBx = mask.bw - 1;
        maskMaxBx = 0;
        for (int i = 0; i < rw; ++i) {
            const float fx = (static_cast<float>(x0 + i) + 0.5f) * mask.invBlock - 0.5f;
            const int ix = static_cast<int>(std::floor(fx));
            const int b0 = clampInt(ix, 0, mask.bw - 1);
            const int b1 = clampInt(ix + 1, 0, mask.bw - 1);
            maskBx0[static_cast<size_t>(i)] = b0;
            maskBx1[static_cast<size_t>(i)] = b1;
            maskWx[static_cast<size_t>(i)] = fx - static_cast<float>(ix);
            maskMinBx = std::min(maskMinBx, b0);
            maskMaxBx = std::max(maskMaxBx, b1);
        }
    }

    const int srcRowFloats = sw * 3;
    std::vector<float> vBicRow(static_cast<size_t>(srcRowFloats), 0.0f);
    std::vector<float> edgeRow1D(static_cast<size_t>(sw), 0.0f);
    std::vector<float> fusedRing(static_cast<size_t>(ringRows) * static_cast<size_t>(extW) * 3U, 0.0f);
    std::vector<float> fLumaRow(doUsm ? static_cast<size_t>(extW) : 1U, 0.0f);
    std::vector<float> hBlurRing(doUsm ? static_cast<size_t>(ringRows) * static_cast<size_t>(rw) : 1U, 0.0f);
    std::vector<float> hMinRing(doUsm ? static_cast<size_t>(ringRows) * static_cast<size_t>(rw) : 1U, 0.0f);
    std::vector<float> hMaxRing(doUsm ? static_cast<size_t>(ringRows) * static_cast<size_t>(rw) : 1U, 0.0f);
    std::vector<float> vBlur(doUsm ? static_cast<size_t>(rw) : 1U, 0.0f);
    std::vector<float> vMin(doUsm ? static_cast<size_t>(rw) : 1U, 0.0f);
    std::vector<float> vMax(doUsm ? static_cast<size_t>(rw) : 1U, 0.0f);
    std::vector<const float *> blurPtrs(static_cast<size_t>(2 * blurR + 1), nullptr);
    std::vector<const float *> minPtrs(static_cast<size_t>(2 * clampR + 1), nullptr);
    std::vector<const float *> maxPtrs(static_cast<size_t>(2 * clampR + 1), nullptr);

    auto prepareRingRow = [&](int dstYGlobal, int slot) {
        const int cy = clampInt(dstYGlobal, 0, dstH - 1);
        const uint8_t *dRow = dstBase + static_cast<size_t>(cy) * dstStride;
        const float fy = std::max(0.0f, std::min(static_cast<float>(srcH - 1),
                                                 (static_cast<float>(cy) + 0.5f) * invScaleY - 0.5f));
        const float ly = std::max(0.0f, std::min(static_cast<float>(sh - 1), fy - static_cast<float>(sy0)));
        const int eiy = static_cast<int>(ly);
        const int eiy1 = std::min(eiy + 1, sh - 1);
        const float ewy = ly - static_cast<float>(eiy);
        const float oneMinusEwy = 1.0f - ewy;
        const float *eRow0 = edgeDil.data() + static_cast<size_t>(eiy) * static_cast<size_t>(sw);
        const float *eRow1 = edgeDil.data() + static_cast<size_t>(eiy1) * static_cast<size_t>(sw);
        for (int s = 0; s < sw; ++s) {
            edgeRow1D[static_cast<size_t>(s)] = oneMinusEwy * eRow0[s] + ewy * eRow1[s];
        }

        if (cleanGamma < 0.999f) {
            const int biy = static_cast<int>(std::floor(fy));
            const float bty = fy - static_cast<float>(biy);
            const float t2 = bty * bty;
            const float t3 = t2 * bty;
            const float wy0 = -0.5f * t3 + t2 - 0.5f * bty;
            const float wy1 = 1.5f * t3 - 2.5f * t2 + 1.0f;
            const float wy2 = -1.5f * t3 + 2.0f * t2 + 0.5f * bty;
            const float wy3 = 0.5f * t3 - 0.5f * t2;
            const float * __restrict sr0 = srcRgb.data() + static_cast<size_t>(clampInt(biy - 1 - sy0, 0, sh - 1)) * static_cast<size_t>(srcRowFloats);
            const float * __restrict sr1 = srcRgb.data() + static_cast<size_t>(clampInt(biy + 0 - sy0, 0, sh - 1)) * static_cast<size_t>(srcRowFloats);
            const float * __restrict sr2 = srcRgb.data() + static_cast<size_t>(clampInt(biy + 1 - sy0, 0, sh - 1)) * static_cast<size_t>(srcRowFloats);
            const float * __restrict sr3 = srcRgb.data() + static_cast<size_t>(clampInt(biy + 2 - sy0, 0, sh - 1)) * static_cast<size_t>(srcRowFloats);
            float * __restrict vb = vBicRow.data();
            for (int j = 0; j < srcRowFloats; ++j) {
                vb[j] = wy0 * sr0[j] + wy1 * sr1[j] + wy2 * sr2[j] + wy3 * sr3[j];
            }
        }

        const int syNear = clampInt(static_cast<int>(fy + 0.5f) - sy0, 0, sh - 1);
        const uint8_t *opaqueRow = srcOpaque.data() + static_cast<size_t>(syNear) * static_cast<size_t>(sw);
        float * __restrict fRow = fusedRing.data() + static_cast<size_t>(slot) * static_cast<size_t>(extW) * 3U;
        float * __restrict fLum = fLumaRow.data();

        for (int i = 0; i < extW; ++i) {
            const uint8_t *dp = dRow + static_cast<size_t>(extDstX[static_cast<size_t>(i)]) * 4U;
            float srR = static_cast<float>(dp[0]);
            float srG = static_cast<float>(dp[1]);
            float srB = static_cast<float>(dp[2]);
            const uint8_t da = dp[3];
            if (!(alphaGuard && da < 240U) && cleanGamma < 0.999f) {
                const float e0 = edgeRow1D[static_cast<size_t>(extEdgeIx[static_cast<size_t>(i)])];
                const float e1 = edgeRow1D[static_cast<size_t>(extEdgeIx1[static_cast<size_t>(i)])];
                const float e = e0 + (e1 - e0) * extEdgeWx[static_cast<size_t>(i)];
                if (e < 0.999f && (!alphaGuard || opaqueRow[extNearSx[static_cast<size_t>(i)]] != 0U)) {
                    const float *bw = bicWx.data() + static_cast<size_t>(i) * 4U;
                    const float *c0 = vBicRow.data() + bicOff0[static_cast<size_t>(i)];
                    const float *c1 = vBicRow.data() + bicOff1[static_cast<size_t>(i)];
                    const float *c2 = vBicRow.data() + bicOff2[static_cast<size_t>(i)];
                    const float *c3 = vBicRow.data() + bicOff3[static_cast<size_t>(i)];
                    const float bicR = std::max(0.0f, std::min(255.0f, bw[0] * c0[0] + bw[1] * c1[0] + bw[2] * c2[0] + bw[3] * c3[0]));
                    const float bicG = std::max(0.0f, std::min(255.0f, bw[0] * c0[1] + bw[1] * c1[1] + bw[2] * c2[1] + bw[3] * c3[1]));
                    const float bicB = std::max(0.0f, std::min(255.0f, bw[0] * c0[2] + bw[1] * c1[2] + bw[2] * c2[2] + bw[3] * c3[2]));
                    const float wSr = e + (1.0f - e) * cleanGamma;
                    const float wBic = 1.0f - wSr;
                    srR = wSr * srR + wBic * bicR;
                    srG = wSr * srG + wBic * bicG;
                    srB = wSr * srB + wBic * bicB;
                }
            }
            fRow[static_cast<size_t>(i) * 3U + 0U] = srR;
            fRow[static_cast<size_t>(i) * 3U + 1U] = srG;
            fRow[static_cast<size_t>(i) * 3U + 2U] = srB;
            if (doUsm) {
                fLum[i] = 0.299f * srR + 0.587f * srG + 0.114f * srB;
            }
        }

        if (doUsm) {
            float * __restrict hb = hBlurRing.data() + static_cast<size_t>(slot) * static_cast<size_t>(rw);
            float * __restrict hmn = hMinRing.data() + static_cast<size_t>(slot) * static_cast<size_t>(rw);
            float * __restrict hmx = hMaxRing.data() + static_cast<size_t>(slot) * static_cast<size_t>(rw);
            const float * __restrict centerLum = fLum + padR;
            const float wc = usmKernel[static_cast<size_t>(blurR)];
            const int clampTaps = 2 * clampR + 1;
            const float * __restrict cs0 = fLum + (padR - clampR);

#if SR_USE_NEON
            int x = 0;
            for (; x + 4 <= rw; x += 4) {
                float32x4_t acc = vmulq_n_f32(vld1q_f32(centerLum + x), wc);
                for (int r = 1; r <= blurR; ++r) {
                    const float wr = usmKernel[static_cast<size_t>(blurR + r)];
                    const float32x4_t sPair = vaddq_f32(vld1q_f32(centerLum + x - r), vld1q_f32(centerLum + x + r));
                    acc = vfmaq_n_f32(acc, sPair, wr);
                }
                vst1q_f32(hb + x, acc);

                float32x4_t mn = vld1q_f32(cs0 + x);
                float32x4_t mx = mn;
                for (int k = 1; k < clampTaps; ++k) {
                    const float32x4_t v = vld1q_f32(cs0 + x + k);
                    mn = vminq_f32(mn, v);
                    mx = vmaxq_f32(mx, v);
                }
                vst1q_f32(hmn + x, mn);
                vst1q_f32(hmx + x, mx);
            }
            for (; x < rw; ++x) {
                float acc = wc * centerLum[x];
                for (int r = 1; r <= blurR; ++r) {
                    acc += usmKernel[static_cast<size_t>(blurR + r)] * (centerLum[x - r] + centerLum[x + r]);
                }
                hb[x] = acc;
                float mn = cs0[x];
                float mx = mn;
                for (int k = 1; k < clampTaps; ++k) {
                    const float v = cs0[x + k];
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                }
                hmn[x] = mn;
                hmx[x] = mx;
            }
#else
            for (int x = 0; x < rw; ++x) {
                float acc = wc * centerLum[x];
                for (int r = 1; r <= blurR; ++r) {
                    acc += usmKernel[static_cast<size_t>(blurR + r)] * (centerLum[x - r] + centerLum[x + r]);
                }
                hb[x] = acc;
                float mn = cs0[x];
                float mx = mn;
                for (int k = 1; k < clampTaps; ++k) {
                    const float v = cs0[x + k];
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                }
                hmn[x] = mn;
                hmx[x] = mx;
            }
#endif
        }
    };

    for (int y = y0 - padR; y < y0 + padR; ++y) {
        const int slot = ((y - (y0 - padR)) % ringRows + ringRows) % ringRows;
        prepareRingRow(y, slot);
    }

    for (int y = y0; y < y1; ++y) {
        const int nextY = y + padR;
        const int nextSlot = ((nextY - (y0 - padR)) % ringRows + ringRows) % ringRows;
        prepareRingRow(nextY, nextSlot);

        const BlockMaskSampler::RowState maskRow = mask.prepareRow(y);
        if (mask.enabled) {
            uint8_t rowAny = 0U;
            for (int bx = maskMinBx; bx <= maskMaxBx; ++bx) {
                rowAny |= (maskRow.r0[bx] | maskRow.r1[bx]);
                if (rowAny != 0U) break;
            }
            if (rowAny == 0U) {
                continue;
            }
        }

        const int cSlot = ((y - (y0 - padR)) % ringRows + ringRows) % ringRows;
        const float * __restrict cFused =
                fusedRing.data() + (static_cast<size_t>(cSlot) * static_cast<size_t>(extW) + static_cast<size_t>(padR)) * 3U;

        const float fy = std::max(0.0f, std::min(static_cast<float>(srcH - 1),
                                                 (static_cast<float>(y) + 0.5f) * invScaleY - 0.5f));
        const float ly = std::max(0.0f, std::min(static_cast<float>(sh - 1), fy - static_cast<float>(sy0)));
        const int eiy = static_cast<int>(ly);
        const int eiy1 = std::min(eiy + 1, sh - 1);
        const float ewy = ly - static_cast<float>(eiy);
        const float oneMinusEwy = 1.0f - ewy;
        const float *eRow0 = edgeDil.data() + static_cast<size_t>(eiy) * static_cast<size_t>(sw);
        const float *eRow1 = edgeDil.data() + static_cast<size_t>(eiy1) * static_cast<size_t>(sw);
        for (int s = 0; s < sw; ++s) {
            edgeRow1D[static_cast<size_t>(s)] = oneMinusEwy * eRow0[s] + ewy * eRow1[s];
        }

        if (doUsm) {
            const int blurTaps = 2 * blurR + 1;
            for (int k = 0; k < blurTaps; ++k) {
                const int s = (((y - blurR + k) - (y0 - padR)) % ringRows + ringRows) % ringRows;
                blurPtrs[static_cast<size_t>(k)] = hBlurRing.data() + static_cast<size_t>(s) * static_cast<size_t>(rw);
            }
            const int clampTaps = 2 * clampR + 1;
            for (int k = 0; k < clampTaps; ++k) {
                const int s = (((y - clampR + k) - (y0 - padR)) % ringRows + ringRows) % ringRows;
                minPtrs[static_cast<size_t>(k)] = hMinRing.data() + static_cast<size_t>(s) * static_cast<size_t>(rw);
                maxPtrs[static_cast<size_t>(k)] = hMaxRing.data() + static_cast<size_t>(s) * static_cast<size_t>(rw);
            }
            float * __restrict vb = vBlur.data();
            float * __restrict vmn = vMin.data();
            float * __restrict vmx = vMax.data();
            const float wc = usmKernel[static_cast<size_t>(blurR)];
            const float * __restrict bpCenter = blurPtrs[static_cast<size_t>(blurR)];

#if SR_USE_NEON
            int x = 0;
            for (; x + 4 <= rw; x += 4) {
                float32x4_t acc = vmulq_n_f32(vld1q_f32(bpCenter + x), wc);
                for (int r = 1; r <= blurR; ++r) {
                    const float wr = usmKernel[static_cast<size_t>(blurR + r)];
                    const float32x4_t sPair = vaddq_f32(
                            vld1q_f32(blurPtrs[static_cast<size_t>(blurR - r)] + x),
                            vld1q_f32(blurPtrs[static_cast<size_t>(blurR + r)] + x));
                    acc = vfmaq_n_f32(acc, sPair, wr);
                }
                vst1q_f32(vb + x, acc);

                float32x4_t mn = vld1q_f32(minPtrs[0] + x);
                float32x4_t mx = vld1q_f32(maxPtrs[0] + x);
                for (int k = 1; k < clampTaps; ++k) {
                    mn = vminq_f32(mn, vld1q_f32(minPtrs[static_cast<size_t>(k)] + x));
                    mx = vmaxq_f32(mx, vld1q_f32(maxPtrs[static_cast<size_t>(k)] + x));
                }
                vst1q_f32(vmn + x, mn);
                vst1q_f32(vmx + x, mx);
            }
            for (; x < rw; ++x) {
                float acc = wc * bpCenter[x];
                for (int r = 1; r <= blurR; ++r) {
                    acc += usmKernel[static_cast<size_t>(blurR + r)] *
                           (blurPtrs[static_cast<size_t>(blurR - r)][x] + blurPtrs[static_cast<size_t>(blurR + r)][x]);
                }
                vb[x] = acc;
                float mn = minPtrs[0][x];
                float mx = maxPtrs[0][x];
                for (int k = 1; k < clampTaps; ++k) {
                    mn = std::min(mn, minPtrs[static_cast<size_t>(k)][x]);
                    mx = std::max(mx, maxPtrs[static_cast<size_t>(k)][x]);
                }
                vmn[x] = mn;
                vmx[x] = mx;
            }
#else
            for (int x = 0; x < rw; ++x) {
                float acc = wc * bpCenter[x];
                for (int r = 1; r <= blurR; ++r) {
                    acc += usmKernel[static_cast<size_t>(blurR + r)] *
                           (blurPtrs[static_cast<size_t>(blurR - r)][x] + blurPtrs[static_cast<size_t>(blurR + r)][x]);
                }
                vb[x] = acc;
                float mn = minPtrs[0][x];
                float mx = maxPtrs[0][x];
                for (int k = 1; k < clampTaps; ++k) {
                    mn = std::min(mn, minPtrs[static_cast<size_t>(k)][x]);
                    mx = std::max(mx, maxPtrs[static_cast<size_t>(k)][x]);
                }
                vmn[x] = mn;
                vmx[x] = mx;
            }
#endif
        }

        uint8_t *outRow = dstBase + static_cast<size_t>(y) * dstStride + static_cast<size_t>(x0) * 4U;
        for (int i = 0; i < rw; ++i) {
            float m = 1.0f;
            if (mask.enabled) {
                const int bx0 = maskBx0[static_cast<size_t>(i)];
                const int bx1 = maskBx1[static_cast<size_t>(i)];
                const uint8_t m00 = maskRow.r0[bx0];
                const uint8_t m10 = maskRow.r0[bx1];
                const uint8_t m01 = maskRow.r1[bx0];
                const uint8_t m11 = maskRow.r1[bx1];
                if ((m00 | m10 | m01 | m11) == 0U) {
                    continue;
                }
                if (!((m00 != 0U) && (m10 != 0U) && (m01 != 0U) && (m11 != 0U))) {
                    const float wx = maskWx[static_cast<size_t>(i)];
                    const float f00 = m00 != 0U ? 1.0f : 0.0f;
                    const float f10 = m10 != 0U ? 1.0f : 0.0f;
                    const float f01 = m01 != 0U ? 1.0f : 0.0f;
                    const float f11 = m11 != 0U ? 1.0f : 0.0f;
                    const float top = f00 + (f10 - f00) * wx;
                    const float bot = f01 + (f11 - f01) * wx;
                    m = clamp01(top + (bot - top) * maskRow.wy);
                    if (m <= 0.0f) continue;
                }
            }

            uint8_t *px = outRow + static_cast<size_t>(i) * 4U;
            const uint8_t da = px[3];
            if (alphaGuard && da < 240U) {
                continue;
            }
            const size_t off3 = static_cast<size_t>(i) * 3U;
            float postR = cFused[off3 + 0U];
            float postG = cFused[off3 + 1U];
            float postB = cFused[off3 + 2U];

            if (doUsm) {
                const size_t ei = static_cast<size_t>(i + padR);
                const float e0 = edgeRow1D[static_cast<size_t>(extEdgeIx[ei])];
                const float e1 = edgeRow1D[static_cast<size_t>(extEdgeIx1[ei])];
                const float e = e0 + (e1 - e0) * extEdgeWx[ei];
                if (e > 0.001f) {
                    const float yCur = 0.299f * postR + 0.587f * postG + 0.114f * postB;
                    const float gain = usmAmount * e;
                    const float ySharp = std::max(
                            vMin[static_cast<size_t>(i)],
                            std::min(vMax[static_cast<size_t>(i)], yCur + gain * (yCur - vBlur[static_cast<size_t>(i)])));
                    const float dY = ySharp - yCur;
                    postR = std::max(0.0f, std::min(255.0f, postR + dY));
                    postG = std::max(0.0f, std::min(255.0f, postG + dY));
                    postB = std::max(0.0f, std::min(255.0f, postB + dY));
                }
            }

            const int aMax = static_cast<int>(da);
            if (m >= 0.9999f) {
                px[0] = static_cast<uint8_t>(clampInt(static_cast<int>(postR + 0.5f), 0, aMax));
                px[1] = static_cast<uint8_t>(clampInt(static_cast<int>(postG + 0.5f), 0, aMax));
                px[2] = static_cast<uint8_t>(clampInt(static_cast<int>(postB + 0.5f), 0, aMax));
            } else {
                const float oneMinusM = 1.0f - m;
                px[0] = static_cast<uint8_t>(clampInt(static_cast<int>(m * postR + oneMinusM * static_cast<float>(px[0]) + 0.5f), 0, aMax));
                px[1] = static_cast<uint8_t>(clampInt(static_cast<int>(m * postG + oneMinusM * static_cast<float>(px[1]) + 0.5f), 0, aMax));
                px[2] = static_cast<uint8_t>(clampInt(static_cast<int>(m * postB + oneMinusM * static_cast<float>(px[2]) + 0.5f), 0, aMax));
            }
        }
    }

    dstGuard.unlock();
    srcGuard.unlock();
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeApplyTwoPassPostRegion: bad_alloc");
        return JNI_FALSE;
    }
}

} // extern "C"
