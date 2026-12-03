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
#include <vector>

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

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeAllocStripBuffer(
        JNIEnv *,
        jclass,
        jint maxOutputWidth,
        jint tileOutSize,
        jint overlapOut) {
    auto *ctx = new SrStripContext();
    if (!ctx->ensureCapacity(maxOutputWidth, tileOutSize, overlapOut)) {
        delete ctx;
        return 0;
    }
    return reinterpret_cast<jlong>(ctx);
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
        jboolean unpremultiplyAlpha) {
    if (srcBitmap == nullptr || dstByteBuffer == nullptr || tileSize <= 0) {
        return JNI_FALSE;
    }

    void *dstRaw = env->GetDirectBufferAddress(dstByteBuffer);
    const jlong dstCapacity = env->GetDirectBufferCapacity(dstByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileSize) * static_cast<jlong>(tileSize) * 3LL * static_cast<jlong>(sizeof(float));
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

    const int srcW = static_cast<int>(srcInfo.width);
    const int srcH = static_cast<int>(srcInfo.height);
    const uint32_t srcStride = srcInfo.stride;
    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);

    const size_t planePixels = static_cast<size_t>(tileSize) * static_cast<size_t>(tileSize);
    auto *dstR = static_cast<float *>(dstRaw);
    float *dstG = dstR + planePixels;
    float *dstB = dstG + planePixels;

    std::vector<int> clampedX(static_cast<size_t>(tileSize));
    for (int tx = 0; tx < tileSize; ++tx) {
        clampedX[static_cast<size_t>(tx)] = clampInt(srcX + tx, 0, srcW - 1);
    }

    if (unpremultiplyAlpha == JNI_FALSE) {
        for (int ty = 0; ty < tileSize; ++ty) {
            const int sy = clampInt(srcY + ty, 0, srcH - 1);
            const uint8_t *row = srcBase + static_cast<size_t>(sy) * srcStride;
            const size_t rowOffset = static_cast<size_t>(ty) * static_cast<size_t>(tileSize);
            float *outR = dstR + rowOffset;
            float *outG = dstG + rowOffset;
            float *outB = dstB + rowOffset;
            for (int tx = 0; tx < tileSize; ++tx) {
                const uint8_t *px = row + static_cast<size_t>(clampedX[static_cast<size_t>(tx)]) * 4U;
                outR[tx] = static_cast<float>(px[0]) * kInv255;
                outG[tx] = static_cast<float>(px[1]) * kInv255;
                outB[tx] = static_cast<float>(px[2]) * kInv255;
            }
        }
    } else {
        for (int ty = 0; ty < tileSize; ++ty) {
            const int sy = clampInt(srcY + ty, 0, srcH - 1);
            const uint8_t *row = srcBase + static_cast<size_t>(sy) * srcStride;
            const size_t rowOffset = static_cast<size_t>(ty) * static_cast<size_t>(tileSize);
            float *outR = dstR + rowOffset;
            float *outG = dstG + rowOffset;
            float *outB = dstB + rowOffset;
            for (int tx = 0; tx < tileSize; ++tx) {
                const uint8_t *px = row + static_cast<size_t>(clampedX[static_cast<size_t>(tx)]) * 4U;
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
        }
    }

    AndroidBitmap_unlockPixels(env, srcBitmap);
    return JNI_TRUE;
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
        jlong stripHandle) {
    if (srcByteBuffer == nullptr || dstBitmap == nullptr || tileOutSize <= 0 ||
        validW <= 0 || validH <= 0 || overlapOut < 0 ||
        validX0 < 0 || validY0 < 0 ||
        validX0 + validW > tileOutSize || validY0 + validH > tileOutSize) {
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
        // Every boundary tile slice has validLen > overlapOut, wait: only emitW when also keepRightOverlap
        // could differ if validW < 2*overlapOut, which TilePlan guarantees never happens for interior tiles.
        if ((hasLeftOverlap == JNI_TRUE && validW < overlapOut) ||
            (hasTopOverlap == JNI_TRUE && validH < overlapOut)) {
            return JNI_FALSE;
        }
    }

    const void *srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
    const jlong srcCapacity = env->GetDirectBufferCapacity(srcByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileOutSize) * static_cast<jlong>(tileOutSize) * 3LL * static_cast<jlong>(sizeof(float));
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
    bool srcLocked = false;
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
        srcLocked = true;
    }

    void *dstPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        dstPixels == nullptr) {
        if (srcLocked) {
            AndroidBitmap_unlockPixels(env, srcBitmap);
        }
        return JNI_FALSE;
    }

    const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
    const auto *srcR = static_cast<const float *>(srcRaw);
    const float *srcG = srcR + planePixels;
    const float *srcB = srcG + planePixels;

    const auto *srcBase = static_cast<const uint8_t *>(srcPixels);
    auto *dstBase = static_cast<uint8_t *>(dstPixels);
    const int srcImgW = static_cast<int>(srcInfo.width);
    const int srcImgH = static_cast<int>(srcInfo.height);
    const uint32_t srcStride = srcInfo.stride;
    const uint32_t dstStride = dstInfo.stride;

    const int rowStripWidth = ctx != nullptr ? ctx->maxOutputWidth : dstW;
    const float *weights = (ctx != nullptr && !ctx->weights.empty()) ? ctx->weights.data() : nullptr;

    for (int r = 0; r < validH; ++r) {
        const size_t srcRowBase =
                static_cast<size_t>(validY0 + r) * static_cast<size_t>(tileOutSize) +
                static_cast<size_t>(validX0);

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

        // Note: Save the right overlap BEFORE writing dst/bottom-strip (no aliasing since emitW..validW
        // is disjoint from 0..emitW, and read from NCHW tensor directly so safe in either order).
        // However, read colOverlap first before overwriting colOverlap for this row so hasLeftOverlap
        // + keepRightOverlap does not overwrite the left region if ever validW < 2*overlapOut.
        // We copy right overlap to a tiny temp if emitW < overlapOut, otherwise copy after emit loop.
        std::vector<float> tmpRight;
        if (keepRightOverlap == JNI_TRUE && emitW < overlapOut) {
            tmpRight.resize(static_cast<size_t>(overlapOut) * 3U);
            for (int k = 0; k < overlapOut; ++k) {
                const size_t sIdx = srcRowBase + static_cast<size_t>(emitW + k);
                tmpRight[static_cast<size_t>(k) * 3U + 0U] = clamp01(srcR[sIdx]);
                tmpRight[static_cast<size_t>(k) * 3U + 1U] = clamp01(srcG[sIdx]);
                tmpRight[static_cast<size_t>(k) * 3U + 2U] = clamp01(srcB[sIdx]);
            }
        }

        for (int xLocal = 0; xLocal < emitW; ++xLocal) {
            const size_t sIdx = srcRowBase + static_cast<size_t>(xLocal);
            float hr = clamp01(srcR[sIdx]);
            float hg = clamp01(srcG[sIdx]);
            float hb = clamp01(srcB[sIdx]);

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
                if (applyAlphaFromSrc == JNI_FALSE) {
                    outPx[0] = floatToUint8(vr);
                    outPx[1] = floatToUint8(vg);
                    outPx[2] = floatToUint8(vb);
                    outPx[3] = 255;
                } else {
                    const float invScaleX = static_cast<float>(srcImgW) / static_cast<float>(dstW);
                    const float invScaleY = static_cast<float>(srcImgH) / static_cast<float>(dstH);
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
                    const size_t sIdx = srcRowBase + static_cast<size_t>(emitW + k);
                    const size_t dIdx = static_cast<size_t>(k) * 3U;
                    dstColRow[dIdx + 0U] = clamp01(srcR[sIdx]);
                    dstColRow[dIdx + 1U] = clamp01(srcG[sIdx]);
                    dstColRow[dIdx + 2U] = clamp01(srcB[sIdx]);
                }
            }
        }
    }

    AndroidBitmap_unlockPixels(env, dstBitmap);
    if (srcLocked) {
        AndroidBitmap_unlockPixels(env, srcBitmap);
    }
    return JNI_TRUE;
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
        jboolean applyAlphaFromSrc) {
    if (srcByteBuffer == nullptr || dstBitmap == nullptr || tileOutSize <= 0 ||
        overlapOut < 0 || validW <= 0 || validH <= 0 ||
        validX0 < 0 || validY0 < 0 ||
        validX0 + validW > tileOutSize || validY0 + validH > tileOutSize) {
        return JNI_FALSE;
    }

    const void *srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
    const jlong srcCapacity = env->GetDirectBufferCapacity(srcByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileOutSize) * static_cast<jlong>(tileOutSize) * 3LL * static_cast<jlong>(sizeof(float));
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
    bool srcLocked = false;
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
        srcLocked = true;
    }

    void *dstPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        dstPixels == nullptr) {
        if (srcLocked) {
            AndroidBitmap_unlockPixels(env, srcBitmap);
        }
        return JNI_FALSE;
    }

    const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
    const auto *srcR = static_cast<const float *>(srcRaw);
    const float *srcG = srcR + planePixels;
    const float *srcB = srcG + planePixels;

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

            const float w = wx * wy;
            const size_t sIdx = srcRowBase + static_cast<size_t>(x);
            const float cR = clamp01(srcR[sIdx]);
            const float cG = clamp01(srcG[sIdx]);
            const float cB = clamp01(srcB[sIdx]);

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

    AndroidBitmap_unlockPixels(env, dstBitmap);
    if (srcLocked) {
        AndroidBitmap_unlockPixels(env, srcBitmap);
    }
    return JNI_TRUE;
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
    auto *ctx = reinterpret_cast<SrStripContext *>(stripHandle);
    if (!ctx->ensurePartialCapacity(dstWidth, tileOutSize, overlapOut)) {
        return JNI_FALSE;
    }
    ctx->resetPartialPass();
    return JNI_TRUE;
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
        jlong stripHandle) {
    if (dstBitmap == nullptr || tileOutSize <= 0 || overlapOut < 0 ||
        validW <= 0 || validH <= 0 || validX0 < 0 || validY0 < 0 ||
        validX0 + validW > tileOutSize || validY0 + validH > tileOutSize) {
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

    const void *srcRaw = nullptr;
    const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
    if (isDirty == JNI_TRUE) {
        if (srcByteBuffer == nullptr) {
            return JNI_FALSE;
        }
        srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
        const jlong srcCapacity = env->GetDirectBufferCapacity(srcByteBuffer);
        const jlong requiredBytes =
                static_cast<jlong>(planePixels) * 3LL * static_cast<jlong>(sizeof(float));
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
    bool srcLocked = false;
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
        srcLocked = true;
    }

    void *dstPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        dstPixels == nullptr) {
        if (srcLocked) {
            AndroidBitmap_unlockPixels(env, srcBitmap);
        }
        return JNI_FALSE;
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
    const int rowStripWidth = ctx != nullptr ? ctx->maxOutputWidth : dstW;
    const float *weights = (ctx != nullptr && !ctx->weights.empty()) ? ctx->weights.data() : nullptr;

    if (isDirty == JNI_TRUE) {
        const auto *srcR = static_cast<const float *>(srcRaw);
        const float *srcG = srcR + planePixels;
        const float *srcB = srcG + planePixels;
        std::vector<float> tmpRight4;

        for (int r = 0; r < validH; ++r) {
            const size_t srcRowBase =
                    static_cast<size_t>(validY0 + r) * static_cast<size_t>(tileOutSize) +
                    static_cast<size_t>(validX0);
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
                    const size_t sIdx = srcRowBase + static_cast<size_t>(emitW + k);
                    const size_t tIdx = static_cast<size_t>(k) * 4U;
                    tmpRight4[tIdx + 0U] = w * clamp01(srcR[sIdx]);
                    tmpRight4[tIdx + 1U] = w * clamp01(srcG[sIdx]);
                    tmpRight4[tIdx + 2U] = w * clamp01(srcB[sIdx]);
                    tmpRight4[tIdx + 3U] = w;
                }
            }

            for (int xLocal = 0; xLocal < emitW; ++xLocal) {
                const float wx = (hasLeftOverlap == JNI_TRUE && xLocal < overlapOut)
                        ? weights[xLocal]
                        : 1.0f;
                const float w = wx * wy;
                const size_t sIdx = srcRowBase + static_cast<size_t>(xLocal);
                float vR = w * clamp01(srcR[sIdx]);
                float vG = w * clamp01(srcG[sIdx]);
                float vB = w * clamp01(srcB[sIdx]);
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
                    blendWeightedPixelToDst(
                            dstRow + static_cast<size_t>(xLocal) * 4U,
                            vR,
                            vG,
                            vB,
                            vW,
                            applyAlphaFromSrc == JNI_TRUE,
                            srcBase,
                            srcStride,
                            srcImgW,
                            srcImgH,
                            dstX + xLocal,
                            dstY + r,
                            invScaleX,
                            invScaleY);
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
                        const size_t sIdx = srcRowBase + static_cast<size_t>(emitW + k);
                        const size_t dIdx = static_cast<size_t>(k) * 4U;
                        dstColRow4[dIdx + 0U] = w * clamp01(srcR[sIdx]);
                        dstColRow4[dIdx + 1U] = w * clamp01(srcG[sIdx]);
                        dstColRow4[dIdx + 2U] = w * clamp01(srcB[sIdx]);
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
                    blendWeightedPixelToDst(
                            dstRow + static_cast<size_t>(xLocal) * 4U,
                            vR,
                            vG,
                            vB,
                            vW,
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

    AndroidBitmap_unlockPixels(env, dstBitmap);
    if (srcLocked) {
        AndroidBitmap_unlockPixels(env, srcBitmap);
    }
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeResampleTilePlanarChw(
        JNIEnv *env,
        jclass,
        jobject srcByteBuffer,
        jint srcTileOutSize,
        jobject dstByteBuffer,
        jint dstTileOutSize) {
    if (srcByteBuffer == nullptr || dstByteBuffer == nullptr ||
        srcTileOutSize <= 0 || dstTileOutSize <= 0) {
        return JNI_FALSE;
    }

    const void *srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
    void *dstRaw = env->GetDirectBufferAddress(dstByteBuffer);
    const jlong srcCapacity = env->GetDirectBufferCapacity(srcByteBuffer);
    const jlong dstCapacity = env->GetDirectBufferCapacity(dstByteBuffer);
    const jlong srcBytes =
            static_cast<jlong>(srcTileOutSize) * static_cast<jlong>(srcTileOutSize) * 3LL * static_cast<jlong>(sizeof(float));
    const jlong dstBytes =
            static_cast<jlong>(dstTileOutSize) * static_cast<jlong>(dstTileOutSize) * 3LL * static_cast<jlong>(sizeof(float));
    if (srcRaw == nullptr || dstRaw == nullptr || srcCapacity < srcBytes || dstCapacity < dstBytes) {
        return JNI_FALSE;
    }

    const auto *src = static_cast<const float *>(srcRaw);
    auto *dst = static_cast<float *>(dstRaw);
    const size_t srcPlane = static_cast<size_t>(srcTileOutSize) * static_cast<size_t>(srcTileOutSize);
    const size_t dstPlane = static_cast<size_t>(dstTileOutSize) * static_cast<size_t>(dstTileOutSize);

    if (srcTileOutSize == dstTileOutSize) {
        if (src != dst) {
            std::copy(src, src + srcPlane * 3U, dst);
        }
        return JNI_TRUE;
    }

    if (src == dst) {
        return JNI_FALSE;
    }

    // Exact 2x2 box average when downsampling 4x -> 2x.
    if (srcTileOutSize == dstTileOutSize * 2) {
        for (int c = 0; c < 3; ++c) {
            const float *sp = src + static_cast<size_t>(c) * srcPlane;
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
        const float *sp = src + static_cast<size_t>(c) * srcPlane;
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
}

} // extern "C"
