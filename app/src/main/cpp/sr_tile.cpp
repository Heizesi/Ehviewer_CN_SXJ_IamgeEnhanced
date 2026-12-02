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
        int dstY) {
    // Map 2x output pixel center (dstX + 0.5, dstY + 0.5) back to source pixel coords.
    float fx = 0.5f * static_cast<float>(dstX) - 0.25f;
    float fy = 0.5f * static_cast<float>(dstY) - 0.25f;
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
                    const uint8_t aOut = sampleBilinearAlpha(
                            srcBase, srcStride, srcImgW, srcImgH, dstX + xLocal, dstY + r);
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

} // extern "C"
