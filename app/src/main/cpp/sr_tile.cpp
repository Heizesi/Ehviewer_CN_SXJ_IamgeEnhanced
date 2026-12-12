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
#include "sr_tile_internal.h"

namespace {

constexpr float kInv255 = 1.0f / 255.0f;

using sr_tile::kBufFmtNchwFp32;
using sr_tile::kBufFmtNchwFp16;
using sr_tile::kBufFmtNhwcFp16;
using sr_tile::kBufFmtNhwcUint8;
using sr_tile::kBufFmtNhwcFp32;
using sr_tile::kBufFmtNchwUint8;
using sr_tile::kBufFmtNhwcUint8Luma;
using sr_tile::bufferFormatChannels;
using sr_tile::bufferFormatElemBytes;
using sr_tile::isValidBufferFormat;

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
    std::vector<float> rowScratch;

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
        const size_t scratchFloats = static_cast<size_t>(tileOutSize) * 3U;
        if (rowScratch.size() < scratchFloats) {
            rowScratch.resize(scratchFloats, 0.0f);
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

inline void loadTileRowFp32(
        const void *srcRaw,
        int tileWidth,
        size_t planePixels,
        int rowY,
        int startX,
        int count,
        int srcFormat,
        float *bufR,
        float *bufG,
        float *bufB,
        const float **outR,
        const float **outG,
        const float **outB) {
    const size_t rowOffset =
            static_cast<size_t>(rowY) * static_cast<size_t>(tileWidth) + static_cast<size_t>(startX);
    if (srcFormat == kBufFmtNchwFp32) {
        const auto *base = static_cast<const float *>(srcRaw);
        *outR = base + rowOffset;
        *outG = base + planePixels + rowOffset;
        *outB = base + planePixels * 2U + rowOffset;
        return;
    }
    if (srcFormat == kBufFmtNchwFp16) {
        const auto *base16 = static_cast<const uint16_t *>(srcRaw);
        convertFp16RowToFp32(base16 + rowOffset, bufR, count);
        convertFp16RowToFp32(base16 + planePixels + rowOffset, bufG, count);
        convertFp16RowToFp32(base16 + planePixels * 2U + rowOffset, bufB, count);
        *outR = bufR;
        *outG = bufG;
        *outB = bufB;
        return;
    }
    if (srcFormat == kBufFmtNhwcUint8) {
        const auto *src = static_cast<const uint8_t *>(srcRaw) + rowOffset * 3U;
        int i = 0;
#if SR_USE_NEON
        for (; i + 16 <= count; i += 16) {
            const uint8x16x3_t rgb = vld3q_u8(src + static_cast<size_t>(i) * 3U);
            const uint16x8_t rLo16 = vmovl_u8(vget_low_u8(rgb.val[0]));
            const uint16x8_t rHi16 = vmovl_u8(vget_high_u8(rgb.val[0]));
            const uint16x8_t gLo16 = vmovl_u8(vget_low_u8(rgb.val[1]));
            const uint16x8_t gHi16 = vmovl_u8(vget_high_u8(rgb.val[1]));
            const uint16x8_t bLo16 = vmovl_u8(vget_low_u8(rgb.val[2]));
            const uint16x8_t bHi16 = vmovl_u8(vget_high_u8(rgb.val[2]));
            vst1q_f32(bufR + i + 0, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(rLo16))), kInv255));
            vst1q_f32(bufR + i + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(rLo16))), kInv255));
            vst1q_f32(bufR + i + 8, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(rHi16))), kInv255));
            vst1q_f32(bufR + i + 12, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(rHi16))), kInv255));
            vst1q_f32(bufG + i + 0, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(gLo16))), kInv255));
            vst1q_f32(bufG + i + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(gLo16))), kInv255));
            vst1q_f32(bufG + i + 8, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(gHi16))), kInv255));
            vst1q_f32(bufG + i + 12, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(gHi16))), kInv255));
            vst1q_f32(bufB + i + 0, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(bLo16))), kInv255));
            vst1q_f32(bufB + i + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(bLo16))), kInv255));
            vst1q_f32(bufB + i + 8, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(bHi16))), kInv255));
            vst1q_f32(bufB + i + 12, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(bHi16))), kInv255));
        }
#endif
        for (; i < count; ++i) {
            bufR[i] = static_cast<float>(src[static_cast<size_t>(i) * 3U + 0U]) * kInv255;
            bufG[i] = static_cast<float>(src[static_cast<size_t>(i) * 3U + 1U]) * kInv255;
            bufB[i] = static_cast<float>(src[static_cast<size_t>(i) * 3U + 2U]) * kInv255;
        }
        *outR = bufR;
        *outG = bufG;
        *outB = bufB;
        return;
    }
    if (srcFormat == kBufFmtNhwcUint8Luma) {
        const auto *src = static_cast<const uint8_t *>(srcRaw) + rowOffset;
        int i = 0;
#if SR_USE_NEON
        for (; i + 16 <= count; i += 16) {
            const uint8x16_t y = vld1q_u8(src + i);
            const uint16x8_t yLo16 = vmovl_u8(vget_low_u8(y));
            const uint16x8_t yHi16 = vmovl_u8(vget_high_u8(y));
            const float32x4_t f0 = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(yLo16))), kInv255);
            const float32x4_t f1 = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(yLo16))), kInv255);
            const float32x4_t f2 = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(yHi16))), kInv255);
            const float32x4_t f3 = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(yHi16))), kInv255);
            vst1q_f32(bufR + i + 0, f0); vst1q_f32(bufR + i + 4, f1);
            vst1q_f32(bufR + i + 8, f2); vst1q_f32(bufR + i + 12, f3);
            vst1q_f32(bufG + i + 0, f0); vst1q_f32(bufG + i + 4, f1);
            vst1q_f32(bufG + i + 8, f2); vst1q_f32(bufG + i + 12, f3);
            vst1q_f32(bufB + i + 0, f0); vst1q_f32(bufB + i + 4, f1);
            vst1q_f32(bufB + i + 8, f2); vst1q_f32(bufB + i + 12, f3);
        }
#endif
        for (; i < count; ++i) {
            const float fy = static_cast<float>(src[i]) * kInv255;
            bufR[i] = fy;
            bufG[i] = fy;
            bufB[i] = fy;
        }
        *outR = bufR;
        *outG = bufG;
        *outB = bufB;
        return;
    }
    if (srcFormat == kBufFmtNhwcFp16) {
        const auto *src = static_cast<const uint16_t *>(srcRaw) + rowOffset * 3U;
        int i = 0;
#if SR_USE_NEON
        for (; i + 8 <= count; i += 8) {
            const uint16x8x3_t rgb = vld3q_u16(src + static_cast<size_t>(i) * 3U);
            vst1q_f32(bufR + i, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(rgb.val[0]))));
            vst1q_f32(bufR + i + 4, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(rgb.val[0]))));
            vst1q_f32(bufG + i, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(rgb.val[1]))));
            vst1q_f32(bufG + i + 4, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(rgb.val[1]))));
            vst1q_f32(bufB + i, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(rgb.val[2]))));
            vst1q_f32(bufB + i + 4, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(rgb.val[2]))));
        }
#endif
        for (; i < count; ++i) {
            bufR[i] = fp16ToFp32(src[static_cast<size_t>(i) * 3U + 0U]);
            bufG[i] = fp16ToFp32(src[static_cast<size_t>(i) * 3U + 1U]);
            bufB[i] = fp16ToFp32(src[static_cast<size_t>(i) * 3U + 2U]);
        }
        *outR = bufR;
        *outG = bufG;
        *outB = bufB;
        return;
    }
    if (srcFormat == kBufFmtNhwcFp32) {
        const auto *src = static_cast<const float *>(srcRaw) + rowOffset * 3U;
        int i = 0;
#if SR_USE_NEON
        for (; i + 4 <= count; i += 4) {
            const float32x4x3_t rgb = vld3q_f32(src + static_cast<size_t>(i) * 3U);
            vst1q_f32(bufR + i, rgb.val[0]);
            vst1q_f32(bufG + i, rgb.val[1]);
            vst1q_f32(bufB + i, rgb.val[2]);
        }
#endif
        for (; i < count; ++i) {
            bufR[i] = src[static_cast<size_t>(i) * 3U + 0U];
            bufG[i] = src[static_cast<size_t>(i) * 3U + 1U];
            bufB[i] = src[static_cast<size_t>(i) * 3U + 2U];
        }
        *outR = bufR;
        *outG = bufG;
        *outB = bufB;
        return;
    }
    // kBufFmtNchwUint8
    const auto *base8 = static_cast<const uint8_t *>(srcRaw);
    const uint8_t *sR = base8 + rowOffset;
    const uint8_t *sG = base8 + planePixels + rowOffset;
    const uint8_t *sB = base8 + planePixels * 2U + rowOffset;
    for (int i = 0; i < count; ++i) {
        bufR[i] = static_cast<float>(sR[i]) * kInv255;
        bufG[i] = static_cast<float>(sG[i]) * kInv255;
        bufB[i] = static_cast<float>(sB[i]) * kInv255;
    }
    *outR = bufR;
    *outG = bufG;
    *outB = bufB;
}

inline void storeTileRowFromFp32(
        void *dstRaw,
        size_t planePixels,
        size_t rowOffset,
        int count,
        int dstFormat,
        const float *inR,
        const float *inG,
        const float *inB) {
    if (dstFormat == kBufFmtNchwFp32) {
        auto *dst32 = static_cast<float *>(dstRaw);
        std::memcpy(dst32 + rowOffset, inR, static_cast<size_t>(count) * sizeof(float));
        std::memcpy(dst32 + planePixels + rowOffset, inG, static_cast<size_t>(count) * sizeof(float));
        std::memcpy(dst32 + planePixels * 2U + rowOffset, inB, static_cast<size_t>(count) * sizeof(float));
        return;
    }
    if (dstFormat == kBufFmtNchwFp16) {
        auto *dst16 = static_cast<uint16_t *>(dstRaw);
        convertFp32RowToFp16(inR, dst16 + rowOffset, count);
        convertFp32RowToFp16(inG, dst16 + planePixels + rowOffset, count);
        convertFp32RowToFp16(inB, dst16 + planePixels * 2U + rowOffset, count);
        return;
    }
    if (dstFormat == kBufFmtNhwcUint8) {
        auto *dst8 = static_cast<uint8_t *>(dstRaw) + rowOffset * 3U;
        int i = 0;
#if SR_USE_NEON
        const float32x4_t vZero = vdupq_n_f32(0.0f);
        const float32x4_t vOne = vdupq_n_f32(1.0f);
        const float32x4_t v255 = vdupq_n_f32(255.0f);
        const float32x4_t vHalf = vdupq_n_f32(0.5f);
        auto pack8 = [&](const float *src) -> uint8x8_t {
            const float32x4_t lo = vfmaq_f32(vHalf, vminq_f32(vOne, vmaxq_f32(vZero, vld1q_f32(src))), v255);
            const float32x4_t hi = vfmaq_f32(vHalf, vminq_f32(vOne, vmaxq_f32(vZero, vld1q_f32(src + 4))), v255);
            return vqmovn_u16(vcombine_u16(vqmovn_u32(vcvtq_u32_f32(lo)), vqmovn_u32(vcvtq_u32_f32(hi))));
        };
        for (; i + 8 <= count; i += 8) {
            uint8x8x3_t rgb;
            rgb.val[0] = pack8(inR + i);
            rgb.val[1] = pack8(inG + i);
            rgb.val[2] = pack8(inB + i);
            vst3_u8(dst8 + static_cast<size_t>(i) * 3U, rgb);
        }
#endif
        for (; i < count; ++i) {
            dst8[static_cast<size_t>(i) * 3U + 0U] = floatToUint8(inR[i]);
            dst8[static_cast<size_t>(i) * 3U + 1U] = floatToUint8(inG[i]);
            dst8[static_cast<size_t>(i) * 3U + 2U] = floatToUint8(inB[i]);
        }
        return;
    }
    if (dstFormat == kBufFmtNhwcUint8Luma) {
        auto *dst8 = static_cast<uint8_t *>(dstRaw) + rowOffset;
        for (int i = 0; i < count; ++i) {
            dst8[i] = floatToUint8(0.25f * inR[i] + 0.50f * inG[i] + 0.25f * inB[i]);
        }
        return;
    }
    if (dstFormat == kBufFmtNhwcFp16) {
        auto *dst16 = static_cast<uint16_t *>(dstRaw) + rowOffset * 3U;
        int i = 0;
#if SR_USE_NEON
        for (; i + 8 <= count; i += 8) {
            uint16x8x3_t rgb;
            rgb.val[0] = vcombine_u16(
                    vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(inR + i))),
                    vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(inR + i + 4))));
            rgb.val[1] = vcombine_u16(
                    vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(inG + i))),
                    vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(inG + i + 4))));
            rgb.val[2] = vcombine_u16(
                    vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(inB + i))),
                    vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(inB + i + 4))));
            vst3q_u16(dst16 + static_cast<size_t>(i) * 3U, rgb);
        }
#endif
        for (; i < count; ++i) {
            dst16[static_cast<size_t>(i) * 3U + 0U] = fp32ToFp16(inR[i]);
            dst16[static_cast<size_t>(i) * 3U + 1U] = fp32ToFp16(inG[i]);
            dst16[static_cast<size_t>(i) * 3U + 2U] = fp32ToFp16(inB[i]);
        }
        return;
    }
    if (dstFormat == kBufFmtNhwcFp32) {
        auto *dst32 = static_cast<float *>(dstRaw) + rowOffset * 3U;
        int i = 0;
#if SR_USE_NEON
        for (; i + 4 <= count; i += 4) {
            float32x4x3_t rgb;
            rgb.val[0] = vld1q_f32(inR + i);
            rgb.val[1] = vld1q_f32(inG + i);
            rgb.val[2] = vld1q_f32(inB + i);
            vst3q_f32(dst32 + static_cast<size_t>(i) * 3U, rgb);
        }
#endif
        for (; i < count; ++i) {
            dst32[static_cast<size_t>(i) * 3U + 0U] = inR[i];
            dst32[static_cast<size_t>(i) * 3U + 1U] = inG[i];
            dst32[static_cast<size_t>(i) * 3U + 2U] = inB[i];
        }
        return;
    }
    // kBufFmtNchwUint8
    auto *dst8 = static_cast<uint8_t *>(dstRaw);
    for (int i = 0; i < count; ++i) {
        dst8[rowOffset + static_cast<size_t>(i)] = floatToUint8(inR[i]);
        dst8[planePixels + rowOffset + static_cast<size_t>(i)] = floatToUint8(inG[i]);
        dst8[planePixels * 2U + rowOffset + static_cast<size_t>(i)] = floatToUint8(inB[i]);
    }
}

inline void writeOpaqueRgbaFromFp32Row(
        uint8_t *dstRgba,
        const float *rowR,
        const float *rowG,
        const float *rowB,
        int count) {
    int i = 0;
#if SR_USE_NEON
    const float32x4_t vZero = vdupq_n_f32(0.0f);
    const float32x4_t vOne = vdupq_n_f32(1.0f);
    const float32x4_t v255 = vdupq_n_f32(255.0f);
    const float32x4_t vHalf = vdupq_n_f32(0.5f);
    const uint8x8_t vAlpha = vdup_n_u8(255U);
    auto pack8 = [&](const float *src) -> uint8x8_t {
        const float32x4_t lo = vfmaq_f32(vHalf, vminq_f32(vOne, vmaxq_f32(vZero, vld1q_f32(src))), v255);
        const float32x4_t hi = vfmaq_f32(vHalf, vminq_f32(vOne, vmaxq_f32(vZero, vld1q_f32(src + 4))), v255);
        return vqmovn_u16(vcombine_u16(vqmovn_u32(vcvtq_u32_f32(lo)), vqmovn_u32(vcvtq_u32_f32(hi))));
    };
    for (; i + 8 <= count; i += 8) {
        uint8x8x4_t rgba;
        rgba.val[0] = pack8(rowR + i);
        rgba.val[1] = pack8(rowG + i);
        rgba.val[2] = pack8(rowB + i);
        rgba.val[3] = vAlpha;
        vst4_u8(dstRgba + static_cast<size_t>(i) * 4U, rgba);
    }
#endif
    for (; i < count; ++i) {
        uint8_t *outPx = dstRgba + static_cast<size_t>(i) * 4U;
        outPx[0] = floatToUint8(rowR[i]);
        outPx[1] = floatToUint8(rowG[i]);
        outPx[2] = floatToUint8(rowB[i]);
        outPx[3] = 255U;
    }
}

inline void writeOpaqueRgbaFromNhwcUint8Row(
        uint8_t *dstRgba,
        const uint8_t *srcRgb,
        int count) {
    int i = 0;
#if SR_USE_NEON
    const uint8x16_t vAlpha = vdupq_n_u8(255U);
    for (; i + 16 <= count; i += 16) {
        const uint8x16x3_t rgb = vld3q_u8(srcRgb + static_cast<size_t>(i) * 3U);
        uint8x16x4_t rgba;
        rgba.val[0] = rgb.val[0];
        rgba.val[1] = rgb.val[1];
        rgba.val[2] = rgb.val[2];
        rgba.val[3] = vAlpha;
        vst4q_u8(dstRgba + static_cast<size_t>(i) * 4U, rgba);
    }
#endif
    for (; i < count; ++i) {
        const uint8_t *s = srcRgb + static_cast<size_t>(i) * 3U;
        uint8_t *d = dstRgba + static_cast<size_t>(i) * 4U;
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
        d[3] = 255U;
    }
}
inline void writeOpaqueRgbaFromNhwcUint8LumaRow(
        uint8_t *dstRgba,
        const uint8_t *srcLuma,
        int count) {
    int i = 0;
#if SR_USE_NEON
    const uint8x16_t vAlpha = vdupq_n_u8(255U);
    for (; i + 16 <= count; i += 16) {
        const uint8x16_t y = vld1q_u8(srcLuma + i);
        uint8x16x4_t rgba;
        rgba.val[0] = y;
        rgba.val[1] = y;
        rgba.val[2] = y;
        rgba.val[3] = vAlpha;
        vst4q_u8(dstRgba + static_cast<size_t>(i) * 4U, rgba);
    }
#endif
    for (; i < count; ++i) {
        const uint8_t y = srcLuma[i];
        uint8_t *d = dstRgba + static_cast<size_t>(i) * 4U;
        d[0] = y;
        d[1] = y;
        d[2] = y;
        d[3] = 255U;
    }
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
    const uint8_t *ptr = nullptr;
    std::vector<uint8_t> data;

    struct RowState {
        const uint8_t *r0 = nullptr;
        const uint8_t *r1 = nullptr;
        float wy = 0.0f;
    };

    bool initFromView(const sr_tile::BlockMaskView &view) {
        if (view.blocks == nullptr || view.bw <= 0 || view.bh <= 0 || view.blockOutSize <= 0) {
            enabled = false;
            ptr = nullptr;
            return true;
        }
        bw = view.bw;
        bh = view.bh;
        blockOutSize = view.blockOutSize;
        invBlock = 1.0f / static_cast<float>(blockOutSize);
        ptr = view.blocks;
        enabled = true;
        return true;
    }

    bool init(JNIEnv *env, jbyteArray maskArr, jint maskBw, jint maskBh, jint blkOut) {
        if (maskArr == nullptr || maskBw <= 0 || maskBh <= 0 || blkOut <= 0) {
            enabled = false;
            ptr = nullptr;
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
        ptr = data.data();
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
        st.r0 = ptr + static_cast<size_t>(by0) * static_cast<size_t>(bw);
        st.r1 = ptr + static_cast<size_t>(by1) * static_cast<size_t>(bw);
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

namespace {

using sr_tile::kTileError;
using sr_tile::kTileNeural;
using sr_tile::kTileSolid;
using sr_tile::kTileSmooth;

void extractLockedRectToSlot(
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
        int dstFormat) {
    const size_t planePixels = static_cast<size_t>(canvasSize) * static_cast<size_t>(canvasSize);
    const bool contiguousX = (cropSrcX >= 0 && cropSrcX + slotW <= srcW);
    std::vector<int> clampedX;
    if (!contiguousX) {
        clampedX.resize(static_cast<size_t>(slotW));
        for (int lx = 0; lx < slotW; ++lx) {
            clampedX[static_cast<size_t>(lx)] = clampInt(cropSrcX + lx, 0, srcW - 1);
        }
    }

    // Fast direct integer path: RGBA_8888 -> NHWC UINT8 RGB (0 float math!)
    if (!unpremultiply && dstFormat == kBufFmtNhwcUint8) {
        auto *dstBase8 = static_cast<uint8_t *>(dstRaw);
        for (int ly = 0; ly < slotH; ++ly) {
            const int sy = clampInt(cropSrcY + ly, 0, srcH - 1);
            const uint8_t *row = srcBase + static_cast<size_t>(sy) * srcStride;
            const size_t rowOffset =
                    static_cast<size_t>(slotY + ly) * static_cast<size_t>(canvasSize) +
                    static_cast<size_t>(slotX);
            uint8_t *outRgb = dstBase8 + rowOffset * 3U;
            if (contiguousX) {
                const uint8_t *srcPtr = row + static_cast<size_t>(cropSrcX) * 4U;
                int lx = 0;
#if SR_USE_NEON
                for (; lx + 16 <= slotW; lx += 16) {
                    const uint8x16x4_t rgba = vld4q_u8(srcPtr + static_cast<size_t>(lx) * 4U);
                    uint8x16x3_t rgb;
                    rgb.val[0] = rgba.val[0];
                    rgb.val[1] = rgba.val[1];
                    rgb.val[2] = rgba.val[2];
                    vst3q_u8(outRgb + static_cast<size_t>(lx) * 3U, rgb);
                }
#endif
                for (; lx < slotW; ++lx) {
                    const uint8_t *px = srcPtr + static_cast<size_t>(lx) * 4U;
                    outRgb[static_cast<size_t>(lx) * 3U + 0U] = px[0];
                    outRgb[static_cast<size_t>(lx) * 3U + 1U] = px[1];
                    outRgb[static_cast<size_t>(lx) * 3U + 2U] = px[2];
                }
            } else {
                for (int lx = 0; lx < slotW; ++lx) {
                    const uint8_t *px = row + static_cast<size_t>(clampedX[static_cast<size_t>(lx)]) * 4U;
                    outRgb[static_cast<size_t>(lx) * 3U + 0U] = px[0];
                    outRgb[static_cast<size_t>(lx) * 3U + 1U] = px[1];
                    outRgb[static_cast<size_t>(lx) * 3U + 2U] = px[2];
                }
            }
        }
        return;
    }
    // Fast direct integer path: RGBA_8888 -> NHWC UINT8 1-Channel Luma (exact identity on R==G==B!)
    if (!unpremultiply && dstFormat == kBufFmtNhwcUint8Luma) {
        auto *dstBase8 = static_cast<uint8_t *>(dstRaw);
        for (int ly = 0; ly < slotH; ++ly) {
            const int sy = clampInt(cropSrcY + ly, 0, srcH - 1);
            const uint8_t *row = srcBase + static_cast<size_t>(sy) * srcStride;
            const size_t rowOffset =
                    static_cast<size_t>(slotY + ly) * static_cast<size_t>(canvasSize) +
                    static_cast<size_t>(slotX);
            uint8_t *outY = dstBase8 + rowOffset;
            if (contiguousX) {
                const uint8_t *srcPtr = row + static_cast<size_t>(cropSrcX) * 4U;
                int lx = 0;
#if SR_USE_NEON
                for (; lx + 16 <= slotW; lx += 16) {
                    const uint8x16x4_t rgba = vld4q_u8(srcPtr + static_cast<size_t>(lx) * 4U);
                    const uint8x16_t y = vrhaddq_u8(vrhaddq_u8(rgba.val[0], rgba.val[2]), rgba.val[1]);
                    vst1q_u8(outY + lx, y);
                }
#endif
                for (; lx < slotW; ++lx) {
                    const uint8_t *px = srcPtr + static_cast<size_t>(lx) * 4U;
                    outY[lx] = static_cast<uint8_t>((static_cast<uint32_t>(px[0]) +
                                                     static_cast<uint32_t>(px[1]) * 2U +
                                                     static_cast<uint32_t>(px[2]) + 2U) >> 2U);
                }
            } else {
                for (int lx = 0; lx < slotW; ++lx) {
                    const uint8_t *px = row + static_cast<size_t>(clampedX[static_cast<size_t>(lx)]) * 4U;
                    outY[lx] = static_cast<uint8_t>((static_cast<uint32_t>(px[0]) +
                                                     static_cast<uint32_t>(px[1]) * 2U +
                                                     static_cast<uint32_t>(px[2]) + 2U) >> 2U);
                }
            }
        }
        return;
    }

    std::vector<float> tmpRowBuf;
    const bool needTmpRow = (dstFormat != kBufFmtNchwFp32);
    if (needTmpRow) {
        tmpRowBuf.resize(static_cast<size_t>(slotW) * 3U);
    }
    auto *dstR32 = (dstFormat == kBufFmtNchwFp32) ? static_cast<float *>(dstRaw) : nullptr;
    float *dstG32 = (dstFormat == kBufFmtNchwFp32) ? (dstR32 + planePixels) : nullptr;
    float *dstB32 = (dstFormat == kBufFmtNchwFp32) ? (dstG32 + planePixels) : nullptr;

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
            if (dstFormat == kBufFmtNhwcFp16) {
                auto *outRgb16 = static_cast<uint16_t *>(dstRaw) + rowOffset * 3U;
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
                    uint16x8x3_t rgb16;
                    rgb16.val[0] = vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(rLo)), vreinterpret_u16_f16(vcvt_f16_f32(rHi)));
                    rgb16.val[1] = vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(gLo)), vreinterpret_u16_f16(vcvt_f16_f32(gHi)));
                    rgb16.val[2] = vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(bLo)), vreinterpret_u16_f16(vcvt_f16_f32(bHi)));
                    vst3q_u16(outRgb16 + static_cast<size_t>(lx) * 3U, rgb16);
                }
                for (; lx < slotW; ++lx) {
                    const uint8_t *px = srcPtr + static_cast<size_t>(lx) * 4U;
                    outRgb16[static_cast<size_t>(lx) * 3U + 0U] = fp32ToFp16(static_cast<float>(px[0]) * kInv255);
                    outRgb16[static_cast<size_t>(lx) * 3U + 1U] = fp32ToFp16(static_cast<float>(px[1]) * kInv255);
                    outRgb16[static_cast<size_t>(lx) * 3U + 2U] = fp32ToFp16(static_cast<float>(px[2]) * kInv255);
                }
                continue;
            }
            if (dstFormat == kBufFmtNchwFp16) {
                auto *dstR16 = static_cast<uint16_t *>(dstRaw);
                uint16_t *outR16 = dstR16 + rowOffset;
                uint16_t *outG16 = dstR16 + planePixels + rowOffset;
                uint16_t *outB16 = dstR16 + planePixels * 2U + rowOffset;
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
                continue;
            }
            if (dstFormat == kBufFmtNchwFp32) {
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
                continue;
            }
        }
#endif
        float *outR = needTmpRow ? tmpRowBuf.data() : (dstR32 + rowOffset);
        float *outG = needTmpRow ? (tmpRowBuf.data() + slotW) : (dstG32 + rowOffset);
        float *outB = needTmpRow ? (tmpRowBuf.data() + static_cast<size_t>(slotW) * 2U) : (dstB32 + rowOffset);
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
        if (needTmpRow) {
            storeTileRowFromFp32(dstRaw, planePixels, rowOffset, slotW, dstFormat, outR, outG, outB);
        }
    }
}

void fillConstantColor(
        void *dstRaw,
        int tileOutSize,
        int dstFormat,
        float cR,
        float cG,
        float cB) {
    const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
    const float r = clamp01(cR);
    const float g = clamp01(cG);
    const float b = clamp01(cB);
    if (dstFormat == kBufFmtNhwcUint8) {
        auto *dst8 = static_cast<uint8_t *>(dstRaw);
        const uint8_t uR = floatToUint8(r);
        const uint8_t uG = floatToUint8(g);
        const uint8_t uB = floatToUint8(b);
        size_t i = 0;
#if SR_USE_NEON
        uint8x16x3_t rgb;
        rgb.val[0] = vdupq_n_u8(uR);
        rgb.val[1] = vdupq_n_u8(uG);
        rgb.val[2] = vdupq_n_u8(uB);
        for (; i + 16 <= planePixels; i += 16) {
            vst3q_u8(dst8 + i * 3U, rgb);
        }
#endif
        for (; i < planePixels; ++i) {
            dst8[i * 3U + 0U] = uR;
            dst8[i * 3U + 1U] = uG;
            dst8[i * 3U + 2U] = uB;
        }
        return;
    }
    if (dstFormat == kBufFmtNhwcUint8Luma) {
        auto *dst8 = static_cast<uint8_t *>(dstRaw);
        std::memset(dst8, floatToUint8(0.25f * r + 0.50f * g + 0.25f * b), planePixels);
        return;
    }
    if (dstFormat == kBufFmtNhwcFp16) {
        auto *dst16 = static_cast<uint16_t *>(dstRaw);
        const uint16_t hR = fp32ToFp16(r);
        const uint16_t hG = fp32ToFp16(g);
        const uint16_t hB = fp32ToFp16(b);
        size_t i = 0;
#if SR_USE_NEON
        uint16x8x3_t rgb;
        rgb.val[0] = vdupq_n_u16(hR);
        rgb.val[1] = vdupq_n_u16(hG);
        rgb.val[2] = vdupq_n_u16(hB);
        for (; i + 8 <= planePixels; i += 8) {
            vst3q_u16(dst16 + i * 3U, rgb);
        }
#endif
        for (; i < planePixels; ++i) {
            dst16[i * 3U + 0U] = hR;
            dst16[i * 3U + 1U] = hG;
            dst16[i * 3U + 2U] = hB;
        }
        return;
    }
    if (dstFormat == kBufFmtNchwFp16) {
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
        return;
    }
    if (dstFormat == kBufFmtNhwcFp32) {
        auto *dst32 = static_cast<float *>(dstRaw);
        for (size_t i = 0; i < planePixels; ++i) {
            dst32[i * 3U + 0U] = r;
            dst32[i * 3U + 1U] = g;
            dst32[i * 3U + 2U] = b;
        }
        return;
    }
    if (dstFormat == kBufFmtNchwUint8) {
        auto *dst8 = static_cast<uint8_t *>(dstRaw);
        std::memset(dst8, floatToUint8(r), planePixels);
        std::memset(dst8 + planePixels, floatToUint8(g), planePixels);
        std::memset(dst8 + planePixels * 2U, floatToUint8(b), planePixels);
        return;
    }
    auto *dst32 = static_cast<float *>(dstRaw);
    std::fill(dst32, dst32 + planePixels, r);
    std::fill(dst32 + planePixels, dst32 + planePixels * 2U, g);
    std::fill(dst32 + planePixels * 2U, dst32 + planePixels * 3U, b);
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
        jint dstBufferFormat) {
    if (srcBitmap == nullptr || dstByteBuffer == nullptr || tileSize <= 0 || !isValidBufferFormat(dstBufferFormat)) {
        return JNI_FALSE;
    }

    const jlong elemBytes = static_cast<jlong>(bufferFormatElemBytes(dstBufferFormat));
    void *dstRaw = env->GetDirectBufferAddress(dstByteBuffer);
    const jlong dstCapacity = env->GetDirectBufferCapacity(dstByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileSize) * static_cast<jlong>(tileSize) *
            static_cast<jlong>(bufferFormatChannels(dstBufferFormat)) * elemBytes;
    if (dstRaw == nullptr || dstCapacity < requiredBytes) {
        LOGE("extractTile: invalid DirectByteBuffer addr=%p cap=%lld need=%lld",
             dstRaw, static_cast<long long>(dstCapacity), static_cast<long long>(requiredBytes));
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
        extractLockedRectToSlot(
                static_cast<const uint8_t *>(srcPixels),
                srcInfo.stride,
                static_cast<int>(srcInfo.width),
                static_cast<int>(srcInfo.height),
                srcX,
                srcY,
                dstRaw,
                tileSize,
                0,
                0,
                tileSize,
                tileSize,
                unpremultiplyAlpha == JNI_TRUE,
                dstBufferFormat);
        srcGuard.unlock();
        return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeExtractTileToNchwFloat: bad_alloc");
        return JNI_FALSE;
    }
}

}  // extern "C"

namespace sr_tile {

int probeAndExtractRoutedLocked(
        const LockedBitmap &src,
        void *heavyDstRaw,
        void *fastDstRaw,
        int srcX,
        int srcY,
        int tileSize,
        bool unpremul,
        int heavyDstBufferFormat,
        int fastDstBufferFormat,
        bool enableTier15,
        int enafEdgePermilleThreshold,
        float outSolidRgb[3]) {
    if (src.pixels == nullptr || heavyDstRaw == nullptr || src.width <= 0 || src.height <= 0 ||
        tileSize < 8 || !isValidBufferFormat(heavyDstBufferFormat) ||
        (fastDstRaw != nullptr && !isValidBufferFormat(fastDstBufferFormat))) {
        return kTileError;
    }
    try {
        const int srcW = src.width;
        const int srcH = src.height;
        const uint32_t srcStride = src.stride;
        const uint8_t *srcBase = src.pixels;
        const bool contiguousX = (srcX >= 0 && srcX + tileSize <= srcW);
        const bool canRouteFast = (fastDstRaw != nullptr && enafEdgePermilleThreshold > 0 && !unpremul);
        const bool needFullComplexityScan = enableTier15 || canRouteFast;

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
        uint64_t mildGradPx = 0ULL;      // grad > 12 (for Tier 1.5 gate)
        uint64_t complexEdgePx = 0ULL;   // grad > 24 (for ENAF Tier 2 vs Tier 3)
        uint64_t highFreqLapPx = 0ULL;   // |lap| > 24 (halftone / fine text / hair detector)
        int maxGradSeen = 0;
        int maxSpanSeen = 0;

        std::vector<uint8_t> lumaRows(static_cast<size_t>(tileSize) * 3U, 0U);
        bool earlyNeural = false;
        bool smoothBroken = false;
        bool tier15Broken = !enableTier15 || unpremul;

        for (int ty = 0; ty < tileSize && !earlyNeural; ++ty) {
            const int sy = clampInt(srcY + ty, 0, srcH - 1);
            const uint8_t *row = srcBase + static_cast<size_t>(sy) * srcStride;
            uint8_t *yRow = lumaRows.data() + static_cast<size_t>(ty % 3) * static_cast<size_t>(tileSize);

            int tx = 0;
#if defined(__aarch64__)
            if (contiguousX && !unpremul) {
                const uint8_t *srcPtr = row + static_cast<size_t>(srcX) * 4U;
                uint8x16_t vMinR = vdupq_n_u8(minR), vMaxR = vdupq_n_u8(maxR);
                uint8x16_t vMinG = vdupq_n_u8(minG), vMaxG = vdupq_n_u8(maxG);
                uint8x16_t vMinB = vdupq_n_u8(minB), vMaxB = vdupq_n_u8(maxB);
                const uint8x8_t wR = vdup_n_u8(77U);
                const uint8x8_t wG = vdup_n_u8(150U);
                const uint8x8_t wB = vdup_n_u8(29U);
                const uint16x8_t v128 = vdupq_n_u16(128U);
                for (; tx + 16 <= tileSize; tx += 16) {
                    const uint8x16x4_t rgba = vld4q_u8(srcPtr + static_cast<size_t>(tx) * 4U);
                    vMinR = vminq_u8(vMinR, rgba.val[0]); vMaxR = vmaxq_u8(vMaxR, rgba.val[0]);
                    vMinG = vminq_u8(vMinG, rgba.val[1]); vMaxG = vmaxq_u8(vMaxG, rgba.val[1]);
                    vMinB = vminq_u8(vMinB, rgba.val[2]); vMaxB = vmaxq_u8(vMaxB, rgba.val[2]);
                    sumR += static_cast<uint64_t>(vaddlvq_u8(rgba.val[0]));
                    sumG += static_cast<uint64_t>(vaddlvq_u8(rgba.val[1]));
                    sumB += static_cast<uint64_t>(vaddlvq_u8(rgba.val[2]));

                    uint16x8_t yLo = vmlal_u8(v128, vget_low_u8(rgba.val[0]), wR);
                    yLo = vmlal_u8(yLo, vget_low_u8(rgba.val[1]), wG);
                    yLo = vmlal_u8(yLo, vget_low_u8(rgba.val[2]), wB);
                    uint16x8_t yHi = vmlal_u8(v128, vget_high_u8(rgba.val[0]), wR);
                    yHi = vmlal_u8(yHi, vget_high_u8(rgba.val[1]), wG);
                    yHi = vmlal_u8(yHi, vget_high_u8(rgba.val[2]), wB);
                    vst1q_u8(yRow + tx, vcombine_u8(vshrn_n_u16(yLo, 8), vshrn_n_u16(yHi, 8)));
                }
                minR = vminvq_u8(vMinR); maxR = vmaxvq_u8(vMaxR);
                minG = vminvq_u8(vMinG); maxG = vmaxvq_u8(vMaxG);
                minB = vminvq_u8(vMinB); maxB = vmaxvq_u8(vMaxB);
            }
#endif
            for (; tx < tileSize; ++tx) {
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
                int x = 1;
#if defined(__aarch64__)
                const uint8x16_t vTen = vdupq_n_u8(10U);
                const uint8x16_t vSix = vdupq_n_u8(6U);
                const uint8x16_t vTwelve = vdupq_n_u8(12U);
                const uint8x16_t vTwentyFour = vdupq_n_u8(24U);
                const uint8x16_t vOne = vdupq_n_u8(1U);
                const uint16x8_t vLap24 = vdupq_n_u16(24U);
                const uint16x8_t vOne16 = vdupq_n_u16(1U);
                for (; x + 16 <= tileSize - 1; x += 16) {
                    const uint8x16_t c = vld1q_u8(yCur + x);
                    const uint8x16_t l = vld1q_u8(yCur + x - 1);
                    const uint8x16_t r = vld1q_u8(yCur + x + 1);
                    const uint8x16_t u = vld1q_u8(yPrev + x);
                    const uint8x16_t d = vld1q_u8(yNext + x);
                    const uint8x16_t grad = vqaddq_u8(vabdq_u8(r, l), vabdq_u8(d, u));
                    const int gMax = static_cast<int>(vmaxvq_u8(grad));
                    if (gMax > maxGradSeen) maxGradSeen = gMax;
                    if (gMax > 10) {
                        smoothBroken = true;
                        if (!needFullComplexityScan) {
                            earlyNeural = true;
                            break;
                        }
                    }
                    if (!smoothBroken || !tier15Broken) {
                        const uint8x16_t ul = vld1q_u8(yPrev + x - 1);
                        const uint8x16_t ur = vld1q_u8(yPrev + x + 1);
                        const uint8x16_t dl = vld1q_u8(yNext + x - 1);
                        const uint8x16_t dr = vld1q_u8(yNext + x + 1);
                        const uint8x16_t mn = vminq_u8(vminq_u8(vminq_u8(c, l), vminq_u8(r, u)), vminq_u8(vminq_u8(d, ul), vminq_u8(ur, vminq_u8(dl, dr))));
                        const uint8x16_t mx = vmaxq_u8(vmaxq_u8(vmaxq_u8(c, l), vmaxq_u8(r, u)), vmaxq_u8(vmaxq_u8(d, ul), vmaxq_u8(ur, vmaxq_u8(dl, dr))));
                        const int spMax = static_cast<int>(vmaxvq_u8(vsubq_u8(mx, mn)));
                        if (spMax > maxSpanSeen) maxSpanSeen = spMax;
                        if (spMax > 6) {
                            smoothBroken = true;
                            if (!needFullComplexityScan) {
                                earlyNeural = true;
                                break;
                            }
                        }
                        if (gMax > 28 || spMax > 18) {
                            tier15Broken = true;
                            if (!canRouteFast) {
                                earlyNeural = true;
                                break;
                            }
                        }
                    }
                    if (!tier15Broken) {
                        mildGradPx += static_cast<uint64_t>(vaddlvq_u8(vandq_u8(vcgtq_u8(grad, vTwelve), vOne)));
                    }
                    if (canRouteFast) {
                        complexEdgePx += static_cast<uint64_t>(vaddlvq_u8(vandq_u8(vcgtq_u8(grad, vTwentyFour), vOne)));
                    }
                    const int16x8_t cLo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(c)));
                    const int16x8_t cHi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(c)));
                    const int16x8_t nLo = vreinterpretq_s16_u16(vaddq_u16(vaddl_u8(vget_low_u8(l), vget_low_u8(r)), vaddl_u8(vget_low_u8(u), vget_low_u8(d))));
                    const int16x8_t nHi = vreinterpretq_s16_u16(vaddq_u16(vaddl_u8(vget_high_u8(l), vget_high_u8(r)), vaddl_u8(vget_high_u8(u), vget_high_u8(d))));
                    const uint16x8_t lapLo = vreinterpretq_u16_s16(vabdq_s16(vshlq_n_s16(cLo, 2), nLo));
                    const uint16x8_t lapHi = vreinterpretq_u16_s16(vabdq_s16(vshlq_n_s16(cHi, 2), nHi));
                    lapSum += static_cast<uint64_t>(vaddlvq_u16(lapLo)) + static_cast<uint64_t>(vaddlvq_u16(lapHi));
                    if (canRouteFast) {
                        highFreqLapPx += static_cast<uint64_t>(vaddlvq_u16(vandq_u16(vcgtq_u16(lapLo, vLap24), vOne16))) +
                                         static_cast<uint64_t>(vaddlvq_u16(vandq_u16(vcgtq_u16(lapHi, vLap24), vOne16)));
                    }
                }
                (void)vTen;
                (void)vSix;
#endif
                for (; !earlyNeural && x < tileSize - 1; ++x) {
                    const int c = static_cast<int>(yCur[x]);
                    const int l = static_cast<int>(yCur[x - 1]);
                    const int r = static_cast<int>(yCur[x + 1]);
                    const int u = static_cast<int>(yPrev[x]);
                    const int d = static_cast<int>(yNext[x]);
                    const int grad = std::abs(r - l) + std::abs(d - u);
                    if (grad > maxGradSeen) maxGradSeen = grad;
                    if (grad > 10) {
                        smoothBroken = true;
                        if (!needFullComplexityScan) {
                            earlyNeural = true;
                            break;
                        }
                    }
                    if (!smoothBroken || !tier15Broken) {
                        int mn = c;
                        int mx = c;
                        const int n8[8] = {
                            static_cast<int>(yPrev[x - 1]), u, static_cast<int>(yPrev[x + 1]),
                            l, r,
                            static_cast<int>(yNext[x - 1]), d, static_cast<int>(yNext[x + 1])
                        };
                        for (int k = 0; k < 8; ++k) {
                            if (n8[k] < mn) mn = n8[k];
                            if (n8[k] > mx) mx = n8[k];
                        }
                        const int sp = mx - mn;
                        if (sp > maxSpanSeen) maxSpanSeen = sp;
                        if (sp > 6) {
                            smoothBroken = true;
                            if (!needFullComplexityScan) {
                                earlyNeural = true;
                                break;
                            }
                        }
                        if (grad > 28 || sp > 18) {
                            tier15Broken = true;
                            if (!canRouteFast) {
                                earlyNeural = true;
                                break;
                            }
                        }
                    }
                    if (!tier15Broken && grad > 12) mildGradPx++;
                    if (canRouteFast && grad > 24) complexEdgePx++;
                    const int lap = std::abs(4 * c - l - r - u - d);
                    lapSum += static_cast<uint64_t>(lap);
                    if (canRouteFast && lap > 24) highFreqLapPx++;
                }
            }
        }

        const uint64_t interiorCount =
                static_cast<uint64_t>(tileSize - 2) * static_cast<uint64_t>(tileSize - 2);

        if (!earlyNeural) {
            if (unpremul && maxA == 0U) {
                if (outSolidRgb != nullptr) {
                    outSolidRgb[0] = 0.0f; outSolidRgb[1] = 0.0f; outSolidRgb[2] = 0.0f;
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
                if (outSolidRgb != nullptr) {
                    outSolidRgb[0] = clamp01(static_cast<float>(static_cast<double>(sumR) / denom));
                    outSolidRgb[1] = clamp01(static_cast<float>(static_cast<double>(sumG) / denom));
                    outSolidRgb[2] = clamp01(static_cast<float>(static_cast<double>(sumB) / denom));
                }
                return kTileSolid;
            }

            if (!smoothBroken && (!unpremul || minA == 255U) && lapSum * 5ULL <= interiorCount * 6ULL) {
                return kTileSmooth;
            }

            // Tier 1.5: strict low-contrast mild cel-gradient / soft-shadow gate (zero ink lines, zero halftone, zero text)
            if (enableTier15 && !tier15Broken && (!unpremul || minA == 255U) &&
                maxGradSeen <= 28 && maxSpanSeen <= 18 &&
                mildGradPx * 1000ULL <= interiorCount * 25ULL &&
                lapSum * 10ULL <= interiorCount * 22ULL) {
                return kTileMildEdge;
            }

            // Tier 2 (ENAF): clean low-complexity region -> route directly into fast compact NPU companion session!
            if (canRouteFast) {
                const uint64_t thr = static_cast<uint64_t>(enafEdgePermilleThreshold);
                const uint64_t hfThr = std::max<uint64_t>(10ULL, thr / 2ULL);
                if (complexEdgePx * 1000ULL <= interiorCount * thr &&
                    highFreqLapPx * 1000ULL <= interiorCount * hfThr) {
                    extractLockedRectToSlot(
                            srcBase, srcStride, srcW, srcH, srcX, srcY,
                            fastDstRaw, tileSize, 0, 0, tileSize, tileSize,
                            unpremul, fastDstBufferFormat);
                    return kTileFastNeural;
                }
            }
        }

        extractLockedRectToSlot(
                srcBase, srcStride, srcW, srcH, srcX, srcY,
                heavyDstRaw, tileSize, 0, 0, tileSize, tileSize,
                unpremul, heavyDstBufferFormat);
        return kTileNeural;
    } catch (const std::bad_alloc &) {
        LOGE("probeAndExtractRoutedLocked: bad_alloc");
        return kTileError;
    }
}

int probeAndExtractLocked(
        const LockedBitmap &src,
        void *dstRaw,
        int srcX,
        int srcY,
        int tileSize,
        bool unpremul,
        int dstBufferFormat,
        float outSolidRgb[3]) {
    return probeAndExtractRoutedLocked(
            src, dstRaw, /*fastDstRaw=*/nullptr, srcX, srcY, tileSize,
            unpremul, dstBufferFormat, dstBufferFormat, /*enableTier15=*/false,
            /*enafEdgePermilleThreshold=*/0, outSolidRgb);
}
bool synthesizeBypassLocked(
        const LockedBitmap *src,
        void *dstRaw,
        int srcX,
        int srcY,
        int tileSize,
        int tileOutSize,
        bool unpremul,
        int dstBufferFormat,
        int mode,
        float solidR,
        float solidG,
        float solidB) {
    if (dstRaw == nullptr || tileSize <= 0 || tileOutSize <= 0 || !isValidBufferFormat(dstBufferFormat)) {
        return false;
    }
    if (mode == kTileSolid) {
        fillConstantColor(dstRaw, tileOutSize, dstBufferFormat, solidR, solidG, solidB);
        return true;
    }
    if ((mode != kTileSmooth && mode != kTileMildEdge) ||
        src == nullptr || src->pixels == nullptr || src->width <= 0 || src->height <= 0) {
        return false;
    }
    const bool applyEdgeSharpen = (mode == kTileMildEdge);
    try {
        const int srcW = src->width;
        const int srcH = src->height;
        const uint32_t srcStride = src->stride;
        const uint8_t *srcBase = src->pixels;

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
        const bool needTmpRow = (dstBufferFormat != kBufFmtNchwFp32);
        auto *dstR32 = (dstBufferFormat == kBufFmtNchwFp32) ? static_cast<float *>(dstRaw) : nullptr;
        float *dstG32 = (dstBufferFormat == kBufFmtNchwFp32) ? (dstR32 + planePixels) : nullptr;
        float *dstB32 = (dstBufferFormat == kBufFmtNchwFp32) ? (dstG32 + planePixels) : nullptr;
        std::vector<float> tmpOutRow;
        if (needTmpRow) {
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
            float *outR = needTmpRow ? tmpOutRow.data() : (dstR32 + outOff);
            float *outG = needTmpRow ? (tmpOutRow.data() + rowFloats) : (dstG32 + outOff);
            float *outB = needTmpRow ? (tmpOutRow.data() + rowFloats * 2U) : (dstB32 + outOff);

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
            if (applyEdgeSharpen && tileOutSize >= 4) {
                // Tier 1.5 AutoLUT-inspired overshoot-clamped directional unsharp edge crispness
                // on mild cel-shadow / soft-gradient boundaries (ringing mathematically impossible).
                for (int c = 0; c < 3; ++c) {
                    float *dstC = (c == 0) ? outR : ((c == 1) ? outG : outB);
                    float prevVal = dstC[0];
                    for (int u = 1; u < tileOutSize - 1; ++u) {
                        const float curVal = dstC[u];
                        const float nextVal = dstC[u + 1];
                        const float avg = 0.5f * (prevVal + nextVal);
                        const float lo = std::min(curVal, std::min(prevVal, nextVal));
                        const float hi = std::max(curVal, std::max(prevVal, nextVal));
                        prevVal = curVal;
                        const float sharpened = curVal + 0.22f * (curVal - avg);
                        dstC[u] = clamp01(std::min(hi, std::max(lo, sharpened)));
                    }
                }
            }
            if (needTmpRow) {
                storeTileRowFromFp32(dstRaw, planePixels, outOff, tileOutSize, dstBufferFormat, outR, outG, outB);
            }
        }
        return true;
    } catch (const std::bad_alloc &) {
        LOGE("synthesizeBypassLocked: bad_alloc");
        return false;
    }
}

}  // namespace sr_tile

extern "C" {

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
        jint dstBufferFormat,
        jfloatArray outSolidRgb) {
    if (srcBitmap == nullptr || dstInputByteBuffer == nullptr || tileSize < 8 || !isValidBufferFormat(dstBufferFormat)) {
        return kTileError;
    }
    const jlong elemBytes = static_cast<jlong>(bufferFormatElemBytes(dstBufferFormat));
    void *dstRaw = env->GetDirectBufferAddress(dstInputByteBuffer);
    const jlong dstCapacity = env->GetDirectBufferCapacity(dstInputByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileSize) * static_cast<jlong>(tileSize) *
            static_cast<jlong>(bufferFormatChannels(dstBufferFormat)) * elemBytes;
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
    float solidRgb[3] = {0.0f, 0.0f, 0.0f};
    const sr_tile::LockedBitmap locked{
            static_cast<const uint8_t *>(srcPixels),
            static_cast<int>(srcInfo.width),
            static_cast<int>(srcInfo.height),
            srcInfo.stride};
    const int mode = sr_tile::probeAndExtractLocked(
            locked, dstRaw, srcX, srcY, tileSize, unpremultiplyAlpha == JNI_TRUE, dstBufferFormat, solidRgb);
    srcGuard.unlock();
    if (mode == kTileSolid && outSolidRgb != nullptr && env->GetArrayLength(outSolidRgb) >= 3) {
        env->SetFloatArrayRegion(outSolidRgb, 0, 3, solidRgb);
    }
    return mode;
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
        jint dstBufferFormat,
        jint mode,
        jfloat solidR,
        jfloat solidG,
        jfloat solidB) {
    if (dstOutputByteBuffer == nullptr || tileSize <= 0 || tileOutSize <= 0 || !isValidBufferFormat(dstBufferFormat)) {
        return JNI_FALSE;
    }
    const jlong elemBytes = static_cast<jlong>(bufferFormatElemBytes(dstBufferFormat));
    void *dstRaw = env->GetDirectBufferAddress(dstOutputByteBuffer);
    const jlong dstCapacity = env->GetDirectBufferCapacity(dstOutputByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileOutSize) * static_cast<jlong>(tileOutSize) *
            static_cast<jlong>(bufferFormatChannels(dstBufferFormat)) * elemBytes;
    if (dstRaw == nullptr || dstCapacity < requiredBytes) {
        return JNI_FALSE;
    }
    if (mode == kTileSolid) {
        return sr_tile::synthesizeBypassLocked(
                nullptr, dstRaw, srcX, srcY, tileSize, tileOutSize,
                unpremultiplyAlpha == JNI_TRUE, dstBufferFormat, mode, solidR, solidG, solidB)
                ? JNI_TRUE : JNI_FALSE;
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
    const sr_tile::LockedBitmap locked{
            static_cast<const uint8_t *>(srcPixels),
            static_cast<int>(srcInfo.width),
            static_cast<int>(srcInfo.height),
            srcInfo.stride};
    const bool ok = sr_tile::synthesizeBypassLocked(
            &locked, dstRaw, srcX, srcY, tileSize, tileOutSize,
            unpremultiplyAlpha == JNI_TRUE, dstBufferFormat, mode, solidR, solidG, solidB);
    srcGuard.unlock();
    return ok ? JNI_TRUE : JNI_FALSE;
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
        jint dstBufferFormat) {
    if (srcBitmap == nullptr || dstByteBuffer == nullptr || patchRects == nullptr ||
        tileSize <= 0 || patchCount <= 0 || !isValidBufferFormat(dstBufferFormat)) {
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

    const jlong elemBytes = static_cast<jlong>(bufferFormatElemBytes(dstBufferFormat));
    void *dstRaw = env->GetDirectBufferAddress(dstByteBuffer);
    const jlong dstCapacity = env->GetDirectBufferCapacity(dstByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileSize) * static_cast<jlong>(tileSize) *
            static_cast<jlong>(bufferFormatChannels(dstBufferFormat)) * elemBytes;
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
        extractLockedRectToSlot(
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
                dstBufferFormat);
    }

    srcGuard.unlock();
    return JNI_TRUE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeExtractAtlasPatchesToNchw: bad_alloc");
        return JNI_FALSE;
    }
}

}  // extern "C"

namespace sr_tile {

bool extractAtlasPatchesLocked(
        const LockedBitmap &src,
        void *dstRaw,
        int tileSize,
        const int32_t *patchRects,
        int patchCount,
        bool unpremultiplyAlpha,
        int dstBufferFormat) {
    if (src.pixels == nullptr || src.width <= 0 || src.height <= 0 ||
        dstRaw == nullptr || patchRects == nullptr || tileSize <= 0 || patchCount <= 0 ||
        !isValidBufferFormat(dstBufferFormat)) {
        return false;
    }
    const size_t requiredBytes =
            static_cast<size_t>(tileSize) * static_cast<size_t>(tileSize) *
            bufferFormatChannels(dstBufferFormat) * bufferFormatElemBytes(dstBufferFormat);
    std::memset(dstRaw, 0, requiredBytes);

    for (int i = 0; i < patchCount; ++i) {
        const size_t base = static_cast<size_t>(i) * 6U;
        const int slotX = patchRects[base + 0U];
        const int slotY = patchRects[base + 1U];
        const int slotW = patchRects[base + 2U];
        const int slotH = patchRects[base + 3U];
        const int cropSrcX = patchRects[base + 4U];
        const int cropSrcY = patchRects[base + 5U];
        if (slotX < 0 || slotY < 0 || slotW <= 0 || slotH <= 0 ||
            slotX + slotW > tileSize || slotY + slotH > tileSize) {
            return false;
        }
        extractLockedRectToSlot(
                src.pixels,
                src.stride,
                src.width,
                src.height,
                cropSrcX,
                cropSrcY,
                dstRaw,
                tileSize,
                slotX,
                slotY,
                slotW,
                slotH,
                unpremultiplyAlpha,
                dstBufferFormat);
    }
    return true;
}

bool blendTileRowStripLocked(
        const void *srcRaw,
        const LockedBitmap *alphaSrc,
        const LockedMutableBitmap &dst,
        int tileOutSize,
        int overlapOut,
        int dstX,
        int dstY,
        int validX0,
        int validY0,
        int validW,
        int validH,
        bool hasLeftOverlap,
        bool hasTopOverlap,
        bool keepRightOverlap,
        bool keepBottomOverlap,
        bool applyAlphaFromSrc,
        int64_t stripHandle,
        const BlockMaskView &maskView,
        int srcBufferFormat) {
    if (srcRaw == nullptr || dst.pixels == nullptr || dst.width <= 0 || dst.height <= 0 ||
        tileOutSize <= 0 || validW <= 0 || validH <= 0 || overlapOut < 0 ||
        validX0 < 0 || validY0 < 0 ||
        validX0 + validW > tileOutSize || validY0 + validH > tileOutSize ||
        !isValidBufferFormat(srcBufferFormat)) {
        return false;
    }
    try {
        BlockMaskSampler mask{};
        mask.initFromView(maskView);

        const bool needStrip = hasLeftOverlap || hasTopOverlap || keepRightOverlap || keepBottomOverlap;
        if (needStrip && overlapOut <= 0) {
            return false;
        }
        const int emitW = keepRightOverlap ? (validW - overlapOut) : validW;
        const int emitH = keepBottomOverlap ? (validH - overlapOut) : validH;
        if (emitW < 0 || emitH < 0) {
            return false;
        }
        if ((hasLeftOverlap && validW < overlapOut) || (hasTopOverlap && validH < overlapOut)) {
            return false;
        }
        const int dstW = dst.width;
        const int dstH = dst.height;
        if (dstX < 0 || dstY < 0 || dstX + emitW > dstW || dstY + emitH > dstH) {
            LOGE("blendTile: dst bounds mismatch dst=(%d,%d) emit=(%d,%d) img=(%d,%d)",
                 dstX, dstY, emitW, emitH, dstW, dstH);
            return false;
        }
        SrStripContext *ctx = nullptr;
        if (needStrip) {
            if (stripHandle == 0) {
                return false;
            }
            ctx = reinterpret_cast<SrStripContext *>(stripHandle);
            if (!ctx->ensureCapacity(dstW, tileOutSize, overlapOut)) {
                return false;
            }
        }
        if (applyAlphaFromSrc && (alphaSrc == nullptr || alphaSrc->pixels == nullptr ||
                                  alphaSrc->width <= 0 || alphaSrc->height <= 0)) {
            return false;
        }

        const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
        std::vector<float> localScratch;
        float *scratchBase = nullptr;
        if (srcBufferFormat != kBufFmtNchwFp32) {
            if (ctx != nullptr && ctx->rowScratch.size() >= static_cast<size_t>(validW) * 3U) {
                scratchBase = ctx->rowScratch.data();
            } else {
                localScratch.resize(static_cast<size_t>(validW) * 3U);
                scratchBase = localScratch.data();
            }
        }
        float *scratchR = scratchBase;
        float *scratchG = scratchBase != nullptr ? (scratchBase + validW) : nullptr;
        float *scratchB = scratchBase != nullptr ? (scratchBase + static_cast<size_t>(validW) * 2U) : nullptr;

        const uint8_t *srcBase = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->pixels : nullptr;
        uint8_t *dstBase = dst.pixels;
        const int srcImgW = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->width : 0;
        const int srcImgH = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->height : 0;
        const uint32_t srcStride = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->stride : 0U;
        const uint32_t dstStride = dst.stride;

        const int rowStripWidth = ctx != nullptr ? ctx->maxOutputWidth : dstW;
        const float *weights = (ctx != nullptr && !ctx->weights.empty()) ? ctx->weights.data() : nullptr;
        const float invScaleX = (applyAlphaFromSrc && dstW > 0)
                ? (static_cast<float>(srcImgW) / static_cast<float>(dstW))
                : 0.5f;
        const float invScaleY = (applyAlphaFromSrc && dstH > 0)
                ? (static_cast<float>(srcImgH) / static_cast<float>(dstH))
                : 0.5f;
        const bool opaqueUnmasked = (!mask.enabled && !applyAlphaFromSrc);
        std::vector<float> tmpRight;

        for (int r = 0; r < validH; ++r) {
            const bool writingToDst = (r < emitH);
            const bool blendTopRow = hasTopOverlap && (r < overlapOut);
            uint8_t *dstRow = writingToDst
                    ? (dstBase + static_cast<size_t>(dstY + r) * dstStride + static_cast<size_t>(dstX) * 4U)
                    : nullptr;

            if (srcBufferFormat == kBufFmtNhwcUint8 && writingToDst && !blendTopRow && opaqueUnmasked &&
                !(keepRightOverlap && emitW < overlapOut)) {
                const size_t srcRowOffset =
                        static_cast<size_t>(validY0 + r) * static_cast<size_t>(tileOutSize) +
                        static_cast<size_t>(validX0);
                const auto *srcRgbRow = static_cast<const uint8_t *>(srcRaw) + srcRowOffset * 3U;
                int xStart = 0;
                if (hasLeftOverlap) {
                    const int leftEnd = std::min(emitW, overlapOut);
                    const float *leftColRow = ctx->colOverlap.data() + static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 3U;
                    for (int xLocal = 0; xLocal < leftEnd; ++xLocal) {
                        const float wx = weights[xLocal];
                        const float oneMinusWx = 1.0f - wx;
                        const size_t cIdx = static_cast<size_t>(xLocal) * 3U;
                        const uint8_t *sp = srcRgbRow + cIdx;
                        uint8_t *outPx = dstRow + static_cast<size_t>(xLocal) * 4U;
                        outPx[0] = floatToUint8(leftColRow[cIdx + 0U] * oneMinusWx + (static_cast<float>(sp[0]) * kInv255) * wx);
                        outPx[1] = floatToUint8(leftColRow[cIdx + 1U] * oneMinusWx + (static_cast<float>(sp[1]) * kInv255) * wx);
                        outPx[2] = floatToUint8(leftColRow[cIdx + 2U] * oneMinusWx + (static_cast<float>(sp[2]) * kInv255) * wx);
                        outPx[3] = 255U;
                    }
                    xStart = leftEnd;
                }
                if (xStart < emitW) {
                    writeOpaqueRgbaFromNhwcUint8Row(
                            dstRow + static_cast<size_t>(xStart) * 4U,
                            srcRgbRow + static_cast<size_t>(xStart) * 3U,
                            emitW - xStart);
                }
                if (keepRightOverlap) {
                    float *dstColRow = ctx->colOverlap.data() + static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 3U;
                    const uint8_t *rightSrc = srcRgbRow + static_cast<size_t>(emitW) * 3U;
                    for (int k = 0; k < overlapOut; ++k) {
                        const size_t idx3 = static_cast<size_t>(k) * 3U;
                        dstColRow[idx3 + 0U] = static_cast<float>(rightSrc[idx3 + 0U]) * kInv255;
                        dstColRow[idx3 + 1U] = static_cast<float>(rightSrc[idx3 + 1U]) * kInv255;
                        dstColRow[idx3 + 2U] = static_cast<float>(rightSrc[idx3 + 2U]) * kInv255;
                    }
                }
                continue;
            }
            if (srcBufferFormat == kBufFmtNhwcUint8Luma && writingToDst && !blendTopRow && opaqueUnmasked &&
                !(keepRightOverlap && emitW < overlapOut)) {
                const size_t srcRowOffset =
                        static_cast<size_t>(validY0 + r) * static_cast<size_t>(tileOutSize) +
                        static_cast<size_t>(validX0);
                const auto *srcLumaRow = static_cast<const uint8_t *>(srcRaw) + srcRowOffset;
                int xStart = 0;
                if (hasLeftOverlap) {
                    const int leftEnd = std::min(emitW, overlapOut);
                    const float *leftColRow = ctx->colOverlap.data() + static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 3U;
                    for (int xLocal = 0; xLocal < leftEnd; ++xLocal) {
                        const float wx = weights[xLocal];
                        const float oneMinusWx = 1.0f - wx;
                        const size_t cIdx = static_cast<size_t>(xLocal) * 3U;
                        const float fy = static_cast<float>(srcLumaRow[xLocal]) * kInv255;
                        uint8_t *outPx = dstRow + static_cast<size_t>(xLocal) * 4U;
                        outPx[0] = floatToUint8(leftColRow[cIdx + 0U] * oneMinusWx + fy * wx);
                        outPx[1] = floatToUint8(leftColRow[cIdx + 1U] * oneMinusWx + fy * wx);
                        outPx[2] = floatToUint8(leftColRow[cIdx + 2U] * oneMinusWx + fy * wx);
                        outPx[3] = 255U;
                    }
                    xStart = leftEnd;
                }
                if (xStart < emitW) {
                    writeOpaqueRgbaFromNhwcUint8LumaRow(
                            dstRow + static_cast<size_t>(xStart) * 4U,
                            srcLumaRow + xStart,
                            emitW - xStart);
                }
                if (keepRightOverlap) {
                    float *dstColRow = ctx->colOverlap.data() + static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 3U;
                    const uint8_t *rightSrc = srcLumaRow + emitW;
                    for (int k = 0; k < overlapOut; ++k) {
                        const size_t idx3 = static_cast<size_t>(k) * 3U;
                        const float fy = static_cast<float>(rightSrc[k]) * kInv255;
                        dstColRow[idx3 + 0U] = fy;
                        dstColRow[idx3 + 1U] = fy;
                        dstColRow[idx3 + 2U] = fy;
                    }
                }
                continue;
            }

            const float *rowR = nullptr;
            const float *rowG = nullptr;
            const float *rowB = nullptr;
            loadTileRowFp32(
                    srcRaw, tileOutSize, planePixels, validY0 + r, validX0, validW,
                    srcBufferFormat, scratchR, scratchG, scratchB, &rowR, &rowG, &rowB);

            float *topStripRow = blendTopRow
                    ? (ctx->rowStrip.data() +
                       (static_cast<size_t>(r) * static_cast<size_t>(rowStripWidth) + static_cast<size_t>(dstX)) * 3U)
                    : nullptr;
            float *saveBottomRow = !writingToDst
                    ? (ctx->rowStrip.data() +
                       (static_cast<size_t>(r - emitH) * static_cast<size_t>(rowStripWidth) + static_cast<size_t>(dstX)) * 3U)
                    : nullptr;
            const float *leftColRow = hasLeftOverlap
                    ? (ctx->colOverlap.data() + static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 3U)
                    : nullptr;

            const float wy = blendTopRow ? weights[r] : 1.0f;
            const float oneMinusWy = 1.0f - wy;

            bool useTmpRight = false;
            if (keepRightOverlap && emitW < overlapOut) {
                useTmpRight = true;
                tmpRight.resize(static_cast<size_t>(overlapOut) * 3U);
                for (int k = 0; k < overlapOut; ++k) {
                    const size_t sIdx = static_cast<size_t>(emitW + k);
                    tmpRight[static_cast<size_t>(k) * 3U + 0U] = clamp01(rowR[sIdx]);
                    tmpRight[static_cast<size_t>(k) * 3U + 1U] = clamp01(rowG[sIdx]);
                    tmpRight[static_cast<size_t>(k) * 3U + 2U] = clamp01(rowB[sIdx]);
                }
            }

            if (writingToDst && !blendTopRow && opaqueUnmasked) {
                int xStart = 0;
                if (hasLeftOverlap) {
                    const int leftEnd = std::min(emitW, overlapOut);
                    for (int xLocal = 0; xLocal < leftEnd; ++xLocal) {
                        const float wx = weights[xLocal];
                        const float oneMinusWx = 1.0f - wx;
                        const size_t cIdx = static_cast<size_t>(xLocal) * 3U;
                        const float hr = leftColRow[cIdx + 0U] * oneMinusWx + clamp01(rowR[xLocal]) * wx;
                        const float hg = leftColRow[cIdx + 1U] * oneMinusWx + clamp01(rowG[xLocal]) * wx;
                        const float hb = leftColRow[cIdx + 2U] * oneMinusWx + clamp01(rowB[xLocal]) * wx;
                        uint8_t *outPx = dstRow + static_cast<size_t>(xLocal) * 4U;
                        outPx[0] = floatToUint8(hr);
                        outPx[1] = floatToUint8(hg);
                        outPx[2] = floatToUint8(hb);
                        outPx[3] = 255U;
                    }
                    xStart = leftEnd;
                }
                if (xStart < emitW) {
                    writeOpaqueRgbaFromFp32Row(
                            dstRow + static_cast<size_t>(xStart) * 4U,
                            rowR + xStart, rowG + xStart, rowB + xStart, emitW - xStart);
                }
            } else {
                const BlockMaskSampler::RowState maskRow = mask.prepareRow(dstY + r);
                for (int xLocal = 0; xLocal < emitW; ++xLocal) {
                    const size_t sIdx = static_cast<size_t>(xLocal);
                    float hr = clamp01(rowR[sIdx]);
                    float hg = clamp01(rowG[sIdx]);
                    float hb = clamp01(rowB[sIdx]);

                    if (hasLeftOverlap && xLocal < overlapOut) {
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
                                        outPx, m * clamp01(vr), m * clamp01(vg), m * clamp01(vb), m,
                                        applyAlphaFromSrc, srcBase, srcStride, srcImgW, srcImgH,
                                        dstX + xLocal, dstY + r, invScaleX, invScaleY);
                            }
                        } else if (!applyAlphaFromSrc) {
                            outPx[0] = floatToUint8(vr);
                            outPx[1] = floatToUint8(vg);
                            outPx[2] = floatToUint8(vb);
                            outPx[3] = 255;
                        } else {
                            const uint8_t aOut = sampleBilinearAlpha(
                                    srcBase, srcStride, srcImgW, srcImgH, dstX + xLocal, dstY + r, invScaleX, invScaleY);
                            if (aOut == 0) {
                                outPx[0] = 0; outPx[1] = 0; outPx[2] = 0; outPx[3] = 0;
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
            }

            if (keepRightOverlap) {
                float *dstColRow = ctx->colOverlap.data() +
                                   static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 3U;
                if (useTmpRight) {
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
        return true;
    } catch (const std::bad_alloc &) {
        LOGE("blendTileRowStripLocked: bad_alloc");
        return false;
    }
}

}  // namespace sr_tile

extern "C" {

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
        jint srcBufferFormat) {
    if (srcByteBuffer == nullptr || dstBitmap == nullptr || tileOutSize <= 0 || !isValidBufferFormat(srcBufferFormat)) {
        return JNI_FALSE;
    }
    try {
        BlockMaskSampler mask{};
        if (!mask.init(env, maskBlocks, maskBw, maskBh, blockOutSize)) {
            return JNI_FALSE;
        }
        const jlong elemBytes = static_cast<jlong>(bufferFormatElemBytes(srcBufferFormat));
        const void *srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
        const jlong srcCapacity = env->GetDirectBufferCapacity(srcByteBuffer);
        const jlong requiredBytes =
                static_cast<jlong>(tileOutSize) * static_cast<jlong>(tileOutSize) *
                static_cast<jlong>(bufferFormatChannels(srcBufferFormat)) * elemBytes;
        if (srcRaw == nullptr || srcCapacity < requiredBytes) {
            return JNI_FALSE;
        }
        AndroidBitmapInfo dstInfo{};
        if (AndroidBitmap_getInfo(env, dstBitmap, &dstInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
            dstInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            dstInfo.width == 0 || dstInfo.height == 0 || dstInfo.stride < dstInfo.width * 4U) {
            return JNI_FALSE;
        }
        AndroidBitmapInfo srcInfo{};
        void *srcPixels = nullptr;
        ScopedBitmapUnlock srcGuard;
        sr_tile::LockedBitmap alphaLocked{};
        if (applyAlphaFromSrc == JNI_TRUE) {
            if (srcBitmap == nullptr ||
                AndroidBitmap_getInfo(env, srcBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
                srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
                srcInfo.width == 0 || srcInfo.height == 0 || srcInfo.stride < srcInfo.width * 4U ||
                AndroidBitmap_lockPixels(env, srcBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
                srcPixels == nullptr) {
                return JNI_FALSE;
            }
            srcGuard.lock(env, srcBitmap);
            alphaLocked = {static_cast<const uint8_t *>(srcPixels), static_cast<int>(srcInfo.width),
                           static_cast<int>(srcInfo.height), srcInfo.stride};
        }
        void *dstPixels = nullptr;
        if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
            dstPixels == nullptr) {
            return JNI_FALSE;
        }
        ScopedBitmapUnlock dstGuard(env, dstBitmap);
        const sr_tile::LockedMutableBitmap dstLocked{
                static_cast<uint8_t *>(dstPixels), static_cast<int>(dstInfo.width),
                static_cast<int>(dstInfo.height), dstInfo.stride};
        const sr_tile::BlockMaskView maskView{
                mask.enabled ? mask.ptr : nullptr, mask.bw, mask.bh, mask.blockOutSize};
        const bool ok = sr_tile::blendTileRowStripLocked(
                srcRaw, applyAlphaFromSrc == JNI_TRUE ? &alphaLocked : nullptr, dstLocked,
                tileOutSize, overlapOut, dstX, dstY, validX0, validY0, validW, validH,
                hasLeftOverlap == JNI_TRUE, hasTopOverlap == JNI_TRUE,
                keepRightOverlap == JNI_TRUE, keepBottomOverlap == JNI_TRUE,
                applyAlphaFromSrc == JNI_TRUE, stripHandle, maskView, srcBufferFormat);
        dstGuard.unlock();
        srcGuard.unlock();
        return ok ? JNI_TRUE : JNI_FALSE;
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
        jint srcBufferFormat) {
    if (srcByteBuffer == nullptr || dstBitmap == nullptr || tileOutSize <= 0 ||
        overlapOut < 0 || validW <= 0 || validH <= 0 ||
        validX0 < 0 || validY0 < 0 ||
        validX0 + validW > tileOutSize || validY0 + validH > tileOutSize ||
        !isValidBufferFormat(srcBufferFormat)) {
        return JNI_FALSE;
    }

    try {
    BlockMaskSampler mask{};
    if (!mask.init(env, maskBlocks, maskBw, maskBh, blockOutSize)) {
        return JNI_FALSE;
    }

    const jlong elemBytes = static_cast<jlong>(bufferFormatElemBytes(srcBufferFormat));
    const void *srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
    const jlong srcCapacity = env->GetDirectBufferCapacity(srcByteBuffer);
    const jlong requiredBytes =
            static_cast<jlong>(tileOutSize) * static_cast<jlong>(tileOutSize) *
            static_cast<jlong>(bufferFormatChannels(srcBufferFormat)) * elemBytes;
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

    const sr_tile::LockedBitmap alphaLocked{
            static_cast<const uint8_t *>(srcPixels),
            static_cast<int>(srcInfo.width),
            static_cast<int>(srcInfo.height),
            srcInfo.stride};
    const sr_tile::LockedMutableBitmap dstLocked{
            static_cast<uint8_t *>(dstPixels),
            dstW,
            dstH,
            dstInfo.stride};
    const sr_tile::BlockMaskView maskView{
            mask.enabled ? mask.ptr : nullptr,
            mask.bw,
            mask.bh,
            mask.blockOutSize};

    const bool ok = sr_tile::blendRoiLocked(
            srcRaw,
            applyAlphaFromSrc == JNI_TRUE ? &alphaLocked : nullptr,
            dstLocked,
            tileOutSize,
            overlapOut,
            dstX,
            dstY,
            validX0,
            validY0,
            validW,
            validH,
            featherLeft == JNI_TRUE,
            featherTop == JNI_TRUE,
            featherRight == JNI_TRUE,
            featherBottom == JNI_TRUE,
            applyAlphaFromSrc == JNI_TRUE,
            maskView,
            srcBufferFormat);

    dstGuard.unlock();
    srcGuard.unlock();
    return ok ? JNI_TRUE : JNI_FALSE;
    } catch (const std::bad_alloc &) {
        LOGE("nativeBlendRoiToBitmap: bad_alloc");
        return JNI_FALSE;
    }
}

}  // extern "C"

namespace sr_tile {

bool blendRoiLocked(
        const void *srcRaw,
        const LockedBitmap *alphaSrc,
        const LockedMutableBitmap &dst,
        int tileOutSize,
        int overlapOut,
        int dstX,
        int dstY,
        int validX0,
        int validY0,
        int validW,
        int validH,
        bool featherLeft,
        bool featherTop,
        bool featherRight,
        bool featherBottom,
        bool applyAlphaFromSrc,
        const BlockMaskView &maskView,
        int srcBufferFormat) {
    if (srcRaw == nullptr || dst.pixels == nullptr || dst.width <= 0 || dst.height <= 0 ||
        tileOutSize <= 0 || overlapOut < 0 || validW <= 0 || validH <= 0 ||
        validX0 < 0 || validY0 < 0 ||
        validX0 + validW > tileOutSize || validY0 + validH > tileOutSize ||
        !isValidBufferFormat(srcBufferFormat)) {
        return false;
    }
    const int dstW = dst.width;
    const int dstH = dst.height;
    if (dstX < 0 || dstY < 0 || dstX + validW > dstW || dstY + validH > dstH) {
        return false;
    }
    if (applyAlphaFromSrc && (alphaSrc == nullptr || alphaSrc->pixels == nullptr ||
                              alphaSrc->width <= 0 || alphaSrc->height <= 0)) {
        return false;
    }

    try {
        BlockMaskSampler mask{};
        mask.initFromView(maskView);

        const uint8_t *srcBase = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->pixels : nullptr;
        uint8_t *dstBase = dst.pixels;
        const int srcImgW = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->width : 0;
        const int srcImgH = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->height : 0;
        const uint32_t srcStride = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->stride : 0U;
        const uint32_t dstStride = dst.stride;
        const float invScaleX = (applyAlphaFromSrc && dstW > 0)
                ? (static_cast<float>(srcImgW) / static_cast<float>(dstW))
                : 0.5f;
        const float invScaleY = (applyAlphaFromSrc && dstH > 0)
                ? (static_cast<float>(srcImgH) / static_cast<float>(dstH))
                : 0.5f;
        const float invOverlap = overlapOut > 0 ? (1.0f / static_cast<float>(overlapOut)) : 0.0f;

        // Fast integer/NEON NHWC_UINT8 & NHWC_UINT8_LUMA path for opaque streams (zero float scratch!).
        if (!applyAlphaFromSrc &&
            (srcBufferFormat == kBufFmtNhwcUint8 || srcBufferFormat == kBufFmtNhwcUint8Luma)) {
            const bool isLuma = (srcBufferFormat == kBufFmtNhwcUint8Luma);
            const int xCore0 = (overlapOut > 0 && featherLeft) ? std::min(validW, overlapOut) : 0;
            const int xCore1 = (overlapOut > 0 && featherRight) ? std::max(xCore0, validW - overlapOut) : validW;

            auto blendOneU8Pixel = [&](uint8_t *dp, uint8_t sr, uint8_t sg, uint8_t sb, float w) {
                if (w >= 0.9999f) {
                    dp[0] = sr;
                    dp[1] = sg;
                    dp[2] = sb;
                    dp[3] = 255U;
                } else if (dp[3] == 255U) {
                    const int wQ8 = clampInt(static_cast<int>(w * 256.0f + 0.5f), 0, 256);
                    const int invQ8 = 256 - wQ8;
                    dp[0] = static_cast<uint8_t>((static_cast<int>(sr) * wQ8 + static_cast<int>(dp[0]) * invQ8 + 128) >> 8);
                    dp[1] = static_cast<uint8_t>((static_cast<int>(sg) * wQ8 + static_cast<int>(dp[1]) * invQ8 + 128) >> 8);
                    dp[2] = static_cast<uint8_t>((static_cast<int>(sb) * wQ8 + static_cast<int>(dp[2]) * invQ8 + 128) >> 8);
                } else {
                    blendWeightedPixelToDst(
                            dp,
                            w * (static_cast<float>(sr) * kInv255),
                            w * (static_cast<float>(sg) * kInv255),
                            w * (static_cast<float>(sb) * kInv255),
                            w,
                            false, nullptr, 0U, 0, 0, dstX, dstY, 0.5f, 0.5f);
                }
            };

            for (int r = 0; r < validH; ++r) {
                const BlockMaskSampler::RowState maskRow = mask.prepareRow(dstY + r);
                float wy = 1.0f;
                if (overlapOut > 0) {
                    if (featherTop && r < overlapOut) {
                        wy = std::min(wy, (static_cast<float>(r) + 0.5f) * invOverlap);
                    }
                    if (featherBottom && r >= validH - overlapOut) {
                        const int d = (validH - 1) - r;
                        wy = std::min(wy, (static_cast<float>(d) + 0.5f) * invOverlap);
                    }
                }
                const size_t srcRowOffset =
                        static_cast<size_t>(validY0 + r) * static_cast<size_t>(tileOutSize) +
                        static_cast<size_t>(validX0);
                uint8_t *dstRow = dstBase + static_cast<size_t>(dstY + r) * dstStride + static_cast<size_t>(dstX) * 4U;

                if (!mask.enabled && wy >= 0.9999f) {
                    // Left feather band [0 .. xCore0)
                    if (!isLuma) {
                        const auto *srcRgb = static_cast<const uint8_t *>(srcRaw) + srcRowOffset * 3U;
                        for (int x = 0; x < xCore0; ++x) {
                            const float wx = (static_cast<float>(x) + 0.5f) * invOverlap;
                            const uint8_t *sp = srcRgb + static_cast<size_t>(x) * 3U;
                            blendOneU8Pixel(dstRow + static_cast<size_t>(x) * 4U, sp[0], sp[1], sp[2], wx);
                        }
                        if (xCore0 < xCore1) {
                            writeOpaqueRgbaFromNhwcUint8Row(
                                    dstRow + static_cast<size_t>(xCore0) * 4U,
                                    srcRgb + static_cast<size_t>(xCore0) * 3U,
                                    xCore1 - xCore0);
                        }
                        for (int x = xCore1; x < validW; ++x) {
                            const int d = (validW - 1) - x;
                            const float wx = (static_cast<float>(d) + 0.5f) * invOverlap;
                            const uint8_t *sp = srcRgb + static_cast<size_t>(x) * 3U;
                            blendOneU8Pixel(dstRow + static_cast<size_t>(x) * 4U, sp[0], sp[1], sp[2], wx);
                        }
                    } else {
                        const auto *srcLum = static_cast<const uint8_t *>(srcRaw) + srcRowOffset;
                        for (int x = 0; x < xCore0; ++x) {
                            const float wx = (static_cast<float>(x) + 0.5f) * invOverlap;
                            const uint8_t yv = srcLum[x];
                            blendOneU8Pixel(dstRow + static_cast<size_t>(x) * 4U, yv, yv, yv, wx);
                        }
                        if (xCore0 < xCore1) {
                            writeOpaqueRgbaFromNhwcUint8LumaRow(
                                    dstRow + static_cast<size_t>(xCore0) * 4U,
                                    srcLum + xCore0,
                                    xCore1 - xCore0);
                        }
                        for (int x = xCore1; x < validW; ++x) {
                            const int d = (validW - 1) - x;
                            const float wx = (static_cast<float>(d) + 0.5f) * invOverlap;
                            const uint8_t yv = srcLum[x];
                            blendOneU8Pixel(dstRow + static_cast<size_t>(x) * 4U, yv, yv, yv, wx);
                        }
                    }
                    continue;
                }

                // Masked or vertically feathered row
                if (!isLuma) {
                    const auto *srcRgb = static_cast<const uint8_t *>(srcRaw) + srcRowOffset * 3U;
                    for (int x = 0; x < validW; ++x) {
                        const float m = mask.enabled ? mask.sample(maskRow, dstX + x) : 1.0f;
                        if (m <= 0.0f) continue;
                        float wx = 1.0f;
                        if (overlapOut > 0) {
                            if (featherLeft && x < overlapOut) {
                                wx = std::min(wx, (static_cast<float>(x) + 0.5f) * invOverlap);
                            }
                            if (featherRight && x >= validW - overlapOut) {
                                const int d = (validW - 1) - x;
                                wx = std::min(wx, (static_cast<float>(d) + 0.5f) * invOverlap);
                            }
                        }
                        const float w = wx * wy * m;
                        if (w <= 0.0f) continue;
                        const uint8_t *sp = srcRgb + static_cast<size_t>(x) * 3U;
                        blendOneU8Pixel(dstRow + static_cast<size_t>(x) * 4U, sp[0], sp[1], sp[2], w);
                    }
                } else {
                    const auto *srcLum = static_cast<const uint8_t *>(srcRaw) + srcRowOffset;
                    for (int x = 0; x < validW; ++x) {
                        const float m = mask.enabled ? mask.sample(maskRow, dstX + x) : 1.0f;
                        if (m <= 0.0f) continue;
                        float wx = 1.0f;
                        if (overlapOut > 0) {
                            if (featherLeft && x < overlapOut) {
                                wx = std::min(wx, (static_cast<float>(x) + 0.5f) * invOverlap);
                            }
                            if (featherRight && x >= validW - overlapOut) {
                                const int d = (validW - 1) - x;
                                wx = std::min(wx, (static_cast<float>(d) + 0.5f) * invOverlap);
                            }
                        }
                        const float w = wx * wy * m;
                        if (w <= 0.0f) continue;
                        const uint8_t yv = srcLum[x];
                        blendOneU8Pixel(dstRow + static_cast<size_t>(x) * 4U, yv, yv, yv, w);
                    }
                }
            }
            return true;
        }

        const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
        thread_local std::vector<float> rowScratch;
        if (srcBufferFormat != kBufFmtNchwFp32) {
            const size_t need = static_cast<size_t>(validW) * 3U;
            if (rowScratch.size() < need) rowScratch.resize(need);
        }

        for (int r = 0; r < validH; ++r) {
            const BlockMaskSampler::RowState maskRow = mask.prepareRow(dstY + r);
            float wy = 1.0f;
            if (overlapOut > 0) {
                if (featherTop && r < overlapOut) {
                    wy = std::min(wy, (static_cast<float>(r) + 0.5f) * invOverlap);
                }
                if (featherBottom && r >= validH - overlapOut) {
                    const int d = (validH - 1) - r;
                    wy = std::min(wy, (static_cast<float>(d) + 0.5f) * invOverlap);
                }
            }

            const float *rowR = nullptr;
            const float *rowG = nullptr;
            const float *rowB = nullptr;
            loadTileRowFp32(
                    srcRaw,
                    tileOutSize,
                    planePixels,
                    validY0 + r,
                    validX0,
                    validW,
                    srcBufferFormat,
                    (srcBufferFormat == kBufFmtNchwFp32) ? nullptr : rowScratch.data(),
                    (srcBufferFormat == kBufFmtNchwFp32) ? nullptr : (rowScratch.data() + validW),
                    (srcBufferFormat == kBufFmtNchwFp32) ? nullptr : (rowScratch.data() + static_cast<size_t>(validW) * 2U),
                    &rowR,
                    &rowG,
                    &rowB);
            uint8_t *dstRow = dstBase + static_cast<size_t>(dstY + r) * dstStride + static_cast<size_t>(dstX) * 4U;

            for (int x = 0; x < validW; ++x) {
                const float m = mask.enabled ? mask.sample(maskRow, dstX + x) : 1.0f;
                if (m <= 0.0f) continue;
                float wx = 1.0f;
                if (overlapOut > 0) {
                    if (featherLeft && x < overlapOut) {
                        wx = std::min(wx, (static_cast<float>(x) + 0.5f) * invOverlap);
                    }
                    if (featherRight && x >= validW - overlapOut) {
                        const int d = (validW - 1) - x;
                        wx = std::min(wx, (static_cast<float>(d) + 0.5f) * invOverlap);
                    }
                }
                const float w = wx * wy * m;
                if (w <= 0.0f) continue;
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
                        applyAlphaFromSrc,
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
        return true;
    } catch (const std::bad_alloc &) {
        LOGE("blendRoiLocked: bad_alloc");
        return false;
    }
}

bool resetPartialStripPass(int64_t stripHandle, int dstWidth, int tileOutSize, int overlapOut) {
    if (stripHandle == 0) {
        return false;
    }
    try {
        auto *ctx = reinterpret_cast<SrStripContext *>(stripHandle);
        if (!ctx->ensurePartialCapacity(dstWidth, tileOutSize, overlapOut)) {
            return false;
        }
        ctx->resetPartialPass();
        return true;
    } catch (const std::bad_alloc &) {
        LOGE("resetPartialStripPass: bad_alloc");
        return false;
    }
}

bool blendPartialGridTileLocked(
        const void *srcRaw,
        const LockedBitmap *alphaSrc,
        const LockedMutableBitmap &dst,
        int tileOutSize,
        int overlapOut,
        int dstX,
        int dstY,
        int validX0,
        int validY0,
        int validW,
        int validH,
        bool hasLeftOverlap,
        bool hasTopOverlap,
        bool keepRightOverlap,
        bool keepBottomOverlap,
        bool isDirty,
        bool isLastInRow,
        bool applyAlphaFromSrc,
        int64_t stripHandle,
        const BlockMaskView &maskView,
        int srcBufferFormat) {
    if (dst.pixels == nullptr || dst.width <= 0 || dst.height <= 0 ||
        tileOutSize <= 0 || overlapOut < 0 || validW <= 0 || validH <= 0 ||
        validX0 < 0 || validY0 < 0 ||
        validX0 + validW > tileOutSize || validY0 + validH > tileOutSize ||
        !isValidBufferFormat(srcBufferFormat)) {
        return false;
    }
    if (isDirty && srcRaw == nullptr) {
        return false;
    }
    try {
        BlockMaskSampler mask{};
        mask.initFromView(maskView);

        const bool needStrip = hasLeftOverlap || hasTopOverlap || keepRightOverlap || keepBottomOverlap;
        if (needStrip && (overlapOut <= 0 || stripHandle == 0)) {
            return false;
        }
        if ((hasLeftOverlap && validW < overlapOut) || (hasTopOverlap && validH < overlapOut)) {
            return false;
        }
        const int emitW = keepRightOverlap ? (validW - overlapOut) : validW;
        const int emitH = keepBottomOverlap ? (validH - overlapOut) : validH;
        if (emitW < 0 || emitH < 0) {
            return false;
        }
        const int dstW = dst.width;
        const int dstH = dst.height;
        if (dstX < 0 || dstY < 0 || dstX + emitW > dstW || dstY + emitH > dstH) {
            return false;
        }
        SrStripContext *ctx = nullptr;
        if (needStrip) {
            ctx = reinterpret_cast<SrStripContext *>(stripHandle);
            if (!ctx->ensurePartialCapacity(dstW, tileOutSize, overlapOut)) {
                return false;
            }
        }
        if (applyAlphaFromSrc && (alphaSrc == nullptr || alphaSrc->pixels == nullptr ||
                                  alphaSrc->width <= 0 || alphaSrc->height <= 0)) {
            return false;
        }

        const size_t planePixels = static_cast<size_t>(tileOutSize) * static_cast<size_t>(tileOutSize);
        const uint8_t *srcBase = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->pixels : nullptr;
        uint8_t *dstBase = dst.pixels;
        const int srcImgW = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->width : 0;
        const int srcImgH = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->height : 0;
        const uint32_t srcStride = (applyAlphaFromSrc && alphaSrc != nullptr) ? alphaSrc->stride : 0U;
        const uint32_t dstStride = dst.stride;
        const float invScaleX = (applyAlphaFromSrc && dstW > 0)
                ? (static_cast<float>(srcImgW) / static_cast<float>(dstW))
                : 0.5f;
        const float invScaleY = (applyAlphaFromSrc && dstH > 0)
                ? (static_cast<float>(srcImgH) / static_cast<float>(dstH))
                : 0.5f;
        const int rowStripWidth = ctx != nullptr ? ctx->maxOutputWidth : dstW;
        const float *weights = (ctx != nullptr && !ctx->weights.empty()) ? ctx->weights.data() : nullptr;

        if (isDirty) {
            std::vector<float> localScratch;
            float *scratchBase = nullptr;
            if (srcBufferFormat != kBufFmtNchwFp32) {
                if (ctx != nullptr && ctx->rowScratch.size() >= static_cast<size_t>(validW) * 3U) {
                    scratchBase = ctx->rowScratch.data();
                } else {
                    localScratch.resize(static_cast<size_t>(validW) * 3U);
                    scratchBase = localScratch.data();
                }
            }
            float *scratchR = scratchBase;
            float *scratchG = scratchBase != nullptr ? (scratchBase + validW) : nullptr;
            float *scratchB = scratchBase != nullptr ? (scratchBase + static_cast<size_t>(validW) * 2U) : nullptr;
            std::vector<float> tmpRight4;

            for (int r = 0; r < validH; ++r) {
                const BlockMaskSampler::RowState maskRow = mask.prepareRow(dstY + r);
                const float *rowR = nullptr;
                const float *rowG = nullptr;
                const float *rowB = nullptr;
                loadTileRowFp32(
                        srcRaw, tileOutSize, planePixels, validY0 + r, validX0, validW,
                        srcBufferFormat, scratchR, scratchG, scratchB, &rowR, &rowG, &rowB);
                const bool writingToDst = (r < emitH);
                const bool blendTopRow = hasTopOverlap && (r < overlapOut);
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
                const float *leftColRow4 = hasLeftOverlap
                        ? (ctx->colOverlap4.data() + static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 4U)
                        : nullptr;

                float wy = 1.0f;
                if (blendTopRow) {
                    wy = weights[r];
                } else if (!writingToDst && overlapOut > 0) {
                    wy = 1.0f - weights[r - emitH];
                }

                if (keepRightOverlap && emitW < overlapOut) {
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
                    const float wx = (hasLeftOverlap && xLocal < overlapOut) ? weights[xLocal] : 1.0f;
                    const float w = wx * wy;
                    const size_t sIdx = static_cast<size_t>(xLocal);
                    float vR = w * clamp01(rowR[sIdx]);
                    float vG = w * clamp01(rowG[sIdx]);
                    float vB = w * clamp01(rowB[sIdx]);
                    float vW = w;

                    if (hasLeftOverlap && xLocal < overlapOut) {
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
                                    m * vR, m * vG, m * vB, m * vW,
                                    applyAlphaFromSrc, srcBase, srcStride, srcImgW, srcImgH,
                                    dstX + xLocal, dstY + r, invScaleX, invScaleY);
                        }
                    } else {
                        const size_t bIdx = static_cast<size_t>(xLocal) * 4U;
                        nextBottomRow4[bIdx + 0U] = vR;
                        nextBottomRow4[bIdx + 1U] = vG;
                        nextBottomRow4[bIdx + 2U] = vB;
                        nextBottomRow4[bIdx + 3U] = vW;
                    }
                }

                if (keepRightOverlap) {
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
            for (int r = 0; r < emitH; ++r) {
                const bool checkTop = hasTopOverlap && (r < overlapOut);
                if (!checkTop && !hasLeftOverlap) {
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
                const float *leftColRow4 = hasLeftOverlap
                        ? (ctx->colOverlap4.data() + static_cast<size_t>(r) * static_cast<size_t>(overlapOut) * 4U)
                        : nullptr;

                for (int xLocal = 0; xLocal < xLimit; ++xLocal) {
                    float vR = 0.0f, vG = 0.0f, vB = 0.0f, vW = 0.0f;
                    if (checkTop) {
                        const size_t tIdx = static_cast<size_t>(xLocal) * 4U;
                        vR += prevTopRow4[tIdx + 0U];
                        vG += prevTopRow4[tIdx + 1U];
                        vB += prevTopRow4[tIdx + 2U];
                        vW += prevTopRow4[tIdx + 3U];
                    }
                    if (hasLeftOverlap && xLocal < overlapOut) {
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
                                    m * vR, m * vG, m * vB, m * vW,
                                    applyAlphaFromSrc, srcBase, srcStride, srcImgW, srcImgH,
                                    dstX + xLocal, dstY + r, invScaleX, invScaleY);
                        }
                    }
                }
            }

            if (keepBottomOverlap && hasLeftOverlap) {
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

            if (keepRightOverlap) {
                std::fill(ctx->colOverlap4.begin(), ctx->colOverlap4.end(), 0.0f);
            }
        }

        if (ctx != nullptr && isLastInRow) {
            ctx->prevRowStrip4.swap(ctx->nextRowStrip4);
            std::fill(ctx->nextRowStrip4.begin(), ctx->nextRowStrip4.end(), 0.0f);
            std::fill(ctx->colOverlap4.begin(), ctx->colOverlap4.end(), 0.0f);
        }
        return true;
    } catch (const std::bad_alloc &) {
        LOGE("blendPartialGridTileLocked: bad_alloc");
        return false;
    }
}

bool resampleTileLocked(
        const void *srcRaw,
        int srcTileOutSize,
        int srcBufferFormat,
        void *dstRaw,
        int dstTileOutSize,
        int dstBufferFormat) {
    if (srcRaw == nullptr || dstRaw == nullptr ||
        srcTileOutSize <= 0 || dstTileOutSize <= 0 ||
        !isValidBufferFormat(srcBufferFormat) || !isValidBufferFormat(dstBufferFormat)) {
        return false;
    }
    const size_t srcPlane = static_cast<size_t>(srcTileOutSize) * static_cast<size_t>(srcTileOutSize);
    const size_t dstPlane = static_cast<size_t>(dstTileOutSize) * static_cast<size_t>(dstTileOutSize);
    if (srcTileOutSize == dstTileOutSize && srcBufferFormat == dstBufferFormat) {
        if (srcRaw != dstRaw) {
            const size_t bytes = srcPlane * bufferFormatChannels(srcBufferFormat) * bufferFormatElemBytes(srcBufferFormat);
            std::memcpy(dstRaw, srcRaw, bytes);
        }
        return true;
    }
    if (srcRaw == dstRaw) {
        return false;
    }

    if (srcBufferFormat == kBufFmtNhwcUint8 && dstBufferFormat == kBufFmtNhwcUint8) {
        const auto *sBase = static_cast<const uint8_t *>(srcRaw);
        auto *dBase = static_cast<uint8_t *>(dstRaw);
        const size_t sStride = static_cast<size_t>(srcTileOutSize) * 3U;
        const size_t dStride = static_cast<size_t>(dstTileOutSize) * 3U;

        if (srcTileOutSize == dstTileOutSize * 2) {
            for (int y = 0; y < dstTileOutSize; ++y) {
                const uint8_t *r0 = sBase + static_cast<size_t>(y * 2) * sStride;
                const uint8_t *r1 = r0 + sStride;
                uint8_t *dr = dBase + static_cast<size_t>(y) * dStride;
                int x = 0;
#if SR_USE_NEON
                for (; x + 8 <= dstTileOutSize; x += 8) {
                    const uint8x16x3_t p0 = vld3q_u8(r0 + static_cast<size_t>(x * 2) * 3U);
                    const uint8x16x3_t p1 = vld3q_u8(r1 + static_cast<size_t>(x * 2) * 3U);
                    uint8x8x3_t out;
                    for (int c = 0; c < 3; ++c) {
                        const uint16x8_t sum = vaddq_u16(vpaddlq_u8(p0.val[c]), vpaddlq_u8(p1.val[c]));
                        out.val[c] = vrshrn_n_u16(sum, 2);
                    }
                    vst3_u8(dr + static_cast<size_t>(x) * 3U, out);
                }
#endif
                for (; x < dstTileOutSize; ++x) {
                    const size_t sx = static_cast<size_t>(x * 2) * 3U;
                    const size_t dx = static_cast<size_t>(x) * 3U;
                    for (int c = 0; c < 3; ++c) {
                        const uint32_t s = static_cast<uint32_t>(r0[sx + c]) +
                                           static_cast<uint32_t>(r0[sx + 3U + c]) +
                                           static_cast<uint32_t>(r1[sx + c]) +
                                           static_cast<uint32_t>(r1[sx + 3U + c]);
                        dr[dx + c] = static_cast<uint8_t>((s + 2U) >> 2U);
                    }
                }
            }
            return true;
        }

        try {
            const float ratio = static_cast<float>(srcTileOutSize) / static_cast<float>(dstTileOutSize);
            std::vector<int> x0Lut(static_cast<size_t>(dstTileOutSize));
            std::vector<int> x1Lut(static_cast<size_t>(dstTileOutSize));
            std::vector<uint32_t> wxLut(static_cast<size_t>(dstTileOutSize));
            for (int x = 0; x < dstTileOutSize; ++x) {
                float fx = (static_cast<float>(x) + 0.5f) * ratio - 0.5f;
                fx = std::max(0.0f, std::min(fx, static_cast<float>(srcTileOutSize - 1)));
                const int x0 = static_cast<int>(fx);
                const int x1 = std::min(x0 + 1, srcTileOutSize - 1);
                x0Lut[static_cast<size_t>(x)] = x0 * 3;
                x1Lut[static_cast<size_t>(x)] = x1 * 3;
                wxLut[static_cast<size_t>(x)] = static_cast<uint32_t>(std::lround((fx - static_cast<float>(x0)) * 256.0f));
            }
            for (int y = 0; y < dstTileOutSize; ++y) {
                float fy = (static_cast<float>(y) + 0.5f) * ratio - 0.5f;
                fy = std::max(0.0f, std::min(fy, static_cast<float>(srcTileOutSize - 1)));
                const int y0 = static_cast<int>(fy);
                const int y1 = std::min(y0 + 1, srcTileOutSize - 1);
                const uint32_t wy = static_cast<uint32_t>(std::lround((fy - static_cast<float>(y0)) * 256.0f));
                const uint32_t iwy = 256U - wy;
                const uint8_t *r0 = sBase + static_cast<size_t>(y0) * sStride;
                const uint8_t *r1 = sBase + static_cast<size_t>(y1) * sStride;
                uint8_t *dr = dBase + static_cast<size_t>(y) * dStride;
                for (int x = 0; x < dstTileOutSize; ++x) {
                    const int o0 = x0Lut[static_cast<size_t>(x)];
                    const int o1 = x1Lut[static_cast<size_t>(x)];
                    const uint32_t wx = wxLut[static_cast<size_t>(x)];
                    const uint32_t iwx = 256U - wx;
                    uint8_t *dp = dr + static_cast<size_t>(x) * 3U;
                    for (int c = 0; c < 3; ++c) {
                        const uint32_t top = r0[o0 + c] * iwx + r0[o1 + c] * wx;
                        const uint32_t bot = r1[o0 + c] * iwx + r1[o1 + c] * wx;
                        dp[c] = static_cast<uint8_t>((top * iwy + bot * wy + 32768U) >> 16U);
                    }
                }
            }
            return true;
        } catch (const std::bad_alloc &) {
            return false;
        }
    }

    try {
        std::vector<float> sBuf0(static_cast<size_t>(srcTileOutSize) * 3U);
        std::vector<float> sBuf1(static_cast<size_t>(srcTileOutSize) * 3U);
        std::vector<float> dBuf(static_cast<size_t>(dstTileOutSize) * 3U);
        float *dR = dBuf.data();
        float *dG = dR + dstTileOutSize;
        float *dB = dG + dstTileOutSize;

        if (srcTileOutSize == dstTileOutSize) {
            for (int y = 0; y < dstTileOutSize; ++y) {
                const float *rR = nullptr, *rG = nullptr, *rB = nullptr;
                loadTileRowFp32(srcRaw, srcTileOutSize, srcPlane, y, 0, srcTileOutSize, srcBufferFormat,
                                sBuf0.data(), sBuf0.data() + srcTileOutSize, sBuf0.data() + srcTileOutSize * 2,
                                &rR, &rG, &rB);
                storeTileRowFromFp32(dstRaw, dstPlane, static_cast<size_t>(y) * static_cast<size_t>(dstTileOutSize),
                                     dstTileOutSize, dstBufferFormat, rR, rG, rB);
            }
            return true;
        }

        if (srcTileOutSize == dstTileOutSize * 2) {
            for (int y = 0; y < dstTileOutSize; ++y) {
                const float *r0R = nullptr, *r0G = nullptr, *r0B = nullptr;
                const float *r1R = nullptr, *r1G = nullptr, *r1B = nullptr;
                loadTileRowFp32(srcRaw, srcTileOutSize, srcPlane, y * 2, 0, srcTileOutSize, srcBufferFormat,
                                sBuf0.data(), sBuf0.data() + srcTileOutSize, sBuf0.data() + srcTileOutSize * 2,
                                &r0R, &r0G, &r0B);
                loadTileRowFp32(srcRaw, srcTileOutSize, srcPlane, y * 2 + 1, 0, srcTileOutSize, srcBufferFormat,
                                sBuf1.data(), sBuf1.data() + srcTileOutSize, sBuf1.data() + srcTileOutSize * 2,
                                &r1R, &r1G, &r1B);
                for (int x = 0; x < dstTileOutSize; ++x) {
                    const int sx = x * 2;
                    dR[x] = 0.25f * (r0R[sx] + r0R[sx + 1] + r1R[sx] + r1R[sx + 1]);
                    dG[x] = 0.25f * (r0G[sx] + r0G[sx + 1] + r1G[sx] + r1G[sx + 1]);
                    dB[x] = 0.25f * (r0B[sx] + r0B[sx + 1] + r1B[sx] + r1B[sx + 1]);
                }
                storeTileRowFromFp32(dstRaw, dstPlane, static_cast<size_t>(y) * static_cast<size_t>(dstTileOutSize),
                                     dstTileOutSize, dstBufferFormat, dR, dG, dB);
            }
            return true;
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

        for (int y = 0; y < dstTileOutSize; ++y) {
            float fy = (static_cast<float>(y) + 0.5f) * ratio - 0.5f;
            fy = std::max(0.0f, std::min(fy, static_cast<float>(srcTileOutSize - 1)));
            const int y0 = static_cast<int>(fy);
            const int y1 = std::min(y0 + 1, srcTileOutSize - 1);
            const float wy = fy - static_cast<float>(y0);
            const float *r0R = nullptr, *r0G = nullptr, *r0B = nullptr;
            const float *r1R = nullptr, *r1G = nullptr, *r1B = nullptr;
            loadTileRowFp32(srcRaw, srcTileOutSize, srcPlane, y0, 0, srcTileOutSize, srcBufferFormat,
                            sBuf0.data(), sBuf0.data() + srcTileOutSize, sBuf0.data() + srcTileOutSize * 2,
                            &r0R, &r0G, &r0B);
            loadTileRowFp32(srcRaw, srcTileOutSize, srcPlane, y1, 0, srcTileOutSize, srcBufferFormat,
                            sBuf1.data(), sBuf1.data() + srcTileOutSize, sBuf1.data() + srcTileOutSize * 2,
                            &r1R, &r1G, &r1B);
            for (int x = 0; x < dstTileOutSize; ++x) {
                const int x0 = x0Lut[static_cast<size_t>(x)];
                const int x1 = x1Lut[static_cast<size_t>(x)];
                const float wx = wxLut[static_cast<size_t>(x)];
                const float topR = r0R[x0] + (r0R[x1] - r0R[x0]) * wx;
                const float botR = r1R[x0] + (r1R[x1] - r1R[x0]) * wx;
                dR[x] = topR + (botR - topR) * wy;
                const float topG = r0G[x0] + (r0G[x1] - r0G[x0]) * wx;
                const float botG = r1G[x0] + (r1G[x1] - r1G[x0]) * wx;
                dG[x] = topG + (botG - topG) * wy;
                const float topB = r0B[x0] + (r0B[x1] - r0B[x0]) * wx;
                const float botB = r1B[x0] + (r1B[x1] - r1B[x0]) * wx;
                dB[x] = topB + (botB - topB) * wy;
            }
            storeTileRowFromFp32(dstRaw, dstPlane, static_cast<size_t>(y) * static_cast<size_t>(dstTileOutSize),
                                 dstTileOutSize, dstBufferFormat, dR, dG, dB);
        }
        return true;
    } catch (const std::bad_alloc &) {
        LOGE("resampleTileLocked: bad_alloc");
        return false;
    }
}

}  // namespace sr_tile

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeResetPartialStripPass(
        JNIEnv *,
        jclass,
        jlong stripHandle,
        jint dstWidth,
        jint tileOutSize,
        jint overlapOut) {
    return sr_tile::resetPartialStripPass(stripHandle, dstWidth, tileOutSize, overlapOut)
            ? JNI_TRUE : JNI_FALSE;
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
        jint srcBufferFormat) {
    if (dstBitmap == nullptr || tileOutSize <= 0 || !isValidBufferFormat(srcBufferFormat)) {
        return JNI_FALSE;
    }
    try {
        BlockMaskSampler mask{};
        if (!mask.init(env, maskBlocks, maskBw, maskBh, blockOutSize)) {
            return JNI_FALSE;
        }
        const void *srcRaw = nullptr;
        if (isDirty == JNI_TRUE) {
            if (srcByteBuffer == nullptr) return JNI_FALSE;
            srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
            const jlong cap = env->GetDirectBufferCapacity(srcByteBuffer);
            const jlong req = static_cast<jlong>(tileOutSize) * static_cast<jlong>(tileOutSize) *
                              static_cast<jlong>(bufferFormatChannels(srcBufferFormat)) *
                              static_cast<jlong>(bufferFormatElemBytes(srcBufferFormat));
            if (srcRaw == nullptr || cap < req) return JNI_FALSE;
        }
        AndroidBitmapInfo dstInfo{};
        if (AndroidBitmap_getInfo(env, dstBitmap, &dstInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
            dstInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            dstInfo.width == 0 || dstInfo.height == 0 || dstInfo.stride < dstInfo.width * 4U) {
            return JNI_FALSE;
        }
        AndroidBitmapInfo srcInfo{};
        void *srcPixels = nullptr;
        ScopedBitmapUnlock srcGuard;
        sr_tile::LockedBitmap alphaLocked{};
        if (applyAlphaFromSrc == JNI_TRUE) {
            if (srcBitmap == nullptr ||
                AndroidBitmap_getInfo(env, srcBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
                srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
                srcInfo.width == 0 || srcInfo.height == 0 || srcInfo.stride < srcInfo.width * 4U ||
                AndroidBitmap_lockPixels(env, srcBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
                srcPixels == nullptr) {
                return JNI_FALSE;
            }
            srcGuard.lock(env, srcBitmap);
            alphaLocked = {static_cast<const uint8_t *>(srcPixels), static_cast<int>(srcInfo.width),
                           static_cast<int>(srcInfo.height), srcInfo.stride};
        }
        void *dstPixels = nullptr;
        if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
            dstPixels == nullptr) {
            return JNI_FALSE;
        }
        ScopedBitmapUnlock dstGuard(env, dstBitmap);
        const sr_tile::LockedMutableBitmap dstLocked{
                static_cast<uint8_t *>(dstPixels), static_cast<int>(dstInfo.width),
                static_cast<int>(dstInfo.height), dstInfo.stride};
        const sr_tile::BlockMaskView maskView{
                mask.enabled ? mask.ptr : nullptr, mask.bw, mask.bh, mask.blockOutSize};
        const bool ok = sr_tile::blendPartialGridTileLocked(
                srcRaw, applyAlphaFromSrc == JNI_TRUE ? &alphaLocked : nullptr, dstLocked,
                tileOutSize, overlapOut, dstX, dstY, validX0, validY0, validW, validH,
                hasLeftOverlap == JNI_TRUE, hasTopOverlap == JNI_TRUE,
                keepRightOverlap == JNI_TRUE, keepBottomOverlap == JNI_TRUE,
                isDirty == JNI_TRUE, isLastInRow == JNI_TRUE, applyAlphaFromSrc == JNI_TRUE,
                stripHandle, maskView, srcBufferFormat);
        dstGuard.unlock();
        srcGuard.unlock();
        return ok ? JNI_TRUE : JNI_FALSE;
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
        jint srcBufferFormat,
        jobject dstByteBuffer,
        jint dstTileOutSize,
        jint dstBufferFormat) {
    if (srcByteBuffer == nullptr || dstByteBuffer == nullptr ||
        srcTileOutSize <= 0 || dstTileOutSize <= 0 ||
        !isValidBufferFormat(srcBufferFormat) || !isValidBufferFormat(dstBufferFormat)) {
        return JNI_FALSE;
    }
    const void *srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
    void *dstRaw = env->GetDirectBufferAddress(dstByteBuffer);
    const jlong srcCap = env->GetDirectBufferCapacity(srcByteBuffer);
    const jlong dstCap = env->GetDirectBufferCapacity(dstByteBuffer);
    const jlong srcBytes = static_cast<jlong>(srcTileOutSize) * static_cast<jlong>(srcTileOutSize) *
                           static_cast<jlong>(bufferFormatChannels(srcBufferFormat)) *
                           static_cast<jlong>(bufferFormatElemBytes(srcBufferFormat));
    const jlong dstBytes = static_cast<jlong>(dstTileOutSize) * static_cast<jlong>(dstTileOutSize) *
                           static_cast<jlong>(bufferFormatChannels(dstBufferFormat)) *
                           static_cast<jlong>(bufferFormatElemBytes(dstBufferFormat));
    if (srcRaw == nullptr || dstRaw == nullptr || srcCap < srcBytes || dstCap < dstBytes) {
        return JNI_FALSE;
    }
    return sr_tile::resampleTileLocked(
            srcRaw, srcTileOutSize, srcBufferFormat, dstRaw, dstTileOutSize, dstBufferFormat)
            ? JNI_TRUE : JNI_FALSE;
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
        jint srcBufferFormat,
        jint cropX,
        jint cropY,
        jobject dstByteBuffer,
        jint dstSize,
        jint dstBufferFormat,
        jfloat sigma) {
    if (srcByteBuffer == nullptr || dstByteBuffer == nullptr || srcSize <= 0 || dstSize <= 0 ||
        !isValidBufferFormat(srcBufferFormat) || !isValidBufferFormat(dstBufferFormat)) {
        return JNI_FALSE;
    }
    const jlong srcElemBytes = static_cast<jlong>(bufferFormatElemBytes(srcBufferFormat));
    const jlong dstElemBytes = static_cast<jlong>(bufferFormatElemBytes(dstBufferFormat));
    const void *srcRaw = env->GetDirectBufferAddress(srcByteBuffer);
    void *dstRaw = env->GetDirectBufferAddress(dstByteBuffer);
    const jlong srcCap = env->GetDirectBufferCapacity(srcByteBuffer);
    const jlong dstCap = env->GetDirectBufferCapacity(dstByteBuffer);
    const jlong srcBytes =
            static_cast<jlong>(srcSize) * static_cast<jlong>(srcSize) *
            static_cast<jlong>(bufferFormatChannels(srcBufferFormat)) * srcElemBytes;
    const jlong dstBytes =
            static_cast<jlong>(dstSize) * static_cast<jlong>(dstSize) *
            static_cast<jlong>(bufferFormatChannels(dstBufferFormat)) * dstElemBytes;
    if (srcRaw == nullptr || dstRaw == nullptr || srcCap < srcBytes || dstCap < dstBytes || srcRaw == dstRaw) {
        return JNI_FALSE;
    }

    const size_t srcPlane = static_cast<size_t>(srcSize) * static_cast<size_t>(srcSize);
    const size_t dstPlane = static_cast<size_t>(dstSize) * static_cast<size_t>(dstSize);
    try {
    std::vector<float> srcRowTmp(static_cast<size_t>(srcSize) * 3U);
    std::vector<float> dstRowTmp(static_cast<size_t>(dstSize) * 3U);
    float *dR = dstRowTmp.data();
    float *dG = dR + dstSize;
    float *dB = dG + dstSize;

    std::vector<float> kernel;
    const int radius = buildGaussianKernel1D(sigma, &kernel);
    if (radius == 0) {
        for (int y = 0; y < dstSize; ++y) {
            const int sy = clampInt(cropY + y, 0, srcSize - 1);
            const float *sR = nullptr, *sG = nullptr, *sB = nullptr;
            loadTileRowFp32(srcRaw, srcSize, srcPlane, sy, 0, srcSize, srcBufferFormat,
                            srcRowTmp.data(), srcRowTmp.data() + srcSize, srcRowTmp.data() + srcSize * 2,
                            &sR, &sG, &sB);
            for (int x = 0; x < dstSize; ++x) {
                const int sx = clampInt(cropX + x, 0, srcSize - 1);
                dR[x] = clamp01(sR[sx]);
                dG[x] = clamp01(sG[sx]);
                dB[x] = clamp01(sB[sx]);
            }
            storeTileRowFromFp32(dstRaw, dstPlane, static_cast<size_t>(y) * static_cast<size_t>(dstSize),
                                 dstSize, dstBufferFormat, dR, dG, dB);
        }
        return JNI_TRUE;
    }

    const int extH = dstSize + 2 * radius;
    const size_t hPlane = static_cast<size_t>(extH) * static_cast<size_t>(dstSize);
    std::vector<float> hTmp(hPlane * 3U);
    for (int ey = 0; ey < extH; ++ey) {
        const int sy = clampInt(cropY + ey - radius, 0, srcSize - 1);
        const float *sR = nullptr, *sG = nullptr, *sB = nullptr;
        loadTileRowFp32(srcRaw, srcSize, srcPlane, sy, 0, srcSize, srcBufferFormat,
                        srcRowTmp.data(), srcRowTmp.data() + srcSize, srcRowTmp.data() + srcSize * 2,
                        &sR, &sG, &sB);
        float *hrR = hTmp.data() + static_cast<size_t>(ey) * static_cast<size_t>(dstSize);
        float *hrG = hrR + hPlane;
        float *hrB = hrG + hPlane;
        for (int x = 0; x < dstSize; ++x) {
            float aR = 0.0f, aG = 0.0f, aB = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int sx = clampInt(cropX + x + k, 0, srcSize - 1);
                const float w = kernel[static_cast<size_t>(k + radius)];
                aR += w * clamp01(sR[sx]);
                aG += w * clamp01(sG[sx]);
                aB += w * clamp01(sB[sx]);
            }
            hrR[x] = aR;
            hrG[x] = aG;
            hrB[x] = aB;
        }
    }
    for (int y = 0; y < dstSize; ++y) {
        for (int x = 0; x < dstSize; ++x) {
            float aR = 0.0f, aG = 0.0f, aB = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const size_t off = static_cast<size_t>(y + radius + k) * static_cast<size_t>(dstSize) + static_cast<size_t>(x);
                const float w = kernel[static_cast<size_t>(k + radius)];
                aR += w * hTmp[off];
                aG += w * hTmp[hPlane + off];
                aB += w * hTmp[hPlane * 2U + off];
            }
            dR[x] = clamp01(aR);
            dG[x] = clamp01(aG);
            dB[x] = clamp01(aB);
        }
        storeTileRowFromFp32(dstRaw, dstPlane, static_cast<size_t>(y) * static_cast<size_t>(dstSize),
                             dstSize, dstBufferFormat, dR, dG, dB);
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

    struct TwoPassPostScratch {
        std::vector<float> srcRgb;
        std::vector<float> srcLuma;
        std::vector<uint8_t> srcOpaque;
        std::vector<float> edgeRaw;
        std::vector<float> edgeHoriz;
        std::vector<float> edgeDil;
        std::vector<int> extDstX;
        std::vector<int> extEdgeIx;
        std::vector<int> extEdgeIx1;
        std::vector<float> extEdgeWx;
        std::vector<int> extNearSx;
        std::vector<int> bicOff0;
        std::vector<int> bicOff1;
        std::vector<int> bicOff2;
        std::vector<int> bicOff3;
        std::vector<float> bicWx;
        std::vector<int> maskBx0;
        std::vector<int> maskBx1;
        std::vector<float> maskWx;
        std::vector<float> vBicRow;
        std::vector<float> edgeRow1D;
        std::vector<float> fusedRing;
        std::vector<float> fLumaRow;
        std::vector<float> hBlurRing;
        std::vector<float> hMinRing;
        std::vector<float> hMaxRing;
        std::vector<float> vBlur;
        std::vector<float> vMin;
        std::vector<float> vMax;
    };
    thread_local TwoPassPostScratch tpScratch;

    const size_t swSh = static_cast<size_t>(sw) * static_cast<size_t>(sh);
    if (tpScratch.srcRgb.size() < swSh * 3U) tpScratch.srcRgb.resize(swSh * 3U);
    if (tpScratch.srcLuma.size() < swSh) tpScratch.srcLuma.resize(swSh);
    if (alphaGuard && tpScratch.srcOpaque.size() < swSh) tpScratch.srcOpaque.resize(swSh);
    if (tpScratch.edgeRaw.size() < swSh) tpScratch.edgeRaw.resize(swSh);
    if (tpScratch.edgeHoriz.size() < swSh) tpScratch.edgeHoriz.resize(swSh);
    if (tpScratch.edgeDil.size() < swSh) tpScratch.edgeDil.resize(swSh);

    auto &srcRgb = tpScratch.srcRgb;
    auto &srcLuma = tpScratch.srcLuma;
    auto &srcOpaque = tpScratch.srcOpaque;
    auto &edgeRaw = tpScratch.edgeRaw;
    auto &edgeHoriz = tpScratch.edgeHoriz;
    auto &edgeDil = tpScratch.edgeDil;

    for (int j = 0; j < sh; ++j) {
        const uint8_t *row = srcBase + static_cast<size_t>(sy0 + j) * srcStride;
        float *rgbOut = srcRgb.data() + static_cast<size_t>(j) * static_cast<size_t>(sw) * 3U;
        float *lumOut = srcLuma.data() + static_cast<size_t>(j) * static_cast<size_t>(sw);
        int i = 0;
#if SR_USE_NEON
        if (!alphaGuard) {
            const float32x4_t v0299 = vdupq_n_f32(0.299f);
            const float32x4_t v0587 = vdupq_n_f32(0.587f);
            const float32x4_t v0114 = vdupq_n_f32(0.114f);
            for (; i + 8 <= sw; i += 8) {
                const uint8x8x4_t p8 = vld4_u8(row + static_cast<size_t>(sx0 + i) * 4U);
                const uint16x8_t r16 = vmovl_u8(p8.val[0]);
                const uint16x8_t g16 = vmovl_u8(p8.val[1]);
                const uint16x8_t b16 = vmovl_u8(p8.val[2]);
                const float32x4_t rLo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16)));
                const float32x4_t gLo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16)));
                const float32x4_t bLo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16)));
                const float32x4_t rHi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16)));
                const float32x4_t gHi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16)));
                const float32x4_t bHi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16)));

                const float32x4x3_t rgbLo = {{rLo, gLo, bLo}};
                const float32x4x3_t rgbHi = {{rHi, gHi, bHi}};
                vst3q_f32(rgbOut + static_cast<size_t>(i) * 3U, rgbLo);
                vst3q_f32(rgbOut + static_cast<size_t>(i + 4) * 3U, rgbHi);

                float32x4_t yLo = vmulq_f32(rLo, v0299);
                yLo = vfmaq_f32(yLo, gLo, v0587);
                yLo = vfmaq_f32(yLo, bLo, v0114);
                float32x4_t yHi = vmulq_f32(rHi, v0299);
                yHi = vfmaq_f32(yHi, gHi, v0587);
                yHi = vfmaq_f32(yHi, bHi, v0114);
                vst1q_f32(lumOut + i, yLo);
                vst1q_f32(lumOut + i + 4, yHi);
            }
        }
#endif
        for (; i < sw; ++i) {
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
            lumOut[static_cast<size_t>(i)] = 0.299f * r + 0.587f * g + 0.114f * b;
        }
    }

    for (int j = 0; j < sh; ++j) {
        const int jm1 = std::max(0, j - 1);
        const int jp1 = std::min(sh - 1, j + 1);
        const float *rTop = srcLuma.data() + static_cast<size_t>(jm1) * static_cast<size_t>(sw);
        const float *rMid = srcLuma.data() + static_cast<size_t>(j) * static_cast<size_t>(sw);
        const float *rBot = srcLuma.data() + static_cast<size_t>(jp1) * static_cast<size_t>(sw);
        float *eOut = edgeRaw.data() + static_cast<size_t>(j) * static_cast<size_t>(sw);

        int i = 0;
#if SR_USE_NEON
        if (!alphaGuard && sw >= 6) {
            // Left border i = 0
            {
                const int ip1 = std::min(sw - 1, 1);
                const float gx0 = (-rTop[0] + rTop[ip1]) + 2.0f * (-rMid[0] + rMid[ip1]) + (-rBot[0] + rBot[ip1]);
                const float gy0 = (-rTop[0] - 2.0f * rTop[0] - rTop[ip1]) + (rBot[0] + 2.0f * rBot[0] + rBot[ip1]);
                eOut[0] = clamp01((0.25f * std::sqrt(gx0 * gx0 + gy0 * gy0) - 6.0f) * (1.0f / 18.0f));
            }
            i = 1;
            const float32x4_t v025 = vdupq_n_f32(0.25f);
            const float32x4_t v6 = vdupq_n_f32(6.0f);
            const float32x4_t vInv18 = vdupq_n_f32(1.0f / 18.0f);
            const float32x4_t vZero = vdupq_n_f32(0.0f);
            const float32x4_t vOne = vdupq_n_f32(1.0f);
            for (; i + 4 <= sw - 1; i += 4) {
                const float32x4_t p00 = vld1q_f32(rTop + i - 1);
                const float32x4_t p10 = vld1q_f32(rTop + i);
                const float32x4_t p20 = vld1q_f32(rTop + i + 1);
                const float32x4_t p01 = vld1q_f32(rMid + i - 1);
                const float32x4_t p21 = vld1q_f32(rMid + i + 1);
                const float32x4_t p02 = vld1q_f32(rBot + i - 1);
                const float32x4_t p12 = vld1q_f32(rBot + i);
                const float32x4_t p22 = vld1q_f32(rBot + i + 1);

                float32x4_t gx = vaddq_f32(vsubq_f32(p20, p00), vsubq_f32(p22, p02));
                gx = vfmaq_n_f32(gx, vsubq_f32(p21, p01), 2.0f);
                float32x4_t gy = vaddq_f32(vsubq_f32(p02, p00), vsubq_f32(p22, p20));
                gy = vfmaq_n_f32(gy, vsubq_f32(p12, p10), 2.0f);

                const float32x4_t grad = vmulq_f32(vsqrtq_f32(vfmaq_f32(vmulq_f32(gx, gx), gy, gy)), v025);
                const float32x4_t e = vminq_f32(vOne, vmaxq_f32(vZero, vmulq_f32(vsubq_f32(grad, v6), vInv18)));
                vst1q_f32(eOut + i, e);
            }
        }
#endif
        for (; i < sw; ++i) {
            const int im1 = std::max(0, i - 1);
            const int ip1 = std::min(sw - 1, i + 1);
            if (alphaGuard) {
                const uint8_t allOpaque =
                        srcOpaque[jm1 * sw + im1] & srcOpaque[jm1 * sw + i] & srcOpaque[jm1 * sw + ip1] &
                        srcOpaque[j * sw + im1] & srcOpaque[j * sw + i] & srcOpaque[j * sw + ip1] &
                        srcOpaque[jp1 * sw + im1] & srcOpaque[jp1 * sw + i] & srcOpaque[jp1 * sw + ip1];
                if (allOpaque == 0U) {
                    eOut[i] = 0.0f;
                    continue;
                }
            }
            const float p00 = rTop[im1];
            const float p10 = rTop[i];
            const float p20 = rTop[ip1];
            const float p01 = rMid[im1];
            const float p21 = rMid[ip1];
            const float p02 = rBot[im1];
            const float p12 = rBot[i];
            const float p22 = rBot[ip1];
            const float gx = (-p00 + p20) + 2.0f * (-p01 + p21) + (-p02 + p22);
            const float gy = (-p00 - 2.0f * p10 - p20) + (p02 + 2.0f * p12 + p22);
            const float grad = 0.25f * std::sqrt(gx * gx + gy * gy);
            eOut[i] = clamp01((grad - 6.0f) * (1.0f / 18.0f));
        }
    }

    // Separable 3x3 max dilation: horizontal 1x3 max -> vertical 3x1 max (bit-exact to 3x3 max).
    for (int j = 0; j < sh; ++j) {
        const float *eIn = edgeRaw.data() + static_cast<size_t>(j) * static_cast<size_t>(sw);
        float *hOut = edgeHoriz.data() + static_cast<size_t>(j) * static_cast<size_t>(sw);
        int i = 0;
#if SR_USE_NEON
        if (sw >= 6) {
            hOut[0] = std::max(eIn[0], eIn[std::min(sw - 1, 1)]);
            i = 1;
            for (; i + 4 <= sw - 1; i += 4) {
                const float32x4_t m = vmaxq_f32(vld1q_f32(eIn + i - 1),
                                                vmaxq_f32(vld1q_f32(eIn + i), vld1q_f32(eIn + i + 1)));
                vst1q_f32(hOut + i, m);
            }
        }
#endif
        for (; i < sw; ++i) {
            const int im1 = std::max(0, i - 1);
            const int ip1 = std::min(sw - 1, i + 1);
            hOut[i] = std::max(eIn[im1], std::max(eIn[i], eIn[ip1]));
        }
    }
    for (int j = 0; j < sh; ++j) {
        const int jm1 = std::max(0, j - 1);
        const int jp1 = std::min(sh - 1, j + 1);
        const float *h0 = edgeHoriz.data() + static_cast<size_t>(jm1) * static_cast<size_t>(sw);
        const float *h1 = edgeHoriz.data() + static_cast<size_t>(j) * static_cast<size_t>(sw);
        const float *h2 = edgeHoriz.data() + static_cast<size_t>(jp1) * static_cast<size_t>(sw);
        float *dOut = edgeDil.data() + static_cast<size_t>(j) * static_cast<size_t>(sw);
        int i = 0;
#if SR_USE_NEON
        for (; i + 4 <= sw; i += 4) {
            vst1q_f32(dOut + i, vmaxq_f32(vld1q_f32(h0 + i), vmaxq_f32(vld1q_f32(h1 + i), vld1q_f32(h2 + i))));
        }
#endif
        for (; i < sw; ++i) {
            dOut[i] = std::max(h0[i], std::max(h1[i], h2[i]));
        }
    }

    // 2) Precompute horizontal lookup tables once for extW and rw (pooled in thread_local scratch).
    const size_t extWSz = static_cast<size_t>(extW);
    if (tpScratch.extDstX.size() < extWSz) tpScratch.extDstX.resize(extWSz);
    if (tpScratch.extEdgeIx.size() < extWSz) tpScratch.extEdgeIx.resize(extWSz);
    if (tpScratch.extEdgeIx1.size() < extWSz) tpScratch.extEdgeIx1.resize(extWSz);
    if (tpScratch.extEdgeWx.size() < extWSz) tpScratch.extEdgeWx.resize(extWSz);
    if (tpScratch.extNearSx.size() < extWSz) tpScratch.extNearSx.resize(extWSz);
    if (tpScratch.bicOff0.size() < extWSz) tpScratch.bicOff0.resize(extWSz);
    if (tpScratch.bicOff1.size() < extWSz) tpScratch.bicOff1.resize(extWSz);
    if (tpScratch.bicOff2.size() < extWSz) tpScratch.bicOff2.resize(extWSz);
    if (tpScratch.bicOff3.size() < extWSz) tpScratch.bicOff3.resize(extWSz);
    if (tpScratch.bicWx.size() < extWSz * 4U) tpScratch.bicWx.resize(extWSz * 4U);

    auto &extDstX = tpScratch.extDstX;
    auto &extEdgeIx = tpScratch.extEdgeIx;
    auto &extEdgeIx1 = tpScratch.extEdgeIx1;
    auto &extEdgeWx = tpScratch.extEdgeWx;
    auto &extNearSx = tpScratch.extNearSx;
    auto &bicOff0 = tpScratch.bicOff0;
    auto &bicOff1 = tpScratch.bicOff1;
    auto &bicOff2 = tpScratch.bicOff2;
    auto &bicOff3 = tpScratch.bicOff3;
    auto &bicWx = tpScratch.bicWx;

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

    const size_t maskSz = mask.enabled ? static_cast<size_t>(rw) : 1U;
    if (tpScratch.maskBx0.size() < maskSz) tpScratch.maskBx0.resize(maskSz);
    if (tpScratch.maskBx1.size() < maskSz) tpScratch.maskBx1.resize(maskSz);
    if (tpScratch.maskWx.size() < maskSz) tpScratch.maskWx.resize(maskSz);
    auto &maskBx0 = tpScratch.maskBx0;
    auto &maskBx1 = tpScratch.maskBx1;
    auto &maskWx = tpScratch.maskWx;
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
    if (tpScratch.vBicRow.size() < static_cast<size_t>(srcRowFloats)) tpScratch.vBicRow.resize(static_cast<size_t>(srcRowFloats));
    if (tpScratch.edgeRow1D.size() < static_cast<size_t>(sw)) tpScratch.edgeRow1D.resize(static_cast<size_t>(sw));
    if (tpScratch.fusedRing.size() < static_cast<size_t>(ringRows) * extWSz * 3U) tpScratch.fusedRing.resize(static_cast<size_t>(ringRows) * extWSz * 3U);
    const size_t usmRowSz = doUsm ? static_cast<size_t>(rw) : 1U;
    const size_t usmRingSz = doUsm ? static_cast<size_t>(ringRows) * static_cast<size_t>(rw) : 1U;
    if (tpScratch.fLumaRow.size() < (doUsm ? extWSz : 1U)) tpScratch.fLumaRow.resize(doUsm ? extWSz : 1U);
    if (tpScratch.hBlurRing.size() < usmRingSz) tpScratch.hBlurRing.resize(usmRingSz);
    if (tpScratch.hMinRing.size() < usmRingSz) tpScratch.hMinRing.resize(usmRingSz);
    if (tpScratch.hMaxRing.size() < usmRingSz) tpScratch.hMaxRing.resize(usmRingSz);
    if (tpScratch.vBlur.size() < usmRowSz) tpScratch.vBlur.resize(usmRowSz);
    if (tpScratch.vMin.size() < usmRowSz) tpScratch.vMin.resize(usmRowSz);
    if (tpScratch.vMax.size() < usmRowSz) tpScratch.vMax.resize(usmRowSz);

    auto &vBicRow = tpScratch.vBicRow;
    auto &edgeRow1D = tpScratch.edgeRow1D;
    auto &fusedRing = tpScratch.fusedRing;
    auto &fLumaRow = tpScratch.fLumaRow;
    auto &hBlurRing = tpScratch.hBlurRing;
    auto &hMinRing = tpScratch.hMinRing;
    auto &hMaxRing = tpScratch.hMaxRing;
    auto &vBlur = tpScratch.vBlur;
    auto &vMin = tpScratch.vMin;
    auto &vMax = tpScratch.vMax;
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
        int s = 0;
#if SR_USE_NEON
        for (; s + 4 <= sw; s += 4) {
            vst1q_f32(edgeRow1D.data() + s,
                      vfmaq_n_f32(vmulq_n_f32(vld1q_f32(eRow0 + s), oneMinusEwy), vld1q_f32(eRow1 + s), ewy));
        }
#endif
        for (; s < sw; ++s) {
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
            int j = 0;
#if SR_USE_NEON
            for (; j + 4 <= srcRowFloats; j += 4) {
                float32x4_t acc = vmulq_n_f32(vld1q_f32(sr0 + j), wy0);
                acc = vfmaq_n_f32(acc, vld1q_f32(sr1 + j), wy1);
                acc = vfmaq_n_f32(acc, vld1q_f32(sr2 + j), wy2);
                acc = vfmaq_n_f32(acc, vld1q_f32(sr3 + j), wy3);
                vst1q_f32(vb + j, acc);
            }
#endif
            for (; j < srcRowFloats; ++j) {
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

namespace sr_tile {

static inline bool rowMatchesBgSolid(
        const uint8_t *row,
        int xStart,
        int xEnd,
        uint8_t bgR,
        uint8_t bgG,
        uint8_t bgB,
        uint8_t bgA,
        uint64_t &sumR,
        uint64_t &sumG,
        uint64_t &sumB,
        uint64_t &sumA) {
    int x = xStart;
    uint64_t locR = 0ULL, locG = 0ULL, locB = 0ULL, locA = 0ULL;
#if defined(__aarch64__)
    const uint8x16_t vBgR = vdupq_n_u8(bgR);
    const uint8x16_t vBgG = vdupq_n_u8(bgG);
    const uint8x16_t vBgB = vdupq_n_u8(bgB);
    const uint8x16_t vBgA = vdupq_n_u8(bgA);
    const uint8x16_t vTolRgb = vdupq_n_u8(2U);
    const uint8x16_t vTolA = vdupq_n_u8(1U);
    for (; x + 16 <= xEnd; x += 16) {
        const uint8x16x4_t px = vld4q_u8(row + static_cast<size_t>(x) * 4U);
        const uint8x16_t dR = vabdq_u8(px.val[0], vBgR);
        const uint8x16_t dG = vabdq_u8(px.val[1], vBgG);
        const uint8x16_t dB = vabdq_u8(px.val[2], vBgB);
        const uint8x16_t dA = vabdq_u8(px.val[3], vBgA);
        const uint8x16_t maxRgb = vmaxq_u8(vmaxq_u8(dR, dG), dB);
        if (vmaxvq_u8(vcgtq_u8(maxRgb, vTolRgb)) != 0U ||
            vmaxvq_u8(vcgtq_u8(dA, vTolA)) != 0U) {
            return false;
        }
        locR += static_cast<uint64_t>(vaddlvq_u8(px.val[0]));
        locG += static_cast<uint64_t>(vaddlvq_u8(px.val[1]));
        locB += static_cast<uint64_t>(vaddlvq_u8(px.val[2]));
        locA += static_cast<uint64_t>(vaddlvq_u8(px.val[3]));
    }
#endif
    for (; x < xEnd; ++x) {
        const uint8_t *p = row + static_cast<size_t>(x) * 4U;
        if (std::abs(static_cast<int>(p[0]) - static_cast<int>(bgR)) > 2 ||
            std::abs(static_cast<int>(p[1]) - static_cast<int>(bgG)) > 2 ||
            std::abs(static_cast<int>(p[2]) - static_cast<int>(bgB)) > 2 ||
            std::abs(static_cast<int>(p[3]) - static_cast<int>(bgA)) > 1) {
            return false;
        }
        locR += p[0];
        locG += p[1];
        locB += p[2];
        locA += p[3];
    }
    sumR += locR;
    sumG += locG;
    sumB += locB;
    sumA += locA;
    return true;
}

static inline bool colMatchesBgSolid(
        const uint8_t *base,
        uint32_t stride,
        int x,
        int yStart,
        int yEnd,
        uint8_t bgR,
        uint8_t bgG,
        uint8_t bgB,
        uint8_t bgA,
        uint64_t &sumR,
        uint64_t &sumG,
        uint64_t &sumB,
        uint64_t &sumA) {
    uint64_t locR = 0ULL, locG = 0ULL, locB = 0ULL, locA = 0ULL;
    const size_t xOff = static_cast<size_t>(x) * 4U;
    for (int y = yStart; y < yEnd; ++y) {
        const uint8_t *p = base + static_cast<size_t>(y) * stride + xOff;
        if (std::abs(static_cast<int>(p[0]) - static_cast<int>(bgR)) > 2 ||
            std::abs(static_cast<int>(p[1]) - static_cast<int>(bgG)) > 2 ||
            std::abs(static_cast<int>(p[2]) - static_cast<int>(bgB)) > 2 ||
            std::abs(static_cast<int>(p[3]) - static_cast<int>(bgA)) > 1) {
            return false;
        }
        locR += p[0];
        locG += p[1];
        locB += p[2];
        locA += p[3];
    }
    sumR += locR;
    sumG += locG;
    sumB += locB;
    sumA += locA;
    return true;
}

int detectTightContentRoiLocked(
        const LockedBitmap &src,
        int minMarginPx,
        int outRect[4],
        uint8_t outBgRgba[4]) {
    if (src.pixels == nullptr || src.width <= 0 || src.height <= 0 ||
        outRect == nullptr || outBgRgba == nullptr) {
        return 0;
    }
    const int w = src.width;
    const int h = src.height;
    const uint32_t stride = src.stride;
    const uint8_t *base = src.pixels;
    const uint8_t bgR = base[0];
    const uint8_t bgG = base[1];
    const uint8_t bgB = base[2];
    const uint8_t bgA = base[3];

    uint64_t sumR = 0ULL, sumG = 0ULL, sumB = 0ULL, sumA = 0ULL;
    uint64_t bgPixels = 0ULL;

    int top = 0;
    while (top < h) {
        const uint8_t *row = base + static_cast<size_t>(top) * stride;
        if (!rowMatchesBgSolid(row, 0, w, bgR, bgG, bgB, bgA, sumR, sumG, sumB, sumA)) {
            break;
        }
        bgPixels += static_cast<uint64_t>(w);
        top++;
    }
    if (top >= h) {
        const uint64_t denom = std::max<uint64_t>(1ULL, bgPixels);
        outRect[0] = 0;
        outRect[1] = 0;
        outRect[2] = 0;
        outRect[3] = 0;
        outBgRgba[0] = static_cast<uint8_t>((sumR + denom / 2ULL) / denom);
        outBgRgba[1] = static_cast<uint8_t>((sumG + denom / 2ULL) / denom);
        outBgRgba[2] = static_cast<uint8_t>((sumB + denom / 2ULL) / denom);
        outBgRgba[3] = static_cast<uint8_t>((sumA + denom / 2ULL) / denom);
        return 2;
    }

    int bottom = h;
    while (bottom > top) {
        const uint8_t *row = base + static_cast<size_t>(bottom - 1) * stride;
        if (!rowMatchesBgSolid(row, 0, w, bgR, bgG, bgB, bgA, sumR, sumG, sumB, sumA)) {
            break;
        }
        bgPixels += static_cast<uint64_t>(w);
        bottom--;
    }

    int left = 0;
    while (left < w) {
        if (!colMatchesBgSolid(base, stride, left, top, bottom, bgR, bgG, bgB, bgA, sumR, sumG, sumB, sumA)) {
            break;
        }
        bgPixels += static_cast<uint64_t>(bottom - top);
        left++;
    }

    int right = w;
    while (right > left) {
        if (!colMatchesBgSolid(base, stride, right - 1, top, bottom, bgR, bgG, bgB, bgA, sumR, sumG, sumB, sumA)) {
            break;
        }
        bgPixels += static_cast<uint64_t>(bottom - top);
        right--;
    }

    const int trimmedTop = top;
    const int trimmedBottom = h - bottom;
    const int trimmedLeft = left;
    const int trimmedRight = w - right;
    const int safeMin = std::max(8, minMarginPx);
    if (trimmedTop < safeMin && trimmedBottom < safeMin &&
        trimmedLeft < safeMin && trimmedRight < safeMin) {
        return 0;
    }

    // Retain an 8px safety halo around content so anti-aliased edges and deep RF halos stay inside ROI.
    constexpr int kSafetyPad = 8;
    const int rx0 = (trimmedLeft >= safeMin) ? std::max(0, left - kSafetyPad) : 0;
    const int ry0 = (trimmedTop >= safeMin) ? std::max(0, top - kSafetyPad) : 0;
    const int rx1 = (trimmedRight >= safeMin) ? std::min(w, right + kSafetyPad) : w;
    const int ry1 = (trimmedBottom >= safeMin) ? std::min(h, bottom + kSafetyPad) : h;
    if (rx0 <= 0 && ry0 <= 0 && rx1 >= w && ry1 >= h) {
        return 0;
    }
    if (rx1 <= rx0 || ry1 <= ry0) {
        return 0;
    }

    const uint64_t denom = std::max<uint64_t>(1ULL, bgPixels);
    outRect[0] = rx0;
    outRect[1] = ry0;
    outRect[2] = rx1;
    outRect[3] = ry1;
    outBgRgba[0] = static_cast<uint8_t>((sumR + denom / 2ULL) / denom);
    outBgRgba[1] = static_cast<uint8_t>((sumG + denom / 2ULL) / denom);
    outBgRgba[2] = static_cast<uint8_t>((sumB + denom / 2ULL) / denom);
    outBgRgba[3] = static_cast<uint8_t>((sumA + denom / 2ULL) / denom);
    return 1;
}

static inline void fillRgbaSpanFast(uint8_t *dst, int count, uint32_t packedRgba) {
    if (count <= 0) return;
    int i = 0;
#if defined(__aarch64__)
    const uint32x4_t vPx = vdupq_n_u32(packedRgba);
    for (; i + 4 <= count; i += 4) {
        vst1q_u32(reinterpret_cast<uint32_t *>(dst + static_cast<size_t>(i) * 4U), vPx);
    }
#endif
    for (; i < count; ++i) {
        std::memcpy(dst + static_cast<size_t>(i) * 4U, &packedRgba, sizeof(uint32_t));
    }
}

bool fillSolidMarginsLocked(
        const LockedMutableBitmap &dst,
        int roiOutX0,
        int roiOutY0,
        int roiOutX1,
        int roiOutY1,
        const uint8_t bgRgba[4]) {
    if (dst.pixels == nullptr || dst.width <= 0 || dst.height <= 0 || bgRgba == nullptr) {
        return false;
    }
    const int w = dst.width;
    const int h = dst.height;
    const uint32_t stride = dst.stride;
    uint32_t packed = 0U;
    std::memcpy(&packed, bgRgba, sizeof(uint32_t));

    if (roiOutX0 >= roiOutX1 || roiOutY0 >= roiOutY1) {
        for (int y = 0; y < h; ++y) {
            fillRgbaSpanFast(dst.pixels + static_cast<size_t>(y) * stride, w, packed);
        }
        return true;
    }
    const int x0 = clampInt(roiOutX0, 0, w);
    const int y0 = clampInt(roiOutY0, 0, h);
    const int x1 = clampInt(roiOutX1, x0, w);
    const int y1 = clampInt(roiOutY1, y0, h);

    // Top band [0, y0)
    for (int y = 0; y < y0; ++y) {
        fillRgbaSpanFast(dst.pixels + static_cast<size_t>(y) * stride, w, packed);
    }
    // Bottom band [y1, h)
    for (int y = y1; y < h; ++y) {
        fillRgbaSpanFast(dst.pixels + static_cast<size_t>(y) * stride, w, packed);
    }
    // Left & right bands in [y0, y1)
    const int rightW = w - x1;
    if (x0 > 0 || rightW > 0) {
        for (int y = y0; y < y1; ++y) {
            uint8_t *row = dst.pixels + static_cast<size_t>(y) * stride;
            if (x0 > 0) {
                fillRgbaSpanFast(row, x0, packed);
            }
            if (rightW > 0) {
                fillRgbaSpanFast(row + static_cast<size_t>(x1) * 4U, rightW, packed);
            }
        }
    }
    return true;
}

}  // namespace sr_tile

extern "C" {

JNIEXPORT jint JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeDetectTightContentRoi(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jint minMarginPx,
        jintArray outRectAndBg) {
    if (!srcBitmap || !outRectAndBg || env->GetArrayLength(outRectAndBg) < 8) {
        return 0;
    }
    AndroidBitmapInfo srcInfo{};
    if (AndroidBitmap_getInfo(env, srcBitmap, &srcInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        srcInfo.width == 0 || srcInfo.height == 0 || srcInfo.stride < srcInfo.width * 4U) {
        return 0;
    }
    void *srcPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, srcBitmap, &srcPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        srcPixels == nullptr) {
        return 0;
    }
    ScopedBitmapUnlock srcGuard(env, srcBitmap);
    const sr_tile::LockedBitmap srcLocked{
            static_cast<const uint8_t *>(srcPixels),
            static_cast<int>(srcInfo.width),
            static_cast<int>(srcInfo.height),
            srcInfo.stride};
    int rect[4] = {0, 0, 0, 0};
    uint8_t bg[4] = {0, 0, 0, 255};
    const int res = sr_tile::detectTightContentRoiLocked(srcLocked, minMarginPx, rect, bg);
    srcGuard.unlock();
    if (res > 0) {
        const jint packed[8] = {
                rect[0], rect[1], rect[2], rect[3],
                static_cast<jint>(bg[0]), static_cast<jint>(bg[1]),
                static_cast<jint>(bg[2]), static_cast<jint>(bg[3])};
        env->SetIntArrayRegion(outRectAndBg, 0, 8, packed);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return 0;
        }
    }
    return res;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeFillSolidMargins(
        JNIEnv *env,
        jclass,
        jobject dstBitmap,
        jint roiOutX0,
        jint roiOutY0,
        jint roiOutX1,
        jint roiOutY1,
        jint bgR,
        jint bgG,
        jint bgB,
        jint bgA) {
    if (!dstBitmap) {
        return JNI_FALSE;
    }
    AndroidBitmapInfo dstInfo{};
    if (AndroidBitmap_getInfo(env, dstBitmap, &dstInfo) != ANDROID_BITMAP_RESULT_SUCCESS ||
        dstInfo.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        dstInfo.width == 0 || dstInfo.height == 0 || dstInfo.stride < dstInfo.width * 4U) {
        return JNI_FALSE;
    }
    void *dstPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, dstBitmap, &dstPixels) != ANDROID_BITMAP_RESULT_SUCCESS ||
        dstPixels == nullptr) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock dstGuard(env, dstBitmap);
    const sr_tile::LockedMutableBitmap dstLocked{
            static_cast<uint8_t *>(dstPixels),
            static_cast<int>(dstInfo.width),
            static_cast<int>(dstInfo.height),
            dstInfo.stride};
    const uint8_t bg[4] = {
            static_cast<uint8_t>(clampInt(bgR, 0, 255)),
            static_cast<uint8_t>(clampInt(bgG, 0, 255)),
            static_cast<uint8_t>(clampInt(bgB, 0, 255)),
            static_cast<uint8_t>(clampInt(bgA, 0, 255))};
    const bool ok = sr_tile::fillSolidMarginsLocked(
            dstLocked, roiOutX0, roiOutY0, roiOutX1, roiOutY1, bg);
    dstGuard.unlock();
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeIsBitmapMonochrome(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jint maxChromaDiff) {
    if (!srcBitmap) {
        return JNI_FALSE;
    }
    AndroidBitmapInfo info{};
    if (AndroidBitmap_getInfo(env, srcBitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        info.width == 0 || info.height == 0 || info.stride < info.width * 4U) {
        return JNI_FALSE;
    }
    void *pixels = nullptr;
    if (AndroidBitmap_lockPixels(env, srcBitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS || !pixels) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock guard(env, srcBitmap);
    const int w = static_cast<int>(info.width);
    const int h = static_cast<int>(info.height);
    const uint32_t stride = info.stride;
    const auto *base = static_cast<const uint8_t *>(pixels);
    const int thr = clampInt(maxChromaDiff, 0, 255);
    const int64_t totalPx = static_cast<int64_t>(w) * static_cast<int64_t>(h);
    const int64_t maxOutliers = std::max<int64_t>(0, totalPx / 2000LL);
    int64_t outliers = 0;
#if SR_USE_NEON
    const uint8x16_t vThr = vdupq_n_u8(static_cast<uint8_t>(thr));
#endif
    for (int y = 0; y < h; ++y) {
        const uint8_t *row = base + static_cast<size_t>(y) * stride;
        int x = 0;
#if SR_USE_NEON
        for (; x + 16 <= w; x += 16) {
            const uint8x16x4_t rgba = vld4q_u8(row + static_cast<size_t>(x) * 4U);
            const uint8x16_t dRG = vabdq_u8(rgba.val[0], rgba.val[1]);
            const uint8x16_t dGB = vabdq_u8(rgba.val[1], rgba.val[2]);
            const uint8x16_t dRB = vabdq_u8(rgba.val[0], rgba.val[2]);
            const uint8x16_t dMax = vmaxq_u8(vmaxq_u8(dRG, dGB), dRB);
            const uint8x16_t gt = vcgtq_u8(dMax, vThr);
            if (vmaxvq_u8(gt) != 0U) {
                const uint8x16_t ones = vandq_u8(gt, vdupq_n_u8(1U));
                outliers += static_cast<int64_t>(vaddvq_u8(ones));
                if (outliers > maxOutliers) {
                    guard.unlock();
                    return JNI_FALSE;
                }
            }
        }
#endif
        for (; x < w; ++x) {
            const uint8_t *p = row + static_cast<size_t>(x) * 4U;
            const int drg = std::abs(static_cast<int>(p[0]) - static_cast<int>(p[1]));
            const int dgb = std::abs(static_cast<int>(p[1]) - static_cast<int>(p[2]));
            const int drb = std::abs(static_cast<int>(p[0]) - static_cast<int>(p[2]));
            if (drg > thr || dgb > thr || drb > thr) {
                ++outliers;
                if (outliers > maxOutliers) {
                    guard.unlock();
                    return JNI_FALSE;
                }
            }
        }
    }
    guard.unlock();
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_hippo_ehviewer_enhance_NativeTileBridge_nativeProbeSourceBitmap(
        JNIEnv *env,
        jclass,
        jobject srcBitmap,
        jint maxChromaDiff,
        jlongArray outMeta2,
        jbyteArray outCoarse16) {
    if (!srcBitmap || !outMeta2 || env->GetArrayLength(outMeta2) < 2) {
        return JNI_FALSE;
    }
    AndroidBitmapInfo info{};
    if (AndroidBitmap_getInfo(env, srcBitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        info.width == 0 || info.height == 0 || info.stride < info.width * 4U) {
        return JNI_FALSE;
    }
    void *pixels = nullptr;
    if (AndroidBitmap_lockPixels(env, srcBitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS || !pixels) {
        return JNI_FALSE;
    }
    ScopedBitmapUnlock guard(env, srcBitmap);

    const int w = static_cast<int>(info.width);
    const int h = static_cast<int>(info.height);
    const uint32_t stride = info.stride;
    const auto *base = static_cast<const uint8_t *>(pixels);
    const int thr = clampInt(maxChromaDiff, 0, 255);
    const int64_t totalPx = static_cast<int64_t>(w) * static_cast<int64_t>(h);
    const int64_t maxOutliers = std::max<int64_t>(0, totalPx / 2000LL);

    // Exact cell boundaries for cx = (x * 16) / w (zero divisions in inner loop!)
    int xBounds[17];
    xBounds[0] = 0;
    for (int c = 1; c < 16; ++c) {
        xBounds[c] = (c * w + 15) / 16;
    }
    xBounds[16] = w;

    uint64_t cellSum[256]{};
    uint32_t cellCount[256]{};
    bool opaque = true;
    int64_t chromaOutliers = 0;

#if SR_USE_NEON
    const uint8x16_t vThr = vdupq_n_u8(static_cast<uint8_t>(thr));
    const uint8x8_t vW77 = vdup_n_u8(77U);
    const uint8x8_t vW150 = vdup_n_u8(150U);
    const uint8x8_t vW29 = vdup_n_u8(29U);
    const uint16x8_t v128 = vdupq_n_u16(128U);
    const uint8x16_t vOne = vdupq_n_u8(1U);
#endif

    for (int y = 0; y < h; ++y) {
        const int cy = (y * 16) / h;
        const int rowCellBase = cy * 16;
        const uint8_t *row = base + static_cast<size_t>(y) * stride;
        for (int c = 0; c < 16; ++c) {
            const int x0 = xBounds[c];
            const int x1 = xBounds[c + 1];
            if (x0 >= x1) continue;
            uint64_t segSum = 0ULL;
            int x = x0;
#if SR_USE_NEON
            uint8x16_t vMinA = vdupq_n_u8(255U);
            for (; x + 16 <= x1; x += 16) {
                const uint8x16x4_t rgba = vld4q_u8(row + static_cast<size_t>(x) * 4U);
                vMinA = vminq_u8(vMinA, rgba.val[3]);
                if (chromaOutliers <= maxOutliers) {
                    const uint8x16_t dRG = vabdq_u8(rgba.val[0], rgba.val[1]);
                    const uint8x16_t dGB = vabdq_u8(rgba.val[1], rgba.val[2]);
                    const uint8x16_t dRB = vabdq_u8(rgba.val[0], rgba.val[2]);
                    const uint8x16_t gt = vcgtq_u8(vmaxq_u8(vmaxq_u8(dRG, dGB), dRB), vThr);
                    if (vmaxvq_u8(gt) != 0U) {
                        chromaOutliers += static_cast<int64_t>(vaddvq_u8(vandq_u8(gt, vOne)));
                    }
                }
                // Exact Rec.601 luma = (77*r + 150*g + 29*b + 128) >> 8, val = (luma * 3 + a) >> 2
                uint16x8_t lo = vmlal_u8(v128, vget_low_u8(rgba.val[0]), vW77);
                lo = vmlal_u8(lo, vget_low_u8(rgba.val[1]), vW150);
                lo = vmlal_u8(lo, vget_low_u8(rgba.val[2]), vW29);
                const uint16x8_t lumaLo = vshrq_n_u16(lo, 8);
                const uint16x8_t aLo = vmovl_u8(vget_low_u8(rgba.val[3]));
                const uint16x8_t valLo = vshrq_n_u16(vaddq_u16(vaddq_u16(lumaLo, vshlq_n_u16(lumaLo, 1)), aLo), 2);

                uint16x8_t hi = vmlal_u8(v128, vget_high_u8(rgba.val[0]), vW77);
                hi = vmlal_u8(hi, vget_high_u8(rgba.val[1]), vW150);
                hi = vmlal_u8(hi, vget_high_u8(rgba.val[2]), vW29);
                const uint16x8_t lumaHi = vshrq_n_u16(hi, 8);
                const uint16x8_t aHi = vmovl_u8(vget_high_u8(rgba.val[3]));
                const uint16x8_t valHi = vshrq_n_u16(vaddq_u16(vaddq_u16(lumaHi, vshlq_n_u16(lumaHi, 1)), aHi), 2);

                segSum += static_cast<uint64_t>(vaddvq_u16(vaddq_u16(valLo, valHi)));
            }
            if (opaque && vminvq_u8(vMinA) < 255U) {
                opaque = false;
            }
#endif
            for (; x < x1; ++x) {
                const uint8_t *p = row + static_cast<size_t>(x) * 4U;
                const int r = static_cast<int>(p[0]);
                const int g = static_cast<int>(p[1]);
                const int b = static_cast<int>(p[2]);
                const int a = static_cast<int>(p[3]);
                if (a < 255) opaque = false;
                if (chromaOutliers <= maxOutliers) {
                    const int drg = std::abs(r - g);
                    const int dgb = std::abs(g - b);
                    const int drb = std::abs(r - b);
                    if (drg > thr || dgb > thr || drb > thr) ++chromaOutliers;
                }
                const int luma = (77 * r + 150 * g + 29 * b + 128) >> 8;
                segSum += static_cast<uint64_t>((luma * 3 + a) >> 2);
            }
            cellSum[rowCellBase + c] += segSum;
            cellCount[rowCellBase + c] += static_cast<uint32_t>(x1 - x0);
        }
    }

    if (outCoarse16 != nullptr && env->GetArrayLength(outCoarse16) >= 16) {
        jbyte coarse[16];
        for (int gy = 0; gy < 4; ++gy) {
            const int y = clampInt(((gy * 2 + 1) * h) / 8, 0, h - 1);
            const uint8_t *row = base + static_cast<size_t>(y) * stride;
            for (int gx = 0; gx < 4; ++gx) {
                const int x = clampInt(((gx * 2 + 1) * w) / 8, 0, w - 1);
                const uint8_t *p = row + static_cast<size_t>(x) * 4U;
                const int luma = (77 * static_cast<int>(p[0]) +
                                  150 * static_cast<int>(p[1]) +
                                  29 * static_cast<int>(p[2]) + 128) >> 8;
                coarse[gy * 4 + gx] = static_cast<jbyte>(luma);
            }
        }
        env->SetByteArrayRegion(outCoarse16, 0, 16, coarse);
    }
    guard.unlock();

    uint32_t q16[256]{};
    for (int i = 0; i < 256; ++i) {
        q16[i] = cellCount[i] > 0U ? static_cast<uint32_t>(cellSum[i] / cellCount[i]) : 0U;
    }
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
        uint32_t rowMin = 255U, rowMax = 0U, rowSum = 0U;
        for (int c = 0; c < 8; ++c) {
            const uint32_t v = q8[r * 8 + c];
            rowMin = std::min(rowMin, v);
            rowMax = std::max(rowMax, v);
            rowSum += v;
        }
        const uint32_t thresh = ((rowMax - rowMin) >= 4U) ? (rowSum / 8U) : globalMean;
        for (int c = 0; c < 8; ++c) {
            if (q8[r * 8 + c] >= thresh) {
                sig |= (1ULL << static_cast<unsigned>(r * 8 + c));
            }
        }
    }
    const jlong flags = (opaque ? 1LL : 0LL) | ((chromaOutliers <= maxOutliers) ? 2LL : 0LL);
    const jlong meta[2] = {static_cast<jlong>(sig), flags};
    env->SetLongArrayRegion(outMeta2, 0, 2, meta);
    return JNI_TRUE;
}

}  // extern "C"
