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

#pragma once

#include <cstddef>
#include <cstdint>

namespace sr_tile {

constexpr int kBufFmtNchwFp32 = 0;
constexpr int kBufFmtNchwFp16 = 1;
constexpr int kBufFmtNhwcFp16 = 2;
constexpr int kBufFmtNhwcUint8 = 3;
constexpr int kBufFmtNhwcFp32 = 4;
constexpr int kBufFmtNchwUint8 = 5;
constexpr int kBufFmtNhwcUint8Luma = 6;

constexpr int kTileError = -1;
constexpr int kTileNeural = 0;
constexpr int kTileSolid = 1;
constexpr int kTileSmooth = 2;
constexpr int kTileMildEdge = 3;
constexpr int kTileFastNeural = 4;
inline size_t bufferFormatElemBytes(int fmt) {
    if (fmt == kBufFmtNhwcUint8 || fmt == kBufFmtNchwUint8 || fmt == kBufFmtNhwcUint8Luma) return sizeof(uint8_t);
    if (fmt == kBufFmtNchwFp16 || fmt == kBufFmtNhwcFp16) return sizeof(uint16_t);
    return sizeof(float);
}

inline size_t bufferFormatChannels(int fmt) {
    return (fmt == kBufFmtNhwcUint8Luma) ? 1U : 3U;
}

inline bool isValidBufferFormat(int fmt) {
    return fmt >= kBufFmtNchwFp32 && fmt <= kBufFmtNhwcUint8Luma;
}

struct LockedBitmap {
    const uint8_t *pixels = nullptr;
    int width = 0;
    int height = 0;
    uint32_t stride = 0;
};

struct LockedMutableBitmap {
    uint8_t *pixels = nullptr;
    int width = 0;
    int height = 0;
    uint32_t stride = 0;
};

struct BlockMaskView {
    const uint8_t *blocks = nullptr;
    int bw = 0;
    int bh = 0;
    int blockOutSize = 0;
};

int probeAndExtractLocked(
        const LockedBitmap &src,
        void *dstRaw,
        int srcX,
        int srcY,
        int tileSize,
        bool unpremultiplyAlpha,
        int dstBufferFormat,
        float outSolidRgb[3]);

int probeAndExtractRoutedLocked(
        const LockedBitmap &src,
        void *heavyDstRaw,
        void *fastDstRaw,
        int srcX,
        int srcY,
        int tileSize,
        bool unpremultiplyAlpha,
        int heavyDstBufferFormat,
        int fastDstBufferFormat,
        bool enableTier15,
        int enafEdgePermilleThreshold,
        float outSolidRgb[3]);

bool synthesizeBypassLocked(
        const LockedBitmap *src,
        void *dstRaw,
        int srcX,
        int srcY,
        int tileSize,
        int tileOutSize,
        bool unpremultiplyAlpha,
        int dstBufferFormat,
        int mode,
        float solidR,
        float solidG,
        float solidB);

bool resampleTileLocked(
        const void *srcRaw,
        int srcTileOutSize,
        int srcBufferFormat,
        void *dstRaw,
        int dstTileOutSize,
        int dstBufferFormat);

bool resetPartialStripPass(
        int64_t stripHandle,
        int dstWidth,
        int tileOutSize,
        int overlapOut);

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
        int srcBufferFormat);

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
        int srcBufferFormat);

bool extractAtlasPatchesLocked(
        const LockedBitmap &src,
        void *dstRaw,
        int tileSize,
        const int32_t *patchRects,
        int patchCount,
        bool unpremultiplyAlpha,
        int dstBufferFormat);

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
        int srcBufferFormat);

// Tight content ROI margin detector for bordered manga/illustration pages.
// Returns: 0 = no trimmable solid margin, 1 = partial ROI [x0,y0,x1,y1] in outRect,
//          2 = entire image is solid color (outBgRgba holds fill RGBA).
int detectTightContentRoiLocked(
        const LockedBitmap &src,
        int minMarginPx,
        int outRect[4],
        uint8_t outBgRgba[4]);

// Fills the four outer margin bands outside [roiOutX0, roiOutY0, roiOutX1, roiOutY1)
// (or the entire bitmap when roiOutX0 >= roiOutX1 || roiOutY0 >= roiOutY1) with bgRgba.
bool fillSolidMarginsLocked(
        const LockedMutableBitmap &dst,
        int roiOutX0,
        int roiOutY0,
        int roiOutX1,
        int roiOutY1,
        const uint8_t bgRgba[4]);

bool prepareRifeInputLocked(
        const LockedBitmap *img0,
        const LockedBitmap *img1,
        int netSize,
        float timestep,
        void *dstRaw,
        bool dstIsFp16,
        bool reuseRgbChannels);

bool unpackRifeOutputLocked(
        const void *srcRaw,
        bool srcIsFp16,
        int netSize,
        uint16_t *dstFlowRgba16f,
        uint8_t *dstMaskR8,
        float outStats[2]);

}  // namespace sr_tile
