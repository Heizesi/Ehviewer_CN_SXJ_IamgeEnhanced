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

constexpr int kTileError = -1;
constexpr int kTileNeural = 0;
constexpr int kTileSolid = 1;
constexpr int kTileSmooth = 2;

inline size_t bufferFormatElemBytes(int fmt) {
    if (fmt == kBufFmtNhwcUint8 || fmt == kBufFmtNchwUint8) return sizeof(uint8_t);
    if (fmt == kBufFmtNchwFp16 || fmt == kBufFmtNhwcFp16) return sizeof(uint16_t);
    return sizeof(float);
}

inline bool isValidBufferFormat(int fmt) {
    return fmt >= kBufFmtNchwFp32 && fmt <= kBufFmtNchwUint8;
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

}  // namespace sr_tile
