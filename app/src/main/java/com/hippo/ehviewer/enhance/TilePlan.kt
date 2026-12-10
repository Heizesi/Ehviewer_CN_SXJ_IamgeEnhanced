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

package com.hippo.ehviewer.enhance

/**
 * Computes mathematically closed 1D & 2D tile extraction/blending geometry for fixed 2x-4x models.
 *
 * For multi-tile axes (`inputLen > tileSize`):
 * - Effective input overlap per side is `O` (default `16`), yielding output overlap width `scale*O`,
 *   input stride `S = T - 2*O`, and output stride `scale*S`.
 * - Outer physical image borders (`k = 0` left/top and final slice right/bottom) start directly at
 *   the image edge (zero wasted outer padding, matching single-tile fast path), while every shared
 *   interior seam overlaps over exact width `scale*O` with symmetric linear weights summing strictly
 *   to `1.0`.
 * - Single-tile fast path applies on any axis where `inputLen <= tileSize`.
 */
data class AxisSlice(
    val index: Int,
    val srcStart: Int,
    val dstStart: Int,
    val validStart: Int,
    val validLen: Int,
    val hasPrevOverlap: Boolean,
    val keepNextOverlap: Boolean,
)

data class TileStep(
    val tx: Int,
    val ty: Int,
    val srcX: Int,
    val srcY: Int,
    val dstX: Int,
    val dstY: Int,
    val validX0: Int,
    val validY0: Int,
    val validW: Int,
    val validH: Int,
    val hasLeftOverlap: Boolean,
    val hasTopOverlap: Boolean,
    val keepRightOverlap: Boolean,
    val keepBottomOverlap: Boolean,
)

data class TilePlan(
    val inputWidth: Int,
    val inputHeight: Int,
    val outputWidth: Int,
    val outputHeight: Int,
    val tileSize: Int,
    val tileOutSize: Int,
    val overlapIn: Int,
    val overlapOut: Int,
    val xSlices: List<AxisSlice>,
    val ySlices: List<AxisSlice>,
    val tiles: List<TileStep>,
    val scale: Int = EnhanceConfig.FIXED_SCALE,
) {
    val isSingleTileFastPath: Boolean
        get() = xSlices.size == 1 && ySlices.size == 1

    val tileCount: Int
        get() = tiles.size

    companion object {
        const val SCALE = EnhanceConfig.FIXED_SCALE
        const val MAX_OVERLAP_DIVISOR = 4

        @JvmStatic
        fun clampOverlapIn(tileSize: Int, overlapIn: Int): Int {
            val effTile = tileSize.coerceAtLeast(32)
            val clamped = overlapIn.coerceIn(4, (effTile / MAX_OVERLAP_DIVISOR).coerceAtLeast(4))
            return (clamped - (clamped and 1)).coerceAtLeast(4)
        }

        @JvmStatic
        fun blendWeight(offset: Int, overlapOut: Int): Float {
            require(overlapOut > 0) { "overlapOut must be positive" }
            return (offset.toFloat() + 0.5f) / overlapOut.toFloat()
        }

        @JvmStatic
        @JvmOverloads
        fun create(
            inputWidth: Int,
            inputHeight: Int,
            tileSize: Int = EnhanceModelSpec.DEFAULT_TILE_SIZE,
            overlapIn: Int = EnhanceModelSpec.DEFAULT_OVERLAP,
            scale: Int = EnhanceConfig.FIXED_SCALE,
        ): TilePlan {
            return createForRoi(
                inputWidth = inputWidth,
                inputHeight = inputHeight,
                roiX = 0,
                roiY = 0,
                roiW = inputWidth,
                roiH = inputHeight,
                tileSize = tileSize,
                overlapIn = overlapIn,
                scale = scale,
            )
        }

        /**
         * Builds a mathematically closed [TilePlan] covering a tight content sub-rectangle
         * `[roiX, roiX + roiW) x [roiY, roiY + roiH)` inside an `inputWidth x inputHeight` image.
         *
         * Tile `srcX/srcY` and `dstX/dstY` are shifted directly into full-image coordinates so
         * callers execute into the full destination Bitmap with zero intermediate crop allocation.
         */
        @JvmStatic
        @JvmOverloads
        fun createForRoi(
            inputWidth: Int,
            inputHeight: Int,
            roiX: Int,
            roiY: Int,
            roiW: Int,
            roiH: Int,
            tileSize: Int = EnhanceModelSpec.DEFAULT_TILE_SIZE,
            overlapIn: Int = EnhanceModelSpec.DEFAULT_OVERLAP,
            scale: Int = EnhanceConfig.FIXED_SCALE,
        ): TilePlan {
            require(inputWidth > 0 && inputHeight > 0) {
                "Invalid image dimensions ${inputWidth}x${inputHeight}"
            }
            require(roiX >= 0 && roiY >= 0 && roiW > 0 && roiH > 0 &&
                roiX + roiW <= inputWidth && roiY + roiH <= inputHeight
            ) {
                "Invalid ROI ($roiX,$roiY,${roiW}x$roiH) for image ${inputWidth}x${inputHeight}"
            }
            require(tileSize >= 32) {
                "tileSize must be >= 32, got $tileSize"
            }
            require(scale in 2..4) {
                "Unsupported SR scale=$scale; expected one of 2, 3, 4"
            }

            // Force even input overlap so overlapOut = scale * effOverlapIn is always even
            // and marginOut = overlapOut / 2 stays exact even for 3x.
            val effOverlapIn = clampOverlapIn(tileSize, overlapIn)
            val overlapOut = scale * effOverlapIn
            val tileOutSize = scale * tileSize
            val outW = scale * inputWidth
            val outH = scale * inputHeight

            val xSlices = buildAxisSlices(
                inputLen = roiW,
                tileSize = tileSize,
                effOverlapIn = effOverlapIn,
                tileOutSize = tileOutSize,
                scale = scale,
                srcOffset = roiX,
                dstOffset = scale * roiX,
            )
            val ySlices = buildAxisSlices(
                inputLen = roiH,
                tileSize = tileSize,
                effOverlapIn = effOverlapIn,
                tileOutSize = tileOutSize,
                scale = scale,
                srcOffset = roiY,
                dstOffset = scale * roiY,
            )

            // Row-major order `(ty, tx)` is required by C++ dual-strip FP32 blending.
            val tiles = ArrayList<TileStep>(xSlices.size * ySlices.size)
            for (ys in ySlices) {
                for (xs in xSlices) {
                    tiles.add(
                        TileStep(
                            tx = xs.index,
                            ty = ys.index,
                            srcX = xs.srcStart,
                            srcY = ys.srcStart,
                            dstX = xs.dstStart,
                            dstY = ys.dstStart,
                            validX0 = xs.validStart,
                            validY0 = ys.validStart,
                            validW = xs.validLen,
                            validH = ys.validLen,
                            hasLeftOverlap = xs.hasPrevOverlap,
                            hasTopOverlap = ys.hasPrevOverlap,
                            keepRightOverlap = xs.keepNextOverlap,
                            keepBottomOverlap = ys.keepNextOverlap,
                        )
                    )
                }
            }

            return TilePlan(
                inputWidth = inputWidth,
                inputHeight = inputHeight,
                outputWidth = outW,
                outputHeight = outH,
                tileSize = tileSize,
                tileOutSize = tileOutSize,
                overlapIn = effOverlapIn,
                overlapOut = overlapOut,
                xSlices = xSlices,
                ySlices = ySlices,
                tiles = tiles,
                scale = scale,
            )
        }
        private fun buildAxisSlices(
            inputLen: Int,
            tileSize: Int,
            effOverlapIn: Int,
            tileOutSize: Int,
            scale: Int,
            srcOffset: Int = 0,
            dstOffset: Int = 0,
        ): List<AxisSlice> {
            val outLen = scale * inputLen
            if (inputLen <= tileSize) {
                return listOf(
                    AxisSlice(
                        index = 0,
                        srcStart = srcOffset,
                        dstStart = dstOffset,
                        validStart = 0,
                        validLen = outLen,
                        hasPrevOverlap = false,
                        keepNextOverlap = false,
                    )
                )
            }

            val overlapOut = scale * effOverlapIn
            val marginOut = overlapOut / 2
            val strideIn = tileSize - 2 * effOverlapIn
            val strideOut = scale * strideIn
            val slices = ArrayList<AxisSlice>()

            var k = 0
            while (true) {
                val srcStart = srcOffset + k * strideIn
                val maxCoveredOut = k * strideOut + tileOutSize
                val isLast = maxCoveredOut >= outLen
                if (k == 0) {
                    // Outer left/top edge aligns directly at srcOffset (validStart = 0), keeping
                    // full [0, tileOutSize - marginOut) valid width and emitting [0, strideOut + marginOut).
                    val validLen = tileOutSize - marginOut
                    slices.add(
                        AxisSlice(
                            index = 0,
                            srcStart = srcStart,
                            dstStart = dstOffset,
                            validStart = 0,
                            validLen = validLen,
                            hasPrevOverlap = false,
                            keepNextOverlap = true,
                        )
                    )
                } else if (!isLast) {
                    val dstStart = dstOffset + k * strideOut + marginOut
                    val validLen = tileOutSize - 2 * marginOut
                    slices.add(
                        AxisSlice(
                            index = k,
                            srcStart = srcStart,
                            dstStart = dstStart,
                            validStart = marginOut,
                            validLen = validLen,
                            hasPrevOverlap = true,
                            keepNextOverlap = true,
                        )
                    )
                } else {
                    // Outer right/bottom edge uses full remaining output up to outLen without
                    // wasting outer margin; guaranteed validLen > 1.5 * overlapOut > overlapOut.
                    val localDstStart = k * strideOut + marginOut
                    val validLen = outLen - localDstStart
                    check(validLen > overlapOut) {
                        "Invariant violated: final slice validLen=$validLen <= overlapOut=$overlapOut"
                    }
                    slices.add(
                        AxisSlice(
                            index = k,
                            srcStart = srcStart,
                            dstStart = dstOffset + localDstStart,
                            validStart = marginOut,
                            validLen = validLen,
                            hasPrevOverlap = true,
                            keepNextOverlap = false,
                        )
                    )
                    break
                }
                k++
            }
            return slices
        }
    }
}
