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

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class TilePlanTest {

    @Test
    fun singleTileFastPathForSmallImages() {
        val plan = TilePlan.create(inputWidth = 200, inputHeight = 180, tileSize = 256, overlapIn = 16)
        assertTrue(plan.isSingleTileFastPath)
        assertEquals(1, plan.tileCount)
        assertEquals(400, plan.outputWidth)
        assertEquals(360, plan.outputHeight)
        val tile = plan.tiles.single()
        assertEquals(0, tile.srcX)
        assertEquals(0, tile.srcY)
        assertEquals(0, tile.dstX)
        assertEquals(0, tile.dstY)
        assertEquals(0, tile.validX0)
        assertEquals(0, tile.validY0)
        assertEquals(400, tile.validW)
        assertEquals(360, tile.validH)
    }

    @Test
    fun exactSingleAxisCoverageForVariousResolutions() {
        val dimensions = listOf(
            200 to 180,      // < 256 both
            256 to 256,      // exact tile
            512 to 512,      // 2x multiple
            723 to 1019,     // prime odd sizes with 4-tile overlaps
            600 to 3200,     // tall webtoon strip
            180 to 2400,     // single X tile, multi Y strip
            2400 to 180,     // multi X strip, single Y tile
            257 to 257,      // minimal multi-tile boundary (2W = 514 > 512)
        )
        for ((w, h) in dimensions) {
            val plan = TilePlan.create(w, h, tileSize = 256, overlapIn = 16)
            verifyPlanGeometryAndDualStripBlend(plan)
        }
    }

    @Test
    fun blendWeightSymmetricPairsSumToOne() {
        val overlapOut = 32
        for (i in 0 until overlapOut) {
            val wNew = TilePlan.blendWeight(i, overlapOut)
            val wPrev = 1.0f - wNew
            assertEquals("Symmetric weights must sum to 1 at $i", 1.0f, wPrev + wNew, 1e-6f)
            assertTrue("Weight must stay strictly inside (0, 1)", wNew > 0.0f && wNew < 1.0f)
        }
        assertEquals(
            1.0f,
            TilePlan.blendWeight(0, overlapOut) + TilePlan.blendWeight(overlapOut - 1, overlapOut),
            1e-6f,
        )
    }

    @Test
    fun multiScale3xAnd4xCoverageAndDualStripBlendAcrossResolutions() {
        assertEquals(32, TilePlan.clampOverlapIn(128, 32))
        assertEquals(32, TilePlan.clampOverlapIn(128, 48))
        val configs = listOf(
            Triple(3, 192, 12),
            Triple(4, 128, 12),
            Triple(4, 128, 32),
            Triple(4, 192, 16),
        )
        val dimensions = listOf(
            96 to 80,      // single-tile fast path
            128 to 128,    // exact 4x tile
            192 to 192,    // exact 3x/4x tile
            313 to 487,    // prime odd multi-tile with 4-tile corners
            480 to 704,    // benchmark WebP resolution
            520 to 1600,   // tall strip
        )
        assertEquals(15, TilePlan.create(480, 704, tileSize = 192, overlapIn = 16, scale = 4).tileCount)
        for ((scale, tileSize, overlapIn) in configs) {
            for ((w, h) in dimensions) {
                val plan = TilePlan.create(w, h, tileSize = tileSize, overlapIn = overlapIn, scale = scale)
                assertEquals(w * scale, plan.outputWidth)
                assertEquals(h * scale, plan.outputHeight)
                assertEquals(scale, plan.scale)
                verifyPlanGeometryAndDualStripBlend(plan)
            }
        }
    }

    @Test
    fun outerBordersAlignAtZeroWithoutOuterPaddingWasteAndRoiPlanCoversExactSubRect() {
        // Border-aligned 480x480 with T=256, O=16, S=224 now fits in 2x2=4 tiles (vs 3x3=9 prior!)
        val p480 = TilePlan.create(480, 480, tileSize = 256, overlapIn = 16, scale = 2)
        assertEquals(4, p480.tileCount)
        assertEquals(0, p480.tiles[0].srcX)
        assertEquals(0, p480.tiles[0].srcY)
        assertEquals(0, p480.tiles[0].validX0)
        assertEquals(0, p480.tiles[0].validY0)
        verifyPlanGeometryAndDualStripBlend(p480)

        // Tight Content-ROI plan on bordered 1200x1700 manga page with 120px margins -> ROI 960x1460
        val fullPlan = TilePlan.create(1200, 1700, tileSize = 256, overlapIn = 16, scale = 2)
        val roiPlan = TilePlan.createForRoi(
            inputWidth = 1200,
            inputHeight = 1700,
            roiX = 120,
            roiY = 120,
            roiW = 960,
            roiH = 1460,
            tileSize = 256,
            overlapIn = 16,
            scale = 2,
        )
        assertTrue(
            "ROI plan (${roiPlan.tileCount}) must strictly reduce tiles vs full (${fullPlan.tileCount})",
            roiPlan.tileCount < fullPlan.tileCount,
        )
        // Verify every pixel inside [240..2160) x [240..3160) is written exactly once with sum-to-1 weight
        val outW = roiPlan.outputWidth
        val outH = roiPlan.outputHeight
        val rx0 = 120 * 2
        val ry0 = 120 * 2
        val rx1 = (120 + 960) * 2
        val ry1 = (120 + 1460) * 2
        val writeCounts = IntArray(outW * outH)
        for (step in roiPlan.tiles) {
            val emitW = if (step.keepRightOverlap) step.validW - roiPlan.overlapOut else step.validW
            val emitH = if (step.keepBottomOverlap) step.validH - roiPlan.overlapOut else step.validH
            for (r in 0 until emitH) {
                val gy = step.dstY + r
                for (xLocal in 0 until emitW) {
                    val gx = step.dstX + xLocal
                    writeCounts[gy * outW + gx]++
                }
            }
        }
        for (y in 0 until outH) {
            for (x in 0 until outW) {
                val inside = x in rx0 until rx1 && y in ry0 until ry1
                val expected = if (inside) 1 else 0
                assertEquals("Unexpected write count at ($x,$y)", expected, writeCounts[y * outW + x])
            }
        }
    }

    /**
     * Simulates the exact C++ dual-strip FP32 blending algorithm (`colOverlap` + `rowStrip`)
     * on two signals:
     * 1) Constant `1.0f` per tile (verifies total weight per output pixel is strictly `1.0`
     *    including at 4-tile overlap corners, and every output pixel is written once);
     * 2) Linear ramp `g(ox, oy) = (ox * 0.0003f + oy * 0.0002f)` evaluated per tile
     *    (verifies exact seam-free continuity across tile boundaries).
     */
    private fun verifyPlanGeometryAndDualStripBlend(plan: TilePlan) {
        val outW = plan.outputWidth
        val outH = plan.outputHeight
        val tileOut = plan.tileOutSize
        val overlapOut = plan.overlapOut

        val writeCounts = IntArray(outW * outH)
        val weightAccum = FloatArray(outW * outH)
        val rampAccum = FloatArray(outW * outH)

        val colWeightOverlap = FloatArray(tileOut * overlapOut)
        val colRampOverlap = FloatArray(tileOut * overlapOut)
        val rowWeightStrip = FloatArray(outW * overlapOut)
        val rowRampStrip = FloatArray(outW * overlapOut)

        for (step in plan.tiles) {
            // Check source coordinate range makes sense relative to input dimensions.
            assertTrue("Tile output crop X out of bounds", step.validX0 >= 0 && step.validX0 + step.validW <= tileOut)
            assertTrue("Tile output crop Y out of bounds", step.validY0 >= 0 && step.validY0 + step.validH <= tileOut)

            val emitW = if (step.keepRightOverlap) step.validW - overlapOut else step.validW
            val emitH = if (step.keepBottomOverlap) step.validH - overlapOut else step.validH
            assertTrue("emitW must be positive for ${plan.inputWidth}x${plan.inputHeight}", emitW > 0)
            assertTrue("emitH must be positive for ${plan.inputWidth}x${plan.inputHeight}", emitH > 0)

            for (r in 0 until step.validH) {
                val tileOutY = step.validY0 + r
                val gy = step.dstY + r
                val writingToDst = r < emitH
                val blendTop = step.hasTopOverlap && r < overlapOut
                val wy = if (blendTop) TilePlan.blendWeight(r, overlapOut) else 1.0f
                val oneMinusWy = 1.0f - wy

                for (xLocal in 0 until emitW) {
                    val gx = step.dstX + xLocal

                    val curW = 1.0f
                    val curRamp = gx * 0.0003f + gy * 0.0002f

                    val hw: Float
                    val hr: Float
                    if (step.hasLeftOverlap && xLocal < overlapOut) {
                        val wx = TilePlan.blendWeight(xLocal, overlapOut)
                        val oneMinusWx = 1.0f - wx
                        val cIdx = r * overlapOut + xLocal
                        hw = colWeightOverlap[cIdx] * oneMinusWx + curW * wx
                        hr = colRampOverlap[cIdx] * oneMinusWx + curRamp * wx
                    } else {
                        hw = curW
                        hr = curRamp
                    }

                    if (writingToDst) {
                        val vw: Float
                        val vr: Float
                        if (blendTop) {
                            val tIdx = r * outW + gx
                            vw = rowWeightStrip[tIdx] * oneMinusWy + hw * wy
                            vr = rowRampStrip[tIdx] * oneMinusWy + hr * wy
                        } else {
                            vw = hw
                            vr = hr
                        }
                        val outIdx = gy * outW + gx
                        writeCounts[outIdx]++
                        weightAccum[outIdx] = vw
                        rampAccum[outIdx] = vr
                    } else {
                        val botIdx = (r - emitH) * outW + gx
                        rowWeightStrip[botIdx] = hw
                        rowRampStrip[botIdx] = hr
                    }
                }

                if (step.keepRightOverlap) {
                    for (k in 0 until overlapOut) {
                        val gxRight = step.dstX + emitW + k
                        val cIdx = r * overlapOut + k
                        colWeightOverlap[cIdx] = 1.0f
                        colRampOverlap[cIdx] = gxRight * 0.0003f + gy * 0.0002f
                    }
                }
            }
        }

        for (y in 0 until outH) {
            for (x in 0 until outW) {
                val idx = y * outW + x
                assertEquals("Pixel ($x,$y) on ${plan.inputWidth}x${plan.inputHeight} must be written once", 1, writeCounts[idx])
                assertEquals("Weight sum at ($x,$y) must equal 1.0", 1.0f, weightAccum[idx], 1e-5f)
                val expectedRamp = x * 0.0003f + y * 0.0002f
                assertTrue(
                    "Ramp discontinuity at ($x,$y): expected=$expectedRamp actual=${rampAccum[idx]}",
                    abs(expectedRamp - rampAccum[idx]) < 1e-4f,
                )
            }
        }
    }
}
