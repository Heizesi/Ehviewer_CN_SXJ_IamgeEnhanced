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

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Color
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.ConscryptMode
import kotlin.math.abs

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class BlockMotionCompensationTest {

    @Test
    fun localForegroundTranslationOnStaticBackgroundWarpsCleanlyAndShrinksNpuWork() {
        val w = 640
        val h = 640
        // Smooth low-contrast background so foreground shear seams only mark actual occlusion border if high-contrast,
        // while foreground itself is a rich textured 288x288 character sprite shifting by (+8, -6).
        val bgPx = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            Color.rgb(40 + (x % 8), 50 + (y % 8), 65)
        }

        fun renderSprite(dst: IntArray, ox: Int, oy: Int, addEyeBlink: Boolean) {
            val sw = 288
            val sh = 288
            for (ly in 0 until sh) {
                for (lx in 0 until sw) {
                    val r = 60 + ((lx * 37 + ly * 19) % 140)
                    val g = 55 + ((lx * 23 + ly * 53) % 140)
                    val b = 70 + ((lx * 41 + ly * 29) % 140)
                    dst[(oy + ly) * w + (ox + lx)] = Color.rgb(r, g, b)
                }
            }
            if (addEyeBlink) {
                for (ly in 96 until 116) {
                    for (lx in 112 until 136) {
                        dst[(oy + ly) * w + (ox + lx)] = Color.rgb(250, 30, 80)
                    }
                }
            }
        }

        val frame0 = bgPx.copyOf().also { renderSprite(it, ox = 160, oy = 176, addEyeBlink = false) }
        // Shift sprite by (+16, 0) aligned to 16px grid + localized 24x20 eye blink inside sprite!
        val frame1 = bgPx.copyOf().also { renderSprite(it, ox = 176, oy = 176, addEyeBlink = true) }

        val bmp0 = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply { setPixels(frame0, 0, w, 0, 0, w, h) }
        val bmp1 = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply { setPixels(frame1, 0, w, 0, 0, w, h) }
        val tilePlan = TilePlan.create(w, h, 256, 16, scale = 2)
        assertEquals(9, tilePlan.tileCount)

        ReferenceFrameRing.create(w, h, 2).use { ring ->
            val s0 = ring.acquireTargetForFullKeyframe()
            TemporalFrameAnalyzer.copyOrShiftBitmap(bmp0, s0.anchorSrc, 0, 0)
            // Populate synthetic 2x high-res reference
            val out0 = IntArray((w * 2) * (h * 2)) { idx ->
                val sx = (idx % (w * 2)) / 2
                val sy = (idx / (w * 2)) / 2
                frame0[sy * w + sx]
            }
            s0.refOut.setPixels(out0, 0, w * 2, 0, 0, w * 2, h * 2)
            s0.signature = TemporalFrameAnalyzer.computeSignature(bmp0)
            s0.populated = true
            ring.markLastEmitted(0)

            // Verify zero-motion diff touches almost all interior tiles (>= 4 tiles) and global GME stays (0,0)
            val zeroDiff = TemporalFrameAnalyzer.analyzeDiff(bmp1, s0.anchorSrc, AnimHeader.FORMAT_WEBP, 0, 0, 16)
            val naiveGrid = TemporalFrameAnalyzer.computeDirtyGridTiles(tilePlan, zeroDiff, 2, true)
            assertTrue("Naive zero-motion dirty tiles should be >= 4, got ${naiveGrid.dirtyCount}", naiveGrid.dirtyCount >= 4)

            val plan = TemporalFrameAnalyzer.planFrame(
                curSrc = bmp1,
                curSignature = TemporalFrameAnalyzer.computeSignature(bmp1),
                ring = ring,
                format = AnimHeader.FORMAT_WEBP,
                tilePlan = tilePlan,
                allowCoalesce = true,
                enableGmeAndRoi = true,
            )
            val bm = plan.blockMotion
            assertTrue("Expected BMC plan with non-null blockMotion, got $plan", bm != null)
            assertTrue("Expected >= 100 warped 16x16 macroblocks, got ${bm!!.nonZeroWarpCount}", bm.nonZeroWarpCount >= 100)

            // Residual dirty blocks (shear border + eye blink) should be dramatically smaller than naiveGrid
            val plannedTiles = when (plan) {
                is FrameExecutionPlan.BlockMotionWarpOnly -> 0
                is FrameExecutionPlan.SingleTileRoi -> 1
                is FrameExecutionPlan.DualSlidingRoi -> 2
                is FrameExecutionPlan.MultiTileRoiAtlas -> 1
                is FrameExecutionPlan.PartialGridTiles -> plan.dirtyTileCount
                else -> 9
            }
            assertTrue(
                "BMC must reduce NPU tiles below naive ${naiveGrid.dirtyCount} (got $plannedTiles via $plan)",
                plannedTiles < naiveGrid.dirtyCount,
            )

            // Verify encoderDirtyRect covers the warped foreground span [176*2 .. (176+288)*2]
            val encW = when (plan) {
                is FrameExecutionPlan.BlockMotionWarpOnly -> plan.encoderDirtyW
                is FrameExecutionPlan.SingleTileRoi -> plan.roi.encoderDirtyW
                is FrameExecutionPlan.DualSlidingRoi -> plan.encoderDirtyW
                is FrameExecutionPlan.MultiTileRoiAtlas -> plan.encoderDirtyW
                is FrameExecutionPlan.PartialGridTiles -> plan.encoderDirtyW
                else -> 0
            }
            assertTrue("Union encoderDirtyW must cover warped foreground (>= 576px), got $encW", encW >= 576)
        }

        bmp0.recycle()
        bmp1.recycle()
    }

    @Test
    fun lockstepAnchorShiftPreventsGenerationDriftAndEnforcesPeriodicWarpAgeCap() {
        val w = 256
        val h = 256
        val tilePlan = TilePlan.create(w, h, 96, 8, scale = 2)
        val baseBg = IntArray(w * h) { Color.rgb(30, 30, 35) }

        fun makeFrame(step: Int, subThresholdDrift: Int): Bitmap {
            val px = baseBg.copyOf()
            val ox = 32 + step * 4
            val oy = 64
            for (ly in 0 until 96) {
                for (lx in 0 until 96) {
                    val baseR = (80 + ((lx * 31 + ly * 17) % 100) + subThresholdDrift).coerceIn(0, 255)
                    val baseG = (70 + ((lx * 13 + ly * 43) % 100)).coerceIn(0, 255)
                    val baseB = (90 + ((lx * 29 + ly * 23) % 100)).coerceIn(0, 255)
                    px[(oy + ly) * w + (ox + lx)] = Color.rgb(baseR, baseG, baseB)
                }
            }
            return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
                setPixels(px, 0, w, 0, 0, w, h)
            }
        }

        ReferenceFrameRing.create(w, h, 2).use { ring ->
            val f0 = makeFrame(step = 0, subThresholdDrift = 0)
            val s0 = ring.acquireTargetForFullKeyframe()
            TemporalFrameAnalyzer.copyOrShiftBitmap(f0, s0.anchorSrc, 0, 0)
            val out0 = IntArray((w * 2) * (h * 2)) { idx ->
                val sx = (idx % (w * 2)) / 2
                val sy = (idx / (w * 2)) / 2
                f0.getPixel(sx, sy)
            }
            s0.refOut.setPixels(out0, 0, w * 2, 0, 0, w * 2, h * 2)
            s0.signature = TemporalFrameAnalyzer.computeSignature(f0)
            s0.populated = true
            ring.markLastEmitted(s0.index)
            f0.recycle()

            var forcedRefreshSeen = false
            for (step in 1..14) {
                // Inject +1/frame drift: without lockstep anchor shift this would silently drift +14 gray levels;
                // WITH lockstep anchor shift, anchorSrc keeps exact original colors until diff >= threshold or age == 12!
                val fk = makeFrame(step = step, subThresholdDrift = step)
                val plan = TemporalFrameAnalyzer.planFrame(
                    curSrc = fk,
                    curSignature = TemporalFrameAnalyzer.computeSignature(fk),
                    ring = ring,
                    format = AnimHeader.FORMAT_WEBP,
                    tilePlan = tilePlan,
                    allowCoalesce = true,
                    enableGmeAndRoi = true,
                )
                val bm = plan.blockMotion
                val slot = if (plan is FrameExecutionPlan.FullKeyframe && !plan.isMasked) {
                    ring.acquireTargetForFullKeyframe()
                } else if (bm != null) {
                    ring.acquireTargetFromBlockMotion(plan.refSlotIndex, bm)
                } else {
                    ring.acquireTargetFromReference(plan.refSlotIndex, plan.dx, plan.dy)
                }

                if (plan !is FrameExecutionPlan.BlockMotionWarpOnly) {
                    forcedRefreshSeen = true
                    // Simulate NPU refresh on residual / full dirty blocks
                    val d = when (plan) {
                        is FrameExecutionPlan.SingleTileRoi -> plan.diff
                        is FrameExecutionPlan.DualSlidingRoi -> plan.diff
                        is FrameExecutionPlan.MultiTileRoiAtlas -> plan.diff
                        is FrameExecutionPlan.PartialGridTiles -> plan.diff
                        is FrameExecutionPlan.FullKeyframe -> plan.diff
                        else -> null
                    }
                    if (d != null) {
                        TemporalFrameAnalyzer.updateAnchorDirtyBlocks(fk, slot.anchorSrc, d, slot.warpChainAge)
                    } else {
                        TemporalFrameAnalyzer.copyOrShiftBitmap(fk, slot.anchorSrc, 0, 0)
                    }
                }
                slot.signature = TemporalFrameAnalyzer.computeSignature(fk)
                slot.populated = true
                ring.markLastEmitted(slot.index)

                // Verify interior sprite pixel in anchorSrc NEVER drifts more than 3 gray levels from curSrc!
                val sampleX = 32 + step * 4 + 48
                val sampleY = 64 + 48
                val curRed = Color.red(fk.getPixel(sampleX, sampleY))
                val ancRed = Color.red(slot.anchorSrc.getPixel(sampleX, sampleY))
                assertTrue(
                    "Anchor drift exceeded bound at step=$step (cur=$curRed, anchor=$ancRed)",
                    abs(curRed - ancRed) <= 3,
                )
                fk.recycle()
            }
            assertTrue("Cumulative +1/frame drift or MAX_WARP_CHAIN_AGE must trigger NPU refresh", forcedRefreshSeen)
        }
    }
}
