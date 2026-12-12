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
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.ConscryptMode
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class TemporalAnimatedUpscalerTest {

    @After
    fun clearHook() {
        NativeAnimBridge.testGifDecoderHook = null
    }

    @Test
    fun bayerDither2x2CoalescesWhileEyeGlintAndSmoothBlushTriggerInference() {
        val w = 32
        val h = 32
        val base = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            Color.rgb((120 + x) and 0xFF, (140 + y) and 0xFF, 160)
        }
        // Apply 2x2 zero-mean Bayer jitter (+-6) on top of base for GIF
        val dithered = base.copyOf()
        val bayer = intArrayOf(6, -6, -6, 6)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val c = base[y * w + x]
                val d = bayer[((y and 1) shl 1) or (x and 1)]
                dithered[y * w + x] = Color.rgb(
                    (Color.red(c) + d).coerceIn(0, 255),
                    (Color.green(c) + d).coerceIn(0, 255),
                    (Color.blue(c) + d).coerceIn(0, 255),
                )
            }
        }

        val glint = base.copyOf()
        for (dy in 0 until 3) {
            for (dx in 0 until 3) {
                val y = 10 + dy
                val x = 10 + dx
                val c = base[y * w + x]
                glint[y * w + x] = Color.rgb(
                    (Color.red(c) + 40).coerceAtMost(255),
                    (Color.green(c) + 40).coerceAtMost(255),
                    (Color.blue(c) + 40).coerceAtMost(255),
                )
            }
        }

        val blush = base.copyOf()
        for (y in 16 until 24) {
            for (x in 16 until 24) {
                val c = base[y * w + x]
                blush[y * w + x] = Color.rgb(
                    (Color.red(c) + 6).coerceAtMost(255),
                    Color.green(c),
                    Color.blue(c),
                )
            }
        }

        val baseBmp = bitmapFromArgb(w, h, base)
        val ditherBmp = bitmapFromArgb(w, h, dithered)
        val glintBmp = bitmapFromArgb(w, h, glint)
        val blushBmp = bitmapFromArgb(w, h, blush)
        try {
            val diffDitherGif = TemporalFrameAnalyzer.analyzeDiff(
                curBitmap = ditherBmp,
                refBitmap = baseBmp,
                format = AnimHeader.FORMAT_GIF,
                dx = 0,
                dy = 0,
                rfMargin = 16,
            )
            assertTrue("2x2 Bayer +-6 dither on GIF must coalesce", diffDitherGif.isIdentical)

            val diffGlintGif = TemporalFrameAnalyzer.analyzeDiff(
                curBitmap = glintBmp,
                refBitmap = baseBmp,
                format = AnimHeader.FORMAT_GIF,
                dx = 0,
                dy = 0,
                rfMargin = 16,
            )
            assertFalse("3x3 +40 eye glint must trigger inference", diffGlintGif.isIdentical)

            val diffBlushGif = TemporalFrameAnalyzer.analyzeDiff(
                curBitmap = blushBmp,
                refBitmap = baseBmp,
                format = AnimHeader.FORMAT_GIF,
                dx = 0,
                dy = 0,
                rfMargin = 16,
            )
            assertFalse("Smooth +6 Red blush patch across 8x8 block must trigger", diffBlushGif.isIdentical)
        } finally {
            baseBmp.recycle()
            ditherBmp.recycle()
            glintBmp.recycle()
            blushBmp.recycle()
        }
    }

    @Test
    fun slowCumulativeFadeUpdatesAnchorWithoutUnboundedDrift() {
        val w = 32
        val h = 32
        val anchor = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        anchor.eraseColor(Color.rgb(100, 100, 100))
        try {
            var updates = 0
            for (frame in 1..10) {
                val curVal = 100 + frame * 2
                val cur = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                cur.eraseColor(Color.rgb(curVal, curVal, curVal))
                try {
                    val diff = TemporalFrameAnalyzer.analyzeDiff(
                        curBitmap = cur,
                        refBitmap = anchor,
                        format = AnimHeader.FORMAT_GIF,
                        dx = 0,
                        dy = 0,
                        rfMargin = 16,
                    )
                    if (!diff.isIdentical) {
                        TemporalFrameAnalyzer.updateAnchorDirtyBlocks(cur, anchor, diff)
                        updates++
                    }
                    val anchorPx = Color.red(anchor.getPixel(0, 0))
                    assertTrue(
                        "Anchor drift exceeded 4 at frame=$frame (cur=$curVal, anchor=$anchorPx)",
                        abs(curVal - anchorPx) <= 4,
                    )
                } finally {
                    cur.recycle()
                }
            }
            assertTrue("Slow +2/frame fade must periodically update anchor ($updates)", updates >= 4)
        } finally {
            anchor.recycle()
        }
    }

    @Test
    fun pingPongSequenceHitsReferenceFrameRingWithZeroNpuCallsOnRecurringPoses() {
        val w = 640
        val h = 640
        assertEquals(4, ReferenceFrameRing.computeMaxSlots(w, h))
        assertEquals(1, ReferenceFrameRing.computeMaxSlots(1280, 1280))

        // Small localized 24x24 patch often ties 64-bit frame signatures across poses; multi-slot
        // ring evaluation must still catch every recurring pose across A -> B -> C -> B -> A -> B -> C -> A.
        val poseA = makePatternPixels(w, h, patchX = 240, patchY = 240, patchColor = Color.RED, patchSize = 24)
        val poseB = makePatternPixels(w, h, patchX = 240, patchY = 240, patchColor = Color.GREEN, patchSize = 24)
        val poseC = makePatternPixels(w, h, patchX = 240, patchY = 240, patchColor = Color.BLUE, patchSize = 24)

        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(w, h, 8, loopCount = 0, format = AnimHeader.FORMAT_GIF) to listOf(
                JvmDecodedFrame(poseA, 100),
                JvmDecodedFrame(poseB, 100),
                JvmDecodedFrame(poseC, 100),
                JvmDecodedFrame(poseB, 100),
                JvmDecodedFrame(poseA, 100),
                JvmDecodedFrame(poseB, 100),
                JvmDecodedFrame(poseC, 100),
                JvmDecodedFrame(poseA, 100),
            )
        }

        val fakeUpscaler = FakeTilePageUpscaler()
        val outcome = AnimatedPageUpscaler.upscale(
            sourceBytes = buildGifHeader(w, h, 8),
            defaultModelId = "animevideo_v3_x2",
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { fw, fh, fc, _ ->
                ImageSizeGuard.evaluate(
                    EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
                    fw,
                    fh,
                    true,
                    false,
                    frameCount = fc,
                )
            },
            upscaleFrameSync = { _, _ -> error("Should use tileUpscaler") },
            isCancelled = { false },
            tileUpscaler = fakeUpscaler,
            modelSpec = dummyModelSpec(),
        )

        assertTrue("Expected Success but got $outcome", outcome is AnimatedUpscaleOutcome.Success)
        val ok = outcome as AnimatedUpscaleOutcome.Success
        assertEquals(8, ok.encodedFrames)
        assertEquals("All 5 recurring poses across tied signatures must hit reference ring", 5, ok.reusedRefFrames)
        assertEquals("A=9 tiles, B=1 ROI tile, C=1 ROI tile, then 0*5 => 11 tiles vs 72 naive", 11, ok.inferredTiles)
        assertEquals(72, ok.baselineTiles)
    }

    @Test
    fun localizedMotionAcrossFourTileSeamUsesSingleTileRoiAndMatchesFullBlendSmoothly() {
        val w = 640
        val h = 640
        val base = makePatternPixels(w, h, patchX = -1, patchY = -1, patchColor = 0)
        // 80x80 patch straddling (256, 256) intersection (touches all 4 static tiles if grid-based!)
        val modified = makePatternPixels(w, h, patchX = 216, patchY = 216, patchColor = Color.rgb(240, 90, 40), patchSize = 80)

        val ring = ReferenceFrameRing.create(w, h)
        val upscaler = FakeTilePageUpscaler()
        val spec = dummyModelSpec()
        val tilePlan = TilePlan.create(w, h, 256, 16)
        assertEquals(9, tilePlan.tileCount)

        val baseBmp = bitmapFromArgb(w, h, base)
        val modBmp = bitmapFromArgb(w, h, modified)
        val fullRefOut = Bitmap.createBitmap(w * 2, h * 2, Bitmap.Config.ARGB_8888)
        ring.use {
            val slot0 = ring.acquireTargetForFullKeyframe()
            val kf = upscaler.upscaleInto(baseBmp, slot0.refOut, FrameExecutionPlan.FullKeyframe(), spec, "burst", { false })
            assertTrue(kf is UpscaleOutcome.Success)
            TemporalFrameAnalyzer.copyOrShiftBitmap(baseBmp, slot0.anchorSrc, 0, 0)
            slot0.signature = TemporalFrameAnalyzer.computeSignature(baseBmp)
            slot0.populated = true
            ring.markLastEmitted(0)

            val modSig = TemporalFrameAnalyzer.computeSignature(modBmp)
            val plan = TemporalFrameAnalyzer.planFrame(
                curSrc = modBmp,
                curSignature = modSig,
                ring = ring,
                format = AnimHeader.FORMAT_WEBP,
                tilePlan = tilePlan,
                allowCoalesce = true,
                enableGmeAndRoi = true,
            )
            assertTrue("Expected SingleTileRoi across (256,256) seam but got $plan", plan is FrameExecutionPlan.SingleTileRoi)

            val slot1 = ring.acquireTargetFromReference(0, 0, 0)
            upscaler.calls.set(0)
            val roiRes = upscaler.upscaleInto(modBmp, slot1.refOut, plan, spec, "burst", { false })
            assertTrue(roiRes is UpscaleOutcome.Success)
            assertEquals("ROI fast-path must execute strictly 1 tile", 1, (roiRes as UpscaleOutcome.Success).tileCount)
            assertEquals(1, upscaler.calls.get())

            // Compare core and seam transition against full-frame inference on modified frame
            upscaler.upscaleInto(modBmp, fullRefOut, FrameExecutionPlan.FullKeyframe(), spec, "burst", { false })

            var maxInteriorDiff = 0
            for (y in (216 * 2) until (296 * 2)) {
                for (x in (216 * 2) until (296 * 2)) {
                    maxInteriorDiff = maxOf(maxInteriorDiff, maxChannelDiff(slot1.refOut.getPixel(x, y), fullRefOut.getPixel(x, y)))
                }
            }
            assertTrue("ROI core must match full-frame (diff=$maxInteriorDiff)", maxInteriorDiff <= 2)

            // Static far corner must be bit-exact to frame 0 (untouched)
            assertEquals(slot0.refOut.getPixel(1200, 1200), slot1.refOut.getPixel(1200, 1200))
        }
        baseBmp.recycle()
        modBmp.recycle()
        fullRefOut.recycle()
    }

    @Test
    fun partialGridPartitionOfUnityMatchesFullBlendOnLShapeAndCheckerboard() {
        val w = 640
        val h = 640
        val tilePlan = TilePlan.create(w, h, 256, 16)
        assertEquals(9, tilePlan.tileCount)
        val px = makePatternPixels(w, h, patchX = -1, patchY = -1, patchColor = 0)
        val srcBmp = bitmapFromArgb(w, h, px)
        val fullBmp = Bitmap.createBitmap(w * 2, h * 2, Bitmap.Config.ARGB_8888)
        val lShapeBmp = Bitmap.createBitmap(w * 2, h * 2, Bitmap.Config.ARGB_8888)
        val checkerBmp = Bitmap.createBitmap(w * 2, h * 2, Bitmap.Config.ARGB_8888)
        val spec = dummyModelSpec()
        val upscaler = FakeTilePageUpscaler()

        try {
            upscaler.upscaleInto(srcBmp, fullBmp, FrameExecutionPlan.FullKeyframe(), spec, "burst", { false })
            // Initialize base partial buffers with identical fullBmp, then re-infer L-shape & checkerboard
            // subsets of dirty tiles (identical input -> blended partial output must agree smoothly with fullBmp!).
            TemporalFrameAnalyzer.copyOrShiftBitmap(fullBmp, lShapeBmp, 0, 0)
            TemporalFrameAnalyzer.copyOrShiftBitmap(fullBmp, checkerBmp, 0, 0)

            val lMask = booleanArrayOf(
                true, false, false,
                true, false, false,
                true, true, true,
            )
            val emptyDiff = TemporalDiffResult(80, 80, 6400, 0, ByteArray(6400), 0, 0, 0, 0)
            upscaler.calls.set(0)
            upscaler.upscaleInto(
                srcBmp,
                lShapeBmp,
                FrameExecutionPlan.PartialGridTiles(0, 0, 0, tilePlan, lMask, 5, emptyDiff, 0, 0, w * 2, h * 2),
                spec,
                "burst",
                { false },
            )
            assertEquals(5, upscaler.calls.get())

            val cMask = booleanArrayOf(
                true, false, true,
                false, true, false,
                true, false, true,
            )
            upscaler.calls.set(0)
            upscaler.upscaleInto(
                srcBmp,
                checkerBmp,
                FrameExecutionPlan.PartialGridTiles(0, 0, 0, tilePlan, cMask, 5, emptyDiff, 0, 0, w * 2, h * 2),
                spec,
                "burst",
                { false },
            )
            assertEquals(5, upscaler.calls.get())

            var maxLDiff = 0
            var maxCheckerDiff = 0
            for (y in 0 until h * 2 step 3) {
                for (x in 0 until w * 2 step 3) {
                    val fPx = fullBmp.getPixel(x, y)
                    maxLDiff = maxOf(maxLDiff, maxChannelDiff(fPx, lShapeBmp.getPixel(x, y)))
                    maxCheckerDiff = maxOf(maxCheckerDiff, maxChannelDiff(fPx, checkerBmp.getPixel(x, y)))
                }
            }
            assertTrue("L-shape Partition-of-Unity max diff=$maxLDiff", maxLDiff <= 1)
            assertTrue("Checkerboard Partition-of-Unity max diff=$maxCheckerDiff", maxCheckerDiff <= 1)
        } finally {
            srcBmp.recycle()
            fullBmp.recycle()
            lShapeBmp.recycle()
            checkerBmp.recycle()
        }
    }

    @Test
    fun globalMotionEstimationCompensatesVerticalPanAndReducesTiles() {
        val w = 512
        val h = 640
        fun sampleWorldColor(wx: Int, wy: Int): Int {
            val r = ((wx * 13 + wy * 7) and 0x7F) + 40 + (if ((wx / 24 + wy / 24) % 2 == 0) 35 else 0)
            val g = ((wx * 5 + wy * 19) and 0x7F) + 30
            val b = ((wx * 11 + wy * 3) and 0x7F) + 50
            return Color.rgb(r.coerceIn(0, 255), g.coerceIn(0, 255), b.coerceIn(0, 255))
        }

        val frame0 = IntArray(w * h) { idx ->
            sampleWorldColor(idx % w, idx / w)
        }
        // Content pans UP by 4 px (dx=0, dy=-4 -> world coord shifts +4 in y)
        val frame1 = IntArray(w * h) { idx ->
            sampleWorldColor(idx % w, (idx / w) + 4)
        }
        val frame2 = IntArray(w * h) { idx ->
            sampleWorldColor(idx % w, (idx / w) + 8)
        }

        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(w, h, 3, loopCount = 0, format = AnimHeader.FORMAT_WEBP) to listOf(
                JvmDecodedFrame(frame0, 100),
                JvmDecodedFrame(frame1, 100),
                JvmDecodedFrame(frame2, 100),
            )
        }

        val upscaler = FakeTilePageUpscaler()
        val outcome = AnimatedPageUpscaler.upscale(
            sourceBytes = buildGifHeader(w, h, 3),
            defaultModelId = "animevideo_v3_x2",
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { fw, fh, fc, _ ->
                ImageSizeGuard.evaluate(
                    EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
                    fw,
                    fh,
                    true,
                    false,
                    frameCount = fc,
                )
            },
            upscaleFrameSync = { _, _ -> error("Unused") },
            isCancelled = { false },
            tileUpscaler = upscaler,
            modelSpec = dummyModelSpec(),
        )

        assertTrue("Expected Success but got $outcome", outcome is AnimatedUpscaleOutcome.Success)
        val ok = outcome as AnimatedUpscaleOutcome.Success
        assertEquals(2, ok.motionCompensatedFrames)
        assertTrue(
            "GME must reduce inferred tiles below baseline (${ok.inferredTiles} vs ${ok.baselineTiles})",
            ok.inferredTiles < ok.baselineTiles,
        )
    }

    @Test
    fun alphaSilhouetteChangeTriggersUpdateAndMidStreamCancelStopsCleanly() {
        val w = 32
        val h = 32
        val alpha0 = IntArray(w * h) { Color.TRANSPARENT }
        val alpha1 = IntArray(w * h) { Color.TRANSPARENT }
        alpha1[12 * w + 12] = Color.argb(255, 255, 0, 0)

        val b0 = bitmapFromArgb(w, h, alpha0)
        val b1 = bitmapFromArgb(w, h, alpha1)
        try {
            val diff = TemporalFrameAnalyzer.analyzeDiff(b1, b0, AnimHeader.FORMAT_GIF, 0, 0, 16)
            assertFalse("Alpha change 0->255 must never be skipped", diff.isIdentical)
        } finally {
            b0.recycle()
            b1.recycle()
        }

        val pxA = makePatternPixels(256, 256, -1, -1, 0)
        val pxB = makePatternPixels(256, 256, 80, 80, Color.MAGENTA)
        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(256, 256, 3, loopCount = 0, format = AnimHeader.FORMAT_GIF) to listOf(
                JvmDecodedFrame(pxA, 100),
                JvmDecodedFrame(pxB, 100),
                JvmDecodedFrame(pxA, 100),
            )
        }

        val cancelFlag = AtomicBoolean(false)
        val upscaler = FakeTilePageUpscaler(onTileDone = { cancelFlag.set(true) })
        val cancelledOutcome = AnimatedPageUpscaler.upscale(
            sourceBytes = buildGifHeader(256, 256, 3),
            defaultModelId = "animevideo_v3_x2",
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { fw, fh, fc, _ ->
                ImageSizeGuard.evaluate(
                    EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
                    fw,
                    fh,
                    true,
                    false,
                    frameCount = fc,
                )
            },
            upscaleFrameSync = { _, _ -> error("Unused") },
            isCancelled = { cancelFlag.get() },
            tileUpscaler = upscaler,
            modelSpec = dummyModelSpec(),
        )
        assertTrue(cancelledOutcome is AnimatedUpscaleOutcome.Cancelled)
        assertEquals(1, upscaler.calls.get())
    }

    @Test
    fun temporalPipelineSupports3xMultiScaleGmeRoiAndPartialGrid() {
        val w = 320
        val h = 320
        val base = makePatternPixels(w, h, patchX = -1, patchY = -1, patchColor = 0)
        // Patch straddling (192, 192) seam for 3x tileSize=192 -> triggers SingleTileRoi at 3x!
        val modRoi = makePatternPixels(w, h, patchX = 160, patchY = 160, patchColor = Color.rgb(30, 210, 120), patchSize = 64)
        // Shifted version for GME + partial grid check
        val shifted = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            base[y.coerceIn(0, h - 1) * w + ((x + 4).coerceAtMost(w - 1))]
        }

        val spec3x = dummyModelSpec().copy(
            id = "realesr_animevideov3_x3",
            familyId = "animevideo_v3",
            scale = 3,
            tileSize = 192,
            overlap = 12,
        )

        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(w, h, 4, loopCount = 0, format = AnimHeader.FORMAT_GIF) to listOf(
                JvmDecodedFrame(base, 100),
                JvmDecodedFrame(modRoi, 100),
                JvmDecodedFrame(shifted, 100),
                JvmDecodedFrame(base, 100),
            )
        }

        val upscaler = FakeTilePageUpscaler()
        val outcome = AnimatedPageUpscaler.upscale(
            sourceBytes = buildGifHeader(w, h, 4),
            defaultModelId = "realesr_animevideov3_x3",
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { fw, fh, fc, _ ->
                ImageSizeGuard.evaluate(
                    EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_3X),
                    fw,
                    fh,
                    animated = true,
                    wasDownsampled = false,
                    frameCount = fc,
                )
            },
            upscaleFrameSync = { _, _ -> error("Should use tileUpscaler") },
            isCancelled = { false },
            tileUpscaler = upscaler,
            modelSpec = spec3x,
            targetScale = 3,
        )

        assertTrue("Expected Success at 3x but got $outcome", outcome is AnimatedUpscaleOutcome.Success)
        val ok = outcome as AnimatedUpscaleOutcome.Success
        assertEquals(960, ok.width)
        assertEquals(960, ok.height)
        assertEquals(3, ok.scale)
        assertEquals(4, ok.encodedFrames)
        assertEquals("Recurring pose A on frame 3 should hit reference ring", 1, ok.reusedRefFrames)
        assertTrue("Expected ROI fast-path on frame 1 (${ok.roiFrames})", ok.roiFrames >= 1)
        assertTrue(
            "3x temporal reuse must save tiles (${ok.inferredTiles} vs ${ok.baselineTiles})",
            ok.inferredTiles < ok.baselineTiles,
        )

        // Direct 3x SingleTileRoi + PartialGridTiles sanity check
        val ring = ReferenceFrameRing.create(w, h, scale = 3)
        val baseBmp = bitmapFromArgb(w, h, base)
        val roiBmp = bitmapFromArgb(w, h, modRoi)
        val full3x = Bitmap.createBitmap(w * 3, h * 3, Bitmap.Config.ARGB_8888)
        ring.use {
            val slot0 = ring.acquireTargetForFullKeyframe()
            upscaler.upscaleInto(baseBmp, slot0.refOut, FrameExecutionPlan.FullKeyframe(), spec3x, "burst", { false }, targetScale = 3)
            TemporalFrameAnalyzer.copyOrShiftBitmap(baseBmp, slot0.anchorSrc, 0, 0)
            slot0.signature = TemporalFrameAnalyzer.computeSignature(baseBmp)
            slot0.populated = true
            ring.markLastEmitted(0)

            val plan = TemporalFrameAnalyzer.planFrame(
                curSrc = roiBmp,
                curSignature = TemporalFrameAnalyzer.computeSignature(roiBmp),
                ring = ring,
                format = AnimHeader.FORMAT_WEBP,
                tilePlan = TilePlan.create(w, h, 192, 12, scale = 3),
                allowCoalesce = true,
                enableGmeAndRoi = true,
            )
            assertTrue("Expected SingleTileRoi at 3x but got $plan", plan is FrameExecutionPlan.SingleTileRoi)
            val slot1 = ring.acquireTargetFromReference(0, 0, 0)
            upscaler.upscaleInto(roiBmp, slot1.refOut, plan, spec3x, "burst", { false }, targetScale = 3)
            upscaler.upscaleInto(roiBmp, full3x, FrameExecutionPlan.FullKeyframe(), spec3x, "burst", { false }, targetScale = 3)

            var maxInteriorDiff = 0
            for (y in (160 * 3) until (224 * 3)) {
                for (x in (160 * 3) until (224 * 3)) {
                    maxInteriorDiff = maxOf(maxInteriorDiff, maxChannelDiff(slot1.refOut.getPixel(x, y), full3x.getPixel(x, y)))
                }
            }
            assertTrue("3x ROI interior must match full-frame (diff=$maxInteriorDiff)", maxInteriorDiff <= 2)
        }
        baseBmp.recycle()
        roiBmp.recycle()
        full3x.recycle()
    }

    @Test
    fun writeMaskPreservesStaticBackgroundBitExactAndSceneCutFallsBackUnmasked() {
        assertEquals(2, TemporalFrameAnalyzer.resolveMaskDilationBlocks("compact"))
        assertEquals(2, TemporalFrameAnalyzer.resolveMaskDilationBlocks("srvgg"))
        assertEquals(3, TemporalFrameAnalyzer.resolveMaskDilationBlocks("rrdb"))
        assertEquals(3, TemporalFrameAnalyzer.resolveMaskDilationBlocks("cugan"))

        val w = 256
        val h = 256
        val base = makePatternPixels(w, h, patchX = -1, patchY = -1, patchColor = 0)
        // Small dirty patch in single-tile 256x256 image -> all 1 grid tiles dirty => masked FullKeyframe!
        val subMotion = makePatternPixels(w, h, patchX = 16, patchY = 16, patchColor = Color.rgb(220, 40, 40), patchSize = 24)
        // Scene cut (>70% blocks changed) => unmasked FullKeyframe!
        val sceneCut = IntArray(w * h) { idx -> base[idx] xor 0x007F7F7F }

        val spec = dummyModelSpec()
        val upscaler = FakeTilePageUpscaler()
        val ring = ReferenceFrameRing.create(w, h, scale = 2)
        val tilePlan = TilePlan.create(w, h, 256, 16, scale = 2)
        val baseBmp = bitmapFromArgb(w, h, base)
        val subBmp = bitmapFromArgb(w, h, subMotion)
        val cutBmp = bitmapFromArgb(w, h, sceneCut)
        try {
            ring.use {
                val slot0 = ring.acquireTargetForFullKeyframe()
                upscaler.upscaleInto(baseBmp, slot0.refOut, FrameExecutionPlan.FullKeyframe(), spec, "burst", { false }, targetScale = 2)
                // Inject distinctive marker in static bottom-right corner to verify zero write-back outside mask
                slot0.refOut.setPixel(490, 490, Color.rgb(12, 234, 56))
                TemporalFrameAnalyzer.copyOrShiftBitmap(baseBmp, slot0.anchorSrc, 0, 0)
                slot0.signature = TemporalFrameAnalyzer.computeSignature(baseBmp)
                slot0.populated = true
                ring.markLastEmitted(0)

                val planMasked = TemporalFrameAnalyzer.planFrame(
                    curSrc = subBmp,
                    curSignature = TemporalFrameAnalyzer.computeSignature(subBmp),
                    ring = ring,
                    format = AnimHeader.FORMAT_WEBP,
                    tilePlan = tilePlan,
                    allowCoalesce = true,
                    enableGmeAndRoi = true,
                    maskDilationBlocks = 2,
                )
                assertTrue("Expected masked FullKeyframe on single-tile image, got $planMasked", planMasked is FrameExecutionPlan.FullKeyframe)
                val kfMasked = planMasked as FrameExecutionPlan.FullKeyframe
                assertTrue("Sub-70% FullKeyframe must carry WriteMask", kfMasked.isMasked)
                assertEquals(0, kfMasked.encoderDirtyX % 16)
                assertEquals(0, kfMasked.encoderDirtyY % 16)
                assertEquals(0, kfMasked.encoderDirtyW % 16)
                assertEquals(0, kfMasked.encoderDirtyH % 16)
                assertTrue(kfMasked.encoderDirtyW < w * 2)

                val slot1 = ring.acquireTargetFromReference(kfMasked.refSlotIndex, 0, 0)
                upscaler.upscaleInto(subBmp, slot1.refOut, kfMasked, spec, "burst", { false }, targetScale = 2)
                assertEquals(
                    "Static pixel outside dilated writeMask must remain bit-exact",
                    Color.rgb(12, 234, 56),
                    slot1.refOut.getPixel(490, 490),
                )

                val planCut = TemporalFrameAnalyzer.planFrame(
                    curSrc = cutBmp,
                    curSignature = TemporalFrameAnalyzer.computeSignature(cutBmp),
                    ring = ring,
                    format = AnimHeader.FORMAT_WEBP,
                    tilePlan = tilePlan,
                    allowCoalesce = true,
                    enableGmeAndRoi = true,
                    maskDilationBlocks = 2,
                )
                assertTrue(planCut is FrameExecutionPlan.FullKeyframe)
                assertFalse("Scene cut (>=70% dirty) must NOT mask write-back", (planCut as FrameExecutionPlan.FullKeyframe).isMasked)
            }
        } finally {
            baseBmp.recycle()
            subBmp.recycle()
            cutBmp.recycle()
        }
    }

    @Test
    fun twoPass2xCascadeUsesTemporalRoiPartialGridAndReferenceRingAt4x() {
        val w = 320
        val h = 320
        val poseA = makePatternPixels(w, h, patchX = -1, patchY = -1, patchColor = 0)
        // Small 24x24 patch straddling virtual 128x128 seam at (128, 128) -> SingleTileRoi (2 tiles)!
        val poseB = makePatternPixels(w, h, patchX = 116, patchY = 116, patchColor = Color.rgb(250, 60, 60), patchSize = 24)
        // Top-left 24x24 patch only -> PartialGridTiles!
        val poseC = makePatternPixels(w, h, patchX = 8, patchY = 8, patchColor = Color.rgb(40, 220, 90), patchSize = 24)

        val spec2x = dummyModelSpec().copy(
            id = "animejanai_hd_v3_ultracompact_x2",
            familyId = "animejanai_ultracompact",
            architecture = "compact",
            scale = 2,
            tileSize = 256,
            overlap = 32,
        )

        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(w, h, 4, loopCount = 0, format = AnimHeader.FORMAT_WEBP) to listOf(
                JvmDecodedFrame(poseA, 80),
                JvmDecodedFrame(poseB, 80),
                JvmDecodedFrame(poseC, 80),
                JvmDecodedFrame(poseA, 80),
            )
        }

        val upscaler = FakeTilePageUpscaler()
        val outcome = AnimatedPageUpscaler.upscale(
            sourceBytes = buildGifHeader(w, h, 4),
            defaultModelId = spec2x.id,
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { fw, fh, fc, _ ->
                ImageSizeGuard.evaluate(
                    EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_4X),
                    fw,
                    fh,
                    animated = true,
                    wasDownsampled = false,
                    frameCount = fc,
                )
            },
            upscaleFrameSync = { _, _ -> error("Should use tileUpscaler.upscalePlanInto") },
            isCancelled = { false },
            tileUpscaler = upscaler,
            modelSpec = spec2x,
            targetScale = 4,
            executionPlanResolver = { s -> ModelExecutionPlan.TwoPass2x(spec2x, s) },
        )

        assertTrue("Expected TwoPass 4x Success but got $outcome", outcome is AnimatedUpscaleOutcome.Success)
        val ok = outcome as AnimatedUpscaleOutcome.Success
        assertEquals(1280, ok.width)
        assertEquals(1280, ok.height)
        assertEquals(4, ok.scale)
        assertEquals(4, ok.encodedFrames)
        assertEquals("Recurring pose A must hit reference ring on TwoPass2x", 1, ok.reusedRefFrames)
        assertEquals("Seam patch on pose B must take 2-tile TwoPass ROI path", 1, ok.roiFrames)
        assertEquals("Corner patch on pose C must take TwoPass PartialGridTiles path", 1, ok.partialTileFrames)
        assertTrue(
            "TwoPass temporal reuse must cut tile count drastically (${ok.inferredTiles} vs ${ok.baselineTiles})",
            ok.inferredTiles * 2 < ok.baselineTiles,
        )

        val expectedV4 = "v4|g_anim|p=0|m=${spec2x.familyId}|s=4"
        assertEquals(expectedV4, EnhanceDiskCache.entryKey("g_anim", 0, spec2x.familyId, 4))
    }

    private fun dummyModelSpec(): EnhanceModelSpec = EnhanceModelSpec(
        id = "animevideo_v3_x2",
        displayName = "AnimeVideo v3",
        displayNameZh = "AnimeVideo v3",
        description = "test",
        descriptionZh = "test",
        source = ModelSource.BUILTIN,
        assetPath = null,
        localFile = File("dummy.onnx"),
        architecture = "srvgg",
        scale = 2,
        tileSize = 256,
        overlap = 16,
    )

    private fun bitmapFromArgb(w: Int, h: Int, px: IntArray): Bitmap {
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.setPixels(px, 0, w, 0, 0, w, h)
        return bmp
    }

    private fun maxChannelDiff(a: Int, b: Int): Int {
        return maxOf(
            abs(((a ushr 24) and 0xFF) - ((b ushr 24) and 0xFF)),
            abs(((a ushr 16) and 0xFF) - ((b ushr 16) and 0xFF)),
            abs(((a ushr 8) and 0xFF) - ((b ushr 8) and 0xFF)),
            abs((a and 0xFF) - (b and 0xFF)),
        )
    }

    private fun makePatternPixels(
        w: Int,
        h: Int,
        patchX: Int,
        patchY: Int,
        patchColor: Int,
        patchSize: Int = 64,
    ): IntArray {
        return IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            if (patchX >= 0 && x in patchX until (patchX + patchSize) && y in patchY until (patchY + patchSize)) {
                patchColor
            } else {
                val r = (x * 199 + y * 57) and 0xFF
                val g = (x * 73 + y * 139) and 0xFF
                val b = (x * 113 + y * 211) and 0xFF
                Color.rgb(r, g, b)
            }
        }
    }

    private fun buildGifHeader(width: Int, height: Int, frames: Int): ByteArray {
        val out = ByteArrayOutputStream()
        out.write("GIF89a".toByteArray(Charsets.US_ASCII))
        out.write(
            byteArrayOf(
                (width and 0xFF).toByte(),
                ((width shr 8) and 0xFF).toByte(),
                (height and 0xFF).toByte(),
                ((height shr 8) and 0xFF).toByte(),
                0x00,
                0,
                0,
            ),
        )
        repeat(frames) {
            out.write(0x2C)
            out.write(byteArrayOf(0, 0, 0, 0, 1, 0, 1, 0, 0x00))
            out.write(0x02)
            out.write(0x02)
            out.write(byteArrayOf(0x4C, 0x01))
            out.write(0x00)
        }
        out.write(0x3B)
        return out.toByteArray()
    }

    private class FakeTilePageUpscaler(
        private val onTileDone: (() -> Unit)? = null,
    ) : PageUpscaler {
        val calls = AtomicInteger(0)

        override fun upscale(
            srcBitmap: Bitmap,
            spec: EnhanceModelSpec,
            perfMode: String,
            isCancelled: () -> Boolean,
            onFirstCompileNotice: (() -> Unit)?,
            targetScale: Int,
        ): UpscaleOutcome {
            val outScale = targetScale.coerceIn(2, 4)
            val out = Bitmap.createBitmap(srcBitmap.width * outScale, srcBitmap.height * outScale, Bitmap.Config.ARGB_8888)
            return upscaleInto(srcBitmap, out, FrameExecutionPlan.FullKeyframe(), spec, perfMode, isCancelled, onFirstCompileNotice, outScale)
        }

        override fun upscaleInto(
            srcBitmap: Bitmap,
            dstBitmap: Bitmap,
            plan: FrameExecutionPlan,
            spec: EnhanceModelSpec,
            perfMode: String,
            isCancelled: () -> Boolean,
            onFirstCompileNotice: (() -> Unit)?,
            targetScale: Int,
        ): UpscaleOutcome {
            if (isCancelled()) return UpscaleOutcome.Cancelled
            val outScale = targetScale.coerceIn(2, 4)
            val tileSize = spec.tileSize
            val tileOutSize = tileSize * outScale
            val buf = ByteBuffer.allocateDirect(tileSize * tileSize * 3 * 4).order(ByteOrder.nativeOrder())

            fun infer(srcX: Int, srcY: Int): FloatArray {
                calls.incrementAndGet()
                KotlinTileBlender.extractTileToNchwFloat(srcBitmap, buf, srcX, srcY, tileSize)
                val inPlane = tileSize * tileSize
                val inF = FloatArray(inPlane * 3)
                buf.position(0)
                buf.asFloatBuffer().get(inF)

                val outPlane = tileOutSize * tileOutSize
                val outF = FloatArray(outPlane * 3)
                // Local 3x3 sharpening + Nx filter (tests real receptive field border dependency!).
                for (c in 0 until 3) {
                    val inOff = c * inPlane
                    val outOff = c * outPlane
                    for (y in 0 until tileSize) {
                        val ym = (y - 1).coerceAtLeast(0)
                        val yp = (y + 1).coerceAtMost(tileSize - 1)
                        for (x in 0 until tileSize) {
                            val xm = (x - 1).coerceAtLeast(0)
                            val xp = (x + 1).coerceAtMost(tileSize - 1)
                            val center = inF[inOff + y * tileSize + x]
                            val avg = (
                                inF[inOff + ym * tileSize + x] +
                                    inF[inOff + yp * tileSize + x] +
                                    inF[inOff + y * tileSize + xm] +
                                    inF[inOff + y * tileSize + xp]
                                ) * 0.25f
                            val v = (center * 1.2f - avg * 0.2f).coerceIn(0.0f, 1.0f)
                            val oyBase = y * outScale
                            val oxBase = x * outScale
                            for (dy in 0 until outScale) {
                                val rowOff = outOff + (oyBase + dy) * tileOutSize + oxBase
                                for (dx in 0 until outScale) {
                                    outF[rowOff + dx] = v
                                }
                            }
                        }
                    }
                }
                onTileDone?.invoke()
                return outF
            }

            val wm = plan.writeMask
            val tileCount = when (plan) {
                is FrameExecutionPlan.FullKeyframe -> {
                    val tp = TilePlan.create(srcBitmap.width, srcBitmap.height, tileSize, spec.overlap, scale = outScale)
                    var n = 0
                    KotlinTileBlender.blendFullGrid(tp, srcBitmap, dstBitmap, writeMask = wm) { sx, sy ->
                        n++
                        infer(sx, sy)
                    }
                    n
                }

                is FrameExecutionPlan.SingleTileRoi -> {
                    val outF = infer(plan.roi.roiSrcX, plan.roi.roiSrcY)
                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    KotlinTileBlender.blendRoi(
                        plan.roi,
                        tileSize,
                        outF,
                        srcBitmap,
                        dstBitmap,
                        scale = outScale,
                        overlapIn = spec.overlap,
                        writeMask = wm,
                    )
                    1
                }

                is FrameExecutionPlan.DualSlidingRoi -> {
                    for (roi in arrayOf(plan.roi0, plan.roi1)) {
                        val outF = infer(roi.roiSrcX, roi.roiSrcY)
                        if (isCancelled()) return UpscaleOutcome.Cancelled
                        KotlinTileBlender.blendRoi(
                            roi,
                            tileSize,
                            outF,
                            srcBitmap,
                            dstBitmap,
                            scale = outScale,
                            overlapIn = spec.overlap,
                            writeMask = wm,
                        )
                    }
                    2
                }

                is FrameExecutionPlan.MultiTileRoiAtlas -> {
                    calls.incrementAndGet()
                    KotlinTileBlender.extractAtlasPatchesToNchwFloat(srcBitmap, buf, tileSize, plan.patches)
                    val inPlane = tileSize * tileSize
                    val inF = FloatArray(inPlane * 3)
                    buf.position(0)
                    buf.asFloatBuffer().get(inF)
                    val outPlane = tileOutSize * tileOutSize
                    val outF = FloatArray(outPlane * 3)
                    for (c in 0 until 3) {
                        val inOff = c * inPlane
                        val outOff = c * outPlane
                        for (y in 0 until tileSize) {
                            val ym = (y - 1).coerceAtLeast(0)
                            val yp = (y + 1).coerceAtMost(tileSize - 1)
                            for (x in 0 until tileSize) {
                                val xm = (x - 1).coerceAtLeast(0)
                                val xp = (x + 1).coerceAtMost(tileSize - 1)
                                val center = inF[inOff + y * tileSize + x]
                                val avg = (
                                    inF[inOff + ym * tileSize + x] +
                                        inF[inOff + yp * tileSize + x] +
                                        inF[inOff + y * tileSize + xm] +
                                        inF[inOff + y * tileSize + xp]
                                    ) * 0.25f
                                val v = (center * 1.2f - avg * 0.2f).coerceIn(0.0f, 1.0f)
                                val oyBase = y * outScale
                                val oxBase = x * outScale
                                for (dy in 0 until outScale) {
                                    val rowOff = outOff + (oyBase + dy) * tileOutSize + oxBase
                                    for (dx in 0 until outScale) {
                                        outF[rowOff + dx] = v
                                    }
                                }
                            }
                        }
                    }
                    onTileDone?.invoke()
                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    for (patch in plan.patches) {
                        KotlinTileBlender.blendRoi(
                            patch.roi,
                            tileSize,
                            outF,
                            srcBitmap,
                            dstBitmap,
                            scale = outScale,
                            overlapIn = spec.overlap,
                            writeMask = wm,
                        )
                    }
                    1
                }

                is FrameExecutionPlan.PartialGridTiles -> {
                    var n = 0
                    KotlinTileBlender.blendPartialGrid(plan.tilePlan, plan.dirtyTiles, srcBitmap, dstBitmap, writeMask = wm) { sx, sy ->
                        n++
                        infer(sx, sy)
                    }
                    n
                }

                is FrameExecutionPlan.CoalesceWithPrevious,
                is FrameExecutionPlan.ReferenceSlotHit,
                is FrameExecutionPlan.BlockMotionWarpOnly -> 0
            }

            return if (isCancelled()) {
                UpscaleOutcome.Cancelled
            } else {
                UpscaleOutcome.Success(dstBitmap, EnhanceBackend.ORT_CPU, 1L, tileCount, spec.id, outScale)
            }
        }

        override fun upscalePlanInto(
            srcBitmap: Bitmap,
            dstBitmap: Bitmap,
            plan: FrameExecutionPlan,
            execPlan: ModelExecutionPlan,
            perfMode: String,
            isCancelled: () -> Boolean,
            onFirstCompileNotice: (() -> Unit)?,
        ): UpscaleOutcome {
            if (execPlan !is ModelExecutionPlan.TwoPass2x || execPlan.targetScale !in 3..4) {
                return super.upscalePlanInto(srcBitmap, dstBitmap, plan, execPlan, perfMode, isCancelled, onFirstCompileNotice)
            }
            if (plan is FrameExecutionPlan.CoalesceWithPrevious ||
                plan is FrameExecutionPlan.ReferenceSlotHit ||
                plan is FrameExecutionPlan.BlockMotionWarpOnly
            ) {
                return UpscaleOutcome.Success(dstBitmap, EnhanceBackend.ORT_CPU, 0L, 0, execPlan.spec2x.id, execPlan.targetScale)
            }
            val outScale = execPlan.targetScale
            val virtSpec = execPlan.spec2x.copy(
                tileSize = execPlan.spec2x.tileSize / 2,
                overlap = TilePlan.clampOverlapIn(execPlan.spec2x.tileSize / 2, execPlan.spec2x.overlap / 2),
            )
            val pass2Res = upscaleInto(srcBitmap, dstBitmap, plan, virtSpec, perfMode, isCancelled, onFirstCompileNotice, outScale)
            if (pass2Res !is UpscaleOutcome.Success) return pass2Res
            val p1Count = when (plan) {
                is FrameExecutionPlan.SingleTileRoi -> 1
                is FrameExecutionPlan.DualSlidingRoi -> 2
                is FrameExecutionPlan.MultiTileRoiAtlas -> 1
                is FrameExecutionPlan.PartialGridTiles -> 1
                else -> TilePlan.create(srcBitmap.width, srcBitmap.height, execPlan.spec2x.tileSize, execPlan.spec2x.overlap, scale = 2).tileCount
            }
            return pass2Res.copy(tileCount = pass2Res.tileCount + p1Count, modelId = execPlan.spec2x.id)
        }

        override fun releaseSession() = Unit
        override fun close() = Unit
    }
}
