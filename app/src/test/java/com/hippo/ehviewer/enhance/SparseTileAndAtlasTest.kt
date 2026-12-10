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
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class SparseTileAndAtlasTest {

    @Test
    fun complexityClassifierSeparatesSolidSmoothAndProtectsScreentonesAndFaintLines() {
        val t = 128
        val solidRgb = FloatArray(3)

        // 1. Manga paper with +-1 JPEG mosquito noise (253..255) -> TILE_MODE_SOLID
        val noisyPaper = Bitmap.createBitmap(t, t, Bitmap.Config.ARGB_8888)
        for (y in 0 until t) {
            for (x in 0 until t) {
                val v = 255 - ((x * 7 + y * 13) % 3) // 253, 254, 255 -> range = 2
                noisyPaper.setPixel(x, y, Color.rgb(v, v, v))
            }
        }
        assertEquals(
            NativeTileBridge.TILE_MODE_SOLID,
            KotlinTileBlender.classifyTileWindow(noisyPaper, 0, 0, t, false, solidRgb),
        )
        assertTrue(solidRgb[0] > 0.99f)
        noisyPaper.recycle()

        // 2. Smooth cel-shaded sky gradient (delta ~0.4/px, maxGrad <= 2, zero sharp edges) -> TILE_MODE_SMOOTH
        val skyGrad = Bitmap.createBitmap(t, t, Bitmap.Config.ARGB_8888)
        for (y in 0 until t) {
            for (x in 0 until t) {
                val r = 120 + (y * 40) / t
                val g = 160 + (y * 45) / t
                val b = 215 + (x * 30) / t
                skyGrad.setPixel(x, y, Color.rgb(r, g, b))
            }
        }
        assertEquals(
            NativeTileBridge.TILE_MODE_SMOOTH,
            KotlinTileBlender.classifyTileWindow(skyGrad, 0, 0, t, false, solidRgb),
        )
        val synth = KotlinTileBlender.synthesizeBypassTileNchw(
            skyGrad, 0, 0, t, t * 2, NativeTileBridge.TILE_MODE_SMOOTH, null,
        )
        // Center pixel of synthesized 2x gradient must closely match continuous midpoint
        val midIdx = t * (t * 2) + t
        val midR255 = synth[midIdx] * 255f
        assertTrue("Expected smooth bicubic midR ~140, got $midR255", abs(midR255 - 140f) <= 2.0f)
        skyGrad.recycle()

        // 3. Faint manga screentone halftone dots (240 paper with 228 dots every 4px, diff=12 > 6) -> MUST be NEURAL!
        val screentone = Bitmap.createBitmap(t, t, Bitmap.Config.ARGB_8888)
        screentone.eraseColor(Color.rgb(240, 240, 240))
        for (y in 4 until t - 4 step 4) {
            for (x in 4 until t - 4 step 4) {
                screentone.setPixel(x, y, Color.rgb(228, 228, 228))
            }
        }
        assertEquals(
            "Manga screentone dots must never be misclassified as SMOOTH",
            NativeTileBridge.TILE_MODE_NEURAL,
            KotlinTileBlender.classifyTileWindow(screentone, 0, 0, t, false, solidRgb),
        )
        screentone.recycle()

        // 4. Single faint pencil sketch line (245 paper with single 236 stroke, diff=9 > 6) -> MUST be NEURAL!
        val faintSketch = Bitmap.createBitmap(t, t, Bitmap.Config.ARGB_8888)
        faintSketch.eraseColor(Color.rgb(245, 245, 245))
        for (x in 16 until t - 16) {
            faintSketch.setPixel(x, t / 2, Color.rgb(236, 236, 236))
        }
        assertEquals(
            "Single faint sketch stroke must trigger NEURAL",
            NativeTileBridge.TILE_MODE_NEURAL,
            KotlinTileBlender.classifyTileWindow(faintSketch, 0, 0, t, false, solidRgb),
        )
        faintSketch.recycle()
    }

    @Test
    fun solidAndSmoothBypassBlendSeamlesslyWithNeuralTilesOnMangaPage() {
        val srcW = 384
        val srcH = 256
        val tileSize = 192
        val overlap = 16
        val scale = 2
        val src = Bitmap.createBitmap(srcW, srcH, Bitmap.Config.ARGB_8888)
        // Left half: pure white speech-bubble / margin (255); Right half: white transitioning into ink strokes at x >= 240
        src.eraseColor(Color.rgb(255, 255, 255))
        for (y in 40 until 216) {
            for (x in 248 until 340 step 8) {
                src.setPixel(x, y, Color.rgb(20, 20, 20))
            }
        }

        val tp = TilePlan.create(srcW, srcH, tileSize, overlap, scale = scale)
        assertTrue(tp.tileCount >= 4)
        val dstBypass = Bitmap.createBitmap(tp.outputWidth, tp.outputHeight, Bitmap.Config.ARGB_8888)
        val dstFull = Bitmap.createBitmap(tp.outputWidth, tp.outputHeight, Bitmap.Config.ARGB_8888)
        val buf = ByteBuffer.allocateDirect(tileSize * tileSize * 3 * 4).order(ByteOrder.nativeOrder())

        fun toyNeural(sx: Int, sy: Int): FloatArray {
            KotlinTileBlender.extractTileToNchwFloat(src, buf, sx, sy, tileSize)
            val inPlane = tileSize * tileSize
            val inF = FloatArray(inPlane * 3)
            buf.position(0)
            buf.asFloatBuffer().get(inF)
            val outSize = tileSize * scale
            val outPlane = outSize * outSize
            val outF = FloatArray(outPlane * 3)
            for (c in 0 until 3) {
                val inOff = c * inPlane
                val outOff = c * outPlane
                for (y in 0 until tileSize) {
                    for (x in 0 until tileSize) {
                        val v = inF[inOff + y * tileSize + x]
                        for (dy in 0 until scale) {
                            for (dx in 0 until scale) {
                                outF[outOff + (y * scale + dy) * outSize + (x * scale + dx)] = v
                            }
                        }
                    }
                }
            }
            return outF
        }

        var neuralCalls = 0
        var solidBypassed = 0
        KotlinTileBlender.blendFullGrid(tp, src, dstBypass) { sx, sy ->
            val rgb = FloatArray(3)
            val mode = KotlinTileBlender.classifyTileWindow(src, sx, sy, tileSize, false, rgb)
            if (mode == NativeTileBridge.TILE_MODE_SOLID || mode == NativeTileBridge.TILE_MODE_SMOOTH) {
                solidBypassed++
                KotlinTileBlender.synthesizeBypassTileNchw(src, sx, sy, tileSize, tp.tileOutSize, mode, rgb)
            } else {
                neuralCalls++
                toyNeural(sx, sy)
            }
        }
        KotlinTileBlender.blendFullGrid(tp, src, dstFull) { sx, sy -> toyNeural(sx, sy) }

        assertTrue("Expected left margin tiles to bypass NPU (solidBypassed=$solidBypassed)", solidBypassed >= 2)
        assertTrue("Expected ink-stroke tiles to run NPU (neuralCalls=$neuralCalls)", neuralCalls >= 2)

        // Verify zero visible seam across tile overlap band x in [320, 448]
        var maxSeamDiff = 0
        for (y in 0 until tp.outputHeight) {
            for (x in 0 until tp.outputWidth) {
                val p1 = dstBypass.getPixel(x, y)
                val p2 = dstFull.getPixel(x, y)
                val diff = maxOf(
                    abs(Color.red(p1) - Color.red(p2)),
                    maxOf(abs(Color.green(p1) - Color.green(p2)), abs(Color.blue(p1) - Color.blue(p2))),
                )
                if (diff > maxSeamDiff) maxSeamDiff = diff
            }
        }
        assertEquals("SOLID <-> NEURAL overlap seam must have 0 error", 0, maxSeamDiff)

        src.recycle()
        dstBypass.recycle()
        dstFull.recycle()
    }

    @Test
    fun multiDisjointDirtyClustersPackIntoSingleAtlasCallWithoutCrossQuadrantBleed() {
        val w = 640
        val h = 640
        val basePx = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            Color.rgb((x * 131 + y * 43) and 0xFF, (x * 67 + y * 157) and 0xFF, (x * 97 + y * 211) and 0xFF)
        }
        val modPx = basePx.copyOf()
        // Disjoint cluster 1: blinking eye at top-left (48..72, 56..72)
        for (y in 56 until 72) {
            for (x in 48 until 72) {
                modPx[y * w + x] = Color.rgb(250, 40, 60)
            }
        }
        // Disjoint cluster 2: moving mouth at bottom-right (520..544, 512..536) — >460px away!
        for (y in 512 until 536) {
            for (x in 520 until 544) {
                modPx[y * w + x] = Color.rgb(30, 220, 180)
            }
        }
        // Disjoint cluster 3: hand twitch at top-right (512..528, 64..80)
        for (y in 64 until 80) {
            for (x in 512 until 528) {
                modPx[y * w + x] = Color.rgb(240, 210, 20)
            }
        }

        val baseBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(basePx, 0, w, 0, 0, w, h)
        }
        val modBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(modPx, 0, w, 0, 0, w, h)
        }
        val fullRefOut = Bitmap.createBitmap(w * 2, h * 2, Bitmap.Config.ARGB_8888)

        val spec = EnhanceModelSpec(
            id = "test_2x",
            displayName = "Test 2x",
            displayNameZh = "测试 2x",
            description = "",
            descriptionZh = "",
            source = ModelSource.BUILTIN,
            assetPath = null,
            localFile = File("dummy.onnx"),
            architecture = "SRVGGNetCompact",
            scale = 2,
            tileSize = 256,
            overlap = 16,
            sizeBytes = 1024L,
            sha256 = "00",
        )
        val tilePlan = TilePlan.create(w, h, 256, 16, scale = 2)
        val calls = AtomicInteger(0)
        val upscaler = object : PageUpscaler {
            override fun upscale(
                srcBitmap: Bitmap,
                spec: EnhanceModelSpec,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
                targetScale: Int,
            ): UpscaleOutcome {
                val out = Bitmap.createBitmap(srcBitmap.width * targetScale, srcBitmap.height * targetScale, Bitmap.Config.ARGB_8888)
                return upscaleInto(srcBitmap, out, FrameExecutionPlan.FullKeyframe(), spec, perfMode, isCancelled, onFirstCompileNotice, targetScale)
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
                val ts = spec.tileSize
                val tos = ts * targetScale
                val buf = ByteBuffer.allocateDirect(ts * ts * 3 * 4).order(ByteOrder.nativeOrder())
                fun filter3x3(inF: FloatArray): FloatArray {
                    calls.incrementAndGet()
                    val inPlane = ts * ts
                    val outPlane = tos * tos
                    val outF = FloatArray(outPlane * 3)
                    for (c in 0 until 3) {
                        val inOff = c * inPlane
                        val outOff = c * outPlane
                        for (y in 0 until ts) {
                            val ym = (y - 1).coerceAtLeast(0)
                            val yp = (y + 1).coerceAtMost(ts - 1)
                            for (x in 0 until ts) {
                                val xm = (x - 1).coerceAtLeast(0)
                                val xp = (x + 1).coerceAtMost(ts - 1)
                                val center = inF[inOff + y * ts + x]
                                val avg = (inF[inOff + ym * ts + x] + inF[inOff + yp * ts + x] + inF[inOff + y * ts + xm] + inF[inOff + y * ts + xp]) * 0.25f
                                val v = (center * 1.2f - avg * 0.2f).coerceIn(0f, 1f)
                                for (dy in 0 until targetScale) {
                                    for (dx in 0 until targetScale) {
                                        outF[outOff + (y * targetScale + dy) * tos + (x * targetScale + dx)] = v
                                    }
                                }
                            }
                        }
                    }
                    return outF
                }
                val wm = plan.writeMask
                return when (plan) {
                    is FrameExecutionPlan.FullKeyframe -> {
                        var n = 0
                        KotlinTileBlender.blendFullGrid(tilePlan, srcBitmap, dstBitmap, wm) { sx, sy ->
                            n++
                            KotlinTileBlender.extractTileToNchwFloat(srcBitmap, buf, sx, sy, ts)
                            val arr = FloatArray(ts * ts * 3)
                            buf.position(0)
                            buf.asFloatBuffer().get(arr)
                            filter3x3(arr)
                        }
                        UpscaleOutcome.Success(dstBitmap, EnhanceBackend.ORT_CPU, 1L, n, spec.id, targetScale)
                    }
                    is FrameExecutionPlan.MultiTileRoiAtlas -> {
                        KotlinTileBlender.extractAtlasPatchesToNchwFloat(srcBitmap, buf, ts, plan.patches)
                        val arr = FloatArray(ts * ts * 3)
                        buf.position(0)
                        buf.asFloatBuffer().get(arr)
                        val outF = filter3x3(arr)
                        for (p in plan.patches) {
                            KotlinTileBlender.blendRoi(p.roi, ts, outF, srcBitmap, dstBitmap, targetScale, spec.overlap, wm)
                        }
                        UpscaleOutcome.Success(dstBitmap, EnhanceBackend.ORT_CPU, 1L, 1, spec.id, targetScale)
                    }
                    else -> error("Unexpected plan $plan")
                }
            }

            override fun releaseSession() = Unit
            override fun close() = Unit
        }

        ReferenceFrameRing.create(w, h, 2).use { ring ->
            val s0 = ring.acquireTargetForFullKeyframe()
            upscaler.upscaleInto(baseBmp, s0.refOut, FrameExecutionPlan.FullKeyframe(), spec, "burst", { false }, null, 2)
            TemporalFrameAnalyzer.copyOrShiftBitmap(baseBmp, s0.anchorSrc, 0, 0)
            s0.signature = TemporalFrameAnalyzer.computeSignature(baseBmp)
            s0.populated = true
            ring.markLastEmitted(0)

            val plan = TemporalFrameAnalyzer.planFrame(
                curSrc = modBmp,
                curSignature = TemporalFrameAnalyzer.computeSignature(modBmp),
                ring = ring,
                format = AnimHeader.FORMAT_WEBP,
                tilePlan = tilePlan,
                allowCoalesce = true,
                enableGmeAndRoi = true,
            )
            assertTrue("Expected MultiTileRoiAtlas for 3 far-apart clusters, got $plan", plan is FrameExecutionPlan.MultiTileRoiAtlas)
            val atlas = plan as FrameExecutionPlan.MultiTileRoiAtlas
            assertEquals(3, atlas.patches.size)

            val s1 = ring.acquireTargetFromReference(0, 0, 0)
            calls.set(0)
            val res = upscaler.upscaleInto(modBmp, s1.refOut, atlas, spec, "burst", { false }, null, 2)
            assertTrue(res is UpscaleOutcome.Success)
            assertEquals("3 far-apart clusters must execute in strictly 1 Atlas NPU call", 1, calls.get())

            upscaler.upscaleInto(modBmp, fullRefOut, FrameExecutionPlan.FullKeyframe(), spec, "burst", { false }, null, 2)
            // Check all 3 modified cores match full-frame SR closely (zero cross-quadrant contamination)
            for ((cx0, cy0) in listOf(48 to 56, 520 to 512, 512 to 64)) {
                var maxDiff = 0
                for (y in (cy0 * 2) until ((cy0 + 16) * 2)) {
                    for (x in (cx0 * 2) until ((cx0 + 16) * 2)) {
                        val pA = s1.refOut.getPixel(x, y)
                        val pF = fullRefOut.getPixel(x, y)
                        maxDiff = maxOf(
                            maxDiff,
                            maxOf(abs(Color.red(pA) - Color.red(pF)), maxOf(abs(Color.green(pA) - Color.green(pF)), abs(Color.blue(pA) - Color.blue(pF)))),
                        )
                    }
                }
                assertTrue("Atlas cluster at ($cx0,$cy0) must match full-frame SR (maxDiff=$maxDiff)", maxDiff <= 2)
            }
            // Center untouched pixel (320*2, 320*2) must remain bit-exact to base frame
            assertEquals(s0.refOut.getPixel(640, 640), s1.refOut.getPixel(640, 640))
        }

        baseBmp.recycle()
        modBmp.recycle()
        fullRefOut.recycle()
    }

    @Test
    fun tightContentRoiDetectsNoisyMangaMarginsSolidPagesAndFillsOuterBands() {
        // 1. Bordered 400x500 manga page with 60px noisy white margin (253..255) around ink panel
        val bordered = Bitmap.createBitmap(400, 500, Bitmap.Config.ARGB_8888)
        for (y in 0 until 500) {
            for (x in 0 until 400) {
                val v = 254 + ((x + y) % 2) // 254..255 within +-2 tolerance
                bordered.setPixel(x, y, Color.rgb(v, v, v))
            }
        }
        for (y in 80 until 420) {
            for (x in 70 until 330) {
                bordered.setPixel(x, y, Color.rgb(20, 20, 20))
            }
        }
        val roi = NativeTileBridge.detectTightContentRoi(bordered, minMarginPx = 16)
        assertTrue("Expected partial ROI hit on bordered manga page", roi != null && roi.status == 1)
        assertEquals(62, roi!!.roiX0) // 70 - 8 safety pad
        assertEquals(72, roi.roiY0)   // 80 - 8 safety pad
        assertEquals(338, roi.roiX1)  // 330 + 8 safety pad
        assertEquals(428, roi.roiY1)  // 420 + 8 safety pad
        assertTrue(roi.bgR >= 253)
        bordered.recycle()

        // Verify fillSolidMargins paints exact outer bands and leaves interior untouched
        val dst = Bitmap.createBitmap(800, 1000, Bitmap.Config.ARGB_8888)
        dst.eraseColor(Color.rgb(10, 20, 30))
        assertTrue(NativeTileBridge.fillSolidMargins(dst, 124, 144, 676, 856, 255, 255, 255, 255))
        assertEquals(Color.rgb(255, 255, 255), dst.getPixel(0, 0))
        assertEquals(Color.rgb(255, 255, 255), dst.getPixel(799, 999))
        assertEquals(Color.rgb(10, 20, 30), dst.getPixel(400, 500))
        dst.recycle()

        // 2. 100% solid white blank separator page -> status 2 (zero NPU tiles!)
        val blank = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888)
        blank.eraseColor(Color.rgb(255, 255, 255))
        val blankRoi = NativeTileBridge.detectTightContentRoi(blank, minMarginPx = 16)
        assertTrue("Expected solid page status=2", blankRoi != null && blankRoi.status == 2)
        blank.recycle()
    }
}
