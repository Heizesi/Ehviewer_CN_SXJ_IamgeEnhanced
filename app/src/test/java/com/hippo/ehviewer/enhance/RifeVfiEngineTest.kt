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
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.ConscryptMode
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class RifeVfiEngineTest {

    @Rule
    @JvmField
    val tempFolder = TemporaryFolder()

    @After
    fun clearHook() {
        NativeAnimBridge.testGifDecoderHook = null
    }

    @Test
    fun vfiGatePolicyEnforcesAdaptiveIntervalsPausesSceneCutsAndFlowSanity() {
        // 1) Interval policy: <28ms skip, 28..54ms 2x, 55..110ms 3x, 111..160ms 2x, >160ms pause skip
        assertEquals(1, VfiGatePolicy.resolveSubdivisions(16))
        assertEquals(1, VfiGatePolicy.resolveSubdivisions(27))
        assertEquals(2, VfiGatePolicy.resolveSubdivisions(28))
        assertEquals(2, VfiGatePolicy.resolveSubdivisions(33))
        assertEquals(2, VfiGatePolicy.resolveSubdivisions(42))
        assertEquals(2, VfiGatePolicy.resolveSubdivisions(54))
        assertEquals(3, VfiGatePolicy.resolveSubdivisions(55))
        assertEquals(3, VfiGatePolicy.resolveSubdivisions(83))
        assertEquals(3, VfiGatePolicy.resolveSubdivisions(100))
        assertEquals(3, VfiGatePolicy.resolveSubdivisions(110))
        assertEquals(2, VfiGatePolicy.resolveSubdivisions(111))
        assertEquals(2, VfiGatePolicy.resolveSubdivisions(150))
        assertEquals(2, VfiGatePolicy.resolveSubdivisions(160))
        assertEquals(1, VfiGatePolicy.resolveSubdivisions(161))
        assertEquals(1, VfiGatePolicy.resolveSubdivisions(350))

        // 2) Identical frames must return 1 (no redundant optical flow inference)
        val frameA = drawSpriteFrame(64, 64, spriteX = 12, spriteY = 20)
        val sigA = TemporalFrameAnalyzer.computeSignature(frameA)
        assertEquals(1, VfiGatePolicy.shouldInterpolatePair(frameA, sigA, frameA, sigA, intervalMs = 83))

        // 3) Smooth local sprite motion must be approved with adaptive subdivisions
        val frameB = drawSpriteFrame(64, 64, spriteX = 20, spriteY = 20)
        val sigB = TemporalFrameAnalyzer.computeSignature(frameB)
        assertEquals(3, VfiGatePolicy.shouldInterpolatePair(frameA, sigA, frameB, sigB, intervalMs = 83))
        assertEquals(2, VfiGatePolicy.shouldInterpolatePair(frameA, sigA, frameB, sigB, intervalMs = 42))
        assertEquals(1, VfiGatePolicy.shouldInterpolatePair(frameA, sigA, frameB, sigB, intervalMs = 240))

        // 4) Hard scene cut (completely different full-screen pattern + large pHash Hamming distance) must be rejected
        val cutFrame = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        for (y in 0 until 64) {
            for (x in 0 until 64) {
                val c = if (((x / 8) + (y / 8)) and 1 == 0) Color.YELLOW else Color.MAGENTA
                cutFrame.setPixel(x, y, c)
            }
        }
        val sigCut = TemporalFrameAnalyzer.computeSignature(cutFrame)
        assertEquals(1, VfiGatePolicy.shouldInterpolatePair(frameA, sigA, cutFrame, sigCut, intervalMs = 83))

        // 5) Post-flow sanity gate rejects extreme / NaN global motion
        val safeField = RifeVfiEngine.createConstantFlowField(16, du0 = -0.04f, dv0 = 0.01f, du1 = 0.04f, dv1 = -0.01f)
        assertTrue(VfiGatePolicy.isFlowFieldSafe(safeField))
        val wildField = RifeVfiEngine.createConstantFlowField(16, du0 = -0.35f, dv0 = 0f, du1 = 0.35f, dv1 = 0f)
        assertFalse(VfiGatePolicy.isFlowFieldSafe(wildField))
        val nanField = safeField.copy(meanAbsFlow = Float.NaN)
        assertFalse(VfiGatePolicy.isFlowFieldSafe(nanField))

        frameA.recycle()
        frameB.recycle()
        cutFrame.recycle()
    }

    @Test
    fun fp16ConversionAndHighResBackwardWarpPlaceMovingFeatureAtExactMidpoint() {
        val samples = floatArrayOf(0f, -0.020874f, 0.020874f, 0.5f, -0.5f, 1.0f, -1.0f)
        for (v in samples) {
            val bits = RifeVfiEngine.float32ToFp16Bits(v)
            val rt = RifeVfiEngine.fp16BitsToFloat32(bits)
            assertEquals("FP16 round-trip mismatch for $v", v, rt, 1e-3f)
        }

        // High-res 64x64 pair: bright red 8x8 block moves +16px right (x=16..23 -> x=32..39)
        val outW = 64
        val outH = 64
        val h0 = drawSpriteFrame(outW, outH, spriteX = 16, spriteY = 24, spriteW = 8, spriteH = 8)
        val h1 = drawSpriteFrame(outW, outH, spriteX = 32, spriteY = 24, spriteW = 8, spriteH = 8)
        val dst = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)

        // At t=0.5, backward flow from midpoint x=24..31 to h0 (x=16..23) is -8px (-8/64 = -0.125),
        // and backward flow to h1 (x=32..39) is +8px (+8/64 = +0.125).
        val field = RifeVfiEngine.createConstantFlowField(
            netSize = 32,
            du0 = -8f / outW.toFloat(),
            dv0 = 0f,
            du1 = +8f / outW.toFloat(),
            dv1 = 0f,
            mask = 0.5f,
        )
        assertTrue(RifeVfiEngine.warpBlendBitmaps(h0, h1, field, dst))

        // Midpoint center (27, 27) must be bright red, while original positions (18, 27) and (36, 27) must be dark background!
        val midPixel = dst.getPixel(27, 27)
        val oldLeft = dst.getPixel(18, 27)
        val oldRight = dst.getPixel(36, 27)
        assertTrue("Expected bright red at warped midpoint, got r=${Color.red(midPixel)}", Color.red(midPixel) >= 230)
        assertTrue("Expected no ghosting at old left position, got r=${Color.red(oldLeft)}", Color.red(oldLeft) <= 40)
        assertTrue("Expected no ghosting at old right position, got r=${Color.red(oldRight)}", Color.red(oldRight) <= 40)

        h0.recycle()
        h1.recycle()
        dst.recycle()
    }

    @Test
    fun animatedPageUpscalerSynthesizesVfiFramesSkipsPausesBridgesLoopAndRunsZeroExtraSrInferences() {
        val w = 32
        val h = 32
        val gifHeaderBytes = buildSyntheticGifHeader(w, h, frameCount = 4)

        val f0 = extractPixels(drawSpriteFrame(w, h, spriteX = 4, spriteY = 10, spriteW = 6, spriteH = 6))
        val f1 = extractPixels(drawSpriteFrame(w, h, spriteX = 8, spriteY = 10, spriteW = 6, spriteH = 6))
        val f2 = extractPixels(drawSpriteFrame(w, h, spriteX = 14, spriteY = 10, spriteW = 6, spriteH = 6))
        val f3 = extractPixels(drawSpriteFrame(w, h, spriteX = 8, spriteY = 10, spriteW = 6, spriteH = 6))

        // Delays:
        // Frame 0 -> Frame 1: dt = 40 ms -> 2x (1 VFI frame)
        // Frame 1 -> Frame 2: dt = 90 ms -> 3x (2 VFI frames)
        // Frame 2 -> Frame 3: dt = 220 ms (>160ms pause) -> 1x (0 VFI frames!)
        // Frame 3 -> Frame 0 (loop bridge, loopCount=0): holdDt = 80 ms -> 3x (2 VFI frames!)
        // Total real frames = 4 (note Frame 3 hits ReferenceSlotHit for Frame 1!), total VFI frames = 1 + 2 + 0 + 2 = 5 -> 9 encoded frames!
        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(w, h, 4, loopCount = 0) to listOf(
                JvmDecodedFrame(f0, 40),
                JvmDecodedFrame(f1, 90),
                JvmDecodedFrame(f2, 220),
                JvmDecodedFrame(f3, 80),
            )
        }

        val srCalls = AtomicInteger(0)
        val vfiCalls = AtomicInteger(0)
        val fakeInterpolator = object : FrameInterpolator {
            override fun estimateFlowAndMask(
                prevSrc: Bitmap,
                curSrc: Bitmap,
                timestep: Float,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
            ): VfiFlowMaskField {
                vfiCalls.incrementAndGet()
                return RifeVfiEngine.createConstantFlowField(
                    netSize = 16,
                    du0 = -0.03f * timestep,
                    dv0 = 0f,
                    du1 = 0.03f * (1f - timestep),
                    dv1 = 0f,
                    mask = 1f - timestep,
                )
            }

            override fun close() {}
        }

        val outLoopFile = File(tempFolder.root, "vfi_loop.mp4")
        val loopOutcome = AnimatedPageUpscaler.upscaleToFile(
            outputFile = outLoopFile,
            sourceBytes = gifHeaderBytes,
            defaultModelId = "animejanai_ultracompact",
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { gw, gh, fc, _ ->
                ImageSizeGuard.evaluate(
                    config = EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X, frameInterpolation = true),
                    width = gw,
                    height = gh,
                    animated = true,
                    wasDownsampled = false,
                    frameCount = fc,
                    requestedScaleOverride = 2,
                )
            },
            upscaleFrameSync = { srcBmp, _ ->
                srCalls.incrementAndGet()
                val out = Bitmap.createScaledBitmap(srcBmp, srcBmp.width * 2, srcBmp.height * 2, false)
                UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 1L, 1, "animejanai_ultracompact", scale = 2)
            },
            isCancelled = { false },
            targetScale = 2,
            frameInterpolation = true,
            frameInterpolator = fakeInterpolator,
        )

        assertTrue("Expected Success, got $loopOutcome", loopOutcome is AnimatedUpscaleOutcome.Success)
        val loopSuccess = loopOutcome as AnimatedUpscaleOutcome.Success
        assertEquals("SR must ONLY run on distinct real frames (Frame 3 hits RefRing slot of Frame 1!)", 3, srCalls.get())
        assertEquals(5, vfiCalls.get())
        assertEquals(5, loopSuccess.interpolatedFrames)
        assertEquals(9, loopSuccess.encodedFrames)
        val loopTrailer = Mp4VideoCodec.readTrailerMeta(outLoopFile.readBytes())
        assertNotNull(loopTrailer)
        assertEquals(64, loopTrailer!!.logicalWidth)
        assertEquals(64, loopTrailer.logicalHeight)
        assertEquals(9, loopTrailer.frameCount)
        assertEquals(430, loopTrailer.totalDurationMs)

        // When loopCount == 1 (play-once), loop-closure bridge must be skipped (interpolatedFrames = 1 + 2 = 3, encoded = 7)
        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(w, h, 4, loopCount = 1) to listOf(
                JvmDecodedFrame(f0, 40),
                JvmDecodedFrame(f1, 90),
                JvmDecodedFrame(f2, 220),
                JvmDecodedFrame(f3, 80),
            )
        }
        val onceFile = File(tempFolder.root, "vfi_once.mp4")
        val onceOutcome = AnimatedPageUpscaler.upscaleToFile(
            outputFile = onceFile,
            sourceBytes = gifHeaderBytes,
            defaultModelId = "animejanai_ultracompact",
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { gw, gh, fc, _ ->
                ImageSizeGuard.evaluate(
                    config = EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X, frameInterpolation = true),
                    width = gw,
                    height = gh,
                    animated = true,
                    wasDownsampled = false,
                    frameCount = fc,
                    requestedScaleOverride = 2,
                )
            },
            upscaleFrameSync = { srcBmp, _ ->
                val out = Bitmap.createScaledBitmap(srcBmp, srcBmp.width * 2, srcBmp.height * 2, false)
                UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 1L, 1, "animejanai_ultracompact", scale = 2)
            },
            isCancelled = { false },
            targetScale = 2,
            frameInterpolation = true,
            frameInterpolator = fakeInterpolator,
        )
        val onceSuccess = onceOutcome as AnimatedUpscaleOutcome.Success
        assertEquals(3, onceSuccess.interpolatedFrames)
        assertEquals(7, onceSuccess.encodedFrames)
    }

    @Test
    fun builtInRifeOnnxAssetAndEnhanceDiskCacheVfiKeyIsolationMatchContract() {
        assertTrue("Default frameInterpolation must be enabled", EnhanceConfig().frameInterpolation)

        // Locate built-in rife_v4_25_lite_384.onnx asset from module or root working directory
        val candidates = listOf(
            File("src/main/assets/enhance_models/rife_v4_25_lite_384.onnx"),
            File("app/src/main/assets/enhance_models/rife_v4_25_lite_384.onnx"),
        )
        val modelFile = candidates.firstOrNull { it.isFile }
        assertNotNull("Built-in rife_v4_25_lite_384.onnx asset must exist", modelFile)
        assertEquals(11_904_300L, modelFile!!.length())
        val digest = MessageDigest.getInstance("SHA-256")
        modelFile.inputStream().use { fis ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val r = fis.read(buf)
                if (r <= 0) break
                digest.update(buf, 0, r)
            }
        }
        val shaHex = digest.digest().joinToString("") { "%02x".format(it) }
        assertEquals("a631e1bd2a6737c196b63f2682abe15f29394afa50361fbd5f476cd4fb8985bf", shaHex)

        // Verify EnhanceDiskCache isolates VFI vs non-VFI animated entries and removes both cleanly
        val cache = EnhanceDiskCache(File(tempFolder.root, "vfi_disk_cache"))
        val payloadOff = byteArrayOf(1, 2, 3, 4)
        val payloadOn = byteArrayOf(5, 6, 7, 8, 9)
        assertTrue(cache.putRawBytes("gal1", 3, "animejanai_ultracompact", payloadOff, scale = 2, frameInterpolation = false))
        assertFalse(cache.contain("gal1", 3, "animejanai_ultracompact", scale = 2, frameInterpolation = true))
        assertEquals(0, cache.findBestCachedScale("gal1", 3, "animejanai_ultracompact", EnhanceConfig.SCALE_MODE_AUTO, 0, frameInterpolation = true))
        assertEquals(2, cache.findBestCachedScale("gal1", 3, "animejanai_ultracompact", EnhanceConfig.SCALE_MODE_AUTO, 0, frameInterpolation = false))

        assertTrue(cache.putRawBytes("gal1", 3, "animejanai_ultracompact", payloadOn, scale = 2, frameInterpolation = true))
        assertTrue(cache.contain("gal1", 3, "animejanai_ultracompact", scale = 2, frameInterpolation = true))
        assertTrue(cache.contain("gal1", 3, "animejanai_ultracompact", scale = 2, frameInterpolation = false))

        assertTrue(cache.remove("gal1", 3, "animejanai_ultracompact"))
        assertFalse(cache.contain("gal1", 3, "animejanai_ultracompact", scale = 2, frameInterpolation = false))
        assertFalse(cache.contain("gal1", 3, "animejanai_ultracompact", scale = 2, frameInterpolation = true))
    }

    private fun drawSpriteFrame(
        w: Int,
        h: Int,
        spriteX: Int,
        spriteY: Int,
        spriteW: Int = 14,
        spriteH: Int = 14,
    ): Bitmap {
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.eraseColor(Color.rgb(16, 20, 28))
        for (y in spriteY until (spriteY + spriteH).coerceAtMost(h)) {
            for (x in spriteX until (spriteX + spriteW).coerceAtMost(w)) {
                if (x >= 0 && y >= 0) {
                    bmp.setPixel(x, y, Color.rgb(245, 32, 32))
                }
            }
        }
        return bmp
    }

    private fun extractPixels(bmp: Bitmap): IntArray {
        val px = IntArray(bmp.width * bmp.height)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        bmp.recycle()
        return px
    }

    private fun buildSyntheticGifHeader(width: Int, height: Int, frameCount: Int): ByteArray {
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
        repeat(frameCount) {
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
}
