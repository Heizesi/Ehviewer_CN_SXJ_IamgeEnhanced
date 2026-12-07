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
import org.junit.Assert.assertNull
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
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class AnimatedPageUpscalerTest {

    @Rule
    @JvmField
    val tempFolder = TemporaryFolder()

    @After
    fun clearHook() {
        NativeAnimBridge.testGifDecoderHook = null
    }

    @Test
    fun upscalesMultiFrameGifCoalescesIdenticalFramesAndCachesToEnhanceDiskCache() {
        val width = 16
        val height = 12
        val gifHeaderBytes = buildThreeFrameGifHeader(width, height)

        // Frame 0: Red, Frame 1: Red (duplicate -> should skip NPU), Frame 2: Blue
        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(width, height, 3, loopCount = 0) to listOf(
                JvmDecodedFrame(IntArray(width * height) { Color.RED }, 100),
                JvmDecodedFrame(IntArray(width * height) { Color.RED }, 100),
                JvmDecodedFrame(IntArray(width * height) { Color.BLUE }, 100),
            )
        }

        val npuCalls = AtomicInteger(0)
        val outcome = AnimatedPageUpscaler.upscale(
            sourceBytes = gifHeaderBytes,
            defaultModelId = "animevideo_v3_x2",
            checkSourceDownsample = true,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { w, h, frameCount, downsampled ->
                ImageSizeGuard.evaluate(
                    config = EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
                    width = w,
                    height = h,
                    animated = true,
                    wasDownsampled = downsampled,
                    maxCacheBytes = 64L * 1024L * 1024L,
                    frameCount = frameCount,
                )
            },
            upscaleFrameSync = { srcBmp, _ ->
                npuCalls.incrementAndGet()
                val out = Bitmap.createBitmap(srcBmp.width * 2, srcBmp.height * 2, Bitmap.Config.ARGB_8888)
                out.eraseColor(srcBmp.getPixel(0, 0))
                UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 2L, 1, "animevideo_v3_x2")
            },
            isCancelled = { false },
        )

        assertTrue("Expected Success but got $outcome", outcome is AnimatedUpscaleOutcome.Success)
        val success = outcome as AnimatedUpscaleOutcome.Success
        assertEquals(32, success.width)
        assertEquals(24, success.height)
        assertEquals(3, success.frameCount)
        assertEquals(2, success.encodedFrames)
        assertEquals(1, success.skippedDuplicates)
        assertEquals("Coalesced duplicate frame must avoid NPU inference", 2, npuCalls.get())
        assertTrue(AnimatedImageDetector.isMp4Video(success.encodedBytes))
        assertFalse(AnimatedImageDetector.isAnimatedGifOrWebp(success.encodedBytes))
        val trailer = Mp4VideoCodec.readTrailerMeta(success.encodedBytes)
        assertNotNull(trailer)
        assertEquals(32, trailer!!.logicalWidth)
        assertEquals(24, trailer.logicalHeight)
        assertEquals(2, trailer.frameCount)
        assertEquals(300, trailer.totalDurationMs)

        val diskCache = EnhanceDiskCache(File(tempFolder.root, "cache"))
        assertTrue(diskCache.putRawBytes("g1", 0, "animevideo_v3_x2", success.encodedBytes))

        val decoded = diskCache.decodeImage(
            "g1",
            0,
            "animevideo_v3_x2",
            EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
            64L * 1024L * 1024L,
        )
        assertNotNull(decoded)
        try {
            assertTrue(decoded!!.animated)
            assertEquals(32, decoded.width)
            assertEquals(24, decoded.height)
        } finally {
            decoded?.recycle()
        }

        // Strict high-res threshold skips even disk-cached 2x animations consistently
        val strictDecoded = diskCache.decodeImage(
            "g1",
            0,
            "animevideo_v3_x2",
            EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X, skipHighResThreshold = 10),
            64L * 1024L * 1024L,
        )
        assertNull(strictDecoded)
    }

    @Test
    fun upscalesAnimContainerWithoutHooksAndCancelsMidStream() {
        val containerBytes = buildAnimContainer(
            width = 16,
            height = 16,
            frameColors = intArrayOf(Color.RED, Color.GREEN, Color.BLUE),
        )

        val cancelled = AtomicBoolean(false)
        val calls = AtomicInteger(0)
        val outcome = AnimatedPageUpscaler.upscale(
            sourceBytes = containerBytes,
            defaultModelId = "animevideo_v3_x2",
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { w, h, frameCount, _ ->
                ImageSizeGuard.evaluate(
                    EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
                    w,
                    h,
                    true,
                    false,
                    frameCount = frameCount,
                )
            },
            upscaleFrameSync = { srcBmp, _ ->
                calls.incrementAndGet()
                cancelled.set(true)
                val out = Bitmap.createBitmap(srcBmp.width * 2, srcBmp.height * 2, Bitmap.Config.ARGB_8888)
                out.eraseColor(Color.BLACK)
                UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 1L, 1, "animevideo_v3_x2")
            },
            isCancelled = { cancelled.get() },
        )

        assertTrue(outcome is AnimatedUpscaleOutcome.Cancelled)
        assertEquals(1, calls.get())
    }

    @Test
    fun upscalesHighFrameCountAnimationWithoutFrameCapSkip() {
        val width = 16
        val height = 16
        val frameCount = 300
        val gifBytes = buildSyntheticGifHeader(width, height, frameCount)
        val calls = AtomicInteger(0)
        val outcome = AnimatedPageUpscaler.upscale(
            sourceBytes = gifBytes,
            defaultModelId = "animevideo_v3_x2",
            checkSourceDownsample = true,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { w, h, fc, downsampled ->
                ImageSizeGuard.evaluate(
                    config = EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
                    width = w,
                    height = h,
                    animated = true,
                    wasDownsampled = downsampled,
                    maxCacheBytes = 64L * 1024L * 1024L,
                    frameCount = fc,
                )
            },
            upscaleFrameSync = { srcBmp, _ ->
                calls.incrementAndGet()
                val out = Bitmap.createBitmap(srcBmp.width * 2, srcBmp.height * 2, Bitmap.Config.ARGB_8888)
                out.eraseColor(srcBmp.getPixel(0, 0))
                UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 1L, 1, "animevideo_v3_x2")
            },
            isCancelled = { false },
        )

        assertTrue("Expected Success but got $outcome", outcome is AnimatedUpscaleOutcome.Success)
        val success = outcome as AnimatedUpscaleOutcome.Success
        assertEquals(frameCount, success.frameCount)
        assertEquals(32, success.width)
        assertEquals(32, success.height)
        assertTrue(calls.get() > 0)
    }

    @Test
    fun preservesHighFrameRateSub10msAnd24fpsDurationsAndStreamsDirectToFileAndDiskCache() {
        val width = 20
        val height = 16
        val durations = intArrayOf(8, 10, 11, 41, 42)
        val colors = intArrayOf(Color.RED, Color.GREEN, Color.BLUE, Color.YELLOW, Color.CYAN)

        val srcFile = File(tempFolder.root, "high_fps_src.anim")
        val srcEnc = NativeAnimBridge.openEncoderToFile(srcFile, width, height, 0)!!
        srcEnc.use { session ->
            var ts = 0
            for (i in colors.indices) {
                val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                bmp.eraseColor(colors[i])
                assertTrue(session.addFrame(bmp, ts, 90))
                bmp.recycle()
                ts += durations[i]
            }
            assertTrue(session.finishToFile(ts) > 0L)
        }

        val srcProbe = AnimatedImageDetector.inspectAnimatedFile(srcFile)
        assertNotNull(srcProbe)
        assertTrue(srcProbe!!.animatedGifOrWebp)
        assertEquals(width, srcProbe.width)
        assertEquals(height, srcProbe.height)

        val outFile = File(tempFolder.root, "high_fps_2x_out.mp4")
        val outcome = AnimatedPageUpscaler.upscaleToFile(
            outputFile = outFile,
            sourceFile = srcFile,
            defaultModelId = "animejanai_ultracompact",
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { w, h, fc, _ ->
                ImageSizeGuard.evaluate(
                    EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
                    w,
                    h,
                    animated = true,
                    wasDownsampled = false,
                    frameCount = fc,
                )
            },
            upscaleFrameSync = { srcBmp, _ ->
                val out = Bitmap.createBitmap(srcBmp.width * 2, srcBmp.height * 2, Bitmap.Config.ARGB_8888)
                out.eraseColor(srcBmp.getPixel(0, 0))
                UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 1L, 1, "animejanai_ultracompact")
            },
            isCancelled = { false },
        )

        assertTrue("Expected file-backed Success, got $outcome", outcome is AnimatedUpscaleOutcome.Success)
        val success = outcome as AnimatedUpscaleOutcome.Success
        assertEquals("File-backed SR must not retain full ByteArray on Java heap", 0, success.encodedBytes.size)
        assertEquals(outFile, success.outputFile)
        assertTrue(success.encodedByteCount > 0L)
        assertEquals(outFile.length(), success.encodedByteCount)
        assertEquals(40, success.width)
        assertEquals(32, success.height)
        assertEquals(durations.size, success.encodedFrames)

        val outProbe = AnimatedImageDetector.inspectAnimatedFile(outFile)
        assertNotNull(outProbe)
        assertTrue("Enhanced animated output must be detected as MP4 video", outProbe!!.isMp4Video)
        assertEquals(40, outProbe.width)
        assertEquals(32, outProbe.height)

        // Verify 8ms (120fps) and 10ms (100fps) durations are preserved verbatim (not clamped to 100ms!)
        val verifyDec = NativeAnimBridge.openDecoder(outFile)!!
        verifyDec.use { dec ->
            assertEquals(40, dec.header.width)
            assertEquals(32, dec.header.height)
            assertEquals(durations.size, dec.header.frameCount)
            val tmpBmp = Bitmap.createBitmap(40, 32, Bitmap.Config.ARGB_8888)
            try {
                for (i in durations.indices) {
                    val meta = dec.nextFrame(tmpBmp)
                    assertNotNull(meta)
                    assertEquals("Frame $i duration must not be rewritten to 100ms", durations[i], meta!!.delayMs)
                }
            } finally {
                tmpBmp.recycle()
            }
        }

        val diskCache = EnhanceDiskCache(File(tempFolder.root, "file_cache"))
        assertTrue(diskCache.putFile("g_high_fps", 0, "animejanai_ultracompact", outFile, 2))
        val cachedImage = diskCache.decodeImage(
            "g_high_fps",
            0,
            "animejanai_ultracompact",
            EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
            64L * 1024L * 1024L,
            2,
        )
        assertNotNull(cachedImage)
        try {
            assertTrue(cachedImage!!.animated)
            assertEquals(40, cachedImage.width)
            assertEquals(32, cachedImage.height)
        } finally {
            cachedImage?.recycle()
        }
    }

    @Test
    fun compositesTransparentAndSemiTransparentSourceFramesOverSolidWhiteAndPreservesOdd3xDimensionsInMp4Trailer() {
        val width = 11
        val height = 9
        val gifHeaderBytes = buildSyntheticGifHeader(width, height, frameCount = 2)

        // Frame 0: fully transparent (0x00000000) -> must composite to pure white (0xFFFFFFFF), NOT black!
        // Frame 1: 50% blue (alpha=128, r=0, g=0, b=255) -> must composite over white to ~(127, 127, 255)
        val semiBlue = Color.argb(128, 0, 0, 255)
        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(width, height, 2, loopCount = 2) to listOf(
                JvmDecodedFrame(IntArray(width * height) { Color.TRANSPARENT }, 50),
                JvmDecodedFrame(IntArray(width * height) { semiBlue }, 75),
            )
        }

        val observedSrcColors = ArrayList<Int>()
        val outFile = File(tempFolder.root, "white_matte_3x.mp4")
        val outcome = AnimatedPageUpscaler.upscaleToFile(
            outputFile = outFile,
            sourceBytes = gifHeaderBytes,
            defaultModelId = "animevideo_v3",
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { w, h, fc, _ ->
                ImageSizeGuard.evaluate(
                    config = EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_3X),
                    width = w,
                    height = h,
                    animated = true,
                    wasDownsampled = false,
                    frameCount = fc,
                    requestedScaleOverride = 3,
                )
            },
            upscaleFrameSync = { srcBmp, _ ->
                observedSrcColors.add(srcBmp.getPixel(0, 0))
                val out = Bitmap.createBitmap(srcBmp.width * 3, srcBmp.height * 3, Bitmap.Config.ARGB_8888)
                out.eraseColor(srcBmp.getPixel(0, 0))
                UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 1L, 1, "animevideo_v3", scale = 3)
            },
            isCancelled = { false },
            targetScale = 3,
        )

        assertTrue("Expected 3x MP4 Success, got $outcome", outcome is AnimatedUpscaleOutcome.Success)
        assertEquals(2, observedSrcColors.size)
        // Frame 0 transparent -> pure white (#FFFFFF)
        assertEquals(Color.WHITE, observedSrcColors[0])
        // Frame 1 50% blue over white -> opaque light blue (a=255, r=127, g=127, b=255)
        val c1 = observedSrcColors[1]
        assertEquals(255, Color.alpha(c1))
        assertTrue("Red channel should blend ~127 over white, got ${Color.red(c1)}", Color.red(c1) in 126..128)
        assertTrue("Green channel should blend ~127 over white, got ${Color.green(c1)}", Color.green(c1) in 126..128)
        assertEquals(255, Color.blue(c1))

        // Verify 3x odd logical dimensions (33x27) & loopCount=2 round-trip through MP4 trailer
        val probe = AnimatedImageDetector.inspectAnimatedFile(outFile)
        assertNotNull(probe)
        assertTrue(probe!!.isMp4Video)
        assertEquals(33, probe.width)
        assertEquals(27, probe.height)
        val trailer = Mp4VideoCodec.readTrailerMeta(outFile.readBytes())
        assertNotNull(trailer)
        assertEquals(33, trailer!!.logicalWidth)
        assertEquals(27, trailer.logicalHeight)
        assertEquals(2, trailer.loopCount)
        assertEquals(2, trailer.frameCount)
        assertEquals(125, trailer.totalDurationMs)
    }

    private fun buildAnimContainer(width: Int, height: Int, frameColors: IntArray): ByteArray {
        val enc = NativeAnimBridge.openEncoder(width, height, 0)!!
        enc.use { session ->
            var ts = 0
            for (color in frameColors) {
                val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                bmp.eraseColor(color)
                assertTrue(session.addFrame(bmp, ts, 90))
                bmp.recycle()
                ts += 100
            }
            return session.finish(ts)!!
        }
    }

    private fun buildThreeFrameGifHeader(width: Int, height: Int): ByteArray =
        buildSyntheticGifHeader(width, height, frameCount = 3)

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
