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
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ImageSizeGuardTest {

    private val enabledConfig = EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X)

    @Test
    fun rejectsDisabledInvalidTooManyFramesAndDownsampledPages() {
        assertEquals(
            GuardSkipReason.ENHANCE_DISABLED,
            ImageSizeGuard.evaluate(EnhanceConfig(enabled = false), 800, 1200, false, false).reason,
        )
        assertEquals(
            GuardSkipReason.INVALID_DIMENSIONS,
            ImageSizeGuard.evaluate(enabledConfig, 0, 1200, false, false).reason,
        )
        // Animated images are eligible within spatial, frame-count, and total-pixel limits
        val animOk = ImageSizeGuard.evaluate(
            enabledConfig,
            400,
            300,
            animated = true,
            wasDownsampled = false,
            frameCount = 24,
        )
        assertTrue(animOk.allowed)
        assertEquals(800, animOk.outputWidth)
        assertEquals(600, animOk.outputHeight)

        // Exceeds MAX_ANIMATED_FRAMES (180)
        assertEquals(
            GuardSkipReason.SKIPPED_TOO_MANY_FRAMES,
            ImageSizeGuard.evaluate(
                enabledConfig,
                200,
                200,
                animated = true,
                wasDownsampled = false,
                frameCount = ImageSizeGuard.MAX_ANIMATED_FRAMES + 1,
            ).reason,
        )

        // Exceeds MAX_ANIMATED_TOTAL_OUTPUT_PIXELS (240M): 1600x1600 -> 10.24M/frame * 25 = 256M
        assertEquals(
            GuardSkipReason.SKIPPED_TOO_MANY_FRAMES,
            ImageSizeGuard.evaluate(
                enabledConfig,
                1600,
                1600,
                animated = true,
                wasDownsampled = false,
                maxCacheBytes = 256L * 1024L * 1024L,
                frameCount = 25,
            ).reason,
        )

        assertEquals(
            GuardSkipReason.ALREADY_DOWNSAMPLED,
            ImageSizeGuard.evaluate(enabledConfig, 800, 1200, animated = false, wasDownsampled = true).reason,
        )
        assertEquals(
            GuardSkipReason.ALREADY_DOWNSAMPLED,
            ImageSizeGuard.evaluate(enabledConfig, 800, 1200, animated = true, wasDownsampled = true).reason,
        )
    }

    @Test
    fun enforcesHardPixelSideAndHalfCacheOomLimits() {
        // Exact 16,777,216 pixels (4096 x 4096) = 64 MB ARGB_8888 output allowed if cache permits
        val atCap = ImageSizeGuard.evaluate(
            config = enabledConfig,
            width = 2048,
            height = 2048,
            animated = false,
            wasDownsampled = false,
            maxCacheBytes = 256L * 1024L * 1024L,
        )
        assertTrue(atCap.allowed)
        assertEquals(4096, atCap.outputWidth)
        assertEquals(4096, atCap.outputHeight)
        assertEquals(64L * 1024L * 1024L, atCap.outputByteCount)

        // Exceeds 16,777,216 pixels (2049 x 2048 -> 4098 x 4096)
        val overPixels = ImageSizeGuard.evaluate(enabledConfig, 2049, 2048, false, false, 256L * 1024L * 1024L)
        assertFalse(overPixels.allowed)
        assertEquals(GuardSkipReason.SKIPPED_TOO_LARGE_PIXELS, overPixels.reason)

        // Exact 8192px output side allowed (4096 x 1000 -> 8192 x 2000 = 16,384,000 px)
        val atSide = ImageSizeGuard.evaluate(enabledConfig, 4096, 1000, false, false, 256L * 1024L * 1024L)
        assertTrue(atSide.allowed)

        // Exceeds 8192px output side (4097 x 500 -> 8194 x 1000)
        val overSide = ImageSizeGuard.evaluate(enabledConfig, 4097, 500, false, false, 256L * 1024L * 1024L)
        assertFalse(overSide.allowed)
        assertEquals(GuardSkipReason.SKIPPED_TOO_LARGE_SIDE, overSide.reason)

        // Exceeds maxCacheBytes / 2 (e.g. 64 MB cache skips 40 MB output)
        val overHalfCache = ImageSizeGuard.evaluate(
            config = enabledConfig,
            width = 1600,
            height = 1600, // output 3200 x 3200 x 4 = 40.96 MB > 32 MB
            animated = false,
            wasDownsampled = false,
            maxCacheBytes = 64L * 1024L * 1024L,
        )
        assertFalse(overHalfCache.allowed)
        assertEquals(GuardSkipReason.SKIPPED_EXCEEDS_HALF_CACHE, overHalfCache.reason)
    }

    @Test
    fun respectsOptionalStringHighResShortSideThreshold() {
        assertEquals(0, ImageSizeGuard.parseSkipThreshold(null))
        assertEquals(0, ImageSizeGuard.parseSkipThreshold("bad"))
        assertEquals(1080, ImageSizeGuard.parseSkipThreshold("1080"))
        assertEquals(1440, ImageSizeGuard.parseSkipThreshold(" 1440 "))

        // Short side is 1200: allowed at default "0" and "1440", skipped at "1080"
        val defaultCfg = enabledConfig.copy(skipHighResThreshold = ImageSizeGuard.parseSkipThreshold("0"))
        assertTrue(ImageSizeGuard.evaluate(defaultCfg, 1200, 2000, false, false).allowed)

        val thresh1080 = enabledConfig.copy(skipHighResThreshold = ImageSizeGuard.parseSkipThreshold("1080"))
        val d1080 = ImageSizeGuard.evaluate(thresh1080, 1200, 2000, false, false)
        assertFalse(d1080.allowed)
        assertEquals(GuardSkipReason.SKIPPED_HIGH_RES_THRESHOLD, d1080.reason)

        val thresh1440 = enabledConfig.copy(skipHighResThreshold = ImageSizeGuard.parseSkipThreshold("1440"))
        assertTrue(ImageSizeGuard.evaluate(thresh1440, 1200, 2000, false, false).allowed)
        assertFalse(ImageSizeGuard.evaluate(thresh1440, 1440, 2048, false, false).allowed)
    }

    @Test
    fun parsesPreloadCountAndDetectsImageDecodeDownsampling() {
        assertEquals(EnhanceConfig.DEFAULT_PRELOAD_COUNT, ImageSizeGuard.parsePreloadCount(null))
        assertEquals(EnhanceConfig.DEFAULT_PRELOAD_COUNT, ImageSizeGuard.parsePreloadCount("invalid"))
        assertEquals(0, ImageSizeGuard.parsePreloadCount("0"))
        assertEquals(0, ImageSizeGuard.parsePreloadCount("-5"))
        assertEquals(20, ImageSizeGuard.parsePreloadCount(" 20 "))
        assertEquals(EnhanceConfig.MAX_PRELOAD_COUNT, ImageSizeGuard.parsePreloadCount("200"))

        assertFalse(ImageSizeGuard.wouldImageDecodeDownsample(800, 1200, 500_000, 1080, 2400))
        // Static source file > 10 MiB triggers simpleSize = 2 downsample in Image.kt
        assertTrue(ImageSizeGuard.wouldImageDecodeDownsample(800, 1200, 11_000_000, 1080, 2400))
        // Multi-frame animated container > 10 MiB (15 MiB WebP/GIF) stays unscaled up to MAX_ANIMATED_SOURCE_BYTES (64 MiB)
        assertFalse(ImageSizeGuard.wouldImageDecodeDownsample(480, 704, 15_000_000, 1080, 2400, animated = true))
        assertTrue(ImageSizeGuard.wouldImageDecodeDownsample(480, 704, 68_000_000, 1080, 2400, animated = true))
        // Both width and height >= 2x screen triggers screen-size downsample even for animated sources
        assertTrue(ImageSizeGuard.wouldImageDecodeDownsample(2400, 5000, 1_000_000, 1080, 2400))
        assertTrue(ImageSizeGuard.wouldImageDecodeDownsample(2400, 5000, 15_000_000, 1080, 2400, animated = true))
        // Tall webtoon strip narrower than 2x screen width must NOT downsample
        assertFalse(ImageSizeGuard.wouldImageDecodeDownsample(800, 8000, 1_000_000, 1080, 2400))
    }

    @Test
    fun smartAdaptiveScalePicks4x3x2xAndCascadesDownUnderOomCaps() {
        // Smart Auto heuristics
        assertEquals(4, ImageSizeGuard.desiredScaleFor(EnhanceConfig.SCALE_MODE_AUTO, 400, 300))
        assertEquals(3, ImageSizeGuard.desiredScaleFor(EnhanceConfig.SCALE_MODE_AUTO, 800, 1000))
        assertEquals(2, ImageSizeGuard.desiredScaleFor(EnhanceConfig.SCALE_MODE_AUTO, 1200, 1600))

        // Manual modes
        assertEquals(2, ImageSizeGuard.desiredScaleFor(EnhanceConfig.SCALE_MODE_2X, 400, 300))
        assertEquals(3, ImageSizeGuard.desiredScaleFor(EnhanceConfig.SCALE_MODE_3X, 1200, 1600))
        assertEquals(4, ImageSizeGuard.desiredScaleFor(EnhanceConfig.SCALE_MODE_4X, 1200, 1600))

        // OOM cascade: 1200x1200 with desired 4x -> 4800x4800 (23.04M px > 16.77M) cascades to 3x (3600x3600 = 12.96M px)
        val cfg4x = EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_4X)
        val cascade3x = ImageSizeGuard.evaluate(
            config = cfg4x,
            width = 1200,
            height = 1200,
            animated = false,
            wasDownsampled = false,
            maxCacheBytes = 256L * 1024L * 1024L,
        )
        assertTrue(cascade3x.allowed)
        assertEquals(3, cascade3x.resolvedScale)
        assertEquals(3600, cascade3x.outputWidth)
        assertEquals(3600, cascade3x.outputHeight)

        // OOM cascade: 1500x1500 with desired 4x -> 4x & 3x both > 16.77M px -> cascades to 2x (3000x3000 = 9M px)
        val cascade2x = ImageSizeGuard.evaluate(
            config = cfg4x,
            width = 1500,
            height = 1500,
            animated = false,
            wasDownsampled = false,
            maxCacheBytes = 256L * 1024L * 1024L,
        )
        assertTrue(cascade2x.allowed)
        assertEquals(2, cascade2x.resolvedScale)
        assertEquals(3000, cascade2x.outputWidth)
        assertEquals(3000, cascade2x.outputHeight)
    }
}
