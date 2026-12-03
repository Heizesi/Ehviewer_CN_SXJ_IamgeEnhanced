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
 * Immutable configuration snapshot for 2x reader image enhancement.
 */
data class EnhanceConfig @JvmOverloads constructor(
    val enabled: Boolean = false,
    val modelId: String = DEFAULT_MODEL_ID,
    val perfMode: String = PERF_MODE_BURST,
    /**
     * Optional power-saving threshold on short edge pixels (`0` = enhance all eligible pages,
     * `1080` or `1440` = skip if min(width, height) >= threshold).
     */
    val skipHighResThreshold: Int = 0,
    /** Hard output pixel cap: 16,777,216 pixels (= 64 MB ARGB_8888 bitmap). */
    val maxOutputPixels: Long = DEFAULT_MAX_OUTPUT_PIXELS,
    /** Hard output maximum dimension cap (`8192 px` per side). */
    val maxOutputSide: Int = DEFAULT_MAX_OUTPUT_SIDE,
    /** Number of disk-present subsequent pages to pre-enhance in the background (`0..50`). */
    val preloadCount: Int = DEFAULT_PRELOAD_COUNT,
) {
    fun normalized(): EnhanceConfig {
        val cleanModelId = modelId.trim().ifEmpty { DEFAULT_MODEL_ID }
        val cleanPerf = when (perfMode.trim().lowercase()) {
            PERF_MODE_BALANCED -> PERF_MODE_BALANCED
            else -> PERF_MODE_BURST
        }
        val cleanThreshold = skipHighResThreshold.coerceAtLeast(0)
        val cleanPreloadCount = preloadCount.coerceIn(0, MAX_PRELOAD_COUNT)
        return copy(
            modelId = cleanModelId,
            perfMode = cleanPerf,
            skipHighResThreshold = cleanThreshold,
            preloadCount = cleanPreloadCount,
        )
    }

    companion object {
        const val FIXED_SCALE = 2
        const val DEFAULT_MODEL_ID = "animevideo_v3_x2"
        const val PERF_MODE_BURST = "burst"
        const val PERF_MODE_BALANCED = "balanced"
        const val DEFAULT_MAX_OUTPUT_PIXELS = 16_777_216L // 4096 * 4096 (64 MB ARGB_8888)
        const val DEFAULT_MAX_OUTPUT_SIDE = 8192
        const val DEFAULT_PRELOAD_COUNT = 5
        const val MAX_PRELOAD_COUNT = 50
    }
}

enum class GuardSkipReason {
    ELIGIBLE,
    ENHANCE_DISABLED,
    INVALID_DIMENSIONS,
    ANIMATED_IMAGE,
    ALREADY_DOWNSAMPLED,
    SKIPPED_TOO_LARGE_SIDE,
    SKIPPED_TOO_LARGE_PIXELS,
    SKIPPED_TOO_MANY_FRAMES,
    SKIPPED_EXCEEDS_HALF_CACHE,
    SKIPPED_HIGH_RES_THRESHOLD,
}

data class SizeGuardDecision(
    val allowed: Boolean,
    val reason: GuardSkipReason,
    val outputWidth: Int,
    val outputHeight: Int,
    val outputByteCount: Long,
)

/**
 * Pure size, decode-flag, and OOM safety boundary checks for 2x image enhancement.
 */
object ImageSizeGuard {

    const val MAX_UNSCALED_SOURCE_BYTES = 10_485_760
    const val MAX_ANIMATED_SOURCE_BYTES = 64 * 1024 * 1024
    const val MAX_ANIMATED_FRAMES = 180
    const val MAX_ANIMATED_TOTAL_OUTPUT_PIXELS = 240_000_000L

    @JvmStatic
    fun parseSkipThreshold(raw: String?): Int {
        if (raw.isNullOrBlank()) return 0
        return raw.trim().toIntOrNull()?.coerceAtLeast(0) ?: 0
    }

    @JvmStatic
    fun parsePreloadCount(raw: String?): Int {
        if (raw.isNullOrBlank()) return EnhanceConfig.DEFAULT_PRELOAD_COUNT
        return raw.trim().toIntOrNull()?.coerceIn(0, EnhanceConfig.MAX_PRELOAD_COUNT)
            ?: EnhanceConfig.DEFAULT_PRELOAD_COUNT
    }

    /**
     * Mirrors `Image.kt`'s `targetSampleSize > 1` rule so disk-only lookahead pre-enhancement skips
     * the exact same huge/high-resolution sources that foreground decoding would downsample.
     */
    @JvmStatic
    @JvmOverloads
    fun wouldImageDecodeDownsample(
        width: Int,
        height: Int,
        sourceBytes: Int,
        screenWidth: Int,
        screenHeight: Int,
        animated: Boolean = false,
    ): Boolean {
        if (width <= 0 || height <= 0) {
            return false
        }
        val byteLimit = if (animated) MAX_ANIMATED_SOURCE_BYTES else MAX_UNSCALED_SOURCE_BYTES
        val simpleSize = if (sourceBytes > byteLimit) {
            sourceBytes / byteLimit + 1
        } else {
            1
        }
        val screenSample = if (screenWidth > 0 && screenHeight > 0) {
            minOf(width / screenWidth, height / screenHeight).coerceAtLeast(1)
        } else {
            1
        }
        return maxOf(simpleSize, screenSample) > 1
    }

    /**
     * Evaluates whether a decoded page may safely undergo 2x enhancement.
     *
     * @param maxCacheBytes Current `mImageCache.maxSize()` in bytes (`<= 0` disables half-cache check).
     */
    @JvmStatic
    @JvmOverloads
    fun evaluate(
        config: EnhanceConfig,
        width: Int,
        height: Int,
        animated: Boolean,
        wasDownsampled: Boolean,
        maxCacheBytes: Long = 0L,
        frameCount: Int = 1,
    ): SizeGuardDecision {
        if (!config.enabled) {
            return SizeGuardDecision(false, GuardSkipReason.ENHANCE_DISABLED, 0, 0, 0L)
        }
        if (width <= 0 || height <= 0) {
            return SizeGuardDecision(false, GuardSkipReason.INVALID_DIMENSIONS, 0, 0, 0L)
        }
        if (wasDownsampled) {
            return SizeGuardDecision(false, GuardSkipReason.ALREADY_DOWNSAMPLED, 0, 0, 0L)
        }

        val scale = EnhanceConfig.FIXED_SCALE.toLong()
        val outWLong = width.toLong() * scale
        val outHLong = height.toLong() * scale
        val outW = outWLong.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        val outH = outHLong.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()

        if (outWLong > config.maxOutputSide.toLong() || outHLong > config.maxOutputSide.toLong()) {
            val outBytes = outWLong * outHLong * 4L
            return SizeGuardDecision(false, GuardSkipReason.SKIPPED_TOO_LARGE_SIDE, outW, outH, outBytes)
        }

        val outPixels = outWLong * outHLong
        val outBytes = outPixels * 4L
        if (outPixels > config.maxOutputPixels) {
            return SizeGuardDecision(false, GuardSkipReason.SKIPPED_TOO_LARGE_PIXELS, outW, outH, outBytes)
        }

        if (animated && frameCount > MAX_ANIMATED_FRAMES) {
            return SizeGuardDecision(false, GuardSkipReason.SKIPPED_TOO_MANY_FRAMES, outW, outH, outBytes)
        }

        if (animated && frameCount > 1 && outPixels > MAX_ANIMATED_TOTAL_OUTPUT_PIXELS / frameCount.toLong()) {
            return SizeGuardDecision(false, GuardSkipReason.SKIPPED_TOO_MANY_FRAMES, outW, outH, outBytes)
        }

        if (maxCacheBytes > 0L && outBytes > (maxCacheBytes / 2L)) {
            return SizeGuardDecision(false, GuardSkipReason.SKIPPED_EXCEEDS_HALF_CACHE, outW, outH, outBytes)
        }

        val threshold = config.skipHighResThreshold
        if (threshold > 0 && minOf(width, height) >= threshold) {
            return SizeGuardDecision(false, GuardSkipReason.SKIPPED_HIGH_RES_THRESHOLD, outW, outH, outBytes)
        }

        return SizeGuardDecision(true, GuardSkipReason.ELIGIBLE, outW, outH, outBytes)
    }
}
