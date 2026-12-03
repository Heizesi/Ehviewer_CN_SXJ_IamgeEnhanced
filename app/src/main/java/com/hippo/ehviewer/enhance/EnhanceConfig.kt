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
 * Immutable configuration snapshot for multi-scale (2x/3x/4x) reader & offline image enhancement.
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
    /** Separate model family (or custom model ID) for animated GIF/WebP pages. */
    val animatedModelId: String = DEFAULT_ANIM_MODEL_ID,
    /** Smart adaptive scale mode (`"auto"`, `"2"`, `"3"`, or `"4"`). */
    val scaleMode: String = SCALE_MODE_AUTO,
    /** Whether to show a corner SR pill badge on enhanced pages in the reader. */
    val showReaderBadge: Boolean = true,
    /** Whether the reader SR pill badge also includes the model name. */
    val showReaderBadgeModel: Boolean = false,
) {
    fun modelIdFor(animated: Boolean): String = if (animated) animatedModelId else modelId

    fun normalized(): EnhanceConfig {
        val cleanModelId = modelId.trim().ifEmpty { DEFAULT_MODEL_ID }
        val cleanAnimModelId = animatedModelId.trim().ifEmpty { DEFAULT_ANIM_MODEL_ID }
        val cleanPerf = when (perfMode.trim().lowercase()) {
            PERF_MODE_BALANCED -> PERF_MODE_BALANCED
            else -> PERF_MODE_BURST
        }
        val cleanScaleMode = normalizeScaleMode(scaleMode)
        val cleanThreshold = skipHighResThreshold.coerceAtLeast(0)
        val cleanPreloadCount = preloadCount.coerceIn(0, MAX_PRELOAD_COUNT)
        return copy(
            modelId = cleanModelId,
            animatedModelId = cleanAnimModelId,
            perfMode = cleanPerf,
            scaleMode = cleanScaleMode,
            skipHighResThreshold = cleanThreshold,
            preloadCount = cleanPreloadCount,
        )
    }

    companion object {
        const val FIXED_SCALE = 2
        @JvmField
        val SUPPORTED_SCALES = setOf(2, 3, 4)
        const val DEFAULT_MODEL_ID = "animevideo_v3"
        const val DEFAULT_ANIM_MODEL_ID = "animejanai_ultracompact"
        const val SCALE_MODE_AUTO = "auto"
        const val SCALE_MODE_2X = "2"
        const val SCALE_MODE_3X = "3"
        const val SCALE_MODE_4X = "4"
        const val PERF_MODE_BURST = "burst"
        const val PERF_MODE_BALANCED = "balanced"
        const val DEFAULT_MAX_OUTPUT_PIXELS = 16_777_216L // 4096 * 4096 (64 MB ARGB_8888)
        const val DEFAULT_MAX_OUTPUT_SIDE = 8192
        const val DEFAULT_PRELOAD_COUNT = 5
        const val MAX_PRELOAD_COUNT = 50

        @JvmStatic
        fun normalizeScaleMode(raw: String?): String {
            return when (raw?.trim()?.lowercase()) {
                SCALE_MODE_2X, "2x" -> SCALE_MODE_2X
                SCALE_MODE_3X, "3x" -> SCALE_MODE_3X
                SCALE_MODE_4X, "4x" -> SCALE_MODE_4X
                else -> SCALE_MODE_AUTO
            }
        }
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

data class SizeGuardDecision @JvmOverloads constructor(
    val allowed: Boolean,
    val reason: GuardSkipReason,
    val outputWidth: Int,
    val outputHeight: Int,
    val outputByteCount: Long,
    val resolvedScale: Int = EnhanceConfig.FIXED_SCALE,
)

/**
 * Pure size, decode-flag, smart adaptive scaling, and OOM safety checks for image enhancement.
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
     * Resolves desired integer scale (`2`, `3`, or `4`) for a source dimension pair and [scaleMode].
     *
     * Smart `"auto"` picks `4×` for tiny sources (`shortEdge < 600` & `<= 0.48 MP`), `3×` for
     * medium sources (`shortEdge < 960` & `<= 1.2 MP`), and `2×` otherwise.
     */
    @JvmStatic
    fun desiredScaleFor(scaleMode: String, width: Int, height: Int): Int {
        return when (EnhanceConfig.normalizeScaleMode(scaleMode)) {
            EnhanceConfig.SCALE_MODE_2X -> 2
            EnhanceConfig.SCALE_MODE_3X -> 3
            EnhanceConfig.SCALE_MODE_4X -> 4
            else -> {
                val shortEdge = minOf(width, height)
                val pixels = width.toLong() * height.toLong()
                when {
                    shortEdge < 600 && pixels <= 480_000L -> 4
                    shortEdge < 960 && pixels <= 1_200_000L -> 3
                    else -> 2
                }
            }
        }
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
     * Evaluates whether a decoded page may safely undergo enhancement and resolves the highest safe
     * integer scale (`desired downTo 2`) within output dimension, OOM, and cache caps.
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
        requestedScaleOverride: Int = 0,
    ): SizeGuardDecision {
        if (!config.enabled) {
            return SizeGuardDecision(false, GuardSkipReason.ENHANCE_DISABLED, 0, 0, 0L, 0)
        }
        if (width <= 0 || height <= 0) {
            return SizeGuardDecision(false, GuardSkipReason.INVALID_DIMENSIONS, 0, 0, 0L, 0)
        }
        if (wasDownsampled) {
            return SizeGuardDecision(false, GuardSkipReason.ALREADY_DOWNSAMPLED, 0, 0, 0L, 0)
        }
        if (animated && frameCount > MAX_ANIMATED_FRAMES) {
            val s = if (requestedScaleOverride in 2..4) requestedScaleOverride else desiredScaleFor(config.scaleMode, width, height)
            val ow = (width.toLong() * s).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
            val oh = (height.toLong() * s).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
            return SizeGuardDecision(false, GuardSkipReason.SKIPPED_TOO_MANY_FRAMES, ow, oh, ow.toLong() * oh.toLong() * 4L, s)
        }

        val desiredScale = if (requestedScaleOverride in 2..4) {
            requestedScaleOverride
        } else {
            desiredScaleFor(config.scaleMode, width, height)
        }

        val threshold = config.skipHighResThreshold
        if (threshold > 0 && minOf(width, height) >= threshold) {
            val ow = (width.toLong() * desiredScale).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
            val oh = (height.toLong() * desiredScale).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
            return SizeGuardDecision(
                false,
                GuardSkipReason.SKIPPED_HIGH_RES_THRESHOLD,
                ow,
                oh,
                ow.toLong() * oh.toLong() * 4L,
                desiredScale,
            )
        }

        var lastDecision: SizeGuardDecision? = null
        for (scale in desiredScale downTo 2) {
            val candidate = checkSingleScaleBounds(config, width, height, animated, maxCacheBytes, frameCount, scale)
            if (candidate.allowed) {
                return candidate
            }
            lastDecision = candidate
        }
        return lastDecision!!
    }

    private fun checkSingleScaleBounds(
        config: EnhanceConfig,
        width: Int,
        height: Int,
        animated: Boolean,
        maxCacheBytes: Long,
        frameCount: Int,
        scale: Int,
    ): SizeGuardDecision {
        val outWLong = width.toLong() * scale.toLong()
        val outHLong = height.toLong() * scale.toLong()
        val outW = outWLong.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        val outH = outHLong.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        val outPixels = outWLong * outHLong
        val outBytes = outPixels * 4L

        if (outWLong > config.maxOutputSide.toLong() || outHLong > config.maxOutputSide.toLong()) {
            return SizeGuardDecision(false, GuardSkipReason.SKIPPED_TOO_LARGE_SIDE, outW, outH, outBytes, scale)
        }
        if (outPixels > config.maxOutputPixels) {
            return SizeGuardDecision(false, GuardSkipReason.SKIPPED_TOO_LARGE_PIXELS, outW, outH, outBytes, scale)
        }
        if (animated && frameCount > 1 && outPixels > MAX_ANIMATED_TOTAL_OUTPUT_PIXELS / frameCount.toLong()) {
            return SizeGuardDecision(false, GuardSkipReason.SKIPPED_TOO_MANY_FRAMES, outW, outH, outBytes, scale)
        }
        if (maxCacheBytes > 0L && outBytes > (maxCacheBytes / 2L)) {
            return SizeGuardDecision(false, GuardSkipReason.SKIPPED_EXCEEDS_HALF_CACHE, outW, outH, outBytes, scale)
        }
        return SizeGuardDecision(true, GuardSkipReason.ELIGIBLE, outW, outH, outBytes, scale)
    }
}
