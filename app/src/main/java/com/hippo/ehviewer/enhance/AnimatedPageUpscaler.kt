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

import android.graphics.Bitmap
import android.os.SystemClock
import androidx.core.graphics.createBitmap

sealed class AnimatedUpscaleOutcome {
    data class Success(
        val encodedBytes: ByteArray,
        val modelId: String,
        val backend: EnhanceBackend,
        val width: Int,
        val height: Int,
        val frameCount: Int,
        val encodedFrames: Int,
        val skippedDuplicates: Int,
        val durationMs: Long,
    ) : AnimatedUpscaleOutcome()

    data class Skipped(val reason: GuardSkipReason) : AnimatedUpscaleOutcome()
    object Cancelled : AnimatedUpscaleOutcome()
    data class Failed(val message: String) : AnimatedUpscaleOutcome()
}

/**
 * Streaming frame-by-frame 2x super-resolution pipeline for animated GIF and animated WebP pages.
 *
 * Holds at most 1 source frame and 1 upscaled output frame in memory at a time, skips NPU
 * inference when consecutive composited frames are identical, checks cooperative cancellation
 * before each frame and between model tiles, and assembles a multi-frame Animated WebP bitstream.
 */
object AnimatedPageUpscaler {

    const val ANIM_WEBP_QUALITY = 88

    fun upscale(
        sourceBytes: ByteArray,
        defaultModelId: String,
        checkSourceDownsample: Boolean,
        screenWidth: Int,
        screenHeight: Int,
        evaluateGuard: (width: Int, height: Int, frameCount: Int, downsampled: Boolean) -> SizeGuardDecision,
        upscaleFrameSync: (Bitmap, () -> Boolean) -> UpscaleOutcome,
        isCancelled: () -> Boolean,
    ): AnimatedUpscaleOutcome {
        if (isCancelled()) {
            return AnimatedUpscaleOutcome.Cancelled
        }
        val startMs = elapsedNowMs()

        val decoder = NativeAnimBridge.openDecoder(sourceBytes)
            ?: return AnimatedUpscaleOutcome.Failed("Unsupported or corrupt animated source")

        decoder.use { dec ->
            val header = dec.header
            val sourceDownsampled = checkSourceDownsample && ImageSizeGuard.wouldImageDecodeDownsample(
                width = header.width,
                height = header.height,
                sourceBytes = sourceBytes.size,
                screenWidth = screenWidth,
                screenHeight = screenHeight,
            )
            val guard = evaluateGuard(header.width, header.height, header.frameCount, sourceDownsampled)
            if (!guard.allowed) {
                return AnimatedUpscaleOutcome.Skipped(guard.reason)
            }
            if (isCancelled()) {
                return AnimatedUpscaleOutcome.Cancelled
            }

            val outW = header.width * EnhanceConfig.FIXED_SCALE
            val outH = header.height * EnhanceConfig.FIXED_SCALE
            val encoder = NativeAnimBridge.openEncoder(outW, outH, header.loopCount)
                ?: return AnimatedUpscaleOutcome.Failed("Failed to initialize animated WebP encoder")

            val srcBitmap = try {
                createBitmap(header.width, header.height)
            } catch (oom: OutOfMemoryError) {
                encoder.close()
                return AnimatedUpscaleOutcome.Failed("OOM allocating ${header.width}x${header.height} frame buffer: ${oom.message}")
            }

            try {
                encoder.use { enc ->
                    var timestampMs = 0
                    var encodedFrames = 0
                    var skippedDuplicates = 0
                    var resolvedModelId = defaultModelId
                    var resolvedBackend = EnhanceBackend.ORT_CPU

                    while (true) {
                        if (isCancelled()) {
                            return AnimatedUpscaleOutcome.Cancelled
                        }
                        val meta = dec.nextFrame(srcBitmap) ?: break
                        if (isCancelled()) {
                            return AnimatedUpscaleOutcome.Cancelled
                        }
                        if (meta.sameAsPrev) {
                            skippedDuplicates++
                            timestampMs += meta.delayMs
                            continue
                        }

                        try {
                            srcBitmap.setHasAlpha(meta.hasAlpha)
                        } catch (_: Throwable) {
                            // Ignored in Robolectric stubs if unimplemented.
                        }

                        when (val outcome = upscaleFrameSync(srcBitmap, isCancelled)) {
                            is UpscaleOutcome.Cancelled -> return AnimatedUpscaleOutcome.Cancelled
                            is UpscaleOutcome.Failed -> return AnimatedUpscaleOutcome.Failed(outcome.reason)
                            is UpscaleOutcome.Success -> {
                                val outBmp = outcome.bitmap
                                try {
                                    if (isCancelled()) {
                                        return AnimatedUpscaleOutcome.Cancelled
                                    }
                                    if (!enc.addFrame(outBmp, timestampMs, ANIM_WEBP_QUALITY)) {
                                        return AnimatedUpscaleOutcome.Failed(
                                            "Failed encoding animated frame $encodedFrames at ts=$timestampMs",
                                        )
                                    }
                                    encodedFrames++
                                    resolvedModelId = outcome.modelId
                                    resolvedBackend = outcome.backend
                                    timestampMs += meta.delayMs
                                } finally {
                                    if (!outBmp.isRecycled) {
                                        outBmp.recycle()
                                    }
                                }
                            }
                        }
                    }

                    if (encodedFrames < 2) {
                        return AnimatedUpscaleOutcome.Failed(
                            "Animated upscale produced fewer than 2 frames ($encodedFrames)",
                        )
                    }
                    if (isCancelled()) {
                        return AnimatedUpscaleOutcome.Cancelled
                    }
                    val assembled = enc.finish(timestampMs)
                        ?: return AnimatedUpscaleOutcome.Failed("Failed to assemble animated WebP output")

                    val durationMs = (elapsedNowMs() - startMs).coerceAtLeast(0L)
                    EnhanceLog.i(
                        "Upscaled anim ${header.width}x${header.height}->${outW}x${outH}: " +
                            "backend=$resolvedBackend, model=$resolvedModelId, frames=${header.frameCount}, " +
                            "encoded=$encodedFrames, skippedDup=$skippedDuplicates, bytes=${assembled.size}, durationMs=$durationMs",
                    )
                    return AnimatedUpscaleOutcome.Success(
                        encodedBytes = assembled,
                        modelId = resolvedModelId,
                        backend = resolvedBackend,
                        width = outW,
                        height = outH,
                        frameCount = header.frameCount,
                        encodedFrames = encodedFrames,
                        skippedDuplicates = skippedDuplicates,
                        durationMs = durationMs,
                    )
                }
            } finally {
                if (!srcBitmap.isRecycled) {
                    srcBitmap.recycle()
                }
            }
        }
    }

    private fun elapsedNowMs(): Long {
        return try {
            SystemClock.elapsedRealtime()
        } catch (_: Throwable) {
            System.currentTimeMillis()
        }
    }
}
