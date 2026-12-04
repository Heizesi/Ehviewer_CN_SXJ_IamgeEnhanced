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
import java.util.Locale

sealed class AnimatedUpscaleOutcome {
    data class Success @JvmOverloads constructor(
        val encodedBytes: ByteArray,
        val modelId: String,
        val backend: EnhanceBackend,
        val width: Int,
        val height: Int,
        val frameCount: Int,
        val encodedFrames: Int,
        val skippedDuplicates: Int,
        val durationMs: Long,
        val reusedRefFrames: Int = 0,
        val roiFrames: Int = 0,
        val partialTileFrames: Int = 0,
        val fullFrames: Int = 0,
        val motionCompensatedFrames: Int = 0,
        val inferredTiles: Int = 0,
        val baselineTiles: Int = 0,
        val scale: Int = EnhanceConfig.FIXED_SCALE,
    ) : AnimatedUpscaleOutcome() {
        override fun toString(): String {
            return "Success(modelId=$modelId, scale=${scale}x, backend=$backend, ${width}x$height, " +
                "frames=$encodedFrames/$frameCount, skipped=$skippedDuplicates, refHits=$reusedRefFrames, " +
                "roi=$roiFrames, partial=$partialTileFrames, full=$fullFrames, gme=$motionCompensatedFrames, " +
                "tiles=$inferredTiles/$baselineTiles, bytes=${encodedBytes.size}, durationMs=$durationMs)"
        }
    }

    data class Skipped(val reason: GuardSkipReason) : AnimatedUpscaleOutcome()
    object Cancelled : AnimatedUpscaleOutcome()
    data class Failed(val message: String) : AnimatedUpscaleOutcome()
}

/**
 * Video-codec-inspired streaming 2x super-resolution pipeline for animated GIF and Animated WebP.
 *
 * Combines format-adaptive 8x8 dither-tolerant diffing, drift-free anchor reference ring caching
 * (Golden + recent poses), global integer pan compensation (GME), single-tile dynamic ROI fast-path,
 * 2D Partition-of-Unity partial tile blending, and zero-allocation incremental WebP delta encoding.
 */
object AnimatedPageUpscaler {

    const val ANIM_WEBP_QUALITY = 90

    @JvmOverloads
    fun upscale(
        sourceBytes: ByteArray,
        defaultModelId: String,
        checkSourceDownsample: Boolean,
        screenWidth: Int,
        screenHeight: Int,
        evaluateGuard: (width: Int, height: Int, frameCount: Int, downsampled: Boolean) -> SizeGuardDecision,
        upscaleFrameSync: (Bitmap, () -> Boolean) -> UpscaleOutcome,
        isCancelled: () -> Boolean,
        tileUpscaler: PageUpscaler? = null,
        modelSpec: EnhanceModelSpec? = null,
        perfMode: String = EnhanceConfig.PERF_MODE_BURST,
        onFirstCompileNotice: (() -> Unit)? = null,
        targetScale: Int = 0,
        executionPlanResolver: ((Int) -> ModelExecutionPlan?)? = null,
    ): AnimatedUpscaleOutcome {
        if (isCancelled()) {
            return AnimatedUpscaleOutcome.Cancelled
        }
        if (checkSourceDownsample && sourceBytes.size > ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES) {
            return AnimatedUpscaleOutcome.Skipped(GuardSkipReason.ALREADY_DOWNSAMPLED)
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
                animated = true,
            )
            val guard = evaluateGuard(header.width, header.height, header.frameCount, sourceDownsampled)
            if (!guard.allowed) {
                return AnimatedUpscaleOutcome.Skipped(guard.reason)
            }
            if (isCancelled()) {
                return AnimatedUpscaleOutcome.Cancelled
            }

            val resolvedScale = when {
                guard.resolvedScale in 2..4 -> guard.resolvedScale
                targetScale in 2..4 -> targetScale
                else -> EnhanceConfig.FIXED_SCALE
            }
            val execPlan = executionPlanResolver?.invoke(resolvedScale)
            val effectiveSpec = execPlan?.primarySpec ?: modelSpec
            val canTilePlan = tileUpscaler != null && (
                execPlan != null ||
                    (effectiveSpec != null && (effectiveSpec.scale == resolvedScale || effectiveSpec.scale == 4))
                )
            val maskDilationBlocks = TemporalFrameAnalyzer.resolveMaskDilationBlocks(effectiveSpec?.architecture)

            val outW = header.width * resolvedScale
            val outH = header.height * resolvedScale
            val encoder = NativeAnimBridge.openEncoder(outW, outH, header.loopCount)
                ?: return AnimatedUpscaleOutcome.Failed("Failed to initialize animated WebP encoder")

            val srcBitmap = try {
                createBitmap(header.width, header.height)
            } catch (oom: OutOfMemoryError) {
                encoder.close()
                return AnimatedUpscaleOutcome.Failed(
                    "OOM allocating ${header.width}x${header.height} frame buffer: ${oom.message}",
                )
            }

            val refRing = try {
                ReferenceFrameRing.create(header.width, header.height, resolvedScale)
            } catch (oom: OutOfMemoryError) {
                if (!srcBitmap.isRecycled) srcBitmap.recycle()
                encoder.close()
                return AnimatedUpscaleOutcome.Failed(
                    "OOM allocating reference frame ring: ${oom.message}",
                )
            }

            val geom = when {
                canTilePlan && execPlan != null ->
                    tileUpscaler!!.resolveExecutionTileGeometry(execPlan, perfMode, onFirstCompileNotice)

                canTilePlan ->
                    tileUpscaler!!.resolveTileGeometry(effectiveSpec!!, perfMode, onFirstCompileNotice, resolvedScale)

                else -> {
                    val effTile = (effectiveSpec?.tileSize ?: EnhanceModelSpec.DEFAULT_TILE_SIZE).coerceAtLeast(32)
                    val effOverlap = TilePlan.clampOverlapIn(effTile, effectiveSpec?.overlap ?: EnhanceModelSpec.DEFAULT_OVERLAP)
                    TileGeometry(effTile, effOverlap, effOverlap * resolvedScale, resolvedScale)
                }
            }
            val gridTilePlan = TilePlan.create(header.width, header.height, geom.tileSize, geom.overlapIn, scale = resolvedScale)
            val baselineTilesPerFrame = if (canTilePlan && execPlan is ModelExecutionPlan.TwoPass2x && resolvedScale in 3..4) {
                val p1Geom = tileUpscaler!!.resolveTileGeometry(execPlan.spec2x, perfMode, onFirstCompileNotice, 2)
                TilePlan.create(header.width, header.height, p1Geom.tileSize, p1Geom.overlapIn, scale = 2).tileCount +
                    gridTilePlan.tileCount
            } else {
                gridTilePlan.tileCount
            }

            try {
                encoder.use { enc ->
                    refRing.use { ring ->
                        var timestampMs = 0
                        var sourceFrameIdx = 0
                        var encodedFrames = 0
                        var skippedDuplicates = 0
                        var reusedRefFrames = 0
                        var roiFrames = 0
                        var partialTileFrames = 0
                        var fullFrames = 0
                        var maskedFullFrames = 0
                        var motionCompensatedFrames = 0
                        var inferredTiles = 0
                        var baselineTiles = 0
                        var decodeMs = 0L
                        var analyzeMs = 0L
                        var inferMs = 0L
                        var lastEncodedSlotIdx = -1
                        var resolvedModelId = defaultModelId
                        var resolvedBackend = EnhanceBackend.ORT_CPU

                        while (true) {
                            if (isCancelled()) {
                                return AnimatedUpscaleOutcome.Cancelled
                            }
                            val decT0 = elapsedNowMs()
                            val meta = dec.nextFrame(srcBitmap) ?: break
                            decodeMs += (elapsedNowMs() - decT0).coerceAtLeast(0L)
                            val curFrameIdx = sourceFrameIdx++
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

                            val anaT0 = elapsedNowMs()
                            val curSig = TemporalFrameAnalyzer.computeSignature(srcBitmap)
                            val isLastSourceFrame = curFrameIdx >= header.frameCount - 1
                            val allowCoalesce = !(encodedFrames == 1 && isLastSourceFrame)
                            val plan = TemporalFrameAnalyzer.planFrame(
                                curSrc = srcBitmap,
                                curSignature = curSig,
                                ring = ring,
                                format = header.format,
                                tilePlan = gridTilePlan,
                                allowCoalesce = allowCoalesce,
                                enableGmeAndRoi = canTilePlan,
                                maskDilationBlocks = maskDilationBlocks,
                            )
                            analyzeMs += (elapsedNowMs() - anaT0).coerceAtLeast(0L)

                            when (plan) {
                                is FrameExecutionPlan.CoalesceWithPrevious -> {
                                    skippedDuplicates++
                                    baselineTiles += baselineTilesPerFrame
                                    timestampMs += meta.delayMs
                                }

                                is FrameExecutionPlan.ReferenceSlotHit -> {
                                    baselineTiles += baselineTilesPerFrame
                                    val hitSlot = ring.getSlot(plan.refSlotIndex)
                                        ?: return AnimatedUpscaleOutcome.Failed("Missing reference slot ${plan.refSlotIndex}")
                                    if (!enc.addFrame(
                                            frameBitmap = hitSlot.refOut,
                                            timestampMs = timestampMs,
                                            quality = ANIM_WEBP_QUALITY,
                                            dirtyX = 0,
                                            dirtyY = 0,
                                            dirtyW = outW,
                                            dirtyH = outH,
                                        )
                                    ) {
                                        return AnimatedUpscaleOutcome.Failed(
                                            "Failed encoding reference hit frame $encodedFrames at ts=$timestampMs",
                                        )
                                    }
                                    ring.markLastEmitted(hitSlot.index)
                                    lastEncodedSlotIdx = hitSlot.index
                                    reusedRefFrames++
                                    encodedFrames++
                                    timestampMs += meta.delayMs
                                }

                                is FrameExecutionPlan.FullKeyframe,
                                is FrameExecutionPlan.BlockMotionWarpOnly,
                                is FrameExecutionPlan.SingleTileRoi,
                                is FrameExecutionPlan.MultiTileRoiAtlas,
                                is FrameExecutionPlan.PartialGridTiles -> {
                                    baselineTiles += baselineTilesPerFrame
                                    val bm = plan.blockMotion
                                    val targetSlot = when {
                                        plan is FrameExecutionPlan.FullKeyframe && !plan.isMasked ->
                                            ring.acquireTargetForFullKeyframe()
                                        bm != null ->
                                            ring.acquireTargetFromBlockMotion(plan.refSlotIndex, bm)
                                        else ->
                                            ring.acquireTargetFromReference(plan.refSlotIndex, plan.dx, plan.dy)
                                    }

                                    val infT0 = elapsedNowMs()
                                    val outcome = if (plan is FrameExecutionPlan.BlockMotionWarpOnly) {
                                        UpscaleOutcome.Success(
                                            bitmap = targetSlot.refOut,
                                            backend = resolvedBackend,
                                            durationMs = 0L,
                                            tileCount = 0,
                                            modelId = resolvedModelId,
                                            scale = resolvedScale,
                                        )
                                    } else if (canTilePlan) {
                                        if (execPlan != null) {
                                            tileUpscaler!!.upscalePlanInto(
                                                srcBitmap = srcBitmap,
                                                dstBitmap = targetSlot.refOut,
                                                plan = plan,
                                                execPlan = execPlan,
                                                perfMode = perfMode,
                                                isCancelled = isCancelled,
                                                onFirstCompileNotice = onFirstCompileNotice,
                                            )
                                        } else {
                                            tileUpscaler!!.upscaleInto(
                                                srcBitmap = srcBitmap,
                                                dstBitmap = targetSlot.refOut,
                                                plan = plan,
                                                spec = effectiveSpec!!,
                                                perfMode = perfMode,
                                                isCancelled = isCancelled,
                                                onFirstCompileNotice = onFirstCompileNotice,
                                                targetScale = resolvedScale,
                                            )
                                        }
                                    } else {
                                        val legacyOutcome = if (tileUpscaler != null && execPlan != null) {
                                            tileUpscaler.upscaleWithPlan(
                                                srcBitmap = srcBitmap,
                                                execPlan = execPlan,
                                                perfMode = perfMode,
                                                isCancelled = isCancelled,
                                                onFirstCompileNotice = onFirstCompileNotice,
                                            )
                                        } else {
                                            upscaleFrameSync(srcBitmap, isCancelled)
                                        }
                                        if (legacyOutcome is UpscaleOutcome.Success) {
                                            try {
                                                TemporalFrameAnalyzer.copyOrShiftBitmap(
                                                    legacyOutcome.bitmap,
                                                    targetSlot.refOut,
                                                    0,
                                                    0,
                                                )
                                                targetSlot.refOut.setHasAlpha(legacyOutcome.bitmap.hasAlpha())
                                            } finally {
                                                if (!legacyOutcome.bitmap.isRecycled &&
                                                    legacyOutcome.bitmap !== targetSlot.refOut
                                                ) {
                                                    legacyOutcome.bitmap.recycle()
                                                }
                                            }
                                            legacyOutcome.copy(
                                                bitmap = targetSlot.refOut,
                                                tileCount = baselineTilesPerFrame,
                                            )
                                        } else {
                                            legacyOutcome
                                        }
                                    }
                                    inferMs += (elapsedNowMs() - infT0).coerceAtLeast(0L)

                                    when (outcome) {
                                        is UpscaleOutcome.Cancelled -> return AnimatedUpscaleOutcome.Cancelled
                                        is UpscaleOutcome.Failed -> return AnimatedUpscaleOutcome.Failed(outcome.reason)
                                        is UpscaleOutcome.Success -> {
                                            if (isCancelled()) {
                                                return AnimatedUpscaleOutcome.Cancelled
                                            }
                                            when (plan) {
                                                is FrameExecutionPlan.FullKeyframe -> {
                                                    if (plan.isMasked && plan.diff != null) {
                                                        TemporalFrameAnalyzer.updateAnchorDirtyBlocks(
                                                            srcBitmap,
                                                            targetSlot.anchorSrc,
                                                            plan.diff,
                                                            targetSlot.warpChainAge,
                                                        )
                                                        maskedFullFrames++
                                                    } else {
                                                        TemporalFrameAnalyzer.copyOrShiftBitmap(
                                                            srcBitmap,
                                                            targetSlot.anchorSrc,
                                                            0,
                                                            0,
                                                        )
                                                    }
                                                    targetSlot.signature = curSig
                                                    fullFrames++
                                                }

                                                is FrameExecutionPlan.BlockMotionWarpOnly -> {
                                                    targetSlot.signature = curSig
                                                    motionCompensatedFrames++
                                                }

                                                is FrameExecutionPlan.SingleTileRoi -> {
                                                    if (plan.blockMotion != null) {
                                                        TemporalFrameAnalyzer.updateAnchorDirtyBlocks(
                                                            srcBitmap,
                                                            targetSlot.anchorSrc,
                                                            plan.diff,
                                                            targetSlot.warpChainAge,
                                                        )
                                                        motionCompensatedFrames++
                                                    } else {
                                                        val r = plan.roi
                                                        TemporalFrameAnalyzer.copyBitmapRegion(
                                                            srcBitmap,
                                                            targetSlot.anchorSrc,
                                                            r.coreSrcX0,
                                                            r.coreSrcY0,
                                                            r.coreSrcX1 - r.coreSrcX0,
                                                            r.coreSrcY1 - r.coreSrcY0,
                                                        )
                                                    }
                                                    targetSlot.signature = curSig
                                                    roiFrames++
                                                }

                                                is FrameExecutionPlan.MultiTileRoiAtlas -> {
                                                    TemporalFrameAnalyzer.updateAnchorDirtyBlocks(
                                                        srcBitmap,
                                                        targetSlot.anchorSrc,
                                                        plan.diff,
                                                        targetSlot.warpChainAge,
                                                    )
                                                    targetSlot.signature = curSig
                                                    roiFrames++
                                                    if (plan.blockMotion != null) {
                                                        motionCompensatedFrames++
                                                    }
                                                }

                                                is FrameExecutionPlan.PartialGridTiles -> {
                                                    TemporalFrameAnalyzer.updateAnchorDirtyBlocks(
                                                        srcBitmap,
                                                        targetSlot.anchorSrc,
                                                        plan.diff,
                                                        targetSlot.warpChainAge,
                                                    )
                                                    targetSlot.signature = curSig
                                                    partialTileFrames++
                                                    if (plan.dx != 0 || plan.dy != 0 || plan.blockMotion != null) {
                                                        motionCompensatedFrames++
                                                    }
                                                }

                                                else -> Unit
                                            }
                                            targetSlot.populated = true

                                            val samePicBase = plan.refSlotIndex >= 0 &&
                                                plan.refSlotIndex == lastEncodedSlotIdx &&
                                                plan.dx == 0 &&
                                                plan.dy == 0
                                            val dirtyRectX: Int
                                            val dirtyRectY: Int
                                            val dirtyRectW: Int
                                            val dirtyRectH: Int
                                            if (!samePicBase) {
                                                dirtyRectX = 0
                                                dirtyRectY = 0
                                                dirtyRectW = outW
                                                dirtyRectH = outH
                                            } else if (plan is FrameExecutionPlan.FullKeyframe) {
                                                if (plan.isMasked && plan.encoderDirtyW > 0 && plan.encoderDirtyH > 0) {
                                                    dirtyRectX = plan.encoderDirtyX
                                                    dirtyRectY = plan.encoderDirtyY
                                                    dirtyRectW = plan.encoderDirtyW
                                                    dirtyRectH = plan.encoderDirtyH
                                                } else {
                                                    dirtyRectX = 0
                                                    dirtyRectY = 0
                                                    dirtyRectW = outW
                                                    dirtyRectH = outH
                                                }
                                            } else if (plan is FrameExecutionPlan.BlockMotionWarpOnly &&
                                                plan.encoderDirtyW > 0 && plan.encoderDirtyH > 0
                                            ) {
                                                dirtyRectX = plan.encoderDirtyX
                                                dirtyRectY = plan.encoderDirtyY
                                                dirtyRectW = plan.encoderDirtyW
                                                dirtyRectH = plan.encoderDirtyH
                                            } else if (plan is FrameExecutionPlan.SingleTileRoi &&
                                                plan.roi.encoderDirtyW > 0 && plan.roi.encoderDirtyH > 0
                                            ) {
                                                dirtyRectX = plan.roi.encoderDirtyX
                                                dirtyRectY = plan.roi.encoderDirtyY
                                                dirtyRectW = plan.roi.encoderDirtyW
                                                dirtyRectH = plan.roi.encoderDirtyH
                                            } else if (plan is FrameExecutionPlan.MultiTileRoiAtlas &&
                                                plan.encoderDirtyW > 0 && plan.encoderDirtyH > 0
                                            ) {
                                                dirtyRectX = plan.encoderDirtyX
                                                dirtyRectY = plan.encoderDirtyY
                                                dirtyRectW = plan.encoderDirtyW
                                                dirtyRectH = plan.encoderDirtyH
                                            } else if (plan is FrameExecutionPlan.PartialGridTiles &&
                                                plan.encoderDirtyW > 0 && plan.encoderDirtyH > 0
                                            ) {
                                                dirtyRectX = plan.encoderDirtyX
                                                dirtyRectY = plan.encoderDirtyY
                                                dirtyRectW = plan.encoderDirtyW
                                                dirtyRectH = plan.encoderDirtyH
                                            } else {
                                                dirtyRectX = 0
                                                dirtyRectY = 0
                                                dirtyRectW = outW
                                                dirtyRectH = outH
                                            }

                                            if (!enc.addFrame(
                                                    frameBitmap = targetSlot.refOut,
                                                    timestampMs = timestampMs,
                                                    quality = ANIM_WEBP_QUALITY,
                                                    dirtyX = dirtyRectX,
                                                    dirtyY = dirtyRectY,
                                                    dirtyW = dirtyRectW,
                                                    dirtyH = dirtyRectH,
                                                )
                                            ) {
                                                return AnimatedUpscaleOutcome.Failed(
                                                    "Failed encoding animated frame $encodedFrames at ts=$timestampMs",
                                                )
                                            }

                                            ring.markLastEmitted(targetSlot.index)
                                            lastEncodedSlotIdx = targetSlot.index
                                            inferredTiles += outcome.tileCount
                                            encodedFrames++
                                            resolvedModelId = outcome.modelId
                                            resolvedBackend = outcome.backend
                                            timestampMs += meta.delayMs
                                        }
                                    }
                                }
                            }
                        }

                        // Ensure >= 2 encoded frames if a dithered static multi-frame source coalesced down to 1 frame.
                        if (encodedFrames == 1 && lastEncodedSlotIdx >= 0) {
                            val holdSlot = ring.getSlot(lastEncodedSlotIdx)
                            if (holdSlot != null && holdSlot.populated) {
                                val holdTs = (timestampMs - 50).coerceAtLeast(10)
                                if (enc.addFrame(holdSlot.refOut, holdTs, ANIM_WEBP_QUALITY, 0, 0, 0, 0)) {
                                    encodedFrames++
                                    timestampMs = holdTs + 50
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
                        val encStats = enc.stats()
                        val rectAreaPct = String.format(Locale.US, "%.1f", encStats.rectAreaPercent)

                        val durationMs = (elapsedNowMs() - startMs).coerceAtLeast(0L)
                        EnhanceLog.i(
                            "Upscaled anim ${header.width}x${header.height}->${outW}x${outH}: " +
                                "backend=$resolvedBackend, model=$resolvedModelId, frames=${header.frameCount}, " +
                                "encoded=$encodedFrames, skippedDup=$skippedDuplicates, refHits=$reusedRefFrames, " +
                                "roiFrames=$roiFrames, pFrames=$partialTileFrames, iFrames=$fullFrames(masked=$maskedFullFrames), " +
                                "gmeFrames=$motionCompensatedFrames, tiles=$inferredTiles/$baselineTiles, " +
                                "slots=${ring.maxSlots}, bytes=${assembled.size}, decodeMs=$decodeMs, " +
                                "analyzeMs=$analyzeMs, inferMs=$inferMs, encodeWorkerMs=${encStats.encodeWorkerMs}, " +
                                "encodeWaitMs=${encStats.encodeWaitMs}, rectArea=$rectAreaPct%, durationMs=$durationMs",
                        )
                        return AnimatedUpscaleOutcome.Success(
                            encodedBytes = assembled,
                            modelId = effectiveSpec?.familyId ?: resolvedModelId,
                            backend = resolvedBackend,
                            width = outW,
                            height = outH,
                            frameCount = header.frameCount,
                            encodedFrames = encodedFrames,
                            skippedDuplicates = skippedDuplicates,
                            durationMs = durationMs,
                            reusedRefFrames = reusedRefFrames,
                            roiFrames = roiFrames,
                            partialTileFrames = partialTileFrames,
                            fullFrames = fullFrames,
                            motionCompensatedFrames = motionCompensatedFrames,
                            inferredTiles = inferredTiles,
                            baselineTiles = baselineTiles,
                            scale = resolvedScale,
                        )
                    }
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
