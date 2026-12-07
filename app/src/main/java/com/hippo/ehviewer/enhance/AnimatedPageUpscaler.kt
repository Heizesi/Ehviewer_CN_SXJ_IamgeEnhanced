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
import java.io.File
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
        val outputFile: File? = null,
        val encodedByteCount: Long = encodedBytes.size.toLong(),
        val interpolatedFrames: Int = 0,
    ) : AnimatedUpscaleOutcome() {
        override fun toString(): String {
            return "Success(modelId=$modelId, scale=${scale}x, backend=$backend, ${width}x$height, " +
                "frames=$encodedFrames/$frameCount, vfi=$interpolatedFrames, skipped=$skippedDuplicates, refHits=$reusedRefFrames, " +
                "roi=$roiFrames, partial=$partialTileFrames, full=$fullFrames, gme=$motionCompensatedFrames, " +
                "tiles=$inferredTiles/$baselineTiles, bytes=$encodedByteCount, file=${outputFile != null}, durationMs=$durationMs)"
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
    private val EMPTY_BYTES = ByteArray(0)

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
        frameInterpolation: Boolean = false,
        frameInterpolator: FrameInterpolator? = null,
    ): AnimatedUpscaleOutcome {
        return upscaleInternal(
            sourceBytes = sourceBytes,
            sourceFile = null,
            outputFile = null,
            defaultModelId = defaultModelId,
            checkSourceDownsample = checkSourceDownsample,
            screenWidth = screenWidth,
            screenHeight = screenHeight,
            evaluateGuard = evaluateGuard,
            upscaleFrameSync = upscaleFrameSync,
            isCancelled = isCancelled,
            tileUpscaler = tileUpscaler,
            modelSpec = modelSpec,
            perfMode = perfMode,
            onFirstCompileNotice = onFirstCompileNotice,
            targetScale = targetScale,
            executionPlanResolver = executionPlanResolver,
            frameInterpolation = frameInterpolation,
            frameInterpolator = frameInterpolator,
        )
    }

    @JvmOverloads
    fun upscaleToFile(
        outputFile: File,
        sourceBytes: ByteArray? = null,
        sourceFile: File? = null,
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
        frameInterpolation: Boolean = false,
        frameInterpolator: FrameInterpolator? = null,
    ): AnimatedUpscaleOutcome {
        return upscaleInternal(
            sourceBytes = sourceBytes,
            sourceFile = sourceFile,
            outputFile = outputFile,
            defaultModelId = defaultModelId,
            checkSourceDownsample = checkSourceDownsample,
            screenWidth = screenWidth,
            screenHeight = screenHeight,
            evaluateGuard = evaluateGuard,
            upscaleFrameSync = upscaleFrameSync,
            isCancelled = isCancelled,
            tileUpscaler = tileUpscaler,
            modelSpec = modelSpec,
            perfMode = perfMode,
            onFirstCompileNotice = onFirstCompileNotice,
            targetScale = targetScale,
            executionPlanResolver = executionPlanResolver,
            frameInterpolation = frameInterpolation,
            frameInterpolator = frameInterpolator,
        )
    }

    private fun upscaleInternal(
        sourceBytes: ByteArray?,
        sourceFile: File?,
        outputFile: File?,
        defaultModelId: String,
        checkSourceDownsample: Boolean,
        screenWidth: Int,
        screenHeight: Int,
        evaluateGuard: (width: Int, height: Int, frameCount: Int, downsampled: Boolean) -> SizeGuardDecision,
        upscaleFrameSync: (Bitmap, () -> Boolean) -> UpscaleOutcome,
        isCancelled: () -> Boolean,
        tileUpscaler: PageUpscaler?,
        modelSpec: EnhanceModelSpec?,
        perfMode: String,
        onFirstCompileNotice: (() -> Unit)?,
        targetScale: Int,
        executionPlanResolver: ((Int) -> ModelExecutionPlan?)?,
        frameInterpolation: Boolean,
        frameInterpolator: FrameInterpolator?,
    ): AnimatedUpscaleOutcome {
        if (isCancelled()) {
            return AnimatedUpscaleOutcome.Cancelled
        }
        val sourceLenLong: Long = when {
            sourceFile != null -> sourceFile.length()
            sourceBytes != null -> sourceBytes.size.toLong()
            else -> return AnimatedUpscaleOutcome.Failed("Missing animated source")
        }
        if (checkSourceDownsample && sourceLenLong > ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES.toLong()) {
            return AnimatedUpscaleOutcome.Skipped(GuardSkipReason.ALREADY_DOWNSAMPLED)
        }
        val startMs = elapsedNowMs()

        val decoder = when {
            sourceFile != null -> NativeAnimBridge.openDecoder(sourceFile)
            sourceBytes != null -> NativeAnimBridge.openDecoder(sourceBytes)
            else -> null
        } ?: return AnimatedUpscaleOutcome.Failed("Unsupported or corrupt animated source")

        decoder.use { dec ->
            val header = dec.header
            val clampedSrcBytes = sourceLenLong.coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
            val sourceDownsampled = checkSourceDownsample && ImageSizeGuard.wouldImageDecodeDownsample(
                width = header.width,
                height = header.height,
                sourceBytes = clampedSrcBytes,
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
            val vfiActive = frameInterpolation && frameInterpolator != null && header.frameCount >= 2
            val estFps = if (vfiActive) 48f else 24f
            val encoder = if (outputFile != null) {
                NativeAnimBridge.openVideoEncoderToFile(outputFile, outW, outH, header.loopCount, estFps)
            } else {
                NativeAnimBridge.openVideoEncoder(outW, outH, header.loopCount, estFps)
            } ?: return AnimatedUpscaleOutcome.Failed("Failed to initialize MP4 video encoder")

            val srcBitmap = try {
                createBitmap(header.width, header.height)
            } catch (oom: OutOfMemoryError) {
                encoder.close()
                return AnimatedUpscaleOutcome.Failed(
                    "OOM allocating ${header.width}x${header.height} frame buffer: ${oom.message}",
                )
            }

            val vfiPrevSrc: Bitmap? = if (vfiActive) {
                try {
                    createBitmap(header.width, header.height)
                } catch (_: OutOfMemoryError) {
                    null
                }
            } else {
                null
            }

            val refRing = try {
                ReferenceFrameRing.create(header.width, header.height, resolvedScale)
            } catch (oom: OutOfMemoryError) {
                if (vfiPrevSrc != null && !vfiPrevSrc.isRecycled) vfiPrevSrc.recycle()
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

            var succeededFileOutput = false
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
                        var vfiMs = 0L
                        var interpolatedFrames = 0
                        var hasVfiPrev = false
                        var vfiPrevSig = 0L
                        var vfiPrevPtsMs = 0
                        var vfiPrevRefSlotIdx = -1
                        var lastEncodedSlotIdx = -1
                        var resolvedModelId = defaultModelId
                        var resolvedBackend = EnhanceBackend.ORT_CPU

                        fun emitFrameWithOptionalVfi(
                            outHighRes: Bitmap,
                            outSlotIdx: Int,
                            curSrc1x: Bitmap,
                            curSig1x: Long,
                            curPtsMs: Int,
                            dirtyX: Int,
                            dirtyY: Int,
                            dirtyW: Int,
                            dirtyH: Int,
                        ): Boolean {
                            if (vfiPrevSrc != null && frameInterpolator != null && hasVfiPrev) {
                                val vfiT0 = elapsedNowMs()
                                val dt = curPtsMs - vfiPrevPtsMs
                                val subdivs = VfiGatePolicy.shouldInterpolatePair(
                                    prevSrc = vfiPrevSrc,
                                    prevSignature = vfiPrevSig,
                                    curSrc = curSrc1x,
                                    curSignature = curSig1x,
                                    intervalMs = dt,
                                    format = header.format,
                                )
                                val emitted = if (subdivs > 1) {
                                    val prevHighResFallback = if (vfiPrevRefSlotIdx >= 0 && vfiPrevRefSlotIdx != outSlotIdx) {
                                        ring.getSlot(vfiPrevRefSlotIdx)?.takeIf { it.populated }?.refOut
                                    } else {
                                        null
                                    }
                                    enc.addFrameWithVfiTransition(
                                        prevHighResFallback = prevHighResFallback,
                                        curHighResBitmap = outHighRes,
                                        prevTimestampMs = vfiPrevPtsMs,
                                        curTimestampMs = curPtsMs,
                                        subdivisions = subdivs,
                                        flowEstimator = { timestep ->
                                            frameInterpolator.estimateFlowAndMask(
                                                prevSrc = vfiPrevSrc,
                                                curSrc = curSrc1x,
                                                timestep = timestep,
                                                perfMode = perfMode,
                                                isCancelled = isCancelled,
                                                onFirstCompileNotice = onFirstCompileNotice,
                                            )
                                        },
                                        quality = ANIM_WEBP_QUALITY,
                                    )
                                } else {
                                    if (enc.addFrame(
                                            frameBitmap = outHighRes,
                                            timestampMs = curPtsMs,
                                            quality = ANIM_WEBP_QUALITY,
                                            dirtyX = dirtyX,
                                            dirtyY = dirtyY,
                                            dirtyW = dirtyW,
                                            dirtyH = dirtyH,
                                        )
                                    ) {
                                        1
                                    } else {
                                        -1
                                    }
                                }
                                vfiMs += (elapsedNowMs() - vfiT0).coerceAtLeast(0L)
                                if (emitted <= 0) {
                                    return false
                                }
                                encodedFrames += emitted
                                interpolatedFrames += (emitted - 1).coerceAtLeast(0)
                            } else {
                                if (!enc.addFrame(
                                        frameBitmap = outHighRes,
                                        timestampMs = curPtsMs,
                                        quality = ANIM_WEBP_QUALITY,
                                        dirtyX = dirtyX,
                                        dirtyY = dirtyY,
                                        dirtyW = dirtyW,
                                        dirtyH = dirtyH,
                                    )
                                ) {
                                    return false
                                }
                                encodedFrames++
                            }

                            if (vfiPrevSrc != null) {
                                TemporalFrameAnalyzer.copyOrShiftBitmap(curSrc1x, vfiPrevSrc, 0, 0)
                                vfiPrevSig = curSig1x
                                vfiPrevPtsMs = curPtsMs
                                vfiPrevRefSlotIdx = outSlotIdx
                                hasVfiPrev = true
                            }
                            return true
                        }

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
                                    if (!emitFrameWithOptionalVfi(
                                            outHighRes = hitSlot.refOut,
                                            outSlotIdx = hitSlot.index,
                                            curSrc1x = srcBitmap,
                                            curSig1x = curSig,
                                            curPtsMs = timestampMs,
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
                                    if (isCancelled()) {
                                        return AnimatedUpscaleOutcome.Cancelled
                                    }
                                    ring.markLastEmitted(hitSlot.index)
                                    lastEncodedSlotIdx = hitSlot.index
                                    reusedRefFrames++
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

                                            if (!emitFrameWithOptionalVfi(
                                                    outHighRes = targetSlot.refOut,
                                                    outSlotIdx = targetSlot.index,
                                                    curSrc1x = srcBitmap,
                                                    curSig1x = curSig,
                                                    curPtsMs = timestampMs,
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
                                            if (isCancelled()) {
                                                return AnimatedUpscaleOutcome.Cancelled
                                            }

                                            ring.markLastEmitted(targetSlot.index)
                                            lastEncodedSlotIdx = targetSlot.index
                                            inferredTiles += outcome.tileCount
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

                        // Loop-closure VFI bridge (Frame N-1 -> Frame 0) for seamless looping animations.
                        if (vfiPrevSrc != null && frameInterpolator != null && hasVfiPrev &&
                            header.loopCount != 1 && ring.maxSlots >= 2
                        ) {
                            val goldenSlot0 = ring.getSlot(0)
                            val holdDt = timestampMs - vfiPrevPtsMs
                            if (goldenSlot0 != null && goldenSlot0.populated && holdDt > 0) {
                                val vfiT0 = elapsedNowMs()
                                val bridgeSubdivs = VfiGatePolicy.shouldInterpolatePair(
                                    prevSrc = vfiPrevSrc,
                                    prevSignature = vfiPrevSig,
                                    curSrc = goldenSlot0.anchorSrc,
                                    curSignature = goldenSlot0.signature,
                                    intervalMs = holdDt,
                                    format = header.format,
                                )
                                if (bridgeSubdivs > 1) {
                                    val prevHighResFallback = if (vfiPrevRefSlotIdx >= 0 && vfiPrevRefSlotIdx != 0) {
                                        ring.getSlot(vfiPrevRefSlotIdx)?.takeIf { it.populated }?.refOut
                                    } else {
                                        null
                                    }
                                    val bridgeAdded = enc.addLoopBridgeVfiFrames(
                                        lastHighResFallback = prevHighResFallback,
                                        firstHighResBitmap = goldenSlot0.refOut,
                                        lastTimestampMs = vfiPrevPtsMs,
                                        endTimestampMs = timestampMs,
                                        subdivisions = bridgeSubdivs,
                                        flowEstimator = { timestep ->
                                            frameInterpolator.estimateFlowAndMask(
                                                prevSrc = vfiPrevSrc,
                                                curSrc = goldenSlot0.anchorSrc,
                                                timestep = timestep,
                                                perfMode = perfMode,
                                                isCancelled = isCancelled,
                                                onFirstCompileNotice = onFirstCompileNotice,
                                            )
                                        },
                                        quality = ANIM_WEBP_QUALITY,
                                    )
                                    if (bridgeAdded > 0) {
                                        encodedFrames += bridgeAdded
                                        interpolatedFrames += bridgeAdded
                                    }
                                }
                                vfiMs += (elapsedNowMs() - vfiT0).coerceAtLeast(0L)
                            }
                            if (isCancelled()) {
                                return AnimatedUpscaleOutcome.Cancelled
                            }
                        }
                        val assembledBytes: ByteArray
                        val totalOutBytes: Long
                        if (outputFile != null) {
                            val written = enc.finishToFile(timestampMs)
                            if (written <= 0L) {
                                return AnimatedUpscaleOutcome.Failed("Failed streaming MP4 video output to file")
                            }
                            assembledBytes = EMPTY_BYTES
                            totalOutBytes = written
                            succeededFileOutput = true
                        } else {
                            val mem = enc.finish(timestampMs)
                                ?: return AnimatedUpscaleOutcome.Failed("Failed to assemble MP4 video output")
                            assembledBytes = mem
                            totalOutBytes = mem.size.toLong()
                        }
                        val encStats = enc.stats()
                        val rectAreaPct = String.format(Locale.US, "%.1f", encStats.rectAreaPercent)

                        val durationMs = (elapsedNowMs() - startMs).coerceAtLeast(0L)
                        EnhanceLog.i(
                            "Upscaled anim ${header.width}x${header.height}->${outW}x${outH}: " +
                                "backend=$resolvedBackend, model=$resolvedModelId, frames=${header.frameCount}, " +
                                "encoded=$encodedFrames(vfi=$interpolatedFrames), skippedDup=$skippedDuplicates, refHits=$reusedRefFrames, " +
                                "roiFrames=$roiFrames, pFrames=$partialTileFrames, iFrames=$fullFrames(masked=$maskedFullFrames), " +
                                "gmeFrames=$motionCompensatedFrames, tiles=$inferredTiles/$baselineTiles, " +
                                "slots=${ring.maxSlots}, bytes=$totalOutBytes, file=${outputFile != null}, decodeMs=$decodeMs, " +
                                "analyzeMs=$analyzeMs, inferMs=$inferMs, vfiMs=$vfiMs, encodeWorkerMs=${encStats.encodeWorkerMs}, " +
                                "encodeWaitMs=${encStats.encodeWaitMs}, rectArea=$rectAreaPct%, durationMs=$durationMs",
                        )
                        return AnimatedUpscaleOutcome.Success(
                            encodedBytes = assembledBytes,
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
                            outputFile = outputFile,
                            encodedByteCount = totalOutBytes,
                            interpolatedFrames = interpolatedFrames,
                        )
                    }
                }
            } finally {
                if (outputFile != null && !succeededFileOutput && outputFile.exists()) {
                    try {
                        outputFile.delete()
                    } catch (_: Throwable) {
                    }
                }
                if (vfiPrevSrc != null && !vfiPrevSrc.isRecycled) {
                    vfiPrevSrc.recycle()
                }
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
