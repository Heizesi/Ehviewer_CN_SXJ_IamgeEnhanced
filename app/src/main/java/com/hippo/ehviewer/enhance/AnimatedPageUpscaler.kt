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
import java.io.Closeable
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.ArrayDeque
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

            val sourceSlotCount = header.frameCount.coerceIn(2, 4)
            val sourceRing = try {
                SourceFrameRing.create(header.width, header.height, sourceSlotCount)
            } catch (oom: OutOfMemoryError) {
                encoder.close()
                return AnimatedUpscaleOutcome.Failed(
                    "OOM allocating ${header.width}x${header.height} source frame ring: ${oom.message}",
                )
            }

            val refRing = try {
                ReferenceFrameRing.create(header.width, header.height, resolvedScale)
            } catch (oom: OutOfMemoryError) {
                sourceRing.close()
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
            var vfiPrevSlot: SourceFrameSlot? = null
            try {
                sourceRing.use { sRing ->
                    AnimDecodePrefetcher(
                        decoder = dec,
                        ring = sRing,
                        isCancelled = isCancelled,
                        asyncPrefetch = header.frameCount >= 3,
                    ).use { decodePipe ->
                        encoder.use { enc ->
                            refRing.use { ring ->
                                AsyncAnimEncoderPipeline(
                                    encoder = enc,
                                    asyncWorker = header.frameCount >= 3,
                                ).use { encodePipe ->
                                    var timestampMs = 0
                                    var skippedDuplicates = 0
                                    var reusedRefFrames = 0
                                    var roiFrames = 0
                                    var partialTileFrames = 0
                                    var fullFrames = 0
                                    var maskedFullFrames = 0
                                    var motionCompensatedFrames = 0
                                    var inferredTiles = 0
                                    var baselineTiles = 0
                                    var analyzeMs = 0L
                                    var inferMs = 0L
                                    var vfiMs = 0L
                                    var submittedAnchorFrames = 0
                                    var hasVfiPrev = false
                                    var vfiPrevSig = 0L
                                    var vfiPrevPtsMs = 0
                                    var vfiPrevRefSlotIdx = -1
                                    var lastEncodedSlotIdx = -1
                                    var lastEncodedSlotVersion = -1L
                                    var lastDistinctDelayMs = Int.MAX_VALUE
                                    var bFramesSynthesized = 0
                                    var resolvedModelId = defaultModelId
                                    var resolvedBackend = EnhanceBackend.ORT_CPU

                                    fun submitBitmapToStage3(
                                        highResBitmap: Bitmap,
                                        acquireReadFence: () -> Unit,
                                        releaseReadFence: () -> Unit,
                                        slotIdx: Int,
                                        slotVersion: Long,
                                        curSlot: SourceFrameSlot,
                                        curPtsMs: Int,
                                        sameBaseAsPrev: Boolean,
                                        dirtyX: Int,
                                        dirtyY: Int,
                                        dirtyW: Int,
                                        dirtyH: Int,
                                        precomputedZeroDiffToVfiPrev: TemporalDiffResult?,
                                    ): Boolean {
                                        var subdivs = 1
                                        var vfiBundle: VfiFlowBundle? = null
                                        val prevSrcSlot = vfiPrevSlot
                                        if (vfiActive && frameInterpolator != null && hasVfiPrev && prevSrcSlot != null) {
                                            val vfiT0 = elapsedNowMs()
                                            val dt = curPtsMs - vfiPrevPtsMs
                                            subdivs = VfiGatePolicy.shouldInterpolatePair(
                                                prevSrc = prevSrcSlot.bitmap,
                                                prevSignature = vfiPrevSig,
                                                curSrc = curSlot.bitmap,
                                                curSignature = curSlot.signature,
                                                intervalMs = dt,
                                                format = header.format,
                                                precomputedDiff = precomputedZeroDiffToVfiPrev,
                                            )
                                            if (subdivs > 1 && dt >= 8 && submittedAnchorFrames > 0) {
                                                val bundle = encodePipe.acquireVfiBundle()
                                                var anySafe = false
                                                val steps = (subdivs - 1).coerceIn(1, 2)
                                                bundle.reset(steps)
                                                for (step in 1..steps) {
                                                    val t = step.toFloat() / subdivs.toFloat()
                                                    val field = frameInterpolator.estimateFlowAndMaskInto(
                                                        prevSrc = prevSrcSlot.bitmap,
                                                        curSrc = curSlot.bitmap,
                                                        timestep = t,
                                                        dstFlowRgba16f = bundle.flowBuf(step - 1),
                                                        dstMaskR8 = bundle.maskBuf(step - 1),
                                                        reusePreparedPair = step > 1,
                                                        perfMode = perfMode,
                                                        isCancelled = isCancelled,
                                                        onFirstCompileNotice = onFirstCompileNotice,
                                                    )
                                                    if (field != null && VfiGatePolicy.isFlowFieldSafe(field)) {
                                                        bundle.fields[step - 1] = field
                                                        anySafe = true
                                                    } else {
                                                        bundle.fields[step - 1] = null
                                                    }
                                                }
                                                if (anySafe) {
                                                    vfiBundle = bundle
                                                } else {
                                                    encodePipe.releaseVfiBundle(bundle)
                                                    subdivs = 1
                                                }
                                            } else {
                                                subdivs = 1
                                            }
                                            vfiMs += (elapsedNowMs() - vfiT0).coerceAtLeast(0L)
                                        }

                                        val prevHighResFallback = if (subdivs > 1 &&
                                            !enc.supportsTwoPhaseAsyncStage3 &&
                                            vfiPrevRefSlotIdx >= 0 &&
                                            vfiPrevRefSlotIdx != slotIdx
                                        ) {
                                            ring.getSlot(vfiPrevRefSlotIdx)?.takeIf { it.populated }?.refOut
                                        } else {
                                            null
                                        }

                                        if (!encodePipe.submitCustomBitmapFrame(
                                                bitmap = highResBitmap,
                                                acquireReadFence = acquireReadFence,
                                                releaseReadFence = releaseReadFence,
                                                prevHighResFallback = prevHighResFallback,
                                                prevTimestampMs = vfiPrevPtsMs,
                                                curTimestampMs = curPtsMs,
                                                subdivisions = subdivs,
                                                vfiBundle = vfiBundle,
                                                quality = ANIM_WEBP_QUALITY,
                                                dirtyX = dirtyX,
                                                dirtyY = dirtyY,
                                                dirtyW = dirtyW,
                                                dirtyH = dirtyH,
                                                slotIdx = slotIdx,
                                                slotVersion = slotVersion,
                                                sameBaseAsPrev = sameBaseAsPrev,
                                            )
                                        ) {
                                            return false
                                        }
                                        submittedAnchorFrames++

                                        if (vfiActive) {
                                            vfiPrevSlot?.release()
                                            curSlot.retain()
                                            vfiPrevSlot = curSlot
                                            vfiPrevSig = curSlot.signature
                                            vfiPrevPtsMs = curPtsMs
                                            vfiPrevRefSlotIdx = slotIdx
                                            hasVfiPrev = true
                                        }
                                        return true
                                    }

                                    fun submitFrameToStage3(
                                        targetSlot: ReferenceFrameRing.RefSlot,
                                        curSlot: SourceFrameSlot,
                                        curPtsMs: Int,
                                        sameBaseAsPrev: Boolean,
                                        dirtyX: Int,
                                        dirtyY: Int,
                                        dirtyW: Int,
                                        dirtyH: Int,
                                        precomputedZeroDiffToVfiPrev: TemporalDiffResult?,
                                    ): Boolean {
                                        return submitBitmapToStage3(
                                            highResBitmap = targetSlot.refOut,
                                            acquireReadFence = { targetSlot.beginAsyncUpload() },
                                            releaseReadFence = { targetSlot.endAsyncUpload() },
                                            slotIdx = targetSlot.index,
                                            slotVersion = targetSlot.contentVersion,
                                            curSlot = curSlot,
                                            curPtsMs = curPtsMs,
                                            sameBaseAsPrev = sameBaseAsPrev,
                                            dirtyX = dirtyX,
                                            dirtyY = dirtyY,
                                            dirtyW = dirtyW,
                                            dirtyH = dirtyH,
                                            precomputedZeroDiffToVfiPrev = precomputedZeroDiffToVfiPrev,
                                        )
                                    }

                                    fun executePlanIntoBitmap(
                                        srcBmp: Bitmap,
                                        dstBmp: Bitmap,
                                        plan: FrameExecutionPlan,
                                    ): UpscaleOutcome {
                                        val infT0 = elapsedNowMs()
                                        val res = if (plan is FrameExecutionPlan.BlockMotionWarpOnly) {
                                            UpscaleOutcome.Success(
                                                bitmap = dstBmp,
                                                backend = resolvedBackend,
                                                durationMs = 0L,
                                                tileCount = 0,
                                                modelId = resolvedModelId,
                                                scale = resolvedScale,
                                            )
                                        } else if (canTilePlan) {
                                            if (execPlan != null) {
                                                tileUpscaler!!.upscalePlanInto(
                                                    srcBitmap = srcBmp,
                                                    dstBitmap = dstBmp,
                                                    plan = plan,
                                                    execPlan = execPlan,
                                                    perfMode = perfMode,
                                                    isCancelled = isCancelled,
                                                    onFirstCompileNotice = onFirstCompileNotice,
                                                )
                                            } else {
                                                tileUpscaler!!.upscaleInto(
                                                    srcBitmap = srcBmp,
                                                    dstBitmap = dstBmp,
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
                                                    srcBitmap = srcBmp,
                                                    execPlan = execPlan,
                                                    perfMode = perfMode,
                                                    isCancelled = isCancelled,
                                                    onFirstCompileNotice = onFirstCompileNotice,
                                                )
                                            } else {
                                                upscaleFrameSync(srcBmp, isCancelled)
                                            }
                                            if (legacyOutcome is UpscaleOutcome.Success) {
                                                try {
                                                    TemporalFrameAnalyzer.copyOrShiftBitmap(
                                                        legacyOutcome.bitmap,
                                                        dstBmp,
                                                        0,
                                                        0,
                                                    )
                                                    dstBmp.setHasAlpha(legacyOutcome.bitmap.hasAlpha())
                                                } finally {
                                                    if (!legacyOutcome.bitmap.isRecycled &&
                                                        legacyOutcome.bitmap !== dstBmp
                                                    ) {
                                                        legacyOutcome.bitmap.recycle()
                                                    }
                                                }
                                                legacyOutcome.copy(
                                                    bitmap = dstBmp,
                                                    tileCount = baselineTilesPerFrame,
                                                )
                                            } else {
                                                legacyOutcome
                                            }
                                        }
                                        inferMs += (elapsedNowMs() - infT0).coerceAtLeast(0L)
                                        return res
                                    }

                                    fun recordPlanAnchorAndCounters(
                                        srcBmp: Bitmap,
                                        curSig: Long,
                                        targetSlot: ReferenceFrameRing.RefSlot?,
                                        plan: FrameExecutionPlan,
                                        outcome: UpscaleOutcome.Success,
                                    ) {
                                        when (plan) {
                                            is FrameExecutionPlan.FullKeyframe -> {
                                                if (targetSlot != null) {
                                                    if (plan.isMasked && plan.diff != null) {
                                                        TemporalFrameAnalyzer.updateAnchorDirtyBlocks(
                                                            srcBmp,
                                                            targetSlot.anchorSrc,
                                                            plan.diff,
                                                            targetSlot.warpChainAge,
                                                        )
                                                        maskedFullFrames++
                                                    } else {
                                                        TemporalFrameAnalyzer.copyOrShiftBitmap(
                                                            srcBmp,
                                                            targetSlot.anchorSrc,
                                                            0,
                                                            0,
                                                        )
                                                    }
                                                    targetSlot.signature = curSig
                                                } else if (plan.isMasked) {
                                                    maskedFullFrames++
                                                }
                                                fullFrames++
                                            }

                                            is FrameExecutionPlan.BlockMotionWarpOnly -> {
                                                if (targetSlot != null) {
                                                    targetSlot.signature = curSig
                                                }
                                                motionCompensatedFrames++
                                            }

                                            is FrameExecutionPlan.SingleTileRoi -> {
                                                if (targetSlot != null) {
                                                    if (plan.blockMotion != null) {
                                                        TemporalFrameAnalyzer.updateAnchorDirtyBlocks(
                                                            srcBmp,
                                                            targetSlot.anchorSrc,
                                                            plan.diff,
                                                            targetSlot.warpChainAge,
                                                        )
                                                    } else {
                                                        val r = plan.roi
                                                        TemporalFrameAnalyzer.copyBitmapRegion(
                                                            srcBmp,
                                                            targetSlot.anchorSrc,
                                                            r.coreSrcX0,
                                                            r.coreSrcY0,
                                                            r.coreSrcX1 - r.coreSrcX0,
                                                            r.coreSrcY1 - r.coreSrcY0,
                                                        )
                                                    }
                                                    targetSlot.signature = curSig
                                                }
                                                if (plan.blockMotion != null) {
                                                    motionCompensatedFrames++
                                                }
                                                roiFrames++
                                            }

                                            is FrameExecutionPlan.DualSlidingRoi -> {
                                                if (targetSlot != null) {
                                                    TemporalFrameAnalyzer.updateAnchorDirtyBlocks(
                                                        srcBmp,
                                                        targetSlot.anchorSrc,
                                                        plan.diff,
                                                        targetSlot.warpChainAge,
                                                    )
                                                    targetSlot.signature = curSig
                                                }
                                                if (plan.blockMotion != null) {
                                                    motionCompensatedFrames++
                                                }
                                                roiFrames++
                                            }

                                            is FrameExecutionPlan.MultiTileRoiAtlas -> {
                                                if (targetSlot != null) {
                                                    TemporalFrameAnalyzer.updateAnchorDirtyBlocks(
                                                        srcBmp,
                                                        targetSlot.anchorSrc,
                                                        plan.diff,
                                                        targetSlot.warpChainAge,
                                                    )
                                                    targetSlot.signature = curSig
                                                }
                                                if (plan.blockMotion != null) {
                                                    motionCompensatedFrames++
                                                }
                                                roiFrames++
                                            }

                                            is FrameExecutionPlan.PartialGridTiles -> {
                                                if (targetSlot != null) {
                                                    TemporalFrameAnalyzer.updateAnchorDirtyBlocks(
                                                        srcBmp,
                                                        targetSlot.anchorSrc,
                                                        plan.diff,
                                                        targetSlot.warpChainAge,
                                                    )
                                                    targetSlot.signature = curSig
                                                }
                                                partialTileFrames++
                                                if (plan.dx != 0 || plan.dy != 0 || plan.blockMotion != null) {
                                                    motionCompensatedFrames++
                                                }
                                            }

                                            else -> Unit
                                        }
                                        if (targetSlot != null) {
                                            targetSlot.populated = true
                                        }
                                        inferredTiles += outcome.tileCount
                                        resolvedModelId = outcome.modelId
                                        resolvedBackend = outcome.backend
                                    }

                                    fun extractPlanEncoderDirtyRect(
                                        plan: FrameExecutionPlan,
                                        samePicBase: Boolean,
                                    ): IntArray {
                                        if (!samePicBase) return intArrayOf(0, 0, outW, outH)
                                        return when (plan) {
                                            is FrameExecutionPlan.FullKeyframe ->
                                                if (plan.isMasked && plan.encoderDirtyW > 0 && plan.encoderDirtyH > 0) {
                                                    intArrayOf(plan.encoderDirtyX, plan.encoderDirtyY, plan.encoderDirtyW, plan.encoderDirtyH)
                                                } else {
                                                    intArrayOf(0, 0, outW, outH)
                                                }
                                            is FrameExecutionPlan.BlockMotionWarpOnly ->
                                                if (plan.encoderDirtyW > 0 && plan.encoderDirtyH > 0) {
                                                    intArrayOf(plan.encoderDirtyX, plan.encoderDirtyY, plan.encoderDirtyW, plan.encoderDirtyH)
                                                } else {
                                                    intArrayOf(0, 0, outW, outH)
                                                }
                                            is FrameExecutionPlan.SingleTileRoi ->
                                                if (plan.roi.encoderDirtyW > 0 && plan.roi.encoderDirtyH > 0) {
                                                    intArrayOf(plan.roi.encoderDirtyX, plan.roi.encoderDirtyY, plan.roi.encoderDirtyW, plan.roi.encoderDirtyH)
                                                } else {
                                                    intArrayOf(0, 0, outW, outH)
                                                }
                                            is FrameExecutionPlan.DualSlidingRoi ->
                                                if (plan.encoderDirtyW > 0 && plan.encoderDirtyH > 0) {
                                                    intArrayOf(plan.encoderDirtyX, plan.encoderDirtyY, plan.encoderDirtyW, plan.encoderDirtyH)
                                                } else {
                                                    intArrayOf(0, 0, outW, outH)
                                                }
                                            is FrameExecutionPlan.MultiTileRoiAtlas ->
                                                if (plan.encoderDirtyW > 0 && plan.encoderDirtyH > 0) {
                                                    intArrayOf(plan.encoderDirtyX, plan.encoderDirtyY, plan.encoderDirtyW, plan.encoderDirtyH)
                                                } else {
                                                    intArrayOf(0, 0, outW, outH)
                                                }
                                            is FrameExecutionPlan.PartialGridTiles ->
                                                if (plan.encoderDirtyW > 0 && plan.encoderDirtyH > 0) {
                                                    intArrayOf(plan.encoderDirtyX, plan.encoderDirtyY, plan.encoderDirtyW, plan.encoderDirtyH)
                                                } else {
                                                    intArrayOf(0, 0, outW, outH)
                                                }
                                            else -> intArrayOf(0, 0, outW, outH)
                                        }
                                    }

                                    fun extractPrecomputedVfiDiff(plan: FrameExecutionPlan): TemporalDiffResult? {
                                        if (plan.blockMotion != null ||
                                            plan.dx != 0 ||
                                            plan.dy != 0 ||
                                            plan.refSlotIndex < 0 ||
                                            plan.refSlotIndex != vfiPrevRefSlotIdx
                                        ) {
                                            return null
                                        }
                                        return when (plan) {
                                            is FrameExecutionPlan.FullKeyframe -> plan.diff
                                            is FrameExecutionPlan.SingleTileRoi -> plan.diff
                                            is FrameExecutionPlan.DualSlidingRoi -> plan.diff
                                            is FrameExecutionPlan.MultiTileRoiAtlas -> plan.diff
                                            is FrameExecutionPlan.PartialGridTiles -> plan.diff
                                            else -> null
                                        }
                                    }

                                    while (true) {
                                        if (isCancelled()) {
                                            return AnimatedUpscaleOutcome.Cancelled
                                        }
                                        val item = decodePipe.pollNext() ?: break
                                        if (isCancelled()) {
                                            if (item is DecodedAnimItem.Distinct) item.slot.release()
                                            return AnimatedUpscaleOutcome.Cancelled
                                        }

                                        when (item) {
                                            is DecodedAnimItem.Duplicate -> {
                                                skippedDuplicates++
                                                timestampMs += item.delayMs
                                            }

                                            is DecodedAnimItem.Distinct -> {
                                                val curSlot = item.slot
                                                try {
                                                    val srcBitmap = curSlot.bitmap
                                                    val curSig = curSlot.signature

                                                    // Auto-enabled ground-truth-gated Hierarchical B-Frame micro-GOP (L0, B=F_{2m+1}, L1=F_{2m+2})
                                                    // for high-FPS (>= 30fps, delayMs <= 34ms) localized character/object motion segments.
                                                    val slotL0 = if (lastEncodedSlotIdx >= 0) {
                                                        ring.getSlot(lastEncodedSlotIdx)?.takeIf { it.populated }
                                                    } else {
                                                        null
                                                    }
                                                    val canTryBiBFrame = canTilePlan &&
                                                        ring.maxSlots >= 3 &&
                                                        slotL0 != null &&
                                                        lastDistinctDelayMs in 1..34 &&
                                                        item.delayMs in 1..34 &&
                                                        (!vfiActive || VfiGatePolicy.resolveSubdivisions(item.delayMs) <= 1 || enc.supportsTwoPhaseAsyncStage3)
                                                    var handledAsBiBFrame = false

                                                    if (canTryBiBFrame && slotL0 != null) {
                                                        val peekedL1 = decodePipe.peekNext()
                                                        if (peekedL1 is DecodedAnimItem.Distinct && peekedL1.delayMs in 1..34) {
                                                            val bAnaT0 = elapsedNowMs()
                                                            val diff01 = TemporalFrameAnalyzer.analyzeDiff(
                                                                curBitmap = srcBitmap,
                                                                refBitmap = slotL0.anchorSrc,
                                                                format = header.format,
                                                                dx = 0,
                                                                dy = 0,
                                                                rfMargin = gridTilePlan.overlapIn,
                                                            )
                                                            val localized01 = !diff01.isIdentical &&
                                                                diff01.dirtyBlockCount.toLong() * 100L <= diff01.totalBlocks.toLong() * 45L
                                                            val diff02 = if (localized01) {
                                                                TemporalFrameAnalyzer.analyzeDiff(
                                                                    curBitmap = peekedL1.slot.bitmap,
                                                                    refBitmap = slotL0.anchorSrc,
                                                                    format = header.format,
                                                                    dx = 0,
                                                                    dy = 0,
                                                                    rfMargin = gridTilePlan.overlapIn,
                                                                )
                                                            } else {
                                                                null
                                                            }
                                                            val localized02 = diff02 != null &&
                                                                !diff02.isIdentical &&
                                                                diff02.dirtyBlockCount.toLong() * 100L <= diff02.totalBlocks.toLong() * 45L
                                                            val bScratch = if (localized02) {
                                                                ring.acquireBFrameOutputScratchIfWithinBudget()
                                                            } else {
                                                                null
                                                            }
                                                            analyzeMs += (elapsedNowMs() - bAnaT0).coerceAtLeast(0L)

                                                            if (bScratch != null) {
                                                                val polledL1 = decodePipe.pollNext() as DecodedAnimItem.Distinct
                                                                try {
                                                                    if (isCancelled()) {
                                                                        return AnimatedUpscaleOutcome.Cancelled
                                                                    }
                                                                    val slotL0VersionBefore = slotL0.contentVersion
                                                                    val l1SrcBmp = polledL1.slot.bitmap
                                                                    val l1Sig = polledL1.slot.signature

                                                                    // 1. Plan & super-resolve even anchor frame L1 (F_{2m+2}) while protecting slotL0
                                                                    val l1AnaT0 = elapsedNowMs()
                                                                    val planL1 = TemporalFrameAnalyzer.planFrame(
                                                                        curSrc = l1SrcBmp,
                                                                        curSignature = l1Sig,
                                                                        ring = ring,
                                                                        format = header.format,
                                                                        tilePlan = gridTilePlan,
                                                                        allowCoalesce = false,
                                                                        enableGmeAndRoi = canTilePlan,
                                                                        maskDilationBlocks = maskDilationBlocks,
                                                                    )
                                                                    analyzeMs += (elapsedNowMs() - l1AnaT0).coerceAtLeast(0L)

                                                                    baselineTiles += baselineTilesPerFrame
                                                                    val slotL1: ReferenceFrameRing.RefSlot
                                                                    val l1BasedOnL0: Boolean
                                                                    val l1DirtyVsL0: IntArray

                                                                    if (planL1 is FrameExecutionPlan.ReferenceSlotHit) {
                                                                        slotL1 = ring.getSlot(planL1.refSlotIndex)
                                                                            ?: return AnimatedUpscaleOutcome.Failed("Missing L1 ref slot ${planL1.refSlotIndex}")
                                                                        reusedRefFrames++
                                                                        l1BasedOnL0 = slotL1.index == slotL0.index && slotL1.contentVersion == slotL0VersionBefore
                                                                        l1DirtyVsL0 = if (l1BasedOnL0) intArrayOf(0, 0, 0, 0) else intArrayOf(0, 0, outW, outH)
                                                                    } else {
                                                                        val l1BaseSlotVerBefore = if (planL1.refSlotIndex >= 0) {
                                                                            ring.getSlot(planL1.refSlotIndex)?.contentVersion ?: -2L
                                                                        } else {
                                                                            -2L
                                                                        }
                                                                        val bmL1 = planL1.blockMotion
                                                                        slotL1 = when {
                                                                            planL1 is FrameExecutionPlan.FullKeyframe && !planL1.isMasked ->
                                                                                ring.acquireTargetForFullKeyframe(avoidSlotIdx = slotL0.index)
                                                                            bmL1 != null ->
                                                                                ring.acquireTargetFromBlockMotion(planL1.refSlotIndex, bmL1, avoidSlotIdx = slotL0.index)
                                                                            else ->
                                                                                ring.acquireTargetFromReference(planL1.refSlotIndex, planL1.dx, planL1.dy, avoidSlotIdx = slotL0.index)
                                                                        }
                                                                        when (val outL1 = executePlanIntoBitmap(l1SrcBmp, slotL1.refOut, planL1)) {
                                                                            is UpscaleOutcome.Cancelled -> return AnimatedUpscaleOutcome.Cancelled
                                                                            is UpscaleOutcome.Failed -> return AnimatedUpscaleOutcome.Failed(outL1.reason)
                                                                            is UpscaleOutcome.Success -> {
                                                                                if (isCancelled()) return AnimatedUpscaleOutcome.Cancelled
                                                                                recordPlanAnchorAndCounters(l1SrcBmp, l1Sig, slotL1, planL1, outL1)
                                                                            }
                                                                        }
                                                                        l1BasedOnL0 = planL1.refSlotIndex == slotL0.index &&
                                                                            l1BaseSlotVerBefore == slotL0VersionBefore &&
                                                                            planL1.dx == 0 &&
                                                                            planL1.dy == 0
                                                                        l1DirtyVsL0 = extractPlanEncoderDirtyRect(planL1, l1BasedOnL0)
                                                                    }

                                                                    // 2. Ground-truth-validated Bidirectional B-Frame synthesis for odd frame B (F_{2m+1})
                                                                    baselineTiles += baselineTilesPerFrame
                                                                    val biT0 = elapsedNowMs()
                                                                    bScratch.refOut.setHasAlpha(slotL0.refOut.hasAlpha() || slotL1.refOut.hasAlpha())
                                                                    val biRes = TemporalFrameAnalyzer.synthesizeBiDirectionalBFrame(
                                                                        cur1xBitmap = srcBitmap,
                                                                        l0Slot = slotL0,
                                                                        l1Slot = slotL1,
                                                                        dstRefOut = bScratch.refOut,
                                                                        scale = resolvedScale,
                                                                        format = header.format,
                                                                        zeroDiffL0 = diff01,
                                                                        l1TmvpHrMvX = ring.lastTmvpHrMvX,
                                                                        l1TmvpHrMvY = ring.lastTmvpHrMvY,
                                                                    )
                                                                    val planB = if (biRes != null) {
                                                                        TemporalFrameAnalyzer.planBFrameResidual(
                                                                            biRes = biRes,
                                                                            refSlotIndex = slotL0.index,
                                                                            tilePlan = gridTilePlan,
                                                                            maskDilationBlocks = maskDilationBlocks,
                                                                        )
                                                                    } else {
                                                                        TemporalFrameAnalyzer.copyOrShiftBitmap(slotL0.refOut, bScratch.refOut, 0, 0)
                                                                        FrameExecutionPlan.FullKeyframe(-1)
                                                                    }
                                                                    analyzeMs += (elapsedNowMs() - biT0).coerceAtLeast(0L)

                                                                    val bDirtyVsL0: IntArray
                                                                    if (biRes != null && planB == null) {
                                                                        // 100% 1x ground-truth validated Bi-BMC hit -> 0 NPU tiles!
                                                                        motionCompensatedFrames++
                                                                        bFramesSynthesized++
                                                                        bDirtyVsL0 = if (biRes.encoderDirtyW > 0 && biRes.encoderDirtyH > 0) {
                                                                            intArrayOf(biRes.encoderDirtyX, biRes.encoderDirtyY, biRes.encoderDirtyW, biRes.encoderDirtyH)
                                                                        } else {
                                                                            intArrayOf(0, 0, 0, 0)
                                                                        }
                                                                    } else {
                                                                        val effPlanB = planB ?: FrameExecutionPlan.FullKeyframe(-1)
                                                                        when (val outB = executePlanIntoBitmap(srcBitmap, bScratch.refOut, effPlanB)) {
                                                                            is UpscaleOutcome.Cancelled -> return AnimatedUpscaleOutcome.Cancelled
                                                                            is UpscaleOutcome.Failed -> return AnimatedUpscaleOutcome.Failed(outB.reason)
                                                                            is UpscaleOutcome.Success -> {
                                                                                if (isCancelled()) return AnimatedUpscaleOutcome.Cancelled
                                                                                recordPlanAnchorAndCounters(srcBitmap, curSig, null, effPlanB, outB)
                                                                                if (biRes != null) {
                                                                                    motionCompensatedFrames++
                                                                                    bFramesSynthesized++
                                                                                }
                                                                            }
                                                                        }
                                                                        bDirtyVsL0 = extractPlanEncoderDirtyRect(effPlanB, biRes != null)
                                                                    }

                                                                    // 3. Emit B (Ĥ_{2m+1}) at timestampMs, then L1 (H_{2m+2}) at timestampMs + item.delayMs
                                                                    val bSameBaseAsPrev = slotL0.index == lastEncodedSlotIdx &&
                                                                        slotL0VersionBefore == lastEncodedSlotVersion
                                                                    val bEncRect = if (bSameBaseAsPrev) bDirtyVsL0 else intArrayOf(0, 0, outW, outH)
                                                                    val preVfiDiff01 = if (slotL0.index == vfiPrevRefSlotIdx) diff01 else null
                                                                    if (!submitBitmapToStage3(
                                                                            highResBitmap = bScratch.refOut,
                                                                            acquireReadFence = { bScratch.beginAsyncUpload() },
                                                                            releaseReadFence = { bScratch.endAsyncUpload() },
                                                                            slotIdx = -2,
                                                                            slotVersion = bScratch.contentVersion,
                                                                            curSlot = curSlot,
                                                                            curPtsMs = timestampMs,
                                                                            sameBaseAsPrev = bSameBaseAsPrev,
                                                                            dirtyX = bEncRect[0],
                                                                            dirtyY = bEncRect[1],
                                                                            dirtyW = bEncRect[2],
                                                                            dirtyH = bEncRect[3],
                                                                            precomputedZeroDiffToVfiPrev = preVfiDiff01,
                                                                        )
                                                                    ) {
                                                                        return AnimatedUpscaleOutcome.Failed(
                                                                            "Failed encoding synthesized B-frame $submittedAnchorFrames at ts=$timestampMs",
                                                                        )
                                                                    }
                                                                    if (isCancelled()) return AnimatedUpscaleOutcome.Cancelled

                                                                    val tsL1 = timestampMs + item.delayMs
                                                                    // GPU prevSlot now holds B (= L0 outside bDirtyVsL0), while slotL1 (= L0 outside l1DirtyVsL0 when l1BasedOnL0)
                                                                    val l1EncRect = if (l1BasedOnL0 && biRes != null) {
                                                                        TemporalFrameAnalyzer.unionEncoderRects(
                                                                            bDirtyVsL0[0], bDirtyVsL0[1], bDirtyVsL0[2], bDirtyVsL0[3],
                                                                            l1DirtyVsL0[0], l1DirtyVsL0[1], l1DirtyVsL0[2], l1DirtyVsL0[3],
                                                                            outW, outH,
                                                                        )
                                                                    } else {
                                                                        intArrayOf(0, 0, outW, outH)
                                                                    }
                                                                    if (!submitFrameToStage3(
                                                                            targetSlot = slotL1,
                                                                            curSlot = polledL1.slot,
                                                                            curPtsMs = tsL1,
                                                                            sameBaseAsPrev = l1BasedOnL0 && biRes != null,
                                                                            dirtyX = l1EncRect[0],
                                                                            dirtyY = l1EncRect[1],
                                                                            dirtyW = l1EncRect[2],
                                                                            dirtyH = l1EncRect[3],
                                                                            precomputedZeroDiffToVfiPrev = null,
                                                                        )
                                                                    ) {
                                                                        return AnimatedUpscaleOutcome.Failed(
                                                                            "Failed encoding L1 anchor frame $submittedAnchorFrames at ts=$tsL1",
                                                                        )
                                                                    }
                                                                    if (isCancelled()) return AnimatedUpscaleOutcome.Cancelled

                                                                    ring.markLastEmitted(slotL1.index)
                                                                    lastEncodedSlotIdx = slotL1.index
                                                                    lastEncodedSlotVersion = slotL1.contentVersion
                                                                    lastDistinctDelayMs = polledL1.delayMs
                                                                    timestampMs = tsL1 + polledL1.delayMs
                                                                    handledAsBiBFrame = true
                                                                } finally {
                                                                    polledL1.slot.release()
                                                                }
                                                            }
                                                        }
                                                    }

                                                    if (!handledAsBiBFrame) {
                                                        val anaT0 = elapsedNowMs()
                                                        val isLastSourceFrame = item.sourceFrameIdx >= header.frameCount - 1
                                                        val allowCoalesce = !(submittedAnchorFrames == 1 && isLastSourceFrame)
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
                                                                lastDistinctDelayMs = (lastDistinctDelayMs.toLong() + item.delayMs.toLong())
                                                                    .coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
                                                                timestampMs += item.delayMs
                                                            }

                                                            is FrameExecutionPlan.ReferenceSlotHit -> {
                                                                baselineTiles += baselineTilesPerFrame
                                                                val hitSlot = ring.getSlot(plan.refSlotIndex)
                                                                    ?: return AnimatedUpscaleOutcome.Failed("Missing reference slot ${plan.refSlotIndex}")
                                                                val sameSlotAsLast =
                                                                    hitSlot.index == lastEncodedSlotIdx &&
                                                                        hitSlot.contentVersion == lastEncodedSlotVersion
                                                                if (!submitFrameToStage3(
                                                                        targetSlot = hitSlot,
                                                                        curSlot = curSlot,
                                                                        curPtsMs = timestampMs,
                                                                        sameBaseAsPrev = sameSlotAsLast,
                                                                        dirtyX = 0,
                                                                        dirtyY = 0,
                                                                        dirtyW = if (sameSlotAsLast) 0 else outW,
                                                                        dirtyH = if (sameSlotAsLast) 0 else outH,
                                                                        precomputedZeroDiffToVfiPrev = null,
                                                                    )
                                                                ) {
                                                                    return AnimatedUpscaleOutcome.Failed(
                                                                        "Failed encoding reference hit frame $submittedAnchorFrames at ts=$timestampMs",
                                                                    )
                                                                }
                                                                if (isCancelled()) {
                                                                    return AnimatedUpscaleOutcome.Cancelled
                                                                }
                                                                ring.markLastEmitted(hitSlot.index)
                                                                lastEncodedSlotIdx = hitSlot.index
                                                                lastEncodedSlotVersion = hitSlot.contentVersion
                                                                lastDistinctDelayMs = item.delayMs
                                                                reusedRefFrames++
                                                                timestampMs += item.delayMs
                                                            }

                                                            is FrameExecutionPlan.FullKeyframe,
                                                            is FrameExecutionPlan.BlockMotionWarpOnly,
                                                            is FrameExecutionPlan.SingleTileRoi,
                                                            is FrameExecutionPlan.DualSlidingRoi,
                                                            is FrameExecutionPlan.MultiTileRoiAtlas,
                                                            is FrameExecutionPlan.PartialGridTiles -> {
                                                                baselineTiles += baselineTilesPerFrame
                                                                val baseSlotVersionBefore = if (plan.refSlotIndex >= 0) {
                                                                    ring.getSlot(plan.refSlotIndex)?.contentVersion ?: -2L
                                                                } else {
                                                                    -2L
                                                                }
                                                                val bm = plan.blockMotion
                                                                val targetSlot = when {
                                                                    plan is FrameExecutionPlan.FullKeyframe && !plan.isMasked ->
                                                                        ring.acquireTargetForFullKeyframe()
                                                                    bm != null ->
                                                                        ring.acquireTargetFromBlockMotion(plan.refSlotIndex, bm)
                                                                    else ->
                                                                        ring.acquireTargetFromReference(plan.refSlotIndex, plan.dx, plan.dy)
                                                                }

                                                                when (val outcome = executePlanIntoBitmap(srcBitmap, targetSlot.refOut, plan)) {
                                                                    is UpscaleOutcome.Cancelled -> return AnimatedUpscaleOutcome.Cancelled
                                                                    is UpscaleOutcome.Failed -> return AnimatedUpscaleOutcome.Failed(outcome.reason)
                                                                    is UpscaleOutcome.Success -> {
                                                                        if (isCancelled()) {
                                                                            return AnimatedUpscaleOutcome.Cancelled
                                                                        }
                                                                        recordPlanAnchorAndCounters(srcBitmap, curSig, targetSlot, plan, outcome)

                                                                        val samePicBase = plan.refSlotIndex >= 0 &&
                                                                            plan.refSlotIndex == lastEncodedSlotIdx &&
                                                                            baseSlotVersionBefore == lastEncodedSlotVersion &&
                                                                            plan.dx == 0 &&
                                                                            plan.dy == 0
                                                                        val dirtyRect = extractPlanEncoderDirtyRect(plan, samePicBase)
                                                                        val precomputedVfiDiff = extractPrecomputedVfiDiff(plan)

                                                                        if (!submitFrameToStage3(
                                                                                targetSlot = targetSlot,
                                                                                curSlot = curSlot,
                                                                                curPtsMs = timestampMs,
                                                                                sameBaseAsPrev = samePicBase,
                                                                                dirtyX = dirtyRect[0],
                                                                                dirtyY = dirtyRect[1],
                                                                                dirtyW = dirtyRect[2],
                                                                                dirtyH = dirtyRect[3],
                                                                                precomputedZeroDiffToVfiPrev = precomputedVfiDiff,
                                                                            )
                                                                        ) {
                                                                            return AnimatedUpscaleOutcome.Failed(
                                                                                "Failed encoding animated frame $submittedAnchorFrames at ts=$timestampMs",
                                                                            )
                                                                        }
                                                                        if (isCancelled()) {
                                                                            return AnimatedUpscaleOutcome.Cancelled
                                                                        }

                                                                        ring.markLastEmitted(targetSlot.index)
                                                                        lastEncodedSlotIdx = targetSlot.index
                                                                        lastEncodedSlotVersion = targetSlot.contentVersion
                                                                        lastDistinctDelayMs = item.delayMs
                                                                        timestampMs += item.delayMs
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                } finally {
                                                    curSlot.release()
                                                }
                                            }
                                        }
                                    }

                                    if (!encodePipe.awaitIdle()) {
                                        return AnimatedUpscaleOutcome.Failed(
                                            encodePipe.failureMessage ?: "Async MP4 video encoding failed",
                                        )
                                    }

                                    var encodedFrames = encodePipe.encodedFrameCount
                                    var interpolatedFrames = encodePipe.interpolatedFrameCount

                                    // Ensure >= 2 encoded frames if a dithered static multi-frame source coalesced down to 1 frame.
                                    if (encodedFrames == 1 && lastEncodedSlotIdx >= 0) {
                                        val holdSlot = ring.getSlot(lastEncodedSlotIdx)
                                        if (holdSlot != null && holdSlot.populated) {
                                            val holdTs = (timestampMs - 50).coerceAtLeast(10)
                                            val addedHold = encodePipe.runSyncOnEncoder {
                                                enc.addFrameWithSlotMeta(
                                                    frameBitmap = holdSlot.refOut,
                                                    timestampMs = holdTs,
                                                    quality = ANIM_WEBP_QUALITY,
                                                    dirtyX = 0,
                                                    dirtyY = 0,
                                                    dirtyW = 0,
                                                    dirtyH = 0,
                                                    slotIdx = holdSlot.index,
                                                    slotVersion = holdSlot.contentVersion,
                                                    sameBaseAsPrev = true,
                                                )
                                            }
                                            if (addedHold) {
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
                                    val finalPrevSlot = vfiPrevSlot
                                    if (vfiActive && finalPrevSlot != null && frameInterpolator != null && hasVfiPrev &&
                                        header.loopCount != 1 && ring.maxSlots >= 2
                                    ) {
                                        val goldenSlot0 = ring.getSlot(0)
                                        val holdDt = timestampMs - vfiPrevPtsMs
                                        if (goldenSlot0 != null && goldenSlot0.populated && holdDt > 0) {
                                            val vfiT0 = elapsedNowMs()
                                            val bridgeSubdivs = VfiGatePolicy.shouldInterpolatePair(
                                                prevSrc = finalPrevSlot.bitmap,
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
                                                val bridgeBundle = encodePipe.acquireVfiBundle()
                                                val bridgeSteps = (bridgeSubdivs - 1).coerceIn(1, 2)
                                                bridgeBundle.reset(bridgeSteps)
                                                for (step in 1..bridgeSteps) {
                                                    val t = step.toFloat() / bridgeSubdivs.toFloat()
                                                    val field = frameInterpolator.estimateFlowAndMaskInto(
                                                        prevSrc = finalPrevSlot.bitmap,
                                                        curSrc = goldenSlot0.anchorSrc,
                                                        timestep = t,
                                                        dstFlowRgba16f = bridgeBundle.flowBuf(step - 1),
                                                        dstMaskR8 = bridgeBundle.maskBuf(step - 1),
                                                        reusePreparedPair = step > 1,
                                                        perfMode = perfMode,
                                                        isCancelled = isCancelled,
                                                        onFirstCompileNotice = onFirstCompileNotice,
                                                    )
                                                    bridgeBundle.fields[step - 1] = field?.takeIf { VfiGatePolicy.isFlowFieldSafe(it) }
                                                }
                                                val bridgeAdded = try {
                                                    encodePipe.runSyncOnEncoder {
                                                        var stepCursor = 0
                                                        enc.addLoopBridgeVfiFrames(
                                                            lastHighResFallback = prevHighResFallback,
                                                            firstHighResBitmap = goldenSlot0.refOut,
                                                            lastTimestampMs = vfiPrevPtsMs,
                                                            endTimestampMs = timestampMs,
                                                            subdivisions = bridgeSubdivs,
                                                            flowEstimator = { _ ->
                                                                bridgeBundle.fields.getOrNull(stepCursor++)
                                                            },
                                                            quality = ANIM_WEBP_QUALITY,
                                                        )
                                                    }
                                                } finally {
                                                    encodePipe.releaseVfiBundle(bridgeBundle)
                                                }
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

                                    enc.recordUpstreamWaitNs(ring.totalUploadFenceWaitNs)
                                    val assembledBytes: ByteArray
                                    val totalOutBytes: Long
                                    if (outputFile != null) {
                                        val written = encodePipe.runSyncOnEncoder { enc.finishToFile(timestampMs) }
                                        if (written <= 0L) {
                                            return AnimatedUpscaleOutcome.Failed("Failed streaming MP4 video output to file")
                                        }
                                        assembledBytes = EMPTY_BYTES
                                        totalOutBytes = written
                                        succeededFileOutput = true
                                    } else {
                                        val mem = encodePipe.runSyncOnEncoder { enc.finish(timestampMs) }
                                            ?: return AnimatedUpscaleOutcome.Failed("Failed to assemble MP4 video output")
                                        assembledBytes = mem
                                        totalOutBytes = mem.size.toLong()
                                    }
                                    val encStats = enc.stats()
                                    val decodeMs = decodePipe.totalDecodeMs
                                    val decodeWaitMs = decodePipe.totalConsumerWaitMs
                                    val rectAreaPct = String.format(Locale.US, "%.1f", encStats.rectAreaPercent)

                                    val durationMs = (elapsedNowMs() - startMs).coerceAtLeast(0L)
                                    EnhanceLog.i(
                                        "Upscaled anim ${header.width}x${header.height}->${outW}x${outH}: " +
                                            "backend=$resolvedBackend, model=$resolvedModelId, frames=${header.frameCount}, " +
                                            "encoded=$encodedFrames(vfi=$interpolatedFrames), skippedDup=$skippedDuplicates, refHits=$reusedRefFrames, " +
                                            "roiFrames=$roiFrames, pFrames=$partialTileFrames, iFrames=$fullFrames(masked=$maskedFullFrames), " +
                                            "gmeFrames=$motionCompensatedFrames(biB=$bFramesSynthesized), tiles=$inferredTiles/$baselineTiles, " +
                                            "slots=${ring.maxSlots}, bytes=$totalOutBytes, file=${outputFile != null}, decodeMs=$decodeMs(wait=${decodeWaitMs}ms), " +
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
                        }
                    }
                }
            } finally {
                vfiPrevSlot?.release()
                vfiPrevSlot = null
                if (outputFile != null && !succeededFileOutput && outputFile.exists()) {
                    try {
                        outputFile.delete()
                    } catch (_: Throwable) {
                    }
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

internal class SourceFrameSlot(
    val index: Int,
    val bitmap: Bitmap,
    private val ring: SourceFrameRing,
) {
    var signature: Long = 0L
    var isMonochrome: Boolean = false
    var alphaFlagApplied: Boolean = false
    internal var refCount: Int = 0

    fun applyAlphaFlagOnce(hasAlpha: Boolean) {
        if (!alphaFlagApplied || bitmap.hasAlpha() != hasAlpha) {
            try {
                bitmap.setHasAlpha(hasAlpha)
            } catch (_: Throwable) {
            }
            alphaFlagApplied = true
        }
    }

    fun retain() {
        ring.retainSlot(this)
    }

    fun release() {
        ring.releaseSlot(this)
    }
}

internal class SourceFrameRing private constructor(
    val width: Int,
    val height: Int,
    slotCount: Int,
) : Closeable {
    private val lock = Object()
    private val slots: Array<SourceFrameSlot> = Array(slotCount) { idx ->
        val bmp = createBitmap(width, height)
        try {
            bmp.setHasAlpha(false)
        } catch (_: Throwable) {
        }
        SourceFrameSlot(idx, bmp, this).apply { alphaFlagApplied = true }
    }
    private var closed = false

    fun acquireFreeSlot(shouldAbort: () -> Boolean): SourceFrameSlot? {
        synchronized(lock) {
            while (!closed && !shouldAbort()) {
                for (s in slots) {
                    if (s.refCount == 0) {
                        s.refCount = 1
                        return s
                    }
                }
                try {
                    lock.wait(25L)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return null
                }
            }
            return null
        }
    }

    fun retainSlot(slot: SourceFrameSlot) {
        synchronized(lock) {
            if (!closed && slot.refCount > 0) {
                slot.refCount++
            }
        }
    }

    fun releaseSlot(slot: SourceFrameSlot) {
        synchronized(lock) {
            if (slot.refCount > 0) {
                slot.refCount--
                if (slot.refCount == 0) {
                    lock.notifyAll()
                }
            }
        }
    }

    fun signalAbort() {
        synchronized(lock) {
            lock.notifyAll()
        }
    }

    override fun close() {
        synchronized(lock) {
            closed = true
            lock.notifyAll()
        }
        for (s in slots) {
            if (!s.bitmap.isRecycled) {
                s.bitmap.recycle()
            }
        }
    }

    companion object {
        fun create(width: Int, height: Int, slotCount: Int = 3): SourceFrameRing {
            return SourceFrameRing(width, height, slotCount.coerceIn(2, 4))
        }
    }
}

internal sealed class DecodedAnimItem {
    abstract val sourceFrameIdx: Int
    abstract val delayMs: Int

    data class Duplicate(
        override val sourceFrameIdx: Int,
        override val delayMs: Int,
    ) : DecodedAnimItem()

    data class Distinct(
        override val sourceFrameIdx: Int,
        override val delayMs: Int,
        val slot: SourceFrameSlot,
    ) : DecodedAnimItem()
}

internal class AnimDecodePrefetcher(
    private val decoder: NativeAnimBridge.AnimDecoderSession,
    private val ring: SourceFrameRing,
    private val isCancelled: () -> Boolean,
    private val asyncPrefetch: Boolean,
) : Closeable {
    private val queueLock = Object()
    private val readyQueue = ArrayDeque<DecodedAnimItem>(4)
    private var eof = false
    private var stopped = false
    private var nextSourceIdx = 0
    private var lastDistinctSlot: SourceFrameSlot? = null

    @Volatile
    var totalDecodeMs: Long = 0L
        private set

    @Volatile
    var totalConsumerWaitMs: Long = 0L
        private set

    private val workerThread: Thread? = if (asyncPrefetch) {
        Thread(
            {
                runPrefetchLoop()
            },
            "EhAnimDecodePipe",
        ).apply {
            isDaemon = true
            start()
        }
    } else {
        null
    }

    private fun shouldStop(): Boolean = stopped || isCancelled()

    private fun decodeOneStepInline(): DecodedAnimItem? {
        if (eof || shouldStop()) return null
        val dstSlot = ring.acquireFreeSlot { shouldStop() } ?: return null
        val t0 = System.nanoTime()
        val prevBmp = lastDistinctSlot?.bitmap
        val meta = try {
            decoder.nextFrameFused(prevBmp, dstSlot.bitmap)
        } catch (_: Throwable) {
            null
        }
        totalDecodeMs += ((System.nanoTime() - t0).coerceAtLeast(0L) / 1_000_000L)
        if (meta == null) {
            dstSlot.release()
            eof = true
            return null
        }
        val frameIdx = nextSourceIdx++
        if (meta.sameAsPrev) {
            dstSlot.release()
            return DecodedAnimItem.Duplicate(frameIdx, meta.delayMs)
        }
        dstSlot.applyAlphaFlagOnce(meta.hasAlpha)
        dstSlot.signature = meta.signature
        dstSlot.isMonochrome = meta.isMonochrome

        lastDistinctSlot?.release()
        dstSlot.retain() // Retained by stage-1 as prevBitmap until next distinct frame
        lastDistinctSlot = dstSlot
        return DecodedAnimItem.Distinct(frameIdx, meta.delayMs, dstSlot)
    }

    private fun runPrefetchLoop() {
        try {
            while (!shouldStop()) {
                synchronized(queueLock) {
                    while (!shouldStop() && readyQueue.size >= 2) {
                        try {
                            queueLock.wait(25L)
                        } catch (_: InterruptedException) {
                            return
                        }
                    }
                    if (shouldStop()) return
                }

                val item = decodeOneStepInline()
                synchronized(queueLock) {
                    if (item == null) {
                        eof = true
                        queueLock.notifyAll()
                        return
                    }
                    if (shouldStop()) {
                        if (item is DecodedAnimItem.Distinct) {
                            item.slot.release()
                        }
                        queueLock.notifyAll()
                        return
                    }
                    readyQueue.addLast(item)
                    queueLock.notifyAll()
                }
            }
        } finally {
            synchronized(queueLock) {
                lastDistinctSlot?.release()
                lastDistinctSlot = null
                eof = true
                queueLock.notifyAll()
            }
        }
    }

    fun peekNext(): DecodedAnimItem? {
        if (!asyncPrefetch) {
            synchronized(queueLock) {
                if (readyQueue.isEmpty() && !eof) {
                    val item = decodeOneStepInline()
                    if (item != null) {
                        readyQueue.addLast(item)
                    }
                }
                return readyQueue.peekFirst()
            }
        }
        val wt0 = System.nanoTime()
        synchronized(queueLock) {
            while (readyQueue.isEmpty() && !eof && !shouldStop()) {
                try {
                    queueLock.wait(25L)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    break
                }
            }
            if (readyQueue.isEmpty()) return null
            totalConsumerWaitMs += ((System.nanoTime() - wt0).coerceAtLeast(0L) / 1_000_000L)
            return readyQueue.peekFirst()
        }
    }

    fun pollNext(): DecodedAnimItem? {
        if (!asyncPrefetch) {
            synchronized(queueLock) {
                if (readyQueue.isNotEmpty()) {
                    return readyQueue.removeFirst()
                }
            }
            return decodeOneStepInline()
        }
        val wt0 = System.nanoTime()
        synchronized(queueLock) {
            while (readyQueue.isEmpty() && !eof && !shouldStop()) {
                try {
                    queueLock.wait(25L)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    break
                }
            }
            totalConsumerWaitMs += ((System.nanoTime() - wt0).coerceAtLeast(0L) / 1_000_000L)
            if (readyQueue.isEmpty()) return null
            val out = readyQueue.removeFirst()
            queueLock.notifyAll()
            return out
        }
    }

    override fun close() {
        synchronized(queueLock) {
            stopped = true
            queueLock.notifyAll()
        }
        ring.signalAbort()
        if (workerThread != null) {
            try {
                workerThread.join(2000L)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        synchronized(queueLock) {
            while (readyQueue.isNotEmpty()) {
                val item = readyQueue.removeFirst()
                if (item is DecodedAnimItem.Distinct) {
                    item.slot.release()
                }
            }
            lastDistinctSlot?.release()
            lastDistinctSlot = null
        }
    }
}

internal class VfiFlowBundle(
    private val netSize: Int = RifeVfiEngine.CANONICAL_NET_SIZE,
) {
    private var flowBuffers: Array<ByteBuffer>? = null
    private var maskBuffers: Array<ByteBuffer>? = null
    val fields: ArrayList<VfiFlowMaskField?> = arrayListOf(null, null)

    fun reset(steps: Int) {
        val count = steps.coerceIn(1, 2)
        if (flowBuffers == null) {
            val plane = netSize * netSize
            flowBuffers = Array(2) {
                ByteBuffer.allocateDirect(plane * 4 * 2).order(ByteOrder.nativeOrder())
            }
            maskBuffers = Array(2) {
                ByteBuffer.allocateDirect(plane).order(ByteOrder.nativeOrder())
            }
        }
        fields.clear()
        for (i in 0 until count) {
            fields.add(null)
        }
    }

    fun flowBuf(stepIndex: Int): ByteBuffer = flowBuffers!![stepIndex]
    fun maskBuf(stepIndex: Int): ByteBuffer = maskBuffers!![stepIndex]
}

internal class AsyncAnimEncoderPipeline(
    private val encoder: NativeAnimBridge.AnimEncoderSession,
    private val asyncWorker: Boolean,
) : Closeable {

    private class FrameEncodeJob(
        val bitmap: Bitmap,
        val releaseReadFence: () -> Unit,
        val prevHighResFallback: Bitmap?,
        val prevTimestampMs: Int,
        val curTimestampMs: Int,
        val subdivisions: Int,
        val vfiBundle: VfiFlowBundle?,
        val quality: Int,
        val dirtyX: Int,
        val dirtyY: Int,
        val dirtyW: Int,
        val dirtyH: Int,
        val slotIdx: Int,
        val slotVersion: Long,
        val sameBaseAsPrev: Boolean,
    ) {
        private var fenceReleased = false
        fun releaseFenceOnce() {
            if (!fenceReleased) {
                fenceReleased = true
                releaseReadFence()
            }
        }
    }

    private class SyncCallableJob<T>(
        val action: () -> T,
    ) {
        var completed = false
        var result: T? = null
        var error: Throwable? = null
    }

    private val lock = Object()
    private val frameQueue = ArrayDeque<FrameEncodeJob>(2)
    private var pendingCallable: SyncCallableJob<*>? = null
    private var inFlightJob = false
    private var stopWorker = false
    private var abortDiscard = false

    private val bundlePool = ArrayDeque<VfiFlowBundle>(2)
    private var createdBundles = 0

    @Volatile
    var encodedFrameCount: Int = 0
        private set

    @Volatile
    var interpolatedFrameCount: Int = 0
        private set

    @Volatile
    var failureMessage: String? = null
        private set

    private val workerThread: Thread? = if (asyncWorker) {
        Thread(
            {
                runEncodeLoop()
            },
            "EhAnimEncodePipe",
        ).apply {
            isDaemon = true
            start()
        }
    } else {
        null
    }

    fun acquireVfiBundle(): VfiFlowBundle {
        synchronized(lock) {
            while (bundlePool.isEmpty() && createdBundles >= 2 && !stopWorker && failureMessage == null) {
                try {
                    lock.wait(25L)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    break
                }
            }
            val pooled = bundlePool.pollFirst()
            if (pooled != null) return pooled
            createdBundles++
            return VfiFlowBundle()
        }
    }

    fun releaseVfiBundle(bundle: VfiFlowBundle?) {
        if (bundle == null) return
        synchronized(lock) {
            bundlePool.addLast(bundle)
            lock.notifyAll()
        }
    }

    fun submitFrame(
        refSlot: ReferenceFrameRing.RefSlot,
        prevHighResFallback: Bitmap?,
        prevTimestampMs: Int,
        curTimestampMs: Int,
        subdivisions: Int,
        vfiBundle: VfiFlowBundle?,
        quality: Int,
        dirtyX: Int,
        dirtyY: Int,
        dirtyW: Int,
        dirtyH: Int,
        slotIdx: Int,
        slotVersion: Long,
        sameBaseAsPrev: Boolean,
    ): Boolean {
        return submitCustomBitmapFrame(
            bitmap = refSlot.refOut,
            acquireReadFence = { refSlot.beginAsyncUpload() },
            releaseReadFence = { refSlot.endAsyncUpload() },
            prevHighResFallback = prevHighResFallback,
            prevTimestampMs = prevTimestampMs,
            curTimestampMs = curTimestampMs,
            subdivisions = subdivisions,
            vfiBundle = vfiBundle,
            quality = quality,
            dirtyX = dirtyX,
            dirtyY = dirtyY,
            dirtyW = dirtyW,
            dirtyH = dirtyH,
            slotIdx = slotIdx,
            slotVersion = slotVersion,
            sameBaseAsPrev = sameBaseAsPrev,
        )
    }

    fun submitCustomBitmapFrame(
        bitmap: Bitmap,
        acquireReadFence: () -> Unit,
        releaseReadFence: () -> Unit,
        prevHighResFallback: Bitmap?,
        prevTimestampMs: Int,
        curTimestampMs: Int,
        subdivisions: Int,
        vfiBundle: VfiFlowBundle?,
        quality: Int,
        dirtyX: Int,
        dirtyY: Int,
        dirtyW: Int,
        dirtyH: Int,
        slotIdx: Int,
        slotVersion: Long,
        sameBaseAsPrev: Boolean,
    ): Boolean {
        if (failureMessage != null) {
            releaseVfiBundle(vfiBundle)
            return false
        }
        acquireReadFence()
        val job = FrameEncodeJob(
            bitmap = bitmap,
            releaseReadFence = releaseReadFence,
            prevHighResFallback = prevHighResFallback,
            prevTimestampMs = prevTimestampMs,
            curTimestampMs = curTimestampMs,
            subdivisions = subdivisions,
            vfiBundle = vfiBundle,
            quality = quality,
            dirtyX = dirtyX,
            dirtyY = dirtyY,
            dirtyW = dirtyW,
            dirtyH = dirtyH,
            slotIdx = slotIdx,
            slotVersion = slotVersion,
            sameBaseAsPrev = sameBaseAsPrev,
        )
        if (!asyncWorker) {
            return executeFrameJob(job)
        }
        val wt0 = System.nanoTime()
        synchronized(lock) {
            while (!stopWorker && failureMessage == null && frameQueue.size >= 2) {
                try {
                    lock.wait(25L)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    job.releaseFenceOnce()
                    releaseVfiBundle(vfiBundle)
                    return false
                }
            }
            if (stopWorker || failureMessage != null) {
                job.releaseFenceOnce()
                releaseVfiBundle(vfiBundle)
                return false
            }
            val waitedNs = (System.nanoTime() - wt0).coerceAtLeast(0L)
            if (waitedNs > 0L) {
                encoder.recordUpstreamWaitNs(waitedNs)
            }
            frameQueue.addLast(job)
            lock.notifyAll()
        }
        return true
    }

    private fun executeFrameJob(job: FrameEncodeJob): Boolean {
        try {
            val emitted: Int
            if (encoder.supportsTwoPhaseAsyncStage3) {
                // Stage 3a: upload dirty rect to GPU texture under short-hold read fence, then unlock immediately!
                val uploaded = encoder.stageFrameUploadOnly(
                    curHighResBitmap = job.bitmap,
                    forVfiTransition = job.subdivisions > 1,
                    dirtyX = job.dirtyX,
                    dirtyY = job.dirtyY,
                    dirtyW = job.dirtyW,
                    dirtyH = job.dirtyH,
                    slotIdx = job.slotIdx,
                    slotVersion = job.slotVersion,
                    sameBaseAsPrev = job.sameBaseAsPrev,
                )
                job.releaseFenceOnce()
                if (!uploaded) {
                    failureMessage = "Stage 3a GPU texture upload failed at ts=${job.curTimestampMs}"
                    return false
                }
                // Stage 3b: GPU VFI warp + eglSwapBuffers + MediaCodec HEVC drain + MediaMuxer write (concurrent with Stage 2!)
                emitted = encoder.commitStagedFrame(
                    prevTimestampMs = job.prevTimestampMs,
                    curTimestampMs = job.curTimestampMs,
                    subdivisions = job.subdivisions,
                    precomputedFields = job.vfiBundle?.fields,
                )
            } else {
                emitted = if (job.subdivisions > 1 && job.vfiBundle != null) {
                    var stepCursor = 0
                    encoder.addFrameWithVfiTransition(
                        prevHighResFallback = job.prevHighResFallback,
                        curHighResBitmap = job.bitmap,
                        prevTimestampMs = job.prevTimestampMs,
                        curTimestampMs = job.curTimestampMs,
                        subdivisions = job.subdivisions,
                        flowEstimator = { _ -> job.vfiBundle.fields.getOrNull(stepCursor++) },
                        quality = job.quality,
                        dirtyX = job.dirtyX,
                        dirtyY = job.dirtyY,
                        dirtyW = job.dirtyW,
                        dirtyH = job.dirtyH,
                        slotIdx = job.slotIdx,
                        slotVersion = job.slotVersion,
                        sameBaseAsPrev = job.sameBaseAsPrev,
                    )
                } else {
                    if (encoder.addFrameWithSlotMeta(
                            frameBitmap = job.bitmap,
                            timestampMs = job.curTimestampMs,
                            quality = job.quality,
                            dirtyX = job.dirtyX,
                            dirtyY = job.dirtyY,
                            dirtyW = job.dirtyW,
                            dirtyH = job.dirtyH,
                            slotIdx = job.slotIdx,
                            slotVersion = job.slotVersion,
                            sameBaseAsPrev = job.sameBaseAsPrev,
                        )
                    ) {
                        1
                    } else {
                        -1
                    }
                }
                job.releaseFenceOnce()
            }

            if (emitted <= 0) {
                failureMessage = "Stage 3b frame encode failed at ts=${job.curTimestampMs}"
                return false
            }
            synchronized(lock) {
                encodedFrameCount += emitted
                interpolatedFrameCount += (emitted - 1).coerceAtLeast(0)
            }
            return true
        } catch (t: Throwable) {
            failureMessage = t.message ?: "Unexpected Stage 3 encode exception"
            return false
        } finally {
            job.releaseFenceOnce()
            releaseVfiBundle(job.vfiBundle)
        }
    }

    private fun runEncodeLoop() {
        encoder.bindWorkerThread()
        try {
            while (true) {
                var nextFrame: FrameEncodeJob? = null
                var nextCall: SyncCallableJob<*>? = null
                synchronized(lock) {
                    while (!stopWorker && frameQueue.isEmpty() && pendingCallable == null) {
                        try {
                            lock.wait(25L)
                        } catch (_: InterruptedException) {
                            return
                        }
                    }
                    if (abortDiscard) {
                        while (frameQueue.isNotEmpty()) {
                            val dropped = frameQueue.removeFirst()
                            dropped.releaseFenceOnce()
                            if (dropped.vfiBundle != null) {
                                bundlePool.addLast(dropped.vfiBundle)
                            }
                        }
                        lock.notifyAll()
                        return
                    }
                    if (frameQueue.isNotEmpty()) {
                        nextFrame = frameQueue.removeFirst()
                        inFlightJob = true
                        lock.notifyAll()
                    } else if (pendingCallable != null) {
                        nextCall = pendingCallable
                        pendingCallable = null
                        inFlightJob = true
                    } else if (stopWorker) {
                        lock.notifyAll()
                        return
                    }
                }

                if (nextFrame != null) {
                    val ok = if (failureMessage == null) {
                        executeFrameJob(nextFrame!!)
                    } else {
                        nextFrame!!.releaseFenceOnce()
                        releaseVfiBundle(nextFrame!!.vfiBundle)
                        false
                    }
                    synchronized(lock) {
                        inFlightJob = false
                        if (!ok && failureMessage == null) {
                            failureMessage = "Async frame encode failed"
                        }
                        lock.notifyAll()
                    }
                } else if (nextCall != null) {
                    executeSyncCallable(nextCall!!)
                    synchronized(lock) {
                        inFlightJob = false
                        nextCall!!.completed = true
                        lock.notifyAll()
                    }
                }
            }
        } finally {
            synchronized(lock) {
                inFlightJob = false
                while (frameQueue.isNotEmpty()) {
                    val dropped = frameQueue.removeFirst()
                    dropped.releaseFenceOnce()
                }
                lock.notifyAll()
            }
            encoder.unbindWorkerThread()
        }
    }

    private fun <T> executeSyncCallable(call: SyncCallableJob<T>) {
        try {
            call.result = call.action()
        } catch (t: Throwable) {
            call.error = t
        }
    }

    fun awaitIdle(): Boolean {
        if (!asyncWorker) return failureMessage == null
        val wt0 = System.nanoTime()
        synchronized(lock) {
            while ((frameQueue.isNotEmpty() || inFlightJob) && !stopWorker) {
                try {
                    lock.wait(25L)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return false
                }
            }
            val waitedNs = (System.nanoTime() - wt0).coerceAtLeast(0L)
            if (waitedNs > 0L) {
                encoder.recordUpstreamWaitNs(waitedNs)
            }
            return failureMessage == null
        }
    }

    fun <T> runSyncOnEncoder(action: () -> T): T {
        if (!asyncWorker) {
            return action()
        }
        awaitIdle()
        val call = SyncCallableJob(action)
        synchronized(lock) {
            if (stopWorker || workerThread == null || !workerThread.isAlive) {
                return action()
            }
            pendingCallable = call
            lock.notifyAll()
            while (!call.completed && !stopWorker) {
                try {
                    lock.wait(25L)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    break
                }
            }
        }
        call.error?.let { throw it }
        @Suppress("UNCHECKED_CAST")
        return call.result as T
    }

    override fun close() {
        synchronized(lock) {
            stopWorker = true
            abortDiscard = true
            lock.notifyAll()
        }
        if (workerThread != null) {
            try {
                workerThread.join(3000L)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        synchronized(lock) {
            while (frameQueue.isNotEmpty()) {
                val dropped = frameQueue.removeFirst()
                dropped.releaseFenceOnce()
            }
            bundlePool.clear()
        }
    }
}
