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

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.SystemClock
import androidx.annotation.RequiresApi
import androidx.core.graphics.createBitmap
import com.hippo.ehviewer.BuildConfig
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.util.Collections
import java.util.UUID

sealed class UpscaleOutcome {
    data class Success @JvmOverloads constructor(
        val bitmap: Bitmap,
        val backend: EnhanceBackend,
        val durationMs: Long,
        val tileCount: Int,
        val modelId: String,
        val scale: Int = EnhanceConfig.FIXED_SCALE,
    ) : UpscaleOutcome()

    object Cancelled : UpscaleOutcome()

    data class Failed(
        val reason: String,
        val error: Throwable? = null,
    ) : UpscaleOutcome()
}

data class TileGeometry @JvmOverloads constructor(
    val tileSize: Int,
    val overlapIn: Int,
    val overlapOut: Int,
    val scale: Int = EnhanceConfig.FIXED_SCALE,
)

interface PageUpscaler : Closeable {
    fun resolveTileGeometry(
        spec: EnhanceModelSpec,
        perfMode: String,
        onFirstCompileNotice: (() -> Unit)? = null,
        targetScale: Int = spec.scale,
    ): TileGeometry {
        val outScale = targetScale.coerceIn(2, 4)
        val effTile = spec.tileSize.coerceAtLeast(32)
        val clampedOverlap = spec.overlap.coerceIn(4, effTile / 6)
        val effOverlap = (clampedOverlap - (clampedOverlap and 1)).coerceAtLeast(4)
        return TileGeometry(effTile, effOverlap, effOverlap * outScale, outScale)
    }

    fun upscale(
        srcBitmap: Bitmap,
        spec: EnhanceModelSpec,
        perfMode: String,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)? = null,
        targetScale: Int = spec.scale,
    ): UpscaleOutcome

    fun upscaleWithPlan(
        srcBitmap: Bitmap,
        execPlan: ModelExecutionPlan,
        perfMode: String,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)? = null,
    ): UpscaleOutcome {
        return when (execPlan) {
            is ModelExecutionPlan.SinglePass -> upscale(
                srcBitmap = srcBitmap,
                spec = execPlan.spec,
                perfMode = perfMode,
                isCancelled = isCancelled,
                onFirstCompileNotice = onFirstCompileNotice,
                targetScale = execPlan.targetScale,
            )

            is ModelExecutionPlan.TwoPass2x -> upscaleTwoPass2x(
                srcBitmap = srcBitmap,
                spec2x = execPlan.spec2x,
                targetScale = execPlan.targetScale,
                perfMode = perfMode,
                isCancelled = isCancelled,
                onFirstCompileNotice = onFirstCompileNotice,
            )
        }
    }

    private fun upscaleTwoPass2x(
        srcBitmap: Bitmap,
        spec2x: EnhanceModelSpec,
        targetScale: Int,
        perfMode: String,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)?,
    ): UpscaleOutcome {
        val pass1 = upscale(srcBitmap, spec2x, perfMode, isCancelled, onFirstCompileNotice, 2)
        if (pass1 !is UpscaleOutcome.Success || targetScale <= 2) {
            return pass1
        }
        val midBitmap = pass1.bitmap
        try {
            if (isCancelled()) {
                return UpscaleOutcome.Cancelled
            }
            val srcW = srcBitmap.width
            val srcH = srcBitmap.height
            val fourXPixels = 4L * srcW.toLong() * 4L * srcH.toLong()
            if (targetScale == 4 || fourXPixels <= EnhanceConfig.DEFAULT_MAX_OUTPUT_PIXELS) {
                val pass2 = upscale(midBitmap, spec2x, perfMode, isCancelled, onFirstCompileNotice, 2)
                if (pass2 !is UpscaleOutcome.Success) {
                    return pass2
                }
                if (targetScale == 4) {
                    return pass2.copy(
                        durationMs = pass1.durationMs + pass2.durationMs,
                        tileCount = pass1.tileCount + pass2.tileCount,
                        scale = 4,
                    )
                }
                val out4x = pass2.bitmap
                val scaled3x = try {
                    Bitmap.createScaledBitmap(out4x, srcW * 3, srcH * 3, true)
                } finally {
                    if (!out4x.isRecycled) {
                        out4x.recycle()
                    }
                }
                return pass2.copy(
                    bitmap = scaled3x,
                    durationMs = pass1.durationMs + pass2.durationMs,
                    tileCount = pass1.tileCount + pass2.tileCount,
                    scale = 3,
                )
            } else {
                // Keep intermediate buffers <= 64 MB when 4x pass would overflow limit on 3x mode.
                val scaled3x = Bitmap.createScaledBitmap(midBitmap, srcW * 3, srcH * 3, true)
                return pass1.copy(bitmap = scaled3x, scale = 3)
            }
        } finally {
            if (!midBitmap.isRecycled) {
                midBitmap.recycle()
            }
        }
    }

    fun upscaleInto(
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        plan: FrameExecutionPlan,
        spec: EnhanceModelSpec,
        perfMode: String,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)? = null,
        targetScale: Int = spec.scale,
    ): UpscaleOutcome {
        val outcome = upscale(srcBitmap, spec, perfMode, isCancelled, onFirstCompileNotice, targetScale)
        if (outcome is UpscaleOutcome.Success) {
            try {
                TemporalFrameAnalyzer.copyOrShiftBitmap(outcome.bitmap, dstBitmap, 0, 0)
            } finally {
                if (!outcome.bitmap.isRecycled && outcome.bitmap !== dstBitmap) {
                    outcome.bitmap.recycle()
                }
            }
            return outcome.copy(bitmap = dstBitmap)
        }
        return outcome
    }

    fun releaseSession()
}

/**
 * ONNX Runtime + Qualcomm QNN Execution Provider 2x tile inference engine.
 *
 * Strict runtime guarantees:
 * - Guards all `ai.onnxruntime.*` class access behind API 24+ (`DISABLED` on API 23).
 * - Uses online EPContext compilation (`ep.context_enable=1`, `ep.context_embed_mode=0`)
 *   inside an isolated `tmp_{uuid}/` directory preserving exact `.onnx` and companion `.bin`
 *   basenames before atomic move into `noBackupFilesDir/enhance_qnn_cache/`.
 * - Falls back automatically along `QNN_HTP (FP16) -> QNN_GPU -> ORT_CPU`.
 * - Reuses pinned native-order Direct `ByteBuffer`s and `NativeTileBridge.Workspace` without GC churn.
 */
class OrtQnnUpscaler(
    context: Context,
    private val modelRegistry: EnhanceModelRegistry,
    private val diagnostics: EnhanceDiagnostics,
) : PageUpscaler {

    private val appContext: Context = context.applicationContext
    private val sessionCache = object : LinkedHashMap<String, OrtSessionHolder>(4, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, OrtSessionHolder>?): Boolean {
            if (size > MAX_CACHED_SESSIONS) {
                eldest?.value?.close()
                return true
            }
            return false
        }
    }
    private var workspace: NativeTileBridge.Workspace? = null

    companion object {
        private const val MAX_CACHED_SESSIONS = 2
    }

    @Synchronized
    override fun resolveTileGeometry(
        spec: EnhanceModelSpec,
        perfMode: String,
        onFirstCompileNotice: (() -> Unit)?,
        targetScale: Int,
    ): TileGeometry {
        val outScale = targetScale.coerceIn(2, 4)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            try {
                val holder = getOrCreateSessionHolder(spec, perfMode, onFirstCompileNotice)
                val tileSize = holder.tileSize
                val clampedOverlap = spec.overlap.coerceIn(4, tileSize / 6)
                val overlapIn = (clampedOverlap - (clampedOverlap and 1)).coerceAtLeast(4)
                return TileGeometry(tileSize, overlapIn, overlapIn * outScale, outScale)
            } catch (_: Throwable) {
                // Fall back cleanly to declared metadata geometry; upscaleInto surfaces errors cleanly.
            }
        }
        val effTile = spec.tileSize.coerceAtLeast(32)
        val clampedOverlap = spec.overlap.coerceIn(4, effTile / 6)
        val effOverlap = (clampedOverlap - (clampedOverlap and 1)).coerceAtLeast(4)
        return TileGeometry(effTile, effOverlap, effOverlap * outScale, outScale)
    }

    @Synchronized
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
        if (srcBitmap.isRecycled || dstBitmap.isRecycled) {
            return UpscaleOutcome.Failed("Source or destination bitmap is already recycled")
        }
        if (isCancelled()) {
            return UpscaleOutcome.Cancelled
        }
        val outScale = targetScale.coerceIn(2, 4)
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            try {
                runPlanIntoWithApi24Engine(
                    srcBitmap = srcBitmap,
                    dstBitmap = dstBitmap,
                    plan = plan,
                    spec = spec,
                    perfMode = perfMode,
                    targetScale = outScale,
                    isCancelled = isCancelled,
                    onFirstCompileNotice = onFirstCompileNotice,
                )
            } catch (oom: OutOfMemoryError) {
                EnhanceLog.e("OOM during temporal ${outScale}x upscale", oom)
                diagnostics.recordPageFailure("OutOfMemoryError")
                UpscaleOutcome.Failed("Out of memory during ${outScale}x enhance", oom)
            } catch (t: Throwable) {
                EnhanceLog.e("Unexpected failure during temporal ${outScale}x upscale", t)
                diagnostics.recordPageFailure(t.message ?: t.javaClass.simpleName)
                UpscaleOutcome.Failed(t.message ?: t.javaClass.simpleName, t)
            }
        } else {
            UpscaleOutcome.Failed("ONNX Runtime requires Android 7.0 (API 24+)")
        }
    }

    @Synchronized
    override fun upscale(
        srcBitmap: Bitmap,
        spec: EnhanceModelSpec,
        perfMode: String,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)?,
        targetScale: Int,
    ): UpscaleOutcome {
        if (srcBitmap.isRecycled) {
            return UpscaleOutcome.Failed("Source bitmap is already recycled")
        }
        if (isCancelled()) {
            return UpscaleOutcome.Cancelled
        }
        val outScale = targetScale.coerceIn(2, 4)
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            try {
                runWithApi24Engine(srcBitmap, spec, perfMode, outScale, isCancelled, onFirstCompileNotice)
            } catch (oom: OutOfMemoryError) {
                EnhanceLog.e("OOM during ${outScale}x upscale", oom)
                diagnostics.recordPageFailure("OutOfMemoryError")
                UpscaleOutcome.Failed("Out of memory during ${outScale}x enhance", oom)
            } catch (t: Throwable) {
                EnhanceLog.e("Unexpected failure during ${outScale}x upscale", t)
                diagnostics.recordPageFailure(t.message ?: t.javaClass.simpleName)
                UpscaleOutcome.Failed(t.message ?: t.javaClass.simpleName, t)
            }
        } else {
            diagnostics.recordSessionInitialized(
                backend = EnhanceBackend.DISABLED,
                modelId = spec.id,
                initMs = 0L,
                cacheHit = false,
                epCacheBytes = modelRegistry.epCacheSizeBytes(),
                fallbackReason = "Android API < 24",
            )
            UpscaleOutcome.Failed("ONNX Runtime requires Android 7.0 (API 24+)")
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun runWithApi24Engine(
        srcBitmap: Bitmap,
        spec: EnhanceModelSpec,
        perfMode: String,
        targetScale: Int,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)?,
    ): UpscaleOutcome {
        val holder = getOrCreateSessionHolder(spec, perfMode, onFirstCompileNotice)
        if (isCancelled()) {
            return UpscaleOutcome.Cancelled
        }

        val startMs = try {
            SystemClock.elapsedRealtime()
        } catch (_: Throwable) {
            System.currentTimeMillis()
        }

        NativeTileBridge.ensureSoftwareArgb8888(srcBitmap).use { prepared ->
            val softwareSrc = prepared.bitmap
            val srcW = softwareSrc.width
            val srcH = softwareSrc.height
            if (srcW <= 0 || srcH <= 0) {
                return UpscaleOutcome.Failed("Invalid source dimensions ${srcW}x${srcH}")
            }

            val tileSize = holder.tileSize
            val overlapIn = spec.overlap.coerceIn(4, tileSize / 6)
            val plan = TilePlan.create(srcW, srcH, tileSize, overlapIn, scale = targetScale)

            if (isCancelled()) {
                return UpscaleOutcome.Cancelled
            }

            val ws = obtainWorkspace(
                tileSize = tileSize,
                overlapOut = plan.overlapOut,
                outputWidth = plan.outputWidth,
                scale = targetScale,
                rawNativeScale = holder.nativeScale,
            )
            holder.bindWorkspaceBuffers(ws)

            val dstBitmap = createBitmap(plan.outputWidth, plan.outputHeight)
            val hasAlpha = softwareSrc.hasAlpha()
            dstBitmap.setHasAlpha(hasAlpha)

            var finished = false
            try {
                for (step in plan.tiles) {
                    if (isCancelled()) {
                        return UpscaleOutcome.Cancelled
                    }
                    ws.inputByteBuffer.clear()
                    val extracted = ws.extractTile(
                        srcBitmap = softwareSrc,
                        srcX = step.srcX,
                        srcY = step.srcY,
                        unpremultiplyAlpha = hasAlpha,
                    )
                    if (!extracted) {
                        return UpscaleOutcome.Failed("Native extractTile failed at (${step.tx}, ${step.ty})")
                    }

                    holder.runSingleTile(ws)

                    if (isCancelled()) {
                        return UpscaleOutcome.Cancelled
                    }

                    val blended = ws.blendTile(
                        srcBitmap = if (hasAlpha) softwareSrc else null,
                        dstBitmap = dstBitmap,
                        step = step,
                        overlapOut = plan.overlapOut,
                        applyAlphaFromSrc = hasAlpha,
                    )
                    if (!blended) {
                        return UpscaleOutcome.Failed("Native blendTile failed at (${step.tx}, ${step.ty})")
                    }
                }
                finished = true
            } finally {
                if (!finished && !dstBitmap.isRecycled) {
                    dstBitmap.recycle()
                }
            }

            val endMs = try {
                SystemClock.elapsedRealtime()
            } catch (_: Throwable) {
                System.currentTimeMillis()
            }
            val durationMs = (endMs - startMs).coerceAtLeast(0L)
            diagnostics.recordPageSuccess(durationMs, plan.tileCount)
            EnhanceLog.i(
                "Upscaled ${srcW}x${srcH}->${plan.outputWidth}x${plan.outputHeight} (${targetScale}x): " +
                    "backend=${holder.backend}, model=${spec.id}, perf=${holder.perfMode}, " +
                    "tiles=${plan.tileCount}, overlap=${plan.overlapOut}, durationMs=$durationMs"
            )
            maybeDumpDebugOutput(dstBitmap, spec.id, srcW, srcH)

            return UpscaleOutcome.Success(
                bitmap = dstBitmap,
                backend = holder.backend,
                durationMs = durationMs,
                tileCount = plan.tileCount,
                modelId = spec.id,
                scale = targetScale,
            )
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun runPlanIntoWithApi24Engine(
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        plan: FrameExecutionPlan,
        spec: EnhanceModelSpec,
        perfMode: String,
        targetScale: Int,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)?,
    ): UpscaleOutcome {
        val holder = getOrCreateSessionHolder(spec, perfMode, onFirstCompileNotice)
        if (isCancelled()) {
            return UpscaleOutcome.Cancelled
        }

        if (plan is FrameExecutionPlan.CoalesceWithPrevious || plan is FrameExecutionPlan.ReferenceSlotHit) {
            return UpscaleOutcome.Success(dstBitmap, holder.backend, 0L, 0, spec.id, targetScale)
        }

        val startMs = try {
            SystemClock.elapsedRealtime()
        } catch (_: Throwable) {
            System.currentTimeMillis()
        }

        NativeTileBridge.ensureSoftwareArgb8888(srcBitmap).use { prepared ->
            val softwareSrc = prepared.bitmap
            val srcW = softwareSrc.width
            val srcH = softwareSrc.height
            val expectedW = srcW * targetScale
            val expectedH = srcH * targetScale
            if (srcW <= 0 || srcH <= 0 || dstBitmap.width != expectedW || dstBitmap.height != expectedH) {
                return UpscaleOutcome.Failed(
                    "Invalid dimensions src=${srcW}x${srcH} vs dst=${dstBitmap.width}x${dstBitmap.height} (scale=${targetScale}x)",
                )
            }

            val tileSize = holder.tileSize
            val clampedOverlap = spec.overlap.coerceIn(4, tileSize / 6)
            val overlapIn = (clampedOverlap - (clampedOverlap and 1)).coerceAtLeast(4)
            val hasAlpha = softwareSrc.hasAlpha()
            if (hasAlpha && !dstBitmap.hasAlpha()) {
                dstBitmap.setHasAlpha(true)
            }
            val ws = obtainWorkspace(
                tileSize = tileSize,
                overlapOut = overlapIn * targetScale,
                outputWidth = dstBitmap.width,
                scale = targetScale,
                rawNativeScale = holder.nativeScale,
            )
            holder.bindWorkspaceBuffers(ws)

            val tileCount: Int
            when (plan) {
                is FrameExecutionPlan.FullKeyframe -> {
                    val gridPlan = TilePlan.create(srcW, srcH, tileSize, overlapIn, scale = targetScale)
                    tileCount = gridPlan.tileCount
                    for (step in gridPlan.tiles) {
                        if (isCancelled()) return UpscaleOutcome.Cancelled
                        ws.inputByteBuffer.clear()
                        if (!ws.extractTile(softwareSrc, step.srcX, step.srcY, hasAlpha)) {
                            return UpscaleOutcome.Failed("Native extractTile failed at (${step.tx}, ${step.ty})")
                        }
                        holder.runSingleTile(ws)
                        if (isCancelled()) return UpscaleOutcome.Cancelled
                        if (!ws.blendTile(if (hasAlpha) softwareSrc else null, dstBitmap, step, gridPlan.overlapOut, hasAlpha)) {
                            return UpscaleOutcome.Failed("Native blendTile failed at (${step.tx}, ${step.ty})")
                        }
                    }
                }

                is FrameExecutionPlan.SingleTileRoi -> {
                    val roi = plan.roi
                    tileCount = 1
                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    ws.inputByteBuffer.clear()
                    if (!ws.extractTile(softwareSrc, roi.roiSrcX, roi.roiSrcY, hasAlpha)) {
                        return UpscaleOutcome.Failed("Native ROI extractTile failed")
                    }
                    holder.runSingleTile(ws)
                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    if (!ws.blendRoi(if (hasAlpha) softwareSrc else null, dstBitmap, roi, hasAlpha)) {
                        return UpscaleOutcome.Failed("Native blendRoi failed")
                    }
                }

                is FrameExecutionPlan.PartialGridTiles -> {
                    val gridPlan = plan.tilePlan
                    if (gridPlan.tileSize != tileSize || gridPlan.scale != targetScale) {
                        return runPlanIntoWithApi24Engine(
                            srcBitmap = softwareSrc,
                            dstBitmap = dstBitmap,
                            plan = FrameExecutionPlan.FullKeyframe(plan.refSlotIndex),
                            spec = spec,
                            perfMode = perfMode,
                            targetScale = targetScale,
                            isCancelled = isCancelled,
                            onFirstCompileNotice = onFirstCompileNotice,
                        )
                    }
                    if (!ws.resetPartialStripPass(dstBitmap.width)) {
                        return UpscaleOutcome.Failed("Native resetPartialStripPass failed")
                    }
                    val cols = gridPlan.xSlices.size
                    var inferred = 0
                    for (i in gridPlan.tiles.indices) {
                        val step = gridPlan.tiles[i]
                        val dirty = plan.dirtyTiles[i]
                        if (dirty) {
                            if (isCancelled()) return UpscaleOutcome.Cancelled
                            ws.inputByteBuffer.clear()
                            if (!ws.extractTile(softwareSrc, step.srcX, step.srcY, hasAlpha)) {
                                return UpscaleOutcome.Failed("Native extractTile failed at (${step.tx}, ${step.ty})")
                            }
                            holder.runSingleTile(ws)
                            if (isCancelled()) return UpscaleOutcome.Cancelled
                            inferred++
                        }
                        val leftDirty = step.tx > 0 && plan.dirtyTiles[i - 1]
                        val topDirty = step.ty > 0 && plan.dirtyTiles[i - cols]
                        val isLastInRow = step.tx == cols - 1
                        if (!ws.blendPartialGridTile(
                                srcBitmap = if (hasAlpha) softwareSrc else null,
                                dstBitmap = dstBitmap,
                                step = step,
                                isDirty = dirty,
                                leftDirty = leftDirty,
                                topDirty = topDirty,
                                isLastInRow = isLastInRow,
                                applyAlphaFromSrc = hasAlpha,
                            )
                        ) {
                            return UpscaleOutcome.Failed("Native blendPartialGridTile failed at (${step.tx}, ${step.ty})")
                        }
                    }
                    tileCount = inferred
                }

                is FrameExecutionPlan.CoalesceWithPrevious,
                is FrameExecutionPlan.ReferenceSlotHit -> {
                    tileCount = 0
                }
            }

            val endMs = try {
                SystemClock.elapsedRealtime()
            } catch (_: Throwable) {
                System.currentTimeMillis()
            }
            val durationMs = (endMs - startMs).coerceAtLeast(0L)
            diagnostics.recordPageSuccess(durationMs, tileCount)
            return UpscaleOutcome.Success(
                bitmap = dstBitmap,
                backend = holder.backend,
                durationMs = durationMs,
                tileCount = tileCount,
                modelId = spec.id,
                scale = targetScale,
            )
        }
    }

    private fun obtainWorkspace(
        tileSize: Int,
        overlapOut: Int,
        outputWidth: Int,
        scale: Int,
        rawNativeScale: Int,
    ): NativeTileBridge.Workspace {
        val current = workspace
        if (current != null &&
            current.tileSize == tileSize &&
            current.overlapOut == overlapOut &&
            current.scale == scale &&
            current.rawNativeScale == rawNativeScale
        ) {
            current.ensureStripHandle(outputWidth)
            return current
        }
        if (current != null) {
            for (holder in sessionCache.values) {
                holder.clearPinnedTensors()
            }
            current.close()
        }
        val created = NativeTileBridge.Workspace(
            tileSize = tileSize,
            overlapOut = overlapOut,
            maxOutputWidth = outputWidth.coerceAtLeast(tileSize * scale),
            scale = scale,
            rawNativeScale = rawNativeScale,
        )
        workspace = created
        return created
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun getOrCreateSessionHolder(
        spec: EnhanceModelSpec,
        perfMode: String,
        onFirstCompileNotice: (() -> Unit)?,
    ): OrtSessionHolder {
        val cleanPerf = if (perfMode == EnhanceConfig.PERF_MODE_BALANCED) {
            EnhanceConfig.PERF_MODE_BALANCED
        } else {
            EnhanceConfig.PERF_MODE_BURST
        }
        val sessionKey = "${spec.id}|${spec.sha256}|$cleanPerf"

        sessionCache[sessionKey]?.let { cached ->
            return cached
        }

        val initStart = try {
            SystemClock.elapsedRealtime()
        } catch (_: Throwable) {
            System.currentTimeMillis()
        }

        val modelFile = modelRegistry.ensureModelFileReady(spec)
        val modelSha = spec.sha256.ifBlank { EnhanceModelRegistry.computeSha256(modelFile) }
        val env = OrtEnvironment.getEnvironment()
        val socId = QnnRuntimeEnv.resolveSocIdentifier()
        val ortVersion = try {
            env.version
        } catch (_: Throwable) {
            "ort"
        }
        diagnostics.recordEnvironment(socId, ortVersion)

        val fallbackReasons = ArrayList<String>(2)
        var selectedSession: OrtSession? = null
        var selectedBackend = EnhanceBackend.ORT_CPU
        var cacheHit = false

        val canProbeQnn = QnnRuntimeEnv.isArm64Process() && QnnRuntimeEnv.shouldAttemptQnn()

        // Tier 1: Qualcomm Hexagon NPU via QNN HTP (FP16) with two-stage EPContext cache.
        if (canProbeQnn && QnnRuntimeEnv.hasQnnHtpLibrary(appContext)) {
            QnnRuntimeEnv.ensureAdspLibraryPath(appContext)
            val cacheKey = EnhanceModelRegistry.computeEpContextCacheKey(spec, socId, ortVersion)
            modelRegistry.pruneStaleEpCacheForModel(spec.id, cacheKey)
            val ctxFile = modelRegistry.getEpContextFile(cacheKey)

            // Stage B: fast load from existing EPContext cache
            if (ctxFile.isFile && ctxFile.length() > 0L) {
                try {
                    selectedSession = createQnnHtpRuntimeSession(env, ctxFile, cleanPerf)
                    selectedBackend = EnhanceBackend.QNN_HTP
                    cacheHit = true
                } catch (e: OrtException) {
                    EnhanceLog.w("Stale/corrupt QNN EPContext cache for $cacheKey; removing and recompiling", e)
                    modelRegistry.deleteEpCacheForKey(cacheKey)
                }
            }

            // Stage A -> B: online compile into isolated tmp_{uuid} subdir keeping exact basenames
            if (selectedSession == null) {
                try {
                    onFirstCompileNotice?.invoke()
                } catch (_: Throwable) {
                }
                val tmpDir = File(modelRegistry.getEpCacheDir(), "tmp_${UUID.randomUUID()}")
                try {
                    tmpDir.mkdirs()
                    val tmpCtxFile = File(tmpDir, "${cacheKey}_ctx.onnx")
                    createQnnHtpCompileSession(env, modelFile, tmpCtxFile, cleanPerf).use {
                        // Closing compile session flushes EPContext external .bin files cleanly.
                    }
                    if (!tmpCtxFile.isFile || tmpCtxFile.length() == 0L) {
                        throw OrtException("EPContext file not generated at ${tmpCtxFile.name}")
                    }
                    moveCompiledContextFiles(tmpDir, modelRegistry.getEpCacheDir())
                    selectedSession = createQnnHtpRuntimeSession(env, ctxFile, cleanPerf)
                    selectedBackend = EnhanceBackend.QNN_HTP
                    cacheHit = false
                } catch (t: Throwable) {
                    val reason = "QNN_HTP unavailable: ${t.message ?: t.javaClass.simpleName}"
                    EnhanceLog.w(reason, t)
                    fallbackReasons.add(reason)
                    modelRegistry.deleteEpCacheForKey(cacheKey)
                    selectedSession?.closeQuietly()
                    selectedSession = null
                } finally {
                    tmpDir.deleteRecursively()
                }
            }
        } else if (!QnnRuntimeEnv.isArm64Process()) {
            fallbackReasons.add("Non-arm64 ABI")
        } else if (!QnnRuntimeEnv.shouldAttemptQnn()) {
            fallbackReasons.add("Non-Qualcomm SoC ($socId)")
        } else {
            fallbackReasons.add("libQnnHtp.so not packaged")
        }

        // Tier 2: Qualcomm Adreno GPU via QNN GPU EP
        if (selectedSession == null && canProbeQnn && QnnRuntimeEnv.hasQnnGpuLibrary(appContext)) {
            try {
                selectedSession = createQnnGpuSession(env, modelFile)
                selectedBackend = EnhanceBackend.QNN_GPU
            } catch (t: Throwable) {
                val reason = "QNN_GPU unavailable: ${t.message ?: t.javaClass.simpleName}"
                EnhanceLog.w(reason, t)
                fallbackReasons.add(reason)
                selectedSession = null
            }
        }

        // Tier 3: ORT CPU Fallback
        if (selectedSession == null) {
            selectedSession = createCpuFallbackSession(env, modelFile)
            selectedBackend = EnhanceBackend.ORT_CPU
        }

        val holder: OrtSessionHolder = Api24OrtSessionHolder(
            env = env,
            session = selectedSession,
            backend = selectedBackend,
            modelId = spec.id,
            modelSha256 = modelSha,
            perfMode = cleanPerf,
            fallbackTileSize = spec.tileSize,
            fallbackNativeScale = spec.scale,
        )
        sessionCache[sessionKey] = holder

        val initEnd = try {
            SystemClock.elapsedRealtime()
        } catch (_: Throwable) {
            System.currentTimeMillis()
        }
        val initDurationMs = (initEnd - initStart).coerceAtLeast(0L)
        val epBytes = modelRegistry.epCacheSizeBytes()
        diagnostics.recordSessionInitialized(
            backend = selectedBackend,
            modelId = spec.id,
            initMs = initDurationMs,
            cacheHit = cacheHit,
            epCacheBytes = epBytes,
            fallbackReason = fallbackReasons.takeIf { it.isNotEmpty() }?.joinToString(" | "),
        )
        EnhanceLog.i(
            "Session ready: backend=$selectedBackend, model=${spec.id}, perf=$cleanPerf, " +
                "tile=${holder.tileSize}, initMs=$initDurationMs, cacheHit=$cacheHit, " +
                "epCacheBytes=$epBytes, soc=$socId, ort=$ortVersion"
        )
        return holder
    }

    private fun maybeDumpDebugOutput(bitmap: Bitmap, modelId: String, srcW: Int, srcH: Int) {
        if (!BuildConfig.DEBUG) return
        try {
            val extCache = appContext.externalCacheDir ?: return
            val dumpDir = File(extCache, "enhance_debug_dump")
            if (!dumpDir.isDirectory) return
            val safeModel = QnnRuntimeEnv.sanitizeToken(modelId)
            val outFile = File(dumpDir, "${safeModel}_${srcW}x${srcH}_out.png")
            FileOutputStream(outFile).use { out ->
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            }
        } catch (t: Throwable) {
            EnhanceLog.w("Debug dump failed for ${modelId}_${srcW}x${srcH}", t)
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun createQnnHtpCompileSession(
        env: OrtEnvironment,
        rawModelFile: File,
        tmpCtxOnnxFile: File,
        perfMode: String,
    ): OrtSession {
        val htpPath = QnnRuntimeEnv.resolveQnnHtpPath(appContext)
        OrtSession.SessionOptions().use { opts ->
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            opts.addConfigEntry("ep.context_enable", "1")
            opts.addConfigEntry("ep.context_embed_mode", "0")
            opts.addConfigEntry("ep.context_file_path", tmpCtxOnnxFile.absolutePath)
            opts.addQnn(
                mapOf(
                    "backend_path" to htpPath,
                    "htp_performance_mode" to perfMode,
                    "enable_htp_fp16_precision" to "1",
                    "htp_graph_finalization_optimization_mode" to "2",
                )
            )
            return env.createSession(rawModelFile.absolutePath, opts)
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun createQnnHtpRuntimeSession(
        env: OrtEnvironment,
        ctxOnnxFile: File,
        perfMode: String,
    ): OrtSession {
        val htpPath = QnnRuntimeEnv.resolveQnnHtpPath(appContext)
        OrtSession.SessionOptions().use { opts ->
            opts.addQnn(
                mapOf(
                    "backend_path" to htpPath,
                    "htp_performance_mode" to perfMode,
                    "enable_htp_fp16_precision" to "1",
                )
            )
            return env.createSession(ctxOnnxFile.absolutePath, opts)
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun createQnnGpuSession(
        env: OrtEnvironment,
        rawModelFile: File,
    ): OrtSession {
        val gpuPath = QnnRuntimeEnv.resolveQnnGpuPath(appContext)
        return try {
            OrtSession.SessionOptions().use { opts ->
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                opts.addQnn(
                    mapOf(
                        "backend_path" to gpuPath,
                        "precision_mode" to "fp16",
                    )
                )
                env.createSession(rawModelFile.absolutePath, opts)
            }
        } catch (_: OrtException) {
            OrtSession.SessionOptions().use { opts ->
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                opts.addQnn(mapOf("backend_path" to gpuPath))
                env.createSession(rawModelFile.absolutePath, opts)
            }
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun createCpuFallbackSession(
        env: OrtEnvironment,
        rawModelFile: File,
    ): OrtSession {
        OrtSession.SessionOptions().use { opts ->
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            opts.setIntraOpNumThreads(4)
            return env.createSession(rawModelFile.absolutePath, opts)
        }
    }

    private fun moveCompiledContextFiles(srcDir: File, dstDir: File) {
        dstDir.mkdirs()
        val files = srcDir.listFiles() ?: return
        for (srcFile in files) {
            if (!srcFile.isFile) continue
            val dstFile = File(dstDir, srcFile.name)
            if (dstFile.exists()) {
                dstFile.delete()
            }
            if (!srcFile.renameTo(dstFile)) {
                srcFile.copyTo(dstFile, overwrite = true)
                srcFile.delete()
            }
        }
    }

    @Synchronized
    override fun releaseSession() {
        releaseSessionInternal(keepWorkspace = false)
        diagnostics.clearSession()
    }

    private fun releaseSessionInternal(keepWorkspace: Boolean) {
        val values = sessionCache.values.toList()
        sessionCache.clear()
        for (holder in values) {
            holder.close()
        }
        if (!keepWorkspace) {
            workspace?.close()
            workspace = null
        }
    }

    @Synchronized
    override fun close() {
        releaseSession()
    }
}

private interface OrtSessionHolder : Closeable {
    val backend: EnhanceBackend
    val modelId: String
    val modelSha256: String
    val perfMode: String
    val tileSize: Int
    val nativeScale: Int

    fun bindWorkspaceBuffers(ws: NativeTileBridge.Workspace)
    fun runSingleTile(ws: NativeTileBridge.Workspace)
    fun clearPinnedTensors()
}

@RequiresApi(Build.VERSION_CODES.N)
private fun OrtSession.closeQuietly() {
    try {
        close()
    } catch (_: Throwable) {
    }
}

@RequiresApi(Build.VERSION_CODES.N)
private class Api24OrtSessionHolder(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    override val backend: EnhanceBackend,
    override val modelId: String,
    override val modelSha256: String,
    override val perfMode: String,
    fallbackTileSize: Int,
    fallbackNativeScale: Int,
) : OrtSessionHolder {

    val inputName: String
    val outputName: String
    override val tileSize: Int
    override val nativeScale: Int
    val tileOutSize: Int
    val inputShape: LongArray
    val outputShape: LongArray

    private var boundWorkspace: NativeTileBridge.Workspace? = null
    private var inputTensor: OnnxTensor? = null
    private var outputTensor: OnnxTensor? = null
    private var pinnedOutputSupported: Boolean = true

    init {
        val inEntry = session.inputInfo.entries.firstOrNull()
            ?: throw IllegalStateException("ONNX session has no inputs")
        val outEntry = session.outputInfo.entries.firstOrNull()
            ?: throw IllegalStateException("ONNX session has no outputs")
        inputName = inEntry.key
        outputName = outEntry.key

        val inInfo = inEntry.value.info as? TensorInfo
        val shape = inInfo?.shape
        val resolvedTile = if (shape != null && shape.size == 4 && shape[2] > 0L) {
            shape[2].toInt()
        } else {
            fallbackTileSize
        }
        tileSize = resolvedTile

        val outInfo = outEntry.value.info as? TensorInfo
        val outTensorShape = outInfo?.shape
        val resolvedOutH = if (outTensorShape != null && outTensorShape.size == 4 && outTensorShape[2] > 0L) {
            outTensorShape[2].toInt()
        } else {
            resolvedTile * fallbackNativeScale
        }
        nativeScale = if (resolvedOutH % resolvedTile == 0 && (resolvedOutH / resolvedTile) in 2..4) {
            resolvedOutH / resolvedTile
        } else {
            fallbackNativeScale.coerceIn(2, 4)
        }
        tileOutSize = resolvedTile * nativeScale
        inputShape = longArrayOf(1L, 3L, tileSize.toLong(), tileSize.toLong())
        outputShape = longArrayOf(1L, 3L, tileOutSize.toLong(), tileOutSize.toLong())
    }

    override fun bindWorkspaceBuffers(ws: NativeTileBridge.Workspace) {
        check(ws.tileSize == tileSize && ws.rawTileOutSize == tileOutSize) {
            "Workspace geometry mismatch: ws=${ws.tileSize}->${ws.rawTileOutSize} vs model=${tileSize}->${tileOutSize}"
        }
        if (boundWorkspace === ws && inputTensor != null && outputTensor != null) {
            return
        }
        clearPinnedTensors()
        ws.inputByteBuffer.clear()
        ws.modelOutputByteBuffer.clear()
        inputTensor = OnnxTensor.createTensor(env, ws.inputByteBuffer, inputShape, OnnxJavaType.FLOAT)
        outputTensor = OnnxTensor.createTensor(env, ws.modelOutputByteBuffer, outputShape, OnnxJavaType.FLOAT)
        boundWorkspace = ws
    }

    override fun runSingleTile(ws: NativeTileBridge.Workspace) {
        bindWorkspaceBuffers(ws)
        val inT = checkNotNull(inputTensor)
        val outT = checkNotNull(outputTensor)
        val inputs = Collections.singletonMap(inputName, inT)

        var wrotePinned = false
        if (pinnedOutputSupported) {
            try {
                session.run(inputs, Collections.singletonMap(outputName, outT)).use {
                    // Pinned outputs are owned by caller (`ownedByResult = false`); Result.close() keeps outT alive.
                }
                wrotePinned = true
            } catch (e: OrtException) {
                EnhanceLog.w("Pinned ORT output failed on $backend; falling back to copy output", e)
                pinnedOutputSupported = false
            }
        }

        if (!wrotePinned) {
            session.run(inputs).use { result ->
                val rawOut = result.get(0) as? OnnxTensor
                    ?: throw IllegalStateException("Unexpected non-tensor ORT output")
                ws.modelOutputByteBuffer.clear()
                ws.modelOutputByteBuffer.asFloatBuffer().put(rawOut.floatBuffer)
            }
        }

        check(ws.resampleModelOutputToOutputIfNeeded()) {
            "Native resampleTilePlanarChw failed (${ws.rawTileOutSize} -> ${ws.tileOutSize})"
        }
    }

    override fun clearPinnedTensors() {
        try {
            inputTensor?.close()
        } catch (_: Throwable) {
        }
        try {
            outputTensor?.close()
        } catch (_: Throwable) {
        }
        inputTensor = null
        outputTensor = null
        boundWorkspace = null
    }

    override fun close() {
        clearPinnedTensors()
        try {
            session.close()
        } catch (_: Throwable) {
        }
    }
}
