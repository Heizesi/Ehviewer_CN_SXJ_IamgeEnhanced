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
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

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
        val effOverlap = TilePlan.clampOverlapIn(effTile, spec.overlap)
        return TileGeometry(effTile, effOverlap, effOverlap * outScale, outScale)
    }

    fun resolveExecutionTileGeometry(
        execPlan: ModelExecutionPlan,
        perfMode: String,
        onFirstCompileNotice: (() -> Unit)? = null,
    ): TileGeometry {
        return when (execPlan) {
            is ModelExecutionPlan.SinglePass -> resolveTileGeometry(
                spec = execPlan.spec,
                perfMode = perfMode,
                onFirstCompileNotice = onFirstCompileNotice,
                targetScale = execPlan.targetScale,
            )

            is ModelExecutionPlan.TwoPass2x -> {
                val outScale = execPlan.targetScale.coerceIn(2, 4)
                val p1 = resolveTileGeometry(
                    spec = execPlan.spec2x,
                    perfMode = perfMode,
                    onFirstCompileNotice = onFirstCompileNotice,
                    targetScale = 2,
                )
                if (outScale <= 2) {
                    p1
                } else {
                    val virtTile = (p1.tileSize / 2).coerceAtLeast(32)
                    val virtOverlap = TilePlan.clampOverlapIn(virtTile, p1.overlapIn / 2)
                    TileGeometry(virtTile, virtOverlap, virtOverlap * outScale, outScale)
                }
            }
        }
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

    fun upscalePlanInto(
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        plan: FrameExecutionPlan,
        execPlan: ModelExecutionPlan,
        perfMode: String,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)? = null,
    ): UpscaleOutcome {
        return when (execPlan) {
            is ModelExecutionPlan.SinglePass -> upscaleInto(
                srcBitmap = srcBitmap,
                dstBitmap = dstBitmap,
                plan = plan,
                spec = execPlan.spec,
                perfMode = perfMode,
                isCancelled = isCancelled,
                onFirstCompileNotice = onFirstCompileNotice,
                targetScale = execPlan.targetScale,
            )

            is ModelExecutionPlan.TwoPass2x -> {
                val outcome = upscaleWithPlan(
                    srcBitmap = srcBitmap,
                    execPlan = execPlan,
                    perfMode = perfMode,
                    isCancelled = isCancelled,
                    onFirstCompileNotice = onFirstCompileNotice,
                )
                if (outcome is UpscaleOutcome.Success) {
                    try {
                        TemporalFrameAnalyzer.copyOrShiftBitmap(outcome.bitmap, dstBitmap, 0, 0)
                    } finally {
                        if (!outcome.bitmap.isRecycled && outcome.bitmap !== dstBitmap) {
                            outcome.bitmap.recycle()
                        }
                    }
                    outcome.copy(bitmap = dstBitmap)
                } else {
                    outcome
                }
            }
        }
    }

    fun setOfflineBatchMode(active: Boolean) {}

    fun trimMemory(keepActiveSession: Boolean = false) {
        if (!keepActiveSession) {
            releaseSession()
        }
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

    @Volatile
    private var maxCachedSessions: Int = MAX_CACHED_SESSIONS_ONLINE

    @Volatile
    private var maxCachedWorkspaces: Int = MAX_CACHED_WORKSPACES_ONLINE

    private data class WorkspaceKey(
        val tileSize: Int,
        val overlapOut: Int,
        val scale: Int,
        val rawNativeScale: Int,
        val tileOutSize: Int,
        val inputFp16: Boolean,
        val rawOutputFp16: Boolean,
    )

    private val sessionCache = object : LinkedHashMap<String, OrtSessionHolder>(4, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, OrtSessionHolder>?): Boolean {
            if (size > maxCachedSessions) {
                eldest?.value?.close()
                return true
            }
            return false
        }
    }
    private val workspaceCache = object : LinkedHashMap<WorkspaceKey, NativeTileBridge.Workspace>(4, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<WorkspaceKey, NativeTileBridge.Workspace>?): Boolean {
            if (size > maxCachedWorkspaces) {
                eldest?.value?.let { detachAndCloseWorkspace(it) }
                return true
            }
            return false
        }
    }
    private var cascadePass1Workspace: NativeTileBridge.Workspace? = null
    private var cascadeMidBitmap: Bitmap? = null
    private val npuExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(
            {
                try {
                    android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DISPLAY)
                } catch (_: Throwable) {
                }
                runnable.run()
            },
            "EhEnhanceNpuPipe",
        ).apply { isDaemon = true }
    }

    companion object {
        private const val MAX_CACHED_SESSIONS_ONLINE = 2
        private const val MAX_CACHED_SESSIONS_OFFLINE_BATCH = 3
        private const val MAX_CACHED_WORKSPACES_ONLINE = 2
        private const val MAX_CACHED_WORKSPACES_OFFLINE_BATCH = 3
        private const val STATIC_MID_BITMAP_RETAIN_MAX_PIXELS = 2_000_000L
    }

    @Synchronized
    override fun setOfflineBatchMode(active: Boolean) {
        maxCachedSessions = if (active) {
            MAX_CACHED_SESSIONS_OFFLINE_BATCH
        } else {
            MAX_CACHED_SESSIONS_ONLINE
        }
        maxCachedWorkspaces = if (active) {
            MAX_CACHED_WORKSPACES_OFFLINE_BATCH
        } else {
            MAX_CACHED_WORKSPACES_ONLINE
        }
        if (!active) {
            trimSessionCacheTo(maxCachedSessions)
            trimWorkspaceCacheTo(maxCachedWorkspaces)
            releaseCascadeScratch()
        }
    }

    @Synchronized
    override fun trimMemory(keepActiveSession: Boolean) {
        if (!keepActiveSession) {
            releaseSession()
            return
        }
        trimSessionCacheTo(1)
        trimWorkspaceCacheTo(1)
        releaseCascadeScratch()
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
                val overlapIn = TilePlan.clampOverlapIn(tileSize, spec.overlap)
                return TileGeometry(tileSize, overlapIn, overlapIn * outScale, outScale)
            } catch (_: Throwable) {
                // Fall back cleanly to declared metadata geometry; upscaleInto surfaces errors cleanly.
            }
        }
        val effTile = spec.tileSize.coerceAtLeast(32)
        val effOverlap = TilePlan.clampOverlapIn(effTile, spec.overlap)
        return TileGeometry(effTile, effOverlap, effOverlap * outScale, outScale)
    }

    @Synchronized
    override fun upscaleWithPlan(
        srcBitmap: Bitmap,
        execPlan: ModelExecutionPlan,
        perfMode: String,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)?,
    ): UpscaleOutcome {
        if (execPlan !is ModelExecutionPlan.TwoPass2x || execPlan.targetScale !in 3..4) {
            return super.upscaleWithPlan(srcBitmap, execPlan, perfMode, isCancelled, onFirstCompileNotice)
        }
        if (srcBitmap.isRecycled) {
            return UpscaleOutcome.Failed("Source bitmap is already recycled")
        }
        if (isCancelled()) {
            return UpscaleOutcome.Cancelled
        }
        val outScale = execPlan.targetScale.coerceIn(3, 4)
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) {
            return UpscaleOutcome.Failed("ONNX Runtime requires Android 7.0 (API 24+)")
        }
        val srcW = srcBitmap.width
        val srcH = srcBitmap.height
        if (srcW <= 0 || srcH <= 0) {
            return UpscaleOutcome.Failed("Invalid source dimensions ${srcW}x${srcH}")
        }
        return try {
            val dstBitmap = createBitmap(srcW * outScale, srcH * outScale)
            var keepDst = false
            try {
                val outcome = runTwoPassPlanIntoWithApi24Engine(
                    srcBitmap = srcBitmap,
                    dstBitmap = dstBitmap,
                    plan = FrameExecutionPlan.FullKeyframe(),
                    spec2x = execPlan.spec2x,
                    perfMode = perfMode,
                    targetScale = outScale,
                    isCancelled = isCancelled,
                    onFirstCompileNotice = onFirstCompileNotice,
                )
                if (outcome is UpscaleOutcome.Success) {
                    keepDst = true
                    EnhanceLog.i(
                        "Upscaled TwoPass ${srcW}x${srcH}->${dstBitmap.width}x${dstBitmap.height} (${outScale}x): " +
                            "backend=${outcome.backend}, model=${execPlan.spec2x.id}, tiles=${outcome.tileCount}, " +
                            "durationMs=${outcome.durationMs}",
                    )
                    maybeDumpDebugOutput(dstBitmap, execPlan.spec2x.id, srcW, srcH)
                }
                outcome
            } finally {
                if (!keepDst && !dstBitmap.isRecycled) {
                    dstBitmap.recycle()
                }
                val mid = cascadeMidBitmap
                if (mid != null && !mid.isRecycled &&
                    mid.width.toLong() * mid.height.toLong() > STATIC_MID_BITMAP_RETAIN_MAX_PIXELS
                ) {
                    mid.recycle()
                    cascadeMidBitmap = null
                }
            }
        } catch (oom: OutOfMemoryError) {
            EnhanceLog.e("OOM during TwoPass ${outScale}x upscale", oom)
            diagnostics.recordPageFailure("OutOfMemoryError")
            UpscaleOutcome.Failed("Out of memory during ${outScale}x enhance", oom)
        } catch (t: Throwable) {
            EnhanceLog.e("Unexpected failure during TwoPass ${outScale}x upscale", t)
            diagnostics.recordPageFailure(t.message ?: t.javaClass.simpleName)
            UpscaleOutcome.Failed(t.message ?: t.javaClass.simpleName, t)
        }
    }

    @Synchronized
    override fun upscalePlanInto(
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        plan: FrameExecutionPlan,
        execPlan: ModelExecutionPlan,
        perfMode: String,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)?,
    ): UpscaleOutcome {
        if (execPlan !is ModelExecutionPlan.TwoPass2x || execPlan.targetScale !in 3..4) {
            return super.upscalePlanInto(
                srcBitmap = srcBitmap,
                dstBitmap = dstBitmap,
                plan = plan,
                execPlan = execPlan,
                perfMode = perfMode,
                isCancelled = isCancelled,
                onFirstCompileNotice = onFirstCompileNotice,
            )
        }
        if (srcBitmap.isRecycled || dstBitmap.isRecycled) {
            return UpscaleOutcome.Failed("Source or destination bitmap is already recycled")
        }
        if (isCancelled()) {
            return UpscaleOutcome.Cancelled
        }
        val outScale = execPlan.targetScale.coerceIn(3, 4)
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            try {
                runTwoPassPlanIntoWithApi24Engine(
                    srcBitmap = srcBitmap,
                    dstBitmap = dstBitmap,
                    plan = plan,
                    spec2x = execPlan.spec2x,
                    perfMode = perfMode,
                    targetScale = outScale,
                    isCancelled = isCancelled,
                    onFirstCompileNotice = onFirstCompileNotice,
                )
            } catch (oom: OutOfMemoryError) {
                EnhanceLog.e("OOM during temporal TwoPass ${outScale}x upscale", oom)
                diagnostics.recordPageFailure("OutOfMemoryError")
                UpscaleOutcome.Failed("Out of memory during ${outScale}x enhance", oom)
            } catch (t: Throwable) {
                EnhanceLog.e("Unexpected failure during temporal TwoPass ${outScale}x upscale", t)
                diagnostics.recordPageFailure(t.message ?: t.javaClass.simpleName)
                UpscaleOutcome.Failed(t.message ?: t.javaClass.simpleName, t)
            } finally {
                val mid = cascadeMidBitmap
                if (mid != null && !mid.isRecycled &&
                    mid.width.toLong() * mid.height.toLong() > STATIC_MID_BITMAP_RETAIN_MAX_PIXELS
                ) {
                    mid.recycle()
                    cascadeMidBitmap = null
                }
            }
        } else {
            UpscaleOutcome.Failed("ONNX Runtime requires Android 7.0 (API 24+)")
        }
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
            val overlapIn = TilePlan.clampOverlapIn(tileSize, spec.overlap)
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
                inputFp16 = holder.inputFp16,
                rawOutputFp16 = holder.outputFp16,
            )

            val dstBitmap = createBitmap(plan.outputWidth, plan.outputHeight)
            val hasAlpha = softwareSrc.hasAlpha()
            dstBitmap.setHasAlpha(hasAlpha)

            var inferredTiles = plan.tileCount
            var solidTiles = 0
            var smoothTiles = 0
            var finished = false
            try {
                when (
                    val pipe = runTileGridPipeline(
                        holder = holder,
                        ws = ws,
                        gridPlan = plan,
                        dirtyMask = null,
                        extractSrcBitmap = softwareSrc,
                        srcCoordinateScale = 1,
                        unpremultiplyExtractAlpha = hasAlpha,
                        blendAlphaSrcBitmap = if (hasAlpha) softwareSrc else null,
                        dstBitmap = dstBitmap,
                        applyAlphaFromSrc = hasAlpha,
                        maskBlocks = null,
                        maskBw = 0,
                        maskBh = 0,
                        blockOutSize = 0,
                        isCancelled = isCancelled,
                        labelPrefix = "Static",
                    )
                ) {
                    is GridPipeResult.Cancelled -> return UpscaleOutcome.Cancelled
                    is GridPipeResult.Failed -> return UpscaleOutcome.Failed(pipe.reason)
                    is GridPipeResult.Ok -> {
                        inferredTiles = pipe.inferredTiles
                        solidTiles = pipe.solidTiles
                        smoothTiles = pipe.smoothTiles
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
            diagnostics.recordPageSuccess(durationMs, inferredTiles)
            EnhanceLog.i(
                "Upscaled ${srcW}x${srcH}->${plan.outputWidth}x${plan.outputHeight} (${targetScale}x): " +
                    "backend=${holder.backend}, model=${spec.id}, perf=${holder.perfMode}, " +
                    "tiles=$inferredTiles/${plan.tileCount} (solid=$solidTiles, smooth=$smoothTiles), " +
                    "overlap=${plan.overlapOut}, durationMs=$durationMs"
            )
            maybeDumpDebugOutput(dstBitmap, spec.id, srcW, srcH)

            return UpscaleOutcome.Success(
                bitmap = dstBitmap,
                backend = holder.backend,
                durationMs = durationMs,
                tileCount = inferredTiles,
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

        if (plan is FrameExecutionPlan.CoalesceWithPrevious ||
            plan is FrameExecutionPlan.ReferenceSlotHit ||
            plan is FrameExecutionPlan.BlockMotionWarpOnly
        ) {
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
            val overlapIn = TilePlan.clampOverlapIn(tileSize, spec.overlap)
            val hasAlpha = softwareSrc.hasAlpha()
            if (hasAlpha && !dstBitmap.hasAlpha()) {
                dstBitmap.setHasAlpha(true)
            }
            val wm = plan.writeMask
            val blockOutSize = 8 * targetScale
            val ws = obtainWorkspace(
                tileSize = tileSize,
                overlapOut = overlapIn * targetScale,
                outputWidth = dstBitmap.width,
                scale = targetScale,
                rawNativeScale = holder.nativeScale,
                inputFp16 = holder.inputFp16,
                rawOutputFp16 = holder.outputFp16,
            )
            holder.bindWorkspaceBuffers(ws)

            val tileCount: Int
            when (plan) {
                is FrameExecutionPlan.FullKeyframe -> {
                    val gridPlan = TilePlan.create(srcW, srcH, tileSize, overlapIn, scale = targetScale)
                    when (
                        val pipe = runTileGridPipeline(
                            holder = holder,
                            ws = ws,
                            gridPlan = gridPlan,
                            dirtyMask = null,
                            extractSrcBitmap = softwareSrc,
                            srcCoordinateScale = 1,
                            unpremultiplyExtractAlpha = hasAlpha,
                            blendAlphaSrcBitmap = if (hasAlpha) softwareSrc else null,
                            dstBitmap = dstBitmap,
                            applyAlphaFromSrc = hasAlpha,
                            maskBlocks = wm?.blocks,
                            maskBw = wm?.blockWidth ?: 0,
                            maskBh = wm?.blockHeight ?: 0,
                            blockOutSize = blockOutSize,
                            isCancelled = isCancelled,
                            labelPrefix = "FullKeyframe",
                        )
                    ) {
                        is GridPipeResult.Cancelled -> return UpscaleOutcome.Cancelled
                        is GridPipeResult.Failed -> return UpscaleOutcome.Failed(pipe.reason)
                        is GridPipeResult.Ok -> tileCount = pipe.inferredTiles
                    }
                }

                is FrameExecutionPlan.SingleTileRoi -> {
                    val roi = plan.roi
                    tileCount = 1
                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    if (!ws.extractTile(softwareSrc, roi.roiSrcX, roi.roiSrcY, hasAlpha, slotIndex = 0)) {
                        return UpscaleOutcome.Failed("Native ROI extractTile failed")
                    }
                    holder.runSingleTile(ws, slotIndex = 0)
                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    if (!ws.blendRoi(
                            srcBitmap = if (hasAlpha) softwareSrc else null,
                            dstBitmap = dstBitmap,
                            roi = roi,
                            applyAlphaFromSrc = hasAlpha,
                            maskBlocks = wm?.blocks,
                            maskBw = wm?.blockWidth ?: 0,
                            maskBh = wm?.blockHeight ?: 0,
                            blockOutSize = blockOutSize,
                            slotIndex = 0,
                        )
                    ) {
                        return UpscaleOutcome.Failed("Native blendRoi failed")
                    }
                }

                is FrameExecutionPlan.MultiTileRoiAtlas -> {
                    if (plan.atlasTileSize != tileSize || plan.patches.isEmpty()) {
                        return runPlanIntoWithApi24Engine(
                            srcBitmap = softwareSrc,
                            dstBitmap = dstBitmap,
                            plan = FrameExecutionPlan.FullKeyframe(
                                refSlotIndex = plan.refSlotIndex,
                                diff = plan.diff,
                                writeMask = plan.writeMask,
                                encoderDirtyX = plan.encoderDirtyX,
                                encoderDirtyY = plan.encoderDirtyY,
                                encoderDirtyW = plan.encoderDirtyW,
                                encoderDirtyH = plan.encoderDirtyH,
                            ),
                            spec = spec,
                            perfMode = perfMode,
                            targetScale = targetScale,
                            isCancelled = isCancelled,
                            onFirstCompileNotice = onFirstCompileNotice,
                        )
                    }
                    tileCount = 1
                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    val rects = plan.toNativePatchRects()
                    if (!ws.extractAtlasPatches(softwareSrc, rects, plan.patches.size, hasAlpha, slotIndex = 0)) {
                        return UpscaleOutcome.Failed("Native MultiTileRoiAtlas extractAtlasPatches failed")
                    }
                    holder.runSingleTile(ws, slotIndex = 0)
                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    for (patch in plan.patches) {
                        if (!ws.blendRoi(
                                srcBitmap = if (hasAlpha) softwareSrc else null,
                                dstBitmap = dstBitmap,
                                roi = patch.roi,
                                applyAlphaFromSrc = hasAlpha,
                                maskBlocks = wm?.blocks,
                                maskBw = wm?.blockWidth ?: 0,
                                maskBh = wm?.blockHeight ?: 0,
                                blockOutSize = blockOutSize,
                                slotIndex = 0,
                            )
                        ) {
                            return UpscaleOutcome.Failed("Native MultiTileRoiAtlas blendRoi failed")
                        }
                    }
                }

                is FrameExecutionPlan.PartialGridTiles -> {
                    val gridPlan = plan.tilePlan
                    if (gridPlan.tileSize != tileSize || gridPlan.scale != targetScale || gridPlan.overlapIn != overlapIn) {
                        return runPlanIntoWithApi24Engine(
                            srcBitmap = softwareSrc,
                            dstBitmap = dstBitmap,
                            plan = FrameExecutionPlan.FullKeyframe(
                                refSlotIndex = plan.refSlotIndex,
                                diff = plan.diff,
                                writeMask = plan.writeMask,
                                encoderDirtyX = plan.encoderDirtyX,
                                encoderDirtyY = plan.encoderDirtyY,
                                encoderDirtyW = plan.encoderDirtyW,
                                encoderDirtyH = plan.encoderDirtyH,
                            ),
                            spec = spec,
                            perfMode = perfMode,
                            targetScale = targetScale,
                            isCancelled = isCancelled,
                            onFirstCompileNotice = onFirstCompileNotice,
                        )
                    }
                    when (
                        val pipe = runTileGridPipeline(
                            holder = holder,
                            ws = ws,
                            gridPlan = gridPlan,
                            dirtyMask = plan.dirtyTiles,
                            extractSrcBitmap = softwareSrc,
                            srcCoordinateScale = 1,
                            unpremultiplyExtractAlpha = hasAlpha,
                            blendAlphaSrcBitmap = if (hasAlpha) softwareSrc else null,
                            dstBitmap = dstBitmap,
                            applyAlphaFromSrc = hasAlpha,
                            maskBlocks = wm?.blocks,
                            maskBw = wm?.blockWidth ?: 0,
                            maskBh = wm?.blockHeight ?: 0,
                            blockOutSize = blockOutSize,
                            isCancelled = isCancelled,
                            labelPrefix = "PartialGrid",
                        )
                    ) {
                        is GridPipeResult.Cancelled -> return UpscaleOutcome.Cancelled
                        is GridPipeResult.Failed -> return UpscaleOutcome.Failed(pipe.reason)
                        is GridPipeResult.Ok -> tileCount = pipe.inferredTiles
                    }
                }

                is FrameExecutionPlan.CoalesceWithPrevious,
                is FrameExecutionPlan.ReferenceSlotHit,
                is FrameExecutionPlan.BlockMotionWarpOnly -> {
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

    @RequiresApi(Build.VERSION_CODES.N)
    private fun runTwoPassPlanIntoWithApi24Engine(
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        plan: FrameExecutionPlan,
        spec2x: EnhanceModelSpec,
        perfMode: String,
        targetScale: Int,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)?,
    ): UpscaleOutcome {
        val holder = getOrCreateSessionHolder(spec2x, perfMode, onFirstCompileNotice)
        if (isCancelled()) {
            return UpscaleOutcome.Cancelled
        }
        if (holder.nativeScale != 2 || holder.tileSize < 64 || holder.tileSize % 2 != 0) {
            return super.upscalePlanInto(
                srcBitmap = srcBitmap,
                dstBitmap = dstBitmap,
                plan = plan,
                execPlan = ModelExecutionPlan.TwoPass2x(spec2x, targetScale),
                perfMode = perfMode,
                isCancelled = isCancelled,
                onFirstCompileNotice = onFirstCompileNotice,
            )
        }
        if (plan is FrameExecutionPlan.CoalesceWithPrevious ||
            plan is FrameExecutionPlan.ReferenceSlotHit ||
            plan is FrameExecutionPlan.BlockMotionWarpOnly
        ) {
            return UpscaleOutcome.Success(dstBitmap, holder.backend, 0L, 0, spec2x.id, targetScale)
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
            val p1Overlap = TilePlan.clampOverlapIn(tileSize, spec2x.overlap)
            val virtTile = tileSize / 2
            val virtOverlap = TilePlan.clampOverlapIn(virtTile, p1Overlap / 2)
            val p2OverlapOut = virtOverlap * targetScale
            val hasAlpha = softwareSrc.hasAlpha()
            if (hasAlpha && !dstBitmap.hasAlpha()) {
                dstBitmap.setHasAlpha(true)
            }
            val wm = plan.writeMask
            val blockOutSize = 8 * targetScale

            val ws2 = obtainWorkspace(
                tileSize = tileSize,
                overlapOut = p2OverlapOut,
                outputWidth = dstBitmap.width,
                scale = targetScale,
                rawNativeScale = holder.nativeScale,
                effectiveTileOutSize = virtTile * targetScale,
                inputFp16 = holder.inputFp16,
                rawOutputFp16 = holder.outputFp16,
            )

            var effectivePlan: FrameExecutionPlan = plan
            if (effectivePlan is FrameExecutionPlan.SingleTileRoi) {
                val roi = effectivePlan.roi
                val p1SrcX = if (srcW <= tileSize) 0 else (roi.roiSrcX - (tileSize - virtTile) / 2).coerceIn(0, srcW - tileSize)
                val p1SrcY = if (srcH <= tileSize) 0 else (roi.roiSrcY - (tileSize - virtTile) / 2).coerceIn(0, srcH - tileSize)
                val cropX = (roi.roiSrcX - p1SrcX) * 2
                val cropY = (roi.roiSrcY - p1SrcY) * 2
                val fitsTwoPassRoi = cropX >= 0 && cropY >= 0 &&
                    cropX + tileSize <= ws2.rawTileOutSize &&
                    cropY + tileSize <= ws2.rawTileOutSize &&
                    roi.validX0 >= 0 && roi.validY0 >= 0 &&
                    roi.validX0 + roi.validW <= ws2.tileOutSize &&
                    roi.validY0 + roi.validH <= ws2.tileOutSize
                if (!fitsTwoPassRoi) {
                    effectivePlan = FrameExecutionPlan.FullKeyframe(
                        refSlotIndex = effectivePlan.refSlotIndex,
                        diff = effectivePlan.diff,
                        writeMask = effectivePlan.writeMask,
                        encoderDirtyX = roi.encoderDirtyX,
                        encoderDirtyY = roi.encoderDirtyY,
                        encoderDirtyW = roi.encoderDirtyW,
                        encoderDirtyH = roi.encoderDirtyH,
                    )
                }
            } else if (effectivePlan is FrameExecutionPlan.MultiTileRoiAtlas) {
                val fitsAtlas = effectivePlan.atlasTileSize == virtTile &&
                    tileSize == virtTile * 2 &&
                    effectivePlan.patches.isNotEmpty() &&
                    effectivePlan.patches.all { p ->
                        p.roi.validX0 >= 0 && p.roi.validY0 >= 0 &&
                            p.roi.validX0 + p.roi.validW <= ws2.tileOutSize &&
                            p.roi.validY0 + p.roi.validH <= ws2.tileOutSize
                    }
                if (!fitsAtlas) {
                    effectivePlan = FrameExecutionPlan.FullKeyframe(
                        refSlotIndex = effectivePlan.refSlotIndex,
                        diff = effectivePlan.diff,
                        writeMask = effectivePlan.writeMask,
                        encoderDirtyX = effectivePlan.encoderDirtyX,
                        encoderDirtyY = effectivePlan.encoderDirtyY,
                        encoderDirtyW = effectivePlan.encoderDirtyW,
                        encoderDirtyH = effectivePlan.encoderDirtyH,
                    )
                }
            } else if (effectivePlan is FrameExecutionPlan.PartialGridTiles) {
                val gp = effectivePlan.tilePlan
                if (gp.tileSize != virtTile || gp.scale != targetScale || gp.overlapIn != virtOverlap) {
                    effectivePlan = FrameExecutionPlan.FullKeyframe(
                        refSlotIndex = effectivePlan.refSlotIndex,
                        diff = effectivePlan.diff,
                        writeMask = effectivePlan.writeMask,
                        encoderDirtyX = effectivePlan.encoderDirtyX,
                        encoderDirtyY = effectivePlan.encoderDirtyY,
                        encoderDirtyW = effectivePlan.encoderDirtyW,
                        encoderDirtyH = effectivePlan.encoderDirtyH,
                    )
                }
            }

            val tileCount: Int
            when (effectivePlan) {
                is FrameExecutionPlan.SingleTileRoi -> {
                    val roi = effectivePlan.roi
                    val p1SrcX = if (srcW <= tileSize) 0 else (roi.roiSrcX - (tileSize - virtTile) / 2).coerceIn(0, srcW - tileSize)
                    val p1SrcY = if (srcH <= tileSize) 0 else (roi.roiSrcY - (tileSize - virtTile) / 2).coerceIn(0, srcH - tileSize)
                    val cropX = (roi.roiSrcX - p1SrcX) * 2
                    val cropY = (roi.roiSrcY - p1SrcY) * 2

                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    holder.bindWorkspaceBuffers(ws2)
                    if (!ws2.extractTile(softwareSrc, p1SrcX, p1SrcY, hasAlpha, slotIndex = 0)) {
                        return UpscaleOutcome.Failed("Native TwoPass Pass-1 ROI extractTile failed")
                    }
                    holder.runSingleTileRawOnly(ws2, slotIndex = 0)
                    if (isCancelled()) return UpscaleOutcome.Cancelled

                    ws2.slots[0].inputByteBuffer.clear()
                    NativeTileBridge.ensureLoaded()
                    if (!NativeTileBridge.nativeExtractSubTilePlanarBlurred(
                            srcByteBuffer = ws2.slots[0].modelOutputByteBuffer,
                            srcSize = ws2.rawTileOutSize,
                            srcIsFp16 = ws2.rawOutputFp16,
                            cropX = cropX,
                            cropY = cropY,
                            dstByteBuffer = ws2.slots[0].inputByteBuffer,
                            dstSize = tileSize,
                            dstIsFp16 = ws2.inputFp16,
                            sigma = EnhanceConfig.TWOPASS_MID_BLUR_SIGMA,
                        )
                    ) {
                        return UpscaleOutcome.Failed("Native extractSubTilePlanarBlurred failed")
                    }
                    holder.runSingleTile(ws2, slotIndex = 0)
                    if (isCancelled()) return UpscaleOutcome.Cancelled

                    if (!ws2.blendRoi(
                            srcBitmap = if (hasAlpha) softwareSrc else null,
                            dstBitmap = dstBitmap,
                            roi = roi,
                            applyAlphaFromSrc = hasAlpha,
                            maskBlocks = wm?.blocks,
                            maskBw = wm?.blockWidth ?: 0,
                            maskBh = wm?.blockHeight ?: 0,
                            blockOutSize = blockOutSize,
                            slotIndex = 0,
                        )
                    ) {
                        return UpscaleOutcome.Failed("Native TwoPass blendRoi failed")
                    }

                    val postX = if (roi.encoderDirtyW > 0) roi.encoderDirtyX else roi.dstX
                    val postY = if (roi.encoderDirtyH > 0) roi.encoderDirtyY else roi.dstY
                    val postW = if (roi.encoderDirtyW > 0) roi.encoderDirtyW else roi.validW
                    val postH = if (roi.encoderDirtyH > 0) roi.encoderDirtyH else roi.validH
                    if (postW > 0 && postH > 0 &&
                        !NativeTileBridge.nativeApplyTwoPassPostRegion(
                            srcBitmap = softwareSrc,
                            dstBitmap = dstBitmap,
                            rectX = postX,
                            rectY = postY,
                            rectW = postW,
                            rectH = postH,
                            flatGamma = EnhanceConfig.TWOPASS_FLAT_GAMMA,
                            usmAmount = EnhanceConfig.TWOPASS_USM_AMOUNT,
                            usmSigma = EnhanceConfig.TWOPASS_USM_SIGMA,
                            hasAlpha = hasAlpha,
                            maskBlocks = wm?.blocks,
                            maskBw = wm?.blockWidth ?: 0,
                            maskBh = wm?.blockHeight ?: 0,
                            blockOutSize = blockOutSize,
                        )
                    ) {
                        return UpscaleOutcome.Failed("Native applyTwoPassPostRegion (ROI) failed")
                    }
                    tileCount = 2
                }

                is FrameExecutionPlan.MultiTileRoiAtlas -> {
                    // Place the virtTile x virtTile (128x128) virtual atlas inside the central
                    // [pad .. pad+virtTile) window of Pass-1 [tileSize, tileSize] (256x256),
                    // expanding outer-border slots outward by pad (64px) for extra Pass-1 context.
                    val pad = (tileSize - virtTile) / 2
                    val p1Rects = IntArray(effectivePlan.patches.size * 6)
                    for (i in effectivePlan.patches.indices) {
                        val p = effectivePlan.patches[i]
                        val base = i * 6
                        val expandL = if (p.slotX == 0) pad else 0
                        val expandR = if (p.slotX + p.slotW == virtTile) pad else 0
                        val expandT = if (p.slotY == 0) pad else 0
                        val expandB = if (p.slotY + p.slotH == virtTile) pad else 0
                        p1Rects[base + 0] = if (p.slotX == 0) 0 else p.slotX + pad
                        p1Rects[base + 1] = if (p.slotY == 0) 0 else p.slotY + pad
                        p1Rects[base + 2] = p.slotW + expandL + expandR
                        p1Rects[base + 3] = p.slotH + expandT + expandB
                        p1Rects[base + 4] = p.cropSrcX - expandL
                        p1Rects[base + 5] = p.cropSrcY - expandT
                    }

                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    holder.bindWorkspaceBuffers(ws2)
                    if (!ws2.extractAtlasPatches(softwareSrc, p1Rects, effectivePlan.patches.size, hasAlpha, slotIndex = 0)) {
                        return UpscaleOutcome.Failed("Native TwoPass Pass-1 Atlas extractAtlasPatches failed")
                    }
                    holder.runSingleTileRawOnly(ws2, slotIndex = 0)
                    if (isCancelled()) return UpscaleOutcome.Cancelled

                    ws2.slots[0].inputByteBuffer.clear()
                    NativeTileBridge.ensureLoaded()
                    if (!NativeTileBridge.nativeExtractSubTilePlanarBlurred(
                            srcByteBuffer = ws2.slots[0].modelOutputByteBuffer,
                            srcSize = ws2.rawTileOutSize,
                            srcIsFp16 = ws2.rawOutputFp16,
                            cropX = pad * 2,
                            cropY = pad * 2,
                            dstByteBuffer = ws2.slots[0].inputByteBuffer,
                            dstSize = tileSize,
                            dstIsFp16 = ws2.inputFp16,
                            sigma = EnhanceConfig.TWOPASS_MID_BLUR_SIGMA,
                        )
                    ) {
                        return UpscaleOutcome.Failed("Native TwoPass Atlas extractSubTilePlanarBlurred failed")
                    }
                    holder.runSingleTile(ws2, slotIndex = 0)
                    if (isCancelled()) return UpscaleOutcome.Cancelled

                    for (patch in effectivePlan.patches) {
                        val roi = patch.roi
                        if (!ws2.blendRoi(
                                srcBitmap = if (hasAlpha) softwareSrc else null,
                                dstBitmap = dstBitmap,
                                roi = roi,
                                applyAlphaFromSrc = hasAlpha,
                                maskBlocks = wm?.blocks,
                                maskBw = wm?.blockWidth ?: 0,
                                maskBh = wm?.blockHeight ?: 0,
                                blockOutSize = blockOutSize,
                                slotIndex = 0,
                            )
                        ) {
                            return UpscaleOutcome.Failed("Native TwoPass Atlas blendRoi failed")
                        }
                        val postX = if (roi.encoderDirtyW > 0) roi.encoderDirtyX else roi.dstX
                        val postY = if (roi.encoderDirtyH > 0) roi.encoderDirtyY else roi.dstY
                        val postW = if (roi.encoderDirtyW > 0) roi.encoderDirtyW else roi.validW
                        val postH = if (roi.encoderDirtyH > 0) roi.encoderDirtyH else roi.validH
                        if (postW > 0 && postH > 0 &&
                            !NativeTileBridge.nativeApplyTwoPassPostRegion(
                                srcBitmap = softwareSrc,
                                dstBitmap = dstBitmap,
                                rectX = postX,
                                rectY = postY,
                                rectW = postW,
                                rectH = postH,
                                flatGamma = EnhanceConfig.TWOPASS_FLAT_GAMMA,
                                usmAmount = EnhanceConfig.TWOPASS_USM_AMOUNT,
                                usmSigma = EnhanceConfig.TWOPASS_USM_SIGMA,
                                hasAlpha = hasAlpha,
                                maskBlocks = wm?.blocks,
                                maskBw = wm?.blockWidth ?: 0,
                                maskBh = wm?.blockHeight ?: 0,
                                blockOutSize = blockOutSize,
                            )
                        ) {
                            return UpscaleOutcome.Failed("Native applyTwoPassPostRegion (Atlas) failed")
                        }
                    }
                    tileCount = 2
                }

                is FrameExecutionPlan.FullKeyframe,
                is FrameExecutionPlan.PartialGridTiles -> {
                    val p1Plan = TilePlan.create(srcW, srcH, tileSize, p1Overlap, scale = 2)
                    val midW = p1Plan.outputWidth
                    val midH = p1Plan.outputHeight
                    val p2Plan = if (effectivePlan is FrameExecutionPlan.PartialGridTiles) {
                        effectivePlan.tilePlan
                    } else {
                        TilePlan.create(srcW, srcH, virtTile, virtOverlap, scale = targetScale)
                    }
                    val p2Dirty: BooleanArray? = (effectivePlan as? FrameExecutionPlan.PartialGridTiles)?.dirtyTiles
                    val blurPad = ceil((EnhanceConfig.TWOPASS_MID_BLUR_SIGMA * 3.0f).toDouble()).toInt().coerceAtLeast(0)

                    val p1Dirty: BooleanArray?
                    val midBoxX0: Int
                    val midBoxY0: Int
                    val midBoxX1: Int
                    val midBoxY1: Int
                    if (p2Dirty == null) {
                        p1Dirty = null
                        midBoxX0 = 0
                        midBoxY0 = 0
                        midBoxX1 = midW
                        midBoxY1 = midH
                    } else {
                        val mask1 = BooleanArray(p1Plan.tileCount)
                        var mbX0 = midW
                        var mbY0 = midH
                        var mbX1 = 0
                        var mbY1 = 0
                        for (i in p2Plan.tiles.indices) {
                            if (!p2Dirty[i]) continue
                            val s = p2Plan.tiles[i]
                            val sReadX0 = (2 * s.srcX).coerceIn(0, midW - 1)
                            val sReadY0 = (2 * s.srcY).coerceIn(0, midH - 1)
                            val sReadX1 = (2 * s.srcX + tileSize).coerceIn(sReadX0 + 1, midW)
                            val sReadY1 = (2 * s.srcY + tileSize).coerceIn(sReadY0 + 1, midH)
                            mbX0 = min(mbX0, sReadX0)
                            mbY0 = min(mbY0, sReadY0)
                            mbX1 = max(mbX1, sReadX1)
                            mbY1 = max(mbY1, sReadY1)

                            val reqX0 = (sReadX0 - blurPad).coerceAtLeast(0)
                            val reqY0 = (sReadY0 - blurPad).coerceAtLeast(0)
                            val reqX1 = (sReadX1 + blurPad).coerceAtMost(midW)
                            val reqY1 = (sReadY1 + blurPad).coerceAtMost(midH)
                            for (k in p1Plan.tiles.indices) {
                                if (mask1[k]) continue
                                val p = p1Plan.tiles[k]
                                if (p.dstX < reqX1 && (p.dstX + p.validW) > reqX0 &&
                                    p.dstY < reqY1 && (p.dstY + p.validH) > reqY0
                                ) {
                                    mask1[k] = true
                                }
                            }
                        }
                        if (mbX0 >= mbX1 || mbY0 >= mbY1) {
                            return UpscaleOutcome.Success(dstBitmap, holder.backend, 0L, 0, spec2x.id, targetScale)
                        }
                        p1Dirty = mask1
                        midBoxX0 = mbX0
                        midBoxY0 = mbY0
                        midBoxX1 = mbX1
                        midBoxY1 = mbY1
                    }

                    val midBitmap = obtainCascadeMidBitmap(midW, midH)
                    val ws1 = if (ws2.tileOutSize == 2 * tileSize && ws2.overlapOut == p1Plan.overlapOut) {
                        ws2.ensureStripHandle(max(dstBitmap.width, midW))
                        ws2
                    } else {
                        obtainCascadePass1Workspace(
                            tileSize = tileSize,
                            overlapOut = p1Plan.overlapOut,
                            outputWidth = midW,
                            rawNativeScale = holder.nativeScale,
                            inputFp16 = holder.inputFp16,
                            rawOutputFp16 = holder.outputFp16,
                        )
                    }

                    val p1Inferred: Int
                    when (
                        val p1Pipe = runTileGridPipeline(
                            holder = holder,
                            ws = ws1,
                            gridPlan = p1Plan,
                            dirtyMask = p1Dirty,
                            extractSrcBitmap = softwareSrc,
                            srcCoordinateScale = 1,
                            unpremultiplyExtractAlpha = hasAlpha,
                            blendAlphaSrcBitmap = null,
                            dstBitmap = midBitmap,
                            applyAlphaFromSrc = false,
                            maskBlocks = null,
                            maskBw = 0,
                            maskBh = 0,
                            blockOutSize = 0,
                            isCancelled = isCancelled,
                            labelPrefix = "TwoPass Pass-1",
                        )
                    ) {
                        is GridPipeResult.Cancelled -> return UpscaleOutcome.Cancelled
                        is GridPipeResult.Failed -> return UpscaleOutcome.Failed(p1Pipe.reason)
                        is GridPipeResult.Ok -> p1Inferred = p1Pipe.inferredTiles
                    }

                    NativeTileBridge.ensureLoaded()
                    if (!NativeTileBridge.nativeBlurBitmapRegion(
                            bitmap = midBitmap,
                            rectX = midBoxX0,
                            rectY = midBoxY0,
                            rectW = midBoxX1 - midBoxX0,
                            rectH = midBoxY1 - midBoxY0,
                            sigma = EnhanceConfig.TWOPASS_MID_BLUR_SIGMA,
                        )
                    ) {
                        return UpscaleOutcome.Failed("Native blurBitmapRegion failed")
                    }

                    val p2Inferred: Int
                    when (
                        val p2Pipe = runTileGridPipeline(
                            holder = holder,
                            ws = ws2,
                            gridPlan = p2Plan,
                            dirtyMask = p2Dirty,
                            extractSrcBitmap = midBitmap,
                            srcCoordinateScale = 2,
                            unpremultiplyExtractAlpha = false,
                            blendAlphaSrcBitmap = if (hasAlpha) softwareSrc else null,
                            dstBitmap = dstBitmap,
                            applyAlphaFromSrc = hasAlpha,
                            maskBlocks = wm?.blocks,
                            maskBw = wm?.blockWidth ?: 0,
                            maskBh = wm?.blockHeight ?: 0,
                            blockOutSize = blockOutSize,
                            isCancelled = isCancelled,
                            labelPrefix = "TwoPass Pass-2",
                        )
                    ) {
                        is GridPipeResult.Cancelled -> return UpscaleOutcome.Cancelled
                        is GridPipeResult.Failed -> return UpscaleOutcome.Failed(p2Pipe.reason)
                        is GridPipeResult.Ok -> p2Inferred = p2Pipe.inferredTiles
                    }
                    val inferred = p1Inferred + p2Inferred

                    val postRect = when {
                        wm != null -> wm.alignedEncoderRect(targetScale, dstBitmap.width, dstBitmap.height)
                        p2Dirty != null -> computeDirtyOutputBounds(p2Plan, p2Dirty)
                        else -> intArrayOf(0, 0, dstBitmap.width, dstBitmap.height)
                    }
                    if (postRect[2] > 0 && postRect[3] > 0 &&
                        !NativeTileBridge.nativeApplyTwoPassPostRegion(
                            srcBitmap = softwareSrc,
                            dstBitmap = dstBitmap,
                            rectX = postRect[0],
                            rectY = postRect[1],
                            rectW = postRect[2],
                            rectH = postRect[3],
                            flatGamma = EnhanceConfig.TWOPASS_FLAT_GAMMA,
                            usmAmount = EnhanceConfig.TWOPASS_USM_AMOUNT,
                            usmSigma = EnhanceConfig.TWOPASS_USM_SIGMA,
                            hasAlpha = hasAlpha,
                            maskBlocks = wm?.blocks,
                            maskBw = wm?.blockWidth ?: 0,
                            maskBh = wm?.blockHeight ?: 0,
                            blockOutSize = blockOutSize,
                        )
                    ) {
                        return UpscaleOutcome.Failed("Native applyTwoPassPostRegion failed")
                    }
                    tileCount = inferred
                }

                is FrameExecutionPlan.CoalesceWithPrevious,
                is FrameExecutionPlan.ReferenceSlotHit,
                is FrameExecutionPlan.BlockMotionWarpOnly -> {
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
                modelId = spec2x.id,
                scale = targetScale,
            )
        }
    }

    private sealed class GridPipeResult {
        data class Ok(
            val inferredTiles: Int,
            val solidTiles: Int = 0,
            val smoothTiles: Int = 0,
        ) : GridPipeResult()
        object Cancelled : GridPipeResult()
        data class Failed(val reason: String) : GridPipeResult()
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun runTileGridPipeline(
        holder: OrtSessionHolder,
        ws: NativeTileBridge.Workspace,
        gridPlan: TilePlan,
        dirtyMask: BooleanArray?,
        extractSrcBitmap: Bitmap,
        srcCoordinateScale: Int,
        unpremultiplyExtractAlpha: Boolean,
        blendAlphaSrcBitmap: Bitmap?,
        dstBitmap: Bitmap,
        applyAlphaFromSrc: Boolean,
        maskBlocks: ByteArray?,
        maskBw: Int,
        maskBh: Int,
        blockOutSize: Int,
        isCancelled: () -> Boolean,
        labelPrefix: String,
    ): GridPipeResult {
        holder.bindWorkspaceBuffers(ws)
        if (dirtyMask != null && !ws.resetPartialStripPass(dstBitmap.width)) {
            return GridPipeResult.Failed("Native $labelPrefix resetPartialStripPass failed")
        }

        val totalTiles = gridPlan.tiles.size
        val dirtyIndices: IntArray = if (dirtyMask == null) {
            IntArray(totalTiles) { it }
        } else {
            var count = 0
            for (i in 0 until totalTiles) {
                if (dirtyMask[i]) count++
            }
            val arr = IntArray(count)
            var pos = 0
            for (i in 0 until totalTiles) {
                if (dirtyMask[i]) arr[pos++] = i
            }
            arr
        }

        val cols = gridPlan.xSlices.size

        fun flushNonDirtyRange(fromInclusive: Int, toExclusive: Int): String? {
            val mask = dirtyMask ?: return null
            for (idx in fromInclusive until toExclusive) {
                val step = gridPlan.tiles[idx]
                val leftDirty = step.tx > 0 && mask[idx - 1]
                val topDirty = step.ty > 0 && mask[idx - cols]
                val isLastInRow = step.tx == cols - 1
                if (!ws.blendPartialGridTile(
                        srcBitmap = blendAlphaSrcBitmap,
                        dstBitmap = dstBitmap,
                        step = step,
                        isDirty = false,
                        leftDirty = leftDirty,
                        topDirty = topDirty,
                        isLastInRow = isLastInRow,
                        applyAlphaFromSrc = applyAlphaFromSrc,
                        maskBlocks = maskBlocks,
                        maskBw = maskBw,
                        maskBh = maskBh,
                        blockOutSize = blockOutSize,
                        slotIndex = 0,
                    )
                ) {
                    return "Native $labelPrefix blendPartialGridTile failed at (${step.tx}, ${step.ty})"
                }
            }
            return null
        }

        fun blendDirtyTile(tileIdx: Int, slotIdx: Int, needResample: Boolean = true): String? {
            if (needResample && !ws.resampleModelOutputToOutputIfNeeded(slotIdx)) {
                return "Native $labelPrefix resampleTilePlanarChw failed (${ws.rawTileOutSize}->${ws.tileOutSize})"
            }
            val step = gridPlan.tiles[tileIdx]
            if (dirtyMask == null) {
                if (!ws.blendTile(
                        srcBitmap = blendAlphaSrcBitmap,
                        dstBitmap = dstBitmap,
                        step = step,
                        overlapOut = gridPlan.overlapOut,
                        applyAlphaFromSrc = applyAlphaFromSrc,
                        maskBlocks = maskBlocks,
                        maskBw = maskBw,
                        maskBh = maskBh,
                        blockOutSize = blockOutSize,
                        slotIndex = slotIdx,
                    )
                ) {
                    return "Native $labelPrefix blendTile failed at (${step.tx}, ${step.ty})"
                }
            } else {
                val leftDirty = step.tx > 0 && dirtyMask[tileIdx - 1]
                val topDirty = step.ty > 0 && dirtyMask[tileIdx - cols]
                val isLastInRow = step.tx == cols - 1
                if (!ws.blendPartialGridTile(
                        srcBitmap = blendAlphaSrcBitmap,
                        dstBitmap = dstBitmap,
                        step = step,
                        isDirty = true,
                        leftDirty = leftDirty,
                        topDirty = topDirty,
                        isLastInRow = isLastInRow,
                        applyAlphaFromSrc = applyAlphaFromSrc,
                        maskBlocks = maskBlocks,
                        maskBw = maskBw,
                        maskBh = maskBh,
                        blockOutSize = blockOutSize,
                        slotIndex = slotIdx,
                    )
                ) {
                    return "Native $labelPrefix blendPartialGridTile failed at (${step.tx}, ${step.ty})"
                }
            }
            return null
        }

        val dirtyCount = dirtyIndices.size
        if (dirtyCount == 0) {
            flushNonDirtyRange(0, totalTiles)?.let { return GridPipeResult.Failed(it) }
            return GridPipeResult.Ok(0, 0, 0)
        }

        val dirtyModes = IntArray(dirtyCount)
        val solidColors = FloatArray(dirtyCount * 3)
        val rgbScratch = FloatArray(3)
        var solidCount = 0
        var smoothCount = 0

        fun scanToNextNeural(startDirtyPos: Int, extractSlot: Int): Int {
            for (p in startDirtyPos until dirtyCount) {
                val tileIdx = dirtyIndices[p]
                val step = gridPlan.tiles[tileIdx]
                val mode = ws.probeAndExtractIfNeural(
                    srcBitmap = extractSrcBitmap,
                    srcX = srcCoordinateScale * step.srcX,
                    srcY = srcCoordinateScale * step.srcY,
                    unpremultiplyAlpha = unpremultiplyExtractAlpha,
                    outSolidRgb = rgbScratch,
                    slotIndex = extractSlot,
                )
                if (mode == NativeTileBridge.TILE_MODE_ERROR) {
                    return -2
                }
                dirtyModes[p] = mode
                when (mode) {
                    NativeTileBridge.TILE_MODE_SOLID -> {
                        val cBase = p * 3
                        solidColors[cBase + 0] = rgbScratch[0]
                        solidColors[cBase + 1] = rgbScratch[1]
                        solidColors[cBase + 2] = rgbScratch[2]
                        solidCount++
                    }

                    NativeTileBridge.TILE_MODE_SMOOTH -> {
                        smoothCount++
                    }

                    else -> {
                        return p
                    }
                }
            }
            return dirtyCount
        }

        fun blendBypassAndGapRange(
            fromDirtyPos: Int,
            toDirtyPosExclusive: Int,
            prevBlendedTileIdx: Int,
            scratchSlot: Int,
        ): String? {
            var cursorTileIdx = prevBlendedTileIdx + 1
            for (p in fromDirtyPos until toDirtyPosExclusive) {
                val tileIdx = dirtyIndices[p]
                flushNonDirtyRange(cursorTileIdx, tileIdx)?.let { return it }
                val step = gridPlan.tiles[tileIdx]
                val mode = dirtyModes[p]
                val cBase = p * 3
                if (!ws.synthesizeBypassTile(
                        srcBitmap = extractSrcBitmap,
                        srcX = srcCoordinateScale * step.srcX,
                        srcY = srcCoordinateScale * step.srcY,
                        unpremultiplyAlpha = unpremultiplyExtractAlpha,
                        mode = mode,
                        solidR = solidColors[cBase + 0],
                        solidG = solidColors[cBase + 1],
                        solidB = solidColors[cBase + 2],
                        slotIndex = scratchSlot,
                    )
                ) {
                    return "Native $labelPrefix synthesizeBypassTile failed at (${step.tx}, ${step.ty})"
                }
                blendDirtyTile(tileIdx, scratchSlot, needResample = false)?.let { return it }
                cursorTileIdx = tileIdx + 1
            }
            val endTileExclusive = if (toDirtyPosExclusive < dirtyCount) {
                dirtyIndices[toDirtyPosExclusive]
            } else {
                totalTiles
            }
            flushNonDirtyRange(cursorTileIdx, endTileExclusive)?.let { return it }
            return null
        }

        if (isCancelled()) return GridPipeResult.Cancelled
        val firstNeuralPos = scanToNextNeural(0, extractSlot = 0)
        if (firstNeuralPos == -2) {
            return GridPipeResult.Failed("Native $labelPrefix probeAndExtractIfNeural failed")
        }

        if (firstNeuralPos >= dirtyCount) {
            // Entire frame/page consists of SOLID and/or SMOOTH tiles -> 0 NPU submissions!
            blendBypassAndGapRange(0, dirtyCount, prevBlendedTileIdx = -1, scratchSlot = 0)
                ?.let { return GridPipeResult.Failed(it) }
            return GridPipeResult.Ok(0, solidCount, smoothCount)
        }

        // Flush any leading non-dirty or bypass tiles before firstNeuralPos using free slot 1
        // (slot 0.inputByteBuffer already holds firstNeuralPos).
        blendBypassAndGapRange(0, firstNeuralPos, prevBlendedTileIdx = -1, scratchSlot = 1)
            ?.let { return GridPipeResult.Failed(it) }

        var neuralCount = 0
        var prevNeuralPos = -1
        var curNeuralPos = firstNeuralPos

        while (curNeuralPos < dirtyCount) {
            val curSlot = neuralCount and 1
            val altSlot = (neuralCount + 1) and 1
            neuralCount++
            val future = npuExecutor.submit(Callable { holder.runSingleTileRawOnly(ws, curSlot) })

            var cpuFailReason: String? = null
            var cpuCancelled = false
            var cpuThrowable: Throwable? = null
            var nextNeuralPos = dirtyCount
            try {
                if (prevNeuralPos >= 0) {
                    val prevTileIdx = dirtyIndices[prevNeuralPos]
                    cpuFailReason = blendDirtyTile(prevTileIdx, altSlot, needResample = true)
                    if (cpuFailReason == null) {
                        cpuFailReason = blendBypassAndGapRange(
                            fromDirtyPos = prevNeuralPos + 1,
                            toDirtyPosExclusive = curNeuralPos,
                            prevBlendedTileIdx = prevTileIdx,
                            scratchSlot = altSlot,
                        )
                    }
                }
                if (cpuFailReason == null) {
                    cpuCancelled = isCancelled()
                }
                if (cpuFailReason == null && !cpuCancelled) {
                    nextNeuralPos = scanToNextNeural(curNeuralPos + 1, extractSlot = altSlot)
                    if (nextNeuralPos == -2) {
                        cpuFailReason = "Native $labelPrefix probeAndExtractIfNeural failed"
                    }
                }
            } catch (t: Throwable) {
                cpuThrowable = t
            }

            var npuThrowable: Throwable? = null
            var interrupted = false
            while (true) {
                try {
                    future.get()
                    break
                } catch (ee: ExecutionException) {
                    npuThrowable = ee.cause ?: ee
                    break
                } catch (ie: InterruptedException) {
                    // Wait uninterruptibly for EhEnhanceNpuPipe to finish native session.run()
                    // before releasing OrtQnnUpscaler's monitor (prevents concurrent session close UAF).
                    interrupted = true
                    if (npuThrowable == null) {
                        npuThrowable = ie
                    }
                }
            }
            if (interrupted) {
                Thread.currentThread().interrupt()
            }
            if (npuThrowable != null) throw npuThrowable
            if (cpuThrowable != null) throw cpuThrowable
            if (cpuFailReason != null) return GridPipeResult.Failed(cpuFailReason)
            if (cpuCancelled || isCancelled()) return GridPipeResult.Cancelled

            prevNeuralPos = curNeuralPos
            curNeuralPos = nextNeuralPos
        }

        val lastSlot = (neuralCount - 1) and 1
        val lastNeuralTileIdx = dirtyIndices[prevNeuralPos]
        blendDirtyTile(lastNeuralTileIdx, lastSlot, needResample = true)
            ?.let { return GridPipeResult.Failed(it) }
        blendBypassAndGapRange(
            fromDirtyPos = prevNeuralPos + 1,
            toDirtyPosExclusive = dirtyCount,
            prevBlendedTileIdx = lastNeuralTileIdx,
            scratchSlot = lastSlot,
        )?.let { return GridPipeResult.Failed(it) }
        return GridPipeResult.Ok(neuralCount, solidCount, smoothCount)
    }

    private fun computeDirtyOutputBounds(tilePlan: TilePlan, dirtyTiles: BooleanArray): IntArray {
        var minX = tilePlan.outputWidth
        var minY = tilePlan.outputHeight
        var maxX = 0
        var maxY = 0
        for (i in tilePlan.tiles.indices) {
            if (!dirtyTiles[i]) continue
            val step = tilePlan.tiles[i]
            minX = min(minX, step.dstX)
            minY = min(minY, step.dstY)
            maxX = max(maxX, step.dstX + step.validW)
            maxY = max(maxY, step.dstY + step.validH)
        }
        if (minX >= maxX || minY >= maxY) {
            return intArrayOf(0, 0, 0, 0)
        }
        val x0 = minX.coerceIn(0, tilePlan.outputWidth)
        val y0 = minY.coerceIn(0, tilePlan.outputHeight)
        val x1 = maxX.coerceIn(x0, tilePlan.outputWidth)
        val y1 = maxY.coerceIn(y0, tilePlan.outputHeight)
        return intArrayOf(x0, y0, x1 - x0, y1 - y0)
    }

    private fun obtainWorkspace(
        tileSize: Int,
        overlapOut: Int,
        outputWidth: Int,
        scale: Int,
        rawNativeScale: Int,
        effectiveTileOutSize: Int = tileSize * scale,
        inputFp16: Boolean = false,
        rawOutputFp16: Boolean = false,
    ): NativeTileBridge.Workspace {
        val key = WorkspaceKey(
            tileSize = tileSize,
            overlapOut = overlapOut,
            scale = scale,
            rawNativeScale = rawNativeScale,
            tileOutSize = effectiveTileOutSize,
            inputFp16 = inputFp16,
            rawOutputFp16 = rawOutputFp16,
        )
        workspaceCache[key]?.let { cached ->
            cached.ensureStripHandle(outputWidth)
            return cached
        }
        val created = NativeTileBridge.Workspace(
            tileSize = tileSize,
            overlapOut = overlapOut,
            maxOutputWidth = outputWidth.coerceAtLeast(effectiveTileOutSize),
            scale = scale,
            rawNativeScale = rawNativeScale,
            effectiveTileOutSize = effectiveTileOutSize,
            inputFp16 = inputFp16,
            rawOutputFp16 = rawOutputFp16,
        )
        workspaceCache[key] = created
        return created
    }

    private fun obtainCascadePass1Workspace(
        tileSize: Int,
        overlapOut: Int,
        outputWidth: Int,
        rawNativeScale: Int,
        inputFp16: Boolean = false,
        rawOutputFp16: Boolean = false,
    ): NativeTileBridge.Workspace {
        val tileOut = tileSize * 2
        val current = cascadePass1Workspace
        if (current != null &&
            current.tileSize == tileSize &&
            current.overlapOut == overlapOut &&
            current.scale == 2 &&
            current.rawNativeScale == rawNativeScale &&
            current.tileOutSize == tileOut &&
            current.inputFp16 == inputFp16 &&
            current.rawOutputFp16 == rawOutputFp16
        ) {
            current.ensureStripHandle(outputWidth)
            return current
        }
        if (current != null) {
            detachAndCloseWorkspace(current)
        }
        val created = NativeTileBridge.Workspace(
            tileSize = tileSize,
            overlapOut = overlapOut,
            maxOutputWidth = outputWidth.coerceAtLeast(tileOut),
            scale = 2,
            rawNativeScale = rawNativeScale,
            effectiveTileOutSize = tileOut,
            inputFp16 = inputFp16,
            rawOutputFp16 = rawOutputFp16,
        )
        cascadePass1Workspace = created
        return created
    }

    private fun obtainCascadeMidBitmap(midW: Int, midH: Int): Bitmap {
        val current = cascadeMidBitmap
        if (current != null && !current.isRecycled && current.width == midW && current.height == midH) {
            current.setHasAlpha(false)
            return current
        }
        if (current != null && !current.isRecycled) {
            current.recycle()
        }
        val created = createBitmap(midW, midH)
        created.setHasAlpha(false)
        cascadeMidBitmap = created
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
        val modelPrefix = "${spec.id}|${spec.sha256}|"
        val sessionKey = "$modelPrefix$cleanPerf"

        sessionCache[sessionKey]?.let { cached ->
            return cached
        }

        // Never hold two simultaneous QNN/ORT sessions for the same model under different perfModes.
        val stalePerfIter = sessionCache.entries.iterator()
        while (stalePerfIter.hasNext()) {
            val entry = stalePerfIter.next()
            if (entry.key.startsWith(modelPrefix) && entry.key != sessionKey) {
                entry.value.close()
                stalePerfIter.remove()
            }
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

    private fun detachAndCloseWorkspace(ws: NativeTileBridge.Workspace) {
        for (holder in sessionCache.values) {
            if (holder.isBoundToWorkspace(ws)) {
                holder.clearPinnedTensors()
            }
        }
        ws.close()
    }

    private fun trimSessionCacheTo(targetMax: Int) {
        val iter = sessionCache.entries.iterator()
        while (sessionCache.size > targetMax && iter.hasNext()) {
            val eldest = iter.next()
            eldest.value.close()
            iter.remove()
        }
    }

    private fun trimWorkspaceCacheTo(targetMax: Int) {
        val iter = workspaceCache.entries.iterator()
        while (workspaceCache.size > targetMax && iter.hasNext()) {
            val eldest = iter.next()
            detachAndCloseWorkspace(eldest.value)
            iter.remove()
        }
    }

    private fun releaseCascadeScratch() {
        cascadePass1Workspace?.let { detachAndCloseWorkspace(it) }
        cascadePass1Workspace = null
        val mid = cascadeMidBitmap
        cascadeMidBitmap = null
        if (mid != null && !mid.isRecycled) {
            mid.recycle()
        }
    }

    private fun releaseSessionInternal(keepWorkspace: Boolean) {
        val values = sessionCache.values.toList()
        sessionCache.clear()
        for (holder in values) {
            holder.close()
        }
        if (!keepWorkspace) {
            val workspaces = workspaceCache.values.toList()
            workspaceCache.clear()
            for (ws in workspaces) {
                ws.close()
            }
            releaseCascadeScratch()
        }
    }

    @Synchronized
    override fun close() {
        releaseSession()
        npuExecutor.shutdown()
    }
}

private interface OrtSessionHolder : Closeable {
    val backend: EnhanceBackend
    val modelId: String
    val modelSha256: String
    val perfMode: String
    val tileSize: Int
    val nativeScale: Int
    val inputFp16: Boolean
    val outputFp16: Boolean

    fun bindWorkspaceBuffers(ws: NativeTileBridge.Workspace)
    fun isBoundToWorkspace(ws: NativeTileBridge.Workspace): Boolean
    fun runSingleTileRawOnly(ws: NativeTileBridge.Workspace, slotIndex: Int = 0)
    fun runSingleTile(ws: NativeTileBridge.Workspace, slotIndex: Int = 0)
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
    override val inputFp16: Boolean
    override val outputFp16: Boolean
    val tileOutSize: Int
    val inputShape: LongArray
    val outputShape: LongArray

    private var boundWorkspace: NativeTileBridge.Workspace? = null
    private val inputTensors = arrayOfNulls<OnnxTensor>(NativeTileBridge.Workspace.SLOT_COUNT)
    private val outputTensors = arrayOfNulls<OnnxTensor>(NativeTileBridge.Workspace.SLOT_COUNT)

    @Volatile
    private var pinnedOutputSupported: Boolean = true

    init {
        val inEntry = session.inputInfo.entries.firstOrNull()
            ?: throw IllegalStateException("ONNX session has no inputs")
        val outEntry = session.outputInfo.entries.firstOrNull()
            ?: throw IllegalStateException("ONNX session has no outputs")
        inputName = inEntry.key
        outputName = outEntry.key

        val inInfo = inEntry.value.info as? TensorInfo
        inputFp16 = (inInfo?.onnxType == TensorInfo.OnnxTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
        val shape = inInfo?.shape
        val resolvedTile = if (shape != null && shape.size == 4 && shape[2] > 0L) {
            shape[2].toInt()
        } else {
            fallbackTileSize
        }
        tileSize = resolvedTile

        val outInfo = outEntry.value.info as? TensorInfo
        outputFp16 = (outInfo?.onnxType == TensorInfo.OnnxTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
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
        check(
            ws.tileSize == tileSize &&
                ws.rawTileOutSize == tileOutSize &&
                ws.inputFp16 == inputFp16 &&
                ws.rawOutputFp16 == outputFp16
        ) {
            "Workspace geometry/dtype mismatch: ws=${ws.tileSize}(fp16=${ws.inputFp16})->${ws.rawTileOutSize}(fp16=${ws.rawOutputFp16}) " +
                "vs model=${tileSize}(fp16=$inputFp16)->${tileOutSize}(fp16=$outputFp16)"
        }
        if (boundWorkspace === ws && inputTensors[0] != null && outputTensors[0] != null) {
            return
        }
        clearPinnedTensors()
        val inJavaType = if (inputFp16) OnnxJavaType.FLOAT16 else OnnxJavaType.FLOAT
        val outJavaType = if (outputFp16) OnnxJavaType.FLOAT16 else OnnxJavaType.FLOAT
        for (s in 0 until NativeTileBridge.Workspace.SLOT_COUNT) {
            val slot = ws.slots[s]
            slot.inputByteBuffer.clear()
            slot.modelOutputByteBuffer.clear()
            inputTensors[s] = OnnxTensor.createTensor(env, slot.inputByteBuffer, inputShape, inJavaType)
            outputTensors[s] = OnnxTensor.createTensor(env, slot.modelOutputByteBuffer, outputShape, outJavaType)
        }
        boundWorkspace = ws
    }

    override fun isBoundToWorkspace(ws: NativeTileBridge.Workspace): Boolean = boundWorkspace === ws
    override fun runSingleTileRawOnly(ws: NativeTileBridge.Workspace, slotIndex: Int) {
        val s = slotIndex and 1
        if (boundWorkspace !== ws || inputTensors[s] == null || outputTensors[s] == null) {
            bindWorkspaceBuffers(ws)
        }
        val inT = checkNotNull(inputTensors[s])
        val outT = checkNotNull(outputTensors[s])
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
                val dstBuf = ws.slots[s].modelOutputByteBuffer
                dstBuf.clear()
                dstBuf.put(rawOut.byteBuffer)
                dstBuf.rewind()
            }
        }
    }

    override fun runSingleTile(ws: NativeTileBridge.Workspace, slotIndex: Int) {
        bindWorkspaceBuffers(ws)
        runSingleTileRawOnly(ws, slotIndex)
        check(ws.resampleModelOutputToOutputIfNeeded(slotIndex)) {
            "Native resampleTilePlanarChw failed (${ws.rawTileOutSize} -> ${ws.tileOutSize})"
        }
    }

    override fun clearPinnedTensors() {
        for (s in 0 until NativeTileBridge.Workspace.SLOT_COUNT) {
            try {
                inputTensors[s]?.close()
            } catch (_: Throwable) {
            }
            try {
                outputTensors[s]?.close()
            } catch (_: Throwable) {
            }
            inputTensors[s] = null
            outputTensors[s] = null
        }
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
