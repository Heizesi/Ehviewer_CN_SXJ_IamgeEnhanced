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

import android.content.ComponentCallbacks2
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import java.io.File
import java.util.Locale
import java.util.concurrent.CopyOnWriteArraySet
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ThreadFactory
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
/**
 * Application-scoped singleton facade for on-device 2x NPU super-resolution.
 *
 * Coordinates [EnhanceModelRegistry], [OrtQnnUpscaler], [EnhanceScheduler], [EnhanceDiskCache],
 * and [EnhanceDiagnostics], and manages idle/memory-pressure lifecycle cleanly.
 */
class ImageEnhanceManager internal constructor(
    context: Context,
    upscalerOverride: PageUpscaler?,
    modelRegistryOverride: EnhanceModelRegistry?,
    diskCacheOverride: EnhanceDiskCache?,
    vfiEngineOverride: FrameInterpolator? = null,
) {
    internal constructor(
        context: Context,
        upscalerOverride: PageUpscaler?,
        modelRegistryOverride: EnhanceModelRegistry?,
        diskCacheOverride: EnhanceDiskCache?,
    ) : this(context, upscalerOverride, modelRegistryOverride, diskCacheOverride, null)

    internal constructor(
        context: Context,
        upscalerOverride: PageUpscaler?,
        modelRegistryOverride: EnhanceModelRegistry?,
    ) : this(context, upscalerOverride, modelRegistryOverride, null, null)

    private constructor(context: Context) : this(context, null, null, null, null)

    private val appContext: Context = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())

    val diagnostics: EnhanceDiagnostics = EnhanceDiagnostics()
    val modelRegistry: EnhanceModelRegistry = modelRegistryOverride ?: EnhanceModelRegistry(appContext)
    val scheduler: EnhanceScheduler = EnhanceScheduler()
    val diskCache: EnhanceDiskCache = diskCacheOverride ?: EnhanceDiskCache(appContext)
    private val upscaler: PageUpscaler = upscalerOverride ?: OrtQnnUpscaler(appContext, modelRegistry, diagnostics)
    private val vfiEngine: FrameInterpolator = vfiEngineOverride ?: RifeVfiEngine(appContext, modelRegistry)
    private val diskIoSeq = AtomicInteger(0)
    private val diskIoExecutor: ExecutorService = Executors.newFixedThreadPool(
        3,
        ThreadFactory { runnable ->
            Thread(
                {
                    try {
                        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
                    } catch (_: Throwable) {
                        // Ignored in JVM unit tests.
                    }
                    runnable.run()
                },
                "EhEnhanceDiskIO-${diskIoSeq.incrementAndGet()}",
            ).apply {
                isDaemon = true
            }
        },
    )

    private val activeProviderCount = AtomicInteger(0)
    private val offlineBatchActive = AtomicBoolean(false)
    private val offlineMemoryTrimmers = CopyOnWriteArraySet<() -> Unit>()

    @Volatile
    private var thermalThrottled: Boolean = false

    @Volatile
    private var thermalThrottleUntilMs: Long = 0L

    @Volatile
    private var lastThermalPollMs: Long = 0L

    @Volatile
    private var cachedThermalStatus: Int = PowerManager.THERMAL_STATUS_NONE

    @Volatile
    private var cachedThermalHeadroom: Float = Float.NaN

    @Volatile
    private var config: EnhanceConfig = EnhanceConfig().normalized()
    private val idleReleaseRunnable = Runnable {
        if (activeProviderCount.get() <= 0) {
            scheduler.postMaintenance {
                EnhanceLog.i("Idle timeout reached (60s with 0 active readers); releasing ORT session")
                upscaler.releaseSession()
                vfiEngine.releaseSession()
            }
        }
    }

    fun getConfig(): EnhanceConfig = config

    fun updateConfig(newConfig: EnhanceConfig) {
        val raw = newConfig.normalized()
        val normStatic = modelRegistry.normalizeFamilyOrModelId(raw.modelId)
        val normAnim = modelRegistry.normalizeFamilyOrModelId(raw.animatedModelId)
        val clean = raw.copy(modelId = normStatic, animatedModelId = normAnim)
        val prev = config
        config = clean
        if (!clean.enabled && prev.enabled) {
            scheduler.postMaintenance {
                upscaler.releaseSession()
                vfiEngine.releaseSession()
            }
        } else if (!clean.frameInterpolation && prev.frameInterpolation) {
            scheduler.postMaintenance {
                vfiEngine.releaseSession()
            }
        }
    }

    fun preloadCatalogAsync() {
        scheduler.postMaintenance {
            modelRegistry.ensureLoaded()
            diagnostics.recordEnvironment(
                socName = QnnRuntimeEnv.resolveSocIdentifier(),
                ortVersion = diagnostics.snapshot().ortVersion,
            )
            diagnostics.updateEpCacheBytes(modelRegistry.epCacheSizeBytes())
            diagnostics.updateImageCacheBytes(diskCache.sizeBytes())
        }
    }

    fun getAvailableModels(): List<EnhanceModelSpec> = modelRegistry.getAllModels()

    fun getCustomModels(): List<EnhanceModelSpec> = modelRegistry.getCustomModels()

    fun resolveActiveModelSpec(modelIdOverride: String? = null): EnhanceModelSpec? {
        val targetId = modelIdOverride?.takeIf { it.isNotBlank() } ?: config.modelId
        return modelRegistry.findModel(targetId)
    }

    @JvmOverloads
    fun resolveExecutionPlan(
        modelIdOverride: String? = null,
        targetScale: Int = EnhanceConfig.FIXED_SCALE,
        animated: Boolean = false,
    ): ModelExecutionPlan? {
        val targetId = modelIdOverride?.takeIf { it.isNotBlank() } ?: config.modelIdFor(animated)
        return modelRegistry.resolveExecutionPlan(targetId, targetScale)
    }

    @JvmOverloads
    fun resolveModelFamilyName(
        modelId: String?,
        locale: Locale = Locale.getDefault(),
    ): String {
        return modelRegistry.findFamilyDisplayName(modelId, locale)
    }

    @JvmOverloads
    fun getModelFamilies(): List<EnhanceModelFamily> = modelRegistry.getModelFamilies()

    fun normalizeModelId(id: String?): String = modelRegistry.normalizeFamilyOrModelId(id)

    fun importCustomModel(uri: Uri): ModelImportResult {
        return modelRegistry.importCustomModel(appContext.contentResolver, uri)
    }

    fun deleteCustomModel(modelId: String): Boolean {
        val wasStatic = config.modelId == modelId
        val wasAnim = config.animatedModelId == modelId
        val wasSessionActive = diagnostics.snapshot().activeModelId == modelId
        val deleted = modelRegistry.deleteCustomModel(modelId)
        if (deleted) {
            if (wasStatic || wasAnim) {
                config = config.copy(
                    modelId = if (wasStatic) EnhanceConfig.DEFAULT_MODEL_ID else config.modelId,
                    animatedModelId = if (wasAnim) EnhanceConfig.DEFAULT_ANIM_MODEL_ID else config.animatedModelId,
                )
            }
            if (wasStatic || wasAnim || wasSessionActive) {
                scheduler.postMaintenance {
                    upscaler.releaseSession()
                }
            }
            diagnostics.updateEpCacheBytes(modelRegistry.epCacheSizeBytes())
        }
        return deleted
    }

    fun clearEpCache(): Int {
        val count = modelRegistry.clearAllEpCache()
        scheduler.postMaintenance {
            upscaler.releaseSession()
            vfiEngine.releaseSession()
        }
        diagnostics.updateEpCacheBytes(modelRegistry.epCacheSizeBytes())
        return count
    }

    fun clearEnhancedImageCache(): Boolean {
        val cleared = diskCache.clear()
        diagnostics.updateImageCacheBytes(diskCache.sizeBytes())
        return cleared
    }

    fun getDiagnosticsSnapshot(): EnhanceDiagnosticsSnapshot {
        diagnostics.updateEpCacheBytes(modelRegistry.epCacheSizeBytes())
        diagnostics.updateImageCacheBytes(diskCache.sizeBytes())
        return diagnostics.snapshot()
    }

    @JvmOverloads
    fun evaluatePageGuard(
        width: Int,
        height: Int,
        animated: Boolean,
        wasDownsampled: Boolean,
        maxCacheBytes: Long,
        frameCount: Int = 1,
        requestedScaleOverride: Int = 0,
    ): SizeGuardDecision {
        val decision = ImageSizeGuard.evaluate(
            config = config,
            width = width,
            height = height,
            animated = animated,
            wasDownsampled = wasDownsampled,
            maxCacheBytes = maxCacheBytes,
            frameCount = frameCount,
            requestedScaleOverride = requestedScaleOverride,
        )
        if (!decision.allowed && decision.reason != GuardSkipReason.ENHANCE_DISABLED) {
            diagnostics.recordPageSkipped(decision.reason)
            EnhanceLog.i("Page skipped (${width}x${height}, animated=$animated, frames=$frameCount, downsampled=$wasDownsampled): reason=${decision.reason}")
        }
        return decision
    }

    fun initStartPage(providerId: Long, startPage: Int) {
        scheduler.initStartPage(providerId, startPage)
    }

    fun onUpdateCurrentIndex(providerId: Long, currentIndex: Int) {
        scheduler.onUpdateCurrentIndex(providerId, currentIndex)
        scheduler.prunePreloadWindow(
            providerId = providerId,
            currentIndex = currentIndex,
            preloadCount = if (config.enabled) config.preloadCount else 0,
        )
    }

    fun prunePreloadWindow(providerId: Long, currentIndex: Int) {
        scheduler.prunePreloadWindow(
            providerId = providerId,
            currentIndex = currentIndex,
            preloadCount = if (config.enabled) config.preloadCount else 0,
        )
    }

    fun cancelPage(providerId: Long, index: Int) {
        scheduler.cancel(providerId, index)
    }

    fun cancelProvider(providerId: Long, minGeneration: Long = -1L) {
        scheduler.cancelProvider(providerId, minGeneration)
    }

    fun submitDiskIo(task: Runnable) {
        try {
            diskIoExecutor.execute(task)
        } catch (_: RejectedExecutionException) {
            // Ignored when shutting down in tests.
        }
    }

    /**
     * Registers [stagingFile] immediately in [diskCache] so `contain()` / `decodeImage()` are
     * consistent without delay, then copies it into persistent [EnhanceDiskCache] and unlinks
     * [stagingFile] asynchronously on [diskIoExecutor] off the active reader worker thread.
     */
    fun commitAnimatedCacheFileAsync(
        galleryKey: String,
        index: Int,
        modelId: String,
        stagingFile: File,
        scale: Int,
        frameInterpolation: Boolean,
    ): Boolean {
        if (!diskCache.registerPendingFile(galleryKey, index, modelId, stagingFile, scale, frameInterpolation)) {
            if (stagingFile.exists() && !stagingFile.delete()) {
                stagingFile.deleteOnExit()
            }
            return false
        }
        val commitTask = Runnable {
            try {
                val cached = diskCache.commitPendingFile(
                    galleryKey = galleryKey,
                    index = index,
                    modelId = modelId,
                    file = stagingFile,
                    scale = scale,
                    frameInterpolation = frameInterpolation,
                )
                if (cached) {
                    diagnostics.updateImageCacheBytes(diskCache.sizeBytes())
                }
            } finally {
                diskCache.discardPendingFile(galleryKey, index, modelId, stagingFile, scale, frameInterpolation)
                if (stagingFile.exists() && !stagingFile.delete()) {
                    stagingFile.deleteOnExit()
                }
            }
        }
        try {
            diskIoExecutor.execute(commitTask)
        } catch (_: RejectedExecutionException) {
            commitTask.run()
        }
        return true
    }

    /**
     * Submits a generic enhancement job (used by `GalleryProvider` in Phase 2 so it can read
     * pixels safely inside `Image.withSoftwareBitmap` and release `ImageWrapper` in `onFinally`).
     */
    fun submitEnhanceJob(
        providerId: Long,
        generation: Long,
        index: Int,
        onFinally: () -> Unit,
        job: (CancelToken) -> Unit,
    ): Boolean {
        return scheduler.enqueue(
            providerId = providerId,
            generation = generation,
            index = index,
            onFinally = onFinally,
            isPreload = false,
            block = job,
        )
    }

    /**
     * Submits a background disk-only lookahead pre-enhancement job for [index] strictly below
     * active bound-page priority.
     */
    fun submitPreloadEnhanceJob(
        providerId: Long,
        generation: Long,
        index: Int,
        onFinally: () -> Unit,
        job: (CancelToken) -> Unit,
    ): Boolean {
        return scheduler.enqueue(
            providerId = providerId,
            generation = generation,
            index = index,
            onFinally = onFinally,
            isPreload = true,
            block = job,
        )
    }

    /**
     * Synchronously upscales [srcBitmap] on the caller thread (intended to run inside the
     * [EnhanceScheduler] worker job).
     */
    @JvmOverloads
    fun upscaleBitmapSync(
        srcBitmap: Bitmap,
        modelIdOverride: String? = null,
        perfModeOverride: String? = null,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)? = null,
        targetScale: Int = 0,
    ): UpscaleOutcome {
        val cfg = config
        if (!cfg.enabled) {
            return UpscaleOutcome.Cancelled
        }
        val cleanScale = if (targetScale in 2..4) {
            targetScale
        } else {
            ImageSizeGuard.desiredScaleFor(cfg.scaleMode, srcBitmap.width, srcBitmap.height)
        }
        val execPlan = resolveExecutionPlan(modelIdOverride, cleanScale, animated = false)
            ?: return UpscaleOutcome.Failed("No enhance model available")
        val perf = perfModeOverride?.takeIf { it.isNotBlank() } ?: cfg.perfMode
        val outcome = upscaler.upscaleWithPlan(
            srcBitmap = srcBitmap,
            execPlan = execPlan,
            perfMode = perf,
            isCancelled = isCancelled,
            onFirstCompileNotice = onFirstCompileNotice,
        )
        return if (outcome is UpscaleOutcome.Success) {
            outcome.copy(modelId = execPlan.primarySpec.familyId, scale = execPlan.scale)
        } else {
            outcome
        }
    }

    /**
     * Returns a finished static enhanced [Bitmap] to the bounded output pool (or recycles it if
     * ineligible/over budget). Must only be called after all Image/GL/disk references are released.
     */
    fun recycleOrPoolStaticBitmap(bitmap: Bitmap) {
        upscaler.recycleOrPoolOutputBitmap(bitmap)
    }

    /**
     * Synchronously upscales an animated GIF or WebP container frame-by-frame into an Enhanced Animated
     * WebP byte payload on the caller thread (intended for the [EnhanceScheduler] worker).
     */
    @JvmOverloads
    fun upscaleAnimatedSync(
        sourceBytes: ByteArray,
        modelIdOverride: String? = null,
        perfModeOverride: String? = null,
        checkSourceDownsample: Boolean,
        screenWidth: Int,
        screenHeight: Int,
        maxCacheBytes: Long,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)? = null,
        targetScale: Int = 0,
        frameInterpolationOverride: Boolean? = null,
    ): AnimatedUpscaleOutcome {
        val cfg = config
        if (!cfg.enabled) {
            return AnimatedUpscaleOutcome.Cancelled
        }
        upscaler.clearOutputBitmapPool()
        val targetModelOrFamily = modelIdOverride?.takeIf { it.isNotBlank() } ?: cfg.animatedModelId
        val fallbackPlan = resolveExecutionPlan(targetModelOrFamily, targetScale.takeIf { it in 2..4 } ?: 2, animated = true)
            ?: return AnimatedUpscaleOutcome.Failed("No enhance model available")
        val perf = perfModeOverride?.takeIf { it.isNotBlank() } ?: cfg.perfMode
        val useVfi = frameInterpolationOverride ?: cfg.frameInterpolation

        val outcome = AnimatedPageUpscaler.upscale(
            sourceBytes = sourceBytes,
            defaultModelId = fallbackPlan.primarySpec.familyId,
            checkSourceDownsample = checkSourceDownsample,
            screenWidth = screenWidth,
            screenHeight = screenHeight,
            evaluateGuard = { width, height, frameCount, downsampled ->
                evaluatePageGuard(
                    width = width,
                    height = height,
                    animated = true,
                    wasDownsampled = downsampled,
                    maxCacheBytes = maxCacheBytes,
                    frameCount = frameCount,
                    requestedScaleOverride = targetScale,
                )
            },
            upscaleFrameSync = { frameBmp, frameCancelled ->
                val resolved = if (targetScale in 2..4) {
                    targetScale
                } else {
                    ImageSizeGuard.desiredScaleFor(cfg.scaleMode, frameBmp.width, frameBmp.height)
                }
                val p = resolveExecutionPlan(targetModelOrFamily, resolved, animated = true) ?: fallbackPlan
                upscaler.upscaleWithPlan(
                    srcBitmap = frameBmp,
                    execPlan = p,
                    perfMode = perf,
                    isCancelled = frameCancelled,
                    onFirstCompileNotice = onFirstCompileNotice,
                )
            },
            isCancelled = isCancelled,
            tileUpscaler = upscaler,
            modelSpec = fallbackPlan.primarySpec,
            perfMode = perf,
            onFirstCompileNotice = onFirstCompileNotice,
            targetScale = targetScale,
            executionPlanResolver = { resolvedScale ->
                resolveExecutionPlan(targetModelOrFamily, resolvedScale, animated = true)
            },
            frameInterpolation = useVfi,
            frameInterpolator = if (useVfi) vfiEngine else null,
        )
        if (outcome is AnimatedUpscaleOutcome.Failed) {
            diagnostics.recordPageFailure(outcome.message)
            EnhanceLog.w("Animated upscale failed: ${outcome.message}")
        }
        return outcome
    }

    /**
     * Creates a unique temporary `.mp4` path inside the app's cache directory for zero-Java-byte[]
     * streaming animated super-resolution.
     */
    fun createTempAnimatedOutputFile(prefix: String = "eh_anim_sr_"): File {
        val dir = File(appContext.cacheDir, "anim_sr_tmp").apply { mkdirs() }
        return File.createTempFile(prefix, ".mp4.tmp", dir)
    }

    /**
     * Streams animated super-resolution directly to [outputFile] without allocating a full-container
     * `ByteArray` on the Java heap.
     */
    @JvmOverloads
    fun upscaleAnimatedToFileSync(
        outputFile: File,
        sourceBytes: ByteArray? = null,
        sourceFile: File? = null,
        modelIdOverride: String? = null,
        perfModeOverride: String? = null,
        checkSourceDownsample: Boolean,
        screenWidth: Int,
        screenHeight: Int,
        maxCacheBytes: Long,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)? = null,
        targetScale: Int = 0,
        frameInterpolationOverride: Boolean? = null,
    ): AnimatedUpscaleOutcome {
        val cfg = config
        if (!cfg.enabled) {
            return AnimatedUpscaleOutcome.Cancelled
        }
        val targetModelOrFamily = modelIdOverride?.takeIf { it.isNotBlank() } ?: cfg.animatedModelId
        val fallbackPlan = resolveExecutionPlan(targetModelOrFamily, targetScale.takeIf { it in 2..4 } ?: 2, animated = true)
            ?: return AnimatedUpscaleOutcome.Failed("No enhance model available")
        val perf = perfModeOverride?.takeIf { it.isNotBlank() } ?: cfg.perfMode
        val useVfi = frameInterpolationOverride ?: cfg.frameInterpolation

        val outcome = AnimatedPageUpscaler.upscaleToFile(
            outputFile = outputFile,
            sourceBytes = sourceBytes,
            sourceFile = sourceFile,
            defaultModelId = fallbackPlan.primarySpec.familyId,
            checkSourceDownsample = checkSourceDownsample,
            screenWidth = screenWidth,
            screenHeight = screenHeight,
            evaluateGuard = { width, height, frameCount, downsampled ->
                evaluatePageGuard(
                    width = width,
                    height = height,
                    animated = true,
                    wasDownsampled = downsampled,
                    maxCacheBytes = maxCacheBytes,
                    frameCount = frameCount,
                    requestedScaleOverride = targetScale,
                )
            },
            upscaleFrameSync = { frameBmp, frameCancelled ->
                val resolved = if (targetScale in 2..4) {
                    targetScale
                } else {
                    ImageSizeGuard.desiredScaleFor(cfg.scaleMode, frameBmp.width, frameBmp.height)
                }
                val p = resolveExecutionPlan(targetModelOrFamily, resolved, animated = true) ?: fallbackPlan
                upscaler.upscaleWithPlan(
                    srcBitmap = frameBmp,
                    execPlan = p,
                    perfMode = perf,
                    isCancelled = frameCancelled,
                    onFirstCompileNotice = onFirstCompileNotice,
                )
            },
            isCancelled = isCancelled,
            tileUpscaler = upscaler,
            modelSpec = fallbackPlan.primarySpec,
            perfMode = perf,
            onFirstCompileNotice = onFirstCompileNotice,
            targetScale = targetScale,
            executionPlanResolver = { resolvedScale ->
                resolveExecutionPlan(targetModelOrFamily, resolvedScale, animated = true)
            },
            frameInterpolation = useVfi,
            frameInterpolator = if (useVfi) vfiEngine else null,
        )
        if (outcome is AnimatedUpscaleOutcome.Failed) {
            diagnostics.recordPageFailure(outcome.message)
            EnhanceLog.w("Animated file upscale failed: ${outcome.message}")
        }
        return outcome
    }

    /**
     * Offline static upscale that ignores the global `enabled` toggle so batch processing works
     * even when real-time reader SR is turned off.
     */
    @JvmOverloads
    fun upscaleBitmapForOfflineSync(
        srcBitmap: Bitmap,
        modelId: String,
        targetScale: Int,
        perfModeOverride: String? = null,
        isCancelled: () -> Boolean = { false },
    ): UpscaleOutcome {
        val execPlan = resolveExecutionPlan(modelId, targetScale.coerceIn(2, 4), animated = false)
            ?: return UpscaleOutcome.Failed("No enhance model available")
        val perf = perfModeOverride?.takeIf { it.isNotBlank() } ?: resolveOfflinePerfMode()
        val outcome = upscaler.upscaleWithPlan(
            srcBitmap = srcBitmap,
            execPlan = execPlan,
            perfMode = perf,
            isCancelled = isCancelled,
            onFirstCompileNotice = null,
        )
        return if (outcome is UpscaleOutcome.Success) {
            outcome.copy(modelId = execPlan.primarySpec.familyId, scale = execPlan.scale)
        } else {
            outcome
        }
    }

    /**
     * Offline static upscale directly into a pre-allocated [dstBitmap] using [plan] (`FullKeyframe`,
     * `SparseTiles`, or `MultiTileRoiAtlas`) so `OfflineTurboPipeline` can reuse `OutputBitmapPool`
     * buffers and apply CG-diff incremental tile skip without extra heap allocations.
     */
    @JvmOverloads
    fun upscaleBitmapIntoForOfflineSync(
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        plan: FrameExecutionPlan,
        modelId: String,
        targetScale: Int,
        perfModeOverride: String? = null,
        isCancelled: () -> Boolean = { false },
    ): UpscaleOutcome {
        val execPlan = resolveExecutionPlan(modelId, targetScale.coerceIn(2, 4), animated = false)
            ?: return UpscaleOutcome.Failed("No enhance model available")
        val perf = perfModeOverride?.takeIf { it.isNotBlank() } ?: resolveOfflinePerfMode()
        val outcome = upscaler.upscalePlanInto(
            srcBitmap = srcBitmap,
            dstBitmap = dstBitmap,
            plan = plan,
            execPlan = execPlan,
            perfMode = perf,
            isCancelled = isCancelled,
            onFirstCompileNotice = null,
        )
        return if (outcome is UpscaleOutcome.Success) {
            outcome.copy(modelId = execPlan.primarySpec.familyId, scale = execPlan.scale)
        } else {
            outcome
        }
    }

    fun resolveExecutionTileGeometryForOffline(
        modelId: String,
        targetScale: Int,
        perfModeOverride: String? = null,
    ): TileGeometry? {
        val execPlan = resolveExecutionPlan(modelId, targetScale.coerceIn(2, 4), animated = false)
            ?: return null
        val perf = perfModeOverride?.takeIf { it.isNotBlank() } ?: resolveOfflinePerfMode()
        return upscaler.resolveExecutionTileGeometry(execPlan, perf, null)
    }

    fun hasActiveReader(): Boolean = activeProviderCount.get() > 0

    fun setOfflineBatchMode(active: Boolean) {
        offlineBatchActive.set(active)
        if (!active) {
            thermalThrottled = false
            thermalThrottleUntilMs = 0L
        }
        upscaler.setOfflineBatchMode(active)
    }

    fun registerOfflineMemoryTrimmer(trimmer: () -> Unit) {
        offlineMemoryTrimmers.add(trimmer)
    }

    fun unregisterOfflineMemoryTrimmer(trimmer: () -> Unit) {
        offlineMemoryTrimmers.remove(trimmer)
    }

    fun yieldForActiveReaderIfNeeded(
        maxWaitMs: Long = 250L,
        isCancelled: () -> Boolean = { false },
    ) {
        if (scheduler.hasActiveOnlineWork()) {
            scheduler.awaitOnlineWorkIdle(maxWaitMs = maxWaitMs, isCancelled = isCancelled)
        }
    }

    fun resolveOfflinePerfMode(remainingPagesHint: Int = 0): String {
        val configured = config.perfMode
        if (configured == EnhanceConfig.PERF_MODE_BALANCED) {
            return EnhanceConfig.PERF_MODE_BALANCED
        }
        val nowMs = try {
            val v = SystemClock.elapsedRealtime()
            if (v > 0L) v else System.currentTimeMillis()
        } catch (_: Throwable) {
            System.currentTimeMillis()
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q &&
            (lastThermalPollMs == 0L || nowMs - lastThermalPollMs >= THERMAL_POLL_INTERVAL_MS)
        ) {
            try {
                val pm = appContext.getSystemService(Context.POWER_SERVICE) as? PowerManager
                if (pm != null) {
                    cachedThermalStatus = pm.currentThermalStatus
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                        cachedThermalHeadroom = pm.getThermalHeadroom(10)
                    }
                    lastThermalPollMs = nowMs
                }
            } catch (_: Throwable) {
            }
        }
        return resolveOfflinePerfModeForThermal(
            thermalStatus = cachedThermalStatus,
            nowMs = nowMs,
            thermalHeadroom = cachedThermalHeadroom,
            remainingPagesHint = remainingPagesHint,
        )
    }

    internal fun resolveOfflinePerfModeForThermal(
        thermalStatus: Int,
        nowMs: Long,
        thermalHeadroom: Float = Float.NaN,
        remainingPagesHint: Int = 0,
    ): String {
        if (config.perfMode == EnhanceConfig.PERF_MODE_BALANCED) {
            return EnhanceConfig.PERF_MODE_BALANCED
        }
        if (thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE) {
            thermalThrottled = true
            thermalThrottleUntilMs = nowMs + THERMAL_RECOVERY_COOLDOWN_MS
            return EnhanceConfig.PERF_MODE_BALANCED
        }
        if (thermalThrottled) {
            if (thermalStatus <= PowerManager.THERMAL_STATUS_NONE && nowMs >= thermalThrottleUntilMs) {
                thermalThrottled = false
            } else {
                return EnhanceConfig.PERF_MODE_BALANCED
            }
        }
        if (hasActiveReader()) {
            return EnhanceConfig.PERF_MODE_BALANCED
        }
        // Keep full Burst throughput while the SoC is genuinely cool; proactively transition to
        // SustainedHigh (TURBO corner + zero CPU RPC spin) as soon as real skin thermals warm up
        // (LIGHT or headroom >= 0.78), or on long batches when headroom sensors are unavailable.
        val hasHeadroom = !thermalHeadroom.isNaN()
        val headroomWarm = hasHeadroom && thermalHeadroom >= 0.78f
        if (thermalStatus >= PowerManager.THERMAL_STATUS_LIGHT ||
            headroomWarm ||
            (!hasHeadroom && remainingPagesHint > SUSTAINED_BATCH_PAGE_THRESHOLD)
        ) {
            return EnhanceConfig.PERF_MODE_SUSTAINED_HIGH
        }
        return EnhanceConfig.PERF_MODE_BURST
    }
    /**
     * Offline animated upscale that ignores the global `enabled` toggle.
     */
    @JvmOverloads
    fun upscaleAnimatedForOfflineSync(
        sourceBytes: ByteArray,
        animModelId: String,
        scaleMode: String,
        perfModeOverride: String? = null,
        isCancelled: () -> Boolean = { false },
        frameInterpolation: Boolean = EnhanceConfig.DEFAULT_FRAME_INTERPOLATION,
    ): AnimatedUpscaleOutcome {
        val offlineCfg = config.copy(
            enabled = true,
            animatedModelId = animModelId,
            scaleMode = EnhanceConfig.normalizeScaleMode(scaleMode),
            frameInterpolation = frameInterpolation,
        ).normalized()
        val targetModel = offlineCfg.animatedModelId
        val fallbackPlan = resolveExecutionPlan(targetModel, 2, animated = true)
            ?: return AnimatedUpscaleOutcome.Failed("No enhance model available")
        val perf = perfModeOverride?.takeIf { it.isNotBlank() } ?: offlineCfg.perfMode

        val outcome = AnimatedPageUpscaler.upscale(
            sourceBytes = sourceBytes,
            defaultModelId = fallbackPlan.primarySpec.familyId,
            checkSourceDownsample = false,
            screenWidth = 0,
            screenHeight = 0,
            evaluateGuard = { width, height, frameCount, downsampled ->
                ImageSizeGuard.evaluate(
                    config = offlineCfg,
                    width = width,
                    height = height,
                    animated = true,
                    wasDownsampled = downsampled,
                    maxCacheBytes = 0L,
                    frameCount = frameCount,
                )
            },
            upscaleFrameSync = { frameBmp, frameCancelled ->
                val desired = ImageSizeGuard.desiredScaleFor(offlineCfg.scaleMode, frameBmp.width, frameBmp.height)
                val p = resolveExecutionPlan(targetModel, desired, animated = true) ?: fallbackPlan
                upscaler.upscaleWithPlan(
                    srcBitmap = frameBmp,
                    execPlan = p,
                    perfMode = perf,
                    isCancelled = frameCancelled,
                    onFirstCompileNotice = null,
                )
            },
            isCancelled = isCancelled,
            tileUpscaler = upscaler,
            modelSpec = fallbackPlan.primarySpec,
            perfMode = perf,
            onFirstCompileNotice = null,
            targetScale = 0,
            executionPlanResolver = { resolvedScale ->
                resolveExecutionPlan(targetModel, resolvedScale, animated = true)
            },
            frameInterpolation = frameInterpolation,
            frameInterpolator = if (frameInterpolation) vfiEngine else null,
        )
        if (outcome is AnimatedUpscaleOutcome.Failed) {
            diagnostics.recordPageFailure(outcome.message)
            EnhanceLog.w("Offline animated upscale failed: ${outcome.message}")
        }
        return outcome
    }

    /**
     * Offline animated upscale streaming directly into [outputFile] (and optionally `mmap`-reading
     * [sourceFile]), avoiding 100+ MB Java heap `ByteArray` allocations across multi-page batches.
     */
    @JvmOverloads
    fun upscaleAnimatedForOfflineToFileSync(
        outputFile: File,
        sourceBytes: ByteArray? = null,
        sourceFile: File? = null,
        animModelId: String,
        scaleMode: String,
        perfModeOverride: String? = null,
        isCancelled: () -> Boolean = { false },
        frameInterpolation: Boolean = EnhanceConfig.DEFAULT_FRAME_INTERPOLATION,
    ): AnimatedUpscaleOutcome {
        upscaler.clearOutputBitmapPool()
        val offlineCfg = config.copy(
            enabled = true,
            animatedModelId = animModelId,
            scaleMode = EnhanceConfig.normalizeScaleMode(scaleMode),
            frameInterpolation = frameInterpolation,
        ).normalized()
        val targetModel = offlineCfg.animatedModelId
        val fallbackPlan = resolveExecutionPlan(targetModel, 2, animated = true)
            ?: return AnimatedUpscaleOutcome.Failed("No enhance model available")
        val perf = perfModeOverride?.takeIf { it.isNotBlank() } ?: offlineCfg.perfMode

        val outcome = AnimatedPageUpscaler.upscaleToFile(
            outputFile = outputFile,
            sourceBytes = sourceBytes,
            sourceFile = sourceFile,
            defaultModelId = fallbackPlan.primarySpec.familyId,
            checkSourceDownsample = false,
            screenWidth = 0,
            screenHeight = 0,
            evaluateGuard = { width, height, frameCount, downsampled ->
                ImageSizeGuard.evaluate(
                    config = offlineCfg,
                    width = width,
                    height = height,
                    animated = true,
                    wasDownsampled = downsampled,
                    maxCacheBytes = 0L,
                    frameCount = frameCount,
                )
            },
            upscaleFrameSync = { frameBmp, frameCancelled ->
                val desired = ImageSizeGuard.desiredScaleFor(offlineCfg.scaleMode, frameBmp.width, frameBmp.height)
                val p = resolveExecutionPlan(targetModel, desired, animated = true) ?: fallbackPlan
                upscaler.upscaleWithPlan(
                    srcBitmap = frameBmp,
                    execPlan = p,
                    perfMode = perf,
                    isCancelled = frameCancelled,
                    onFirstCompileNotice = null,
                )
            },
            isCancelled = isCancelled,
            tileUpscaler = upscaler,
            modelSpec = fallbackPlan.primarySpec,
            perfMode = perf,
            onFirstCompileNotice = null,
            targetScale = 0,
            executionPlanResolver = { resolvedScale ->
                resolveExecutionPlan(targetModel, resolvedScale, animated = true)
            },
            frameInterpolation = frameInterpolation,
            frameInterpolator = if (frameInterpolation) vfiEngine else null,
        )
        if (outcome is AnimatedUpscaleOutcome.Failed) {
            diagnostics.recordPageFailure(outcome.message)
            EnhanceLog.w("Offline animated file upscale failed: ${outcome.message}")
        }
        return outcome
    }

    /**
     * Convenience async helper that upscales [srcBitmap] with automatic model lookup and priority
     * scheduling.
     */
    fun enqueueBitmapEnhance(
        providerId: Long,
        generation: Long,
        index: Int,
        srcBitmap: Bitmap,
        modelIdOverride: String? = null,
        isStillValid: () -> Boolean,
        onSuccess: (UpscaleOutcome.Success) -> Unit,
        onFirstCompileNotice: (() -> Unit)? = null,
        onFinally: () -> Unit = {},
    ): Boolean {
        return scheduler.enqueue(
            providerId = providerId,
            generation = generation,
            index = index,
            onFinally = onFinally,
        ) { cancelToken ->
            if (cancelToken.isCancelled() || !isStillValid() || !config.enabled) {
                return@enqueue
            }
            val outcome = upscaleBitmapSync(
                srcBitmap = srcBitmap,
                modelIdOverride = modelIdOverride,
                isCancelled = { cancelToken.isCancelled() || !isStillValid() || !config.enabled },
                onFirstCompileNotice = onFirstCompileNotice,
            )
            if (outcome is UpscaleOutcome.Success) {
                if (!cancelToken.isCancelled() && isStillValid()) {
                    onSuccess(outcome)
                } else if (!outcome.bitmap.isRecycled) {
                    outcome.bitmap.recycle()
                }
            }
        }
    }

    fun onProviderStarted() {
        mainHandler.removeCallbacks(idleReleaseRunnable)
        activeProviderCount.incrementAndGet()
    }

    fun onProviderStopped() {
        val remaining = activeProviderCount.decrementAndGet().coerceAtLeast(0)
        if (remaining == 0) {
            activeProviderCount.set(0)
            upscaler.clearOutputBitmapPool()
            upscaler.relaxHardwarePerfToIdle()
            mainHandler.removeCallbacks(idleReleaseRunnable)
            mainHandler.postDelayed(idleReleaseRunnable, IDLE_RELEASE_DELAY_MS)
        }
    }

    @Suppress("DEPRECATION")
    fun onTrimMemory(level: Int) {
        val shouldTrimOfflinePools = level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND ||
            level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW ||
            level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL
        if (shouldTrimOfflinePools && offlineMemoryTrimmers.isNotEmpty()) {
            EnhanceLog.i("onTrimMemory(level=$level); trimming active offline pipeline pools")
            for (trimmer in offlineMemoryTrimmers) {
                try {
                    trimmer.invoke()
                } catch (_: Throwable) {
                }
            }
        }
        if (shouldTrimOfflinePools) {
            upscaler.clearOutputBitmapPool()
        }

        if (level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND ||
            level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL
        ) {
            val keepActive = offlineBatchActive.get()
            EnhanceLog.i(
                if (keepActive) {
                    "onTrimMemory(level=$level); trimming idle ORT/VFI sessions while preserving active offline session"
                } else {
                    "onTrimMemory(level=$level); releasing idle ORT session"
                },
            )
            scheduler.postMaintenance {
                upscaler.trimMemory(keepActiveSession = keepActive)
                vfiEngine.releaseSession()
            }
        }
    }

    internal fun shutdownForTest() {
        mainHandler.removeCallbacks(idleReleaseRunnable)
        diskIoExecutor.shutdownNow()
        scheduler.shutdown()
        upscaler.close()
        vfiEngine.close()
    }

    companion object {
        private const val THERMAL_RECOVERY_COOLDOWN_MS = 60_000L
        private const val THERMAL_POLL_INTERVAL_MS = 2_000L
        private const val IDLE_RELEASE_DELAY_MS = 60_000L
        internal const val SUSTAINED_BATCH_PAGE_THRESHOLD = 64
        private var instance: ImageEnhanceManager? = null

        @JvmStatic
        fun getInstance(context: Context): ImageEnhanceManager {
            return instance ?: synchronized(this) {
                instance ?: ImageEnhanceManager(context).also { instance = it }
            }
        }

        @JvmStatic
        internal fun resetForTest() {
            synchronized(this) {
                instance?.shutdownForTest()
                instance = null
            }
        }
    }
}
