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
import android.os.Handler
import android.os.Looper
import android.os.Process
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ThreadFactory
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
) {
    internal constructor(
        context: Context,
        upscalerOverride: PageUpscaler?,
        modelRegistryOverride: EnhanceModelRegistry?,
    ) : this(context, upscalerOverride, modelRegistryOverride, null)

    private constructor(context: Context) : this(context, null, null, null)

    private val appContext: Context = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())

    val diagnostics: EnhanceDiagnostics = EnhanceDiagnostics()
    val modelRegistry: EnhanceModelRegistry = modelRegistryOverride ?: EnhanceModelRegistry(appContext)
    val scheduler: EnhanceScheduler = EnhanceScheduler()
    val diskCache: EnhanceDiskCache = diskCacheOverride ?: EnhanceDiskCache(appContext)
    private val upscaler: PageUpscaler = upscalerOverride ?: OrtQnnUpscaler(appContext, modelRegistry, diagnostics)
    private val diskIoSeq = AtomicInteger(0)
    private val diskIoExecutor: ExecutorService = Executors.newFixedThreadPool(
        2,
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

    @Volatile
    private var config: EnhanceConfig = EnhanceConfig().normalized()

    private val idleReleaseRunnable = Runnable {
        if (activeProviderCount.get() <= 0) {
            scheduler.postMaintenance {
                EnhanceLog.i("Idle timeout reached (60s with 0 active readers); releasing ORT session")
                upscaler.releaseSession()
            }
        }
    }

    fun getConfig(): EnhanceConfig = config

    fun updateConfig(newConfig: EnhanceConfig) {
        val clean = newConfig.normalized()
        val prev = config
        config = clean
        if (!clean.enabled && prev.enabled) {
            scheduler.postMaintenance {
                upscaler.releaseSession()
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

    fun importCustomModel(uri: Uri): ModelImportResult {
        return modelRegistry.importCustomModel(appContext.contentResolver, uri)
    }

    fun deleteCustomModel(modelId: String): Boolean {
        val wasConfigured = config.modelId == modelId
        val wasSessionActive = diagnostics.snapshot().activeModelId == modelId
        val deleted = modelRegistry.deleteCustomModel(modelId)
        if (deleted) {
            if (wasConfigured) {
                config = config.copy(modelId = EnhanceConfig.DEFAULT_MODEL_ID)
            }
            if (wasConfigured || wasSessionActive) {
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
    ): SizeGuardDecision {
        val decision = ImageSizeGuard.evaluate(
            config = config,
            width = width,
            height = height,
            animated = animated,
            wasDownsampled = wasDownsampled,
            maxCacheBytes = maxCacheBytes,
            frameCount = frameCount,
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
    fun upscaleBitmapSync(
        srcBitmap: Bitmap,
        modelIdOverride: String? = null,
        perfModeOverride: String? = null,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)? = null,
    ): UpscaleOutcome {
        val cfg = config
        if (!cfg.enabled) {
            return UpscaleOutcome.Cancelled
        }
        val spec = resolveActiveModelSpec(modelIdOverride)
            ?: return UpscaleOutcome.Failed("No enhance model available")
        val perf = perfModeOverride?.takeIf { it.isNotBlank() } ?: cfg.perfMode
        return upscaler.upscale(
            srcBitmap = srcBitmap,
            spec = spec,
            perfMode = perf,
            isCancelled = isCancelled,
            onFirstCompileNotice = onFirstCompileNotice,
        )
    }

    /**
     * Synchronously upscales an animated GIF or WebP container frame-by-frame into a 2x Animated
     * WebP byte payload on the caller thread (intended for the [EnhanceScheduler] worker).
     */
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
    ): AnimatedUpscaleOutcome {
        val cfg = config
        if (!cfg.enabled) {
            return AnimatedUpscaleOutcome.Cancelled
        }
        val spec = resolveActiveModelSpec(modelIdOverride)
            ?: return AnimatedUpscaleOutcome.Failed("No enhance model available")
        val perf = perfModeOverride?.takeIf { it.isNotBlank() } ?: cfg.perfMode

        val outcome = AnimatedPageUpscaler.upscale(
            sourceBytes = sourceBytes,
            defaultModelId = spec.id,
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
                )
            },
            upscaleFrameSync = { frameBmp, frameCancelled ->
                upscaler.upscale(
                    srcBitmap = frameBmp,
                    spec = spec,
                    perfMode = perf,
                    isCancelled = frameCancelled,
                    onFirstCompileNotice = onFirstCompileNotice,
                )
            },
            isCancelled = isCancelled,
            tileUpscaler = upscaler,
            modelSpec = spec,
            perfMode = perf,
            onFirstCompileNotice = onFirstCompileNotice,
        )
        if (outcome is AnimatedUpscaleOutcome.Failed) {
            diagnostics.recordPageFailure(outcome.message)
            EnhanceLog.w("Animated upscale failed: ${outcome.message}")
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
            mainHandler.removeCallbacks(idleReleaseRunnable)
            mainHandler.postDelayed(idleReleaseRunnable, IDLE_RELEASE_DELAY_MS)
        }
    }

    @Suppress("DEPRECATION")
    fun onTrimMemory(level: Int) {
        if (level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND ||
            level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL
        ) {
            EnhanceLog.i("onTrimMemory(level=$level); releasing idle ORT session")
            scheduler.postMaintenance {
                upscaler.releaseSession()
            }
        }
    }

    internal fun shutdownForTest() {
        mainHandler.removeCallbacks(idleReleaseRunnable)
        diskIoExecutor.shutdownNow()
        scheduler.shutdown()
        upscaler.close()
    }

    companion object {
        private const val IDLE_RELEASE_DELAY_MS = 60_000L

        @Volatile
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
