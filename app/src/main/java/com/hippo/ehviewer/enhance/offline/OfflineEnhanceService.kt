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

package com.hippo.ehviewer.enhance.offline

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.IBinder
import android.os.Process
import androidx.core.app.NotificationCompat
import com.hippo.ehviewer.R
import com.hippo.ehviewer.enhance.AnimatedImageDetector
import com.hippo.ehviewer.enhance.AnimatedUpscaleOutcome
import com.hippo.ehviewer.enhance.EnhanceConfig
import com.hippo.ehviewer.enhance.EnhanceLog
import com.hippo.ehviewer.enhance.ImageEnhanceManager
import com.hippo.ehviewer.enhance.ImageSizeGuard
import com.hippo.ehviewer.enhance.UpscaleOutcome
import com.hippo.ehviewer.gallery.A7ZipArchive
import com.hippo.ehviewer.gallery.GalleryProvider2
import com.hippo.ehviewer.spider.SpiderDen
import com.hippo.ehviewer.ui.MainActivity
import com.hippo.ehviewer.ui.scene.enhance.OfflineEnhanceScene
import com.hippo.lib.yorozuya.FileUtils
import com.hippo.lib.yorozuya.StringUtils
import com.hippo.scene.StageActivity
import com.hippo.unifile.UniFile
import com.hippo.unifile.UniRandomAccessFile
import com.hippo.util.NaturalComparator
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.charset.StandardCharsets
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Background foreground-service worker executing queued offline super-resolution jobs page-by-page
 * with per-page checkpointing and resumable pause support.
 */
class OfflineEnhanceService : Service() {

    private var notificationManager: NotificationManager? = null
    private var channelId: String = ""
    private var foregroundStarted = false
    private val workerRunning = AtomicBoolean(false)
    private var executor: ExecutorService? = null

    override fun onCreate() {
        super.onCreate()
        notificationManager = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        channelId = "$packageName.offline_enhance"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                channelId,
                getString(R.string.offline_enhance_notif_channel),
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                setShowBadge(false)
            }
            notificationManager?.createNotificationChannel(channel)
        }
        executor = Executors.newSingleThreadExecutor { runnable ->
            Thread(
                {
                    try {
                        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
                    } catch (_: Throwable) {
                    }
                    runnable.run()
                },
                "EhOfflineEnhanceWorker",
            )
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        ensureForeground(getString(R.string.offline_enhance_notif_channel), 0, 0)
        kickWorkerLoop()
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        executor?.shutdownNow()
        executor = null
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun kickWorkerLoop() {
        if (!workerRunning.compareAndSet(false, true)) {
            return
        }
        executor?.execute {
            try {
                processQueueLoop()
            } finally {
                workerRunning.set(false)
                if (OfflineEnhanceManager.getInstance(this).nextQueuedRecord() != null) {
                    kickWorkerLoop()
                } else {
                    stopForegroundAndSelf()
                }
            }
        }
    }

    private fun processQueueLoop() {
        val manager = OfflineEnhanceManager.getInstance(this)
        val enhanceManager = ImageEnhanceManager.getInstance(this)
        while (true) {
            val record = manager.nextQueuedRecord() ?: break
            if (manager.isPaused(record.gid)) {
                manager.updateRecord(record.gid, status = OfflineEnhanceStatus.PAUSED)
                continue
            }
            processSingleGallery(manager, enhanceManager, record)
        }
    }

    private fun processSingleGallery(
        manager: OfflineEnhanceManager,
        enhanceManager: ImageEnhanceManager,
        initialRecord: OfflineEnhanceRecord,
    ) {
        val title = initialRecord.suitableTitle().ifBlank { "Gallery ${initialRecord.gid}" }
        val outputDir = manager.resolveOrCreateOutputDir(initialRecord)
        if (outputDir == null) {
            manager.updateRecord(
                initialRecord.gid,
                status = OfflineEnhanceStatus.FAILED,
                errorMessage = "Cannot create enhanced output directory",
            )
            return
        }

        val outUriStr = outputDir.uri.toString()
        manager.updateRecord(
            initialRecord.gid,
            status = OfflineEnhanceStatus.RUNNING,
            outputDirUri = outUriStr,
            errorMessage = "",
        )

        val archiveUriStr = initialRecord.archiveUri
        if (!archiveUriStr.isNullOrBlank() && archiveUriStr.startsWith("content://")) {
            processArchiveSource(manager, enhanceManager, initialRecord, title, outputDir, outUriStr, archiveUriStr)
        } else {
            processDirectorySource(manager, enhanceManager, initialRecord, title, outputDir, outUriStr)
        }
    }

    private fun processDirectorySource(
        manager: OfflineEnhanceManager,
        enhanceManager: ImageEnhanceManager,
        record: OfflineEnhanceRecord,
        title: String,
        outputDir: UniFile,
        outUriStr: String,
    ) {
        val srcDir = SpiderDen.getExistingGalleryDownloadDir(record.toGalleryInfo())
            ?: SpiderDen.getGalleryDownloadDir(record.toGalleryInfo())
        if (srcDir == null || !srcDir.isDirectory) {
            manager.updateRecord(
                record.gid,
                status = OfflineEnhanceStatus.FAILED,
                errorMessage = "Download directory not found",
            )
            return
        }

        val rawFiles = srcDir.listFiles { _, name ->
            val lower = name.lowercase(Locale.US)
            GalleryProvider2.SUPPORT_IMAGE_EXTENSIONS.any { ext -> lower.endsWith(ext) }
        }
        if (rawFiles.isNullOrEmpty()) {
            manager.updateRecord(
                record.gid,
                status = OfflineEnhanceStatus.FAILED,
                errorMessage = "No image pages found",
            )
            return
        }
        val natComp = NaturalComparator()
        val sortedFiles = rawFiles.sortedWith { a, b -> natComp.compare(a.name ?: "", b.name ?: "") }

        runPageLoop(
            manager = manager,
            enhanceManager = enhanceManager,
            record = record,
            title = title,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = sortedFiles.size,
            pageNameAt = { idx -> sortedFiles[idx].name ?: String.format(Locale.US, "%08d", idx + 1) },
            pageBytesAt = { idx ->
                sortedFiles[idx].openInputStream().use { it.readBytes() }
            },
            pageSourceFileAt = { idx ->
                resolveLocalFileOrNull(sortedFiles[idx])?.let { OfflineTurboPipeline.PrefetchedSourceFile(it, deleteOnDone = false) }
            },
        )
    }

    private fun processArchiveSource(
        manager: OfflineEnhanceManager,
        enhanceManager: ImageEnhanceManager,
        record: OfflineEnhanceRecord,
        title: String,
        outputDir: UniFile,
        outUriStr: String,
        archiveUriStr: String,
    ) {
        var uraf: UniRandomAccessFile? = null
        var archive: A7ZipArchive? = null
        val srcTempDir = File(cacheDir, "offline_archive_src_${record.gid}").apply { mkdirs() }
        try {
            val archiveFile = UniFile.fromUri(this, Uri.parse(archiveUriStr))
            if (archiveFile == null || !archiveFile.exists()) {
                manager.updateRecord(record.gid, status = OfflineEnhanceStatus.FAILED, errorMessage = "Archive not accessible")
                return
            }
            uraf = archiveFile.createRandomAccessFile("r")
            archive = A7ZipArchive.create(uraf)
            val entries = archive.archiveEntries
            if (entries.isEmpty()) {
                manager.updateRecord(record.gid, status = OfflineEnhanceStatus.FAILED, errorMessage = "Archive has no images")
                return
            }
            val natComp = NaturalComparator()
            val sortedEntries = entries.sortedWith { a, b -> natComp.compare(a.path ?: "", b.path ?: "") }
            val archiveMemLimit = ARCHIVE_IN_MEMORY_MAX_BYTES
            runPageLoop(
                manager = manager,
                enhanceManager = enhanceManager,
                record = record,
                title = title,
                outputDir = outputDir,
                outUriStr = outUriStr,
                total = sortedEntries.size,
                pageNameAt = { idx -> sortedEntries[idx].path ?: String.format(Locale.US, "%08d", idx + 1) },
                pageBytesAt = { idx ->
                    val baos = ByteArrayOutputStream(256 * 1024)
                    sortedEntries[idx].extract(baos)
                    baos.toByteArray()
                },
                pageSourceFileAt = null,
                pageInputAt = { idx ->
                    val memOut = BoundedSpillOutputStream(
                        maxInMemoryBytes = archiveMemLimit,
                        tempFileFactory = {
                            File.createTempFile(String.format(Locale.US, "entry_%06d_", idx), ".src", srcTempDir)
                        },
                    )
                    try {
                        sortedEntries[idx].extract(memOut)
                        memOut.close()
                        val spilled = memOut.spilledFile
                        if (spilled != null) {
                            if (spilled.length() > 0L) {
                                OfflineTurboPipeline.PrefetchedPageInput.OnDisk(
                                    OfflineTurboPipeline.PrefetchedSourceFile(spilled, deleteOnDone = true),
                                )
                            } else {
                                spilled.delete()
                                null
                            }
                        } else {
                            val bytes = memOut.toByteArrayOrNull()
                            if (bytes == null || bytes.isEmpty()) {
                                null
                            } else if (AnimatedImageDetector.isAnimatedGifOrWebp(bytes) && bytes.size > 4 * 1024 * 1024) {
                                val tmpFile = File.createTempFile(String.format(Locale.US, "entry_%06d_", idx), ".src", srcTempDir)
                                FileOutputStream(tmpFile).use { it.write(bytes) }
                                OfflineTurboPipeline.PrefetchedPageInput.OnDisk(
                                    OfflineTurboPipeline.PrefetchedSourceFile(tmpFile, deleteOnDone = true),
                                )
                            } else {
                                OfflineTurboPipeline.PrefetchedPageInput.InMemory(bytes)
                            }
                        }
                    } catch (t: Throwable) {
                        memOut.abortAndCleanup()
                        throw t
                    }
                },
            )
        } catch (t: Throwable) {
            EnhanceLog.e("Offline archive SR failed for gid=${record.gid}", t)
            manager.updateRecord(
                record.gid,
                status = OfflineEnhanceStatus.FAILED,
                errorMessage = t.message ?: t.javaClass.simpleName,
            )
        } finally {
            try {
                archive?.close()
            } catch (_: Throwable) {
            }
            try {
                uraf?.close()
            } catch (_: Throwable) {
            }
            try {
                srcTempDir.deleteRecursively()
            } catch (_: Throwable) {
            }
        }
    }

    private fun runPageLoop(
        manager: OfflineEnhanceManager,
        enhanceManager: ImageEnhanceManager,
        record: OfflineEnhanceRecord,
        title: String,
        outputDir: UniFile,
        outUriStr: String,
        total: Int,
        pageNameAt: (Int) -> String,
        pageBytesAt: (Int) -> ByteArray,
        pageSourceFileAt: ((Int) -> OfflineTurboPipeline.PrefetchedSourceFile?)? = null,
        pageInputAt: ((Int) -> OfflineTurboPipeline.PrefetchedPageInput?)? = null,
    ) {
        OfflineTurboPipeline.runWithEnhanceManager(
            manager = manager,
            enhanceManager = enhanceManager,
            record = record,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = total,
            pageNameAt = pageNameAt,
            pageBytesAt = pageBytesAt,
            pageSourceFileAt = pageSourceFileAt,
            pageInputAt = pageInputAt,
            onProgress = { completed, totalCount ->
                updateNotification(title, completed, totalCount)
            },
        )
    }

    private fun processSinglePage(
        enhanceManager: ImageEnhanceManager,
        offlineStaticCfg: EnhanceConfig,
        record: OfflineEnhanceRecord,
        rawBytes: ByteArray,
        needThumb: Boolean,
        isPaused: () -> Boolean,
    ): PageProcessOutcome {
        val isAnim = AnimatedImageDetector.isAnimatedGifOrWebp(rawBytes)
        if (isAnim) {
            val outcome = enhanceManager.upscaleAnimatedForOfflineSync(
                sourceBytes = rawBytes,
                animModelId = record.animatedModelId,
                scaleMode = record.scaleMode,
                isCancelled = isPaused,
                frameInterpolation = record.frameInterpolation,
            )
            if (outcome is AnimatedUpscaleOutcome.Cancelled || isPaused()) {
                return PageProcessOutcome.Paused
            }
            if (outcome is AnimatedUpscaleOutcome.Success) {
                val thumbBytes = if (needThumb) encodeThumbFromBytes(rawBytes) else null
                return PageProcessOutcome.Enhanced(
                    bytes = outcome.encodedBytes,
                    modelId = outcome.modelId,
                    scale = outcome.scale,
                    thumbJpegBytes = thumbBytes,
                    extension = "mp4",
                )
            }
            val thumbBytes = if (needThumb) encodeThumbFromBytes(rawBytes) else null
            return PageProcessOutcome.FallbackOriginal(thumbJpegBytes = thumbBytes)
        }

        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, bounds)
        val decision = ImageSizeGuard.evaluate(
            config = offlineStaticCfg,
            width = bounds.outWidth,
            height = bounds.outHeight,
            animated = false,
            wasDownsampled = false,
            maxCacheBytes = 0L,
        )
        if (decision.allowed) {
            val decodeOpts = BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inScaled = false
            }
            val decoded = try {
                BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, decodeOpts)
            } catch (_: OutOfMemoryError) {
                null
            }
            if (decoded != null) {
                val srcBmp = if (decoded.config == Bitmap.Config.ARGB_8888) {
                    decoded
                } else {
                    decoded.copy(Bitmap.Config.ARGB_8888, false).also { decoded.recycle() }
                }
                if (srcBmp != null) {
                    val outcome = try {
                        enhanceManager.upscaleBitmapForOfflineSync(
                            srcBitmap = srcBmp,
                            modelId = record.staticModelId,
                            targetScale = decision.resolvedScale,
                            isCancelled = isPaused,
                        )
                    } finally {
                        if (!srcBmp.isRecycled) srcBmp.recycle()
                    }
                    if (outcome is UpscaleOutcome.Cancelled || isPaused()) {
                        if (outcome is UpscaleOutcome.Success && !outcome.bitmap.isRecycled) {
                            outcome.bitmap.recycle()
                        }
                        return PageProcessOutcome.Paused
                    }
                    if (outcome is UpscaleOutcome.Success) {
                        val outBmp = outcome.bitmap
                        try {
                            val webpBytes = encodeBitmapWebp(outBmp, WEBP_STATIC_QUALITY)
                            if (webpBytes != null) {
                                val thumbBytes = if (needThumb) {
                                    encodeThumbFromBitmap(outBmp) ?: encodeThumbFromBytes(rawBytes)
                                } else {
                                    null
                                }
                                return PageProcessOutcome.Enhanced(
                                    bytes = webpBytes,
                                    modelId = outcome.modelId,
                                    scale = outcome.scale,
                                    thumbJpegBytes = thumbBytes,
                                )
                            }
                        } finally {
                            if (!outBmp.isRecycled) outBmp.recycle()
                        }
                    }
                }
            }
        }

        val thumbBytes = if (needThumb) encodeThumbFromBytes(rawBytes) else null
        return PageProcessOutcome.FallbackOriginal(thumbJpegBytes = thumbBytes)
    }

    private fun encodeBitmapWebp(bmp: Bitmap, quality: Int): ByteArray? {
        return StaticWebpFastEncoder.encode(bmp, quality)
    }

    private fun ensureForeground(title: String, completed: Int, total: Int) {
        val notification = buildNotification(title, completed, total)
        if (!foregroundStarted) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            foregroundStarted = true
        } else {
            notificationManager?.notify(NOTIFICATION_ID, notification)
        }
    }

    private fun updateNotification(title: String, completed: Int, total: Int) {
        notificationManager?.notify(NOTIFICATION_ID, buildNotification(title, completed, total))
    }

    private fun buildNotification(title: String, completed: Int, total: Int): Notification {
        val intent = Intent(this, MainActivity::class.java).apply {
            action = StageActivity.ACTION_START_SCENE
            putExtra(StageActivity.KEY_SCENE_NAME, OfflineEnhanceScene::class.java.name)
        }
        val piFlags = PendingIntent.FLAG_UPDATE_CURRENT or
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) PendingIntent.FLAG_IMMUTABLE else 0
        val contentIntent = PendingIntent.getActivity(this, NOTIFICATION_ID, intent, piFlags)

        val text = if (total > 0) {
            getString(R.string.offline_enhance_notif_running, title, completed, total)
        } else {
            title
        }
        return NotificationCompat.Builder(this, channelId)
            .setSmallIcon(R.drawable.v_enhance_sr_dark_x24)
            .setContentTitle(getString(R.string.enhanced_zone))
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(total.coerceAtLeast(0), completed.coerceAtLeast(0), total <= 0)
            .setContentIntent(contentIntent)
            .build()
    }

    private fun stopForegroundAndSelf() {
        if (foregroundStarted) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                stopForeground(STOP_FOREGROUND_REMOVE)
            } else {
                @Suppress("DEPRECATION")
                stopForeground(true)
            }
            foregroundStarted = false
        }
        stopSelf()
    }

    internal sealed interface PageProcessOutcome {
        data class Enhanced(
            val bytes: ByteArray,
            val modelId: String,
            val scale: Int,
            val thumbJpegBytes: ByteArray? = null,
            val extension: String = "webp",
        ) : PageProcessOutcome

        data class FallbackOriginal(
            val thumbJpegBytes: ByteArray? = null,
        ) : PageProcessOutcome

        data object Paused : PageProcessOutcome
    }

    companion object {
        const val ACTION_START_QUEUE = "com.hippo.ehviewer.enhance.offline.START_QUEUE"
        private const val NOTIFICATION_ID = 19001
        private const val WEBP_STATIC_QUALITY = 92
        private const val ARCHIVE_IN_MEMORY_MAX_BYTES = 16 * 1024 * 1024

        private class BoundedSpillOutputStream(
            private val maxInMemoryBytes: Int,
            private val tempFileFactory: () -> File,
        ) : java.io.OutputStream() {
            private var memBuf: ByteArrayOutputStream? = ByteArrayOutputStream(256 * 1024)
            private var fileOut: BufferedOutputStream? = null
            var spilledFile: File? = null
                private set

            override fun write(b: Int) {
                val single = byteArrayOf(b.toByte())
                write(single, 0, 1)
            }

            override fun write(b: ByteArray, off: Int, len: Int) {
                if (len <= 0) return
                val fo = fileOut
                if (fo != null) {
                    fo.write(b, off, len)
                    return
                }
                val mb = memBuf!!
                if (mb.size() + len > maxInMemoryBytes) {
                    val f = tempFileFactory()
                    spilledFile = f
                    val out = BufferedOutputStream(FileOutputStream(f), 64 * 1024)
                    mb.writeTo(out)
                    memBuf = null
                    out.write(b, off, len)
                    fileOut = out
                } else {
                    mb.write(b, off, len)
                }
            }

            override fun flush() {
                fileOut?.flush()
            }

            override fun close() {
                fileOut?.flush()
                fileOut?.close()
                fileOut = null
            }

            fun toByteArrayOrNull(): ByteArray? = memBuf?.toByteArray()

            fun abortAndCleanup() {
                try {
                    fileOut?.close()
                } catch (_: Throwable) {
                }
                fileOut = null
                memBuf = null
                spilledFile?.let {
                    if (it.exists()) {
                        try {
                            it.delete()
                        } catch (_: Throwable) {
                        }
                    }
                }
                spilledFile = null
            }
        }

        internal class CheckpointState(
            val filesByName: LinkedHashMap<String, UniFile>,
            val pageMetas: Array<PageEnhanceMeta?>,
            val initialCompletedCount: Int,
            val thumbAlreadyWritten: Boolean,
        )

        internal fun prepareCheckpointState(
            outputDir: UniFile,
            record: OfflineEnhanceRecord,
            total: Int,
        ): CheckpointState {
            val filesByName = LinkedHashMap<String, UniFile>()
            outputDir.listFiles()?.forEach { child ->
                val name = child.name ?: return@forEach
                if (name.endsWith(".tmp")) {
                    child.delete()
                } else {
                    filesByName[name] = child
                }
            }

            val metaFile = filesByName[OfflineEnhanceRecord.META_FILENAME]
            val snapshot = if (metaFile != null && metaFile.exists()) {
                try {
                    metaFile.openInputStream().use { OfflineEnhanceRecord.parseEnhanceMetaSnapshot(it) }
                } catch (_: Throwable) {
                    null
                }
            } else {
                null
            }

            val normScale = EnhanceConfig.normalizeScaleMode(record.scaleMode)
            val headerMatches = snapshot != null &&
                EnhanceConfig.normalizeScaleMode(snapshot.scaleMode) == normScale &&
                snapshot.staticModelId == record.staticModelId &&
                snapshot.animatedModelId == record.animatedModelId &&
                snapshot.frameInterpolation == record.frameInterpolation

            val pageMetas = arrayOfNulls<PageEnhanceMeta>(total)
            if (headerMatches && snapshot != null) {
                for ((fileName, meta) in snapshot.pages) {
                    val idx = OfflineEnhanceRecord.pageIndexOfOutputFileName(fileName) ?: continue
                    if (idx in 0 until total && pageMetas[idx] == null) {
                        val f = filesByName[fileName]
                        if (f != null && isNonEmptyUniFile(f)) {
                            pageMetas[idx] = meta
                        }
                    }
                }
            } else {
                // Config changed or no valid checkpoint metadata: clear stale outputs so partial re-runs stay consistent.
                val staleKeys = filesByName.keys.filter { name ->
                    name == OfflineEnhanceRecord.META_FILENAME ||
                        name == ".thumb" ||
                        OfflineEnhanceRecord.pageIndexOfOutputFileName(name) != null
                }
                for (stale in staleKeys) {
                    filesByName.remove(stale)?.delete()
                }
            }

            val completedCount = pageMetas.count { it != null }
            val thumbWritten = filesByName[".thumb"]?.let { isNonEmptyUniFile(it) } == true
            return CheckpointState(filesByName, pageMetas, completedCount, thumbWritten)
        }

        internal fun encodeThumbFromBytes(rawBytes: ByteArray): ByteArray? {
            return try {
                val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, bounds)
                var sample = 1
                while (bounds.outWidth / (sample * 2) >= 200 && bounds.outHeight / (sample * 2) >= 200) {
                    sample *= 2
                }
                val opts = BitmapFactory.Options().apply {
                    inSampleSize = sample
                    inPreferredConfig = Bitmap.Config.RGB_565
                }
                val bmp = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, opts) ?: return null
                try {
                    encodeThumbFromBitmap(bmp)
                } finally {
                    if (!bmp.isRecycled) bmp.recycle()
                }
            } catch (_: Throwable) {
                null
            }
        }

        internal fun encodeThumbFromFile(srcFile: File): ByteArray? {
            return try {
                val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                BitmapFactory.decodeFile(srcFile.absolutePath, bounds)
                var sample = 1
                while (bounds.outWidth / (sample * 2) >= 200 && bounds.outHeight / (sample * 2) >= 200) {
                    sample *= 2
                }
                val opts = BitmapFactory.Options().apply {
                    inSampleSize = sample
                    inPreferredConfig = Bitmap.Config.RGB_565
                }
                val bmp = BitmapFactory.decodeFile(srcFile.absolutePath, opts) ?: return null
                try {
                    encodeThumbFromBitmap(bmp)
                } finally {
                    if (!bmp.isRecycled) bmp.recycle()
                }
            } catch (_: Throwable) {
                null
            }
        }

        internal fun encodeThumbFromBitmap(src: Bitmap): ByteArray? {
            return try {
                val maxDim = 360
                val scale = minOf(1f, minOf(maxDim.toFloat() / src.width, maxDim.toFloat() / src.height))
                val w = (src.width * scale).toInt().coerceAtLeast(1)
                val h = (src.height * scale).toInt().coerceAtLeast(1)
                val thumb = Bitmap.createScaledBitmap(src, w, h, true)
                try {
                    val baos = ByteArrayOutputStream(32 * 1024)
                    if (thumb.compress(Bitmap.CompressFormat.JPEG, 85, baos) && baos.size() > 0) {
                        baos.toByteArray()
                    } else {
                        null
                    }
                } finally {
                    if (thumb !== src && !thumb.isRecycled) thumb.recycle()
                }
            } catch (_: Throwable) {
                null
            }
        }

        internal fun executeCheckpointedPageLoop(
            manager: OfflineEnhanceManager,
            record: OfflineEnhanceRecord,
            outputDir: UniFile,
            outUriStr: String,
            total: Int,
            pageNameAt: (Int) -> String,
            pageBytesAt: (Int) -> ByteArray,
            onProgress: (completed: Int, total: Int) -> Unit = { _, _ -> },
            pageProcessor: (
                idx: Int,
                rawName: String,
                rawBytes: ByteArray,
                needThumb: Boolean,
                isPaused: () -> Boolean,
            ) -> PageProcessOutcome,
        ) {
            val state = prepareCheckpointState(outputDir, record, total)
            val filesByName = state.filesByName
            val pageMetas = state.pageMetas
            var completedCount = state.initialCompletedCount
            var thumbWritten = state.thumbAlreadyWritten

            manager.updateRecord(
                record.gid,
                totalPages = total,
                completedPages = completedCount,
                outputDirUri = outUriStr,
            )
            onProgress(completedCount, total)

            try {
                for (idx in 0 until total) {
                    if (manager.isPaused(record.gid)) {
                        flushEnhanceMetaIfAny(outputDir, record, pageMetas)
                        manager.updateRecord(
                            record.gid,
                            status = OfflineEnhanceStatus.PAUSED,
                            completedPages = completedCount,
                            totalPages = total,
                            outputDirUri = outUriStr,
                        )
                        return
                    }

                    if (pageMetas[idx] != null) {
                        continue
                    }

                    val rawName = pageNameAt(idx)
                    val rawBytes = try {
                        pageBytesAt(idx)
                    } catch (t: Throwable) {
                        EnhanceLog.w("Failed reading page $idx of gid=${record.gid}", t)
                        null
                    }
                    if (rawBytes == null || rawBytes.isEmpty()) {
                        continue
                    }

                    val outcome = pageProcessor(idx, rawName, rawBytes, !thumbWritten) {
                        manager.isPaused(record.gid)
                    }
                    if (outcome is PageProcessOutcome.Paused || manager.isPaused(record.gid)) {
                        flushEnhanceMetaIfAny(outputDir, record, pageMetas)
                        manager.updateRecord(
                            record.gid,
                            status = OfflineEnhanceStatus.PAUSED,
                            completedPages = completedCount,
                            totalPages = total,
                            outputDirUri = outUriStr,
                        )
                        return
                    }

                    val outName: String
                    val outBytes: ByteArray
                    val meta: PageEnhanceMeta
                    val thumbBytes: ByteArray?
                    when (outcome) {
                        is PageProcessOutcome.Enhanced -> {
                            outName = String.format(Locale.US, "%08d.%s", idx + 1, outcome.extension)
                            outBytes = outcome.bytes
                            meta = PageEnhanceMeta(outName, outcome.modelId, outcome.scale, true)
                            thumbBytes = outcome.thumbJpegBytes
                        }

                        is PageProcessOutcome.FallbackOriginal -> {
                            val ext = FileUtils.getExtensionFromFilename(rawName)?.takeIf {
                                StringUtils.endsWith(".$it".lowercase(Locale.US), GalleryProvider2.SUPPORT_IMAGE_EXTENSIONS)
                            } ?: "bin"
                            outName = String.format(Locale.US, "%08d.%s", idx + 1, ext)
                            outBytes = rawBytes
                            meta = PageEnhanceMeta(outName, "", 1, false)
                            thumbBytes = outcome.thumbJpegBytes
                        }

                        PageProcessOutcome.Paused -> {
                            flushEnhanceMetaIfAny(outputDir, record, pageMetas)
                            manager.updateRecord(
                                record.gid,
                                status = OfflineEnhanceStatus.PAUSED,
                                completedPages = completedCount,
                                totalPages = total,
                                outputDirUri = outUriStr,
                            )
                            return
                        }
                    }

                    // Delete any stale sibling file sharing this 1-based page slot before writing the new one.
                    val slotPrefix = String.format(Locale.US, "%08d.", idx + 1)
                    val staleSiblings = filesByName.keys.filter { it.startsWith(slotPrefix) && it != outName }
                    for (stale in staleSiblings) {
                        filesByName.remove(stale)?.delete()
                    }

                    val writtenFile = writeUniFileBytesAtomic(outputDir, outName, outBytes)
                    filesByName[outName] = writtenFile

                    if (!thumbWritten && thumbBytes != null && thumbBytes.isNotEmpty()) {
                        filesByName[".thumb"] = writeUniFileBytesAtomic(outputDir, ".thumb", thumbBytes)
                        thumbWritten = true
                    }

                    pageMetas[idx] = meta
                    completedCount++
                    writeEnhanceMeta(outputDir, record, pageMetas.filterNotNull())

                    manager.updateRecord(
                        record.gid,
                        completedPages = completedCount,
                        totalPages = total,
                        outputDirUri = outUriStr,
                    )
                    onProgress(completedCount, total)
                }

                if (completedCount < total && manager.isPaused(record.gid)) {
                    flushEnhanceMetaIfAny(outputDir, record, pageMetas)
                    manager.updateRecord(
                        record.gid,
                        status = OfflineEnhanceStatus.PAUSED,
                        completedPages = completedCount,
                        totalPages = total,
                        outputDirUri = outUriStr,
                    )
                    return
                }

                writeEnhanceMeta(outputDir, record, pageMetas.filterNotNull())
                manager.updateRecord(
                    record.gid,
                    status = OfflineEnhanceStatus.COMPLETED,
                    completedPages = completedCount,
                    totalPages = total,
                    outputDirUri = outUriStr,
                    errorMessage = "",
                )
            } catch (t: Throwable) {
                EnhanceLog.e("Offline SR failed for gid=${record.gid}", t)
                try {
                    flushEnhanceMetaIfAny(outputDir, record, pageMetas)
                } catch (_: Throwable) {
                }
                manager.updateRecord(
                    record.gid,
                    status = OfflineEnhanceStatus.FAILED,
                    completedPages = completedCount,
                    totalPages = total,
                    outputDirUri = outUriStr,
                    errorMessage = t.message ?: t.javaClass.simpleName,
                )
            }
        }

        private fun isNonEmptyUniFile(file: UniFile): Boolean {
            if (!file.exists() || !file.isFile) return false
            val len = file.length()
            if (len > 0L) return true
            return try {
                file.openInputStream().use { it.read() != -1 }
            } catch (_: Throwable) {
                false
            }
        }

        internal fun flushEnhanceMetaIfAny(
            outputDir: UniFile,
            record: OfflineEnhanceRecord,
            pageMetas: Array<PageEnhanceMeta?>,
        ) {
            val completed = pageMetas.filterNotNull()
            if (completed.isNotEmpty()) {
                writeEnhanceMeta(outputDir, record, completed)
            }
        }

        internal fun writeEnhanceMeta(
            outputDir: UniFile,
            record: OfflineEnhanceRecord,
            pages: List<PageEnhanceMeta>,
        ) {
            val metaJson = OfflineEnhanceRecord.serializeEnhanceMeta(record, pages)
            writeUniFileBytesAtomic(
                outputDir,
                OfflineEnhanceRecord.META_FILENAME,
                metaJson.toByteArray(StandardCharsets.UTF_8),
            )
        }

        internal fun resolveLocalFileOrNull(uniFile: UniFile?): File? {
            val uri = uniFile?.uri ?: return null
            if (!UniFile.isFileUri(uri)) return null
            val path = uri.path?.takeIf { it.isNotBlank() } ?: uri.schemeSpecificPart ?: return null
            return File(path)
        }

        internal fun writeUniFileFromTempAtomic(
            dir: UniFile,
            fileName: String,
            srcFile: File,
            deleteSource: Boolean = true,
        ): UniFile {
            try {
                val parentFile = resolveLocalFileOrNull(dir)
                if (parentFile != null && (parentFile.isDirectory || parentFile.mkdirs())) {
                    val targetFile = File(parentFile, fileName)
                    if (deleteSource) {
                        if (targetFile.exists()) {
                            targetFile.delete()
                        }
                        if (srcFile.renameTo(targetFile)) {
                            return UniFile.fromFile(targetFile)
                                ?: throw IllegalStateException("Cannot wrap $fileName")
                        }
                    }
                    val tmpFile = File(parentFile, "$fileName.tmp")
                    try {
                        FileInputStream(srcFile).use { input ->
                            FileOutputStream(tmpFile).use { out ->
                                val buf = ByteArray(64 * 1024)
                                while (true) {
                                    val n = input.read(buf)
                                    if (n <= 0) break
                                    out.write(buf, 0, n)
                                }
                                out.flush()
                            }
                        }
                        if (targetFile.exists()) {
                            targetFile.delete()
                        }
                        if (tmpFile.renameTo(targetFile)) {
                            return UniFile.fromFile(targetFile)
                                ?: throw IllegalStateException("Cannot wrap $fileName")
                        }
                    } finally {
                        if (tmpFile.exists()) {
                            tmpFile.delete()
                        }
                    }
                }
                val existing = dir.findFile(fileName)
                if (existing != null) {
                    existing.delete()
                }
                val file = dir.createFile(fileName) ?: throw IllegalStateException("Cannot create $fileName")
                FileInputStream(srcFile).use { input ->
                    file.openOutputStream().use { out ->
                        val buf = ByteArray(64 * 1024)
                        while (true) {
                            val n = input.read(buf)
                            if (n <= 0) break
                            out.write(buf, 0, n)
                        }
                        out.flush()
                    }
                }
                return file
            } finally {
                if (deleteSource && srcFile.exists()) {
                    try {
                        srcFile.delete()
                    } catch (_: Throwable) {
                    }
                }
            }
        }

        internal fun writeUniFileBytesAtomic(dir: UniFile, fileName: String, bytes: ByteArray): UniFile {
            val dirUri = dir.uri
            if (UniFile.isFileUri(dirUri)) {
                val dirPath = dirUri.path?.takeIf { it.isNotBlank() } ?: dirUri.schemeSpecificPart
                val parentFile = dirPath?.let { File(it) }
                if (parentFile != null && (parentFile.isDirectory || parentFile.mkdirs())) {
                    val tmpFile = File(parentFile, "$fileName.tmp")
                    val targetFile = File(parentFile, fileName)
                    try {
                        FileOutputStream(tmpFile).use { out ->
                            out.write(bytes)
                            out.flush()
                        }
                        if (targetFile.exists()) {
                            targetFile.delete()
                        }
                        if (tmpFile.renameTo(targetFile)) {
                            return UniFile.fromFile(targetFile)
                                ?: throw IllegalStateException("Cannot wrap $fileName")
                        }
                    } finally {
                        if (tmpFile.exists()) {
                            tmpFile.delete()
                        }
                    }
                }
            }
            val existing = dir.findFile(fileName)
            if (existing != null) {
                existing.delete()
            }
            val file = dir.createFile(fileName) ?: throw IllegalStateException("Cannot create $fileName")
            file.openOutputStream().use { out ->
                out.write(bytes)
                out.flush()
            }
            return file
        }
    }
}
