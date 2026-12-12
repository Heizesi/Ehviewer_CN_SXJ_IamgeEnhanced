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

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import com.hippo.beerbelly.SimpleDiskCache
import com.hippo.ehviewer.Settings
import com.hippo.lib.image.Image
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.util.concurrent.ConcurrentHashMap

/**
 * Dedicated LRU disk cache for NPU-enhanced page images.
 *
 * Stores lossless `EHIMG1-LZ4` static bitmaps (with legacy WebP/PNG fallback) and `.mp4` animated
 * outputs separately from original image caches and gallery downloads so `GalleryProvider2.save`
 * always preserves originals while lookahead and revisited pages decode directly into RAM via
 * zero-copy `mmap` without re-running NPU inference.
 */
class EnhanceDiskCache @JvmOverloads constructor(
    cacheDir: File,
    maxSizeBytes: Int = DEFAULT_DISK_CACHE_BYTES,
    private val compressFormatOverride: Bitmap.CompressFormat? = null,
) {
    constructor(context: Context) : this(
        cacheDir = File(context.cacheDir, CACHE_DIR_NAME),
        maxSizeBytes = safeResolveMaxSizeBytes(),
    )

    private val diskCache = SimpleDiskCache(cacheDir, maxSizeBytes.coerceAtLeast(1024 * 1024))
    private val stagingFiles = ConcurrentHashMap<String, File>()

    @JvmOverloads
    fun contain(
        galleryKey: String,
        index: Int,
        modelId: String,
        scale: Int = EnhanceConfig.FIXED_SCALE,
        frameInterpolation: Boolean = false,
    ): Boolean {
        if (!diskCache.isValid() || galleryKey.isBlank() || index < 0) {
            return false
        }
        val key = entryKey(galleryKey, index, modelId, scale, frameInterpolation)
        if (stagingFiles[key]?.isFile == true) {
            return true
        }
        return diskCache.contain(key)
    }

    @JvmOverloads
    fun findBestCachedScale(
        galleryKey: String,
        index: Int,
        modelId: String,
        scaleMode: String = EnhanceConfig.SCALE_MODE_AUTO,
        requestedScale: Int = 0,
        frameInterpolation: Boolean = false,
    ): Int {
        if (!diskCache.isValid() || galleryKey.isBlank() || index < 0) {
            return 0
        }
        val candidates = when {
            requestedScale in 2..4 -> intArrayOf(requestedScale)
            EnhanceConfig.normalizeScaleMode(scaleMode) != EnhanceConfig.SCALE_MODE_AUTO -> {
                intArrayOf(EnhanceConfig.normalizeScaleMode(scaleMode).toInt())
            }
            else -> intArrayOf(4, 3, 2)
        }
        for (s in candidates) {
            if (contain(galleryKey, index, modelId, s, frameInterpolation)) {
                return s
            }
        }
        return 0
    }

    @JvmOverloads
    fun putBitmap(
        galleryKey: String,
        index: Int,
        modelId: String,
        bitmap: Bitmap,
        scale: Int = EnhanceConfig.FIXED_SCALE,
    ): Boolean {
        if (!diskCache.isValid() || galleryKey.isBlank() || index < 0) {
            return false
        }
        if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) {
            return false
        }

        val key = entryKey(galleryKey, index, modelId, scale)
        if (compressFormatOverride == null &&
            bitmap.config == Bitmap.Config.ARGB_8888 &&
            NativeEhimgBridge.isAvailable()
        ) {
            if (putEhimgStream(key, bitmap, index, modelId, scale)) {
                return true
            }
        }

        if (compressFormatOverride == null &&
            bitmap.config == Bitmap.Config.ARGB_8888 &&
            NativeAnimBridge.isAvailable()
        ) {
            val nativeBytes = try {
                NativeAnimBridge.nativeEncodeStaticWebp(
                    bitmap = bitmap,
                    quality = WEBP_QUALITY,
                    method = 1,
                    threadLevel = 1,
                )
            } catch (_: Throwable) {
                null
            }
            if (nativeBytes != null && nativeBytes.isNotEmpty()) {
                return diskCache.put(
                    key,
                    ByteArrayInputStream(nativeBytes),
                )
            }
        }

        val format = compressFormatOverride ?: resolveCompressFormat()
        val quality = if (format == Bitmap.CompressFormat.PNG) 100 else WEBP_QUALITY
        val baos = ByteArrayOutputStream(256 * 1024)
        val ok = try {
            bitmap.compress(format, quality, baos)
        } catch (t: Throwable) {
            EnhanceLog.w("EnhanceDiskCache compress failed (index=$index, model=$modelId, scale=${scale}x): ${t.message}")
            false
        }
        if (!ok || baos.size() <= 0) {
            return false
        }
        return diskCache.put(key, ByteArrayInputStream(baos.toByteArray()))
    }

    private fun putEhimgStream(
        key: String,
        bitmap: Bitmap,
        index: Int,
        modelId: String,
        scale: Int,
    ): Boolean {
        val t0 = System.nanoTime()
        val outPipe = diskCache.getOutputStreamPipe(key)
        var encodedOk = false
        var pipeOpened = false
        try {
            outPipe.obtain()
            outPipe.open().use { os ->
                pipeOpened = true
                encodedOk = NativeEhimgBridge.encodeBitmapToStream(
                    srcBitmap = bitmap,
                    outStream = os,
                    pixelFormat = NativeEhimgBridge.FMT_AUTO,
                    knownOpaque = !bitmap.hasAlpha(),
                )
            }
        } catch (t: Throwable) {
            EnhanceLog.w("EnhanceDiskCache ehimg encode failed (index=$index, model=$modelId, scale=${scale}x): ${t.message}")
            encodedOk = false
        } finally {
            if (pipeOpened) {
                try {
                    outPipe.close()
                } catch (_: Throwable) {
                }
            }
            try {
                outPipe.release()
            } catch (_: Throwable) {
            }
        }
        if (!encodedOk && pipeOpened) {
            diskCache.remove(key)
        } else if (encodedOk) {
            val ms = (System.nanoTime() - t0) / 1_000_000.0
            EnhanceLog.d(
                "EnhanceDiskCache put ehimg: index=$index, model=$modelId, scale=${scale}x, " +
                    "size=${bitmap.width}x${bitmap.height}, encodeMs=${"%.2f".format(java.util.Locale.US, ms)}",
            )
        }
        return encodedOk
    }

    @JvmOverloads
    fun putRawBytes(
        galleryKey: String,
        index: Int,
        modelId: String,
        bytes: ByteArray,
        scale: Int = EnhanceConfig.FIXED_SCALE,
        frameInterpolation: Boolean = false,
    ): Boolean {
        if (!diskCache.isValid() || galleryKey.isBlank() || index < 0 || bytes.isEmpty()) {
            return false
        }
        return diskCache.put(
            entryKey(galleryKey, index, modelId, scale, frameInterpolation),
            ByteArrayInputStream(bytes),
        )
    }

    @JvmOverloads
    fun putFile(
        galleryKey: String,
        index: Int,
        modelId: String,
        file: File,
        scale: Int = EnhanceConfig.FIXED_SCALE,
        frameInterpolation: Boolean = false,
    ): Boolean {
        if (!diskCache.isValid() || galleryKey.isBlank() || index < 0 || !file.isFile || file.length() <= 0L) {
            return false
        }
        return try {
            FileInputStream(file).use { fis ->
                diskCache.put(entryKey(galleryKey, index, modelId, scale, frameInterpolation), fis)
            }
        } catch (t: Throwable) {
            EnhanceLog.w("EnhanceDiskCache putFile failed (index=$index, model=$modelId, scale=${scale}x): ${t.message}")
            false
        }
    }

    /**
     * Registers [file] as an immediately visible in-flight cache entry before asynchronous
     * background copy into [SimpleDiskCache], eliminating post-upscale disk-copy stall on the
     * active reader worker while keeping [contain] and [decodeImage] linearizable.
     */
    @JvmOverloads
    fun registerPendingFile(
        galleryKey: String,
        index: Int,
        modelId: String,
        file: File,
        scale: Int = EnhanceConfig.FIXED_SCALE,
        frameInterpolation: Boolean = false,
    ): Boolean {
        if (!diskCache.isValid() || galleryKey.isBlank() || index < 0 || !file.isFile || file.length() <= 0L) {
            return false
        }
        val key = entryKey(galleryKey, index, modelId, scale, frameInterpolation)
        stagingFiles[key] = file
        return true
    }

    @JvmOverloads
    fun commitPendingFile(
        galleryKey: String,
        index: Int,
        modelId: String,
        file: File,
        scale: Int = EnhanceConfig.FIXED_SCALE,
        frameInterpolation: Boolean = false,
    ): Boolean {
        val key = entryKey(galleryKey, index, modelId, scale, frameInterpolation)
        if (stagingFiles[key] !== file) {
            return false
        }
        val saved = putFile(galleryKey, index, modelId, file, scale, frameInterpolation)
        val stillRegistered = stagingFiles.remove(key, file)
        if (!stillRegistered && saved) {
            // Entry was invalidated or replaced concurrently while copying.
            diskCache.remove(key)
            return false
        }
        return saved
    }

    @JvmOverloads
    fun discardPendingFile(
        galleryKey: String,
        index: Int,
        modelId: String,
        file: File,
        scale: Int = EnhanceConfig.FIXED_SCALE,
        frameInterpolation: Boolean = false,
    ) {
        val key = entryKey(galleryKey, index, modelId, scale, frameInterpolation)
        stagingFiles.remove(key, file)
    }

    @JvmOverloads
    fun decodeImage(
        galleryKey: String,
        index: Int,
        modelId: String,
        config: EnhanceConfig,
        maxMemoryCacheBytes: Long,
        scale: Int = EnhanceConfig.FIXED_SCALE,
        frameInterpolation: Boolean = false,
    ): Image? {
        val cleanScale = scale.coerceIn(2, 4)
        if (!diskCache.isValid() || galleryKey.isBlank() || index < 0) {
            return null
        }
        val key = entryKey(galleryKey, index, modelId, cleanScale, frameInterpolation)
        val pipe = diskCache.getInputStreamPipe(key)
        if (pipe == null) {
            val pendingFile = stagingFiles[key]
            if (pendingFile != null && pendingFile.isFile) {
                try {
                    FileInputStream(pendingFile).use { pendingStream ->
                        val probe = AnimatedImageDetector.inspectAnimatedStream(pendingStream)
                        if (probe != null && probe.animatedOrVideo) {
                            val outW = probe.width
                            val outH = probe.height
                            if (outW >= cleanScale && outH >= cleanScale) {
                                val decision = ImageSizeGuard.evaluate(
                                    config = config,
                                    width = outW / cleanScale,
                                    height = outH / cleanScale,
                                    animated = true,
                                    wasDownsampled = false,
                                    maxCacheBytes = maxMemoryCacheBytes,
                                    requestedScaleOverride = cleanScale,
                                )
                                if (decision.allowed && decision.resolvedScale == cleanScale) {
                                    return Image.decodeAnimatedPreScaled(pendingStream)
                                }
                            }
                            return null
                        }
                    }
                } catch (_: Throwable) {
                    // Fall through to re-check diskCache in case commit completed concurrently.
                }
            }
        }
        val effectivePipe = pipe ?: diskCache.getInputStreamPipe(key) ?: return null
        try {
            effectivePipe.obtain()
            effectivePipe.open().use { stream ->
                if (stream is FileInputStream) {
                    val t0 = System.nanoTime()
                    when (val ehimg = decodeEhimgStream(stream, cleanScale, config, maxMemoryCacheBytes)) {
                        is NativeEhimgBridge.StreamDecodeResult.Decoded -> {
                            val bmp = ehimg.bitmap
                            val ms = (System.nanoTime() - t0) / 1_000_000.0
                            EnhanceLog.d(
                                "EnhanceDiskCache hit ehimg: index=$index, model=$modelId, scale=${cleanScale}x, " +
                                    "size=${bmp.width}x${bmp.height}, decodeMs=${"%.2f".format(java.util.Locale.US, ms)}",
                            )
                            val img = Image.create(bmp)
                            if (img == null && !bmp.isRecycled) {
                                bmp.recycle()
                            }
                            return img
                        }
                        NativeEhimgBridge.StreamDecodeResult.RejectedOrFailed -> return null
                        NativeEhimgBridge.StreamDecodeResult.NotEhimg -> Unit
                    }

                    val probe = AnimatedImageDetector.inspectAnimatedStream(stream)
                    if (probe != null && probe.animatedOrVideo) {
                        val outW = probe.width
                        val outH = probe.height
                        if (outW < cleanScale || outH < cleanScale) {
                            return null
                        }
                        val origW = outW / cleanScale
                        val origH = outH / cleanScale
                        val decision = ImageSizeGuard.evaluate(
                            config = config,
                            width = origW,
                            height = origH,
                            animated = true,
                            wasDownsampled = false,
                            maxCacheBytes = maxMemoryCacheBytes,
                            requestedScaleOverride = cleanScale,
                        )
                        if (!decision.allowed || decision.resolvedScale != cleanScale) {
                            return null
                        }
                        return Image.decodeAnimatedPreScaled(stream)
                    }
                }
                val bytes = stream.readBytes()
                if (bytes.isEmpty()) {
                    return null
                }
                if (AnimatedImageDetector.isAnimatedOrVideo(bytes)) {
                    val size = AnimatedImageDetector.readAnimatedCanvasSize(bytes) ?: return null
                    val outW = size[0]
                    val outH = size[1]
                    if (outW < cleanScale || outH < cleanScale) {
                        return null
                    }
                    val origW = outW / cleanScale
                    val origH = outH / cleanScale
                    val decision = ImageSizeGuard.evaluate(
                        config = config,
                        width = origW,
                        height = origH,
                        animated = true,
                        wasDownsampled = false,
                        maxCacheBytes = maxMemoryCacheBytes,
                        requestedScaleOverride = cleanScale,
                    )
                    if (!decision.allowed || decision.resolvedScale != cleanScale) {
                        return null
                    }
                    return Image.decodeAnimatedPreScaled(bytes)
                }
                val bmp = decodeStaticBitmapFromBytes(bytes, index, modelId, cleanScale, config, maxMemoryCacheBytes)
                    ?: return null
                val img = Image.create(bmp)
                if (img == null && !bmp.isRecycled) {
                    bmp.recycle()
                }
                return img
            }
        } catch (t: Throwable) {
            EnhanceLog.w("EnhanceDiskCache decodeImage failed (index=$index, model=$modelId, scale=${cleanScale}x): ${t.message}")
            return null
        } finally {
            try {
                effectivePipe.close()
            } catch (_: Throwable) {
            }
            try {
                effectivePipe.release()
            } catch (_: Throwable) {
            }
        }
    }

    @JvmOverloads
    fun decodeBitmap(
        galleryKey: String,
        index: Int,
        modelId: String,
        config: EnhanceConfig,
        maxMemoryCacheBytes: Long,
        scale: Int = EnhanceConfig.FIXED_SCALE,
    ): Bitmap? {
        val cleanScale = scale.coerceIn(2, 4)
        if (!diskCache.isValid() || galleryKey.isBlank() || index < 0) {
            return null
        }
        val key = entryKey(galleryKey, index, modelId, cleanScale)
        val pipe = diskCache.getInputStreamPipe(key) ?: return null
        try {
            pipe.obtain()
            pipe.open().use { stream ->
                if (stream is FileInputStream) {
                    when (val ehimg = decodeEhimgStream(stream, cleanScale, config, maxMemoryCacheBytes)) {
                        is NativeEhimgBridge.StreamDecodeResult.Decoded -> return ehimg.bitmap
                        NativeEhimgBridge.StreamDecodeResult.RejectedOrFailed -> return null
                        NativeEhimgBridge.StreamDecodeResult.NotEhimg -> Unit
                    }
                }
                val bytes = stream.readBytes()
                if (bytes.isEmpty()) return null
                return decodeStaticBitmapFromBytes(bytes, index, modelId, cleanScale, config, maxMemoryCacheBytes)
            }
        } catch (t: Throwable) {
            EnhanceLog.w("EnhanceDiskCache decodeBitmap failed (index=$index, model=$modelId, scale=${cleanScale}x): ${t.message}")
            return null
        } finally {
            try {
                pipe.close()
            } catch (_: Throwable) {
            }
            try {
                pipe.release()
            } catch (_: Throwable) {
            }
        }
    }

    private fun isStaticSizeAllowed(
        outWidth: Int,
        outHeight: Int,
        scale: Int,
        config: EnhanceConfig,
        maxMemoryCacheBytes: Long,
    ): Boolean {
        if (outWidth < scale || outHeight < scale) return false
        val origW = outWidth / scale
        val origH = outHeight / scale
        val decision = ImageSizeGuard.evaluate(
            config = config,
            width = origW,
            height = origH,
            animated = false,
            wasDownsampled = false,
            maxCacheBytes = maxMemoryCacheBytes,
            requestedScaleOverride = scale,
        )
        return decision.allowed && decision.resolvedScale == scale
    }

    private fun decodeEhimgStream(
        stream: FileInputStream,
        scale: Int,
        config: EnhanceConfig,
        maxMemoryCacheBytes: Long,
    ): NativeEhimgBridge.StreamDecodeResult {
        return NativeEhimgBridge.decodeFileStreamChecked(stream) { outW, outH, _ ->
            isStaticSizeAllowed(outW, outH, scale, config, maxMemoryCacheBytes)
        }
    }

    private fun decodeStaticBitmapFromBytes(
        bytes: ByteArray,
        index: Int,
        modelId: String,
        scale: Int,
        config: EnhanceConfig,
        maxMemoryCacheBytes: Long,
    ): Bitmap? {
        if (NativeEhimgBridge.hasMagicHeader(bytes)) {
            val meta = NativeEhimgBridge.parseHeaderMeta(bytes) ?: return null
            if (!isStaticSizeAllowed(meta[0], meta[1], scale, config, maxMemoryCacheBytes)) {
                return null
            }
            return NativeEhimgBridge.decodeBytes(bytes)
        }

        val bounds = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        if (!isStaticSizeAllowed(bounds.outWidth, bounds.outHeight, scale, config, maxMemoryCacheBytes)) {
            return null
        }

        // Decode explicitly unscaled as ARGB_8888 so screen-size Image.decode() downsampling cannot
        // collapse the cached enhanced output back down to 1x.
        val decodeOpts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inScaled = false
        }
        val decoded = try {
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size, decodeOpts)
        } catch (oom: OutOfMemoryError) {
            EnhanceLog.w("EnhanceDiskCache decode OOM (index=$index, model=$modelId): ${oom.message}")
            null
        } ?: return null

        if (decoded.width < scale || decoded.height < scale) {
            if (!decoded.isRecycled) {
                decoded.recycle()
            }
            return null
        }

        if (decoded.config == Bitmap.Config.ARGB_8888) {
            return decoded
        }
        val argb = decoded.copy(Bitmap.Config.ARGB_8888, false)
        decoded.recycle()
        return argb
    }

    @JvmOverloads
    fun remove(galleryKey: String, index: Int, modelId: String, scale: Int = 0): Boolean {
        if (!diskCache.isValid() || galleryKey.isBlank() || index < 0) {
            return false
        }
        if (scale in 2..4) {
            val k0 = entryKey(galleryKey, index, modelId, scale, false)
            val k1 = entryKey(galleryKey, index, modelId, scale, true)
            val p0 = stagingFiles.remove(k0) != null
            val p1 = stagingFiles.remove(k1) != null
            val r0 = diskCache.remove(k0)
            val r1 = diskCache.remove(k1)
            return p0 || p1 || r0 || r1
        }
        var removedAny = false
        for (s in EnhanceConfig.SUPPORTED_SCALES) {
            val k0 = entryKey(galleryKey, index, modelId, s, false)
            val k1 = entryKey(galleryKey, index, modelId, s, true)
            if (stagingFiles.remove(k0) != null) removedAny = true
            if (stagingFiles.remove(k1) != null) removedAny = true
            if (diskCache.remove(k0)) {
                removedAny = true
            }
            if (diskCache.remove(k1)) {
                removedAny = true
            }
        }
        return removedAny
    }

    fun sizeBytes(): Long = diskCache.size().coerceAtLeast(0L)

    fun clear(): Boolean {
        stagingFiles.clear()
        return diskCache.clear()
    }

    companion object {
        const val CACHE_DIR_NAME = "image_enhance"
        const val DEFAULT_DISK_CACHE_BYTES = 512 * 1024 * 1024
        private const val WEBP_QUALITY = 92

        @JvmStatic
        fun computeMaxSizeBytes(readCacheMb: Int): Int {
            val clampedMb = (readCacheMb.coerceIn(40, 640).toLong() * 3L).coerceIn(512L, 1536L)
            return (clampedMb * 1024L * 1024L).toInt()
        }

        private fun safeResolveMaxSizeBytes(): Int {
            return try {
                computeMaxSizeBytes(Settings.getReadCacheSize())
            } catch (_: Throwable) {
                DEFAULT_DISK_CACHE_BYTES
            }
        }

        internal fun entryKey(
            galleryKey: String,
            index: Int,
            modelId: String,
            scale: Int = EnhanceConfig.FIXED_SCALE,
            frameInterpolation: Boolean = false,
        ): String {
            val base = "v4|${galleryKey.trim()}|p=$index|m=${modelId.trim()}|s=$scale"
            return if (frameInterpolation) "$base|vfi=1" else base
        }

        @Suppress("DEPRECATION")
        private fun resolveCompressFormat(): Bitmap.CompressFormat {
            return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                Bitmap.CompressFormat.WEBP_LOSSY
            } else {
                Bitmap.CompressFormat.WEBP
            }
        }
    }
}
