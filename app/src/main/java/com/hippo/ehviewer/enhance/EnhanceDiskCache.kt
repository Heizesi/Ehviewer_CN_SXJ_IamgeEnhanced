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

/**
 * Dedicated LRU disk cache for 2x NPU-enhanced page images.
 *
 * Stores WebP-encoded 2x bitmaps separately from original image caches and gallery downloads so
 * `GalleryProvider2.save` always preserves originals while lookahead and revisited pages decode
 * directly into RAM without re-running NPU inference.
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
        return diskCache.contain(entryKey(galleryKey, index, modelId, scale, frameInterpolation))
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
                    entryKey(galleryKey, index, modelId, scale),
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
        return diskCache.put(entryKey(galleryKey, index, modelId, scale), ByteArrayInputStream(baos.toByteArray()))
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
        val pipe = diskCache.getInputStreamPipe(key) ?: return null
        try {
            pipe.obtain()
            pipe.open().use { stream ->
                if (stream is FileInputStream) {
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
                pipe.close()
            } catch (_: Throwable) {
            }
            try {
                pipe.release()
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
        val bytes = readEntryBytes(galleryKey, index, modelId, cleanScale) ?: return null
        return decodeStaticBitmapFromBytes(bytes, index, modelId, cleanScale, config, maxMemoryCacheBytes)
    }

    private fun readEntryBytes(galleryKey: String, index: Int, modelId: String, scale: Int): ByteArray? {
        if (!diskCache.isValid() || galleryKey.isBlank() || index < 0) {
            return null
        }
        val key = entryKey(galleryKey, index, modelId, scale)
        val pipe = diskCache.getInputStreamPipe(key) ?: return null
        val bytes = try {
            pipe.obtain()
            pipe.open().use { it.readBytes() }
        } catch (t: Throwable) {
            EnhanceLog.w("EnhanceDiskCache read failed (index=$index, model=$modelId, scale=${scale}x): ${t.message}")
            null
        } finally {
            try {
                pipe.close()
            } catch (_: Throwable) {
            }
            try {
                pipe.release()
            } catch (_: Throwable) {
            }
        } ?: return null
        return bytes.takeIf { it.isNotEmpty() }
    }

    private fun decodeStaticBitmapFromBytes(
        bytes: ByteArray,
        index: Int,
        modelId: String,
        scale: Int,
        config: EnhanceConfig,
        maxMemoryCacheBytes: Long,
    ): Bitmap? {
        val bounds = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        if (bounds.outWidth < scale || bounds.outHeight < scale) {
            return null
        }

        val origW = bounds.outWidth / scale
        val origH = bounds.outHeight / scale
        val decision = ImageSizeGuard.evaluate(
            config = config,
            width = origW,
            height = origH,
            animated = false,
            wasDownsampled = false,
            maxCacheBytes = maxMemoryCacheBytes,
            requestedScaleOverride = scale,
        )
        if (!decision.allowed || decision.resolvedScale != scale) {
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
            val r0 = diskCache.remove(entryKey(galleryKey, index, modelId, scale, false))
            val r1 = diskCache.remove(entryKey(galleryKey, index, modelId, scale, true))
            return r0 || r1
        }
        var removedAny = false
        for (s in EnhanceConfig.SUPPORTED_SCALES) {
            if (diskCache.remove(entryKey(galleryKey, index, modelId, s, false))) {
                removedAny = true
            }
            if (diskCache.remove(entryKey(galleryKey, index, modelId, s, true))) {
                removedAny = true
            }
        }
        return removedAny
    }

    fun sizeBytes(): Long = diskCache.size().coerceAtLeast(0L)

    fun clear(): Boolean = diskCache.clear()

    companion object {
        const val CACHE_DIR_NAME = "image_enhance"
        const val DEFAULT_DISK_CACHE_BYTES = 320 * 1024 * 1024
        private const val WEBP_QUALITY = 92

        @JvmStatic
        fun computeMaxSizeBytes(readCacheMb: Int): Int {
            val clampedMb = (readCacheMb.coerceIn(40, 640).toLong() * 2L).coerceIn(320L, 1024L)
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
