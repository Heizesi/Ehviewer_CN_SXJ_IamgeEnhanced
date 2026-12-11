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

import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Build
import androidx.annotation.RequiresApi
import com.hippo.ehviewer.enhance.EnhanceLog
import com.hippo.ehviewer.enhance.NativeAnimBridge
import com.hippo.ehviewer.enhance.NativeEhimgBridge
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

internal data class EncodedStaticImage(
    val bytes: ByteArray,
    val extension: String,
    val sourcePageIdx: Int = -1,
)

/**
 * Multi-tier ultra-fast offline static image encoder:
 *
 * - **`FAST_EHIMG_LZ4` (Wave 5 default)**: L2-cache strip-chunked ARM64 NEON + LZ4 lossless
 *   local cache format (`.ehimg`): monochrome opaque -> `Luma8` (1 B/px, ~2 ms, 100% lossless),
 *   color opaque -> `RGB24` (3 B/px, ~6-8 ms, 100% lossless, zero chroma bleeding), transparent ->
 *   `RGBA32` (4 B/px, 100% lossless). Supports zero-Java-heap direct-to-file C++ writes and ~2-4 ms
 *   `mmap` reader decoding.
 * - **`AUTO_FAST` (`SIMD_JPEG` q=92 / WebP)**: Universal `.jpg` / `.webp` fallback.
 * - **`HARDWARE_HEIF` / `FAST_WEBP_M0` / `FAST_WEBP_M1` / `LEGACY_WEBP_M2`**: Preserved for
 *   compatibility and A/B benchmarking.
 */
internal object OfflineFastImageEncoder {

    enum class CodecMode {
        /** Wave 5 default: lossless L2-strip LZ4 `.ehimg` (`Luma8`/`RGB24`/`RGBA32`), fallback to SIMD JPEG. */
        FAST_EHIMG_LZ4,
        /** Opaque -> NEON SIMD JPEG (q=92, `.jpg`); Transparent -> native `libwebp method=0` (`.webp`). */
        AUTO_FAST,
        /** Opaque -> Hardware VPU HEIC (API 28+, `.heic`) with fallback to SIMD JPEG; Transparent -> WebP. */
        HARDWARE_HEIF,
        /** Force native `libwebp method=0, q=90` (`.webp`). */
        FAST_WEBP_M0,
        /** Force native `libwebp method=1, q=90` (`.webp`). */
        FAST_WEBP_M1,
        /** Legacy M4 baseline `libwebp method=2, q=90` (`.webp`) for A/B benchmarking. */
        LEGACY_WEBP_M2,
    }

    const val DEFAULT_FAST_JPEG_QUALITY = 92
    const val DEFAULT_HEIF_QUALITY = 90
    const val DEFAULT_FAST_WEBP_QUALITY = 90

    @Volatile
    var activeCodecMode: CodecMode = CodecMode.FAST_EHIMG_LZ4

    private val hardwareHeicChecked = AtomicBoolean(false)
    @Volatile
    private var hardwareHeicEncoderName: String? = null

    /**
     * Direct-to-file zero-Java-heap fast path for [CodecMode.FAST_EHIMG_LZ4].
     * Returns the extension (`"ehimg"`) when successfully written to [outFile], or `null` to fall back.
     */
    fun encodeToFileDirect(
        bitmap: Bitmap,
        outFile: File,
        knownOpaque: Boolean = false,
        knownMonochrome: Boolean = false,
        mode: CodecMode = activeCodecMode,
    ): String? {
        if (mode != CodecMode.FAST_EHIMG_LZ4) return null
        if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) return null
        val opaque = knownOpaque || !bitmap.hasAlpha() || NativeAnimBridge.isBitmapOpaque(bitmap)
        val fmt = NativeEhimgBridge.selectPixelFormat(opaque, knownMonochrome)
        val written = NativeEhimgBridge.encodeBitmapToFile(bitmap, outFile, fmt)
        return if (written > 0L) NativeEhimgBridge.EXTENSION else null
    }

    fun encode(
        bitmap: Bitmap,
        knownOpaque: Boolean = false,
        mode: CodecMode = activeCodecMode,
        tempDirForHeif: File? = null,
        knownMonochrome: Boolean = false,
    ): EncodedStaticImage? {
        if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) {
            return null
        }
        val opaque = knownOpaque || !bitmap.hasAlpha() || NativeAnimBridge.isBitmapOpaque(bitmap)
        return when (mode) {
            CodecMode.FAST_EHIMG_LZ4 -> {
                val fmt = NativeEhimgBridge.selectPixelFormat(opaque, knownMonochrome)
                val bytes = NativeEhimgBridge.encodeBitmapToBytes(bitmap, fmt)
                if (bytes != null && bytes.isNotEmpty()) {
                    EncodedStaticImage(bytes, NativeEhimgBridge.EXTENSION)
                } else if (opaque) {
                    encodeSimdJpeg(bitmap, DEFAULT_FAST_JPEG_QUALITY)
                        ?: encodeWebp(bitmap, method = 0)
                } else {
                    encodeWebp(bitmap, method = 0)
                }
            }
            CodecMode.LEGACY_WEBP_M2 -> encodeWebp(bitmap, method = 2)
            CodecMode.FAST_WEBP_M1 -> encodeWebp(bitmap, method = 1)
            CodecMode.FAST_WEBP_M0 -> encodeWebp(bitmap, method = 0)
            CodecMode.HARDWARE_HEIF -> {
                if (opaque && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    encodeHardwareHeic(bitmap, DEFAULT_HEIF_QUALITY, tempDirForHeif)
                        ?: encodeSimdJpeg(bitmap, DEFAULT_FAST_JPEG_QUALITY)
                        ?: encodeWebp(bitmap, method = 0)
                } else if (opaque) {
                    encodeSimdJpeg(bitmap, DEFAULT_FAST_JPEG_QUALITY)
                        ?: encodeWebp(bitmap, method = 0)
                } else {
                    encodeWebp(bitmap, method = 0)
                }
            }
            CodecMode.AUTO_FAST -> {
                if (opaque) {
                    encodeSimdJpeg(bitmap, DEFAULT_FAST_JPEG_QUALITY)
                        ?: encodeWebp(bitmap, method = 0)
                } else {
                    encodeWebp(bitmap, method = 0)
                }
            }
        }
    }

    internal fun encodeSimdJpeg(bitmap: Bitmap, quality: Int = DEFAULT_FAST_JPEG_QUALITY): EncodedStaticImage? {
        return try {
            val estCap = ((bitmap.width.toLong() * bitmap.height.toLong()) / 10L)
                .coerceIn(128L * 1024L, 2L * 1024L * 1024L)
                .toInt()
            val baos = ByteArrayOutputStream(estCap)
            if (bitmap.compress(Bitmap.CompressFormat.JPEG, quality.coerceIn(1, 100), baos) && baos.size() > 0) {
                EncodedStaticImage(baos.toByteArray(), "jpg")
            } else {
                null
            }
        } catch (_: OutOfMemoryError) {
            null
        } catch (_: Throwable) {
            null
        }
    }
    internal fun encodeWebp(
        bitmap: Bitmap,
        method: Int,
        quality: Int = DEFAULT_FAST_WEBP_QUALITY,
    ): EncodedStaticImage? {
        val bytes = StaticWebpFastEncoder.encode(
            bitmap = bitmap,
            quality = quality,
            method = method,
            threadLevel = StaticWebpFastEncoder.DEFAULT_TURBO_WEBP_THREADS,
        ) ?: return null
        return EncodedStaticImage(bytes, "webp")
    }

    @RequiresApi(Build.VERSION_CODES.P)
    internal fun encodeHardwareHeic(
        bitmap: Bitmap,
        quality: Int = DEFAULT_HEIF_QUALITY,
        tempDir: File? = null,
    ): EncodedStaticImage? {
        if (!NativeAnimBridge.isAvailable()) return null
        val encName = resolveHardwareHeicEncoderName() ?: return null
        val w = bitmap.width
        val h = bitmap.height
        // Hardware HEIC encoders require 2x2 YUV420 alignment and >= 512x512 single-frame bounds.
        if (w < 512 || h < 512 || w > 8192 || h > 8192 || (w and 1) != 0 || (h and 1) != 0) {
            return null
        }

        val tmpFile = try {
            File.createTempFile("eh_heif_", ".heic", tempDir)
        } catch (_: Throwable) {
            return null
        }

        var codec: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false
        try {
            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_IMAGE_ANDROID_HEIC, w, h).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
                setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ)
                setInteger(MediaFormat.KEY_QUALITY, quality.coerceIn(1, 100))
            }
            codec = MediaCodec.createByCodecName(encName)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()

            // Feed single full-resolution YUV420 frame via ARM64 NEON direct plane writer (zero EGL/Surface race).
            var queuedFrame = false
            var queuedEos = false
            val deadlineNs = System.nanoTime() + 5_000_000_000L
            while (!queuedFrame && System.nanoTime() < deadlineNs) {
                val inIdx = codec.dequeueInputBuffer(50_000L)
                if (inIdx >= 0) {
                    val img = codec.getInputImage(inIdx)
                    val ok = if (img != null && img.planes.size >= 3) {
                        try {
                            val yP = img.planes[0]
                            val uP = img.planes[1]
                            val vP = img.planes[2]
                            NativeAnimBridge.nativeRgbaBitmapToYuv420(
                                bitmap = bitmap,
                                encWidth = w,
                                encHeight = h,
                                yBuf = yP.buffer,
                                yRowStride = yP.rowStride,
                                yPixelStride = yP.pixelStride,
                                uBuf = uP.buffer,
                                uRowStride = uP.rowStride,
                                uPixelStride = uP.pixelStride,
                                vBuf = vP.buffer,
                                vRowStride = vP.rowStride,
                                vPixelStride = vP.pixelStride,
                            )
                        } finally {
                            img.close()
                        }
                    } else {
                        img?.close()
                        false
                    }
                    if (!ok) {
                        codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        return null
                    }
                    val approxBytes = w * h * 3 / 2
                    codec.queueInputBuffer(inIdx, 0, approxBytes, 0L, 0)
                    queuedFrame = true
                }
            }
            if (!queuedFrame) return null

            muxer = MediaMuxer(tmpFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_HEIF)
            var trackIndex = -1
            var sampleCount = 0
            val bufInfo = MediaCodec.BufferInfo()
            var eos = false

            while (!eos && System.nanoTime() < deadlineNs) {
                if (!queuedEos) {
                    val eosIdx = codec.dequeueInputBuffer(0L)
                    if (eosIdx >= 0) {
                        codec.queueInputBuffer(eosIdx, 0, 0, 1000L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        queuedEos = true
                    }
                }
                val outIdx = codec.dequeueOutputBuffer(bufInfo, 50_000L)
                when {
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        if (!muxerStarted) {
                            trackIndex = muxer.addTrack(codec.outputFormat)
                            muxer.start()
                            muxerStarted = true
                        }
                    }
                    outIdx >= 0 -> {
                        val outBuf = codec.getOutputBuffer(outIdx)
                        if (outBuf != null && bufInfo.size > 0 &&
                            (bufInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 &&
                            muxerStarted && trackIndex >= 0
                        ) {
                            outBuf.position(bufInfo.offset)
                            outBuf.limit(bufInfo.offset + bufInfo.size)
                            muxer.writeSampleData(trackIndex, outBuf, bufInfo)
                            sampleCount++
                        }
                        if ((bufInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            eos = true
                        }
                        codec.releaseOutputBuffer(outIdx, false)
                    }
                }
            }

            if (muxerStarted) {
                muxer.stop()
                muxerStarted = false
            }
            muxer.release()
            muxer = null

            if (!eos || sampleCount <= 0 || !tmpFile.isFile || tmpFile.length() <= 256L) {
                return null
            }
            return EncodedStaticImage(tmpFile.readBytes(), "heic")
        } catch (t: Throwable) {
            EnhanceLog.w("Hardware HEIF encode failed (${w}x$h); falling back to SIMD JPEG", t)
            return null
        } finally {
            try {
                if (muxerStarted) muxer?.stop()
            } catch (_: Throwable) {
            }
            try {
                muxer?.release()
            } catch (_: Throwable) {
            }
            try {
                codec?.stop()
            } catch (_: Throwable) {
            }
            try {
                codec?.release()
            } catch (_: Throwable) {
            }
            if (tmpFile.exists()) {
                try {
                    tmpFile.delete()
                } catch (_: Throwable) {
                }
            }
        }
    }

    @RequiresApi(Build.VERSION_CODES.P)
    private fun resolveHardwareHeicEncoderName(): String? {
        if (hardwareHeicChecked.get()) return hardwareHeicEncoderName
        var found: String? = null
        try {
            val list = MediaCodecList(MediaCodecList.REGULAR_CODECS)
            for (info in list.codecInfos) {
                if (!info.isEncoder) continue
                val supportsHeic = info.supportedTypes.any {
                    it.equals(MediaFormat.MIMETYPE_IMAGE_ANDROID_HEIC, ignoreCase = true)
                }
                if (!supportsHeic) continue
                val isHardware = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    info.isHardwareAccelerated
                } else {
                    !info.name.startsWith("OMX.google.", ignoreCase = true) &&
                        !info.name.startsWith("c2.android.", ignoreCase = true)
                }
                if (isHardware) {
                    found = info.name
                    break
                }
            }
        } catch (_: Throwable) {
            found = null
        }
        hardwareHeicEncoderName = found
        hardwareHeicChecked.set(true)
        return found
    }
}
