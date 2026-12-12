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
import android.graphics.Canvas
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.opengl.GLES30
import android.opengl.GLUtils
import android.os.Build
import android.os.SystemClock
import android.view.Surface
import androidx.core.graphics.createBitmap
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel

/**
 * ISO-BMFF `free` box trailer metadata appended to super-resolved `.mp4` outputs so logical
 * odd dimensions (e.g. `3x` SR), animation `loopCount`, `frameCount`, and exact `totalDurationMs`
 * round-trip losslessly while keeping 100% standard MP4 player compatibility.
 */
data class Mp4TrailerMeta(
    val logicalWidth: Int,
    val logicalHeight: Int,
    val loopCount: Int,
    val frameCount: Int,
    val totalDurationMs: Int,
)

object Mp4VideoCodec {
    const val TRAILER_BOX_BYTES = 36
    const val FTYP_JVM_BOX_BYTES = 24

    private val TRAILER_MAGIC = byteArrayOf(
        'E'.code.toByte(),
        'H'.code.toByte(),
        'M'.code.toByte(),
        'P'.code.toByte(),
        '4'.code.toByte(),
        'M'.code.toByte(),
        '1'.code.toByte(),
        0,
    )

    @JvmStatic
    @JvmOverloads
    fun isIsoMp4Header(bytes: ByteArray, length: Int = bytes.size): Boolean {
        val safeLen = length.coerceIn(0, bytes.size)
        if (safeLen < 12) return false
        val boxSize = readInt32Be(bytes, 0)
        val validSize = boxSize == 0 || boxSize == 1 || boxSize in 8..4096
        return validSize &&
            bytes[4] == 'f'.code.toByte() &&
            bytes[5] == 't'.code.toByte() &&
            bytes[6] == 'y'.code.toByte() &&
            bytes[7] == 'p'.code.toByte()
    }

    @JvmStatic
    @JvmOverloads
    fun isJvmMp4Payload(bytes: ByteArray, length: Int = bytes.size): Boolean {
        val safeLen = length.coerceIn(0, bytes.size)
        if (!isIsoMp4Header(bytes, safeLen)) return false
        val ftypSize = readInt32Be(bytes, 0)
        if (ftypSize < 16 || safeLen < ftypSize + 16) return false
        return bytes[ftypSize + 4] == 'e'.code.toByte() &&
            bytes[ftypSize + 5] == 'h'.code.toByte() &&
            bytes[ftypSize + 6] == 'j'.code.toByte() &&
            bytes[ftypSize + 7] == 'v'.code.toByte()
    }

    @JvmStatic
    fun extractJvmInnerAnimPayload(bytes: ByteArray): ByteArray? {
        if (!isJvmMp4Payload(bytes)) return null
        val ftypSize = readInt32Be(bytes, 0)
        val ehjvBoxSize = readInt32Be(bytes, ftypSize)
        if (ehjvBoxSize <= 8 || ftypSize.toLong() + ehjvBoxSize.toLong() > bytes.size.toLong()) {
            return null
        }
        val payloadStart = ftypSize + 8
        val payloadEnd = ftypSize + ehjvBoxSize
        return bytes.copyOfRange(payloadStart, payloadEnd)
    }

    @JvmStatic
    fun extractJvmInnerAnimPayload(fis: FileInputStream): ByteArray? {
        return try {
            val ch = fis.channel
            val total = ch.size()
            if (total < FTYP_JVM_BOX_BYTES + 32L || total > ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES.toLong()) {
                return null
            }
            val head = ByteArray(40)
            ch.position(0L)
            val n = ch.read(ByteBuffer.wrap(head))
            ch.position(0L)
            if (n < 32 || !isJvmMp4Payload(head, n)) {
                return null
            }
            val ftypSize = readInt32Be(head, 0)
            val ehjvBoxSize = readInt32Be(head, ftypSize)
            val payloadLen = ehjvBoxSize - 8
            if (payloadLen <= 24 || ftypSize.toLong() + ehjvBoxSize.toLong() > total) {
                return null
            }
            val out = ByteArray(payloadLen)
            val bb = ByteBuffer.wrap(out)
            var pos = ftypSize.toLong() + 8L
            while (bb.hasRemaining()) {
                val r = ch.read(bb, pos)
                if (r <= 0) break
                pos += r
            }
            ch.position(0L)
            if (bb.hasRemaining()) null else out
        } catch (_: Throwable) {
            try {
                fis.channel.position(0L)
            } catch (_: Throwable) {
            }
            null
        }
    }

    @JvmStatic
    fun buildTrailerBox(meta: Mp4TrailerMeta): ByteArray {
        val buf = ByteBuffer.allocate(TRAILER_BOX_BYTES).order(ByteOrder.BIG_ENDIAN)
        buf.putInt(TRAILER_BOX_BYTES)
        buf.put('f'.code.toByte())
        buf.put('r'.code.toByte())
        buf.put('e'.code.toByte())
        buf.put('e'.code.toByte())
        buf.put(TRAILER_MAGIC)
        buf.putInt(meta.logicalWidth)
        buf.putInt(meta.logicalHeight)
        buf.putInt(meta.loopCount.coerceAtLeast(0))
        buf.putInt(meta.frameCount.coerceAtLeast(1))
        buf.putInt(meta.totalDurationMs.coerceAtLeast(1))
        return buf.array()
    }

    @JvmStatic
    fun appendTrailerToFile(file: File, meta: Mp4TrailerMeta) {
        RandomAccessFile(file, "rw").use { raf ->
            raf.seek(raf.length())
            raf.write(buildTrailerBox(meta))
        }
    }

    @JvmStatic
    fun parseTrailerBox(tail36: ByteArray, offset: Int = 0): Mp4TrailerMeta? {
        if (offset < 0 || tail36.size - offset < TRAILER_BOX_BYTES) return null
        if (readInt32Be(tail36, offset) != TRAILER_BOX_BYTES) return null
        if (tail36[offset + 4] != 'f'.code.toByte() ||
            tail36[offset + 5] != 'r'.code.toByte() ||
            tail36[offset + 6] != 'e'.code.toByte() ||
            tail36[offset + 7] != 'e'.code.toByte()
        ) {
            return null
        }
        for (i in TRAILER_MAGIC.indices) {
            if (tail36[offset + 8 + i] != TRAILER_MAGIC[i]) {
                return null
            }
        }
        val w = readInt32Be(tail36, offset + 16)
        val h = readInt32Be(tail36, offset + 20)
        val loops = readInt32Be(tail36, offset + 24)
        val frames = readInt32Be(tail36, offset + 28)
        val durationMs = readInt32Be(tail36, offset + 32)
        if (w <= 0 || h <= 0 || frames < 1) return null
        return Mp4TrailerMeta(
            logicalWidth = w,
            logicalHeight = h,
            loopCount = loops.coerceAtLeast(0),
            frameCount = frames,
            totalDurationMs = durationMs.coerceAtLeast(1),
        )
    }

    @JvmStatic
    fun readTrailerMeta(bytes: ByteArray, length: Int = bytes.size): Mp4TrailerMeta? {
        val safeLen = length.coerceIn(0, bytes.size)
        if (safeLen < TRAILER_BOX_BYTES) return null
        return parseTrailerBox(bytes, safeLen - TRAILER_BOX_BYTES)
    }

    @JvmStatic
    fun readTrailerMeta(ch: FileChannel, totalSize: Long): Mp4TrailerMeta? {
        if (totalSize < TRAILER_BOX_BYTES + 12L) return null
        return try {
            val tail = ByteArray(TRAILER_BOX_BYTES)
            val bb = ByteBuffer.wrap(tail)
            var pos = totalSize - TRAILER_BOX_BYTES
            while (bb.hasRemaining()) {
                val n = ch.read(bb, pos)
                if (n <= 0) break
                pos += n
            }
            if (bb.hasRemaining()) null else parseTrailerBox(tail, 0)
        } catch (_: Throwable) {
            null
        }
    }

    @JvmStatic
    fun probeMp4CanvasSizeFromExtractor(fis: FileInputStream): IntArray? {
        var extractor: MediaExtractor? = null
        return try {
            extractor = MediaExtractor()
            extractor.setDataSource(fis.fd)
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/")) {
                    val w = if (fmt.containsKey("crop-left") && fmt.containsKey("crop-right")) {
                        fmt.getInteger("crop-right") - fmt.getInteger("crop-left") + 1
                    } else if (fmt.containsKey(MediaFormat.KEY_WIDTH)) {
                        fmt.getInteger(MediaFormat.KEY_WIDTH)
                    } else {
                        0
                    }
                    val h = if (fmt.containsKey("crop-top") && fmt.containsKey("crop-bottom")) {
                        fmt.getInteger("crop-bottom") - fmt.getInteger("crop-top") + 1
                    } else if (fmt.containsKey(MediaFormat.KEY_HEIGHT)) {
                        fmt.getInteger(MediaFormat.KEY_HEIGHT)
                    } else {
                        0
                    }
                    if (w > 0 && h > 0) {
                        return intArrayOf(w, h)
                    }
                }
            }
            null
        } catch (_: Throwable) {
            null
        } finally {
            try {
                extractor?.release()
            } catch (_: Throwable) {
            }
            try {
                fis.channel.position(0L)
            } catch (_: Throwable) {
            }
        }
    }

    internal fun readInt32Be(bytes: ByteArray, offset: Int): Int {
        return ((bytes[offset].toInt() and 0xFF) shl 24) or
            ((bytes[offset + 1].toInt() and 0xFF) shl 16) or
            ((bytes[offset + 2].toInt() and 0xFF) shl 8) or
            (bytes[offset + 3].toInt() and 0xFF)
    }

    @JvmStatic
    fun isHardwareCodec(info: MediaCodecInfo): Boolean {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            return info.isHardwareAccelerated
        }
        val lower = info.name.lowercase()
        return !lower.startsWith("omx.google.") &&
            !lower.startsWith("c2.android.") &&
            !lower.contains(".sw.") &&
            !lower.contains("ffmpeg")
    }
}

/**
 * Streaming `.mp4` video encoder for super-resolved (and optionally VFI-interpolated) animations.
 *
 * Prefers hardware H.265 / HEVC (`video/hevc`) with automatic fallback to hardware H.264 / AVC
 * (`video/avc`), feeding frames zero-copy via headless `EGL14` `MediaCodec.createInputSurface()`
 * (including zero-4K-Bitmap GPU optical-flow backward warping on GLES 3.0), compositing any
 * transparent pixels over solid white (`#FFFFFF`), and preserving exact VFR presentation timestamps.
 */
object Mp4AnimEncoder {

    @Volatile
    internal var forceJvmFallbackForTest: Boolean = false

    @JvmStatic
    @JvmOverloads
    fun open(
        width: Int,
        height: Int,
        loopCount: Int,
        estimatedFps: Float = 24f,
    ): NativeAnimBridge.AnimEncoderSession? {
        if (width <= 0 || height <= 0) return null
        if (!forceJvmFallbackForTest) {
            val tmpFile = try {
                File.createTempFile("eh_sr_mp4_mem_", ".mp4")
            } catch (_: Throwable) {
                null
            }
            if (tmpFile != null) {
                val hw = tryOpenHardwareSession(
                    outFile = tmpFile,
                    ownsTempFileForBytes = true,
                    logicalWidth = width,
                    logicalHeight = height,
                    loopCount = loopCount,
                    estimatedFps = estimatedFps,
                )
                if (hw != null) {
                    return hw
                }
                tmpFile.delete()
            }
        }
        return JvmMp4EncoderSession(width, height, loopCount, outFile = null)
    }

    @JvmStatic
    @JvmOverloads
    fun openToFile(
        outFile: File,
        width: Int,
        height: Int,
        loopCount: Int,
        estimatedFps: Float = 24f,
    ): NativeAnimBridge.AnimEncoderSession? {
        if (width <= 0 || height <= 0) return null
        outFile.parentFile?.mkdirs()
        if (!forceJvmFallbackForTest) {
            val hw = tryOpenHardwareSession(
                outFile = outFile,
                ownsTempFileForBytes = false,
                logicalWidth = width,
                logicalHeight = height,
                loopCount = loopCount,
                estimatedFps = estimatedFps,
            )
            if (hw != null) {
                return hw
            }
        }
        return JvmMp4EncoderSession(width, height, loopCount, outFile = outFile)
    }

    internal fun computeTargetBitrateBps(
        encWidth: Int,
        encHeight: Int,
        mime: String,
        estimatedFps: Float,
    ): Int {
        val effFps = estimatedFps.coerceIn(12f, 60f)
        val bpp = if (mime == MediaFormat.MIMETYPE_VIDEO_HEVC) 0.07f else 0.10f
        val raw = (encWidth.toLong() * encHeight.toLong() * effFps * bpp).toLong()
        val maxBps = if (mime == MediaFormat.MIMETYPE_VIDEO_HEVC) 32_000_000L else 40_000_000L
        return raw.coerceIn(2_000_000L, maxBps).toInt()
    }

    private fun tryOpenHardwareSession(
        outFile: File,
        ownsTempFileForBytes: Boolean,
        logicalWidth: Int,
        logicalHeight: Int,
        loopCount: Int,
        estimatedFps: Float,
    ): HardwareMp4EncoderSession? {
        val encW = (logicalWidth + 1) and 1.inv()
        val encH = (logicalHeight + 1) and 1.inv()
        if (encW <= 0 || encH <= 0) return null

        // Primary path: headless EGL14 + COLOR_FormatSurface (zero CPU YUV conversion + GPU VFI warp).
        openConfiguredCodec(encW, encH, estimatedFps, useSurfaceInput = true)?.let { (codec, mime) ->
            var inputSurface: Surface? = null
            var eglHelper: EglEncoderSurface? = null
            var muxer: MediaMuxer? = null
            try {
                inputSurface = codec.createInputSurface()
                eglHelper = EglEncoderSurface(inputSurface, logicalWidth, logicalHeight, encW, encH)
                codec.start()
                if (outFile.exists()) outFile.delete()
                muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                return HardwareMp4EncoderSession(
                    outFile = outFile,
                    ownsTempFileForBytes = ownsTempFileForBytes,
                    logicalWidth = logicalWidth,
                    logicalHeight = logicalHeight,
                    encWidth = encW,
                    encHeight = encH,
                    loopCount = loopCount,
                    mime = mime,
                    codec = codec,
                    muxer = muxer,
                    inputSurface = inputSurface,
                    eglSurface = eglHelper,
                )
            } catch (t: Throwable) {
                try {
                    muxer?.release()
                } catch (_: Throwable) {
                }
                try {
                    eglHelper?.close()
                } catch (_: Throwable) {
                }
                try {
                    inputSurface?.release()
                } catch (_: Throwable) {
                }
                try {
                    codec.release()
                } catch (_: Throwable) {
                }
                EnhanceLog.w("EGL surface MP4 encoder init failed (${encW}x$encH), trying YUV420 fallback: ${t.message}")
            }
        }

        // Secondary path: COLOR_FormatYUV420Flexible + Image planes.
        openConfiguredCodec(encW, encH, estimatedFps, useSurfaceInput = false)?.let { (codec, mime) ->
            var muxer: MediaMuxer? = null
            try {
                codec.start()
                if (outFile.exists()) outFile.delete()
                muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                return HardwareMp4EncoderSession(
                    outFile = outFile,
                    ownsTempFileForBytes = ownsTempFileForBytes,
                    logicalWidth = logicalWidth,
                    logicalHeight = logicalHeight,
                    encWidth = encW,
                    encHeight = encH,
                    loopCount = loopCount,
                    mime = mime,
                    codec = codec,
                    muxer = muxer,
                    inputSurface = null,
                    eglSurface = null,
                )
            } catch (_: Throwable) {
                try {
                    muxer?.release()
                } catch (_: Throwable) {
                }
                try {
                    codec.release()
                } catch (_: Throwable) {
                }
            }
        }

        return null
    }

    private data class CandidateEncoder(
        val name: String,
        val mime: String,
        val hardware: Boolean,
        val capabilities: MediaCodecInfo.CodecCapabilities,
    )

    private fun openConfiguredCodec(
        encW: Int,
        encH: Int,
        estimatedFps: Float,
        useSurfaceInput: Boolean,
    ): Pair<MediaCodec, String>? {
        val infos = try {
            MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
        } catch (_: Throwable) {
            return null
        }
        if (infos.isNullOrEmpty()) return null

        val wantedColor = if (useSurfaceInput) {
            MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface
        } else {
            MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
        }

        val candidates = ArrayList<CandidateEncoder>(4)
        for (mime in arrayOf(MediaFormat.MIMETYPE_VIDEO_HEVC, MediaFormat.MIMETYPE_VIDEO_AVC)) {
            if (!hasDecoderSupportingSize(infos, mime, encW, encH)) {
                continue
            }
            for (passHardwareOnly in booleanArrayOf(true, false)) {
                for (info in infos) {
                    if (!info.isEncoder) continue
                    val isHw = Mp4VideoCodec.isHardwareCodec(info)
                    if (isHw != passHardwareOnly) continue
                    val supportedTypes = try {
                        info.supportedTypes
                    } catch (_: Throwable) {
                        continue
                    }
                    if (supportedTypes.none { it.equals(mime, ignoreCase = true) }) continue
                    val caps = try {
                        info.getCapabilitiesForType(mime)
                    } catch (_: Throwable) {
                        continue
                    }
                    val vCaps = caps.videoCapabilities ?: continue
                    if (!vCaps.isSizeSupported(encW, encH)) continue
                    if (caps.colorFormats.none { it == wantedColor }) continue
                    candidates.add(CandidateEncoder(info.name, mime, isHw, caps))
                }
            }
        }

        val bitrateFps = estimatedFps.coerceIn(12f, 120f)
        for (cand in candidates) {
            val bitrate = computeTargetBitrateBps(encW, encH, cand.mime, bitrateFps)
            val maxSupportedFps = try {
                cand.capabilities.videoCapabilities
                    ?.getSupportedFrameRatesFor(encW, encH)
                    ?.upper
                    ?.toInt()
                    ?.coerceIn(12, 120)
            } catch (_: Throwable) {
                null
            }
            val cfgFrameRate = bitrateFps.toInt().coerceIn(12, maxSupportedFps ?: 60)
            for (includeOptionalKeys in booleanArrayOf(true, false)) {
                var codec: MediaCodec? = null
                try {
                    val format = MediaFormat.createVideoFormat(cand.mime, encW, encH).apply {
                        setInteger(MediaFormat.KEY_COLOR_FORMAT, wantedColor)
                        setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
                        setInteger(MediaFormat.KEY_FRAME_RATE, cfgFrameRate)
                        setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
                        val encCaps = cand.capabilities.encoderCapabilities
                        if (encCaps != null &&
                            encCaps.isBitrateModeSupported(MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR)
                        ) {
                            setInteger(
                                MediaFormat.KEY_BITRATE_MODE,
                                MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR,
                            )
                        }
                        if (includeOptionalKeys) {
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                                setInteger(MediaFormat.KEY_COLOR_STANDARD, MediaFormat.COLOR_STANDARD_BT709)
                                setInteger(MediaFormat.KEY_COLOR_RANGE, MediaFormat.COLOR_RANGE_LIMITED)
                                setInteger(MediaFormat.KEY_COLOR_TRANSFER, MediaFormat.COLOR_TRANSFER_SDR_VIDEO)
                            }
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                                setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
                            }
                        }
                    }
                    codec = MediaCodec.createByCodecName(cand.name)
                    codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                    return codec to cand.mime
                } catch (_: Throwable) {
                    try {
                        codec?.release()
                    } catch (_: Throwable) {
                    }
                }
            }
        }
        return null
    }

    private fun hasDecoderSupportingSize(
        infos: Array<MediaCodecInfo>,
        mime: String,
        encW: Int,
        encH: Int,
    ): Boolean {
        for (info in infos) {
            if (info.isEncoder) continue
            val types = try {
                info.supportedTypes
            } catch (_: Throwable) {
                continue
            }
            if (types.none { it.equals(mime, ignoreCase = true) }) continue
            val caps = try {
                info.getCapabilitiesForType(mime)
            } catch (_: Throwable) {
                continue
            }
            if (caps.videoCapabilities?.isSizeSupported(encW, encH) == true) {
                return true
            }
        }
        return false
    }
}

private class HardwareMp4EncoderSession(
    private val outFile: File,
    private val ownsTempFileForBytes: Boolean,
    private val logicalWidth: Int,
    private val logicalHeight: Int,
    private val encWidth: Int,
    private val encHeight: Int,
    private val loopCount: Int,
    private val mime: String,
    private var codec: MediaCodec?,
    private var muxer: MediaMuxer?,
    private var inputSurface: Surface?,
    private var eglSurface: EglEncoderSurface?,
) : NativeAnimBridge.AnimEncoderSession {

    private val bufferInfo = MediaCodec.BufferInfo()
    private var trackIndex = -1
    private var muxerStarted = false
    private var encodedFrameCount = 0
    private var lastInputPtsUs = -1L
    private var lastFrameTimestampMs = 0
    private var lastMuxedPtsUs = -1L
    private var finished = false
    private var closed = false
    private var statWorkerNs = 0L
    private var statWaitNs = 0L
    private var statRectPixels = 0L
    private var statCanvasPixels = 0L
    private var stagedForVfi = false
    private var cpuVfiScratchBitmap: Bitmap? = null

    override val supportsTwoPhaseAsyncStage3: Boolean
        get() = eglSurface != null

    override fun bindWorkerThread() {
        eglSurface?.bindCurrentPersistent()
    }

    override fun unbindWorkerThread() {
        eglSurface?.unbindCurrentPersistent()
    }

    override fun recordUpstreamWaitNs(waitNs: Long) {
        if (waitNs > 0L) {
            statWaitNs += waitNs
        }
    }

    private fun nextMonotonicPtsUs(timestampMs: Int): Long {
        val rawPtsUs = timestampMs.coerceAtLeast(0).toLong() * 1000L
        return if (lastInputPtsUs < 0L) rawPtsUs else maxOf(rawPtsUs, lastInputPtsUs + 1000L)
    }

    override fun stageFrameUploadOnly(
        curHighResBitmap: Bitmap,
        forVfiTransition: Boolean,
        dirtyX: Int,
        dirtyY: Int,
        dirtyW: Int,
        dirtyH: Int,
        slotIdx: Int,
        slotVersion: Long,
        sameBaseAsPrev: Boolean,
    ): Boolean {
        if (closed || finished || curHighResBitmap.isRecycled ||
            curHighResBitmap.width != logicalWidth || curHighResBitmap.height != logicalHeight
        ) {
            return false
        }
        val egl = eglSurface ?: return false
        val t0 = System.nanoTime()
        return try {
            val useVfiAlt = forVfiTransition && encodedFrameCount > 0 && egl.supportsGpuVfiWarp
            val uploadedPx = if (useVfiAlt) {
                egl.stageNextFrameInAltSlot(
                    curBitmap = curHighResBitmap,
                    slotIdx = slotIdx,
                    slotVersion = slotVersion,
                    sameBaseAsPrev = sameBaseAsPrev,
                    dirtyX = dirtyX,
                    dirtyY = dirtyY,
                    dirtyW = dirtyW,
                    dirtyH = dirtyH,
                )
            } else {
                egl.stagePassThroughUpload(
                    bitmap = curHighResBitmap,
                    slotIdx = slotIdx,
                    slotVersion = slotVersion,
                    sameBaseAsPrev = sameBaseAsPrev,
                    dirtyX = dirtyX,
                    dirtyY = dirtyY,
                    dirtyW = dirtyW,
                    dirtyH = dirtyH,
                )
            }
            if (uploadedPx < 0L) {
                return false
            }
            stagedForVfi = useVfiAlt
            statRectPixels += uploadedPx
            statCanvasPixels += logicalWidth.toLong() * logicalHeight.toLong()
            statWorkerNs += (System.nanoTime() - t0).coerceAtLeast(0L)
            true
        } catch (t: Throwable) {
            EnhanceLog.w("HardwareMp4EncoderSession.stageFrameUploadOnly failed: ${t.message}")
            false
        }
    }

    override fun commitStagedFrame(
        prevTimestampMs: Int,
        curTimestampMs: Int,
        subdivisions: Int,
        precomputedFields: List<VfiFlowMaskField?>?,
    ): Int {
        if (closed || finished) return -1
        val activeCodec = codec ?: return -1
        val egl = eglSurface ?: return -1
        val t0 = System.nanoTime()
        return try {
            val dt = curTimestampMs - prevTimestampMs
            if (stagedForVfi && subdivisions > 1 && dt >= 8 && encodedFrameCount > 0) {
                var emitted = 0
                for (step in 1 until subdivisions) {
                    val interpTsMs = prevTimestampMs + (dt * step) / subdivisions
                    val field = precomputedFields?.getOrNull(step - 1)
                    if (field != null && VfiGatePolicy.isFlowFieldSafe(field)) {
                        val interpPtsUs = nextMonotonicPtsUs(interpTsMs)
                        if (egl.renderInterpolatedFromStaged(field, interpPtsUs * 1000L)) {
                            lastInputPtsUs = interpPtsUs
                            lastFrameTimestampMs = interpTsMs.coerceAtLeast(0)
                            encodedFrameCount++
                            emitted++
                            drainEncoder(activeCodec, endOfStream = false)
                        }
                    }
                }
                val curPtsUs = nextMonotonicPtsUs(curTimestampMs)
                if (!egl.renderStagedAndPromote(curPtsUs * 1000L)) {
                    return -1
                }
                stagedForVfi = false
                lastInputPtsUs = curPtsUs
                lastFrameTimestampMs = curTimestampMs.coerceAtLeast(0)
                encodedFrameCount++
                emitted++
                drainEncoder(activeCodec, endOfStream = false)
                statWorkerNs += (System.nanoTime() - t0).coerceAtLeast(0L)
                emitted
            } else {
                if (stagedForVfi) {
                    val curPtsUs = nextMonotonicPtsUs(curTimestampMs)
                    if (!egl.renderStagedAndPromote(curPtsUs * 1000L)) {
                        return -1
                    }
                    stagedForVfi = false
                    lastInputPtsUs = curPtsUs
                } else {
                    val ptsUs = nextMonotonicPtsUs(curTimestampMs)
                    if (!egl.drawStagedPassThrough(ptsUs * 1000L)) {
                        return -1
                    }
                    lastInputPtsUs = ptsUs
                }
                lastFrameTimestampMs = curTimestampMs.coerceAtLeast(0)
                encodedFrameCount++
                drainEncoder(activeCodec, endOfStream = false)
                statWorkerNs += (System.nanoTime() - t0).coerceAtLeast(0L)
                1
            }
        } catch (t: Throwable) {
            EnhanceLog.w("HardwareMp4EncoderSession.commitStagedFrame failed: ${t.message}")
            -1
        }
    }

    override fun addFrame(
        frameBitmap: Bitmap,
        timestampMs: Int,
        quality: Int,
        dirtyX: Int,
        dirtyY: Int,
        dirtyW: Int,
        dirtyH: Int,
    ): Boolean {
        val inferredSameBase = encodedFrameCount > 0 &&
            (dirtyX > 0 || dirtyY > 0 || dirtyW < frameBitmap.width || dirtyH < frameBitmap.height)
        return addFrameWithSlotMeta(
            frameBitmap = frameBitmap,
            timestampMs = timestampMs,
            quality = quality,
            dirtyX = dirtyX,
            dirtyY = dirtyY,
            dirtyW = dirtyW,
            dirtyH = dirtyH,
            slotIdx = -1,
            slotVersion = 0L,
            sameBaseAsPrev = inferredSameBase,
        )
    }

    override fun addFrameWithSlotMeta(
        frameBitmap: Bitmap,
        timestampMs: Int,
        quality: Int,
        dirtyX: Int,
        dirtyY: Int,
        dirtyW: Int,
        dirtyH: Int,
        slotIdx: Int,
        slotVersion: Long,
        sameBaseAsPrev: Boolean,
    ): Boolean {
        if (closed || finished || frameBitmap.isRecycled ||
            frameBitmap.width != logicalWidth || frameBitmap.height != logicalHeight
        ) {
            return false
        }
        val activeCodec = codec ?: return false
        if (eglSurface != null) {
            if (!stageFrameUploadOnly(
                    curHighResBitmap = frameBitmap,
                    forVfiTransition = false,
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
            return commitStagedFrame(0, timestampMs, 1, null) > 0
        }

        val t0 = System.nanoTime()
        return try {
            val ptsUs = nextMonotonicPtsUs(timestampMs)
            if (!queueYuv420InputFrame(activeCodec, frameBitmap, ptsUs)) {
                return false
            }
            val framePixels = logicalWidth.toLong() * logicalHeight.toLong()
            statRectPixels += framePixels
            statCanvasPixels += framePixels
            lastInputPtsUs = ptsUs
            lastFrameTimestampMs = timestampMs.coerceAtLeast(0)
            encodedFrameCount++
            drainEncoder(activeCodec, endOfStream = false)
            statWorkerNs += (System.nanoTime() - t0).coerceAtLeast(0L)
            true
        } catch (t: Throwable) {
            EnhanceLog.w("HardwareMp4EncoderSession.addFrame failed ($mime ${encWidth}x$encHeight): ${t.message}")
            false
        }
    }

    override fun addFrameWithVfiTransition(
        prevHighResFallback: Bitmap?,
        curHighResBitmap: Bitmap,
        prevTimestampMs: Int,
        curTimestampMs: Int,
        subdivisions: Int,
        flowEstimator: (timestep: Float) -> VfiFlowMaskField?,
        quality: Int,
        dirtyX: Int,
        dirtyY: Int,
        dirtyW: Int,
        dirtyH: Int,
        slotIdx: Int,
        slotVersion: Long,
        sameBaseAsPrev: Boolean,
    ): Int {
        val dt = curTimestampMs - prevTimestampMs
        if (subdivisions <= 1 || dt < 8 || encodedFrameCount <= 0) {
            return if (addFrameWithSlotMeta(
                    frameBitmap = curHighResBitmap,
                    timestampMs = curTimestampMs,
                    quality = quality,
                    dirtyX = dirtyX,
                    dirtyY = dirtyY,
                    dirtyW = dirtyW,
                    dirtyH = dirtyH,
                    slotIdx = slotIdx,
                    slotVersion = slotVersion,
                    sameBaseAsPrev = sameBaseAsPrev,
                )
            ) {
                1
            } else {
                -1
            }
        }
        if (closed || finished || curHighResBitmap.isRecycled ||
            curHighResBitmap.width != logicalWidth || curHighResBitmap.height != logicalHeight
        ) {
            return -1
        }
        val activeCodec = codec ?: return -1
        val egl = eglSurface
        if (egl != null && egl.supportsGpuVfiWarp) {
            val t0 = System.nanoTime()
            return try {
                val uploadedPx = egl.stageNextFrameInAltSlot(
                    curBitmap = curHighResBitmap,
                    slotIdx = slotIdx,
                    slotVersion = slotVersion,
                    sameBaseAsPrev = sameBaseAsPrev,
                    dirtyX = dirtyX,
                    dirtyY = dirtyY,
                    dirtyW = dirtyW,
                    dirtyH = dirtyH,
                )
                if (uploadedPx < 0L) {
                    return if (addFrameWithSlotMeta(
                            frameBitmap = curHighResBitmap,
                            timestampMs = curTimestampMs,
                            quality = quality,
                            dirtyX = dirtyX,
                            dirtyY = dirtyY,
                            dirtyW = dirtyW,
                            dirtyH = dirtyH,
                            slotIdx = slotIdx,
                            slotVersion = slotVersion,
                            sameBaseAsPrev = sameBaseAsPrev,
                        )
                    ) {
                        1
                    } else {
                        -1
                    }
                }
                statRectPixels += uploadedPx
                statCanvasPixels += logicalWidth.toLong() * logicalHeight.toLong()
                var emitted = 0
                for (step in 1 until subdivisions) {
                    val t = step.toFloat() / subdivisions.toFloat()
                    val interpTsMs = prevTimestampMs + (dt * step) / subdivisions
                    val field = flowEstimator(t)
                    if (field != null && VfiGatePolicy.isFlowFieldSafe(field)) {
                        val interpPtsUs = nextMonotonicPtsUs(interpTsMs)
                        if (egl.renderInterpolatedFromStaged(field, interpPtsUs * 1000L)) {
                            lastInputPtsUs = interpPtsUs
                            lastFrameTimestampMs = interpTsMs.coerceAtLeast(0)
                            encodedFrameCount++
                            emitted++
                            drainEncoder(activeCodec, endOfStream = false)
                        }
                    }
                }
                val curPtsUs = nextMonotonicPtsUs(curTimestampMs)
                if (!egl.renderStagedAndPromote(curPtsUs * 1000L)) {
                    return -1
                }
                lastInputPtsUs = curPtsUs
                lastFrameTimestampMs = curTimestampMs.coerceAtLeast(0)
                encodedFrameCount++
                emitted++
                drainEncoder(activeCodec, endOfStream = false)
                statWorkerNs += (System.nanoTime() - t0).coerceAtLeast(0L)
                emitted
            } catch (t: Throwable) {
                EnhanceLog.w("GPU VFI transition failed, emitting current frame directly: ${t.message}")
                if (addFrameWithSlotMeta(
                        frameBitmap = curHighResBitmap,
                        timestampMs = curTimestampMs,
                        quality = quality,
                        dirtyX = dirtyX,
                        dirtyY = dirtyY,
                        dirtyW = dirtyW,
                        dirtyH = dirtyH,
                        slotIdx = slotIdx,
                        slotVersion = slotVersion,
                        sameBaseAsPrev = sameBaseAsPrev,
                    )
                ) {
                    1
                } else {
                    -1
                }
            }
        }

        // ByteBuffer / GLES2 fallback path using C++ NEON bilinear warp if prevHighResFallback is available.
        if (prevHighResFallback != null && !prevHighResFallback.isRecycled &&
            prevHighResFallback !== curHighResBitmap &&
            prevHighResFallback.width == logicalWidth && prevHighResFallback.height == logicalHeight
        ) {
            var emitted = 0
            for (step in 1 until subdivisions) {
                val t = step.toFloat() / subdivisions.toFloat()
                val interpTsMs = prevTimestampMs + (dt * step) / subdivisions
                val field = flowEstimator(t)
                if (field != null && VfiGatePolicy.isFlowFieldSafe(field)) {
                    val scratch = obtainCpuVfiScratch()
                    if (scratch != null && RifeVfiEngine.warpBlendBitmaps(prevHighResFallback, curHighResBitmap, field, scratch)) {
                        if (addFrame(scratch, interpTsMs, quality)) {
                            emitted++
                        }
                    }
                }
            }
            if (!addFrame(curHighResBitmap, curTimestampMs, quality)) {
                return -1
            }
            return emitted + 1
        }

        return if (addFrame(curHighResBitmap, curTimestampMs, quality)) 1 else -1
    }

    override fun addLoopBridgeVfiFrames(
        lastHighResFallback: Bitmap?,
        firstHighResBitmap: Bitmap,
        lastTimestampMs: Int,
        endTimestampMs: Int,
        subdivisions: Int,
        flowEstimator: (timestep: Float) -> VfiFlowMaskField?,
        quality: Int,
    ): Int {
        val dt = endTimestampMs - lastTimestampMs
        if (subdivisions <= 1 || dt < 8 || encodedFrameCount < 2 || closed || finished ||
            firstHighResBitmap.isRecycled ||
            firstHighResBitmap.width != logicalWidth || firstHighResBitmap.height != logicalHeight
        ) {
            return 0
        }
        val activeCodec = codec ?: return 0
        val egl = eglSurface
        if (egl != null && egl.supportsGpuVfiWarp) {
            val t0 = System.nanoTime()
            return try {
                val uploadedPx = egl.stageNextFrameInAltSlot(
                    curBitmap = firstHighResBitmap,
                    slotIdx = -1,
                    slotVersion = 0L,
                    sameBaseAsPrev = false,
                    dirtyX = 0,
                    dirtyY = 0,
                    dirtyW = logicalWidth,
                    dirtyH = logicalHeight,
                )
                if (uploadedPx < 0L) {
                    return 0
                }
                var emitted = 0
                for (step in 1 until subdivisions) {
                    val t = step.toFloat() / subdivisions.toFloat()
                    val interpTsMs = lastTimestampMs + (dt * step) / subdivisions
                    val field = flowEstimator(t)
                    if (field != null && VfiGatePolicy.isFlowFieldSafe(field)) {
                        val interpPtsUs = nextMonotonicPtsUs(interpTsMs)
                        if (egl.renderInterpolatedFromStaged(field, interpPtsUs * 1000L)) {
                            lastInputPtsUs = interpPtsUs
                            lastFrameTimestampMs = interpTsMs.coerceAtLeast(0)
                            encodedFrameCount++
                            emitted++
                            drainEncoder(activeCodec, endOfStream = false)
                        }
                    }
                }
                statWorkerNs += (System.nanoTime() - t0).coerceAtLeast(0L)
                emitted
            } catch (_: Throwable) {
                0
            }
        }

        if (lastHighResFallback != null && !lastHighResFallback.isRecycled &&
            lastHighResFallback !== firstHighResBitmap &&
            lastHighResFallback.width == logicalWidth && lastHighResFallback.height == logicalHeight
        ) {
            var emitted = 0
            for (step in 1 until subdivisions) {
                val t = step.toFloat() / subdivisions.toFloat()
                val interpTsMs = lastTimestampMs + (dt * step) / subdivisions
                val field = flowEstimator(t)
                if (field != null && VfiGatePolicy.isFlowFieldSafe(field)) {
                    val scratch = obtainCpuVfiScratch()
                    if (scratch != null && RifeVfiEngine.warpBlendBitmaps(lastHighResFallback, firstHighResBitmap, field, scratch)) {
                        if (addFrame(scratch, interpTsMs, quality)) {
                            emitted++
                        }
                    }
                }
            }
            return emitted
        }
        return 0
    }

    private fun obtainCpuVfiScratch(): Bitmap? {
        val existing = cpuVfiScratchBitmap
        if (existing != null && !existing.isRecycled) return existing
        return try {
            createBitmap(logicalWidth, logicalHeight, Bitmap.Config.ARGB_8888).also {
                cpuVfiScratchBitmap = it
            }
        } catch (_: OutOfMemoryError) {
            null
        }
    }

    override fun finish(endTimestampMs: Int): ByteArray? {
        if (!ownsTempFileForBytes) return null
        val len = finishToFile(endTimestampMs)
        if (len <= 0L || len > Int.MAX_VALUE.toLong() || !outFile.isFile) {
            return null
        }
        return try {
            outFile.readBytes()
        } catch (_: Throwable) {
            null
        } finally {
            outFile.delete()
        }
    }

    override fun finishToFile(endTimestampMs: Int): Long {
        if (closed || finished || encodedFrameCount < 2) {
            return -1L
        }
        val activeCodec = codec ?: return -1L
        val activeMuxer = muxer ?: return -1L
        finished = true
        val t0 = SystemClock.elapsedRealtimeNanos()
        return try {
            val safeEndMs = maxOf(endTimestampMs, lastFrameTimestampMs + 10)
            val finalHoldMs = safeEndMs - lastFrameTimestampMs
            val egl = eglSurface
            if (egl != null && finalHoldMs >= 60) {
                val holdPtsUs = maxOf((safeEndMs - 8).toLong() * 1000L, lastInputPtsUs + 1000L)
                if (egl.renderFrame(null, holdPtsUs * 1000L, uploadNewBitmap = false)) {
                    lastInputPtsUs = holdPtsUs
                    drainEncoder(activeCodec, endOfStream = false)
                }
            }

            if (egl != null) {
                activeCodec.signalEndOfInputStream()
            } else {
                queueYuv420Eos(activeCodec)
            }
            drainEncoder(activeCodec, endOfStream = true)
            if (!muxerStarted) {
                return -1L
            }

            try {
                activeMuxer.stop()
            } finally {
                muxer = null
                try {
                    activeMuxer.release()
                } catch (_: Throwable) {
                }
            }
            releaseCodecResources()

            Mp4VideoCodec.appendTrailerToFile(
                outFile,
                Mp4TrailerMeta(
                    logicalWidth = logicalWidth,
                    logicalHeight = logicalHeight,
                    loopCount = loopCount,
                    frameCount = encodedFrameCount,
                    totalDurationMs = safeEndMs,
                ),
            )
            statWorkerNs += (SystemClock.elapsedRealtimeNanos() - t0).coerceAtLeast(0L)
            outFile.length()
        } catch (t: Throwable) {
            EnhanceLog.w("HardwareMp4EncoderSession.finishToFile failed ($mime): ${t.message}")
            -1L
        } finally {
            releaseAll()
        }
    }

    override fun stats(): NativeAnimBridge.EncoderStats {
        val fallbackCanvas = logicalWidth.toLong() * logicalHeight.toLong() * encodedFrameCount.toLong()
        val cPx = if (statCanvasPixels > 0L) statCanvasPixels else fallbackCanvas
        val rPx = if (statCanvasPixels > 0L) statRectPixels else fallbackCanvas
        return NativeAnimBridge.EncoderStats(
            encodeWorkerMs = statWorkerNs / 1_000_000L,
            encodeWaitMs = statWaitNs / 1_000_000L,
            rectPixels = rPx,
            canvasPixels = cPx,
        )
    }

    override fun close() {
        closed = true
        releaseAll()
        if (ownsTempFileForBytes && outFile.exists()) {
            outFile.delete()
        }
    }

    private fun releaseCodecResources() {
        cpuVfiScratchBitmap?.let {
            if (!it.isRecycled) it.recycle()
        }
        cpuVfiScratchBitmap = null

        try {
            eglSurface?.close()
        } catch (_: Throwable) {
        }
        eglSurface = null

        try {
            inputSurface?.release()
        } catch (_: Throwable) {
        }
        inputSurface = null

        val c = codec
        codec = null
        if (c != null) {
            try {
                c.stop()
            } catch (_: Throwable) {
            }
            try {
                c.release()
            } catch (_: Throwable) {
            }
        }
    }

    private fun releaseAll() {
        releaseCodecResources()
        val m = muxer
        muxer = null
        if (m != null) {
            if (muxerStarted) {
                try {
                    m.stop()
                } catch (_: Throwable) {
                }
            }
            try {
                m.release()
            } catch (_: Throwable) {
            }
        }
    }

    private fun queueYuv420InputFrame(activeCodec: MediaCodec, bitmap: Bitmap, ptsUs: Long): Boolean {
        var attempts = 0
        while (attempts < 200) {
            val inIdx = activeCodec.dequeueInputBuffer(10_000L)
            if (inIdx >= 0) {
                val img = activeCodec.getInputImage(inIdx)
                if (img != null && img.planes.size >= 3) {
                    val yPlane = img.planes[0]
                    val uPlane = img.planes[1]
                    val vPlane = img.planes[2]
                    val converted = if (NativeAnimBridge.isAvailable()) {
                        NativeAnimBridge.nativeRgbaBitmapToYuv420(
                            bitmap = bitmap,
                            encWidth = encWidth,
                            encHeight = encHeight,
                            yBuf = yPlane.buffer,
                            yRowStride = yPlane.rowStride,
                            yPixelStride = yPlane.pixelStride,
                            uBuf = uPlane.buffer,
                            uRowStride = uPlane.rowStride,
                            uPixelStride = uPlane.pixelStride,
                            vBuf = vPlane.buffer,
                            vRowStride = vPlane.rowStride,
                            vPixelStride = vPlane.pixelStride,
                        )
                    } else {
                        writeBitmapToYuv420PlanesJvm(bitmap, encWidth, encHeight, yPlane, uPlane, vPlane)
                    }
                    img.close()
                    if (!converted) {
                        activeCodec.queueInputBuffer(inIdx, 0, 0, ptsUs, 0)
                        return false
                    }
                    val approxBytes = encWidth * encHeight * 3 / 2
                    activeCodec.queueInputBuffer(inIdx, 0, approxBytes, ptsUs, 0)
                    return true
                }
                img?.close()
                return false
            }
            drainEncoder(activeCodec, endOfStream = false)
            attempts++
        }
        return false
    }

    private fun queueYuv420Eos(activeCodec: MediaCodec) {
        var attempts = 0
        while (attempts < 200) {
            val inIdx = activeCodec.dequeueInputBuffer(10_000L)
            if (inIdx >= 0) {
                val eosPts = maxOf(0L, lastInputPtsUs + 1000L)
                activeCodec.queueInputBuffer(inIdx, 0, 0, eosPts, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                return
            }
            drainEncoder(activeCodec, endOfStream = false)
            attempts++
        }
    }

    private fun drainEncoder(activeCodec: MediaCodec, endOfStream: Boolean) {
        val activeMuxer = muxer ?: return
        var emptySpins = 0
        val maxEmptySpins = if (endOfStream) 500 else 0
        while (true) {
            val timeoutUs = if (endOfStream) 10_000L else 0L
            val outIdx = activeCodec.dequeueOutputBuffer(bufferInfo, timeoutUs)
            when {
                outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    if (!endOfStream || ++emptySpins > maxEmptySpins) {
                        break
                    }
                }

                outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    if (!muxerStarted) {
                        trackIndex = activeMuxer.addTrack(activeCodec.outputFormat)
                        activeMuxer.start()
                        muxerStarted = true
                    }
                }

                outIdx >= 0 -> {
                    emptySpins = 0
                    val outBuf = activeCodec.getOutputBuffer(outIdx)
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                        bufferInfo.size = 0
                    }
                    if (outBuf != null && bufferInfo.size > 0 && muxerStarted) {
                        if (bufferInfo.presentationTimeUs <= lastMuxedPtsUs) {
                            bufferInfo.presentationTimeUs = lastMuxedPtsUs + 1L
                        }
                        lastMuxedPtsUs = bufferInfo.presentationTimeUs
                        outBuf.position(bufferInfo.offset)
                        outBuf.limit(bufferInfo.offset + bufferInfo.size)
                        activeMuxer.writeSampleData(trackIndex, outBuf, bufferInfo)
                    }
                    val sawEos = (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                    activeCodec.releaseOutputBuffer(outIdx, false)
                    if (sawEos) {
                        break
                    }
                }
            }
        }
    }

    private fun writeBitmapToYuv420PlanesJvm(
        bmp: Bitmap,
        encW: Int,
        encH: Int,
        yPlane: android.media.Image.Plane,
        uPlane: android.media.Image.Plane,
        vPlane: android.media.Image.Plane,
    ): Boolean {
        return try {
            val srcW = bmp.width
            val srcH = bmp.height
            val row0 = IntArray(srcW)
            val row1 = IntArray(srcW)
            val yBuf = yPlane.buffer
            val uBuf = uPlane.buffer
            val vBuf = vPlane.buffer
            val yRowStride = yPlane.rowStride
            val yPixStride = yPlane.pixelStride
            val uRowStride = uPlane.rowStride
            val uPixStride = uPlane.pixelStride
            val vRowStride = vPlane.rowStride
            val vPixStride = vPlane.pixelStride

            for (cy in 0 until encH / 2) {
                val y0 = cy * 2
                val y1 = y0 + 1
                bmp.getPixels(row0, 0, srcW, 0, minOf(y0, srcH - 1), srcW, 1)
                bmp.getPixels(row1, 0, srcW, 0, minOf(y1, srcH - 1), srcW, 1)
                for (cx in 0 until encW / 2) {
                    val x0 = cx * 2
                    val x1 = x0 + 1
                    val c00 = JvmAnimCodec.compositeArgbOverWhite(row0[minOf(x0, srcW - 1)])
                    val c10 = JvmAnimCodec.compositeArgbOverWhite(row0[minOf(x1, srcW - 1)])
                    val c01 = JvmAnimCodec.compositeArgbOverWhite(row1[minOf(x0, srcW - 1)])
                    val c11 = JvmAnimCodec.compositeArgbOverWhite(row1[minOf(x1, srcW - 1)])

                    val r00 = (c00 ushr 16) and 0xFF
                    val g00 = (c00 ushr 8) and 0xFF
                    val b00 = c00 and 0xFF
                    val r10 = (c10 ushr 16) and 0xFF
                    val g10 = (c10 ushr 8) and 0xFF
                    val b10 = c10 and 0xFF
                    val r01 = (c01 ushr 16) and 0xFF
                    val g01 = (c01 ushr 8) and 0xFF
                    val b01 = c01 and 0xFF
                    val r11 = (c11 ushr 16) and 0xFF
                    val g11 = (c11 ushr 8) and 0xFF
                    val b11 = c11 and 0xFF

                    yBuf.put(y0 * yRowStride + x0 * yPixStride, (((47 * r00 + 157 * g00 + 16 * b00 + 128) shr 8) + 16).coerceIn(16, 235).toByte())
                    yBuf.put(y0 * yRowStride + x1 * yPixStride, (((47 * r10 + 157 * g10 + 16 * b10 + 128) shr 8) + 16).coerceIn(16, 235).toByte())
                    yBuf.put(y1 * yRowStride + x0 * yPixStride, (((47 * r01 + 157 * g01 + 16 * b01 + 128) shr 8) + 16).coerceIn(16, 235).toByte())
                    yBuf.put(y1 * yRowStride + x1 * yPixStride, (((47 * r11 + 157 * g11 + 16 * b11 + 128) shr 8) + 16).coerceIn(16, 235).toByte())

                    val rAvg = (r00 + r10 + r01 + r11 + 2) shr 2
                    val gAvg = (g00 + g10 + g01 + g11 + 2) shr 2
                    val bAvg = (b00 + b10 + b01 + b11 + 2) shr 2
                    uBuf.put(cy * uRowStride + cx * uPixStride, (((-26 * rAvg - 87 * gAvg + 112 * bAvg + 128) shr 8) + 128).coerceIn(16, 240).toByte())
                    vBuf.put(cy * vRowStride + cx * vPixStride, (((112 * rAvg - 102 * gAvg - 10 * bAvg + 128) shr 8) + 128).coerceIn(16, 240).toByte())
                }
            }
            true
        } catch (_: Throwable) {
            false
        }
    }
}

/**
 * Isolated headless EGL14 surface renderer supporting both zero-copy pass-through encoding and
 * zero-4K-Bitmap OpenGL ES 3.0 `GL_RGBA16F` optical-flow high-resolution backward warping.
 */
private class EglEncoderSurface(
    outputSurface: Surface,
    private val logicalWidth: Int,
    private val logicalHeight: Int,
    private val encWidth: Int,
    private val encHeight: Int,
) : Closeable {

    private var eglDisplay: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var eglContext: EGLContext = EGL14.EGL_NO_CONTEXT
    private var eglSurface: EGLSurface = EGL14.EGL_NO_SURFACE
    private var isGles3 = false

    private var passProgram = 0
    private var aPassPosLoc = -1
    private var aPassTexLoc = -1
    private var uPassSamplerLoc = -1

    private var warpProgram = 0
    private var aWarpPosLoc = -1
    private var aWarpTexLoc = -1
    private var uWarpTex0Loc = -1
    private var uWarpTex1Loc = -1
    private var uWarpFlowLoc = -1
    private var uWarpMaskLoc = -1

    // Dual ping-pong high-res frame textures: texIds[prevSlot] holds H_{k-1}, texIds[1-prevSlot] holds H_k.
    private val frameTexIds = IntArray(2)
    private val frameTexAllocated = BooleanArray(2)
    private var prevSlot = 0
    private var hasPrevFrame = false
    private var stagedSlot = -1
    private var prevRefSlotIdx = -1
    private var prevRefSlotVersion = -1L

    // Tracks the bounding box of in-place dirty updates applied to prevSlot that altSlot (1-prevSlot) has not yet received.
    private var readFboId = 0
    private var altNeedsFullCopy = true
    private var altDirtyX0 = logicalWidth
    private var altDirtyY0 = logicalHeight
    private var altDirtyX1 = 0
    private var altDirtyY1 = 0

    private var pendingPromoteSlotIdx = -1
    private var pendingPromoteSlotVersion = -1L
    private var pendingPromoteFull = true
    private var pendingPromoteX0 = 0
    private var pendingPromoteY0 = 0
    private var pendingPromoteX1 = logicalWidth
    private var pendingPromoteY1 = logicalHeight

    private var persistentBoundThread: Thread? = null

    private var flowTexId = 0
    private var maskTexId = 0
    private var allocatedFlowNetSize = 0

    private val vertexBuf: FloatBuffer

    val supportsGpuVfiWarp: Boolean
        get() = isGles3 && warpProgram != 0

    init {
        val uMax = encWidth.toFloat() / logicalWidth.toFloat()
        val vMax = encHeight.toFloat() / logicalHeight.toFloat()
        val quad = floatArrayOf(
            -1.0f, -1.0f, 0.0f, vMax,
            1.0f, -1.0f, uMax, vMax,
            -1.0f, 1.0f, 0.0f, 0.0f,
            1.0f, 1.0f, uMax, 0.0f,
        )
        vertexBuf = ByteBuffer.allocateDirect(quad.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .apply {
                put(quad)
                position(0)
            }

        try {
        eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        check(eglDisplay != EGL14.EGL_NO_DISPLAY) { "eglGetDisplay failed" }
        val version = IntArray(2)
        check(EGL14.eglInitialize(eglDisplay, version, 0, version, 1)) { "eglInitialize failed" }

        // Prefer OpenGL ES 3.0 so hardware GL_RGBA16F bilinear filtering is available for VFI flow fields.
        var chosenConfig: EGLConfig? = null
        val configs = arrayOfNulls<EGLConfig>(1)
        val numConfigs = IntArray(1)

        val es3Attribs = intArrayOf(
            EGL14.EGL_RED_SIZE, 8,
            EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
            EGL_RECORDABLE_ANDROID, 1,
            EGL14.EGL_NONE,
        )
        if (EGL14.eglChooseConfig(eglDisplay, es3Attribs, 0, configs, 0, 1, numConfigs, 0) &&
            numConfigs[0] > 0 && configs[0] != null
        ) {
            val es3Ctx = EGL14.eglCreateContext(
                eglDisplay,
                configs[0],
                EGL14.EGL_NO_CONTEXT,
                intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE),
                0,
            )
            if (es3Ctx != null && es3Ctx != EGL14.EGL_NO_CONTEXT) {
                chosenConfig = configs[0]
                eglContext = es3Ctx
                isGles3 = true
            }
        }

        if (eglContext == EGL14.EGL_NO_CONTEXT) {
            val es2Attribs = intArrayOf(
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL_RECORDABLE_ANDROID, 1,
                EGL14.EGL_NONE,
            )
            check(
                EGL14.eglChooseConfig(eglDisplay, es2Attribs, 0, configs, 0, 1, numConfigs, 0) &&
                    numConfigs[0] > 0 && configs[0] != null,
            ) { "eglChooseConfig failed" }
            chosenConfig = configs[0]
            eglContext = EGL14.eglCreateContext(
                eglDisplay,
                chosenConfig,
                EGL14.EGL_NO_CONTEXT,
                intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE),
                0,
            )
            check(eglContext != null && eglContext != EGL14.EGL_NO_CONTEXT) { "eglCreateContext failed" }
        }

        eglSurface = EGL14.eglCreateWindowSurface(
            eglDisplay,
            chosenConfig,
            outputSurface,
            intArrayOf(EGL14.EGL_NONE),
            0,
        )
        check(eglSurface != null && eglSurface != EGL14.EGL_NO_SURFACE) { "eglCreateWindowSurface failed" }

        withEglCurrent {
            passProgram = linkProgram(VERTEX_SHADER, FRAGMENT_SHADER_WHITE_MATTE)
            aPassPosLoc = GLES20.glGetAttribLocation(passProgram, "aPosition")
            aPassTexLoc = GLES20.glGetAttribLocation(passProgram, "aTexCoord")
            uPassSamplerLoc = GLES20.glGetUniformLocation(passProgram, "uTex")

            GLES20.glGenTextures(2, frameTexIds, 0)
            for (id in frameTexIds) {
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
            }
            val fbos = IntArray(1)
            GLES20.glGenFramebuffers(1, fbos, 0)
            readFboId = fbos[0]

            if (isGles3) {
                try {
                    warpProgram = linkProgram(VERTEX_SHADER, FRAGMENT_SHADER_VFI_WARP)
                    aWarpPosLoc = GLES20.glGetAttribLocation(warpProgram, "aPosition")
                    aWarpTexLoc = GLES20.glGetAttribLocation(warpProgram, "aTexCoord")
                    uWarpTex0Loc = GLES20.glGetUniformLocation(warpProgram, "uTex0")
                    uWarpTex1Loc = GLES20.glGetUniformLocation(warpProgram, "uTex1")
                    uWarpFlowLoc = GLES20.glGetUniformLocation(warpProgram, "uFlowTex")
                    uWarpMaskLoc = GLES20.glGetUniformLocation(warpProgram, "uMaskTex")

                    val aux = IntArray(2)
                    GLES20.glGenTextures(2, aux, 0)
                    flowTexId = aux[0]
                    maskTexId = aux[1]
                    for (id in aux) {
                        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id)
                        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
                        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
                        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
                        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
                    }
                } catch (t: Throwable) {
                    EnhanceLog.w("Disabling GPU VFI shader compilation fallback: ${t.message}")
                    warpProgram = 0
                }
            }
        }
        } catch (t: Throwable) {
            close()
            throw t
        }
    }

    fun bindCurrentPersistent() {
        if (eglDisplay == EGL14.EGL_NO_DISPLAY || eglSurface == EGL14.EGL_NO_SURFACE || eglContext == EGL14.EGL_NO_CONTEXT) {
            return
        }
        val curThread = Thread.currentThread()
        if (persistentBoundThread === curThread) {
            return
        }
        if (EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)) {
            persistentBoundThread = curThread
        }
    }

    fun unbindCurrentPersistent() {
        val curThread = Thread.currentThread()
        if (persistentBoundThread !== curThread) {
            return
        }
        persistentBoundThread = null
        if (eglDisplay != EGL14.EGL_NO_DISPLAY) {
            try {
                EGL14.eglMakeCurrent(
                    eglDisplay,
                    EGL14.EGL_NO_SURFACE,
                    EGL14.EGL_NO_SURFACE,
                    EGL14.EGL_NO_CONTEXT,
                )
            } catch (_: Throwable) {
            }
            try {
                EGL14.eglReleaseThread()
            } catch (_: Throwable) {
            }
        }
    }

    private fun uploadBitmapRegionLocked(
        slot: Int,
        bitmap: Bitmap,
        x0: Int,
        y0: Int,
        rw: Int,
        rh: Int,
        fullFrame: Boolean,
    ): Long {
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, frameTexIds[slot])
        val needInit = !frameTexAllocated[slot]
        if (needInit || fullFrame) {
            if (NativeAnimBridge.isAvailable()) {
                val ok = NativeAnimBridge.nativeUploadBitmapSubRectGl(
                    bitmap = bitmap,
                    dirtyX = 0,
                    dirtyY = 0,
                    dirtyW = logicalWidth,
                    dirtyH = logicalHeight,
                    isGles3 = isGles3,
                    fullInit = needInit,
                )
                check(ok) { "nativeUploadBitmapSubRectGl full upload failed" }
            } else if (needInit) {
                GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, bitmap, 0)
            } else {
                GLUtils.texSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, bitmap)
            }
            frameTexAllocated[slot] = true
            return logicalWidth.toLong() * logicalHeight.toLong()
        }

        val cx0 = x0.coerceIn(0, logicalWidth)
        val cy0 = y0.coerceIn(0, logicalHeight)
        val cx1 = (x0 + rw.coerceAtLeast(0)).coerceIn(cx0, logicalWidth)
        val cy1 = (y0 + rh.coerceAtLeast(0)).coerceIn(cy0, logicalHeight)
        val cw = cx1 - cx0
        val ch = cy1 - cy0
        if (cw <= 0 || ch <= 0) {
            return 0L
        }
        if (NativeAnimBridge.isAvailable()) {
            val ok = NativeAnimBridge.nativeUploadBitmapSubRectGl(
                bitmap = bitmap,
                dirtyX = cx0,
                dirtyY = cy0,
                dirtyW = cw,
                dirtyH = ch,
                isGles3 = isGles3,
                fullInit = false,
            )
            check(ok) { "nativeUploadBitmapSubRectGl sub-rect upload failed" }
            return cw.toLong() * ch.toLong()
        }
        GLUtils.texSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, bitmap)
        return logicalWidth.toLong() * logicalHeight.toLong()
    }

    private fun drawPassThroughSlotLocked(slot: Int, presentationTimeNs: Long) {
        GLES20.glViewport(0, 0, encWidth, encHeight)
        GLES20.glUseProgram(passProgram)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, frameTexIds[slot])
        GLES20.glUniform1i(uPassSamplerLoc, 0)

        vertexBuf.position(0)
        GLES20.glVertexAttribPointer(aPassPosLoc, 2, GLES20.GL_FLOAT, false, 16, vertexBuf)
        GLES20.glEnableVertexAttribArray(aPassPosLoc)

        vertexBuf.position(2)
        GLES20.glVertexAttribPointer(aPassTexLoc, 2, GLES20.GL_FLOAT, false, 16, vertexBuf)
        GLES20.glEnableVertexAttribArray(aPassTexLoc)

        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

        GLES20.glDisableVertexAttribArray(aPassPosLoc)
        GLES20.glDisableVertexAttribArray(aPassTexLoc)

        EGLExt.eglPresentationTimeANDROID(eglDisplay, eglSurface, presentationTimeNs)
        check(EGL14.eglSwapBuffers(eglDisplay, eglSurface)) { "eglSwapBuffers failed" }
    }

    fun stagePassThroughUpload(
        bitmap: Bitmap,
        slotIdx: Int,
        slotVersion: Long,
        sameBaseAsPrev: Boolean,
        dirtyX: Int,
        dirtyY: Int,
        dirtyW: Int,
        dirtyH: Int,
    ): Long {
        return try {
            withEglCurrent {
                stagedSlot = -1
                if (!hasPrevFrame) {
                    val px = uploadBitmapRegionLocked(0, bitmap, 0, 0, logicalWidth, logicalHeight, fullFrame = true)
                    prevSlot = 0
                    hasPrevFrame = true
                    prevRefSlotIdx = slotIdx
                    prevRefSlotVersion = slotVersion
                    altNeedsFullCopy = true
                    altDirtyX0 = logicalWidth
                    altDirtyY0 = logicalHeight
                    altDirtyX1 = 0
                    altDirtyY1 = 0
                    return@withEglCurrent px
                }

                // Exact same ReferenceFrameRing slot & generation re-emitted (e.g. ReferenceSlotHit to last slot): 0 B upload.
                if (slotIdx >= 0 && slotIdx == prevRefSlotIdx && slotVersion == prevRefSlotVersion) {
                    return@withEglCurrent 0L
                }
                // Hold-frame sentinel (dirtyW == 0, dirtyH == 0) reuses current GPU texture with 0 B upload.
                if (dirtyW <= 0 || dirtyH <= 0) {
                    return@withEglCurrent 0L
                }

                val cx0 = dirtyX.coerceIn(0, logicalWidth)
                val cy0 = dirtyY.coerceIn(0, logicalHeight)
                val cx1 = (dirtyX + dirtyW).coerceIn(cx0, logicalWidth)
                val cy1 = (dirtyY + dirtyH).coerceIn(cy0, logicalHeight)
                val cw = cx1 - cx0
                val ch = cy1 - cy0
                val canvasArea = logicalWidth.toLong() * logicalHeight.toLong()
                val subArea = cw.toLong() * ch.toLong()

                if (sameBaseAsPrev && cw > 0 && ch > 0 && subArea * 100L < canvasArea * 85L && frameTexAllocated[prevSlot]) {
                    val px = uploadBitmapRegionLocked(prevSlot, bitmap, cx0, cy0, cw, ch, fullFrame = false)
                    prevRefSlotIdx = slotIdx
                    prevRefSlotVersion = slotVersion
                    if (!altNeedsFullCopy) {
                        altDirtyX0 = minOf(altDirtyX0, cx0)
                        altDirtyY0 = minOf(altDirtyY0, cy0)
                        altDirtyX1 = maxOf(altDirtyX1, cx1)
                        altDirtyY1 = maxOf(altDirtyY1, cy1)
                    }
                    px
                } else {
                    val px = uploadBitmapRegionLocked(prevSlot, bitmap, 0, 0, logicalWidth, logicalHeight, fullFrame = true)
                    prevRefSlotIdx = slotIdx
                    prevRefSlotVersion = slotVersion
                    altNeedsFullCopy = true
                    altDirtyX0 = logicalWidth
                    altDirtyY0 = logicalHeight
                    altDirtyX1 = 0
                    altDirtyY1 = 0
                    px
                }
            }
        } catch (_: Throwable) {
            -1L
        }
    }

    fun drawStagedPassThrough(presentationTimeNs: Long): Boolean {
        if (!hasPrevFrame) return false
        return try {
            withEglCurrent {
                drawPassThroughSlotLocked(prevSlot, presentationTimeNs)
            }
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun renderFrame(bitmap: Bitmap?, presentationTimeNs: Long, uploadNewBitmap: Boolean): Boolean {
        if (uploadNewBitmap && bitmap == null) return false
        if (!uploadNewBitmap && !hasPrevFrame) return false
        return try {
            withEglCurrent {
                if (uploadNewBitmap && bitmap != null) {
                    val px = stagePassThroughUpload(
                        bitmap = bitmap,
                        slotIdx = -1,
                        slotVersion = 0L,
                        sameBaseAsPrev = false,
                        dirtyX = 0,
                        dirtyY = 0,
                        dirtyW = logicalWidth,
                        dirtyH = logicalHeight,
                    )
                    check(px >= 0L) { "stagePassThroughUpload failed" }
                }
                drawPassThroughSlotLocked(prevSlot, presentationTimeNs)
            }
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun stageNextFrameInAltSlot(
        curBitmap: Bitmap,
        slotIdx: Int = -1,
        slotVersion: Long = 0L,
        sameBaseAsPrev: Boolean = false,
        dirtyX: Int = 0,
        dirtyY: Int = 0,
        dirtyW: Int = logicalWidth,
        dirtyH: Int = logicalHeight,
    ): Long {
        if (!hasPrevFrame || !supportsGpuVfiWarp) return -1L
        return try {
            withEglCurrent {
                val alt = 1 - prevSlot
                val cx0 = dirtyX.coerceIn(0, logicalWidth)
                val cy0 = dirtyY.coerceIn(0, logicalHeight)
                val cx1 = (dirtyX + dirtyW.coerceAtLeast(0)).coerceIn(cx0, logicalWidth)
                val cy1 = (dirtyY + dirtyH.coerceAtLeast(0)).coerceIn(cy0, logicalHeight)
                val cw = cx1 - cx0
                val ch = cy1 - cy0
                val canvasArea = logicalWidth.toLong() * logicalHeight.toLong()
                val curArea = cw.toLong() * ch.toLong()
                val prevMissingArea = when {
                    altNeedsFullCopy -> canvasArea
                    altDirtyX0 < altDirtyX1 && altDirtyY0 < altDirtyY1 ->
                        (altDirtyX1 - altDirtyX0).toLong() * (altDirtyY1 - altDirtyY0).toLong()
                    else -> 0L
                }

                val canGpuDeltaSync = frameTexAllocated[alt] &&
                    !altNeedsFullCopy &&
                    readFboId != 0 &&
                    sameBaseAsPrev &&
                    cw > 0 &&
                    ch > 0 &&
                    (prevMissingArea + curArea) * 100L < canvasArea * 65L

                var usedDelta = false
                var uploadedPx = 0L
                if (canGpuDeltaSync) {
                    var fboSynced = true
                    if (altDirtyX0 < altDirtyX1 && altDirtyY0 < altDirtyY1) {
                        fboSynced = false
                        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, readFboId)
                        GLES20.glFramebufferTexture2D(
                            GLES20.GL_FRAMEBUFFER,
                            GLES20.GL_COLOR_ATTACHMENT0,
                            GLES20.GL_TEXTURE_2D,
                            frameTexIds[prevSlot],
                            0,
                        )
                        if (GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) == GLES20.GL_FRAMEBUFFER_COMPLETE) {
                            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
                            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, frameTexIds[alt])
                            GLES20.glCopyTexSubImage2D(
                                GLES20.GL_TEXTURE_2D,
                                0,
                                altDirtyX0,
                                altDirtyY0,
                                altDirtyX0,
                                altDirtyY0,
                                altDirtyX1 - altDirtyX0,
                                altDirtyY1 - altDirtyY0,
                            )
                            fboSynced = true
                        }
                        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
                    }
                    if (fboSynced) {
                        uploadedPx = uploadBitmapRegionLocked(alt, curBitmap, cx0, cy0, cw, ch, fullFrame = false)
                        usedDelta = true
                    }
                }

                if (!usedDelta) {
                    uploadedPx = uploadBitmapRegionLocked(alt, curBitmap, 0, 0, logicalWidth, logicalHeight, fullFrame = true)
                }

                // Mark alt diverged until renderStagedAndPromote commits the swap (protects non-promoting loop bridge).
                altNeedsFullCopy = true
                pendingPromoteSlotIdx = slotIdx
                pendingPromoteSlotVersion = slotVersion
                if (sameBaseAsPrev && cw > 0 && ch > 0 && curArea * 100L < canvasArea * 85L) {
                    pendingPromoteFull = false
                    pendingPromoteX0 = cx0
                    pendingPromoteY0 = cy0
                    pendingPromoteX1 = cx1
                    pendingPromoteY1 = cy1
                } else {
                    pendingPromoteFull = true
                    pendingPromoteX0 = 0
                    pendingPromoteY0 = 0
                    pendingPromoteX1 = logicalWidth
                    pendingPromoteY1 = logicalHeight
                }
                stagedSlot = alt
                uploadedPx
            }
        } catch (_: Throwable) {
            stagedSlot = -1
            -1L
        }
    }

    fun renderInterpolatedFromStaged(field: VfiFlowMaskField, presentationTimeNs: Long): Boolean {
        val alt = stagedSlot
        if (!hasPrevFrame || alt < 0 || !supportsGpuVfiWarp) return false
        return try {
            withEglCurrent {
                val n = field.netSize
                GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)

                GLES20.glActiveTexture(GLES20.GL_TEXTURE2)
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, flowTexId)
                field.flowRgba16f.position(0)
                if (allocatedFlowNetSize != n) {
                    GLES30.glTexImage2D(
                        GLES20.GL_TEXTURE_2D,
                        0,
                        GLES30.GL_RGBA16F,
                        n,
                        n,
                        0,
                        GLES20.GL_RGBA,
                        GLES30.GL_HALF_FLOAT,
                        field.flowRgba16f,
                    )
                } else {
                    GLES30.glTexSubImage2D(
                        GLES20.GL_TEXTURE_2D,
                        0,
                        0,
                        0,
                        n,
                        n,
                        GLES20.GL_RGBA,
                        GLES30.GL_HALF_FLOAT,
                        field.flowRgba16f,
                    )
                }

                GLES20.glActiveTexture(GLES20.GL_TEXTURE3)
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTexId)
                field.maskR8.position(0)
                if (allocatedFlowNetSize != n) {
                    GLES30.glTexImage2D(
                        GLES20.GL_TEXTURE_2D,
                        0,
                        GLES30.GL_R8,
                        n,
                        n,
                        0,
                        GLES30.GL_RED,
                        GLES20.GL_UNSIGNED_BYTE,
                        field.maskR8,
                    )
                    allocatedFlowNetSize = n
                } else {
                    GLES30.glTexSubImage2D(
                        GLES20.GL_TEXTURE_2D,
                        0,
                        0,
                        0,
                        n,
                        n,
                        GLES30.GL_RED,
                        GLES20.GL_UNSIGNED_BYTE,
                        field.maskR8,
                    )
                }
                GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4)

                GLES20.glViewport(0, 0, encWidth, encHeight)
                GLES20.glUseProgram(warpProgram)

                GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, frameTexIds[prevSlot])
                GLES20.glUniform1i(uWarpTex0Loc, 0)

                GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, frameTexIds[alt])
                GLES20.glUniform1i(uWarpTex1Loc, 1)

                GLES20.glUniform1i(uWarpFlowLoc, 2)
                GLES20.glUniform1i(uWarpMaskLoc, 3)

                vertexBuf.position(0)
                GLES20.glVertexAttribPointer(aWarpPosLoc, 2, GLES20.GL_FLOAT, false, 16, vertexBuf)
                GLES20.glEnableVertexAttribArray(aWarpPosLoc)

                vertexBuf.position(2)
                GLES20.glVertexAttribPointer(aWarpTexLoc, 2, GLES20.GL_FLOAT, false, 16, vertexBuf)
                GLES20.glEnableVertexAttribArray(aWarpTexLoc)

                GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

                GLES20.glDisableVertexAttribArray(aWarpPosLoc)
                GLES20.glDisableVertexAttribArray(aWarpTexLoc)

                EGLExt.eglPresentationTimeANDROID(eglDisplay, eglSurface, presentationTimeNs)
                check(EGL14.eglSwapBuffers(eglDisplay, eglSurface)) { "eglSwapBuffers failed" }
            }
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun renderStagedAndPromote(presentationTimeNs: Long): Boolean {
        val alt = stagedSlot
        if (alt < 0) return false
        return try {
            withEglCurrent {
                drawPassThroughSlotLocked(alt, presentationTimeNs)
                prevSlot = alt
                hasPrevFrame = true
                prevRefSlotIdx = pendingPromoteSlotIdx
                prevRefSlotVersion = pendingPromoteSlotVersion
                if (pendingPromoteFull) {
                    altNeedsFullCopy = true
                    altDirtyX0 = logicalWidth
                    altDirtyY0 = logicalHeight
                    altDirtyX1 = 0
                    altDirtyY1 = 0
                } else {
                    altNeedsFullCopy = false
                    altDirtyX0 = pendingPromoteX0
                    altDirtyY0 = pendingPromoteY0
                    altDirtyX1 = pendingPromoteX1
                    altDirtyY1 = pendingPromoteY1
                }
                stagedSlot = -1
            }
            true
        } catch (_: Throwable) {
            false
        }
    }

    override fun close() {
        unbindCurrentPersistent()
        if (eglDisplay != EGL14.EGL_NO_DISPLAY) {
            try {
                if (eglSurface != EGL14.EGL_NO_SURFACE && eglContext != EGL14.EGL_NO_CONTEXT) {
                    withEglCurrent {
                        if (readFboId != 0) {
                            GLES20.glDeleteFramebuffers(1, intArrayOf(readFboId), 0)
                            readFboId = 0
                        }
                        if (frameTexIds[0] != 0 || frameTexIds[1] != 0) {
                            GLES20.glDeleteTextures(2, frameTexIds, 0)
                            frameTexIds[0] = 0
                            frameTexIds[1] = 0
                        }
                        if (flowTexId != 0 || maskTexId != 0) {
                            GLES20.glDeleteTextures(2, intArrayOf(flowTexId, maskTexId), 0)
                            flowTexId = 0
                            maskTexId = 0
                        }
                        if (passProgram != 0) {
                            GLES20.glDeleteProgram(passProgram)
                            passProgram = 0
                        }
                        if (warpProgram != 0) {
                            GLES20.glDeleteProgram(warpProgram)
                            warpProgram = 0
                        }
                    }
                }
            } catch (_: Throwable) {
            }
            try {
                if (eglSurface != EGL14.EGL_NO_SURFACE) {
                    EGL14.eglDestroySurface(eglDisplay, eglSurface)
                }
            } catch (_: Throwable) {
            }
            try {
                if (eglContext != EGL14.EGL_NO_CONTEXT) {
                    EGL14.eglDestroyContext(eglDisplay, eglContext)
                }
            } catch (_: Throwable) {
            }
            // Release per-thread EGL TLS state without calling eglTerminate on shared EGL_DEFAULT_DISPLAY.
            try {
                EGL14.eglReleaseThread()
            } catch (_: Throwable) {
            }
        }
        eglSurface = EGL14.EGL_NO_SURFACE
        eglContext = EGL14.EGL_NO_CONTEXT
        eglDisplay = EGL14.EGL_NO_DISPLAY
    }

    private inline fun <T> withEglCurrent(block: () -> T): T {
        if (persistentBoundThread === Thread.currentThread()) {
            return block()
        }
        val prevDisplay = EGL14.eglGetCurrentDisplay()
        val prevDraw = EGL14.eglGetCurrentSurface(EGL14.EGL_DRAW)
        val prevRead = EGL14.eglGetCurrentSurface(EGL14.EGL_READ)
        val prevContext = EGL14.eglGetCurrentContext()
        check(EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)) {
            "eglMakeCurrent failed: 0x${Integer.toHexString(EGL14.eglGetError())}"
        }
        return try {
            block()
        } finally {
            if (prevContext != null && prevContext != EGL14.EGL_NO_CONTEXT && prevDisplay != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglMakeCurrent(prevDisplay, prevDraw, prevRead, prevContext)
            } else {
                EGL14.eglMakeCurrent(
                    eglDisplay,
                    EGL14.EGL_NO_SURFACE,
                    EGL14.EGL_NO_SURFACE,
                    EGL14.EGL_NO_CONTEXT,
                )
            }
        }
    }

    private fun linkProgram(vsSrc: String, fsSrc: String): Int {
        val vs = compileShader(GLES20.GL_VERTEX_SHADER, vsSrc)
        val fs = compileShader(GLES20.GL_FRAGMENT_SHADER, fsSrc)
        val prog = GLES20.glCreateProgram()
        GLES20.glAttachShader(prog, vs)
        GLES20.glAttachShader(prog, fs)
        GLES20.glLinkProgram(prog)
        GLES20.glDeleteShader(vs)
        GLES20.glDeleteShader(fs)
        val linkStatus = IntArray(1)
        GLES20.glGetProgramiv(prog, GLES20.GL_LINK_STATUS, linkStatus, 0)
        check(linkStatus[0] == GLES20.GL_TRUE) { "glLinkProgram failed: ${GLES20.glGetProgramInfoLog(prog)}" }
        return prog
    }

    private fun compileShader(type: Int, src: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, src)
        GLES20.glCompileShader(shader)
        val status = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0)
        check(status[0] == GLES20.GL_TRUE) { "Shader compile failed: ${GLES20.glGetShaderInfoLog(shader)}" }
        return shader
    }

    companion object {
        private const val EGL_RECORDABLE_ANDROID = 0x3142
        private const val EGL_OPENGL_ES3_BIT_KHR = 0x0040

        private const val VERTEX_SHADER =
            "attribute vec2 aPosition;\n" +
                "attribute vec2 aTexCoord;\n" +
                "varying vec2 vTex;\n" +
                "void main() {\n" +
                "  gl_Position = vec4(aPosition, 0.0, 1.0);\n" +
                "  vTex = aTexCoord;\n" +
                "}\n"

        private const val FRAGMENT_SHADER_WHITE_MATTE =
            "precision mediump float;\n" +
                "varying vec2 vTex;\n" +
                "uniform sampler2D uTex;\n" +
                "void main() {\n" +
                "  vec4 c = texture2D(uTex, vTex);\n" +
                "  gl_FragColor = vec4(clamp(c.rgb + (1.0 - c.a), 0.0, 1.0), 1.0);\n" +
                "}\n"

        // High-precision GLES fragment shader evaluating Practical-RIFE v4.25-lite backward warp + mask fusion
        // directly on the 2x-4x super-resolved textures uTex0 (H_0) and uTex1 (H_1).
        private const val FRAGMENT_SHADER_VFI_WARP =
            "precision highp float;\n" +
                "varying vec2 vTex;\n" +
                "uniform sampler2D uTex0;\n" +
                "uniform sampler2D uTex1;\n" +
                "uniform sampler2D uFlowTex;\n" +
                "uniform sampler2D uMaskTex;\n" +
                "void main() {\n" +
                "  vec2 baseUv = clamp(vTex, 0.0, 1.0);\n" +
                "  vec4 flow = texture2D(uFlowTex, baseUv);\n" +
                "  float mask = texture2D(uMaskTex, baseUv).r;\n" +
                "  vec4 c0 = texture2D(uTex0, clamp(baseUv + flow.xy, 0.0, 1.0));\n" +
                "  vec4 c1 = texture2D(uTex1, clamp(baseUv + flow.zw, 0.0, 1.0));\n" +
                "  vec3 rgb0 = clamp(c0.rgb + (1.0 - c0.a), 0.0, 1.0);\n" +
                "  vec3 rgb1 = clamp(c1.rgb + (1.0 - c1.a), 0.0, 1.0);\n" +
                "  gl_FragColor = vec4(mix(rgb1, rgb0, mask), 1.0);\n" +
                "}\n"
    }
}

/**
 * ISO-BMFF-compliant JVM/Robolectric test `.mp4` encoder (`ftyp` + `ehjv` + `free` `EHMP4M1\0`)
 * supporting full VFI warp synthesis for host JVM unit tests.
 */
private class JvmMp4EncoderSession(
    private val width: Int,
    private val height: Int,
    private val loopCount: Int,
    private val outFile: File?,
) : NativeAnimBridge.AnimEncoderSession {

    private data class EncodedFrame(
        val startTimestampMs: Int,
        val pngBytes: ByteArray,
    )

    private val frames = ArrayList<EncodedFrame>()
    private var whiteScratchBitmap: Bitmap? = null
    private var whiteScratchCanvas: Canvas? = null
    private var lastFrameSnapshot: Bitmap? = null
    private var vfiScratchBitmap: Bitmap? = null
    private var prevSlotIdx = -1
    private var prevSlotVersion = -1L
    private var statWorkerNs = 0L
    private var statWaitNs = 0L
    private var statRectPixels = 0L
    private var statCanvasPixels = 0L

    override fun recordUpstreamWaitNs(waitNs: Long) {
        if (waitNs > 0L) {
            statWaitNs += waitNs
        }
    }

    override fun addFrame(
        frameBitmap: Bitmap,
        timestampMs: Int,
        quality: Int,
        dirtyX: Int,
        dirtyY: Int,
        dirtyW: Int,
        dirtyH: Int,
    ): Boolean {
        val inferredSameBase = frames.isNotEmpty() &&
            (dirtyX > 0 || dirtyY > 0 || dirtyW < frameBitmap.width || dirtyH < frameBitmap.height)
        return addFrameWithSlotMeta(
            frameBitmap = frameBitmap,
            timestampMs = timestampMs,
            quality = quality,
            dirtyX = dirtyX,
            dirtyY = dirtyY,
            dirtyW = dirtyW,
            dirtyH = dirtyH,
            slotIdx = -1,
            slotVersion = 0L,
            sameBaseAsPrev = inferredSameBase,
        )
    }

    override fun addFrameWithSlotMeta(
        frameBitmap: Bitmap,
        timestampMs: Int,
        quality: Int,
        dirtyX: Int,
        dirtyY: Int,
        dirtyW: Int,
        dirtyH: Int,
        slotIdx: Int,
        slotVersion: Long,
        sameBaseAsPrev: Boolean,
    ): Boolean {
        if (frameBitmap.isRecycled || frameBitmap.width != width || frameBitmap.height != height) {
            return false
        }
        val t0 = System.nanoTime()
        val canvasArea = width.toLong() * height.toLong()
        val uploadedPx: Long = when {
            frames.isEmpty() -> canvasArea
            slotIdx >= 0 && slotIdx == prevSlotIdx && slotVersion == prevSlotVersion -> 0L
            dirtyW <= 0 || dirtyH <= 0 -> 0L
            sameBaseAsPrev -> {
                val cx0 = dirtyX.coerceIn(0, width)
                val cy0 = dirtyY.coerceIn(0, height)
                val cx1 = (dirtyX + dirtyW).coerceIn(cx0, width)
                val cy1 = (dirtyY + dirtyH).coerceIn(cy0, height)
                val sub = (cx1 - cx0).toLong() * (cy1 - cy0).toLong()
                if (sub * 100L < canvasArea * 85L) sub else canvasArea
            }
            else -> canvasArea
        }
        prevSlotIdx = slotIdx
        prevSlotVersion = slotVersion
        statRectPixels += uploadedPx
        statCanvasPixels += canvasArea

        val toCompress = flattenOverWhiteIfTransparent(frameBitmap)
        val out = ByteArrayOutputStream(8192)
        if (!toCompress.compress(Bitmap.CompressFormat.PNG, 100, out)) {
            return false
        }
        var snap = lastFrameSnapshot
        if (snap == null || snap.isRecycled) {
            snap = createBitmap(width, height, Bitmap.Config.ARGB_8888)
            lastFrameSnapshot = snap
        }
        TemporalFrameAnalyzer.copyOrShiftBitmap(toCompress, snap, 0, 0)
        frames.add(EncodedFrame(timestampMs, out.toByteArray()))
        statWorkerNs += (System.nanoTime() - t0).coerceAtLeast(0L)
        return true
    }

    override fun addFrameWithVfiTransition(
        prevHighResFallback: Bitmap?,
        curHighResBitmap: Bitmap,
        prevTimestampMs: Int,
        curTimestampMs: Int,
        subdivisions: Int,
        flowEstimator: (timestep: Float) -> VfiFlowMaskField?,
        quality: Int,
        dirtyX: Int,
        dirtyY: Int,
        dirtyW: Int,
        dirtyH: Int,
        slotIdx: Int,
        slotVersion: Long,
        sameBaseAsPrev: Boolean,
    ): Int {
        val dt = curTimestampMs - prevTimestampMs
        val prevBmp = lastFrameSnapshot ?: prevHighResFallback
        if (subdivisions <= 1 || dt < 8 || frames.isEmpty() || prevBmp == null || prevBmp.isRecycled) {
            return if (addFrameWithSlotMeta(
                    frameBitmap = curHighResBitmap,
                    timestampMs = curTimestampMs,
                    quality = quality,
                    dirtyX = dirtyX,
                    dirtyY = dirtyY,
                    dirtyW = dirtyW,
                    dirtyH = dirtyH,
                    slotIdx = slotIdx,
                    slotVersion = slotVersion,
                    sameBaseAsPrev = sameBaseAsPrev,
                )
            ) {
                1
            } else {
                -1
            }
        }
        // Snapshot prevBmp before addFrame mutates lastFrameSnapshot!
        val prevCopy = createBitmap(width, height, Bitmap.Config.ARGB_8888)
        TemporalFrameAnalyzer.copyOrShiftBitmap(prevBmp, prevCopy, 0, 0)
        var emitted = 0
        try {
            var scratch = vfiScratchBitmap
            if (scratch == null || scratch.isRecycled) {
                scratch = createBitmap(width, height, Bitmap.Config.ARGB_8888)
                vfiScratchBitmap = scratch
            }
            for (step in 1 until subdivisions) {
                val t = step.toFloat() / subdivisions.toFloat()
                val interpTsMs = prevTimestampMs + (dt * step) / subdivisions
                val field = flowEstimator(t)
                if (field != null && VfiGatePolicy.isFlowFieldSafe(field)) {
                    if (RifeVfiEngine.warpBlendBitmaps(prevCopy, curHighResBitmap, field, scratch)) {
                        if (addFrame(scratch, interpTsMs, quality)) {
                            // Do not double-count intermediate VFI synthetic frames in anchor canvas stats
                            val canvasArea = width.toLong() * height.toLong()
                            statRectPixels = (statRectPixels - canvasArea).coerceAtLeast(0L)
                            statCanvasPixels = (statCanvasPixels - canvasArea).coerceAtLeast(0L)
                            emitted++
                        }
                    }
                }
            }
        } finally {
            if (!prevCopy.isRecycled) prevCopy.recycle()
        }
        if (!addFrameWithSlotMeta(
                frameBitmap = curHighResBitmap,
                timestampMs = curTimestampMs,
                quality = quality,
                dirtyX = dirtyX,
                dirtyY = dirtyY,
                dirtyW = dirtyW,
                dirtyH = dirtyH,
                slotIdx = slotIdx,
                slotVersion = slotVersion,
                sameBaseAsPrev = sameBaseAsPrev,
            )
        ) {
            return -1
        }
        return emitted + 1
    }

    override fun addLoopBridgeVfiFrames(
        lastHighResFallback: Bitmap?,
        firstHighResBitmap: Bitmap,
        lastTimestampMs: Int,
        endTimestampMs: Int,
        subdivisions: Int,
        flowEstimator: (timestep: Float) -> VfiFlowMaskField?,
        quality: Int,
    ): Int {
        val dt = endTimestampMs - lastTimestampMs
        val prevBmp = lastFrameSnapshot ?: lastHighResFallback
        if (subdivisions <= 1 || dt < 8 || frames.size < 2 || prevBmp == null || prevBmp.isRecycled) {
            return 0
        }
        val prevCopy = createBitmap(width, height, Bitmap.Config.ARGB_8888)
        TemporalFrameAnalyzer.copyOrShiftBitmap(prevBmp, prevCopy, 0, 0)
        var emitted = 0
        try {
            var scratch = vfiScratchBitmap
            if (scratch == null || scratch.isRecycled) {
                scratch = createBitmap(width, height, Bitmap.Config.ARGB_8888)
                vfiScratchBitmap = scratch
            }
            for (step in 1 until subdivisions) {
                val t = step.toFloat() / subdivisions.toFloat()
                val interpTsMs = lastTimestampMs + (dt * step) / subdivisions
                val field = flowEstimator(t)
                if (field != null && VfiGatePolicy.isFlowFieldSafe(field)) {
                    if (RifeVfiEngine.warpBlendBitmaps(prevCopy, firstHighResBitmap, field, scratch)) {
                        if (addFrame(scratch, interpTsMs, quality)) {
                            emitted++
                        }
                    }
                }
            }
        } finally {
            if (!prevCopy.isRecycled) prevCopy.recycle()
        }
        return emitted
    }

    override fun finish(endTimestampMs: Int): ByteArray? {
        if (outFile != null || frames.size < 2) {
            return null
        }
        val safeEndMs = maxOf(endTimestampMs, frames.last().startTimestampMs + 10)
        val innerSize = 24 + frames.sumOf { 8 + it.pngBytes.size }
        val ehjvBoxSize = 8 + innerSize
        val totalSize = Mp4VideoCodec.FTYP_JVM_BOX_BYTES + ehjvBoxSize + Mp4VideoCodec.TRAILER_BOX_BYTES

        val buf = ByteBuffer.allocate(totalSize).order(ByteOrder.BIG_ENDIAN)
        writeFtypHeader(buf)
        buf.putInt(ehjvBoxSize)
        buf.put('e'.code.toByte())
        buf.put('h'.code.toByte())
        buf.put('j'.code.toByte())
        buf.put('v'.code.toByte())
        buf.put(NativeAnimBridge.JVM_ANIM_MAGIC)
        buf.putInt(width)
        buf.putInt(height)
        buf.putInt(loopCount.coerceAtLeast(0))
        buf.putInt(frames.size)
        for (i in frames.indices) {
            val nextTs = if (i + 1 < frames.size) frames[i + 1].startTimestampMs else safeEndMs
            val delayMs = (nextTs - frames[i].startTimestampMs).let { if (it <= 0) 100 else it }
            buf.putInt(delayMs)
            buf.putInt(frames[i].pngBytes.size)
            buf.put(frames[i].pngBytes)
        }
        buf.put(
            Mp4VideoCodec.buildTrailerBox(
                Mp4TrailerMeta(
                    logicalWidth = width,
                    logicalHeight = height,
                    loopCount = loopCount,
                    frameCount = frames.size,
                    totalDurationMs = safeEndMs,
                ),
            ),
        )
        frames.clear()
        return buf.array()
    }

    override fun finishToFile(endTimestampMs: Int): Long {
        val target = outFile ?: return -1L
        if (frames.size < 2) {
            return -1L
        }
        val safeEndMs = maxOf(endTimestampMs, frames.last().startTimestampMs + 10)
        val innerSize = 24 + frames.sumOf { 8 + it.pngBytes.size }
        val ehjvBoxSize = 8 + innerSize
        val ftyp = ByteBuffer.allocate(Mp4VideoCodec.FTYP_JVM_BOX_BYTES).order(ByteOrder.BIG_ENDIAN).also {
            writeFtypHeader(it)
        }.array()
        val trailer = Mp4VideoCodec.buildTrailerBox(
            Mp4TrailerMeta(
                logicalWidth = width,
                logicalHeight = height,
                loopCount = loopCount,
                frameCount = frames.size,
                totalDurationMs = safeEndMs,
            ),
        )
        return try {
            DataOutputStream(BufferedOutputStream(FileOutputStream(target), 16 * 1024)).use { dos ->
                dos.write(ftyp)
                dos.writeInt(ehjvBoxSize)
                dos.writeByte('e'.code)
                dos.writeByte('h'.code)
                dos.writeByte('j'.code)
                dos.writeByte('v'.code)
                dos.write(NativeAnimBridge.JVM_ANIM_MAGIC)
                dos.writeInt(width)
                dos.writeInt(height)
                dos.writeInt(loopCount.coerceAtLeast(0))
                dos.writeInt(frames.size)
                for (i in frames.indices) {
                    val nextTs = if (i + 1 < frames.size) frames[i + 1].startTimestampMs else safeEndMs
                    val delayMs = (nextTs - frames[i].startTimestampMs).let { if (it <= 0) 100 else it }
                    dos.writeInt(delayMs)
                    dos.writeInt(frames[i].pngBytes.size)
                    dos.write(frames[i].pngBytes)
                }
                dos.write(trailer)
                dos.flush()
            }
            frames.clear()
            target.length()
        } catch (_: Throwable) {
            -1L
        }
    }

    override fun stats(): NativeAnimBridge.EncoderStats {
        return NativeAnimBridge.EncoderStats(
            encodeWorkerMs = statWorkerNs / 1_000_000L,
            encodeWaitMs = statWaitNs / 1_000_000L,
            rectPixels = statRectPixels,
            canvasPixels = statCanvasPixels,
        )
    }

    override fun close() {
        frames.clear()
        whiteScratchCanvas = null
        whiteScratchBitmap?.let {
            if (!it.isRecycled) it.recycle()
        }
        whiteScratchBitmap = null
        lastFrameSnapshot?.let {
            if (!it.isRecycled) it.recycle()
        }
        lastFrameSnapshot = null
        vfiScratchBitmap?.let {
            if (!it.isRecycled) it.recycle()
        }
        vfiScratchBitmap = null
    }

    private fun flattenOverWhiteIfTransparent(src: Bitmap): Bitmap {
        val pixels = IntArray(width * height)
        src.getPixels(pixels, 0, width, 0, 0, width, height)
        var anyAlpha = false
        for (i in pixels.indices) {
            if ((pixels[i] ushr 24) < 0xFF) {
                pixels[i] = JvmAnimCodec.compositeArgbOverWhite(pixels[i])
                anyAlpha = true
            }
        }
        if (!anyAlpha) return src
        var scratch = whiteScratchBitmap
        if (scratch == null || scratch.isRecycled) {
            scratch = createBitmap(width, height, Bitmap.Config.ARGB_8888)
            try {
                scratch.setHasAlpha(false)
            } catch (_: Throwable) {
            }
            whiteScratchBitmap = scratch
        }
        scratch.setPixels(pixels, 0, width, 0, 0, width, height)
        return scratch
    }

    private fun writeFtypHeader(buf: ByteBuffer) {
        buf.putInt(Mp4VideoCodec.FTYP_JVM_BOX_BYTES)
        buf.put('f'.code.toByte())
        buf.put('t'.code.toByte())
        buf.put('y'.code.toByte())
        buf.put('p'.code.toByte())
        buf.put('m'.code.toByte())
        buf.put('p'.code.toByte())
        buf.put('4'.code.toByte())
        buf.put('2'.code.toByte())
        buf.putInt(0)
        buf.put('m'.code.toByte())
        buf.put('p'.code.toByte())
        buf.put('4'.code.toByte())
        buf.put('2'.code.toByte())
        buf.put('i'.code.toByte())
        buf.put('s'.code.toByte())
        buf.put('o'.code.toByte())
        buf.put('m'.code.toByte())
    }
}
