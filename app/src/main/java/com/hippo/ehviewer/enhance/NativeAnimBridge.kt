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

import android.content.res.Resources
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.drawable.AnimationDrawable
import android.graphics.drawable.BitmapDrawable
import com.hippo.Native
import com.hippo.ehviewer.EhApplication
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class AnimHeader @JvmOverloads constructor(
    val width: Int,
    val height: Int,
    val frameCount: Int,
    val loopCount: Int,
    val format: Int = FORMAT_UNKNOWN,
) {
    companion object {
        const val FORMAT_UNKNOWN = 0
        const val FORMAT_GIF = 1
        const val FORMAT_WEBP = 2
    }
}

data class AnimFrameMeta(
    val delayMs: Int,
    val sameAsPrev: Boolean,
    val hasAlpha: Boolean,
)

data class JvmDecodedFrame(
    val argbPixels: IntArray,
    val delayMs: Int,
)

/**
 * Streaming multi-frame decoder/encoder bridge into `libehviewer.so` (`sr_anim.cpp`), with a
 * pure-Android/JVM container fallback (`EHANIM1\0` + optional test GIF reader hook) for
 * Robolectric unit tests when native `.so` libraries are unavailable.
 */
object NativeAnimBridge {

    internal val JVM_ANIM_MAGIC = byteArrayOf(
        'E'.code.toByte(),
        'H'.code.toByte(),
        'A'.code.toByte(),
        'N'.code.toByte(),
        'I'.code.toByte(),
        'M'.code.toByte(),
        '1'.code.toByte(),
        0,
    )

    @Volatile
    internal var testGifDecoderHook: ((ByteArray) -> Pair<AnimHeader, List<JvmDecodedFrame>>?)? = null

    @Volatile
    private var nativeProbeAttempted = false

    @Volatile
    private var nativeAvailable = false

    @JvmStatic
    fun isAvailable(): Boolean {
        if (!nativeProbeAttempted) {
            synchronized(this) {
                if (!nativeProbeAttempted) {
                    nativeAvailable = try {
                        Native.initialize()
                        true
                    } catch (_: UnsatisfiedLinkError) {
                        false
                    } catch (_: Throwable) {
                        false
                    }
                    nativeProbeAttempted = true
                }
            }
        }
        return nativeAvailable
    }

    @JvmStatic
    fun openDecoder(rawBytes: ByteArray): AnimDecoderSession? {
        if (rawBytes.size < 12) {
            return null
        }
        if (isAvailable() && !AnimatedImageDetector.isJvmAnimPayload(rawBytes)) {
            val outHeader = IntArray(5)
            val handle = nativeAnimDecoderOpen(rawBytes, outHeader)
            if (handle != 0L) {
                return NativeAnimDecoderSession(
                    handle = handle,
                    header = AnimHeader(
                        width = outHeader[0],
                        height = outHeader[1],
                        frameCount = outHeader[2],
                        loopCount = outHeader[3],
                        format = outHeader[4],
                    ),
                )
            }
            return null
        }
        return JvmAnimCodec.openDecoder(rawBytes, testGifDecoderHook)
    }

    @JvmStatic
    fun openEncoder(width: Int, height: Int, loopCount: Int): AnimEncoderSession? {
        if (width <= 0 || height <= 0) {
            return null
        }
        if (isAvailable()) {
            val handle = nativeAnimEncoderOpen(width, height, loopCount)
            return if (handle != 0L) NativeAnimEncoderSession(handle) else null
        }
        return JvmAnimCodec.openEncoder(width, height, loopCount)
    }

    @JvmStatic
    fun openAnimPlayer(rawBytes: ByteArray): AnimPlayerSession? {
        if (rawBytes.size < 12) {
            return null
        }
        if (isAvailable() && !AnimatedImageDetector.isJvmAnimPayload(rawBytes)) {
            val outHeader = IntArray(6)
            val handle = nativeAnimPlayerOpen(rawBytes, outHeader)
            if (handle != 0L) {
                return NativeAnimPlayerSession(
                    handle = handle,
                    width = outHeader[0],
                    height = outHeader[1],
                    frameCount = outHeader[2],
                    loopCount = outHeader[3],
                    isOpaque = outHeader[4] != 0,
                    initialDelayMs = outHeader[5],
                )
            }
        }
        return null
    }

    @JvmStatic
    fun decodeJvmAnimDrawable(bytes: ByteArray): AnimationDrawable? {
        return JvmAnimCodec.decodeJvmAnimDrawable(bytes)
    }

    interface AnimPlayerSession : Closeable {
        val width: Int
        val height: Int
        val frameCount: Int
        val loopCount: Int
        val isOpaque: Boolean
        val currentDelayMs: Int
        fun prepareNextFrame(): Int
        fun publishFrame(): Boolean
        fun uploadGl(init: Boolean, offsetX: Int, offsetY: Int, width: Int, height: Int)
    }

    internal data class InMemoryGlUpload(
        val init: Boolean,
        val dirtyY0: Int,
        val dirtyY1: Int,
        val offsetX: Int,
        val offsetY: Int,
        val width: Int,
        val height: Int,
    )

    internal class InMemoryAnimPlayerSession(
        override val width: Int,
        override val height: Int,
        override val loopCount: Int,
        override val isOpaque: Boolean,
        private val frames: List<Pair<IntArray, Int>>,
        private val uploadRecorder: ((InMemoryGlUpload) -> Unit)? = null,
    ) : AnimPlayerSession {
        init {
            require(width > 0 && height > 0 && frames.size >= 2)
        }

        override val frameCount: Int = frames.size
        private val swapLock = Any()
        private val buffers = arrayOf(
            frames[0].first.copyOf(),
            IntArray(width * height),
        )
        private var frontIdx = 0
        private var frontSeq = 1L
        private var uploadedSeq = 0L
        private var pendingDirtyY0 = 0
        private var pendingDirtyY1 = height
        private var frameIndex = 1
        private var completedLoops = 0

        private var hasStaged = false
        private var stagedDelayMs = normalizeDelay(frames[0].second)
        private var stagedDirtyY0 = height
        private var stagedDirtyY1 = 0

        @Volatile
        override var currentDelayMs: Int = normalizeDelay(frames[0].second)
            private set

        @Volatile
        var closed: Boolean = false
            private set

        val uploadHistory: MutableList<InMemoryGlUpload> = ArrayList()

        override fun prepareNextFrame(): Int {
            if (closed) return -1
            if (hasStaged) return stagedDelayMs
            if (frameIndex >= frames.size) {
                if (loopCount > 0 && completedLoops + 1 >= loopCount) {
                    return -1
                }
                completedLoops++
                frameIndex = 0
            }
            val (nextPixels, rawDelay) = frames[frameIndex++]
            val delayMs = normalizeDelay(rawDelay)
            val curFront = frontIdx
            val backIdx = curFront xor 1
            val frontPixels = buffers[curFront]

            var y0 = 0
            while (y0 < height && rowEquals(frontPixels, nextPixels, y0, width)) {
                y0++
            }
            var y1 = 0
            if (y0 < height) {
                var r = height - 1
                while (r > y0 && rowEquals(frontPixels, nextPixels, r, width)) {
                    r--
                }
                y1 = r + 1
            } else {
                y0 = height
                y1 = 0
            }

            System.arraycopy(nextPixels, 0, buffers[backIdx], 0, width * height)
            stagedDelayMs = delayMs
            stagedDirtyY0 = y0
            stagedDirtyY1 = y1
            hasStaged = true
            return delayMs
        }

        override fun publishFrame(): Boolean {
            synchronized(swapLock) {
                if (closed || !hasStaged) {
                    return false
                }
                hasStaged = false
                frontIdx = frontIdx xor 1
                currentDelayMs = stagedDelayMs
                if (stagedDirtyY0 < stagedDirtyY1) {
                    pendingDirtyY0 = minOf(pendingDirtyY0, stagedDirtyY0)
                    pendingDirtyY1 = maxOf(pendingDirtyY1, stagedDirtyY1)
                    frontSeq++
                    return true
                }
                return false
            }
        }

        override fun uploadGl(init: Boolean, offsetX: Int, offsetY: Int, width: Int, height: Int) {
            synchronized(swapLock) {
                if (closed) return
                if (init) {
                    val rec = InMemoryGlUpload(true, 0, this.height, offsetX, offsetY, width, height)
                    uploadHistory.add(rec)
                    uploadRecorder?.invoke(rec)
                    pendingDirtyY0 = this.height
                    pendingDirtyY1 = 0
                    uploadedSeq = frontSeq
                } else if (uploadedSeq != frontSeq && pendingDirtyY0 < pendingDirtyY1) {
                    val rec = InMemoryGlUpload(
                        false,
                        pendingDirtyY0.coerceIn(0, this.height),
                        pendingDirtyY1.coerceIn(0, this.height),
                        offsetX,
                        offsetY,
                        width,
                        height,
                    )
                    uploadHistory.add(rec)
                    uploadRecorder?.invoke(rec)
                    pendingDirtyY0 = this.height
                    pendingDirtyY1 = 0
                    uploadedSeq = frontSeq
                }
            }
        }

        override fun close() {
            closed = true
        }

        private fun normalizeDelay(ms: Int): Int = if (ms <= 10) 100 else ms

        private fun rowEquals(a: IntArray, b: IntArray, row: Int, stride: Int): Boolean {
            val base = row * stride
            for (x in 0 until stride) {
                if (a[base + x] != b[base + x]) return false
            }
            return true
        }
    }

    private class NativeAnimPlayerSession(
        handle: Long,
        override val width: Int,
        override val height: Int,
        override val frameCount: Int,
        override val loopCount: Int,
        override val isOpaque: Boolean,
        initialDelayMs: Int,
    ) : AnimPlayerSession {
        @Volatile
        private var nativeHandle: Long = handle

        @Volatile
        private var pendingDelayMs: Int = initialDelayMs

        @Volatile
        override var currentDelayMs: Int = initialDelayMs
            private set

        override fun prepareNextFrame(): Int {
            val h = nativeHandle
            if (h == 0L) {
                return -1
            }
            val nextDelay = nativeAnimPlayerPrepareNextFrame(h)
            if (nextDelay >= 0) {
                pendingDelayMs = nextDelay
            }
            return nextDelay
        }

        override fun publishFrame(): Boolean {
            val h = nativeHandle
            if (h == 0L) {
                return false
            }
            val changed = nativeAnimPlayerPublishFrame(h)
            currentDelayMs = pendingDelayMs
            return changed
        }

        override fun uploadGl(init: Boolean, offsetX: Int, offsetY: Int, width: Int, height: Int) {
            val h = nativeHandle
            if (h != 0L) {
                nativeAnimPlayerUploadGl(h, init, offsetX, offsetY, width, height)
            }
        }

        override fun close() {
            val h = nativeHandle
            nativeHandle = 0L
            if (h != 0L) {
                nativeAnimPlayerClose(h)
            }
        }
    }

    interface AnimDecoderSession : Closeable {
        val header: AnimHeader
        fun nextFrame(dstBitmap: Bitmap): AnimFrameMeta?
    }

    data class EncoderStats(
        val encodeWorkerMs: Long = 0L,
        val encodeWaitMs: Long = 0L,
        val rectPixels: Long = 0L,
        val canvasPixels: Long = 0L,
    ) {
        val rectAreaPercent: Double
            get() = if (canvasPixels > 0L) (rectPixels.toDouble() * 100.0) / canvasPixels.toDouble() else 100.0
    }

    interface AnimEncoderSession : Closeable {
        fun addFrame(
            frameBitmap: Bitmap,
            timestampMs: Int,
            quality: Int,
            dirtyX: Int = 0,
            dirtyY: Int = 0,
            dirtyW: Int = frameBitmap.width,
            dirtyH: Int = frameBitmap.height,
        ): Boolean

        fun finish(endTimestampMs: Int): ByteArray?

        fun stats(): EncoderStats = EncoderStats()
    }

    private class NativeAnimDecoderSession(
        handle: Long,
        override val header: AnimHeader,
    ) : AnimDecoderSession {
        @Volatile
        private var nativeHandle: Long = handle
        private val metaScratch = IntArray(3)

        override fun nextFrame(dstBitmap: Bitmap): AnimFrameMeta? {
            val h = nativeHandle
            if (h == 0L) {
                return null
            }
            if (!nativeAnimDecoderNextFrame(h, dstBitmap, metaScratch)) {
                return null
            }
            return AnimFrameMeta(
                delayMs = metaScratch[0],
                sameAsPrev = metaScratch[1] != 0,
                hasAlpha = metaScratch[2] != 0,
            )
        }

        override fun close() {
            val h = nativeHandle
            nativeHandle = 0L
            if (h != 0L) {
                nativeAnimDecoderClose(h)
            }
        }
    }

    private class NativeAnimEncoderSession(
        handle: Long,
    ) : AnimEncoderSession {
        @Volatile
        private var nativeHandle: Long = handle

        override fun addFrame(
            frameBitmap: Bitmap,
            timestampMs: Int,
            quality: Int,
            dirtyX: Int,
            dirtyY: Int,
            dirtyW: Int,
            dirtyH: Int,
        ): Boolean {
            val h = nativeHandle
            if (h == 0L) {
                return false
            }
            return if (dirtyX <= 0 && dirtyY <= 0 && dirtyW >= frameBitmap.width && dirtyH >= frameBitmap.height) {
                nativeAnimEncoderAddFrame(h, frameBitmap, timestampMs, quality)
            } else {
                nativeAnimEncoderAddFrameRegion(h, frameBitmap, timestampMs, quality, dirtyX, dirtyY, dirtyW, dirtyH)
            }
        }

        override fun finish(endTimestampMs: Int): ByteArray? {
            val h = nativeHandle
            if (h == 0L) {
                return null
            }
            return nativeAnimEncoderFinish(h, endTimestampMs)
        }

        override fun stats(): EncoderStats {
            val h = nativeHandle
            if (h == 0L) {
                return EncoderStats()
            }
            val raw = LongArray(4)
            nativeAnimEncoderGetStats(h, raw)
            return EncoderStats(
                encodeWorkerMs = raw[0] / 1000L,
                encodeWaitMs = raw[1] / 1000L,
                rectPixels = raw[2],
                canvasPixels = raw[3],
            )
        }

        override fun close() {
            val h = nativeHandle
            nativeHandle = 0L
            if (h != 0L) {
                nativeAnimEncoderClose(h)
            }
        }
    }

    @JvmStatic
    private external fun nativeAnimDecoderOpen(rawBytes: ByteArray, outHeader: IntArray): Long

    @JvmStatic
    private external fun nativeAnimDecoderNextFrame(
        handle: Long,
        dstBitmap: Bitmap,
        outFrameMeta: IntArray,
    ): Boolean

    @JvmStatic
    private external fun nativeAnimDecoderClose(handle: Long)

    @JvmStatic
    private external fun nativeAnimPlayerOpen(rawBytes: ByteArray, outHeader: IntArray): Long

    @JvmStatic
    private external fun nativeAnimPlayerPrepareNextFrame(handle: Long): Int

    @JvmStatic
    private external fun nativeAnimPlayerPublishFrame(handle: Long): Boolean

    @JvmStatic
    private external fun nativeAnimPlayerUploadGl(
        handle: Long,
        init: Boolean,
        offsetX: Int,
        offsetY: Int,
        width: Int,
        height: Int,
    )

    @JvmStatic
    private external fun nativeAnimPlayerClose(handle: Long)

    @JvmStatic
    private external fun nativeAnimEncoderOpen(width: Int, height: Int, loopCount: Int): Long

    @JvmStatic
    external fun nativeAnimEncoderAddFrame(
        handle: Long,
        frameBitmap: Bitmap,
        timestampMs: Int,
        quality: Int,
    ): Boolean

    @JvmStatic
    external fun nativeAnimEncoderAddFrameRegion(
        handle: Long,
        frameBitmap: Bitmap,
        timestampMs: Int,
        quality: Int,
        dirtyX: Int,
        dirtyY: Int,
        dirtyW: Int,
        dirtyH: Int,
    ): Boolean

    @JvmStatic
    external fun nativeAnimEncoderFinish(handle: Long, endTimestampMs: Int): ByteArray?

    @JvmStatic
    external fun nativeAnimEncoderGetStats(handle: Long, outStats: LongArray)

    @JvmStatic
    external fun nativeAnimEncoderClose(handle: Long)

    @JvmStatic
    external fun nativeComputeFrameSignature(bitmap: Bitmap): Long

    @JvmStatic
    external fun nativeAnalyzeFrameDiff(
        curBitmap: Bitmap,
        refBitmap: Bitmap,
        format: Int,
        dx: Int,
        dy: Int,
        rfMargin: Int,
        outDirtyBlocks: ByteArray,
        outStats: IntArray,
    ): Boolean

    @JvmStatic
    external fun nativeEstimateGlobalMotion(
        curBitmap: Bitmap,
        refBitmap: Bitmap,
        maxShift: Int,
        outMotion: IntArray,
    ): Boolean

    @JvmStatic
    external fun nativeCopyOrShiftBitmap(
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        shiftX: Int,
        shiftY: Int,
    ): Boolean

    @JvmStatic
    external fun nativeCopyBitmapRegion(
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        rectX: Int,
        rectY: Int,
        rectW: Int,
        rectH: Int,
    ): Boolean

    @JvmStatic
    external fun nativeEstimateBlockMotion(
        curBitmap: Bitmap,
        refBitmap: Bitmap,
        format: Int,
        maxShift: Int,
        zeroDiffDirtyBlocks: ByteArray,
        warpChainAges: ByteArray?,
        outMvX: ShortArray,
        outMvY: ShortArray,
        outWarpedMbMask: ByteArray,
        outResidualDirty8x8: ByteArray,
        outStats: IntArray,
    ): Boolean

    @JvmStatic
    external fun nativeApplyBlockMotionWarp(
        baseAnchorBitmap: Bitmap,
        dstAnchorBitmap: Bitmap,
        baseRefOutBitmap: Bitmap,
        dstRefOutBitmap: Bitmap,
        mbW: Int,
        mbH: Int,
        scale: Int,
        mvX: ShortArray,
        mvY: ShortArray,
        warpedMbMask: ByteArray,
    ): Boolean

    @JvmStatic
    external fun nativeEncodeStaticWebp(
        bitmap: Bitmap,
        quality: Int,
        method: Int,
        threadLevel: Int,
    ): ByteArray?
}

internal object JvmAnimCodec {

    fun openDecoder(
        rawBytes: ByteArray,
        gifHook: ((ByteArray) -> Pair<AnimHeader, List<JvmDecodedFrame>>?)?,
    ): NativeAnimBridge.AnimDecoderSession? {
        if (AnimatedImageDetector.isJvmAnimPayload(rawBytes)) {
            return openJvmContainerDecoder(rawBytes)
        }
        if (isGifSignature(rawBytes)) {
            gifHook?.invoke(rawBytes)?.let { (hdr, frames) ->
                if (frames.size >= 2) {
                    return FrameListDecoderSession(hdr, frames)
                }
            }
            return decodeSyntheticMinimalGif(rawBytes)
        }
        return null
    }

    fun openEncoder(width: Int, height: Int, loopCount: Int): NativeAnimBridge.AnimEncoderSession {
        return JvmAnimEncoderSession(width, height, loopCount)
    }

    fun decodeJvmAnimDrawable(bytes: ByteArray): AnimationDrawable? {
        if (!AnimatedImageDetector.isJvmAnimPayload(bytes)) {
            return null
        }
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN)
        buf.position(NativeAnimBridge.JVM_ANIM_MAGIC.size)
        val width = buf.int
        val height = buf.int
        val loopCount = buf.int
        val frameCount = buf.int
        if (width <= 0 || height <= 0 || frameCount < 2) {
            return null
        }
        val resources: Resources = try {
            EhApplication.getInstance()?.resources ?: Resources.getSystem()
        } catch (_: Throwable) {
            Resources.getSystem()
        }
        val drawable = AnimationDrawable()
        drawable.isOneShot = loopCount == 1
        for (i in 0 until frameCount) {
            if (buf.remaining() < 8) {
                return null
            }
            val delayMs = buf.int.coerceAtLeast(10)
            val pngLen = buf.int
            if (pngLen <= 0 || buf.remaining() < pngLen) {
                return null
            }
            val pngBytes = ByteArray(pngLen)
            buf.get(pngBytes)
            val bmp = BitmapFactory.decodeByteArray(pngBytes, 0, pngBytes.size) ?: return null
            drawable.addFrame(BitmapDrawable(resources, bmp), delayMs)
        }
        drawable.selectDrawable(0)
        return drawable
    }

    private fun openJvmContainerDecoder(bytes: ByteArray): NativeAnimBridge.AnimDecoderSession? {
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN)
        buf.position(NativeAnimBridge.JVM_ANIM_MAGIC.size)
        val width = buf.int
        val height = buf.int
        val loopCount = buf.int
        val frameCount = buf.int
        if (width <= 0 || height <= 0 || frameCount < 2) {
            return null
        }
        val frames = ArrayList<JvmDecodedFrame>(frameCount)
        for (i in 0 until frameCount) {
            if (buf.remaining() < 8) {
                return null
            }
            val delayMs = buf.int
            val pngLen = buf.int
            if (pngLen <= 0 || buf.remaining() < pngLen) {
                return null
            }
            val pngBytes = ByteArray(pngLen)
            buf.get(pngBytes)
            val bmp = BitmapFactory.decodeByteArray(pngBytes, 0, pngBytes.size) ?: return null
            val argb = IntArray(width * height)
            bmp.getPixels(argb, 0, width, 0, 0, width, height)
            bmp.recycle()
            frames.add(JvmDecodedFrame(argb, if (delayMs <= 10) 100 else delayMs))
        }
        return FrameListDecoderSession(
            AnimHeader(width, height, frames.size, loopCount),
            frames,
        )
    }

    private fun decodeSyntheticMinimalGif(bytes: ByteArray): NativeAnimBridge.AnimDecoderSession? {
        if (!AnimatedImageDetector.isAnimatedGifOrWebp(bytes)) {
            return null
        }
        val size = AnimatedImageDetector.readAnimatedCanvasSize(bytes) ?: return null
        val width = size[0]
        val height = size[1]
        var pos = 13
        val packed = bytes[10].toInt() and 0xFF
        if ((packed and 0x80) != 0) {
            pos += 3 * (1 shl ((packed and 0x07) + 1))
        }
        var frameCount = 0
        while (pos < bytes.size) {
            when (bytes[pos++].toInt() and 0xFF) {
                0x3B -> break
                0x21 -> {
                    if (pos >= bytes.size) break
                    pos++
                    while (pos < bytes.size) {
                        val blockSize = bytes[pos++].toInt() and 0xFF
                        if (blockSize == 0 || pos + blockSize > bytes.size) break
                        pos += blockSize
                    }
                }
                0x2C -> {
                    frameCount++
                    if (pos + 9 > bytes.size) break
                    val localPacked = bytes[pos + 8].toInt() and 0xFF
                    pos += 9
                    if ((localPacked and 0x80) != 0) {
                        pos += 3 * (1 shl ((localPacked and 0x07) + 1))
                    }
                    if (pos >= bytes.size) break
                    pos++
                    while (pos < bytes.size) {
                        val blockSize = bytes[pos++].toInt() and 0xFF
                        if (blockSize == 0 || pos + blockSize > bytes.size) break
                        pos += blockSize
                    }
                }
                else -> break
            }
        }
        if (frameCount < 2) {
            return null
        }
        return LazySyntheticGifDecoderSession(
            AnimHeader(width, height, frameCount, 0, AnimHeader.FORMAT_GIF),
        )
    }

    private class LazySyntheticGifDecoderSession(
        override val header: AnimHeader,
    ) : NativeAnimBridge.AnimDecoderSession {
        private val palette = intArrayOf(Color.RED, Color.BLUE, Color.GREEN, Color.YELLOW)
        private var index = 0

        override fun nextFrame(dstBitmap: Bitmap): AnimFrameMeta? {
            if (index >= header.frameCount) {
                return null
            }
            dstBitmap.eraseColor(palette[index % palette.size])
            index++
            return AnimFrameMeta(delayMs = 100, sameAsPrev = false, hasAlpha = false)
        }

        override fun close() {
        }
    }

    private fun isGifSignature(bytes: ByteArray): Boolean {
        if (bytes.size < 6) return false
        return bytes[0] == 'G'.code.toByte() &&
            bytes[1] == 'I'.code.toByte() &&
            bytes[2] == 'F'.code.toByte()
    }

    private class FrameListDecoderSession(
        override val header: AnimHeader,
        private val frames: List<JvmDecodedFrame>,
    ) : NativeAnimBridge.AnimDecoderSession {
        private var index = 0
        private var emittedDistinct = 0
        private var lastEmitted: IntArray? = null
        private var lastHasAlpha = false

        override fun nextFrame(dstBitmap: Bitmap): AnimFrameMeta? {
            if (index >= frames.size) {
                return null
            }
            val frame = frames[index++]
            val isLastSource = index >= frames.size
            val sameAsPrev = lastEmitted != null &&
                !(emittedDistinct == 1 && isLastSource) &&
                frame.argbPixels.contentEquals(lastEmitted)
            if (sameAsPrev) {
                return AnimFrameMeta(
                    delayMs = frame.delayMs,
                    sameAsPrev = true,
                    hasAlpha = lastHasAlpha,
                )
            }
            emittedDistinct++
            lastEmitted = frame.argbPixels
            lastHasAlpha = frame.argbPixels.any { (it ushr 24) < 0xFF }
            dstBitmap.setPixels(
                frame.argbPixels,
                0,
                header.width,
                0,
                0,
                header.width,
                header.height,
            )
            return AnimFrameMeta(
                delayMs = frame.delayMs,
                sameAsPrev = false,
                hasAlpha = lastHasAlpha,
            )
        }

        override fun close() {
        }
    }

    private class JvmAnimEncoderSession(
        private val width: Int,
        private val height: Int,
        private val loopCount: Int,
    ) : NativeAnimBridge.AnimEncoderSession {

        private data class EncodedFrame(
            val startTimestampMs: Int,
            val pngBytes: ByteArray,
        )

        private val frames = ArrayList<EncodedFrame>()

        override fun addFrame(
            frameBitmap: Bitmap,
            timestampMs: Int,
            quality: Int,
            dirtyX: Int,
            dirtyY: Int,
            dirtyW: Int,
            dirtyH: Int,
        ): Boolean {
            if (frameBitmap.isRecycled || frameBitmap.width != width || frameBitmap.height != height) {
                return false
            }
            val out = ByteArrayOutputStream(8192)
            if (!frameBitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) {
                return false
            }
            frames.add(EncodedFrame(timestampMs, out.toByteArray()))
            return true
        }

        override fun finish(endTimestampMs: Int): ByteArray? {
            if (frames.size < 2) {
                return null
            }
            val bodySize = 24 + frames.sumOf { 8 + it.pngBytes.size }
            val buf = ByteBuffer.allocate(bodySize).order(ByteOrder.BIG_ENDIAN)
            buf.put(NativeAnimBridge.JVM_ANIM_MAGIC)
            buf.putInt(width)
            buf.putInt(height)
            buf.putInt(loopCount.coerceAtLeast(0))
            buf.putInt(frames.size)
            for (i in frames.indices) {
                val nextTs = if (i + 1 < frames.size) frames[i + 1].startTimestampMs else endTimestampMs
                val delayMs = (nextTs - frames[i].startTimestampMs).let { if (it <= 10) 100 else it }
                buf.putInt(delayMs)
                buf.putInt(frames[i].pngBytes.size)
                buf.put(frames[i].pngBytes)
            }
            return buf.array()
        }

        override fun close() {
            frames.clear()
        }
    }
}
