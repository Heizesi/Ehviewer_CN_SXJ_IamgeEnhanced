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

import android.media.MediaCodec
import android.media.MediaCodecList
import android.media.MediaExtractor
import android.media.MediaFormat
import android.os.ParcelFileDescriptor
import android.os.Process
import android.view.Surface
import java.io.Closeable
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.util.concurrent.atomic.AtomicInteger

/**
 * Hardware-decoded video playback session rendering zero-copy into a GL `Surface(SurfaceTexture)`
 * (`GL_TEXTURE_EXTERNAL_OES`).
 */
interface VideoAnimPlayerSession : Closeable {
    val width: Int
    val height: Int
    val encodedWidth: Int
    val encodedHeight: Int
    val frameCount: Int
    val loopCount: Int
    val isOpaque: Boolean
        get() = true

    fun attachOutputSurface(surface: Surface, onFrameRendered: Runnable?)

    fun detachOutputSurface()

    fun setPlaying(playing: Boolean)
}

object Mp4AnimPlayer {

    private val decoderThreadSeq = AtomicInteger(0)

    /**
     * Composes `SurfaceTexture.getTransformMatrix` (which expects bottom-up OpenGL `[0..1]` UVs)
     * with `GLES20Canvas`'s top-down `[0..1]` quad coordinates, arbitrary zoomed/panned pixel
     * sub-rect `[srcLeft, srcTop, srcRight, srcBottom]`, and odd-dimension crop (`logical <= encoded`).
     */
    @JvmStatic
    fun computeOesSubRectMatrix(
        stMatrix: FloatArray,
        srcLeft: Float,
        srcTop: Float,
        srcRight: Float,
        srcBottom: Float,
        encodedWidth: Int,
        encodedHeight: Int,
        outMatrix: FloatArray,
    ) {
        val safeEncW = encodedWidth.coerceAtLeast(1).toFloat()
        val safeEncH = encodedHeight.coerceAtLeast(1).toFloat()
        val u0 = srcLeft / safeEncW
        val du = (srcRight - srcLeft) / safeEncW
        val v0 = srcTop / safeEncH
        val dv = (srcBottom - srcTop) / safeEncH

        // Column-major 4x4 subRectToGl matrix M:
        // s_gl = u0 + du * px
        // t_gl = (1 - v0) - dv * py
        val m0 = du
        val m5 = -dv
        val m12 = u0
        val m13 = 1.0f - v0

        // outMatrix = stMatrix * M (column-major 4x4 multiplication, zero JNI call overhead).
        // Column 0: st * [m0, 0, 0, 0]^T
        outMatrix[0] = stMatrix[0] * m0
        outMatrix[1] = stMatrix[1] * m0
        outMatrix[2] = stMatrix[2] * m0
        outMatrix[3] = stMatrix[3] * m0

        // Column 1: st * [0, m5, 0, 0]^T
        outMatrix[4] = stMatrix[4] * m5
        outMatrix[5] = stMatrix[5] * m5
        outMatrix[6] = stMatrix[6] * m5
        outMatrix[7] = stMatrix[7] * m5

        // Column 2: st * [0, 0, 1, 0]^T
        outMatrix[8] = stMatrix[8]
        outMatrix[9] = stMatrix[9]
        outMatrix[10] = stMatrix[10]
        outMatrix[11] = stMatrix[11]

        // Column 3: st * [m12, m13, 0, 1]^T
        outMatrix[12] = stMatrix[0] * m12 + stMatrix[4] * m13 + stMatrix[12]
        outMatrix[13] = stMatrix[1] * m12 + stMatrix[5] * m13 + stMatrix[13]
        outMatrix[14] = stMatrix[2] * m12 + stMatrix[6] * m13 + stMatrix[14]
        outMatrix[15] = stMatrix[3] * m12 + stMatrix[7] * m13 + stMatrix[15]
    }

    @JvmStatic
    fun open(fis: FileInputStream): VideoAnimPlayerSession? {
        val ch = try {
            fis.channel
        } catch (_: Throwable) {
            return null
        }
        val totalSize = try {
            ch.size()
        } catch (_: Throwable) {
            return null
        }
        if (totalSize < 24L) return null
        val trailer = Mp4VideoCodec.readTrailerMeta(ch, totalSize)
        val dupPfd = try {
            ParcelFileDescriptor.dup(fis.fd)
        } catch (_: Throwable) {
            return null
        }
        return openFromOwnedPfd(dupPfd, trailer, tempFileToDelete = null)
    }

    @JvmStatic
    fun open(file: File): VideoAnimPlayerSession? {
        if (!file.isFile || file.length() < 24L) return null
        val trailer = try {
            FileInputStream(file).use { Mp4VideoCodec.readTrailerMeta(it.channel, file.length()) }
        } catch (_: Throwable) {
            null
        }
        val pfd = try {
            ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
        } catch (_: Throwable) {
            return null
        }
        return openFromOwnedPfd(pfd, trailer, tempFileToDelete = null)
    }

    @JvmStatic
    fun open(bytes: ByteArray): VideoAnimPlayerSession? {
        if (bytes.size < 24 || !Mp4VideoCodec.isIsoMp4Header(bytes) || Mp4VideoCodec.isJvmMp4Payload(bytes)) {
            return null
        }
        val trailer = Mp4VideoCodec.readTrailerMeta(bytes)
        val tmp = try {
            File.createTempFile("eh_mp4_play_", ".mp4").also { f ->
                FileOutputStream(f).use { it.write(bytes) }
            }
        } catch (_: Throwable) {
            return null
        }
        val pfd = try {
            ParcelFileDescriptor.open(tmp, ParcelFileDescriptor.MODE_READ_ONLY)
        } catch (_: Throwable) {
            tmp.delete()
            return null
        }
        // Unlink immediately on POSIX if allowed, and also clean up in close() for Windows/FAT.
        val opened = openFromOwnedPfd(pfd, trailer, tempFileToDelete = tmp)
        if (opened == null) {
            tmp.delete()
        }
        return opened
    }

    private fun openFromOwnedPfd(
        ownedPfd: ParcelFileDescriptor,
        trailer: Mp4TrailerMeta?,
        tempFileToDelete: File?,
    ): VideoAnimPlayerSession? {
        var extractor: MediaExtractor? = null
        try {
            extractor = MediaExtractor()
            extractor.setDataSource(ownedPfd.fileDescriptor)
            var chosenTrack = -1
            var chosenFormat: MediaFormat? = null
            var chosenMime = ""
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/")) {
                    chosenTrack = i
                    chosenFormat = fmt
                    chosenMime = mime
                    break
                }
            }
            val fmt = chosenFormat
            if (chosenTrack < 0 || fmt == null) {
                ownedPfd.close()
                return null
            }

            val rawEncW = if (fmt.containsKey(MediaFormat.KEY_WIDTH)) fmt.getInteger(MediaFormat.KEY_WIDTH) else 0
            val rawEncH = if (fmt.containsKey(MediaFormat.KEY_HEIGHT)) fmt.getInteger(MediaFormat.KEY_HEIGHT) else 0
            val cropW = if (fmt.containsKey("crop-left") && fmt.containsKey("crop-right")) {
                fmt.getInteger("crop-right") - fmt.getInteger("crop-left") + 1
            } else {
                rawEncW
            }
            val cropH = if (fmt.containsKey("crop-top") && fmt.containsKey("crop-bottom")) {
                fmt.getInteger("crop-bottom") - fmt.getInteger("crop-top") + 1
            } else {
                rawEncH
            }

            val logicalW = (trailer?.logicalWidth ?: cropW).coerceAtLeast(1)
            val logicalH = (trailer?.logicalHeight ?: cropH).coerceAtLeast(1)
            val encW = maxOf(rawEncW, logicalW)
            val encH = maxOf(rawEncH, logicalH)
            if (encW <= 0 || encH <= 0) {
                ownedPfd.close()
                return null
            }

            val decoderName = selectDecoderCodecName(chosenMime, encW, encH)
            if (decoderName == null) {
                ownedPfd.close()
                return null
            }

            val trackDurationUs = if (fmt.containsKey(MediaFormat.KEY_DURATION)) {
                fmt.getLong(MediaFormat.KEY_DURATION)
            } else {
                0L
            }
            val totalDurationUs = when {
                trailer != null -> trailer.totalDurationMs.toLong() * 1000L
                trackDurationUs > 0L -> trackDurationUs
                else -> 100_000L
            }.coerceAtLeast(16_000L)

            val frameCount = (trailer?.frameCount ?: 2).coerceAtLeast(2)
            val loopCount = (trailer?.loopCount ?: 0).coerceAtLeast(0)

            return HardwareMp4SurfacePlayerSession(
                ownedPfd = ownedPfd,
                tempFileToDelete = tempFileToDelete,
                videoTrackIndex = chosenTrack,
                decoderCodecName = decoderName,
                mime = chosenMime,
                width = logicalW,
                height = logicalH,
                encodedWidth = encW,
                encodedHeight = encH,
                frameCount = frameCount,
                loopCount = loopCount,
                totalDurationUs = totalDurationUs,
                threadId = decoderThreadSeq.incrementAndGet(),
            )
        } catch (_: Throwable) {
            try {
                ownedPfd.close()
            } catch (_: Throwable) {
            }
            return null
        } finally {
            try {
                extractor?.release()
            } catch (_: Throwable) {
            }
        }
    }

    internal fun selectDecoderCodecName(mime: String, encW: Int, encH: Int): String? {
        val infos = try {
            MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
        } catch (_: Throwable) {
            return null
        }
        if (infos.isNullOrEmpty()) return null

        for (hardwarePass in booleanArrayOf(true, false)) {
            for (info in infos) {
                if (info.isEncoder) continue
                if (Mp4VideoCodec.isHardwareCodec(info) != hardwarePass) continue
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
                    return info.name
                }
            }
        }
        return null
    }
}

private class HardwareMp4SurfacePlayerSession(
    private val ownedPfd: ParcelFileDescriptor,
    private val tempFileToDelete: File?,
    private val videoTrackIndex: Int,
    private val decoderCodecName: String,
    private val mime: String,
    override val width: Int,
    override val height: Int,
    override val encodedWidth: Int,
    override val encodedHeight: Int,
    override val frameCount: Int,
    override val loopCount: Int,
    private val totalDurationUs: Long,
    private val threadId: Int,
) : VideoAnimPlayerSession {

    private val stateLock = Any()
    private var outputSurface: Surface? = null
    private var onFrameCallback: Runnable? = null
    private var wantPlay = false
    private var surfacePrimed = false
    private var naturalLoopEnded = false
    private var closed = false
    private var generation = 0L
    private var workerThread: Thread? = null

    override fun attachOutputSurface(surface: Surface, onFrameRendered: Runnable?) {
        synchronized(stateLock) {
            if (closed) return
            if (outputSurface === surface) {
                onFrameCallback = onFrameRendered
                ensureWorkerLocked()
                return
            }
            generation++
            outputSurface = surface
            onFrameCallback = onFrameRendered
            surfacePrimed = false
            naturalLoopEnded = false
            workerThread?.interrupt()
            ensureWorkerLocked()
        }
    }

    override fun detachOutputSurface() {
        synchronized(stateLock) {
            generation++
            outputSurface = null
            onFrameCallback = null
            surfacePrimed = false
            workerThread?.interrupt()
        }
    }

    override fun setPlaying(playing: Boolean) {
        synchronized(stateLock) {
            if (closed || wantPlay == playing) return
            wantPlay = playing
            if (playing && naturalLoopEnded && loopCount == 0) {
                naturalLoopEnded = false
            }
            if (!playing) {
                workerThread?.interrupt()
            } else {
                ensureWorkerLocked()
            }
        }
    }

    override fun close() {
        val toJoin: Thread?
        synchronized(stateLock) {
            if (closed) return
            closed = true
            wantPlay = false
            generation++
            outputSurface = null
            onFrameCallback = null
            toJoin = workerThread
            toJoin?.interrupt()
        }
        // Do not block GL thread indefinitely; wait briefly so ownedPfd closes cleanly after extractor releases.
        if (toJoin != null && toJoin !== Thread.currentThread()) {
            try {
                toJoin.join(150L)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        synchronized(stateLock) {
            if (workerThread == null) {
                closeOwnedFdQuietly()
            }
        }
    }

    private fun shouldRunWorkerLocked(): Boolean {
        val surf = outputSurface
        return !closed &&
            surf != null &&
            surf.isValid &&
            !naturalLoopEnded &&
            (wantPlay || !surfacePrimed)
    }

    private fun ensureWorkerLocked() {
        if (workerThread != null || !shouldRunWorkerLocked()) {
            return
        }
        val t = Thread(
            { runDecodeWorker() },
            "EhMp4OesDec-$threadId",
        ).apply {
            isDaemon = true
        }
        workerThread = t
        t.start()
    }

    private fun runDecodeWorker() {
        try {
            Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY)
        } catch (_: Throwable) {
        }

        try {
            while (true) {
                val mySurface: Surface
                val myGen: Long
                val myCallback: Runnable?
                synchronized(stateLock) {
                    if (!shouldRunWorkerLocked()) {
                        return
                    }
                    mySurface = outputSurface ?: return
                    myGen = generation
                    myCallback = onFrameCallback
                }

                runSingleDecoderSession(mySurface, myGen, myCallback)
            }
        } finally {
            var shouldCloseFd = false
            synchronized(stateLock) {
                workerThread = null
                if (closed) {
                    shouldCloseFd = true
                } else if (shouldRunWorkerLocked()) {
                    ensureWorkerLocked()
                }
            }
            if (shouldCloseFd) {
                closeOwnedFdQuietly()
            }
        }
    }

    private fun runSingleDecoderSession(
        targetSurface: Surface,
        sessionGen: Long,
        frameCallback: Runnable?,
    ) {
        var extractor: MediaExtractor? = null
        var codec: MediaCodec? = null
        try {
            if (!targetSurface.isValid) return
            extractor = MediaExtractor()
            extractor.setDataSource(ownedPfd.fileDescriptor)
            extractor.selectTrack(videoTrackIndex)
            val trackFormat = extractor.getTrackFormat(videoTrackIndex)

            codec = try {
                MediaCodec.createByCodecName(decoderCodecName)
            } catch (_: Throwable) {
                MediaCodec.createDecoderByType(mime)
            }
            codec.configure(trackFormat, targetSurface, null, 0)
            codec.start()

            val info = MediaCodec.BufferInfo()
            var inputEos = false
            var completedLoops = 0
            var loopBasePtsUs = 0L
            var lastQueuedPtsUs = -1L
            var renderedFirstInSession = false
            var playbackStartWallNs = 0L
            var consecutiveDrops = 0

            while (true) {
                synchronized(stateLock) {
                    if (closed || generation != sessionGen || !targetSurface.isValid) {
                        return
                    }
                    if (renderedFirstInSession && !wantPlay) {
                        return
                    }
                }

                if (!inputEos) {
                    val inIdx = codec.dequeueInputBuffer(2_000L)
                    if (inIdx >= 0) {
                        val inBuf = codec.getInputBuffer(inIdx)
                        if (inBuf != null) {
                            var sampleSize = extractor.readSampleData(inBuf, 0)
                            if (sampleSize < 0) {
                                if (loopCount > 0 && completedLoops + 1 >= loopCount) {
                                    val eosPts = maxOf(0L, lastQueuedPtsUs + 1000L)
                                    codec.queueInputBuffer(
                                        inIdx,
                                        0,
                                        0,
                                        eosPts,
                                        MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                                    )
                                    inputEos = true
                                } else {
                                    // Gapless monotonic-PTS hardware loop: seek back to IDR sample 0
                                    // and offset PTS monotonically without flushing MediaCodec!
                                    completedLoops++
                                    loopBasePtsUs = maxOf(
                                        loopBasePtsUs + totalDurationUs,
                                        lastQueuedPtsUs + 1000L,
                                    )
                                    extractor.seekTo(0L, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
                                    inBuf.clear()
                                    sampleSize = extractor.readSampleData(inBuf, 0)
                                    if (sampleSize < 0) {
                                        val eosPts = maxOf(0L, lastQueuedPtsUs + 1000L)
                                        codec.queueInputBuffer(
                                            inIdx,
                                            0,
                                            0,
                                            eosPts,
                                            MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                                        )
                                        inputEos = true
                                    }
                                }
                            }
                            if (!inputEos && sampleSize >= 0) {
                                val rawSampleUs = extractor.sampleTime.coerceAtLeast(0L)
                                val monotonicPtsUs = maxOf(
                                    loopBasePtsUs + rawSampleUs,
                                    if (lastQueuedPtsUs < 0L) 0L else lastQueuedPtsUs + 500L,
                                )
                                val sampleFlags = extractor.sampleFlags
                                codec.queueInputBuffer(inIdx, 0, sampleSize, monotonicPtsUs, sampleFlags)
                                lastQueuedPtsUs = monotonicPtsUs
                                extractor.advance()
                            }
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(info, 8_000L)
                if (outIdx >= 0) {
                    val isEos = (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                    val hasFrame = info.size > 0 || !isEos

                    if (!hasFrame && isEos) {
                        codec.releaseOutputBuffer(outIdx, false)
                        synchronized(stateLock) {
                            if (generation == sessionGen) {
                                naturalLoopEnded = true
                            }
                        }
                        return
                    }

                    if (!renderedFirstInSession) {
                        codec.releaseOutputBuffer(outIdx, true)
                        renderedFirstInSession = true
                        playbackStartWallNs = System.nanoTime() - info.presentationTimeUs * 1000L
                        var exitAfterPrime = false
                        synchronized(stateLock) {
                            if (generation == sessionGen) {
                                surfacePrimed = true
                                exitAfterPrime = !wantPlay
                            } else {
                                exitAfterPrime = true
                            }
                        }
                        frameCallback?.run()
                        if (isEos) {
                            synchronized(stateLock) {
                                if (generation == sessionGen) naturalLoopEnded = true
                            }
                            return
                        }
                        if (exitAfterPrime) {
                            return
                        }
                        continue
                    }

                    val targetNs = playbackStartWallNs + info.presentationTimeUs * 1000L
                    while (true) {
                        var abortNow = false
                        synchronized(stateLock) {
                            if (closed || generation != sessionGen || !wantPlay || !targetSurface.isValid) {
                                abortNow = true
                            }
                        }
                        if (abortNow) {
                            codec.releaseOutputBuffer(outIdx, false)
                            return
                        }
                        val remainNs = targetNs - System.nanoTime()
                        if (remainNs <= 500_000L) {
                            break
                        }
                        val sleepMs = minOf(remainNs / 1_000_000L, 40L)
                        val sleepExtraNs = (remainNs % 1_000_000L).toInt().coerceIn(0, 999_999)
                        try {
                            if (sleepMs > 0L) {
                                Thread.sleep(sleepMs)
                            } else {
                                Thread.sleep(0L, sleepExtraNs)
                            }
                        } catch (_: InterruptedException) {
                            // Re-evaluate state flags at top of sleep loop.
                        }
                    }

                    val nowNs = System.nanoTime()
                    val lagNs = nowNs - targetNs
                    val shouldRender: Boolean
                    if (lagNs > STALL_REANCHOR_NS) {
                        playbackStartWallNs = nowNs - info.presentationTimeUs * 1000L
                        consecutiveDrops = 0
                        shouldRender = true
                    } else if (lagNs > MAX_DISPLAY_LAG_NS && consecutiveDrops < MAX_CONSECUTIVE_DROPS && !isEos) {
                        consecutiveDrops++
                        shouldRender = false
                    } else {
                        consecutiveDrops = 0
                        shouldRender = true
                    }

                    codec.releaseOutputBuffer(outIdx, shouldRender)
                    if (shouldRender) {
                        frameCallback?.run()
                    }
                    if (isEos) {
                        synchronized(stateLock) {
                            if (generation == sessionGen) {
                                naturalLoopEnded = true
                            }
                        }
                        return
                    }
                }
            }
        } catch (t: Throwable) {
            EnhanceLog.w("Mp4AnimPlayer decode session stopped ($mime ${encodedWidth}x$encodedHeight): ${t.message}")
            // Avoid tight retry loop if surface became invalid or hardware rejected configure.
            synchronized(stateLock) {
                if (generation == sessionGen && !surfacePrimed) {
                    naturalLoopEnded = true
                }
            }
        } finally {
            if (codec != null) {
                try {
                    codec.stop()
                } catch (_: Throwable) {
                }
                try {
                    codec.release()
                } catch (_: Throwable) {
                }
            }
            try {
                extractor?.release()
            } catch (_: Throwable) {
            }
        }
    }

    private fun closeOwnedFdQuietly() {
        try {
            ownedPfd.close()
        } catch (_: Throwable) {
        }
        try {
            tempFileToDelete?.delete()
        } catch (_: Throwable) {
        }
    }

    companion object {
        private const val MAX_DISPLAY_LAG_NS = 25_000_000L
        private const val STALL_REANCHOR_NS = 500_000_000L
        private const val MAX_CONSECUTIVE_DROPS = 4
    }
}
