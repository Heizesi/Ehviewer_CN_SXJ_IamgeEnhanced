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

import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.channels.FileChannel

data class AnimatedStreamProbe @JvmOverloads constructor(
    val animatedGifOrWebp: Boolean,
    val isJvmPayload: Boolean,
    val width: Int,
    val height: Int,
    val byteLength: Long,
    val isMp4Video: Boolean = false,
) {
    val animatedOrVideo: Boolean
        get() = animatedGifOrWebp || isMp4Video
}

/**
 * Header-level animated container detector and canvas metadata helper for GIF, WebP, and APNG payloads.
 */
object AnimatedImageDetector {

    private val JVM_ANIM_MAGIC = byteArrayOf(
        'E'.code.toByte(),
        'H'.code.toByte(),
        'A'.code.toByte(),
        'N'.code.toByte(),
        'I'.code.toByte(),
        'M'.code.toByte(),
        '1'.code.toByte(),
        0,
    )

    private val PNG_SIGNATURE = byteArrayOf(
        0x89.toByte(),
        0x50,
        0x4E,
        0x47,
        0x0D,
        0x0A,
        0x1A,
        0x0A,
    )

    @JvmStatic
    @JvmOverloads
    fun isAnimated(bytes: ByteArray, length: Int = bytes.size): Boolean {
        val safeLen = length.coerceIn(0, bytes.size)
        if (safeLen < 12) {
            return false
        }
        return when {
            hasJvmAnimHeader(bytes, safeLen) -> true
            isGifHeader(bytes, safeLen) -> hasMultipleGifFrames(bytes, safeLen)
            isWebpHeader(bytes, safeLen) -> hasAnimatedWebpChunk(bytes, safeLen)
            isPngHeader(bytes, safeLen) -> hasApngControlChunk(bytes, safeLen)
            else -> false
        }
    }

    /**
     * Returns `true` only for multi-frame GIF, animated WebP, and internal JVM test animation
     * payloads (excluding APNG, which Android `ImageDecoder` decodes as a static `BitmapDrawable`).
     */
    @JvmStatic
    @JvmOverloads
    fun isAnimatedGifOrWebp(bytes: ByteArray, length: Int = bytes.size): Boolean {
        val safeLen = length.coerceIn(0, bytes.size)
        if (safeLen < 12) {
            return false
        }
        return when {
            hasJvmAnimHeader(bytes, safeLen) -> true
            isGifHeader(bytes, safeLen) -> hasMultipleGifFrames(bytes, safeLen)
            isWebpHeader(bytes, safeLen) -> hasAnimatedWebpChunk(bytes, safeLen)
            else -> false
        }
    }

    @JvmStatic
    @JvmOverloads
    fun isJvmAnimPayload(bytes: ByteArray, length: Int = bytes.size): Boolean {
        val safeLen = length.coerceIn(0, bytes.size)
        return hasJvmAnimHeader(bytes, safeLen) || Mp4VideoCodec.isJvmMp4Payload(bytes, safeLen)
    }

    @JvmStatic
    @JvmOverloads
    fun isMp4Video(bytes: ByteArray, length: Int = bytes.size): Boolean {
        return Mp4VideoCodec.isIsoMp4Header(bytes, length)
    }

    @JvmStatic
    @JvmOverloads
    fun isAnimatedOrVideo(bytes: ByteArray, length: Int = bytes.size): Boolean {
        return isMp4Video(bytes, length) || isAnimatedGifOrWebp(bytes, length)
    }

    /**
     * Reads canvas `(width, height)` from animated GIF (`GIF87a`/`GIF89a`), animated WebP (`VP8X`),
     * super-resolved `.mp4` (`EHMP4M1\0` trailer), or internal JVM test animation payloads (`EHANIM1\0`),
     * returning `null` if unknown/invalid.
     */
    @JvmStatic
    @JvmOverloads
    fun readAnimatedCanvasSize(bytes: ByteArray, length: Int = bytes.size): IntArray? {
        val safeLen = length.coerceIn(0, bytes.size)
        if (Mp4VideoCodec.isIsoMp4Header(bytes, safeLen)) {
            Mp4VideoCodec.readTrailerMeta(bytes, safeLen)?.let { meta ->
                return intArrayOf(meta.logicalWidth, meta.logicalHeight)
            }
            if (Mp4VideoCodec.isJvmMp4Payload(bytes, safeLen)) {
                val ftypSize = Mp4VideoCodec.readInt32Be(bytes, 0)
                if (safeLen >= ftypSize + 24) {
                    val w = readInt32Be(bytes, ftypSize + 16)
                    val h = readInt32Be(bytes, ftypSize + 20)
                    return if (w > 0 && h > 0) intArrayOf(w, h) else null
                }
            }
        }
        if (hasJvmAnimHeader(bytes, safeLen)) {
            val w = readInt32Be(bytes, 8)
            val h = readInt32Be(bytes, 12)
            return if (w > 0 && h > 0) intArrayOf(w, h) else null
        }
        if (isGifHeader(bytes, safeLen)) {
            val w = (bytes[6].toInt() and 0xFF) or ((bytes[7].toInt() and 0xFF) shl 8)
            val h = (bytes[8].toInt() and 0xFF) or ((bytes[9].toInt() and 0xFF) shl 8)
            return if (w > 0 && h > 0) intArrayOf(w, h) else null
        }
        if (isWebpHeader(bytes, safeLen)) {
            var pos = 12L
            val limit = safeLen.toLong()
            while (pos + 8L <= limit) {
                val idx = pos.toInt()
                val chunkSize = (bytes[idx + 4].toLong() and 0xFFL) or
                    ((bytes[idx + 5].toLong() and 0xFFL) shl 8) or
                    ((bytes[idx + 6].toLong() and 0xFFL) shl 16) or
                    ((bytes[idx + 7].toLong() and 0xFFL) shl 24)
                val dataOffset = pos + 8L
                val paddedSize = chunkSize + (chunkSize and 1L)
                if (paddedSize < 0L || dataOffset + paddedSize > limit) {
                    break
                }
                if (matchesFourCc(bytes, idx, 'V', 'P', '8', 'X') && chunkSize >= 10L) {
                    val d = dataOffset.toInt()
                    val wMinusOne = (bytes[d + 4].toInt() and 0xFF) or
                        ((bytes[d + 5].toInt() and 0xFF) shl 8) or
                        ((bytes[d + 6].toInt() and 0xFF) shl 16)
                    val hMinusOne = (bytes[d + 7].toInt() and 0xFF) or
                        ((bytes[d + 8].toInt() and 0xFF) shl 8) or
                        ((bytes[d + 9].toInt() and 0xFF) shl 16)
                    val w = wMinusOne + 1
                    val h = hMinusOne + 1
                    return if (w > 0 && h > 0) intArrayOf(w, h) else null
                }
                pos = dataOffset + paddedSize
            }
        }
        return null
    }

    private fun hasJvmAnimHeader(bytes: ByteArray, length: Int): Boolean {
        if (length < 24) return false
        for (i in JVM_ANIM_MAGIC.indices) {
            if (bytes[i] != JVM_ANIM_MAGIC[i]) {
                return false
            }
        }
        val frameCount = readInt32Be(bytes, 20)
        return frameCount >= 2
    }

    private fun readInt32Be(bytes: ByteArray, offset: Int): Int {
        return ((bytes[offset].toInt() and 0xFF) shl 24) or
            ((bytes[offset + 1].toInt() and 0xFF) shl 16) or
            ((bytes[offset + 2].toInt() and 0xFF) shl 8) or
            (bytes[offset + 3].toInt() and 0xFF)
    }

    private fun isGifHeader(bytes: ByteArray, length: Int): Boolean {
        if (length < 13) return false
        if (bytes[0] != 'G'.code.toByte() || bytes[1] != 'I'.code.toByte() || bytes[2] != 'F'.code.toByte()) {
            return false
        }
        if (bytes[3] != '8'.code.toByte() || bytes[5] != 'a'.code.toByte()) {
            return false
        }
        return bytes[4] == '7'.code.toByte() || bytes[4] == '9'.code.toByte()
    }

    private fun hasMultipleGifFrames(bytes: ByteArray, length: Int): Boolean {
        val packed = bytes[10].toInt() and 0xFF
        var pos = 13
        if ((packed and 0x80) != 0) {
            val gctBytes = 3 * (1 shl ((packed and 0x07) + 1))
            if (pos + gctBytes > length) {
                return false
            }
            pos += gctBytes
        }

        var frameCount = 0
        while (pos < length) {
            when (bytes[pos++].toInt() and 0xFF) {
                0x3B -> break // GIF trailer
                0x21 -> {
                    // Extension introducer + 1-byte label + sub-blocks
                    if (pos >= length) break
                    pos++
                    pos = skipGifSubBlocks(bytes, pos, length)
                    if (pos < 0) break
                }
                0x2C -> {
                    // Image descriptor
                    frameCount++
                    if (frameCount >= 2) {
                        return true
                    }
                    if (pos + 9 > length) break
                    val localPacked = bytes[pos + 8].toInt() and 0xFF
                    pos += 9
                    if ((localPacked and 0x80) != 0) {
                        val lctBytes = 3 * (1 shl ((localPacked and 0x07) + 1))
                        if (pos + lctBytes > length) break
                        pos += lctBytes
                    }
                    // LZW minimum code size byte
                    if (pos >= length) break
                    pos++
                    pos = skipGifSubBlocks(bytes, pos, length)
                    if (pos < 0) break
                }
                else -> break
            }
        }
        return false
    }

    private fun skipGifSubBlocks(bytes: ByteArray, startPos: Int, length: Int): Int {
        var pos = startPos
        while (pos < length) {
            val blockSize = bytes[pos++].toInt() and 0xFF
            if (blockSize == 0) {
                return pos
            }
            if (pos + blockSize > length) {
                return -1
            }
            pos += blockSize
        }
        return -1
    }

    private fun isWebpHeader(bytes: ByteArray, length: Int): Boolean {
        if (length < 12) return false
        return matchesFourCc(bytes, 0, 'R', 'I', 'F', 'F') &&
            matchesFourCc(bytes, 8, 'W', 'E', 'B', 'P')
    }

    private fun hasAnimatedWebpChunk(bytes: ByteArray, length: Int): Boolean {
        var pos = 12L
        val limit = length.toLong()
        while (pos + 8L <= limit) {
            val idx = pos.toInt()
            val chunkSize = (bytes[idx + 4].toLong() and 0xFFL) or
                ((bytes[idx + 5].toLong() and 0xFFL) shl 8) or
                ((bytes[idx + 6].toLong() and 0xFFL) shl 16) or
                ((bytes[idx + 7].toLong() and 0xFFL) shl 24)
            val dataOffset = pos + 8L
            if (matchesFourCc(bytes, idx, 'V', 'P', '8', 'X')) {
                if (dataOffset < limit && (bytes[dataOffset.toInt()].toInt() and 0x02) != 0) {
                    return true
                }
            } else if (
                matchesFourCc(bytes, idx, 'A', 'N', 'I', 'M') ||
                matchesFourCc(bytes, idx, 'A', 'N', 'M', 'F')
            ) {
                return true
            }

            val paddedSize = chunkSize + (chunkSize and 1L)
            if (paddedSize < 0L || dataOffset + paddedSize > limit) {
                break
            }
            pos = dataOffset + paddedSize
        }
        return false
    }

    private fun isPngHeader(bytes: ByteArray, length: Int): Boolean {
        if (length < PNG_SIGNATURE.size) return false
        for (i in PNG_SIGNATURE.indices) {
            if (bytes[i] != PNG_SIGNATURE[i]) {
                return false
            }
        }
        return true
    }

    private fun hasApngControlChunk(bytes: ByteArray, length: Int): Boolean {
        var pos = PNG_SIGNATURE.size.toLong()
        val limit = length.toLong()
        while (pos + 8L <= limit) {
            val idx = pos.toInt()
            val chunkLen = ((bytes[idx].toLong() and 0xFFL) shl 24) or
                ((bytes[idx + 1].toLong() and 0xFFL) shl 16) or
                ((bytes[idx + 2].toLong() and 0xFFL) shl 8) or
                (bytes[idx + 3].toLong() and 0xFFL)

            if (matchesFourCc(bytes, idx + 4, 'a', 'c', 'T', 'L')) {
                return true
            }
            if (
                matchesFourCc(bytes, idx + 4, 'I', 'D', 'A', 'T') ||
                matchesFourCc(bytes, idx + 4, 'I', 'E', 'N', 'D')
            ) {
                break
            }

            if (chunkLen < 0L || pos + 12L + chunkLen > limit) {
                break
            }
            pos += 12L + chunkLen
        }
        return false
    }

    /**
     * Probes a [File] without reading the full container into heap memory (64-byte fast path for
     * animated WebP, streaming block-skip for GIF).
     */
    @JvmStatic
    fun inspectAnimatedFile(file: File): AnimatedStreamProbe? {
        if (!file.isFile || file.length() < 12L) {
            return null
        }
        return try {
            FileInputStream(file).use { inspectAnimatedStream(it) }
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * Probes a [FileInputStream] via its [FileChannel] and always rewinds channel position to 0.
     */
    @JvmStatic
    fun inspectAnimatedStream(fis: FileInputStream): AnimatedStreamProbe? {
        val ch = try {
            fis.channel
        } catch (_: Throwable) {
            return null
        }
        return try {
            val totalSize = ch.size()
            if (totalSize < 12L) {
                return AnimatedStreamProbe(false, false, 0, 0, totalSize)
            }
            val headLen = minOf(totalSize, 4096L).toInt()
            val head = ByteArray(headLen)
            ch.position(0L)
            var readTotal = 0
            val bb = ByteBuffer.wrap(head)
            while (bb.hasRemaining()) {
                val n = ch.read(bb)
                if (n <= 0) break
                readTotal += n
            }
            if (readTotal < 12) {
                return AnimatedStreamProbe(false, false, 0, 0, totalSize)
            }
            if (Mp4VideoCodec.isIsoMp4Header(head, readTotal)) {
                val isJvmMp4 = Mp4VideoCodec.isJvmMp4Payload(head, readTotal)
                val trailer = Mp4VideoCodec.readTrailerMeta(ch, totalSize)
                val dims = when {
                    trailer != null -> intArrayOf(trailer.logicalWidth, trailer.logicalHeight)
                    isJvmMp4 -> readAnimatedCanvasSize(head, readTotal)
                    else -> Mp4VideoCodec.probeMp4CanvasSizeFromExtractor(fis)
                }
                val w = dims?.get(0) ?: 0
                val h = dims?.get(1) ?: 0
                return AnimatedStreamProbe(
                    animatedGifOrWebp = false,
                    isJvmPayload = isJvmMp4,
                    width = w,
                    height = h,
                    byteLength = totalSize,
                    isMp4Video = w > 0 && h > 0,
                )
            }
            if (hasJvmAnimHeader(head, readTotal)) {
                val w = readInt32Be(head, 8)
                val h = readInt32Be(head, 12)
                return AnimatedStreamProbe(w > 0 && h > 0, true, w, h, totalSize)
            }
            if (isWebpHeader(head, readTotal)) {
                val anim = hasAnimatedWebpChunk(head, readTotal)
                val size = if (anim) readAnimatedCanvasSize(head, readTotal) else null
                val w = size?.get(0) ?: 0
                val h = size?.get(1) ?: 0
                return AnimatedStreamProbe(anim && w > 0 && h > 0, false, w, h, totalSize)
            }
            if (isGifHeader(head, readTotal)) {
                val w = (head[6].toInt() and 0xFF) or ((head[7].toInt() and 0xFF) shl 8)
                val h = (head[8].toInt() and 0xFF) or ((head[9].toInt() and 0xFF) shl 8)
                val multi = if (readTotal.toLong() == totalSize) {
                    hasMultipleGifFrames(head, readTotal)
                } else {
                    hasMultipleGifFramesInChannel(ch, totalSize, head, readTotal)
                }
                return AnimatedStreamProbe(multi && w > 0 && h > 0, false, w, h, totalSize)
            }
            AnimatedStreamProbe(false, false, 0, 0, totalSize)
        } catch (_: Throwable) {
            null
        } finally {
            try {
                ch.position(0L)
            } catch (_: Throwable) {
            }
        }
    }

    private fun hasMultipleGifFramesInChannel(
        ch: FileChannel,
        totalSize: Long,
        head: ByteArray,
        headLen: Int,
    ): Boolean {
        val scratch = ByteBuffer.allocate(16)
        fun readByteAt(pos: Long): Int {
            if (pos < 0L || pos >= totalSize) return -1
            if (pos < headLen) return head[pos.toInt()].toInt() and 0xFF
            scratch.clear().limit(1)
            val n = ch.read(scratch, pos)
            return if (n == 1) (scratch.get(0).toInt() and 0xFF) else -1
        }
        fun skipSubBlocksChannel(startPos: Long): Long {
            var pos = startPos
            while (pos < totalSize) {
                val blockSize = readByteAt(pos++)
                if (blockSize < 0) return -1L
                if (blockSize == 0) return pos
                if (pos + blockSize > totalSize) return -1L
                pos += blockSize.toLong()
            }
            return -1L
        }

        val packed = readByteAt(10L)
        if (packed < 0) return false
        var pos = 13L
        if ((packed and 0x80) != 0) {
            val gctBytes = 3L * (1L shl ((packed and 0x07) + 1))
            if (pos + gctBytes > totalSize) return false
            pos += gctBytes
        }
        var frameCount = 0
        while (pos < totalSize) {
            when (readByteAt(pos++)) {
                0x3B, -1 -> break
                0x21 -> {
                    if (pos >= totalSize) break
                    pos++
                    pos = skipSubBlocksChannel(pos)
                    if (pos < 0L) break
                }
                0x2C -> {
                    frameCount++
                    if (frameCount >= 2) return true
                    if (pos + 9L > totalSize) break
                    val localPacked = readByteAt(pos + 8L)
                    if (localPacked < 0) break
                    pos += 9L
                    if ((localPacked and 0x80) != 0) {
                        val lctBytes = 3L * (1L shl ((localPacked and 0x07) + 1))
                        if (pos + lctBytes > totalSize) break
                        pos += lctBytes
                    }
                    if (pos >= totalSize) break
                    pos++
                    pos = skipSubBlocksChannel(pos)
                    if (pos < 0L) break
                }
                else -> break
            }
        }
        return false
    }

    private fun matchesFourCc(
        bytes: ByteArray,
        offset: Int,
        c0: Char,
        c1: Char,
        c2: Char,
        c3: Char,
    ): Boolean {
        return bytes[offset] == c0.code.toByte() &&
            bytes[offset + 1] == c1.code.toByte() &&
            bytes[offset + 2] == c2.code.toByte() &&
            bytes[offset + 3] == c3.code.toByte()
    }
}
