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
        return hasJvmAnimHeader(bytes, safeLen)
    }

    /**
     * Reads canvas `(width, height)` from animated GIF (`GIF87a`/`GIF89a`), animated WebP (`VP8X`),
     * or internal JVM test animation payloads (`EHANIM1\0`), returning `null` if unknown/invalid.
     */
    @JvmStatic
    @JvmOverloads
    fun readAnimatedCanvasSize(bytes: ByteArray, length: Int = bytes.size): IntArray? {
        val safeLen = length.coerceIn(0, bytes.size)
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
