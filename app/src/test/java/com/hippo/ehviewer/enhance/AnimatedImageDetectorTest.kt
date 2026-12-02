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

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class AnimatedImageDetectorTest {

    @Test
    fun distinguishesSingleFrameAndAnimatedGifs() {
        val staticGif = buildMinimalGif(frameCount = 1, includeNetscapeLoopExt = false)
        assertFalse(AnimatedImageDetector.isAnimated(staticGif))

        val animatedGif = buildMinimalGif(frameCount = 2, includeNetscapeLoopExt = true)
        assertTrue(AnimatedImageDetector.isAnimated(animatedGif))
        assertTrue(AnimatedImageDetector.isAnimatedGifOrWebp(animatedGif))
        assertArrayEquals(intArrayOf(2, 2), AnimatedImageDetector.readAnimatedCanvasSize(animatedGif))

        val animatedGif87a = buildMinimalGif(frameCount = 2, includeNetscapeLoopExt = false, version = "GIF87a")
        assertTrue(AnimatedImageDetector.isAnimated(animatedGif87a))
        assertTrue(AnimatedImageDetector.isAnimatedGifOrWebp(animatedGif87a))
    }

    @Test
    fun distinguishesStaticAndAnimatedWebp() {
        val staticVp8Webp = buildRiffWebp(
            "VP8 " to ByteArray(8),
        )
        assertFalse(AnimatedImageDetector.isAnimated(staticVp8Webp))

        val staticVp8xWebp = buildRiffWebp(
            "VP8X" to byteArrayOf(0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
            "VP8 " to ByteArray(4),
        )
        assertFalse(AnimatedImageDetector.isAnimated(staticVp8xWebp))

        val animatedVp8xWebp = buildRiffWebp(
            "VP8X" to byteArrayOf(
                0x02, 0x00, 0x00, 0x00,
                (1280 - 1).toByte(), ((1280 - 1) shr 8).toByte(), 0x00,
                (1920 - 1).toByte(), ((1920 - 1) shr 8).toByte(), 0x00,
            ),
        )
        assertTrue(AnimatedImageDetector.isAnimated(animatedVp8xWebp))
        assertTrue(AnimatedImageDetector.isAnimatedGifOrWebp(animatedVp8xWebp))
        assertArrayEquals(intArrayOf(1280, 1920), AnimatedImageDetector.readAnimatedCanvasSize(animatedVp8xWebp))

        val animatedChunkWebp = buildRiffWebp(
            "VP8X" to byteArrayOf(0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
            "ANIM" to ByteArray(6),
        )
        assertTrue(AnimatedImageDetector.isAnimated(animatedChunkWebp))
        assertTrue(AnimatedImageDetector.isAnimatedGifOrWebp(animatedChunkWebp))
    }

    @Test
    fun distinguishesStaticPngFromApngAndRejectsNonAnimatedHeaders() {
        val staticPng = buildMinimalPng(includeActl = false)
        assertFalse(AnimatedImageDetector.isAnimated(staticPng))
        assertFalse(AnimatedImageDetector.isAnimatedGifOrWebp(staticPng))

        val apng = buildMinimalPng(includeActl = true)
        assertTrue(AnimatedImageDetector.isAnimated(apng))
        assertFalse(AnimatedImageDetector.isAnimatedGifOrWebp(apng))

        val jpegHeader = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte(), 0, 16, 0x4A, 0x46, 0x49, 0x46, 0, 1)
        assertFalse(AnimatedImageDetector.isAnimated(jpegHeader))
        assertFalse(AnimatedImageDetector.isAnimated(ByteArray(4)))
        assertFalse(AnimatedImageDetector.isAnimated("GIF89a_broken".toByteArray()))
        assertNull(AnimatedImageDetector.readAnimatedCanvasSize(jpegHeader))
    }

    private fun buildMinimalGif(
        frameCount: Int,
        includeNetscapeLoopExt: Boolean,
        version: String = "GIF89a",
    ): ByteArray {
        val out = ByteArrayOutputStream()
        out.write(version.toByteArray(Charsets.US_ASCII))
        // Logical Screen Descriptor: 2x2, no GCT
        out.write(byteArrayOf(2, 0, 2, 0, 0x00, 0, 0))
        if (includeNetscapeLoopExt) {
            out.write(0x21)
            out.write(0xFF)
            out.write(11)
            out.write("NETSCAPE2.0".toByteArray(Charsets.US_ASCII))
            out.write(3)
            out.write(byteArrayOf(1, 0, 0))
            out.write(0)
        }
        repeat(frameCount) {
            // Image Descriptor (9 bytes + LZW code size + 1 sub-block + terminator)
            out.write(0x2C)
            out.write(byteArrayOf(0, 0, 0, 0, 1, 0, 1, 0, 0x00))
            out.write(0x02) // LZW min code size
            out.write(0x02) // sub-block length
            out.write(byteArrayOf(0x4C, 0x01))
            out.write(0x00) // sub-block terminator
        }
        out.write(0x3B)
        return out.toByteArray()
    }

    private fun buildRiffWebp(vararg chunks: Pair<String, ByteArray>): ByteArray {
        val body = ByteArrayOutputStream()
        body.write("WEBP".toByteArray(Charsets.US_ASCII))
        val hdr = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        for ((tag, data) in chunks) {
            hdr.clear()
            hdr.put(tag.toByteArray(Charsets.US_ASCII))
            hdr.putInt(data.size)
            body.write(hdr.array())
            body.write(data)
            if ((data.size and 1) != 0) {
                body.write(0)
            }
        }
        val bodyBytes = body.toByteArray()
        val full = ByteBuffer.allocate(8 + bodyBytes.size).order(ByteOrder.LITTLE_ENDIAN)
        full.put("RIFF".toByteArray(Charsets.US_ASCII))
        full.putInt(bodyBytes.size)
        full.put(bodyBytes)
        return full.array()
    }

    private fun buildMinimalPng(includeActl: Boolean): ByteArray {
        val out = ByteArrayOutputStream()
        out.write(byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A))
        writePngChunk(out, "IHDR", ByteArray(13))
        if (includeActl) {
            writePngChunk(out, "acTL", ByteArray(8))
        }
        writePngChunk(out, "IDAT", byteArrayOf(1, 2, 3, 4))
        writePngChunk(out, "IEND", ByteArray(0))
        return out.toByteArray()
    }

    private fun writePngChunk(out: ByteArrayOutputStream, type: String, payload: ByteArray) {
        val lenBuf = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(payload.size).array()
        out.write(lenBuf)
        out.write(type.toByteArray(Charsets.US_ASCII))
        out.write(payload)
        out.write(ByteArray(4)) // CRC placeholder
    }
}
