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
import android.os.ParcelFileDescriptor
import java.io.File
import java.io.FileInputStream
import java.io.OutputStream

/**
 * JNI bridge for the Wave 5 ultra-fast lossless `EHIMG1` local offline cache format
 * (`sr_ehimg.cpp` + BSD-2-Clause LZ4 v1.10.0).
 *
 * Pixel formats (100% mathematically lossless):
 * - [FMT_LUMA8] (1 B/px): Monochrome manga pages
 * - [FMT_RGB24] (3 B/px): Opaque color anime/manga pages
 * - [FMT_RGBA32] (4 B/px): Transparent images with full alpha channel
 */
object NativeEhimgBridge {

    const val EXTENSION = "ehimg"
    const val FMT_AUTO = 0
    const val FMT_LUMA8 = 1
    const val FMT_RGB24 = 2
    const val FMT_RGBA32 = 3
    private const val HEADER_SIZE = 32

    @Volatile
    private var nativeProbeState: Int = 0 // 0=unknown, 1=available, -1=unavailable

    sealed class StreamDecodeResult {
        object NotEhimg : StreamDecodeResult()
        object RejectedOrFailed : StreamDecodeResult()
        data class Decoded(val bitmap: Bitmap) : StreamDecodeResult()
    }

    private val MAGIC = byteArrayOf(
        'E'.code.toByte(),
        'H'.code.toByte(),
        'I'.code.toByte(),
        'M'.code.toByte(),
        'G'.code.toByte(),
        '1'.code.toByte(),
        0,
        0,
    )

    @JvmStatic
    fun hasMagicHeader(bytes: ByteArray?): Boolean {
        if (bytes == null || bytes.size < MAGIC.size) return false
        for (i in MAGIC.indices) {
            if (bytes[i] != MAGIC[i]) return false
        }
        return true
    }

    /**
     * Pure-JVM parser for the 32-byte `EHIMG1` header returning `[width, height, pixelFormat]`,
     * or `null` if [bytes] is not a valid `EHIMG1` header.
     */
    @JvmStatic
    fun parseHeaderMeta(bytes: ByteArray?): IntArray? {
        if (bytes == null || bytes.size < HEADER_SIZE || !hasMagicHeader(bytes)) return null
        val w = readLe32(bytes, 8)
        val h = readLe32(bytes, 12)
        val fmt = readLe32(bytes, 16)
        val sh = readLe32(bytes, 20)
        val sc = readLe32(bytes, 24)
        val flags = readLe32(bytes, 28)
        if (w <= 0 || h <= 0 || w > 16384 || h > 16384) return null
        if (fmt !in FMT_LUMA8..FMT_RGBA32) return null
        if (sh <= 0 || sh > h) return null
        val expectedStrips = (h + sh - 1) / sh
        if (sc != expectedStrips) return null
        if ((flags and 1.inv()) != 0) return null
        return intArrayOf(w, h, fmt)
    }

    private fun readLe32(b: ByteArray, off: Int): Int {
        return (b[off].toInt() and 0xFF) or
            ((b[off + 1].toInt() and 0xFF) shl 8) or
            ((b[off + 2].toInt() and 0xFF) shl 16) or
            ((b[off + 3].toInt() and 0xFF) shl 24)
    }

    @JvmStatic
    fun isAvailable(): Boolean {
        val st = nativeProbeState
        if (st != 0) return st > 0
        return try {
            NativeTileBridge.ensureLoaded()
            nativeProbeFdHeader(-1, IntArray(3))
            nativeProbeState = 1
            true
        } catch (_: UnsatisfiedLinkError) {
            nativeProbeState = -1
            false
        } catch (_: Throwable) {
            nativeProbeState = -1
            false
        }
    }

    @JvmStatic
    fun isEhimgFilename(name: String?): Boolean {
        if (name.isNullOrBlank()) return false
        return name.lowercase().endsWith(".$EXTENSION")
    }

    @JvmStatic
    fun selectPixelFormat(knownOpaque: Boolean, knownMonochrome: Boolean): Int {
        if (!knownOpaque) return FMT_RGBA32
        return if (knownMonochrome) FMT_LUMA8 else FMT_RGB24
    }

    @JvmStatic
    fun encodeBitmapToFile(
        srcBitmap: Bitmap,
        outFile: File,
        pixelFormat: Int,
    ): Long {
        if (srcBitmap.isRecycled) return -1L
        return try {
            NativeTileBridge.ensureLoaded()
            nativeEncodeBitmapToFile(srcBitmap, outFile.absolutePath, pixelFormat)
        } catch (_: UnsatisfiedLinkError) {
            -1L
        }
    }

    @JvmStatic
    fun encodeBitmapToBytes(
        srcBitmap: Bitmap,
        pixelFormat: Int,
    ): ByteArray? {
        if (srcBitmap.isRecycled) return null
        return try {
            NativeTileBridge.ensureLoaded()
            nativeEncodeBitmapToBytes(srcBitmap, pixelFormat)
        } catch (_: UnsatisfiedLinkError) {
            null
        }
    }

    @JvmStatic
    @JvmOverloads
    fun encodeBitmapToStream(
        srcBitmap: Bitmap,
        outStream: OutputStream,
        pixelFormat: Int = FMT_AUTO,
        knownOpaque: Boolean = !srcBitmap.hasAlpha(),
    ): Boolean {
        if (srcBitmap.isRecycled) return false
        return try {
            NativeTileBridge.ensureLoaded()
            nativeEncodeBitmapToStream(srcBitmap, outStream, pixelFormat, knownOpaque)
        } catch (_: UnsatisfiedLinkError) {
            false
        } catch (_: Throwable) {
            false
        }
    }

    /**
     * Zero-heap-copy `FileInputStream` probe + validated `mmap` decode.
     * Uses `pread(..., 0)` so non-`EHIMG1` streams preserve their file offset at `0` untouched.
     */
    @JvmStatic
    fun decodeFileStreamChecked(
        fis: FileInputStream,
        validator: (width: Int, height: Int, pixelFormat: Int) -> Boolean,
    ): StreamDecodeResult {
        if (!isAvailable()) return StreamDecodeResult.NotEhimg
        return try {
            ParcelFileDescriptor.dup(fis.fd).use { dup ->
                val fd = dup.fd
                val meta = IntArray(3)
                if (!nativeProbeFdHeader(fd, meta)) {
                    return StreamDecodeResult.NotEhimg
                }
                val w = meta[0]
                val h = meta[1]
                val fmt = meta[2]
                if (w <= 0 || h <= 0 || !validator(w, h, fmt)) {
                    return StreamDecodeResult.RejectedOrFailed
                }
                val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                bmp.setHasAlpha(fmt == FMT_RGBA32)
                if (!nativeDecodeFdIntoBitmap(fd, bmp)) {
                    if (!bmp.isRecycled) bmp.recycle()
                    return StreamDecodeResult.RejectedOrFailed
                }
                StreamDecodeResult.Decoded(bmp)
            }
        } catch (_: OutOfMemoryError) {
            StreamDecodeResult.RejectedOrFailed
        } catch (_: Throwable) {
            StreamDecodeResult.NotEhimg
        }
    }

    @JvmStatic
    fun decodeFileStream(fis: FileInputStream): Bitmap? {
        return try {
            NativeTileBridge.ensureLoaded()
            val pfd = ParcelFileDescriptor.dup(fis.fd)
            pfd.use { dup ->
                val fd = dup.fd
                val meta = IntArray(3)
                if (!nativeProbeFdHeader(fd, meta)) {
                    return null
                }
                val w = meta[0]
                val h = meta[1]
                val fmt = meta[2]
                if (w <= 0 || h <= 0) return null
                val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                bmp.setHasAlpha(fmt == FMT_RGBA32)
                if (!nativeDecodeFdIntoBitmap(fd, bmp)) {
                    bmp.recycle()
                    return null
                }
                bmp
            }
        } catch (_: UnsatisfiedLinkError) {
            null
        } catch (_: OutOfMemoryError) {
            null
        } catch (_: Throwable) {
            null
        }
    }

    @JvmStatic
    fun decodeFile(file: File): Bitmap? {
        if (!file.isFile || file.length() < 32L) return null
        return try {
            NativeTileBridge.ensureLoaded()
            val meta = IntArray(3)
            if (!nativeProbeFileHeader(file.absolutePath, meta)) {
                return null
            }
            val w = meta[0]
            val h = meta[1]
            val fmt = meta[2]
            if (w <= 0 || h <= 0) return null
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            bmp.setHasAlpha(fmt == FMT_RGBA32)
            if (!nativeDecodeFileIntoBitmap(file.absolutePath, bmp)) {
                bmp.recycle()
                return null
            }
            bmp
        } catch (_: UnsatisfiedLinkError) {
            null
        } catch (_: OutOfMemoryError) {
            null
        } catch (_: Throwable) {
            null
        }
    }

    @JvmStatic
    fun decodeBytes(bytes: ByteArray?): Bitmap? {
        if (!hasMagicHeader(bytes) || bytes == null) return null
        return try {
            NativeTileBridge.ensureLoaded()
            val meta = IntArray(3)
            if (!nativeProbeBytesHeader(bytes, meta)) {
                return null
            }
            val w = meta[0]
            val h = meta[1]
            val fmt = meta[2]
            if (w <= 0 || h <= 0) return null
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            bmp.setHasAlpha(fmt == FMT_RGBA32)
            if (!nativeDecodeBytesIntoBitmap(bytes, bmp)) {
                bmp.recycle()
                return null
            }
            bmp
        } catch (_: UnsatisfiedLinkError) {
            null
        } catch (_: OutOfMemoryError) {
            null
        } catch (_: Throwable) {
            null
        }
    }

    @JvmStatic
    external fun nativeEncodeBitmapToFile(srcBitmap: Bitmap, outPath: String, pixelFormat: Int): Long

    @JvmStatic
    external fun nativeEncodeBitmapToStream(
        srcBitmap: Bitmap,
        outStream: OutputStream,
        pixelFormat: Int,
        knownOpaque: Boolean,
    ): Boolean

    @JvmStatic
    external fun nativeEncodeBitmapToBytes(srcBitmap: Bitmap, pixelFormat: Int): ByteArray?

    @JvmStatic
    external fun nativeProbeFdHeader(fd: Int, outMeta3: IntArray): Boolean

    @JvmStatic
    external fun nativeProbeFileHeader(path: String, outMeta3: IntArray): Boolean

    @JvmStatic
    external fun nativeProbeBytesHeader(bytes: ByteArray, outMeta3: IntArray): Boolean

    @JvmStatic
    external fun nativeDecodeFdIntoBitmap(fd: Int, dstBitmap: Bitmap): Boolean

    @JvmStatic
    external fun nativeDecodeFileIntoBitmap(path: String, dstBitmap: Bitmap): Boolean

    @JvmStatic
    external fun nativeDecodeBytesIntoBitmap(bytes: ByteArray, dstBitmap: Bitmap): Boolean
}
