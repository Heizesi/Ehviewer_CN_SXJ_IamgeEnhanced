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
    const val FMT_LUMA8 = 1
    const val FMT_RGB24 = 2
    const val FMT_RGBA32 = 3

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
