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
import android.os.Build
import androidx.annotation.RequiresApi
import com.hippo.Native
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Zero-GC JNI bridge into `libehviewer.so` (`sr_tile.cpp`).
 *
 * All JNI calls pass native-order Direct [ByteBuffer]s rather than `.asFloatBuffer()` views,
 * because Android ART's `ByteBufferAsFloatBuffer` returns NULL from `GetDirectBufferAddress`.
 */
object NativeTileBridge {

    @Volatile
    private var initialized = false

    @JvmStatic
    fun ensureLoaded() {
        if (!initialized) {
            synchronized(this) {
                if (!initialized) {
                    Native.initialize()
                    initialized = true
                }
            }
        }
    }

    /**
     * Ensures [src] is a software `ARGB_8888` bitmap suitable for `AndroidBitmap_lockPixels`.
     * Returns `(bitmap, ownedCopy)` where `ownedCopy` tells the caller whether it must recycle
     * the returned bitmap after processing.
     */
    @JvmStatic
    fun ensureSoftwareArgb8888(src: Bitmap): PreparedBitmap {
        val isHardware = Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && Api26BitmapHelper.isHardware(src)
        if (!isHardware && src.config == Bitmap.Config.ARGB_8888) {
            return PreparedBitmap(src, ownedByCaller = false)
        }
        val copy = src.copy(Bitmap.Config.ARGB_8888, false)
            ?: throw OutOfMemoryError("Failed to convert ${src.width}x${src.height} bitmap to ARGB_8888")
        return PreparedBitmap(copy, ownedByCaller = true)
    }

    data class PreparedBitmap(
        val bitmap: Bitmap,
        val ownedByCaller: Boolean,
    ) : Closeable {
        override fun close() {
            if (ownedByCaller && !bitmap.isRecycled) {
                bitmap.recycle()
            }
        }
    }

    const val BUFFER_FORMAT_NCHW_FP32 = 0
    const val BUFFER_FORMAT_NCHW_FP16 = 1
    const val BUFFER_FORMAT_NHWC_FP16 = 2
    const val BUFFER_FORMAT_NHWC_UINT8 = 3
    const val BUFFER_FORMAT_NHWC_FP32 = 4
    const val BUFFER_FORMAT_NCHW_UINT8 = 5
    const val BUFFER_FORMAT_NHWC_UINT8_LUMA = 6

    @JvmStatic
    fun bytesPerChannel(bufferFormat: Int): Int = when (bufferFormat) {
        BUFFER_FORMAT_NHWC_UINT8, BUFFER_FORMAT_NCHW_UINT8, BUFFER_FORMAT_NHWC_UINT8_LUMA -> 1
        BUFFER_FORMAT_NCHW_FP16, BUFFER_FORMAT_NHWC_FP16 -> 2
        else -> 4
    }

    @JvmStatic
    fun channelsPerPixel(bufferFormat: Int): Int =
        if (bufferFormat == BUFFER_FORMAT_NHWC_UINT8_LUMA) 1 else 3

    @JvmStatic
    fun isNhwcFormat(bufferFormat: Int): Boolean =
        bufferFormat == BUFFER_FORMAT_NHWC_FP16 ||
            bufferFormat == BUFFER_FORMAT_NHWC_UINT8 ||
            bufferFormat == BUFFER_FORMAT_NHWC_FP32 ||
            bufferFormat == BUFFER_FORMAT_NHWC_UINT8_LUMA
    /**
     * Reusable direct NCHW/NHWC FP32/FP16/UINT8 double-buffered slots + C++ dual-strip blending workspace.
     */
    class Workspace @JvmOverloads constructor(
        val tileSize: Int,
        val overlapOut: Int,
        maxOutputWidth: Int,
        val scale: Int = EnhanceConfig.FIXED_SCALE,
        val rawNativeScale: Int = scale,
        effectiveTileOutSize: Int = tileSize * scale,
        val inputBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
        val rawOutputBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
    ) : Closeable {
        companion object {
            const val SLOT_COUNT = 2
        }

        class BufferSlot(
            inputByteCount: Int,
            outputByteCount: Int,
            rawOutputByteCount: Int,
            shareModelOutputWithOutput: Boolean,
        ) {
            val inputByteBuffer: ByteBuffer =
                ByteBuffer.allocateDirect(inputByteCount).order(ByteOrder.nativeOrder())
            val outputByteBuffer: ByteBuffer =
                ByteBuffer.allocateDirect(outputByteCount).order(ByteOrder.nativeOrder())
            val modelOutputByteBuffer: ByteBuffer =
                if (shareModelOutputWithOutput) outputByteBuffer
                else ByteBuffer.allocateDirect(rawOutputByteCount).order(ByteOrder.nativeOrder())
        }

        val tileOutSize: Int = effectiveTileOutSize
        val rawTileOutSize: Int = tileSize * rawNativeScale
        val outputBufferFormat: Int = when {
            rawTileOutSize == tileOutSize -> rawOutputBufferFormat
            rawOutputBufferFormat == BUFFER_FORMAT_NHWC_UINT8 ||
                rawOutputBufferFormat == BUFFER_FORMAT_NHWC_UINT8_LUMA -> rawOutputBufferFormat
            else -> BUFFER_FORMAT_NCHW_FP32
        }
        val inputByteCount: Int =
            tileSize * tileSize * channelsPerPixel(inputBufferFormat) * bytesPerChannel(inputBufferFormat)
        val outputByteCount: Int =
            tileOutSize * tileOutSize * channelsPerPixel(outputBufferFormat) * bytesPerChannel(outputBufferFormat)
        val rawOutputByteCount: Int =
            rawTileOutSize * rawTileOutSize * channelsPerPixel(rawOutputBufferFormat) * bytesPerChannel(rawOutputBufferFormat)

        val slots: Array<BufferSlot> = Array(SLOT_COUNT) {
            BufferSlot(
                inputByteCount = inputByteCount,
                outputByteCount = outputByteCount,
                rawOutputByteCount = rawOutputByteCount,
                shareModelOutputWithOutput = (rawTileOutSize == tileOutSize && rawOutputBufferFormat == outputBufferFormat),
            )
        }

        val inputByteBuffer: ByteBuffer get() = slots[0].inputByteBuffer
        val outputByteBuffer: ByteBuffer get() = slots[0].outputByteBuffer
        val modelOutputByteBuffer: ByteBuffer get() = slots[0].modelOutputByteBuffer
        @Volatile
        private var stripHandle: Long = 0L

        @Volatile
        private var closed: Boolean = false

        init {
            ensureStripHandle(maxOutputWidth)
        }

        fun ensureStripHandle(neededOutputWidth: Int): Long {
            check(!closed) { "NativeTileBridge.Workspace is closed" }
            if (stripHandle == 0L) {
                ensureLoaded()
                stripHandle = nativeAllocStripBuffer(
                    neededOutputWidth.coerceAtLeast(tileOutSize),
                    tileOutSize,
                    overlapOut,
                )
            }
            return stripHandle
        }

        @JvmOverloads
        fun extractTile(
            srcBitmap: Bitmap,
            srcX: Int,
            srcY: Int,
            unpremultiplyAlpha: Boolean,
            slotIndex: Int = 0,
        ): Boolean {
            ensureLoaded()
            val slot = slots[slotIndex and 1]
            slot.inputByteBuffer.clear()
            return nativeExtractTileToNchwFloat(
                srcBitmap = srcBitmap,
                dstByteBuffer = slot.inputByteBuffer,
                srcX = srcX,
                srcY = srcY,
                tileSize = tileSize,
                unpremultiplyAlpha = unpremultiplyAlpha,
                dstBufferFormat = inputBufferFormat,
            )
        }

        @JvmOverloads
        fun probeAndExtractIfNeural(
            srcBitmap: Bitmap,
            srcX: Int,
            srcY: Int,
            unpremultiplyAlpha: Boolean,
            outSolidRgb: FloatArray,
            slotIndex: Int = 0,
        ): Int {
            ensureLoaded()
            val slot = slots[slotIndex and 1]
            slot.inputByteBuffer.clear()
            return nativeProbeAndExtractIfNeural(
                srcBitmap = srcBitmap,
                dstInputByteBuffer = slot.inputByteBuffer,
                srcX = srcX,
                srcY = srcY,
                tileSize = tileSize,
                unpremultiplyAlpha = unpremultiplyAlpha,
                dstBufferFormat = inputBufferFormat,
                outSolidRgb = outSolidRgb,
            )
        }

        @JvmOverloads
        fun synthesizeBypassTile(
            srcBitmap: Bitmap?,
            srcX: Int,
            srcY: Int,
            unpremultiplyAlpha: Boolean,
            mode: Int,
            solidR: Float = 0f,
            solidG: Float = 0f,
            solidB: Float = 0f,
            slotIndex: Int = 0,
        ): Boolean {
            ensureLoaded()
            val slot = slots[slotIndex and 1]
            slot.outputByteBuffer.clear()
            return nativeSynthesizeBypassTile(
                srcBitmap = srcBitmap,
                dstOutputByteBuffer = slot.outputByteBuffer,
                srcX = srcX,
                srcY = srcY,
                tileSize = tileSize,
                tileOutSize = tileOutSize,
                unpremultiplyAlpha = unpremultiplyAlpha,
                dstBufferFormat = outputBufferFormat,
                mode = mode,
                solidR = solidR,
                solidG = solidG,
                solidB = solidB,
            )
        }

        @JvmOverloads
        fun extractAtlasPatches(
            srcBitmap: Bitmap,
            patchRects: IntArray,
            patchCount: Int,
            unpremultiplyAlpha: Boolean,
            slotIndex: Int = 0,
        ): Boolean {
            ensureLoaded()
            val slot = slots[slotIndex and 1]
            slot.inputByteBuffer.clear()
            return nativeExtractAtlasPatchesToNchw(
                srcBitmap = srcBitmap,
                dstByteBuffer = slot.inputByteBuffer,
                tileSize = tileSize,
                patchRects = patchRects,
                patchCount = patchCount,
                unpremultiplyAlpha = unpremultiplyAlpha,
                dstBufferFormat = inputBufferFormat,
            )
        }

        @JvmOverloads
        fun resampleModelOutputToOutputIfNeeded(slotIndex: Int = 0): Boolean {
            if (rawTileOutSize == tileOutSize) {
                return true
            }
            ensureLoaded()
            val slot = slots[slotIndex and 1]
            return nativeResampleTilePlanarChw(
                srcByteBuffer = slot.modelOutputByteBuffer,
                srcTileOutSize = rawTileOutSize,
                srcBufferFormat = rawOutputBufferFormat,
                dstByteBuffer = slot.outputByteBuffer,
                dstTileOutSize = tileOutSize,
                dstBufferFormat = outputBufferFormat,
            )
        }

        @JvmOverloads
        fun blendTile(
            srcBitmap: Bitmap?,
            dstBitmap: Bitmap,
            step: TileStep,
            overlapOut: Int,
            applyAlphaFromSrc: Boolean,
            maskBlocks: ByteArray? = null,
            maskBw: Int = 0,
            maskBh: Int = 0,
            blockOutSize: Int = 0,
            slotIndex: Int = 0,
        ): Boolean {
            ensureLoaded()
            val handle = ensureStripHandle(dstBitmap.width)
            val slot = slots[slotIndex and 1]
            return nativeBlendTileRowStripToBitmap(
                srcByteBuffer = slot.outputByteBuffer,
                srcBitmap = srcBitmap,
                dstBitmap = dstBitmap,
                tileOutSize = tileOutSize,
                overlapOut = overlapOut,
                dstX = step.dstX,
                dstY = step.dstY,
                validX0 = step.validX0,
                validY0 = step.validY0,
                validW = step.validW,
                validH = step.validH,
                hasLeftOverlap = step.hasLeftOverlap,
                hasTopOverlap = step.hasTopOverlap,
                keepRightOverlap = step.keepRightOverlap,
                keepBottomOverlap = step.keepBottomOverlap,
                applyAlphaFromSrc = applyAlphaFromSrc,
                stripHandle = handle,
                maskBlocks = maskBlocks,
                maskBw = maskBw,
                maskBh = maskBh,
                blockOutSize = blockOutSize,
                srcBufferFormat = outputBufferFormat,
            )
        }

        @JvmOverloads
        fun blendRoi(
            srcBitmap: Bitmap?,
            dstBitmap: Bitmap,
            roi: RoiPlan,
            applyAlphaFromSrc: Boolean,
            maskBlocks: ByteArray? = null,
            maskBw: Int = 0,
            maskBh: Int = 0,
            blockOutSize: Int = 0,
            slotIndex: Int = 0,
        ): Boolean {
            ensureLoaded()
            val slot = slots[slotIndex and 1]
            return nativeBlendRoiToBitmap(
                srcByteBuffer = slot.outputByteBuffer,
                srcBitmap = srcBitmap,
                dstBitmap = dstBitmap,
                tileOutSize = tileOutSize,
                overlapOut = overlapOut,
                dstX = roi.dstX,
                dstY = roi.dstY,
                validX0 = roi.validX0,
                validY0 = roi.validY0,
                validW = roi.validW,
                validH = roi.validH,
                featherLeft = roi.featherLeft,
                featherTop = roi.featherTop,
                featherRight = roi.featherRight,
                featherBottom = roi.featherBottom,
                applyAlphaFromSrc = applyAlphaFromSrc,
                maskBlocks = maskBlocks,
                maskBw = maskBw,
                maskBh = maskBh,
                blockOutSize = blockOutSize,
                srcBufferFormat = outputBufferFormat,
            )
        }

        fun resetPartialStripPass(dstWidth: Int): Boolean {
            ensureLoaded()
            val handle = ensureStripHandle(dstWidth)
            return nativeResetPartialStripPass(handle, dstWidth, tileOutSize, overlapOut)
        }

        @JvmOverloads
        fun blendPartialGridTile(
            srcBitmap: Bitmap?,
            dstBitmap: Bitmap,
            step: TileStep,
            isDirty: Boolean,
            leftDirty: Boolean,
            topDirty: Boolean,
            isLastInRow: Boolean,
            applyAlphaFromSrc: Boolean,
            maskBlocks: ByteArray? = null,
            maskBw: Int = 0,
            maskBh: Int = 0,
            blockOutSize: Int = 0,
            slotIndex: Int = 0,
        ): Boolean {
            ensureLoaded()
            val handle = ensureStripHandle(dstBitmap.width)
            val slot = slots[slotIndex and 1]
            return nativeBlendPartialGridTile(
                srcByteBuffer = if (isDirty) slot.outputByteBuffer else null,
                srcBitmap = srcBitmap,
                dstBitmap = dstBitmap,
                tileOutSize = tileOutSize,
                overlapOut = overlapOut,
                dstX = step.dstX,
                dstY = step.dstY,
                validX0 = step.validX0,
                validY0 = step.validY0,
                validW = step.validW,
                validH = step.validH,
                hasLeftOverlap = step.hasLeftOverlap,
                hasTopOverlap = step.hasTopOverlap,
                keepRightOverlap = step.keepRightOverlap,
                keepBottomOverlap = step.keepBottomOverlap,
                isDirty = isDirty,
                leftDirty = leftDirty,
                topDirty = topDirty,
                isLastInRow = isLastInRow,
                applyAlphaFromSrc = applyAlphaFromSrc,
                stripHandle = handle,
                maskBlocks = maskBlocks,
                maskBw = maskBw,
                maskBh = maskBh,
                blockOutSize = blockOutSize,
                srcBufferFormat = outputBufferFormat,
            )
        }

        override fun close() {
            if (!closed) {
                closed = true
                val handle = stripHandle
                stripHandle = 0L
                if (handle != 0L) {
                    nativeFreeStripBuffer(handle)
                }
            }
        }
    }

    @RequiresApi(Build.VERSION_CODES.O)
    private object Api26BitmapHelper {
        @JvmStatic
        fun isHardware(bitmap: Bitmap): Boolean = bitmap.config == Bitmap.Config.HARDWARE
    }

    @JvmStatic
    external fun nativeAllocStripBuffer(
        maxOutputWidth: Int,
        tileOutSize: Int,
        overlapOut: Int,
    ): Long

    @JvmStatic
    external fun nativeFreeStripBuffer(handle: Long)

    const val TILE_MODE_ERROR = -1
    const val TILE_MODE_NEURAL = 0
    const val TILE_MODE_SOLID = 1
    const val TILE_MODE_SMOOTH = 2

    @JvmStatic
    external fun nativeExtractTileToNchwFloat(
        srcBitmap: Bitmap,
        dstByteBuffer: ByteBuffer,
        srcX: Int,
        srcY: Int,
        tileSize: Int,
        unpremultiplyAlpha: Boolean,
        dstBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
    ): Boolean

    @JvmStatic
    external fun nativeProbeAndExtractIfNeural(
        srcBitmap: Bitmap,
        dstInputByteBuffer: ByteBuffer,
        srcX: Int,
        srcY: Int,
        tileSize: Int,
        unpremultiplyAlpha: Boolean,
        dstBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
        outSolidRgb: FloatArray,
    ): Int

    @JvmStatic
    external fun nativeSynthesizeBypassTile(
        srcBitmap: Bitmap?,
        dstOutputByteBuffer: ByteBuffer,
        srcX: Int,
        srcY: Int,
        tileSize: Int,
        tileOutSize: Int,
        unpremultiplyAlpha: Boolean,
        dstBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
        mode: Int,
        solidR: Float,
        solidG: Float,
        solidB: Float,
    ): Boolean

    @JvmStatic
    external fun nativeExtractAtlasPatchesToNchw(
        srcBitmap: Bitmap,
        dstByteBuffer: ByteBuffer,
        tileSize: Int,
        patchRects: IntArray,
        patchCount: Int,
        unpremultiplyAlpha: Boolean,
        dstBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
    ): Boolean

    @JvmStatic
    external fun nativeBlendTileRowStripToBitmap(
        srcByteBuffer: ByteBuffer,
        srcBitmap: Bitmap?,
        dstBitmap: Bitmap,
        tileOutSize: Int,
        overlapOut: Int,
        dstX: Int,
        dstY: Int,
        validX0: Int,
        validY0: Int,
        validW: Int,
        validH: Int,
        hasLeftOverlap: Boolean,
        hasTopOverlap: Boolean,
        keepRightOverlap: Boolean,
        keepBottomOverlap: Boolean,
        applyAlphaFromSrc: Boolean,
        stripHandle: Long,
        maskBlocks: ByteArray? = null,
        maskBw: Int = 0,
        maskBh: Int = 0,
        blockOutSize: Int = 0,
        srcBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
    ): Boolean

    @JvmStatic
    external fun nativeBlendRoiToBitmap(
        srcByteBuffer: ByteBuffer,
        srcBitmap: Bitmap?,
        dstBitmap: Bitmap,
        tileOutSize: Int,
        overlapOut: Int,
        dstX: Int,
        dstY: Int,
        validX0: Int,
        validY0: Int,
        validW: Int,
        validH: Int,
        featherLeft: Boolean,
        featherTop: Boolean,
        featherRight: Boolean,
        featherBottom: Boolean,
        applyAlphaFromSrc: Boolean,
        maskBlocks: ByteArray? = null,
        maskBw: Int = 0,
        maskBh: Int = 0,
        blockOutSize: Int = 0,
        srcBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
    ): Boolean

    @JvmStatic
    external fun nativeResetPartialStripPass(
        stripHandle: Long,
        dstWidth: Int,
        tileOutSize: Int,
        overlapOut: Int,
    ): Boolean

    @JvmStatic
    external fun nativeBlendPartialGridTile(
        srcByteBuffer: ByteBuffer?,
        srcBitmap: Bitmap?,
        dstBitmap: Bitmap,
        tileOutSize: Int,
        overlapOut: Int,
        dstX: Int,
        dstY: Int,
        validX0: Int,
        validY0: Int,
        validW: Int,
        validH: Int,
        hasLeftOverlap: Boolean,
        hasTopOverlap: Boolean,
        keepRightOverlap: Boolean,
        keepBottomOverlap: Boolean,
        isDirty: Boolean,
        leftDirty: Boolean,
        topDirty: Boolean,
        isLastInRow: Boolean,
        applyAlphaFromSrc: Boolean,
        stripHandle: Long,
        maskBlocks: ByteArray? = null,
        maskBw: Int = 0,
        maskBh: Int = 0,
        blockOutSize: Int = 0,
        srcBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
    ): Boolean

    @JvmStatic
    external fun nativeResampleTilePlanarChw(
        srcByteBuffer: ByteBuffer,
        srcTileOutSize: Int,
        srcBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
        dstByteBuffer: ByteBuffer,
        dstTileOutSize: Int,
        dstBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
    ): Boolean

    @JvmStatic
    external fun nativeExtractSubTilePlanarBlurred(
        srcByteBuffer: ByteBuffer,
        srcSize: Int,
        srcBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
        cropX: Int,
        cropY: Int,
        dstByteBuffer: ByteBuffer,
        dstSize: Int,
        dstBufferFormat: Int = BUFFER_FORMAT_NCHW_FP32,
        sigma: Float,
    ): Boolean
    @JvmStatic
    external fun nativeBlurBitmapRegion(
        bitmap: Bitmap,
        rectX: Int,
        rectY: Int,
        rectW: Int,
        rectH: Int,
        sigma: Float,
    ): Boolean

    @JvmStatic
    external fun nativeApplyTwoPassPostRegion(
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        rectX: Int,
        rectY: Int,
        rectW: Int,
        rectH: Int,
        flatGamma: Float,
        usmAmount: Float,
        usmSigma: Float,
        hasAlpha: Boolean,
        maskBlocks: ByteArray? = null,
        maskBw: Int = 0,
        maskBh: Int = 0,
        blockOutSize: Int = 0,
    ): Boolean

    data class TightContentRoi(
        val status: Int, // 0 = full image, 1 = partial ROI, 2 = entire image solid
        val roiX0: Int,
        val roiY0: Int,
        val roiX1: Int,
        val roiY1: Int,
        val bgR: Int,
        val bgG: Int,
        val bgB: Int,
        val bgA: Int,
    )

    @JvmStatic
    fun detectTightContentRoi(srcBitmap: Bitmap, minMarginPx: Int = 16): TightContentRoi? {
        if (srcBitmap.isRecycled || srcBitmap.width < 32 || srcBitmap.height < 32) return null
        val out = IntArray(8)
        val status = try {
            ensureLoaded()
            nativeDetectTightContentRoi(srcBitmap, minMarginPx, out)
        } catch (_: Throwable) {
            detectTightContentRoiJvmFallback(srcBitmap, minMarginPx, out)
        }
        if (status <= 0) return null
        return TightContentRoi(
            status = status,
            roiX0 = out[0],
            roiY0 = out[1],
            roiX1 = out[2],
            roiY1 = out[3],
            bgR = out[4],
            bgG = out[5],
            bgB = out[6],
            bgA = out[7],
        )
    }

    @JvmStatic
    fun fillSolidMargins(
        dstBitmap: Bitmap,
        roiOutX0: Int,
        roiOutY0: Int,
        roiOutX1: Int,
        roiOutY1: Int,
        bgR: Int,
        bgG: Int,
        bgB: Int,
        bgA: Int,
    ): Boolean {
        if (dstBitmap.isRecycled) return false
        return try {
            ensureLoaded()
            nativeFillSolidMargins(dstBitmap, roiOutX0, roiOutY0, roiOutX1, roiOutY1, bgR, bgG, bgB, bgA)
        } catch (_: Throwable) {
            fillSolidMarginsJvmFallback(dstBitmap, roiOutX0, roiOutY0, roiOutX1, roiOutY1, bgR, bgG, bgB, bgA)
        }
    }

    private fun detectTightContentRoiJvmFallback(
        src: Bitmap,
        minMarginPx: Int,
        out: IntArray,
    ): Int {
        val w = src.width
        val h = src.height
        val p0 = src.getPixel(0, 0)
        val bgA = (p0 ushr 24) and 0xFF
        val bgR = (p0 ushr 16) and 0xFF
        val bgG = (p0 ushr 8) and 0xFF
        val bgB = p0 and 0xFF
        val row = IntArray(w)
        fun matchPx(p: Int): Boolean {
            val a = (p ushr 24) and 0xFF
            val r = (p ushr 16) and 0xFF
            val g = (p ushr 8) and 0xFF
            val b = p and 0xFF
            return kotlin.math.abs(r - bgR) <= 2 &&
                kotlin.math.abs(g - bgG) <= 2 &&
                kotlin.math.abs(b - bgB) <= 2 &&
                kotlin.math.abs(a - bgA) <= 1
        }
        var top = 0
        while (top < h) {
            src.getPixels(row, 0, w, 0, top, w, 1)
            if (!row.all(::matchPx)) break
            top++
        }
        if (top >= h) {
            out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 0
            out[4] = bgR; out[5] = bgG; out[6] = bgB; out[7] = bgA
            return 2
        }
        var bottom = h
        while (bottom > top) {
            src.getPixels(row, 0, w, 0, bottom - 1, w, 1)
            if (!row.all(::matchPx)) break
            bottom--
        }
        var left = 0
        while (left < w) {
            var ok = true
            for (y in top until bottom) {
                if (!matchPx(src.getPixel(left, y))) {
                    ok = false; break
                }
            }
            if (!ok) break
            left++
        }
        var right = w
        while (right > left) {
            var ok = true
            for (y in top until bottom) {
                if (!matchPx(src.getPixel(right - 1, y))) {
                    ok = false; break
                }
            }
            if (!ok) break
            right--
        }
        val safeMin = minMarginPx.coerceAtLeast(8)
        val trimT = top
        val trimB = h - bottom
        val trimL = left
        val trimR = w - right
        if (trimT < safeMin && trimB < safeMin && trimL < safeMin && trimR < safeMin) return 0
        val pad = 8
        val rx0 = if (trimL >= safeMin) (left - pad).coerceAtLeast(0) else 0
        val ry0 = if (trimT >= safeMin) (top - pad).coerceAtLeast(0) else 0
        val rx1 = if (trimR >= safeMin) (right + pad).coerceAtMost(w) else w
        val ry1 = if (trimB >= safeMin) (bottom + pad).coerceAtMost(h) else h
        if ((rx0 <= 0 && ry0 <= 0 && rx1 >= w && ry1 >= h) || rx1 <= rx0 || ry1 <= ry0) return 0
        out[0] = rx0; out[1] = ry0; out[2] = rx1; out[3] = ry1
        out[4] = bgR; out[5] = bgG; out[6] = bgB; out[7] = bgA
        return 1
    }

    private fun fillSolidMarginsJvmFallback(
        dst: Bitmap,
        roiOutX0: Int,
        roiOutY0: Int,
        roiOutX1: Int,
        roiOutY1: Int,
        bgR: Int,
        bgG: Int,
        bgB: Int,
        bgA: Int,
    ): Boolean {
        val w = dst.width
        val h = dst.height
        val color = android.graphics.Color.argb(bgA, bgR, bgG, bgB)
        if (roiOutX0 >= roiOutX1 || roiOutY0 >= roiOutY1) {
            dst.eraseColor(color)
            return true
        }
        val x0 = roiOutX0.coerceIn(0, w)
        val y0 = roiOutY0.coerceIn(0, h)
        val x1 = roiOutX1.coerceIn(x0, w)
        val y1 = roiOutY1.coerceIn(y0, h)
        val fullRow = IntArray(w) { color }
        for (y in 0 until y0) dst.setPixels(fullRow, 0, w, 0, y, w, 1)
        for (y in y1 until h) dst.setPixels(fullRow, 0, w, 0, y, w, 1)
        val rightW = w - x1
        for (y in y0 until y1) {
            if (x0 > 0) dst.setPixels(fullRow, 0, x0, 0, y, x0, 1)
            if (rightW > 0) dst.setPixels(fullRow, 0, rightW, x1, y, rightW, 1)
        }
        return true
    }

    @JvmStatic
    external fun nativeDetectTightContentRoi(
        srcBitmap: Bitmap,
        minMarginPx: Int,
        outRectAndBg: IntArray,
    ): Int

    @JvmStatic
    external fun nativeFillSolidMargins(
        dstBitmap: Bitmap,
        roiOutX0: Int,
        roiOutY0: Int,
        roiOutX1: Int,
        roiOutY1: Int,
        bgR: Int,
        bgG: Int,
        bgB: Int,
        bgA: Int,
    ): Boolean

    @JvmStatic
    fun isBitmapMonochrome(src: Bitmap, maxChromaDiff: Int = 4): Boolean {
        return try {
            ensureLoaded()
            nativeIsBitmapMonochrome(src, maxChromaDiff)
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    @JvmStatic
    external fun nativeIsBitmapMonochrome(
        srcBitmap: Bitmap,
        maxChromaDiff: Int,
    ): Boolean

    data class FusedSourceProbe(
        val signature: Long,
        val opaque: Boolean,
        val monochrome: Boolean,
        val coarseLuma4x4: ByteArray,
    )

    @JvmStatic
    fun probeSourceBitmap(src: Bitmap, maxChromaDiff: Int = 4): FusedSourceProbe? {
        return try {
            ensureLoaded()
            val meta = LongArray(2)
            val coarse = ByteArray(16)
            if (nativeProbeSourceBitmap(src, maxChromaDiff, meta, coarse)) {
                FusedSourceProbe(
                    signature = meta[0],
                    opaque = (meta[1] and 1L) != 0L,
                    monochrome = (meta[1] and 2L) != 0L,
                    coarseLuma4x4 = coarse,
                )
            } else {
                null
            }
        } catch (_: UnsatisfiedLinkError) {
            null
        }
    }

    @JvmStatic
    external fun nativeProbeSourceBitmap(
        srcBitmap: Bitmap,
        maxChromaDiff: Int,
        outMeta2: LongArray,
        outCoarse16: ByteArray,
    ): Boolean
}
