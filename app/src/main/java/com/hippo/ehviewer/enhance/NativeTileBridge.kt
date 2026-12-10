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

    @JvmStatic
    fun bytesPerChannel(bufferFormat: Int): Int = when (bufferFormat) {
        BUFFER_FORMAT_NHWC_UINT8, BUFFER_FORMAT_NCHW_UINT8 -> 1
        BUFFER_FORMAT_NCHW_FP16, BUFFER_FORMAT_NHWC_FP16 -> 2
        else -> 4
    }
    @JvmStatic
    fun isNhwcFormat(bufferFormat: Int): Boolean =
        bufferFormat == BUFFER_FORMAT_NHWC_FP16 ||
            bufferFormat == BUFFER_FORMAT_NHWC_UINT8 ||
            bufferFormat == BUFFER_FORMAT_NHWC_FP32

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
            rawOutputBufferFormat == BUFFER_FORMAT_NHWC_UINT8 -> BUFFER_FORMAT_NHWC_UINT8
            else -> BUFFER_FORMAT_NCHW_FP32
        }
        val inputByteCount: Int = tileSize * tileSize * 3 * bytesPerChannel(inputBufferFormat)
        val outputByteCount: Int = tileOutSize * tileOutSize * 3 * bytesPerChannel(outputBufferFormat)
        val rawOutputByteCount: Int = rawTileOutSize * rawTileOutSize * 3 * bytesPerChannel(rawOutputBufferFormat)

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
}
