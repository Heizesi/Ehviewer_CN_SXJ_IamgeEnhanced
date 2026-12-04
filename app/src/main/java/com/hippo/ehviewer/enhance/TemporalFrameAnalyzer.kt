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
import androidx.core.graphics.createBitmap
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * 8x8 source-macroblock temporal diff summary produced against a reference anchor bitmap.
 */
data class TemporalDiffResult(
    val blockWidth: Int,
    val blockHeight: Int,
    val totalBlocks: Int,
    val dirtyBlockCount: Int,
    val dirtyBlocks: ByteArray,
    val minDirtyX: Int,
    val minDirtyY: Int,
    val maxDirtyX: Int,
    val maxDirtyY: Int,
) {
    val isIdentical: Boolean
        get() = dirtyBlockCount == 0
}

/**
 * Single-tile dynamic ROI crop + feather rectangle covering an arbitrary small localized change
 * (even when straddling static `TilePlan` boundaries).
 */
data class RoiPlan(
    val roiSrcX: Int,
    val roiSrcY: Int,
    val dstX: Int,
    val dstY: Int,
    val validX0: Int,
    val validY0: Int,
    val validW: Int,
    val validH: Int,
    val featherLeft: Boolean,
    val featherTop: Boolean,
    val featherRight: Boolean,
    val featherBottom: Boolean,
    val coreSrcX0: Int,
    val coreSrcY0: Int,
    val coreSrcX1: Int,
    val coreSrcY1: Int,
    val encoderDirtyX: Int,
    val encoderDirtyY: Int,
    val encoderDirtyW: Int,
    val encoderDirtyH: Int,
)

/**
 * One packed patch inside a static-shape `[1, 3, T, T]` multi-cluster atlas (`1x2`, `2x1`, or `2x2`),
 * isolated from internal slot seams by context gutter `g >= max(overlapIn, 16..20)`.
 */
data class AtlasPatchPlan(
    val slotX: Int,
    val slotY: Int,
    val slotW: Int,
    val slotH: Int,
    val cropSrcX: Int,
    val cropSrcY: Int,
    val roi: RoiPlan,
)

/**
 * `16x16` macroblock motion estimation + OBMC warp decision against a reference slot.
 *
 * `warpedMbMask[i]`: `0 = STATIC_CLEAN (mv=0)`, `1 = WARP_HIT (mv != 0)`, `2 = RESIDUAL_DIRTY`.
 */
data class BlockMotionPlan(
    val mbWidth: Int,
    val mbHeight: Int,
    val mvX: ShortArray,
    val mvY: ShortArray,
    val warpedMbMask: ByteArray,
    val nonZeroWarpCount: Int,
    val warpDirtySrcX0: Int,
    val warpDirtySrcY0: Int,
    val warpDirtySrcX1: Int,
    val warpDirtySrcY1: Int,
) {
    fun alignedWarpEncoderRect(scale: Int, outW: Int, outH: Int): IntArray {
        if (nonZeroWarpCount <= 0 || warpDirtySrcX0 >= warpDirtySrcX1 || warpDirtySrcY0 >= warpDirtySrcY1) {
            return intArrayOf(0, 0, 0, 0)
        }
        val s = scale.coerceIn(2, 4)
        val x0 = ((warpDirtySrcX0 * s) and 15.inv()).coerceIn(0, outW)
        val y0 = ((warpDirtySrcY0 * s) and 15.inv()).coerceIn(0, outH)
        val x1 = (((warpDirtySrcX1 * s) + 15) and 15.inv()).coerceIn(x0, outW)
        val y1 = (((warpDirtySrcY1 * s) + 15) and 15.inv()).coerceIn(y0, outH)
        return intArrayOf(x0, y0, x1 - x0, y1 - y0)
    }
}

/**
 * Dilated 8x8 block write-back mask with block-center bilinear feather support bounds.
 *
 * Non-zero support extends `4` source pixels (`0.5` block) outside the dilated `1`-blocks due to
 * block-center bilinear interpolation (`u = (x + 0.5) / blockOut - 0.5`), clamped at image edges.
 */
data class WriteMask(
    val blockWidth: Int,
    val blockHeight: Int,
    val blocks: ByteArray,
    val supportSrcX0: Int,
    val supportSrcY0: Int,
    val supportSrcX1: Int,
    val supportSrcY1: Int,
) {
    fun alignedEncoderRect(scale: Int, outW: Int, outH: Int): IntArray {
        if (supportSrcX0 >= supportSrcX1 || supportSrcY0 >= supportSrcY1 || outW <= 0 || outH <= 0) {
            return intArrayOf(0, 0, 0, 0)
        }
        val s = scale.coerceIn(2, 4)
        val x0 = ((supportSrcX0 * s) and 15.inv()).coerceIn(0, outW)
        val y0 = ((supportSrcY0 * s) and 15.inv()).coerceIn(0, outH)
        val x1 = (((supportSrcX1 * s) + 15) and 15.inv()).coerceIn(x0, outW)
        val y1 = (((supportSrcY1 * s) + 15) and 15.inv()).coerceIn(y0, outH)
        return intArrayOf(x0, y0, x1 - x0, y1 - y0)
    }

    fun sampleMask(dstX: Int, dstY: Int, blockOutSize: Int): Float {
        if (blockWidth <= 0 || blockHeight <= 0 || blockOutSize <= 0) return 1.0f
        val invBlock = 1.0f / blockOutSize.toFloat()
        val fx = (dstX + 0.5f) * invBlock - 0.5f
        val fy = (dstY + 0.5f) * invBlock - 0.5f
        val ix = floor(fx).toInt()
        val iy = floor(fy).toInt()
        val bx0 = ix.coerceIn(0, blockWidth - 1)
        val bx1 = (ix + 1).coerceIn(0, blockWidth - 1)
        val by0 = iy.coerceIn(0, blockHeight - 1)
        val by1 = (iy + 1).coerceIn(0, blockHeight - 1)
        val m00 = blocks[by0 * blockWidth + bx0].toInt() and 0xFF
        val m10 = blocks[by0 * blockWidth + bx1].toInt() and 0xFF
        val m01 = blocks[by1 * blockWidth + bx0].toInt() and 0xFF
        val m11 = blocks[by1 * blockWidth + bx1].toInt() and 0xFF
        if ((m00 or m10 or m01 or m11) == 0) return 0.0f
        if (m00 != 0 && m10 != 0 && m01 != 0 && m11 != 0) return 1.0f
        val wx = fx - ix.toFloat()
        val wy = fy - iy.toFloat()
        val f00 = if (m00 != 0) 1.0f else 0.0f
        val f10 = if (m10 != 0) 1.0f else 0.0f
        val f01 = if (m01 != 0) 1.0f else 0.0f
        val f11 = if (m11 != 0) 1.0f else 0.0f
        val top = f00 + (f10 - f00) * wx
        val bot = f01 + (f11 - f01) * wx
        return (top + (bot - top) * wy).coerceIn(0.0f, 1.0f)
    }
}

/**
 * Video-codec-inspired per-frame execution decision chosen by [TemporalFrameAnalyzer].
 */
sealed class FrameExecutionPlan {
    abstract val refSlotIndex: Int
    abstract val dx: Int
    abstract val dy: Int
    open val writeMask: WriteMask? get() = null
    open val blockMotion: BlockMotionPlan? get() = null

    data class CoalesceWithPrevious(
        override val refSlotIndex: Int,
    ) : FrameExecutionPlan() {
        override val dx: Int = 0
        override val dy: Int = 0
    }

    data class ReferenceSlotHit(
        override val refSlotIndex: Int,
    ) : FrameExecutionPlan() {
        override val dx: Int = 0
        override val dy: Int = 0
    }

    data class BlockMotionWarpOnly(
        override val refSlotIndex: Int,
        override val blockMotion: BlockMotionPlan,
        val encoderDirtyX: Int,
        val encoderDirtyY: Int,
        val encoderDirtyW: Int,
        val encoderDirtyH: Int,
    ) : FrameExecutionPlan() {
        override val dx: Int = 0
        override val dy: Int = 0
    }

    data class FullKeyframe @JvmOverloads constructor(
        override val refSlotIndex: Int = -1,
        val diff: TemporalDiffResult? = null,
        override val writeMask: WriteMask? = null,
        val encoderDirtyX: Int = 0,
        val encoderDirtyY: Int = 0,
        val encoderDirtyW: Int = 0,
        val encoderDirtyH: Int = 0,
    ) : FrameExecutionPlan() {
        override val dx: Int = 0
        override val dy: Int = 0
        val isMasked: Boolean
            get() = refSlotIndex >= 0 && diff != null && writeMask != null
    }

    data class SingleTileRoi @JvmOverloads constructor(
        override val refSlotIndex: Int,
        val roi: RoiPlan,
        val diff: TemporalDiffResult,
        override val writeMask: WriteMask? = null,
        override val blockMotion: BlockMotionPlan? = null,
    ) : FrameExecutionPlan() {
        override val dx: Int = 0
        override val dy: Int = 0
    }

    data class MultiTileRoiAtlas @JvmOverloads constructor(
        override val refSlotIndex: Int,
        val atlasTileSize: Int,
        val patches: List<AtlasPatchPlan>,
        val diff: TemporalDiffResult,
        val encoderDirtyX: Int,
        val encoderDirtyY: Int,
        val encoderDirtyW: Int,
        val encoderDirtyH: Int,
        override val writeMask: WriteMask? = null,
        override val blockMotion: BlockMotionPlan? = null,
    ) : FrameExecutionPlan() {
        override val dx: Int = 0
        override val dy: Int = 0

        fun toNativePatchRects(): IntArray {
            val arr = IntArray(patches.size * 6)
            for (i in patches.indices) {
                val p = patches[i]
                val base = i * 6
                arr[base + 0] = p.slotX
                arr[base + 1] = p.slotY
                arr[base + 2] = p.slotW
                arr[base + 3] = p.slotH
                arr[base + 4] = p.cropSrcX
                arr[base + 5] = p.cropSrcY
            }
            return arr
        }
    }

    data class PartialGridTiles @JvmOverloads constructor(
        override val refSlotIndex: Int,
        override val dx: Int,
        override val dy: Int,
        val tilePlan: TilePlan,
        val dirtyTiles: BooleanArray,
        val dirtyTileCount: Int,
        val diff: TemporalDiffResult,
        val encoderDirtyX: Int,
        val encoderDirtyY: Int,
        val encoderDirtyW: Int,
        val encoderDirtyH: Int,
        override val writeMask: WriteMask? = null,
        override val blockMotion: BlockMotionPlan? = null,
    ) : FrameExecutionPlan()
}

/**
 * Memory-bounded Golden + Recent Ring reference cache (`K in 1..4`, total `<= 48 MiB`).
 *
 * Slot `0` pins the Golden / anchor base frame once initialized; slots `1..K-1` act as a ring of
 * recent distinct poses for zero-cost `A -> B -> C -> B -> A` ping-pong hits and P-frame deltas.
 */
class ReferenceFrameRing private constructor(
    val width: Int,
    val height: Int,
    val outWidth: Int,
    val outHeight: Int,
    val maxSlots: Int,
    val scale: Int,
) : Closeable {

    class RefSlot(
        val index: Int,
        val anchorSrc: Bitmap,
        val refOut: Bitmap,
        val warpChainAge: ByteArray = ByteArray(((anchorSrc.width + 15) / 16) * ((anchorSrc.height + 15) / 16)),
    ) : Closeable {
        var populated: Boolean = false
        var signature: Long = 0L

        fun resetWarpAges() {
            java.util.Arrays.fill(warpChainAge, 0.toByte())
        }

        override fun close() {
            populated = false
            if (!anchorSrc.isRecycled) {
                anchorSrc.recycle()
            }
            if (!refOut.isRecycled) {
                refOut.recycle()
            }
        }
    }

    private val slots = arrayOfNulls<RefSlot>(maxSlots)
    private var ringCursor: Int = if (maxSlots > 1) 1 else 0
    var lastEmittedSlotIndex: Int = -1
        private set

    fun isEmpty(): Boolean = slots[0]?.populated != true

    fun getSlot(index: Int): RefSlot? = if (index in 0 until maxSlots) slots[index] else null

    fun markLastEmitted(slotIndex: Int) {
        if (slotIndex in 0 until maxSlots && slots[slotIndex]?.populated == true) {
            lastEmittedSlotIndex = slotIndex
        }
    }

    /**
     * Returns candidate slot indices ordered by `[mostRecent, bestSignatureOther, remaining...]`.
     */
    fun populatedIndices(): List<Int> {
        val result = ArrayList<Int>(maxSlots)
        for (i in 0 until maxSlots) {
            if (slots[i]?.populated == true) {
                result.add(i)
            }
        }
        return result
    }

    fun acquireTargetForFullKeyframe(): RefSlot {
        val targetIdx = if (slots[0]?.populated != true || maxSlots == 1) {
            0
        } else {
            allocateNonGoldenRingSlotIndex()
        }
        return ensureSlotAllocated(targetIdx).also { it.resetWarpAges() }
    }

    fun acquireTargetFromReference(baseSlotIdx: Int, dx: Int, dy: Int): RefSlot {
        val targetIdx = if (maxSlots == 1) {
            0
        } else if (slots[0]?.populated != true) {
            0
        } else {
            allocateNonGoldenRingSlotIndex()
        }
        val targetSlot = ensureSlotAllocated(targetIdx)
        val baseSlot = slots[baseSlotIdx]
        if (baseSlot != null && baseSlot.populated) {
            val baseAges = baseSlot.warpChainAge.copyOf()
            if (targetSlot !== baseSlot || dx != 0 || dy != 0) {
                TemporalFrameAnalyzer.copyOrShiftBitmap(baseSlot.anchorSrc, targetSlot.anchorSrc, dx, dy)
                TemporalFrameAnalyzer.copyOrShiftBitmap(
                    baseSlot.refOut,
                    targetSlot.refOut,
                    dx * scale,
                    dy * scale,
                )
                targetSlot.refOut.setHasAlpha(baseSlot.refOut.hasAlpha())
            }
            val inc = if (dx != 0 || dy != 0) 1 else 0
            for (i in targetSlot.warpChainAge.indices) {
                val prev = baseAges.getOrElse(i) { 0 }.toInt() and 0xFF
                targetSlot.warpChainAge[i] = (prev + inc).coerceAtMost(127).toByte()
            }
        }
        return targetSlot
    }

    fun acquireTargetFromBlockMotion(baseSlotIdx: Int, bm: BlockMotionPlan): RefSlot {
        val targetIdx = if (maxSlots == 1) {
            0
        } else if (slots[0]?.populated != true) {
            0
        } else {
            allocateNonGoldenRingSlotIndex()
        }
        val targetSlot = ensureSlotAllocated(targetIdx)
        val baseSlot = slots[baseSlotIdx]
        if (baseSlot != null && baseSlot.populated) {
            val baseAges = baseSlot.warpChainAge.copyOf()
            TemporalFrameAnalyzer.applyBlockMotionWarp(
                baseAnchorSrc = baseSlot.anchorSrc,
                dstAnchorSrc = targetSlot.anchorSrc,
                baseRefOut = baseSlot.refOut,
                dstRefOut = targetSlot.refOut,
                blockMotion = bm,
                scale = scale,
            )
            targetSlot.refOut.setHasAlpha(baseSlot.refOut.hasAlpha())
            for (i in targetSlot.warpChainAge.indices) {
                val st = bm.warpedMbMask.getOrElse(i) { 2 }.toInt()
                val prev = baseAges.getOrElse(i) { 0 }.toInt() and 0xFF
                targetSlot.warpChainAge[i] = when (st) {
                    1 -> (prev + 1).coerceAtMost(127).toByte()
                    2 -> 0
                    else -> prev.toByte()
                }
            }
        }
        return targetSlot
    }

    private fun allocateNonGoldenRingSlotIndex(): Int {
        for (i in 1 until maxSlots) {
            if (slots[i]?.populated != true) {
                return i
            }
        }
        val chosen = ringCursor.coerceIn(1, maxSlots - 1)
        ringCursor = if (chosen + 1 < maxSlots) chosen + 1 else 1
        return chosen
    }

    private fun ensureSlotAllocated(index: Int): RefSlot {
        val existing = slots[index]
        if (existing != null && !existing.anchorSrc.isRecycled && !existing.refOut.isRecycled) {
            return existing
        }
        existing?.close()
        val anchor = createBitmap(width, height)
        val out = createBitmap(outWidth, outHeight)
        return RefSlot(index, anchor, out).also { slots[index] = it }
    }

    override fun close() {
        for (i in slots.indices) {
            slots[i]?.close()
            slots[i] = null
        }
        lastEmittedSlotIndex = -1
    }

    companion object {
        const val MAX_REF_CACHE_BYTES = 48L * 1024L * 1024L

        @JvmOverloads
        fun computeMaxSlots(width: Int, height: Int, scale: Int = EnhanceConfig.FIXED_SCALE): Int {
            if (width <= 0 || height <= 0) return 1
            val s = scale.coerceIn(2, 4).toLong()
            val bytesPerSlot = 4L * (1L + s * s) * width.toLong() * height.toLong()
            if (bytesPerSlot <= 0L) return 1
            return (MAX_REF_CACHE_BYTES / bytesPerSlot).toInt().coerceIn(1, 4)
        }

        @JvmOverloads
        fun create(width: Int, height: Int, scale: Int = EnhanceConfig.FIXED_SCALE): ReferenceFrameRing {
            val cleanScale = scale.coerceIn(2, 4)
            val maxSlots = computeMaxSlots(width, height, cleanScale)
            val outW = width * cleanScale
            val outH = height * cleanScale
            return ReferenceFrameRing(width, height, outW, outH, maxSlots, cleanScale)
        }
    }
}

/**
 * Video-coding-inspired frame analysis, GME motion search, dynamic ROI selection, and anchor
 * management for 2x animated super-resolution.
 */
object TemporalFrameAnalyzer {

    private const val BLOCK_SIZE = 8
    private const val HALF_BLOCK = 4
    private const val MAX_GME_SHIFT = 32
    private const val MAX_BMC_SHIFT = 24
    const val MAX_WARP_CHAIN_AGE = 12
    const val DEFAULT_MASK_DILATION_BLOCKS = 2
    const val WIDE_RF_MASK_DILATION_BLOCKS = 3
    private const val SCENE_CUT_DIRTY_PERCENT = 70

    @JvmStatic
    fun resolveMaskDilationBlocks(architecture: String?): Int {
        val arch = architecture?.lowercase().orEmpty()
        return if ((arch.contains("cugan") || arch.contains("esrgan") || arch.contains("rrdb")) &&
            !arch.contains("compact")
        ) {
            WIDE_RF_MASK_DILATION_BLOCKS
        } else {
            DEFAULT_MASK_DILATION_BLOCKS
        }
    }

    @JvmStatic
    fun buildWriteMask(
        diff: TemporalDiffResult,
        srcW: Int,
        srcH: Int,
        dilateBlocks: Int = DEFAULT_MASK_DILATION_BLOCKS,
    ): WriteMask {
        val bw = diff.blockWidth
        val bh = diff.blockHeight
        val d = dilateBlocks.coerceIn(0, 8)
        val out = ByteArray(bw * bh)
        if (diff.isIdentical || bw <= 0 || bh <= 0 || srcW <= 0 || srcH <= 0) {
            return WriteMask(bw, bh, out, 0, 0, 0, 0)
        }
        val src = diff.dirtyBlocks
        var minBx = bw
        var minBy = bh
        var maxBx = -1
        var maxBy = -1
        for (by in 0 until bh) {
            for (bx in 0 until bw) {
                if (src[by * bw + bx].toInt() == 0) continue
                val y0 = (by - d).coerceAtLeast(0)
                val y1 = (by + d).coerceAtMost(bh - 1)
                val x0 = (bx - d).coerceAtLeast(0)
                val x1 = (bx + d).coerceAtMost(bw - 1)
                if (x0 < minBx) minBx = x0
                if (y0 < minBy) minBy = y0
                if (x1 > maxBx) maxBx = x1
                if (y1 > maxBy) maxBy = y1
                for (yy in y0..y1) {
                    val rowOff = yy * bw
                    for (xx in x0..x1) {
                        out[rowOff + xx] = 1
                    }
                }
            }
        }
        if (minBx > maxBx || minBy > maxBy) {
            return WriteMask(bw, bh, out, 0, 0, 0, 0)
        }
        val supX0 = if (minBx == 0) 0 else (minBx * BLOCK_SIZE - HALF_BLOCK).coerceAtLeast(0)
        val supY0 = if (minBy == 0) 0 else (minBy * BLOCK_SIZE - HALF_BLOCK).coerceAtLeast(0)
        val supX1 = if (maxBx >= bw - 1) srcW else ((maxBx + 1) * BLOCK_SIZE + HALF_BLOCK).coerceAtMost(srcW)
        val supY1 = if (maxBy >= bh - 1) srcH else ((maxBy + 1) * BLOCK_SIZE + HALF_BLOCK).coerceAtMost(srcH)
        return WriteMask(bw, bh, out, supX0, supY0, supX1, supY1)
    }

    fun computeSignature(bitmap: Bitmap): Long {
        if (NativeAnimBridge.isAvailable()) {
            return NativeAnimBridge.nativeComputeFrameSignature(bitmap)
        }
        return computeSignatureKotlin(bitmap)
    }

    fun analyzeDiff(
        curBitmap: Bitmap,
        refBitmap: Bitmap,
        format: Int,
        dx: Int,
        dy: Int,
        rfMargin: Int,
    ): TemporalDiffResult {
        val w = curBitmap.width
        val h = curBitmap.height
        val bw = (w + BLOCK_SIZE - 1) / BLOCK_SIZE
        val bh = (h + BLOCK_SIZE - 1) / BLOCK_SIZE
        val dirtyBlocks = ByteArray(bw * bh)
        val stats = IntArray(6)

        if (NativeAnimBridge.isAvailable()) {
            if (NativeAnimBridge.nativeAnalyzeFrameDiff(
                    curBitmap = curBitmap,
                    refBitmap = refBitmap,
                    format = format,
                    dx = dx,
                    dy = dy,
                    rfMargin = rfMargin,
                    outDirtyBlocks = dirtyBlocks,
                    outStats = stats,
                )
            ) {
                return TemporalDiffResult(
                    blockWidth = bw,
                    blockHeight = bh,
                    totalBlocks = stats[5].takeIf { it > 0 } ?: dirtyBlocks.size,
                    dirtyBlockCount = stats[0],
                    dirtyBlocks = dirtyBlocks,
                    minDirtyX = stats[1],
                    minDirtyY = stats[2],
                    maxDirtyX = stats[3],
                    maxDirtyY = stats[4],
                )
            }
        }
        return analyzeDiffKotlin(curBitmap, refBitmap, format, dx, dy, rfMargin, dirtyBlocks)
    }

    fun estimateGlobalMotion(
        curBitmap: Bitmap,
        refBitmap: Bitmap,
        maxShift: Int = MAX_GME_SHIFT,
    ): IntArray {
        val motion = IntArray(4)
        if (NativeAnimBridge.isAvailable()) {
            if (NativeAnimBridge.nativeEstimateGlobalMotion(curBitmap, refBitmap, maxShift, motion)) {
                return motion
            }
        }
        return estimateGlobalMotionKotlin(curBitmap, refBitmap, maxShift)
    }

    fun copyOrShiftBitmap(src: Bitmap, dst: Bitmap, shiftX: Int, shiftY: Int) {
        if (NativeAnimBridge.isAvailable()) {
            if (NativeAnimBridge.nativeCopyOrShiftBitmap(src, dst, shiftX, shiftY)) {
                return
            }
        }
        copyOrShiftBitmapKotlin(src, dst, shiftX, shiftY)
    }

    fun copyBitmapRegion(src: Bitmap, dst: Bitmap, rectX: Int, rectY: Int, rectW: Int, rectH: Int) {
        if (rectW <= 0 || rectH <= 0) return
        if (NativeAnimBridge.isAvailable()) {
            if (NativeAnimBridge.nativeCopyBitmapRegion(src, dst, rectX, rectY, rectW, rectH)) {
                return
            }
        }
        copyBitmapRegionKotlin(src, dst, rectX, rectY, rectW, rectH)
    }

    /**
     * Updates [anchorDst] only at dirty `8x8` macroblock spans from [curSrc], guaranteeing
     * static regions retain their original anchor pixels while modified regions track latest state.
     */
    fun updateAnchorDirtyBlocks(
        curSrc: Bitmap,
        anchorDst: Bitmap,
        diff: TemporalDiffResult,
        warpChainAge: ByteArray? = null,
    ) {
        if (diff.isIdentical) return
        val w = curSrc.width
        val h = curSrc.height
        val bw = diff.blockWidth
        val bh = diff.blockHeight
        val mbW = (w + 15) / 16
        val dirty = diff.dirtyBlocks
        for (by in 0 until bh) {
            val y0 = by * BLOCK_SIZE
            val yH = min(h, y0 + BLOCK_SIZE) - y0
            if (yH <= 0) continue
            var bx = 0
            while (bx < bw) {
                if (dirty[by * bw + bx].toInt() == 0) {
                    bx++
                    continue
                }
                val startBx = bx
                while (bx < bw && dirty[by * bw + bx].toInt() != 0) {
                    if (warpChainAge != null) {
                        val mbi = (by / 2) * mbW + (bx / 2)
                        if (mbi in warpChainAge.indices) {
                            warpChainAge[mbi] = 0
                        }
                    }
                    bx++
                }
                val x0 = startBx * BLOCK_SIZE
                val xW = min(w, bx * BLOCK_SIZE) - x0
                copyBitmapRegion(curSrc, anchorDst, x0, y0, xW, yH)
            }
        }
    }

    data class BlockMotionResult(
        val plan: BlockMotionPlan,
        val residualDiff: TemporalDiffResult,
    )

    fun estimateBlockMotion(
        curBitmap: Bitmap,
        refBitmap: Bitmap,
        format: Int,
        zeroDiff: TemporalDiffResult,
        warpChainAges: ByteArray? = null,
        maxShift: Int = MAX_BMC_SHIFT,
    ): BlockMotionResult? {
        val w = curBitmap.width
        val h = curBitmap.height
        if (w < 32 || h < 32 || refBitmap.width != w || refBitmap.height != h) return null
        val bw = (w + 7) / 8
        val bh = (h + 7) / 8
        val mbW = (w + 15) / 16
        val mbH = (h + 15) / 16
        val total8 = bw * bh
        val totalMb = mbW * mbH
        if (zeroDiff.dirtyBlocks.size < total8) return null

        val outMvX = ShortArray(totalMb)
        val outMvY = ShortArray(totalMb)
        val outState = ByteArray(totalMb)
        val outRes8 = ByteArray(total8)
        val stats = IntArray(10)

        val ok = if (NativeAnimBridge.isAvailable()) {
            NativeAnimBridge.nativeEstimateBlockMotion(
                curBitmap = curBitmap,
                refBitmap = refBitmap,
                format = format,
                maxShift = maxShift,
                zeroDiffDirtyBlocks = zeroDiff.dirtyBlocks,
                warpChainAges = warpChainAges,
                outMvX = outMvX,
                outMvY = outMvY,
                outWarpedMbMask = outState,
                outResidualDirty8x8 = outRes8,
                outStats = stats,
            )
        } else {
            estimateBlockMotionKotlin(
                curBitmap = curBitmap,
                refBitmap = refBitmap,
                format = format,
                maxShift = maxShift,
                zeroDiffDirtyBlocks = zeroDiff.dirtyBlocks,
                warpChainAges = warpChainAges,
                outMvX = outMvX,
                outMvY = outMvY,
                outWarpedMbMask = outState,
                outResidualDirty8x8 = outRes8,
                outStats = stats,
            )
        }
        if (!ok) return null

        val plan = BlockMotionPlan(
            mbWidth = mbW,
            mbHeight = mbH,
            mvX = outMvX,
            mvY = outMvY,
            warpedMbMask = outState,
            nonZeroWarpCount = stats[5],
            warpDirtySrcX0 = stats[6],
            warpDirtySrcY0 = stats[7],
            warpDirtySrcX1 = stats[8],
            warpDirtySrcY1 = stats[9],
        )
        val resDiff = TemporalDiffResult(
            blockWidth = bw,
            blockHeight = bh,
            totalBlocks = total8,
            dirtyBlockCount = stats[0],
            dirtyBlocks = outRes8,
            minDirtyX = stats[1],
            minDirtyY = stats[2],
            maxDirtyX = stats[3],
            maxDirtyY = stats[4],
        )
        return BlockMotionResult(plan, resDiff)
    }

    fun applyBlockMotionWarp(
        baseAnchorSrc: Bitmap,
        dstAnchorSrc: Bitmap,
        baseRefOut: Bitmap,
        dstRefOut: Bitmap,
        blockMotion: BlockMotionPlan,
        scale: Int,
    ) {
        if (NativeAnimBridge.isAvailable()) {
            if (NativeAnimBridge.nativeApplyBlockMotionWarp(
                    baseAnchorBitmap = baseAnchorSrc,
                    dstAnchorBitmap = dstAnchorSrc,
                    baseRefOutBitmap = baseRefOut,
                    dstRefOutBitmap = dstRefOut,
                    mbW = blockMotion.mbWidth,
                    mbH = blockMotion.mbHeight,
                    scale = scale,
                    mvX = blockMotion.mvX,
                    mvY = blockMotion.mvY,
                    warpedMbMask = blockMotion.warpedMbMask,
                )
            ) {
                return
            }
        }
        applyBlockMotionWarpKotlin(
            baseAnchorSrc = baseAnchorSrc,
            dstAnchorSrc = dstAnchorSrc,
            baseRefOut = baseRefOut,
            dstRefOut = dstRefOut,
            blockMotion = blockMotion,
            scale = scale,
        )
    }

    private fun unionAlignedRects(a: IntArray, b: IntArray, outW: Int, outH: Int): IntArray {
        val aValid = a[2] > 0 && a[3] > 0
        val bValid = b[2] > 0 && b[3] > 0
        if (!aValid && !bValid) return intArrayOf(0, 0, 0, 0)
        if (!aValid) return b
        if (!bValid) return a
        val x0 = (min(a[0], b[0]) and 15.inv()).coerceIn(0, outW)
        val y0 = (min(a[1], b[1]) and 15.inv()).coerceIn(0, outH)
        val x1 = ((max(a[0] + a[2], b[0] + b[2]) + 15) and 15.inv()).coerceIn(x0, outW)
        val y1 = ((max(a[1] + a[3], b[1] + b[3]) + 15) and 15.inv()).coerceIn(y0, outH)
        return intArrayOf(x0, y0, x1 - x0, y1 - y0)
    }

    @JvmOverloads
    fun planFrame(
        curSrc: Bitmap,
        curSignature: Long,
        ring: ReferenceFrameRing,
        format: Int,
        tilePlan: TilePlan,
        allowCoalesce: Boolean,
        enableGmeAndRoi: Boolean,
        maskDilationBlocks: Int = DEFAULT_MASK_DILATION_BLOCKS,
        enableMaskedWriteBack: Boolean = true,
    ): FrameExecutionPlan {
        if (ring.isEmpty()) {
            return FrameExecutionPlan.FullKeyframe(-1)
        }

        val latestIdx = ring.lastEmittedSlotIndex.takeIf { ring.getSlot(it)?.populated == true } ?: 0
        val latestSlot = ring.getSlot(latestIdx) ?: return FrameExecutionPlan.FullKeyframe(-1)
        val rfMargin = tilePlan.overlapIn

        val latestDiff = analyzeDiff(curSrc, latestSlot.anchorSrc, format, 0, 0, rfMargin)
        if (latestDiff.isIdentical && allowCoalesce) {
            return FrameExecutionPlan.CoalesceWithPrevious(latestIdx)
        }

        var bestSlotIdx = latestIdx
        var bestDiff = latestDiff

        // Rank alternate slots using fast 64-bit Hamming distance and check candidates cleanly in order;
        // iterating all K<=4 slots avoids missing exact ring hits when small localized edits tie on signature.
        val candidates = ring.populatedIndices()
            .asSequence()
            .filter { it != latestIdx }
            .mapNotNull { idx ->
                ring.getSlot(idx)?.let { slot ->
                    idx to java.lang.Long.bitCount(curSignature xor slot.signature)
                }
            }
            .sortedWith(compareBy<Pair<Int, Int>> { it.second }.thenBy { it.first })
            .toList()

        for ((candIdx, _) in candidates) {
            val candSlot = ring.getSlot(candIdx) ?: continue
            val candDiff = analyzeDiff(curSrc, candSlot.anchorSrc, format, 0, 0, rfMargin)
            if (candDiff.dirtyBlockCount < bestDiff.dirtyBlockCount) {
                bestSlotIdx = candIdx
                bestDiff = candDiff
                if (bestDiff.isIdentical) {
                    break
                }
            }
        }

        if (bestDiff.isIdentical) {
            return FrameExecutionPlan.ReferenceSlotHit(bestSlotIdx)
        }

        val srcW = tilePlan.inputWidth
        val srcH = tilePlan.inputHeight
        val outW = tilePlan.outputWidth
        val outH = tilePlan.outputHeight
        val scale = tilePlan.scale.coerceIn(2, 4)
        val isSceneCut = bestDiff.dirtyBlockCount.toLong() * 100L >=
            bestDiff.totalBlocks.toLong() * SCENE_CUT_DIRTY_PERCENT.toLong()

        if (!enableGmeAndRoi) {
            if (enableMaskedWriteBack && !isSceneCut) {
                val wm = buildWriteMask(bestDiff, srcW, srcH, maskDilationBlocks)
                val encRect = wm.alignedEncoderRect(scale, outW, outH)
                return FrameExecutionPlan.FullKeyframe(
                    refSlotIndex = bestSlotIdx,
                    diff = bestDiff,
                    writeMask = wm,
                    encoderDirtyX = encRect[0],
                    encoderDirtyY = encRect[1],
                    encoderDirtyW = encRect[2],
                    encoderDirtyH = encRect[3],
                )
            }
            return FrameExecutionPlan.FullKeyframe(bestSlotIdx)
        }

        // GME for camera panning/scrolling when MV=(0,0) marks >35% blocks dirty on multi-tile frames.
        if (tilePlan.tileCount >= 4 &&
            latestDiff.dirtyBlockCount.toLong() * 100L > latestDiff.totalBlocks.toLong() * 35L
        ) {
            val baselineTiles = computeDirtyGridTiles(tilePlan, latestDiff, maskDilationBlocks, enableMaskedWriteBack)
            val motion = estimateGlobalMotion(curSrc, latestSlot.anchorSrc, MAX_GME_SHIFT)
            val candDx = motion[0]
            val candDy = motion[1]
            if (candDx != 0 || candDy != 0) {
                val gmeDiff = analyzeDiff(curSrc, latestSlot.anchorSrc, format, candDx, candDy, rfMargin)
                val gmeTiles = computeDirtyGridTiles(tilePlan, gmeDiff, maskDilationBlocks, enableMaskedWriteBack)
                if (gmeTiles.dirtyCount <= baselineTiles.dirtyCount - 2 &&
                    gmeTiles.dirtyCount * 4 <= baselineTiles.dirtyCount * 3
                ) {
                    if (gmeTiles.dirtyCount == 0) {
                        // Exposed border margin guarantees >=1 dirty block when shift != 0,
                        // unless maxShift clamped out empty dims. Safe guard: treat empty as hit.
                        return FrameExecutionPlan.ReferenceSlotHit(latestIdx)
                    }
                    val gmeMask = if (enableMaskedWriteBack) {
                        buildWriteMask(gmeDiff, srcW, srcH, maskDilationBlocks)
                    } else {
                        null
                    }
                    return FrameExecutionPlan.PartialGridTiles(
                        refSlotIndex = latestIdx,
                        dx = candDx,
                        dy = candDy,
                        tilePlan = tilePlan,
                        dirtyTiles = gmeTiles.mask,
                        dirtyTileCount = gmeTiles.dirtyCount,
                        diff = gmeDiff,
                        encoderDirtyX = 0,
                        encoderDirtyY = 0,
                        encoderDirtyW = outW,
                        encoderDirtyH = outH,
                        writeMask = gmeMask,
                    )
                }
            }
        }

        val writeMask = if (enableMaskedWriteBack) {
            buildWriteMask(bestDiff, srcW, srcH, maskDilationBlocks)
        } else {
            null
        }
        val gridTiles = computeDirtyGridTiles(tilePlan, bestDiff, maskDilationBlocks, enableMaskedWriteBack)
        if (gridTiles.dirtyCount >= 2 && tilePlan.tileCount >= 2) {
            val roi = tryBuildSingleTileRoi(
                diff = bestDiff,
                srcW = srcW,
                srcH = srcH,
                tileSize = tilePlan.tileSize,
                overlapIn = tilePlan.overlapIn,
                scale = scale,
                writeMask = writeMask,
            )
            if (roi != null) {
                return FrameExecutionPlan.SingleTileRoi(
                    refSlotIndex = bestSlotIdx,
                    roi = roi,
                    diff = bestDiff,
                    writeMask = writeMask,
                )
            }

            val atlas = tryBuildMultiTileRoiAtlas(
                diff = bestDiff,
                srcW = srcW,
                srcH = srcH,
                tileSize = tilePlan.tileSize,
                overlapIn = tilePlan.overlapIn,
                scale = scale,
                maskDilationBlocks = maskDilationBlocks,
                writeMask = writeMask,
            )
            if (atlas != null) {
                return FrameExecutionPlan.MultiTileRoiAtlas(
                    refSlotIndex = bestSlotIdx,
                    atlasTileSize = tilePlan.tileSize,
                    patches = atlas.patches,
                    diff = bestDiff,
                    encoderDirtyX = atlas.encX,
                    encoderDirtyY = atlas.encY,
                    encoderDirtyW = atlas.encW,
                    encoderDirtyH = atlas.encH,
                    writeMask = writeMask,
                )
            }
        }

        // 16x16 Block Motion Compensation (BMC + OBMC Warp) for local foreground/multi-object motion
        // when zero-motion diff misses SingleTileRoi/Atlas and marks >= 3 grid tiles dirty (10%..85% dirty blocks).
        val dirtyPercent = if (bestDiff.totalBlocks > 0) {
            (bestDiff.dirtyBlockCount.toLong() * 100L) / bestDiff.totalBlocks.toLong()
        } else {
            100L
        }
        if (tilePlan.tileCount >= 4 && gridTiles.dirtyCount >= 3 && dirtyPercent in 8L..85L) {
            val bestSlot = ring.getSlot(bestSlotIdx)
            if (bestSlot != null && bestSlot.populated) {
                val bmc = estimateBlockMotion(
                    curBitmap = curSrc,
                    refBitmap = bestSlot.anchorSrc,
                    format = format,
                    zeroDiff = bestDiff,
                    warpChainAges = bestSlot.warpChainAge,
                    maxShift = MAX_BMC_SHIFT,
                )
                if (bmc != null && bmc.plan.nonZeroWarpCount >= 2) {
                    val warpEncRect = bmc.plan.alignedWarpEncoderRect(scale, outW, outH)
                    if (bmc.residualDiff.isIdentical) {
                        return FrameExecutionPlan.BlockMotionWarpOnly(
                            refSlotIndex = bestSlotIdx,
                            blockMotion = bmc.plan,
                            encoderDirtyX = warpEncRect[0],
                            encoderDirtyY = warpEncRect[1],
                            encoderDirtyW = warpEncRect[2],
                            encoderDirtyH = warpEncRect[3],
                        )
                    }

                    val bmcMask = if (enableMaskedWriteBack) {
                        buildWriteMask(bmc.residualDiff, srcW, srcH, maskDilationBlocks)
                    } else {
                        null
                    }
                    val bmcRoi = tryBuildSingleTileRoi(
                        diff = bmc.residualDiff,
                        srcW = srcW,
                        srcH = srcH,
                        tileSize = tilePlan.tileSize,
                        overlapIn = tilePlan.overlapIn,
                        scale = scale,
                        writeMask = bmcMask,
                    )
                    if (bmcRoi != null) {
                        val unionEnc = unionAlignedRects(
                            warpEncRect,
                            intArrayOf(bmcRoi.encoderDirtyX, bmcRoi.encoderDirtyY, bmcRoi.encoderDirtyW, bmcRoi.encoderDirtyH),
                            outW,
                            outH,
                        )
                        return FrameExecutionPlan.SingleTileRoi(
                            refSlotIndex = bestSlotIdx,
                            roi = bmcRoi.copy(
                                encoderDirtyX = unionEnc[0],
                                encoderDirtyY = unionEnc[1],
                                encoderDirtyW = unionEnc[2],
                                encoderDirtyH = unionEnc[3],
                            ),
                            diff = bmc.residualDiff,
                            writeMask = bmcMask,
                            blockMotion = bmc.plan,
                        )
                    }

                    val bmcAtlas = tryBuildMultiTileRoiAtlas(
                        diff = bmc.residualDiff,
                        srcW = srcW,
                        srcH = srcH,
                        tileSize = tilePlan.tileSize,
                        overlapIn = tilePlan.overlapIn,
                        scale = scale,
                        maskDilationBlocks = maskDilationBlocks,
                        writeMask = bmcMask,
                    )
                    if (bmcAtlas != null) {
                        val unionEnc = unionAlignedRects(
                            warpEncRect,
                            intArrayOf(bmcAtlas.encX, bmcAtlas.encY, bmcAtlas.encW, bmcAtlas.encH),
                            outW,
                            outH,
                        )
                        return FrameExecutionPlan.MultiTileRoiAtlas(
                            refSlotIndex = bestSlotIdx,
                            atlasTileSize = tilePlan.tileSize,
                            patches = bmcAtlas.patches,
                            diff = bmc.residualDiff,
                            encoderDirtyX = unionEnc[0],
                            encoderDirtyY = unionEnc[1],
                            encoderDirtyW = unionEnc[2],
                            encoderDirtyH = unionEnc[3],
                            writeMask = bmcMask,
                            blockMotion = bmc.plan,
                        )
                    }

                    val bmcGrid = computeDirtyGridTiles(tilePlan, bmc.residualDiff, maskDilationBlocks, enableMaskedWriteBack)
                    if (bmcGrid.dirtyCount <= gridTiles.dirtyCount - 2 &&
                        bmcGrid.dirtyCount * 4 <= gridTiles.dirtyCount * 3
                    ) {
                        val resBox = bmcMask?.alignedEncoderRect(scale, outW, outH)
                            ?: computeDirtyTilesOutputBox(tilePlan, bmcGrid.mask)
                        val unionEnc = unionAlignedRects(warpEncRect, resBox, outW, outH)
                        return FrameExecutionPlan.PartialGridTiles(
                            refSlotIndex = bestSlotIdx,
                            dx = 0,
                            dy = 0,
                            tilePlan = tilePlan,
                            dirtyTiles = bmcGrid.mask,
                            dirtyTileCount = bmcGrid.dirtyCount,
                            diff = bmc.residualDiff,
                            encoderDirtyX = unionEnc[0],
                            encoderDirtyY = unionEnc[1],
                            encoderDirtyW = unionEnc[2],
                            encoderDirtyH = unionEnc[3],
                            writeMask = bmcMask,
                            blockMotion = bmc.plan,
                        )
                    }
                }
            }
        }

        if (gridTiles.dirtyCount >= tilePlan.tileCount) {
            if (writeMask != null && !isSceneCut) {
                val encRect = writeMask.alignedEncoderRect(scale, outW, outH)
                return FrameExecutionPlan.FullKeyframe(
                    refSlotIndex = bestSlotIdx,
                    diff = bestDiff,
                    writeMask = writeMask,
                    encoderDirtyX = encRect[0],
                    encoderDirtyY = encRect[1],
                    encoderDirtyW = encRect[2],
                    encoderDirtyH = encRect[3],
                )
            }
            return FrameExecutionPlan.FullKeyframe(bestSlotIdx)
        }

        val dirtyBox = if (writeMask != null) {
            writeMask.alignedEncoderRect(scale, outW, outH)
        } else {
            computeDirtyTilesOutputBox(tilePlan, gridTiles.mask)
        }
        return FrameExecutionPlan.PartialGridTiles(
            refSlotIndex = bestSlotIdx,
            dx = 0,
            dy = 0,
            tilePlan = tilePlan,
            dirtyTiles = gridTiles.mask,
            dirtyTileCount = gridTiles.dirtyCount,
            diff = bestDiff,
            encoderDirtyX = dirtyBox[0],
            encoderDirtyY = dirtyBox[1],
            encoderDirtyW = dirtyBox[2],
            encoderDirtyH = dirtyBox[3],
            writeMask = writeMask,
        )
    }

    internal data class GridDirtyResult(
        val mask: BooleanArray,
        val dirtyCount: Int,
    )

    @JvmOverloads
    internal fun computeDirtyGridTiles(
        tilePlan: TilePlan,
        diff: TemporalDiffResult,
        maskDilationBlocks: Int = 0,
        includeMaskSupport: Boolean = false,
    ): GridDirtyResult {
        val xCount = tilePlan.xSlices.size
        val yCount = tilePlan.ySlices.size
        val dirtyX = BooleanArray(xCount)
        val dirtyY = BooleanArray(yCount)
        val overlap = tilePlan.overlapIn
        val maskReach = if (includeMaskSupport) {
            maskDilationBlocks.coerceIn(0, 8) * BLOCK_SIZE + HALF_BLOCK
        } else {
            0
        }
        val expand = max(overlap, maskReach)
        val scale = tilePlan.scale.coerceIn(2, 4)
        val x0Slices = IntArray(xCount) { tilePlan.xSlices[it].dstStart / scale }
        val x1Slices = IntArray(xCount) {
            (tilePlan.xSlices[it].dstStart + tilePlan.xSlices[it].validLen + scale - 1) / scale
        }
        val y0Slices = IntArray(yCount) { tilePlan.ySlices[it].dstStart / scale }
        val y1Slices = IntArray(yCount) {
            (tilePlan.ySlices[it].dstStart + tilePlan.ySlices[it].validLen + scale - 1) / scale
        }

        val mask = BooleanArray(tilePlan.tileCount)
        if (diff.isIdentical) {
            return GridDirtyResult(mask, 0)
        }

        val bw = diff.blockWidth
        val bh = diff.blockHeight
        val blocks = diff.dirtyBlocks
        val w = tilePlan.inputWidth
        val h = tilePlan.inputHeight

        // Expand every dirty 8x8 block by max(overlapIn, maskSupport) so every pixel with M > 0
        // is covered by all overlapping Partition-of-Unity tiles (`vW == 1.0`).
        val tileGridDirty = Array(yCount) { BooleanArray(xCount) }
        for (by in 0 until bh) {
            val expY0 = (by * BLOCK_SIZE - expand).coerceAtLeast(0)
            val expY1 = min(h, by * BLOCK_SIZE + BLOCK_SIZE) + expand
            var anyY = false
            for (yi in 0 until yCount) {
                dirtyY[yi] = expY0 < y1Slices[yi] && expY1 > y0Slices[yi]
                if (dirtyY[yi]) anyY = true
            }
            if (!anyY) continue

            for (bx in 0 until bw) {
                if (blocks[by * bw + bx].toInt() == 0) continue
                val expX0 = (bx * BLOCK_SIZE - expand).coerceAtLeast(0)
                val expX1 = min(w, bx * BLOCK_SIZE + BLOCK_SIZE) + expand
                for (xi in 0 until xCount) {
                    dirtyX[xi] = expX0 < x1Slices[xi] && expX1 > x0Slices[xi]
                }
                for (yi in 0 until yCount) {
                    if (!dirtyY[yi]) continue
                    val rowMask = tileGridDirty[yi]
                    for (xi in 0 until xCount) {
                        if (dirtyX[xi]) {
                            rowMask[xi] = true
                        }
                    }
                }
            }
        }

        var count = 0
        for (yi in 0 until yCount) {
            for (xi in 0 until xCount) {
                if (tileGridDirty[yi][xi]) {
                    mask[yi * xCount + xi] = true
                    count++
                }
            }
        }
        return GridDirtyResult(mask, count)
    }

    @JvmOverloads
    internal fun tryBuildSingleTileRoi(
        diff: TemporalDiffResult,
        srcW: Int,
        srcH: Int,
        tileSize: Int,
        overlapIn: Int,
        scale: Int = EnhanceConfig.FIXED_SCALE,
        writeMask: WriteMask? = null,
    ): RoiPlan? {
        if (diff.isIdentical || srcW <= 0 || srcH <= 0 || tileSize < 32) {
            return null
        }
        val minX = diff.minDirtyX
        val minY = diff.minDirtyY
        val maxX = diff.maxDirtyX
        val maxY = diff.maxDirtyY
        if (minX >= maxX || minY >= maxY) return null

        val rawInnerX0 = if (minX > overlapIn) minX - overlapIn else 0
        val rawInnerY0 = if (minY > overlapIn) minY - overlapIn else 0
        val rawInnerX1 = if (maxX < srcW - overlapIn) maxX + overlapIn else srcW
        val rawInnerY1 = if (maxY < srcH - overlapIn) maxY + overlapIn else srcH

        val innerX0 = if (writeMask != null) min(rawInnerX0, writeMask.supportSrcX0) else rawInnerX0
        val innerY0 = if (writeMask != null) min(rawInnerY0, writeMask.supportSrcY0) else rawInnerY0
        val innerX1 = if (writeMask != null) max(rawInnerX1, writeMask.supportSrcX1) else rawInnerX1
        val innerY1 = if (writeMask != null) max(rawInnerY1, writeMask.supportSrcY1) else rawInnerY1

        val featherLeft = innerX0 > 0
        val featherTop = innerY0 > 0
        val featherRight = innerX1 < srcW
        val featherBottom = innerY1 < srcH

        val needX0 = if (featherLeft) (innerX0 - overlapIn).coerceAtLeast(0) else innerX0
        val needY0 = if (featherTop) (innerY0 - overlapIn).coerceAtLeast(0) else innerY0
        val needX1 = if (featherRight) (innerX1 + overlapIn).coerceAtMost(srcW) else innerX1
        val needY1 = if (featherBottom) (innerY1 + overlapIn).coerceAtMost(srcH) else innerY1

        if (needX1 - needX0 > tileSize || needY1 - needY0 > tileSize) {
            return null
        }

        val roiSrcX = placeCropStart(needX0, needX1, srcW, tileSize)
        val roiSrcY = placeCropStart(needY0, needY1, srcH, tileSize)
        val cleanScale = scale.coerceIn(2, 4)

        val validX0 = (innerX0 - roiSrcX) * cleanScale
        val validY0 = (innerY0 - roiSrcY) * cleanScale
        val validW = (innerX1 - innerX0) * cleanScale
        val validH = (innerY1 - innerY0) * cleanScale
        val dstX = innerX0 * cleanScale
        val dstY = innerY0 * cleanScale

        val coreSrcX0 = minX.coerceIn(0, srcW)
        val coreSrcY0 = minY.coerceIn(0, srcH)
        val coreSrcX1 = maxX.coerceIn(coreSrcX0, srcW)
        val coreSrcY1 = maxY.coerceIn(coreSrcY0, srcH)

        val encRect = writeMask?.alignedEncoderRect(cleanScale, srcW * cleanScale, srcH * cleanScale)
        val encX = encRect?.get(0) ?: dstX
        val encY = encRect?.get(1) ?: dstY
        val encW = encRect?.get(2) ?: validW
        val encH = encRect?.get(3) ?: validH

        return RoiPlan(
            roiSrcX = roiSrcX,
            roiSrcY = roiSrcY,
            dstX = dstX,
            dstY = dstY,
            validX0 = validX0,
            validY0 = validY0,
            validW = validW,
            validH = validH,
            featherLeft = featherLeft,
            featherTop = featherTop,
            featherRight = featherRight,
            featherBottom = featherBottom,
            coreSrcX0 = coreSrcX0,
            coreSrcY0 = coreSrcY0,
            coreSrcX1 = coreSrcX1,
            coreSrcY1 = coreSrcY1,
            encoderDirtyX = encX,
            encoderDirtyY = encY,
            encoderDirtyW = encW,
            encoderDirtyH = encH,
        )
    }

    private fun placeCropStart(needStart: Int, needEnd: Int, imgLen: Int, tileSize: Int): Int {
        val maxStart = (imgLen - tileSize).coerceAtLeast(0)
        val minAllowed = (needEnd - tileSize).coerceAtLeast(0)
        val maxAllowed = needStart.coerceAtMost(maxStart)
        val centered = (needStart + needEnd - tileSize) / 2
        return centered.coerceIn(minAllowed, maxAllowed.coerceAtLeast(minAllowed))
    }

    internal data class BuiltAtlas(
        val patches: List<AtlasPatchPlan>,
        val encX: Int,
        val encY: Int,
        val encW: Int,
        val encH: Int,
    )

    private class DirtyClusterBox(
        var coreMinX: Int,
        var coreMinY: Int,
        var coreMaxX: Int,
        var coreMaxY: Int,
        var innerX0: Int,
        var innerY0: Int,
        var innerX1: Int,
        var innerY1: Int,
    )

    @JvmOverloads
    internal fun tryBuildMultiTileRoiAtlas(
        diff: TemporalDiffResult,
        srcW: Int,
        srcH: Int,
        tileSize: Int,
        overlapIn: Int,
        scale: Int = EnhanceConfig.FIXED_SCALE,
        maskDilationBlocks: Int = DEFAULT_MASK_DILATION_BLOCKS,
        writeMask: WriteMask? = null,
    ): BuiltAtlas? {
        if (diff.isIdentical || srcW <= 0 || srcH <= 0 || tileSize < 96 || tileSize % 2 != 0) {
            return null
        }
        val bw = diff.blockWidth
        val bh = diff.blockHeight
        if (bw <= 0 || bh <= 0) return null

        // Run 8-connected component labeling on raw dirtyBlocks so disjoint dirty clusters stay separate
        // even before dilation, then expand each cluster's inner write box by max(overlapIn, maskReach).
        val visited = BooleanArray(bw * bh)
        val queue = IntArray(bw * bh)
        val rawBlocks = diff.dirtyBlocks
        val maskReach = if (writeMask != null) {
            maskDilationBlocks.coerceIn(0, 8) * BLOCK_SIZE + HALF_BLOCK
        } else {
            overlapIn
        }
        val innerPad = max(overlapIn, maskReach)
        val clusters = ArrayList<DirtyClusterBox>(8)

        for (by in 0 until bh) {
            for (bx in 0 until bw) {
                val root = by * bw + bx
                if (visited[root] || rawBlocks[root].toInt() == 0) continue
                var head = 0
                var tail = 0
                visited[root] = true
                queue[tail++] = root
                var minBx = bx
                var minBy = by
                var maxBx = bx
                var maxBy = by
                while (head < tail) {
                    val cur = queue[head++]
                    val cy = cur / bw
                    val cx = cur - cy * bw
                    if (cx < minBx) minBx = cx
                    if (cy < minBy) minBy = cy
                    if (cx > maxBx) maxBx = cx
                    if (cy > maxBy) maxBy = cy
                    val ny0 = (cy - 1).coerceAtLeast(0)
                    val ny1 = (cy + 1).coerceAtMost(bh - 1)
                    val nx0 = (cx - 1).coerceAtLeast(0)
                    val nx1 = (cx + 1).coerceAtMost(bw - 1)
                    for (ny in ny0..ny1) {
                        val rowOff = ny * bw
                        for (nx in nx0..nx1) {
                            val ni = rowOff + nx
                            if (!visited[ni] && rawBlocks[ni].toInt() != 0) {
                                visited[ni] = true
                                queue[tail++] = ni
                            }
                        }
                    }
                }
                val cMinX = minBx * BLOCK_SIZE
                val cMinY = minBy * BLOCK_SIZE
                val cMaxX = min(srcW, (maxBx + 1) * BLOCK_SIZE)
                val cMaxY = min(srcH, (maxBy + 1) * BLOCK_SIZE)
                val inX0 = if (cMinX > innerPad) cMinX - innerPad else 0
                val inY0 = if (cMinY > innerPad) cMinY - innerPad else 0
                val inX1 = if (cMaxX < srcW - innerPad) cMaxX + innerPad else srcW
                val inY1 = if (cMaxY < srcH - innerPad) cMaxY + innerPad else srcH
                clusters.add(DirtyClusterBox(cMinX, cMinY, cMaxX, cMaxY, inX0, inY0, inX1, inY1))
            }
        }

        if (clusters.size < 2) return null

        // Merge any two clusters whose inner write-back boxes overlap or touch so all remaining
        // clusters are strictly disjoint in dstBitmap (order-independent ROI write-back).
        var merged = true
        while (merged && clusters.size > 1) {
            merged = false
            outer@ for (i in 0 until clusters.size) {
                val a = clusters[i]
                for (j in i + 1 until clusters.size) {
                    val b = clusters[j]
                    val overlapX = a.innerX0 <= b.innerX1 && b.innerX0 <= a.innerX1
                    val overlapY = a.innerY0 <= b.innerY1 && b.innerY0 <= a.innerY1
                    if (overlapX && overlapY) {
                        a.coreMinX = min(a.coreMinX, b.coreMinX)
                        a.coreMinY = min(a.coreMinY, b.coreMinY)
                        a.coreMaxX = max(a.coreMaxX, b.coreMaxX)
                        a.coreMaxY = max(a.coreMaxY, b.coreMaxY)
                        a.innerX0 = min(a.innerX0, b.innerX0)
                        a.innerY0 = min(a.innerY0, b.innerY0)
                        a.innerX1 = max(a.innerX1, b.innerX1)
                        a.innerY1 = max(a.innerY1, b.innerY1)
                        clusters.removeAt(j)
                        merged = true
                        break@outer
                    }
                }
            }
        }

        // If 5..6 tiny clusters exist, greedily merge the closest pair by union-area delta down to 4.
        while (clusters.size in 5..6) {
            var bestI = 0
            var bestJ = 1
            var bestDelta = Long.MAX_VALUE
            for (i in 0 until clusters.size) {
                val a = clusters[i]
                val areaA = (a.innerX1 - a.innerX0).toLong() * (a.innerY1 - a.innerY0).toLong()
                for (j in i + 1 until clusters.size) {
                    val b = clusters[j]
                    val areaB = (b.innerX1 - b.innerX0).toLong() * (b.innerY1 - b.innerY0).toLong()
                    val ux0 = min(a.innerX0, b.innerX0)
                    val uy0 = min(a.innerY0, b.innerY0)
                    val ux1 = max(a.innerX1, b.innerX1)
                    val uy1 = max(a.innerY1, b.innerY1)
                    val unionArea = (ux1 - ux0).toLong() * (uy1 - uy0).toLong()
                    val delta = unionArea - areaA - areaB
                    if (delta < bestDelta) {
                        bestDelta = delta
                        bestI = i
                        bestJ = j
                    }
                }
            }
            val a = clusters[bestI]
            val b = clusters[bestJ]
            a.coreMinX = min(a.coreMinX, b.coreMinX)
            a.coreMinY = min(a.coreMinY, b.coreMinY)
            a.coreMaxX = max(a.coreMaxX, b.coreMaxX)
            a.coreMaxY = max(a.coreMaxY, b.coreMaxY)
            a.innerX0 = min(a.innerX0, b.innerX0)
            a.innerY0 = min(a.innerY0, b.innerY0)
            a.innerX1 = max(a.innerX1, b.innerX1)
            a.innerY1 = max(a.innerY1, b.innerY1)
            clusters.removeAt(bestJ)
            // Re-merge any newly overlapping boxes.
            var recheck = true
            while (recheck && clusters.size > 1) {
                recheck = false
                loop2@ for (i in 0 until clusters.size) {
                    val c1 = clusters[i]
                    for (j in i + 1 until clusters.size) {
                        val c2 = clusters[j]
                        if (c1.innerX0 <= c2.innerX1 && c2.innerX0 <= c1.innerX1 &&
                            c1.innerY0 <= c2.innerY1 && c2.innerY0 <= c1.innerY1
                        ) {
                            c1.coreMinX = min(c1.coreMinX, c2.coreMinX)
                            c1.coreMinY = min(c1.coreMinY, c2.coreMinY)
                            c1.coreMaxX = max(c1.coreMaxX, c2.coreMaxX)
                            c1.coreMaxY = max(c1.coreMaxY, c2.coreMaxY)
                            c1.innerX0 = min(c1.innerX0, c2.innerX0)
                            c1.innerY0 = min(c1.innerY0, c2.innerY0)
                            c1.innerX1 = max(c1.innerX1, c2.innerX1)
                            c1.innerY1 = max(c1.innerY1, c2.innerY1)
                            clusters.removeAt(j)
                            recheck = true
                            break@loop2
                        }
                    }
                }
            }
        }

        if (clusters.size !in 2..4) return null

        val cleanScale = scale.coerceIn(2, 4)
        val effOverlap = TilePlan.clampOverlapIn(tileSize, overlapIn)
        // Minimum internal receptive-field gutter between adjacent slots inside [T, T].
        // Note: on TwoPass2x virtual tiles (`tileSize <= 128`), `12` virtual px = `24` Pass-2 mid px.
        val minRfGutter = when {
            tileSize <= 128 -> 12
            maskDilationBlocks >= WIDE_RF_MASK_DILATION_BLOCKS -> 20
            else -> 16
        }
        val gutter = max(effOverlap, minRfGutter)
        val half = tileSize / 2

        val layouts: List<Array<IntArray>> = if (clusters.size == 2) {
            listOf(
                arrayOf(intArrayOf(0, 0, half, tileSize), intArrayOf(half, 0, half, tileSize)),
                arrayOf(intArrayOf(0, 0, tileSize, half), intArrayOf(0, half, tileSize, half)),
                arrayOf(intArrayOf(0, 0, half, half), intArrayOf(half, half, half, half)),
            )
        } else {
            listOf(
                arrayOf(
                    intArrayOf(0, 0, half, half),
                    intArrayOf(half, 0, half, half),
                    intArrayOf(0, half, half, half),
                    intArrayOf(half, half, half, half),
                ),
            )
        }

        val outW = srcW * cleanScale
        val outH = srcH * cleanScale
        val globalEncRect = writeMask?.alignedEncoderRect(cleanScale, outW, outH)

        for (slots in layouts) {
            val packed = tryAssignClustersToSlots(
                clusters = clusters,
                slots = slots,
                srcW = srcW,
                srcH = srcH,
                tileSize = tileSize,
                effOverlap = effOverlap,
                gutter = gutter,
                cleanScale = cleanScale,
            ) ?: continue

            val encX: Int
            val encY: Int
            val encW: Int
            val encH: Int
            if (globalEncRect != null && globalEncRect[2] > 0 && globalEncRect[3] > 0) {
                encX = globalEncRect[0]
                encY = globalEncRect[1]
                encW = globalEncRect[2]
                encH = globalEncRect[3]
            } else {
                var minDstX = outW
                var minDstY = outH
                var maxDstX = 0
                var maxDstY = 0
                for (p in packed) {
                    minDstX = min(minDstX, p.roi.dstX)
                    minDstY = min(minDstY, p.roi.dstY)
                    maxDstX = max(maxDstX, p.roi.dstX + p.roi.validW)
                    maxDstY = max(maxDstY, p.roi.dstY + p.roi.validH)
                }
                val ax0 = (minDstX and 15.inv()).coerceIn(0, outW)
                val ay0 = (minDstY and 15.inv()).coerceIn(0, outH)
                val ax1 = ((maxDstX + 15) and 15.inv()).coerceIn(ax0, outW)
                val ay1 = ((maxDstY + 15) and 15.inv()).coerceIn(ay0, outH)
                encX = ax0
                encY = ay0
                encW = ax1 - ax0
                encH = ay1 - ay0
            }
            return BuiltAtlas(packed, encX, encY, encW, encH)
        }
        return null
    }

    private fun tryAssignClustersToSlots(
        clusters: List<DirtyClusterBox>,
        slots: Array<IntArray>,
        srcW: Int,
        srcH: Int,
        tileSize: Int,
        effOverlap: Int,
        gutter: Int,
        cleanScale: Int,
    ): List<AtlasPatchPlan>? {
        val k = clusters.size
        if (k > slots.size) return null
        val usedSlot = BooleanArray(slots.size)
        val result = arrayOfNulls<AtlasPatchPlan>(k)

        fun backtrack(cIdx: Int): Boolean {
            if (cIdx == k) return true
            val c = clusters[cIdx]
            for (sIdx in slots.indices) {
                if (usedSlot[sIdx]) continue
                val s = slots[sIdx]
                val patch = buildSingleAtlasPatch(
                    c = c,
                    slotX = s[0],
                    slotY = s[1],
                    slotW = s[2],
                    slotH = s[3],
                    srcW = srcW,
                    srcH = srcH,
                    tileSize = tileSize,
                    effOverlap = effOverlap,
                    gutter = gutter,
                    cleanScale = cleanScale,
                ) ?: continue
                usedSlot[sIdx] = true
                result[cIdx] = patch
                if (backtrack(cIdx + 1)) return true
                usedSlot[sIdx] = false
                result[cIdx] = null
            }
            return false
        }

        if (!backtrack(0)) return null
        return result.map { it!! }
    }

    private fun buildSingleAtlasPatch(
        c: DirtyClusterBox,
        slotX: Int,
        slotY: Int,
        slotW: Int,
        slotH: Int,
        srcW: Int,
        srcH: Int,
        tileSize: Int,
        effOverlap: Int,
        gutter: Int,
        cleanScale: Int,
    ): AtlasPatchPlan? {
        val innerW = c.innerX1 - c.innerX0
        val innerH = c.innerY1 - c.innerY0
        if (innerW <= 0 || innerH <= 0) return null

        val featherLeft = c.innerX0 > 0
        val featherTop = c.innerY0 > 0
        val featherRight = c.innerX1 < srcW
        val featherBottom = c.innerY1 < srcH

        val marginL = when {
            slotX > 0 -> gutter
            featherLeft -> effOverlap
            else -> 0
        }
        val marginR = when {
            slotX + slotW < tileSize -> gutter
            featherRight -> effOverlap
            else -> 0
        }
        val marginT = when {
            slotY > 0 -> gutter
            featherTop -> effOverlap
            else -> 0
        }
        val marginB = when {
            slotY + slotH < tileSize -> gutter
            featherBottom -> effOverlap
            else -> 0
        }

        if (innerW + marginL + marginR > slotW || innerH + marginT + marginB > slotH) {
            return null
        }

        val slackX = slotW - marginL - marginR - innerW
        val slackY = slotH - marginT - marginB - innerH
        val localInnerX0 = marginL + slackX / 2
        val localInnerY0 = marginT + slackY / 2
        val cropSrcX = c.innerX0 - localInnerX0
        val cropSrcY = c.innerY0 - localInnerY0

        val dstX = c.innerX0 * cleanScale
        val dstY = c.innerY0 * cleanScale
        val validX0 = (slotX + localInnerX0) * cleanScale
        val validY0 = (slotY + localInnerY0) * cleanScale
        val validW = innerW * cleanScale
        val validH = innerH * cleanScale
        val outW = srcW * cleanScale
        val outH = srcH * cleanScale
        val pEncX0 = (dstX and 15.inv()).coerceIn(0, outW)
        val pEncY0 = (dstY and 15.inv()).coerceIn(0, outH)
        val pEncX1 = ((dstX + validW + 15) and 15.inv()).coerceIn(pEncX0, outW)
        val pEncY1 = ((dstY + validH + 15) and 15.inv()).coerceIn(pEncY0, outH)

        return AtlasPatchPlan(
            slotX = slotX,
            slotY = slotY,
            slotW = slotW,
            slotH = slotH,
            cropSrcX = cropSrcX,
            cropSrcY = cropSrcY,
            roi = RoiPlan(
                roiSrcX = cropSrcX,
                roiSrcY = cropSrcY,
                dstX = dstX,
                dstY = dstY,
                validX0 = validX0,
                validY0 = validY0,
                validW = validW,
                validH = validH,
                featherLeft = featherLeft,
                featherTop = featherTop,
                featherRight = featherRight,
                featherBottom = featherBottom,
                coreSrcX0 = c.coreMinX.coerceIn(0, srcW),
                coreSrcY0 = c.coreMinY.coerceIn(0, srcH),
                coreSrcX1 = c.coreMaxX.coerceIn(0, srcW),
                coreSrcY1 = c.coreMaxY.coerceIn(0, srcH),
                encoderDirtyX = pEncX0,
                encoderDirtyY = pEncY0,
                encoderDirtyW = pEncX1 - pEncX0,
                encoderDirtyH = pEncY1 - pEncY0,
            ),
        )
    }

    private fun computeDirtyTilesOutputBox(tilePlan: TilePlan, dirtyTiles: BooleanArray): IntArray {
        var minX = tilePlan.outputWidth
        var minY = tilePlan.outputHeight
        var maxX = 0
        var maxY = 0
        for (i in tilePlan.tiles.indices) {
            if (!dirtyTiles[i]) continue
            val step = tilePlan.tiles[i]
            minX = min(minX, step.dstX)
            minY = min(minY, step.dstY)
            maxX = max(maxX, step.dstX + step.validW)
            maxY = max(maxY, step.dstY + step.validH)
        }
        if (minX >= maxX || minY >= maxY) {
            return intArrayOf(0, 0, 0, 0)
        }
        val x0 = minX.coerceIn(0, tilePlan.outputWidth)
        val y0 = minY.coerceIn(0, tilePlan.outputHeight)
        val x1 = maxX.coerceIn(x0, tilePlan.outputWidth)
        val y1 = maxY.coerceIn(y0, tilePlan.outputHeight)
        return intArrayOf(x0, y0, x1 - x0, y1 - y0)
    }

    // ---- Pure Kotlin / Robolectric JVM Fallbacks ----

    private fun readPixels(bitmap: Bitmap): IntArray {
        val w = bitmap.width
        val h = bitmap.height
        val px = IntArray(w * h)
        bitmap.getPixels(px, 0, w, 0, 0, w, h)
        return px
    }

    private fun pixelLumaFromArgb(argb: Int): Int {
        val r = (argb ushr 16) and 0xFF
        val g = (argb ushr 8) and 0xFF
        val b = argb and 0xFF
        return (77 * r + 150 * g + 29 * b) ushr 8
    }

    internal fun computeSignatureKotlin(bitmap: Bitmap): Long {
        val w = bitmap.width
        val h = bitmap.height
        if (w <= 0 || h <= 0) return 0L
        val px = readPixels(bitmap)
        val cellSum = LongArray(256)
        val cellCount = IntArray(256)
        for (y in 0 until h) {
            val cy = (y * 16) / h
            val rowOff = y * w
            for (x in 0 until w) {
                val cx = (x * 16) / w
                val idx = cy * 16 + cx
                val argb = px[rowOff + x]
                val a = (argb ushr 24) and 0xFF
                val valWeighted = (pixelLumaFromArgb(argb) * 3 + a) ushr 2
                cellSum[idx] += valWeighted.toLong()
                cellCount[idx]++
            }
        }
        val q16 = IntArray(256) { i ->
            if (cellCount[i] > 0) (cellSum[i] / cellCount[i]).toInt() else 0
        }
        val q8 = IntArray(64)
        var globalSum = 0
        for (r in 0 until 8) {
            for (c in 0 until 8) {
                val b0 = (r * 2) * 16 + (c * 2)
                val v = (q16[b0] + q16[b0 + 1] + q16[b0 + 16] + q16[b0 + 17]) ushr 2
                q8[r * 8 + c] = v
                globalSum += v
            }
        }
        val globalMean = globalSum / 64
        var sig = 0L
        for (r in 0 until 8) {
            var rowMin = 255
            var rowMax = 0
            var rowSum = 0
            for (c in 0 until 8) {
                val v = q8[r * 8 + c]
                if (v < rowMin) rowMin = v
                if (v > rowMax) rowMax = v
                rowSum += v
            }
            val thresh = if (rowMax - rowMin >= 4) rowSum / 8 else globalMean
            for (c in 0 until 8) {
                if (q8[r * 8 + c] >= thresh) {
                    sig = sig or (1L shl (r * 8 + c))
                }
            }
        }
        return sig
    }

    internal fun analyzeDiffKotlin(
        curBitmap: Bitmap,
        refBitmap: Bitmap,
        format: Int,
        dx: Int,
        dy: Int,
        rfMargin: Int,
        outDirtyBlocks: ByteArray,
    ): TemporalDiffResult {
        val w = curBitmap.width
        val h = curBitmap.height
        val curPx = readPixels(curBitmap)
        val refPx = readPixels(refBitmap)
        val bw = (w + BLOCK_SIZE - 1) / BLOCK_SIZE
        val bh = (h + BLOCK_SIZE - 1) / BLOCK_SIZE
        val isGif = format == AnimHeader.FORMAT_GIF
        val peakHard = if (isGif) 28 else 16
        val peakSoft = if (isGif) 18 else 10
        val quadMaxThresh = if (isGif) 10.0f else 6.0f
        val quadMeanThresh = if (isGif) 3.5f else 2.0f
        val margin = max(0, rfMargin)

        var dirtyCount = 0
        var minPxX = w
        var minPxY = h
        var maxPxX = 0
        var maxPxY = 0

        for (by in 0 until bh) {
            val y0 = by * BLOCK_SIZE
            val y1 = min(h, y0 + BLOCK_SIZE)
            val exposedY = dy != 0 && ((dy > 0 && y0 < dy + margin) || (dy < 0 && y1 > h + dy - margin))

            for (bx in 0 until bw) {
                val x0 = bx * BLOCK_SIZE
                val x1 = min(w, x0 + BLOCK_SIZE)
                val exposedX = dx != 0 && ((dx > 0 && x0 < dx + margin) || (dx < 0 && x1 > w + dx - margin))
                var blockDirty = exposedY || exposedX

                if (!blockDirty) {
                    var identical = true
                    var y = y0
                    while (y < y1 && identical) {
                        val cRowOff = y * w
                        val rRowOff = (y - dy) * w
                        var x = x0
                        while (x < x1) {
                            if (curPx[cRowOff + x] != refPx[rRowOff + x - dx]) {
                                identical = false
                                break
                            }
                            x++
                        }
                        y++
                    }

                    if (!identical) {
                        var softPeakCount = 0
                        var quadCount = 0
                        var sumQuadDiff = 0.0f
                        var maxQuadDiff = 0.0f

                        var qy = y0
                        while (qy < y1 && !blockDirty) {
                            val qy1 = min(y1, qy + 2)
                            var qx = x0
                            while (qx < x1 && !blockDirty) {
                                val qx1 = min(x1, qx + 2)
                                var sumDR = 0
                                var sumDG = 0
                                var sumDB = 0
                                var validCount = 0

                                var py = qy
                                while (py < qy1 && !blockDirty) {
                                    val cOff = py * w
                                    val rOff = (py - dy) * w
                                    var px = qx
                                    while (px < qx1) {
                                        val ca = (curPx[cOff + px] ushr 24) and 0xFF
                                        val ra = (refPx[rOff + px - dx] ushr 24) and 0xFF
                                        if (ca != 0 || ra != 0) {
                                            if (abs(ca - ra) >= 2) {
                                                blockDirty = true
                                                break
                                            }
                                            val cp = curPx[cOff + px]
                                            val rp = refPx[rOff + px - dx]
                                            val dr = ((cp ushr 16) and 0xFF) - ((rp ushr 16) and 0xFF)
                                            val dg = ((cp ushr 8) and 0xFF) - ((rp ushr 8) and 0xFF)
                                            val db = (cp and 0xFF) - (rp and 0xFF)
                                            val pxMax = max(abs(dr), max(abs(dg), abs(db)))
                                            if (pxMax >= peakHard || (pxMax >= peakSoft && ++softPeakCount >= 2)) {
                                                blockDirty = true
                                                break
                                            }
                                            sumDR += dr
                                            sumDG += dg
                                            sumDB += db
                                            validCount++
                                        }
                                        px++
                                    }
                                    py++
                                }

                                if (!blockDirty && validCount > 0) {
                                    val invV = 1.0f / validCount.toFloat()
                                    val qR = abs(sumDR).toFloat() * invV
                                    val qG = abs(sumDG).toFloat() * invV
                                    val qB = abs(sumDB).toFloat() * invV
                                    val qDiff = max(qR, max(qG, qB))
                                    if (qDiff > maxQuadDiff) maxQuadDiff = qDiff
                                    sumQuadDiff += qDiff
                                    quadCount++
                                }
                                qx += 2
                            }
                            qy += 2
                        }

                        if (!blockDirty && quadCount > 0) {
                            val meanQuad = sumQuadDiff / quadCount.toFloat()
                            if (maxQuadDiff >= quadMaxThresh || meanQuad >= quadMeanThresh) {
                                blockDirty = true
                            }
                        }
                    }
                }

                if (blockDirty) {
                    outDirtyBlocks[by * bw + bx] = 1
                    dirtyCount++
                    minPxX = min(minPxX, x0)
                    minPxY = min(minPxY, y0)
                    maxPxX = max(maxPxX, x1)
                    maxPxY = max(maxPxY, y1)
                }
            }
        }

        return TemporalDiffResult(
            blockWidth = bw,
            blockHeight = bh,
            totalBlocks = bw * bh,
            dirtyBlockCount = dirtyCount,
            dirtyBlocks = outDirtyBlocks,
            minDirtyX = if (dirtyCount > 0) minPxX else 0,
            minDirtyY = if (dirtyCount > 0) minPxY else 0,
            maxDirtyX = if (dirtyCount > 0) maxPxX else 0,
            maxDirtyY = if (dirtyCount > 0) maxPxY else 0,
        )
    }

    internal fun estimateGlobalMotionKotlin(
        curBitmap: Bitmap,
        refBitmap: Bitmap,
        maxShift: Int,
    ): IntArray {
        val w = curBitmap.width
        val h = curBitmap.height
        val limit = maxShift.coerceIn(4, 64)
        if (w <= limit * 2 + 16 || h <= limit * 2 + 16) {
            return intArrayOf(0, 0, 0, 0)
        }
        val curPx = readPixels(curBitmap)
        val refPx = readPixels(refBitmap)

        val dw = w / 4
        val dh = h / 4
        val curY = IntArray(dw * dh)
        val curA = IntArray(dw * dh)
        val refY = IntArray(dw * dh)
        val refA = IntArray(dw * dh)
        for (cy in 0 until dh) {
            val sy0 = cy * 4
            for (cx in 0 until dw) {
                val sx0 = cx * 4
                var cYs = 0
                var cAs = 0
                var rYs = 0
                var rAs = 0
                for (oy in 0 until 4) {
                    val rowOff = (sy0 + oy) * w + sx0
                    for (ox in 0 until 4) {
                        val cp = curPx[rowOff + ox]
                        val rp = refPx[rowOff + ox]
                        cYs += pixelLumaFromArgb(cp)
                        cAs += (cp ushr 24) and 0xFF
                        rYs += pixelLumaFromArgb(rp)
                        rAs += (rp ushr 24) and 0xFF
                    }
                }
                val idx = cy * dw + cx
                curY[idx] = cYs ushr 4
                curA[idx] = cAs ushr 4
                refY[idx] = rYs ushr 4
                refA[idx] = rAs ushr 4
            }
        }

        val coarseMax = (limit + 3) / 4
        var best1Cdx = 0
        var best1Cdy = 0
        var best2Cdx = 0
        var best2Cdy = 0
        var best1Sad = Long.MAX_VALUE
        var best2Sad = Long.MAX_VALUE

        for (cdy in -coarseMax..coarseMax) {
            for (cdx in -coarseMax..coarseMax) {
                var sad = 0L
                for (cy in coarseMax until (dh - coarseMax)) {
                    val cOff = cy * dw
                    val rOff = (cy - cdy) * dw
                    for (cx in coarseMax until (dw - coarseMax)) {
                        val ci = cOff + cx
                        val ri = rOff + cx - cdx
                        sad += abs(curY[ci] - refY[ri]) + abs(curA[ci] - refA[ri])
                    }
                }
                if (sad < best1Sad) {
                    best2Sad = best1Sad
                    best2Cdx = best1Cdx
                    best2Cdy = best1Cdy
                    best1Sad = sad
                    best1Cdx = cdx
                    best1Cdy = cdy
                } else if (sad < best2Sad) {
                    best2Sad = sad
                    best2Cdx = cdx
                    best2Cdy = cdy
                }
            }
        }

        fun evalFine(dx: Int, dy: Int): Long {
            var sad = 0L
            var y = limit
            val yEnd = h - limit
            val xEnd = w - limit
            while (y < yEnd) {
                val cOff = y * w
                val rOff = (y - dy) * w
                var x = limit
                while (x < xEnd) {
                    val cp = curPx[cOff + x]
                    val rp = refPx[rOff + x - dx]
                    sad += abs(pixelLumaFromArgb(cp) - pixelLumaFromArgb(rp)) +
                        abs(((cp ushr 24) and 0xFF) - ((rp ushr 24) and 0xFF))
                    x += 2
                }
                y += 2
            }
            return sad
        }

        val zeroSad = evalFine(0, 0)
        var bestDx = 0
        var bestDy = 0
        var bestSad = zeroSad
        val cands = listOf(best1Cdx * 4 to best1Cdy * 4, best2Cdx * 4 to best2Cdy * 4)
        for ((cx, cy) in cands) {
            for (oy in -3..3) {
                val dy = (cy + oy).coerceIn(-limit, limit)
                for (ox in -3..3) {
                    val dx = (cx + ox).coerceIn(-limit, limit)
                    val s = evalFine(dx, dy)
                    if (s < bestSad ||
                        (s == bestSad && abs(dx) + abs(dy) < abs(bestDx) + abs(bestDy))
                    ) {
                        bestSad = s
                        bestDx = dx
                        bestDy = dy
                    }
                }
            }
        }

        return intArrayOf(
            bestDx,
            bestDy,
            zeroSad.coerceAtMost(Int.MAX_VALUE.toLong()).toInt(),
            bestSad.coerceAtMost(Int.MAX_VALUE.toLong()).toInt(),
        )
    }

    internal fun copyOrShiftBitmapKotlin(src: Bitmap, dst: Bitmap, shiftX: Int, shiftY: Int) {
        val w = src.width
        val h = src.height
        val srcPx = readPixels(src)
        val dstPx = IntArray(w * h)
        if (shiftX == 0 && shiftY == 0) {
            System.arraycopy(srcPx, 0, dstPx, 0, srcPx.size)
        } else {
            val dstX0 = max(0, shiftX)
            val dstX1 = min(w, w + shiftX)
            val dstY0 = max(0, shiftY)
            val dstY1 = min(h, h + shiftY)
            val copyW = max(0, dstX1 - dstX0)
            if (copyW > 0) {
                val srcX0 = dstX0 - shiftX
                for (y in dstY0 until dstY1) {
                    System.arraycopy(srcPx, (y - shiftY) * w + srcX0, dstPx, y * w + dstX0, copyW)
                }
            }
        }
        dst.setPixels(dstPx, 0, w, 0, 0, w, h)
    }

    internal fun copyBitmapRegionKotlin(src: Bitmap, dst: Bitmap, rectX: Int, rectY: Int, rectW: Int, rectH: Int) {
        val w = src.width
        val h = src.height
        val x0 = rectX.coerceIn(0, w)
        val y0 = rectY.coerceIn(0, h)
        val x1 = (rectX + rectW).coerceIn(x0, w)
        val y1 = (rectY + rectH).coerceIn(y0, h)
        val rw = x1 - x0
        val rh = y1 - y0
        if (rw <= 0 || rh <= 0) return
        val patch = IntArray(rw * rh)
        src.getPixels(patch, 0, rw, x0, y0, rw, rh)
        dst.setPixels(patch, 0, rw, x0, y0, rw, rh)
    }

    private fun median3(a: Int, b: Int, c: Int): Int {
        var x = a
        var y = b
        var z = c
        if (x > y) { val t = x; x = y; y = t }
        if (y > z) { val t = y; y = z; z = t }
        if (x > y) { val t = x; x = y; y = t }
        return y
    }

    internal fun estimateBlockMotionKotlin(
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
    ): Boolean {
        val w = curBitmap.width
        val h = curBitmap.height
        if (w <= 0 || h <= 0 || refBitmap.width != w || refBitmap.height != h) return false
        val bw = (w + 7) / 8
        val bh = (h + 7) / 8
        val mbW = (w + 15) / 16
        val mbH = (h + 15) / 16
        val curPx = readPixels(curBitmap)
        val refPx = readPixels(refBitmap)
        val curY = IntArray(w * h) { pixelLumaFromArgb(curPx[it]) }
        val refY = IntArray(w * h) { pixelLumaFromArgb(refPx[it]) }
        val limit = maxShift.coerceIn(4, 48)
        val isGif = format == AnimHeader.FORMAT_GIF
        val ldsp = arrayOf(
            intArrayOf(0, -2), intArrayOf(1, -1), intArrayOf(2, 0), intArrayOf(1, 1),
            intArrayOf(0, 2), intArrayOf(-1, 1), intArrayOf(-2, 0), intArrayOf(-1, -1),
        )
        val sdsp = arrayOf(intArrayOf(0, -1), intArrayOf(1, 0), intArrayOf(0, 1), intArrayOf(-1, 0))

        fun isSubClean(x0: Int, y0: Int, x1: Int, y1: Int, dx: Int, dy: Int): Boolean {
            var minY = 255
            var maxY = 0
            for (y in y0 until y1) {
                val rOff = y * w
                for (x in x0 until x1) {
                    val v = curY[rOff + x]
                    if (v < minY) minY = v
                    if (v > maxY) maxY = v
                }
            }
            val sharp = (dx != 0 || dy != 0) && (maxY - minY >= 48)
            val peakHard = if (sharp) (if (isGif) 22 else 12) else (if (isGif) 28 else 16)
            val peakSoft = if (sharp) (if (isGif) 14 else 8) else (if (isGif) 18 else 10)
            val tighten = if (sharp) 0.75f else 1.0f
            val quadMaxT = (if (isGif) 9.0f else 5.2f) * tighten
            val quadMeanT = (if (isGif) 3.2f else 1.8f) * tighten

            var softCount = 0
            var quadCount = 0
            var sumQuad = 0f
            var maxQuad = 0f
            var qy = y0
            while (qy < y1) {
                val qy1 = min(y1, qy + 2)
                var qx = x0
                while (qx < x1) {
                    val qx1 = min(x1, qx + 2)
                    var sR = 0
                    var sG = 0
                    var sB = 0
                    var valid = 0
                    for (py in qy until qy1) {
                        for (px in qx until qx1) {
                            val cp = curPx[py * w + px]
                            val rp = refPx[(py - dy) * w + (px - dx)]
                            val ca = (cp ushr 24) and 0xFF
                            val ra = (rp ushr 24) and 0xFF
                            if (ca == 0 && ra == 0) continue
                            if (abs(ca - ra) >= 2) return false
                            val dr = ((cp ushr 16) and 0xFF) - ((rp ushr 16) and 0xFF)
                            val dg = ((cp ushr 8) and 0xFF) - ((rp ushr 8) and 0xFF)
                            val db = (cp and 0xFF) - (rp and 0xFF)
                            val pm = max(abs(dr), max(abs(dg), abs(db)))
                            if (pm >= peakHard) return false
                            if (pm >= peakSoft && ++softCount >= 2) return false
                            sR += dr
                            sG += dg
                            sB += db
                            valid++
                        }
                    }
                    if (valid > 0) {
                        val inv = 1f / valid
                        val qd = max(abs(sR) * inv, max(abs(sG) * inv, abs(sB) * inv))
                        if (qd > maxQuad) maxQuad = qd
                        sumQuad += qd
                        quadCount++
                    }
                    qx += 2
                }
                qy += 2
            }
            if (quadCount > 0 && (maxQuad >= quadMaxT || (sumQuad / quadCount) >= quadMeanT)) {
                return false
            }
            return true
        }

        java.util.Arrays.fill(outMvX, 0.toShort())
        java.util.Arrays.fill(outMvY, 0.toShort())
        java.util.Arrays.fill(outWarpedMbMask, 0.toByte())
        java.util.Arrays.fill(outResidualDirty8x8, 0.toByte())

        for (mby in 0 until mbH) {
            val y0 = mby * 16
            val y1 = min(h, y0 + 16)
            for (mbx in 0 until mbW) {
                val mbi = mby * mbW + mbx
                val x0 = mbx * 16
                val x1 = min(w, x0 + 16)
                var anyDirty = false
                for (sy in 0..1) {
                    val by = mby * 2 + sy
                    if (by >= bh) continue
                    for (sx in 0..1) {
                        val bx = mbx * 2 + sx
                        if (bx >= bw) continue
                        if (zeroDiffDirtyBlocks[by * bw + bx].toInt() != 0) anyDirty = true
                    }
                }
                if (!anyDirty) {
                    outWarpedMbMask[mbi] = 0
                    continue
                }
                val age = warpChainAges?.getOrNull(mbi)?.let { it.toInt() and 0xFF } ?: 0
                if (age >= MAX_WARP_CHAIN_AGE || (x1 - x0) < 8 || (y1 - y0) < 8) {
                    outWarpedMbMask[mbi] = 2
                    for (sy in 0..1) {
                        val by = mby * 2 + sy
                        if (by >= bh) continue
                        for (sx in 0..1) {
                            val bx = mbx * 2 + sx
                            if (bx >= bw) continue
                            outResidualDirty8x8[by * bw + bx] = zeroDiffDirtyBlocks[by * bw + bx]
                        }
                    }
                    continue
                }

                val minDx = max(-limit, x1 - w)
                val maxDx = min(limit, x0)
                val minDy = max(-limit, y1 - h)
                val maxDy = min(limit, y0)

                fun blockSad(dx: Int, dy: Int, cutoff: Int): Int {
                    var sad = 0
                    for (y in y0 until y1) {
                        val cOff = y * w + x0
                        val rOff = (y - dy) * w + (x0 - dx)
                        for (lx in 0 until (x1 - x0)) {
                            val ca = (curPx[cOff + lx] ushr 24) and 0xFF
                            val ra = (refPx[rOff + lx] ushr 24) and 0xFF
                            sad += abs(curY[cOff + lx] - refY[rOff + lx]) + abs(ca - ra)
                        }
                        if (sad >= cutoff) return sad
                    }
                    return sad
                }

                var bestDx = 0
                var bestDy = 0
                var bestSad = blockSad(0, 0, Int.MAX_VALUE)

                fun tryCand(rawDx: Int, rawDy: Int) {
                    val dx = rawDx.coerceIn(minDx, maxDx)
                    val dy = rawDy.coerceIn(minDy, maxDy)
                    val s = blockSad(dx, dy, bestSad)
                    if (s < bestSad || (s == bestSad && abs(dx) + abs(dy) < abs(bestDx) + abs(bestDy))) {
                        bestSad = s
                        bestDx = dx
                        bestDy = dy
                    }
                }

                if (mbx > 0) tryCand(outMvX[mbi - 1].toInt(), outMvY[mbi - 1].toInt())
                if (mby > 0) {
                    tryCand(outMvX[mbi - mbW].toInt(), outMvY[mbi - mbW].toInt())
                    if (mbx > 0) {
                        val tr = if (mbx + 1 < mbW) mbi - mbW + 1 else mbi - mbW
                        tryCand(
                            median3(outMvX[mbi - 1].toInt(), outMvX[mbi - mbW].toInt(), outMvX[tr].toInt()),
                            median3(outMvY[mbi - 1].toInt(), outMvY[mbi - mbW].toInt(), outMvY[tr].toInt()),
                        )
                    }
                }

                val coarseSeeds = arrayOf(
                    intArrayOf(8, 0), intArrayOf(-8, 0), intArrayOf(0, 8), intArrayOf(0, -8),
                    intArrayOf(8, 8), intArrayOf(-8, 8), intArrayOf(8, -8), intArrayOf(-8, -8),
                    intArrayOf(16, 0), intArrayOf(-16, 0), intArrayOf(0, 16), intArrayOf(0, -16),
                    intArrayOf(16, 16), intArrayOf(-16, 16), intArrayOf(16, -16), intArrayOf(-16, -16),
                )
                for (seed in coarseSeeds) {
                    if (bestSad == 0) break
                    if (seed[0] in minDx..maxDx && seed[1] in minDy..maxDy) {
                        tryCand(seed[0], seed[1])
                    }
                }
                if (bestSad > 0) {
                    val cx4 = bestDx
                    val cy4 = bestDy
                    val step4 = arrayOf(
                        intArrayOf(4, 0), intArrayOf(-4, 0), intArrayOf(0, 4), intArrayOf(0, -4),
                        intArrayOf(4, 4), intArrayOf(-4, 4), intArrayOf(4, -4), intArrayOf(-4, -4),
                    )
                    for (s4 in step4) {
                        val nx = cx4 + s4[0]
                        val ny = cy4 + s4[1]
                        if (nx in minDx..maxDx && ny in minDy..maxDy) {
                            tryCand(nx, ny)
                        }
                    }
                }

                for (iter in 0 until 8) {
                    if (bestSad == 0) break
                    val cx = bestDx
                    val cy = bestDy
                    for (off in ldsp) {
                        val nx = cx + off[0]
                        val ny = cy + off[1]
                        if (nx !in minDx..maxDx || ny !in minDy..maxDy) continue
                        val s = blockSad(nx, ny, bestSad)
                        if (s < bestSad) {
                            bestSad = s
                            bestDx = nx
                            bestDy = ny
                        }
                    }
                    if (bestDx == cx && bestDy == cy) break
                }
                if (bestSad > 0) {
                    val cx = bestDx
                    val cy = bestDy
                    for (off in sdsp) {
                        val nx = cx + off[0]
                        val ny = cy + off[1]
                        if (nx !in minDx..maxDx || ny !in minDy..maxDy) continue
                        val s = blockSad(nx, ny, bestSad)
                        if (s < bestSad) {
                            bestSad = s
                            bestDx = nx
                            bestDy = ny
                        }
                    }
                }

                var okWarp = (bestDx != 0 || bestDy != 0)
                if (okWarp) {
                    for (sy in 0..1) {
                        val by = mby * 2 + sy
                        if (by >= bh || !okWarp) continue
                        for (sx in 0..1) {
                            val bx = mbx * 2 + sx
                            if (bx >= bw) continue
                            if (!isSubClean(bx * 8, by * 8, min(w, (bx + 1) * 8), min(h, (by + 1) * 8), bestDx, bestDy)) {
                                okWarp = false
                                break
                            }
                        }
                    }
                }

                if (okWarp) {
                    outMvX[mbi] = bestDx.toShort()
                    outMvY[mbi] = bestDy.toShort()
                    outWarpedMbMask[mbi] = 1
                } else {
                    outWarpedMbMask[mbi] = 2
                    for (sy in 0..1) {
                        val by = mby * 2 + sy
                        if (by >= bh) continue
                        for (sx in 0..1) {
                            val bx = mbx * 2 + sx
                            if (bx >= bw) continue
                            outResidualDirty8x8[by * bw + bx] = zeroDiffDirtyBlocks[by * bw + bx]
                        }
                    }
                }
            }
        }

        var resCount = 0
        var minResX = w
        var minResY = h
        var maxResX = 0
        var maxResY = 0
        for (by in 0 until bh) {
            for (bx in 0 until bw) {
                if (outResidualDirty8x8[by * bw + bx].toInt() != 0) {
                    resCount++
                    minResX = min(minResX, bx * 8)
                    minResY = min(minResY, by * 8)
                    maxResX = max(maxResX, min(w, (bx + 1) * 8))
                    maxResY = max(maxResY, min(h, (by + 1) * 8))
                }
            }
        }

        var nonZeroWarp = 0
        var wMinX = w
        var wMinY = h
        var wMaxX = 0
        var wMaxY = 0
        for (mby in 0 until mbH) {
            for (mbx in 0 until mbW) {
                if (outWarpedMbMask[mby * mbW + mbx].toInt() == 1) {
                    nonZeroWarp++
                    wMinX = min(wMinX, max(0, mbx * 16 - 4))
                    wMinY = min(wMinY, max(0, mby * 16 - 4))
                    wMaxX = max(wMaxX, min(w, (mbx + 1) * 16 + 4))
                    wMaxY = max(wMaxY, min(h, (mby + 1) * 16 + 4))
                }
            }
        }

        outStats[0] = resCount
        outStats[1] = if (resCount > 0) minResX else 0
        outStats[2] = if (resCount > 0) minResY else 0
        outStats[3] = if (resCount > 0) maxResX else 0
        outStats[4] = if (resCount > 0) maxResY else 0
        outStats[5] = nonZeroWarp
        outStats[6] = if (nonZeroWarp > 0) wMinX else 0
        outStats[7] = if (nonZeroWarp > 0) wMinY else 0
        outStats[8] = if (nonZeroWarp > 0) wMaxX else 0
        outStats[9] = if (nonZeroWarp > 0) wMaxY else 0
        return true
    }

    internal fun applyBlockMotionWarpKotlin(
        baseAnchorSrc: Bitmap,
        dstAnchorSrc: Bitmap,
        baseRefOut: Bitmap,
        dstRefOut: Bitmap,
        blockMotion: BlockMotionPlan,
        scale: Int,
    ) {
        val w = baseAnchorSrc.width
        val h = baseAnchorSrc.height
        val mbW = blockMotion.mbWidth
        val mbH = blockMotion.mbHeight
        val aSrc = readPixels(baseAnchorSrc)
        val aDst = IntArray(w * h)
        for (mby in 0 until mbH) {
            val y0 = mby * 16
            val y1 = min(h, y0 + 16)
            for (mbx in 0 until mbW) {
                val mbi = mby * mbW + mbx
                val st = blockMotion.warpedMbMask[mbi].toInt()
                val dx = if (st == 1) blockMotion.mvX[mbi].toInt() else 0
                val dy = if (st == 1) blockMotion.mvY[mbi].toInt() else 0
                val x0 = mbx * 16
                val x1 = min(w, x0 + 16)
                val sx0 = (x0 - dx).coerceIn(0, w - (x1 - x0))
                for (y in y0 until y1) {
                    val sy = (y - dy).coerceIn(0, h - 1)
                    System.arraycopy(aSrc, sy * w + sx0, aDst, y * w + x0, x1 - x0)
                }
            }
        }
        dstAnchorSrc.setPixels(aDst, 0, w, 0, 0, w, h)

        val outW = baseRefOut.width
        val outH = baseRefOut.height
        val rSrc = readPixels(baseRefOut)
        val rDst = IntArray(outW * outH)
        val mbOut = 16 * scale
        for (mby in 0 until mbH) {
            val oy0 = mby * mbOut
            val oy1 = min(outH, oy0 + mbOut)
            for (mbx in 0 until mbW) {
                val mbi = mby * mbW + mbx
                val st = blockMotion.warpedMbMask[mbi].toInt()
                val dxOut = (if (st == 1) blockMotion.mvX[mbi].toInt() else 0) * scale
                val dyOut = (if (st == 1) blockMotion.mvY[mbi].toInt() else 0) * scale
                val ox0 = mbx * mbOut
                val ox1 = min(outW, ox0 + mbOut)
                val sox0 = (ox0 - dxOut).coerceIn(0, outW - (ox1 - ox0))
                for (oy in oy0 until oy1) {
                    val soy = (oy - dyOut).coerceIn(0, outH - 1)
                    System.arraycopy(rSrc, soy * outW + sox0, rDst, oy * outW + ox0, ox1 - ox0)
                }
            }
        }

        val fHalf = 2 * scale
        val fSpan = 2 * fHalf
        val invSpan = 1f / fSpan
        fun blendArgb(p0: Int, p1: Int, w1: Float): Int {
            val w0 = 1f - w1
            val a = (w0 * ((p0 ushr 24) and 0xFF) + w1 * ((p1 ushr 24) and 0xFF) + 0.5f).toInt().coerceIn(0, 255)
            val r = (w0 * ((p0 ushr 16) and 0xFF) + w1 * ((p1 ushr 16) and 0xFF) + 0.5f).toInt().coerceIn(0, 255)
            val g = (w0 * ((p0 ushr 8) and 0xFF) + w1 * ((p1 ushr 8) and 0xFF) + 0.5f).toInt().coerceIn(0, 255)
            val b = (w0 * (p0 and 0xFF) + w1 * (p1 and 0xFF) + 0.5f).toInt().coerceIn(0, 255)
            return (a shl 24) or (r shl 16) or (g shl 8) or b
        }

        for (mby in 0 until mbH) {
            val oy0 = mby * mbOut
            val oy1 = min(outH, oy0 + mbOut)
            for (mbx in 1 until mbW) {
                val iL = mby * mbW + (mbx - 1)
                val iR = mby * mbW + mbx
                val sDxL = if (blockMotion.warpedMbMask[iL].toInt() == 1) blockMotion.mvX[iL].toInt() else 0
                val sDyL = if (blockMotion.warpedMbMask[iL].toInt() == 1) blockMotion.mvY[iL].toInt() else 0
                val sDxR = if (blockMotion.warpedMbMask[iR].toInt() == 1) blockMotion.mvX[iR].toInt() else 0
                val sDyR = if (blockMotion.warpedMbMask[iR].toInt() == 1) blockMotion.mvY[iR].toInt() else 0
                val jumpX = max(abs(sDxL - sDxR), abs(sDyL - sDyR))
                if (jumpX == 0 || jumpX > 3) continue
                val dxL = sDxL * scale
                val dyL = sDyL * scale
                val dxR = sDxR * scale
                val dyR = sDyR * scale
                val seamX = mbx * mbOut
                for (oy in oy0 until oy1) {
                    val syL = (oy - dyL).coerceIn(0, outH - 1)
                    val syR = (oy - dyR).coerceIn(0, outH - 1)
                    for (t in 0 until fSpan) {
                        val ox = seamX - fHalf + t
                        if (ox !in 0 until outW) continue
                        val pL = rSrc[syL * outW + (ox - dxL).coerceIn(0, outW - 1)]
                        val pR = rSrc[syR * outW + (ox - dxR).coerceIn(0, outW - 1)]
                        rDst[oy * outW + ox] = blendArgb(pL, pR, (t + 0.5f) * invSpan)
                    }
                }
            }
        }
        for (mby in 1 until mbH) {
            val seamY = mby * mbOut
            for (mbx in 0 until mbW) {
                val iT = (mby - 1) * mbW + mbx
                val iB = mby * mbW + mbx
                val sDxT = if (blockMotion.warpedMbMask[iT].toInt() == 1) blockMotion.mvX[iT].toInt() else 0
                val sDyT = if (blockMotion.warpedMbMask[iT].toInt() == 1) blockMotion.mvY[iT].toInt() else 0
                val sDxB = if (blockMotion.warpedMbMask[iB].toInt() == 1) blockMotion.mvX[iB].toInt() else 0
                val sDyB = if (blockMotion.warpedMbMask[iB].toInt() == 1) blockMotion.mvY[iB].toInt() else 0
                val jumpY = max(abs(sDxT - sDxB), abs(sDyT - sDyB))
                if (jumpY == 0 || jumpY > 3) continue
                val dxT = sDxT * scale
                val dyT = sDyT * scale
                val dxB = sDxB * scale
                val dyB = sDyB * scale
                val ox0 = mbx * mbOut
                val ox1 = min(outW, ox0 + mbOut)
                for (t in 0 until fSpan) {
                    val oy = seamY - fHalf + t
                    if (oy !in 0 until outH) continue
                    val syT = (oy - dyT).coerceIn(0, outH - 1)
                    val syB = (oy - dyB).coerceIn(0, outH - 1)
                    val wB = (t + 0.5f) * invSpan
                    for (ox in ox0 until ox1) {
                        val pT = rSrc[syT * outW + (ox - dxT).coerceIn(0, outW - 1)]
                        val pB = rSrc[syB * outW + (ox - dxB).coerceIn(0, outW - 1)]
                        rDst[oy * outW + ox] = blendArgb(pT, pB, wB)
                    }
                }
            }
        }
        dstRefOut.setPixels(rDst, 0, outW, 0, 0, outW, outH)
    }
}

/**
 * Pure-Kotlin tile extract & ROI/partial Partition-of-Unity blender mirroring `sr_tile.cpp`
 * bit-for-bit, allowing Robolectric unit tests to verify partial tiling without native `.so`s.
 */
internal object KotlinTileBlender {

    fun classifyTileWindow(
        srcBitmap: Bitmap,
        srcX: Int,
        srcY: Int,
        tileSize: Int,
        unpremultiplyAlpha: Boolean = srcBitmap.hasAlpha(),
        outSolidRgb: FloatArray? = null,
    ): Int {
        if (tileSize < 8 || srcBitmap.width <= 0 || srcBitmap.height <= 0) {
            return NativeTileBridge.TILE_MODE_ERROR
        }
        val w = srcBitmap.width
        val h = srcBitmap.height
        val srcPx = IntArray(w * h)
        srcBitmap.getPixels(srcPx, 0, w, 0, 0, w, h)

        var minR = 255
        var maxR = 0
        var minG = 255
        var maxG = 0
        var minB = 255
        var maxB = 0
        var minA = 255
        var maxA = 0
        var sumR = 0L
        var sumG = 0L
        var sumB = 0L
        var lapSum = 0L
        val lumaRows = IntArray(tileSize * 3)

        for (ty in 0 until tileSize) {
            val sy = (srcY + ty).coerceIn(0, h - 1)
            val rowOff = sy * w
            val yRowOff = (ty % 3) * tileSize
            for (tx in 0 until tileSize) {
                val sx = (srcX + tx).coerceIn(0, w - 1)
                val argb = srcPx[rowOff + sx]
                val a = (argb ushr 24) and 0xFF
                val rRaw = (argb ushr 16) and 0xFF
                val gRaw = (argb ushr 8) and 0xFF
                val bRaw = argb and 0xFF
                // Note: Bitmap.getPixels returns unpremultiplied ARGB in Android!
                val r = if (unpremultiplyAlpha && a in 1..254) (rRaw * a + 127) / 255 else if (unpremultiplyAlpha && a == 0) 0 else rRaw
                val g = if (unpremultiplyAlpha && a in 1..254) (gRaw * a + 127) / 255 else if (unpremultiplyAlpha && a == 0) 0 else gRaw
                val b = if (unpremultiplyAlpha && a in 1..254) (bRaw * a + 127) / 255 else if (unpremultiplyAlpha && a == 0) 0 else bRaw

                if (r < minR) minR = r
                if (r > maxR) maxR = r
                if (g < minG) minG = g
                if (g > maxG) maxG = g
                if (b < minB) minB = b
                if (b > maxB) maxB = b
                if (a < minA) minA = a
                if (a > maxA) maxA = a

                if (unpremultiplyAlpha && maxA - minA > 1) {
                    return NativeTileBridge.TILE_MODE_NEURAL
                }
                sumR += r
                sumG += g
                sumB += b
                lumaRows[yRowOff + tx] = (77 * r + 150 * g + 29 * b + 128) shr 8
            }

            if (ty >= 2) {
                val prevOff = ((ty - 2) % 3) * tileSize
                val curOff = ((ty - 1) % 3) * tileSize
                val nextOff = yRowOff
                for (tx in 1 until tileSize - 1) {
                    val c = lumaRows[curOff + tx]
                    val l = lumaRows[curOff + tx - 1]
                    val r = lumaRows[curOff + tx + 1]
                    val u = lumaRows[prevOff + tx]
                    val d = lumaRows[nextOff + tx]
                    if (abs(r - l) + abs(d - u) > 10) {
                        return NativeTileBridge.TILE_MODE_NEURAL
                    }
                    var mn = c
                    var mx = c
                    val n0 = lumaRows[prevOff + tx - 1]
                    val n1 = lumaRows[prevOff + tx + 1]
                    val n2 = lumaRows[nextOff + tx - 1]
                    val n3 = lumaRows[nextOff + tx + 1]
                    for (v in intArrayOf(n0, u, n1, l, r, n2, d, n3)) {
                        if (v < mn) mn = v
                        if (v > mx) mx = v
                    }
                    if (mx - mn > 6) {
                        return NativeTileBridge.TILE_MODE_NEURAL
                    }
                    lapSum += abs(4 * c - l - r - u - d)
                }
            }
        }

        if (unpremultiplyAlpha && maxA == 0) {
            if (outSolidRgb != null && outSolidRgb.size >= 3) {
                outSolidRgb[0] = 0f
                outSolidRgb[1] = 0f
                outSolidRgb[2] = 0f
            }
            return NativeTileBridge.TILE_MODE_SOLID
        }
        val alphaUniform = !unpremultiplyAlpha || (minA == maxA && minA > 0)
        if (alphaUniform && maxR - minR <= 2 && maxG - minG <= 2 && maxB - minB <= 2) {
            val totalPx = tileSize.toDouble() * tileSize.toDouble()
            val denom = if (unpremultiplyAlpha && minA < 255) totalPx * minA.toDouble() else totalPx * 255.0
            if (outSolidRgb != null && outSolidRgb.size >= 3) {
                outSolidRgb[0] = (sumR / denom).toFloat().coerceIn(0f, 1f)
                outSolidRgb[1] = (sumG / denom).toFloat().coerceIn(0f, 1f)
                outSolidRgb[2] = (sumB / denom).toFloat().coerceIn(0f, 1f)
            }
            return NativeTileBridge.TILE_MODE_SOLID
        }

        val interiorCount = (tileSize - 2).toLong() * (tileSize - 2).toLong()
        if ((!unpremultiplyAlpha || minA == 255) && lapSum * 5L <= interiorCount * 6L) {
            return NativeTileBridge.TILE_MODE_SMOOTH
        }
        return NativeTileBridge.TILE_MODE_NEURAL
    }

    fun synthesizeBypassTileNchw(
        srcBitmap: Bitmap,
        srcX: Int,
        srcY: Int,
        tileSize: Int,
        tileOutSize: Int,
        mode: Int,
        solidRgb: FloatArray? = null,
    ): FloatArray {
        val planePixels = tileOutSize * tileOutSize
        val out = FloatArray(planePixels * 3)
        if (mode == NativeTileBridge.TILE_MODE_SOLID) {
            val r = (solidRgb?.getOrNull(0) ?: 0f).coerceIn(0f, 1f)
            val g = (solidRgb?.getOrNull(1) ?: 0f).coerceIn(0f, 1f)
            val b = (solidRgb?.getOrNull(2) ?: 0f).coerceIn(0f, 1f)
            java.util.Arrays.fill(out, 0, planePixels, r)
            java.util.Arrays.fill(out, planePixels, planePixels * 2, g)
            java.util.Arrays.fill(out, planePixels * 2, planePixels * 3, b)
            return out
        }

        val w = srcBitmap.width
        val h = srcBitmap.height
        val srcPx = IntArray(w * h)
        srcBitmap.getPixels(srcPx, 0, w, 0, 0, w, h)
        val ratio = tileSize.toFloat() / tileOutSize.toFloat()
        val inv255 = 1.0f / 255.0f

        fun cubic(p0: Float, p1: Float, p2: Float, p3: Float, t: Float): Float {
            val a = -0.5f * p0 + 1.5f * p1 - 1.5f * p2 + 0.5f * p3
            val b = p0 - 2.5f * p1 + 2.0f * p2 - 0.5f * p3
            val c = -0.5f * p0 + 0.5f * p2
            return ((a * t + b) * t + c) * t + p1
        }

        for (v in 0 until tileOutSize) {
            val fy = srcY + (v + 0.5f) * ratio - 0.5f
            val iy = floor(fy).toInt()
            val ty = fy - iy
            for (u in 0 until tileOutSize) {
                val fx = srcX + (u + 0.5f) * ratio - 0.5f
                val ix = floor(fx).toInt()
                val tx = fx - ix
                val colR = FloatArray(4)
                val colG = FloatArray(4)
                val colB = FloatArray(4)
                for (m in -1..2) {
                    val sy = (iy + m).coerceIn(0, h - 1)
                    val rowOff = sy * w
                    val rr = FloatArray(4)
                    val gg = FloatArray(4)
                    val bb = FloatArray(4)
                    for (n in -1..2) {
                        val sx = (ix + n).coerceIn(0, w - 1)
                        val px = srcPx[rowOff + sx]
                        rr[n + 1] = ((px ushr 16) and 0xFF) * inv255
                        gg[n + 1] = ((px ushr 8) and 0xFF) * inv255
                        bb[n + 1] = (px and 0xFF) * inv255
                    }
                    colR[m + 1] = cubic(rr[0], rr[1], rr[2], rr[3], tx)
                    colG[m + 1] = cubic(gg[0], gg[1], gg[2], gg[3], tx)
                    colB[m + 1] = cubic(bb[0], bb[1], bb[2], bb[3], tx)
                }
                val dstIdx = v * tileOutSize + u
                out[dstIdx] = cubic(colR[0], colR[1], colR[2], colR[3], ty).coerceIn(0f, 1f)
                out[planePixels + dstIdx] = cubic(colG[0], colG[1], colG[2], colG[3], ty).coerceIn(0f, 1f)
                out[planePixels * 2 + dstIdx] = cubic(colB[0], colB[1], colB[2], colB[3], ty).coerceIn(0f, 1f)
            }
        }
        return out
    }

    fun extractAtlasPatchesToNchwFloat(
        srcBitmap: Bitmap,
        dstBuffer: ByteBuffer,
        tileSize: Int,
        patches: List<AtlasPatchPlan>,
    ) {
        dstBuffer.order(ByteOrder.nativeOrder()).clear()
        val w = srcBitmap.width
        val h = srcBitmap.height
        val srcPx = IntArray(w * h)
        srcBitmap.getPixels(srcPx, 0, w, 0, 0, w, h)
        val planePixels = tileSize * tileSize
        val floats = FloatArray(planePixels * 3)
        val inv255 = 1.0f / 255.0f

        for (p in patches) {
            for (ly in 0 until p.slotH) {
                val sy = (p.cropSrcY + ly).coerceIn(0, h - 1)
                val rowOff = sy * w
                val outRow = (p.slotY + ly) * tileSize + p.slotX
                for (lx in 0 until p.slotW) {
                    val sx = (p.cropSrcX + lx).coerceIn(0, w - 1)
                    val argb = srcPx[rowOff + sx]
                    val idx = outRow + lx
                    floats[idx] = ((argb ushr 16) and 0xFF) * inv255
                    floats[planePixels + idx] = ((argb ushr 8) and 0xFF) * inv255
                    floats[planePixels * 2 + idx] = (argb and 0xFF) * inv255
                }
            }
        }
        dstBuffer.asFloatBuffer().put(floats)
    }

    fun extractTileToNchwFloat(
        srcBitmap: Bitmap,
        dstBuffer: ByteBuffer,
        srcX: Int,
        srcY: Int,
        tileSize: Int,
    ) {
        dstBuffer.order(ByteOrder.nativeOrder()).clear()
        val w = srcBitmap.width
        val h = srcBitmap.height
        val srcPx = IntArray(w * h)
        srcBitmap.getPixels(srcPx, 0, w, 0, 0, w, h)
        val planePixels = tileSize * tileSize
        val floats = FloatArray(planePixels * 3)
        val inv255 = 1.0f / 255.0f

        for (ty in 0 until tileSize) {
            val sy = (srcY + ty).coerceIn(0, h - 1)
            val rowOff = sy * w
            val outOff = ty * tileSize
            for (tx in 0 until tileSize) {
                val sx = (srcX + tx).coerceIn(0, w - 1)
                val argb = srcPx[rowOff + sx]
                val idx = outOff + tx
                floats[idx] = ((argb ushr 16) and 0xFF) * inv255
                floats[planePixels + idx] = ((argb ushr 8) and 0xFF) * inv255
                floats[planePixels * 2 + idx] = (argb and 0xFF) * inv255
            }
        }
        dstBuffer.asFloatBuffer().put(floats)
    }

    @JvmOverloads
    fun blendFullGrid(
        plan: TilePlan,
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        writeMask: WriteMask? = null,
        inferTile: (srcX: Int, srcY: Int) -> FloatArray,
    ) {
        val mask = BooleanArray(plan.tileCount) { true }
        blendPartialGrid(plan, mask, srcBitmap, dstBitmap, writeMask, inferTile)
    }

    @JvmOverloads
    fun blendPartialGrid(
        plan: TilePlan,
        dirtyTiles: BooleanArray,
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        writeMask: WriteMask? = null,
        inferTile: (srcX: Int, srcY: Int) -> FloatArray,
    ) {
        val outW = plan.outputWidth
        val outH = plan.outputHeight
        val tileOutSize = plan.tileOutSize
        val overlapOut = plan.overlapOut
        val weights = FloatArray(overlapOut) { (it + 0.5f) / overlapOut.toFloat() }
        val total = outW * outH
        val accR = FloatArray(total)
        val accG = FloatArray(total)
        val accB = FloatArray(total)
        val accW = FloatArray(total)

        for (i in plan.tiles.indices) {
            if (!dirtyTiles[i]) continue
            val step = plan.tiles[i]
            val nchw = inferTile(step.srcX, step.srcY)
            val plane = tileOutSize * tileOutSize
            val emitW = if (step.keepRightOverlap) step.validW - overlapOut else step.validW
            val emitH = if (step.keepBottomOverlap) step.validH - overlapOut else step.validH

            for (r in 0 until step.validH) {
                val wy = when {
                    step.hasTopOverlap && r < overlapOut -> weights[r]
                    step.keepBottomOverlap && r >= emitH -> 1.0f - weights[r - emitH]
                    else -> 1.0f
                }
                val gy = step.dstY + r
                val sRow = (step.validY0 + r) * tileOutSize + step.validX0
                for (xLocal in 0 until step.validW) {
                    val wx = when {
                        step.hasLeftOverlap && xLocal < overlapOut -> weights[xLocal]
                        step.keepRightOverlap && xLocal >= emitW -> 1.0f - weights[xLocal - emitW]
                        else -> 1.0f
                    }
                    val w = wx * wy
                    val gx = step.dstX + xLocal
                    val gIdx = gy * outW + gx
                    val sIdx = sRow + xLocal
                    accR[gIdx] += w * nchw[sIdx].coerceIn(0.0f, 1.0f)
                    accG[gIdx] += w * nchw[plane + sIdx].coerceIn(0.0f, 1.0f)
                    accB[gIdx] += w * nchw[plane * 2 + sIdx].coerceIn(0.0f, 1.0f)
                    accW[gIdx] += w
                }
            }
        }

        applyWeightedBufferToDst(dstBitmap, srcBitmap, accR, accG, accB, accW, writeMask, 8 * plan.scale)
    }

    @JvmOverloads
    fun blendRoi(
        roi: RoiPlan,
        tileSize: Int,
        nchw: FloatArray,
        srcBitmap: Bitmap,
        dstBitmap: Bitmap,
        scale: Int = (dstBitmap.width / srcBitmap.width.coerceAtLeast(1)).coerceIn(2, 4),
        overlapIn: Int = EnhanceModelSpec.DEFAULT_OVERLAP,
        writeMask: WriteMask? = null,
    ) {
        val outW = dstBitmap.width
        val outH = dstBitmap.height
        val effOverlapIn = TilePlan.clampOverlapIn(tileSize, overlapIn)
        val tileOutSize = tileSize * scale
        val overlapOut = effOverlapIn * scale
        val invOverlap = 1.0f / overlapOut.toFloat()
        val plane = tileOutSize * tileOutSize

        val accR = FloatArray(outW * outH)
        val accG = FloatArray(outW * outH)
        val accB = FloatArray(outW * outH)
        val accW = FloatArray(outW * outH)

        for (r in 0 until roi.validH) {
            var wy = 1.0f
            if (roi.featherTop && r < overlapOut) {
                wy = min(wy, (r + 0.5f) * invOverlap)
            }
            if (roi.featherBottom && r >= roi.validH - overlapOut) {
                wy = min(wy, ((roi.validH - 1 - r) + 0.5f) * invOverlap)
            }
            val gy = roi.dstY + r
            val sRow = (roi.validY0 + r) * tileOutSize + roi.validX0
            for (x in 0 until roi.validW) {
                var wx = 1.0f
                if (roi.featherLeft && x < overlapOut) {
                    wx = min(wx, (x + 0.5f) * invOverlap)
                }
                if (roi.featherRight && x >= roi.validW - overlapOut) {
                    wx = min(wx, ((roi.validW - 1 - x) + 0.5f) * invOverlap)
                }
                val w = wx * wy
                val gx = roi.dstX + x
                val gIdx = gy * outW + gx
                val sIdx = sRow + x
                accR[gIdx] = w * nchw[sIdx].coerceIn(0.0f, 1.0f)
                accG[gIdx] = w * nchw[plane + sIdx].coerceIn(0.0f, 1.0f)
                accB[gIdx] = w * nchw[plane * 2 + sIdx].coerceIn(0.0f, 1.0f)
                accW[gIdx] = w
            }
        }
        applyWeightedBufferToDst(dstBitmap, srcBitmap, accR, accG, accB, accW, writeMask, 8 * scale)
    }

    private fun applyWeightedBufferToDst(
        dstBitmap: Bitmap,
        srcBitmap: Bitmap,
        accR: FloatArray,
        accG: FloatArray,
        accB: FloatArray,
        accW: FloatArray,
        writeMask: WriteMask? = null,
        blockOutSize: Int = 16,
    ) {
        val outW = dstBitmap.width
        val outH = dstBitmap.height
        val srcW = srcBitmap.width
        val srcH = srcBitmap.height
        val dstPx = IntArray(outW * outH)
        dstBitmap.getPixels(dstPx, 0, outW, 0, 0, outW, outH)
        val hasAlpha = srcBitmap.hasAlpha()
        val srcPx = if (hasAlpha) {
            IntArray(srcW * srcH).also { srcBitmap.getPixels(it, 0, srcW, 0, 0, srcW, srcH) }
        } else {
            null
        }

        val invScaleX = if (outW > 0) srcW.toFloat() / outW.toFloat() else 0.5f
        val invScaleY = if (outH > 0) srcH.toFloat() / outH.toFloat() else 0.5f

        for (y in 0 until outH) {
            for (x in 0 until outW) {
                val idx = y * outW + x
                val rawW = accW[idx]
                if (rawW <= 0.0f) continue
                val m = writeMask?.sampleMask(x, y, blockOutSize) ?: 1.0f
                if (m <= 0.0f) continue
                val w = (rawW.coerceAtMost(1.0f) * m).coerceIn(0.0f, 1.0f)
                val oneMinusW = 1.0f - w
                val old = dstPx[idx]
                val oldR = (old ushr 16) and 0xFF
                val oldG = (old ushr 8) and 0xFF
                val oldB = old and 0xFF
                val newR = ((accR[idx].coerceIn(0.0f, 1.0f) * m) * 255.0f + 0.5f)
                val newG = ((accG[idx].coerceIn(0.0f, 1.0f) * m) * 255.0f + 0.5f)
                val newB = ((accB[idx].coerceIn(0.0f, 1.0f) * m) * 255.0f + 0.5f)

                val outR = (oneMinusW * oldR + newR).toInt().coerceIn(0, 255)
                val outG = (oneMinusW * oldG + newG).toInt().coerceIn(0, 255)
                val outB = (oneMinusW * oldB + newB).toInt().coerceIn(0, 255)
                val outA = if (!hasAlpha || srcPx == null) {
                    255
                } else {
                    val oldA = (old ushr 24) and 0xFF
                    val aNew = sampleBilinearAlpha(srcPx, srcW, srcH, x, y, invScaleX, invScaleY)
                    (oneMinusW * oldA + w * aNew + 0.5f).toInt().coerceIn(0, 255)
                }
                dstPx[idx] = (outA shl 24) or (outR shl 16) or (outG shl 8) or outB
            }
        }
        dstBitmap.setPixels(dstPx, 0, outW, 0, 0, outW, outH)
    }

    private fun sampleBilinearAlpha(
        srcPx: IntArray,
        srcW: Int,
        srcH: Int,
        dstX: Int,
        dstY: Int,
        invScaleX: Float = 0.5f,
        invScaleY: Float = 0.5f,
    ): Int {
        val fx = ((dstX + 0.5f) * invScaleX - 0.5f).coerceIn(0.0f, (srcW - 1).toFloat())
        val fy = ((dstY + 0.5f) * invScaleY - 0.5f).coerceIn(0.0f, (srcH - 1).toFloat())
        val x0 = floor(fx).toInt()
        val y0 = floor(fy).toInt()
        val x1 = min(x0 + 1, srcW - 1)
        val y1 = min(y0 + 1, srcH - 1)
        val wx = fx - x0
        val wy = fy - y0
        val a00 = ((srcPx[y0 * srcW + x0] ushr 24) and 0xFF).toFloat()
        val a10 = ((srcPx[y0 * srcW + x1] ushr 24) and 0xFF).toFloat()
        val a01 = ((srcPx[y1 * srcW + x0] ushr 24) and 0xFF).toFloat()
        val a11 = ((srcPx[y1 * srcW + x1] ushr 24) and 0xFF).toFloat()
        val top = a00 + (a10 - a00) * wx
        val bot = a01 + (a11 - a01) * wx
        return (top + (bot - top) * wy + 0.5f).toInt().coerceIn(0, 255)
    }
}
