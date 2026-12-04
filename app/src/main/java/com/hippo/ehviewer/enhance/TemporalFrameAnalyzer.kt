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
    ) : FrameExecutionPlan() {
        override val dx: Int = 0
        override val dy: Int = 0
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
    ) : Closeable {
        var populated: Boolean = false
        var signature: Long = 0L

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
        return ensureSlotAllocated(targetIdx)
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
        if (baseSlot != null && baseSlot.populated && (targetSlot !== baseSlot || dx != 0 || dy != 0)) {
            TemporalFrameAnalyzer.copyOrShiftBitmap(baseSlot.anchorSrc, targetSlot.anchorSrc, dx, dy)
            TemporalFrameAnalyzer.copyOrShiftBitmap(
                baseSlot.refOut,
                targetSlot.refOut,
                dx * scale,
                dy * scale,
            )
            targetSlot.refOut.setHasAlpha(baseSlot.refOut.hasAlpha())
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
    fun updateAnchorDirtyBlocks(curSrc: Bitmap, anchorDst: Bitmap, diff: TemporalDiffResult) {
        if (diff.isIdentical) return
        val w = curSrc.width
        val h = curSrc.height
        val bw = diff.blockWidth
        val bh = diff.blockHeight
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
                    bx++
                }
                val x0 = startBx * BLOCK_SIZE
                val xW = min(w, bx * BLOCK_SIZE) - x0
                copyBitmapRegion(curSrc, anchorDst, x0, y0, xW, yH)
            }
        }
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
}

/**
 * Pure-Kotlin tile extract & ROI/partial Partition-of-Unity blender mirroring `sr_tile.cpp`
 * bit-for-bit, allowing Robolectric unit tests to verify partial tiling without native `.so`s.
 */
internal object KotlinTileBlender {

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
