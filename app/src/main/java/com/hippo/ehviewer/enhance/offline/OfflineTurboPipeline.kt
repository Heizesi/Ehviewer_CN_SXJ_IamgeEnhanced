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

package com.hippo.ehviewer.enhance.offline

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import android.os.Process
import android.os.SystemClock
import androidx.core.graphics.createBitmap
import com.hippo.ehviewer.enhance.AnimHeader
import com.hippo.ehviewer.enhance.AnimatedImageDetector
import com.hippo.ehviewer.enhance.AnimatedUpscaleOutcome
import com.hippo.ehviewer.enhance.EnhanceConfig
import com.hippo.ehviewer.enhance.EnhanceLog
import com.hippo.ehviewer.enhance.FrameExecutionPlan
import com.hippo.ehviewer.enhance.ImageEnhanceManager
import com.hippo.ehviewer.enhance.ImageSizeGuard
import com.hippo.ehviewer.enhance.NativeAnimBridge
import com.hippo.ehviewer.enhance.TemporalDiffResult
import com.hippo.ehviewer.enhance.TemporalFrameAnalyzer
import com.hippo.ehviewer.enhance.TileGeometry
import com.hippo.ehviewer.enhance.TilePlan
import com.hippo.ehviewer.enhance.UpscaleOutcome
import com.hippo.ehviewer.enhance.WriteMask
import com.hippo.ehviewer.gallery.GalleryProvider2
import com.hippo.lib.yorozuya.FileUtils
import com.hippo.lib.yorozuya.StringUtils
import com.hippo.unifile.UniFile
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.File
import java.util.ArrayDeque
import java.util.Locale
import java.util.concurrent.Callable
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.Semaphore
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Native C++ `libwebp` (`method=2, thread_level=1, q=90`) static WebP encoder with automatic
 * fallback to Android `Bitmap.compress` when `libehviewer.so` is not loaded (e.g. JVM tests).
 */
internal object StaticWebpFastEncoder {
    const val DEFAULT_TURBO_WEBP_QUALITY = 90
    const val DEFAULT_TURBO_WEBP_METHOD = 0
    const val DEFAULT_TURBO_WEBP_THREADS = 1
    private const val NATIVE_FALLBACK_MAX_PIXELS = 4_000_000L
    fun encode(
        bitmap: Bitmap,
        quality: Int = DEFAULT_TURBO_WEBP_QUALITY,
        method: Int = DEFAULT_TURBO_WEBP_METHOD,
        threadLevel: Int = DEFAULT_TURBO_WEBP_THREADS,
    ): ByteArray? {
        if (bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) {
            return null
        }
        if (NativeAnimBridge.isAvailable()) {
            val nativeEncoded = NativeAnimBridge.nativeEncodeStaticWebp(
                bitmap = bitmap,
                quality = quality,
                method = method,
                threadLevel = threadLevel,
            )
            if (nativeEncoded != null && nativeEncoded.isNotEmpty()) {
                return nativeEncoded
            }
            // If native libwebp failed on a large bitmap (typically under memory pressure),
            // do not compound it with a Java-heap ByteArrayOutputStream Bitmap.compress copy.
            if (bitmap.width.toLong() * bitmap.height.toLong() > NATIVE_FALLBACK_MAX_PIXELS) {
                return null
            }
        }
        return encodeFallbackJvm(bitmap, quality)
    }

    @Suppress("DEPRECATION")
    internal fun encodeFallbackJvm(bitmap: Bitmap, quality: Int): ByteArray? {
        return try {
            val baos = ByteArrayOutputStream(256 * 1024)
            val format = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                Bitmap.CompressFormat.WEBP_LOSSY
            } else {
                Bitmap.CompressFormat.WEBP
            }
            if (bitmap.compress(format, quality.coerceIn(0, 100), baos) && baos.size() > 0) {
                baos.toByteArray()
            } else {
                null
            }
        } catch (_: OutOfMemoryError) {
            null
        }
    }
}

/**
 * Thread-safe bounded `ARGB_8888` `Bitmap` reuse pool eliminating per-page large-object GC churn.
 */
internal class BoundedBitmapPool(
    val maxBytes: Long,
    val maxEntries: Int = 3,
) : Closeable {
    private val lock = Any()
    private val entries = ArrayDeque<Bitmap>()
    private var currentBytes: Long = 0L
    private var closed: Boolean = false
    private val allocations = AtomicInteger(0)
    private val hits = AtomicInteger(0)

    fun acquire(width: Int, height: Int): Bitmap {
        require(width > 0 && height > 0) { "Invalid bitmap dimensions ${width}x${height}" }
        reuseExactOrNull(width, height)?.let {
            hits.incrementAndGet()
            return it
        }
        val bmp = try {
            createBitmap(width, height, Bitmap.Config.ARGB_8888)
        } catch (oom: OutOfMemoryError) {
            trim()
            createBitmap(width, height, Bitmap.Config.ARGB_8888)
        }
        allocations.incrementAndGet()
        return bmp
    }
    fun reuseExactOrNull(width: Int, height: Int): Bitmap? {
        if (width <= 0 || height <= 0) return null
        synchronized(lock) {
            val iter = entries.iterator()
            while (iter.hasNext()) {
                val cand = iter.next()
                if (cand.isRecycled) {
                    iter.remove()
                    continue
                }
                if (cand.width == width &&
                    cand.height == height &&
                    cand.config == Bitmap.Config.ARGB_8888 &&
                    cand.isMutable
                ) {
                    iter.remove()
                    currentBytes = (currentBytes - bitmapByteSize(cand)).coerceAtLeast(0L)
                    return cand
                }
            }
        }
        return null
    }

    fun release(bitmap: Bitmap?) {
        if (bitmap == null || bitmap.isRecycled) return
        if (!bitmap.isMutable || bitmap.config != Bitmap.Config.ARGB_8888) {
            bitmap.recycle()
            return
        }
        val bytes = bitmapByteSize(bitmap)
        if (bytes <= 0L || bytes > maxBytes || maxEntries <= 0) {
            bitmap.recycle()
            return
        }
        val toRecycle = ArrayList<Bitmap>(2)
        var recycleIncoming = false
        synchronized(lock) {
            if (bitmap.isRecycled) return
            if (closed) {
                recycleIncoming = true
            } else {
                while (entries.isNotEmpty() &&
                    (entries.size >= maxEntries || currentBytes + bytes > maxBytes)
                ) {
                    val evicted = entries.removeFirst()
                    if (!evicted.isRecycled) {
                        currentBytes = (currentBytes - bitmapByteSize(evicted)).coerceAtLeast(0L)
                        toRecycle.add(evicted)
                    }
                }
                entries.addLast(bitmap)
                currentBytes += bytes
            }
        }
        if (recycleIncoming && !bitmap.isRecycled) {
            bitmap.recycle()
        }
        for (evicted in toRecycle) {
            if (!evicted.isRecycled) {
                evicted.recycle()
            }
        }
    }

    fun pooledBytes(): Long = synchronized(lock) { currentBytes }

    fun pooledCount(): Int = synchronized(lock) { entries.size }

    fun allocationCount(): Int = allocations.get()

    fun hitCount(): Int = hits.get()

    fun trim() {
        val toRecycle: List<Bitmap>
        synchronized(lock) {
            toRecycle = entries.toList()
            entries.clear()
            currentBytes = 0L
        }
        for (bmp in toRecycle) {
            if (!bmp.isRecycled) {
                bmp.recycle()
            }
        }
    }

    override fun close() {
        val toRecycle: List<Bitmap>
        synchronized(lock) {
            closed = true
            toRecycle = entries.toList()
            entries.clear()
            currentBytes = 0L
        }
        for (bmp in toRecycle) {
            if (!bmp.isRecycled) {
                bmp.recycle()
            }
        }
    }

    companion object {
        fun bitmapByteSize(bitmap: Bitmap): Long {
            val alloc = try {
                bitmap.allocationByteCount.toLong()
            } catch (_: Throwable) {
                0L
            }
            return if (alloc > 0L) alloc else bitmap.width.toLong() * bitmap.height.toLong() * 4L
        }
    }
}

/**
 * 2-Slot Static Anchor Cache (`SLOT_BASE = 0` + `SLOT_RECENT = 1`) for pure-offline batch SR:
 * - Level A (`ExactDuplicate`): 100% pixel-identical duplicate page -> 0 NPU tiles & 0 WebP re-encodes.
 * - Level B (`IncrementalDiff`): strict lossless-equivalent `8x8` block diff (`maxRgb <= 3, quadMean <= 0.5`)
 *   for CG variation sets (`差分画集` / speech-bubble variants) -> `SingleTileRoi`, `MultiTileRoiAtlas`,
 *   or `PartialGridTiles` with dilated `WriteMask`.
 * - Level C (`FullPage`): unrelated manga/illustration scene cut -> standard full-page grid SR.
 *
 * Thread-confined to Stage 2 (NPU worker); `encodeFuture` safely bridges Stage 3's encoded WebP bytes.
 */
internal class OneShotValue<T> {
    private val latch = CountDownLatch(1)

    @Volatile
    private var value: T? = null

    fun complete(v: T?) {
        if (latch.count > 0L) {
            synchronized(this) {
                if (latch.count > 0L) {
                    value = v
                    latch.countDown()
                }
            }
        }
    }

    fun await(): T? {
        latch.await()
        return value
    }

    fun await(timeoutMs: Long): T? {
        if (!latch.await(timeoutMs, TimeUnit.MILLISECONDS)) {
            return null
        }
        return value
    }
}

internal class ByteBudgetGate(
    val maxBytes: Long,
    val maxSlots: Int,
) {
    private val lock = Object()
    private var usedBytes: Long = 0L
    private var usedSlots: Int = 0

    fun acquire(costBytes: Long, isCancelled: () -> Boolean): Long {
        val clamped = costBytes.coerceIn(MIN_RESERVE_BYTES, maxBytes)
        synchronized(lock) {
            while (!isCancelled()) {
                val canTake = usedSlots < maxSlots && (usedSlots == 0 || usedBytes + clamped <= maxBytes)
                if (canTake) {
                    usedBytes += clamped
                    usedSlots++
                    return clamped
                }
                try {
                    lock.wait(100L)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return -1L
                }
            }
            return -1L
        }
    }

    fun drainAll(isCancelled: () -> Boolean): Boolean {
        synchronized(lock) {
            while (!isCancelled()) {
                if (usedSlots == 0) return true
                try {
                    lock.wait(100L)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return false
                }
            }
            return false
        }
    }

    fun release(reservedBytes: Long) {
        if (reservedBytes <= 0L) return
        synchronized(lock) {
            usedBytes = (usedBytes - reservedBytes).coerceAtLeast(0L)
            usedSlots = (usedSlots - 1).coerceAtLeast(0)
            lock.notifyAll()
        }
    }

    companion object {
        private const val MIN_RESERVE_BYTES = 4L * 1024L * 1024L
    }
}

internal class RefCountedBitmap(
    val bitmap: Bitmap,
    private val onZero: (Bitmap) -> Unit,
) {
    private val refs = AtomicInteger(1)

    fun retain(): Boolean {
        while (true) {
            val cur = refs.get()
            if (cur <= 0) return false
            if (refs.compareAndSet(cur, cur + 1)) return true
        }
    }

    fun release() {
        if (refs.decrementAndGet() == 0) {
            onZero(bitmap)
        }
    }
}

internal class OfflineStaticAnchorCache(
    val maxTotalBytes: Long = DEFAULT_MAX_TOTAL_BYTES,
    val maxSingleSlotBytes: Long = DEFAULT_MAX_SINGLE_SLOT_BYTES,
    val maxHistoryEntries: Int = DEFAULT_MAX_HISTORY_ENTRIES,
) : Closeable {

    internal class AnchorSlot(
        var srcBitmap: Bitmap,
        var outBitmap: Bitmap,
        var signature: Long,
        var scale: Int,
        var modelId: String,
        var encodeResult: OneShotValue<EncodedStaticImage>,
        var pageIdx: Int = -1,
        var outRef: RefCountedBitmap? = null,
        var srcReleaser: ((Bitmap) -> Unit)? = null,
    ) : Closeable {
        val width: Int get() = srcBitmap.width
        val height: Int get() = srcBitmap.height
        val byteFootprint: Long
            get() = BoundedBitmapPool.bitmapByteSize(srcBitmap) + BoundedBitmapPool.bitmapByteSize(outBitmap)

        override fun close() {
            val sr = srcReleaser
            if (sr != null) {
                srcReleaser = null
                sr.invoke(srcBitmap)
            } else if (!srcBitmap.isRecycled) {
                srcBitmap.recycle()
            }
            val or = outRef
            if (or != null) {
                outRef = null
                or.release()
            } else if (!outBitmap.isRecycled) {
                outBitmap.recycle()
            }
        }
    }

    internal data class HistoricalAnchorEntry(
        val pageIdx: Int,
        val width: Int,
        val height: Int,
        val scale: Int,
        val modelId: String,
        val signature: Long,
        val coarseLuma4x4: ByteArray,
    )

    internal fun interface HistoricalPageLoader {
        /** Loads `(srcBitmap, enhancedOutBitmap, committedEncodedBytesOrNull, committedExtension)` for a completed historical page. */
        fun load(entry: HistoricalAnchorEntry): LoadedHistoricalPage?
    }

    internal class LoadedHistoricalPage(
        val srcBitmap: Bitmap,
        val outBitmap: Bitmap?,
        val encodedBytes: ByteArray?,
        val extension: String,
    ) : Closeable {
        override fun close() {
            if (!srcBitmap.isRecycled) srcBitmap.recycle()
            if (outBitmap != null && !outBitmap.isRecycled) outBitmap.recycle()
        }
    }

    sealed interface LookupOutcome {
        data class ExactDuplicate(
            val encodeResult: OneShotValue<EncodedStaticImage>,
            val outBitmapSnapshot: Bitmap,
            val modelId: String,
            val scale: Int,
        ) : LookupOutcome

        data class IncrementalDiff(
            val refOut: Bitmap,
            val plan: FrameExecutionPlan,
            val matchedSlotIndex: Int,
            val diff: TemporalDiffResult,
        ) : LookupOutcome

        data object FullPage : LookupOutcome
    }

    private val slots = arrayOfNulls<AnchorSlot>(2)
    private val historyIndex = ArrayDeque<HistoricalAnchorEntry>()

    val duplicateHitCount = AtomicInteger(0)
    val cgDiffHitCount = AtomicInteger(0)
    val diskRecallHitCount = AtomicInteger(0)
    val bitmapAllocationCount = AtomicInteger(0)

    fun lookup(
        srcBitmap: Bitmap,
        targetScale: Int,
        modelFamilyId: String,
        tileGeo: TileGeometry,
        historicalLoader: HistoricalPageLoader? = null,
        precomputedSig: Long? = null,
        precomputedCoarse: ByteArray? = null,
    ): LookupOutcome {
        val w = srcBitmap.width
        val h = srcBitmap.height
        if (w <= 0 || h <= 0) return LookupOutcome.FullPage

        val curSig = precomputedSig ?: TemporalFrameAnalyzer.computeSignature(srcBitmap)
        val candidates = ArrayList<Pair<Int, AnchorSlot>>(2)
        for (i in slots.indices) {
            val s = slots[i] ?: continue
            if (!s.srcBitmap.isRecycled &&
                !s.outBitmap.isRecycled &&
                s.width == w &&
                s.height == h &&
                s.scale == targetScale &&
                s.modelId == modelFamilyId
            ) {
                candidates.add(i to s)
            }
        }

        var bestSlotIdx = -1
        var bestSlot: AnchorSlot? = null
        var bestDiff: TemporalDiffResult? = null

        if (candidates.isNotEmpty()) {
            candidates.sortBy { (_, slot) -> java.lang.Long.bitCount(curSig xor slot.signature) }
            for ((slotIdx, slot) in candidates) {
                // < 2 us 64-point sparse RGB pre-filter so unrelated comic pages skip full diff scan immediately.
                if (quickSparseChangedFraction(srcBitmap, slot.srcBitmap) > MAX_CG_DIFF_DIRTY_FRACTION) {
                    continue
                }
                val diff = TemporalFrameAnalyzer.analyzeDiff(
                    curBitmap = srcBitmap,
                    refBitmap = slot.srcBitmap,
                    format = AnimHeader.FORMAT_GIF, // Strict static lossless-equivalent threshold (maxRgb <= 3)
                    dx = 0,
                    dy = 0,
                    rfMargin = tileGeo.overlapIn,
                )
                if (diff.isIdentical && exactBitmapsEqual(srcBitmap, slot.srcBitmap)) {
                    duplicateHitCount.incrementAndGet()
                    return LookupOutcome.ExactDuplicate(
                        encodeResult = slot.encodeResult,
                        outBitmapSnapshot = slot.outBitmap,
                        modelId = slot.modelId,
                        scale = slot.scale,
                    )
                }
                if (bestDiff == null || diff.dirtyBlockCount < bestDiff.dirtyBlockCount) {
                    bestSlotIdx = slotIdx
                    bestSlot = slot
                    bestDiff = diff
                }
            }
        }

        val ramHitValid = bestDiff != null && bestSlot != null && bestDiff.totalBlocks > 0 &&
            bestDiff.dirtyBlockCount.toLong() * 100L < bestDiff.totalBlocks.toLong() * MAX_CG_DIFF_DIRTY_PERCENT

        // Gallery-wide K=64 historical pHash + 4x4 coarse luma recall (handles interleaved CG sets A1,B1,A2,B2)
        if (!ramHitValid && historicalLoader != null && historyIndex.isNotEmpty()) {
            val curCoarse = precomputedCoarse ?: computeCoarse4x4Luma(srcBitmap)
            val hotIndices = HashSet<Int>(2)
            for (s in slots) {
                if (s != null && s.pageIdx >= 0) hotIndices.add(s.pageIdx)
            }
            val histCandidates = ArrayList<Pair<Int, HistoricalAnchorEntry>>(4)
            for (entry in historyIndex) {
                if (entry.pageIdx in hotIndices) continue
                if (entry.width != w || entry.height != h ||
                    entry.scale != targetScale || entry.modelId != modelFamilyId
                ) {
                    continue
                }
                val hamming = java.lang.Long.bitCount(curSig xor entry.signature)
                if (hamming > HISTORY_MAX_HAMMING) continue
                val coarseDiff = coarse4x4ChangedCells(curCoarse, entry.coarseLuma4x4)
                if (coarseDiff > HISTORY_MAX_COARSE_CHANGED_CELLS) continue
                histCandidates.add((coarseDiff * 64 + hamming) to entry)
            }
            if (histCandidates.isNotEmpty()) {
                histCandidates.sortBy { it.first }
                val probeLimit = min(2, histCandidates.size)
                for (cIdx in 0 until probeLimit) {
                    val entry = histCandidates[cIdx].second
                    val loaded = try {
                        historicalLoader.load(entry)
                    } catch (_: Throwable) {
                        null
                    } ?: continue
                    var keepLoadedInSlot = false
                    try {
                        if (loaded.srcBitmap.width != w || loaded.srcBitmap.height != h) continue
                        if (quickSparseChangedFraction(srcBitmap, loaded.srcBitmap) > MAX_CG_DIFF_DIRTY_FRACTION) {
                            continue
                        }
                        val diff = TemporalFrameAnalyzer.analyzeDiff(
                            curBitmap = srcBitmap,
                            refBitmap = loaded.srcBitmap,
                            format = AnimHeader.FORMAT_GIF,
                            dx = 0,
                            dy = 0,
                            rfMargin = tileGeo.overlapIn,
                        )
                        if (diff.isIdentical && exactBitmapsEqual(srcBitmap, loaded.srcBitmap) &&
                            ((loaded.encodedBytes != null && loaded.encodedBytes.isNotEmpty()) || entry.pageIdx >= 0)
                        ) {
                            val promoted = promoteLoadedToRecentSlot(entry, loaded)
                            if (promoted != null) {
                                keepLoadedInSlot = true
                                duplicateHitCount.incrementAndGet()
                                diskRecallHitCount.incrementAndGet()
                                return LookupOutcome.ExactDuplicate(
                                    encodeResult = promoted.encodeResult,
                                    outBitmapSnapshot = promoted.outBitmap,
                                    modelId = promoted.modelId,
                                    scale = promoted.scale,
                                )
                            }
                        }
                        if (loaded.outBitmap != null && !loaded.outBitmap.isRecycled &&
                            loaded.outBitmap.width == w * targetScale &&
                            loaded.outBitmap.height == h * targetScale &&
                            diff.totalBlocks > 0 &&
                            diff.dirtyBlockCount.toLong() * 100L < diff.totalBlocks.toLong() * MAX_CG_DIFF_DIRTY_PERCENT
                        ) {
                            val promoted = promoteLoadedToRecentSlot(entry, loaded)
                            if (promoted != null) {
                                keepLoadedInSlot = true
                                diskRecallHitCount.incrementAndGet()
                                bestSlotIdx = 1
                                bestSlot = promoted
                                bestDiff = diff
                                break
                            }
                        }
                    } finally {
                        if (!keepLoadedInSlot) {
                            loaded.close()
                        }
                    }
                }
            }
        }

        val chosenDiff = bestDiff ?: return LookupOutcome.FullPage
        val chosenSlot = bestSlot ?: return LookupOutcome.FullPage
        if (chosenDiff.totalBlocks <= 0 ||
            chosenDiff.dirtyBlockCount.toLong() * 100L >= chosenDiff.totalBlocks.toLong() * MAX_CG_DIFF_DIRTY_PERCENT
        ) {
            return LookupOutcome.FullPage
        }
        val tilePlan = TilePlan.create(
            inputWidth = w,
            inputHeight = h,
            tileSize = tileGeo.tileSize,
            overlapIn = tileGeo.overlapIn,
            scale = targetScale,
        )
        if (tilePlan.tileCount < 2) {
            return LookupOutcome.FullPage
        }

        val writeMask = TemporalFrameAnalyzer.buildWriteMask(
            diff = chosenDiff,
            srcW = w,
            srcH = h,
            dilateBlocks = 1,
        )
        val gridTiles = computeDirtyTilesForCgDiff(tilePlan, chosenDiff, writeMask)
        if (gridTiles.second >= tilePlan.tileCount) {
            return LookupOutcome.FullPage
        }

        if (gridTiles.second >= 2) {
            val singleRoi = TemporalFrameAnalyzer.tryBuildSingleTileRoi(
                diff = chosenDiff,
                srcW = w,
                srcH = h,
                tileSize = tileGeo.tileSize,
                overlapIn = tileGeo.overlapIn,
                scale = targetScale,
                writeMask = writeMask,
            )
            if (singleRoi != null) {
                cgDiffHitCount.incrementAndGet()
                return LookupOutcome.IncrementalDiff(
                    refOut = chosenSlot.outBitmap,
                    plan = FrameExecutionPlan.SingleTileRoi(
                        refSlotIndex = bestSlotIdx,
                        roi = singleRoi,
                        diff = chosenDiff,
                        writeMask = writeMask,
                    ),
                    matchedSlotIndex = bestSlotIdx,
                    diff = chosenDiff,
                )
            }

            val atlas = TemporalFrameAnalyzer.tryBuildMultiTileRoiAtlas(
                diff = chosenDiff,
                srcW = w,
                srcH = h,
                tileSize = tileGeo.tileSize,
                overlapIn = tileGeo.overlapIn,
                scale = targetScale,
                maskDilationBlocks = 1,
                writeMask = writeMask,
            )
            if (atlas != null && gridTiles.second >= 2) {
                cgDiffHitCount.incrementAndGet()
                return LookupOutcome.IncrementalDiff(
                    refOut = chosenSlot.outBitmap,
                    plan = FrameExecutionPlan.MultiTileRoiAtlas(
                        refSlotIndex = bestSlotIdx,
                        atlasTileSize = tileGeo.tileSize,
                        patches = atlas.patches,
                        diff = chosenDiff,
                        encoderDirtyX = atlas.encX,
                        encoderDirtyY = atlas.encY,
                        encoderDirtyW = atlas.encW,
                        encoderDirtyH = atlas.encH,
                        writeMask = writeMask,
                    ),
                    matchedSlotIndex = bestSlotIdx,
                    diff = chosenDiff,
                )
            }
        }

        val encRect = writeMask.alignedEncoderRect(targetScale, tilePlan.outputWidth, tilePlan.outputHeight)
        cgDiffHitCount.incrementAndGet()
        return LookupOutcome.IncrementalDiff(
            refOut = chosenSlot.outBitmap,
            plan = FrameExecutionPlan.PartialGridTiles(
                refSlotIndex = bestSlotIdx,
                dx = 0,
                dy = 0,
                tilePlan = tilePlan,
                dirtyTiles = gridTiles.first,
                dirtyTileCount = gridTiles.second,
                diff = chosenDiff,
                encoderDirtyX = encRect[0],
                encoderDirtyY = encRect[1],
                encoderDirtyW = encRect[2],
                encoderDirtyH = encRect[3],
                writeMask = writeMask,
            ),
            matchedSlotIndex = bestSlotIdx,
            diff = chosenDiff,
        )
    }

    private fun promoteLoadedToRecentSlot(
        entry: HistoricalAnchorEntry,
        loaded: LoadedHistoricalPage,
    ): AnchorSlot? {
        val outBmp = loaded.outBitmap ?: return null
        val srcBmp = loaded.srcBitmap
        val bytesNeeded = BoundedBitmapPool.bitmapByteSize(srcBmp) + BoundedBitmapPool.bitmapByteSize(outBmp)
        if (bytesNeeded > maxSingleSlotBytes || bytesNeeded > maxTotalBytes) return null
        val fut = OneShotValue<EncodedStaticImage>()
        when {
            loaded.encodedBytes != null && loaded.encodedBytes.isNotEmpty() -> {
                fut.complete(EncodedStaticImage(loaded.encodedBytes, loaded.extension, sourcePageIdx = entry.pageIdx))
            }
            entry.pageIdx >= 0 -> {
                fut.complete(EncodedStaticImage(ByteArray(0), loaded.extension, sourcePageIdx = entry.pageIdx))
            }
            else -> {
                fut.complete(null)
            }
        }
        val s0 = slots[0]
        if (s0 != null && s0.byteFootprint + bytesNeeded > maxTotalBytes) {
            s0.close()
            slots[0] = null
        }
        slots[1]?.close()
        val promoted = AnchorSlot(
            srcBitmap = srcBmp,
            outBitmap = outBmp,
            signature = entry.signature,
            scale = entry.scale,
            modelId = entry.modelId,
            encodeResult = fut,
            pageIdx = entry.pageIdx,
        )
        slots[1] = promoted
        return promoted
    }

    fun recordCompletedPageZeroCopy(
        srcBitmap: Bitmap,
        outRef: RefCountedBitmap,
        scale: Int,
        modelId: String,
        lookup: LookupOutcome,
        pageIdx: Int,
        precomputedSig: Long,
        precomputedCoarse: ByteArray,
        srcReleaser: (Bitmap) -> Unit,
    ): Pair<OneShotValue<EncodedStaticImage>?, Boolean> {
        if (pageIdx >= 0 && maxHistoryEntries > 0) {
            val histEntry = HistoricalAnchorEntry(
                pageIdx = pageIdx,
                width = srcBitmap.width,
                height = srcBitmap.height,
                scale = scale,
                modelId = modelId,
                signature = precomputedSig,
                coarseLuma4x4 = precomputedCoarse,
            )
            while (historyIndex.size >= maxHistoryEntries) {
                historyIndex.removeFirst()
            }
            historyIndex.addLast(histEntry)
        }

        val outBitmap = outRef.bitmap
        val srcBytes = srcBitmap.width.toLong() * srcBitmap.height.toLong() * 4L
        val outBytes = outBitmap.width.toLong() * outBitmap.height.toLong() * 4L
        val neededBytes = srcBytes + outBytes
        if (neededBytes <= 0L || neededBytes > maxSingleSlotBytes || neededBytes > maxTotalBytes) {
            return null to false
        }
        if (!outRef.retain()) {
            return null to false
        }

        val future = OneShotValue<EncodedStaticImage>()
        val s0 = slots[0]
        if (s0 != null && (s0.width != srcBitmap.width || s0.height != srcBitmap.height || s0.scale != scale)) {
            clearSlots()
        }
        val targetIdx = when {
            slots[0] == null -> {
                val s1 = slots[1]
                if (s1 != null && (
                        s1.byteFootprint + neededBytes > maxTotalBytes ||
                            s1.width != srcBitmap.width ||
                            s1.height != srcBitmap.height ||
                            s1.scale != scale
                        )
                ) {
                    s1.close()
                    slots[1] = null
                }
                0
            }
            lookup is LookupOutcome.IncrementalDiff -> {
                if (slots[0]!!.byteFootprint + neededBytes <= maxTotalBytes) 1 else 0
            }
            else -> {
                val prev0 = slots[0]!!
                if (prev0.byteFootprint + neededBytes <= maxTotalBytes) {
                    val displaced1 = slots[1]
                    slots[1] = prev0
                    slots[0] = displaced1
                    0
                } else {
                    slots[1]?.close()
                    slots[1] = null
                    0
                }
            }
        }
        // Release displaced slot immediately (returns its srcBitmap/outBitmap to pools with 0 memcpy!)
        slots[targetIdx]?.close()
        slots[targetIdx] = AnchorSlot(
            srcBitmap = srcBitmap,
            outBitmap = outBitmap,
            signature = precomputedSig,
            scale = scale,
            modelId = modelId,
            encodeResult = future,
            pageIdx = pageIdx,
            outRef = outRef,
            srcReleaser = srcReleaser,
        )
        return future to true
    }

    fun recordCompletedPage(
        srcBitmap: Bitmap,
        outBitmap: Bitmap,
        scale: Int,
        modelId: String,
        lookup: LookupOutcome,
        pageIdx: Int = -1,
    ): OneShotValue<EncodedStaticImage>? {
        val sig = TemporalFrameAnalyzer.computeSignature(srcBitmap)
        if (pageIdx >= 0 && maxHistoryEntries > 0) {
            val histEntry = HistoricalAnchorEntry(
                pageIdx = pageIdx,
                width = srcBitmap.width,
                height = srcBitmap.height,
                scale = scale,
                modelId = modelId,
                signature = sig,
                coarseLuma4x4 = computeCoarse4x4Luma(srcBitmap),
            )
            while (historyIndex.size >= maxHistoryEntries) {
                historyIndex.removeFirst()
            }
            historyIndex.addLast(histEntry)
        }
        val srcBytes = srcBitmap.width.toLong() * srcBitmap.height.toLong() * 4L
        val outBytes = outBitmap.width.toLong() * outBitmap.height.toLong() * 4L
        val neededBytes = srcBytes + outBytes
        if (neededBytes <= 0L || neededBytes > maxSingleSlotBytes || neededBytes > maxTotalBytes) {
            return null
        }

        val future = OneShotValue<EncodedStaticImage>()

        // If dimensions changed relative to slot 0, reset both slots cleanly.
        val s0 = slots[0]
        if (s0 != null && (s0.width != srcBitmap.width || s0.height != srcBitmap.height || s0.scale != scale)) {
            clearSlots()
        }

        val targetIdx = when {
            slots[0] == null -> 0
            lookup is LookupOutcome.IncrementalDiff -> {
                // Keep slot 0 pinned to the CG base illustration; place variants in slot 1 if memory permits.
                if (slots[0]!!.byteFootprint + neededBytes <= maxTotalBytes) 1 else 0
            }
            else -> {
                // New scene cut: promote new scene to slot 0, demoting old slot 0 to slot 1 while
                // swapping old slot 1 back into slot 0 so its Bitmaps are reused in-place with 0 allocs.
                val prev0 = slots[0]!!
                if (prev0.byteFootprint + neededBytes <= maxTotalBytes) {
                    val reusable1 = slots[1]
                    slots[1] = prev0
                    slots[0] = reusable1
                    0
                } else {
                    slots[1]?.close()
                    slots[1] = null
                    0
                }
            }
        }

        val existing = slots[targetIdx]
        if (existing != null &&
            !existing.srcBitmap.isRecycled &&
            !existing.outBitmap.isRecycled &&
            existing.width == srcBitmap.width &&
            existing.height == srcBitmap.height &&
            existing.outBitmap.width == outBitmap.width &&
            existing.outBitmap.height == outBitmap.height
        ) {
            TemporalFrameAnalyzer.copyOrShiftBitmap(srcBitmap, existing.srcBitmap, 0, 0)
            TemporalFrameAnalyzer.copyOrShiftBitmap(outBitmap, existing.outBitmap, 0, 0)
            existing.signature = sig
            existing.scale = scale
            existing.modelId = modelId
            existing.encodeResult = future
            existing.pageIdx = pageIdx
        } else {
            existing?.close()
            slots[targetIdx] = null
            var srcCopy: Bitmap? = null
            var outCopy: Bitmap? = null
            try {
                srcCopy = createBitmap(srcBitmap.width, srcBitmap.height, Bitmap.Config.ARGB_8888)
                outCopy = createBitmap(outBitmap.width, outBitmap.height, Bitmap.Config.ARGB_8888)
            } catch (oom: OutOfMemoryError) {
                if (srcCopy != null && !srcCopy.isRecycled) srcCopy.recycle()
                if (outCopy != null && !outCopy.isRecycled) outCopy.recycle()
                clearSlots()
                EnhanceLog.w("OOM allocating anchor cache slot (${srcBitmap.width}x${srcBitmap.height}); skipping anchor update", oom)
                return null
            }
            bitmapAllocationCount.addAndGet(2)
            TemporalFrameAnalyzer.copyOrShiftBitmap(srcBitmap, srcCopy, 0, 0)
            TemporalFrameAnalyzer.copyOrShiftBitmap(outBitmap, outCopy, 0, 0)
            slots[targetIdx] = AnchorSlot(
                srcBitmap = srcCopy,
                outBitmap = outCopy,
                signature = sig,
                scale = scale,
                modelId = modelId,
                encodeResult = future,
                pageIdx = pageIdx,
            )
        }
        return future
    }

    fun totalAllocatedBytes(): Long {
        var sum = 0L
        for (s in slots) {
            if (s != null) sum += s.byteFootprint
        }
        return sum
    }

    fun trim() {
        clearSlots()
    }

    private fun clearSlots() {
        for (i in slots.indices) {
            slots[i]?.close()
            slots[i] = null
        }
    }

    override fun close() {
        clearSlots()
        historyIndex.clear()
    }

    companion object {
        const val DEFAULT_MAX_TOTAL_BYTES = 96L * 1024L * 1024L
        const val DEFAULT_MAX_SINGLE_SLOT_BYTES = 64L * 1024L * 1024L
        const val DEFAULT_MAX_HISTORY_ENTRIES = 64
        private const val MAX_CG_DIFF_DIRTY_PERCENT = 55L
        private const val MAX_CG_DIFF_DIRTY_FRACTION = 0.60f
        private const val HISTORY_MAX_HAMMING = 12
        private const val HISTORY_MAX_COARSE_CHANGED_CELLS = 10

        internal fun computeCoarse4x4Luma(bmp: Bitmap): ByteArray {
            val w = bmp.width
            val h = bmp.height
            val out = ByteArray(16)
            for (gy in 0 until 4) {
                val y = ((gy * 2 + 1) * h) / 8
                for (gx in 0 until 4) {
                    val x = ((gx * 2 + 1) * w) / 8
                    val p = bmp.getPixel(x.coerceIn(0, w - 1), y.coerceIn(0, h - 1))
                    val r = (p ushr 16) and 0xFF
                    val g = (p ushr 8) and 0xFF
                    val b = p and 0xFF
                    val luma = (77 * r + 150 * g + 29 * b + 128) ushr 8
                    out[gy * 4 + gx] = luma.toByte()
                }
            }
            return out
        }

        internal fun coarse4x4ChangedCells(a: ByteArray, b: ByteArray): Int {
            var changed = 0
            for (i in 0 until min(a.size, b.size)) {
                val va = a[i].toInt() and 0xFF
                val vb = b[i].toInt() and 0xFF
                if (abs(va - vb) > 8) changed++
            }
            return changed
        }
        private fun quickSparseChangedFraction(a: Bitmap, b: Bitmap): Float {
            val w = a.width
            val h = a.height
            val gx = min(8, w)
            val gy = min(8, h)
            var total = 0
            var diffCount = 0
            for (iy in 0 until gy) {
                val y = ((iy * 2 + 1) * h) / (gy * 2)
                for (ix in 0 until gx) {
                    val x = ((ix * 2 + 1) * w) / (gx * 2)
                    val pa = a.getPixel(x, y)
                    val pb = b.getPixel(x, y)
                    total++
                    if (pa != pb) {
                        val dr = abs(((pa ushr 16) and 0xFF) - ((pb ushr 16) and 0xFF))
                        val dg = abs(((pa ushr 8) and 0xFF) - ((pb ushr 8) and 0xFF))
                        val db = abs((pa and 0xFF) - (pb and 0xFF))
                        val da = abs(((pa ushr 24) and 0xFF) - ((pb ushr 24) and 0xFF))
                        if (max(max(dr, dg), max(db, da)) > 4) {
                            diffCount++
                        }
                    }
                }
            }
            return if (total > 0) diffCount.toFloat() / total.toFloat() else 1f
        }

        internal fun exactBitmapsEqual(a: Bitmap, b: Bitmap): Boolean {
            val w = a.width
            val h = a.height
            if (w != b.width || h != b.height) return false
            val rowA = IntArray(w)
            val rowB = IntArray(w)
            for (y in 0 until h) {
                a.getPixels(rowA, 0, w, 0, y, w, 1)
                b.getPixels(rowB, 0, w, 0, y, w, 1)
                if (!rowA.contentEquals(rowB)) {
                    return false
                }
            }
            return true
        }

        private fun computeDirtyTilesForCgDiff(
            tilePlan: TilePlan,
            diff: TemporalDiffResult,
            writeMask: WriteMask,
        ): Pair<BooleanArray, Int> {
            val mask = BooleanArray(tilePlan.tileCount)
            var count = 0
            val bw = writeMask.blockWidth
            val bh = writeMask.blockHeight
            val wm = writeMask.blocks
            val s = tilePlan.scale.coerceAtLeast(1)
            for (i in 0 until tilePlan.tileCount) {
                val spec = tilePlan.tiles[i]
                val x0 = (spec.dstX / s).coerceAtLeast(0)
                val y0 = (spec.dstY / s).coerceAtLeast(0)
                val x1 = ((spec.dstX + spec.validW + s - 1) / s).coerceAtMost(tilePlan.inputWidth)
                val y1 = ((spec.dstY + spec.validH + s - 1) / s).coerceAtMost(tilePlan.inputHeight)
                if (x1 <= x0 || y1 <= y0) continue
                val bx0 = (x0 / 8).coerceIn(0, bw - 1)
                val by0 = (y0 / 8).coerceIn(0, bh - 1)
                val bx1 = ((x1 - 1) / 8).coerceIn(0, bw - 1)
                val by1 = ((y1 - 1) / 8).coerceIn(0, bh - 1)
                var hit = false
                for (by in by0..by1) {
                    val rowOff = by * bw
                    for (bx in bx0..bx1) {
                        if (wm[rowOff + bx].toInt() != 0 || diff.dirtyBlocks[rowOff + bx].toInt() != 0) {
                            hit = true
                            break
                        }
                    }
                    if (hit) break
                }
                if (hit) {
                    mask[i] = true
                    count++
                }
            }
            return mask to count
        }
    }
}

/**
 * Specialized 3-stage asynchronous offline batch accelerator (`OfflineTurboPipeline`):
 * - Stage 1 (`EhOfflinePrefetch`): sequential read-ahead + `SourceBitmapPool` `inBitmap` decode;
 * - Stage 2 (caller worker thread): 100%-saturated NPU inference with `OutputBitmapPool`, 2-slot
 *   `OfflineStaticAnchorCache` (duplicate zero-compute & CG-diff incremental SR), and cooperative
 *   Reader-First QoS;
 * - Stage 3 (`EhOfflineWebpEnc` x2 + `EhOfflineCommit`): parallel native `libwebp` `method=2`
 *   encoding + Order-Preserving Group-Commit (`completed == 1` immediate flush, then every `8`
 *   pages / `1,500 ms` / pause / completion, with `>= 250 ms` notification coalescing).
 */
internal object OfflineTurboPipeline {

    const val PREFETCH_QUEUE_CAPACITY = 3
    const val MAX_IN_FLIGHT_ENCODES = 4
    const val MAX_IN_FLIGHT_ENCODE_BYTES = 160L * 1024L * 1024L
    const val OUTPUT_POOL_MAX_BYTES = 144L * 1024L * 1024L
    const val SOURCE_POOL_MAX_BYTES = 48L * 1024L * 1024L
    const val GROUP_COMMIT_MAX_PAGES = 8
    const val GROUP_COMMIT_MAX_INTERVAL_MS = 1_500L
    const val NOTIFICATION_MIN_INTERVAL_MS = 250L
    private const val DEFERRED_ANIM_WINDOW = 16

    private val threadPriorityCache = ThreadLocal<Int>()

    private fun resolveEncodeWorkerThreads(): Int {
        val cpus = try {
            Runtime.getRuntime().availableProcessors()
        } catch (_: Throwable) {
            4
        }
        return (cpus / 2).coerceIn(2, 4)
    }

    private fun resolveDecodeWorkerThreads(): Int {
        val cpus = try {
            Runtime.getRuntime().availableProcessors()
        } catch (_: Throwable) {
            4
        }
        return (cpus / 2).coerceIn(2, 3)
    }
    private fun applyAdaptiveThreadPriority(readerActive: Boolean) {
        val desired = if (readerActive) {
            Process.THREAD_PRIORITY_BACKGROUND
        } else {
            Process.THREAD_PRIORITY_DEFAULT
        }
        if (threadPriorityCache.get() == desired) return
        try {
            Process.setThreadPriority(desired)
            threadPriorityCache.set(desired)
        } catch (_: Throwable) {
        }
    }

    internal fun interface StaticUpscaleHook {
        fun upscaleInto(
            srcBitmap: Bitmap,
            dstBitmap: Bitmap,
            plan: FrameExecutionPlan,
            modelId: String,
            targetScale: Int,
            isCancelled: () -> Boolean,
        ): UpscaleOutcome
    }

    internal fun interface TileGeometryHook {
        fun resolve(modelId: String, targetScale: Int): TileGeometry?
    }

    internal data class PrefetchedSourceFile(
        val file: File,
        val deleteOnDone: Boolean,
    ) {
        fun cleanupIfOwned() {
            if (deleteOnDone && file.exists()) {
                try {
                    file.delete()
                } catch (_: Throwable) {
                }
            }
        }
    }

    internal sealed interface PrefetchedPageInput {
        data class InMemory(val bytes: ByteArray) : PrefetchedPageInput
        data class OnDisk(val sourceFile: PrefetchedSourceFile) : PrefetchedPageInput
    }

    internal fun interface AnimatedUpscaleHook {
        fun upscaleAnimated(
            rawBytes: ByteArray,
            animModelId: String,
            scaleMode: String,
            isCancelled: () -> Boolean,
        ): AnimatedUpscaleOutcome
    }

    internal fun interface AnimatedFileUpscaleHook {
        fun upscaleAnimatedToFile(
            outputFile: File,
            rawBytes: ByteArray?,
            sourceFile: File?,
            animModelId: String,
            scaleMode: String,
            isCancelled: () -> Boolean,
        ): AnimatedUpscaleOutcome
    }

    internal fun interface StaticWebpEncodeHook {
        fun encode(bitmap: Bitmap, quality: Int): ByteArray?
    }

    internal fun interface StaticImageEncodeHook {
        fun encode(bitmap: Bitmap, knownOpaque: Boolean, knownMonochrome: Boolean): EncodedStaticImage?
    }

    internal fun interface StaticImageFileEncodeHook {
        fun encodeToFile(
            bitmap: Bitmap,
            outFile: File,
            knownOpaque: Boolean,
            knownMonochrome: Boolean,
        ): String?
    }
    internal data class PipelineStats(
        val enhancedPages: Int,
        val duplicateHits: Int,
        val cgDiffHits: Int,
        val fallbackPages: Int,
        val outputPoolAllocations: Int,
        val outputPoolHits: Int,
        val metaFlushCount: Int,
        val diskRecallHits: Int = 0,
        val wallMs: Long = 0L,
        val npuMs: Long = 0L,
        val encodeMs: Long = 0L,
    )

    private sealed interface PrefetchedItem {
        data class StaticEnhance(
            val idx: Int,
            val rawName: String,
            val rawBytes: ByteArray?,
            val srcFile: PrefetchedSourceFile?,
            val srcBitmap: Bitmap,
            val targetScale: Int,
            val knownOpaque: Boolean = false,
            val knownMonochrome: Boolean = false,
            val signature: Long = 0L,
            val coarseLuma4x4: ByteArray? = null,
        ) : PrefetchedItem

        data class AnimatedEnhance(
            val idx: Int,
            val rawName: String,
            val rawBytes: ByteArray?,
            val srcFile: PrefetchedSourceFile?,
        ) : PrefetchedItem

        data class FallbackOriginal(
            val idx: Int,
            val rawName: String,
            val rawBytes: ByteArray?,
            val srcFile: PrefetchedSourceFile?,
        ) : PrefetchedItem

        data object EndOfStream : PrefetchedItem
    }

    private sealed interface EncodedArtifact {
        data class Enhanced(
            val idx: Int,
            val webpBytes: ByteArray,
            val modelId: String,
            val scale: Int,
            val thumbBytes: ByteArray?,
            val extension: String = "webp",
        ) : EncodedArtifact

        data class EnhancedFile(
            val idx: Int,
            val tempWebpFile: File,
            val modelId: String,
            val scale: Int,
            val thumbBytes: ByteArray?,
            val extension: String = "mp4",
        ) : EncodedArtifact

        data class FallbackOriginal(
            val idx: Int,
            val rawName: String,
            val rawBytes: ByteArray?,
            val srcFile: PrefetchedSourceFile?,
            val thumbBytes: ByteArray?,
        ) : EncodedArtifact

        data object Cancelled : EncodedArtifact
    }

    private data class CommitTicket(
        val idx: Int,
        val future: Future<EncodedArtifact>?,
        val budgetBytes: Long = 0L,
    ) {
        companion object {
            val END = CommitTicket(-1, null, 0L)
        }
    }

    fun runWithEnhanceManager(
        manager: OfflineEnhanceManager,
        enhanceManager: ImageEnhanceManager,
        record: OfflineEnhanceRecord,
        outputDir: UniFile,
        outUriStr: String,
        total: Int,
        pageNameAt: (Int) -> String,
        pageBytesAt: (Int) -> ByteArray,
        pageSourceFileAt: ((Int) -> PrefetchedSourceFile?)? = null,
        pageInputAt: ((Int) -> PrefetchedPageInput?)? = null,
        onProgress: (completed: Int, total: Int) -> Unit,
    ): PipelineStats {
        enhanceManager.setOfflineBatchMode(true)
        val remainingRef = AtomicInteger(total)
        return try {
            execute(
                manager = manager,
                record = record,
                outputDir = outputDir,
                outUriStr = outUriStr,
                total = total,
                pageNameAt = pageNameAt,
                pageBytesAt = pageBytesAt,
                pageSourceFileAt = pageSourceFileAt,
                pageInputAt = pageInputAt,
                onProgress = { completed, tot ->
                    remainingRef.set((tot - completed).coerceAtLeast(0))
                    onProgress(completed, tot)
                },
                isReaderActive = { enhanceManager.hasActiveReader() },
                normalizeModelFamily = { id -> enhanceManager.normalizeModelId(id) },
                tileGeometryHook = { modelId, scale ->
                    enhanceManager.resolveExecutionTileGeometryForOffline(modelId, scale)
                },
                staticUpscaleHook = { src, dst, plan, modelId, scale, isCancelled ->
                    val readerActive = enhanceManager.hasActiveReader()
                    applyAdaptiveThreadPriority(readerActive)
                    if (readerActive) {
                        enhanceManager.yieldForActiveReaderIfNeeded(maxWaitMs = 250L, isCancelled = isCancelled)
                    }
                    val perfOverride = enhanceManager.resolveOfflinePerfMode(remainingRef.get())
                    enhanceManager.upscaleBitmapIntoForOfflineSync(
                        srcBitmap = src,
                        dstBitmap = dst,
                        plan = plan,
                        modelId = modelId,
                        targetScale = scale,
                        perfModeOverride = perfOverride,
                        isCancelled = isCancelled,
                    )
                },
                animatedUpscaleHook = { rawBytes, animModelId, scaleMode, isCancelled ->
                    if (enhanceManager.hasActiveReader()) {
                        enhanceManager.yieldForActiveReaderIfNeeded(maxWaitMs = 250L, isCancelled = isCancelled)
                    }
                    enhanceManager.upscaleAnimatedForOfflineSync(
                        sourceBytes = rawBytes,
                        animModelId = animModelId,
                        scaleMode = scaleMode,
                        perfModeOverride = enhanceManager.resolveOfflinePerfMode(remainingRef.get()),
                        isCancelled = isCancelled,
                        frameInterpolation = record.frameInterpolation,
                    )
                },
                animatedFileUpscaleHook = { outputFile, rawBytes, sourceFile, animModelId, scaleMode, isCancelled ->
                    if (enhanceManager.hasActiveReader()) {
                        enhanceManager.yieldForActiveReaderIfNeeded(maxWaitMs = 250L, isCancelled = isCancelled)
                    }
                    enhanceManager.upscaleAnimatedForOfflineToFileSync(
                        outputFile = outputFile,
                        sourceBytes = rawBytes,
                        sourceFile = sourceFile,
                        animModelId = animModelId,
                        scaleMode = scaleMode,
                        perfModeOverride = enhanceManager.resolveOfflinePerfMode(remainingRef.get()),
                        isCancelled = isCancelled,
                        frameInterpolation = record.frameInterpolation,
                    )
                },
                tempOutputFileFactory = { pageIdx ->
                    val localDir = OfflineEnhanceService.resolveLocalFileOrNull(outputDir)
                    if (localDir != null && (localDir.isDirectory || localDir.mkdirs())) {
                        File(localDir, String.format(Locale.US, ".anim_%08d.mp4.tmp", pageIdx + 1))
                    } else {
                        enhanceManager.createTempAnimatedOutputFile("eh_off_anim_${record.gid}_${pageIdx}_")
                    }
                },
                staticImageEncodeHook = { bmp, knownOpaque, knownMonochrome ->
                    val localDir = OfflineEnhanceService.resolveLocalFileOrNull(outputDir)
                    OfflineFastImageEncoder.encode(
                        bitmap = bmp,
                        knownOpaque = knownOpaque,
                        tempDirForHeif = localDir,
                        knownMonochrome = knownMonochrome,
                    )
                },
                staticImageFileEncodeHook = { bmp, outFile, knownOpaque, knownMonochrome ->
                    OfflineFastImageEncoder.encodeToFileDirect(
                        bitmap = bmp,
                        outFile = outFile,
                        knownOpaque = knownOpaque,
                        knownMonochrome = knownMonochrome,
                    )
                },
                trimCallbackRegistrar = { callback ->
                    enhanceManager.registerOfflineMemoryTrimmer(callback)
                    ({ enhanceManager.unregisterOfflineMemoryTrimmer(callback) })
                },
            )
        } finally {
            enhanceManager.setOfflineBatchMode(false)
        }
    }
    internal fun execute(
        manager: OfflineEnhanceManager,
        record: OfflineEnhanceRecord,
        outputDir: UniFile,
        outUriStr: String,
        total: Int,
        pageNameAt: (Int) -> String,
        pageBytesAt: (Int) -> ByteArray,
        pageSourceFileAt: ((Int) -> PrefetchedSourceFile?)? = null,
        pageInputAt: ((Int) -> PrefetchedPageInput?)? = null,
        onProgress: (completed: Int, total: Int) -> Unit = { _, _ -> },
        isReaderActive: () -> Boolean = { false },
        normalizeModelFamily: (String) -> String = { it },
        tileGeometryHook: TileGeometryHook = TileGeometryHook { _, scale ->
            TileGeometry(256, 16, 16 * scale, scale)
        },
        staticUpscaleHook: StaticUpscaleHook,
        animatedUpscaleHook: AnimatedUpscaleHook = AnimatedUpscaleHook { _, _, _, _ ->
            AnimatedUpscaleOutcome.Failed("Animated hook not configured")
        },
        animatedFileUpscaleHook: AnimatedFileUpscaleHook? = null,
        tempOutputFileFactory: ((Int) -> File)? = null,
        webpEncodeHook: StaticWebpEncodeHook = StaticWebpEncodeHook { bmp, q ->
            StaticWebpFastEncoder.encode(bmp, q)
        },
        staticImageEncodeHook: StaticImageEncodeHook? = null,
        staticImageFileEncodeHook: StaticImageFileEncodeHook? = null,
        groupCommitMaxPages: Int = GROUP_COMMIT_MAX_PAGES,
        groupCommitMaxIntervalMs: Long = GROUP_COMMIT_MAX_INTERVAL_MS,
        notificationMinIntervalMs: Long = NOTIFICATION_MIN_INTERVAL_MS,
        trimCallbackRegistrar: (((() -> Unit)) -> (() -> Unit))? = null,
    ): PipelineStats {
        val wallStartMs = monotonicMs()
        val state = OfflineEnhanceService.prepareCheckpointState(
            outputDir = outputDir,
            record = record,
            total = total,
        )
        val filesByName = state.filesByName
        val pageMetas = state.pageMetas
        val committedFilesByIdx = java.util.concurrent.ConcurrentHashMap<Int, Pair<UniFile, String>>()
        for (idx in pageMetas.indices) {
            val meta = pageMetas[idx] ?: continue
            val f = filesByName[meta.fileName] ?: continue
            val ext = FileUtils.getExtensionFromFilename(meta.fileName) ?: "webp"
            committedFilesByIdx[idx] = f to ext
        }
        val completedCounter = AtomicInteger(state.initialCompletedCount)
        val thumbClaimed = AtomicBoolean(state.thumbAlreadyWritten)
        var thumbWrittenOnDisk = state.thumbAlreadyWritten
        val metaFlushCounter = AtomicInteger(0)
        val enhancedCounter = AtomicInteger(0)
        val fallbackCounter = AtomicInteger(0)
        val totalNpuMs = AtomicLong(0L)
        val totalEncodeMs = AtomicLong(0L)
        val lastNotifMs = AtomicLong(0L)

        fun emitProgress(completed: Int, force: Boolean) {
            val now = monotonicMs()
            val prev = lastNotifMs.get()
            if (force || completed <= 1 || completed >= total || now - prev >= notificationMinIntervalMs) {
                lastNotifMs.set(now)
                onProgress(completed, total)
            }
        }

        manager.updateRecord(
            record.gid,
            totalPages = total,
            completedPages = completedCounter.get(),
            outputDirUri = outUriStr,
        )
        emitProgress(completedCounter.get(), force = true)

        if (completedCounter.get() >= total) {
            OfflineEnhanceService.writeEnhanceMeta(outputDir, record, pageMetas.filterNotNull())
            metaFlushCounter.incrementAndGet()
            manager.updateRecord(
                record.gid,
                status = OfflineEnhanceStatus.COMPLETED,
                completedPages = completedCounter.get(),
                totalPages = total,
                outputDirUri = outUriStr,
                errorMessage = "",
            )
            return PipelineStats(0, 0, 0, 0, 0, 0, metaFlushCounter.get(), 0, monotonicMs() - wallStartMs, 0L, 0L)
        }

        val offlineStaticCfg = EnhanceConfig(
            enabled = true,
            modelId = record.staticModelId,
            animatedModelId = record.animatedModelId,
            scaleMode = record.scaleMode,
        ).normalized()
        val normStaticFamily = normalizeModelFamily(record.staticModelId)

        val sourcePool = BoundedBitmapPool(maxBytes = SOURCE_POOL_MAX_BYTES, maxEntries = 6)
        val outputPool = BoundedBitmapPool(maxBytes = OUTPUT_POOL_MAX_BYTES, maxEntries = 5)
        val anchorCache = OfflineStaticAnchorCache()
        val anchorTrimRequested = AtomicBoolean(false)
        val unregisterTrimmer = trimCallbackRegistrar?.invoke {
            anchorTrimRequested.set(true)
            outputPool.trim()
            sourcePool.trim()
        }

        val abortSignal = AtomicBoolean(false)
        val fatalError = AtomicReference<Throwable?>(null)
        val prefetchQueue = LinkedBlockingQueue<PrefetchedItem>(PREFETCH_QUEUE_CAPACITY)
        val encodeBudget = ByteBudgetGate(maxBytes = MAX_IN_FLIGHT_ENCODE_BYTES, maxSlots = MAX_IN_FLIGHT_ENCODES)
        val commitQueue = LinkedBlockingQueue<CommitTicket>()
        val commitSignalsByIdx = java.util.concurrent.ConcurrentHashMap<Int, OneShotValue<Pair<UniFile, String>>>()
        val isCancelledOrPaused: () -> Boolean = {
            abortSignal.get() || manager.isPaused(record.gid)
        }

        val encWorkers = resolveEncodeWorkerThreads()
        val encThreadSeq = AtomicInteger(0)
        val encodeExecutor: ExecutorService = Executors.newFixedThreadPool(encWorkers) { r ->
            Thread(
                {
                    applyAdaptiveThreadPriority(isReaderActive())
                    r.run()
                },
                "EhOfflineEnc-${encThreadSeq.incrementAndGet()}",
            ).apply { isDaemon = true }
        }

        // Disk-backed historical anchor loader for gallery-wide K=64 pHash recall (interleaved CG sets)
        val historicalLoader = OfflineStaticAnchorCache.HistoricalPageLoader { entry ->
            val committed = committedFilesByIdx[entry.pageIdx]
                ?: commitSignalsByIdx[entry.pageIdx]?.await(2_000L)
                ?: return@HistoricalPageLoader null
            val (outUniFile, outExt) = committed
            if (!outUniFile.exists()) return@HistoricalPageLoader null
            val srcBmp: Bitmap = try {
                val sf = pageSourceFileAt?.invoke(entry.pageIdx)
                if (sf != null) {
                    try {
                        val opts = BitmapFactory.Options().apply {
                            inPreferredConfig = Bitmap.Config.ARGB_8888
                            inMutable = true
                            inScaled = false
                        }
                        BitmapFactory.decodeFile(sf.file.absolutePath, opts)
                    } finally {
                        sf.cleanupIfOwned()
                    }
                } else {
                    val bytes = pageBytesAt(entry.pageIdx)
                    val opts = BitmapFactory.Options().apply {
                        inPreferredConfig = Bitmap.Config.ARGB_8888
                        inMutable = true
                        inScaled = false
                    }
                    BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)
                }
            } catch (_: Throwable) {
                null
            } ?: return@HistoricalPageLoader null

            val localOutFile = OfflineEnhanceService.resolveLocalFileOrNull(outUniFile)
            val isEhimg = outExt.equals(com.hippo.ehviewer.enhance.NativeEhimgBridge.EXTENSION, ignoreCase = true)
            val encodedBytes: ByteArray? = if (localOutFile == null) {
                try {
                    outUniFile.openInputStream().use { it.readBytes() }
                } catch (_: Throwable) {
                    null
                }
            } else {
                null
            }
            val outBmp: Bitmap? = when {
                isEhimg && localOutFile != null -> com.hippo.ehviewer.enhance.NativeEhimgBridge.decodeFile(localOutFile)
                isEhimg && encodedBytes != null -> com.hippo.ehviewer.enhance.NativeEhimgBridge.decodeBytes(encodedBytes)
                localOutFile != null -> {
                    try {
                        val opts = BitmapFactory.Options().apply {
                            inPreferredConfig = Bitmap.Config.ARGB_8888
                            inMutable = true
                            inScaled = false
                        }
                        BitmapFactory.decodeFile(localOutFile.absolutePath, opts)
                    } catch (_: Throwable) {
                        null
                    }
                }
                encodedBytes != null && encodedBytes.isNotEmpty() -> {
                    try {
                        val opts = BitmapFactory.Options().apply {
                            inPreferredConfig = Bitmap.Config.ARGB_8888
                            inMutable = true
                            inScaled = false
                        }
                        BitmapFactory.decodeByteArray(encodedBytes, 0, encodedBytes.size, opts)
                    } catch (_: Throwable) {
                        null
                    }
                }
                else -> null
            }
            if (outBmp == null) {
                srcBmp.recycle()
                return@HistoricalPageLoader null
            }
            OfflineStaticAnchorCache.LoadedHistoricalPage(
                srcBitmap = srcBmp,
                outBitmap = outBmp,
                encodedBytes = encodedBytes,
                extension = outExt,
            )
        }

        // Stage 1: Prefetch + inBitmap decode worker (adaptive big-core priority + sliding-window anim deferral)
        val prefetchThread = Thread(
            {
                applyAdaptiveThreadPriority(isReaderActive())
                fun offerPrefetchedItem(item: PrefetchedItem): Boolean {
                    var offered = false
                    try {
                        while (!isCancelledOrPaused()) {
                            if (prefetchQueue.offer(item, 100L, TimeUnit.MILLISECONDS)) {
                                offered = true
                                break
                            }
                        }
                    } catch (_: InterruptedException) {
                        Thread.currentThread().interrupt()
                    }
                    if (!offered) {
                        if (item is PrefetchedItem.StaticEnhance) {
                            sourcePool.release(item.srcBitmap)
                        }
                        cleanupPrefetchedItemSource(item)
                    }
                    return offered
                }
                val deferredAnims = ArrayDeque<PrefetchedItem.AnimatedEnhance>()
                var staticSinceLastAnimFlush = 0

                fun flushDeferredAnims(): Boolean {
                    while (deferredAnims.isNotEmpty()) {
                        val anim = deferredAnims.removeFirst()
                        if (!offerPrefetchedItem(anim)) {
                            while (deferredAnims.isNotEmpty()) {
                                cleanupPrefetchedItemSource(deferredAnims.removeFirst())
                            }
                            return false
                        }
                    }
                    staticSinceLastAnimFlush = 0
                    return true
                }

                val decWorkers = resolveDecodeWorkerThreads()
                val decSeq = AtomicInteger(0)
                val decodeExecutor: ExecutorService = Executors.newFixedThreadPool(decWorkers) { r ->
                    Thread(
                        {
                            applyAdaptiveThreadPriority(isReaderActive())
                            r.run()
                        },
                        "EhOfflineDec-${decSeq.incrementAndGet()}",
                    ).apply { isDaemon = true }
                }
                fun releasePrefetchedItem(item: PrefetchedItem?) {
                    if (item == null) return
                    if (item is PrefetchedItem.StaticEnhance) {
                        sourcePool.release(item.srcBitmap)
                    }
                    cleanupPrefetchedItemSource(item)
                }

                // State machine per queued decode task: 0=QUEUED, 1=RUNNING, 2=READY, 3=CANCELLED, 4=CONSUMED
                class PendingDecodeTask(val pageInput: PrefetchedPageInput?) {
                    val state = AtomicInteger(0)
                    val resultSlot = AtomicReference<PrefetchedItem?>(null)
                    lateinit var future: Future<Unit>
                }

                val maxPendingDecodes = (decWorkers + 1).coerceAtLeast(3)
                val pendingDecodes = ArrayDeque<PendingDecodeTask>()
                fun decodeSinglePage(idx: Int, rawName: String, pageInput: PrefetchedPageInput?): PrefetchedItem? {
                    if (isCancelledOrPaused()) {
                        if (pageInput is PrefetchedPageInput.OnDisk) pageInput.sourceFile.cleanupIfOwned()
                        return null
                    }
                    return when (pageInput) {
                        is PrefetchedPageInput.OnDisk -> {
                            val srcFileObj = pageInput.sourceFile
                            val probe = AnimatedImageDetector.inspectAnimatedFile(srcFileObj.file)
                            if (probe != null && probe.animatedGifOrWebp) {
                                PrefetchedItem.AnimatedEnhance(idx, rawName, null, srcFileObj)
                            } else {
                                val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                                BitmapFactory.decodeFile(srcFileObj.file.absolutePath, bounds)
                                val decision = ImageSizeGuard.evaluate(
                                    config = offlineStaticCfg,
                                    width = bounds.outWidth,
                                    height = bounds.outHeight,
                                    animated = false,
                                    wasDownsampled = false,
                                    maxCacheBytes = 0L,
                                )
                                if (decision.allowed && bounds.outWidth > 0 && bounds.outHeight > 0) {
                                    val decoded = decodeArgb8888FromFileWithPool(
                                        srcFile = srcFileObj.file,
                                        width = bounds.outWidth,
                                        height = bounds.outHeight,
                                        sourcePool = sourcePool,
                                    )
                                    if (decoded != null) {
                                        val fused = com.hippo.ehviewer.enhance.NativeTileBridge.probeSourceBitmap(decoded, 4)
                                        val opaque = fused?.opaque ?: com.hippo.ehviewer.enhance.NativeAnimBridge.isBitmapOpaque(decoded)
                                        val mono = fused?.monochrome ?: false
                                        val sig = fused?.signature ?: TemporalFrameAnalyzer.computeSignature(decoded)
                                        val coarse = fused?.coarseLuma4x4 ?: OfflineStaticAnchorCache.computeCoarse4x4Luma(decoded)
                                        PrefetchedItem.StaticEnhance(
                                            idx = idx,
                                            rawName = rawName,
                                            rawBytes = null,
                                            srcFile = srcFileObj,
                                            srcBitmap = decoded,
                                            targetScale = decision.resolvedScale,
                                            knownOpaque = opaque,
                                            knownMonochrome = mono,
                                            signature = sig,
                                            coarseLuma4x4 = coarse,
                                        )
                                    } else {
                                        PrefetchedItem.FallbackOriginal(idx, rawName, null, srcFileObj)
                                    }
                                } else {
                                    PrefetchedItem.FallbackOriginal(idx, rawName, null, srcFileObj)
                                }
                            }
                        }
                        is PrefetchedPageInput.InMemory -> {
                            buildItemFromBytes(idx, rawName, pageInput.bytes, offlineStaticCfg, sourcePool)
                        }
                        null -> {
                            val rawBytes = try {
                                pageBytesAt(idx)
                            } catch (t: Throwable) {
                                EnhanceLog.w("Failed reading page $idx of gid=${record.gid}", t)
                                null
                            }
                            if (rawBytes == null || rawBytes.isEmpty()) {
                                null
                            } else {
                                buildItemFromBytes(idx, rawName, rawBytes, offlineStaticCfg, sourcePool)
                            }
                        }
                    }
                }

                fun emitDecodedItem(builtItem: PrefetchedItem?): Boolean {
                    if (builtItem == null) return true
                    if (builtItem is PrefetchedItem.AnimatedEnhance && builtItem.idx > 0 && staticSinceLastAnimFlush > 0 && deferredAnims.size < 4) {
                        deferredAnims.addLast(builtItem)
                        return true
                    }
                    if (builtItem is PrefetchedItem.StaticEnhance) {
                        staticSinceLastAnimFlush++
                    }
                    if (!offerPrefetchedItem(builtItem)) {
                        return false
                    }
                    if (deferredAnims.isNotEmpty() && staticSinceLastAnimFlush >= DEFERRED_ANIM_WINDOW) {
                        if (!flushDeferredAnims()) return false
                    }
                    return true
                }

                try {
                    for (idx in 0 until total) {
                        if (isCancelledOrPaused()) break
                        if (pageMetas[idx] != null) continue
                        applyAdaptiveThreadPriority(isReaderActive())
                        val rawName = pageNameAt(idx)

                        val pageInput: PrefetchedPageInput? = when {
                            pageInputAt != null -> try {
                                pageInputAt(idx)
                            } catch (t: Throwable) {
                                EnhanceLog.w("Failed staging page input $idx of gid=${record.gid}", t)
                                null
                            }
                            pageSourceFileAt != null -> try {
                                pageSourceFileAt(idx)?.let { PrefetchedPageInput.OnDisk(it) }
                            } catch (t: Throwable) {
                                EnhanceLog.w("Failed staging source file for page $idx of gid=${record.gid}", t)
                                null
                            }
                            else -> null
                        }

                        val task = PendingDecodeTask(pageInput)
                        task.future = decodeExecutor.submit(
                            Callable {
                                if (!task.state.compareAndSet(0, 1)) {
                                    return@Callable Unit
                                }
                                var built: PrefetchedItem? = null
                                try {
                                    built = decodeSinglePage(idx, rawName, pageInput)
                                    task.resultSlot.set(built)
                                    if (task.state.compareAndSet(1, 2)) {
                                        built = null
                                    } else {
                                        val owned = task.resultSlot.getAndSet(null)
                                        releasePrefetchedItem(owned)
                                        if (owned == null && built == null && pageInput is PrefetchedPageInput.OnDisk) {
                                            pageInput.sourceFile.cleanupIfOwned()
                                        }
                                        built = null
                                    }
                                } catch (t: Throwable) {
                                    task.state.set(3)
                                    if (built != null) {
                                        releasePrefetchedItem(built)
                                        built = null
                                    } else if (pageInput is PrefetchedPageInput.OnDisk) {
                                        pageInput.sourceFile.cleanupIfOwned()
                                    }
                                    throw t
                                } finally {
                                    if (built != null) {
                                        releasePrefetchedItem(built)
                                    }
                                }
                                Unit
                            },
                        )
                        pendingDecodes.addLast(task)
                        if (pendingDecodes.size >= maxPendingDecodes) {
                            val oldest = pendingDecodes.first()
                            oldest.future.get()
                            pendingDecodes.removeFirst()
                            val nextItem = if (oldest.state.compareAndSet(2, 4)) oldest.resultSlot.getAndSet(null) else null
                            if (!emitDecodedItem(nextItem)) break
                        }
                    }
                    while (!isCancelledOrPaused() && pendingDecodes.isNotEmpty()) {
                        val oldest = pendingDecodes.first()
                        oldest.future.get()
                        pendingDecodes.removeFirst()
                        val nextItem = if (oldest.state.compareAndSet(2, 4)) oldest.resultSlot.getAndSet(null) else null
                        if (!emitDecodedItem(nextItem)) break
                    }
                    if (!isCancelledOrPaused() && deferredAnims.isNotEmpty()) {
                        flushDeferredAnims()
                    }
                } catch (ie: InterruptedException) {
                    if (!isCancelledOrPaused()) {
                        fatalError.compareAndSet(null, ie)
                        abortSignal.set(true)
                    }
                } catch (t: Throwable) {
                    fatalError.compareAndSet(null, t)
                    abortSignal.set(true)
                } finally {
                    while (pendingDecodes.isNotEmpty()) {
                        val task = pendingDecodes.removeFirst()
                        while (true) {
                            when (task.state.get()) {
                                0 -> {
                                    if (task.state.compareAndSet(0, 3)) {
                                        task.future.cancel(false)
                                        (task.pageInput as? PrefetchedPageInput.OnDisk)?.sourceFile?.cleanupIfOwned()
                                        break
                                    }
                                }
                                1 -> {
                                    if (task.state.compareAndSet(1, 3)) {
                                        task.future.cancel(true)
                                        break
                                    }
                                }
                                2 -> {
                                    if (task.state.compareAndSet(2, 4)) {
                                        releasePrefetchedItem(task.resultSlot.getAndSet(null))
                                        break
                                    }
                                }
                                else -> break
                            }
                        }
                    }
                    decodeExecutor.shutdownNow()
                    try {
                        decodeExecutor.awaitTermination(2_000L, TimeUnit.MILLISECONDS)
                    } catch (_: InterruptedException) {
                        Thread.currentThread().interrupt()
                    }
                    while (deferredAnims.isNotEmpty()) {
                        cleanupPrefetchedItemSource(deferredAnims.removeFirst())
                    }
                    val wasInterrupted = Thread.interrupted()
                    try {
                        while (!prefetchQueue.offer(PrefetchedItem.EndOfStream, 50L, TimeUnit.MILLISECONDS)) {
                            if (isCancelledOrPaused()) {
                                val evicted = prefetchQueue.poll()
                                if (evicted != null) {
                                    if (evicted is PrefetchedItem.StaticEnhance) {
                                        sourcePool.release(evicted.srcBitmap)
                                    }
                                    cleanupPrefetchedItemSource(evicted)
                                }
                                prefetchQueue.offer(PrefetchedItem.EndOfStream)
                                break
                            }
                        }
                    } catch (_: InterruptedException) {
                        val evicted = prefetchQueue.poll()
                        if (evicted != null) {
                            if (evicted is PrefetchedItem.StaticEnhance) {
                                sourcePool.release(evicted.srcBitmap)
                            }
                            cleanupPrefetchedItemSource(evicted)
                        }
                        prefetchQueue.offer(PrefetchedItem.EndOfStream)
                    } finally {
                        if (wasInterrupted) {
                            Thread.currentThread().interrupt()
                        }
                    }
                }
            },
            "EhOfflinePrefetch",
        ).apply {
            isDaemon = true
            start()
        }

        // Stage 3 Commit Coordinator: atomic disk writes + Group-Commit checkpoints
        val commitThread = Thread(
            {
                applyAdaptiveThreadPriority(isReaderActive())
                var unflushedPages = 0
                var firstNewPageFlushed = false
                var lastFlushMs = monotonicMs()

                fun flushCheckpointNow() {
                    val metasSnapshot = pageMetas.filterNotNull()
                    if (metasSnapshot.isNotEmpty()) {
                        OfflineEnhanceService.writeEnhanceMeta(outputDir, record, metasSnapshot)
                        metaFlushCounter.incrementAndGet()
                    }
                    manager.updateRecord(
                        record.gid,
                        completedPages = completedCounter.get(),
                        totalPages = total,
                        outputDirUri = outUriStr,
                    )
                    unflushedPages = 0
                    lastFlushMs = monotonicMs()
                }

                try {
                    while (true) {
                        val ticket = commitQueue.take()
                        val fut = ticket.future
                        if (ticket === CommitTicket.END || ticket.idx < 0 || fut == null) {
                            break
                        }
                        applyAdaptiveThreadPriority(isReaderActive())
                        val artifact = try {
                            fut.get()
                        } finally {
                            encodeBudget.release(ticket.budgetBytes)
                        }

                        if (artifact is EncodedArtifact.Cancelled || isCancelledOrPaused()) {
                            cleanupAbortedArtifact(artifact)
                            abortSignal.set(true)
                            continue
                        }

                        val idx = ticket.idx
                        val outName: String
                        val outExt: String
                        val meta: PageEnhanceMeta
                        val thumbBytes: ByteArray?
                        when (artifact) {
                            is EncodedArtifact.Enhanced -> {
                                outExt = artifact.extension
                                outName = String.format(Locale.US, "%08d.%s", idx + 1, outExt)
                                meta = PageEnhanceMeta(outName, artifact.modelId, artifact.scale, true)
                                thumbBytes = artifact.thumbBytes
                                enhancedCounter.incrementAndGet()
                            }

                            is EncodedArtifact.EnhancedFile -> {
                                outExt = artifact.extension
                                outName = String.format(Locale.US, "%08d.%s", idx + 1, outExt)
                                meta = PageEnhanceMeta(outName, artifact.modelId, artifact.scale, true)
                                thumbBytes = artifact.thumbBytes
                                enhancedCounter.incrementAndGet()
                            }

                            is EncodedArtifact.FallbackOriginal -> {
                                val ext = FileUtils.getExtensionFromFilename(artifact.rawName)?.takeIf {
                                    StringUtils.endsWith(".$it".lowercase(Locale.US), GalleryProvider2.SUPPORT_IMAGE_EXTENSIONS)
                                } ?: "bin"
                                outExt = ext
                                outName = String.format(Locale.US, "%08d.%s", idx + 1, ext)
                                meta = PageEnhanceMeta(outName, "", 1, false)
                                thumbBytes = artifact.thumbBytes
                                fallbackCounter.incrementAndGet()
                            }

                            EncodedArtifact.Cancelled -> continue
                        }

                        val slotPrefix = String.format(Locale.US, "%08d.", idx + 1)
                        val staleSiblings = filesByName.keys.filter { it.startsWith(slotPrefix) && it != outName }
                        for (stale in staleSiblings) {
                            filesByName.remove(stale)?.delete()
                        }

                        val writtenFile: UniFile = when (artifact) {
                            is EncodedArtifact.Enhanced ->
                                OfflineEnhanceService.writeUniFileBytesAtomic(outputDir, outName, artifact.webpBytes)

                            is EncodedArtifact.EnhancedFile ->
                                OfflineEnhanceService.writeUniFileFromTempAtomic(
                                    outputDir,
                                    outName,
                                    artifact.tempWebpFile,
                                    deleteSource = true,
                                )

                            is EncodedArtifact.FallbackOriginal -> {
                                val sf = artifact.srcFile
                                if (sf != null) {
                                    try {
                                        OfflineEnhanceService.writeUniFileFromTempAtomic(
                                            outputDir,
                                            outName,
                                            sf.file,
                                            deleteSource = sf.deleteOnDone,
                                        )
                                    } finally {
                                        sf.cleanupIfOwned()
                                    }
                                } else {
                                    OfflineEnhanceService.writeUniFileBytesAtomic(
                                        outputDir,
                                        outName,
                                        artifact.rawBytes ?: ByteArray(0),
                                    )
                                }
                            }

                            EncodedArtifact.Cancelled -> continue
                        }
                        filesByName[outName] = writtenFile
                        if (meta.enhanced) {
                            val pair = writtenFile to outExt
                            committedFilesByIdx[idx] = pair
                            commitSignalsByIdx[idx]?.complete(pair)
                        } else {
                            commitSignalsByIdx[idx]?.complete(null)
                        }
                        if (!thumbWrittenOnDisk && thumbBytes != null && thumbBytes.isNotEmpty()) {
                            filesByName[".thumb"] = OfflineEnhanceService.writeUniFileBytesAtomic(outputDir, ".thumb", thumbBytes)
                            thumbWrittenOnDisk = true
                        }

                        pageMetas[idx] = meta
                        val doneNow = completedCounter.incrementAndGet()
                        unflushedPages++

                        val now = monotonicMs()
                        val shouldFlush = !firstNewPageFlushed ||
                            doneNow == 1 ||
                            doneNow >= total ||
                            unflushedPages >= groupCommitMaxPages ||
                            now - lastFlushMs >= groupCommitMaxIntervalMs ||
                            manager.isPaused(record.gid)

                        if (shouldFlush) {
                            firstNewPageFlushed = true
                            flushCheckpointNow()
                        }
                        emitProgress(doneNow, force = doneNow == 1 || doneNow >= total)
                    }

                    if (unflushedPages > 0) {
                        flushCheckpointNow()
                    }
                } catch (t: Throwable) {
                    fatalError.compareAndSet(null, t)
                    abortSignal.set(true)
                    try {
                        OfflineEnhanceService.flushEnhanceMetaIfAny(outputDir, record, pageMetas)
                    } catch (_: Throwable) {
                    }
                } finally {
                    for (sig in commitSignalsByIdx.values) {
                        sig.complete(null)
                    }
                }
            },
            "EhOfflineCommit",
        ).apply {
            isDaemon = true
            start()
        }

        // Stage 2: 100%-saturated NPU inference driver on the caller worker thread
        try {
            while (!isCancelledOrPaused()) {
                if (anchorTrimRequested.getAndSet(false)) {
                    anchorCache.trim()
                    outputPool.trim()
                    sourcePool.trim()
                }
                val item = prefetchQueue.poll(100L, TimeUnit.MILLISECONDS) ?: continue
                when (item) {
                    is PrefetchedItem.StaticEnhance -> {
                        val srcBmp = item.srcBitmap
                        val needThumb = thumbClaimed.compareAndSet(false, true)
                        var handedSrcToPool = false
                        var handedSrcFileToTicket = false
                        try {
                            val tileGeo = tileGeometryHook.resolve(record.staticModelId, item.targetScale)
                                ?: TileGeometry(256, 16, 16 * item.targetScale, item.targetScale)
                            val preSig = item.signature
                            val preCoarse = item.coarseLuma4x4 ?: OfflineStaticAnchorCache.computeCoarse4x4Luma(srcBmp)
                            val lookup = anchorCache.lookup(
                                srcBitmap = srcBmp,
                                targetScale = item.targetScale,
                                modelFamilyId = normStaticFamily,
                                tileGeo = tileGeo,
                                historicalLoader = historicalLoader,
                                precomputedSig = preSig,
                                precomputedCoarse = preCoarse,
                            )
                            if (lookup is OfflineStaticAnchorCache.LookupOutcome.ExactDuplicate) {
                                val thumbSnap = if (needThumb) {
                                    OfflineEnhanceService.encodeThumbFromBitmap(lookup.outBitmapSnapshot)
                                        ?: encodeSourceThumb(item.rawBytes, item.srcFile?.file)
                                } else {
                                    null
                                }
                                sourcePool.release(srcBmp)
                                handedSrcToPool = true

                                val reservedDup = encodeBudget.acquire(4L * 1024L * 1024L, isCancelledOrPaused)
                                if (reservedDup > 0L) {
                                    handedSrcFileToTicket = true
                                    val srcFileRef = item.srcFile
                                    val rawBytesRef = item.rawBytes
                                    val rawNameRef = item.rawName
                                    val fut = encodeExecutor.submit(
                                        Callable {
                                            applyAdaptiveThreadPriority(isReaderActive())
                                            if (isCancelledOrPaused()) {
                                                srcFileRef?.cleanupIfOwned()
                                                return@Callable EncodedArtifact.Cancelled
                                            }
                                            val reused = lookup.encodeResult.await()
                                            val reusedBytes: ByteArray? = when {
                                                reused == null -> null
                                                reused.bytes.isNotEmpty() -> reused.bytes
                                                reused.sourcePageIdx >= 0 -> {
                                                    val committed = committedFilesByIdx[reused.sourcePageIdx]
                                                        ?: commitSignalsByIdx[reused.sourcePageIdx]?.await(5_000L)
                                                    committed?.first?.let { uf ->
                                                        try {
                                                            uf.openInputStream().use { it.readBytes() }
                                                        } catch (_: Throwable) {
                                                            null
                                                        }
                                                    }
                                                }
                                                else -> null
                                            }
                                            if (reused != null && reusedBytes != null && reusedBytes.isNotEmpty()) {
                                                srcFileRef?.cleanupIfOwned()
                                                EncodedArtifact.Enhanced(
                                                    idx = item.idx,
                                                    webpBytes = reusedBytes,
                                                    modelId = lookup.modelId,
                                                    scale = lookup.scale,
                                                    thumbBytes = thumbSnap,
                                                    extension = reused.extension,
                                                )
                                            } else {
                                                EncodedArtifact.FallbackOriginal(
                                                    idx = item.idx,
                                                    rawName = rawNameRef,
                                                    rawBytes = rawBytesRef,
                                                    srcFile = srcFileRef,
                                                    thumbBytes = thumbSnap,
                                                )
                                            }
                                        },
                                    )
                                    commitSignalsByIdx.putIfAbsent(item.idx, OneShotValue())
                                    commitQueue.put(CommitTicket(item.idx, fut, reservedDup))
                                } else {
                                    if (needThumb) thumbClaimed.set(false)
                                }
                                continue
                            }

                            // Acquire byte-budgeted in-flight encode quota BEFORE allocating dstBmp so
                            // multiple large (8-16 MP) outputs encode genuinely in parallel while capping peak RAM.
                            val outW = srcBmp.width * item.targetScale
                            val outH = srcBmp.height * item.targetScale
                            val estOutBytes = outW.toLong() * outH.toLong() * 4L
                            val reservedBytes = encodeBudget.acquire(estOutBytes, isCancelledOrPaused)
                            if (reservedBytes <= 0L) {
                                if (needThumb) thumbClaimed.set(false)
                                abortSignal.set(true)
                                break
                            }
                            var budgetHeld = true
                            try {
                                val dstBmp = try {
                                    outputPool.acquire(outW, outH)
                                } catch (oom: OutOfMemoryError) {
                                    EnhanceLog.w("OOM acquiring ${outW}x$outH output bitmap; trimming offline pools", oom)
                                    anchorCache.trim()
                                    outputPool.trim()
                                    sourcePool.trim()
                                    try {
                                        outputPool.acquire(outW, outH)
                                    } catch (oom2: OutOfMemoryError) {
                                        EnhanceLog.e("Persistent OOM acquiring ${outW}x$outH output bitmap; falling back to original", oom2)
                                        null
                                    }
                                }
                                if (dstBmp == null) {
                                    encodeBudget.release(reservedBytes)
                                    budgetHeld = false
                                    sourcePool.release(srcBmp)
                                    handedSrcToPool = true
                                    handedSrcFileToTicket = true
                                    enqueueFallbackTicket(
                                        idx = item.idx,
                                        rawName = item.rawName,
                                        rawBytes = item.rawBytes,
                                        srcFile = item.srcFile,
                                        needThumb = needThumb,
                                        encodeBudget = encodeBudget,
                                        encodeExecutor = encodeExecutor,
                                        commitQueue = commitQueue,
                                        isCancelledOrPaused = isCancelledOrPaused,
                                    )
                                    continue
                                }

                                var handedDstToEncoder = false
                                try {
                                    val execFramePlan = when (lookup) {
                                        is OfflineStaticAnchorCache.LookupOutcome.IncrementalDiff -> {
                                            TemporalFrameAnalyzer.copyOrShiftBitmap(lookup.refOut, dstBmp, 0, 0)
                                            lookup.plan
                                        }

                                        else -> FrameExecutionPlan.FullKeyframe()
                                    }

                                    val npuT0 = monotonicMs()
                                    val outcome = staticUpscaleHook.upscaleInto(
                                        srcBitmap = srcBmp,
                                        dstBitmap = dstBmp,
                                        plan = execFramePlan,
                                        modelId = record.staticModelId,
                                        targetScale = item.targetScale,
                                        isCancelled = isCancelledOrPaused,
                                    )
                                    totalNpuMs.addAndGet((monotonicMs() - npuT0).coerceAtLeast(0L))

                                    if (outcome is UpscaleOutcome.Cancelled || isCancelledOrPaused()) {
                                        if (needThumb) thumbClaimed.set(false)
                                        abortSignal.set(true)
                                        break
                                    }

                                    if (outcome is UpscaleOutcome.Success) {
                                        val outRef = RefCountedBitmap(dstBmp) { outputPool.release(it) }
                                        val (anchorEncodeFuture, anchorTookSrc) = anchorCache.recordCompletedPageZeroCopy(
                                            srcBitmap = srcBmp,
                                            outRef = outRef,
                                            scale = outcome.scale,
                                            modelId = outcome.modelId,
                                            lookup = lookup,
                                            pageIdx = item.idx,
                                            precomputedSig = preSig,
                                            precomputedCoarse = preCoarse,
                                            srcReleaser = { sourcePool.release(it) },
                                        )
                                        if (!anchorTookSrc) {
                                            sourcePool.release(srcBmp)
                                        }
                                        handedSrcToPool = true

                                        handedDstToEncoder = true
                                        handedSrcFileToTicket = true
                                        budgetHeld = false
                                        val rawBytesRef = item.rawBytes
                                        val srcFileRef = item.srcFile
                                        val rawNameRef = item.rawName
                                        val pageIdx = item.idx
                                        val knownOpaque = item.knownOpaque
                                        val knownMono = item.knownMonochrome
                                        val localOutDirForDirect = OfflineEnhanceService.resolveLocalFileOrNull(outputDir)
                                        val fut = encodeExecutor.submit(
                                            Callable {
                                                applyAdaptiveThreadPriority(isReaderActive())
                                                try {
                                                    if (isCancelledOrPaused()) {
                                                        srcFileRef?.cleanupIfOwned()
                                                        anchorEncodeFuture?.complete(null)
                                                        return@Callable EncodedArtifact.Cancelled
                                                    }
                                                    val encT0 = monotonicMs()
                                                    // Zero-Java-heap direct-to-file fast path (Wave 5 EHIMG1-LZ4)
                                                    var directTempFile: File? = null
                                                    var directExt: String? = null
                                                    if (staticImageFileEncodeHook != null &&
                                                        localOutDirForDirect != null &&
                                                        (localOutDirForDirect.isDirectory || localOutDirForDirect.mkdirs())
                                                    ) {
                                                        val tmp = File(
                                                            localOutDirForDirect,
                                                            String.format(Locale.US, ".ehimg_%08d.tmp", pageIdx + 1),
                                                        )
                                                        val ext = try {
                                                            staticImageFileEncodeHook.encodeToFile(
                                                                dstBmp, tmp, knownOpaque, knownMono,
                                                            )
                                                        } catch (_: Throwable) {
                                                            null
                                                        }
                                                        if (ext != null && tmp.isFile && tmp.length() > 0L) {
                                                            directTempFile = tmp
                                                            directExt = ext
                                                        } else {
                                                            tmp.delete()
                                                        }
                                                    }

                                                    if (directTempFile != null && directExt != null) {
                                                        totalEncodeMs.addAndGet((monotonicMs() - encT0).coerceAtLeast(0L))
                                                        anchorEncodeFuture?.complete(
                                                            EncodedStaticImage(ByteArray(0), directExt, sourcePageIdx = pageIdx),
                                                        )
                                                        val thumb = if (needThumb) {
                                                            OfflineEnhanceService.encodeThumbFromBitmap(dstBmp)
                                                                ?: encodeSourceThumb(rawBytesRef, srcFileRef?.file)
                                                        } else {
                                                            null
                                                        }
                                                        srcFileRef?.cleanupIfOwned()
                                                        return@Callable EncodedArtifact.EnhancedFile(
                                                            idx = pageIdx,
                                                            tempWebpFile = directTempFile,
                                                            modelId = outcome.modelId,
                                                            scale = outcome.scale,
                                                            thumbBytes = thumb,
                                                            extension = directExt,
                                                        )
                                                    }

                                                    val encoded: EncodedStaticImage? = try {
                                                        if (staticImageEncodeHook != null) {
                                                            staticImageEncodeHook.encode(dstBmp, knownOpaque, knownMono)
                                                        } else {
                                                            webpEncodeHook.encode(
                                                                dstBmp,
                                                                StaticWebpFastEncoder.DEFAULT_TURBO_WEBP_QUALITY,
                                                            )?.let { EncodedStaticImage(it, "webp") }
                                                        }
                                                    } catch (oom: OutOfMemoryError) {
                                                        EnhanceLog.w("OOM encoding static output for page $pageIdx; falling back to original", oom)
                                                        anchorTrimRequested.set(true)
                                                        outputPool.trim()
                                                        sourcePool.trim()
                                                        null
                                                    }
                                                    totalEncodeMs.addAndGet((monotonicMs() - encT0).coerceAtLeast(0L))
                                                    if (encoded != null && encoded.bytes.isNotEmpty()) {
                                                        anchorEncodeFuture?.complete(encoded)
                                                        val thumb = if (needThumb) {
                                                            OfflineEnhanceService.encodeThumbFromBitmap(dstBmp)
                                                                ?: encodeSourceThumb(rawBytesRef, srcFileRef?.file)
                                                        } else {
                                                            null
                                                        }
                                                        srcFileRef?.cleanupIfOwned()
                                                        EncodedArtifact.Enhanced(
                                                            idx = pageIdx,
                                                            webpBytes = encoded.bytes,
                                                            modelId = outcome.modelId,
                                                            scale = outcome.scale,
                                                            thumbBytes = thumb,
                                                            extension = encoded.extension,
                                                        )
                                                    } else {
                                                        anchorEncodeFuture?.complete(null)
                                                        val thumb = if (needThumb) {
                                                            encodeSourceThumb(rawBytesRef, srcFileRef?.file)
                                                        } else {
                                                            null
                                                        }
                                                        EncodedArtifact.FallbackOriginal(
                                                            idx = pageIdx,
                                                            rawName = rawNameRef,
                                                            rawBytes = rawBytesRef,
                                                            srcFile = srcFileRef,
                                                            thumbBytes = thumb,
                                                        )
                                                    }
                                                } catch (t: Throwable) {
                                                    srcFileRef?.cleanupIfOwned()
                                                    anchorEncodeFuture?.complete(null)
                                                    throw t
                                                } finally {
                                                    outRef.release()
                                                }
                                            },
                                        )
                                        commitSignalsByIdx.putIfAbsent(pageIdx, OneShotValue())
                                        commitQueue.put(CommitTicket(pageIdx, fut, reservedBytes))
                                    } else {
                                        encodeBudget.release(reservedBytes)
                                        budgetHeld = false
                                        sourcePool.release(srcBmp)
                                        handedSrcToPool = true
                                        handedSrcFileToTicket = true
                                        enqueueFallbackTicket(
                                            idx = item.idx,
                                            rawName = item.rawName,
                                            rawBytes = item.rawBytes,
                                            srcFile = item.srcFile,
                                            needThumb = needThumb,
                                            encodeBudget = encodeBudget,
                                            encodeExecutor = encodeExecutor,
                                            commitQueue = commitQueue,
                                            isCancelledOrPaused = isCancelledOrPaused,
                                        )
                                    }
                                } finally {
                                    if (!handedDstToEncoder) {
                                        outputPool.release(dstBmp)
                                    }
                                }
                            } finally {
                                if (budgetHeld) {
                                    encodeBudget.release(reservedBytes)
                                }
                            }
                        } finally {
                            if (!handedSrcToPool) {
                                sourcePool.release(srcBmp)
                            }
                            if (!handedSrcFileToTicket) {
                                item.srcFile?.cleanupIfOwned()
                            }
                        }
                    }

                    is PrefetchedItem.AnimatedEnhance -> {
                        val needThumb = thumbClaimed.compareAndSet(false, true)
                        var handedSrcFileToTicket = false
                        try {
                            if (!encodeBudget.drainAll(isCancelledOrPaused)) {
                                if (needThumb) thumbClaimed.set(false)
                                abortSignal.set(true)
                                break
                            }
                            // All static in-flight encodes are drained; release static Bitmap caches
                            // before animated SR allocates ReferenceFrameRing + MediaCodec/EGL textures.
                            anchorCache.trim()
                            outputPool.trim()
                            sourcePool.trim()

                            val animBudget = encodeBudget.acquire(4L * 1024L * 1024L, isCancelledOrPaused)
                            if (animBudget <= 0L) {
                                if (needThumb) thumbClaimed.set(false)
                                abortSignal.set(true)
                                break
                            }
                            var retainedCommitBudget = true
                            try {
                                val thumbSnap = if (needThumb) {
                                    encodeSourceThumb(item.rawBytes, item.srcFile?.file)
                                } else {
                                    null
                                }
                                val outTempFile = tempOutputFileFactory?.invoke(item.idx)
                                    ?: OfflineEnhanceService.resolveLocalFileOrNull(outputDir)?.let { dir ->
                                        dir.mkdirs()
                                        File(dir, String.format(Locale.US, ".anim_%08d.mp4.tmp", item.idx + 1))
                                    }

                                val animT0 = monotonicMs()
                                val animOutcome: AnimatedUpscaleOutcome = if (animatedFileUpscaleHook != null && outTempFile != null) {
                                    animatedFileUpscaleHook.upscaleAnimatedToFile(
                                        outputFile = outTempFile,
                                        rawBytes = item.rawBytes,
                                        sourceFile = item.srcFile?.file,
                                        animModelId = record.animatedModelId,
                                        scaleMode = record.scaleMode,
                                        isCancelled = isCancelledOrPaused,
                                    )
                                } else {
                                    val bytesForHook = item.rawBytes ?: item.srcFile?.file?.readBytes() ?: ByteArray(0)
                                    animatedUpscaleHook.upscaleAnimated(
                                        rawBytes = bytesForHook,
                                        animModelId = record.animatedModelId,
                                        scaleMode = record.scaleMode,
                                        isCancelled = isCancelledOrPaused,
                                    )
                                }
                                totalNpuMs.addAndGet((monotonicMs() - animT0).coerceAtLeast(0L))

                                if (animOutcome is AnimatedUpscaleOutcome.Cancelled || isCancelledOrPaused()) {
                                    if (outTempFile != null && outTempFile.exists()) outTempFile.delete()
                                    if (needThumb) thumbClaimed.set(false)
                                    abortSignal.set(true)
                                    break
                                }

                                if (animOutcome is AnimatedUpscaleOutcome.Success) {
                                    item.srcFile?.cleanupIfOwned()
                                    handedSrcFileToTicket = true
                                    val pageIdx = item.idx
                                    val writtenTemp = animOutcome.outputFile
                                    val artifact: EncodedArtifact = if (writtenTemp != null && writtenTemp.isFile && writtenTemp.length() > 0L) {
                                        EncodedArtifact.EnhancedFile(
                                            idx = pageIdx,
                                            tempWebpFile = writtenTemp,
                                            modelId = animOutcome.modelId,
                                            scale = animOutcome.scale,
                                            thumbBytes = thumbSnap,
                                            extension = "mp4",
                                        )
                                    } else {
                                        val isMp4 = AnimatedImageDetector.isMp4Video(animOutcome.encodedBytes)
                                        EncodedArtifact.Enhanced(
                                            idx = pageIdx,
                                            webpBytes = animOutcome.encodedBytes,
                                            modelId = animOutcome.modelId,
                                            scale = animOutcome.scale,
                                            thumbBytes = thumbSnap,
                                            extension = if (isMp4) "mp4" else "webp",
                                        )
                                    }
                                    retainedCommitBudget = false
                                    val fut = encodeExecutor.submit(Callable<EncodedArtifact> { artifact })
                                    commitQueue.put(CommitTicket(pageIdx, fut, animBudget))
                                } else {
                                    if (outTempFile != null && outTempFile.exists()) outTempFile.delete()
                                    encodeBudget.release(animBudget)
                                    retainedCommitBudget = false
                                    handedSrcFileToTicket = true
                                    enqueueFallbackTicket(
                                        idx = item.idx,
                                        rawName = item.rawName,
                                        rawBytes = item.rawBytes,
                                        srcFile = item.srcFile,
                                        needThumb = needThumb,
                                        encodeBudget = encodeBudget,
                                        encodeExecutor = encodeExecutor,
                                        commitQueue = commitQueue,
                                        isCancelledOrPaused = isCancelledOrPaused,
                                    )
                                }
                            } finally {
                                if (retainedCommitBudget) {
                                    encodeBudget.release(animBudget)
                                }
                            }
                        } finally {
                            if (!handedSrcFileToTicket) {
                                item.srcFile?.cleanupIfOwned()
                            }
                        }
                    }

                    is PrefetchedItem.FallbackOriginal -> {
                        val needThumb = thumbClaimed.compareAndSet(false, true)
                        enqueueFallbackTicket(
                            idx = item.idx,
                            rawName = item.rawName,
                            rawBytes = item.rawBytes,
                            srcFile = item.srcFile,
                            needThumb = needThumb,
                            encodeBudget = encodeBudget,
                            encodeExecutor = encodeExecutor,
                            commitQueue = commitQueue,
                            isCancelledOrPaused = isCancelledOrPaused,
                        )
                    }

                    PrefetchedItem.EndOfStream -> break
                }
            }
        } catch (t: Throwable) {
            fatalError.compareAndSet(null, t)
            abortSignal.set(true)
        } finally {
            unregisterTrimmer?.invoke()
            while (true) {
                val leftover = prefetchQueue.poll() ?: break
                if (leftover is PrefetchedItem.StaticEnhance) {
                    sourcePool.release(leftover.srcBitmap)
                }
                cleanupPrefetchedItemSource(leftover)
                if (leftover === PrefetchedItem.EndOfStream) break
            }
            commitQueue.put(CommitTicket.END)
            if (abortSignal.get()) {
                prefetchThread.interrupt()
            }
            prefetchThread.join(5_000L)
            commitThread.join(15_000L)
            encodeExecutor.shutdown()
            try {
                if (!encodeExecutor.awaitTermination(5_000L, TimeUnit.MILLISECONDS)) {
                    encodeExecutor.shutdownNow()
                }
            } catch (_: InterruptedException) {
                encodeExecutor.shutdownNow()
                Thread.currentThread().interrupt()
            }
        }
        val wallMs = (monotonicMs() - wallStartMs).coerceAtLeast(0L)
        val stats = PipelineStats(
            enhancedPages = enhancedCounter.get(),
            duplicateHits = anchorCache.duplicateHitCount.get(),
            cgDiffHits = anchorCache.cgDiffHitCount.get(),
            fallbackPages = fallbackCounter.get(),
            outputPoolAllocations = outputPool.allocationCount(),
            outputPoolHits = outputPool.hitCount(),
            metaFlushCount = metaFlushCounter.get(),
            diskRecallHits = anchorCache.diskRecallHitCount.get(),
            wallMs = wallMs,
            npuMs = totalNpuMs.get(),
            encodeMs = totalEncodeMs.get(),
        )

        anchorCache.close()
        outputPool.close()
        sourcePool.close()

        val err = fatalError.get()
        if (err != null) {
            EnhanceLog.e("OfflineTurboPipeline failed for gid=${record.gid}", err)
            try {
                OfflineEnhanceService.flushEnhanceMetaIfAny(outputDir, record, pageMetas)
            } catch (_: Throwable) {
            }
            manager.updateRecord(
                record.gid,
                status = OfflineEnhanceStatus.FAILED,
                completedPages = completedCounter.get(),
                totalPages = total,
                outputDirUri = outUriStr,
                errorMessage = err.message ?: err.javaClass.simpleName,
            )
            return stats
        }

        val finalCompleted = completedCounter.get()
        if (manager.isPaused(record.gid) && finalCompleted < total) {
            OfflineEnhanceService.flushEnhanceMetaIfAny(outputDir, record, pageMetas)
            manager.updateRecord(
                record.gid,
                status = OfflineEnhanceStatus.PAUSED,
                completedPages = finalCompleted,
                totalPages = total,
                outputDirUri = outUriStr,
            )
            return stats
        }

        OfflineEnhanceService.writeEnhanceMeta(outputDir, record, pageMetas.filterNotNull())
        manager.updateRecord(
            record.gid,
            status = OfflineEnhanceStatus.COMPLETED,
            completedPages = finalCompleted,
            totalPages = total,
            outputDirUri = outUriStr,
            errorMessage = "",
        )
        EnhanceLog.i(
            "OfflineTurboPipeline completed gid=${record.gid}: pages=$finalCompleted/$total, " +
                "wallMs=${stats.wallMs}, npuMs=${stats.npuMs}, encodeMs=${stats.encodeMs}, " +
                "enhanced=${stats.enhancedPages}, dupHits=${stats.duplicateHits}, cgDiffHits=${stats.cgDiffHits}, " +
                "diskRecallHits=${stats.diskRecallHits}, poolAllocs=${stats.outputPoolAllocations}, " +
                "poolHits=${stats.outputPoolHits}, metaFlushes=${stats.metaFlushCount}, encThreads=$encWorkers",
        )
        return stats
    }

    private fun cleanupPrefetchedItemSource(item: PrefetchedItem) {
        when (item) {
            is PrefetchedItem.StaticEnhance -> item.srcFile?.cleanupIfOwned()
            is PrefetchedItem.AnimatedEnhance -> item.srcFile?.cleanupIfOwned()
            is PrefetchedItem.FallbackOriginal -> item.srcFile?.cleanupIfOwned()
            PrefetchedItem.EndOfStream -> Unit
        }
    }

    private fun cleanupAbortedArtifact(artifact: EncodedArtifact) {
        when (artifact) {
            is EncodedArtifact.EnhancedFile -> {
                if (artifact.tempWebpFile.exists()) {
                    try {
                        artifact.tempWebpFile.delete()
                    } catch (_: Throwable) {
                    }
                }
            }
            is EncodedArtifact.FallbackOriginal -> artifact.srcFile?.cleanupIfOwned()
            else -> Unit
        }
    }

    private fun encodeSourceThumb(rawBytes: ByteArray?, srcFile: File?): ByteArray? {
        if (rawBytes != null && rawBytes.isNotEmpty()) {
            return OfflineEnhanceService.encodeThumbFromBytes(rawBytes)
        }
        if (srcFile != null && srcFile.isFile) {
            return OfflineEnhanceService.encodeThumbFromFile(srcFile)
        }
        return null
    }

    private fun buildItemFromBytes(
        idx: Int,
        rawName: String,
        rawBytes: ByteArray,
        offlineStaticCfg: EnhanceConfig,
        sourcePool: BoundedBitmapPool,
    ): PrefetchedItem {
        if (AnimatedImageDetector.isAnimatedGifOrWebp(rawBytes)) {
            return PrefetchedItem.AnimatedEnhance(idx, rawName, rawBytes, null)
        }
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, bounds)
        val decision = ImageSizeGuard.evaluate(
            config = offlineStaticCfg,
            width = bounds.outWidth,
            height = bounds.outHeight,
            animated = false,
            wasDownsampled = false,
            maxCacheBytes = 0L,
        )
        if (decision.allowed && bounds.outWidth > 0 && bounds.outHeight > 0) {
            val decoded = decodeArgb8888WithPool(
                rawBytes = rawBytes,
                width = bounds.outWidth,
                height = bounds.outHeight,
                sourcePool = sourcePool,
            )
            if (decoded != null) {
                val fused = com.hippo.ehviewer.enhance.NativeTileBridge.probeSourceBitmap(decoded, 4)
                val opaque = fused?.opaque ?: com.hippo.ehviewer.enhance.NativeAnimBridge.isBitmapOpaque(decoded)
                val mono = fused?.monochrome ?: false
                val sig = fused?.signature ?: TemporalFrameAnalyzer.computeSignature(decoded)
                val coarse = fused?.coarseLuma4x4 ?: OfflineStaticAnchorCache.computeCoarse4x4Luma(decoded)
                return PrefetchedItem.StaticEnhance(
                    idx = idx,
                    rawName = rawName,
                    rawBytes = rawBytes,
                    srcFile = null,
                    srcBitmap = decoded,
                    targetScale = decision.resolvedScale,
                    knownOpaque = opaque,
                    knownMonochrome = mono,
                    signature = sig,
                    coarseLuma4x4 = coarse,
                )
            }
        }
        return PrefetchedItem.FallbackOriginal(idx, rawName, rawBytes, null)
    }

    private fun enqueueFallbackTicket(
        idx: Int,
        rawName: String,
        rawBytes: ByteArray?,
        srcFile: PrefetchedSourceFile?,
        needThumb: Boolean,
        encodeBudget: ByteBudgetGate,
        encodeExecutor: ExecutorService,
        commitQueue: LinkedBlockingQueue<CommitTicket>,
        isCancelledOrPaused: () -> Boolean,
    ) {
        val reserved = encodeBudget.acquire(4L * 1024L * 1024L, isCancelledOrPaused)
        if (reserved <= 0L) {
            srcFile?.cleanupIfOwned()
            return
        }
        val fut = encodeExecutor.submit(
            Callable<EncodedArtifact> {
                if (isCancelledOrPaused()) {
                    srcFile?.cleanupIfOwned()
                    return@Callable EncodedArtifact.Cancelled
                }
                val thumb = if (needThumb) {
                    encodeSourceThumb(rawBytes, srcFile?.file)
                } else {
                    null
                }
                EncodedArtifact.FallbackOriginal(
                    idx = idx,
                    rawName = rawName,
                    rawBytes = rawBytes,
                    srcFile = srcFile,
                    thumbBytes = thumb,
                )
            },
        )
        commitQueue.put(CommitTicket(idx, fut, reserved))
    }
    private fun decodeArgb8888FromFileWithPool(
        srcFile: File,
        width: Int,
        height: Int,
        sourcePool: BoundedBitmapPool,
    ): Bitmap? {
        val reused = sourcePool.reuseExactOrNull(width, height)
        if (reused != null) {
            try {
                val opts = BitmapFactory.Options().apply {
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                    inMutable = true
                    inScaled = false
                    inBitmap = reused
                }
                val decoded = BitmapFactory.decodeFile(srcFile.absolutePath, opts)
                if (decoded != null && decoded.config == Bitmap.Config.ARGB_8888) {
                    if (decoded !== reused) {
                        reused.recycle()
                    }
                    return decoded
                }
                if (decoded != null && decoded !== reused) {
                    decoded.recycle()
                }
            } catch (_: Throwable) {
            }
            if (!reused.isRecycled) {
                reused.recycle()
            }
        }
        val freshOpts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inMutable = true
            inScaled = false
        }
        val decoded = try {
            BitmapFactory.decodeFile(srcFile.absolutePath, freshOpts)
        } catch (_: OutOfMemoryError) {
            null
        } ?: return null
        return if (decoded.config == Bitmap.Config.ARGB_8888 && decoded.isMutable) {
            decoded
        } else {
            try {
                decoded.copy(Bitmap.Config.ARGB_8888, true).also {
                    if (it !== decoded && !decoded.isRecycled) {
                        decoded.recycle()
                    }
                }
            } catch (_: OutOfMemoryError) {
                if (!decoded.isRecycled) decoded.recycle()
                null
            }
        }
    }

    private fun decodeArgb8888WithPool(
        rawBytes: ByteArray,
        width: Int,
        height: Int,
        sourcePool: BoundedBitmapPool,
    ): Bitmap? {
        val reused = sourcePool.reuseExactOrNull(width, height)
        if (reused != null) {
            try {
                val opts = BitmapFactory.Options().apply {
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                    inMutable = true
                    inScaled = false
                    inBitmap = reused
                }
                val decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, opts)
                if (decoded != null && decoded.config == Bitmap.Config.ARGB_8888) {
                    if (decoded !== reused) {
                        reused.recycle()
                    }
                    return decoded
                }
                if (decoded != null && decoded !== reused) {
                    decoded.recycle()
                }
            } catch (_: Throwable) {
                // Incompatible format or Robolectric stub -> recycle candidate and decode fresh below.
            }
            if (!reused.isRecycled) {
                reused.recycle()
            }
        }

        val freshOpts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inMutable = true
            inScaled = false
        }
        val decoded = try {
            BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, freshOpts)
        } catch (_: OutOfMemoryError) {
            null
        } ?: return null

        return if (decoded.config == Bitmap.Config.ARGB_8888 && decoded.isMutable) {
            decoded
        } else {
            try {
                decoded.copy(Bitmap.Config.ARGB_8888, true).also {
                    if (it !== decoded && !decoded.isRecycled) {
                        decoded.recycle()
                    }
                }
            } catch (_: OutOfMemoryError) {
                if (!decoded.isRecycled) decoded.recycle()
                null
            }
        }
    }

    private fun monotonicMs(): Long {
        return try {
            val v = SystemClock.elapsedRealtime()
            if (v > 0L) v else System.currentTimeMillis()
        } catch (_: Throwable) {
            System.currentTimeMillis()
        }
    }
}
