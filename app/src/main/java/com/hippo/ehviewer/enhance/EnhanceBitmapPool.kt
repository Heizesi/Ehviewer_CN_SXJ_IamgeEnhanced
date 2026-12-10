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
import java.util.ArrayDeque

/**
 * Bounded thread-safe ARGB_8888 output [Bitmap] pool for online/lookahead static super-resolution.
 *
 * Reuses pre-faulted native pixel buffers across same-size pages (e.g. consecutive manga/CG pages)
 * to eliminate per-page 20–37 MiB native allocation and Linux zero-fill page-fault stalls, while
 * capping retained memory strictly to [maxBytes] and [maxEntries] and flushing cleanly on
 * `onTrimMemory`, animated SR entry, or reader shutdown.
 */
class EnhanceBitmapPool(
    private val maxBytes: Long = DEFAULT_MAX_BYTES,
    private val maxEntries: Int = DEFAULT_MAX_ENTRIES,
    private val allocator: (Int, Int) -> Bitmap = { w, h -> createBitmap(w, h) },
) : Closeable {

    companion object {
        const val DEFAULT_MAX_BYTES = 72L * 1024L * 1024L
        const val DEFAULT_MAX_ENTRIES = 3
    }

    private data class Key(val width: Int, val height: Int)

    private val lock = Any()
    private val buckets = LinkedHashMap<Key, ArrayDeque<Bitmap>>(4, 0.75f, true)
    private var currentBytes: Long = 0L
    private var currentCount: Int = 0
    private var hitCount: Int = 0
    private var missCount: Int = 0
    private var closed: Boolean = false

    fun acquire(width: Int, height: Int): Bitmap {
        require(width > 0 && height > 0) { "Invalid bitmap dimensions ${width}x${height}" }
        val key = Key(width, height)
        synchronized(lock) {
            if (!closed) {
                val deque = buckets[key]
                while (deque != null && deque.isNotEmpty()) {
                    val candidate = deque.removeFirst()
                    val candidateBytes = estimateBytes(candidate)
                    currentBytes = (currentBytes - candidateBytes).coerceAtLeast(0L)
                    currentCount = (currentCount - 1).coerceAtLeast(0)
                    if (deque.isEmpty()) {
                        buckets.remove(key)
                    }
                    if (!candidate.isRecycled &&
                        candidate.isMutable &&
                        candidate.config == Bitmap.Config.ARGB_8888 &&
                        candidate.width == width &&
                        candidate.height == height
                    ) {
                        hitCount++
                        return candidate
                    }
                }
            }
            missCount++
        }
        return allocator(width, height)
    }

    /**
     * Returns [bitmap] to the pool if eligible and within budget; otherwise recycles it immediately.
     * Callers MUST guarantee no other thread, [com.hippo.lib.image.Image], or GL upload holds a reference.
     */
    fun release(bitmap: Bitmap?): Boolean {
        if (bitmap == null || bitmap.isRecycled) return false
        val bytes = estimateBytes(bitmap)
        if (!bitmap.isMutable ||
            bitmap.config != Bitmap.Config.ARGB_8888 ||
            bytes <= 0L ||
            bytes > maxBytes ||
            maxEntries <= 0
        ) {
            safeRecycle(bitmap)
            return false
        }
        val toRecycle = ArrayList<Bitmap>(2)
        val stored: Boolean
        synchronized(lock) {
            if (closed) {
                stored = false
            } else {
                while ((currentBytes + bytes > maxBytes || currentCount >= maxEntries) && buckets.isNotEmpty()) {
                    val eldestEntry = buckets.entries.iterator().next()
                    val deque = eldestEntry.value
                    val evicted = deque.removeFirst()
                    currentBytes = (currentBytes - estimateBytes(evicted)).coerceAtLeast(0L)
                    currentCount = (currentCount - 1).coerceAtLeast(0)
                    if (deque.isEmpty()) {
                        buckets.remove(eldestEntry.key)
                    }
                    toRecycle.add(evicted)
                }
                if (currentBytes + bytes <= maxBytes && currentCount < maxEntries) {
                    val key = Key(bitmap.width, bitmap.height)
                    val deque = buckets.getOrPut(key) { ArrayDeque(2) }
                    deque.addLast(bitmap)
                    currentBytes += bytes
                    currentCount++
                    stored = true
                } else {
                    stored = false
                }
            }
        }
        for (bmp in toRecycle) {
            safeRecycle(bmp)
        }
        if (!stored) {
            safeRecycle(bitmap)
        }
        return stored
    }

    fun clear() {
        val toRecycle: List<Bitmap>
        synchronized(lock) {
            toRecycle = drainAllLocked()
        }
        for (bmp in toRecycle) {
            safeRecycle(bmp)
        }
    }

    override fun close() {
        val toRecycle: List<Bitmap>
        synchronized(lock) {
            closed = true
            toRecycle = drainAllLocked()
        }
        for (bmp in toRecycle) {
            safeRecycle(bmp)
        }
    }

    fun stats(): Pair<Int, Int> = synchronized(lock) { hitCount to missCount }

    fun currentBytesForTest(): Long = synchronized(lock) { currentBytes }

    fun currentCountForTest(): Int = synchronized(lock) { currentCount }

    private fun drainAllLocked(): List<Bitmap> {
        if (buckets.isEmpty()) {
            currentBytes = 0L
            currentCount = 0
            return emptyList()
        }
        val out = ArrayList<Bitmap>(currentCount.coerceAtLeast(1))
        for (deque in buckets.values) {
            while (deque.isNotEmpty()) {
                out.add(deque.removeFirst())
            }
        }
        buckets.clear()
        currentBytes = 0L
        currentCount = 0
        return out
    }

    private fun estimateBytes(bitmap: Bitmap): Long {
        val w = bitmap.width.toLong()
        val h = bitmap.height.toLong()
        if (w <= 0L || h <= 0L) return 0L
        return w * h * 4L
    }

    private fun safeRecycle(bitmap: Bitmap) {
        try {
            if (!bitmap.isRecycled) {
                bitmap.recycle()
            }
        } catch (_: Throwable) {
        }
    }
}
