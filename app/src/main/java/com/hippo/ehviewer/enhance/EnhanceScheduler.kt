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

import android.os.Process
import java.util.ArrayDeque
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs

/**
 * Thread-safe cooperative cancellation token checked between ONNX inference tiles.
 */
class CancelToken {
    private val cancelled = AtomicBoolean(false)

    fun cancel() {
        cancelled.set(true)
    }

    fun isCancelled(): Boolean = cancelled.get()
}

/**
 * Single-worker priority scheduler for NPU 2x super-resolution tasks.
 *
 * Ordering rule relative to [currentIndex]:
 * `currentIndex` -> `currentIndex + 1` -> `currentIndex - 1` -> ascending `|index - currentIndex|`.
 * Unlike hard distance caps, bound pages at any distance remain queued (needed for tall/strip
 * webtoon readers where 6-10 slices share a viewport) until explicitly cancelled on unbind/stop.
 */
class EnhanceScheduler(
    private val threadName: String = "EhEnhanceWorker",
) {
    private data class TaskKey(
        val providerId: Long,
        val index: Int,
    )

    private class ScheduledTask(
        val key: TaskKey,
        val generation: Long,
        val seq: Long,
        val isPreload: Boolean,
        val cancelToken: CancelToken,
        private val block: (CancelToken) -> Unit,
        private val onFinally: () -> Unit,
    ) {
        private val finallyCalled = AtomicBoolean(false)

        fun execute() {
            try {
                if (!cancelToken.isCancelled()) {
                    block(cancelToken)
                }
            } finally {
                finishOnce()
            }
        }

        fun cancelAndFinishOnce() {
            cancelToken.cancel()
            finishOnce()
        }

        fun finishOnce() {
            if (finallyCalled.compareAndSet(false, true)) {
                try {
                    onFinally()
                } catch (t: Throwable) {
                    EnhanceLog.e("Exception in EnhanceScheduler onFinally", t)
                }
            }
        }
    }

    private val lock = Object()
    private val pendingTasks = LinkedHashMap<TaskKey, ScheduledTask>()
    private val maintenanceQueue = ArrayDeque<Runnable>()
    private val seqGenerator = AtomicLong(0L)

    @Volatile
    private var activeProviderId: Long = 0L

    @Volatile
    private var currentIndex: Int = 0

    @Volatile
    private var runningTask: ScheduledTask? = null

    @Volatile
    private var shutdownRequested = false

    private val workerThread: Thread = Thread(::workerLoop, threadName).apply {
        isDaemon = true
        start()
    }

    /**
     * Initializes active reading anchor immediately when `GalleryActivity.onCreateView` knows `startPage`.
     */
    fun initStartPage(providerId: Long, startPage: Int) {
        synchronized(lock) {
            activeProviderId = providerId
            currentIndex = startPage
            lock.notifyAll()
        }
    }

    /**
     * Updates active reading page index and re-evaluates queue priority dynamically.
     */
    fun onUpdateCurrentIndex(providerId: Long, index: Int) {
        synchronized(lock) {
            activeProviderId = providerId
            currentIndex = index
            lock.notifyAll()
        }
    }

    /**
     * Enqueues or replaces an enhancement job for `(providerId, index)`.
     * [onFinally] is guaranteed to execute exactly once across completion, replacement, cancellation,
     * shutdown, or uncaught exception paths.
     */
    @JvmOverloads
    fun enqueue(
        providerId: Long,
        generation: Long,
        index: Int,
        onFinally: () -> Unit = {},
        isPreload: Boolean = false,
        block: (CancelToken) -> Unit,
    ): Boolean {
        val key = TaskKey(providerId, index)
        val task = ScheduledTask(
            key = key,
            generation = generation,
            seq = seqGenerator.incrementAndGet(),
            isPreload = isPreload,
            cancelToken = CancelToken(),
            block = block,
            onFinally = onFinally,
        )

        var displacedTask: ScheduledTask? = null
        var accepted = false
        synchronized(lock) {
            if (!shutdownRequested) {
                val existing = pendingTasks[key]
                if (!(isPreload && existing != null && !existing.isPreload && existing.generation == generation)) {
                    displacedTask = pendingTasks.put(key, task)
                    val activeRunning = runningTask
                    val preemptPreload = !isPreload &&
                        activeRunning != null &&
                        activeRunning.isPreload &&
                        !(activeRunning.key == key && activeRunning.generation == generation)
                    if (activeRunning != null && (
                            (activeRunning.key == key && activeRunning.generation != generation) ||
                            preemptPreload
                        )
                    ) {
                        activeRunning.cancelToken.cancel()
                    }
                    accepted = true
                    lock.notifyAll()
                }
            }
        }
        displacedTask?.cancelAndFinishOnce()
        if (!accepted) {
            task.cancelAndFinishOnce()
            return false
        }
        return true
    }

    /**
     * Cancels queued or running enhancement for a single page `(providerId, index)`.
     */
    fun cancel(providerId: Long, index: Int) {
        val key = TaskKey(providerId, index)
        var removed: ScheduledTask?
        synchronized(lock) {
            removed = pendingTasks.remove(key)
            val activeRunning = runningTask
            if (activeRunning != null && activeRunning.key == key) {
                activeRunning.cancelToken.cancel()
            }
        }
        removed?.cancelAndFinishOnce()
    }

    /**
     * Cancels all pending/running work for [providerId] whose generation is older than [minGeneration]
     * (or unconditionally if [minGeneration] is negative).
     */
    fun cancelProvider(providerId: Long, minGeneration: Long = -1L) {
        val toFinish = ArrayList<ScheduledTask>()
        synchronized(lock) {
            val iter = pendingTasks.entries.iterator()
            while (iter.hasNext()) {
                val entry = iter.next()
                val task = entry.value
                if (task.key.providerId == providerId &&
                    (minGeneration < 0L || task.generation < minGeneration)
                ) {
                    iter.remove()
                    toFinish.add(task)
                }
            }
            val activeRunning = runningTask
            if (activeRunning != null &&
                activeRunning.key.providerId == providerId &&
                (minGeneration < 0L || activeRunning.generation < minGeneration)
            ) {
                activeRunning.cancelToken.cancel()
            }
        }
        for (task in toFinish) {
            task.cancelAndFinishOnce()
        }
    }

    /**
     * Cancels all pending/running preload tasks for [providerId] whose index falls outside the
     * active forward window `(currentIndex .. currentIndex + preloadCount]`.
     */
    fun prunePreloadWindow(providerId: Long, currentIndex: Int, preloadCount: Int) {
        val toFinish = ArrayList<ScheduledTask>()
        synchronized(lock) {
            val iter = pendingTasks.entries.iterator()
            while (iter.hasNext()) {
                val task = iter.next().value
                if (task.key.providerId == providerId &&
                    task.isPreload &&
                    isOutsidePreloadWindow(task.key.index, currentIndex, preloadCount)
                ) {
                    iter.remove()
                    toFinish.add(task)
                }
            }
            val activeRunning = runningTask
            if (activeRunning != null &&
                activeRunning.key.providerId == providerId &&
                activeRunning.isPreload &&
                isOutsidePreloadWindow(activeRunning.key.index, currentIndex, preloadCount)
            ) {
                activeRunning.cancelToken.cancel()
            }
        }
        for (task in toFinish) {
            task.cancelAndFinishOnce()
        }
    }

    /**
     * Runs a maintenance callback (such as releasing idle ORT Session) strictly serialized
     * on the worker thread so it never races active inference.
     */
    fun postMaintenance(action: Runnable): Boolean {
        synchronized(lock) {
            if (shutdownRequested) return false
            maintenanceQueue.addLast(action)
            lock.notifyAll()
            return true
        }
    }

    fun pendingCount(): Int {
        synchronized(lock) {
            return pendingTasks.size
        }
    }

    fun hasActiveOnlineWork(): Boolean {
        synchronized(lock) {
            return runningTask != null || pendingTasks.isNotEmpty()
        }
    }

    fun awaitOnlineWorkIdle(
        maxWaitMs: Long = 250L,
        isCancelled: () -> Boolean = { false },
    ) {
        if (maxWaitMs <= 0L) return
        val deadlineNs = System.nanoTime() + maxWaitMs * 1_000_000L
        synchronized(lock) {
            while (!shutdownRequested &&
                !isCancelled() &&
                (runningTask != null || pendingTasks.isNotEmpty())
            ) {
                val remainMs = (deadlineNs - System.nanoTime()) / 1_000_000L
                if (remainMs <= 0L) break
                try {
                    lock.wait(remainMs.coerceAtMost(50L))
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    break
                }
            }
        }
    }

    fun hasPendingOrRunning(providerId: Long, generation: Long, index: Int): Boolean {
        val key = TaskKey(providerId, index)
        synchronized(lock) {
            val pending = pendingTasks[key]
            if (pending != null && pending.generation == generation && !pending.cancelToken.isCancelled()) {
                return true
            }
            val active = runningTask
            if (active != null && active.key == key && active.generation == generation && !active.cancelToken.isCancelled()) {
                return true
            }
            return false
        }
    }

    fun shutdown() {
        val toFinish = ArrayList<ScheduledTask>()
        synchronized(lock) {
            shutdownRequested = true
            toFinish.addAll(pendingTasks.values)
            pendingTasks.clear()
            maintenanceQueue.clear()
            runningTask?.cancelToken?.cancel()
            lock.notifyAll()
        }
        for (task in toFinish) {
            task.cancelAndFinishOnce()
        }
    }

    private fun workerLoop() {
        try {
            Process.setThreadPriority(Process.THREAD_PRIORITY_DEFAULT)
        } catch (_: Throwable) {
            // Ignored in pure JVM unit tests where android.os.Process is stubbed.
        }

        while (true) {
            var nextTask: ScheduledTask? = null
            var maintenance: Runnable? = null
            synchronized(lock) {
                while (!shutdownRequested && pendingTasks.isEmpty() && maintenanceQueue.isEmpty()) {
                    try {
                        lock.wait()
                    } catch (_: InterruptedException) {
                        if (shutdownRequested) break
                    }
                }
                if (shutdownRequested) {
                    return
                }
                // Run maintenance before picking up or right after finishing a batch cleanly.
                maintenance = maintenanceQueue.pollFirst()
                if (maintenance == null && pendingTasks.isNotEmpty()) {
                    nextTask = selectNextTaskLocked()
                    if (nextTask != null) {
                        pendingTasks.remove(nextTask!!.key)
                        runningTask = nextTask
                    }
                }
            }

            if (maintenance != null) {
                try {
                    maintenance!!.run()
                } catch (t: Throwable) {
                    EnhanceLog.e("Maintenance runnable failed on $threadName", t)
                }
                continue
            }

            val task = nextTask ?: continue
            try {
                try {
                    Process.setThreadPriority(
                        if (task.isPreload) Process.THREAD_PRIORITY_DEFAULT else Process.THREAD_PRIORITY_DISPLAY
                    )
                } catch (_: Throwable) {
                }
                task.execute()
            } catch (t: Throwable) {
                EnhanceLog.e("Uncaught exception in enhancement task ${task.key}", t)
                task.finishOnce()
            } finally {
                synchronized(lock) {
                    if (runningTask === task) {
                        runningTask = null
                    }
                    lock.notifyAll()
                }
            }
        }
    }

    private fun selectNextTaskLocked(): ScheduledTask? {
        var best: ScheduledTask? = null
        val curProvider = activeProviderId
        val curIdx = currentIndex
        for (candidate in pendingTasks.values) {
            if (best == null || comparePriority(candidate, best, curProvider, curIdx) < 0) {
                best = candidate
            }
        }
        return best
    }

    companion object {
        internal fun priorityRank(index: Int, currentIndex: Int): Int {
            return when (index) {
                currentIndex -> 0
                currentIndex + 1 -> 1
                currentIndex - 1 -> 2
                else -> 3
            }
        }

        private fun isOutsidePreloadWindow(index: Int, currentIndex: Int, preloadCount: Int): Boolean {
            return preloadCount <= 0 || index <= currentIndex || index > currentIndex + preloadCount
        }

        private fun comparePriority(
            a: ScheduledTask,
            b: ScheduledTask,
            activeProviderId: Long,
            currentIndex: Int,
        ): Int {
            val aActive = if (a.key.providerId == activeProviderId) 0 else 1
            val bActive = if (b.key.providerId == activeProviderId) 0 else 1
            if (aActive != bActive) return aActive - bActive

            if (a.isPreload != b.isPreload) {
                return if (!a.isPreload) -1 else 1
            }

            if (a.isPreload) {
                val deltaA = a.key.index.toLong() - currentIndex.toLong()
                val deltaB = b.key.index.toLong() - currentIndex.toLong()
                val forwardA = deltaA > 0L
                val forwardB = deltaB > 0L
                if (forwardA != forwardB) {
                    return if (forwardA) -1 else 1
                }
                val distA = if (forwardA) deltaA else abs(deltaA)
                val distB = if (forwardB) deltaB else abs(deltaB)
                if (distA != distB) return distA.compareTo(distB)
                return a.seq.compareTo(b.seq)
            }

            val rankA = priorityRank(a.key.index, currentIndex)
            val rankB = priorityRank(b.key.index, currentIndex)
            if (rankA != rankB) return rankA - rankB

            val distA = abs(a.key.index.toLong() - currentIndex.toLong())
            val distB = abs(b.key.index.toLong() - currentIndex.toLong())
            if (distA != distB) return distA.compareTo(distB)

            return a.seq.compareTo(b.seq)
        }
    }
}
