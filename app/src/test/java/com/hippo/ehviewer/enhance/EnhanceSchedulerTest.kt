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

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class EnhanceSchedulerTest {

    @Test
    fun ordersQueueRelativeToStartPageAndRetainsFarWebtoonStrips() {
        val scheduler = EnhanceScheduler("TestScheduler-Order")
        try {
            val providerId = 101L
            scheduler.initStartPage(providerId, startPage = 5)

            val gate = CountDownLatch(1)
            val allDone = CountDownLatch(7)
            val executed = Collections.synchronizedList(ArrayList<Int>())

            // Block the worker briefly with a maintenance barrier while enqueueing pages out of order.
            scheduler.postMaintenance(Runnable {
                gate.await(5, TimeUnit.SECONDS)
            })

            val pages = listOf(12, 3, 6, 4, 7, 5, 11) // Includes >3 distance strips (11, 12)
            for (p in pages) {
                scheduler.enqueue(
                    providerId = providerId,
                    generation = 1L,
                    index = p,
                    onFinally = { allDone.countDown() },
                ) {
                    executed.add(p)
                }
            }

            gate.countDown()
            assertTrue(allDone.await(5, TimeUnit.SECONDS))
            // Priority rule: current (5), next (6), prev (4), then |idx - 5| ascending: 3/7 (dist 2), 11 (dist 6), 12 (dist 7)
            assertEquals(7, executed.size)
            assertEquals(5, executed[0])
            assertEquals(6, executed[1])
            assertEquals(4, executed[2])
            assertTrue(setOf(3, 7) == setOf(executed[3], executed[4]))
            assertEquals(11, executed[5])
            assertEquals(12, executed[6])
        } finally {
            scheduler.shutdown()
        }
    }

    @Test
    fun dynamicReprioritizationFollowsCurrentIndexJump() {
        val scheduler = EnhanceScheduler("TestScheduler-Reprioritize")
        try {
            val providerId = 202L
            scheduler.initStartPage(providerId, startPage = 0)

            val firstStarted = CountDownLatch(1)
            val releaseFirst = CountDownLatch(1)
            val restDone = CountDownLatch(4)
            val executed = Collections.synchronizedList(ArrayList<Int>())

            scheduler.enqueue(providerId, 1L, 0, onFinally = {}) {
                executed.add(0)
                firstStarted.countDown()
                releaseFirst.await(5, TimeUnit.SECONDS)
            }
            assertTrue(firstStarted.await(5, TimeUnit.SECONDS))

            for (p in listOf(1, 2, 10, 11)) {
                scheduler.enqueue(providerId, 1L, p, onFinally = { restDone.countDown() }) {
                    executed.add(p)
                }
            }

            // Reader jumps straight to page 10 while page 0 is finishing.
            scheduler.onUpdateCurrentIndex(providerId, 10)
            releaseFirst.countDown()

            assertTrue(restDone.await(5, TimeUnit.SECONDS))
            assertEquals(listOf(0, 10, 11, 2, 1), executed)
        } finally {
            scheduler.shutdown()
        }
    }

    @Test
    fun cancelStopsMidTileExecutionAndAlwaysInvokesOnFinallyOnce() {
        val scheduler = EnhanceScheduler("TestScheduler-Cancel")
        try {
            val providerId = 303L
            scheduler.initStartPage(providerId, 1)

            val tile1Entered = CountDownLatch(1)
            val allowContinue = CountDownLatch(1)
            val finallyCountRunning = AtomicInteger(0)
            val runningFinished = CountDownLatch(1)
            val completedSecondTile = AtomicBoolean(false)

            scheduler.enqueue(
                providerId = providerId,
                generation = 1L,
                index = 1,
                onFinally = {
                    finallyCountRunning.incrementAndGet()
                    runningFinished.countDown()
                },
            ) { token ->
                tile1Entered.countDown()
                allowContinue.await(5, TimeUnit.SECONDS)
                if (!token.isCancelled()) {
                    completedSecondTile.set(true)
                }
            }

            val queuedFinally = AtomicInteger(0)
            val queuedExecuted = AtomicBoolean(false)
            scheduler.enqueue(
                providerId = providerId,
                generation = 1L,
                index = 2,
                onFinally = { queuedFinally.incrementAndGet() },
            ) {
                queuedExecuted.set(true)
            }

            assertTrue(tile1Entered.await(5, TimeUnit.SECONDS))
            // Cancel queued page 2 and running page 1.
            scheduler.cancel(providerId, 2)
            scheduler.cancel(providerId, 1)
            allowContinue.countDown()

            assertTrue(runningFinished.await(5, TimeUnit.SECONDS))
            assertFalse(completedSecondTile.get())
            assertFalse(queuedExecuted.get())
            assertEquals(1, finallyCountRunning.get())
            assertEquals(1, queuedFinally.get())
        } finally {
            scheduler.shutdown()
        }
    }

    @Test
    fun generationCancelAndExceptionDoNotKillWorker() {
        val scheduler = EnhanceScheduler("TestScheduler-Gen")
        try {
            val providerId = 404L
            val gate = CountDownLatch(1)
            scheduler.postMaintenance(Runnable {
                gate.await(5, TimeUnit.SECONDS)
            })

            val oldCancelled = CountDownLatch(2)
            scheduler.enqueue(providerId, generation = 1L, index = 0, onFinally = { oldCancelled.countDown() }) {}
            scheduler.enqueue(providerId, generation = 1L, index = 1, onFinally = { oldCancelled.countDown() }) {}

            // Bump generation -> old queued tasks canceled immediately.
            scheduler.cancelProvider(providerId, minGeneration = 2L)
            assertTrue(oldCancelled.await(5, TimeUnit.SECONDS))

            val afterBoom = CountDownLatch(2)
            val boomFinallyCount = AtomicInteger(0)
            val survivorRan = AtomicBoolean(false)

            scheduler.enqueue(
                providerId,
                generation = 2L,
                index = 0,
                onFinally = {
                    boomFinallyCount.incrementAndGet()
                    afterBoom.countDown()
                },
            ) {
                throw IllegalStateException("Simulated OOM/ORT failure")
            }

            scheduler.enqueue(
                providerId,
                generation = 2L,
                index = 1,
                onFinally = { afterBoom.countDown() },
            ) {
                survivorRan.set(true)
            }

            gate.countDown()
            assertTrue(afterBoom.await(5, TimeUnit.SECONDS))
            assertEquals(1, boomFinallyCount.get())
            assertTrue(survivorRan.get())
        } finally {
            scheduler.shutdown()
        }
    }

    @Test
    fun boundTasksOutrankAndPreemptPreloadWhilePruneTrimsOutOfWindow() {
        val scheduler = EnhanceScheduler("TestScheduler-Preload")
        try {
            val providerId = 505L
            scheduler.initStartPage(providerId, startPage = 2)

            val preloadRunningEntered = CountDownLatch(1)
            val allowPreloadFinish = CountDownLatch(1)
            val preloadCancelledCleanly = AtomicBoolean(false)
            val executedOrder = Collections.synchronizedList(ArrayList<String>())

            // Start a running preload task on page 3.
            assertTrue(
                scheduler.enqueue(
                    providerId = providerId,
                    generation = 1L,
                    index = 3,
                    isPreload = true,
                    onFinally = {},
                ) { token ->
                    preloadRunningEntered.countDown()
                    allowPreloadFinish.await(5, TimeUnit.SECONDS)
                    if (token.isCancelled()) {
                        preloadCancelledCleanly.set(true)
                    } else {
                        executedOrder.add("preload-3")
                    }
                },
            )
            assertTrue(preloadRunningEntered.await(5, TimeUnit.SECONDS))

            // Enqueue preload pages 7 (out of window 5), 5, 4, plus an active bound page 2 and bound page 6.
            val restDone = CountDownLatch(4)
            assertTrue(
                scheduler.enqueue(providerId, 1L, 7, isPreload = true, onFinally = { restDone.countDown() }) {
                    executedOrder.add("preload-7")
                },
            )
            assertTrue(
                scheduler.enqueue(providerId, 1L, 5, isPreload = true, onFinally = { restDone.countDown() }) {
                    executedOrder.add("preload-5")
                },
            )
            assertTrue(
                scheduler.enqueue(providerId, 1L, 4, isPreload = true, onFinally = { restDone.countDown() }) {
                    executedOrder.add("preload-4")
                },
            )
            assertTrue(
                scheduler.enqueue(providerId, 1L, 2, isPreload = false, onFinally = { restDone.countDown() }) {
                    executedOrder.add("bound-2")
                },
            )

            // Preload enqueue must NOT overwrite active bound task for index 2.
            val rejectedPreloadOnBound = scheduler.enqueue(
                providerId = providerId,
                generation = 1L,
                index = 2,
                isPreload = true,
                onFinally = {},
            ) {
                executedOrder.add("preload-2-should-not-run")
            }
            assertFalse(rejectedPreloadOnBound)

            // Bound task arrival preempted running preload task cleanly; now prune preload window to (2 .. 5].
            scheduler.prunePreloadWindow(providerId, currentIndex = 2, preloadCount = 3)
            allowPreloadFinish.countDown()

            assertTrue(restDone.await(5, TimeUnit.SECONDS))
            assertTrue(preloadCancelledCleanly.get())
            // Page 7 was pruned out; remaining ran in order: bound-2, preload-4, preload-5
            assertEquals(listOf("bound-2", "preload-4", "preload-5"), executedOrder)
        } finally {
            scheduler.shutdown()
        }
    }

    @Test
    fun boundTaskForSamePageDoesNotCancelRunningPreloadOfSamePage() {
        val scheduler = EnhanceScheduler("TestScheduler-SamePagePreload")
        try {
            val providerId = 606L
            scheduler.initStartPage(providerId, startPage = 1)

            val preloadEntered = CountDownLatch(1)
            val allowPreloadFinish = CountDownLatch(1)
            val boundDone = CountDownLatch(1)
            val preloadCancelled = AtomicBoolean(false)
            val preloadCompleted = AtomicBoolean(false)

            assertTrue(
                scheduler.enqueue(
                    providerId = providerId,
                    generation = 1L,
                    index = 2,
                    isPreload = true,
                    onFinally = {},
                ) { token ->
                    preloadEntered.countDown()
                    allowPreloadFinish.await(5, TimeUnit.SECONDS)
                    if (token.isCancelled()) {
                        preloadCancelled.set(true)
                    } else {
                        preloadCompleted.set(true)
                    }
                },
            )
            assertTrue(preloadEntered.await(5, TimeUnit.SECONDS))

            // User flips onto page 2 while preload of page 2 (same generation) is running: let preload finish cleanly.
            assertTrue(
                scheduler.enqueue(
                    providerId = providerId,
                    generation = 1L,
                    index = 2,
                    isPreload = false,
                    onFinally = { boundDone.countDown() },
                ) {},
            )
            allowPreloadFinish.countDown()

            assertTrue(boundDone.await(5, TimeUnit.SECONDS))
            assertFalse(preloadCancelled.get())
            assertTrue(preloadCompleted.get())
        } finally {
            scheduler.shutdown()
        }
    }
}
