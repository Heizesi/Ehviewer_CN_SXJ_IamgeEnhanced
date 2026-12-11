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

import android.app.Application
import android.content.ComponentCallbacks2
import android.graphics.Bitmap
import android.graphics.Color
import android.os.PowerManager
import com.hippo.ehviewer.dao.DownloadInfo
import com.hippo.ehviewer.enhance.AnimatedImageDetector
import com.hippo.ehviewer.enhance.AnimatedUpscaleOutcome
import com.hippo.ehviewer.enhance.EnhanceBackend
import com.hippo.ehviewer.enhance.EnhanceConfig
import com.hippo.ehviewer.enhance.EnhanceModelSpec
import com.hippo.ehviewer.enhance.FrameExecutionPlan
import com.hippo.ehviewer.enhance.ImageEnhanceManager
import com.hippo.ehviewer.enhance.NativeAnimBridge
import com.hippo.ehviewer.enhance.PageUpscaler
import com.hippo.ehviewer.enhance.TileGeometry
import com.hippo.ehviewer.enhance.UpscaleOutcome
import com.hippo.lib.image.Image
import com.hippo.unifile.UniFile
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.robolectric.RuntimeEnvironment
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.TimeUnit
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.ConscryptMode
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets
import java.util.Collections
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class OfflineTurboPipelineTest {

    @Rule
    @JvmField
    val tempFolder = TemporaryFolder()

    @Test
    fun duplicatePagesAndCgDiffVariationsSkipRedundantNpuAndPreservePixelAccuracy() {
        val root = tempFolder.newFolder("turbo_cg_diff")
        val manager = OfflineEnhanceManager(
            indexFile = File(root, "offline/index.json"),
            outputRootProvider = { UniFile.fromFile(File(root, "ehviewer_enhanced").apply { mkdirs() }) },
            serviceStarter = null,
        )
        val info = DownloadInfo(5001L).apply {
            title = "CG Variation Pack"
            total = 5
        }
        val rec = manager.enqueueBatch(
            infos = listOf(info),
            scaleMode = EnhanceConfig.SCALE_MODE_2X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        ).single()
        val outputDir = manager.resolveOrCreateOutputDir(rec)!!
        val outUriStr = outputDir.uri.toString()
        val outFileDir = File(outputDir.uri.path!!)
        manager.updateRecord(rec.gid, status = OfflineEnhanceStatus.RUNNING, outputDirUri = outUriStr)

        val w = 640
        val h = 640
        val basePx = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            Color.argb(255, (x * 3 + 30) and 0xFF, (y * 5 + 40) and 0xFF, ((x xor y) + 80) and 0xFF)
        }
        // Page 0: Base CG
        val p0Bytes = encodePng(w, h, basePx)
        // Page 1: 100% identical duplicate of Page 0
        val p1Bytes = encodePng(w, h, basePx)
        // Page 2: Small 40x40 facial expression edit straddling the (240, 240) 4-tile seam -> SingleTileRoi (1 tile instead of 4/9)
        val var1Px = basePx.clone().also { paintRect(it, w, 228, 228, 40, 40, Color.rgb(240, 60, 80)) }
        val p2Bytes = encodePng(w, h, var1Px)
        // Page 3: Two disjoint 36x36 edits on Base CG (hits Slot 0 even after Page 2 updated Slot 1!) -> MultiTileRoiAtlas (1 call)
        val var2Px = basePx.clone().also {
            paintRect(it, w, 64, 64, 36, 36, Color.rgb(30, 220, 120))
            paintRect(it, w, 520, 520, 36, 36, Color.rgb(220, 200, 40))
        }
        val p3Bytes = encodePng(w, h, var2Px)
        // Page 4: Completely different scene cut -> FullKeyframe
        val cutPx = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            Color.argb(255, 220 - (x % 150), 30 + (y % 180), 190 - ((x + y) % 120))
        }
        val p4Bytes = encodePng(w, h, cutPx)
        val pages = listOf(p0Bytes, p1Bytes, p2Bytes, p3Bytes, p4Bytes)

        val observedPlans = Collections.synchronizedList(ArrayList<FrameExecutionPlan>())
        val totalSimulatedTiles = AtomicInteger(0)
        val webpEncodeCalls = AtomicInteger(0)

        fun checksumBytes(px: IntArray): ByteArray {
            var h1 = 17L
            var h2 = 31L
            for (i in px.indices) {
                val v = px[i].toLong() and 0xFFFFFFFFL
                h1 = h1 * 1315423911L + v + i
                h2 = (h2 xor (v * 2654435761L)).rotateLeft(5)
            }
            return "webp-len=${px.size}-h1=$h1-h2=$h2".toByteArray(StandardCharsets.UTF_8)
        }

        val stats = OfflineTurboPipeline.execute(
            manager = manager,
            record = manager.getRecord(rec.gid)!!,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = pages.size,
            pageNameAt = { idx -> String.format("%04d.png", idx + 1) },
            pageBytesAt = { idx -> pages[idx] },
            tileGeometryHook = { _, scale -> TileGeometry(256, 16, 16 * scale, scale) },
            staticUpscaleHook = { src, dst, plan, modelId, scale, _ ->
                observedPlans.add(plan)
                val tilesUsed = deterministicNearest2xWithPlan(src, dst, plan)
                totalSimulatedTiles.addAndGet(tilesUsed)
                UpscaleOutcome.Success(
                    bitmap = dst,
                    backend = EnhanceBackend.ORT_CPU,
                    durationMs = 5L,
                    tileCount = tilesUsed,
                    modelId = modelId,
                    scale = scale,
                )
            },
            webpEncodeHook = { bmp, _ ->
                webpEncodeCalls.incrementAndGet()
                val px = IntArray(bmp.width * bmp.height)
                bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
                checksumBytes(px)
            },
        )

        assertEquals(5, stats.enhancedPages)
        assertEquals("Page 1 must hit ExactDuplicate with 0 NPU calls", 1, stats.duplicateHits)
        assertEquals("Pages 2 and 3 must hit CG-Diff incremental plans", 2, stats.cgDiffHits)
        // 4 unique pages -> only 4 upscale calls and 4 WebP encodes (Page 1 reuses Page 0's encoded WebP bytes!)
        assertEquals(4, observedPlans.size)
        assertEquals(4, webpEncodeCalls.get())
        assertTrue(observedPlans[0] is FrameExecutionPlan.FullKeyframe)
        assertTrue(
            "Expected SingleTileRoi on single localized CG edit, got ${observedPlans[1].javaClass.simpleName}",
            observedPlans[1] is FrameExecutionPlan.SingleTileRoi,
        )
        assertTrue(
            "Expected MultiTileRoiAtlas on two disjoint CG edits, got ${observedPlans[2].javaClass.simpleName}",
            observedPlans[2] is FrameExecutionPlan.MultiTileRoiAtlas,
        )
        assertTrue(observedPlans[3] is FrameExecutionPlan.FullKeyframe)

        // Page 0 and Page 1 on disk must be byte-for-byte identical reused WebP payloads
        val diskP0 = File(outFileDir, "00000001.webp").readBytes()
        val diskP1 = File(outFileDir, "00000002.webp").readBytes()
        val diskP2 = File(outFileDir, "00000003.webp").readBytes()
        val diskP3 = File(outFileDir, "00000004.webp").readBytes()
        val diskP4 = File(outFileDir, "00000005.webp").readBytes()
        assertArrayEquals(diskP0, diskP1)
        assertArrayEquals(checksumBytes(expectedNearest2x(basePx, w, h)), diskP0)

        // Verify CG-diff outputs on disk match full-page 2x reference pixel-for-pixel in exact page order!
        assertArrayEquals(checksumBytes(expectedNearest2x(var1Px, w, h)), diskP2)
        assertArrayEquals(checksumBytes(expectedNearest2x(var2Px, w, h)), diskP3)
        assertArrayEquals(checksumBytes(expectedNearest2x(cutPx, w, h)), diskP4)

        // 4 full 640x640 pages at tile=256 (3x3=9 tiles) would have cost 45 tiles (5*9); with dup + ROI + Atlas it cost 9 + 0 + 1 + 1 + 9 = 20 tiles!
        assertEquals(20, totalSimulatedTiles.get())
    }

    @Test
    fun groupCommitFlushesPage1ImmediatelyBatchesMiddlePagesAndResumesCleanly() {
        val root = tempFolder.newFolder("turbo_group_commit")
        val manager = OfflineEnhanceManager(
            indexFile = File(root, "offline/index.json"),
            outputRootProvider = { UniFile.fromFile(File(root, "ehviewer_enhanced").apply { mkdirs() }) },
            serviceStarter = null,
        )
        val total = 10
        val info = DownloadInfo(6001L).apply {
            title = "Group Commit Manga"
            this.total = total
        }
        val rec = manager.enqueueBatch(
            infos = listOf(info),
            scaleMode = EnhanceConfig.SCALE_MODE_2X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        ).single()
        val outputDir = manager.resolveOrCreateOutputDir(rec)!!
        val outUriStr = outputDir.uri.toString()
        val outFileDir = File(outputDir.uri.path!!)
        val metaFile = File(outFileDir, OfflineEnhanceRecord.META_FILENAME)
        manager.updateRecord(rec.gid, status = OfflineEnhanceStatus.RUNNING, outputDirUri = outUriStr)

        // Distinct 128x128 pages
        val pages = List(total) { idx ->
            val px = IntArray(128 * 128) { p ->
                Color.argb(255, (idx * 23 + p) and 0xFF, (idx * 59 + p * 3) and 0xFF, (idx * 97) and 0xFF)
            }
            encodePng(128, 128, px)
        }

        val processedIndicesPass1 = Collections.synchronizedList(ArrayList<Int>())
        var sawPage1FlushedOnDisk = false

        OfflineTurboPipeline.execute(
            manager = manager,
            record = manager.getRecord(rec.gid)!!,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = total,
            pageNameAt = { idx -> String.format("%04d.png", idx + 1) },
            pageBytesAt = { idx -> pages[idx] },
            onProgress = { completed, _ ->
                if (completed == 1 && metaFile.isFile) {
                    val parsed = OfflineEnhanceRecord.parseEnhanceMetaJson(metaFile.readText(StandardCharsets.UTF_8))
                    if (parsed.containsKey("00000001.webp")) {
                        sawPage1FlushedOnDisk = true
                    }
                    // Pause after page 1 is already safely committed on disk so we also verify clean pause & resume!
                }
                if (completed == 3) {
                    manager.pauseTask(rec.gid)
                }
            },
            staticUpscaleHook = { src, dst, plan, modelId, scale, _ ->
                val tag = (src.getPixel(0, 0) ushr 16) and 0xFF
                processedIndicesPass1.add(tag)
                val tiles = deterministicNearest2xWithPlan(src, dst, plan)
                UpscaleOutcome.Success(dst, EnhanceBackend.ORT_CPU, 2L, tiles, modelId, scale)
            },
            webpEncodeHook = { _, _ -> "webp-payload".toByteArray(StandardCharsets.UTF_8) },
            groupCommitMaxPages = 4,
            groupCommitMaxIntervalMs = 60_000L,
            notificationMinIntervalMs = 0L,
        )

        assertTrue("Page 1 must flush enhance_meta.json immediately for instant reader entry", sawPage1FlushedOnDisk)
        val pausedRec = manager.getRecord(rec.gid)!!
        assertEquals(OfflineEnhanceStatus.PAUSED, pausedRec.status)
        val committedBeforeResume = pausedRec.completedPages
        assertTrue("Expected partial completion on pause, got $committedBeforeResume", committedBeforeResume in 3 until total)
        val metaAfterPause = OfflineEnhanceRecord.parseEnhanceMetaJson(metaFile.readText(StandardCharsets.UTF_8))
        assertEquals(committedBeforeResume, metaAfterPause.size)

        // Resume and complete remaining pages
        manager.resumeTask(context = null, gid = rec.gid)
        manager.updateRecord(rec.gid, status = OfflineEnhanceStatus.RUNNING, outputDirUri = outUriStr)
        val upscaleCallsPass2 = AtomicInteger(0)

        val pass2Stats = OfflineTurboPipeline.execute(
            manager = manager,
            record = manager.getRecord(rec.gid)!!,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = total,
            pageNameAt = { idx -> String.format("%04d.png", idx + 1) },
            pageBytesAt = { idx -> pages[idx] },
            staticUpscaleHook = { src, dst, plan, modelId, scale, _ ->
                upscaleCallsPass2.incrementAndGet()
                val tiles = deterministicNearest2xWithPlan(src, dst, plan)
                UpscaleOutcome.Success(dst, EnhanceBackend.ORT_CPU, 2L, tiles, modelId, scale)
            },
            webpEncodeHook = { _, _ -> "webp-payload-2".toByteArray(StandardCharsets.UTF_8) },
            groupCommitMaxPages = 5,
            groupCommitMaxIntervalMs = 60_000L,
        )

        val finalRec = manager.getRecord(rec.gid)!!
        assertEquals(OfflineEnhanceStatus.COMPLETED, finalRec.status)
        assertEquals(total, finalRec.completedPages)
        assertEquals(total - committedBeforeResume, upscaleCallsPass2.get())
        assertTrue(
            "Group-commit should batch metadata writes (< remaining pages)",
            pass2Stats.metaFlushCount <= 3,
        )
        assertTrue(
            "OutputBitmapPool must reuse high-res Bitmaps across pages",
            pass2Stats.outputPoolHits >= 1 || pass2Stats.outputPoolAllocations <= 3,
        )
    }

    @Test
    fun boundedBitmapPoolCapsMemoryAndReusesBuffers() {
        // One 256x256 ARGB_8888 bitmap = 262,144 bytes; cap at 2 entries / 600 KiB
        val pool = BoundedBitmapPool(maxBytes = 600L * 1024L, maxEntries = 2)
        pool.use {
            val b1 = pool.acquire(256, 256)
            pool.release(b1)
            assertEquals(1, pool.pooledCount())

            for (i in 0 until 8) {
                val reused = pool.acquire(256, 256)
                pool.release(reused)
            }
            assertEquals(1, pool.allocationCount())
            assertEquals(8, pool.hitCount())

            val a = pool.acquire(256, 256)
            val b = pool.acquire(256, 256)
            val c = pool.acquire(256, 256)
            pool.release(a)
            pool.release(b)
            pool.release(c)
            assertTrue(pool.pooledCount() <= 2)
            assertTrue(pool.pooledBytes() <= 600L * 1024L)
        }
        assertEquals(0, pool.pooledCount())
        assertEquals(0L, pool.pooledBytes())
    }

    @Test
    fun multiPageAnimatedArchiveBatchStreamsViaFileHooksCleansTempFilesAndWritesValidMeta() {
        val root = tempFolder.newFolder("turbo_anim_file_stream")
        val srcStagingDir = File(root, "archive_src_staging").apply { mkdirs() }
        val manager = OfflineEnhanceManager(
            indexFile = File(root, "offline/index.json"),
            outputRootProvider = { UniFile.fromFile(File(root, "ehviewer_enhanced").apply { mkdirs() }) },
            serviceStarter = null,
        )
        val total = 4
        val info = DownloadInfo(7001L).apply {
            title = "Nyako High-FPS Animated Batch"
            this.total = total
        }
        val rec = manager.enqueueBatch(
            infos = listOf(info),
            scaleMode = EnhanceConfig.SCALE_MODE_2X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        ).single()
        val outputDir = manager.resolveOrCreateOutputDir(rec)!!
        val outUriStr = outputDir.uri.toString()
        val outFileDir = File(outputDir.uri.path!!)
        manager.updateRecord(rec.gid, status = OfflineEnhanceStatus.RUNNING, outputDirUri = outUriStr)

        // Pre-build 4 source animated payloads with 42/41ms 24fps durations
        val sourceTemplates = List(total) { pageIdx ->
            val f = File(root, "template_$pageIdx.anim")
            NativeAnimBridge.openEncoderToFile(f, 24, 24, 0)!!.use { enc ->
                var ts = 0
                val durs = intArrayOf(42, 42, 41)
                for (k in durs.indices) {
                    val bmp = Bitmap.createBitmap(24, 24, Bitmap.Config.ARGB_8888)
                    bmp.eraseColor(Color.rgb((pageIdx * 40 + k * 50) and 0xFF, 120, 200))
                    assertTrue(enc.addFrame(bmp, ts, 90))
                    bmp.recycle()
                    ts += durs[k]
                }
                assertTrue(enc.finishToFile(ts) > 0L)
            }
            f
        }

        val byteFallbackCalls = AtomicInteger(0)
        val fileStreamCalls = AtomicInteger(0)

        val stats = OfflineTurboPipeline.execute(
            manager = manager,
            record = manager.getRecord(rec.gid)!!,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = total,
            pageNameAt = { idx -> String.format("%08d.webp", idx + 1) },
            pageBytesAt = {
                byteFallbackCalls.incrementAndGet()
                error("Archive file-streaming path must not read full source pageBytesAt")
            },
            pageSourceFileAt = { idx ->
                val staged = File(srcStagingDir, "entry_$idx.src")
                sourceTemplates[idx].copyTo(staged, overwrite = true)
                OfflineTurboPipeline.PrefetchedSourceFile(staged, deleteOnDone = true)
            },
            staticUpscaleHook = { _, _, _, _, _, _ -> error("All pages are animated") },
            animatedFileUpscaleHook = { outTempFile, rawBytes, sourceFile, animModelId, _, isCancelled ->
                fileStreamCalls.incrementAndGet()
                assertTrue("rawBytes must be null when streaming from staged sourceFile", rawBytes == null)
                assertTrue(sourceFile != null && sourceFile.isFile)
                NativeAnimBridge.openDecoder(sourceFile!!)!!.use { dec ->
                    val outW = dec.header.width * 2
                    val outH = dec.header.height * 2
                    val srcBmp = Bitmap.createBitmap(dec.header.width, dec.header.height, Bitmap.Config.ARGB_8888)
                    var ts = 0
                    var frames = 0
                    val written = try {
                        NativeAnimBridge.openVideoEncoderToFile(outTempFile, outW, outH, dec.header.loopCount)!!.use { enc ->
                            while (!isCancelled()) {
                                val meta = dec.nextFrame(srcBmp) ?: break
                                val up = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
                                up.eraseColor(srcBmp.getPixel(0, 0))
                                assertTrue(enc.addFrame(up, ts, 90))
                                up.recycle()
                                ts += meta.delayMs
                                frames++
                            }
                            enc.finishToFile(ts)
                        }
                    } finally {
                        srcBmp.recycle()
                    }
                    assertTrue(written > 0L)
                    AnimatedUpscaleOutcome.Success(
                        encodedBytes = ByteArray(0),
                        modelId = animModelId,
                        backend = EnhanceBackend.ORT_CPU,
                        width = outW,
                        height = outH,
                        frameCount = frames,
                        encodedFrames = frames,
                        skippedDuplicates = 0,
                        durationMs = 5L,
                        scale = 2,
                        outputFile = outTempFile,
                        encodedByteCount = written,
                    )
                }
            },
        )

        assertEquals(0, byteFallbackCalls.get())
        assertEquals(total, fileStreamCalls.get())
        assertEquals(total, stats.enhancedPages)
        assertEquals(OfflineEnhanceStatus.COMPLETED, manager.getRecord(rec.gid)!!.status)
        assertEquals("All owned archive .src temp files must be cleaned up", 0, srcStagingDir.listFiles()?.size ?: 0)
        assertTrue(
            "No .tmp files may remain in outputDir",
            outFileDir.listFiles()?.none { it.name.endsWith(".tmp") } == true,
        )

        val metaMap = OfflineEnhanceRecord.parseEnhanceMetaJson(
            File(outFileDir, OfflineEnhanceRecord.META_FILENAME).readText(StandardCharsets.UTF_8),
        )
        assertEquals(total, metaMap.size)
        assertTrue(com.hippo.ehviewer.gallery.DirGalleryProvider.SUPPORT_LOCAL_READER_EXTENSIONS.contains(".mp4"))
        for (i in 0 until total) {
            val name = String.format("%08d.mp4", i + 1)
            val f = File(outFileDir, name)
            assertTrue(f.isFile && f.length() > 0L)
            assertTrue(com.hippo.ehviewer.enhance.AnimatedImageDetector.inspectAnimatedFile(f)?.isMp4Video == true)
            assertEquals(2, metaMap[name]?.scale)
            assertTrue(metaMap[name]?.enhanced == true)
            val decoded = Image.decodeAnimatedPreScaled(f)
            assertTrue(decoded != null && decoded.animated && decoded.width == 48 && decoded.height == 48)
            decoded?.recycle()
        }
    }

    @Test
    fun anchorCacheReusesSlotsInPlaceAcrossDistinctFullPagesAndBoundsMemory() {
        val cache = OfflineStaticAnchorCache(
            maxTotalBytes = 16L * 1024L * 1024L,
            maxSingleSlotBytes = 8L * 1024L * 1024L,
        )
        val w = 128
        val h = 128
        val geo = TileGeometry(128, 16, 32, 2)
        var prevSrc: Bitmap? = null
        var lastSrc: Bitmap? = null
        cache.use {
            for (page in 0 until 20) {
                val src = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                src.eraseColor(Color.rgb((page * 37) and 0xFF, (page * 73) and 0xFF, (page * 113) and 0xFF))
                val out = Bitmap.createBitmap(w * 2, h * 2, Bitmap.Config.ARGB_8888)
                out.eraseColor(src.getPixel(0, 0))
                val lookup = cache.lookup(src, 2, "animevideo_v3", geo)
                assertTrue(lookup is OfflineStaticAnchorCache.LookupOutcome.FullPage)
                val fut = cache.recordCompletedPage(src, out, 2, "animevideo_v3", lookup)
                fut?.complete(EncodedStaticImage(byteArrayOf(page.toByte()), "jpg"))
                out.recycle()
                prevSrc?.recycle()
                prevSrc = lastSrc
                lastSrc = src
            }
            // Only 2 slots x 2 bitmaps = 4 allocations total across all 20 distinct pages!
            assertEquals(
                "FullPage scene cuts must reuse existing slot bitmaps in-place",
                4,
                cache.bitmapAllocationCount.get(),
            )
            // Both the most recent page (slot 0) and previous page (slot 1) remain ExactDuplicate hits.
            assertTrue(cache.lookup(lastSrc!!, 2, "animevideo_v3", geo) is OfflineStaticAnchorCache.LookupOutcome.ExactDuplicate)
            assertTrue(cache.lookup(prevSrc!!, 2, "animevideo_v3", geo) is OfflineStaticAnchorCache.LookupOutcome.ExactDuplicate)

            cache.trim()
            assertEquals(0L, cache.totalAllocatedBytes())
        }
        prevSrc?.recycle()
        lastSrc?.recycle()
    }

    @Test
    fun exactDuplicateRetainsAtomicExtensionAfterAnchorSlotEvictedWhileEncodeInFlight() {
        val cache = OfflineStaticAnchorCache(
            maxTotalBytes = 16L * 1024L * 1024L,
            maxSingleSlotBytes = 8L * 1024L * 1024L,
        )
        val w = 64
        val h = 64
        val geo = TileGeometry(64, 8, 16, 2)
        val bitmaps = ArrayList<Bitmap>()
        fun makeSolid(color: Int, sizeW: Int = w, sizeH: Int = h): Bitmap =
            Bitmap.createBitmap(sizeW, sizeH, Bitmap.Config.ARGB_8888).also {
                it.eraseColor(color)
                bitmaps.add(it)
            }
        try {
            cache.use {
                // Page 0 (scene A): recorded while its .jpg encode is still in flight
                val srcA = makeSolid(Color.rgb(20, 40, 200))
                val outA = makeSolid(Color.rgb(20, 40, 200), w * 2, h * 2)
                val lookupA = cache.lookup(srcA, 2, "animevideo_v3", geo)
                assertTrue(lookupA is OfflineStaticAnchorCache.LookupOutcome.FullPage)
                val inFlightFutureA = cache.recordCompletedPage(srcA, outA, 2, "animevideo_v3", lookupA, pageIdx = 0)
                assertNotNull(inFlightFutureA)

                // Page 1 (duplicate of A): matches slot 0 before Stage 3 finishes encoding A
                val dupA = makeSolid(Color.rgb(20, 40, 200))
                val lookupDup = cache.lookup(dupA, 2, "animevideo_v3", geo)
                assertTrue(lookupDup is OfflineStaticAnchorCache.LookupOutcome.ExactDuplicate)
                val dupOutcome = lookupDup as OfflineStaticAnchorCache.LookupOutcome.ExactDuplicate

                // Pages 2 & 3 (scenes B, C): completely evict A's slot from RAM slots[0..1]
                for ((idx, color) in listOf(2 to Color.rgb(220, 30, 30), 3 to Color.rgb(30, 210, 40))) {
                    val src = makeSolid(color)
                    val out = makeSolid(color, w * 2, h * 2)
                    val lkp = cache.lookup(src, 2, "animevideo_v3", geo)
                    cache.recordCompletedPage(src, out, 2, "animevideo_v3", lkp, pageIdx = idx)
                }

                // Stage 3 finally completes A with .jpg bytes AFTER A was evicted from slots[]
                val expectedBytes = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte())
                inFlightFutureA!!.complete(EncodedStaticImage(expectedBytes, "jpg"))

                // Page 1's duplicate job must receive BOTH the exact .jpg bytes and "jpg" extension
                val resolved = dupOutcome.encodeResult.await()
                assertNotNull(resolved)
                assertEquals("jpg", resolved!!.extension)
                assertTrue(expectedBytes.contentEquals(resolved.bytes))
            }
        } finally {
            for (b in bitmaps) {
                if (!b.isRecycled) b.recycle()
            }
        }
    }

    @Test
    fun boundedBitmapPoolTrimRecyclesIdleAndReleaseAfterCloseDoesNotLeak() {
        val pool = BoundedBitmapPool(maxBytes = 2L * 1024L * 1024L, maxEntries = 2)
        val b1 = pool.acquire(128, 128)
        pool.release(b1)
        assertEquals(1, pool.pooledCount())

        pool.trim()
        assertEquals(0, pool.pooledCount())
        assertEquals(0L, pool.pooledBytes())
        assertTrue(b1.isRecycled)

        // Still usable after trim()
        val b2 = pool.acquire(128, 128)
        pool.release(b2)
        assertEquals(1, pool.pooledCount())

        val b3 = pool.acquire(128, 128)
        pool.close()
        // Releasing a late in-flight bitmap after close() must recycle it immediately instead of re-pooling.
        pool.release(b3)
        assertTrue(b3.isRecycled)
        assertEquals(0, pool.pooledCount())
        assertEquals(0L, pool.pooledBytes())
    }

    @Test
    fun pipelineStrictlyCapsConcurrentOutputBitmapsHandlesEncodeOomAndMemoryTrim() {
        val root = tempFolder.newFolder("turbo_mem_bounds")
        val manager = OfflineEnhanceManager(
            indexFile = File(root, "offline/index.json"),
            outputRootProvider = { UniFile.fromFile(File(root, "ehviewer_enhanced").apply { mkdirs() }) },
            serviceStarter = null,
        )
        val total = 6
        val info = DownloadInfo(8001L).apply {
            title = "Memory Bound Gallery"
            this.total = total
        }
        val rec = manager.enqueueBatch(
            infos = listOf(info),
            scaleMode = EnhanceConfig.SCALE_MODE_2X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        ).single()
        val outputDir = manager.resolveOrCreateOutputDir(rec)!!
        val outUriStr = outputDir.uri.toString()
        manager.updateRecord(rec.gid, status = OfflineEnhanceStatus.RUNNING, outputDirUri = outUriStr)

        val pages = List(total) { idx ->
            val px = IntArray(64 * 64) { Color.argb(255, (idx * 40 + 10) and 0xFF, 80, 140) }
            encodePng(64, 64, px)
        }

        val activeLiveOutputs = AtomicInteger(0)
        val maxObservedLiveOutputs = AtomicInteger(0)
        val encodeCallIdx = AtomicInteger(0)
        val trimTrigger = AtomicReference<(() -> Unit)?>(null)
        val unregistered = AtomicInteger(0)

        val stats = OfflineTurboPipeline.execute(
            manager = manager,
            record = manager.getRecord(rec.gid)!!,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = total,
            pageNameAt = { idx -> String.format("%04d.png", idx + 1) },
            pageBytesAt = { idx -> pages[idx] },
            trimCallbackRegistrar = { cb ->
                trimTrigger.set(cb)
                ({ unregistered.incrementAndGet(); Unit })
            },
            staticUpscaleHook = { src, dst, plan, modelId, scale, _ ->
                val cur = activeLiveOutputs.incrementAndGet()
                maxObservedLiveOutputs.updateAndGet { prev -> maxOf(prev, cur) }
                val tiles = deterministicNearest2xWithPlan(src, dst, plan)
                UpscaleOutcome.Success(dst, EnhanceBackend.ORT_CPU, 1L, tiles, modelId, scale)
            },
            webpEncodeHook = { _, _ ->
                val n = encodeCallIdx.incrementAndGet()
                if (n == 2) {
                    trimTrigger.get()?.invoke()
                }
                Thread.sleep(25L)
                activeLiveOutputs.decrementAndGet()
                if (n == 3) {
                    throw OutOfMemoryError("Simulated encode OOM on page 3")
                }
                "webp-$n".toByteArray(StandardCharsets.UTF_8)
            },
        )

        assertEquals(OfflineEnhanceStatus.COMPLETED, manager.getRecord(rec.gid)!!.status)
        assertEquals(total, manager.getRecord(rec.gid)!!.completedPages)
        assertEquals("Simulated OOM page must fall back to original without failing batch", 1, stats.fallbackPages)
        assertEquals(total - 1, stats.enhancedPages)
        assertEquals(1, unregistered.get())
        assertTrue(
            "Live concurrent output bitmaps (${maxObservedLiveOutputs.get()}) must not exceed MAX_IN_FLIGHT_ENCODES (${OfflineTurboPipeline.MAX_IN_FLIGHT_ENCODES})",
            maxObservedLiveOutputs.get() <= OfflineTurboPipeline.MAX_IN_FLIGHT_ENCODES,
        )
    }

    @Test
    fun enhanceManagerThermalHysteresisAndOfflineTrimMemoryPreserveActiveSession() {
        val app = RuntimeEnvironment.getApplication()
        val trimCalls = Collections.synchronizedList(ArrayList<Boolean>())
        val releaseCount = AtomicInteger(0)
        val trimLatch = CountDownLatch(1)
        val fullReleaseLatch = CountDownLatch(1)

        val stubUpscaler = object : PageUpscaler {
            override fun upscale(
                srcBitmap: Bitmap,
                spec: EnhanceModelSpec,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
                targetScale: Int,
            ): UpscaleOutcome = UpscaleOutcome.Cancelled

            override fun trimMemory(keepActiveSession: Boolean) {
                trimCalls.add(keepActiveSession)
                if (keepActiveSession) {
                    trimLatch.countDown()
                } else {
                    releaseSession()
                }
            }

            override fun releaseSession() {
                releaseCount.incrementAndGet()
                fullReleaseLatch.countDown()
            }

            override fun close() {}
        }

        val mgr = ImageEnhanceManager(app, stubUpscaler, null, null, null)
        try {
            mgr.updateConfig(EnhanceConfig(enabled = true, perfMode = EnhanceConfig.PERF_MODE_BURST))

            // Thermal hysteresis: MODERATE triggers BALANCED; LIGHT or premature NONE stays BALANCED; recovers after NONE + 60s.
            assertEquals(EnhanceConfig.PERF_MODE_BURST, mgr.resolveOfflinePerfModeForThermal(PowerManager.THERMAL_STATUS_NONE, 1_000L))
            assertEquals(EnhanceConfig.PERF_MODE_BALANCED, mgr.resolveOfflinePerfModeForThermal(PowerManager.THERMAL_STATUS_MODERATE, 2_000L))
            assertEquals(EnhanceConfig.PERF_MODE_BALANCED, mgr.resolveOfflinePerfModeForThermal(PowerManager.THERMAL_STATUS_LIGHT, 10_000L))
            assertEquals(EnhanceConfig.PERF_MODE_BALANCED, mgr.resolveOfflinePerfModeForThermal(PowerManager.THERMAL_STATUS_NONE, 30_000L))
            assertEquals(EnhanceConfig.PERF_MODE_BALANCED, mgr.resolveOfflinePerfModeForThermal(PowerManager.THERMAL_STATUS_LIGHT, 70_000L))
            assertEquals(EnhanceConfig.PERF_MODE_BURST, mgr.resolveOfflinePerfModeForThermal(PowerManager.THERMAL_STATUS_NONE, 70_000L))

            // During offline batch mode, onTrimMemory invokes offline pool trimmer and trims without full releaseSession().
            val poolTrimHits = AtomicInteger(0)
            val trimmer: () -> Unit = { poolTrimHits.incrementAndGet() }
            mgr.setOfflineBatchMode(true)
            mgr.registerOfflineMemoryTrimmer(trimmer)
            mgr.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_BACKGROUND)
            assertTrue("Expected offline trimMemory callback", trimLatch.await(3L, TimeUnit.SECONDS))
            assertEquals(1, poolTrimHits.get())
            assertEquals(0, releaseCount.get())
            assertTrue(trimCalls.contains(true))

            // When offline batch mode ends, onTrimMemory performs full releaseSession().
            mgr.unregisterOfflineMemoryTrimmer(trimmer)
            mgr.setOfflineBatchMode(false)
            mgr.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_BACKGROUND)
            assertTrue("Expected full releaseSession after offline batch ends", fullReleaseLatch.await(3L, TimeUnit.SECONDS))
            assertEquals(1, releaseCount.get())
            assertFalse(trimCalls.last())
        } finally {
            mgr.shutdownForTest()
        }
    }

    private fun encodePng(w: Int, h: Int, pixels: IntArray): ByteArray {
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.setPixels(pixels, 0, w, 0, 0, w, h)
        val baos = ByteArrayOutputStream()
        assertTrue(bmp.compress(Bitmap.CompressFormat.PNG, 100, baos))
        bmp.recycle()
        return baos.toByteArray()
    }

    private fun paintRect(px: IntArray, stride: Int, x0: Int, y0: Int, rw: Int, rh: Int, color: Int) {
        for (y in y0 until (y0 + rh)) {
            val off = y * stride
            for (x in x0 until (x0 + rw)) {
                px[off + x] = color
            }
        }
    }

    @Test
    fun interleavedCgPackRecallsHistoricalAnchorsFromDiskAcrossMoreThanTwoScenes() {
        val root = tempFolder.newFolder("turbo_k64_disk_recall")
        val manager = OfflineEnhanceManager(
            indexFile = File(root, "offline/index.json"),
            outputRootProvider = { UniFile.fromFile(File(root, "ehviewer_enhanced").apply { mkdirs() }) },
            serviceStarter = null,
        )
        // 3 totally distinct CG bases interleaved: A0, B0, C0, A1 (small edit on A0), B0_dup (exact dup of B0)
        // With old 2-slot RAM cache, A0 and B0 were evicted by C0; K=64 historical disk recall must catch BOTH!
        val w = 320
        val h = 320
        val baseA = IntArray(w * h) { idx ->
            val x = idx % w; val y = idx / w
            Color.argb(255, (x * 2 + 20) and 0xFF, (y * 3 + 30) and 0xFF, 60)
        }
        val baseB = IntArray(w * h) { idx ->
            val x = idx % w; val y = idx / w
            Color.argb(255, 220 - ((x / 2) and 0x7F), 40, (y * 2 + 90) and 0xFF)
        }
        val baseC = IntArray(w * h) { idx ->
            val x = idx % w; val y = idx / w
            Color.argb(255, 30, 210 - ((y / 2) and 0x7F), 200 - ((x / 2) and 0x7F))
        }
        val varA1 = baseA.clone().also { paintRect(it, w, 120, 120, 32, 32, Color.rgb(250, 250, 20)) }
        val pages = listOf(
            encodePng(w, h, baseA),
            encodePng(w, h, baseB),
            encodePng(w, h, baseC),
            encodePng(w, h, varA1),
            encodePng(w, h, baseB),
        )
        val info = DownloadInfo(8001L).apply { title = "Interleaved CG"; total = pages.size }
        val rec = manager.enqueueBatch(
            infos = listOf(info),
            scaleMode = EnhanceConfig.SCALE_MODE_2X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        ).single()
        val outputDir = manager.resolveOrCreateOutputDir(rec)!!
        val outUriStr = outputDir.uri.toString()
        manager.updateRecord(rec.gid, status = OfflineEnhanceStatus.RUNNING, outputDirUri = outUriStr)

        val stats = OfflineTurboPipeline.execute(
            manager = manager,
            record = manager.getRecord(rec.gid)!!,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = pages.size,
            pageNameAt = { idx -> String.format("%04d.png", idx + 1) },
            pageBytesAt = { idx -> pages[idx] },
            pageInputAt = { idx -> OfflineTurboPipeline.PrefetchedPageInput.InMemory(pages[idx]) },
            tileGeometryHook = { _, scale -> TileGeometry(256, 16, 16 * scale, scale) },
            staticUpscaleHook = { src, dst, plan, modelId, scale, _ ->
                val tiles = deterministicNearest2xWithPlan(src, dst, plan)
                UpscaleOutcome.Success(dst, EnhanceBackend.ORT_CPU, 2L, tiles, modelId, scale)
            },
            staticImageEncodeHook = { bmp, _, _ ->
                val baos = ByteArrayOutputStream()
                bmp.compress(Bitmap.CompressFormat.PNG, 100, baos)
                EncodedStaticImage(baos.toByteArray(), "png")
            },
            groupCommitMaxPages = 1,
        )

        assertEquals(5, stats.enhancedPages)
        assertTrue("Expected disk recall hit on interleaved CG A1/B0_dup, got ${stats.diskRecallHits}", stats.diskRecallHits >= 1)
        assertTrue("Expected CG-diff or duplicate hit via K=64 index", stats.cgDiffHits + stats.duplicateHits >= 1)
    }

    @Test
    fun byteBudgetGateAllowsParallelLargeEncodesAndRespectsCap() {
        val gate = ByteBudgetGate(maxBytes = 128L * 1024L * 1024L, maxSlots = 4)
        val r1 = gate.acquire(64L * 1024L * 1024L) { false }
        val r2 = gate.acquire(64L * 1024L * 1024L) { false }
        assertEquals(64L * 1024L * 1024L, r1)
        assertEquals(64L * 1024L * 1024L, r2)
        gate.release(r1)
        gate.release(r2)
        assertTrue(gate.drainAll { false })
    }

    @Test
    fun offlineThermalGovernorStepsThroughBurstSustainedHighAndBalanced() {
        val ctx = RuntimeEnvironment.getApplication()
        ImageEnhanceManager.resetForTest()
        val mgr = ImageEnhanceManager.getInstance(ctx)
        try {
            assertEquals(
                EnhanceConfig.PERF_MODE_BURST,
                mgr.resolveOfflinePerfModeForThermal(PowerManager.THERMAL_STATUS_NONE, 1_000L, 0.35f, 60),
            )
            assertEquals(
                EnhanceConfig.PERF_MODE_SUSTAINED_HIGH,
                mgr.resolveOfflinePerfModeForThermal(PowerManager.THERMAL_STATUS_NONE, 2_000L, 0.80f, 10),
            )
            assertEquals(
                EnhanceConfig.PERF_MODE_SUSTAINED_HIGH,
                mgr.resolveOfflinePerfModeForThermal(PowerManager.THERMAL_STATUS_NONE, 2_500L, Float.NaN, 80),
            )
            assertEquals(
                EnhanceConfig.PERF_MODE_SUSTAINED_HIGH,
                mgr.resolveOfflinePerfModeForThermal(PowerManager.THERMAL_STATUS_LIGHT, 3_000L, 0.50f, 5),
            )
            assertEquals(
                EnhanceConfig.PERF_MODE_BALANCED,
                mgr.resolveOfflinePerfModeForThermal(PowerManager.THERMAL_STATUS_MODERATE, 4_000L, 0.85f, 5),
            )
        } finally {
            ImageEnhanceManager.resetForTest()
        }
    }

    @Test
    fun fastImageEncoderOutputsJpgForOpaqueAndWebpForTransparent() {
        val bmp = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        bmp.eraseColor(Color.rgb(120, 180, 220))
        val jpg = OfflineFastImageEncoder.encode(bmp, knownOpaque = true, mode = OfflineFastImageEncoder.CodecMode.AUTO_FAST)
        assertTrue(jpg != null && jpg.extension == "jpg" && jpg.bytes.isNotEmpty())
        val webp = OfflineFastImageEncoder.encode(bmp, knownOpaque = false, mode = OfflineFastImageEncoder.CodecMode.AUTO_FAST)
        assertTrue(webp != null && webp.extension == "webp" && webp.bytes.isNotEmpty())
        bmp.recycle()
    }

    @Test
    fun nativeEhimgBridgeSelectsExpectedFormatsAndValidatesMagic() {
        assertEquals(
            com.hippo.ehviewer.enhance.NativeEhimgBridge.FMT_LUMA8,
            com.hippo.ehviewer.enhance.NativeEhimgBridge.selectPixelFormat(knownOpaque = true, knownMonochrome = true),
        )
        assertEquals(
            com.hippo.ehviewer.enhance.NativeEhimgBridge.FMT_RGB24,
            com.hippo.ehviewer.enhance.NativeEhimgBridge.selectPixelFormat(knownOpaque = true, knownMonochrome = false),
        )
        assertEquals(
            com.hippo.ehviewer.enhance.NativeEhimgBridge.FMT_RGBA32,
            com.hippo.ehviewer.enhance.NativeEhimgBridge.selectPixelFormat(knownOpaque = false, knownMonochrome = true),
        )
        assertEquals(
            com.hippo.ehviewer.enhance.NativeEhimgBridge.FMT_RGBA32,
            com.hippo.ehviewer.enhance.NativeEhimgBridge.selectPixelFormat(knownOpaque = false, knownMonochrome = false),
        )
        assertTrue(com.hippo.ehviewer.enhance.NativeEhimgBridge.hasMagicHeader("EHIMG1\u0000\u0000".toByteArray()))
        assertFalse(com.hippo.ehviewer.enhance.NativeEhimgBridge.hasMagicHeader("RIFFWEBP".toByteArray()))
        assertFalse(com.hippo.ehviewer.enhance.NativeEhimgBridge.hasMagicHeader(byteArrayOf(1, 2, 3)))
        assertTrue(com.hippo.ehviewer.enhance.NativeEhimgBridge.isEhimgFilename("00000001.ehimg"))
        assertTrue(com.hippo.ehviewer.enhance.NativeEhimgBridge.isEhimgFilename("PAGE_02.EHIMG"))
        assertFalse(com.hippo.ehviewer.enhance.NativeEhimgBridge.isEhimgFilename("00000001.jpg"))
        assertFalse(com.hippo.ehviewer.enhance.NativeEhimgBridge.isEhimgFilename(null))
    }

    @Test
    fun pipelineDirectToFileHookCommitsEhimgAndReusesCommittedFileForExactDuplicates() {
        val root = tempFolder.newFolder("turbo_ehimg_direct")
        val manager = OfflineEnhanceManager(
            indexFile = File(root, "offline/index.json"),
            outputRootProvider = { UniFile.fromFile(File(root, "ehviewer_enhanced").apply { mkdirs() }) },
            serviceStarter = null,
        )
        val info = DownloadInfo(50505L).apply {
            title = "DirectEhimgTest"
            total = 3
        }
        val rec = manager.enqueueBatch(
            infos = listOf(info),
            scaleMode = EnhanceConfig.SCALE_MODE_2X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        ).single()
        val outputDir = manager.resolveOrCreateOutputDir(rec)!!
        val outUriStr = outputDir.uri.toString()
        val outDir = File(outputDir.uri.path!!)
        manager.updateRecord(rec.gid, status = OfflineEnhanceStatus.RUNNING, outputDirUri = outUriStr)

        val px0 = IntArray(48 * 48) { idx -> Color.argb(255, (idx * 3) and 0xFF, (idx * 5) and 0xFF, (idx * 7) and 0xFF) }
        val px2 = IntArray(48 * 48) { idx -> Color.argb(255, 220 - (idx and 0x7F), 40 + (idx and 0x7F), 180) }
        val p0 = encodePng(48, 48, px0)
        val p1 = encodePng(48, 48, px0) // exact duplicate of page 0
        val p2 = encodePng(48, 48, px2) // distinct page
        val pages = listOf(p0, p1, p2)
        val directWriteCount = AtomicInteger(0)
        val npuCalls = AtomicInteger(0)

        val stats = OfflineTurboPipeline.execute(
            manager = manager,
            record = manager.getRecord(rec.gid)!!,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = pages.size,
            pageNameAt = { idx -> String.format("%08d.png", idx + 1) },
            pageBytesAt = { idx ->
                // Delay page 0 slightly to verify multi-thread Stage 1 decode preserves strict page order
                if (idx == 0) Thread.sleep(25L)
                pages[idx]
            },
            tileGeometryHook = { _, scale -> TileGeometry(256, 16, 16 * scale, scale) },
            staticUpscaleHook = { src, dst, plan, modelId, scale, _ ->
                npuCalls.incrementAndGet()
                val tiles = deterministicNearest2xWithPlan(src, dst, plan)
                UpscaleOutcome.Success(
                    bitmap = dst,
                    backend = EnhanceBackend.QNN_HTP,
                    modelId = modelId,
                    scale = scale,
                    durationMs = 1L,
                    tileCount = tiles,
                )
            },
            staticImageFileEncodeHook = { bmp, outFile, _, _ ->
                val n = directWriteCount.incrementAndGet()
                outFile.writeBytes("EHIMG1\u0000\u0000_${bmp.width}x${bmp.height}_$n".toByteArray(StandardCharsets.UTF_8))
                "ehimg"
            },
            groupCommitMaxPages = 1,
        )

        assertEquals(3, stats.enhancedPages)
        assertEquals(1, stats.duplicateHits)
        assertEquals(2, npuCalls.get())
        assertEquals(2, directWriteCount.get())
        val f0 = File(outDir, "00000001.ehimg")
        val f1 = File(outDir, "00000002.ehimg")
        val f2 = File(outDir, "00000003.ehimg")
        assertTrue("Expected 00000001.ehimg", f0.isFile && f0.length() > 0L)
        assertTrue("Expected 00000002.ehimg copied from exact dup", f1.isFile && f1.readBytes().contentEquals(f0.readBytes()))
        assertTrue("Expected 00000003.ehimg", f2.isFile && f2.length() > 0L)
        assertTrue(com.hippo.ehviewer.gallery.DirGalleryProvider.SUPPORT_LOCAL_READER_EXTENSIONS.contains(".ehimg"))
    }

    @Test
    fun historicalEhimgRecallCompletesEncodeFutureEnforcesBudgetAndSupportsExactDuplicate() {
        val w = 320
        val h = 320
        val outW = w * 2
        val outH = h * 2
        // Multi-tile grid (320x320 with tile=128 -> 3x3 tiles) so SingleTileRoi / IncrementalDiff activates
        val singleSlotBytes = w.toLong() * h.toLong() * 4L + outW.toLong() * outH.toLong() * 4L
        val tileGeo = TileGeometry(128, 8, 16, 2)

        fun makeBmp(px: IntArray, bw: Int, bh: Int): Bitmap =
            Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888).apply { setPixels(px, 0, bw, 0, 0, bw, bh) }

        val pxA0 = IntArray(w * h) { idx ->
            val x = idx % w; val y = idx / w
            Color.argb(255, (x * 3 + 10) and 0xFF, (y * 5 + 20) and 0xFF, 120)
        }
        val pxA1 = pxA0.clone().also { paintRect(it, w, 120, 120, 16, 16, Color.rgb(240, 30, 30)) }
        val pxB0 = IntArray(w * h) { idx ->
            val x = idx % w; val y = idx / w
            Color.argb(255, 220 - (x and 0x7F), 40 + (y and 0x7F), 180)
        }
        val pxC0 = IntArray(w * h) { idx ->
            val x = idx % w; val y = idx / w
            Color.argb(255, 30 + (x and 0x7F), 210 - (y and 0x7F), 60)
        }

        // Part A: Exact 1.5-slot budget (simulating 1200x1700 -> 2400x3400 40.8 MiB/slot under 64 MiB cap):
        // promoteLoadedToRecentSlot evicts slots[0] -> recordCompletedPageZeroCopy sees slots[0] == null and MUST evict slots[1]
        val tightCache = OfflineStaticAnchorCache(
            maxSingleSlotBytes = singleSlotBytes,
            maxTotalBytes = (singleSlotBytes * 3L) / 2L,
            maxHistoryEntries = 16,
        )
        val loaderInvocations = AtomicInteger(0)
        val tightLoader = OfflineStaticAnchorCache.HistoricalPageLoader { entry ->
            if (entry.pageIdx == 0) {
                loaderInvocations.incrementAndGet()
                val s = makeBmp(pxA0, w, h)
                val o = makeBmp(expectedNearest2x(pxA0, w, h), outW, outH)
                OfflineStaticAnchorCache.LoadedHistoricalPage(s, o, encodedBytes = null, extension = "ehimg")
            } else null
        }
        try {
            for ((idx, px) in listOf(0 to pxA0, 1 to pxB0, 2 to pxC0)) {
                val s = makeBmp(px, w, h)
                val o = makeBmp(expectedNearest2x(px, w, h), outW, outH)
                val ref = RefCountedBitmap(o) { it.recycle() }
                val sig = com.hippo.ehviewer.enhance.TemporalFrameAnalyzer.computeSignature(s)
                val coarse = OfflineStaticAnchorCache.computeCoarse4x4Luma(s)
                val lookup = tightCache.lookup(s, 2, "ehsr_v4", tileGeo, tightLoader, sig, coarse)
                val (fut, kept) = tightCache.recordCompletedPageZeroCopy(s, ref, 2, "ehsr_v4", lookup, idx, sig, coarse) { it.recycle() }
                fut?.complete(EncodedStaticImage(ByteArray(0), "ehimg", sourcePageIdx = idx))
                if (!kept) s.recycle()
                ref.release()
            }
            // Page 3: A1 triggers historical IncrementalDiff on A0 (encodedBytes = null -> promoted to slots[1], slots[0] evicted!)
            val sA1 = makeBmp(pxA1, w, h)
            val sigA1 = com.hippo.ehviewer.enhance.TemporalFrameAnalyzer.computeSignature(sA1)
            val coarseA1 = OfflineStaticAnchorCache.computeCoarse4x4Luma(sA1)
            val diffLookup = tightCache.lookup(sA1, 2, "ehsr_v4", tileGeo, tightLoader, sigA1, coarseA1)
            assertTrue("Expected historical IncrementalDiff for A1, got $diffLookup", diffLookup is OfflineStaticAnchorCache.LookupOutcome.IncrementalDiff)
            val oA1 = makeBmp(expectedNearest2x(pxA1, w, h), outW, outH)
            val refA1 = RefCountedBitmap(oA1) { it.recycle() }
            val (futA1, keptA1) = tightCache.recordCompletedPageZeroCopy(sA1, refA1, 2, "ehsr_v4", diffLookup, 3, sigA1, coarseA1) { it.recycle() }
            futA1?.complete(EncodedStaticImage(ByteArray(0), "ehimg", sourcePageIdx = 3))
            if (!keptA1) sA1.recycle()
            refA1.release()
            // Under 1.5x budget, recordCompletedPageZeroCopy MUST have evicted promoted slots[1] (A0) when writing slots[0] (A1).
            // Verify by inserting a scene cut C0 into slots[0], then recalling A0 -> must invoke tightLoader a 2nd time AND return ExactDuplicate!
            val sC = makeBmp(pxC0, w, h)
            val oC = makeBmp(expectedNearest2x(pxC0, w, h), outW, outH)
            val refC = RefCountedBitmap(oC) { it.recycle() }
            val sigC = com.hippo.ehviewer.enhance.TemporalFrameAnalyzer.computeSignature(sC)
            val coarseC = OfflineStaticAnchorCache.computeCoarse4x4Luma(sC)
            val cLookup = tightCache.lookup(sC, 2, "ehsr_v4", tileGeo, null, sigC, coarseC)
            val (futC, keptC) = tightCache.recordCompletedPageZeroCopy(sC, refC, 2, "ehsr_v4", cLookup, 4, sigC, coarseC) { it.recycle() }
            futC?.complete(EncodedStaticImage(ByteArray(0), "ehimg", sourcePageIdx = 4))
            if (!keptC) sC.recycle()
            refC.release()

            val sA0Dup = makeBmp(pxA0, w, h)
            val sigA0 = com.hippo.ehviewer.enhance.TemporalFrameAnalyzer.computeSignature(sA0Dup)
            val coarseA0 = OfflineStaticAnchorCache.computeCoarse4x4Luma(sA0Dup)
            // First confirm A0 is NOT lingering in slots[1] (null loader -> FullPage, proving budget eviction worked!)
            val noLoaderLookup = tightCache.lookup(sA0Dup, 2, "ehsr_v4", tileGeo, null, sigA0, coarseA0)
            assertTrue("slots[1] should have been evicted under 1.5x budget", noLoaderLookup is OfflineStaticAnchorCache.LookupOutcome.FullPage)
            // Now recall A0 via historicalLoader -> historical ExactDuplicate with completed future (zero deadlock!)
            val dupLookup = tightCache.lookup(sA0Dup, 2, "ehsr_v4", tileGeo, tightLoader, sigA0, coarseA0)
            assertTrue("Expected historical ExactDuplicate for .ehimg with encodedBytes=null", dupLookup is OfflineStaticAnchorCache.LookupOutcome.ExactDuplicate)
            assertEquals("tightLoader should be called twice (A1 diff + A0 exact dup)", 2, loaderInvocations.get())
            val reused = (dupLookup as OfflineStaticAnchorCache.LookupOutcome.ExactDuplicate).encodeResult.await(1_000L)
            assertTrue("Promoted .ehimg future must be completed immediately", reused != null && reused.sourcePageIdx == 0 && reused.extension == "ehimg")
            sA0Dup.recycle()
        } finally {
            tightCache.close()
        }

        // Part B: 2-slot budget where promoted slots[1] stays alive after IncrementalDiff -> subsequent ExactDuplicate on slots[1] MUST NOT deadlock
        val twoSlotCache = OfflineStaticAnchorCache(
            maxSingleSlotBytes = singleSlotBytes,
            maxTotalBytes = singleSlotBytes * 3L,
            maxHistoryEntries = 16,
        )
        try {
            for ((idx, px) in listOf(0 to pxA0, 1 to pxB0, 2 to pxC0)) {
                val s = makeBmp(px, w, h)
                val o = makeBmp(expectedNearest2x(px, w, h), outW, outH)
                val ref = RefCountedBitmap(o) { it.recycle() }
                val sig = com.hippo.ehviewer.enhance.TemporalFrameAnalyzer.computeSignature(s)
                val coarse = OfflineStaticAnchorCache.computeCoarse4x4Luma(s)
                val lookup = twoSlotCache.lookup(s, 2, "ehsr_v4", tileGeo, tightLoader, sig, coarse)
                val (fut, kept) = twoSlotCache.recordCompletedPageZeroCopy(s, ref, 2, "ehsr_v4", lookup, idx, sig, coarse) { it.recycle() }
                fut?.complete(EncodedStaticImage(ByteArray(0), "ehimg", sourcePageIdx = idx))
                if (!kept) s.recycle()
                ref.release()
            }
            val sA1 = makeBmp(pxA1, w, h)
            val sigA1 = com.hippo.ehviewer.enhance.TemporalFrameAnalyzer.computeSignature(sA1)
            val coarseA1 = OfflineStaticAnchorCache.computeCoarse4x4Luma(sA1)
            val diffLookup = twoSlotCache.lookup(sA1, 2, "ehsr_v4", tileGeo, tightLoader, sigA1, coarseA1)
            assertTrue(diffLookup is OfflineStaticAnchorCache.LookupOutcome.IncrementalDiff)
            sA1.recycle()
            // Now slots[1] holds promoted A0 (with encodedBytes=null); direct RAM ExactDuplicate hit MUST resolve immediately!
            val sA0Again = makeBmp(pxA0, w, h)
            val sigA0 = com.hippo.ehviewer.enhance.TemporalFrameAnalyzer.computeSignature(sA0Again)
            val coarseA0 = OfflineStaticAnchorCache.computeCoarse4x4Luma(sA0Again)
            val ramDup = twoSlotCache.lookup(sA0Again, 2, "ehsr_v4", tileGeo, null, sigA0, coarseA0)
            assertTrue("Expected in-RAM ExactDuplicate hit on promoted slots[1]", ramDup is OfflineStaticAnchorCache.LookupOutcome.ExactDuplicate)
            val reused = (ramDup as OfflineStaticAnchorCache.LookupOutcome.ExactDuplicate).encodeResult.await(1_000L)
            assertTrue("slots[1] promoted future must resolve without hanging", reused != null && reused.sourcePageIdx == 0 && reused.extension == "ehimg")
            sA0Again.recycle()
        } finally {
            twoSlotCache.close()
        }
    }

    @Test
    fun interleavedCgPackDirectToFileRecallsHistoricalDiffAndExactDuplicateWithoutDeadlock() {
        val root = tempFolder.newFolder("turbo_k64_direct_file")
        val manager = OfflineEnhanceManager(
            indexFile = File(root, "offline/index.json"),
            outputRootProvider = { UniFile.fromFile(File(root, "ehviewer_enhanced").apply { mkdirs() }) },
            serviceStarter = null,
        )
        val info = DownloadInfo(50606L).apply { title = "K64DirectFile"; total = 7 }
        val rec = manager.enqueueBatch(
            infos = listOf(info),
            scaleMode = EnhanceConfig.SCALE_MODE_2X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        ).single()
        val outputDir = manager.resolveOrCreateOutputDir(rec)!!
        val outUriStr = outputDir.uri.toString()
        val outDir = File(outputDir.uri.path!!)
        manager.updateRecord(rec.gid, status = OfflineEnhanceStatus.RUNNING, outputDirUri = outUriStr)

        val w = 320; val h = 320
        val pxA0 = IntArray(w * h) { idx ->
            val x = idx % w; val y = idx / w
            Color.argb(255, (x * 3 + 20) and 0xFF, (y * 5 + 30) and 0xFF, 150)
        }
        val pxB0 = IntArray(w * h) { idx ->
            val x = idx % w; val y = idx / w
            Color.argb(255, 220 - (x % 120), 40 + (y % 90), 200)
        }
        val pxC0 = IntArray(w * h) { idx ->
            val x = idx % w; val y = idx / w
            Color.argb(255, 30 + (x % 80), 210 - (y % 100), 60)
        }
        val pxD0 = IntArray(w * h) { idx ->
            val x = idx % w; val y = idx / w
            Color.argb(255, 190 - (y % 110), 180 - (x % 90), 40 + ((x + y) % 100))
        }
        val pxA1 = pxA0.clone().also { paintRect(it, w, 120, 120, 16, 16, Color.rgb(245, 20, 40)) }
        // A0, B0, C0, D0 (evicts A0 & B0 from 2-slot RAM)
        // -> A1 (historical IncrementalDiff on A0)
        // -> B0_dup (historical ExactDuplicate on B0 with encodedBytes=null -> promotes B0 to slots[1])
        // -> B0_dup2 (in-RAM ExactDuplicate hitting promoted slots[1] -> MUST NOT deadlock!)
        val pages = listOf(
            encodePng(w, h, pxA0),
            encodePng(w, h, pxB0),
            encodePng(w, h, pxC0),
            encodePng(w, h, pxD0),
            encodePng(w, h, pxA1),
            encodePng(w, h, pxB0),
            encodePng(w, h, pxB0),
        )
        val stats = OfflineTurboPipeline.execute(
            manager = manager,
            record = manager.getRecord(rec.gid)!!,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = pages.size,
            pageNameAt = { idx -> String.format("%04d.png", idx + 1) },
            pageBytesAt = { idx -> pages[idx] },
            tileGeometryHook = { _, scale -> TileGeometry(128, 8, 8 * scale, scale) },
            staticUpscaleHook = { src, dst, plan, modelId, scale, _ ->
                val tiles = deterministicNearest2xWithPlan(src, dst, plan)
                UpscaleOutcome.Success(dst, EnhanceBackend.ORT_CPU, 1L, tiles, modelId, scale)
            },
            staticImageFileEncodeHook = { bmp, outFile, _, _ ->
                outFile.outputStream().use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
                "png"
            },
            groupCommitMaxPages = 1,
        )

        assertEquals(7, stats.enhancedPages)
        assertEquals(2, stats.diskRecallHits)
        assertEquals(1, stats.cgDiffHits)
        assertEquals(2, stats.duplicateHits)
        assertTrue(File(outDir, "00000006.png").readBytes().contentEquals(File(outDir, "00000002.png").readBytes()))
        assertTrue(File(outDir, "00000007.png").readBytes().contentEquals(File(outDir, "00000002.png").readBytes()))
    }

    @Test
    fun stage1ParallelDecodePauseCleansUpAllOwnedSourceTempFiles() {
        val root = tempFolder.newFolder("turbo_stage1_pause_cleanup")
        val tempStageDir = File(root, "staged").apply { mkdirs() }
        val manager = OfflineEnhanceManager(
            indexFile = File(root, "offline/index.json"),
            outputRootProvider = { UniFile.fromFile(File(root, "ehviewer_enhanced").apply { mkdirs() }) },
            serviceStarter = null,
        )
        val info = DownloadInfo(50707L).apply { title = "PauseCleanup"; total = 12 }
        val rec = manager.enqueueBatch(
            infos = listOf(info),
            scaleMode = EnhanceConfig.SCALE_MODE_2X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        ).single()
        val outputDir = manager.resolveOrCreateOutputDir(rec)!!
        val outUriStr = outputDir.uri.toString()
        manager.updateRecord(rec.gid, status = OfflineEnhanceStatus.RUNNING, outputDirUri = outUriStr)

        val px = IntArray(48 * 48) { idx -> Color.argb(255, (idx * 5) and 0xFF, 100, 180) }
        val pngBytes = encodePng(48, 48, px)
        val createdTempFiles = Collections.synchronizedList(mutableListOf<File>())
        val upscaleCount = AtomicInteger(0)

        OfflineTurboPipeline.execute(
            manager = manager,
            record = manager.getRecord(rec.gid)!!,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = 12,
            pageNameAt = { idx -> String.format("%04d.png", idx + 1) },
            pageBytesAt = { pngBytes },
            pageInputAt = { idx ->
                val f = File(tempStageDir, "owned_stage_$idx.png")
                f.writeBytes(pngBytes)
                createdTempFiles.add(f)
                OfflineTurboPipeline.PrefetchedPageInput.OnDisk(
                    OfflineTurboPipeline.PrefetchedSourceFile(f, deleteOnDone = true),
                )
            },
            tileGeometryHook = { _, scale -> TileGeometry(256, 16, 16 * scale, scale) },
            staticUpscaleHook = { src, dst, plan, modelId, scale, _ ->
                val n = upscaleCount.incrementAndGet()
                if (n == 2) {
                    // Trigger pause while Stage 1 decode workers have queued/in-flight tasks
                    manager.pauseTask(rec.gid)
                }
                Thread.sleep(15L)
                val tiles = deterministicNearest2xWithPlan(src, dst, plan)
                UpscaleOutcome.Success(dst, EnhanceBackend.ORT_CPU, 1L, tiles, modelId, scale)
            },
            staticImageFileEncodeHook = { bmp, outFile, _, _ ->
                outFile.outputStream().use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
                "png"
            },
            groupCommitMaxPages = 1,
        )

        val leaked = createdTempFiles.filter { it.exists() }
        assertTrue("Expected zero leaked owned Stage 1 temp files on pause, found: $leaked", leaked.isEmpty())
    }

    private fun expectedNearest2x(srcPx: IntArray, w: Int, h: Int): IntArray {
        val outW = w * 2
        val outH = h * 2
        val out = IntArray(outW * outH)
        for (y in 0 until outH) {
            val sy = y / 2
            for (x in 0 until outW) {
                out[y * outW + x] = srcPx[sy * w + (x / 2)]
            }
        }
        return out
    }

    private fun deterministicNearest2xWithPlan(
        src: Bitmap,
        dst: Bitmap,
        plan: FrameExecutionPlan,
    ): Int {
        val w = src.width
        val h = src.height
        val srcPx = IntArray(w * h)
        src.getPixels(srcPx, 0, w, 0, 0, w, h)
        val full2x = expectedNearest2x(srcPx, w, h)
        val outW = w * 2
        val outH = h * 2

        return when (plan) {
            is FrameExecutionPlan.FullKeyframe -> {
                dst.setPixels(full2x, 0, outW, 0, 0, outW, outH)
                val tp = TilePlanForTest(w, h, 256, 16)
                tp
            }

            is FrameExecutionPlan.SingleTileRoi -> {
                val curOut = IntArray(outW * outH)
                dst.getPixels(curOut, 0, outW, 0, 0, outW, outH)
                val roi = plan.roi
                for (dy in roi.dstY until (roi.dstY + roi.validH).coerceAtMost(outH)) {
                    System.arraycopy(full2x, dy * outW + roi.dstX, curOut, dy * outW + roi.dstX, roi.validW)
                }
                dst.setPixels(curOut, 0, outW, 0, 0, outW, outH)
                1
            }

            is FrameExecutionPlan.MultiTileRoiAtlas -> {
                val curOut = IntArray(outW * outH)
                dst.getPixels(curOut, 0, outW, 0, 0, outW, outH)
                for (patch in plan.patches) {
                    val r = patch.roi
                    val dx0 = r.dstX.coerceIn(0, outW)
                    val dy0 = r.dstY.coerceIn(0, outH)
                    val dx1 = (r.dstX + r.validW).coerceIn(0, outW)
                    val dy1 = (r.dstY + r.validH).coerceIn(0, outH)
                    for (dy in dy0 until dy1) {
                        System.arraycopy(full2x, dy * outW + dx0, curOut, dy * outW + dx0, dx1 - dx0)
                    }
                }
                dst.setPixels(curOut, 0, outW, 0, 0, outW, outH)
                1
            }

            is FrameExecutionPlan.PartialGridTiles -> {
                val curOut = IntArray(outW * outH)
                dst.getPixels(curOut, 0, outW, 0, 0, outW, outH)
                for (i in 0 until plan.tilePlan.tileCount) {
                    if (!plan.dirtyTiles[i]) continue
                    val t = plan.tilePlan.tiles[i]
                    val dx0 = t.dstX.coerceIn(0, outW)
                    val dy0 = t.dstY.coerceIn(0, outH)
                    val dx1 = (t.dstX + t.validW).coerceIn(0, outW)
                    val dy1 = (t.dstY + t.validH).coerceIn(0, outH)
                    for (dy in dy0 until dy1) {
                        System.arraycopy(full2x, dy * outW + dx0, curOut, dy * outW + dx0, dx1 - dx0)
                    }
                }
                dst.setPixels(curOut, 0, outW, 0, 0, outW, outH)
                plan.dirtyTileCount
            }

            else -> {
                dst.setPixels(full2x, 0, outW, 0, 0, outW, outH)
                1
            }
        }
    }

    private fun TilePlanForTest(w: Int, h: Int, tileSize: Int, overlap: Int): Int {
        return com.hippo.ehviewer.enhance.TilePlan.create(w, h, tileSize, overlap, scale = 2).tileCount
    }
}
