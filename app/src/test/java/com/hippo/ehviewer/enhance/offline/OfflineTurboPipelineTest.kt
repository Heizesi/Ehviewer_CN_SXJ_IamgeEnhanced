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
import android.graphics.Bitmap
import android.graphics.Color
import com.hippo.ehviewer.dao.DownloadInfo
import com.hippo.ehviewer.enhance.AnimatedImageDetector
import com.hippo.ehviewer.enhance.AnimatedUpscaleOutcome
import com.hippo.ehviewer.enhance.EnhanceBackend
import com.hippo.ehviewer.enhance.EnhanceConfig
import com.hippo.ehviewer.enhance.FrameExecutionPlan
import com.hippo.ehviewer.enhance.NativeAnimBridge
import com.hippo.ehviewer.enhance.TileGeometry
import com.hippo.ehviewer.enhance.UpscaleOutcome
import com.hippo.lib.image.Image
import com.hippo.unifile.UniFile
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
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
