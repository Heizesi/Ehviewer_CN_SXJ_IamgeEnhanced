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
import android.net.Uri
import com.hippo.ehviewer.dao.DownloadInfo
import com.hippo.ehviewer.enhance.EnhanceConfig
import com.hippo.unifile.UniFile
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.ConscryptMode
import java.io.File
import java.nio.charset.StandardCharsets
import java.util.concurrent.atomic.AtomicIntegerArray

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class OfflineEnhanceManagerTest {

    @Rule
    @JvmField
    val tempFolder = TemporaryFolder()

    @Test
    fun enqueuePersistsToIndexAndReloadRecoversStaleStatesAndLegacyCancelledToPaused() {
        val root = tempFolder.newFolder("mgr_persist")
        val indexFile = File(root, "offline_enhance/index.json")
        val outRoot = File(root, "downloads/ehviewer_enhanced").apply { mkdirs() }

        val manager1 = OfflineEnhanceManager(
            indexFile = indexFile,
            outputRootProvider = { UniFile.fromFile(outRoot) },
            serviceStarter = null,
        )

        val info1 = DownloadInfo(1001L).apply {
            token = "tok1"
            title = "Running Gallery"
            total = 20
        }
        val info2 = DownloadInfo(1002L).apply {
            token = "tok2"
            title = "Completed Gallery"
            total = 12
        }
        val info3 = DownloadInfo(1003L).apply {
            token = "tok3"
            title = "Queued Gallery"
            total = 8
        }

        val queued = manager1.enqueueBatch(
            infos = listOf(info1, info2, info3),
            scaleMode = EnhanceConfig.SCALE_MODE_AUTO,
            staticModelId = "realcugan_conservative",
            animatedModelId = "animejanai_ultracompact",
        )
        assertEquals(3, queued.size)
        assertTrue(indexFile.isFile)

        val out1 = Uri.fromFile(File(outRoot, "1001-Running_Gallery")).toString()
        manager1.updateRecord(
            1001L,
            status = OfflineEnhanceStatus.RUNNING,
            completedPages = 7,
            totalPages = 20,
            outputDirUri = out1,
        )
        manager1.updateRecord(
            1002L,
            status = OfflineEnhanceStatus.COMPLETED,
            completedPages = 12,
            totalPages = 12,
            outputDirUri = Uri.fromFile(File(outRoot, "1002-Completed_Gallery")).toString(),
        )

        // Legacy CANCELLED status string maps cleanly to resumable PAUSED on load.
        assertEquals(OfflineEnhanceStatus.PAUSED, OfflineEnhanceStatus.fromName("CANCELLED"))
        indexFile.writeText(
            indexFile.readText(StandardCharsets.UTF_8).replace("\"QUEUED\"", "\"CANCELLED\""),
            StandardCharsets.UTF_8,
        )

        val manager2 = OfflineEnhanceManager(
            indexFile = indexFile,
            outputRootProvider = { UniFile.fromFile(outRoot) },
            serviceStarter = null,
        )
        val rec1 = manager2.getRecord(1001L)!!
        val rec2 = manager2.getRecord(1002L)!!
        val rec3 = manager2.getRecord(1003L)!!

        assertEquals(OfflineEnhanceStatus.PAUSED, rec1.status)
        assertEquals(7, rec1.completedPages)
        assertEquals(20, rec1.totalPages)
        assertEquals(out1, rec1.outputDirUri)
        assertEquals("realcugan_conservative", rec1.staticModelId)
        assertEquals("animejanai_ultracompact", rec1.animatedModelId)
        assertEquals(EnhanceConfig.SCALE_MODE_AUTO, rec1.scaleMode)

        assertEquals(OfflineEnhanceStatus.COMPLETED, rec2.status)
        assertEquals(12, rec2.completedPages)

        assertEquals(OfflineEnhanceStatus.PAUSED, rec3.status)
    }

    @Test
    fun pauseAndResumePreserveProgressAndSameConfigReEnqueueKeepsCheckpoint() {
        val root = tempFolder.newFolder("mgr_pause_resume")
        val indexFile = File(root, "offline_enhance/index.json")
        val outRoot = File(root, "downloads/ehviewer_enhanced").apply { mkdirs() }
        val galleryOut = File(outRoot, "2001-Sample").apply { mkdirs() }
        val existingPage = File(galleryOut, "00000001.webp").apply { writeText("enhanced-p1") }

        var starterCalls = 0
        val manager = OfflineEnhanceManager(
            indexFile = indexFile,
            outputRootProvider = { UniFile.fromFile(outRoot) },
            serviceStarter = { starterCalls++ },
        )

        val info1 = DownloadInfo(2001L).apply {
            title = "Sample"
            total = 10
        }
        val info2 = DownloadInfo(2002L).apply {
            title = "Another"
            total = 5
        }
        manager.enqueueBatch(
            infos = listOf(info1, info2),
            scaleMode = EnhanceConfig.SCALE_MODE_2X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        )
        val outUri = Uri.fromFile(galleryOut).toString()
        manager.updateRecord(
            2001L,
            status = OfflineEnhanceStatus.RUNNING,
            completedPages = 4,
            totalPages = 10,
            outputDirUri = outUri,
        )

        manager.pauseTask(2001L)
        assertTrue(manager.isPaused(2001L))
        val pausedRec = manager.getRecord(2001L)!!
        assertEquals(OfflineEnhanceStatus.PAUSED, pausedRec.status)
        assertEquals(4, pausedRec.completedPages)
        assertEquals(10, pausedRec.totalPages)
        assertEquals(outUri, pausedRec.outputDirUri)
        assertTrue("Pausing must NEVER delete existing enhanced pages", existingPage.isFile)

        // Same config enqueue on PAUSED record preserves progress
        manager.enqueueBatch(
            infos = listOf(info1),
            scaleMode = EnhanceConfig.SCALE_MODE_2X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        )
        val requeuedSame = manager.getRecord(2001L)!!
        assertEquals(OfflineEnhanceStatus.QUEUED, requeuedSame.status)
        assertEquals(4, requeuedSame.completedPages)
        assertEquals(outUri, requeuedSame.outputDirUri)
        assertFalse(manager.isPaused(2001L))

        // pauseAll pauses all active records
        manager.pauseAll()
        assertEquals(OfflineEnhanceStatus.PAUSED, manager.getRecord(2001L)!!.status)
        assertEquals(OfflineEnhanceStatus.PAUSED, manager.getRecord(2002L)!!.status)

        // resumeBatch resumes paused records
        val resumedCount = manager.resumeBatch(context = null, gids = listOf(2001L, 2002L))
        assertEquals(2, resumedCount)
        assertEquals(OfflineEnhanceStatus.QUEUED, manager.getRecord(2001L)!!.status)
        assertEquals(4, manager.getRecord(2001L)!!.completedPages)
        assertEquals(OfflineEnhanceStatus.QUEUED, manager.getRecord(2002L)!!.status)

        // Switching config resets completedPages to 0 while keeping outputDirUri
        manager.enqueueBatch(
            infos = listOf(info1),
            scaleMode = EnhanceConfig.SCALE_MODE_4X,
            staticModelId = "apisr_rrdb",
            animatedModelId = "animejanai_ultracompact",
        )
        val reconfigured = manager.getRecord(2001L)!!
        assertEquals(0, reconfigured.completedPages)
        assertEquals(outUri, reconfigured.outputDirUri)
        assertEquals(0, starterCalls) // context was null above
    }

    @Test
    fun checkpointedPageLoopFlushesMetaMidRunAndResumesWithoutRecomputingCompletedPages() {
        val root = tempFolder.newFolder("checkpoint_loop")
        val indexFile = File(root, "offline_enhance/index.json")
        val outRoot = File(root, "downloads/ehviewer_enhanced").apply { mkdirs() }

        val manager = OfflineEnhanceManager(
            indexFile = indexFile,
            outputRootProvider = { UniFile.fromFile(outRoot) },
            serviceStarter = null,
        )

        val info = DownloadInfo(3001L).apply {
            title = "Pauseable Album"
            total = 4
        }
        val initial = manager.enqueueBatch(
            infos = listOf(info),
            scaleMode = EnhanceConfig.SCALE_MODE_AUTO,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        ).single()

        val outputDir = manager.resolveOrCreateOutputDir(initial)!!
        val outUriStr = outputDir.uri.toString()
        val outputFileDir = File(outputDir.uri.path!!)
        val callCounts = AtomicIntegerArray(4)
        val srcPages = List(4) { idx -> "src-page-$idx".toByteArray(StandardCharsets.UTF_8) }

        manager.updateRecord(3001L, status = OfflineEnhanceStatus.RUNNING, outputDirUri = outUriStr)

        // Pass 1: enhance pages 0 and 1, then trigger pauseTask right after page 1 finishes inside idx==2 check
        OfflineEnhanceService.executeCheckpointedPageLoop(
            manager = manager,
            record = manager.getRecord(3001L)!!,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = 4,
            pageNameAt = { idx -> "000$idx.png" },
            pageBytesAt = { idx -> srcPages[idx] },
            pageProcessor = { idx, _, _, needThumb, _ ->
                callCounts.incrementAndGet(idx)
                val out = OfflineEnhanceService.PageProcessOutcome.Enhanced(
                    bytes = "enhanced-$idx".toByteArray(StandardCharsets.UTF_8),
                    modelId = "animevideo_v3_x2",
                    scale = 2,
                    thumbJpegBytes = if (needThumb) "thumb".toByteArray(StandardCharsets.UTF_8) else null,
                )
                if (idx == 1) {
                    // Simulate user clicking Pause right after page 2 finishes processing (or as next starts)
                    manager.pauseTask(3001L)
                }
                out
            },
        )

        // Note: pauseTask triggered at end of pageProcessor(1) -> page 1 was aborted BEFORE writing OR after?
        // Actually isPaused is checked right after pageProcessor(1) returns! So page 0 was written, page 1 was aborted mid-page!
        // Let's verify exact count == 1 written on disk and resume finishes remaining pages cleanly.
        val pausedRec = manager.getRecord(3001L)!!
        assertEquals(OfflineEnhanceStatus.PAUSED, pausedRec.status)
        assertEquals(1, pausedRec.completedPages)
        assertEquals(4, pausedRec.totalPages)
        assertTrue(File(outputFileDir, "00000001.webp").isFile)
        assertFalse(File(outputFileDir, "00000002.webp").exists())
        assertTrue(File(outputFileDir, ".thumb").isFile)

        val partialMetaFile = File(outputFileDir, OfflineEnhanceRecord.META_FILENAME)
        assertTrue("enhance_meta.json must be flushed incrementally before pause", partialMetaFile.isFile)
        val partialPages = OfflineEnhanceRecord.parseEnhanceMetaJson(partialMetaFile.readText(StandardCharsets.UTF_8))
        assertEquals(listOf("00000001.webp"), partialPages.keys.toList())
        assertEquals(1, OfflineEnhanceRecord.pageIndexOfOutputFileName("00000002.webp"))
        assertEquals(0, OfflineEnhanceRecord.pageIndexOfOutputFileName("00000001.webp"))
        assertNull(OfflineEnhanceRecord.pageIndexOfOutputFileName("enhance_meta.json"))

        // Resume and finish pages 1..3
        val resumed = manager.resumeTask(context = null, gid = 3001L)!!
        assertEquals(OfflineEnhanceStatus.QUEUED, resumed.status)
        assertEquals(1, resumed.completedPages)
        manager.updateRecord(3001L, status = OfflineEnhanceStatus.RUNNING, outputDirUri = outUriStr)

        OfflineEnhanceService.executeCheckpointedPageLoop(
            manager = manager,
            record = manager.getRecord(3001L)!!,
            outputDir = outputDir,
            outUriStr = outUriStr,
            total = 4,
            pageNameAt = { idx -> "000$idx.png" },
            pageBytesAt = { idx -> srcPages[idx] },
            pageProcessor = { idx, _, _, needThumb, _ ->
                callCounts.incrementAndGet(idx)
                OfflineEnhanceService.PageProcessOutcome.Enhanced(
                    bytes = "enhanced-resumed-$idx".toByteArray(StandardCharsets.UTF_8),
                    modelId = "animevideo_v3_x2",
                    scale = 2,
                    thumbJpegBytes = if (needThumb) "thumb".toByteArray(StandardCharsets.UTF_8) else null,
                )
            },
        )

        val completedRec = manager.getRecord(3001L)!!
        assertEquals(OfflineEnhanceStatus.COMPLETED, completedRec.status)
        assertEquals(4, completedRec.completedPages)
        assertEquals(4, completedRec.totalPages)

        // Crucial check: page 0 was NOT recomputed on resume!
        assertEquals(1, callCounts.get(0))
        // Page 1 was interrupted mid-call in pass 1 and re-executed once in pass 2 (count == 2); pages 2 & 3 ran once.
        assertEquals(2, callCounts.get(1))
        assertEquals(1, callCounts.get(2))
        assertEquals(1, callCounts.get(3))
        assertEquals("enhanced-0", File(outputFileDir, "00000001.webp").readText(StandardCharsets.UTF_8))
        assertEquals("enhanced-resumed-1", File(outputFileDir, "00000002.webp").readText(StandardCharsets.UTF_8))

        val finalMeta = OfflineEnhanceRecord.parseEnhanceMetaJson(partialMetaFile.readText(StandardCharsets.UTF_8))
        assertEquals(4, finalMeta.size)
        assertEquals(listOf("00000001.webp", "00000002.webp", "00000003.webp", "00000004.webp"), finalMeta.keys.toList())
    }

    @Test
    fun serializeAndParseEnhanceMetaJsonRoundTripsAllPages() {
        val record = OfflineEnhanceRecord(
            gid = 555L,
            title = "Sample",
            scaleMode = EnhanceConfig.SCALE_MODE_AUTO,
            staticModelId = "apisr_rrdb",
            animatedModelId = "animejanai_suc",
        )
        val pages = listOf(
            PageEnhanceMeta("00001.png", "apisr_rrdb_x4", 4, true),
            PageEnhanceMeta("00002.webp", "animejanai_hd_v3_suc_x2", 2, true),
            PageEnhanceMeta("00003.jpg", "", 1, false),
        )
        val json = OfflineEnhanceRecord.serializeEnhanceMeta(record, pages)
        val snapshot = OfflineEnhanceRecord.parseEnhanceMetaSnapshotJson(json)!!
        assertEquals(EnhanceConfig.SCALE_MODE_AUTO, snapshot.scaleMode)
        assertEquals("apisr_rrdb", snapshot.staticModelId)
        assertEquals("animejanai_suc", snapshot.animatedModelId)

        val parsed = snapshot.pages
        assertEquals(3, parsed.size)
        val p1 = parsed["00001.png"]
        assertNotNull(p1)
        assertTrue(p1!!.enhanced)
        assertEquals("apisr_rrdb_x4", p1.modelId)
        assertEquals(4, p1.scale)

        val p2 = parsed["00002.webp"]!!
        assertTrue(p2.enhanced)
        assertEquals("animejanai_hd_v3_suc_x2", p2.modelId)
        assertEquals(2, p2.scale)

        val p3 = parsed["00003.jpg"]!!
        assertFalse(p3.enhanced)
        assertEquals(1, p3.scale)
    }

    @Test
    fun deleteBatchAndArtifactsDeletesOnlyEhviewerEnhancedDirAndNeverSourceDir() {
        val root = tempFolder.newFolder("mgr_delete_isolation")
        val indexFile = File(root, "offline_enhance/index.json")
        val sourceGalleryDir = File(root, "downloads/4242-Original_Source").apply { mkdirs() }
        val sourcePage = File(sourceGalleryDir, "0001.png").apply { writeText("original") }

        val enhancedRoot = File(root, "downloads/ehviewer_enhanced").apply { mkdirs() }
        val enhancedGalleryDir = File(enhancedRoot, "4242-Original_Source").apply { mkdirs() }
        File(enhancedGalleryDir, "0001.png").writeText("enhanced")
        File(enhancedGalleryDir, OfflineEnhanceRecord.META_FILENAME).writeText("{}")

        val enhancedGalleryDir2 = File(enhancedRoot, "4243-Second_Item").apply { mkdirs() }
        File(enhancedGalleryDir2, "0001.png").writeText("enhanced2")

        val manager = OfflineEnhanceManager(
            indexFile = indexFile,
            outputRootProvider = { UniFile.fromFile(enhancedRoot) },
            serviceStarter = null,
        )

        val info1 = DownloadInfo(4242L).apply {
            title = "Original Source"
            total = 1
        }
        val info2 = DownloadInfo(4243L).apply {
            title = "Second Item"
            total = 1
        }
        manager.enqueueBatch(
            infos = listOf(info1, info2),
            scaleMode = EnhanceConfig.SCALE_MODE_3X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        )
        manager.updateRecord(
            gid = 4242L,
            status = OfflineEnhanceStatus.PAUSED,
            completedPages = 1,
            totalPages = 1,
            outputDirUri = Uri.fromFile(enhancedGalleryDir).toString(),
        )
        manager.updateRecord(
            gid = 4243L,
            status = OfflineEnhanceStatus.COMPLETED,
            completedPages = 1,
            totalPages = 1,
            outputDirUri = Uri.fromFile(enhancedGalleryDir2).toString(),
        )

        assertEquals(2, manager.deleteBatchAndArtifacts(context = null, gids = listOf(4242L, 4243L)))
        assertNull(manager.getRecord(4242L))
        assertNull(manager.getRecord(4243L))
        assertFalse("Enhanced output directory 1 must be deleted", enhancedGalleryDir.exists())
        assertFalse("Enhanced output directory 2 must be deleted", enhancedGalleryDir2.exists())
        assertTrue("Original downloaded gallery MUST remain untouched", sourcePage.isFile)
        assertEquals("original", sourcePage.readText())

        // Guard test: if outputDirUri points outside ehviewer_enhanced, deleteRecordAndArtifacts MUST NOT delete it
        val infoGuard = DownloadInfo(9999L).apply { title = "Guard" }
        manager.enqueueBatch(
            infos = listOf(infoGuard),
            scaleMode = EnhanceConfig.SCALE_MODE_2X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        )
        manager.updateRecord(
            gid = 9999L,
            status = OfflineEnhanceStatus.COMPLETED,
            outputDirUri = Uri.fromFile(sourceGalleryDir).toString(),
        )
        assertTrue(manager.deleteRecordAndArtifacts(context = null, gid = 9999L))
        assertTrue("Path outside ehviewer_enhanced must never be deleted", sourcePage.isFile)
    }
}
