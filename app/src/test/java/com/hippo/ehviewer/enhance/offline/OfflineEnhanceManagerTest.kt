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

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class OfflineEnhanceManagerTest {

    @Rule
    @JvmField
    val tempFolder = TemporaryFolder()

    @Test
    fun enqueuePersistsToIndexAndReloadRecoversStaleRunningAndQueuedTasks() {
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

        manager1.updateRecord(1001L, status = OfflineEnhanceStatus.RUNNING, completedPages = 7, totalPages = 20)
        manager1.updateRecord(
            1002L,
            status = OfflineEnhanceStatus.COMPLETED,
            completedPages = 12,
            totalPages = 12,
            outputDirUri = Uri.fromFile(File(outRoot, "1002-Completed_Gallery")).toString(),
        )

        // Reload in a fresh manager instance -> RUNNING and QUEUED must recover to CANCELLED while COMPLETED remains
        val manager2 = OfflineEnhanceManager(
            indexFile = indexFile,
            outputRootProvider = { UniFile.fromFile(outRoot) },
            serviceStarter = null,
        )
        val rec1 = manager2.getRecord(1001L)!!
        val rec2 = manager2.getRecord(1002L)!!
        val rec3 = manager2.getRecord(1003L)!!

        assertEquals(OfflineEnhanceStatus.CANCELLED, rec1.status)
        assertEquals(7, rec1.completedPages)
        assertEquals("realcugan_conservative", rec1.staticModelId)
        assertEquals("animejanai_ultracompact", rec1.animatedModelId)
        assertEquals(EnhanceConfig.SCALE_MODE_AUTO, rec1.scaleMode)

        assertEquals(OfflineEnhanceStatus.COMPLETED, rec2.status)
        assertEquals(12, rec2.completedPages)

        assertEquals(OfflineEnhanceStatus.CANCELLED, rec3.status)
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
        val parsed = OfflineEnhanceRecord.parseEnhanceMetaJson(json)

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
    fun deleteRecordAndArtifactsDeletesOnlyEhviewerEnhancedDirAndNeverSourceDir() {
        val root = tempFolder.newFolder("mgr_delete_isolation")
        val indexFile = File(root, "offline_enhance/index.json")
        val sourceGalleryDir = File(root, "downloads/4242-Original_Source").apply { mkdirs() }
        val sourcePage = File(sourceGalleryDir, "0001.png").apply { writeText("original") }

        val enhancedRoot = File(root, "downloads/ehviewer_enhanced").apply { mkdirs() }
        val enhancedGalleryDir = File(enhancedRoot, "4242-Original_Source").apply { mkdirs() }
        File(enhancedGalleryDir, "0001.png").writeText("enhanced")
        File(enhancedGalleryDir, OfflineEnhanceRecord.META_FILENAME).writeText("{}")

        val manager = OfflineEnhanceManager(
            indexFile = indexFile,
            outputRootProvider = { UniFile.fromFile(enhancedRoot) },
            serviceStarter = null,
        )

        val info = DownloadInfo(4242L).apply {
            title = "Original Source"
            total = 1
        }
        manager.enqueueBatch(
            infos = listOf(info),
            scaleMode = EnhanceConfig.SCALE_MODE_3X,
            staticModelId = "animevideo_v3",
            animatedModelId = "animejanai_ultracompact",
        )
        manager.updateRecord(
            gid = 4242L,
            status = OfflineEnhanceStatus.COMPLETED,
            completedPages = 1,
            totalPages = 1,
            outputDirUri = Uri.fromFile(enhancedGalleryDir).toString(),
        )

        assertTrue(manager.deleteRecordAndArtifacts(context = null, gid = 4242L))
        assertNull(manager.getRecord(4242L))
        assertFalse("Enhanced output directory must be deleted", enhancedGalleryDir.exists())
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
