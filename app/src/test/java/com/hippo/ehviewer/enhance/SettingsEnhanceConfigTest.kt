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

@file:Suppress("DEPRECATION")

package com.hippo.ehviewer.enhance

import android.app.Application
import android.preference.PreferenceManager
import com.hippo.ehviewer.Settings
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.annotation.ConscryptMode
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class SettingsEnhanceConfigTest {

    private lateinit var appContext: Application

    @Before
    fun setUp() {
        appContext = RuntimeEnvironment.getApplication()
        ImageEnhanceManager.resetForTest()
        PreferenceManager.getDefaultSharedPreferences(appContext).edit().clear().commit()
        File(appContext.filesDir, "enhance_models").deleteRecursively()
        File(appContext.noBackupFilesDir, "enhance_qnn_cache").deleteRecursively()
    }

    @After
    fun tearDown() {
        ImageEnhanceManager.resetForTest()
    }

    @Test
    fun initializeLoadsDefaultsAndSyncsToManager() {
        Settings.initialize(appContext)

        assertFalse(Settings.getImageEnhanceEnabled())
        assertEquals(EnhanceConfig.DEFAULT_MODEL_ID, Settings.getImageEnhanceModelId())
        assertEquals(EnhanceConfig.PERF_MODE_BURST, Settings.getImageEnhancePerfMode())
        assertEquals(0, Settings.getImageEnhanceSkipHighResThreshold())
        assertEquals(EnhanceConfig.DEFAULT_PRELOAD_COUNT, Settings.getImageEnhancePreloadCount())

        val config = ImageEnhanceManager.getInstance(appContext).getConfig()
        assertFalse(config.enabled)
        assertEquals(EnhanceConfig.DEFAULT_MODEL_ID, config.modelId)
        assertEquals(EnhanceConfig.PERF_MODE_BURST, config.perfMode)
        assertEquals(0, config.skipHighResThreshold)
        assertEquals(EnhanceConfig.DEFAULT_PRELOAD_COUNT, config.preloadCount)
    }

    @Test
    fun stringPersistedHighResThresholdReadsWithoutClassCastException() {
        val prefs = PreferenceManager.getDefaultSharedPreferences(appContext)
        prefs.edit()
            .putString(Settings.KEY_IMAGE_ENHANCE_SKIP_HIGH_RES_THRESHOLD, "1080")
            .commit()

        Settings.initialize(appContext)
        assertEquals(1080, Settings.getImageEnhanceSkipHighResThreshold())
        assertEquals(1080, ImageEnhanceManager.getInstance(appContext).getConfig().skipHighResThreshold)

        prefs.edit()
            .putString(Settings.KEY_IMAGE_ENHANCE_SKIP_HIGH_RES_THRESHOLD, "1440")
            .commit()
        assertEquals(1440, Settings.getImageEnhanceSkipHighResThreshold())

        // Invalid or non-numeric strings must fall back safely to default 0
        prefs.edit()
            .putString(Settings.KEY_IMAGE_ENHANCE_SKIP_HIGH_RES_THRESHOLD, "not_a_number")
            .commit()
        assertEquals(0, Settings.getImageEnhanceSkipHighResThreshold())

        // Setter must store as String so ListPreference can read it back seamlessly
        Settings.putImageEnhanceSkipHighResThreshold(1440)
        assertEquals("1440", prefs.getString(Settings.KEY_IMAGE_ENHANCE_SKIP_HIGH_RES_THRESHOLD, ""))
        assertEquals(1440, Settings.getImageEnhanceSkipHighResThreshold())
    }

    @Test
    fun settersPersistAndSurviveColdStartReinitialize() {
        Settings.initialize(appContext)

        Settings.putImageEnhanceEnabled(true)
        Settings.putImageEnhanceModelId("animejanai_compact_x2")
        Settings.putImageEnhanceAnimModelId("animejanai_suc")
        Settings.putImageEnhanceScaleMode(EnhanceConfig.SCALE_MODE_3X)
        Settings.putImageEnhanceShowBadge(false)
        Settings.putImageEnhanceShowBadgeModel(true)
        Settings.putImageEnhancePerfMode(EnhanceConfig.PERF_MODE_BALANCED)
        Settings.putImageEnhanceSkipHighResThreshold(1080)
        Settings.putImageEnhancePreloadCount(20)

        val liveConfig = ImageEnhanceManager.getInstance(appContext).getConfig()
        assertTrue(liveConfig.enabled)
        // Legacy ID "animejanai_compact_x2" normalizes to canonical family ID "animejanai_compact".
        assertEquals("animejanai_compact", liveConfig.modelId)
        assertEquals("animejanai_suc", liveConfig.animatedModelId)
        assertEquals(EnhanceConfig.SCALE_MODE_3X, liveConfig.scaleMode)
        assertFalse(liveConfig.showReaderBadge)
        assertTrue(liveConfig.showReaderBadgeModel)
        assertEquals(EnhanceConfig.PERF_MODE_BALANCED, liveConfig.perfMode)
        assertEquals(1080, liveConfig.skipHighResThreshold)
        assertEquals(20, liveConfig.preloadCount)

        // Simulate process restart with empty in-memory manager singleton
        ImageEnhanceManager.resetForTest()
        Settings.initialize(appContext)

        val restored = ImageEnhanceManager.getInstance(appContext).getConfig()
        assertTrue(restored.enabled)
        assertEquals("animejanai_compact", restored.modelId)
        assertEquals("animejanai_suc", restored.animatedModelId)
        assertEquals(EnhanceConfig.SCALE_MODE_3X, restored.scaleMode)
        assertFalse(restored.showReaderBadge)
        assertTrue(restored.showReaderBadgeModel)
        assertEquals(EnhanceConfig.PERF_MODE_BALANCED, restored.perfMode)
        assertEquals(1080, restored.skipHighResThreshold)
        assertEquals(20, restored.preloadCount)
    }

    @Test
    fun stringPersistedPreloadCountClampsAndFallsBackSafely() {
        val prefs = PreferenceManager.getDefaultSharedPreferences(appContext)
        prefs.edit().putString(Settings.KEY_IMAGE_ENHANCE_PRELOAD_COUNT, "10").commit()
        Settings.initialize(appContext)
        assertEquals(10, Settings.getImageEnhancePreloadCount())
        assertEquals(10, ImageEnhanceManager.getInstance(appContext).getConfig().preloadCount)

        prefs.edit().putString(Settings.KEY_IMAGE_ENHANCE_PRELOAD_COUNT, "0").commit()
        assertEquals(0, Settings.getImageEnhancePreloadCount())

        prefs.edit().putString(Settings.KEY_IMAGE_ENHANCE_PRELOAD_COUNT, "999").commit()
        assertEquals(EnhanceConfig.MAX_PRELOAD_COUNT, Settings.getImageEnhancePreloadCount())

        prefs.edit().putString(Settings.KEY_IMAGE_ENHANCE_PRELOAD_COUNT, "not_a_num").commit()
        assertEquals(EnhanceConfig.DEFAULT_PRELOAD_COUNT, Settings.getImageEnhancePreloadCount())

        Settings.putImageEnhancePreloadCount(50)
        assertEquals("50", prefs.getString(Settings.KEY_IMAGE_ENHANCE_PRELOAD_COUNT, ""))
        assertEquals(50, ImageEnhanceManager.getInstance(appContext).getConfig().preloadCount)
    }

    @Test
    fun deletingActiveCustomModelFallsBackToDefaultModelIdAndCleansEpCache() {
        val customId = "custom_deadbeef_realcugan"
        val customDir = File(appContext.filesDir, "enhance_models/custom").apply { mkdirs() }
        val modelFile = File(customDir, "$customId.onnx").apply { writeText("onnx_payload") }
        File(customDir, EnhanceModelRegistry.CUSTOM_INDEX_FILENAME).writeText(
            """
            [
              {
                "id": "$customId",
                "displayName": "Real-CUGAN 2x",
                "description": "Custom 2x test",
                "descriptionZh": "测试自定义 2x",
                "fileName": "$customId.onnx",
                "architecture": "Custom ONNX",
                "scale": 2,
                "tileSize": 256,
                "overlap": 16,
                "sizeBytes": ${modelFile.length()},
                "sha256": "deadbeef"
              }
            ]
            """.trimIndent()
        )

        val cacheDir = File(appContext.noBackupFilesDir, "enhance_qnn_cache").apply { mkdirs() }
        val customCacheFile = File(cacheDir, "${customId}_sm8750_1.29.0_fp16_v1_ctx.onnx").apply {
            writeText("ctx")
        }
        val builtinCacheFile = File(cacheDir, "animevideo_v3_x2_sm8750_1.29.0_fp16_v1_ctx.onnx").apply {
            writeText("keep")
        }

        Settings.initialize(appContext)
        val manager = ImageEnhanceManager.getInstance(appContext)
        manager.modelRegistry.reload()

        Settings.putImageEnhanceEnabled(true)
        Settings.putImageEnhanceModelId(customId)
        assertEquals(customId, Settings.getImageEnhanceModelId())
        assertEquals(customId, manager.getConfig().modelId)
        assertEquals(1, manager.getCustomModels().size)

        val deleted = Settings.deleteCustomImageEnhanceModel(customId)
        assertTrue(deleted)
        assertFalse(modelFile.exists())
        assertFalse(customCacheFile.exists())
        assertTrue(builtinCacheFile.isFile)
        assertEquals(0, manager.getCustomModels().size)
        assertEquals(EnhanceConfig.DEFAULT_MODEL_ID, Settings.getImageEnhanceModelId())
        assertEquals(EnhanceConfig.DEFAULT_MODEL_ID, manager.getConfig().modelId)
    }
}
