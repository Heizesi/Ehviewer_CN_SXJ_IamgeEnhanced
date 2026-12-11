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

import android.app.Application
import android.graphics.Bitmap
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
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
import java.nio.ByteBuffer
import java.nio.ByteOrder

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class EnhanceDiskCacheEhimgTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun buildSyntheticEhimgHeader(
        width: Int,
        height: Int,
        pixelFormat: Int = NativeEhimgBridge.FMT_RGB24,
        stripHeight: Int = 64,
        stripCount: Int = (height + stripHeight - 1) / stripHeight,
        flags: Int = 1,
    ): ByteArray {
        val buf = ByteBuffer.allocate(40).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(byteArrayOf('E'.code.toByte(), 'H'.code.toByte(), 'I'.code.toByte(), 'M'.code.toByte(), 'G'.code.toByte(), '1'.code.toByte(), 0, 0))
        buf.putInt(width)
        buf.putInt(height)
        buf.putInt(pixelFormat)
        buf.putInt(stripHeight)
        buf.putInt(stripCount)
        buf.putInt(flags)
        buf.putLong(0L)
        return buf.array()
    }

    @Test
    fun parseHeaderMetaValidatesEhimg1DimensionsFormatAndStrips() {
        val validLuma = buildSyntheticEhimgHeader(2400, 3400, NativeEhimgBridge.FMT_LUMA8)
        assertTrue(NativeEhimgBridge.hasMagicHeader(validLuma))
        assertArrayEquals(intArrayOf(2400, 3400, NativeEhimgBridge.FMT_LUMA8), NativeEhimgBridge.parseHeaderMeta(validLuma))

        val validRgba = buildSyntheticEhimgHeader(512, 512, NativeEhimgBridge.FMT_RGBA32, stripHeight = 64, stripCount = 8, flags = 0)
        assertArrayEquals(intArrayOf(512, 512, NativeEhimgBridge.FMT_RGBA32), NativeEhimgBridge.parseHeaderMeta(validRgba))

        // Invalid format (0 = FMT_AUTO must never appear in serialized header)
        assertNull(NativeEhimgBridge.parseHeaderMeta(buildSyntheticEhimgHeader(512, 512, pixelFormat = 0)))
        // Mismatched stripCount
        assertNull(NativeEhimgBridge.parseHeaderMeta(buildSyntheticEhimgHeader(512, 512, stripCount = 99)))
        // Unsupported flags
        assertNull(NativeEhimgBridge.parseHeaderMeta(buildSyntheticEhimgHeader(512, 512, flags = 2)))
        // Out-of-bounds dimension
        assertNull(NativeEhimgBridge.parseHeaderMeta(buildSyntheticEhimgHeader(32768, 512)))
    }

    @Test
    fun computeMaxSizeBytesExpandsBudgetForLosslessEhimgWithinSafeIntBounds() {
        assertEquals(512 * 1024 * 1024, EnhanceDiskCache.DEFAULT_DISK_CACHE_BYTES)
        assertEquals(512 * 1024 * 1024, EnhanceDiskCache.computeMaxSizeBytes(40))
        assertEquals(512 * 1024 * 1024, EnhanceDiskCache.computeMaxSizeBytes(160))
        assertEquals(960 * 1024 * 1024, EnhanceDiskCache.computeMaxSizeBytes(320))
        assertEquals(1536 * 1024 * 1024, EnhanceDiskCache.computeMaxSizeBytes(640))
    }

    @Test
    fun diskCachePreservesLegacyBitmapFallbackAndEnforcesSizeGuardOnEhimgEntries() {
        val cacheDir = File(tempFolder.root, "online_ehimg_cache")
        val cache = EnhanceDiskCache(cacheDir, maxSizeBytes = 16 * 1024 * 1024)

        // 1) Legacy PNG/WebP entries remain 100% readable when JNI library is absent on host JVM
        val src = Bitmap.createBitmap(128, 192, Bitmap.Config.ARGB_8888)
        src.eraseColor(0xFF336699.toInt())
        assertTrue(cache.putBitmap("g_legacy", 0, "ehsr_v4", src, scale = 2))
        val permissiveCfg = EnhanceConfig(enabled = true, modelId = "ehsr_v4", scaleMode = "2", skipHighResThreshold = 0)
        val decoded = cache.decodeBitmap("g_legacy", 0, "ehsr_v4", permissiveCfg, maxMemoryCacheBytes = 64L * 1024L * 1024L, scale = 2)
        assertNotNull(decoded)
        assertEquals(128, decoded!!.width)
        assertEquals(192, decoded.height)
        decoded.recycle()
        src.recycle()

        // 2) Synthetic EHIMG1 raw entry obeys ImageSizeGuard high-res skip threshold prior to decode
        val ehimgBytes = buildSyntheticEhimgHeader(width = 2400, height = 3400, pixelFormat = NativeEhimgBridge.FMT_LUMA8)
        assertTrue(cache.putRawBytes("g_ehimg", 1, "ehsr_v4", ehimgBytes, scale = 2))
        val strictSkipCfg = EnhanceConfig(enabled = true, modelId = "ehsr_v4", scaleMode = "2", skipHighResThreshold = 1080)
        assertNull(cache.decodeBitmap("g_ehimg", 1, "ehsr_v4", strictSkipCfg, maxMemoryCacheBytes = 64L * 1024L * 1024L, scale = 2))
    }
}
