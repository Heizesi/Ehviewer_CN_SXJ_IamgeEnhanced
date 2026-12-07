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

package com.hippo.lib.glgallery

import android.app.Application
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.RectF
import com.hippo.ehviewer.enhance.EnhanceBackend
import com.hippo.ehviewer.enhance.EnhanceConfig
import com.hippo.ehviewer.enhance.EnhanceDiskCache
import com.hippo.ehviewer.enhance.EnhanceModelRegistry
import com.hippo.ehviewer.enhance.EnhanceModelSpec
import com.hippo.ehviewer.enhance.FrameInterpolator
import com.hippo.ehviewer.enhance.ImageEnhanceManager
import com.hippo.ehviewer.enhance.ImageSizeGuard
import com.hippo.ehviewer.enhance.NativeAnimBridge
import com.hippo.ehviewer.enhance.PageUpscaler
import com.hippo.ehviewer.enhance.ParsedModelHeader
import com.hippo.ehviewer.enhance.RifeVfiEngine
import com.hippo.ehviewer.enhance.UpscaleOutcome
import com.hippo.ehviewer.enhance.VfiFlowMaskField
import com.hippo.lib.glview.anim.CanvasAnimation
import com.hippo.lib.glview.glrenderer.GLCanvas
import com.hippo.lib.glview.image.ImageTexture
import com.hippo.lib.glview.image.ImageWrapper
import com.hippo.lib.glview.view.GLRoot
import com.hippo.lib.glview.view.GLView
import com.hippo.lib.glview.view.OrientationSource
import com.hippo.lib.image.Image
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
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.annotation.ConscryptMode
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class ReaderEnhanceIntegrationTest {

    @Rule
    @JvmField
    val tempFolder = TemporaryFolder()

    @Test
    fun imageViewInPlaceReplacementPreservesDstAndAllowsMinScaleDownTo002() {
        val view = ImageView()
        view.layout(0, 0, 1080, 1920)

        val tex1x = createTexture(540, 960, null)
        view.setImageTexture(tex1x)
        view.setScaleOffset(ImageView.SCALE_FIT, ImageView.START_POSITION_TOP_LEFT, 1.0f)
        // Simulate pinch zoom + pan
        view.scale(540f, 960f, 1.5f)
        view.scroll(40, 60, IntArray(2))
        val dstBefore = view.copyDstBounds()
        val scaleBefore = view.scale

        // Replace 1x -> 2x in place: mDst must stay identical and mScale halves
        val tex2x = createTexture(1080, 1920, "animevideo_v3_x2")
        val factorUp = view.replaceImageTextureInPlace(tex2x)
        assertEquals(0.5f, factorUp, 1e-4f)
        assertEquals(dstBefore, view.copyDstBounds())
        assertEquals(scaleBefore * 0.5f, view.scale, 1e-4f)

        // Revert 2x -> 1x in place: mDst stays identical and mScale doubles back
        val texRevert = createTexture(540, 960, null)
        val factorDown = view.replaceImageTextureInPlace(texRevert)
        assertEquals(2.0f, factorDown, 1e-4f)
        assertEquals(dstBefore, view.copyDstBounds())
        assertEquals(scaleBefore, view.scale, 1e-4f)

        // Ultra-wide spread on narrow split-screen width (e.g. 360px / 8000px = 0.045f < old 0.1f)
        view.layout(0, 0, 360, 800)
        val spread2x = createTexture(8000, 4000, "animevideo_v3_x2")
        view.setImageTexture(spread2x)
        view.setScaleOffset(ImageView.SCALE_FIT_WIDTH, ImageView.START_POSITION_TOP_LEFT, 1.0f)
        assertEquals(0.045f, view.scale, 1e-4f)

        tex1x.recycle()
        tex2x.recycle()
        texRevert.recycle()
        spread2x.recycle()
    }

    @Test
    fun galleryProviderRetainsOriginCacheRevertsWithoutReupscaleAndReleasesOnStop() {
        val context: Context = RuntimeEnvironment.getApplication()
        val sandbox = tempFolder.newFolder("provider_enhance")
        val fakeManifest = """
            {"schemaVersion":1,"models":[
              {"id":"animevideo_v3_x2","displayName":"ModelA","assetPath":"enhance_models/a.onnx","scale":2,"tileSize":256,"overlap":16,"sizeBytes":1,"sha256":"","isDefault":true},
              {"id":"animejanai_compact_x2","displayName":"ModelB","assetPath":"enhance_models/b.onnx","scale":2,"tileSize":256,"overlap":16,"sizeBytes":1,"sha256":"","isDefault":false}
            ]}
        """.trimIndent()
        val registry = EnhanceModelRegistry(
            builtinDir = File(sandbox, "builtin"),
            customDir = File(sandbox, "custom"),
            epCacheDir = File(sandbox, "ep"),
            assetOpener = { ByteArrayInputStream(fakeManifest.toByteArray()) },
            headerInspector = {
                ParsedModelHeader(1, 1, true, true, longArrayOf(1, 3, 256, 256), longArrayOf(1, 3, 512, 512))
            },
        )

        val upscaleCount = AtomicInteger(0)
        val enhancedLatch = CountDownLatch(1)
        val fakeUpscaler = object : PageUpscaler {
            override fun upscale(
                srcBitmap: Bitmap,
                spec: EnhanceModelSpec,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
                targetScale: Int,
            ): UpscaleOutcome {
                upscaleCount.incrementAndGet()
                val s = targetScale.coerceIn(2, 4)
                val out = Bitmap.createBitmap(srcBitmap.width * s, srcBitmap.height * s, Bitmap.Config.ARGB_8888)
                out.eraseColor(Color.BLUE)
                return UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 5L, 1, spec.id, s)
            }

            override fun releaseSession() {}
            override fun close() {}
        }

        val manager = ImageEnhanceManager(context, fakeUpscaler, registry)
        manager.updateConfig(
            EnhanceConfig(
                enabled = true,
                modelId = "animevideo_v3_x2",
                scaleMode = EnhanceConfig.SCALE_MODE_2X,
            ),
        )

        val pendingIdle = ArrayList<GLRoot.OnGLIdleListener>()
        val stubRoot = object : GLRoot {
            override fun addOnGLIdleListener(listener: GLRoot.OnGLIdleListener) {
                synchronized(pendingIdle) { pendingIdle.add(listener) }
            }
            override fun registerLaunchedAnimation(animation: CanvasAnimation) {}
            override fun requestLayoutContentPane() {}
            override fun requestRender() {}
            override fun requestRenderForced() {}
            override fun setContentPane(content: GLView?) {}
            override fun lockRenderThread() {}
            override fun unlockRenderThread() {}
            override fun setOrientationSource(source: OrientationSource?) {}
            override fun getDisplayRotation(): Int = 0
            override fun getCompensation(): Int = 0
            override fun getCompensationMatrix(): Matrix = Matrix()
            override fun freeze() {}
            override fun unfreeze() {}
            override fun setLightsOutMode(enabled: Boolean) {}
            override fun getContext(): Context = context
            override fun getWidth(): Int = 1080
            override fun getHeight(): Int = 1920
        }

        val provider = object : GalleryProvider() {
            var decodeRequests = 0
            override fun resolveEnhanceManager(): ImageEnhanceManager = manager
            override fun size(): Int = 10
            override fun onRequest(index: Int) { decodeRequests++ }
            override fun onForceRequest(index: Int) {}
            override fun onCancelRequest(index: Int) {}
            override fun getError(): String? = null
        }

        val listener = object : GalleryProvider.Listener {
            var succeedImg: ImageWrapper? = null
            var enhancedImg: ImageWrapper? = null
            override fun onDataChanged() {}
            override fun onPageWait(index: Int) {}
            override fun onPagePercent(index: Int, percent: Float) {}
            override fun onPageSucceed(index: Int, image: ImageWrapper) { succeedImg = image }
            override fun onPageEnhanced(index: Int, image: ImageWrapper) {
                enhancedImg = image
                enhancedLatch.countDown()
            }
            override fun onRefreshBoundPages() {
                provider.refreshBoundPageForEnhanceChange(0)
            }
            override fun onPageFailed(index: Int, error: String?) {}
            override fun onDataChanged(index: Int) {}
        }

        provider.start()
        provider.setGLRoot(stubRoot)
        provider.setListener(listener)

        try {
            val origBmp = Bitmap.createBitmap(200, 300, Bitmap.Config.ARGB_8888)
            val origImage = Image.create(origBmp)!!
            provider.notifyPageSucceed(0, origImage)

            // Wait for async 2x upscale worker to emit TYPE_ENHANCED
            assertTrue(upscaleCount.get() >= 0)
            val deadline = System.currentTimeMillis() + 5000L
            while (listener.enhancedImg == null && System.currentTimeMillis() < deadline) {
                val batch = synchronized(pendingIdle) {
                    val copy = ArrayList(pendingIdle)
                    pendingIdle.clear()
                    copy
                }
                for (task in batch) {
                    task.onGLIdle(DummyGLCanvas(), false)
                }
                Thread.sleep(10)
            }

            assertEquals(1, upscaleCount.get())
            assertNotNull(listener.succeedImg)
            assertFalse(listener.succeedImg!!.isEnhanced)
            assertNotNull(listener.enhancedImg)
            assertTrue(listener.enhancedImg!!.isEnhanced)
            assertEquals("animevideo_v3_x2", listener.enhancedImg!!.enhancedModelId)
            assertEquals(400, provider.getCachedImageForTest(0)!!.width)
            assertEquals(200, provider.getCachedOriginForTest(0)!!.width)

            // Turn enhancement OFF -> config change must revert from mOriginCache without decoding or calling upscaler!
            val prevEnhanced = listener.enhancedImg!!
            listener.enhancedImg = null
            manager.updateConfig(EnhanceConfig(enabled = false))
            provider.onEnhanceConfigChanged()

            val batchRevert = synchronized(pendingIdle) {
                val copy = ArrayList(pendingIdle)
                pendingIdle.clear()
                copy
            }
            for (task in batchRevert) task.onGLIdle(DummyGLCanvas(), false)
            val batchApplied = synchronized(pendingIdle) {
                val copy = ArrayList(pendingIdle)
                pendingIdle.clear()
                copy
            }
            for (task in batchApplied) task.onGLIdle(DummyGLCanvas(), false)

            assertNotNull(listener.enhancedImg)
            assertFalse(listener.enhancedImg!!.isEnhanced)
            assertEquals(200, listener.enhancedImg!!.width)
            assertEquals(0, provider.decodeRequests)
            assertEquals(1, upscaleCount.get())

            // Because our fake listener didn't retain prevEnhanced in a GL ImageTexture,
            // replacing mImageCache[0] with orig released and recycled prevEnhanced cleanly (0 leaks).
            assertTrue("Evicted 2x wrapper must be recycled immediately", prevEnhanced.isRecycled)

            // Enqueue an un-drained NotifyTask referencing the live 1x wrapper and verify stop() releases everything cleanly
            val liveOrigWrapper = listener.enhancedImg!!
            provider.notifyPageSucceed(0, liveOrigWrapper)
            assertFalse(origImage.isRecycled)
            provider.stop()
            assertNull(provider.getCachedImageForTest(0))
            assertNull(provider.getCachedOriginForTest(0))
            assertTrue("Original image must be recycled after stop()", origImage.isRecycled)
        } finally {
            manager.shutdownForTest()
        }
    }

    @Test
    fun lookaheadPreEnhancesStaticAndAnimatedDiskPagesToDiskCacheWithoutInflatingRam() {
        val context: Context = RuntimeEnvironment.getApplication()
        val sandbox = tempFolder.newFolder("lookahead_disk_cache")
        val fakeManifest = """
            {"schemaVersion":1,"models":[
              {"id":"animevideo_v3_x2","displayName":"ModelA","assetPath":"enhance_models/a.onnx","scale":2,"tileSize":256,"overlap":16,"sizeBytes":1,"sha256":"","isDefault":true}
            ]}
        """.trimIndent()
        val registry = EnhanceModelRegistry(
            builtinDir = File(sandbox, "builtin"),
            customDir = File(sandbox, "custom"),
            epCacheDir = File(sandbox, "ep"),
            assetOpener = { ByteArrayInputStream(fakeManifest.toByteArray()) },
            headerInspector = {
                ParsedModelHeader(1, 1, true, true, longArrayOf(1, 3, 256, 256), longArrayOf(1, 3, 512, 512))
            },
        )
        val diskCache = EnhanceDiskCache(
            cacheDir = File(sandbox, "image_enhance"),
            maxSizeBytes = 32 * 1024 * 1024,
            compressFormatOverride = Bitmap.CompressFormat.PNG,
        )

        val upscaleCount = AtomicInteger(0)
        val fakeUpscaler = object : PageUpscaler {
            override fun upscale(
                srcBitmap: Bitmap,
                spec: EnhanceModelSpec,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
                targetScale: Int,
            ): UpscaleOutcome {
                upscaleCount.incrementAndGet()
                val s = targetScale.coerceIn(2, 4)
                val out = Bitmap.createBitmap(srcBitmap.width * s, srcBitmap.height * s, Bitmap.Config.ARGB_8888)
                out.eraseColor(Color.GREEN)
                return UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 4L, 1, spec.id, s)
            }

            override fun releaseSession() {}
            override fun close() {}
        }

        val vfiFlowCalls = AtomicInteger(0)
        val fakeVfi = object : FrameInterpolator {
            override fun estimateFlowAndMask(
                prevSrc: Bitmap,
                curSrc: Bitmap,
                timestep: Float,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
            ): VfiFlowMaskField {
                vfiFlowCalls.incrementAndGet()
                return RifeVfiEngine.createConstantFlowField(16, -0.02f, 0f, 0.02f, 0f, 0.5f)
            }
            override fun close() {}
        }

        val manager = ImageEnhanceManager(context, fakeUpscaler, registry, diskCache, fakeVfi)
        manager.updateConfig(
            EnhanceConfig(
                enabled = true,
                modelId = "animevideo_v3_x2",
                animatedModelId = "animevideo_v3_x2",
                scaleMode = EnhanceConfig.SCALE_MODE_2X,
                preloadCount = 5,
            ),
        )

        val staticPngBytes = encodeSamplePng(200, 300)
        val animatedGifBytes = buildTwoFrameGif(width = 160, height = 120)
        val diskFiles = HashMap<Int, ByteArray>().apply {
            put(0, staticPngBytes)
            put(1, staticPngBytes)
            put(2, staticPngBytes)
            // index 3 intentionally absent from disk
            put(4, staticPngBytes)
            put(5, animatedGifBytes)
        }

        val pendingIdle = ArrayList<GLRoot.OnGLIdleListener>()
        val stubRoot = createStubRoot(context, pendingIdle)
        val galleryKey = "test-gallery-lookahead"
        val provider = object : GalleryProvider() {
            var decodeRequests = 0
            override fun resolveEnhanceManager(): ImageEnhanceManager = manager
            override fun getGalleryCacheKey(): String = galleryKey
            override fun isPageAvailableOnDisk(index: Int): Boolean = diskFiles.containsKey(index)
            override fun readPageBytesFromDiskForPreEnhance(index: Int, maxBytes: Int): ByteArray? = diskFiles[index]
            override fun size(): Int = 6
            override fun onRequest(index: Int) { decodeRequests++ }
            override fun onForceRequest(index: Int) {}
            override fun onCancelRequest(index: Int) {}
            override fun getError(): String? = null
        }

        val succeedImgs = HashMap<Int, ImageWrapper>()
        val listener = object : GalleryProvider.Listener {
            override fun onDataChanged() {}
            override fun onPageWait(index: Int) {}
            override fun onPagePercent(index: Int, percent: Float) {}
            override fun onPageSucceed(index: Int, image: ImageWrapper) {
                assertTrue(image.obtain())
                succeedImgs[index] = image
            }
            override fun onPageEnhanced(index: Int, image: ImageWrapper) {}
            override fun onPageFailed(index: Int, error: String?) {}
            override fun onDataChanged(index: Int) {}
        }

        provider.start()
        provider.setGLRoot(stubRoot)
        provider.setListener(listener)

        try {
            provider.setCurrentReadingIndex(0)

            val deadline = System.currentTimeMillis() + 5000L
            while (
                System.currentTimeMillis() < deadline &&
                !(
                    diskCache.contain(galleryKey, 1, "animevideo_v3_x2") &&
                        diskCache.contain(galleryKey, 2, "animevideo_v3_x2") &&
                        diskCache.contain(galleryKey, 4, "animevideo_v3_x2") &&
                        diskCache.contain(galleryKey, 5, "animevideo_v3_x2", EnhanceConfig.FIXED_SCALE, true) &&
                        manager.scheduler.pendingCount() == 0
                    )
            ) {
                Thread.sleep(20)
            }

            assertTrue(diskCache.contain(galleryKey, 1, "animevideo_v3_x2"))
            assertTrue(diskCache.contain(galleryKey, 2, "animevideo_v3_x2"))
            assertFalse("Non-disk page 3 must be skipped", diskCache.contain(galleryKey, 3, "animevideo_v3_x2"))
            assertTrue(diskCache.contain(galleryKey, 4, "animevideo_v3_x2"))
            assertTrue(
                "Animated GIF page 5 must be pre-enhanced to disk cache under default VFI key",
                diskCache.contain(galleryKey, 5, "animevideo_v3_x2", EnhanceConfig.FIXED_SCALE, true),
            )
            // 3 static pages (1 call each) + 1 2-frame animated page (2 frame calls) = 5 NPU calls
            assertEquals(5, upscaleCount.get())
            assertEquals(0, provider.decodeRequests)

            // Lookahead pages 1, 2, 4, 5 must NOT bloat mImageCache RAM while only cached to disk.
            assertNull(provider.getCachedImageForTest(1))
            assertNull(provider.getCachedImageForTest(2))
            assertNull(provider.getCachedImageForTest(4))
            assertNull(provider.getCachedImageForTest(5))

            // Switching to static page 2 & animated page 5 hits EnhanceDiskCache directly without onRequest() or NPU rerun.
            provider.request(2)
            provider.request(5)
            val requestDeadline = System.currentTimeMillis() + 5000L
            while ((!succeedImgs.containsKey(2) || !succeedImgs.containsKey(5)) && System.currentTimeMillis() < requestDeadline) {
                drainPendingIdle(pendingIdle)
                Thread.sleep(10)
            }

            assertEquals("Expected zero fallback onRequest() calls", 0, provider.decodeRequests)
            val loadedPage2 = succeedImgs[2]
            assertNotNull("Page 2 must decode straight from EnhanceDiskCache", loadedPage2)
            assertTrue(loadedPage2!!.isEnhanced)
            assertEquals("animevideo_v3_x2", loadedPage2.enhancedModelId)
            assertEquals(400, loadedPage2.width)
            assertEquals(600, loadedPage2.height)

            val loadedPage5 = succeedImgs[5]
            assertNotNull("Animated page 5 must decode straight from EnhanceDiskCache", loadedPage5)
            assertTrue(loadedPage5!!.isEnhanced)
            assertTrue(loadedPage5.animated)
            assertEquals("animevideo_v3_x2", loadedPage5.enhancedModelId)
            assertEquals(320, loadedPage5.width)
            assertEquals(240, loadedPage5.height)
            assertEquals(0, provider.decodeRequests)
            assertEquals(5, upscaleCount.get())

            // Cached disk entries must still respect updated high-res skip thresholds
            val strictThresholdCfg = EnhanceConfig(
                enabled = true,
                modelId = "animevideo_v3_x2",
                animatedModelId = "animevideo_v3_x2",
                scaleMode = EnhanceConfig.SCALE_MODE_2X,
                skipHighResThreshold = 150,
            )
            assertNull(diskCache.decodeBitmap(galleryKey, 2, "animevideo_v3_x2", strictThresholdCfg, 64L * 1024L * 1024L))
            val strictAnimCfg = EnhanceConfig(
                enabled = true,
                modelId = "animevideo_v3_x2",
                animatedModelId = "animevideo_v3_x2",
                scaleMode = EnhanceConfig.SCALE_MODE_2X,
                skipHighResThreshold = 100,
            )
            assertNull(diskCache.decodeImage(galleryKey, 5, "animevideo_v3_x2", strictAnimCfg, 64L * 1024L * 1024L))
        } finally {
            for (wrapper in succeedImgs.values) {
                wrapper.release()
            }
            provider.stop()
            manager.shutdownForTest()
        }
    }

    @Test
    fun activeBoundAnimatedPageEnhancesRevertsWithoutSpinnerAndSwitchesModelsFromDiskSource() {
        val context: Context = RuntimeEnvironment.getApplication()
        val sandbox = tempFolder.newFolder("anim_bound_flow")
        val fakeManifest = """
            {"schemaVersion":1,"models":[
              {"id":"animevideo_v3_x2","displayName":"ModelA","assetPath":"enhance_models/a.onnx","scale":2,"tileSize":256,"overlap":16,"sizeBytes":1,"sha256":"","isDefault":true},
              {"id":"animejanai_compact_x2","displayName":"ModelB","assetPath":"enhance_models/b.onnx","scale":2,"tileSize":256,"overlap":16,"sizeBytes":1,"sha256":"","isDefault":false}
            ]}
        """.trimIndent()
        val registry = EnhanceModelRegistry(
            builtinDir = File(sandbox, "builtin"),
            customDir = File(sandbox, "custom"),
            epCacheDir = File(sandbox, "ep"),
            assetOpener = { ByteArrayInputStream(fakeManifest.toByteArray()) },
            headerInspector = {
                ParsedModelHeader(1, 1, true, true, longArrayOf(1, 3, 256, 256), longArrayOf(1, 3, 512, 512))
            },
        )
        val diskCache = EnhanceDiskCache(
            cacheDir = File(sandbox, "image_enhance"),
            maxSizeBytes = 32 * 1024 * 1024,
            compressFormatOverride = Bitmap.CompressFormat.PNG,
        )

        val upscaleCount = AtomicInteger(0)
        val fakeUpscaler = object : PageUpscaler {
            override fun upscale(
                srcBitmap: Bitmap,
                spec: EnhanceModelSpec,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
                targetScale: Int,
            ): UpscaleOutcome {
                upscaleCount.incrementAndGet()
                val s = targetScale.coerceIn(2, 4)
                val out = Bitmap.createBitmap(srcBitmap.width * s, srcBitmap.height * s, Bitmap.Config.ARGB_8888)
                out.eraseColor(Color.MAGENTA)
                return UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 3L, 1, spec.id, s)
            }

            override fun releaseSession() {}
            override fun close() {}
        }

        val vfiFlowCalls = AtomicInteger(0)
        val fakeVfi = object : FrameInterpolator {
            override fun estimateFlowAndMask(
                prevSrc: Bitmap,
                curSrc: Bitmap,
                timestep: Float,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
            ): VfiFlowMaskField {
                vfiFlowCalls.incrementAndGet()
                return RifeVfiEngine.createConstantFlowField(16, -0.02f, 0f, 0.02f, 0f, 0.5f)
            }
            override fun close() {}
        }

        val manager = ImageEnhanceManager(context, fakeUpscaler, registry, diskCache, fakeVfi)
        manager.updateConfig(
            EnhanceConfig(
                enabled = true,
                modelId = "animevideo_v3_x2",
                animatedModelId = "animevideo_v3_x2",
                scaleMode = EnhanceConfig.SCALE_MODE_2X,
                preloadCount = 0,
            ),
        )

        val animBytes = buildJvmAnimBytes(width = 120, height = 80, frameColors = intArrayOf(Color.RED, Color.BLUE))
        val pendingIdle = ArrayList<GLRoot.OnGLIdleListener>()
        val stubRoot = createStubRoot(context, pendingIdle)
        val galleryKey = "test-anim-bound"

        lateinit var providerRef: GalleryProvider
        val decodeRequests = AtomicInteger(0)
        providerRef = object : GalleryProvider() {
            override fun resolveEnhanceManager(): ImageEnhanceManager = manager
            override fun getGalleryCacheKey(): String = galleryKey
            override fun isPageAvailableOnDisk(index: Int): Boolean = index == 0
            override fun readPageBytesFromDiskForPreEnhance(index: Int, maxBytes: Int): ByteArray? =
                if (index == 0) animBytes else null
            override fun size(): Int = 1
            override fun onRequest(index: Int) {
                decodeRequests.incrementAndGet()
                if (index == 0) {
                    val reloaded = Image.decodeAnimatedPreScaled(animBytes)!!
                    notifyPageSucceed(0, reloaded)
                }
            }
            override fun onForceRequest(index: Int) {}
            override fun onCancelRequest(index: Int) {}
            override fun getError(): String? = null
        }

        val waitCount = AtomicInteger(0)
        var lastSucceed: ImageWrapper? = null
        var lastEnhanced: ImageWrapper? = null
        val listener = object : GalleryProvider.Listener {
            override fun onDataChanged() {}
            override fun onPageWait(index: Int) {
                if (!providerRef.isSilentReload(index)) {
                    waitCount.incrementAndGet()
                }
            }
            override fun onPagePercent(index: Int, percent: Float) {}
            override fun onPageSucceed(index: Int, image: ImageWrapper) {
                image.obtain()
                lastSucceed?.release()
                lastSucceed = image
            }
            override fun onPageEnhanced(index: Int, image: ImageWrapper) {
                image.obtain()
                lastEnhanced?.release()
                lastEnhanced = image
            }
            override fun onRefreshBoundPages() {
                providerRef.refreshBoundPageForEnhanceChange(0)
            }
            override fun onPageFailed(index: Int, error: String?) {}
            override fun onDataChanged(index: Int) {}
        }

        providerRef.start()
        providerRef.setGLRoot(stubRoot)
        providerRef.setListener(listener)

        try {
            val origAnim = Image.decodeAnimatedPreScaled(animBytes)!!
            providerRef.notifyPageSucceed(0, origAnim)

            val deadline1 = System.currentTimeMillis() + 5000L
            while ((lastEnhanced == null || !diskCache.contain(galleryKey, 0, "animevideo_v3_x2")) &&
                System.currentTimeMillis() < deadline1
            ) {
                drainPendingIdle(pendingIdle)
                Thread.sleep(10)
            }

            assertNotNull(lastSucceed)
            assertTrue(lastSucceed!!.animated)
            assertNotNull(lastEnhanced)
            assertTrue(lastEnhanced!!.animated)
            assertTrue(lastEnhanced!!.isEnhanced)
            assertEquals("animevideo_v3_x2", lastEnhanced!!.enhancedModelId)
            assertEquals(240, lastEnhanced!!.width)
            assertEquals(160, lastEnhanced!!.height)
            assertNull("Animated page must never sit in mImageCache", providerRef.getCachedImageForTest(0))
            assertEquals(2, upscaleCount.get())

            // Toggle OFF: silent reload reverts 2x -> 1x animated in-place with zero non-silent spinner
            lastEnhanced?.release()
            lastEnhanced = null
            manager.updateConfig(EnhanceConfig(enabled = false))
            providerRef.onEnhanceConfigChanged()

            val deadline2 = System.currentTimeMillis() + 5000L
            while (lastEnhanced == null && System.currentTimeMillis() < deadline2) {
                drainPendingIdle(pendingIdle)
                Thread.sleep(10)
            }
            assertEquals(0, waitCount.get())
            assertEquals(1, decodeRequests.get())
            assertNotNull(lastEnhanced)
            assertTrue(lastEnhanced!!.animated)
            assertFalse(lastEnhanced!!.isEnhanced)
            assertEquals(120, lastEnhanced!!.width)
            assertEquals(80, lastEnhanced!!.height)

            // Switch ON to Model B while currently 1x animated -> enhances from 1x disk source without onRequest
            lastEnhanced?.release()
            lastEnhanced = null
            manager.updateConfig(
                EnhanceConfig(
                    enabled = true,
                    modelId = "animejanai_compact_x2",
                    animatedModelId = "animejanai_compact_x2",
                    scaleMode = EnhanceConfig.SCALE_MODE_2X,
                    preloadCount = 0,
                ),
            )
            providerRef.onEnhanceConfigChanged()

            val deadline3 = System.currentTimeMillis() + 5000L
            while ((lastEnhanced == null || !diskCache.contain(galleryKey, 0, "animejanai_compact_x2")) &&
                System.currentTimeMillis() < deadline3
            ) {
                drainPendingIdle(pendingIdle)
                Thread.sleep(10)
            }
            assertEquals(1, decodeRequests.get())
            assertNotNull(lastEnhanced)
            assertTrue(lastEnhanced!!.animated)
            assertTrue(lastEnhanced!!.isEnhanced)
            assertEquals("animejanai_compact_x2", lastEnhanced!!.enhancedModelId)
            assertEquals(240, lastEnhanced!!.width)
            assertEquals(160, lastEnhanced!!.height)
            assertEquals(4, upscaleCount.get())
        } finally {
            lastSucceed?.release()
            lastEnhanced?.release()
            providerRef.stop()
            manager.shutdownForTest()
        }
    }

    @Test
    fun animatedPayloadAbove10MiBPassesLookaheadWhileStaticAbove10MiBIsSkipped() {
        val over10MiBSize = ImageSizeGuard.MAX_UNSCALED_SOURCE_BYTES + 512 * 1024

        // 1. Verify GalleryProvider.readStreamUpTo enforces 10 MiB on static streams and upgrades to 64 MiB for animated streams.
        val gifRaw = buildTwoFrameGif(width = 480, height = 704)
        val over10MiBGif = gifRaw.copyOf(over10MiBSize)
        val readGif = GalleryProvider.readStreamUpTo(
            ByteArrayInputStream(over10MiBGif),
            ImageSizeGuard.MAX_UNSCALED_SOURCE_BYTES,
            ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES,
        )
        assertEquals(over10MiBSize, readGif.size)

        val staticPng = encodeSamplePng(200, 300).copyOf(over10MiBSize)
        val readStatic = GalleryProvider.readStreamUpTo(
            ByteArrayInputStream(staticPng),
            ImageSizeGuard.MAX_UNSCALED_SOURCE_BYTES,
            ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES,
        )
        assertTrue(readStatic.isEmpty())

        // 2. End-to-end lookahead test on > 10 MiB animated EHANIM1 payload vs > 10 MiB static payload
        val context: Context = RuntimeEnvironment.getApplication()
        val sandbox = tempFolder.newFolder("lookahead_over10mb")
        val fakeManifest = """
            {"schemaVersion":1,"models":[
              {"id":"animevideo_v3_x2","displayName":"ModelA","assetPath":"enhance_models/a.onnx","scale":2,"tileSize":256,"overlap":16,"sizeBytes":1,"sha256":"","isDefault":true}
            ]}
        """.trimIndent()
        val registry = EnhanceModelRegistry(
            builtinDir = File(sandbox, "builtin"),
            customDir = File(sandbox, "custom"),
            epCacheDir = File(sandbox, "ep"),
            assetOpener = { ByteArrayInputStream(fakeManifest.toByteArray()) },
            headerInspector = {
                ParsedModelHeader(1, 1, true, true, longArrayOf(1, 3, 256, 256), longArrayOf(1, 3, 512, 512))
            },
        )
        val diskCache = EnhanceDiskCache(
            cacheDir = File(sandbox, "image_enhance"),
            maxSizeBytes = 32 * 1024 * 1024,
            compressFormatOverride = Bitmap.CompressFormat.PNG,
        )
        val upscaleCount = AtomicInteger(0)
        val fakeUpscaler = object : PageUpscaler {
            override fun upscale(
                srcBitmap: Bitmap,
                spec: EnhanceModelSpec,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
                targetScale: Int,
            ): UpscaleOutcome {
                upscaleCount.incrementAndGet()
                val s = targetScale.coerceIn(2, 4)
                val out = Bitmap.createBitmap(srcBitmap.width * s, srcBitmap.height * s, Bitmap.Config.ARGB_8888)
                out.eraseColor(Color.CYAN)
                return UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 2L, 1, spec.id, s)
            }
            override fun releaseSession() {}
            override fun close() {}
        }
        val vfiFlowCalls = AtomicInteger(0)
        val fakeVfi = object : FrameInterpolator {
            override fun estimateFlowAndMask(
                prevSrc: Bitmap,
                curSrc: Bitmap,
                timestep: Float,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
            ): VfiFlowMaskField {
                vfiFlowCalls.incrementAndGet()
                return RifeVfiEngine.createConstantFlowField(16, -0.02f, 0f, 0.02f, 0f, 0.5f)
            }
            override fun close() {}
        }

        val manager = ImageEnhanceManager(context, fakeUpscaler, registry, diskCache, fakeVfi)
        manager.updateConfig(
            EnhanceConfig(
                enabled = true,
                modelId = "animevideo_v3_x2",
                animatedModelId = "animevideo_v3_x2",
                scaleMode = EnhanceConfig.SCALE_MODE_2X,
                preloadCount = 3,
            ),
        )

        val animOver10MiB = buildJvmAnimBytes(
            width = 120,
            height = 80,
            frameColors = intArrayOf(Color.RED, Color.BLUE),
        ).copyOf(over10MiBSize)
        val staticOver10MiB = ByteArray(over10MiBSize) { idx -> if (idx < staticPng.size) staticPng[idx] else 0 }

        val pendingIdle = ArrayList<GLRoot.OnGLIdleListener>()
        val stubRoot = createStubRoot(context, pendingIdle)
        val galleryKey = "test-over10mb-lookahead"
        val provider = object : GalleryProvider() {
            override fun resolveEnhanceManager(): ImageEnhanceManager = manager
            override fun getGalleryCacheKey(): String = galleryKey
            override fun isPageAvailableOnDisk(index: Int): Boolean = index in 0..2
            override fun readPageBytesFromDiskForPreEnhance(
                index: Int,
                staticMaxBytes: Int,
                animatedMaxBytes: Int,
            ): ByteArray? = when (index) {
                1 -> readStreamUpTo(ByteArrayInputStream(animOver10MiB), staticMaxBytes, animatedMaxBytes)
                2 -> readStreamUpTo(ByteArrayInputStream(staticOver10MiB), staticMaxBytes, animatedMaxBytes)
                else -> null
            }
            override fun size(): Int = 3
            override fun onRequest(index: Int) {}
            override fun onForceRequest(index: Int) {}
            override fun onCancelRequest(index: Int) {}
            override fun getError(): String? = null
        }

        provider.start()
        provider.setGLRoot(stubRoot)
        try {
            provider.setCurrentReadingIndex(0)
            val deadline = System.currentTimeMillis() + 5000L
            while (
                System.currentTimeMillis() < deadline &&
                !(diskCache.contain(galleryKey, 1, "animevideo_v3_x2", EnhanceConfig.FIXED_SCALE, true) && manager.scheduler.pendingCount() == 0)
            ) {
                Thread.sleep(20)
            }
            assertTrue(
                "Animated >10 MiB container must pass lookahead under default VFI key",
                diskCache.contain(galleryKey, 1, "animevideo_v3_x2", EnhanceConfig.FIXED_SCALE, true),
            )
            assertFalse("Static >10 MiB image must still be skipped", diskCache.contain(galleryKey, 2, "animevideo_v3_x2"))
            assertEquals(2, upscaleCount.get())
        } finally {
            provider.stop()
            manager.shutdownForTest()
        }
    }

    @Test
    fun dualModelRoutingSmartScaleAndPreEnhancedPageBadgeMetadata() {
        val context: Context = RuntimeEnvironment.getApplication()
        val sandbox = tempFolder.newFolder("dual_model_badge")
        val fakeManifest = """
            {"schemaVersion":2,"defaultModelId":"static_fam","defaultAnimatedModelId":"anim_fam","models":[
              {"id":"static_x4","familyId":"static_fam","familyName":"StaticFamily","familyNameZh":"StaticFamily","recommendedFor":"static","displayName":"Static 4x","assetPath":"enhance_models/s4.onnx","scale":4,"tileSize":128,"overlap":12,"sizeBytes":1,"sha256":"","isDefault":true},
              {"id":"anim_x4","familyId":"anim_fam","familyName":"AnimFamily","familyNameZh":"AnimFamily","recommendedFor":"animated","displayName":"Anim 4x","assetPath":"enhance_models/a4.onnx","scale":4,"tileSize":128,"overlap":12,"sizeBytes":1,"sha256":"","isDefault":false}
            ]}
        """.trimIndent()
        val registry = EnhanceModelRegistry(
            builtinDir = File(sandbox, "builtin"),
            customDir = File(sandbox, "custom"),
            epCacheDir = File(sandbox, "ep"),
            assetOpener = { ByteArrayInputStream(fakeManifest.toByteArray()) },
            headerInspector = {
                ParsedModelHeader(1, 1, true, true, longArrayOf(1, 3, 128, 128), longArrayOf(1, 3, 512, 512))
            },
        )
        val diskCache = EnhanceDiskCache(
            cacheDir = File(sandbox, "image_enhance"),
            maxSizeBytes = 32 * 1024 * 1024,
            compressFormatOverride = Bitmap.CompressFormat.PNG,
        )

        val invokedModels = ArrayList<Pair<String, Int>>()
        val fakeUpscaler = object : PageUpscaler {
            override fun upscale(
                srcBitmap: Bitmap,
                spec: EnhanceModelSpec,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
                targetScale: Int,
            ): UpscaleOutcome {
                val s = targetScale.coerceIn(2, 4)
                synchronized(invokedModels) { invokedModels.add(spec.id to s) }
                val out = Bitmap.createBitmap(srcBitmap.width * s, srcBitmap.height * s, Bitmap.Config.ARGB_8888)
                out.eraseColor(Color.YELLOW)
                return UpscaleOutcome.Success(out, EnhanceBackend.ORT_CPU, 2L, 1, spec.id, s)
            }
            override fun releaseSession() {}
            override fun close() {}
        }

        val vfiFlowCalls = AtomicInteger(0)
        val fakeVfi = object : FrameInterpolator {
            override fun estimateFlowAndMask(
                prevSrc: Bitmap,
                curSrc: Bitmap,
                timestep: Float,
                perfMode: String,
                isCancelled: () -> Boolean,
                onFirstCompileNotice: (() -> Unit)?,
            ): VfiFlowMaskField {
                vfiFlowCalls.incrementAndGet()
                return RifeVfiEngine.createConstantFlowField(16, -0.02f, 0f, 0.02f, 0f, 0.5f)
            }
            override fun close() {}
        }

        val manager = ImageEnhanceManager(context, fakeUpscaler, registry, diskCache, fakeVfi)
        // Also verify passing a child model spec ID ("static_x4") normalizes to its family ("static_fam")
        // without causing GalleryProvider.isEnhanceJobStale() to discard enhanced outputs!
        manager.updateConfig(
            EnhanceConfig(
                enabled = true,
                modelId = "static_x4",
                animatedModelId = "anim_fam",
                scaleMode = EnhanceConfig.SCALE_MODE_AUTO,
                preloadCount = 0,
            ),
        )
        assertEquals("static_fam", manager.getConfig().modelId)

        val animBytes = buildJvmAnimBytes(width = 80, height = 60, frameColors = intArrayOf(Color.RED, Color.BLUE))
        val pendingIdle = ArrayList<GLRoot.OnGLIdleListener>()
        val stubRoot = createStubRoot(context, pendingIdle)
        lateinit var provider: GalleryProvider
        provider = object : GalleryProvider() {
            override fun resolveEnhanceManager(): ImageEnhanceManager = manager
            override fun getGalleryCacheKey(): String = "test-dual-badge"
            override fun isPageAvailableOnDisk(index: Int): Boolean = index == 1
            override fun readPageBytesFromDiskForPreEnhance(
                index: Int,
                staticMaxBytes: Int,
                animatedMaxBytes: Int,
            ): ByteArray? = if (index == 1) animBytes else null
            override fun size(): Int = 3
            override fun onRequest(index: Int) {}
            override fun onForceRequest(index: Int) {}
            override fun onCancelRequest(index: Int) {}
            override fun getError(): String? = null
        }

        var lastSucceed: ImageWrapper? = null
        var lastEnhanced: ImageWrapper? = null
        val refreshCount = AtomicInteger(0)
        provider.setListener(object : GalleryProvider.Listener {
            override fun onDataChanged() {}
            override fun onPageWait(index: Int) {}
            override fun onPagePercent(index: Int, percent: Float) {}
            override fun onPageSucceed(index: Int, image: ImageWrapper) {
                image.obtain()
                lastSucceed?.release()
                lastSucceed = image
            }
            override fun onPageEnhanced(index: Int, image: ImageWrapper) {
                image.obtain()
                lastEnhanced?.release()
                lastEnhanced = image
            }
            override fun onRefreshBoundPages() {
                refreshCount.incrementAndGet()
                provider.refreshBoundPageForEnhanceChange(0)
                provider.refreshBoundPageForEnhanceChange(1)
            }
            override fun onPageFailed(index: Int, error: String?) {}
            override fun onDataChanged(index: Int) {}
        })

        provider.start()
        provider.setGLRoot(stubRoot)
        try {
            // 1) Static 200x150 under "auto" -> routes to static_x4 at 4x (800x600)
            val staticBmp = Bitmap.createBitmap(200, 150, Bitmap.Config.ARGB_8888)
            val staticOrig = Image.create(staticBmp)!!
            provider.notifyPageSucceed(0, staticOrig)
            val dl0 = System.currentTimeMillis() + 5000L
            while ((lastEnhanced == null || lastEnhanced?.enhancedScale != 4) && System.currentTimeMillis() < dl0) {
                drainPendingIdle(pendingIdle)
                Thread.sleep(10)
            }
            assertNotNull(lastEnhanced)
            assertEquals(800, lastEnhanced!!.width)
            assertEquals(600, lastEnhanced!!.height)
            assertEquals(4, lastEnhanced!!.enhancedScale)
            val info0 = provider.getPageEnhanceInfo(0)
            assertNotNull(info0)
            assertTrue(info0!!.enhanced)
            assertEquals("static_fam", info0.modelId)
            assertEquals(4, info0.scale)

            // 2) Switch Smart Scale -> "3": triggers onEnhanceConfigChanged & updates page 0 to 3x
            lastEnhanced?.release()
            lastEnhanced = null
            manager.updateConfig(
                EnhanceConfig(
                    enabled = true,
                    modelId = "static_fam",
                    animatedModelId = "anim_fam",
                    scaleMode = EnhanceConfig.SCALE_MODE_3X,
                    preloadCount = 0,
                ),
            )
            provider.onEnhanceConfigChanged()
            val dl03x = System.currentTimeMillis() + 5000L
            while ((lastEnhanced == null || lastEnhanced?.enhancedScale != 3) && System.currentTimeMillis() < dl03x) {
                drainPendingIdle(pendingIdle)
                Thread.sleep(10)
            }
            assertTrue("Scale switch must refresh bound page", refreshCount.get() >= 1)
            assertNotNull(lastEnhanced)
            assertEquals(600, lastEnhanced!!.width)
            assertEquals(450, lastEnhanced!!.height)
            assertEquals(3, provider.getPageEnhanceInfo(0)?.scale)

            // 3) Animated page 1 routes to animatedModelId ("anim_x4") at current 3x scale
            lastEnhanced?.release()
            lastEnhanced = null
            val animOrig = Image.decodeAnimatedPreScaled(animBytes)!!
            provider.notifyPageSucceed(1, animOrig)
            val dl1 = System.currentTimeMillis() + 5000L
            while ((lastEnhanced == null || !lastEnhanced!!.animated) && System.currentTimeMillis() < dl1) {
                drainPendingIdle(pendingIdle)
                Thread.sleep(10)
            }
            assertNotNull(lastEnhanced)
            assertTrue(lastEnhanced!!.animated)
            assertEquals(240, lastEnhanced!!.width)
            assertEquals(180, lastEnhanced!!.height)
            assertEquals(3, lastEnhanced!!.enhancedScale)
            assertTrue(lastEnhanced!!.isEnhancedFrameInterpolation)
            assertEquals("anim_fam", provider.getPageEnhanceInfo(1)?.modelId)
            assertEquals(true, provider.getPageEnhanceInfo(1)?.frameInterpolation)
            assertTrue(diskCache.contain("test-dual-badge", 1, "anim_fam", 3, frameInterpolation = true))
            synchronized(invokedModels) {
                assertTrue(invokedModels.any { it.first == "static_x4" && it.second == 4 })
                assertTrue(invokedModels.any { it.first == "static_x4" && it.second == 3 })
                assertTrue(invokedModels.any { it.first == "anim_x4" && it.second == 3 })
            }

            // 3b) Toggle VFI OFF -> refreshes animated page 1 to non-VFI without re-upscaling static page 0;
            //     then toggle VFI ON -> hits |vfi=1 disk cache with zero extra SR or VFI calls!
            val staticCallsBeforeVfiToggle = synchronized(invokedModels) {
                invokedModels.count { it.first.startsWith("static") }
            }
            lastEnhanced?.release()
            lastEnhanced = null
            manager.updateConfig(
                EnhanceConfig(
                    enabled = true,
                    modelId = "static_fam",
                    animatedModelId = "anim_fam",
                    scaleMode = EnhanceConfig.SCALE_MODE_3X,
                    preloadCount = 0,
                    frameInterpolation = false,
                ),
            )
            provider.onEnhanceConfigChanged()
            val dlVfiOff = System.currentTimeMillis() + 5000L
            while ((lastEnhanced == null || !lastEnhanced!!.animated || lastEnhanced!!.isEnhancedFrameInterpolation) &&
                System.currentTimeMillis() < dlVfiOff
            ) {
                drainPendingIdle(pendingIdle)
                Thread.sleep(10)
            }
            assertNotNull(lastEnhanced)
            assertFalse(lastEnhanced!!.isEnhancedFrameInterpolation)
            assertEquals(false, provider.getPageEnhanceInfo(1)?.frameInterpolation)
            assertTrue(diskCache.contain("test-dual-badge", 1, "anim_fam", 3, frameInterpolation = false))
            assertEquals(
                "Toggling VFI must never re-upscale static pages",
                staticCallsBeforeVfiToggle,
                synchronized(invokedModels) { invokedModels.count { it.first.startsWith("static") } },
            )

            val animCallsBeforeCacheHit = synchronized(invokedModels) {
                invokedModels.count { it.first.startsWith("anim") }
            }
            val vfiCallsBeforeCacheHit = vfiFlowCalls.get()
            lastEnhanced?.release()
            lastEnhanced = null
            manager.updateConfig(
                EnhanceConfig(
                    enabled = true,
                    modelId = "static_fam",
                    animatedModelId = "anim_fam",
                    scaleMode = EnhanceConfig.SCALE_MODE_3X,
                    preloadCount = 0,
                    frameInterpolation = true,
                ),
            )
            provider.onEnhanceConfigChanged()
            val dlVfiOn = System.currentTimeMillis() + 5000L
            while ((lastEnhanced == null || !lastEnhanced!!.animated || !lastEnhanced!!.isEnhancedFrameInterpolation) &&
                System.currentTimeMillis() < dlVfiOn
            ) {
                drainPendingIdle(pendingIdle)
                Thread.sleep(10)
            }
            assertNotNull(lastEnhanced)
            assertTrue(lastEnhanced!!.isEnhancedFrameInterpolation)
            assertEquals(true, provider.getPageEnhanceInfo(1)?.frameInterpolation)
            assertEquals(
                "Re-enabling VFI must hit |vfi=1 disk cache with zero extra SR inference",
                animCallsBeforeCacheHit,
                synchronized(invokedModels) { invokedModels.count { it.first.startsWith("anim") } },
            )
            assertEquals(vfiCallsBeforeCacheHit, vfiFlowCalls.get())

            // 4) Pre-enhanced offline gallery page 2 via notifyPreEnhancedPageSucceed skips NPU completely
            val callsBeforePre = synchronized(invokedModels) { invokedModels.size }
            val preBmp = Bitmap.createBitmap(300, 300, Bitmap.Config.ARGB_8888)
            val preImg = Image.create(preBmp)!!
            provider.notifyPreEnhancedPageSucceed(2, preImg, "realcugan_conservative", 3)
            val dl2 = System.currentTimeMillis() + 2000L
            while ((lastSucceed == null || lastSucceed?.enhancedModelId != "realcugan_conservative") && System.currentTimeMillis() < dl2) {
                drainPendingIdle(pendingIdle)
                Thread.sleep(10)
            }
            Thread.sleep(50)
            assertEquals("Pre-enhanced page must not invoke online NPU", callsBeforePre, synchronized(invokedModels) { invokedModels.size })
            val info2 = provider.getPageEnhanceInfo(2)
            assertNotNull(info2)
            assertTrue(info2!!.enhanced)
            assertEquals("realcugan_conservative", info2.modelId)
            assertEquals(3, info2.scale)
        } finally {
            lastSucceed?.release()
            lastEnhanced?.release()
            provider.stop()
            manager.shutdownForTest()
        }
    }

    private fun drainPendingIdle(pendingIdle: ArrayList<GLRoot.OnGLIdleListener>) {
        val batch = synchronized(pendingIdle) {
            val copy = ArrayList(pendingIdle)
            pendingIdle.clear()
            copy
        }
        for (task in batch) {
            task.onGLIdle(DummyGLCanvas(), false)
        }
    }

    private fun buildJvmAnimBytes(width: Int, height: Int, frameColors: IntArray): ByteArray {
        val enc = NativeAnimBridge.openEncoder(width, height, 0)!!
        enc.use { session ->
            var ts = 0
            for (color in frameColors) {
                val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
                bmp.eraseColor(color)
                assertTrue(session.addFrame(bmp, ts, 90))
                bmp.recycle()
                ts += 100
            }
            return session.finish(ts)!!
        }
    }

    private fun encodeSamplePng(w: Int, h: Int): ByteArray {
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.eraseColor(Color.WHITE)
        val out = ByteArrayOutputStream()
        assertTrue(bmp.compress(Bitmap.CompressFormat.PNG, 100, out))
        bmp.recycle()
        return out.toByteArray()
    }

    private fun buildTwoFrameGif(width: Int = 2, height: Int = 2): ByteArray {
        val out = ByteArrayOutputStream()
        out.write("GIF89a".toByteArray(Charsets.US_ASCII))
        out.write(byteArrayOf(
            (width and 0xFF).toByte(),
            ((width shr 8) and 0xFF).toByte(),
            (height and 0xFF).toByte(),
            ((height shr 8) and 0xFF).toByte(),
            0x00,
            0,
            0,
        ))
        repeat(2) {
            out.write(0x2C)
            out.write(byteArrayOf(0, 0, 0, 0, 1, 0, 1, 0, 0x00))
            out.write(0x02)
            out.write(0x02)
            out.write(byteArrayOf(0x4C, 0x01))
            out.write(0x00)
        }
        out.write(0x3B)
        return out.toByteArray()
    }

    private fun createStubRoot(
        context: Context,
        pendingIdle: ArrayList<GLRoot.OnGLIdleListener>,
    ): GLRoot = object : GLRoot {
        override fun addOnGLIdleListener(listener: GLRoot.OnGLIdleListener) {
            synchronized(pendingIdle) { pendingIdle.add(listener) }
        }
        override fun registerLaunchedAnimation(animation: CanvasAnimation) {}
        override fun requestLayoutContentPane() {}
        override fun requestRender() {}
        override fun requestRenderForced() {}
        override fun setContentPane(content: GLView?) {}
        override fun lockRenderThread() {}
        override fun unlockRenderThread() {}
        override fun setOrientationSource(source: OrientationSource?) {}
        override fun getDisplayRotation(): Int = 0
        override fun getCompensation(): Int = 0
        override fun getCompensationMatrix(): Matrix = Matrix()
        override fun freeze() {}
        override fun unfreeze() {}
        override fun setLightsOutMode(enabled: Boolean) {}
        override fun getContext(): Context = context
        override fun getWidth(): Int = 1080
        override fun getHeight(): Int = 1920
    }

    private fun createTexture(w: Int, h: Int, modelId: String?): ImageTexture {
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val img = Image.create(bmp)!!
        val wrapper = ImageWrapper(img, modelId)
        assertTrue(wrapper.obtain())
        return ImageTexture(wrapper)
    }

    private class DummyGLCanvas : GLCanvas {
        override fun setSize(width: Int, height: Int) {}
        override fun clearBuffer() {}
        override fun clearBuffer(rgba: FloatArray?) {}
        override fun setAlpha(alpha: Float) {}
        override fun getAlpha(): Float = 1f
        override fun multiplyAlpha(alpha: Float) {}
        override fun translate(x: Float, y: Float, z: Float) {}
        override fun translate(x: Float, y: Float) {}
        override fun scale(sx: Float, sy: Float, sz: Float) {}
        override fun rotate(angle: Float, x: Float, y: Float, z: Float) {}
        override fun multiplyMatrix(matrix: FloatArray?, offset: Int) {}
        override fun save() {}
        override fun save(saveFlags: Int) {}
        override fun restore() {}
        override fun drawLine(x1: Float, y1: Float, x2: Float, y2: Float, paint: com.hippo.lib.glview.glrenderer.GLPaint?) {}
        override fun drawRect(x1: Float, y1: Float, x2: Float, y2: Float, paint: com.hippo.lib.glview.glrenderer.GLPaint?) {}
        override fun drawOval(cx: Float, cy: Float, radiusX: Float, radiusY: Float, paint: com.hippo.lib.glview.glrenderer.GLPaint?) {}
        override fun drawArc(cx: Float, cy: Float, radiusX: Float, radiusY: Float, sweepAngle: Float, paint: com.hippo.lib.glview.glrenderer.GLPaint?) {}
        override fun fillRect(x: Float, y: Float, width: Float, height: Float, color: Int) {}
        override fun fillOval(cx: Float, cy: Float, radiusX: Float, radiusY: Float, color: Int) {}
        override fun fillSector(cx: Float, cy: Float, radiusX: Float, radiusY: Float, sweepAngle: Float, color: Int) {}
        override fun drawTexture(texture: com.hippo.lib.glview.glrenderer.BasicTexture?, x: Int, y: Int, width: Int, height: Int) {}
        override fun drawMesh(tex: com.hippo.lib.glview.glrenderer.BasicTexture?, x: Int, y: Int, xyBuffer: Int, uvBuffer: Int, indexBuffer: Int, indexCount: Int) {}
        override fun drawTexture(texture: com.hippo.lib.glview.glrenderer.BasicTexture?, source: RectF?, target: RectF?) {}
        override fun drawTexture(texture: com.hippo.lib.glview.glrenderer.BasicTexture?, mTextureTransform: FloatArray?, x: Int, y: Int, w: Int, h: Int) {}
        override fun drawMixed(from: com.hippo.lib.glview.glrenderer.BasicTexture?, toColor: Int, ratio: Float, x: Int, y: Int, w: Int, h: Int) {}
        override fun drawMixed(from: com.hippo.lib.glview.glrenderer.BasicTexture?, toColor: Int, ratio: Float, src: RectF?, target: RectF?) {}
        override fun unloadTexture(texture: com.hippo.lib.glview.glrenderer.BasicTexture?): Boolean = false
        override fun deleteBuffer(bufferId: Int) {}
        override fun deleteRecycledResources() {}
        override fun dumpStatisticsAndClear() {}
        override fun beginRenderTarget(texture: com.hippo.lib.glview.glrenderer.RawTexture?) {}
        override fun endRenderTarget() {}
        override fun getGLId(): com.hippo.lib.glview.glrenderer.GLId? = null
        override fun setTextureParameters(texture: com.hippo.lib.glview.glrenderer.BasicTexture?) {}
        override fun initializeTextureSize(texture: com.hippo.lib.glview.glrenderer.BasicTexture?, format: Int, type: Int) {}
        override fun initializeTexture(texture: com.hippo.lib.glview.glrenderer.BasicTexture?, bitmap: Bitmap?) {}
        override fun texSubImage2D(texture: com.hippo.lib.glview.glrenderer.BasicTexture?, xOffset: Int, yOffset: Int, bitmap: Bitmap?, format: Int, type: Int) {}
        override fun uploadBuffer(data: java.nio.FloatBuffer?): Int = 0
        override fun uploadBuffer(data: java.nio.ByteBuffer?): Int = 0
        override fun recoverFromLightCycle() {}
        override fun getBounds(bounds: android.graphics.Rect?, x: Int, y: Int, width: Int, height: Int) {}
    }
}
