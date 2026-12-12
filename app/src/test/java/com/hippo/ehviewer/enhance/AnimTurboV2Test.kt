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
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import com.hippo.lib.glgallery.GalleryProvider
import com.hippo.lib.glview.anim.CanvasAnimation
import com.hippo.lib.glview.image.ImageWrapper
import com.hippo.lib.glview.view.GLRoot
import com.hippo.lib.glview.view.GLView
import com.hippo.lib.glview.view.OrientationSource
import com.hippo.lib.image.Image
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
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
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class AnimTurboV2Test {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @After
    fun tearDown() {
        NativeAnimBridge.testGifDecoderHook = null
    }

    @Test
    fun threeStageStreamingPipelinePreservesVfrAndCancelsCleanlyMidFlight() {
        val w = 160
        val h = 128
        val delays = intArrayOf(40, 75, 50, 90, 60, 85)
        val frames = List(delays.size) { idx ->
            JvmDecodedFrame(renderScene1x(w, h, spriteX = 24 + idx * 8, spriteY = 32), delays[idx])
        }
        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(w, h, frames.size, loopCount = 0, format = AnimHeader.FORMAT_GIF) to frames
        }

        val spec = testSpec2x(tileSize = 128, overlap = 8)
        val upscaler = SimpleIdentity2xPageUpscaler()
        val outMp4 = tempFolder.newFile("v2_pipeline.mp4")
        val outcome = AnimatedPageUpscaler.upscaleToFile(
            outputFile = outMp4,
            sourceBytes = minimalGifHeader(w, h),
            defaultModelId = spec.familyId,
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { fw, fh, fc, _ ->
                ImageSizeGuard.evaluate(
                    EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
                    fw,
                    fh,
                    animated = true,
                    wasDownsampled = false,
                    frameCount = fc,
                )
            },
            upscaleFrameSync = { _, _ -> error("Expected tileUpscaler path") },
            isCancelled = { false },
            tileUpscaler = upscaler,
            modelSpec = spec,
            targetScale = 2,
            frameInterpolation = false,
        )

        assertTrue("Expected Success, got $outcome", outcome is AnimatedUpscaleOutcome.Success)
        val ok = outcome as AnimatedUpscaleOutcome.Success
        assertEquals(w * 2, ok.width)
        assertEquals(h * 2, ok.height)
        assertEquals(frames.size, ok.encodedFrames)
        assertTrue("Output file should be non-empty", outMp4.length() > 0L)

        // Mid-flight cancellation on frame 2 must unwind both Stage 1 prefetcher & Stage 3 encoder cleanly
        val cancelFlag = AtomicBoolean(false)
        val cancelUpscaler = SimpleIdentity2xPageUpscaler(onInferCall = { callIdx ->
            if (callIdx >= 2) cancelFlag.set(true)
        })
        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(w, h, frames.size, loopCount = 0, format = AnimHeader.FORMAT_GIF) to frames
        }
        val cancelOut = tempFolder.newFile("v2_cancelled.mp4")
        val cancelledOutcome = AnimatedPageUpscaler.upscaleToFile(
            outputFile = cancelOut,
            sourceBytes = minimalGifHeader(w, h),
            defaultModelId = spec.familyId,
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { fw, fh, fc, _ ->
                ImageSizeGuard.evaluate(
                    EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
                    fw,
                    fh,
                    animated = true,
                    wasDownsampled = false,
                    frameCount = fc,
                )
            },
            upscaleFrameSync = { _, _ -> error("Expected tileUpscaler path") },
            isCancelled = { cancelFlag.get() },
            tileUpscaler = cancelUpscaler,
            modelSpec = spec,
            targetScale = 2,
            frameInterpolation = false,
        )
        assertEquals(AnimatedUpscaleOutcome.Cancelled, cancelledOutcome)
    }

    @Test
    fun perBlockGoldenMultiRefRecoversDisoccludedTexturedBackgroundWithZeroResidualTiles() {
        val w = 384
        val h = 256
        // Textured static background (so plain clamping or wrong MV would fail SAD badly)
        val f0 = renderRichTexturedScene(w, h, spriteX = 32, spriteY = 64, spriteW = 96, spriteH = 96)
        // Frame 1: sprite jumps to x = 160..256 (exposing 32..128 in Slot 1, occluding 160..256)
        val f1 = renderRichTexturedScene(w, h, spriteX = 160, spriteY = 64, spriteW = 96, spriteH = 96)
        // Frame 2: sprite shifts right by +16 to x = 176..272.
        // Disoccluded strip x = 160..176 was occluded in Slot 1 (f1) ONLY, and visible in Slot 0 Golden (f0)!
        val f2 = renderRichTexturedScene(w, h, spriteX = 176, spriteY = 64, spriteW = 96, spriteH = 96)

        val bmp0 = bitmapFromArgb(w, h, f0)
        val bmp1 = bitmapFromArgb(w, h, f1)
        val bmp2 = bitmapFromArgb(w, h, f2)
        val tilePlan = TilePlan.create(w, h, 192, 16, scale = 2)

        ReferenceFrameRing.create(w, h, scale = 2).use { ring ->
            // Populate Slot 0 (Golden F0)
            val slot0 = ring.acquireTargetForFullKeyframe()
            TemporalFrameAnalyzer.copyOrShiftBitmap(bmp0, slot0.anchorSrc, 0, 0)
            populateNearest2x(f0, w, h, slot0.refOut)
            slot0.signature = TemporalFrameAnalyzer.computeSignature(bmp0)
            slot0.populated = true
            ring.markLastEmitted(0)

            // Populate Slot 1 (Recent F1)
            val slot1 = ring.acquireTargetFromReference(0, 0, 0)
            TemporalFrameAnalyzer.copyOrShiftBitmap(bmp1, slot1.anchorSrc, 0, 0)
            populateNearest2x(f1, w, h, slot1.refOut)
            slot1.signature = TemporalFrameAnalyzer.computeSignature(bmp1)
            slot1.populated = true
            ring.markLastEmitted(1)

            // Plan Frame 2 against Ring {Slot 0 = Golden F0, Slot 1 = Recent F1}
            val plan2 = TemporalFrameAnalyzer.planFrame(
                curSrc = bmp2,
                curSignature = TemporalFrameAnalyzer.computeSignature(bmp2),
                ring = ring,
                format = AnimHeader.FORMAT_WEBP,
                tilePlan = tilePlan,
                allowCoalesce = true,
                enableGmeAndRoi = true,
            )

            val bm = plan2.blockMotion
            assertNotNull("Expected V2 BlockMotionPlan on F2, got $plan2", bm)
            assertTrue("Expected V2 8x8 lattice metadata on F2", bm!!.hasV2Lattice)
            val goldenBlocks = bm.refSlot8!!.count { it.toInt() == 0 }
            assertTrue(
                "Expected Golden Slot 0 disocclusion blocks to be selected (goldenBlocks=$goldenBlocks, altRef=${bm.altRefSlotIndex})",
                bm.altRefSlotIndex == 0 && goldenBlocks > 0,
            )
            assertTrue(
                "Golden disocclusion + sprite BMC should leave 0 NPU tiles (BlockMotionWarpOnly), got $plan2",
                plan2 is FrameExecutionPlan.BlockMotionWarpOnly,
            )
        }

        bmp0.recycle()
        bmp1.recycle()
        bmp2.recycle()
    }

    @Test
    fun highResLatticeHalfPelMotionCompensationWarpsCleanlyAt2x() {
        val w = 256
        val h = 256
        val hrW = w * 2
        val hrH = h * 2

        // Build a true 2x high-res canvas with a smooth high-contrast sprite and shift it by +1 HR pixel (+0.5px in 1x!)
        fun buildHrScene(hrShiftX: Int): IntArray {
            val out = IntArray(hrW * hrH) { Color.rgb(36, 42, 52) }
            val ox = 128 + hrShiftX
            val oy = 128
            for (ly in 0 until 192) {
                for (lx in 0 until 192) {
                    // Smooth spatial gradient + wave so 1/2-pel shift has distinct sub-pixel intermediate values
                    val r = (70 + (lx * 140) / 192).coerceIn(0, 255)
                    val g = (60 + (ly * 140) / 192).coerceIn(0, 255)
                    val b = (90 + ((lx + ly) * 110) / 384).coerceIn(0, 255)
                    out[(oy + ly) * hrW + (ox + lx)] = Color.rgb(r, g, b)
                }
            }
            return out
        }

        fun downsampleBox2x(hr: IntArray): IntArray {
            val dst = IntArray(w * h)
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val p00 = hr[(y * 2) * hrW + (x * 2)]
                    val p01 = hr[(y * 2) * hrW + (x * 2 + 1)]
                    val p10 = hr[(y * 2 + 1) * hrW + (x * 2)]
                    val p11 = hr[(y * 2 + 1) * hrW + (x * 2 + 1)]
                    val r = (Color.red(p00) + Color.red(p01) + Color.red(p10) + Color.red(p11) + 2) shr 2
                    val g = (Color.green(p00) + Color.green(p01) + Color.green(p10) + Color.green(p11) + 2) shr 2
                    val b = (Color.blue(p00) + Color.blue(p01) + Color.blue(p10) + Color.blue(p11) + 2) shr 2
                    dst[y * w + x] = Color.rgb(r, g, b)
                }
            }
            return dst
        }

        val hr0 = buildHrScene(hrShiftX = 0)
        // Shift by +3 HR pixels (+1.5 px in 1x space — strictly fractional half-pel!)
        val hr1 = buildHrScene(hrShiftX = 3)
        val bmp0 = bitmapFromArgb(w, h, downsampleBox2x(hr0))
        val bmp1 = bitmapFromArgb(w, h, downsampleBox2x(hr1))
        val tilePlan = TilePlan.create(w, h, 128, 8, scale = 2)

        ReferenceFrameRing.create(w, h, scale = 2).use { ring ->
            val slot0 = ring.acquireTargetForFullKeyframe()
            TemporalFrameAnalyzer.copyOrShiftBitmap(bmp0, slot0.anchorSrc, 0, 0)
            slot0.refOut.setPixels(hr0, 0, hrW, 0, 0, hrW, hrH)
            slot0.signature = TemporalFrameAnalyzer.computeSignature(bmp0)
            slot0.populated = true
            ring.markLastEmitted(0)

            val plan = TemporalFrameAnalyzer.planFrame(
                curSrc = bmp1,
                curSignature = TemporalFrameAnalyzer.computeSignature(bmp1),
                ring = ring,
                format = AnimHeader.FORMAT_WEBP,
                tilePlan = tilePlan,
                allowCoalesce = true,
                enableGmeAndRoi = true,
            )
            val bm = plan.blockMotion
            assertNotNull("Expected V2 sub-pel BMC plan, got $plan", bm)
            assertTrue("Expected V2 8x8 lattice metadata", bm!!.hasV2Lattice)
            val subPelBlocks = bm.hrMvX8!!.count { (it.toInt() and 1) != 0 }
            assertTrue(
                "Expected fractional 1/2-pel HR motion vectors (odd hrMvX), got subPelBlocks=$subPelBlocks",
                subPelBlocks > 0,
            )
            val target = ring.acquireTargetFromBlockMotion(plan.refSlotIndex, bm)
            assertTrue("Target slot anchorSrc must remain valid after lockstep sub-pel warp", target.anchorSrc.width == w)
        }

        bmp0.recycle()
        bmp1.recycle()
    }

    @Test
    fun dualSlidingRoiCoversTwoSeparatedMediumClustersBelowNaiveGridCost() {
        val w = 640
        val h = 640
        val tilePlan = TilePlan.create(w, h, tileSize = 256, overlapIn = 16, scale = 2)
        assertEquals(9, tilePlan.tileCount)

        val basePx = IntArray(w * h) { Color.rgb(32, 36, 44) }
        val modPx = basePx.copyOf()
        // Cluster A (144x144 > 128px half-tile so 2x2 quadrant atlas cannot hold it) spanning top-left 2x2 grid seam
        for (y in 88 until 232) {
            for (x in 88 until 232) {
                modPx[y * w + x] = Color.rgb(220, 70 + (x % 80), 90 + (y % 80))
            }
        }
        // Cluster B (144x144 > 128px half-tile) spanning bottom-right 2x2 grid seam
        for (y in 408 until 552) {
            for (x in 408 until 552) {
                modPx[y * w + x] = Color.rgb(60 + (x % 90), 210, 120 + (y % 70))
            }
        }

        val bmp0 = bitmapFromArgb(w, h, basePx)
        val bmp1 = bitmapFromArgb(w, h, modPx)
        ReferenceFrameRing.create(w, h, scale = 2).use { ring ->
            val s0 = ring.acquireTargetForFullKeyframe()
            TemporalFrameAnalyzer.copyOrShiftBitmap(bmp0, s0.anchorSrc, 0, 0)
            populateNearest2x(basePx, w, h, s0.refOut)
            s0.signature = TemporalFrameAnalyzer.computeSignature(bmp0)
            s0.populated = true
            ring.markLastEmitted(0)

            val diff = TemporalFrameAnalyzer.analyzeDiff(bmp1, s0.anchorSrc, AnimHeader.FORMAT_WEBP, 0, 0, 16)
            val naiveGrid = TemporalFrameAnalyzer.computeDirtyGridTiles(tilePlan, diff, 2, true)
            assertTrue("Naive grid should require >= 5 tiles, got ${naiveGrid.dirtyCount}", naiveGrid.dirtyCount >= 5)

            val plan = TemporalFrameAnalyzer.planFrame(
                curSrc = bmp1,
                curSignature = TemporalFrameAnalyzer.computeSignature(bmp1),
                ring = ring,
                format = AnimHeader.FORMAT_WEBP,
                tilePlan = tilePlan,
                allowCoalesce = true,
                enableGmeAndRoi = true,
            )
            assertTrue("Expected DualSlidingRoi (2 tiles), got $plan", plan is FrameExecutionPlan.DualSlidingRoi)
        }
        bmp0.recycle()
        bmp1.recycle()
    }

    @Test
    fun autoHierarchicalBFrameSynthesizes30FpsLinearMotionAndRepairsNovelFlash() {
        val w = 256
        val h = 192
        val spec = testSpec2x(tileSize = 128, overlap = 8)

        // 1) Pure linear sprite translation at 30ms (>= 33 fps): odd frame F1 is synthesized bidirectionally
        val linearFrames = List(5) { idx ->
            JvmDecodedFrame(
                renderScene1x(w, h, spriteX = 32 + idx * 8, spriteY = 48, flashOn = false),
                delayMs = 30,
            )
        }
        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(w, h, linearFrames.size, loopCount = 0, format = AnimHeader.FORMAT_GIF) to linearFrames
        }
        val linearUpscaler = SimpleIdentity2xPageUpscaler()
        val linearRes = AnimatedPageUpscaler.upscale(
            sourceBytes = minimalGifHeader(w, h),
            defaultModelId = spec.familyId,
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { fw, fh, fc, _ ->
                ImageSizeGuard.evaluate(
                    EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
                    fw,
                    fh,
                    animated = true,
                    wasDownsampled = false,
                    frameCount = fc,
                )
            },
            upscaleFrameSync = { _, _ -> error("Expected tileUpscaler") },
            isCancelled = { false },
            tileUpscaler = linearUpscaler,
            modelSpec = spec,
            targetScale = 2,
            frameInterpolation = false,
        )
        assertTrue("Expected Success on linear 30fps sequence, got $linearRes", linearRes is AnimatedUpscaleOutcome.Success)
        val linearOk = linearRes as AnimatedUpscaleOutcome.Success
        assertEquals(5, linearOk.encodedFrames)
        assertTrue(
            "30fps linear motion should infer only initial keyframe tiles (${linearOk.inferredTiles} vs baseline ${linearOk.baselineTiles})",
            linearOk.inferredTiles <= 6,
        )

        // 2) Novel 1-frame flash ONLY on odd frame F1: ground-truth residual check must invoke ROI repair on F1!
        val flashFrames = List(5) { idx ->
            JvmDecodedFrame(
                renderScene1x(w, h, spriteX = 32 + idx * 8, spriteY = 48, flashOn = (idx == 1)),
                delayMs = 30,
            )
        }
        NativeAnimBridge.testGifDecoderHook = {
            AnimHeader(w, h, flashFrames.size, loopCount = 0, format = AnimHeader.FORMAT_GIF) to flashFrames
        }
        val flashUpscaler = SimpleIdentity2xPageUpscaler()
        val flashRes = AnimatedPageUpscaler.upscale(
            sourceBytes = minimalGifHeader(w, h),
            defaultModelId = spec.familyId,
            checkSourceDownsample = false,
            screenWidth = 1080,
            screenHeight = 2400,
            evaluateGuard = { fw, fh, fc, _ ->
                ImageSizeGuard.evaluate(
                    EnhanceConfig(enabled = true, scaleMode = EnhanceConfig.SCALE_MODE_2X),
                    fw,
                    fh,
                    animated = true,
                    wasDownsampled = false,
                    frameCount = fc,
                )
            },
            upscaleFrameSync = { _, _ -> error("Expected tileUpscaler") },
            isCancelled = { false },
            tileUpscaler = flashUpscaler,
            modelSpec = spec,
            targetScale = 2,
            frameInterpolation = false,
        )
        assertTrue("Expected Success on flash sequence, got $flashRes", flashRes is AnimatedUpscaleOutcome.Success)
        val flashOk = flashRes as AnimatedUpscaleOutcome.Success
        assertEquals(5, flashOk.encodedFrames)
        assertTrue(
            "Novel flash on odd B-frame F1 must trigger residual NPU tile repair (${flashOk.inferredTiles} > ${linearOk.inferredTiles})",
            flashOk.inferredTiles > linearOk.inferredTiles,
        )
    }

    @Test
    fun packRoiPlansAndLocalFileMmapAsyncDiskCommitRoundTrip() {
        val roiA = RoiPlan(
            roiSrcX = 16,
            roiSrcY = 32,
            dstX = 48,
            dstY = 80,
            validX0 = 16,
            validY0 = 16,
            validW = 224,
            validH = 208,
            featherLeft = false,
            featherTop = true,
            featherRight = true,
            featherBottom = false,
            coreSrcX0 = 24,
            coreSrcY0 = 40,
            coreSrcX1 = 136,
            coreSrcY1 = 144,
            encoderDirtyX = 48,
            encoderDirtyY = 80,
            encoderDirtyW = 224,
            encoderDirtyH = 208,
        )
        val packed = NativeQnnBridge.packRoiPlans(listOf(roiA))
        assertEquals(NativeQnnBridge.ROI_PACK_STRIDE, packed.size)
        assertEquals(16, packed[0])
        assertEquals(32, packed[1])
        assertEquals(48, packed[2])
        assertEquals(80, packed[3])
        assertEquals(16, packed[4])
        assertEquals(16, packed[5])
        assertEquals(224, packed[6])
        assertEquals(208, packed[7])
        // featherTop (bit 1 = 2) | featherRight (bit 2 = 4) == 6
        assertEquals(6, packed[8])

        // Verify GalleryProvider local sourceFile zero-byte[] path + immediate viewport delivery + async EnhanceDiskCache commit
        val context: Context = RuntimeEnvironment.getApplication()
        val sandbox = tempFolder.newFolder("phase4_reader_mmap")
        val fakeManifest = """
            {"schemaVersion":1,"models":[
              {"id":"animevideo_v3_x2","displayName":"ModelA","assetPath":"enhance_models/a.onnx","scale":2,"tileSize":128,"overlap":8,"sizeBytes":1,"sha256":"","isDefault":true}
            ]}
        """.trimIndent()
        val registry = EnhanceModelRegistry(
            builtinDir = File(sandbox, "builtin"),
            customDir = File(sandbox, "custom"),
            epCacheDir = File(sandbox, "ep"),
            assetOpener = { ByteArrayInputStream(fakeManifest.toByteArray()) },
            headerInspector = {
                ParsedModelHeader(1, 1, true, true, longArrayOf(1, 3, 128, 128), longArrayOf(1, 3, 256, 256))
            },
        )
        val diskCache = EnhanceDiskCache(
            cacheDir = File(sandbox, "disk_cache"),
            maxSizeBytes = 16 * 1024 * 1024,
        )
        val manager = ImageEnhanceManager(context, SimpleIdentity2xPageUpscaler(), registry, diskCache, null)
        manager.updateConfig(
            EnhanceConfig(
                enabled = true,
                modelId = "animevideo_v3_x2",
                animatedModelId = "animevideo_v3_x2",
                scaleMode = EnhanceConfig.SCALE_MODE_2X,
                frameInterpolation = false,
                preloadCount = 0,
            ),
        )

        val animBytes = buildJvmAnimPayload(width = 96, height = 64)
        val localAnimFile = File(sandbox, "00000001.webp").apply { writeBytes(animBytes) }
        val streamReadCalls = AtomicInteger(0)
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

        val galleryKey = "dir:file:///phase4"
        val provider = object : GalleryProvider() {
            override fun resolveEnhanceManager(): ImageEnhanceManager = manager
            override fun getGalleryCacheKey(): String = galleryKey
            override fun isPageAvailableOnDisk(index: Int): Boolean = index == 0
            override fun getPageLocalFileForEnhance(index: Int): File? = if (index == 0) localAnimFile else null
            override fun readPageBytesFromDiskForPreEnhance(index: Int, maxBytes: Int): ByteArray? {
                streamReadCalls.incrementAndGet()
                return animBytes
            }
            override fun size(): Int = 1
            override fun onRequest(index: Int) {}
            override fun onForceRequest(index: Int) {}
            override fun onCancelRequest(index: Int) {}
            override fun getError(): String? = null
        }

        var deliveredEnhanced: ImageWrapper? = null
        provider.setListener(object : GalleryProvider.Listener {
            override fun onDataChanged() {}
            override fun onPageWait(index: Int) {}
            override fun onPagePercent(index: Int, percent: Float) {}
            override fun onPageSucceed(index: Int, image: ImageWrapper) {}
            override fun onPageEnhanced(index: Int, image: ImageWrapper) {
                image.obtain()
                deliveredEnhanced?.release()
                deliveredEnhanced = image
            }
            override fun onPageFailed(index: Int, error: String?) {}
            override fun onDataChanged(index: Int) {}
        })

        provider.start()
        provider.setGLRoot(stubRoot)
        try {
            val orig = Image.decodeAnimatedPreScaled(animBytes)!!
            provider.notifyPageSucceed(0, orig)
            val deadline = System.currentTimeMillis() + 5000L
            while (deliveredEnhanced == null && System.currentTimeMillis() < deadline) {
                val batch = synchronized(pendingIdle) {
                    val copy = ArrayList(pendingIdle)
                    pendingIdle.clear()
                    copy
                }
                for (task in batch) {
                    task.onGLIdle(null, false)
                }
                Thread.sleep(10)
            }
            assertNotNull("Expected enhanced animated page delivery", deliveredEnhanced)
            assertEquals(192, deliveredEnhanced!!.width)
            assertEquals(128, deliveredEnhanced!!.height)
            assertEquals(
                "Local file mmap path must bypass readPageBytesFromDiskForPreEnhance byte[] allocation",
                0,
                streamReadCalls.get(),
            )
            assertTrue(
                "EnhanceDiskCache must immediately report entry present via pending/committed registration",
                diskCache.contain(galleryKey, 0, "animevideo_v3_x2", 2, frameInterpolation = false),
            )
            val decodedCached = diskCache.decodeImage(
                galleryKey,
                0,
                "animevideo_v3_x2",
                manager.getConfig(),
                64L * 1024L * 1024L,
                2,
                false,
            )
            assertNotNull("EnhanceDiskCache decodeImage must succeed immediately during/after async commit", decodedCached)
            decodedCached?.recycle()
        } finally {
            deliveredEnhanced?.release()
            provider.stop()
            manager.shutdownForTest()
        }
    }

    private fun testSpec2x(tileSize: Int = 128, overlap: Int = 8): EnhanceModelSpec {
        return EnhanceModelSpec(
            id = "animejanai_ultracompact_x2",
            familyId = "animejanai_ultracompact",
            familyName = "AnimeJaNai UltraCompact",
            familyNameZh = "AnimeJaNai UltraCompact",
            recommendedFor = "animated",
            displayName = "AnimeJaNai UltraCompact 2x",
            displayNameZh = "AnimeJaNai UltraCompact 2x",
            description = "test",
            descriptionZh = "test",
            source = ModelSource.BUILTIN,
            assetPath = "enhance_models/aj_uc_x2.onnx",
            localFile = File("aj_uc_x2.onnx"),
            architecture = "srvgg",
            scale = 2,
            tileSize = tileSize,
            overlap = overlap,
            sizeBytes = 1L,
            sha256 = "",
            isDefault = false,
        )
    }

    private fun renderScene1x(
        w: Int,
        h: Int,
        spriteX: Int,
        spriteY: Int,
        flashOn: Boolean = false,
    ): IntArray {
        val px = IntArray(w * h) { Color.rgb(34, 40, 48) }
        val sw = 48
        val sh = 48
        for (ly in 0 until sh) {
            for (lx in 0 until sw) {
                val x = (spriteX + lx).coerceIn(0, w - 1)
                val y = (spriteY + ly).coerceIn(0, h - 1)
                px[y * w + x] = Color.rgb(
                    70 + ((lx * 29 + ly * 17) % 150),
                    60 + ((lx * 19 + ly * 31) % 150),
                    85 + ((lx * 23 + ly * 13) % 140),
                )
            }
        }
        if (flashOn) {
            for (y in 16 until 48) {
                for (x in 180 until 224) {
                    if (x < w && y < h) {
                        px[y * w + x] = Color.rgb(252, 240, 30)
                    }
                }
            }
        }
        return px
    }

    private fun renderRichTexturedScene(
        w: Int,
        h: Int,
        spriteX: Int,
        spriteY: Int,
        spriteW: Int,
        spriteH: Int,
    ): IntArray {
        val px = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            Color.rgb(
                35 + ((x * 17 + y * 11) % 70),
                45 + ((x * 13 + y * 23) % 70),
                55 + ((x * 29 + y * 7) % 70),
            )
        }
        for (ly in 0 until spriteH) {
            for (lx in 0 until spriteW) {
                val x = spriteX + lx
                val y = spriteY + ly
                if (x in 0 until w && y in 0 until h) {
                    px[y * w + x] = Color.rgb(
                        130 + ((lx * 37 + ly * 19) % 110),
                        90 + ((lx * 23 + ly * 43) % 120),
                        110 + ((lx * 41 + ly * 29) % 115),
                    )
                }
            }
        }
        return px
    }

    private fun populateNearest2x(src: IntArray, w: Int, h: Int, dst2x: Bitmap) {
        val outW = w * 2
        val outH = h * 2
        val out = IntArray(outW * outH) { idx ->
            val sx = (idx % outW) / 2
            val sy = (idx / outW) / 2
            src[sy * w + sx]
        }
        dst2x.setPixels(out, 0, outW, 0, 0, outW, outH)
    }

    private fun bitmapFromArgb(w: Int, h: Int, px: IntArray): Bitmap {
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            setPixels(px, 0, w, 0, 0, w, h)
        }
    }

    private fun minimalGifHeader(w: Int, h: Int): ByteArray {
        val out = ByteArrayOutputStream()
        out.write("GIF89a".toByteArray(Charsets.US_ASCII))
        out.write(
            byteArrayOf(
                (w and 0xFF).toByte(),
                ((w shr 8) and 0xFF).toByte(),
                (h and 0xFF).toByte(),
                ((h shr 8) and 0xFF).toByte(),
                0x00,
                0,
                0,
                0x3B,
            ),
        )
        return out.toByteArray()
    }

    private fun buildJvmAnimPayload(width: Int, height: Int): ByteArray {
        NativeAnimBridge.openEncoder(width, height, 0)!!.use { enc ->
            val b0 = bitmapFromArgb(width, height, renderScene1x(width, height, 12, 8))
            val b1 = bitmapFromArgb(width, height, renderScene1x(width, height, 20, 8))
            assertTrue(enc.addFrame(b0, 0, 60))
            assertTrue(enc.addFrame(b1, 60, 60))
            b0.recycle()
            b1.recycle()
            return enc.finish(120)!!
        }
    }

    private class SimpleIdentity2xPageUpscaler(
        private val onInferCall: ((Int) -> Unit)? = null,
    ) : PageUpscaler {
        private val inferCalls = AtomicInteger(0)

        override fun upscale(
            srcBitmap: Bitmap,
            spec: EnhanceModelSpec,
            perfMode: String,
            isCancelled: () -> Boolean,
            onFirstCompileNotice: (() -> Unit)?,
            targetScale: Int,
        ): UpscaleOutcome {
            val s = if (targetScale in 2..4) targetScale else spec.scale
            val dst = Bitmap.createBitmap(srcBitmap.width * s, srcBitmap.height * s, Bitmap.Config.ARGB_8888)
            val plan = FrameExecutionPlan.FullKeyframe()
            val res = upscaleInto(srcBitmap, dst, plan, spec, perfMode, isCancelled, onFirstCompileNotice, s)
            if (res !is UpscaleOutcome.Success) {
                dst.recycle()
            }
            return res
        }

        override fun upscaleInto(
            srcBitmap: Bitmap,
            dstBitmap: Bitmap,
            plan: FrameExecutionPlan,
            spec: EnhanceModelSpec,
            perfMode: String,
            isCancelled: () -> Boolean,
            onFirstCompileNotice: (() -> Unit)?,
            targetScale: Int,
        ): UpscaleOutcome {
            if (isCancelled()) return UpscaleOutcome.Cancelled
            val outScale = if (targetScale in 2..4) targetScale else spec.scale
            val ts = spec.tileSize
            val tileOut = ts * outScale
            val buf = ByteBuffer.allocateDirect(3 * ts * ts * 4).order(ByteOrder.nativeOrder())

            fun inferPatch(sx: Int, sy: Int): FloatArray {
                val c = inferCalls.incrementAndGet()
                onInferCall?.invoke(c)
                KotlinTileBlender.extractTileToNchwFloat(srcBitmap, buf, sx, sy, ts)
                val inPlane = ts * ts
                val inF = FloatArray(inPlane * 3)
                buf.position(0)
                buf.asFloatBuffer().get(inF)
                val outPlane = tileOut * tileOut
                val outF = FloatArray(outPlane * 3)
                for (ch in 0 until 3) {
                    val inOff = ch * inPlane
                    val outOff = ch * outPlane
                    for (y in 0 until ts) {
                        for (x in 0 until ts) {
                            val v = inF[inOff + y * ts + x]
                            for (dy in 0 until outScale) {
                                val row = outOff + (y * outScale + dy) * tileOut + x * outScale
                                for (dx in 0 until outScale) {
                                    outF[row + dx] = v
                                }
                            }
                        }
                    }
                }
                return outF
            }

            val wm = plan.writeMask
            val tiles = when (plan) {
                is FrameExecutionPlan.FullKeyframe -> {
                    val tp = TilePlan.create(srcBitmap.width, srcBitmap.height, ts, spec.overlap, scale = outScale)
                    var n = 0
                    KotlinTileBlender.blendFullGrid(tp, srcBitmap, dstBitmap, writeMask = wm) { sx, sy ->
                        n++
                        inferPatch(sx, sy)
                    }
                    n
                }
                is FrameExecutionPlan.SingleTileRoi -> {
                    val outF = inferPatch(plan.roi.roiSrcX, plan.roi.roiSrcY)
                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    KotlinTileBlender.blendRoi(plan.roi, ts, outF, srcBitmap, dstBitmap, outScale, spec.overlap, wm)
                    1
                }
                is FrameExecutionPlan.DualSlidingRoi -> {
                    for (r in arrayOf(plan.roi0, plan.roi1)) {
                        val outF = inferPatch(r.roiSrcX, r.roiSrcY)
                        if (isCancelled()) return UpscaleOutcome.Cancelled
                        KotlinTileBlender.blendRoi(r, ts, outF, srcBitmap, dstBitmap, outScale, spec.overlap, wm)
                    }
                    2
                }
                is FrameExecutionPlan.MultiTileRoiAtlas -> {
                    val c = inferCalls.incrementAndGet()
                    onInferCall?.invoke(c)
                    KotlinTileBlender.extractAtlasPatchesToNchwFloat(srcBitmap, buf, ts, plan.patches)
                    val inPlane = ts * ts
                    val inF = FloatArray(inPlane * 3)
                    buf.position(0)
                    buf.asFloatBuffer().get(inF)
                    val outPlane = tileOut * tileOut
                    val outF = FloatArray(outPlane * 3)
                    for (ch in 0 until 3) {
                        val inOff = ch * inPlane
                        val outOff = ch * outPlane
                        for (y in 0 until ts) {
                            for (x in 0 until ts) {
                                val v = inF[inOff + y * ts + x]
                                for (dy in 0 until outScale) {
                                    val row = outOff + (y * outScale + dy) * tileOut + x * outScale
                                    for (dx in 0 until outScale) {
                                        outF[row + dx] = v
                                    }
                                }
                            }
                        }
                    }
                    if (isCancelled()) return UpscaleOutcome.Cancelled
                    for (p in plan.patches) {
                        KotlinTileBlender.blendRoi(p.roi, ts, outF, srcBitmap, dstBitmap, outScale, spec.overlap, wm)
                    }
                    1
                }
                is FrameExecutionPlan.PartialGridTiles -> {
                    var count = 0
                    KotlinTileBlender.blendPartialGrid(plan.tilePlan, plan.dirtyTiles, srcBitmap, dstBitmap, writeMask = wm) { sx, sy ->
                        count++
                        inferPatch(sx, sy)
                    }
                    count
                }
                is FrameExecutionPlan.CoalesceWithPrevious,
                is FrameExecutionPlan.ReferenceSlotHit,
                is FrameExecutionPlan.BlockMotionWarpOnly -> 0
            }
            return if (isCancelled()) {
                UpscaleOutcome.Cancelled
            } else {
                UpscaleOutcome.Success(dstBitmap, EnhanceBackend.ORT_CPU, 1L, tiles, spec.id, outScale)
            }
        }

        override fun releaseSession() = Unit
        override fun close() = Unit
    }
}
