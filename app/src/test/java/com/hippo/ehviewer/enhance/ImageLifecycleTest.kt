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
import android.graphics.Canvas
import android.graphics.drawable.AnimationDrawable
import android.graphics.drawable.ColorDrawable
import com.hippo.lib.glview.image.ImageTexture
import com.hippo.lib.glview.image.ImageWrapper
import com.hippo.lib.glview.view.GLRoot
import com.hippo.lib.image.Image
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.annotation.ConscryptMode
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
@ConscryptMode(ConscryptMode.Mode.OFF)
class ImageLifecycleTest {

    @Test
    fun imageDynamicIsRecycledReleaseAndOnReleaseCallbackWorkWithoutShadowing() {
        val callbackCount = AtomicInteger(0)
        val bmp = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        val image = Image.create(bmp) {
            callbackCount.incrementAndGet()
            Unit
        }!!

        assertFalse(image.isRecycled)
        assertFalse(image.wasDownsampled)
        assertEquals(0, callbackCount.get())

        assertTrue(image.obtain())
        assertTrue(image.obtain())

        // Releasing first ref must NOT recycle
        image.release()
        assertFalse(image.isRecycled)
        assertEquals(0, callbackCount.get())

        // Safe software bitmap read while live
        val width = image.withSoftwareBitmap { it.width }
        assertEquals(64, width)

        // Second release drops refcount to 0 -> must recycle & invoke onRelease once
        image.release()
        assertTrue(image.isRecycled)
        assertTrue(bmp.isRecycled)
        assertEquals(1, callbackCount.get())

        // Subsequent obtain and withSoftwareBitmap must safely fail/return null
        assertFalse(image.obtain())
        assertNull(image.withSoftwareBitmap { it.width })

        // Repeated recycle/release must not re-fire onRelease
        image.recycle()
        assertEquals(1, callbackCount.get())
    }

    @Test
    fun wrapperProvenanceAndImageTextureRecycleIdempotencyAndUploaderCancel() {
        val origBmp = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888)
        val origImage = Image.create(origBmp)!!
        val origWrapper = ImageWrapper(origImage, null)
        assertFalse(origWrapper.isEnhanced)
        assertNull(origWrapper.enhancedModelId)

        val enhBmp = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888)
        val enhImage = Image.create(enhBmp)!!
        val enhWrapper = ImageWrapper(enhImage, "animevideo_v3_x2")
        assertTrue(enhWrapper.isEnhanced)
        assertEquals("animevideo_v3_x2", enhWrapper.enhancedModelId)

        val stubRoot = object : GLRoot {
            override fun addOnGLIdleListener(listener: GLRoot.OnGLIdleListener) {}
            override fun registerLaunchedAnimation(animation: com.hippo.lib.glview.anim.CanvasAnimation) {}
            override fun requestLayoutContentPane() {}
            override fun requestRender() {}
            override fun requestRenderForced() {}
            override fun setContentPane(content: com.hippo.lib.glview.view.GLView?) {}
            override fun lockRenderThread() {}
            override fun unlockRenderThread() {}
            override fun setOrientationSource(source: com.hippo.lib.glview.view.OrientationSource?) {}
            override fun getDisplayRotation(): Int = 0
            override fun getCompensation(): Int = 0
            override fun getCompensationMatrix(): android.graphics.Matrix = android.graphics.Matrix()
            override fun freeze() {}
            override fun unfreeze() {}
            override fun setLightsOutMode(enabled: Boolean) {}
            override fun getContext(): android.content.Context = RuntimeEnvironment.getApplication()
            override fun getWidth(): Int = 1080
            override fun getHeight(): Int = 1920
        }

        assertTrue(enhWrapper.obtain())
        val texture = ImageTexture(enhWrapper)
        val cancelCalls = AtomicInteger(0)
        val uploader = ImageTexture.Uploader(stubRoot)
        uploader.addTexture(texture, object : ImageTexture.Uploader.UploadCallback {
            override fun onTextureReady(t: ImageTexture) {}
            override fun onTextureCancelled(t: ImageTexture) {
                cancelCalls.incrementAndGet()
                t.recycle()
            }
        })

        // Clearing uploader must trigger onTextureCancelled once and release ImageWrapper -> Image recycled
        uploader.clear()
        assertEquals(1, cancelCalls.get())
        assertTrue(texture.isRecycled)
        assertTrue(enhWrapper.isRecycled)

        // Calling recycle() a second time must be a safe no-op
        texture.recycle()
        assertTrue(texture.isRecycled)

        // Check non-BitmapDrawable returns null cleanly in withSoftwareBitmap
        val colorDrawable = ColorDrawable(0xFF000000.toInt())
        colorDrawable.setBounds(0, 0, 10, 10)
        val colorImg = Image.decode(colorDrawable, false)
        assertNotNull(colorImg)
        assertNull(colorImg!!.withSoftwareBitmap { it.width })
        colorImg.recycle()

        origWrapper.obtain()
        origWrapper.release()
        assertTrue(origWrapper.isRecycled)
    }

    @Test
    fun inMemoryAnimPlayerAccumulatesDirtyBandsSuppressesIdenticalFramesAndLoops() {
        val w = 16
        val h = 100
        fun makeFrame(fill: Int, bands: List<Pair<IntRange, Int>>): IntArray {
            val arr = IntArray(w * h) { fill }
            for ((rows, color) in bands) {
                for (y in rows) {
                    val base = y * w
                    for (x in 0 until w) {
                        arr[base + x] = color
                    }
                }
            }
            return arr
        }

        val f0 = makeFrame(0xFF101010.toInt(), emptyList())
        val f1 = makeFrame(0xFF101010.toInt(), listOf(10 until 20 to 0xFFFF0000.toInt()))
        val f2 = makeFrame(0xFF101010.toInt(), listOf(10 until 20 to 0xFFFF0000.toInt(), 40 until 50 to 0xFF00FF00.toInt()))
        val f3Identical = f2.copyOf()

        val frames = listOf(
            f0 to 50,
            f1 to 60,
            f2 to 40,
            f3Identical to 80,
        )

        val player = NativeAnimBridge.InMemoryAnimPlayerSession(
            width = w,
            height = h,
            loopCount = 0,
            isOpaque = true,
            frames = frames,
        )
        assertEquals(50, player.currentDelayMs)

        // Initial full upload [0, 100)
        player.uploadGl(true, 0, 0, w, h)
        assertEquals(1, player.uploadHistory.size)
        assertTrue(player.uploadHistory[0].init)
        assertEquals(0, player.uploadHistory[0].dirtyY0)
        assertEquals(100, player.uploadHistory[0].dirtyY1)

        // Frame 1 dirty [10, 20) + Frame 2 dirty [40, 50) published before GL upload -> merged [10, 50)
        assertEquals(60, player.prepareNextFrame())
        assertTrue(player.publishFrame())
        assertEquals(60, player.currentDelayMs)

        assertEquals(40, player.prepareNextFrame())
        assertTrue(player.publishFrame())
        assertEquals(40, player.currentDelayMs)

        player.uploadGl(false, 0, 0, w, h)
        assertEquals(2, player.uploadHistory.size)
        assertFalse(player.uploadHistory[1].init)
        assertEquals(10, player.uploadHistory[1].dirtyY0)
        assertEquals(50, player.uploadHistory[1].dirtyY1)

        // Identical frame suppresses GL dirty upload
        assertEquals(80, player.prepareNextFrame())
        assertFalse(player.publishFrame())
        player.uploadGl(false, 0, 0, w, h)
        assertEquals(2, player.uploadHistory.size)

        // Infinite loop wraps cleanly back to frame 0 (which differs on rows [10, 50) -> dirty)
        assertEquals(50, player.prepareNextFrame())
        assertTrue(player.publishFrame())
        player.uploadGl(false, 0, 0, w, h)
        assertEquals(3, player.uploadHistory.size)
        assertEquals(10, player.uploadHistory[2].dirtyY0)
        assertEquals(50, player.uploadHistory[2].dirtyY1)
        player.close()

        // Finite loopCount = 1 stops at end of frames
        val finitePlayer = NativeAnimBridge.InMemoryAnimPlayerSession(
            width = w,
            height = h,
            loopCount = 1,
            isOpaque = true,
            frames = listOf(f0 to 50, f1 to 60),
        )
        assertEquals(60, finitePlayer.prepareNextFrame())
        assertTrue(finitePlayer.publishFrame())
        assertEquals(-1, finitePlayer.prepareNextFrame())
        finitePlayer.close()
    }

    @Test
    fun nativeBackedAnimatedImageTextureUsesSingleFullTileAndFreesWithoutPooling() {
        val w = 1920
        val h = 2816
        val tinyFrames = listOf(
            IntArray(4) { 0xFF112233.toInt() } to 50,
            IntArray(4) { 0xFF445566.toInt() } to 50,
        )
        // Wrap a lightweight delegate reporting 1920x2816 to keep Robolectric RAM tiny
        val backing = NativeAnimBridge.InMemoryAnimPlayerSession(2, 2, 0, true, tinyFrames)
        val player = object : NativeAnimBridge.AnimPlayerSession by backing {
            override val width: Int = w
            override val height: Int = h
            override fun uploadGl(init: Boolean, offsetX: Int, offsetY: Int, width: Int, height: Int) {
                backing.uploadGl(init, offsetX, offsetY, width, height)
            }
        }

        ImageTexture.updateMaxGlTextureSize(16384)
        val releasedCount = AtomicInteger(0)
        val img = Image.createFromAnimPlayerForTest(player) {
            releasedCount.incrementAndGet()
        }
        val wrapper = ImageWrapper(img, "animejanai_ultracompact", 4)
        assertTrue(wrapper.animated)
        assertTrue(wrapper.hasNativeAnimPlayer())
        assertTrue(wrapper.isOpaque)
        assertTrue(wrapper.obtain())

        val texture = ImageTexture(wrapper)
        assertEquals(1, texture.tileCountForTest)
        assertEquals(w, texture.width)
        assertEquals(h, texture.height)
        assertTrue(texture.isOpaque)

        wrapper.texImage(true, 0, 0, w, h)
        assertEquals(1, backing.uploadHistory.size)
        assertEquals(0, backing.uploadHistory[0].offsetX)
        assertEquals(0, backing.uploadHistory[0].offsetY)
        assertEquals(w, backing.uploadHistory[0].width)
        assertEquals(h, backing.uploadHistory[0].height)

        texture.recycle()
        assertTrue(texture.isRecycled)
        assertTrue(wrapper.isRecycled)
        assertTrue(backing.closed)
        assertEquals(1, releasedCount.get())
    }

    @Test
    fun drawableAnimatedFallbackDrawsOncePerSyncFrameAcrossMultipleTiles() {
        val drawCalls = AtomicInteger(0)
        val countingDrawable = object : AnimationDrawable() {
            override fun getIntrinsicWidth(): Int = 1200
            override fun getIntrinsicHeight(): Int = 1200
            override fun draw(canvas: Canvas) {
                drawCalls.incrementAndGet()
                super.draw(canvas)
            }
        }
        countingDrawable.addFrame(ColorDrawable(0xFF111111.toInt()), 50)
        countingDrawable.addFrame(ColorDrawable(0xFF222222.toInt()), 50)
        countingDrawable.selectDrawable(0)

        val image = Image.decode(countingDrawable, false)!!
        val wrapper = ImageWrapper(image)
        assertTrue(wrapper.animated)
        assertFalse(wrapper.hasNativeAnimPlayer())
        assertTrue(wrapper.obtain())

        val texture = ImageTexture(wrapper)
        // 1200x1200 splits into two 508px columns (1+1+2 small edge tiles each) plus edge column (2+2+1) = 13 tiles
        assertEquals(13, texture.tileCountForTest)

        val texUploads = AtomicInteger(0)
        Image.testTexImageHook = { _, _, _, _, _, _ ->
            texUploads.incrementAndGet()
            Unit
        }
        try {
            // Frame 1: prepareFrameForRender snapshots once, 13 tile uploads reuse it
            wrapper.prepareFrameForRender()
            repeat(13) {
                wrapper.texImage(false, 0, 0, 508, 508)
            }
            assertEquals(1, drawCalls.get())
            assertEquals(13, texUploads.get())

            // Frame 2: next sync snapshots once, 13 more tile uploads reuse it
            wrapper.prepareFrameForRender()
            repeat(13) {
                wrapper.texImage(false, 0, 0, 508, 508)
            }
            assertEquals(2, drawCalls.get())
            assertEquals(26, texUploads.get())
        } finally {
            Image.testTexImageHook = null
            texture.recycle()
        }
    }

    @Test
    fun highFrameRatePlayerPreservesSub10msTimingSkipsOverdueFramesOnPtsAndWakesImmediatelyOnRecycle() {
        // 1) Verify Nyako 24fps (139 frames @ 42/41ms = 5792ms) overdue PTS skip preserves exact 5792ms total timeline
        val nyakoFrames = List(139) { idx ->
            val dur = if (idx % 3 == 2) 41 else 42
            IntArray(4) { (0xFF000000.toInt() or (idx * 1733)) } to dur
        }
        val expectedTotalMs = nyakoFrames.sumOf { it.second }
        assertEquals(5792, expectedTotalMs)

        val ptsPlayer = NativeAnimBridge.InMemoryAnimPlayerSession(
            width = 2,
            height = 2,
            loopCount = 1,
            isOpaque = true,
            frames = nyakoFrames,
        )
        var accumulatedPtsMs = ptsPlayer.currentDelayMs
        assertEquals(42, accumulatedPtsMs)
        var decodeCalls = 1
        while (true) {
            // Simulate heavy 4K decode lag (85ms behind PTS every iteration -> skips ~2 expired frames per step)
            val stepMs = ptsPlayer.prepareNextFrame(lagMs = 85)
            if (stepMs < 0) break
            assertTrue(ptsPlayer.publishFrame())
            accumulatedPtsMs += stepMs
            decodeCalls++
        }
        ptsPlayer.close()
        assertEquals("PTS overdue frame-skip must preserve exact total clip duration", expectedTotalMs, accumulatedPtsMs)
        assertTrue("Overdue PTS skip must reduce decoded frame count under heavy load ($decodeCalls < 80)", decodeCalls < 80)

        // 2) Verify 100fps (10ms) & 120fps (8ms) high-FPS playback in ImageTexture without 100ms clamping or 16ms ceiling
        val highFpsFrames = List(8) { idx ->
            IntArray(4) { (0xFF102030.toInt() + idx * 17) } to (if (idx % 2 == 0) 8 else 10)
        }
        val fastPlayer = NativeAnimBridge.InMemoryAnimPlayerSession(
            width = 2,
            height = 2,
            loopCount = 1,
            isOpaque = true,
            frames = highFpsFrames,
        )
        assertEquals("8ms (120fps) frame delay must not be clamped to 100ms", 8, fastPlayer.currentDelayMs)
        val fastImg = Image.createFromAnimPlayerForTest(fastPlayer)
        val fastWrapper = ImageWrapper(fastImg, "animejanai_ultracompact", 2)
        assertTrue(fastWrapper.obtain())
        val fastTex = ImageTexture(fastWrapper)
        val tStart = System.nanoTime()
        fastTex.start()
        val waitDeadline = System.currentTimeMillis() + 650L
        while (fastTex.isRunning && System.currentTimeMillis() < waitDeadline) {
            Thread.sleep(5L)
        }
        val elapsedMs = (System.nanoTime() - tStart) / 1_000_000L
        assertFalse("8-frame 8/10ms animation (~72ms nominal) must finish promptly (<600ms vs old 800ms+)", fastTex.isRunning)
        assertTrue("Elapsed=$elapsedMs ms should be well below old 100ms*8=800ms clamp", elapsedMs < 600L)
        fastTex.recycle()

        // 3) Verify recycle() interrupts a long-sleeping animation thread immediately (<80ms instead of stalling)
        val slowPlayer = NativeAnimBridge.InMemoryAnimPlayerSession(
            width = 2,
            height = 2,
            loopCount = 0,
            isOpaque = true,
            frames = listOf(IntArray(4) { -1 } to 5000, IntArray(4) { -2 } to 5000),
        )
        val slowReleased = AtomicInteger(0)
        val slowImg = Image.createFromAnimPlayerForTest(slowPlayer) { slowReleased.incrementAndGet() }
        val slowWrapper = ImageWrapper(slowImg)
        assertTrue(slowWrapper.obtain())
        val slowTex = ImageTexture(slowWrapper)
        slowTex.start()
        Thread.sleep(25L)
        val r0 = System.nanoTime()
        slowTex.recycle()
        val recycleWait = System.currentTimeMillis() + 200L
        while (slowReleased.get() == 0 && System.currentTimeMillis() < recycleWait) {
            Thread.sleep(2L)
        }
        val recycleElapsedMs = (System.nanoTime() - r0) / 1_000_000L
        assertEquals(1, slowReleased.get())
        assertTrue(slowPlayer.closed)
        assertTrue("recycle() must wake and release sleeping player promptly ($recycleElapsedMs ms)", recycleElapsedMs < 150L)
    }

    @Test
    fun oesVideoTileMatrixCropsOdd3xPaddingAndHardwareStrideAndVideoSessionLifecycleMatchesStartStopRecycle() {
        // 1) Verify OES UV matrix math for 3x odd logical 999x1503 inside encoded 1000x1504 inside HW buffer 1024x1536
        val hwAllocW = 1024f
        val hwAllocH = 1536f
        val encW = 1000
        val encH = 1504
        // Android SurfaceTexture transform matrix mapping bottom-up GL [0..1] to top-down GraphicBuffer crop [0..encW/hwW, 0..encH/hwH]
        val stMatrix = floatArrayOf(
            encW / hwAllocW, 0f, 0f, 0f,
            0f, -(encH / hwAllocH), 0f, 0f,
            0f, 0f, 1f, 0f,
            0f, encH / hwAllocH, 0f, 1f,
        )
        val outMat = FloatArray(16)
        Mp4AnimPlayer.computeOesSubRectMatrix(
            stMatrix = stMatrix,
            srcLeft = 0f,
            srcTop = 0f,
            srcRight = 999f,
            srcBottom = 1503f,
            encodedWidth = encW,
            encodedHeight = encH,
            outMatrix = outMat,
        )

        fun evalUv(px: Float, py: Float): Pair<Float, Float> {
            val u = outMat[0] * px + outMat[4] * py + outMat[12]
            val v = outMat[1] * px + outMat[5] * py + outMat[13]
            return u to v
        }

        // Top-left (0, 0) -> exact pixel (0, 0) (not upside down!)
        val (uTL, vTL) = evalUv(0f, 0f)
        assertEquals(0f, uTL, 1e-6f)
        assertEquals(0f, vTL, 1e-6f)

        // Bottom-right (1, 1) -> exact logical pixel (999/1024, 1503/1536), stripping both 1px odd pad and HW stride pad!
        val (uBR, vBR) = evalUv(1f, 1f)
        assertEquals(999f / hwAllocW, uBR, 1e-6f)
        assertEquals(1503f / hwAllocH, vBR, 1e-6f)

        // Zoomed sub-rect [200..600, 300..900] -> exact buffer texels
        Mp4AnimPlayer.computeOesSubRectMatrix(
            stMatrix = stMatrix,
            srcLeft = 200f,
            srcTop = 300f,
            srcRight = 600f,
            srcBottom = 900f,
            encodedWidth = encW,
            encodedHeight = encH,
            outMatrix = outMat,
        )
        val (subTLU, subTLV) = evalUv(0f, 0f)
        val (subBRU, subBRV) = evalUv(1f, 1f)
        assertEquals(200f / hwAllocW, subTLU, 1e-6f)
        assertEquals(300f / hwAllocH, subTLV, 1e-6f)
        assertEquals(600f / hwAllocW, subBRU, 1e-6f)
        assertEquals(900f / hwAllocH, subBRV, 1e-6f)

        // 2) Verify VideoAnimPlayerSession + Image + ImageWrapper + ImageTexture OesVideoTile lifecycle
        var playingState = false
        var detachedCount = 0
        var closedCount = 0
        val fakeVideoPlayer = object : VideoAnimPlayerSession {
            override val width: Int = 999
            override val height: Int = 1503
            override val encodedWidth: Int = 1000
            override val encodedHeight: Int = 1504
            override val frameCount: Int = 139
            override val loopCount: Int = 0
            override fun attachOutputSurface(surface: android.view.Surface, onFrameRendered: Runnable?) {}
            override fun detachOutputSurface() {
                detachedCount++
            }
            override fun setPlaying(playing: Boolean) {
                playingState = playing
            }
            override fun close() {
                closedCount++
            }
        }

        val releasedCallbacks = AtomicInteger(0)
        val vidImg = Image.createFromVideoPlayerForTest(fakeVideoPlayer) {
            releasedCallbacks.incrementAndGet()
        }
        val vidWrapper = ImageWrapper(vidImg, "animejanai_ultracompact", 3)
        assertTrue(vidWrapper.animated)
        assertTrue(vidWrapper.hasVideoAnimPlayer())
        assertFalse(vidWrapper.hasNativeAnimPlayer())
        assertEquals(999, vidWrapper.width)
        assertEquals(1503, vidWrapper.height)
        assertTrue(vidWrapper.obtain())

        val vidTexture = ImageTexture(vidWrapper)
        assertTrue(vidTexture.hasOesVideoTileForTest())
        assertEquals(1, vidTexture.tileCountForTest)
        assertFalse("OES texture must wait for Frame 0 latch before reporting ready", vidTexture.isReady)

        vidTexture.start()
        assertTrue(vidTexture.isRunning)
        assertTrue(playingState)

        vidTexture.stop()
        assertFalse(vidTexture.isRunning)
        assertFalse(playingState)

        vidTexture.recycle()
        assertTrue(vidTexture.isRecycled)
        assertTrue(vidWrapper.isRecycled)
        assertEquals(1, detachedCount)
        assertEquals(1, closedCount)
        assertEquals(1, releasedCallbacks.get())
    }

    @Test
    fun enhanceBitmapPoolReuseEvictionAndImageRecycleReturn() {
        // Budget = 128 KB: fits two 128x128 (64 KB each) bitmaps, evicts LRU on third.
        val pool = EnhanceBitmapPool(maxBytes = 128L * 1024L, maxEntries = 2)
        val b1 = pool.acquire(128, 128)
        val b2 = pool.acquire(128, 128)
        assertEquals(0 to 2, pool.stats())

        // Immutable bitmap must be rejected and recycled rather than pooled.
        val immut = b1.copy(Bitmap.Config.ARGB_8888, false)
        assertFalse(pool.release(immut))
        assertTrue(immut.isRecycled)

        // Oversized bitmap (> maxBytes) must be rejected and recycled.
        val huge = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888)
        assertFalse(pool.release(huge))
        assertTrue(huge.isRecycled)

        // Returning b1 through Image.create(..., bitmapRecycler) keeps b1 alive in pool and returns exact same instance.
        val returnedCount = AtomicInteger(0)
        val img = Image.createPooled(b1) { bmp ->
            returnedCount.incrementAndGet()
            pool.release(bmp)
        }!!
        assertTrue(img.obtain())
        img.release()
        img.recycle() // idempotent second call must NOT double-return
        assertEquals(1, returnedCount.get())
        assertFalse(b1.isRecycled)
        assertEquals(1, pool.currentCountForTest())

        val reused = pool.acquire(128, 128)
        assertTrue(reused === b1)
        assertEquals(1 to 2, pool.stats())

        // Release b1, b2, and a third 64x64 -> LRU b1 evicted & recycled, budget stays <= 128 KB.
        assertTrue(pool.release(reused))
        assertTrue(pool.release(b2))
        val b3 = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        assertTrue(pool.release(b3))
        assertTrue(reused.isRecycled)
        assertFalse(b2.isRecycled)
        assertFalse(b3.isRecycled)
        assertEquals(2, pool.currentCountForTest())

        pool.clear()
        assertTrue(b2.isRecycled)
        assertTrue(b3.isRecycled)
        assertEquals(0, pool.currentCountForTest())
        assertEquals(0L, pool.currentBytesForTest())
        pool.close()
    }

    @Test
    fun staticRgbaImageTextureUsesSingleFullTileUnlessCroppedOrOversized() {
        ImageTexture.updateMaxGlTextureSize(16384)

        // 1) Normal static ARGB_8888 bitmap (1920x2816 <= 4096) -> 1 single TILE_FULL
        val fullBmp = Bitmap.createBitmap(1920, 2816, Bitmap.Config.ARGB_8888)
        val fullImg = Image.create(fullBmp)!!
        val fullWrapper = ImageWrapper(fullImg, "animevideo_v3", 4)
        assertTrue(fullWrapper.canUseDirectFullTextureUpload())
        assertTrue(fullWrapper.obtain())
        val fullTex = ImageTexture(fullWrapper)
        assertEquals(1, fullTex.tileCountForTest)
        fullTex.recycle()
        assertTrue(fullWrapper.isRecycled)

        // 2) Cropped double-page spread (setCutRect) -> falls back cleanly to multi-tile
        val spreadBmp = Bitmap.createBitmap(1200, 800, Bitmap.Config.ARGB_8888)
        val spreadImg = Image.create(spreadBmp)!!
        val spreadWrapper = ImageWrapper(spreadImg)
        spreadWrapper.setCutRect(0, 0, 600, 800)
        assertFalse(spreadWrapper.canUseDirectFullTextureUpload())
        assertTrue(spreadWrapper.obtain())
        val spreadTex = ImageTexture(spreadWrapper)
        assertTrue("Cropped spread must use tiled upload", spreadTex.tileCountForTest > 1)
        spreadTex.recycle()

        // 3) Tall webtoon (> 4096px) -> falls back cleanly to multi-tile
        val tallBmp = Bitmap.createBitmap(64, 4600, Bitmap.Config.ARGB_8888)
        val tallImg = Image.create(tallBmp)!!
        val tallWrapper = ImageWrapper(tallImg)
        assertTrue(tallWrapper.obtain())
        val tallTex = ImageTexture(tallWrapper)
        assertTrue("Tall webtoon (>4096) must use tiled upload", tallTex.tileCountForTest > 1)
        tallTex.recycle()
    }
}
