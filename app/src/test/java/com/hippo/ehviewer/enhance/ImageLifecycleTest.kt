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
}
