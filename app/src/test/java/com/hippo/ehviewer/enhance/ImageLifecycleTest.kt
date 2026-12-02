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
}
