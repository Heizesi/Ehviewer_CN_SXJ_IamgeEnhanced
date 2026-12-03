package com.hippo.lib.image

import android.content.res.Resources
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ImageDecoder
import android.graphics.ImageDecoder.ALLOCATOR_DEFAULT
import android.graphics.ImageDecoder.ALLOCATOR_SOFTWARE
import android.graphics.ImageDecoder.DecodeException
import android.graphics.ImageDecoder.ImageInfo
import android.graphics.ImageDecoder.Source
import android.graphics.PixelFormat
import android.graphics.drawable.Animatable
import android.graphics.drawable.AnimatedImageDrawable
import android.graphics.drawable.AnimationDrawable
import android.graphics.drawable.BitmapDrawable
import android.graphics.drawable.Drawable
import android.os.Build
import androidx.core.graphics.drawable.toDrawable
import com.hippo.ehviewer.EhApplication
import com.hippo.ehviewer.enhance.ImageSizeGuard
import com.hippo.ehviewer.enhance.NativeAnimBridge
import java.io.ByteArrayInputStream
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min
import androidx.core.graphics.createBitmap
import com.hippo.ehviewer.Analytics


class Image private constructor(
    source: FileInputStream?,
    drawable: Drawable? = null,
    val hardware: Boolean = false,
    private val onRelease: () -> Unit? = {},
    initialWasDownsampled: Boolean = false,
    animPlayer: NativeAnimBridge.AnimPlayerSession? = null,
) {
    @Volatile
    private var mObtainedDrawable: Drawable? = null
    @Volatile
    private var mNativeAnimPlayer: NativeAnimBridge.AnimPlayerSession? = animPlayer
    private var mBitmap: Bitmap? = null
    private var mCanvas: Canvas? = null
    private var mReferences = 0
    private var mWasDownsampled = initialWasDownsampled

    init {
        if (mNativeAnimPlayer == null && source != null && !hardware) {
            try {
                val avail = source.available()
                if (avail in 12..ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES && looksLikeAnimatedHeader(source)) {
                    val bytes = readStreamUpToLimit(source, avail)
                    if (bytes != null && com.hippo.ehviewer.enhance.AnimatedImageDetector.isAnimatedGifOrWebp(bytes)) {
                        val size = com.hippo.ehviewer.enhance.AnimatedImageDetector.readAnimatedCanvasSize(bytes)
                        val wouldDownsample = size != null && ImageSizeGuard.wouldImageDecodeDownsample(
                            width = size[0],
                            height = size[1],
                            sourceBytes = avail,
                            screenWidth = screenWidth,
                            screenHeight = screenHeight,
                            animated = true,
                        )
                        if (!wouldDownsample) {
                            mNativeAnimPlayer = NativeAnimBridge.openAnimPlayer(bytes)
                        }
                    }
                }
            } catch (_: Throwable) {
                // Fall back to standard ImageDecoder / BitmapFactory stream decoding below.
            } finally {
                if (mNativeAnimPlayer == null) {
                    try {
                        source.channel.position(0)
                    } catch (_: Throwable) {
                    }
                }
            }
        }

        if (mNativeAnimPlayer == null) {
            source?.let {
                val avail = source.available()
                val staticSampleSize = computeSimpleSampleSize(avail, isAnimated = false)
                val simpleSize: Int? = if (staticSampleSize > 1) staticSampleSize else null
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    val src = ImageDecoder.createSource(
                        source.channel.map(
                            FileChannel.MapMode.READ_ONLY, 0,
                            avail.toLong()
                        )
                    )
                    try {
                        mObtainedDrawable =
                            ImageDecoder.decodeDrawable(src) { decoder: ImageDecoder, info: ImageInfo, _: Source ->
                                decoder.allocator =
                                    if (hardware) ALLOCATOR_DEFAULT else ALLOCATOR_SOFTWARE
                                // Sadly we must use software memory since we need copy it to tile buffer, fuck glgallery
                                // Idk it will cause how much performance regression
                                val screenSize = if (screenWidth > 0 && screenHeight > 0) {
                                    min(
                                        info.size.width / screenWidth,
                                        info.size.height / screenHeight
                                    ).coerceAtLeast(1)
                                } else {
                                    1
                                }
                                val effectiveSimpleSize = computeSimpleSampleSize(avail, info.isAnimated)
                                val targetSampleSize = max(screenSize, effectiveSimpleSize)
                                if (targetSampleSize > 1) {
                                    mWasDownsampled = true
                                }
                                decoder.setTargetSampleSize(targetSampleSize)
                                // Don't
                            }
                    } catch (e: DecodeException) {
                        // ImageDecoder 失败时回退到 BitmapFactory
                        try {
                            // 重置流位置以便重新读取
                            source.channel.position(0)
                            if (simpleSize != null) {
                                if (simpleSize > 1) {
                                    mWasDownsampled = true
                                }
                                val option = BitmapFactory.Options().apply {
                                    inSampleSize = simpleSize
                                }
                                val bitmap = BitmapFactory.decodeStream(source, null, option)
                                if (bitmap == null) {
                                    throw IllegalArgumentException("BitmapFactory.decodeStream 回退解码返回空")
                                }
                                mObtainedDrawable =
                                    bitmap.toDrawable(EhApplication.getInstance().resources)
                            } else {
                                mObtainedDrawable = BitmapDrawable.createFromStream(source, null)
                                    ?: throw IllegalArgumentException("BitmapDrawable.createFromStream 回退解码返回空")
                            }
                        } catch (fallbackException: Exception) {
                            Analytics.recordException(fallbackException)
                            throw Exception("Android 9 解码失败", e)
                        }
                    }
                    // Should we lazy decode it?
                } else {
                    if (simpleSize != null) {
                        if (simpleSize > 1) {
                            mWasDownsampled = true
                        }
                        val option = BitmapFactory.Options().apply {
                            inSampleSize = simpleSize
                        }
                        val bitmap = BitmapFactory.decodeStream(source, null, option)
                        if (bitmap == null) {
                            throw IllegalArgumentException("BitmapFactory.decodeStream 返回空")
                        }
                        mObtainedDrawable =
                            BitmapDrawable(EhApplication.getInstance().resources, bitmap)
                    } else {
                        mObtainedDrawable = BitmapDrawable.createFromStream(source, null)
                            ?: throw IllegalArgumentException("BitmapDrawable.createFromStream 返回空")
                    }
                }
            }
            if (mObtainedDrawable == null) {
                mObtainedDrawable = drawable
                    ?: throw IllegalArgumentException("数据解码出错")
            }
        }
    }

    val animated: Boolean = mNativeAnimPlayer != null ||
        (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P && mObtainedDrawable is AnimatedImageDrawable) ||
        mObtainedDrawable is AnimationDrawable
    val hasNativeAnimPlayer: Boolean
        get() = mNativeAnimPlayer != null
    val wasDownsampled: Boolean
        get() = mWasDownsampled
    val width: Int = mNativeAnimPlayer?.width
        ?: (mObtainedDrawable as? BitmapDrawable)?.bitmap?.width
        ?: mObtainedDrawable!!.intrinsicWidth
    val height: Int = mNativeAnimPlayer?.height
        ?: (mObtainedDrawable as? BitmapDrawable)?.bitmap?.height
        ?: mObtainedDrawable!!.intrinsicHeight
    val isRecycled: Boolean
        get() = mNativeAnimPlayer == null && mObtainedDrawable == null

    private var started = false

    fun interface BitmapAccessor<T> {
        fun use(bitmap: Bitmap): T
    }

    @Synchronized
    fun <T> withSoftwareBitmap(accessor: BitmapAccessor<T>): T? {
        if (animated || hardware) {
            return null
        }
        val drawable = mObtainedDrawable
        if (drawable !is BitmapDrawable) {
            return null
        }
        val bitmap = drawable.bitmap
        if (bitmap == null || bitmap.isRecycled) {
            return null
        }
        return accessor.use(bitmap)
    }

    @Synchronized
    fun recycle() {
        val player = mNativeAnimPlayer
        val drawable = mObtainedDrawable
        if (player == null && drawable == null) {
            return
        }
        if (player != null) {
            mNativeAnimPlayer = null
            try {
                player.close()
            } catch (_: Throwable) {
            }
        }
        if (drawable != null) {
            (drawable as? Animatable)?.stop()
            if (drawable is BitmapDrawable) {
                drawable.bitmap?.recycle()
            }
            drawable.callback = null
            mObtainedDrawable = null
        }
        mCanvas = null
        mBitmap?.recycle()
        mBitmap = null
        onRelease()
    }

    private fun prepareBitmap() {
        if (mBitmap != null) return
        val bmp = createBitmap(width, height)
        mBitmap = bmp
        mCanvas = Canvas(bmp)
    }

    private fun updateBitmap() {
        prepareBitmap()
        val drawable = mObtainedDrawable ?: return
        drawable.setBounds(0, 0, width, height)
        if (!isOpaque) {
            mBitmap!!.eraseColor(0)
        }
        drawable.draw(mCanvas!!)
    }

    fun prepareNextAnimFrame(): Int {
        return mNativeAnimPlayer?.prepareNextFrame() ?: delay
    }

    fun publishAnimFrame(): Boolean {
        return mNativeAnimPlayer?.publishFrame() ?: true
    }

    @Synchronized
    fun prepareFrameForRender() {
        if (mNativeAnimPlayer != null) {
            return
        }
        if (animated && mObtainedDrawable != null) {
            updateBitmap()
        }
    }

    @Synchronized
    fun obtain(): Boolean {
        return if (isRecycled) {
            false
        } else {
            ++mReferences
            true
        }
    }

    @Synchronized
    fun release() {
        --mReferences
        if (mReferences <= 0 && !isRecycled) {
            recycle()
        }
    }

    fun getDrawable(): Drawable {
        check(obtain()) { "Recycled!" }
        return mObtainedDrawable as Drawable
    }

    fun texImage(init: Boolean, offsetX: Int, offsetY: Int, width: Int, height: Int) {
        check(!hardware) { "Hardware buffer cannot be used in glgallery" }
        val nativePlayer = mNativeAnimPlayer
        if (nativePlayer != null) {
            nativePlayer.uploadGl(init, offsetX, offsetY, width, height)
            return
        }
        synchronized(this) {
            try {
                val bitmap: Bitmap = if (animated) {
                    if (mBitmap == null) {
                        updateBitmap()
                    }
                    mBitmap ?: return
                } else {
                    val drawable = mObtainedDrawable ?: return
                    if (drawable is BitmapDrawable) {
                        drawable.bitmap ?: return
                    } else {
                        val stickerBitmap = createBitmap(
                            drawable.intrinsicWidth,
                            drawable.intrinsicHeight
                        )
                        val canvas = Canvas(stickerBitmap)
                        drawable.setBounds(0, 0, stickerBitmap.width, stickerBitmap.height)
                        drawable.draw(canvas)
                        stickerBitmap
                    }
                }
                val hook = testTexImageHook
                if (hook != null) {
                    hook.invoke(bitmap, init, offsetX, offsetY, width, height)
                } else {
                    nativeTexImage(
                        bitmap,
                        init,
                        offsetX,
                        offsetY,
                        width,
                        height
                    )
                }
            } catch (e: ClassCastException) {
                Analytics.recordException(e)
                return
            }
        }
    }

    fun start() {
        if (!started) {
            started = true
            (mObtainedDrawable as? Animatable)?.start()
        }
    }

    val delay: Int
        get() {
            mNativeAnimPlayer?.let { return it.currentDelayMs }
            if (animated)
                return 33
            return 0
        }

    @get:SuppressWarnings("deprecation")
    val isOpaque: Boolean
        get() {
            mNativeAnimPlayer?.let { return it.isOpaque }
            return mObtainedDrawable?.opacity == PixelFormat.OPAQUE
        }

    companion object {
        var screenWidth: Int = 0
        var screenHeight: Int = 0

        @JvmStatic
        internal var testTexImageHook: ((Bitmap, Boolean, Int, Int, Int, Int) -> Unit)? = null

        @JvmStatic
        fun initialize(ehApplication: EhApplication) {
            screenWidth = ehApplication.resources.displayMetrics.widthPixels
            screenHeight = ehApplication.resources.displayMetrics.heightPixels
        }

        @JvmStatic
        fun decode(stream: FileInputStream, hardware: Boolean = true): Image? {
            try {
                return Image(stream, hardware = hardware)
            } catch (e: Exception) {
                e.printStackTrace()
                Analytics.recordException(e)
                return null
            }
        }

        @JvmStatic
        fun decode(drawable: Drawable?, hardware: Boolean = true): Image? {
            try {
                return Image(null, drawable, hardware = hardware)
            } catch (e: Exception) {
                e.printStackTrace()
                Analytics.recordException(e)
                return null
            }
        }

//        @JvmStatic
//        fun decode(buffer: ByteBuffer, hardware: Boolean = true, release: () -> Unit? = {}): Image {
//            val src = ImageDecoder.createSource(buffer)
//            return Image(src, hardware = hardware) {
//                release()
//            }
//        }

        @JvmStatic
        @JvmOverloads
        fun create(bitmap: Bitmap, onRelease: () -> Unit? = {}): Image? {
            try {
                return Image(null, bitmap.toDrawable(Resources.getSystem()), false, onRelease = onRelease)
            } catch (e: Exception) {
                e.printStackTrace()
                return null
            }
        }

        @JvmStatic
        internal fun createFromAnimPlayerForTest(
            player: NativeAnimBridge.AnimPlayerSession,
            onRelease: () -> Unit = {},
        ): Image {
            return Image(
                source = null,
                drawable = null,
                hardware = false,
                onRelease = {
                    onRelease()
                    Unit
                },
                animPlayer = player,
            )
        }

        private fun looksLikeAnimatedHeader(source: FileInputStream): Boolean {
            return try {
                val ch = source.channel
                ch.position(0)
                val hdr = ByteArray(24)
                val bb = ByteBuffer.wrap(hdr)
                var total = 0
                while (bb.hasRemaining()) {
                    val n = ch.read(bb)
                    if (n <= 0) break
                    total += n
                }
                ch.position(0)
                if (total < 12) return false
                val isGif = hdr[0] == 'G'.code.toByte() &&
                    hdr[1] == 'I'.code.toByte() &&
                    hdr[2] == 'F'.code.toByte()
                if (isGif) return true
                val isWebp = total >= 21 &&
                    hdr[0] == 'R'.code.toByte() && hdr[1] == 'I'.code.toByte() &&
                    hdr[2] == 'F'.code.toByte() && hdr[3] == 'F'.code.toByte() &&
                    hdr[8] == 'W'.code.toByte() && hdr[9] == 'E'.code.toByte() &&
                    hdr[10] == 'B'.code.toByte() && hdr[11] == 'P'.code.toByte() &&
                    hdr[12] == 'V'.code.toByte() && hdr[13] == 'P'.code.toByte() &&
                    hdr[14] == '8'.code.toByte() && hdr[15] == 'X'.code.toByte() &&
                    (hdr[20].toInt() and 0x02) != 0
                isWebp
            } catch (_: Throwable) {
                try {
                    source.channel.position(0)
                } catch (_: Throwable) {
                }
                false
            }
        }

        private fun readStreamUpToLimit(source: FileInputStream, expectedSize: Int): ByteArray? {
            if (expectedSize < 12 || expectedSize > ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES) {
                return null
            }
            source.channel.position(0)
            val buf = ByteArray(expectedSize)
            var offset = 0
            while (offset < expectedSize) {
                val read = source.read(buf, offset, expectedSize - offset)
                if (read <= 0) break
                offset += read
            }
            return if (offset == expectedSize) buf else buf.copyOf(offset)
        }

        /**
         * Decodes an already 2x-upscaled multi-frame animated WebP/test payload without applying
         * screen-size downsampling so 2x frames upload directly into GL textures.
         */
        @JvmStatic
        fun decodeAnimatedPreScaled(bytes: ByteArray): Image? {
            if (bytes.isEmpty()) {
                return null
            }
            if (com.hippo.ehviewer.enhance.AnimatedImageDetector.isJvmAnimPayload(bytes)) {
                val animDrawable = NativeAnimBridge.decodeJvmAnimDrawable(bytes) ?: return null
                return Image(null, animDrawable, hardware = false)
            }
            NativeAnimBridge.openAnimPlayer(bytes)?.let { player ->
                return Image(source = null, drawable = null, hardware = false, animPlayer = player)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                var directBuf: ByteBuffer? = ByteBuffer.allocateDirect(bytes.size).apply {
                    put(bytes)
                    flip()
                }
                return try {
                    val src = ImageDecoder.createSource(directBuf!!)
                    val drawable = ImageDecoder.decodeDrawable(src) { decoder, _, _ ->
                        decoder.allocator = ALLOCATOR_SOFTWARE
                    }
                    if (drawable !is AnimatedImageDrawable) {
                        (drawable as? BitmapDrawable)?.bitmap?.recycle()
                        directBuf = null
                        return null
                    }
                    Image(
                        source = null,
                        drawable = drawable,
                        hardware = false,
                        onRelease = {
                            directBuf = null
                            Unit
                        },
                    )
                } catch (e: Throwable) {
                    directBuf = null
                    Analytics.recordException(e)
                    null
                }
            }
            return null
        }

        /**
         * Decodes a raw original-source byte payload (`ArchiveGalleryProvider`) using the same
         * screen-size / 10 MiB downsampling threshold as `Image(FileInputStream)` while preserving
         * multi-frame `AnimatedImageDrawable` playback.
         */
        @JvmStatic
        fun decodeAnimatedSourceBytes(bytes: ByteArray): Image? {
            if (bytes.isEmpty()) {
                return null
            }
            if (com.hippo.ehviewer.enhance.AnimatedImageDetector.isJvmAnimPayload(bytes)) {
                val animDrawable = NativeAnimBridge.decodeJvmAnimDrawable(bytes) ?: return null
                return Image(null, animDrawable, hardware = false)
            }
            val size = com.hippo.ehviewer.enhance.AnimatedImageDetector.readAnimatedCanvasSize(bytes)
            val wouldDownsample = size != null && ImageSizeGuard.wouldImageDecodeDownsample(
                width = size[0],
                height = size[1],
                sourceBytes = bytes.size,
                screenWidth = screenWidth,
                screenHeight = screenHeight,
                animated = true,
            )
            if (!wouldDownsample) {
                NativeAnimBridge.openAnimPlayer(bytes)?.let { player ->
                    return Image(source = null, drawable = null, hardware = false, animPlayer = player)
                }
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                var directBuf: ByteBuffer? = ByteBuffer.allocateDirect(bytes.size).apply {
                    put(bytes)
                    flip()
                }
                var wasDownsampled = false
                return try {
                    val src = ImageDecoder.createSource(directBuf!!)
                    val drawable = ImageDecoder.decodeDrawable(src) { decoder, info, _ ->
                        decoder.allocator = ALLOCATOR_SOFTWARE
                        val screenSize = if (screenWidth > 0 && screenHeight > 0) {
                            min(
                                info.size.width / screenWidth,
                                info.size.height / screenHeight,
                            ).coerceAtLeast(1)
                        } else {
                            1
                        }
                        val effectiveSimpleSize = computeSimpleSampleSize(bytes.size, info.isAnimated)
                        val targetSampleSize = max(screenSize, effectiveSimpleSize)
                        if (targetSampleSize > 1) {
                            wasDownsampled = true
                        }
                        decoder.setTargetSampleSize(targetSampleSize)
                    }
                    Image(
                        source = null,
                        drawable = drawable,
                        hardware = false,
                        onRelease = {
                            directBuf = null
                            Unit
                        },
                        initialWasDownsampled = wasDownsampled,
                    )
                } catch (e: Throwable) {
                    directBuf = null
                    Analytics.recordException(e)
                    null
                }
            }
            val drawable = BitmapDrawable.createFromStream(ByteArrayInputStream(bytes), null)
                ?: return null
            return Image(null, drawable, hardware = false)
        }

        @JvmStatic
        private fun computeSimpleSampleSize(byteSize: Int, isAnimated: Boolean): Int {
            val limit = if (isAnimated) {
                ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES
            } else {
                ImageSizeGuard.MAX_UNSCALED_SOURCE_BYTES
            }
            return if (byteSize > limit) byteSize / limit + 1 else 1
        }

        @JvmStatic
        private external fun nativeRender(
            bitmap: Bitmap,
            srcX: Int, srcY: Int, dst: Bitmap, dstX: Int, dstY: Int,
            width: Int, height: Int,
        )

        @JvmStatic
        private external fun nativeTexImage(
            bitmap: Bitmap,
            init: Boolean,
            offsetX: Int,
            offsetY: Int,
            width: Int,
            height: Int,
        )
    }
}