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
import com.hippo.ehviewer.enhance.AnimatedImageDetector
import com.hippo.ehviewer.enhance.EnhanceConfig
import com.hippo.ehviewer.enhance.ImageSizeGuard
import com.hippo.ehviewer.enhance.Mp4AnimPlayer
import com.hippo.ehviewer.enhance.Mp4VideoCodec
import com.hippo.ehviewer.enhance.NativeAnimBridge
import com.hippo.ehviewer.enhance.NativeEhimgBridge
import com.hippo.ehviewer.enhance.VideoAnimPlayerSession
import java.io.ByteArrayInputStream
import java.io.File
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
    videoPlayer: VideoAnimPlayerSession? = null,
    private val bitmapRecycler: ((Bitmap) -> Unit)? = null,
) {
    @Volatile
    private var mObtainedDrawable: Drawable? = null
    @Volatile
    private var mNativeAnimPlayer: NativeAnimBridge.AnimPlayerSession? = animPlayer
    @Volatile
    private var mVideoAnimPlayer: VideoAnimPlayerSession? = videoPlayer
    private var mBitmap: Bitmap? = null
    private var mCanvas: Canvas? = null
    private var mReferences = 0
    private var mWasDownsampled = initialWasDownsampled

    init {
        if (mVideoAnimPlayer == null && mNativeAnimPlayer == null && source != null && !hardware) {
            try {
                val magic = ByteArray(8)
                val readMagic = source.read(magic)
                source.channel.position(0)
                if (readMagic == 8 && NativeEhimgBridge.hasMagicHeader(magic)) {
                    val ehBmp = NativeEhimgBridge.decodeFileStream(source)
                    if (ehBmp != null) {
                        mObtainedDrawable = ehBmp.toDrawable(Resources.getSystem())
                    }
                }
            } catch (_: Throwable) {
                try {
                    source.channel.position(0)
                } catch (_: Throwable) {
                }
            }
        }

        if (mVideoAnimPlayer == null && mNativeAnimPlayer == null && mObtainedDrawable == null && source != null && !hardware) {
            try {
                val probe = AnimatedImageDetector.inspectAnimatedStream(source)
                if (probe != null && probe.isMp4Video) {
                    if (probe.isJvmPayload) {
                        val inner = Mp4VideoCodec.extractJvmInnerAnimPayload(source)
                        if (inner != null) {
                            mObtainedDrawable = NativeAnimBridge.decodeJvmAnimDrawable(inner)
                        }
                    } else {
                        mVideoAnimPlayer = Mp4AnimPlayer.open(source)
                    }
                } else if (probe != null && probe.animatedGifOrWebp) {
                    if (probe.isJvmPayload && probe.byteLength in 24L..ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES.toLong()) {
                        val bytes = readStreamUpToLimit(source, probe.byteLength.toInt())
                        if (bytes != null) {
                            mObtainedDrawable = NativeAnimBridge.decodeJvmAnimDrawable(bytes)
                        }
                    } else if (!probe.isJvmPayload &&
                        probe.width > 0 &&
                        probe.height > 0 &&
                        probe.width.toLong() * probe.height.toLong() <= EnhanceConfig.DEFAULT_MAX_OUTPUT_PIXELS
                    ) {
                        val clampedBytes = probe.byteLength.coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
                        val wouldDownsample = ImageSizeGuard.wouldImageDecodeDownsample(
                            width = probe.width,
                            height = probe.height,
                            sourceBytes = clampedBytes,
                            screenWidth = screenWidth,
                            screenHeight = screenHeight,
                            animated = true,
                        )
                        val opened = NativeAnimBridge.openAnimPlayer(source)
                        if (opened != null) {
                            mNativeAnimPlayer = opened
                            if (wouldDownsample) {
                                mWasDownsampled = true
                            }
                        } else if (!wouldDownsample && probe.byteLength <= ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES.toLong()) {
                            val bytes = readStreamUpToLimit(source, probe.byteLength.toInt())
                            if (bytes != null) {
                                mNativeAnimPlayer = NativeAnimBridge.openAnimPlayer(bytes)
                            }
                        }
                    }
                }
            } catch (_: Throwable) {
                // Fall back to standard ImageDecoder / BitmapFactory stream decoding below.
            } finally {
                if (mVideoAnimPlayer == null && mNativeAnimPlayer == null && mObtainedDrawable == null) {
                    try {
                        source.channel.position(0)
                    } catch (_: Throwable) {
                    }
                }
            }
        }

        if (mVideoAnimPlayer == null && mNativeAnimPlayer == null && mObtainedDrawable == null) {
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

    val animated: Boolean = mVideoAnimPlayer != null ||
        mNativeAnimPlayer != null ||
        (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P && mObtainedDrawable is AnimatedImageDrawable) ||
        mObtainedDrawable is AnimationDrawable
    val hasNativeAnimPlayer: Boolean
        get() = mNativeAnimPlayer != null
    val hasVideoAnimPlayer: Boolean
        get() = mVideoAnimPlayer != null
    val videoAnimPlayer: VideoAnimPlayerSession?
        get() = mVideoAnimPlayer
    val wasDownsampled: Boolean
        get() = mWasDownsampled
    val width: Int = mVideoAnimPlayer?.width
        ?: mNativeAnimPlayer?.width
        ?: (mObtainedDrawable as? BitmapDrawable)?.bitmap?.width
        ?: mObtainedDrawable!!.intrinsicWidth
    val height: Int = mVideoAnimPlayer?.height
        ?: mNativeAnimPlayer?.height
        ?: (mObtainedDrawable as? BitmapDrawable)?.bitmap?.height
        ?: mObtainedDrawable!!.intrinsicHeight
    val isRecycled: Boolean
        get() = mVideoAnimPlayer == null && mNativeAnimPlayer == null && mObtainedDrawable == null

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
    fun canUseDirectFullTextureUpload(): Boolean {
        if (animated || hardware) {
            return false
        }
        val drawable = mObtainedDrawable
        if (drawable !is BitmapDrawable) {
            return false
        }
        val bmp = drawable.bitmap ?: return false
        return !bmp.isRecycled && bmp.config == Bitmap.Config.ARGB_8888
    }

    @Synchronized
    fun recycle() {
        val videoPlayer = mVideoAnimPlayer
        val player = mNativeAnimPlayer
        val drawable = mObtainedDrawable
        if (videoPlayer == null && player == null && drawable == null) {
            return
        }
        if (videoPlayer != null) {
            mVideoAnimPlayer = null
            try {
                videoPlayer.close()
            } catch (_: Throwable) {
            }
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
            drawable.callback = null
            mObtainedDrawable = null
            if (drawable is BitmapDrawable) {
                val bmp = drawable.bitmap
                if (bmp != null && !bmp.isRecycled) {
                    val recycler = bitmapRecycler
                    if (recycler != null) {
                        recycler.invoke(bmp)
                    } else {
                        bmp.recycle()
                    }
                }
            }
        }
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

    fun prepareNextAnimFrame(lagMs: Int): Int {
        return mNativeAnimPlayer?.prepareNextFrame(lagMs) ?: delay
    }

    fun publishAnimFrame(): Boolean {
        return mNativeAnimPlayer?.publishFrame() ?: true
    }

    @Synchronized
    fun prepareFrameForRender() {
        if (mVideoAnimPlayer != null || mNativeAnimPlayer != null) {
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
            mVideoAnimPlayer?.let { return it.isOpaque }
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
        fun createPooled(bitmap: Bitmap, bitmapRecycler: (Bitmap) -> Unit): Image? {
            try {
                return Image(
                    null,
                    bitmap.toDrawable(Resources.getSystem()),
                    false,
                    bitmapRecycler = bitmapRecycler,
                )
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

        @JvmStatic
        internal fun createFromVideoPlayerForTest(
            player: VideoAnimPlayerSession,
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
                videoPlayer = player,
            )
        }

        /**
         * Decodes an already super-resolved multi-frame `.mp4` video or animated WebP/GIF directly
         * from a [FileInputStream] via zero-copy `ParcelFileDescriptor` / `mmap`.
         */
        @JvmStatic
        fun decodeAnimatedPreScaled(stream: FileInputStream): Image? {
            val probe = AnimatedImageDetector.inspectAnimatedStream(stream) ?: return null
            if (probe.isMp4Video) {
                if (probe.isJvmPayload) {
                    val inner = Mp4VideoCodec.extractJvmInnerAnimPayload(stream) ?: return null
                    val animDrawable = NativeAnimBridge.decodeJvmAnimDrawable(inner) ?: return null
                    return Image(null, animDrawable, hardware = false)
                }
                Mp4AnimPlayer.open(stream)?.let { videoPlayer ->
                    return Image(source = null, drawable = null, hardware = false, videoPlayer = videoPlayer)
                }
                return null
            }
            if (!probe.animatedGifOrWebp) {
                return null
            }
            if (probe.isJvmPayload) {
                if (probe.byteLength > ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES.toLong()) {
                    return null
                }
                val bytes = readStreamUpToLimit(stream, probe.byteLength.toInt()) ?: return null
                val animDrawable = NativeAnimBridge.decodeJvmAnimDrawable(bytes) ?: return null
                return Image(null, animDrawable, hardware = false)
            }
            NativeAnimBridge.openAnimPlayer(stream)?.let { player ->
                return Image(source = null, drawable = null, hardware = false, animPlayer = player)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                return try {
                    val mapped = stream.channel.map(FileChannel.MapMode.READ_ONLY, 0L, probe.byteLength)
                    val src = ImageDecoder.createSource(mapped)
                    val drawable = ImageDecoder.decodeDrawable(src) { decoder, _, _ ->
                        decoder.allocator = ALLOCATOR_SOFTWARE
                    }
                    if (drawable !is AnimatedImageDrawable) {
                        (drawable as? BitmapDrawable)?.bitmap?.recycle()
                        return null
                    }
                    Image(source = null, drawable = drawable, hardware = false)
                } catch (e: Throwable) {
                    Analytics.recordException(e)
                    null
                }
            }
            return null
        }

        /**
         * Decodes an already super-resolved multi-frame `.mp4` video or animated WebP/GIF directly
         * from [file] via zero-copy FD / `mmap`.
         */
        @JvmStatic
        fun decodeAnimatedPreScaled(file: File): Image? {
            if (!file.isFile || file.length() < 12L) {
                return null
            }
            val probe = AnimatedImageDetector.inspectAnimatedFile(file)
            if (probe != null && probe.isMp4Video && !probe.isJvmPayload) {
                Mp4AnimPlayer.open(file)?.let { videoPlayer ->
                    return Image(source = null, drawable = null, hardware = false, videoPlayer = videoPlayer)
                }
            }
            NativeAnimBridge.openAnimPlayerFile(file)?.let { player ->
                return Image(source = null, drawable = null, hardware = false, animPlayer = player)
            }
            return try {
                FileInputStream(file).use { fis -> decodeAnimatedPreScaled(fis) }
            } catch (_: Throwable) {
                null
            }
        }

        /**
         * Decodes an already super-resolved multi-frame `.mp4` video or animated WebP/test payload
         * without applying screen-size downsampling.
         */
        @JvmStatic
        fun decodeAnimatedPreScaled(bytes: ByteArray): Image? {
            if (bytes.isEmpty()) {
                return null
            }
            if (AnimatedImageDetector.isJvmAnimPayload(bytes)) {
                val animDrawable = NativeAnimBridge.decodeJvmAnimDrawable(bytes) ?: return null
                return Image(null, animDrawable, hardware = false)
            }
            if (AnimatedImageDetector.isMp4Video(bytes)) {
                Mp4AnimPlayer.open(bytes)?.let { videoPlayer ->
                    return Image(source = null, drawable = null, hardware = false, videoPlayer = videoPlayer)
                }
                return null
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