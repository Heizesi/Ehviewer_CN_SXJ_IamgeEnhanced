/*
 * Copyright (C) 2015 Hippo Seven
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.hippo.lib.glview.image;

import android.graphics.Color;
import android.graphics.RectF;
import android.graphics.SurfaceTexture;
import android.graphics.drawable.Animatable;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.os.Handler;
import android.os.Looper;
import android.os.Process;
import android.os.SystemClock;
import android.view.Surface;

import androidx.annotation.IntDef;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.hippo.ehviewer.enhance.Mp4AnimPlayer;
import com.hippo.ehviewer.enhance.VideoAnimPlayerSession;
import com.hippo.lib.glview.annotation.RenderThread;
import com.hippo.lib.glview.glrenderer.BasicTexture;
import com.hippo.lib.glview.glrenderer.GLCanvas;
import com.hippo.lib.glview.glrenderer.NativeTexture;
import com.hippo.lib.glview.glrenderer.Texture;
import com.hippo.lib.glview.view.GLRoot;
import com.hippo.lib.yorozuya.thread.InfiniteThreadExecutor;
import com.hippo.lib.yorozuya.thread.PVLock;
import com.hippo.lib.yorozuya.thread.PriorityThreadFactory;

import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.ref.WeakReference;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.LinkedList;
import java.util.concurrent.Executor;
import java.util.concurrent.atomic.AtomicBoolean;

//public class ImageTexture implements Texture, Animatable {
//
//    private static final int TILE_SMALL = 0;
//    private static final int TILE_LARGE = 1;
//    private static final int SMALL_CONTENT_SIZE = 254;
//    private static final int SMALL_BORDER_SIZE = 1;
//    private static final int SMALL_TILE_SIZE = SMALL_CONTENT_SIZE + 2 * SMALL_BORDER_SIZE;
//    private static final int LARGE_CONTENT_SIZE = SMALL_CONTENT_SIZE * 2;
//    private static final int LARGE_BORDER_SIZE = SMALL_BORDER_SIZE * 2;
//    private static final int LARGE_TILE_SIZE = LARGE_CONTENT_SIZE + 2 * LARGE_BORDER_SIZE;
//    private static final int INIT_CAPACITY = 8;
//    // We are targeting at 60fps, so we have 16ms for each frame.
//    // In this 16ms, we use about 4~8 ms to upload tiles.
//    private static final long UPLOAD_TILE_LIMIT = 4; // ms
//    private static final Executor sThreadExecutor;
//    private static final PVLock sPVLock;
//    private static final Object sFreeTileLock = new Object();
//    private static Tile sSmallFreeTileHead = null;
//    private static Tile sLargeFreeTileHead = null;
//
//    static {
//        sThreadExecutor = new InfiniteThreadExecutor(10 * 1000, new LinkedList<Runnable>(),
//                new PriorityThreadFactory("ImageTexture$AnimateTask", Process.THREAD_PRIORITY_BACKGROUND));
//        sPVLock = new PVLock(3);
//    }
//
//    private final ImageWrapper mImage;
//    private final Tile[] mTiles;  // Can be modified in different threads.
//    private final int mWidth;
//    // Should be protected by "synchronized."
//    private final int mHeight;
//    private final boolean mOpaque;
//    private final RectF mSrcRect = new RectF();
//    private final RectF mDestRect = new RectF();
//    private final AtomicBoolean mRunning = new AtomicBoolean();
//    private final AtomicBoolean mRequestAnimation = new AtomicBoolean();
//    private final AtomicBoolean mFrameDirty = new AtomicBoolean();
//    private final AtomicBoolean mNeedRelease = new AtomicBoolean();
//    private final AtomicBoolean mReleased = new AtomicBoolean();
//    private int mUploadIndex = 0;
//    private boolean mImageBusy = false;
//    private Runnable mAnimateRunnable = null;
//
//    private WeakReference<Callback> mCallback;
//
//    /**
//     * Call {@link ImageWrapper#obtain()} first
//     */
//    public ImageTexture(@NonNull ImageWrapper image) {
//        mImage = image;
//        int width = mWidth = image.getWidth();
//        int height = mHeight = image.getHeight();
//        boolean opaque = mOpaque = image.isOpaque();
//        ArrayList<Tile> list = new ArrayList<>();
//
//        for (int x = 0; x < width; x += LARGE_CONTENT_SIZE) {
//            for (int y = 0; y < height; y += LARGE_CONTENT_SIZE) {
//                int w = Math.min(LARGE_CONTENT_SIZE, width - x);
//                int h = Math.min(LARGE_CONTENT_SIZE, height - y);
//
//                if (w <= SMALL_CONTENT_SIZE) {
//                    Tile tile = obtainSmallTile();
//                    tile.offsetX = x;
//                    tile.offsetY = y;
//                    tile.image = image;
//                    tile.setSize(TILE_SMALL, w, Math.min(SMALL_CONTENT_SIZE, h));
//                    tile.setOpaque(opaque);
//                    list.add(tile);
//
//                    int nextHeight = h - SMALL_CONTENT_SIZE;
//                    if (nextHeight > 0) {
//                        Tile nextTile = obtainSmallTile();
//                        nextTile.offsetX = x;
//                        nextTile.offsetY = y + SMALL_CONTENT_SIZE;
//                        nextTile.image = image;
//                        nextTile.setSize(TILE_SMALL, w, nextHeight);
//                        nextTile.setOpaque(opaque);
//                        list.add(nextTile);
//                    }
//                } else if (h <= SMALL_CONTENT_SIZE) {
//                    Tile tile = obtainSmallTile();
//                    tile.offsetX = x;
//                    tile.offsetY = y;
//                    tile.image = image;
//                    tile.setSize(TILE_SMALL, Math.min(SMALL_CONTENT_SIZE, w), h);
//                    tile.setOpaque(opaque);
//                    list.add(tile);
//
//                    int nextWidth = w - SMALL_CONTENT_SIZE;
//                    if (nextWidth > 0) {
//                        Tile nextTile = obtainSmallTile();
//                        nextTile.offsetX = x + SMALL_CONTENT_SIZE;
//                        nextTile.offsetY = y;
//                        nextTile.image = image;
//                        nextTile.setSize(TILE_SMALL, nextWidth, h);
//                        nextTile.setOpaque(opaque);
//                        list.add(nextTile);
//                    }
//                } else {
//                    Tile tile = obtainLargeTile();
//                    tile.offsetX = x;
//                    tile.offsetY = y;
//                    tile.image = image;
//                    tile.setSize(TILE_LARGE, w, h);
//                    tile.setOpaque(opaque);
//                    list.add(tile);
//                }
//            }
//        }
//
//        mTiles = list.toArray(new Tile[list.size()]);
//    }
//
//    private static Tile obtainSmallTile() {
//        synchronized (sFreeTileLock) {
//            Tile result = sSmallFreeTileHead;
//            if (result == null) {
//                return new Tile();
//            } else {
//                sSmallFreeTileHead = result.nextFreeTile;
//                result.nextFreeTile = null;
//            }
//            return result;
//        }
//    }
//
//    private static Tile obtainLargeTile() {
//        synchronized (sFreeTileLock) {
//            Tile result = sLargeFreeTileHead;
//            if (result == null) {
//                return new Tile();
//            } else {
//                sLargeFreeTileHead = result.nextFreeTile;
//                result.nextFreeTile = null;
//            }
//            return result;
//        }
//    }
//
//    // We want to draw the "source" on the "target".
//    // This method is to find the "output" rectangle which is
//    // the corresponding area of the "src".
//    //                                   (x,y)  target
//    // (x0,y0)  source                     +---------------+
//    //    +----------+                     |               |
//    //    | src      |                     | output        |
//    //    | +--+     |    linear map       | +----+        |
//    //    | +--+     |    ---------->      | |    |        |
//    //    |          | by (scaleX, scaleY) | +----+        |
//    //    +----------+                     |               |
//    //      Texture                        +---------------+
//    //                                          Canvas
//    private static void mapRect(RectF output,
//                                RectF src, float x0, float y0, float x, float y, float scaleX,
//                                float scaleY) {
//        output.set(x + (src.left - x0) * scaleX,
//                y + (src.top - y0) * scaleY,
//                x + (src.right - x0) * scaleX,
//                y + (src.bottom - y0) * scaleY);
//    }
//
//    public Callback getCallback() {
//        if (mCallback != null) {
//            return mCallback.get();
//        }
//        return null;
//    }
//
//    public final void setCallback(Callback cb) {
//        mCallback = new WeakReference<>(cb);
//    }
//
//    public void invalidateSelf() {
//        final Callback callback = getCallback();
//        if (callback != null) {
//            callback.invalidateImageTexture(this);
//        }
//    }
//
//    @Override
//    public void start() {
//        synchronized (mImage) {
//            if (!mImageBusy) {
//                mImageBusy = true;
//            } else {
//                mRequestAnimation.lazySet(true);
//                return;
//            }
//        }
//
////        boolean end = mReleased.get() || mImage.isImageRecycled() || mNeedRelease.get() ||
////                (!mImage.getAnimated()) || mRunning.get();
//        boolean end = mReleased.get() || mNeedRelease.get() ||
//                (mImage.isCompleted() && mImage.getFrameCount() <= 1) || mRunning.get();
//
//        synchronized (mImage) {
//            mImageBusy = false;
//        }
//
//        if (end) {
//            return;
//        }
//
//        mRunning.lazySet(true);
//
//        synchronized (mImage) {
//            if (mAnimateRunnable == null) {
//                Runnable runnable = new AnimateRunnable();
//                mAnimateRunnable = runnable;
//                sThreadExecutor.execute(runnable);
//            }
//        }
//    }
//
//    @Override
//    public void stop() {
//        mRunning.lazySet(false);
//        mRequestAnimation.lazySet(false);
//    }
//
//    @Override
//    public boolean isRunning() {
//        return mRunning.get();
//    }
//
//    private boolean uploadNextTile(GLCanvas canvas) {
//        if (mUploadIndex == mTiles.length) return true;
//
//        synchronized (mTiles) {
//            Tile next = mTiles[mUploadIndex++];
//
//            // Make sure tile has not already been recycled by the time
//            // this is called (race condition in onGLIdle)
//            if (next.image != null) {
//                boolean hasBeenLoad = next.isLoaded();
//                next.updateContent(canvas);
//
//                // It will take some time for a texture to be drawn for the first
//                // time. When scrolling, we need to draw several tiles on the screen
//                // at the same time. It may cause a UI jank even these textures has
//                // been uploaded.
//                if (!hasBeenLoad) next.draw(canvas, 0, 0);
//            }
//        }
//        return mUploadIndex == mTiles.length;
//    }
//
//    @Override
//    public int getWidth() {
//        return mWidth;
//    }
//
//    @Override
//    public int getHeight() {
//        return mHeight;
//    }
//
//    @RenderThread
//    private void syncFrame() {
//        if (mFrameDirty.getAndSet(false)) {
//            // invalid tiles
//            for (Tile tile : mTiles) {
//                tile.invalidateContent();
//            }
//        }
//    }
//
//    @Override
//    public void draw(GLCanvas canvas, int x, int y) {
//        draw(canvas, x, y, mWidth, mHeight);
//    }
//
//    // Draws the texture on to the specified rectangle.
//    @Override
//    public void draw(GLCanvas canvas, int x, int y, int w, int h) {
//        RectF src = mSrcRect;
//        RectF dest = mDestRect;
//        float scaleX = (float) w / mWidth;
//        float scaleY = (float) h / mHeight;
//
//        syncFrame();
//        for (Tile t : mTiles) {
//            src.set(0, 0, t.contentWidth, t.contentHeight);
//            src.offset(t.offsetX, t.offsetY);
//            mapRect(dest, src, 0, 0, x, y, scaleX, scaleY);
//            src.offset(t.borderSize - t.offsetX, t.borderSize - t.offsetY);
//            canvas.drawTexture(t, src, dest);
//        }
//    }
//
//    // Draws a sub region of this texture on to the specified rectangle.
//    @Override
//    public void draw(GLCanvas canvas, RectF source, RectF target) {
//        RectF src = mSrcRect;
//        RectF dest = mDestRect;
//        float x0 = source.left;
//        float y0 = source.top;
//        float x = target.left;
//        float y = target.top;
//        float scaleX = target.width() / source.width();
//        float scaleY = target.height() / source.height();
//
//        syncFrame();
//        for (Tile t : mTiles) {
//            src.set(0, 0, t.contentWidth, t.contentHeight);
//            src.offset(t.offsetX, t.offsetY);
//            if (!src.intersect(source)) {
//                continue;
//            }
//            mapRect(dest, src, x0, y0, x, y, scaleX, scaleY);
//            src.offset(t.borderSize - t.offsetX, t.borderSize - t.offsetY);
//            canvas.drawTexture(t, src, dest);
//        }
//    }
//
//    // Draws a mixed color of this texture and a specified color onto the
//    // a rectangle. The used color is: from * (1 - ratio) + to * ratio.
//    public void drawMixed(GLCanvas canvas, int color, float ratio,
//                          int x, int y, int width, int height) {
//        RectF src = mSrcRect;
//        RectF dest = mDestRect;
//        float scaleX = (float) width / mWidth;
//        float scaleY = (float) height / mHeight;
//
//        syncFrame();
//        for (Tile t : mTiles) {
//            src.set(0, 0, t.contentWidth, t.contentHeight);
//            src.offset(t.offsetX, t.offsetY);
//            mapRect(dest, src, 0, 0, x, y, scaleX, scaleY);
//            src.offset(t.borderSize - t.offsetX, t.borderSize - t.offsetY);
//            canvas.drawMixed(t, color, ratio, src, dest);
//        }
//    }
//
//    public void drawMixed(GLCanvas canvas, int color, float ratio,
//                          RectF source, RectF target) {
//        RectF src = mSrcRect;
//        RectF dest = mDestRect;
//        float x0 = source.left;
//        float y0 = source.top;
//        float x = target.left;
//        float y = target.top;
//        float scaleX = target.width() / source.width();
//        float scaleY = target.height() / source.height();
//
//        syncFrame();
//        for (Tile t : mTiles) {
//            src.set(0, 0, t.contentWidth, t.contentHeight);
//            src.offset(t.offsetX, t.offsetY);
//            if (!src.intersect(source)) {
//                continue;
//            }
//            mapRect(dest, src, x0, y0, x, y, scaleX, scaleY);
//            src.offset(t.borderSize - t.offsetX, t.borderSize - t.offsetY);
//            canvas.drawMixed(t, color, ratio, src, dest);
//        }
//    }
//
//    @Override
//    public boolean isOpaque() {
//        return mOpaque;
//    }
//
//    public boolean isReady() {
//        return mUploadIndex == mTiles.length;
//    }
//
//    public void recycle() {
//        mRunning.lazySet(false);
//
//        for (Tile mTile : mTiles) {
//            mTile.free();
//        }
//
//        boolean releaseNow;
//
//        synchronized (mImage) {
//            if (!mImageBusy) {
//                releaseNow = true;
//                mImageBusy = true;
//            } else {
//                releaseNow = false;
//                mNeedRelease.lazySet(true);
//            }
//        }
//
//        if (releaseNow) {
//            if (!mReleased.get()) {
//                mImage.release();
//                mReleased.lazySet(true);
//            }
//            synchronized (mImage) {
//                mImageBusy = false;
//            }
//        }
//    }
//
//    @IntDef({TILE_SMALL, TILE_LARGE})
//    @Retention(RetentionPolicy.SOURCE)
//    private @interface TileType {
//    }
//
//    public interface Callback {
//        void invalidateImageTexture(ImageTexture who);
//    }
//
//    public static class Uploader implements GLRoot.OnGLIdleListener {
//        private final ArrayDeque<ImageTexture> mTextures =
//                new ArrayDeque<>(INIT_CAPACITY);
//
//        private final GLRoot mGlRoot;
//        private boolean mIsQueued = false;
//
//        public Uploader(GLRoot glRoot) {
//            mGlRoot = glRoot;
//        }
//
//        public synchronized void clear() {
//            mTextures.clear();
//        }
//
//        public synchronized void addTexture(ImageTexture t) {
//            if (t.isReady()) return;
//            mTextures.addLast(t);
//
//            if (mIsQueued) return;
//            mIsQueued = true;
//            mGlRoot.addOnGLIdleListener(this);
//        }
//
//        @Override
//        public boolean onGLIdle(GLCanvas canvas, boolean renderRequested) {
//            ArrayDeque<ImageTexture> deque = mTextures;
//            synchronized (this) {
//                long now = SystemClock.uptimeMillis();
//                long dueTime = now + UPLOAD_TILE_LIMIT;
//                while (now < dueTime && !deque.isEmpty()) {
//                    ImageTexture t = deque.peekFirst();
//                    if (t.uploadNextTile(canvas)) {
//                        deque.removeFirst();
//                        mGlRoot.requestRender();
//                    }
//                    now = SystemClock.uptimeMillis();
//                }
//                mIsQueued = !mTextures.isEmpty();
//
//                // return true to keep this listener in the queue
//                return mIsQueued;
//            }
//        }
//    }
//
//    private static class Tile extends NativeTexture {
//
//        public int offsetX;
//        public int offsetY;
//        public ImageWrapper image;
//        public Tile nextFreeTile;
//        public int contentWidth;
//        public int contentHeight;
//        public int borderSize;
//        @TileType
//        private int mTileType;
//
//        private static void freeSmallTile(Tile tile) {
//            tile.invalidate();
//            synchronized (sFreeTileLock) {
//                tile.nextFreeTile = sSmallFreeTileHead;
//                sSmallFreeTileHead = tile;
//            }
//        }
//
//        private static void freeLargeTile(Tile tile) {
//            tile.invalidate();
//            synchronized (sFreeTileLock) {
//                tile.nextFreeTile = sLargeFreeTileHead;
//                sLargeFreeTileHead = tile;
//            }
//        }
//
//        public void setSize(@TileType int tileType, int width, int height) {
//            mTileType = tileType;
//            int tileSize;
//            if (tileType == TILE_SMALL) {
//                borderSize = SMALL_BORDER_SIZE;
//                tileSize = SMALL_TILE_SIZE;
//            } else if (tileType == TILE_LARGE) {
//                borderSize = LARGE_BORDER_SIZE;
//                tileSize = LARGE_TILE_SIZE;
//            } else {
//                throw new IllegalStateException("Not support tile type: " + tileType);
//            }
//            contentWidth = width;
//            contentHeight = height;
//
//            mWidth = width + 2 * borderSize;
//            mHeight = height + 2 * borderSize;
//            mTextureWidth = tileSize;
//            mTextureHeight = tileSize;
//        }
//
//        @Override
//        protected void texImage(boolean init) {
//            if (image != null && !image.isRecycled()) {
//                int w, h;
//                if (init) {
//                    w = mTextureWidth;
//                    h = mTextureHeight;
//                } else {
//                    w = mWidth;
//                    h = mHeight;
//                }
//                image.texImage(init, offsetX - borderSize, offsetY - borderSize, w, h);
//            }
//        }
//
//        private void invalidate() {
//            invalidateContent();
//            image = null;
//        }
//
//        public void free() {
//            switch (mTileType) {
//                case TILE_SMALL:
//                    freeSmallTile(this);
//                    break;
//                case TILE_LARGE:
//                    freeLargeTile(this);
//                    break;
//                default:
//                    throw new IllegalStateException("Not support tile type: " + mTileType);
//            }
//        }
//    }
//
//    private class AnimateRunnable implements Runnable {
//
//        public void doRun() {
//            long lastTime = System.nanoTime();
//            long lastDelay = -1L;
//
//            synchronized (mImage) {
//                // Check released, image busy, Need release
//                if (mReleased.get() || mImage.isImageRecycled() || mImageBusy || mNeedRelease.get()) {
//                    mAnimateRunnable = null;
//                    return;
//                }
//                // Obtain image
//                mImageBusy = true;
//            }
//            if (!mImage.isCompleted()) {
//                try {
//                    sPVLock.p();
//                } catch (InterruptedException e) {
//                    // Ignore
//                }
//                if (!mNeedRelease.get()) {
//                    mImage.complete();
//                }
//                sPVLock.v();
//            }
//
//            int frameCount = mImage.getFrameCount();
//            synchronized (mImage) {
//                // Release image
//                mImageBusy = false;
//                // Check need release, frameCount <= 1
////                if (mNeedRelease.get() || !mImage.getAnimated()) {
//                // Check need release, frameCount <= 1
//                if (mNeedRelease.get() || frameCount <= 1) {
//                    mAnimateRunnable = null;
//                    return;
//                }
//            }
//
//            if (mRequestAnimation.get()) {
//                mRunning.lazySet(true);
//            }
//
//            for (; ; ) {
//                // Obtain
//                synchronized (mImage) {
//                    // Check released, image busy, Need release, not running
//                    if (mReleased.get() || mImage.isImageRecycled() || mImageBusy || mNeedRelease.get() || !mRunning.get()) {
//                        mAnimateRunnable = null;
//                        return;
//                    }
//                    // Obtain image
//                    mImageBusy = true;
//                }
//
////                mImage.start();
//                mImage.advance();
//                long delay = mImage.getDelay();
//                long time = System.nanoTime();
//                if (-1L != lastDelay) {
//                    delay -= (time - lastTime) / 1000000 - lastDelay;
//                }
//                lastTime = time;
//                lastDelay = delay;
//                mFrameDirty.lazySet(true);
//                invalidateSelf();
//
//                synchronized (mImage) {
//                    // Release image
//                    mImageBusy = false;
//                }
//
//                if (delay > 0) {
//                    try {
//                        Thread.sleep(delay);
//                    } catch (InterruptedException e) {
//                        // Ignore
//                    }
//                }
//            }
//        }
//
//        @Override
//        public void run() {
//            doRun();
//
//            while (mNeedRelease.get()) {
//                // Obtain
//                synchronized (mImage) {
//                    // Check released
//                    if (mReleased.get() || mImage.isImageRecycled()) {
//                        break;
//                    }
//                    // Check image busy
//                    if (mImageBusy) {
//                        // Image is busy, means it is recycling
//                        break;
//                    }
//                    // Obtain image
//                    mImageBusy = true;
//                }
//
//                if (!mReleased.get()) {
//                    mImage.release();
//                    mReleased.lazySet(true);
//                }
//
//                synchronized (mImage) {
//                    // Release image
//                    mImageBusy = false;
//                }
//            }
//        }
//    }
//}

public class ImageTexture implements Texture, Animatable {

    private static final int TILE_SMALL = 0;
    private static final int TILE_LARGE = 1;
    private static final int TILE_FULL = 2;
    private static volatile int sMaxGlTextureSize = 4096;
    private static final int MAX_STATIC_FULL_TEX_SIZE = 4096;
    private static final int SMALL_CONTENT_SIZE = 254;
    private static final int SMALL_BORDER_SIZE = 1;
    private static final int SMALL_TILE_SIZE = SMALL_CONTENT_SIZE + 2 * SMALL_BORDER_SIZE;
    private static final int LARGE_CONTENT_SIZE = SMALL_CONTENT_SIZE * 2;
    private static final int LARGE_BORDER_SIZE = SMALL_BORDER_SIZE * 2;
    private static final int LARGE_TILE_SIZE = LARGE_CONTENT_SIZE + 2 * LARGE_BORDER_SIZE;
    private static final int INIT_CAPACITY = 8;
    // We are targeting at 60fps, so we have 16ms for each frame.
    // In this 16ms, we use about 4~8 ms to upload tiles.
    private static final long UPLOAD_TILE_LIMIT = 4; // ms
    private static final Executor sThreadExecutor;
    private static final PVLock sPVLock;
    private static final Object sFreeTileLock = new Object();
    private static Tile sSmallFreeTileHead = null;
    private static Tile sLargeFreeTileHead = null;

    static {
        sThreadExecutor = new InfiniteThreadExecutor(10 * 1000, new LinkedList<Runnable>(),
                new PriorityThreadFactory("ImageTexture$AnimateTask", Process.THREAD_PRIORITY_DISPLAY));
        sPVLock = new PVLock(3);
    }

    public static void updateMaxGlTextureSize(int maxSize) {
        if (maxSize >= 2048) {
            sMaxGlTextureSize = maxSize;
        }
    }

    public static int getMaxGlTextureSize() {
        return sMaxGlTextureSize;
    }

    private final ImageWrapper mImage;
    private final Tile[] mTiles;  // Can be modified in different threads.
    @Nullable
    private final OesVideoTile mOesTile;
    private volatile boolean mOesReady = false;
    @Nullable
    private volatile Uploader mPendingUploader = null;
    private final int mWidth;
    // Should be protected by "synchronized."
    private final int mHeight;
    private final boolean mOpaque;
    private final RectF mSrcRect = new RectF();
    private final RectF mDestRect = new RectF();
    private final AtomicBoolean mRunning = new AtomicBoolean();
    private final AtomicBoolean mRequestAnimation = new AtomicBoolean();
    private final AtomicBoolean mFrameDirty = new AtomicBoolean();
    private final AtomicBoolean mNeedRelease = new AtomicBoolean();
    private final AtomicBoolean mReleased = new AtomicBoolean();
    private static final long MIN_ANIM_FRAME_DELAY_MS = 4L;
    private static final long MAX_ANIM_SKIP_LAG_MS = 500L;
    private static final long STALL_REANCHOR_NS = 500_000_000L;

    private final AtomicBoolean mRecycled = new AtomicBoolean(false);
    private int mUploadIndex = 0;
    private boolean mImageBusy = false;
    private Runnable mAnimateRunnable = null;
    @Nullable
    private volatile Thread mAnimateThread = null;

    private WeakReference<Callback> mCallback;

    /**
     * Call {@link ImageWrapper#obtain()} first
     */
    public ImageTexture(@NonNull ImageWrapper image) {
        mImage = image;
        int width = mWidth = image.getWidth();
        int height = mHeight = image.getHeight();
        boolean opaque = mOpaque = image.isOpaque();
        VideoAnimPlayerSession videoPlayer = image.hasVideoAnimPlayer() ? image.getVideoAnimPlayer() : null;
        if (videoPlayer != null && width > 0 && height > 0) {
            mOesTile = new OesVideoTile(this, videoPlayer, width, height);
            mTiles = new Tile[0];
            return;
        }
        mOesTile = null;

        boolean directStaticFull = image.canUseDirectFullTextureUpload();
        if ((image.hasNativeAnimPlayer() || directStaticFull) && sMaxGlTextureSize <= 4096) {
            try {
                int[] maxTex = new int[1];
                GLES20.glGetIntegerv(GLES20.GL_MAX_TEXTURE_SIZE, maxTex, 0);
                updateMaxGlTextureSize(maxTex[0]);
            } catch (Throwable ignored) {
            }
        }
        ArrayList<Tile> list = new ArrayList<>();

        int maxStaticTex = Math.min(sMaxGlTextureSize, MAX_STATIC_FULL_TEX_SIZE);
        boolean useFullTile = width > 0 && height > 0 && (
                (image.hasNativeAnimPlayer() && width <= sMaxGlTextureSize && height <= sMaxGlTextureSize)
                || (directStaticFull && width <= maxStaticTex && height <= maxStaticTex)
        );
        if (useFullTile) {
            Tile fullTile = new Tile();
            fullTile.offsetX = 0;
            fullTile.offsetY = 0;
            fullTile.image = image;
            fullTile.setSize(TILE_FULL, width, height);
            fullTile.setOpaque(opaque);
            list.add(fullTile);
        } else {
            for (int x = 0; x < width; x += LARGE_CONTENT_SIZE) {
                for (int y = 0; y < height; y += LARGE_CONTENT_SIZE) {
                    int w = Math.min(LARGE_CONTENT_SIZE, width - x);
                    int h = Math.min(LARGE_CONTENT_SIZE, height - y);

                    if (w <= SMALL_CONTENT_SIZE) {
                        Tile tile = obtainSmallTile();
                        tile.offsetX = x;
                        tile.offsetY = y;
                        tile.image = image;
                        tile.setSize(TILE_SMALL, w, Math.min(SMALL_CONTENT_SIZE, h));
                        tile.setOpaque(opaque);
                        list.add(tile);

                        int nextHeight = h - SMALL_CONTENT_SIZE;
                        if (nextHeight > 0) {
                            Tile nextTile = obtainSmallTile();
                            nextTile.offsetX = x;
                            nextTile.offsetY = y + SMALL_CONTENT_SIZE;
                            nextTile.image = image;
                            nextTile.setSize(TILE_SMALL, w, nextHeight);
                            nextTile.setOpaque(opaque);
                            list.add(nextTile);
                        }
                    } else if (h <= SMALL_CONTENT_SIZE) {
                        Tile tile = obtainSmallTile();
                        tile.offsetX = x;
                        tile.offsetY = y;
                        tile.image = image;
                        tile.setSize(TILE_SMALL, Math.min(SMALL_CONTENT_SIZE, w), h);
                        tile.setOpaque(opaque);
                        list.add(tile);

                        int nextWidth = w - SMALL_CONTENT_SIZE;
                        if (nextWidth > 0) {
                            Tile nextTile = obtainSmallTile();
                            nextTile.offsetX = x + SMALL_CONTENT_SIZE;
                            nextTile.offsetY = y;
                            nextTile.image = image;
                            nextTile.setSize(TILE_SMALL, nextWidth, h);
                            nextTile.setOpaque(opaque);
                            list.add(nextTile);
                        }
                    } else {
                        Tile tile = obtainLargeTile();
                        tile.offsetX = x;
                        tile.offsetY = y;
                        tile.image = image;
                        tile.setSize(TILE_LARGE, w, h);
                        tile.setOpaque(opaque);
                        list.add(tile);
                    }
                }
            }
        }

        mTiles = list.toArray(new Tile[list.size()]);
    }

    public int getTileCountForTest() {
        return mOesTile != null ? 1 : mTiles.length;
    }

    public boolean hasOesVideoTileForTest() {
        return mOesTile != null;
    }

    void onOesFrameAvailable() {
        Uploader uploader = mPendingUploader;
        if (uploader != null) {
            uploader.notifyExternalFrameAvailable();
        }
        invalidateSelf();
    }

    void setPendingUploader(@Nullable Uploader uploader) {
        mPendingUploader = uploader;
    }

    boolean isWaitingAsyncExternalFrame() {
        return mOesTile != null && !mOesReady && !mRecycled.get();
    }

    private static Tile obtainSmallTile() {
        synchronized (sFreeTileLock) {
            Tile result = sSmallFreeTileHead;
            if (result == null) {
                return new Tile();
            } else {
                sSmallFreeTileHead = result.nextFreeTile;
                result.nextFreeTile = null;
            }
            return result;
        }
    }

    private static Tile obtainLargeTile() {
        synchronized (sFreeTileLock) {
            Tile result = sLargeFreeTileHead;
            if (result == null) {
                return new Tile();
            } else {
                sLargeFreeTileHead = result.nextFreeTile;
                result.nextFreeTile = null;
            }
            return result;
        }
    }

    // We want to draw the "source" on the "target".
    // This method is to find the "output" rectangle which is
    // the corresponding area of the "src".
    //                                   (x,y)  target
    // (x0,y0)  source                     +---------------+
    //    +----------+                     |               |
    //    | src      |                     | output        |
    //    | +--+     |    linear map       | +----+        |
    //    | +--+     |    ---------->      | |    |        |
    //    |          | by (scaleX, scaleY) | +----+        |
    //    +----------+                     |               |
    //      Texture                        +---------------+
    //                                          Canvas
    private static void mapRect(RectF output,
                                RectF src, float x0, float y0, float x, float y, float scaleX,
                                float scaleY) {
        output.set(x + (src.left - x0) * scaleX,
                y + (src.top - y0) * scaleY,
                x + (src.right - x0) * scaleX,
                y + (src.bottom - y0) * scaleY);
    }

    public Callback getCallback() {
        if (mCallback != null) {
            return mCallback.get();
        }
        return null;
    }

    public final void setCallback(Callback cb) {
        mCallback = new WeakReference<>(cb);
    }

    public void invalidateSelf() {
        final Callback callback = getCallback();
        if (callback != null) {
            callback.invalidateImageTexture(this);
        }
    }

    @Override
    public void start() {
        if (mOesTile != null) {
            if (mReleased.get() || mRecycled.get() || mNeedRelease.get() || mImage.isImageRecycled()) {
                return;
            }
            if (mRunning.compareAndSet(false, true)) {
                mOesTile.setPlaying(true);
            }
            return;
        }
        synchronized (mImage) {
            if (!mImageBusy) {
                mImageBusy = true;
            } else {
                mRequestAnimation.lazySet(true);
                return;
            }
        }

        boolean end = mReleased.get() || mImage.isImageRecycled() || mNeedRelease.get() ||
                (!mImage.getAnimated()) || mRunning.get();

        synchronized (mImage) {
            mImageBusy = false;
            mImage.notifyAll();
        }

        if (end) {
            return;
        }

        mRunning.lazySet(true);

        synchronized (mImage) {
            if (mAnimateRunnable == null) {
                Runnable runnable = new AnimateRunnable();
                mAnimateRunnable = runnable;
                sThreadExecutor.execute(runnable);
            }
        }
    }

    @Override
    public void stop() {
        mRunning.lazySet(false);
        mRequestAnimation.lazySet(false);
        if (mOesTile != null) {
            mOesTile.setPlaying(false);
            return;
        }
        Thread t = mAnimateThread;
        if (t != null) {
            t.interrupt();
        }
    }

    @Override
    public boolean isRunning() {
        return mRunning.get();
    }

    private boolean uploadNextTile(GLCanvas canvas) {
        if (mRecycled.get()) return true;
        if (mOesTile != null) {
            if (mOesReady) {
                mPendingUploader = null;
                return true;
            }
            if (mOesTile.ensureBoundAndLatched(canvas) || mOesTile.hasPrimeTimedOut()) {
                mOesReady = true;
                mPendingUploader = null;
                return true;
            }
            return false;
        }
        if (mUploadIndex == mTiles.length) return true;

        synchronized (mTiles) {
            if (mRecycled.get() || mUploadIndex == mTiles.length) return true;
            Tile next = mTiles[mUploadIndex++];

            // Make sure tile has not already been recycled by the time
            // this is called (race condition in onGLIdle)
            if (next.image != null) {
                boolean hasBeenLoad = next.isLoaded();
                next.updateContent(canvas);

                // It will take some time for a texture to be drawn for the first
                // time. When scrolling, we need to draw several tiles on the screen
                // at the same time. It may cause a UI jank even these textures has
                // been uploaded.
                if (!hasBeenLoad) next.draw(canvas, 0, 0);
            }
        }
        return mUploadIndex == mTiles.length;
    }

    @Override
    public int getWidth() {
        return mWidth;
    }

    @Override
    public int getHeight() {
        return mHeight;
    }

    @RenderThread
    private void syncFrame() {
        if (mFrameDirty.getAndSet(false)) {
            if (!mRecycled.get() && !mReleased.get()) {
                mImage.prepareFrameForRender();
            }
            // invalid tiles
            for (Tile tile : mTiles) {
                tile.invalidateContent();
            }
        }
    }

    @Override
    public void draw(GLCanvas canvas, int x, int y) {
        draw(canvas, x, y, mWidth, mHeight);
    }

    // Draws the texture on to the specified rectangle.
    @Override
    public void draw(GLCanvas canvas, int x, int y, int w, int h) {
        if (mOesTile != null) {
            mSrcRect.set(0, 0, mWidth, mHeight);
            mDestRect.set(x, y, x + w, y + h);
            drawOesTile(canvas, mOesTile, mSrcRect, mDestRect);
            return;
        }
        RectF src = mSrcRect;
        RectF dest = mDestRect;
        float scaleX = (float) w / mWidth;
        float scaleY = (float) h / mHeight;

        syncFrame();
        for (Tile t : mTiles) {
            src.set(0, 0, t.contentWidth, t.contentHeight);
            src.offset(t.offsetX, t.offsetY);
            mapRect(dest, src, 0, 0, x, y, scaleX, scaleY);
            src.offset(t.borderSize - t.offsetX, t.borderSize - t.offsetY);
            canvas.drawTexture(t, src, dest);
        }
    }

    // Draws a sub region of this texture on to the specified rectangle.
    @Override
    public void draw(GLCanvas canvas, RectF source, RectF target) {
        if (mOesTile != null) {
            drawOesTile(canvas, mOesTile, source, target);
            return;
        }
        RectF src = mSrcRect;
        RectF dest = mDestRect;
        float x0 = source.left;
        float y0 = source.top;
        float x = target.left;
        float y = target.top;
        float scaleX = target.width() / source.width();
        float scaleY = target.height() / source.height();

        syncFrame();
        for (Tile t : mTiles) {
            src.set(0, 0, t.contentWidth, t.contentHeight);
            src.offset(t.offsetX, t.offsetY);
            if (!src.intersect(source)) {
                continue;
            }
            mapRect(dest, src, x0, y0, x, y, scaleX, scaleY);
            src.offset(t.borderSize - t.offsetX, t.borderSize - t.offsetY);
            canvas.drawTexture(t, src, dest);
        }
    }

    private void drawOesTile(GLCanvas canvas, OesVideoTile oesTile, RectF source, RectF target) {
        if (mRecycled.get() || target.width() <= 0f || target.height() <= 0f || source.width() <= 0f || source.height() <= 0f) {
            return;
        }
        RectF clippedSrc = mSrcRect;
        RectF clippedDst = mDestRect;
        clippedSrc.set(0, 0, mWidth, mHeight);
        if (!clippedSrc.intersect(source)) {
            return;
        }
        float scaleX = target.width() / source.width();
        float scaleY = target.height() / source.height();
        mapRect(clippedDst, clippedSrc, source.left, source.top, target.left, target.top, scaleX, scaleY);
        if (!oesTile.ensureBoundAndLatched(canvas)) {
            return;
        }
        float cutX = mImage.getCutLeft();
        float cutY = mImage.getCutTop();
        oesTile.computeDrawMatrix(
                clippedSrc.left + cutX,
                clippedSrc.top + cutY,
                clippedSrc.right + cutX,
                clippedSrc.bottom + cutY
        );
        canvas.drawTexture(oesTile, oesTile.mDrawMatrix, clippedDst);
    }

    // Draws a mixed color of this texture and a specified color onto the
    // a rectangle. The used color is: from * (1 - ratio) + to * ratio.
    public void drawMixed(GLCanvas canvas, int color, float ratio,
                          int x, int y, int width, int height) {
        if (mOesTile != null) {
            mSrcRect.set(0, 0, mWidth, mHeight);
            mDestRect.set(x, y, x + width, y + height);
            drawMixedOesTile(canvas, mOesTile, color, ratio, mSrcRect, mDestRect);
            return;
        }
        RectF src = mSrcRect;
        RectF dest = mDestRect;
        float scaleX = (float) width / mWidth;
        float scaleY = (float) height / mHeight;

        syncFrame();
        for (Tile t : mTiles) {
            src.set(0, 0, t.contentWidth, t.contentHeight);
            src.offset(t.offsetX, t.offsetY);
            mapRect(dest, src, 0, 0, x, y, scaleX, scaleY);
            src.offset(t.borderSize - t.offsetX, t.borderSize - t.offsetY);
            canvas.drawMixed(t, color, ratio, src, dest);
        }
    }

    public void drawMixed(GLCanvas canvas, int color, float ratio,
                          RectF source, RectF target) {
        if (mOesTile != null) {
            drawMixedOesTile(canvas, mOesTile, color, ratio, source, target);
            return;
        }
        RectF src = mSrcRect;
        RectF dest = mDestRect;
        float x0 = source.left;
        float y0 = source.top;
        float x = target.left;
        float y = target.top;
        float scaleX = target.width() / source.width();
        float scaleY = target.height() / source.height();

        syncFrame();
        for (Tile t : mTiles) {
            src.set(0, 0, t.contentWidth, t.contentHeight);
            src.offset(t.offsetX, t.offsetY);
            if (!src.intersect(source)) {
                continue;
            }
            mapRect(dest, src, x0, y0, x, y, scaleX, scaleY);
            src.offset(t.borderSize - t.offsetX, t.borderSize - t.offsetY);
            canvas.drawMixed(t, color, ratio, src, dest);
        }
    }

    private void drawMixedOesTile(GLCanvas canvas, OesVideoTile oesTile, int toColor, float ratio,
                                 RectF source, RectF target) {
        if (target.width() <= 0f || target.height() <= 0f) {
            return;
        }
        canvas.save(GLCanvas.SAVE_FLAG_ALPHA);
        float currentAlpha = canvas.getAlpha();
        float cappedRatio = Math.min(1f, Math.max(0f, ratio));
        canvas.setAlpha((1f - cappedRatio) * currentAlpha);
        drawOesTile(canvas, oesTile, source, target);
        if (Color.alpha(toColor) != 0) {
            canvas.setAlpha(cappedRatio * currentAlpha);
            canvas.fillRect(target.left, target.top, target.width(), target.height(), toColor);
        }
        canvas.restore();
    }

    @Override
    public boolean isOpaque() {
        return mOpaque;
    }

    public boolean isReady() {
        if (mRecycled.get()) return false;
        if (mOesTile != null) return mOesReady;
        return mUploadIndex == mTiles.length;
    }

    public boolean isRecycled() {
        return mRecycled.get();
    }

    public void recycle() {
        if (!mRecycled.compareAndSet(false, true)) {
            return;
        }
        mRunning.lazySet(false);
        mRequestAnimation.lazySet(false);
        mPendingUploader = null;
        if (mOesTile != null) {
            mOesTile.free();
        }
        Thread animThread = mAnimateThread;
        if (animThread != null) {
            animThread.interrupt();
        }

        synchronized (mTiles) {
            for (Tile mTile : mTiles) {
                mTile.free();
            }
        }

        boolean releaseNow;

        synchronized (mImage) {
            if (!mImageBusy) {
                releaseNow = true;
                mImageBusy = true;
            } else {
                releaseNow = false;
                mNeedRelease.lazySet(true);
            }
        }

        if (releaseNow) {
            if (!mReleased.get()) {
                mImage.release();
                mReleased.lazySet(true);
            }
            synchronized (mImage) {
                mImageBusy = false;
                mImage.notifyAll();
            }
        }
    }

    @IntDef({TILE_SMALL, TILE_LARGE, TILE_FULL})
    @Retention(RetentionPolicy.SOURCE)
    private @interface TileType {
    }

    public interface Callback {
        void invalidateImageTexture(ImageTexture who);
    }

    public static class Uploader implements GLRoot.OnGLIdleListener {

        public interface UploadCallback {
            void onTextureReady(@NonNull ImageTexture texture);

            void onTextureCancelled(@NonNull ImageTexture texture);
        }

        private static final class Entry {
            final ImageTexture texture;
            @Nullable
            final UploadCallback callback;

            Entry(@NonNull ImageTexture texture, @Nullable UploadCallback callback) {
                this.texture = texture;
                this.callback = callback;
            }
        }

        private final ArrayDeque<Entry> mTextures =
                new ArrayDeque<>(INIT_CAPACITY);

        private final GLRoot mGlRoot;
        private boolean mIsQueued = false;

        public Uploader(GLRoot glRoot) {
            mGlRoot = glRoot;
        }

        public void clear() {
            ArrayList<Entry> cancelled = null;
            synchronized (this) {
                if (!mTextures.isEmpty()) {
                    cancelled = new ArrayList<>(mTextures.size());
                    while (!mTextures.isEmpty()) {
                        cancelled.add(mTextures.removeFirst());
                    }
                }
                mIsQueued = false;
            }
            if (cancelled != null) {
                for (Entry entry : cancelled) {
                    entry.texture.setPendingUploader(null);
                    if (entry.callback != null) {
                        entry.callback.onTextureCancelled(entry.texture);
                    }
                }
            }
        }

        public void addTexture(ImageTexture t) {
            addTexture(t, null);
        }

        public synchronized void addTexture(@NonNull ImageTexture t, @Nullable UploadCallback callback) {
            if (t.isRecycled()) {
                if (callback != null) {
                    callback.onTextureCancelled(t);
                }
                return;
            }
            if (t.isReady() && callback == null) {
                return;
            }
            t.setPendingUploader(this);
            mTextures.addLast(new Entry(t, callback));

            if (mIsQueued) return;
            mIsQueued = true;
            mGlRoot.addOnGLIdleListener(this);
        }

        synchronized void notifyExternalFrameAvailable() {
            if (mTextures.isEmpty()) {
                return;
            }
            if (!mIsQueued) {
                mIsQueued = true;
                mGlRoot.addOnGLIdleListener(this);
            }
            mGlRoot.requestRender();
        }

        public void removeTexture(@NonNull ImageTexture t) {
            ArrayList<Entry> removed = null;
            synchronized (this) {
                if (mTextures.isEmpty()) {
                    return;
                }
                int count = mTextures.size();
                for (int i = 0; i < count; i++) {
                    Entry entry = mTextures.removeFirst();
                    if (entry.texture == t) {
                        if (removed == null) {
                            removed = new ArrayList<>(2);
                        }
                        removed.add(entry);
                    } else {
                        mTextures.addLast(entry);
                    }
                }
            }
            if (removed != null) {
                for (Entry entry : removed) {
                    entry.texture.setPendingUploader(null);
                    if (entry.callback != null) {
                        entry.callback.onTextureCancelled(entry.texture);
                    }
                }
            }
        }

        @Override
        public boolean onGLIdle(GLCanvas canvas, boolean renderRequested) {
            ArrayDeque<Entry> deque = mTextures;
            ArrayList<Entry> readyList = null;
            ArrayList<Entry> cancelledList = null;
            boolean keepInQueue;
            synchronized (this) {
                long now = SystemClock.uptimeMillis();
                long dueTime = now + UPLOAD_TILE_LIMIT;
                int asyncDeferrals = 0;
                int maxAsyncDeferrals = deque.size();
                while (now < dueTime && !deque.isEmpty()) {
                    Entry entry = deque.peekFirst();
                    ImageTexture t = entry.texture;
                    if (t.isRecycled()) {
                        deque.removeFirst();
                        t.setPendingUploader(null);
                        if (entry.callback != null) {
                            if (cancelledList == null) cancelledList = new ArrayList<>(2);
                            cancelledList.add(entry);
                        }
                    } else if (t.uploadNextTile(canvas)) {
                        deque.removeFirst();
                        t.setPendingUploader(null);
                        mGlRoot.requestRender();
                        if (entry.callback != null) {
                            if (readyList == null) readyList = new ArrayList<>(2);
                            readyList.add(entry);
                        }
                    } else if (t.isWaitingAsyncExternalFrame()) {
                        // Do not spin-wait on the GL thread for background MediaCodec Frame 0;
                        // rotate behind any pending static tile uploads and yield until frame callback.
                        if (deque.size() > 1 && asyncDeferrals < maxAsyncDeferrals) {
                            deque.addLast(deque.removeFirst());
                            asyncDeferrals++;
                        } else {
                            break;
                        }
                    }
                    now = SystemClock.uptimeMillis();
                }
                mIsQueued = !mTextures.isEmpty();
                keepInQueue = mIsQueued;
            }

            if (cancelledList != null) {
                for (Entry entry : cancelledList) {
                    entry.callback.onTextureCancelled(entry.texture);
                }
            }
            if (readyList != null) {
                for (Entry entry : readyList) {
                    entry.callback.onTextureReady(entry.texture);
                }
            }

            // return true to keep this listener in the queue
            return keepInQueue;
        }
    }

    private static class Tile extends NativeTexture {

        public int offsetX;
        public int offsetY;
        public ImageWrapper image;
        public Tile nextFreeTile;
        public int contentWidth;
        public int contentHeight;
        public int borderSize;
        @TileType
        private int mTileType;

        private static void freeSmallTile(Tile tile) {
            tile.invalidate();
            synchronized (sFreeTileLock) {
                tile.nextFreeTile = sSmallFreeTileHead;
                sSmallFreeTileHead = tile;
            }
        }

        private static void freeLargeTile(Tile tile) {
            tile.invalidate();
            synchronized (sFreeTileLock) {
                tile.nextFreeTile = sLargeFreeTileHead;
                sLargeFreeTileHead = tile;
            }
        }

        public void setSize(@TileType int tileType, int width, int height) {
            mTileType = tileType;
            if (tileType == TILE_FULL) {
                borderSize = 0;
                contentWidth = width;
                contentHeight = height;
                mWidth = width;
                mHeight = height;
                mTextureWidth = width;
                mTextureHeight = height;
                return;
            }
            int tileSize;
            if (tileType == TILE_SMALL) {
                borderSize = SMALL_BORDER_SIZE;
                tileSize = SMALL_TILE_SIZE;
            } else if (tileType == TILE_LARGE) {
                borderSize = LARGE_BORDER_SIZE;
                tileSize = LARGE_TILE_SIZE;
            } else {
                throw new IllegalStateException("Not support tile type: " + tileType);
            }
            contentWidth = width;
            contentHeight = height;

            mWidth = width + 2 * borderSize;
            mHeight = height + 2 * borderSize;
            mTextureWidth = tileSize;
            mTextureHeight = tileSize;
        }

        @Override
        protected void texImage(boolean init) {
            if (image != null && !image.isRecycled()) {
                int w, h;
                if (init) {
                    w = mTextureWidth;
                    h = mTextureHeight;
                } else {
                    w = mWidth;
                    h = mHeight;
                }
                image.texImage(init, offsetX - borderSize, offsetY - borderSize, w, h);
            }
        }

        private void invalidate() {
            invalidateContent();
            image = null;
        }

        public void free() {
            switch (mTileType) {
                case TILE_SMALL:
                    freeSmallTile(this);
                    break;
                case TILE_LARGE:
                    freeLargeTile(this);
                    break;
                case TILE_FULL:
                    invalidate();
                    super.recycle();
                    break;
                default:
                    throw new IllegalStateException("Not support tile type: " + mTileType);
            }
        }
    }

    private static final class OesVideoTile extends BasicTexture {
        private static final long PRIME_TIMEOUT_MS = 600L;
        @Nullable
        private static final Handler sMainHandler = resolveMainHandler();

        @Nullable
        private static Handler resolveMainHandler() {
            try {
                Looper main = Looper.getMainLooper();
                return main != null ? new Handler(main) : null;
            } catch (Throwable ignored) {
                return null;
            }
        }

        private final Object mOesLock = new Object();
        private final ImageTexture mOwner;
        private final VideoAnimPlayerSession mVideoPlayer;
        final int encodedWidth;
        final int encodedHeight;
        final float[] mStMatrix = new float[]{
                1f, 0f, 0f, 0f,
                0f, -1f, 0f, 0f,
                0f, 0f, 1f, 0f,
                0f, 1f, 0f, 1f
        };
        final float[] mDrawMatrix = new float[16];
        private final AtomicBoolean mFrameAvailable = new AtomicBoolean(false);
        @Nullable
        private SurfaceTexture mSurfaceTexture;
        @Nullable
        private Surface mSurface;
        private volatile boolean mFirstFrameLatched = false;
        private volatile boolean mFreed = false;
        private volatile long mAttachStartUptimeMs = 0L;

        OesVideoTile(@NonNull ImageTexture owner, @NonNull VideoAnimPlayerSession player, int logicalW, int logicalH) {
            mOwner = owner;
            mVideoPlayer = player;
            mWidth = logicalW;
            mHeight = logicalH;
            mTextureWidth = Math.max(logicalW, player.getEncodedWidth());
            mTextureHeight = Math.max(logicalH, player.getEncodedHeight());
            encodedWidth = Math.max(1, player.getEncodedWidth());
            encodedHeight = Math.max(1, player.getEncodedHeight());
        }

        boolean ensureBoundAndLatched(@NonNull GLCanvas canvas) {
            synchronized (mOesLock) {
                if (mFreed) {
                    return false;
                }
                if (!isLoaded()) {
                    mId = canvas.getGLId().generateTexture();
                    canvas.setTextureParameters(this);
                    setAssociatedCanvas(canvas);
                    mState = STATE_LOADED;

                    SurfaceTexture st = new SurfaceTexture(mId);
                    st.setDefaultBufferSize(encodedWidth, encodedHeight);
                    SurfaceTexture.OnFrameAvailableListener listener = surfaceTexture -> {
                        mFrameAvailable.set(true);
                        mOwner.onOesFrameAvailable();
                    };
                    if (sMainHandler != null) {
                        st.setOnFrameAvailableListener(listener, sMainHandler);
                    } else {
                        st.setOnFrameAvailableListener(listener);
                    }
                    Surface surf = new Surface(st);
                    mSurfaceTexture = st;
                    mSurface = surf;
                    mAttachStartUptimeMs = SystemClock.uptimeMillis();
                    mVideoPlayer.attachOutputSurface(surf, () -> {
                        mFrameAvailable.set(true);
                        mOwner.onOesFrameAvailable();
                    });
                }

                SurfaceTexture st = mSurfaceTexture;
                if (st != null && mFrameAvailable.getAndSet(false)) {
                    try {
                        st.updateTexImage();
                        st.getTransformMatrix(mStMatrix);
                        mFirstFrameLatched = true;
                    } catch (Throwable ignored) {
                    }
                }
                return mFirstFrameLatched;
            }
        }

        boolean hasPrimeTimedOut() {
            long start = mAttachStartUptimeMs;
            return start > 0L && (SystemClock.uptimeMillis() - start) >= PRIME_TIMEOUT_MS;
        }

        void computeDrawMatrix(float srcLeft, float srcTop, float srcRight, float srcBottom) {
            Mp4AnimPlayer.computeOesSubRectMatrix(
                    mStMatrix,
                    srcLeft,
                    srcTop,
                    srcRight,
                    srcBottom,
                    encodedWidth,
                    encodedHeight,
                    mDrawMatrix
            );
        }

        void setPlaying(boolean playing) {
            if (!mFreed) {
                mVideoPlayer.setPlaying(playing);
            }
        }

        void free() {
            Surface surf;
            SurfaceTexture st;
            synchronized (mOesLock) {
                if (mFreed) {
                    return;
                }
                mFreed = true;
                surf = mSurface;
                st = mSurfaceTexture;
                mSurface = null;
                mSurfaceTexture = null;
            }
            try {
                mVideoPlayer.setPlaying(false);
                mVideoPlayer.detachOutputSurface();
            } catch (Throwable ignored) {
            }
            if (surf != null) {
                try {
                    surf.release();
                } catch (Throwable ignored) {
                }
            }
            if (st != null) {
                try {
                    st.setOnFrameAvailableListener(null);
                } catch (Throwable ignored) {
                }
                try {
                    st.release();
                } catch (Throwable ignored) {
                }
            }
            super.recycle();
        }

        @Override
        protected boolean onBind(GLCanvas canvas) {
            return ensureBoundAndLatched(canvas);
        }

        @Override
        protected int getTarget() {
            return GLES11Ext.GL_TEXTURE_EXTERNAL_OES;
        }

        @Override
        public boolean isOpaque() {
            return true;
        }

        @Override
        public void yield() {
            // External OES SurfaceTexture must retain its texture ID while bound.
        }
    }

    private class AnimateRunnable implements Runnable {

        public void doRun() {
            boolean endedNaturally = false;
            try {
                synchronized (mImage) {
                    long waitEndMs = System.currentTimeMillis() + 20L;
                    while (mImageBusy && !mReleased.get() && !mNeedRelease.get() && !mRecycled.get()) {
                        long rem = waitEndMs - System.currentTimeMillis();
                        if (rem <= 0L) {
                            break;
                        }
                        try {
                            mImage.wait(rem);
                        } catch (InterruptedException ignored) {
                            break;
                        }
                    }
                    if (mReleased.get() || mRecycled.get() || mImage.isImageRecycled()
                            || mImageBusy || mNeedRelease.get() || !mImage.getAnimated()) {
                        return;
                    }
                }

                if (mRequestAnimation.getAndSet(false)) {
                    mRunning.lazySet(true);
                }

                if (mImage.hasNativeAnimPlayer()) {
                    long initialDelayMs;
                    synchronized (mImage) {
                        if (mReleased.get() || mRecycled.get() || mImage.isImageRecycled() || mImageBusy
                                || mNeedRelease.get() || !mRunning.get()) {
                            return;
                        }
                        mImageBusy = true;
                        mImage.start();
                        initialDelayMs = Math.max(MIN_ANIM_FRAME_DELAY_MS, mImage.getDelay());
                        mImageBusy = false;
                        mImage.notifyAll();
                    }

                    long nextDeadlineNs = System.nanoTime() + initialDelayMs * 1_000_000L;
                    for (; ; ) {
                        synchronized (mImage) {
                            if (mReleased.get() || mRecycled.get() || mImage.isImageRecycled() || mImageBusy
                                    || mNeedRelease.get() || !mRunning.get()) {
                                return;
                            }
                            mImageBusy = true;
                        }

                        long behindMs = Math.max(0L, (System.nanoTime() - nextDeadlineNs) / 1_000_000L);
                        int lagMs = (int) Math.min(behindMs, MAX_ANIM_SKIP_LAG_MS);
                        int nextDelayMs;
                        try {
                            nextDelayMs = mImage.prepareNextAnimFrame(lagMs);
                        } finally {
                            synchronized (mImage) {
                                mImageBusy = false;
                                mImage.notifyAll();
                            }
                        }

                        if (nextDelayMs < 0) {
                            mRunning.lazySet(false);
                            endedNaturally = true;
                            return;
                        }

                        for (; ; ) {
                            if (!mRunning.get() || mNeedRelease.get() || mRecycled.get() || mReleased.get()) {
                                return;
                            }
                            long remainMs = (nextDeadlineNs - System.nanoTime() + 500_000L) / 1_000_000L;
                            if (remainMs <= 0L) {
                                break;
                            }
                            try {
                                Thread.sleep(Math.min(remainMs, 50L));
                            } catch (InterruptedException e) {
                                if (!mRunning.get() || mNeedRelease.get() || mRecycled.get() || mReleased.get()) {
                                    return;
                                }
                            }
                        }

                        synchronized (mImage) {
                            if (mReleased.get() || mRecycled.get() || mImage.isImageRecycled() || mImageBusy
                                    || mNeedRelease.get() || !mRunning.get()) {
                                return;
                            }
                            mImageBusy = true;
                        }

                        boolean changed;
                        try {
                            changed = mImage.publishAnimFrame();
                        } finally {
                            synchronized (mImage) {
                                mImageBusy = false;
                                mImage.notifyAll();
                            }
                        }

                        if (changed) {
                            mFrameDirty.lazySet(true);
                            invalidateSelf();
                        }

                        long nowNs = System.nanoTime();
                        long stepNs = Math.max(MIN_ANIM_FRAME_DELAY_MS, (long) nextDelayMs) * 1_000_000L;
                        nextDeadlineNs += stepNs;
                        if (nextDeadlineNs < nowNs - STALL_REANCHOR_NS) {
                            nextDeadlineNs = nowNs;
                        }
                    }
                } else {
                    long lastTime = System.nanoTime();
                    long lastDelay = -1L;

                    for (; ; ) {
                        synchronized (mImage) {
                            if (mReleased.get() || mRecycled.get() || mImage.isImageRecycled() || mImageBusy
                                    || mNeedRelease.get() || !mRunning.get()) {
                                return;
                            }
                            mImageBusy = true;
                        }

                        mImage.start();
                        long delay = Math.max(MIN_ANIM_FRAME_DELAY_MS, mImage.getDelay());
                        long time = System.nanoTime();
                        if (-1L != lastDelay) {
                            delay -= (time - lastTime) / 1000000 - lastDelay;
                        }
                        lastTime = time;
                        lastDelay = Math.max(0L, delay);
                        mFrameDirty.lazySet(true);
                        invalidateSelf();

                        synchronized (mImage) {
                            mImageBusy = false;
                            mImage.notifyAll();
                        }

                        if (delay > 0) {
                            try {
                                Thread.sleep(delay);
                            } catch (InterruptedException e) {
                                if (!mRunning.get() || mNeedRelease.get() || mRecycled.get() || mReleased.get()) {
                                    return;
                                }
                            }
                        }
                    }
                }
            } finally {
                synchronized (mImage) {
                    if (mAnimateRunnable == this) {
                        mAnimateRunnable = null;
                        boolean wantRestart = (mRunning.get() || mRequestAnimation.getAndSet(false));
                        if (!endedNaturally && wantRestart && !mReleased.get()
                                && !mNeedRelease.get() && !mRecycled.get() && !mImage.isImageRecycled()) {
                            mRunning.lazySet(true);
                            Runnable relaunch = new AnimateRunnable();
                            mAnimateRunnable = relaunch;
                            sThreadExecutor.execute(relaunch);
                        }
                    }
                }
            }
        }

        @Override
        public void run() {
            mAnimateThread = Thread.currentThread();
            try {
                doRun();
            } finally {
                if (mAnimateThread == Thread.currentThread()) {
                    mAnimateThread = null;
                }
            }

            while (mNeedRelease.get()) {
                // Obtain
                synchronized (mImage) {
                    // Check released
                    if (mReleased.get() || mImage.isImageRecycled()) {
                        break;
                    }
                    // Check image busy
                    if (mImageBusy) {
                        // Image is busy, means it is recycling
                        break;
                    }
                    // Obtain image
                    mImageBusy = true;
                }

                if (!mReleased.get()) {
                    mImage.release();
                    mReleased.lazySet(true);
                }

                synchronized (mImage) {
                    // Release image
                    mImageBusy = false;
                    mImage.notifyAll();
                }
            }
        }
    }
}
