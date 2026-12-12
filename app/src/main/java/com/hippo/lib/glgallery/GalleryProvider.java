/*
 * Copyright 2016 Hippo Seven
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

package com.hippo.lib.glgallery;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.util.Log;
import android.util.LruCache;
import android.widget.Toast;

import androidx.annotation.IntDef;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.annotation.UiThread;

import com.hippo.ehviewer.EhApplication;
import com.hippo.ehviewer.R;
import com.hippo.ehviewer.enhance.AnimatedImageDetector;
import com.hippo.ehviewer.enhance.AnimatedUpscaleOutcome;
import com.hippo.ehviewer.enhance.EnhanceConfig;
import com.hippo.ehviewer.enhance.ImageEnhanceManager;
import com.hippo.ehviewer.enhance.ImageSizeGuard;
import com.hippo.ehviewer.enhance.SizeGuardDecision;
import com.hippo.ehviewer.enhance.UpscaleOutcome;
import com.hippo.lib.glview.glrenderer.GLCanvas;
import com.hippo.lib.glview.image.ImageWrapper;
import com.hippo.lib.glview.view.GLRoot;
import com.hippo.lib.image.Image;
import com.hippo.lib.yorozuya.ConcurrentPool;
import com.hippo.lib.yorozuya.MathUtils;
import com.hippo.lib.yorozuya.OSUtils;
import com.hippo.lib.yorozuya.SimpleHandler;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Semaphore;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

public abstract class GalleryProvider {

    public static final int STATE_WAIT = -1;
    public static final int STATE_ERROR = -2;

    protected static final byte[] EXCEEDED_MAX_SOURCE_BYTES = new byte[0];
    private static final String MODEL_ORIGINAL = "__ORIG__";

    private static final AtomicLong sProviderIdGenerator = new AtomicLong(0L);

    private static final class DisplayedPageState {
        @NonNull
        final String modelId;
        final int scale;
        final boolean animated;
        final boolean frameInterpolation;

        DisplayedPageState(@NonNull String modelId, int scale, boolean animated) {
            this(modelId, scale, animated, false);
        }

        DisplayedPageState(@NonNull String modelId, int scale, boolean animated, boolean frameInterpolation) {
            this.modelId = modelId;
            this.scale = scale;
            this.animated = animated;
            this.frameInterpolation = animated && frameInterpolation;
        }
    }

    private final long mProviderId = sProviderIdGenerator.incrementAndGet();
    private final AtomicLong mEnhanceGeneration = new AtomicLong(0L);
    private final ConcurrentPool<NotifyTask> mNotifyTaskPool = new ConcurrentPool<>(5);
    private final Set<NotifyTask> mPendingNotifyTasks = Collections.synchronizedSet(new HashSet<>());
    private final Set<Integer> mSilentReloadPages = Collections.synchronizedSet(new HashSet<>());
    private final ConcurrentHashMap<Integer, AtomicBoolean> mPendingDiskDecodes = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<Integer, DisplayedPageState> mDisplayedPages = new ConcurrentHashMap<>();
    private final Set<Integer> mPreloadDiskWritePending = Collections.synchronizedSet(new HashSet<>());
    private final Semaphore mPreloadDiskWriteSem = new Semaphore(2);
    private final AtomicBoolean mCompileToastShown = new AtomicBoolean(false);

    private volatile Listener mListener;
    private volatile GLRoot mGLRoot;
    private volatile boolean mStopped = false;
    private volatile int mCurrentReadingIndex = 0;

    private final ImageCache mImageCache = new ImageCache();
    private final OriginCache mOriginCache = new OriginCache();

    private boolean mStarted = false;
    private boolean mEnhanceSessionCounted = false;

    public final long getProviderId() {
        return mProviderId;
    }

    @Nullable
    protected ImageEnhanceManager resolveEnhanceManager() {
        try {
            EhApplication app = EhApplication.getInstance();
            return app != null ? ImageEnhanceManager.getInstance(app) : null;
        } catch (Throwable ignored) {
            return null;
        }
    }

    protected void showCompilingToastNotice() {
        if (!mCompileToastShown.compareAndSet(false, true)) {
            return;
        }
        try {
            SimpleHandler.getInstance().post(() -> {
                try {
                    EhApplication app = EhApplication.getInstance();
                    if (app != null) {
                        Toast.makeText(app, R.string.image_enhance_compiling_toast, Toast.LENGTH_LONG).show();
                    }
                } catch (Throwable ignored) {
                }
            });
        } catch (Throwable ignored) {
        }
    }

    @UiThread
    public void start() {
        OSUtils.checkMainLoop();

        if (mStarted) {
            throw new IllegalStateException("Can't start it twice");
        }
        mStarted = true;
        mStopped = false;

        ImageEnhanceManager manager = resolveEnhanceManager();
        if (manager != null) {
            mImageCache.updateMaxSize(manager.getConfig().getEnabled());
            manager.onProviderStarted();
            mEnhanceSessionCounted = true;
        }
    }

    @UiThread
    public void stop() {
        OSUtils.checkMainLoop();
        if (!mStarted || mStopped) {
            return;
        }
        mStopped = true;
        mEnhanceGeneration.incrementAndGet();
        cancelAllPendingDiskDecodes();

        ImageEnhanceManager manager = resolveEnhanceManager();
        if (manager != null) {
            manager.cancelProvider(mProviderId, -1L);
            if (mEnhanceSessionCounted) {
                mEnhanceSessionCounted = false;
                manager.onProviderStopped();
            }
        }

        List<NotifyTask> leftover;
        synchronized (mPendingNotifyTasks) {
            leftover = new ArrayList<>(mPendingNotifyTasks);
            mPendingNotifyTasks.clear();
        }
        for (int i = 0, n = leftover.size(); i < n; i++) {
            leftover.get(i).cancelAndRelease();
        }

        mSilentReloadPages.clear();
        mDisplayedPages.clear();
        mPreloadDiskWritePending.clear();
        mImageCache.evictAll();
        mOriginCache.evictAll();
    }

    public void setGLRoot(GLRoot glRoot) {
        mGLRoot = glRoot;
    }

    public boolean isSilentReload(int index) {
        return mSilentReloadPages.contains(index);
    }

    /**
     * @return {@link #STATE_WAIT} for wait,
     * {@link #STATE_ERROR} for error, {@link #getError()} to get error message,
     * 0 for empty
     */
    public abstract int size();

    protected final boolean isStopped() {
        return mStopped;
    }

    @Nullable
    protected String getGalleryCacheKey() {
        return null;
    }

    protected void onPreloadNeighbors(int index) {
    }

    protected boolean isPageAvailableOnDisk(int index) {
        return false;
    }

    @Nullable
    protected File getPageLocalFileForEnhance(int index) {
        return null;
    }

    @Nullable
    protected byte[] readPageBytesFromDiskForPreEnhance(int index, int maxBytes) {
        return null;
    }

    @Nullable
    protected byte[] readPageBytesFromDiskForPreEnhance(int index, int staticMaxBytes, int animatedMaxBytes) {
        return readPageBytesFromDiskForPreEnhance(index, staticMaxBytes);
    }

    private static final class ExposedByteArrayOutputStream extends ByteArrayOutputStream {
        ExposedByteArrayOutputStream(int initialCapacity) {
            super(initialCapacity);
        }

        byte[] rawBuf() {
            return buf;
        }
    }

    protected static final class BoundedSourceOutputStream extends OutputStream {

        private final int mAnimatedMaxBytes;
        private final ExposedByteArrayOutputStream mBaos = new ExposedByteArrayOutputStream(32 * 1024);
        private int mEffectiveMax;
        private boolean mCheckedAnim;
        private boolean mExceeded = false;

        public BoundedSourceOutputStream(int staticMaxBytes, int animatedMaxBytes) {
            mAnimatedMaxBytes = animatedMaxBytes;
            mEffectiveMax = staticMaxBytes;
            mCheckedAnim = (animatedMaxBytes <= staticMaxBytes);
        }

        public boolean isExceeded() {
            return mExceeded;
        }

        @NonNull
        public byte[] toByteArray() {
            return mBaos.toByteArray();
        }

        private void maybeUpgradeLimitForAnimated(int incomingBytes) throws IOException {
            if (!mCheckedAnim && incomingBytes <= mAnimatedMaxBytes - mBaos.size()) {
                mCheckedAnim = true;
                if (AnimatedImageDetector.isAnimatedGifOrWebp(mBaos.rawBuf(), mBaos.size())) {
                    mEffectiveMax = mAnimatedMaxBytes;
                    return;
                }
            }
            mExceeded = true;
            throw new IOException("Max bytes exceeded");
        }

        @Override
        public void write(int b) throws IOException {
            if (mBaos.size() >= mEffectiveMax) {
                maybeUpgradeLimitForAnimated(1);
            }
            mBaos.write(b);
        }

        @Override
        public void write(@NonNull byte[] b, int off, int len) throws IOException {
            if (off < 0 || len < 0 || off + len > b.length) {
                throw new IndexOutOfBoundsException();
            }
            if (len == 0) {
                return;
            }
            if (len > mEffectiveMax - mBaos.size()) {
                if (!mCheckedAnim && len <= mAnimatedMaxBytes - mBaos.size()) {
                    mBaos.write(b, off, len);
                    mCheckedAnim = true;
                    if (AnimatedImageDetector.isAnimatedGifOrWebp(mBaos.rawBuf(), mBaos.size())) {
                        mEffectiveMax = mAnimatedMaxBytes;
                        return;
                    }
                    mExceeded = true;
                    throw new IOException("Max bytes exceeded");
                }
                mExceeded = true;
                throw new IOException("Max bytes exceeded");
            }
            mBaos.write(b, off, len);
        }
    }

    @NonNull
    protected static byte[] readStreamUpTo(@NonNull InputStream is, int maxBytes) throws IOException {
        return readStreamUpTo(is, maxBytes, maxBytes);
    }

    @NonNull
    protected static byte[] readStreamUpTo(
            @NonNull InputStream is,
            int staticMaxBytes,
            int animatedMaxBytes) throws IOException {
        BoundedSourceOutputStream out = new BoundedSourceOutputStream(staticMaxBytes, animatedMaxBytes);
        byte[] buffer = new byte[8192];
        int read;
        try {
            while ((read = is.read(buffer)) != -1) {
                out.write(buffer, 0, read);
            }
            return out.toByteArray();
        } catch (IOException e) {
            if (out.isExceeded()) {
                return EXCEEDED_MAX_SOURCE_BYTES;
            }
            throw e;
        }
    }

    public void setCurrentReadingIndex(int index) {
        if (index < 0 || mStopped) {
            return;
        }
        mCurrentReadingIndex = index;
        ImageEnhanceManager manager = resolveEnhanceManager();
        if (manager != null) {
            manager.initStartPage(mProviderId, index);
            manager.prunePreloadWindow(mProviderId, index);
        }
        scheduleLookaheadPreEnhance();
    }

    public void onUpdateCurrentIndex(int index) {
        if (index < 0 || mStopped) {
            return;
        }
        mCurrentReadingIndex = index;
        ImageEnhanceManager manager = resolveEnhanceManager();
        if (manager != null) {
            manager.onUpdateCurrentIndex(mProviderId, index);
        }
        scheduleLookaheadPreEnhance();
    }

    protected void onGalleryDataReady() {
        scheduleLookaheadPreEnhance();
    }

    protected void onPageAvailableOnDisk(int index) {
        if (mStopped || index <= mCurrentReadingIndex) {
            return;
        }
        scheduleLookaheadPreEnhance();
    }

    public final void request(int index) {
        ImageWrapper imageWrapper = mImageCache.get(index);
        if (imageWrapper != null) {
            onPreloadNeighbors(index);
            notifyPageSucceed(index, imageWrapper);
            reconcileEnhanceForCachedWrapper(index, imageWrapper, true);
            return;
        }

        ImageEnhanceManager manager = resolveEnhanceManager();
        String galleryKey = getGalleryCacheKey();
        if (manager != null && galleryKey != null) {
            EnhanceConfig cfg = manager.getConfig();
            if (cfg.getEnabled()) {
                String staticModelId = cfg.getModelId();
                String animModelId = cfg.getAnimatedModelId();
                boolean wantAnimVfi = cfg.getFrameInterpolation();
                int staticScale = manager.getDiskCache().findBestCachedScale(
                        galleryKey, index, staticModelId, cfg.getScaleMode(), 0, false);
                int animScale = staticScale > 0 ? 0 : manager.getDiskCache().findBestCachedScale(
                        galleryKey, index, animModelId, cfg.getScaleMode(), 0, wantAnimVfi);
                if (staticScale > 0) {
                    onPreloadNeighbors(index);
                    notifyPageWait(index);
                    tryLoadFromEnhanceDiskCacheAsync(
                            index, galleryKey, staticModelId, staticScale, false, cfg.getScaleMode(), false, false);
                    return;
                }
                if (animScale > 0) {
                    onPreloadNeighbors(index);
                    notifyPageWait(index);
                    tryLoadFromEnhanceDiskCacheAsync(
                            index, galleryKey, animModelId, animScale, true, cfg.getScaleMode(), wantAnimVfi, false);
                    return;
                }
            }
        }
        onRequest(index);
    }

    /**
     * Called on GL/main thread after enhancement toggle or model switch in reader menu/settings.
     * Cancels stale queued/running work, clears obsolete caches cleanly, and triggers in-place refresh
     * of currently bound pages without leaving the reader.
     */
    public void onEnhanceConfigChanged() {
        if (mStopped) {
            return;
        }
        long newGen = mEnhanceGeneration.incrementAndGet();
        cancelAllPendingDiskDecodes();
        ImageEnhanceManager manager = resolveEnhanceManager();
        if (manager != null) {
            mImageCache.updateMaxSize(manager.getConfig().getEnabled());
            manager.cancelProvider(mProviderId, newGen);
            manager.prunePreloadWindow(mProviderId, mCurrentReadingIndex);
        }
        notifyRefreshBoundPages();
        scheduleLookaheadPreEnhance();
    }

    public static final class PageEnhanceInfo {
        @NonNull
        public final String modelId;
        public final int scale;
        public final boolean enhanced;
        public final boolean frameInterpolation;

        public PageEnhanceInfo(@NonNull String modelId, int scale, boolean enhanced) {
            this(modelId, scale, enhanced, false);
        }

        public PageEnhanceInfo(@NonNull String modelId, int scale, boolean enhanced, boolean frameInterpolation) {
            this.modelId = modelId;
            this.scale = scale;
            this.enhanced = enhanced;
            this.frameInterpolation = enhanced && frameInterpolation;
        }
    }

    @Nullable
    public PageEnhanceInfo getPageEnhanceInfo(int index) {
        ImageWrapper cached = mImageCache.get(index);
        if (cached != null) {
            if (cached.isEnhanced() && cached.getEnhancedModelId() != null) {
                return new PageEnhanceInfo(
                        cached.getEnhancedModelId(),
                        cached.getEnhancedScale(),
                        true,
                        cached.isEnhancedFrameInterpolation()
                );
            }
            return new PageEnhanceInfo(MODEL_ORIGINAL, 1, false, false);
        }
        DisplayedPageState displayed = mDisplayedPages.get(index);
        if (displayed != null) {
            boolean enhanced = !MODEL_ORIGINAL.equals(displayed.modelId);
            return new PageEnhanceInfo(displayed.modelId, displayed.scale, enhanced, displayed.frameInterpolation);
        }
        return null;
    }

    public void refreshBoundPageForEnhanceChange(int index) {
        if (mStopped) {
            return;
        }
        ImageWrapper cached = mImageCache.get(index);
        if (cached != null) {
            reconcileEnhanceForCachedWrapper(index, cached, false);
            return;
        }

        ImageEnhanceManager manager = resolveEnhanceManager();
        DisplayedPageState displayed = mDisplayedPages.get(index);
        if (manager != null && displayed != null) {
            EnhanceConfig cfg = manager.getConfig();
            String targetModelId = manager.normalizeModelId(cfg.modelIdFor(displayed.animated));
            boolean targetVfi = displayed.animated && cfg.getFrameInterpolation();
            String galleryKey = getGalleryCacheKey();

            if (!cfg.getEnabled()) {
                if (!MODEL_ORIGINAL.equals(displayed.modelId)) {
                    mSilentReloadPages.add(index);
                    onRequest(index);
                }
                return;
            }
            int cachedScale = galleryKey == null ? 0 : manager.getDiskCache().findBestCachedScale(
                    galleryKey, index, targetModelId, cfg.getScaleMode(), 0, targetVfi);
            if (targetModelId.equals(manager.normalizeModelId(displayed.modelId))
                    && (!displayed.animated || displayed.frameInterpolation == targetVfi)) {
                String expectedScaleMode = cfg.getScaleMode();
                boolean needReUpscale = false;
                if (EnhanceConfig.SCALE_MODE_2X.equals(expectedScaleMode) && displayed.scale != 2) {
                    needReUpscale = true;
                } else if (EnhanceConfig.SCALE_MODE_3X.equals(expectedScaleMode) && displayed.scale != 3) {
                    needReUpscale = true;
                } else if (EnhanceConfig.SCALE_MODE_4X.equals(expectedScaleMode) && displayed.scale != 4) {
                    needReUpscale = true;
                }
                if (!needReUpscale) {
                    return;
                }
            }
            if (cachedScale > 0 && galleryKey != null) {
                tryLoadFromEnhanceDiskCacheAsync(
                        index, galleryKey, targetModelId, cachedScale, displayed.animated, cfg.getScaleMode(), targetVfi, true);
                return;
            }
            if (displayed.animated && isPageAvailableOnDisk(index)) {
                scheduleAnimatedEnhanceFromDisk(
                        manager,
                        mEnhanceGeneration.get(),
                        index,
                        targetModelId,
                        cfg.getScaleMode(),
                        0,
                        targetVfi,
                        galleryKey
                );
                return;
            }
            mSilentReloadPages.add(index);
            if (displayed.animated) {
                onRequest(index);
            } else {
                request(index);
            }
            return;
        }

        request(index);
    }

    private void reconcileEnhanceForCachedWrapper(
            int index,
            @NonNull ImageWrapper cached,
            boolean alreadyDisplayed) {
        ImageEnhanceManager manager = resolveEnhanceManager();
        if (manager == null) {
            return;
        }
        EnhanceConfig cfg = manager.getConfig();
        boolean wantEnhanced = cfg.getEnabled();
        boolean isAnim = cached.getAnimated();
        String targetModelId = manager.normalizeModelId(cfg.modelIdFor(isAnim));
        boolean targetVfi = isAnim && cfg.getFrameInterpolation();

        if (!wantEnhanced) {
            if (cached.isEnhanced()) {
                ImageWrapper orig = mOriginCache.get(index);
                if (orig != null && orig.obtain()) {
                    try {
                        mImageCache.add(index, orig);
                        notifyPageEnhanced(index, orig);
                    } finally {
                        orig.release();
                    }
                } else {
                    mSilentReloadPages.add(index);
                    onRequest(index);
                }
            }
            return;
        }

        String galleryKey = getGalleryCacheKey();
        if (cached.isEnhanced()) {
            int curScale = Math.max(2, cached.getEnhancedScale());
            int origW = Math.max(1, cached.getWidth() / curScale);
            int origH = Math.max(1, cached.getHeight() / curScale);
            mImageCache.updateMaxSize(true);
            SizeGuardDecision targetDecision = manager.evaluatePageGuard(
                    origW, origH, isAnim, cached.wasDownsampled(), mImageCache.maxSize());
            boolean scaleMatches = !targetDecision.getAllowed() || targetDecision.getResolvedScale() == curScale;
            boolean vfiMatches = !isAnim || cached.isEnhancedFrameInterpolation() == targetVfi;
            String curModelNorm = cached.getEnhancedModelId() != null
                    ? manager.normalizeModelId(cached.getEnhancedModelId())
                    : "";
            if (!targetModelId.equals(curModelNorm) || !scaleMatches || !vfiMatches) {
                int targetScale = targetDecision.getAllowed() ? targetDecision.getResolvedScale() : 0;
                int cachedScale = galleryKey == null ? 0 : manager.getDiskCache().findBestCachedScale(
                        galleryKey, index, targetModelId, cfg.getScaleMode(), targetScale, targetVfi);
                if (cachedScale > 0 && galleryKey != null) {
                    tryLoadFromEnhanceDiskCacheAsync(
                            index, galleryKey, targetModelId, cachedScale, isAnim, cfg.getScaleMode(), targetVfi, true);
                    return;
                }
                ImageWrapper orig = mOriginCache.get(index);
                if (orig != null && orig.obtain()) {
                    try {
                        maybeScheduleEnhance(index, orig);
                    } finally {
                        orig.release();
                    }
                } else {
                    mSilentReloadPages.add(index);
                    onRequest(index);
                }
            }
        } else {
            mImageCache.updateMaxSize(true);
            SizeGuardDecision decision = manager.evaluatePageGuard(
                    cached.getWidth(), cached.getHeight(), isAnim, cached.wasDownsampled(), mImageCache.maxSize());
            int wantedScale = decision.getAllowed() ? decision.getResolvedScale() : 0;
            if (galleryKey != null && wantedScale > 0
                    && manager.getDiskCache().contain(galleryKey, index, targetModelId, wantedScale, targetVfi)) {
                tryLoadFromEnhanceDiskCacheAsync(
                        index, galleryKey, targetModelId, wantedScale, isAnim, cfg.getScaleMode(), targetVfi, true);
                return;
            }
            // Original is cached and enhance is enabled: submit task if eligible.
            maybeScheduleEnhance(index, cached);
        }
    }

    public final void forceRequest(int index) {
        cancelPendingDiskDecode(index);
        ImageEnhanceManager manager = resolveEnhanceManager();
        if (manager != null) {
            manager.cancelPage(mProviderId, index);
            String galleryKey = getGalleryCacheKey();
            if (galleryKey != null) {
                EnhanceConfig cfg = manager.getConfig();
                manager.getDiskCache().remove(galleryKey, index, cfg.getModelId(), 0);
                manager.getDiskCache().remove(galleryKey, index, cfg.getAnimatedModelId(), 0);
            }
        }
        mSilentReloadPages.remove(index);
        mDisplayedPages.remove(index);
        onForceRequest(index);
    }

    public void removeCache(int index) {
        cancelPendingDiskDecode(index);
        ImageEnhanceManager manager = resolveEnhanceManager();
        if (manager != null) {
            manager.cancelPage(mProviderId, index);
            String galleryKey = getGalleryCacheKey();
            if (galleryKey != null) {
                EnhanceConfig cfg = manager.getConfig();
                manager.getDiskCache().remove(galleryKey, index, cfg.getModelId(), 0);
                manager.getDiskCache().remove(galleryKey, index, cfg.getAnimatedModelId(), 0);
            }
        }
        mSilentReloadPages.remove(index);
        mDisplayedPages.remove(index);
        mImageCache.remove(index);
        mOriginCache.remove(index);
    }

    protected abstract void onRequest(int index);

    protected abstract void onForceRequest(int index);

    public final void cancelRequest(int index) {
        cancelPendingDiskDecode(index);
        ImageEnhanceManager manager = resolveEnhanceManager();
        if (manager != null) {
            manager.cancelPage(mProviderId, index);
        }
        mSilentReloadPages.remove(index);
        mDisplayedPages.remove(index);
        onCancelRequest(index);
    }

    protected abstract void onCancelRequest(int index);

    public abstract String getError();

    public void setListener(Listener listener) {
        mListener = listener;
    }

    public void notifyDataChanged() {
        notify(NotifyTask.TYPE_DATA_CHANGED, -1, 0.0f, null, null);
    }

    public void notifyDataChanged(int index) {
        notify(NotifyTask.TYPE_DATA_CHANGED, index, 0.0f, null, null);
    }

    public void notifyPageWait(int index) {
        notify(NotifyTask.TYPE_WAIT, index, 0.0f, null, null);
    }

    public void notifyPagePercent(int index, float percent) {
        notify(NotifyTask.TYPE_PERCENT, index, percent, null, null);
    }

    public void notifyPageSucceed(int index, Image image) {
        ImageWrapper origWrapper = new ImageWrapper(image);
        // Obtain local hold BEFORE adding to LruCaches so trimToSize() cannot synchronously
        // evict and recycle `image` right inside LruCache.put().
        if (!origWrapper.obtain()) {
            return;
        }
        try {
            mImageCache.add(index, origWrapper);
            mOriginCache.add(index, origWrapper);
            mDisplayedPages.put(index, new DisplayedPageState(MODEL_ORIGINAL, 1, origWrapper.getAnimated()));
            boolean silentReload = mSilentReloadPages.remove(index);
            if (silentReload) {
                notifyPageEnhanced(index, origWrapper);
            } else {
                notifyPageSucceed(index, origWrapper);
            }
            maybeScheduleEnhance(index, origWrapper);
        } finally {
            origWrapper.release();
        }
    }

    /**
     * Delivers an already super-resolved offline page without re-triggering on-the-fly SR,
     * while preserving scale/model provenance for the reader SR badge.
     */
    public void notifyPreEnhancedPageSucceed(
            int index,
            @NonNull Image image,
            @NonNull String modelId,
            int scale) {
        int cleanScale = Math.max(2, scale);
        ImageWrapper enhancedWrapper = new ImageWrapper(image, modelId, cleanScale);
        if (!enhancedWrapper.obtain()) {
            return;
        }
        try {
            mImageCache.add(index, enhancedWrapper);
            mDisplayedPages.put(index, new DisplayedPageState(modelId, cleanScale, enhancedWrapper.getAnimated()));
            mSilentReloadPages.remove(index);
            notifyPageSucceed(index, enhancedWrapper);
        } finally {
            enhancedWrapper.release();
        }
    }

    public void notifyPageSucceed(int index, ImageWrapper image) {
        notify(NotifyTask.TYPE_SUCCEED, index, 0.0f, image, null);
    }

    public void notifyPageEnhanced(int index, ImageWrapper image) {
        notify(NotifyTask.TYPE_ENHANCED, index, 0.0f, image, null);
    }

    public void notifyPageFailed(int index, String error) {
        mSilentReloadPages.remove(index);
        mDisplayedPages.remove(index);
        notify(NotifyTask.TYPE_FAILED, index, 0.0f, null, error);
    }

    protected void notifyRefreshBoundPages() {
        notify(NotifyTask.TYPE_REFRESH_BOUND, -1, 0.0f, null, null);
    }

    private void cancelPendingDiskDecode(int index) {
        AtomicBoolean prev = mPendingDiskDecodes.remove(index);
        if (prev != null) {
            prev.set(true);
        }
    }

    private void cancelAllPendingDiskDecodes() {
        for (Map.Entry<Integer, AtomicBoolean> entry : mPendingDiskDecodes.entrySet()) {
            if (mPendingDiskDecodes.remove(entry.getKey(), entry.getValue())) {
                entry.getValue().set(true);
            }
        }
    }

    private static boolean isEnhanceJobStale(
            @NonNull ImageEnhanceManager manager,
            long submitGen,
            @NonNull String targetModelId,
            boolean animated,
            @Nullable String targetScaleMode,
            boolean targetFrameInterpolation,
            boolean stopped,
            long currentGen,
            @Nullable AtomicBoolean cancelFlag,
            @Nullable com.hippo.ehviewer.enhance.CancelToken cancelToken) {
        if (stopped || currentGen != submitGen) {
            return true;
        }
        if (cancelFlag != null && cancelFlag.get()) {
            return true;
        }
        if (cancelToken != null && cancelToken.isCancelled()) {
            return true;
        }
        EnhanceConfig live = manager.getConfig();
        String targetNorm = manager.normalizeModelId(targetModelId);
        String liveNorm = manager.normalizeModelId(live.modelIdFor(animated));
        return !live.getEnabled()
                || !targetNorm.equals(liveNorm)
                || (animated && live.getFrameInterpolation() != targetFrameInterpolation)
                || (targetScaleMode != null && !targetScaleMode.equals(live.getScaleMode()));
    }

    private boolean isEnhanceJobStale(
            @NonNull ImageEnhanceManager manager,
            long submitGen,
            @NonNull String targetModelId,
            boolean animated,
            @Nullable String targetScaleMode,
            @Nullable AtomicBoolean cancelFlag,
            @Nullable com.hippo.ehviewer.enhance.CancelToken cancelToken) {
        return isEnhanceJobStale(
                manager,
                submitGen,
                targetModelId,
                animated,
                targetScaleMode,
                false,
                mStopped,
                mEnhanceGeneration.get(),
                cancelFlag,
                cancelToken
        );
    }

    private boolean isEnhanceJobStale(
            @NonNull ImageEnhanceManager manager,
            long submitGen,
            @NonNull String targetModelId,
            boolean animated,
            @Nullable String targetScaleMode,
            boolean targetFrameInterpolation,
            @Nullable AtomicBoolean cancelFlag,
            @Nullable com.hippo.ehviewer.enhance.CancelToken cancelToken) {
        return isEnhanceJobStale(
                manager,
                submitGen,
                targetModelId,
                animated,
                targetScaleMode,
                targetFrameInterpolation,
                mStopped,
                mEnhanceGeneration.get(),
                cancelFlag,
                cancelToken
        );
    }

    private boolean deliverEnhancedImage(
            int index,
            @NonNull Image enhancedImage,
            @NonNull String modelId,
            int scale,
            @Nullable String targetScaleMode,
            boolean targetFrameInterpolation,
            boolean notifyAsEnhanced,
            @NonNull ImageEnhanceManager manager,
            long submitGen,
            @Nullable AtomicBoolean cancelFlag,
            @Nullable com.hippo.ehviewer.enhance.CancelToken cancelToken) {
        boolean isAnim = enhancedImage.getAnimated();
        boolean effVfi = isAnim && targetFrameInterpolation;
        if (isEnhanceJobStale(manager, submitGen, modelId, isAnim, targetScaleMode, effVfi, cancelFlag, cancelToken)) {
            enhancedImage.recycle();
            return false;
        }

        ImageWrapper enhancedWrapper = new ImageWrapper(enhancedImage, modelId, scale, effVfi);
        if (!enhancedWrapper.obtain()) {
            enhancedImage.recycle();
            return false;
        }

        try {
            if (isEnhanceJobStale(manager, submitGen, modelId, isAnim, targetScaleMode, effVfi, cancelFlag, cancelToken)) {
                return false;
            }
            mImageCache.add(index, enhancedWrapper);
            mDisplayedPages.put(index, new DisplayedPageState(modelId, scale, isAnim, effVfi));
            boolean silentReload = mSilentReloadPages.remove(index);
            if (notifyAsEnhanced || silentReload) {
                notifyPageEnhanced(index, enhancedWrapper);
            } else {
                notifyPageSucceed(index, enhancedWrapper);
            }
            return true;
        } finally {
            enhancedWrapper.release();
        }
    }

    private boolean deliverEnhancedBitmap(
            int index,
            @NonNull Bitmap outBitmap,
            @NonNull String modelId,
            int scale,
            @Nullable String targetScaleMode,
            boolean notifyAsEnhanced,
            boolean persistToDisk,
            @Nullable String galleryKey,
            @NonNull ImageEnhanceManager manager,
            long submitGen,
            @Nullable AtomicBoolean cancelFlag,
            @Nullable com.hippo.ehviewer.enhance.CancelToken cancelToken) {
        if (isEnhanceJobStale(manager, submitGen, modelId, false, targetScaleMode, cancelFlag, cancelToken)) {
            manager.recycleOrPoolStaticBitmap(outBitmap);
            return false;
        }

        Image enhancedImage = Image.createPooled(outBitmap, bmp -> {
            manager.recycleOrPoolStaticBitmap(bmp);
            return kotlin.Unit.INSTANCE;
        });
        if (enhancedImage == null) {
            manager.recycleOrPoolStaticBitmap(outBitmap);
            return false;
        }
        ImageWrapper persistWrapper = new ImageWrapper(enhancedImage, modelId, scale);
        if (!persistWrapper.obtain()) {
            enhancedImage.recycle();
            return false;
        }

        try {
            if (isEnhanceJobStale(manager, submitGen, modelId, false, targetScaleMode, cancelFlag, cancelToken)) {
                return false;
            }
            mImageCache.add(index, persistWrapper);
            mDisplayedPages.put(index, new DisplayedPageState(modelId, scale, false));
            boolean silentReload = mSilentReloadPages.remove(index);
            if (notifyAsEnhanced || silentReload) {
                notifyPageEnhanced(index, persistWrapper);
            } else {
                notifyPageSucceed(index, persistWrapper);
            }
            if (persistToDisk && galleryKey != null && persistWrapper.obtain()) {
                manager.submitDiskIo(() -> {
                    try {
                        persistWrapper.withSoftwareBitmap(bmp -> {
                            boolean saved = manager.getDiskCache().putBitmap(galleryKey, index, modelId, bmp, scale);
                            if (saved) {
                                manager.getDiagnostics().updateImageCacheBytes(manager.getDiskCache().sizeBytes());
                            }
                            return saved;
                        });
                    } finally {
                        persistWrapper.release();
                    }
                });
            }
            return true;
        } finally {
            persistWrapper.release();
        }
    }

    private void handleDiskCacheDecodeMiss(
            int index,
            @NonNull String targetModelId,
            int expectedScale,
            boolean notifyAsEnhanced,
            @NonNull ImageEnhanceManager manager) {
        ImageWrapper live = mImageCache.get(index);
        if (notifyAsEnhanced && live != null) {
            if (!live.isEnhanced()) {
                maybeScheduleEnhance(index, live);
            } else if (!targetModelId.equals(live.getEnhancedModelId())
                    || (expectedScale > 0 && live.getEnhancedScale() != expectedScale)) {
                ImageWrapper orig = mOriginCache.get(index);
                if (orig != null && orig.obtain()) {
                    try {
                        maybeScheduleEnhance(index, orig);
                    } finally {
                        orig.release();
                    }
                } else {
                    mSilentReloadPages.add(index);
                    onRequest(index);
                }
            }
        } else {
            if (notifyAsEnhanced && mDisplayedPages.containsKey(index)) {
                mSilentReloadPages.add(index);
            }
            onRequest(index);
        }
    }

    private void tryLoadFromEnhanceDiskCacheAsync(
            int index,
            @NonNull String galleryKey,
            @NonNull String targetModelId,
            int targetScale,
            boolean animatedHint,
            @NonNull String targetScaleMode,
            boolean targetFrameInterpolation,
            boolean notifyAsEnhanced) {
        ImageEnhanceManager manager = resolveEnhanceManager();
        if (manager == null || mStopped) {
            return;
        }
        final long submitGen = mEnhanceGeneration.get();
        final boolean effHintVfi = animatedHint && targetFrameInterpolation;
        final AtomicBoolean cancelFlag = new AtomicBoolean(false);
        AtomicBoolean prev = mPendingDiskDecodes.put(index, cancelFlag);
        if (prev != null) {
            prev.set(true);
        }

        manager.submitDiskIo(() -> {
            Image cachedImg = null;
            boolean delivered = false;
            int prevPrio = android.os.Process.THREAD_PRIORITY_BACKGROUND;
            boolean prioRaised = false;
            try {
                try {
                    prevPrio = android.os.Process.getThreadPriority(android.os.Process.myTid());
                    android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DEFAULT);
                    prioRaised = true;
                } catch (Throwable ignored) {
                    // Ignored in pure JVM unit tests.
                }
                if (isEnhanceJobStale(manager, submitGen, targetModelId, animatedHint, targetScaleMode, effHintVfi, cancelFlag, null)) {
                    return;
                }
                mImageCache.updateMaxSize(true);
                cachedImg = manager.getDiskCache().decodeImage(
                        galleryKey,
                        index,
                        targetModelId,
                        manager.getConfig(),
                        mImageCache.maxSize(),
                        targetScale,
                        effHintVfi
                );
                if (cachedImg != null) {
                    boolean actualAnim = cachedImg.getAnimated();
                    boolean actualVfi = actualAnim && effHintVfi;
                    if (isEnhanceJobStale(manager, submitGen, targetModelId, actualAnim, targetScaleMode, actualVfi, cancelFlag, null)) {
                        return;
                    }
                    delivered = deliverEnhancedImage(
                            index,
                            cachedImg,
                            targetModelId,
                            targetScale,
                            targetScaleMode,
                            actualVfi,
                            notifyAsEnhanced,
                            manager,
                            submitGen,
                            cancelFlag,
                            null
                    );
                    cachedImg = null;
                }
                if (!delivered && !isEnhanceJobStale(manager, submitGen, targetModelId, animatedHint, targetScaleMode, effHintVfi, cancelFlag, null)) {
                    handleDiskCacheDecodeMiss(index, targetModelId, targetScale, notifyAsEnhanced, manager);
                }
            } finally {
                if (prioRaised) {
                    try {
                        android.os.Process.setThreadPriority(prevPrio);
                    } catch (Throwable ignored) {
                    }
                }
                mPendingDiskDecodes.remove(index, cancelFlag);
                if (cachedImg != null && !cachedImg.isRecycled()) {
                    cachedImg.recycle();
                }
            }
        });
    }

    private void scheduleAnimatedEnhanceFromDisk(
            @NonNull ImageEnhanceManager manager,
            long submitGen,
            int index,
            @NonNull String targetModelId,
            @NonNull String targetScaleMode,
            int targetScale,
            boolean targetFrameInterpolation,
            @Nullable String galleryKey) {
        manager.submitEnhanceJob(
                mProviderId,
                submitGen,
                index,
                () -> kotlin.Unit.INSTANCE,
                cancelToken -> {
                    if (isEnhanceJobStale(manager, submitGen, targetModelId, true, targetScaleMode, targetFrameInterpolation, null, cancelToken)) {
                        return kotlin.Unit.INSTANCE;
                    }

                    DisplayedPageState currentState = mDisplayedPages.get(index);
                    if (currentState != null && targetModelId.equals(currentState.modelId)
                            && currentState.frameInterpolation == targetFrameInterpolation
                            && (targetScale <= 0 || currentState.scale == targetScale)) {
                        return kotlin.Unit.INSTANCE;
                    }

                    mImageCache.updateMaxSize(true);
                    int diskHitScale = galleryKey == null ? 0 : manager.getDiskCache().findBestCachedScale(
                            galleryKey, index, targetModelId, targetScaleMode, targetScale, targetFrameInterpolation);
                    if (galleryKey != null && diskHitScale > 0) {
                        Image diskImg = manager.getDiskCache().decodeImage(
                                galleryKey,
                                index,
                                targetModelId,
                                manager.getConfig(),
                                mImageCache.maxSize(),
                                diskHitScale,
                                targetFrameInterpolation
                        );
                        if (diskImg != null) {
                            deliverEnhancedImage(
                                    index,
                                    diskImg,
                                    targetModelId,
                                    diskHitScale,
                                    targetScaleMode,
                                    targetFrameInterpolation,
                                    true,
                                    manager,
                                    submitGen,
                                    null,
                                    cancelToken
                            );
                            return kotlin.Unit.INSTANCE;
                        }
                    }

                    File localSourceFile = getPageLocalFileForEnhance(index);
                    byte[] raw = null;
                    if (localSourceFile != null) {
                        long fileLen = localSourceFile.length();
                        if (fileLen <= 0L) {
                            localSourceFile = null;
                        } else if (fileLen > ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES) {
                            manager.evaluatePageGuard(1, 1, true, true, mImageCache.maxSize(), 1);
                            return kotlin.Unit.INSTANCE;
                        }
                    }
                    if (localSourceFile == null) {
                        raw = readPageBytesFromDiskForPreEnhance(
                                index,
                                ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES,
                                ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES
                        );
                        if (raw == null || isEnhanceJobStale(manager, submitGen, targetModelId, true, targetScaleMode, targetFrameInterpolation, null, cancelToken)) {
                            return kotlin.Unit.INSTANCE;
                        }
                        if (raw == EXCEEDED_MAX_SOURCE_BYTES) {
                            manager.evaluatePageGuard(1, 1, true, true, mImageCache.maxSize(), 1);
                            return kotlin.Unit.INSTANCE;
                        }
                    } else if (isEnhanceJobStale(manager, submitGen, targetModelId, true, targetScaleMode, targetFrameInterpolation, null, cancelToken)) {
                        return kotlin.Unit.INSTANCE;
                    }

                    File tempAnimFile = manager.createTempAnimatedOutputFile("eh_online_anim_" + index + "_");
                    boolean tempFileHandedOff = false;
                    try {
                        AnimatedUpscaleOutcome outcome = manager.upscaleAnimatedToFileSync(
                                tempAnimFile,
                                raw,
                                localSourceFile,
                                targetModelId,
                                null,
                                true,
                                Image.Companion.getScreenWidth(),
                                Image.Companion.getScreenHeight(),
                                mImageCache.maxSize(),
                                () -> isEnhanceJobStale(manager, submitGen, targetModelId, true, targetScaleMode, targetFrameInterpolation, null, cancelToken),
                                () -> {
                                    showCompilingToastNotice();
                                    return kotlin.Unit.INSTANCE;
                                },
                                targetScale,
                                targetFrameInterpolation
                        );
                        raw = null;
                        if (!(outcome instanceof AnimatedUpscaleOutcome.Success)) {
                            return kotlin.Unit.INSTANCE;
                        }

                        AnimatedUpscaleOutcome.Success success = (AnimatedUpscaleOutcome.Success) outcome;
                        if (isEnhanceJobStale(manager, submitGen, success.getModelId(), true, targetScaleMode, targetFrameInterpolation, null, cancelToken)) {
                            return kotlin.Unit.INSTANCE;
                        }

                        Image enhancedAnim = null;
                        if (tempAnimFile.isFile() && tempAnimFile.length() > 0L) {
                            enhancedAnim = Image.decodeAnimatedPreScaled(tempAnimFile);
                        }
                        if (enhancedAnim == null && success.getEncodedBytes().length > 0) {
                            enhancedAnim = Image.decodeAnimatedPreScaled(success.getEncodedBytes());
                        }
                        if (galleryKey != null && tempAnimFile.isFile() && tempAnimFile.length() > 0L) {
                            tempFileHandedOff = manager.commitAnimatedCacheFileAsync(
                                    galleryKey,
                                    index,
                                    success.getModelId(),
                                    tempAnimFile,
                                    success.getScale(),
                                    targetFrameInterpolation
                            );
                        }
                        if (enhancedAnim != null) {
                            deliverEnhancedImage(
                                    index,
                                    enhancedAnim,
                                    success.getModelId(),
                                    success.getScale(),
                                    targetScaleMode,
                                    targetFrameInterpolation,
                                    true,
                                    manager,
                                    submitGen,
                                    null,
                                    cancelToken
                            );
                        }
                    } finally {
                        if (!tempFileHandedOff && tempAnimFile.exists()) {
                            //noinspection ResultOfMethodCallIgnored
                            tempAnimFile.delete();
                        }
                    }
                    return kotlin.Unit.INSTANCE;
                }
        );
    }

    private void maybeScheduleEnhance(int index, @NonNull ImageWrapper origWrapper) {
        if (mStopped || origWrapper.isEnhanced() || origWrapper.isRecycled()) {
            return;
        }
        ImageEnhanceManager manager = resolveEnhanceManager();
        if (manager == null) {
            return;
        }
        EnhanceConfig cfg = manager.getConfig();
        if (!cfg.getEnabled()) {
            return;
        }
        mImageCache.updateMaxSize(true);

        boolean animated = origWrapper.getAnimated();
        SizeGuardDecision decision = manager.evaluatePageGuard(
                origWrapper.getWidth(),
                origWrapper.getHeight(),
                animated,
                origWrapper.wasDownsampled(),
                mImageCache.maxSize()
        );
        if (!decision.getAllowed()) {
            return;
        }

        final long submitGen = mEnhanceGeneration.get();
        final String targetModelId = manager.normalizeModelId(cfg.modelIdFor(animated));
        final String targetScaleMode = cfg.getScaleMode();
        final int targetScale = decision.getResolvedScale();
        final String galleryKey = getGalleryCacheKey();

        if (animated) {
            scheduleAnimatedEnhanceFromDisk(
                    manager, submitGen, index, targetModelId, targetScaleMode, targetScale, cfg.getFrameInterpolation(), galleryKey);
            return;
        }

        if (!origWrapper.obtain()) {
            return;
        }

        boolean scheduled = manager.submitEnhanceJob(
                mProviderId,
                submitGen,
                index,
                () -> {
                    origWrapper.release();
                    return kotlin.Unit.INSTANCE;
                },
                cancelToken -> {
                    if (isEnhanceJobStale(manager, submitGen, targetModelId, false, targetScaleMode, null, cancelToken)) {
                        return kotlin.Unit.INSTANCE;
                    }

                    ImageWrapper currentCached = mImageCache.get(index);
                    if (currentCached != null && currentCached.isEnhanced()
                            && targetModelId.equals(currentCached.getEnhancedModelId())
                            && currentCached.getEnhancedScale() == targetScale) {
                        return kotlin.Unit.INSTANCE;
                    }

                    if (galleryKey != null && manager.getDiskCache().contain(galleryKey, index, targetModelId, targetScale)) {
                        Bitmap diskBmp = manager.getDiskCache().decodeBitmap(
                                galleryKey,
                                index,
                                targetModelId,
                                manager.getConfig(),
                                mImageCache.maxSize(),
                                targetScale
                        );
                        if (diskBmp != null) {
                            deliverEnhancedBitmap(
                                    index,
                                    diskBmp,
                                    targetModelId,
                                    targetScale,
                                    targetScaleMode,
                                    true,
                                    false,
                                    galleryKey,
                                    manager,
                                    submitGen,
                                    null,
                                    cancelToken
                            );
                            return kotlin.Unit.INSTANCE;
                        }
                    }

                    UpscaleOutcome outcome = origWrapper.withSoftwareBitmap(srcBitmap ->
                            manager.upscaleBitmapSync(
                                    srcBitmap,
                                    targetModelId,
                                    null,
                                    () -> isEnhanceJobStale(
                                            manager, submitGen, targetModelId, false, targetScaleMode, null, cancelToken),
                                    () -> {
                                        showCompilingToastNotice();
                                        return kotlin.Unit.INSTANCE;
                                    },
                                    targetScale
                            )
                    );

                    if (!(outcome instanceof UpscaleOutcome.Success)) {
                        return kotlin.Unit.INSTANCE;
                    }

                    UpscaleOutcome.Success success = (UpscaleOutcome.Success) outcome;
                    deliverEnhancedBitmap(
                            index,
                            success.getBitmap(),
                            success.getModelId(),
                            success.getScale(),
                            targetScaleMode,
                            true,
                            true,
                            galleryKey,
                            manager,
                            submitGen,
                            null,
                            cancelToken
                    );
                    return kotlin.Unit.INSTANCE;
                }
        );

        if (!scheduled) {
            origWrapper.release();
        }
    }

    private void scheduleLookaheadPreEnhance() {
        if (mStopped) {
            return;
        }
        ImageEnhanceManager manager = resolveEnhanceManager();
        String galleryKey = getGalleryCacheKey();
        if (manager == null || galleryKey == null) {
            return;
        }
        EnhanceConfig cfg = manager.getConfig();
        if (!cfg.getEnabled() || cfg.getPreloadCount() <= 0 || size() <= 0) {
            return;
        }

        final long submitGen = mEnhanceGeneration.get();
        manager.submitDiskIo(() -> {
            if (mStopped || mEnhanceGeneration.get() != submitGen) {
                return;
            }
            EnhanceConfig liveCfg = manager.getConfig();
            if (!liveCfg.getEnabled() || liveCfg.getPreloadCount() <= 0) {
                return;
            }
            String staticModelId = manager.normalizeModelId(liveCfg.getModelId());
            String animModelId = manager.normalizeModelId(liveCfg.getAnimatedModelId());
            String scaleMode = liveCfg.getScaleMode();
            boolean animVfi = liveCfg.getFrameInterpolation();
            int cur = mCurrentReadingIndex;
            int totalPages = size();
            if (totalPages <= 0 || cur < 0) {
                return;
            }
            int maxIdx = Math.min(totalPages - 1, cur + liveCfg.getPreloadCount());
            for (int i = cur + 1; i <= maxIdx; i++) {
                EnhanceConfig stepCfg = manager.getConfig();
                if (mStopped
                        || mEnhanceGeneration.get() != submitGen
                        || !stepCfg.getEnabled()
                        || !staticModelId.equals(manager.normalizeModelId(stepCfg.getModelId()))
                        || !animModelId.equals(manager.normalizeModelId(stepCfg.getAnimatedModelId()))
                        || stepCfg.getFrameInterpolation() != animVfi
                        || !scaleMode.equals(stepCfg.getScaleMode())) {
                    break;
                }
                if (i <= mCurrentReadingIndex) {
                    continue;
                }
                ImageWrapper cachedMem = mImageCache.get(i);
                if (cachedMem != null && cachedMem.isEnhanced()
                        && manager.normalizeModelId(stepCfg.modelIdFor(cachedMem.getAnimated()))
                                .equals(manager.normalizeModelId(cachedMem.getEnhancedModelId()))
                        && (!cachedMem.getAnimated() || cachedMem.isEnhancedFrameInterpolation() == animVfi)) {
                    continue;
                }
                if (manager.getDiskCache().findBestCachedScale(galleryKey, i, staticModelId, scaleMode, 0, false) > 0
                        || manager.getDiskCache().findBestCachedScale(galleryKey, i, animModelId, scaleMode, 0, animVfi) > 0) {
                    continue;
                }
                if (manager.getScheduler().hasPendingOrRunning(mProviderId, submitGen, i)) {
                    continue;
                }
                if (mPreloadDiskWritePending.contains(i)) {
                    continue;
                }
                if (!isPageAvailableOnDisk(i)) {
                    continue;
                }
                final int pageIndex = i;
                manager.submitPreloadEnhanceJob(
                        mProviderId,
                        submitGen,
                        pageIndex,
                        () -> kotlin.Unit.INSTANCE,
                        cancelToken -> {
                            executePreloadEnhanceJob(
                                    cancelToken,
                                    manager,
                                    submitGen,
                                    galleryKey,
                                    staticModelId,
                                    animModelId,
                                    scaleMode,
                                    animVfi,
                                    pageIndex
                            );
                            return kotlin.Unit.INSTANCE;
                        }
                );
            }
        });
    }

    private void executePreloadEnhanceJob(
            @NonNull com.hippo.ehviewer.enhance.CancelToken cancelToken,
            @NonNull ImageEnhanceManager manager,
            long submitGen,
            @NonNull String galleryKey,
            @NonNull String staticModelId,
            @NonNull String animModelId,
            @NonNull String scaleMode,
            boolean animFrameInterpolation,
            int pageIndex) {
        if (mStopped || mEnhanceGeneration.get() != submitGen || cancelToken.isCancelled()) {
            return;
        }
        EnhanceConfig cfgNow = manager.getConfig();
        int curNow = mCurrentReadingIndex;
        if (!cfgNow.getEnabled()
                || cfgNow.getPreloadCount() <= 0
                || pageIndex <= curNow
                || pageIndex > curNow + cfgNow.getPreloadCount()) {
            return;
        }

        File localSourceFile = getPageLocalFileForEnhance(pageIndex);
        if (localSourceFile != null && localSourceFile.isFile()) {
            long fileLen = localSourceFile.length();
            if (fileLen > 0L) {
                com.hippo.ehviewer.enhance.AnimatedStreamProbe probe =
                        AnimatedImageDetector.inspectAnimatedFile(localSourceFile);
                if (probe != null && (probe.getAnimatedGifOrWebp() || probe.isJvmPayload())) {
                    if (fileLen > ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES) {
                        mImageCache.updateMaxSize(true);
                        manager.evaluatePageGuard(1, 1, true, true, mImageCache.maxSize(), 1);
                        return;
                    }
                    if (isEnhanceJobStale(manager, submitGen, animModelId, true, scaleMode, animFrameInterpolation, null, cancelToken)) {
                        return;
                    }
                    if (manager.getDiskCache().findBestCachedScale(galleryKey, pageIndex, animModelId, scaleMode, 0, animFrameInterpolation) > 0) {
                        return;
                    }
                    executePreloadAnimatedEnhanceJob(
                            null,
                            localSourceFile,
                            cancelToken,
                            manager,
                            submitGen,
                            galleryKey,
                            animModelId,
                            scaleMode,
                            animFrameInterpolation,
                            pageIndex
                    );
                    return;
                }
            }
        }

        byte[] raw = readPageBytesFromDiskForPreEnhance(
                pageIndex,
                ImageSizeGuard.MAX_UNSCALED_SOURCE_BYTES,
                ImageSizeGuard.MAX_ANIMATED_SOURCE_BYTES
        );
        if (raw == null || mStopped || mEnhanceGeneration.get() != submitGen || cancelToken.isCancelled()) {
            return;
        }
        if (raw == EXCEEDED_MAX_SOURCE_BYTES) {
            mImageCache.updateMaxSize(true);
            manager.evaluatePageGuard(1, 1, false, true, mImageCache.maxSize());
            return;
        }
        if (AnimatedImageDetector.isAnimatedGifOrWebp(raw)) {
            if (isEnhanceJobStale(manager, submitGen, animModelId, true, scaleMode, animFrameInterpolation, null, cancelToken)) {
                return;
            }
            if (manager.getDiskCache().findBestCachedScale(galleryKey, pageIndex, animModelId, scaleMode, 0, animFrameInterpolation) > 0) {
                return;
            }
            executePreloadAnimatedEnhanceJob(
                    raw,
                    null,
                    cancelToken,
                    manager,
                    submitGen,
                    galleryKey,
                    animModelId,
                    scaleMode,
                    animFrameInterpolation,
                    pageIndex
            );
            return;
        }

        if (isEnhanceJobStale(manager, submitGen, staticModelId, false, scaleMode, null, cancelToken)) {
            return;
        }

        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeByteArray(raw, 0, raw.length, bounds);
        mImageCache.updateMaxSize(true);
        boolean downsampled = ImageSizeGuard.wouldImageDecodeDownsample(
                bounds.outWidth,
                bounds.outHeight,
                raw.length,
                Image.Companion.getScreenWidth(),
                Image.Companion.getScreenHeight()
        );
        SizeGuardDecision decision = manager.evaluatePageGuard(
                bounds.outWidth,
                bounds.outHeight,
                false,
                downsampled,
                mImageCache.maxSize()
        );
        if (!decision.getAllowed()
                || isEnhanceJobStale(manager, submitGen, staticModelId, false, scaleMode, null, cancelToken)) {
            return;
        }
        int targetScale = decision.getResolvedScale();
        if (manager.getDiskCache().contain(galleryKey, pageIndex, staticModelId, targetScale)) {
            return;
        }

        BitmapFactory.Options decodeOpts = new BitmapFactory.Options();
        decodeOpts.inPreferredConfig = Bitmap.Config.ARGB_8888;
        decodeOpts.inScaled = false;
        Bitmap decoded;
        try {
            decoded = BitmapFactory.decodeByteArray(raw, 0, raw.length, decodeOpts);
        } catch (OutOfMemoryError oom) {
            Log.w("EhEnhance", "Lookahead decode OOM (page=" + pageIndex + "): " + oom.getMessage());
            decoded = null;
        }
        raw = null;
        if (decoded == null) {
            return;
        }

        Bitmap srcBitmap = decoded;
        if (decoded.getConfig() != Bitmap.Config.ARGB_8888) {
            Bitmap argb = decoded.copy(Bitmap.Config.ARGB_8888, false);
            decoded.recycle();
            if (argb == null) {
                return;
            }
            srcBitmap = argb;
        }

        UpscaleOutcome outcome;
        try {
            if (isEnhanceJobStale(manager, submitGen, staticModelId, false, scaleMode, null, cancelToken)) {
                return;
            }
            outcome = manager.upscaleBitmapSync(
                    srcBitmap,
                    staticModelId,
                    null,
                    () -> isEnhanceJobStale(manager, submitGen, staticModelId, false, scaleMode, null, cancelToken),
                    () -> {
                        showCompilingToastNotice();
                        return kotlin.Unit.INSTANCE;
                    },
                    targetScale
            );
        } finally {
            if (!srcBitmap.isRecycled()) {
                srcBitmap.recycle();
            }
        }

        if (!(outcome instanceof UpscaleOutcome.Success)) {
            return;
        }

        UpscaleOutcome.Success success = (UpscaleOutcome.Success) outcome;
        Bitmap outBitmap = success.getBitmap();
        if (isEnhanceJobStale(manager, submitGen, success.getModelId(), false, scaleMode, null, cancelToken)) {
            manager.recycleOrPoolStaticBitmap(outBitmap);
            return;
        }

        // Deliver immediately to screen if page became bound in RAM, offloading WebP disk write.
        ImageWrapper live = mImageCache.get(pageIndex);
        if (live != null && !live.isEnhanced()) {
            deliverEnhancedBitmap(
                    pageIndex,
                    outBitmap,
                    success.getModelId(),
                    success.getScale(),
                    scaleMode,
                    true,
                    true,
                    galleryKey,
                    manager,
                    submitGen,
                    null,
                    cancelToken
            );
            return;
        }

        // Pure lookahead preload: offload WebP encode + DiskCache write off EhEnhanceWorker so
        // consecutive NPU pages execute back-to-back without stalling or triggering Idle DCVS.
        final String encodedModelId = success.getModelId();
        final int encodedScale = success.getScale();
        final Bitmap encodedBitmap = outBitmap;
        if (mPreloadDiskWriteSem.tryAcquire()) {
            mPreloadDiskWritePending.add(pageIndex);
            try {
                manager.submitDiskIo(() -> {
                    try {
                        if (manager.getDiskCache().putBitmap(
                                galleryKey, pageIndex, encodedModelId, encodedBitmap, encodedScale)) {
                            manager.getDiagnostics().updateImageCacheBytes(manager.getDiskCache().sizeBytes());
                        }
                    } finally {
                        mPreloadDiskWritePending.remove(pageIndex);
                        manager.recycleOrPoolStaticBitmap(encodedBitmap);
                        mPreloadDiskWriteSem.release();
                    }
                });
            } catch (Throwable t) {
                mPreloadDiskWritePending.remove(pageIndex);
                manager.recycleOrPoolStaticBitmap(encodedBitmap);
                mPreloadDiskWriteSem.release();
            }
        } else {
            // Back-pressure: 2 background WebP encodes already in flight; run inline to bound RAM.
            try {
                if (manager.getDiskCache().putBitmap(
                        galleryKey, pageIndex, encodedModelId, encodedBitmap, encodedScale)) {
                    manager.getDiagnostics().updateImageCacheBytes(manager.getDiskCache().sizeBytes());
                }
            } finally {
                manager.recycleOrPoolStaticBitmap(encodedBitmap);
            }
        }
    }

    private void executePreloadAnimatedEnhanceJob(
            @Nullable byte[] raw,
            @Nullable File localSourceFile,
            @NonNull com.hippo.ehviewer.enhance.CancelToken cancelToken,
            @NonNull ImageEnhanceManager manager,
            long submitGen,
            @NonNull String galleryKey,
            @NonNull String targetModelId,
            @NonNull String scaleMode,
            boolean targetFrameInterpolation,
            int pageIndex) {
        mImageCache.updateMaxSize(true);
        File tempAnimFile = manager.createTempAnimatedOutputFile("eh_preload_anim_" + pageIndex + "_");
        boolean tempFileHandedOff = false;
        try {
            AnimatedUpscaleOutcome outcome = manager.upscaleAnimatedToFileSync(
                    tempAnimFile,
                    raw,
                    localSourceFile,
                    targetModelId,
                    null,
                    true,
                    Image.Companion.getScreenWidth(),
                    Image.Companion.getScreenHeight(),
                    mImageCache.maxSize(),
                    () -> isEnhanceJobStale(manager, submitGen, targetModelId, true, scaleMode, targetFrameInterpolation, null, cancelToken),
                    () -> {
                        showCompilingToastNotice();
                        return kotlin.Unit.INSTANCE;
                    },
                    0,
                    targetFrameInterpolation
            );
            if (!(outcome instanceof AnimatedUpscaleOutcome.Success)) {
                return;
            }

            AnimatedUpscaleOutcome.Success success = (AnimatedUpscaleOutcome.Success) outcome;
            if (isEnhanceJobStale(manager, submitGen, success.getModelId(), true, scaleMode, targetFrameInterpolation, null, cancelToken)) {
                return;
            }

            // Keep off-screen animated RAM usage at 0; only decode into Image if currently bound at 1x.
            DisplayedPageState displayed = mDisplayedPages.get(pageIndex);
            Image animImg = null;
            if (displayed != null && MODEL_ORIGINAL.equals(displayed.modelId)) {
                if (tempAnimFile.isFile() && tempAnimFile.length() > 0L) {
                    animImg = Image.decodeAnimatedPreScaled(tempAnimFile);
                }
                if (animImg == null && success.getEncodedBytes().length > 0) {
                    animImg = Image.decodeAnimatedPreScaled(success.getEncodedBytes());
                }
            }

            if (tempAnimFile.isFile() && tempAnimFile.length() > 0L) {
                tempFileHandedOff = manager.commitAnimatedCacheFileAsync(
                        galleryKey,
                        pageIndex,
                        success.getModelId(),
                        tempAnimFile,
                        success.getScale(),
                        targetFrameInterpolation
                );
            } else if (success.getEncodedBytes().length > 0) {
                if (manager.getDiskCache().putRawBytes(
                        galleryKey, pageIndex, success.getModelId(), success.getEncodedBytes(), success.getScale(), targetFrameInterpolation)) {
                    manager.getDiagnostics().updateImageCacheBytes(manager.getDiskCache().sizeBytes());
                }
            }

            if (animImg != null) {
                deliverEnhancedImage(
                        pageIndex,
                        animImg,
                        success.getModelId(),
                        success.getScale(),
                        scaleMode,
                        targetFrameInterpolation,
                        true,
                        manager,
                        submitGen,
                        null,
                        cancelToken
                );
            }
        } finally {
            if (!tempFileHandedOff && tempAnimFile.exists()) {
                //noinspection ResultOfMethodCallIgnored
                tempAnimFile.delete();
            }
        }
    }

    private void notify(@NotifyTask.Type int type, int index, float percent, ImageWrapper image, String error) {
        if (mStopped) {
            return;
        }
        Listener listener = mListener;
        if (listener == null) {
            return;
        }

        GLRoot glRoot = mGLRoot;
        if (glRoot == null) {
            return;
        }

        if (image != null && !image.obtain()) {
            return;
        }

        NotifyTask task = mNotifyTaskPool.pop();
        if (task == null) {
            task = new NotifyTask(listener, mNotifyTaskPool, mPendingNotifyTasks);
        }
        task.setData(type, index, percent, image, error);
        mPendingNotifyTasks.add(task);
        glRoot.addOnGLIdleListener(task);
    }

    @Nullable
    ImageWrapper getCachedImageForTest(int index) {
        return mImageCache.get(index);
    }

    @Nullable
    ImageWrapper getCachedOriginForTest(int index) {
        return mOriginCache.get(index);
    }

    int getImageCacheMaxSize() {
        return mImageCache.maxSize();
    }

    private static class NotifyTask implements GLRoot.OnGLIdleListener {

        @IntDef({
                TYPE_DATA_CHANGED,
                TYPE_WAIT,
                TYPE_PERCENT,
                TYPE_SUCCEED,
                TYPE_FAILED,
                TYPE_ENHANCED,
                TYPE_REFRESH_BOUND
        })
        @Retention(RetentionPolicy.SOURCE)
        public @interface Type {
        }

        public static final int TYPE_DATA_CHANGED = 0;
        public static final int TYPE_WAIT = 1;
        public static final int TYPE_PERCENT = 2;
        public static final int TYPE_SUCCEED = 3;
        public static final int TYPE_FAILED = 4;
        public static final int TYPE_ENHANCED = 5;
        public static final int TYPE_REFRESH_BOUND = 6;

        private final Listener mListener;
        private final ConcurrentPool<NotifyTask> mPool;
        private final Set<NotifyTask> mPendingSet;
        private final AtomicBoolean mConsumed = new AtomicBoolean(false);

        @Type
        private int mType;
        private int mIndex;
        private float mPercent;
        private ImageWrapper mImage;
        private String mError;

        public NotifyTask(Listener listener, ConcurrentPool<NotifyTask> pool, Set<NotifyTask> pendingSet) {
            mListener = listener;
            mPool = pool;
            mPendingSet = pendingSet;
        }

        public void setData(@Type int type, int index, float percent, ImageWrapper image, String error) {
            mType = type;
            mIndex = index;
            mPercent = percent;
            mImage = image;
            mError = error;
            mConsumed.set(false);
        }

        public void cancelAndRelease() {
            if (!mConsumed.compareAndSet(false, true)) {
                return;
            }
            if (mImage != null) {
                mImage.release();
                mImage = null;
            }
            mError = null;
        }

        @Override
        public boolean onGLIdle(GLCanvas canvas, boolean renderRequested) {
            if (!mConsumed.compareAndSet(false, true)) {
                return false;
            }
            mPendingSet.remove(this);
            try {
                switch (mType) {
                    case TYPE_DATA_CHANGED:
                        if (mIndex < 0) {
                            mListener.onDataChanged();
                        } else {
                            mListener.onDataChanged(mIndex);
                        }
                        break;
                    case TYPE_WAIT:
                        mListener.onPageWait(mIndex);
                        break;
                    case TYPE_PERCENT:
                        mListener.onPagePercent(mIndex, mPercent);
                        break;
                    case TYPE_SUCCEED:
                        mListener.onPageSucceed(mIndex, mImage);
                        break;
                    case TYPE_ENHANCED:
                        mListener.onPageEnhanced(mIndex, mImage);
                        break;
                    case TYPE_FAILED:
                        mListener.onPageFailed(mIndex, mError);
                        break;
                    case TYPE_REFRESH_BOUND:
                        mListener.onRefreshBoundPages();
                        break;
                }
            } finally {
                if (mImage != null) {
                    mImage.release();
                    mImage = null;
                }
                mError = null;
                mPool.push(this);
            }

            return false;
        }
    }

    private static int safeByteSizeOf(ImageWrapper value) {
        long bytes = (long) value.getWidth() * (long) value.getHeight() * 4L;
        if (bytes <= 0L) {
            return 1;
        }
        return (int) Math.min(Integer.MAX_VALUE, bytes);
    }

    private static class ImageCache extends LruCache<Integer, ImageWrapper> {

        private static final long MAX_CACHE_SIZE = 128L * 1024L * 1024L;
        private static final long MIN_CACHE_SIZE = 32L * 1024L * 1024L;
        private static final long ENHANCE_MIN_CACHE_SIZE = 48L * 1024L * 1024L;
        private static final long ENHANCE_MAX_CACHE_CAP = 256L * 1024L * 1024L;

        public ImageCache() {
            super(computeMaxSize(false));
        }

        private static int computeMaxSize(boolean enhanceEnabled) {
            long totalMem = OSUtils.getTotalMemory();
            long target = totalMem > 0L ? (totalMem / 16L) : 0L;
            if (!enhanceEnabled) {
                return (int) MathUtils.clamp(target, MIN_CACHE_SIZE, MAX_CACHE_SIZE);
            }
            long appMax = OSUtils.getAppMaxMemory();
            long upper = appMax > 0L
                    ? Math.max(ENHANCE_MIN_CACHE_SIZE, Math.min(appMax / 4L, ENHANCE_MAX_CACHE_CAP))
                    : MAX_CACHE_SIZE;
            return (int) MathUtils.clamp(target, ENHANCE_MIN_CACHE_SIZE, upper);
        }

        public void updateMaxSize(boolean enhanceEnabled) {
            int newSize = computeMaxSize(enhanceEnabled);
            if (newSize > 0 && newSize != maxSize()) {
                resize(newSize);
            }
        }

        public void add(Integer key, ImageWrapper value) {
            if (!value.getAnimated() && safeByteSizeOf(value) <= maxSize() && value.obtain()) {
                put(key, value);
            }
        }

        @Override
        protected int sizeOf(Integer key, ImageWrapper value) {
            return safeByteSizeOf(value);
        }

        @Override
        protected void entryRemoved(boolean evicted, Integer key, ImageWrapper oldValue, ImageWrapper newValue) {
            if (oldValue != null) {
                oldValue.release();
            }
        }
    }

    /**
     * Lightweight recent-original bypass cache (16-24 MB) keeping raw 1x decoded wrappers
     * for instant zero-flicker revert and A -> B model switching without 4x re-upscaling.
     */
    private static class OriginCache extends LruCache<Integer, ImageWrapper> {

        private static final long MAX_ORIGIN_CACHE_SIZE = 24L * 1024L * 1024L;
        private static final long MIN_ORIGIN_CACHE_SIZE = 16L * 1024L * 1024L;

        public OriginCache() {
            super((int) MathUtils.clamp(
                    OSUtils.getTotalMemory() > 0L ? OSUtils.getTotalMemory() / 128L : 0L,
                    MIN_ORIGIN_CACHE_SIZE,
                    MAX_ORIGIN_CACHE_SIZE));
        }

        public void add(Integer key, ImageWrapper value) {
            if (value.isEnhanced() || value.getAnimated() || value.wasDownsampled()) {
                return;
            }
            int size = safeByteSizeOf(value);
            if (size <= maxSize() && value.obtain()) {
                put(key, value);
            }
        }

        @Override
        protected int sizeOf(Integer key, ImageWrapper value) {
            return safeByteSizeOf(value);
        }

        @Override
        protected void entryRemoved(boolean evicted, Integer key, ImageWrapper oldValue, ImageWrapper newValue) {
            if (oldValue != null) {
                oldValue.release();
            }
        }
    }

    public interface Listener {

        void onDataChanged();

        void onPageWait(int index);

        void onPagePercent(int index, float percent);

        void onPageSucceed(int index, ImageWrapper image);

        default void onPageEnhanced(int index, ImageWrapper image) {
            onPageSucceed(index, image);
        }

        default void onRefreshBoundPages() {
        }

        void onPageFailed(int index, String error);

        void onDataChanged(int index);
    }
}
