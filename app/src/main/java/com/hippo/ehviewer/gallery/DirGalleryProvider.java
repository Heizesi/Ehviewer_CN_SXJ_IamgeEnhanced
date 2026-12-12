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

package com.hippo.ehviewer.gallery;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.Process;
import android.util.Log;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import com.hippo.ehviewer.GetText;
import com.hippo.ehviewer.R;
import com.hippo.ehviewer.enhance.AnimatedImageDetector;
import com.hippo.ehviewer.enhance.AnimatedStreamProbe;
import com.hippo.ehviewer.enhance.NativeEhimgBridge;
import com.hippo.ehviewer.enhance.offline.OfflineEnhanceRecord;
import com.hippo.ehviewer.enhance.offline.PageEnhanceMeta;
import com.hippo.lib.glgallery.GalleryPageView;
import com.hippo.lib.image.Image;
import com.hippo.unifile.FilenameFilter;
import com.hippo.unifile.UniFile;
import com.hippo.util.NaturalComparator;
import com.hippo.lib.yorozuya.FileUtils;
import com.hippo.lib.yorozuya.IOUtils;
import com.hippo.lib.yorozuya.StringUtils;
import com.hippo.lib.yorozuya.thread.PriorityThread;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.Map;
import java.util.Stack;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

public class DirGalleryProvider extends GalleryProvider2 implements Runnable {

    public static final String[] SUPPORT_LOCAL_READER_EXTENSIONS = {
            ".jpg",
            ".jpeg",
            ".png",
            ".gif",
            ".webp",
            ".heic",
            ".ehimg",
            ".mp4"
    };
    private static final String TAG = DirGalleryProvider.class.getSimpleName();
    private static final AtomicInteger sIdGenerator = new AtomicInteger();

    private final UniFile mDir;
    private final Stack<Integer> mRequests = new Stack<>();
    private final AtomicInteger mDecodingIndex = new AtomicInteger(GalleryPageView.INVALID_INDEX);
    private final AtomicReference<UniFile[]> mFileList = new AtomicReference<>();
    @Nullable
    private Thread mBgThread;
    private volatile int mSize = STATE_WAIT;
    private String mError;

    public DirGalleryProvider(@NonNull UniFile dir) {
        mDir = dir;
    }

    @Override
    public void start() {
        super.start();

        mBgThread = new PriorityThread(this, TAG + '-' + sIdGenerator.incrementAndGet(),
                Process.THREAD_PRIORITY_BACKGROUND);
        mBgThread.start();
    }

    @Override
    public void stop() {
        super.stop();

        if (mBgThread != null) {
            mBgThread.interrupt();
            mBgThread = null;
        }
    }

    @Override
    public int size() {
        return mSize;
    }

    @Override
    protected void onRequest(int index) {
        synchronized (mRequests) {
            if (!mRequests.contains(index) && index != mDecodingIndex.get()) {
                mRequests.add(index);
                mRequests.notify();
            }
        }
        notifyPageWait(index);
    }

    @Override
    protected void onForceRequest(int index) {
        onRequest(index);
    }

    @Override
    public void onCancelRequest(int index) {
        synchronized (mRequests) {
            mRequests.remove(Integer.valueOf(index));
        }
    }

    @Override
    public String getError() {
        return mError;
    }

    @NonNull
    @Override
    public String getImageFilename(int index) {
        // TODO
        return Integer.toString(index);
    }

    @Override
    public boolean save(int index, @NonNull UniFile file) {
        UniFile[] fileList = mFileList.get();
        if (null == fileList || index < 0 || index >= fileList.length) {
            return false;
        }

        UniFile src = fileList[index];
        if (NativeEhimgBridge.isEhimgFilename(src.getName())) {
            return transcodeEhimgToPng(src, file);
        }
        InputStream is = null;
        OutputStream os = null;
        try {
            is = src.openInputStream();
            os = file.openOutputStream();
            IOUtils.copy(is, os);
            return true;
        } catch (IOException e) {
            return false;
        } finally {
            IOUtils.closeQuietly(is);
            IOUtils.closeQuietly(os);
        }
    }

    @Nullable
    @Override
    public UniFile save(int index, @NonNull UniFile dir, @NonNull String filename) {
        UniFile[] fileList = mFileList.get();
        if (null == fileList || index < 0 || index >= fileList.length) {
            return null;
        }

        UniFile src = fileList[index];
        if (NativeEhimgBridge.isEhimgFilename(src.getName())) {
            UniFile dst = dir.subFile(filename + ".png");
            if (null == dst) {
                return null;
            }
            return transcodeEhimgToPng(src, dst) ? dst : null;
        }
        String extension = FileUtils.getExtensionFromFilename(src.getName());
        UniFile dst = dir.subFile(null != extension ? filename + "." + extension : filename);
        if (null == dst) {
            return null;
        }

        InputStream is = null;
        OutputStream os = null;
        try {
            is = src.openInputStream();
            os = dst.openOutputStream();
            IOUtils.copy(is, os);
            return dst;
        } catch (IOException e) {
            return null;
        } finally {
            IOUtils.closeQuietly(is);
            IOUtils.closeQuietly(os);
        }
    }

    private static boolean transcodeEhimgToPng(@NonNull UniFile src, @NonNull UniFile dst) {
        InputStream is = null;
        OutputStream os = null;
        Bitmap bmp = null;
        try {
            is = src.openInputStream();
            if (is instanceof FileInputStream) {
                bmp = NativeEhimgBridge.decodeFileStream((FileInputStream) is);
            } else {
                ByteArrayOutputStream baos = new ByteArrayOutputStream(256 * 1024);
                IOUtils.copy(is, baos);
                bmp = NativeEhimgBridge.decodeBytes(baos.toByteArray());
            }
            if (bmp == null) {
                return false;
            }
            os = dst.openOutputStream();
            return bmp.compress(Bitmap.CompressFormat.PNG, 100, os);
        } catch (IOException | OutOfMemoryError e) {
            return false;
        } finally {
            IOUtils.closeQuietly(is);
            IOUtils.closeQuietly(os);
            if (bmp != null && !bmp.isRecycled()) {
                bmp.recycle();
            }
        }
    }

    @Nullable
    @Override
    protected String getGalleryCacheKey() {
        return "dir:" + mDir.getUri().toString();
    }

    @Override
    protected boolean isPageAvailableOnDisk(int index) {
        UniFile[] files = mFileList.get();
        return files != null && index >= 0 && index < files.length && files[index] != null;
    }

    @Nullable
    @Override
    protected File getPageLocalFileForEnhance(int index) {
        UniFile[] files = mFileList.get();
        if (files == null || index < 0 || index >= files.length || files[index] == null || isStopped()) {
            return null;
        }
        android.net.Uri uri = files[index].getUri();
        if (uri != null && "file".equals(uri.getScheme()) && uri.getPath() != null) {
            File f = new File(uri.getPath());
            if (f.isFile() && f.canRead()) {
                return f;
            }
        }
        return null;
    }

    @Nullable
    @Override
    protected byte[] readPageBytesFromDiskForPreEnhance(int index, int maxBytes) {
        return readPageBytesFromDiskForPreEnhance(index, maxBytes, maxBytes);
    }

    @Nullable
    @Override
    protected byte[] readPageBytesFromDiskForPreEnhance(int index, int staticMaxBytes, int animatedMaxBytes) {
        UniFile[] files = mFileList.get();
        if (files == null || index < 0 || index >= files.length || files[index] == null || isStopped()) {
            return null;
        }
        try (InputStream is = files[index].openInputStream()) {
            return readStreamUpTo(is, staticMaxBytes, animatedMaxBytes);
        } catch (IOException e) {
            return null;
        }
    }

    @Override
    public void run() {
        // It may take a long time, so run it in new thread
        UniFile[] files = mDir.listFiles(imageFilter);

        if (files == null) {
            mSize = STATE_ERROR;
            mError = GetText.getString(R.string.error_not_folder_path);

            // Notify to to show error
            notifyDataChanged();

            Log.i(TAG, "ImageDecoder end with error");
            return;
        }

        // Sort it
        Arrays.sort(files, naturalComparator);

        Map<String, PageEnhanceMeta> enhanceMetaMap = Collections.emptyMap();
        UniFile metaFile = mDir.findFile(OfflineEnhanceRecord.META_FILENAME);
        if (metaFile != null && metaFile.exists()) {
            try (InputStream metaStream = metaFile.openInputStream()) {
                enhanceMetaMap = OfflineEnhanceRecord.parseEnhanceMeta(metaStream);
            } catch (IOException e) {
                Log.w(TAG, "Failed to parse enhance_meta.json", e);
            }
        }

        // Put file list with volatile-write visibility for disk-only lookahead scans
        mFileList.set(files);

        // Set state normal and notify
        mSize = files.length;
        notifyDataChanged();
        if (enhanceMetaMap.isEmpty()) {
            onGalleryDataReady();
        }

        while (!Thread.currentThread().isInterrupted()) {
            int index;
            synchronized (mRequests) {
                if (mRequests.isEmpty()) {
                    try {
                        mRequests.wait();
                    } catch (InterruptedException e) {
                        // Interrupted
                        break;
                    }
                    continue;
                }
                index = mRequests.pop();
                mDecodingIndex.lazySet(index);
            }

            // Check index valid
            if (index < 0 || index >= files.length) {
                mDecodingIndex.lazySet(GalleryPageView.INVALID_INDEX);
                notifyPageFailed(index, GetText.getString(R.string.error_out_of_range));
                continue;
            }

            InputStream is = null;
            try {
                UniFile pageFile = files[index];
                String fileName = pageFile.getName();
                PageEnhanceMeta pageMeta = fileName != null ? enhanceMetaMap.get(fileName) : null;
                is = pageFile.openInputStream();

                if (pageMeta != null && pageMeta.getEnhanced()) {
                    Image enhancedImage;
                    if (is instanceof FileInputStream) {
                        enhancedImage = decodePreEnhancedFileStream((FileInputStream) is);
                    } else {
                        enhancedImage = decodePreEnhancedNonFileStream(is);
                    }
                    mDecodingIndex.lazySet(GalleryPageView.INVALID_INDEX);
                    if (enhancedImage != null) {
                        notifyPreEnhancedPageSucceed(index, enhancedImage, pageMeta.getModelId(), pageMeta.getScale());
                    } else {
                        notifyPageFailed(index, GetText.getString(R.string.error_decoding_failed));
                    }
                } else {
                    Image image;
                    if (is instanceof FileInputStream) {
                        image = Image.Companion.decode((FileInputStream) is, false);
                    } else {
                        image = decodeNonFileStream(is);
                    }
                    mDecodingIndex.lazySet(GalleryPageView.INVALID_INDEX);
                    if (image != null) {
                        notifyPageSucceed(index, image);
                    } else {
                        notifyPageFailed(index, GetText.getString(R.string.error_decoding_failed));
                    }
                }
            } catch (IOException | OutOfMemoryError e) {
                mDecodingIndex.lazySet(GalleryPageView.INVALID_INDEX);
                notifyPageFailed(index, GetText.getString(R.string.error_reading_failed));
            } finally {
                IOUtils.closeQuietly(is);
            }
            mDecodingIndex.lazySet(GalleryPageView.INVALID_INDEX);
        }

        // Clear file list
        mFileList.set(null);

        Log.i(TAG, "ImageDecoder end");
    }

    @Nullable
    private static Image decodePreEnhancedFileStream(@NonNull FileInputStream fis) throws IOException {
        byte[] magic = new byte[8];
        int n = fis.read(magic);
        fis.getChannel().position(0L);
        if (n == 8 && NativeEhimgBridge.hasMagicHeader(magic)) {
            Bitmap ehBmp = NativeEhimgBridge.decodeFileStream(fis);
            if (ehBmp == null) {
                return null;
            }
            Image enhancedImage = Image.Companion.create(ehBmp);
            if (enhancedImage == null && !ehBmp.isRecycled()) {
                ehBmp.recycle();
            }
            return enhancedImage;
        }
        AnimatedStreamProbe probe = AnimatedImageDetector.inspectAnimatedStream(fis);
        if (probe != null && probe.getAnimatedOrVideo()) {
            return Image.Companion.decodeAnimatedPreScaled(fis);
        }
        fis.getChannel().position(0L);
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
        opts.inScaled = false;
        Bitmap bmp = BitmapFactory.decodeStream(fis, null, opts);
        if (bmp == null) {
            return null;
        }
        Image enhancedImage = Image.Companion.create(bmp);
        if (enhancedImage == null && !bmp.isRecycled()) {
            bmp.recycle();
        }
        return enhancedImage;
    }

    @Nullable
    private static Image decodePreEnhancedNonFileStream(@NonNull InputStream is) throws IOException {
        File tmp = File.createTempFile("eh_dir_enh_", ".tmp");
        try {
            try (FileOutputStream fos = new FileOutputStream(tmp)) {
                byte[] buf = new byte[32 * 1024];
                int read;
                while ((read = is.read(buf)) > 0) {
                    fos.write(buf, 0, read);
                }
            }
            try (FileInputStream fis = new FileInputStream(tmp)) {
                return decodePreEnhancedFileStream(fis);
            }
        } finally {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
        }
    }

    @Nullable
    private static Image decodeNonFileStream(@NonNull InputStream is) throws IOException {
        File tmp = File.createTempFile("eh_dir_page_", ".tmp");
        try {
            try (FileOutputStream fos = new FileOutputStream(tmp)) {
                byte[] buf = new byte[16 * 1024];
                int read;
                while ((read = is.read(buf)) > 0) {
                    fos.write(buf, 0, read);
                }
            }
            try (FileInputStream fis = new FileInputStream(tmp)) {
                return Image.Companion.decode(fis, false);
            }
        } finally {
            tmp.delete();
        }
    }

    private static FilenameFilter imageFilter =
        (dir, name) -> StringUtils.endsWith(name.toLowerCase(), SUPPORT_LOCAL_READER_EXTENSIONS);

    private static Comparator<UniFile> naturalComparator = new Comparator<UniFile>() {
        private NaturalComparator comparator = new NaturalComparator();
        @Override
        public int compare(UniFile o1, UniFile o2) {
            return comparator.compare(o1.getName(), o2.getName());
        }
    };
}
