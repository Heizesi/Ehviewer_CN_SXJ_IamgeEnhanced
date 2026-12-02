/*
 * Copyright 2019 Hippo Seven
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

import android.content.Context;
import android.graphics.drawable.BitmapDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Process;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import com.hippo.a7zip.ArchiveException;
import com.hippo.ehviewer.GetText;
import com.hippo.ehviewer.R;
import com.hippo.ehviewer.enhance.AnimatedImageDetector;
import com.hippo.lib.glgallery.GalleryPageView;
import com.hippo.lib.image.Image;
//import com.hippo.lib.image.Image1;
import com.hippo.unifile.UniFile;
import com.hippo.unifile.UniRandomAccessFile;
import com.hippo.util.IoThreadPoolExecutor;
import com.hippo.util.NaturalComparator;
import com.hippo.lib.yorozuya.IOUtils;
import com.hippo.lib.yorozuya.thread.PriorityThread;

import java.io.BufferedInputStream;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Collections;
import java.util.Comparator;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Stack;
import java.util.concurrent.atomic.AtomicInteger;

public class ArchiveGalleryProvider extends GalleryProvider2 {

  private static final AtomicInteger sIdGenerator = new AtomicInteger();

  private final UniFile file;

  private Thread archiveThread;
  private Thread decodeThread;

  private volatile int size = STATE_WAIT;
  private String error;

  private final Stack<Integer> requests = new Stack<>();
  private final AtomicInteger extractingIndex = new AtomicInteger(GalleryPageView.INVALID_INDEX);
  private final LinkedHashMap<Integer, InputStream> streams = new LinkedHashMap<>();
  private final AtomicInteger decodingIndex = new AtomicInteger(GalleryPageView.INVALID_INDEX);
  private final Object mPreEnhanceArchiveLock = new Object();
  @Nullable
  private UniRandomAccessFile mPreEnhanceUraf;
  @Nullable
  private A7ZipArchive mPreEnhanceArchive;
  @Nullable
  private List<A7ZipArchive.A7ZipArchiveEntry> mPreEnhanceEntries;

  public ArchiveGalleryProvider(Context context, Uri uri) {
    file = UniFile.fromUri(context, uri);
  }

  @Override
  public void start() {
    super.start();

    int id = sIdGenerator.incrementAndGet();

    archiveThread = new PriorityThread(
        new ArchiveTask(), "ArchiveTask" + '-' + id, Process.THREAD_PRIORITY_BACKGROUND);
    archiveThread.start();

    decodeThread = new PriorityThread(
        new DecodeTask(), "DecodeTask" + '-' + id, Process.THREAD_PRIORITY_BACKGROUND);
    decodeThread.start();
  }

  @Override
  public void stop() {
    super.stop();

    if (archiveThread != null) {
      archiveThread.interrupt();
      archiveThread = null;
    }
    if (decodeThread != null) {
      decodeThread.interrupt();
      decodeThread = null;
    }
    IoThreadPoolExecutor.Companion.getInstance().execute(this::closePreEnhanceArchive);
  }

  private static void closeUrafQuietly(@Nullable UniRandomAccessFile uraf) {
    if (uraf != null) {
      try {
        uraf.close();
      } catch (IOException ignored) {
      }
    }
  }

  private void closePreEnhanceArchive() {
    synchronized (mPreEnhanceArchiveLock) {
      mPreEnhanceEntries = null;
      IOUtils.closeQuietly(mPreEnhanceArchive);
      mPreEnhanceArchive = null;
      closeUrafQuietly(mPreEnhanceUraf);
      mPreEnhanceUraf = null;
    }
  }

  @Nullable
  @Override
  protected String getGalleryCacheKey() {
    return file != null ? "archive:" + file.getUri().toString() : null;
  }

  @Override
  protected boolean isPageAvailableOnDisk(int index) {
    int currentSize = size;
    return currentSize > 0 && index >= 0 && index < currentSize;
  }

  @Nullable
  @Override
  protected byte[] readPageBytesFromDiskForPreEnhance(int index, int maxBytes) {
    if (file == null || isStopped() || index < 0) {
      return null;
    }
    synchronized (mPreEnhanceArchiveLock) {
      if (isStopped()) {
        return null;
      }
      if (mPreEnhanceArchive == null || mPreEnhanceEntries == null) {
        UniRandomAccessFile uraf = null;
        A7ZipArchive archive = null;
        try {
          uraf = file.createRandomAccessFile("r");
          if (uraf == null) {
            return null;
          }
          archive = A7ZipArchive.create(uraf);
          List<A7ZipArchive.A7ZipArchiveEntry> entries = archive.getArchiveEntries();
          Collections.sort(entries, naturalComparator);
          mPreEnhanceUraf = uraf;
          mPreEnhanceArchive = archive;
          mPreEnhanceEntries = entries;
        } catch (Throwable e) {
          IOUtils.closeQuietly(archive);
          closeUrafQuietly(uraf);
          return null;
        }
      }

      if (mPreEnhanceEntries == null || index >= mPreEnhanceEntries.size()) {
        return null;
      }
      BoundedByteArrayOutputStream boundedOut = new BoundedByteArrayOutputStream(maxBytes);
      try {
        mPreEnhanceEntries.get(index).extract(boundedOut);
        if (boundedOut.exceeded) {
          return EXCEEDED_MAX_SOURCE_BYTES;
        }
        return boundedOut.toByteArray();
      } catch (ArchiveException e) {
        if (boundedOut.exceeded) {
          return EXCEEDED_MAX_SOURCE_BYTES;
        }
        return null;
      }
    }
  }

  @Override
  public int size() {
    return size;
  }

  @Override
  protected void onRequest(int index) {
    boolean inDecodeTask;
    synchronized (streams) {
      inDecodeTask = streams.keySet().contains(index) || index == decodingIndex.get();
    }

    synchronized (requests) {
      boolean inArchiveTask = requests.contains(index) || index == extractingIndex.get();
      if (!inArchiveTask && !inDecodeTask) {
        requests.add(index);
        requests.notify();
      }
    }
    notifyPageWait(index);
  }

  @Override
  protected void onForceRequest(int index) {
    onRequest(index);
  }

  @Override
  protected void onCancelRequest(int index) {
    synchronized (requests) {
      requests.remove(Integer.valueOf(index));
    }
  }

  @Override
  public String getError() {
    return error;
  }

  @NonNull
  @Override
  public String getImageFilename(int index) {
    // TODO
    return Integer.toString(index);
  }

  @Override
  public boolean save(int index, @NonNull UniFile file) {
    // TODO
    return false;
  }

  @Nullable
  @Override
  public UniFile save(int index, @NonNull UniFile dir, @NonNull String filename) {
    // TODO
    return null;
  }

  private class ArchiveTask implements Runnable {
    @Override
    public void run() {
      UniRandomAccessFile uraf = null;
      if (file != null) {
        try {
          uraf = file.createRandomAccessFile("r");
        } catch (IOException e) {
          e.printStackTrace();
        }
      }
      if (uraf == null) {
        size = STATE_ERROR;
        error = GetText.getString(R.string.error_reading_failed);
        notifyDataChanged();
        return;
      }

      A7ZipArchive archive = null;
      try {
        archive = A7ZipArchive.create(uraf);
      } catch (ArchiveException e) {
        e.printStackTrace();
      }
      if (archive == null) {
        size = STATE_ERROR;
        error = GetText.getString(R.string.error_invalid_archive);
        notifyDataChanged();
        return;
      }

      List<A7ZipArchive.A7ZipArchiveEntry> entries = archive.getArchiveEntries();
      Collections.sort(entries, naturalComparator);

      // Update size and notify changed
      size = entries.size();
      notifyDataChanged();
      onGalleryDataReady();

      while (!Thread.currentThread().isInterrupted()) {
        int index;
        synchronized (requests) {
          if (requests.isEmpty()) {
            try {
              requests.wait();
            } catch (InterruptedException e) {
              // Interrupted
              break;
            }
            continue;
          }
          index = requests.pop();
          extractingIndex.lazySet(index);
        }

        // Check index valid
        if (index < 0 || index >= entries.size()) {
          extractingIndex.lazySet(GalleryPageView.INVALID_INDEX);
          notifyPageFailed(index, GetText.getString(R.string.error_out_of_range));
          continue;
        }

        Pipe pipe = new Pipe(4 * 1024);

        synchronized (streams) {
          if (streams.get(index) != null) {
            continue;
          }
          streams.put(index, pipe.inputStream);
          streams.notify();
        }

        try {
          entries.get(index).extract(pipe.outputStream);
        } catch (ArchiveException e) {
          e.printStackTrace();
        } finally {
          extractingIndex.lazySet(GalleryPageView.INVALID_INDEX);
        }
      }
    }
  }

  private class DecodeTask implements Runnable {
    @Override
    public void run() {
      while (!Thread.currentThread().isInterrupted()) {
        int index;
        InputStream stream;
        synchronized (streams) {
          if (streams.isEmpty()) {
            try {
              streams.wait();
            } catch (InterruptedException e) {
              // Interrupted
              break;
            }
            continue;
          }

          Iterator<Map.Entry<Integer, InputStream>> iterator = streams.entrySet().iterator();
          Map.Entry<Integer, InputStream> entry = iterator.next();
          iterator.remove();
          index = entry.getKey();
          try{
            stream = entry.getValue();
          } catch (ClassCastException e) {
            notifyPageFailed(index, GetText.getString(R.string.error_decoding_failed));
            decodingIndex.lazySet(index);
            return;
          }
          decodingIndex.lazySet(index);
        }

        try {
          Image image = null;
          if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            BufferedInputStream bis = new BufferedInputStream(stream, 16 * 1024);
            try {
              bis.mark(32);
              byte[] hdr = new byte[12];
              int filled = 0;
              while (filled < hdr.length) {
                int r = bis.read(hdr, filled, hdr.length - filled);
                if (r < 0) {
                  break;
                }
                filled += r;
              }
              bis.reset();

              boolean maybeGifOrWebp = filled >= 4 && (
                  (hdr[0] == 'G' && hdr[1] == 'I' && hdr[2] == 'F' && hdr[3] == '8')
                      || (filled >= 12
                          && hdr[0] == 'R' && hdr[1] == 'I' && hdr[2] == 'F' && hdr[3] == 'F'
                          && hdr[8] == 'W' && hdr[9] == 'E' && hdr[10] == 'B' && hdr[11] == 'P')
              );
              if (maybeGifOrWebp) {
                byte[] entryBytes = readStreamAll(bis);
                if (AnimatedImageDetector.isAnimatedGifOrWebp(entryBytes)) {
                  image = Image.decodeAnimatedSourceBytes(entryBytes);
                }
                if (image == null) {
                  image = Image.decode(
                      BitmapDrawable.createFromStream(new ByteArrayInputStream(entryBytes), null),
                      false
                  );
                }
              } else {
                image = Image.decode(BitmapDrawable.createFromStream(bis, null), false);
              }
            } catch (IOException ignored) {
            } finally {
              IOUtils.closeQuietly(bis);
            }
          } else {
            image = Image.decode(BitmapDrawable.createFromStream(stream, null), false);
          }
          if (image != null) {
            notifyPageSucceed(index, image);
          } else {
            notifyPageFailed(index, GetText.getString(R.string.error_decoding_failed));
          }
        } finally {
          decodingIndex.lazySet(GalleryPageView.INVALID_INDEX);
        }
      }
    }
  }

  private static Comparator<A7ZipArchive.A7ZipArchiveEntry> naturalComparator = new Comparator<A7ZipArchive.A7ZipArchiveEntry>() {
    private NaturalComparator comparator = new NaturalComparator();
    @Override
    public int compare(A7ZipArchive.A7ZipArchiveEntry o1, A7ZipArchive.A7ZipArchiveEntry o2) {
      return comparator.compare(o1.getPath(), o2.getPath());
    }
  };

  private static byte[] readStreamAll(@NonNull InputStream is) throws IOException {
    ByteArrayOutputStream baos = new ByteArrayOutputStream(32 * 1024);
    byte[] buffer = new byte[8192];
    int read;
    while ((read = is.read(buffer)) != -1) {
      baos.write(buffer, 0, read);
    }
    return baos.toByteArray();
  }

  private static final class BoundedByteArrayOutputStream extends OutputStream {

    private final int maxBytes;
    private final ByteArrayOutputStream delegate = new ByteArrayOutputStream(32 * 1024);
    private int count = 0;
    private boolean exceeded = false;

    BoundedByteArrayOutputStream(int maxBytes) {
      this.maxBytes = maxBytes;
    }

    @Override
    public void write(int b) throws IOException {
      if (count + 1 > maxBytes) {
        exceeded = true;
        throw new IOException("Max bytes exceeded");
      }
      delegate.write(b);
      count++;
    }

    @Override
    public void write(@NonNull byte[] b, int off, int len) throws IOException {
      if (len <= 0) {
        return;
      }
      if (count + len > maxBytes) {
        exceeded = true;
        throw new IOException("Max bytes exceeded");
      }
      delegate.write(b, off, len);
      count += len;
    }

    byte[] toByteArray() {
      return delegate.toByteArray();
    }
  }
}
