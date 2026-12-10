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

package com.hippo.ehviewer.ui.scene.enhance

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.drawable.BitmapDrawable
import android.net.Uri
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ProgressBar
import android.widget.TextView
import androidx.collection.LruCache
import androidx.core.view.ViewCompat
import androidx.recyclerview.widget.RecyclerView
import com.hippo.android.resource.AttrResources
import com.hippo.ehviewer.R
import com.hippo.ehviewer.client.EhCacheKeyFactory
import com.hippo.ehviewer.client.EhUtils
import com.hippo.ehviewer.enhance.EnhanceConfig
import com.hippo.ehviewer.enhance.ImageEnhanceManager
import com.hippo.ehviewer.enhance.offline.OfflineEnhanceRecord
import com.hippo.ehviewer.enhance.offline.OfflineEnhanceStatus
import com.hippo.ehviewer.ui.scene.TransitionNameFactory
import com.hippo.ehviewer.widget.SimpleRatingView
import com.hippo.lib.yorozuya.SimpleHandler
import com.hippo.lib.yorozuya.ViewUtils
import com.hippo.ripple.Ripple
import com.hippo.unifile.UniFile
import com.hippo.util.IoThreadPoolExecutor
import com.hippo.widget.LoadImageView

class OfflineEnhanceAdapter(
    private val context: Context,
    private val actionListener: ActionListener,
    private val isInChoiceMode: () -> Boolean = { false },
) : RecyclerView.Adapter<OfflineEnhanceAdapter.Holder>() {

    interface ActionListener {
        fun onReadRecord(record: OfflineEnhanceRecord)
        fun onPauseRecord(record: OfflineEnhanceRecord)
        fun onResumeRecord(record: OfflineEnhanceRecord)
    }

    private val inflater: LayoutInflater = LayoutInflater.from(context)
    private val thumbWidth: Int
    private val thumbHeight: Int
    private val thumbCache = object : LruCache<Long, Bitmap>(THUMB_CACHE_MAX_BYTES) {
        override fun sizeOf(key: Long, value: Bitmap): Int {
            if (value.isRecycled) return 1
            val bytes = try {
                value.allocationByteCount
            } catch (_: Throwable) {
                value.width * value.height * 4
            }
            return bytes.coerceAtLeast(1)
        }
    }
    private val pendingThumbGids = HashSet<Long>()
    private val items = ArrayList<OfflineEnhanceRecord>()

    init {
        setHasStableIds(true)
        val calculator = inflater.inflate(R.layout.item_gallery_list_thumb_height, null)
        ViewUtils.measureView(calculator, 1024, ViewGroup.LayoutParams.WRAP_CONTENT)
        thumbHeight = calculator.measuredHeight.coerceAtLeast(180)
        thumbWidth = (thumbHeight * 2) / 3
    }

    @SuppressLint("NotifyDataSetChanged")
    fun submitList(newItems: List<OfflineEnhanceRecord>) {
        items.clear()
        items.addAll(newItems)
        notifyDataSetChanged()
    }

    fun releaseCache() {
        pendingThumbGids.clear()
        thumbCache.evictAll()
    }

    fun getItem(position: Int): OfflineEnhanceRecord? = items.getOrNull(position)

    override fun getItemId(position: Int): Long = items.getOrNull(position)?.gid ?: RecyclerView.NO_ID

    override fun getItemCount(): Int = items.size

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): Holder {
        val view = inflater.inflate(R.layout.item_download, parent, false)
        val holder = Holder(view)
        val lp = holder.thumb.layoutParams
        lp.width = thumbWidth
        lp.height = thumbHeight
        holder.thumb.layoutParams = lp
        return holder
    }

    override fun onBindViewHolder(holder: Holder, position: Int) {
        val rec = items.getOrNull(position) ?: return
        holder.title.text = rec.suitableTitle().ifBlank { "Gallery ${rec.gid}" }
        holder.uploader.text = rec.uploader
        holder.rating.rating = if (rec.rating > 0f) rec.rating else 5.0f

        val catText = EhUtils.getCategory(rec.category) ?: ""
        val catColor = EhUtils.getCategoryColor(rec.category)
        holder.category.text = catText
        holder.category.setBackgroundColor(catColor)

        val enhanceManager = ImageEnhanceManager.getInstance(context)
        val staticModelName = enhanceManager.resolveModelFamilyName(rec.staticModelId)
        val scaleBadge = formatScaleLabel(rec.scaleMode)
        holder.readProgress.text = "$scaleBadge · $staticModelName"

        bindThumb(holder.thumb, rec)
        ViewCompat.setTransitionName(holder.thumb, TransitionNameFactory.getThumbTransitionName(rec.gid))

        holder.speed.visibility = View.GONE
        when (rec.status) {
            OfflineEnhanceStatus.QUEUED,
            OfflineEnhanceStatus.RUNNING -> {
                holder.uploader.visibility = View.GONE
                holder.rating.visibility = View.GONE
                holder.category.visibility = View.GONE
                holder.readProgress.visibility = View.GONE
                holder.state.visibility = View.GONE
                holder.progressBar.visibility = View.VISIBLE
                holder.percent.visibility = View.VISIBLE
                val total = rec.totalPages.coerceAtLeast(0)
                val done = rec.completedPages.coerceIn(0, maxOf(1, total))
                if (total > 0) {
                    holder.progressBar.isIndeterminate = false
                    holder.progressBar.max = total
                    holder.progressBar.progress = done
                    holder.percent.text = if (rec.status == OfflineEnhanceStatus.RUNNING) {
                        context.getString(R.string.offline_enhance_status_running, done, total)
                    } else if (done > 0) {
                        "${context.getString(R.string.offline_enhance_status_queued)} ($done/$total)"
                    } else {
                        context.getString(R.string.offline_enhance_status_queued)
                    }
                } else {
                    holder.progressBar.isIndeterminate = true
                    holder.percent.text = context.getString(R.string.offline_enhance_status_queued)
                }
                holder.start.visibility = View.GONE
                holder.stop.visibility = View.VISIBLE
            }

            OfflineEnhanceStatus.COMPLETED -> {
                showDetailFields(holder)
                holder.state.text = context.getString(
                    R.string.offline_enhance_status_completed,
                    "$scaleBadge · $staticModelName",
                )
                holder.start.visibility = View.VISIBLE
                holder.stop.visibility = View.GONE
            }

            OfflineEnhanceStatus.FAILED -> {
                showDetailFields(holder)
                holder.state.text = context.getString(
                    R.string.offline_enhance_status_failed,
                    rec.errorMessage.ifBlank { "Error" },
                )
                holder.start.visibility = View.VISIBLE
                holder.stop.visibility = View.GONE
            }

            OfflineEnhanceStatus.PAUSED -> {
                showDetailFields(holder)
                val total = rec.totalPages.coerceAtLeast(0)
                val done = rec.completedPages.coerceIn(0, maxOf(1, total))
                holder.state.text = if (total > 0) {
                    context.getString(R.string.offline_enhance_status_paused_progress, done, total)
                } else {
                    context.getString(R.string.offline_enhance_status_paused)
                }
                holder.start.visibility = View.VISIBLE
                holder.stop.visibility = View.GONE
            }
        }
    }

    private fun showDetailFields(holder: Holder) {
        holder.uploader.visibility = View.VISIBLE
        holder.rating.visibility = View.VISIBLE
        holder.category.visibility = View.VISIBLE
        holder.readProgress.visibility = View.VISIBLE
        holder.state.visibility = View.VISIBLE
        holder.progressBar.visibility = View.GONE
        holder.percent.visibility = View.GONE
    }

    private fun bindThumb(thumbView: LoadImageView, rec: OfflineEnhanceRecord) {
        val cached = thumbCache.get(rec.gid)
        if (cached != null && !cached.isRecycled) {
            thumbView.setTag(R.id.thumb, rec.gid)
            thumbView.load(BitmapDrawable(context.resources, cached))
            return
        }

        if (rec.outputDirUri.isNotBlank()) {
            thumbView.setTag(R.id.thumb, rec.gid)
            if (!pendingThumbGids.add(rec.gid)) {
                return
            }
            val gid = rec.gid
            val dirUri = rec.outputDirUri
            val fallbackUrl = rec.thumb
            IoThreadPoolExecutor.instance.execute {
                val bmp = decodeLocalThumb(dirUri)
                SimpleHandler.getInstance().post {
                    pendingThumbGids.remove(gid)
                    if (bmp != null && !bmp.isRecycled) {
                        thumbCache.put(gid, bmp)
                        if (gid == thumbView.getTag(R.id.thumb)) {
                            thumbView.load(BitmapDrawable(context.resources, bmp))
                        }
                    } else if (fallbackUrl.startsWith("http") && gid == thumbView.getTag(R.id.thumb)) {
                        val key = EhCacheKeyFactory.getThumbKey(gid)
                        thumbView.load(key, fallbackUrl)
                    }
                }
            }
        } else if (rec.thumb.startsWith("http")) {
            thumbView.setTag(R.id.thumb, null)
            thumbView.load(EhCacheKeyFactory.getThumbKey(rec.gid), rec.thumb)
        } else {
            thumbView.setTag(R.id.thumb, null)
            thumbView.setImageResource(R.drawable.v_enhance_sr_black_x24)
        }
    }

    private fun decodeLocalThumb(dirUri: String): Bitmap? {
        return try {
            val dir = UniFile.fromUri(context, Uri.parse(dirUri)) ?: return null
            val thumbFile = dir.findFile(".thumb") ?: return null
            thumbFile.openInputStream().use { stream ->
                BitmapFactory.decodeStream(stream)
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun formatScaleLabel(scaleMode: String): String {
        return when (EnhanceConfig.normalizeScaleMode(scaleMode)) {
            EnhanceConfig.SCALE_MODE_2X -> "2×"
            EnhanceConfig.SCALE_MODE_3X -> "3×"
            EnhanceConfig.SCALE_MODE_4X -> "4×"
            else -> "Auto"
        }
    }

    inner class Holder(itemView: View) : RecyclerView.ViewHolder(itemView), View.OnClickListener {
        val thumb: LoadImageView = itemView.findViewById(R.id.thumb)
        val title: TextView = itemView.findViewById(R.id.title)
        val uploader: TextView = itemView.findViewById(R.id.uploader)
        val rating: SimpleRatingView = itemView.findViewById(R.id.rating)
        val category: TextView = itemView.findViewById(R.id.category)
        val readProgress: TextView = itemView.findViewById(R.id.read_progress)
        val start: View = itemView.findViewById(R.id.start)
        val stop: View = itemView.findViewById(R.id.stop)
        val state: TextView = itemView.findViewById(R.id.state)
        val progressBar: ProgressBar = itemView.findViewById(R.id.progress_bar)
        val percent: TextView = itemView.findViewById(R.id.percent)
        val speed: TextView = itemView.findViewById(R.id.speed)

        init {
            start.setOnClickListener(this)
            stop.setOnClickListener(this)
            val isDark = !AttrResources.getAttrBoolean(context, androidx.appcompat.R.attr.isLightTheme)
            Ripple.addRipple(start, isDark)
            Ripple.addRipple(stop, isDark)
        }

        override fun onClick(v: View?) {
            if (isInChoiceMode()) return
            val pos = bindingAdapterPosition
            val rec = items.getOrNull(pos) ?: return
            if (v === stop) {
                actionListener.onPauseRecord(rec)
            } else if (v === start) {
                if (rec.status == OfflineEnhanceStatus.COMPLETED) {
                    actionListener.onReadRecord(rec)
                } else {
                    actionListener.onResumeRecord(rec)
                }
            }
        }
    }

    companion object {
        private const val THUMB_CACHE_MAX_BYTES = 8 * 1024 * 1024
    }
}
