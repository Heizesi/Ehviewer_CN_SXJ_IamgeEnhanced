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

import android.content.Intent
import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.net.Uri
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.recyclerview.widget.RecyclerView
import androidx.recyclerview.widget.StaggeredGridLayoutManager
import com.hippo.android.resource.AttrResources
import com.hippo.easyrecyclerview.EasyRecyclerView
import com.hippo.easyrecyclerview.FastScroller
import com.hippo.easyrecyclerview.HandlerDrawable
import com.hippo.easyrecyclerview.MarginItemDecoration
import com.hippo.ehviewer.R
import com.hippo.ehviewer.Settings
import com.hippo.ehviewer.enhance.offline.OfflineEnhanceManager
import com.hippo.ehviewer.enhance.offline.OfflineEnhanceRecord
import com.hippo.ehviewer.enhance.offline.OfflineEnhanceStatus
import com.hippo.ehviewer.ui.GalleryActivity
import com.hippo.ehviewer.ui.scene.ToolbarScene
import com.hippo.lib.yorozuya.SimpleHandler
import com.hippo.lib.yorozuya.ViewUtils
import com.hippo.ripple.Ripple
import com.hippo.util.DrawableManager
import com.hippo.util.IoThreadPoolExecutor
import com.hippo.view.ViewTransition
import com.hippo.widget.recyclerview.AutoStaggeredGridLayoutManager

/**
 * Enhanced Zone ("超分区") displaying offline super-resolved galleries and live batch progress.
 */
class OfflineEnhanceScene : ToolbarScene(),
    EasyRecyclerView.OnItemClickListener,
    EasyRecyclerView.OnItemLongClickListener,
    OfflineEnhanceManager.Listener,
    OfflineEnhanceAdapter.ActionListener {

    private var recyclerView: EasyRecyclerView? = null
    private var viewTransition: ViewTransition? = null
    private var adapter: OfflineEnhanceAdapter? = null
    private var offlineManager: OfflineEnhanceManager? = null

    override fun getNavCheckedItem(): Int = R.id.nav_enhanced

    override fun onCreateView3(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?,
    ): View? {
        val view = inflater.inflate(R.layout.scene_offline_enhance, container, false)
        val context = ehContext ?: return view
        val resources = context.resources

        val content = ViewUtils.`$$`(view, R.id.content)
        val rv = ViewUtils.`$$`(content, R.id.recycler_view) as EasyRecyclerView
        val fastScroller = ViewUtils.`$$`(content, R.id.fast_scroller) as FastScroller
        val tip = ViewUtils.`$$`(view, R.id.tip) as TextView

        DrawableManager.getVectorDrawable(context, R.drawable.v_enhance_sr_black_x24)?.let { d ->
            d.setBounds(0, 0, d.intrinsicWidth, d.intrinsicHeight)
            tip.setCompoundDrawables(null, d, null, null)
        }

        val adp = OfflineEnhanceAdapter(context, this)
        adapter = adp
        rv.adapter = adp

        val layoutManager = AutoStaggeredGridLayoutManager(0, StaggeredGridLayoutManager.VERTICAL)
        layoutManager.setColumnSize(resources.getDimensionPixelOffset(Settings.getDetailSizeResId()))
        layoutManager.setStrategy(AutoStaggeredGridLayoutManager.STRATEGY_MIN_SIZE)
        rv.layoutManager = layoutManager
        rv.selector = Ripple.generateRippleDrawable(
            context,
            !AttrResources.getAttrBoolean(context, androidx.appcompat.R.attr.isLightTheme),
            ColorDrawable(Color.TRANSPARENT),
        )
        rv.setDrawSelectorOnTop(true)
        rv.clipToPadding = false
        rv.setOnItemClickListener(this)
        rv.setOnItemLongClickListener(this)

        val interval = resources.getDimensionPixelOffset(R.dimen.gallery_list_interval)
        val paddingH = resources.getDimensionPixelOffset(R.dimen.gallery_list_margin_h)
        val paddingV = resources.getDimensionPixelOffset(R.dimen.gallery_list_margin_v)
        val decoration = MarginItemDecoration(interval, paddingH, paddingV, paddingH, paddingV)
        rv.addItemDecoration(decoration)
        decoration.applyPaddings(rv)

        fastScroller.attachToRecyclerView(rv)
        val handlerDrawable = HandlerDrawable()
        handlerDrawable.setColor(AttrResources.getAttrColor(context, R.attr.widgetColorThemeAccent))
        fastScroller.setHandlerDrawable(handlerDrawable)

        recyclerView = rv
        viewTransition = ViewTransition(content, tip)
        offlineManager = OfflineEnhanceManager.getInstance(context)
        return view
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        setNavigationIcon(R.drawable.v_arrow_left_dark_x24)
        offlineManager?.let { mgr ->
            mgr.addListener(this)
            applyRecords(mgr.getAllRecords())
        }
    }

    override fun onDestroyView() {
        offlineManager?.removeListener(this)
        recyclerView?.stopScroll()
        recyclerView = null
        viewTransition = null
        adapter = null
        super.onDestroyView()
    }

    override fun onNavigationClick(view: View?) {
        onBackPressed()
    }

    override fun onRecordsChanged(records: List<OfflineEnhanceRecord>) {
        applyRecords(records)
    }

    private fun applyRecords(records: List<OfflineEnhanceRecord>) {
        adapter?.submitList(records)
        if (records.isEmpty()) {
            setTitle(R.string.enhanced_zone)
            viewTransition?.showView(1)
        } else {
            setTitle("${getString(R.string.enhanced_zone)} (${records.size})")
            viewTransition?.showView(0)
        }
    }

    override fun onItemClick(
        parent: EasyRecyclerView?,
        view: View?,
        position: Int,
        id: Long,
    ): Boolean {
        val rec = adapter?.getItem(position) ?: return false
        if (rec.status == OfflineEnhanceStatus.COMPLETED && rec.outputDirUri.isNotBlank()) {
            onReadRecord(rec)
        } else {
            showRecordMenu(rec)
        }
        return true
    }

    override fun onItemLongClick(
        parent: EasyRecyclerView?,
        view: View?,
        position: Int,
        id: Long,
    ): Boolean {
        val rec = adapter?.getItem(position) ?: return false
        showRecordMenu(rec)
        return true
    }

    override fun onReadRecord(record: OfflineEnhanceRecord) {
        val activity = activity2 ?: return
        if (record.outputDirUri.isBlank()) {
            Toast.makeText(activity, R.string.error_not_folder_path, Toast.LENGTH_SHORT).show()
            return
        }
        val intent = Intent(activity, GalleryActivity::class.java).apply {
            action = GalleryActivity.ACTION_DIR
            data = Uri.parse(record.outputDirUri)
        }
        startActivity(intent)
    }

    override fun onCancelRecord(record: OfflineEnhanceRecord) {
        offlineManager?.cancelTask(record.gid)
    }

    override fun onRetryRecord(record: OfflineEnhanceRecord) {
        val ctx = ehContext ?: return
        offlineManager?.retryRecord(ctx, record.gid)
    }

    private fun showRecordMenu(record: OfflineEnhanceRecord) {
        val context = ehContext ?: return
        val labels = ArrayList<String>(4)
        val actions = ArrayList<Runnable>(4)

        if (record.status == OfflineEnhanceStatus.COMPLETED && record.outputDirUri.isNotBlank()) {
            labels.add(getString(R.string.offline_enhance_read))
            actions.add(Runnable { onReadRecord(record) })
        }
        if (record.status == OfflineEnhanceStatus.QUEUED || record.status == OfflineEnhanceStatus.RUNNING) {
            labels.add(getString(R.string.offline_enhance_cancel_task))
            actions.add(Runnable { onCancelRecord(record) })
        } else {
            labels.add(getString(R.string.offline_enhance_retry))
            actions.add(Runnable { onRetryRecord(record) })
        }
        labels.add(getString(R.string.offline_enhance_delete_title))
        actions.add(Runnable { confirmDelete(record) })

        AlertDialog.Builder(context)
            .setTitle(record.suitableTitle().ifBlank { "Gallery ${record.gid}" })
            .setItems(labels.toTypedArray()) { _, which ->
                actions.getOrNull(which)?.run()
            }
            .show()
    }

    private fun confirmDelete(record: OfflineEnhanceRecord) {
        val context = ehContext ?: return
        AlertDialog.Builder(context)
            .setTitle(R.string.offline_enhance_delete_title)
            .setMessage(getString(R.string.offline_enhance_delete_confirm, record.suitableTitle()))
            .setPositiveButton(android.R.string.ok) { _, _ ->
                val appCtx = context.applicationContext
                IoThreadPoolExecutor.instance.execute {
                    val deleted = offlineManager?.deleteRecordAndArtifacts(appCtx, record.gid) == true
                    SimpleHandler.getInstance().post {
                        ehContext?.let { uiCtx ->
                            if (deleted) {
                                Toast.makeText(uiCtx, R.string.offline_enhance_deleted, Toast.LENGTH_SHORT).show()
                            }
                        }
                    }
                }
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }
}
