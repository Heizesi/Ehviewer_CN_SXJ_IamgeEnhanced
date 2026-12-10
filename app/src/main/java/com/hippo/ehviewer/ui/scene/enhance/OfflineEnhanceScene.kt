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
import android.content.Intent
import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.LayoutInflater
import android.view.MenuItem
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.core.util.size
import androidx.recyclerview.widget.StaggeredGridLayoutManager
import com.google.android.material.floatingactionbutton.FloatingActionButton
import com.hippo.android.resource.AttrResources
import com.hippo.drawable.AddDeleteDrawable
import com.hippo.drawerlayout.DrawerLayout
import com.hippo.easyrecyclerview.EasyRecyclerView
import com.hippo.easyrecyclerview.FastScroller
import com.hippo.easyrecyclerview.HandlerDrawable
import com.hippo.easyrecyclerview.MarginItemDecoration
import com.hippo.ehviewer.R
import com.hippo.ehviewer.Settings
import com.hippo.ehviewer.enhance.offline.OfflineEnhanceManager
import com.hippo.ehviewer.enhance.offline.OfflineEnhanceRecord
import com.hippo.ehviewer.gallery.DirGalleryProvider
import com.hippo.ehviewer.gallery.GalleryProvider2
import com.hippo.ehviewer.ui.GalleryActivity
import com.hippo.ehviewer.ui.scene.ToolbarScene
import com.hippo.ehviewer.widget.MyEasyRecyclerView
import com.hippo.lib.yorozuya.SimpleHandler
import com.hippo.lib.yorozuya.ViewUtils
import com.hippo.ripple.Ripple
import com.hippo.unifile.UniFile
import com.hippo.util.DrawableManager
import com.hippo.util.IoThreadPoolExecutor
import com.hippo.view.ViewTransition
import com.hippo.widget.FabLayout
import com.hippo.widget.recyclerview.AutoStaggeredGridLayoutManager
import java.util.Locale

/**
 * Enhanced Zone ("超分区") displaying offline super-resolved galleries with
 * downloads-style pause/resume controls and long-press multi-select batch actions.
 */
class OfflineEnhanceScene : ToolbarScene(),
    EasyRecyclerView.OnItemClickListener,
    EasyRecyclerView.OnItemLongClickListener,
    FabLayout.OnClickFabListener,
    FabLayout.OnExpandListener,
    EasyRecyclerView.CustomChoiceListener,
    OfflineEnhanceManager.Listener,
    OfflineEnhanceAdapter.ActionListener {

    private var recyclerView: MyEasyRecyclerView? = null
    private var viewTransition: ViewTransition? = null
    private var fabLayout: FabLayout? = null
    private var actionFabDrawable: AddDeleteDrawable? = null
    private var adapter: OfflineEnhanceAdapter? = null
    private var offlineManager: OfflineEnhanceManager? = null

    override fun getNavCheckedItem(): Int = R.id.nav_enhanced

    override fun getMenuResId(): Int = R.menu.scene_offline_enhance

    @SuppressLint("RtlHardcoded")
    override fun onCreateView3(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?,
    ): View? {
        val view = inflater.inflate(R.layout.scene_offline_enhance, container, false)
        val context = ehContext ?: return view
        val resources = context.resources

        val content = ViewUtils.`$$`(view, R.id.content)
        val rv = ViewUtils.`$$`(content, R.id.recycler_view) as MyEasyRecyclerView
        val fastScroller = ViewUtils.`$$`(content, R.id.fast_scroller) as FastScroller
        val fl = ViewUtils.`$$`(view, R.id.fab_layout) as FabLayout
        val tip = ViewUtils.`$$`(view, R.id.tip) as TextView

        DrawableManager.getVectorDrawable(context, R.drawable.v_enhance_sr_black_x24)?.let { d ->
            d.setBounds(0, 0, d.intrinsicWidth, d.intrinsicHeight)
            tip.setCompoundDrawables(null, d, null, null)
        }

        val adp = OfflineEnhanceAdapter(
            context = context,
            actionListener = this,
            isInChoiceMode = { recyclerView?.isInCustomChoice == true },
        )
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
        rv.setChoiceMode(EasyRecyclerView.CHOICE_MODE_MULTIPLE_CUSTOM)
        rv.setCustomCheckedListener(this)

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

        fl.setExpanded(false, true)
        fl.setHidePrimaryFab(false)
        fl.setAutoCancel(false)
        fl.setOnClickFabListener(this)
        fl.setOnExpandListener(this)
        @Suppress("DEPRECATION")
        val fabDrawable = AddDeleteDrawable(context, resources.getColor(R.color.primary_drawable_dark, null))
        actionFabDrawable = fabDrawable
        fl.primaryFab?.setImageDrawable(fabDrawable)
        addAboveSnackView(fl)

        recyclerView = rv
        fabLayout = fl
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
        if (recyclerView?.isInCustomChoice == true) {
            recyclerView?.outOfCustomChoiceMode()
        }
        recyclerView?.stopScroll()
        recyclerView?.adapter = null
        adapter?.releaseCache()
        fabLayout?.let { removeAboveSnackView(it) }
        recyclerView = null
        fabLayout = null
        actionFabDrawable = null
        viewTransition = null
        adapter = null
        super.onDestroyView()
    }

    override fun onNavigationClick(view: View?) {
        onBackPressed()
    }

    override fun onBackPressed() {
        val rv = recyclerView
        if (rv != null && rv.isInCustomChoice) {
            rv.outOfCustomChoiceMode()
        } else {
            super.onBackPressed()
        }
    }

    override fun onMenuItemClick(item: MenuItem): Boolean {
        val rv = recyclerView ?: return false
        if (rv.isInCustomChoice) {
            return false
        }
        return when (item.itemId) {
            R.id.action_start_all -> {
                ehContext?.let { ctx -> offlineManager?.resumeAll(ctx) }
                true
            }

            R.id.action_stop_all -> {
                offlineManager?.pauseAll()
                true
            }

            else -> false
        }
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
        val rv = recyclerView ?: return false
        if (rv.isInCustomChoice) {
            rv.toggleItemChecked(position)
            return true
        }
        val rec = adapter?.getItem(position) ?: return false
        onReadRecord(rec)
        return true
    }

    override fun onItemLongClick(
        parent: EasyRecyclerView?,
        view: View?,
        position: Int,
        id: Long,
    ): Boolean {
        val rv = recyclerView ?: return false
        if (!rv.isInCustomChoice) {
            rv.intoCustomChoiceMode()
        }
        rv.toggleItemChecked(position)
        return true
    }

    @SuppressLint("RtlHardcoded")
    override fun onIntoCustomChoice(view: EasyRecyclerView?) {
        recyclerView?.apply {
            setOnItemLongClickListener(null)
            isLongClickable = false
        }
        fabLayout?.isExpanded = true
        setDrawerLockMode(DrawerLayout.LOCK_MODE_LOCKED_CLOSED, Gravity.LEFT)
        setDrawerLockMode(DrawerLayout.LOCK_MODE_LOCKED_CLOSED, Gravity.RIGHT)
    }

    @SuppressLint("RtlHardcoded")
    override fun onOutOfCustomChoice(view: EasyRecyclerView?) {
        recyclerView?.apply {
            setOnItemLongClickListener(this@OfflineEnhanceScene)
            isLongClickable = true
        }
        fabLayout?.isExpanded = false
        setDrawerLockMode(DrawerLayout.LOCK_MODE_UNLOCKED, Gravity.LEFT)
        setDrawerLockMode(DrawerLayout.LOCK_MODE_UNLOCKED, Gravity.RIGHT)
    }

    override fun onItemCheckedStateChanged(
        view: EasyRecyclerView,
        position: Int,
        id: Long,
        checked: Boolean,
    ) {
        if (view.checkedItemCount == 0) {
            view.outOfCustomChoiceMode()
        }
    }

    @SuppressLint("RtlHardcoded")
    override fun onExpand(expanded: Boolean) {
        val drawable = actionFabDrawable ?: return
        if (expanded) {
            setDrawerLockMode(DrawerLayout.LOCK_MODE_LOCKED_CLOSED, Gravity.LEFT)
            setDrawerLockMode(DrawerLayout.LOCK_MODE_LOCKED_CLOSED, Gravity.RIGHT)
            drawable.setDelete(ANIMATE_TIME)
        } else {
            setDrawerLockMode(DrawerLayout.LOCK_MODE_UNLOCKED, Gravity.LEFT)
            setDrawerLockMode(DrawerLayout.LOCK_MODE_UNLOCKED, Gravity.RIGHT)
            drawable.setAdd(ANIMATE_TIME)
        }
    }

    override fun onClickPrimaryFab(view: FabLayout?, fab: FloatingActionButton?) {
        val rv = recyclerView ?: return
        if (rv.isInCustomChoice) {
            rv.outOfCustomChoiceMode()
        } else if ((adapter?.itemCount ?: 0) > 0) {
            rv.intoCustomChoiceMode()
        } else {
            view?.toggle()
        }
    }

    override fun onClickSecondaryFab(view: FabLayout?, fab: FloatingActionButton?, position: Int) {
        val rv = recyclerView ?: return
        if (position == 0) {
            rv.checkAll()
            return
        }

        val adp = adapter ?: return
        val selected = ArrayList<OfflineEnhanceRecord>()
        val stateArray = rv.checkedItemPositions
        for (i in 0 until stateArray.size) {
            if (stateArray.valueAt(i)) {
                adp.getItem(stateArray.keyAt(i))?.let { selected.add(it) }
            }
        }
        if (selected.isEmpty()) return

        when (position) {
            1 -> {
                ehContext?.let { ctx ->
                    offlineManager?.resumeBatch(ctx, selected.map { it.gid })
                }
                rv.outOfCustomChoiceMode()
            }

            2 -> {
                offlineManager?.pauseBatch(selected.map { it.gid })
                rv.outOfCustomChoiceMode()
            }

            3 -> confirmDeleteBatch(selected)
        }
    }

    override fun onReadRecord(record: OfflineEnhanceRecord) {
        val activity = activity2 ?: return
        val uriStr = record.outputDirUri
        if (uriStr.isBlank()) {
            Toast.makeText(activity, R.string.offline_enhance_no_pages_yet, Toast.LENGTH_SHORT).show()
            return
        }
        val appCtx = activity.applicationContext
        IoThreadPoolExecutor.instance.execute {
            val hasPages = hasReadableEnhancedPages(appCtx, uriStr)
            SimpleHandler.getInstance().post {
                val curActivity = activity2 ?: return@post
                if (!hasPages) {
                    Toast.makeText(curActivity, R.string.offline_enhance_no_pages_yet, Toast.LENGTH_SHORT).show()
                    return@post
                }
                val intent = Intent(curActivity, GalleryActivity::class.java).apply {
                    action = GalleryActivity.ACTION_DIR
                    data = Uri.parse(uriStr)
                }
                startActivity(intent)
            }
        }
    }

    override fun onPauseRecord(record: OfflineEnhanceRecord) {
        offlineManager?.pauseTask(record.gid)
    }

    override fun onResumeRecord(record: OfflineEnhanceRecord) {
        val ctx = ehContext ?: return
        offlineManager?.resumeTask(ctx, record.gid)
    }

    private fun hasReadableEnhancedPages(context: Context, uriStr: String): Boolean {
        return try {
            val dir = UniFile.fromUri(context, Uri.parse(uriStr)) ?: return false
            if (!dir.isDirectory) return false
            val files = dir.listFiles { _, name ->
                val lower = name.lowercase(Locale.US)
                DirGalleryProvider.SUPPORT_LOCAL_READER_EXTENSIONS.any { ext -> lower.endsWith(ext) }
            }
            !files.isNullOrEmpty()
        } catch (_: Throwable) {
            false
        }
    }

    private fun confirmDeleteBatch(selected: List<OfflineEnhanceRecord>) {
        val context = ehContext ?: return
        val message = if (selected.size == 1) {
            getString(R.string.offline_enhance_delete_confirm, selected[0].suitableTitle())
        } else {
            getString(R.string.offline_enhance_delete_batch_confirm, selected.size)
        }
        AlertDialog.Builder(context)
            .setTitle(R.string.offline_enhance_delete_title)
            .setMessage(message)
            .setPositiveButton(android.R.string.ok) { _, _ ->
                recyclerView?.outOfCustomChoiceMode()
                val appCtx = context.applicationContext
                val gids = selected.map { it.gid }
                IoThreadPoolExecutor.instance.execute {
                    val deletedCount = offlineManager?.deleteBatchAndArtifacts(appCtx, gids) ?: 0
                    SimpleHandler.getInstance().post {
                        ehContext?.let { uiCtx ->
                            if (deletedCount > 0) {
                                Toast.makeText(uiCtx, R.string.offline_enhance_deleted, Toast.LENGTH_SHORT).show()
                            }
                        }
                    }
                }
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    companion object {
        private const val ANIMATE_TIME = 300L
    }
}
