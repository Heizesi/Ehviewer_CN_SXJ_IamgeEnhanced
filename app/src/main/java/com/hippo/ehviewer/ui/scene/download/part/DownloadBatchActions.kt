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
package com.hippo.ehviewer.ui.scene.download.part

import android.app.Activity
import android.content.Context
import android.content.DialogInterface
import android.content.Intent
import android.content.res.Resources
import android.os.AsyncTask
import android.view.ViewGroup
import android.widget.ArrayAdapter
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.Spinner
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.widget.SwitchCompat
import androidx.core.content.res.ResourcesCompat
import com.google.android.material.floatingactionbutton.FloatingActionButton
import com.hippo.app.CheckBoxDialogBuilder
import com.hippo.ehviewer.EhApplication
import com.hippo.ehviewer.EhDB
import com.hippo.ehviewer.R
import com.hippo.ehviewer.Settings
import com.hippo.ehviewer.client.data.GalleryInfo
import com.hippo.ehviewer.dao.DownloadInfo
import com.hippo.ehviewer.download.DownloadManager
import com.hippo.ehviewer.download.DownloadService
import com.hippo.ehviewer.enhance.EnhanceConfig
import com.hippo.ehviewer.enhance.ImageEnhanceManager
import com.hippo.ehviewer.enhance.offline.OfflineEnhanceManager
import com.hippo.ehviewer.enhance.offline.OfflineEnhanceRecord
import com.hippo.ehviewer.enhance.offline.OfflineEnhanceStatus
import com.hippo.ehviewer.spider.SpiderDen
import com.hippo.ehviewer.ui.GalleryActivity
import com.hippo.ehviewer.ui.MainActivity
import com.hippo.ehviewer.ui.scene.enhance.OfflineEnhanceScene
import com.hippo.ehviewer.widget.MyEasyRecyclerView
import com.hippo.lib.yorozuya.collect.LongList
import com.hippo.scene.Announcer
import com.hippo.unifile.UniFile
import com.hippo.util.IoThreadPoolExecutor.Companion.instance
import com.hippo.widget.FabLayout
import java.util.LinkedList
import androidx.core.util.size

/**
 * 下载页 FAB 多选操作及删除/移动对话框。
 */
class DownloadBatchActions(private val mHost: Host) {
    interface Host {
        val eHContext: Context?

        val activity2: MainActivity?

        val recyclerView: MyEasyRecyclerView?

        val list: MutableList<DownloadInfo>?

        val downloadManager: DownloadManager?

        fun positionInList(position: Int): Int

        val fabLayout: FabLayout?

        fun onClickPrimaryFab(view: FabLayout?, fab: FloatingActionButton?)

        fun launchGalleryActivity(intent: Intent?)

        val resources: Resources?

        fun getString(resId: Int): String?

        fun getString(resId: Int, vararg formatArgs: Any?): String?
    }

    fun onClickSecondaryFab(view: FabLayout?, fab: FloatingActionButton, position: Int) {
        val context: Context? = mHost.eHContext
        val activity: Activity? = mHost.activity2
        val recyclerView = mHost.recyclerView
        if (null == context || null == activity || null == recyclerView) {
            return
        }

        if (0 == position) {
            recyclerView.checkAll()
        } else {
            val list = mHost.list ?: return

            var gidList: LongList? = null
            var downloadInfoList: MutableList<DownloadInfo?>? = null
            val collectGid = position == 1 || position == 2 || position == 3 // Start, Stop, Delete
            val collectDownloadInfo = position == 3 || position == 4 || position == 7 // Delete, Move, Enhance
            if (collectGid) {
                gidList = LongList()
            }
            if (collectDownloadInfo) {
                downloadInfoList = LinkedList<DownloadInfo?>()
            }

            val stateArray = recyclerView.getCheckedItemPositions()
            var i = 0
            val n = stateArray.size
            while (i < n) {
                if (stateArray.valueAt(i)) {
                    val info = list[mHost.positionInList(stateArray.keyAt(i))]
                    if (collectDownloadInfo) {
                        downloadInfoList!!.add(info)
                    }
                    if (collectGid) {
                        gidList!!.add(info.gid)
                    }
                }
                i++
            }

            when (position) {
                1 -> {
                    // Start
                    if (gidList!!.isEmpty) {
                        return
                    }
                    val intent = Intent(activity, DownloadService::class.java)
                    intent.setAction(DownloadService.ACTION_START_RANGE)
                    intent.putExtra(DownloadService.KEY_GID_LIST, gidList)
                    activity.startService(intent)
                    // Cancel check mode
                    recyclerView.outOfCustomChoiceMode()
                }

                2 -> {
                    // Stop
                    if (gidList!!.isEmpty) {
                        return
                    }
                    val downloadManager =
                        mHost.downloadManager
                    downloadManager?.stopRangeDownload(gidList)
                    // Cancel check mode
                    recyclerView.outOfCustomChoiceMode()
                }

                3 -> {
                    // Delete
                    if (downloadInfoList!!.isEmpty()) {
                        return
                    }
                    val builder = CheckBoxDialogBuilder(
                        context,
                        mHost.getString(
                            R.string.download_remove_dialog_message_2,
                            gidList!!.size()
                        ),
                        mHost.getString(R.string.download_remove_dialog_check_text),
                        Settings.getRemoveImageFiles()
                    )
                    val helper = DeleteRangeDialogHelper(
                        downloadInfoList, gidList, builder, recyclerView, mHost.downloadManager
                    )
                    builder.setTitle(R.string.download_remove_dialog_title)
                        .setPositiveButton(android.R.string.ok, helper)
                        .show()
                }

                4 -> {
                    // Move
                    if (downloadInfoList!!.isEmpty()) {
                        return
                    }
                    val labelRawList = EhApplication.getDownloadManager(context).getLabelList()
                    val labelList: MutableList<String?> = ArrayList<String?>(labelRawList.size + 1)
                    labelList.add(mHost.getString(R.string.default_download_label_name))
                    var i = 0
                    val n = labelRawList.size
                    while (i < n) {
                        labelList.add(labelRawList.get(i)!!.getLabel())
                        i++
                    }
                    val labels = labelList.toTypedArray<String?>()

                    val helper = MoveDialogHelper(labels, downloadInfoList, recyclerView, mHost)

                    AlertDialog.Builder(context)
                        .setTitle(R.string.download_move_dialog_title)
                        .setItems(labels, helper)
                        .show()
                }

                5 -> {
                    if (mHost.list == null || mHost.list!!.isEmpty()) {
                        return
                    }
                    mHost.onClickPrimaryFab(mHost.fabLayout, null)
                    viewRandom()
                }

                6 -> setDragEnable(fab)

                7 -> {
                    val selected = downloadInfoList?.filterNotNull().orEmpty()
                    if (selected.isEmpty()) {
                        return
                    }
                    showOfflineEnhanceConfirmDialog(context, activity, recyclerView, selected)
                }
            }
        }
    }

    private fun showOfflineEnhanceConfirmDialog(
        context: Context,
        activity: Activity,
        recyclerView: MyEasyRecyclerView,
        selected: List<DownloadInfo>,
    ) {
        val enhanceManager = ImageEnhanceManager.getInstance(context)
        val families = enhanceManager.getModelFamilies()
        if (families.isEmpty()) {
            return
        }

        val scaleLabels = context.resources.getStringArray(R.array.image_enhance_scale_mode_entries)
        val scaleValues = context.resources.getStringArray(R.array.image_enhance_scale_mode_entry_values)
        val familyNames = families.map { it.localizedNameForLocale() }.toTypedArray()

        val dp = context.resources.displayMetrics.density
        val padH = (20 * dp).toInt()
        val padV = (12 * dp).toInt()
        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(padH, padV, padH, padV / 2)
        }

        container.addView(TextView(context).apply {
            text = context.getString(R.string.offline_enhance_selected_count, selected.size)
            setPadding(0, 0, 0, (12 * dp).toInt())
        })

        fun addLabeledSpinner(labelRes: Int, entries: Array<out CharSequence>, initialPos: Int): Spinner {
            container.addView(TextView(context).apply {
                setText(labelRes)
                setPadding(0, (8 * dp).toInt(), 0, (4 * dp).toInt())
            })
            val spinner = Spinner(context)
            val adp = ArrayAdapter(context, android.R.layout.simple_spinner_item, entries).apply {
                setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
            }
            spinner.adapter = adp
            spinner.setSelection(initialPos.coerceIn(0, entries.size - 1))
            container.addView(
                spinner,
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ),
            )
            return spinner
        }

        val curScale = Settings.getImageEnhanceScaleMode()
        val initScaleIdx = scaleValues.indexOfFirst { it == curScale }.coerceAtLeast(0)
        val curStatic = enhanceManager.normalizeModelId(Settings.getImageEnhanceModelId())
        val initStaticIdx = families.indexOfFirst { it.id == curStatic }.coerceAtLeast(0)
        val curAnim = enhanceManager.normalizeModelId(Settings.getImageEnhanceAnimModelId())
        val initAnimIdx = families.indexOfFirst { it.id == curAnim }.coerceAtLeast(0)

        val scaleSpinner = addLabeledSpinner(R.string.offline_enhance_scale_label, scaleLabels, initScaleIdx)
        val staticSpinner = addLabeledSpinner(R.string.offline_enhance_static_model_label, familyNames, initStaticIdx)
        val animSpinner = addLabeledSpinner(R.string.offline_enhance_anim_model_label, familyNames, initAnimIdx)
        val frameInterpSwitch = SwitchCompat(context).apply {
            setText(R.string.offline_enhance_frame_interp_label)
            isChecked = Settings.getImageEnhanceFrameInterpolation()
            setPadding(0, (12 * dp).toInt(), 0, (4 * dp).toInt())
        }
        container.addView(
            frameInterpSwitch,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ),
        )

        AlertDialog.Builder(context)
            .setTitle(R.string.offline_enhance_confirm_title)
            .setView(container)
            .setPositiveButton(R.string.offline_enhance_start) { _, _ ->
                val chosenScale = scaleValues.getOrNull(scaleSpinner.selectedItemPosition)
                    ?: EnhanceConfig.SCALE_MODE_AUTO
                val chosenStatic = families.getOrNull(staticSpinner.selectedItemPosition)?.id
                    ?: EnhanceConfig.DEFAULT_MODEL_ID
                val chosenAnim = families.getOrNull(animSpinner.selectedItemPosition)?.id
                    ?: EnhanceConfig.DEFAULT_ANIM_MODEL_ID
                val chosenFrameInterp = frameInterpSwitch.isChecked

                recyclerView.outOfCustomChoiceMode()
                val created = OfflineEnhanceManager.getInstance(context).enqueueBatch(
                    infos = selected,
                    scaleMode = chosenScale,
                    staticModelId = chosenStatic,
                    animatedModelId = chosenAnim,
                    context = context,
                    frameInterpolation = chosenFrameInterp,
                )
                showOfflineEnhanceProgressDialog(
                    context = context,
                    activity = activity,
                    batchGids = created.map { it.gid }.toSet(),
                )
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    private fun showOfflineEnhanceProgressDialog(
        context: Context,
        activity: Activity,
        batchGids: Set<Long>,
    ) {
        val manager = OfflineEnhanceManager.getInstance(context)
        val dp = context.resources.displayMetrics.density
        val padH = (20 * dp).toInt()
        val padV = (16 * dp).toInt()

        val titleView = TextView(context)
        val statusView = TextView(context).apply {
            setPadding(0, (8 * dp).toInt(), 0, 0)
        }
        val progressBar = ProgressBar(context, null, android.R.attr.progressBarStyleHorizontal).apply {
            isIndeterminate = true
            setPadding(0, (12 * dp).toInt(), 0, 0)
        }

        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(padH, padV, padH, padV / 2)
            addView(titleView)
            addView(progressBar)
            addView(statusView)
        }

        val dialog = AlertDialog.Builder(context)
            .setTitle(R.string.offline_enhance_progress_title)
            .setView(container)
            .setPositiveButton(R.string.offline_enhance_run_in_background, null)
            .setNeutralButton(R.string.offline_enhance_go_to_zone) { _, _ ->
                (activity as? MainActivity)?.startScene(Announcer(OfflineEnhanceScene::class.java))
            }
            .setNegativeButton(R.string.offline_enhance_pause) { _, _ ->
                manager.pauseBatch(batchGids)
            }
            .create()

        fun render(records: List<OfflineEnhanceRecord>) {
            val subset = records.filter { batchGids.contains(it.gid) }
            if (subset.isEmpty()) return
            val active = subset.firstOrNull { it.status == OfflineEnhanceStatus.RUNNING }
                ?: subset.firstOrNull { it.status == OfflineEnhanceStatus.QUEUED }
                ?: subset.first()

            val allCompleted = subset.all { it.status == OfflineEnhanceStatus.COMPLETED }
            val hasActive = subset.any {
                it.status == OfflineEnhanceStatus.RUNNING || it.status == OfflineEnhanceStatus.QUEUED
            }
            dialog.setTitle(
                if (allCompleted) {
                    R.string.offline_enhance_progress_done_title
                } else {
                    R.string.offline_enhance_progress_title
                }
            )
            dialog.getButton(DialogInterface.BUTTON_NEGATIVE)?.visibility =
                if (hasActive) android.view.View.VISIBLE else android.view.View.GONE

            titleView.text = active.suitableTitle().ifBlank { "Gallery ${active.gid}" }
            val finishedGalleries = subset.count {
                it.status == OfflineEnhanceStatus.COMPLETED ||
                    it.status == OfflineEnhanceStatus.FAILED ||
                    it.status == OfflineEnhanceStatus.PAUSED
            }
            if (active.totalPages > 0) {
                progressBar.isIndeterminate = false
                progressBar.max = active.totalPages
                progressBar.progress = active.completedPages.coerceIn(0, active.totalPages)
            } else {
                progressBar.isIndeterminate = true
            }

            statusView.text = when (active.status) {
                OfflineEnhanceStatus.RUNNING ->
                    "${context.getString(R.string.offline_enhance_status_running, active.completedPages, active.totalPages)} ($finishedGalleries/${subset.size})"
                OfflineEnhanceStatus.QUEUED ->
                    "${context.getString(R.string.offline_enhance_status_queued)} ($finishedGalleries/${subset.size})"
                OfflineEnhanceStatus.COMPLETED ->
                    context.getString(R.string.offline_enhance_status_completed, "${subset.size}/${subset.size}")
                OfflineEnhanceStatus.FAILED ->
                    context.getString(R.string.offline_enhance_status_failed, active.errorMessage)
                OfflineEnhanceStatus.PAUSED ->
                    if (active.totalPages > 0) {
                        context.getString(
                            R.string.offline_enhance_status_paused_progress,
                            active.completedPages.coerceIn(0, active.totalPages),
                            active.totalPages,
                        )
                    } else {
                        context.getString(R.string.offline_enhance_status_paused)
                    }
            }
        }

        val listener = OfflineEnhanceManager.Listener { records ->
            render(records)
        }
        manager.addListener(listener)
        dialog.setOnDismissListener {
            manager.removeListener(listener)
        }
        dialog.show()
        render(manager.getAllRecords())
    }

    fun setDragEnable(fab: FloatingActionButton) {
        DownloadAdapter.DRAG_ENABLE = !DownloadAdapter.DRAG_ENABLE
        Settings.setDragDownloadGallery(DownloadAdapter.DRAG_ENABLE)
        val context: Context = mHost.eHContext ?: return
        if (DownloadAdapter.DRAG_ENABLE) {
            fab.setImageDrawable(
                mHost.resources?.let {
                    ResourcesCompat.getDrawable(
                        it,
                        R.drawable.v_mobile_hand_left_x24,
                        context.theme
                    )
                }
            )
        } else {
            fab.setImageDrawable(
                mHost.resources?.let {
                    ResourcesCompat.getDrawable(
                        it,
                        R.drawable.v_mobile_hand_left_off_x24,
                        context.theme
                    )
                }
            )
        }
        //        mDragDropManager.cancelDrag(dragEnable);
    }

    fun viewRandom() {
        val list = mHost.list
        if (list == null) {
            return
        }
        val position = (Math.random() * list.size).toInt()
        if (position < 0 || position >= list.size) {
            return
        }
        val activity: Activity? = mHost.activity2
        if (null == activity || null == mHost.recyclerView) {
            return
        }

        val intent = Intent(activity, GalleryActivity::class.java)
        intent.setAction(GalleryActivity.ACTION_EH)
        intent.putExtra(GalleryActivity.KEY_GALLERY_INFO, list.get(position))
        mHost.launchGalleryActivity(intent)
    }

    /**
     * 单条删除对话框。当前下载页未使用，保持原逻辑。
     */
    class DeleteDialogHelper(
        private val mGalleryInfo: GalleryInfo, private val mBuilder: CheckBoxDialogBuilder,
        private val mDownloadManager: DownloadManager?
    ) : DialogInterface.OnClickListener {
        override fun onClick(dialog: DialogInterface?, which: Int) {
            if (which != DialogInterface.BUTTON_POSITIVE) {
                return
            }

            // Delete
            mDownloadManager?.deleteDownload(mGalleryInfo.gid)

            // Delete image files
            val checked = mBuilder.isChecked
            Settings.putRemoveImageFiles(checked)
            if (checked) {
                val file = SpiderDen.getExistingGalleryDownloadDir(mGalleryInfo)
                EhDB.removeDownloadDirname(mGalleryInfo.gid)
                if (file != null) {
                    deleteFileAsync(file)
                } else {
                    deleteGalleryFilesAsync(mutableListOf<GalleryInfo?>(mGalleryInfo))
                }
            }
        }
    }

    class DeleteRangeDialogHelper(
        private val mDownloadInfoList: MutableList<DownloadInfo?>?,
        private val mGidList: LongList?, private val mBuilder: CheckBoxDialogBuilder,
        private val mRecyclerView: MyEasyRecyclerView?,
        private val mDownloadManager: DownloadManager?
    ) : DialogInterface.OnClickListener {
        override fun onClick(dialog: DialogInterface?, which: Int) {
            if (which != DialogInterface.BUTTON_POSITIVE) {
                return
            }

            // Cancel check mode
            mRecyclerView?.outOfCustomChoiceMode()

            // Delete
            mDownloadManager?.deleteRangeDownload(mGidList)

            // Delete image files
            val checked = mBuilder.isChecked
            Settings.putRemoveImageFiles(checked)
            if (checked) {
                deleteGalleryFilesAsync(mDownloadInfoList)
            }
        }
    }

    class MoveDialogHelper(
        private val mLabels: Array<String?>,
        private val mDownloadInfoList: MutableList<DownloadInfo?>?,
        private val mRecyclerView: MyEasyRecyclerView?,
        private val mHost: Host
    ) : DialogInterface.OnClickListener {
        override fun onClick(dialog: DialogInterface?, which: Int) {
            // Cancel check mode
            val context: Context = mHost.eHContext ?: return
            mRecyclerView?.outOfCustomChoiceMode()

            val label: String?
            if (which == 0) {
                label = null
            } else {
                label = mLabels[which]
            }
            EhApplication.getDownloadManager(context).changeLabel(mDownloadInfoList, label)
        }
    }

    companion object {
        fun deleteFileAsync(vararg files: UniFile?) {
            DeleteFileTask().executeOnExecutor(instance, *files)
        }

        fun deleteGalleryFilesAsync(galleryInfoList: MutableList<out GalleryInfo?>?) {
            DeleteGalleryFilesTask().executeOnExecutor(instance, galleryInfoList)
        }
    }

    private class DeleteFileTask : AsyncTask<UniFile?, Void?, Void?>() {
        @Deprecated("Deprecated in Java")
        override fun doInBackground(vararg params: UniFile?): Void? {
            for (file in params) {
                if (file != null) {
                    file.delete()
                }
            }
            return null
        }
    }

    private class DeleteGalleryFilesTask : AsyncTask<MutableList<out GalleryInfo?>?, Void?, Void?>() {
        @Deprecated("Deprecated in Java")
        override fun doInBackground(vararg params: MutableList<out GalleryInfo?>?): Void? {
            for (info in params[0]!!) {
                val file = SpiderDen.getGalleryDownloadDir(info)
                EhDB.removeDownloadDirname(info!!.gid)
                if (file != null) {
                    file.delete()
                }
            }
            return null
        }
    }
}
