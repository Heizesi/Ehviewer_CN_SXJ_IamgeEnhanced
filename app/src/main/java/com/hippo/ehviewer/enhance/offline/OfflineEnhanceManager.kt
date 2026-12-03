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

package com.hippo.ehviewer.enhance.offline

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import com.alibaba.fastjson.JSON
import com.alibaba.fastjson.JSONArray
import com.alibaba.fastjson.serializer.SerializerFeature
import com.hippo.ehviewer.Settings
import com.hippo.ehviewer.dao.DownloadInfo
import com.hippo.ehviewer.enhance.EnhanceLog
import com.hippo.lib.yorozuya.FileUtils
import com.hippo.unifile.UniFile
import java.io.File
import java.nio.charset.StandardCharsets
import java.util.Collections
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArraySet

/**
 * Manages persistent offline batch SR queue, index (`filesDir/offline_enhance/index.json`),
 * enhanced output directory lifecycle (`<DownloadLocation>/ehviewer_enhanced/`), and listeners.
 */
class OfflineEnhanceManager internal constructor(
    private val indexFile: File,
    private val outputRootProvider: () -> UniFile?,
    private val serviceStarter: ((Context) -> Unit)?,
) {
    fun interface Listener {
        fun onRecordsChanged(records: List<OfflineEnhanceRecord>)
    }

    private constructor(context: Context) : this(
        indexFile = File(context.applicationContext.filesDir, "$INDEX_DIR_NAME/$INDEX_FILENAME"),
        outputRootProvider = {
            Settings.getDownloadLocation()?.let { loc ->
                loc.findFile(OUTPUT_ROOT_DIR_NAME)?.takeIf { it.isDirectory }
                    ?: loc.subFile(OUTPUT_ROOT_DIR_NAME)
            }
        },
        serviceStarter = { appCtx ->
            val intent = Intent(appCtx, OfflineEnhanceService::class.java).apply {
                action = OfflineEnhanceService.ACTION_START_QUEUE
            }
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    appCtx.startForegroundService(intent)
                } else {
                    appCtx.startService(intent)
                }
            } catch (t: Throwable) {
                EnhanceLog.w("Failed to start OfflineEnhanceService", t)
            }
        },
    )

    private val records = LinkedHashMap<Long, OfflineEnhanceRecord>()
    private val cancelledGids: MutableSet<Long> =
        Collections.newSetFromMap(ConcurrentHashMap<Long, Boolean>())
    private val listeners = CopyOnWriteArraySet<Listener>()
    private val mainHandler: Handler? = try {
        Handler(Looper.getMainLooper())
    } catch (_: Throwable) {
        null
    }
    private var loaded = false

    @Synchronized
    fun ensureLoaded() {
        if (loaded) return
        indexFile.parentFile?.mkdirs()
        records.clear()
        if (indexFile.isFile) {
            try {
                val text = indexFile.readText(StandardCharsets.UTF_8)
                val arr = JSON.parseArray(text)
                if (arr != null) {
                    var dirty = false
                    for (i in 0 until arr.size) {
                        val obj = arr.getJSONObject(i) ?: continue
                        val rec = OfflineEnhanceRecord.fromJsonObject(obj) ?: continue
                        // Recover stale active states left by a previous process kill.
                        val normalized = if (rec.status == OfflineEnhanceStatus.RUNNING ||
                            rec.status == OfflineEnhanceStatus.QUEUED
                        ) {
                            dirty = true
                            rec.copy(status = OfflineEnhanceStatus.CANCELLED)
                        } else {
                            rec
                        }
                        records[normalized.gid] = normalized
                    }
                    if (dirty) {
                        persistLocked()
                    }
                }
            } catch (t: Throwable) {
                EnhanceLog.w("Failed to parse $INDEX_FILENAME", t)
            }
        }
        loaded = true
    }

    @Synchronized
    fun getAllRecords(): List<OfflineEnhanceRecord> {
        ensureLoaded()
        return records.values.sortedByDescending { it.updatedTime }
    }

    @Synchronized
    fun getRecord(gid: Long): OfflineEnhanceRecord? {
        ensureLoaded()
        return records[gid]
    }

    @Synchronized
    fun enqueueBatch(
        infos: List<DownloadInfo>,
        scaleMode: String,
        staticModelId: String,
        animatedModelId: String,
        context: Context? = null,
    ): List<OfflineEnhanceRecord> {
        ensureLoaded()
        val now = System.currentTimeMillis()
        val created = ArrayList<OfflineEnhanceRecord>(infos.size)
        for ((idx, info) in infos.withIndex()) {
            cancelledGids.remove(info.gid)
            val record = OfflineEnhanceRecord.fromDownloadInfo(
                info = info,
                scaleMode = scaleMode,
                staticModelId = staticModelId,
                animatedModelId = animatedModelId,
                nowMs = now + idx,
            )
            records[info.gid] = record
            created.add(record)
        }
        persistLocked()
        val snapshot = getAllRecords()
        notifyListeners(snapshot)
        if (context != null && created.isNotEmpty()) {
            serviceStarter?.invoke(context.applicationContext)
        }
        return created
    }

    @Synchronized
    fun nextQueuedRecord(): OfflineEnhanceRecord? {
        ensureLoaded()
        return records.values
            .filter { it.status == OfflineEnhanceStatus.QUEUED }
            .minByOrNull { it.createdTime }
    }

    @Synchronized
    fun updateRecord(
        gid: Long,
        status: OfflineEnhanceStatus? = null,
        completedPages: Int? = null,
        totalPages: Int? = null,
        outputDirUri: String? = null,
        errorMessage: String? = null,
    ): OfflineEnhanceRecord? {
        ensureLoaded()
        val existing = records[gid] ?: return null
        val updated = existing.copy(
            status = status ?: existing.status,
            completedPages = completedPages ?: existing.completedPages,
            totalPages = totalPages ?: existing.totalPages,
            outputDirUri = outputDirUri ?: existing.outputDirUri,
            errorMessage = errorMessage ?: existing.errorMessage,
            updatedTime = System.currentTimeMillis(),
        )
        records[gid] = updated
        persistLocked()
        val snapshot = getAllRecords()
        notifyListeners(snapshot)
        return updated
    }

    fun isCancelled(gid: Long): Boolean = cancelledGids.contains(gid)

    @Synchronized
    fun cancelTask(gid: Long) {
        ensureLoaded()
        cancelledGids.add(gid)
        val existing = records[gid] ?: return
        if (existing.status == OfflineEnhanceStatus.QUEUED || existing.status == OfflineEnhanceStatus.RUNNING) {
            records[gid] = existing.copy(
                status = OfflineEnhanceStatus.CANCELLED,
                updatedTime = System.currentTimeMillis(),
            )
            persistLocked()
            notifyListeners(getAllRecords())
        }
    }

    @Synchronized
    fun cancelBatch(gids: Collection<Long>) {
        ensureLoaded()
        var changed = false
        val now = System.currentTimeMillis()
        for (gid in gids) {
            cancelledGids.add(gid)
            val existing = records[gid] ?: continue
            if (existing.status == OfflineEnhanceStatus.QUEUED || existing.status == OfflineEnhanceStatus.RUNNING) {
                records[gid] = existing.copy(
                    status = OfflineEnhanceStatus.CANCELLED,
                    updatedTime = now,
                )
                changed = true
            }
        }
        if (changed) {
            persistLocked()
            notifyListeners(getAllRecords())
        }
    }

    @Synchronized
    fun retryRecord(
        context: Context,
        gid: Long,
        scaleMode: String? = null,
        staticModelId: String? = null,
        animatedModelId: String? = null,
    ): OfflineEnhanceRecord? {
        ensureLoaded()
        val existing = records[gid] ?: return null
        cancelledGids.remove(gid)
        val now = System.currentTimeMillis()
        val updated = existing.copy(
            scaleMode = scaleMode ?: existing.scaleMode,
            staticModelId = staticModelId ?: existing.staticModelId,
            animatedModelId = animatedModelId ?: existing.animatedModelId,
            completedPages = 0,
            status = OfflineEnhanceStatus.QUEUED,
            errorMessage = "",
            createdTime = now,
            updatedTime = now,
        )
        records[gid] = updated
        persistLocked()
        notifyListeners(getAllRecords())
        serviceStarter?.invoke(context.applicationContext)
        return updated
    }

    fun resolveOrCreateOutputDir(record: OfflineEnhanceRecord): UniFile? {
        val root = outputRootProvider() ?: return null
        if (!root.ensureDir()) {
            return null
        }
        val dirName = sanitizeOutputDirName(record.gid, record.suitableTitle())
        val dir = root.findFile(dirName)?.takeIf { it.isDirectory }
            ?: root.subFile(dirName)?.takeIf { it.ensureDir() }
            ?: root.createDirectory(dirName)
            ?: return null
        if (!dir.ensureDir()) {
            return null
        }
        return dir
    }

    fun deleteRecordAndArtifacts(context: Context?, gid: Long): Boolean {
        val existing: OfflineEnhanceRecord?
        synchronized(this) {
            ensureLoaded()
            cancelledGids.add(gid)
            existing = records.remove(gid)
            if (existing != null) {
                persistLocked()
            }
        }
        if (existing != null && existing.outputDirUri.isNotBlank()) {
            val uriStr = existing.outputDirUri
            // Guard: delete ONLY enhanced output directories under ehviewer_enhanced.
            if (uriStr.contains(OUTPUT_ROOT_DIR_NAME)) {
                try {
                    val dir = if (context != null) {
                        UniFile.fromUri(context, Uri.parse(uriStr))
                    } else if (uriStr.startsWith("file:")) {
                        val parsed = Uri.parse(uriStr)
                        val filePath = parsed.path?.takeIf { it.isNotBlank() }
                            ?: parsed.schemeSpecificPart
                        filePath?.let { UniFile.fromFile(File(it)) }
                    } else {
                        null
                    }
                    deleteUniFileTree(dir)
                } catch (t: Throwable) {
                    EnhanceLog.w("Failed deleting enhanced dir $uriStr", t)
                }
            }
        }
        if (existing != null) {
            notifyListeners(getAllRecords())
            return true
        }
        return false
    }

    fun addListener(listener: Listener) {
        listeners.add(listener)
    }

    fun removeListener(listener: Listener) {
        listeners.remove(listener)
    }

    private fun persistLocked() {
        indexFile.parentFile?.mkdirs()
        val arr = JSONArray()
        for (rec in records.values) {
            arr.add(rec.toJsonObject())
        }
        val tmp = File(indexFile.parentFile, "$INDEX_FILENAME.tmp")
        tmp.writeText(JSON.toJSONString(arr, SerializerFeature.PrettyFormat), StandardCharsets.UTF_8)
        if (indexFile.exists()) {
            indexFile.delete()
        }
        if (!tmp.renameTo(indexFile)) {
            tmp.copyTo(indexFile, overwrite = true)
            tmp.delete()
        }
    }

    private fun notifyListeners(snapshot: List<OfflineEnhanceRecord>) {
        if (listeners.isEmpty()) return
        val runnable = Runnable {
            for (listener in listeners) {
                try {
                    listener.onRecordsChanged(snapshot)
                } catch (_: Throwable) {
                }
            }
        }
        val handler = mainHandler
        if (handler != null && Looper.myLooper() != Looper.getMainLooper()) {
            handler.post(runnable)
        } else {
            runnable.run()
        }
    }

    companion object {
        const val INDEX_DIR_NAME = "offline_enhance"
        const val INDEX_FILENAME = "index.json"
        const val OUTPUT_ROOT_DIR_NAME = "ehviewer_enhanced"

        @Volatile
        private var instance: OfflineEnhanceManager? = null

        @JvmStatic
        fun getInstance(context: Context): OfflineEnhanceManager {
            return instance ?: synchronized(this) {
                instance ?: OfflineEnhanceManager(context).also { instance = it }
            }
        }

        @JvmStatic
        internal fun sanitizeOutputDirName(gid: Long, title: String): String {
            val clean = FileUtils.sanitizeFilename("$gid-$title")
            return if (clean.length > 96) clean.substring(0, 96) else clean
        }

        internal fun deleteUniFileTree(file: UniFile?) {
            if (file == null || !file.exists()) return
            if (file.isDirectory) {
                file.listFiles()?.forEach { child ->
                    deleteUniFileTree(child)
                }
            }
            file.delete()
        }
    }
}
