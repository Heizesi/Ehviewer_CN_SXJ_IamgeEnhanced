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

import com.alibaba.fastjson.JSON
import com.alibaba.fastjson.JSONArray
import com.alibaba.fastjson.JSONObject
import com.alibaba.fastjson.serializer.SerializerFeature
import com.hippo.ehviewer.client.EhUtils
import com.hippo.ehviewer.client.data.GalleryInfo
import com.hippo.ehviewer.dao.DownloadInfo
import com.hippo.ehviewer.enhance.EnhanceConfig
import java.io.InputStream
import java.nio.charset.StandardCharsets

enum class OfflineEnhanceStatus {
    QUEUED,
    RUNNING,
    PAUSED,
    COMPLETED,
    FAILED;

    companion object {
        @JvmStatic
        fun fromName(raw: String?): OfflineEnhanceStatus {
            if (raw.isNullOrBlank()) return FAILED
            val trimmed = raw.trim()
            if (trimmed.equals("CANCELLED", ignoreCase = true)) {
                return PAUSED
            }
            return entries.firstOrNull { it.name.equals(trimmed, ignoreCase = true) } ?: FAILED
        }
    }
}

data class PageEnhanceMeta(
    val fileName: String,
    val modelId: String,
    val scale: Int,
    val enhanced: Boolean,
)

data class EnhanceMetaSnapshot @JvmOverloads constructor(
    val scaleMode: String,
    val staticModelId: String,
    val animatedModelId: String,
    val pages: Map<String, PageEnhanceMeta>,
    val frameInterpolation: Boolean = EnhanceConfig.DEFAULT_FRAME_INTERPOLATION,
)

data class OfflineEnhanceRecord @JvmOverloads constructor(
    val gid: Long,
    val token: String = "",
    val title: String = "",
    val titleJpn: String = "",
    val thumb: String = "",
    val category: Int = 0,
    val uploader: String = "",
    val rating: Float = 0f,
    val archiveUri: String? = null,
    val scaleMode: String = EnhanceConfig.SCALE_MODE_AUTO,
    val staticModelId: String = EnhanceConfig.DEFAULT_MODEL_ID,
    val animatedModelId: String = EnhanceConfig.DEFAULT_ANIM_MODEL_ID,
    val outputDirUri: String = "",
    val totalPages: Int = 0,
    val completedPages: Int = 0,
    val status: OfflineEnhanceStatus = OfflineEnhanceStatus.QUEUED,
    val errorMessage: String = "",
    val createdTime: Long = 0L,
    val updatedTime: Long = 0L,
    val frameInterpolation: Boolean = EnhanceConfig.DEFAULT_FRAME_INTERPOLATION,
) {
    fun suitableTitle(): String {
        val g = toGalleryInfo()
        val resolved = try {
            EhUtils.getSuitableTitle(g)
        } catch (_: Throwable) {
            null
        }
        return resolved ?: title.ifBlank { titleJpn }
    }

    fun toGalleryInfo(): GalleryInfo = GalleryInfo().apply {
        this.gid = this@OfflineEnhanceRecord.gid
        this.token = this@OfflineEnhanceRecord.token
        this.title = this@OfflineEnhanceRecord.title
        this.titleJpn = this@OfflineEnhanceRecord.titleJpn
        this.thumb = this@OfflineEnhanceRecord.thumb
        this.category = this@OfflineEnhanceRecord.category
        this.uploader = this@OfflineEnhanceRecord.uploader
        this.rating = this@OfflineEnhanceRecord.rating
    }

    fun toJsonObject(): JSONObject = JSONObject().apply {
        put("gid", gid)
        put("token", token)
        put("title", title)
        put("titleJpn", titleJpn)
        put("thumb", thumb)
        put("category", category)
        put("uploader", uploader)
        put("rating", rating)
        if (!archiveUri.isNullOrBlank()) put("archiveUri", archiveUri)
        put("scaleMode", scaleMode)
        put("staticModelId", staticModelId)
        put("animatedModelId", animatedModelId)
        put("frameInterpolation", frameInterpolation)
        put("outputDirUri", outputDirUri)
        put("totalPages", totalPages)
        put("completedPages", completedPages)
        put("status", status.name)
        put("errorMessage", errorMessage)
        put("createdTime", createdTime)
        put("updatedTime", updatedTime)
    }

    companion object {
        const val META_FILENAME = "enhance_meta.json"

        @JvmStatic
        @JvmOverloads
        fun fromDownloadInfo(
            info: DownloadInfo,
            scaleMode: String,
            staticModelId: String,
            animatedModelId: String,
            nowMs: Long = System.currentTimeMillis(),
            frameInterpolation: Boolean = EnhanceConfig.DEFAULT_FRAME_INTERPOLATION,
        ): OfflineEnhanceRecord {
            return OfflineEnhanceRecord(
                gid = info.gid,
                token = info.token ?: "",
                title = info.title ?: "",
                titleJpn = info.titleJpn ?: "",
                thumb = info.thumb ?: "",
                category = info.category,
                uploader = info.uploader ?: "",
                rating = info.rating,
                archiveUri = info.archiveUri,
                scaleMode = EnhanceConfig.normalizeScaleMode(scaleMode),
                staticModelId = staticModelId.ifBlank { EnhanceConfig.DEFAULT_MODEL_ID },
                animatedModelId = animatedModelId.ifBlank { EnhanceConfig.DEFAULT_ANIM_MODEL_ID },
                outputDirUri = "",
                totalPages = info.total.coerceAtLeast(0),
                completedPages = 0,
                status = OfflineEnhanceStatus.QUEUED,
                errorMessage = "",
                createdTime = nowMs,
                updatedTime = nowMs,
                frameInterpolation = frameInterpolation,
            )
        }

        @JvmStatic
        fun fromJsonObject(obj: JSONObject): OfflineEnhanceRecord? {
            if (!obj.containsKey("gid")) return null
            val gid = obj.getLongValue("gid")
            val frameInterp = if (obj.containsKey("frameInterpolation")) {
                obj.getBooleanValue("frameInterpolation")
            } else {
                EnhanceConfig.DEFAULT_FRAME_INTERPOLATION
            }
            return OfflineEnhanceRecord(
                gid = gid,
                token = obj.getString("token").orEmpty(),
                title = obj.getString("title").orEmpty(),
                titleJpn = obj.getString("titleJpn").orEmpty(),
                thumb = obj.getString("thumb").orEmpty(),
                category = obj.getIntValue("category"),
                uploader = obj.getString("uploader").orEmpty(),
                rating = obj.getFloatValue("rating"),
                archiveUri = obj.getString("archiveUri"),
                scaleMode = EnhanceConfig.normalizeScaleMode(obj.getString("scaleMode")),
                staticModelId = obj.getString("staticModelId").orEmpty().ifBlank { EnhanceConfig.DEFAULT_MODEL_ID },
                animatedModelId = obj.getString("animatedModelId").orEmpty().ifBlank { EnhanceConfig.DEFAULT_ANIM_MODEL_ID },
                outputDirUri = obj.getString("outputDirUri").orEmpty(),
                totalPages = obj.getIntValue("totalPages"),
                completedPages = obj.getIntValue("completedPages"),
                status = OfflineEnhanceStatus.fromName(obj.getString("status")),
                errorMessage = obj.getString("errorMessage").orEmpty(),
                createdTime = obj.getLongValue("createdTime"),
                updatedTime = obj.getLongValue("updatedTime"),
                frameInterpolation = frameInterp,
            )
        }

        @JvmStatic
        fun serializeEnhanceMeta(
            record: OfflineEnhanceRecord,
            pages: List<PageEnhanceMeta>,
        ): String {
            val root = JSONObject()
            root["schemaVersion"] = 1
            root["gid"] = record.gid
            root["title"] = record.title
            root["scaleMode"] = record.scaleMode
            root["staticModelId"] = record.staticModelId
            root["animatedModelId"] = record.animatedModelId
            root["frameInterpolation"] = record.frameInterpolation
            val arr = JSONArray()
            for (p in pages) {
                val obj = JSONObject()
                obj["fileName"] = p.fileName
                obj["modelId"] = p.modelId
                obj["scale"] = p.scale
                obj["enhanced"] = p.enhanced
                arr.add(obj)
            }
            root["pages"] = arr
            return JSON.toJSONString(root, SerializerFeature.PrettyFormat)
        }

        @JvmStatic
        fun parseEnhanceMeta(stream: InputStream): Map<String, PageEnhanceMeta> {
            return parseEnhanceMetaSnapshot(stream)?.pages ?: emptyMap()
        }

        @JvmStatic
        fun parseEnhanceMetaJson(jsonText: String): Map<String, PageEnhanceMeta> {
            return parseEnhanceMetaSnapshotJson(jsonText)?.pages ?: emptyMap()
        }

        @JvmStatic
        fun parseEnhanceMetaSnapshot(stream: InputStream): EnhanceMetaSnapshot? {
            return try {
                val text = stream.bufferedReader(StandardCharsets.UTF_8).use { it.readText() }
                parseEnhanceMetaSnapshotJson(text)
            } catch (_: Throwable) {
                null
            }
        }

        @JvmStatic
        fun parseEnhanceMetaSnapshotJson(jsonText: String): EnhanceMetaSnapshot? {
            if (jsonText.isBlank()) return null
            return try {
                val root = JSON.parseObject(jsonText) ?: return null
                val scaleMode = EnhanceConfig.normalizeScaleMode(root.getString("scaleMode"))
                val staticModelId = root.getString("staticModelId").orEmpty()
                val animatedModelId = root.getString("animatedModelId").orEmpty()
                val frameInterpolation = if (root.containsKey("frameInterpolation")) {
                    root.getBooleanValue("frameInterpolation")
                } else {
                    EnhanceConfig.DEFAULT_FRAME_INTERPOLATION
                }
                val arr = root.getJSONArray("pages")
                val result = LinkedHashMap<String, PageEnhanceMeta>(arr?.size ?: 0)
                if (arr != null) {
                    for (i in 0 until arr.size) {
                        val obj = arr.getJSONObject(i) ?: continue
                        val fileName = obj.getString("fileName")?.takeIf { it.isNotBlank() } ?: continue
                        val modelId = obj.getString("modelId").orEmpty()
                        val scale = obj.getIntValue("scale").let { if (it in 2..4) it else 1 }
                        val enhanced = obj.getBooleanValue("enhanced")
                        result[fileName] = PageEnhanceMeta(fileName, modelId, scale, enhanced)
                    }
                }
                EnhanceMetaSnapshot(
                    scaleMode = scaleMode,
                    staticModelId = staticModelId,
                    animatedModelId = animatedModelId,
                    pages = result,
                    frameInterpolation = frameInterpolation,
                )
            } catch (_: Throwable) {
                null
            }
        }

        @JvmStatic
        fun pageIndexOfOutputFileName(fileName: String): Int? {
            val dot = fileName.indexOf('.')
            val base = if (dot > 0) fileName.substring(0, dot) else return null
            if (base.isEmpty() || !base.all { it in '0'..'9' }) return null
            val oneBased = base.toIntOrNull() ?: return null
            return if (oneBased >= 1) oneBased - 1 else null
        }
    }
}
