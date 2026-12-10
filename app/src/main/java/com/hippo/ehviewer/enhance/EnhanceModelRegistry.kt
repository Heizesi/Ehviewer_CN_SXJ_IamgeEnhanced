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

package com.hippo.ehviewer.enhance

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.ContentResolver
import android.content.Context
import android.net.Uri
import android.os.Build
import android.provider.OpenableColumns
import androidx.annotation.RequiresApi
import com.alibaba.fastjson.JSON
import com.alibaba.fastjson.JSONArray
import com.alibaba.fastjson.JSONObject
import com.alibaba.fastjson.serializer.SerializerFeature
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.Locale

data class ParsedModelHeader @JvmOverloads constructor(
    val inputCount: Int,
    val outputCount: Int,
    val inputIsFloat: Boolean,
    val outputIsFloat: Boolean,
    val inputShape: LongArray,
    val outputShape: LongArray,
    val inputIsFloat16: Boolean = false,
    val outputIsFloat16: Boolean = false,
    val inputIsUint8: Boolean = false,
    val outputIsUint8: Boolean = false,
)

sealed class ModelValidationResult {
    data class Valid(
        val tileSize: Int,
        val scale: Int,
    ) : ModelValidationResult()

    data class Invalid(
        val reason: String,
    ) : ModelValidationResult()
}

sealed class ModelImportResult {
    data class Success(val spec: EnhanceModelSpec) : ModelImportResult()
    data class Failure(val reason: String) : ModelImportResult()
}

fun interface ModelHeaderInspector {
    fun inspect(modelFile: File): ParsedModelHeader
}

/**
 * Manages APK built-in 2x models (`assets/enhance_models/`), user-imported custom `.onnx` models,
 * lightweight CPU `NO_OPT` contract validation, and private QNN EPContext cache files.
 */
class EnhanceModelRegistry internal constructor(
    private val builtinDir: File,
    private val customDir: File,
    private val epCacheDir: File,
    private val assetOpener: ((String) -> InputStream)?,
    private val headerInspector: ModelHeaderInspector,
) {
    private val customIndexFile = File(customDir, CUSTOM_INDEX_FILENAME)
    private val models = LinkedHashMap<String, EnhanceModelSpec>()
    private var loaded = false

    constructor(context: Context) : this(
        builtinDir = File(context.filesDir, "enhance_models/builtin"),
        customDir = File(context.filesDir, "enhance_models/custom"),
        epCacheDir = File(context.noBackupFilesDir, "enhance_qnn_cache"),
        assetOpener = { assetPath -> context.assets.open(assetPath) },
        headerInspector = DefaultModelHeaderInspector,
    )

    @Synchronized
    fun ensureLoaded() {
        if (loaded) return
        builtinDir.mkdirs()
        customDir.mkdirs()
        epCacheDir.mkdirs()
        cleanExpiredTempDirs()

        models.clear()
        loadBuiltinManifestEntries().forEach { models[it.id] = it }
        loadCustomEntries().forEach { spec ->
            if (spec.localFile.isFile && spec.localFile.length() > 0L) {
                models[spec.id] = spec
            }
        }
        loaded = true
    }

    @Synchronized
    fun reload() {
        loaded = false
        ensureLoaded()
    }

    @Synchronized
    fun getAllModels(): List<EnhanceModelSpec> {
        ensureLoaded()
        return ArrayList(models.values)
    }

    @Synchronized
    fun getCustomModels(): List<EnhanceModelSpec> {
        ensureLoaded()
        return models.values.filter { it.source == ModelSource.CUSTOM }
    }

    @Synchronized
    fun normalizeFamilyOrModelId(id: String?): String {
        ensureLoaded()
        val raw = id?.trim().orEmpty()
        if (raw.isEmpty()) {
            return defaultFamilyIdLocked()
        }
        models[raw]?.let { return it.familyId }
        if (models.values.any { it.familyId == raw }) {
            return raw
        }
        LEGACY_MODEL_ALIASES[raw]?.let { alias ->
            if (models.values.any { it.familyId == alias }) {
                return alias
            }
        }
        return raw
    }

    @Synchronized
    fun getModelFamilies(): List<EnhanceModelFamily> {
        ensureLoaded()
        val grouped = LinkedHashMap<String, MutableList<EnhanceModelSpec>>()
        for (spec in models.values) {
            if (spec.isInternalMonochromeCompanion) continue
            grouped.getOrPut(spec.familyId) { ArrayList() }.add(spec)
        }
        return grouped.entries.map { (famId, specs) ->
            val rep = specs.firstOrNull { it.scale == 2 } ?: specs.first()
            EnhanceModelFamily(
                id = famId,
                displayName = rep.familyName,
                displayNameZh = rep.familyNameZh,
                description = rep.description,
                descriptionZh = rep.descriptionZh,
                recommendedFor = rep.recommendedFor,
                source = rep.source,
                nativeScales = specs.map { it.scale }.distinct().sorted(),
            )
        }
    }

    @Synchronized
    fun findFamily(familyOrModelId: String?): EnhanceModelFamily? {
        val famId = normalizeFamilyOrModelId(familyOrModelId)
        val families = getModelFamilies()
        return families.firstOrNull { it.id == famId }
            ?: families.firstOrNull { it.id == defaultFamilyIdLocked() }
            ?: families.firstOrNull()
    }

    @JvmOverloads
    fun findFamilyDisplayName(familyOrModelId: String?, locale: Locale = Locale.getDefault()): String {
        return findFamily(familyOrModelId)?.localizedNameForLocale(locale)
            ?: (familyOrModelId ?: "")
    }

    /**
     * Returns the paired 1-channel monochrome Luma companion spec (e.g. `ehsr_v4_luma` for `ehsr_v4`)
     * matching [rgbSpec]'s native scale, or null if the family has no monochrome specialist.
     */
    @Synchronized
    fun findMonochromeCompanion(rgbSpec: EnhanceModelSpec): EnhanceModelSpec? {
        ensureLoaded()
        if (rgbSpec.isInternalMonochromeCompanion) return null
        val companionFamilyId = "${rgbSpec.familyId}_luma"
        return models.values.firstOrNull {
            it.familyId == companionFamilyId && it.scale == rgbSpec.scale
        }
    }

    @Synchronized
    fun resolveExecutionPlan(familyOrModelId: String?, targetScale: Int): ModelExecutionPlan? {
        ensureLoaded()
        if (models.isEmpty()) return null
        val scale = targetScale.coerceIn(2, 4)
        val famId = normalizeFamilyOrModelId(familyOrModelId)
        var specs = models.values.filter { it.familyId == famId }
        if (specs.isEmpty()) {
            val fallbackFamId = defaultFamilyIdLocked()
            specs = models.values.filter { it.familyId == fallbackFamId }
                .ifEmpty { listOf(models.values.first()) }
        }

        specs.firstOrNull { it.scale == scale }?.let { exact ->
            return ModelExecutionPlan.SinglePass(exact, scale)
        }
        if (scale in 2..3) {
            specs.firstOrNull { it.scale == 4 }?.let { model4x ->
                return ModelExecutionPlan.SinglePass(model4x, scale)
            }
        }
        if (scale in 3..4) {
            specs.firstOrNull { it.scale == 2 }?.let { model2x ->
                return ModelExecutionPlan.TwoPass2x(model2x, scale)
            }
        }
        val first = specs.first()
        return ModelExecutionPlan.SinglePass(first, first.scale)
    }

    @Synchronized
    fun findModel(modelId: String?): EnhanceModelSpec? {
        ensureLoaded()
        if (!modelId.isNullOrBlank()) {
            val clean = modelId.trim()
            models[clean]?.let { return it }
            val byFamily = models.values.filter { it.familyId == clean }
            if (byFamily.isNotEmpty()) {
                return byFamily.firstOrNull { it.scale == 2 } ?: byFamily.first()
            }
            LEGACY_MODEL_ALIASES[clean]?.let { alias ->
                val aliased = models.values.filter { it.familyId == alias }
                if (aliased.isNotEmpty()) {
                    return aliased.firstOrNull { it.scale == 2 } ?: aliased.first()
                }
            }
        }
        return models.values.firstOrNull { it.isDefault } ?: models.values.firstOrNull()
    }

    private fun defaultFamilyIdLocked(): String {
        return models.values.firstOrNull { it.isDefault }?.familyId
            ?: models.values.firstOrNull()?.familyId
            ?: EnhanceConfig.DEFAULT_MODEL_ID
    }

    /**
     * Ensures the backing `.onnx` file for [spec] exists on local storage and matches its manifest SHA-256
     * (for built-in assets, unpacks lazily from APK assets if missing or corrupted).
     */
    fun ensureModelFileReady(spec: EnhanceModelSpec): File {
        if (spec.source == ModelSource.CUSTOM) {
            check(spec.localFile.isFile && spec.localFile.length() > 0L) {
                "Custom model file missing: ${spec.localFile.absolutePath}"
            }
            return spec.localFile
        }

        val target = spec.localFile
        if (target.isFile && target.length() == spec.sizeBytes &&
            (spec.sha256.isBlank() || computeSha256(target).equals(spec.sha256, ignoreCase = true))
        ) {
            return target
        }

        val opener = assetOpener
            ?: throw IllegalStateException("No assetOpener available to unpack ${spec.assetPath}")
        val assetPath = spec.assetPath
            ?: throw IllegalStateException("Built-in model ${spec.id} has no assetPath")

        target.parentFile?.mkdirs()
        val tmpFile = File(target.parentFile, "${target.name}.tmp")
        opener(assetPath).use { input ->
            FileOutputStream(tmpFile).use { output ->
                val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
                while (true) {
                    val read = input.read(buffer)
                    if (read <= 0) break
                    output.write(buffer, 0, read)
                }
            }
        }

        val actualSha = computeSha256(tmpFile)
        if (spec.sha256.isNotBlank() && !actualSha.equals(spec.sha256, ignoreCase = true)) {
            tmpFile.delete()
            throw IllegalStateException(
                "Built-in model ${spec.id} SHA-256 mismatch: expected=${spec.sha256}, actual=$actualSha"
            )
        }

        if (target.exists()) {
            target.delete()
        }
        if (!tmpFile.renameTo(target)) {
            tmpFile.copyTo(target, overwrite = true)
            tmpFile.delete()
        }
        return target
    }

    /**
     * Imports a user-selected `.onnx` file from Android SAF [Uri].
     */
    fun importCustomModel(contentResolver: ContentResolver, uri: Uri): ModelImportResult {
        if (!QnnRuntimeEnv.isRuntimeSupportedSdk()) {
            return ModelImportResult.Failure("Requires Android 7.0 (API 24) or higher for ONNX runtime")
        }

        var displayName = uri.lastPathSegment ?: "custom_sr_2x.onnx"
        var declaredSize = -1L
        try {
            contentResolver.query(
                uri,
                arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE),
                null,
                null,
                null,
            )?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (nameIdx >= 0) {
                        cursor.getString(nameIdx)?.takeIf { it.isNotBlank() }?.let { displayName = it }
                    }
                    val sizeIdx = cursor.getColumnIndex(OpenableColumns.SIZE)
                    if (sizeIdx >= 0 && !cursor.isNull(sizeIdx)) {
                        declaredSize = cursor.getLong(sizeIdx)
                    }
                }
            }
        } catch (t: Throwable) {
            EnhanceLog.w("SAF metadata query failed for $uri", t)
        }

        if (declaredSize > MAX_CUSTOM_MODEL_BYTES) {
            val sizeMb = declaredSize / (1024L * 1024L)
            return ModelImportResult.Failure(
                "Model file too large (${sizeMb} MB); maximum supported size is 100 MB"
            )
        }

        val inputStream = try {
            contentResolver.openInputStream(uri)
        } catch (t: Throwable) {
            return ModelImportResult.Failure("Failed to open selected file: ${t.message}")
        } ?: return ModelImportResult.Failure("Cannot open selected file stream")

        return inputStream.use { stream ->
            importCustomModelStream(stream, displayName, declaredSize)
        }
    }

    /**
     * Testable core custom-model import flow: enforces `<= 100 MB`, validates static 2x FP32 ONNX
     * contract via [ModelHeaderInspector], stores under `customDir`, and persists `custom_models.json`.
     */
    fun importCustomModelStream(
        inputStream: InputStream,
        displayName: String,
        declaredSizeBytes: Long = -1L,
    ): ModelImportResult {
        ensureLoaded()
        if (declaredSizeBytes > MAX_CUSTOM_MODEL_BYTES) {
            val sizeMb = declaredSizeBytes / (1024L * 1024L)
            return ModelImportResult.Failure(
                "Model file too large (${sizeMb} MB); maximum supported size is 100 MB"
            )
        }

        customDir.mkdirs()
        val tmpFile = File(customDir, "import_${System.nanoTime()}.onnx.tmp")
        val digest = MessageDigest.getInstance("SHA-256")
        var totalBytes = 0L

        try {
            FileOutputStream(tmpFile).use { out ->
                val buffer = ByteArray(16 * 1024)
                while (true) {
                    val read = inputStream.read(buffer)
                    if (read <= 0) break
                    totalBytes += read
                    if (totalBytes > MAX_CUSTOM_MODEL_BYTES) {
                        return ModelImportResult.Failure(
                            "Model file exceeds 100 MB limit; import aborted"
                        )
                    }
                    digest.update(buffer, 0, read)
                    out.write(buffer, 0, read)
                }
            }

            if (totalBytes <= 0L) {
                return ModelImportResult.Failure("Selected file is empty")
            }

            val header = try {
                headerInspector.inspect(tmpFile)
            } catch (t: Throwable) {
                return ModelImportResult.Failure(
                    "Invalid or unreadable ONNX file: ${t.message ?: t.javaClass.simpleName}"
                )
            }

            val validation = validateTensorContract(header)
            if (validation is ModelValidationResult.Invalid) {
                return ModelImportResult.Failure(validation.reason)
            }
            val valid = validation as ModelValidationResult.Valid

            val sha256 = digest.digest().joinToString("") { "%02x".format(Locale.US, it) }
            val cleanBaseName = stripOnnxExtension(displayName).ifBlank { "custom_2x" }
            val modelId = "custom_${sha256.take(8)}_${QnnRuntimeEnv.sanitizeToken(cleanBaseName).take(24)}"
            val destFile = File(customDir, "$modelId.onnx")

            if (destFile.exists()) {
                destFile.delete()
            }
            if (!tmpFile.renameTo(destFile)) {
                tmpFile.copyTo(destFile, overwrite = true)
                tmpFile.delete()
            }

            val spec = EnhanceModelSpec(
                id = modelId,
                displayName = cleanBaseName,
                displayNameZh = cleanBaseName,
                description = "Custom ${valid.scale}x ONNX model (${valid.tileSize}x${valid.tileSize})",
                descriptionZh = "用户导入 ${valid.scale}× ONNX 模型 (${valid.tileSize}×${valid.tileSize})",
                source = ModelSource.CUSTOM,
                assetPath = null,
                localFile = destFile,
                architecture = "Custom ONNX",
                scale = valid.scale,
                tileSize = valid.tileSize,
                overlap = EnhanceModelSpec.DEFAULT_OVERLAP,
                sizeBytes = totalBytes,
                sha256 = sha256,
                isDefault = false,
                familyId = modelId,
                familyName = cleanBaseName,
                familyNameZh = cleanBaseName,
                recommendedFor = EnhanceModelSpec.RECOMMENDED_BOTH,
            )

            synchronized(this) {
                models[modelId] = spec
                saveCustomEntriesLocked()
            }
            return ModelImportResult.Success(spec)
        } finally {
            if (tmpFile.exists()) {
                tmpFile.delete()
            }
        }
    }

    @Synchronized
    fun deleteCustomModel(modelId: String): Boolean {
        ensureLoaded()
        val existing = models[modelId] ?: return false
        if (existing.source != ModelSource.CUSTOM) return false

        models.remove(modelId)
        if (existing.localFile.exists()) {
            existing.localFile.delete()
        }
        deleteEpCacheForModel(modelId)
        saveCustomEntriesLocked()
        return true
    }

    fun getEpCacheDir(): File {
        epCacheDir.mkdirs()
        return epCacheDir
    }

    fun getEpContextFile(cacheKey: String): File = File(getEpCacheDir(), "${cacheKey}_ctx.onnx")

    fun pruneStaleEpCacheForModel(modelId: String, currentCacheKey: String) {
        val dir = getEpCacheDir()
        val modelPrefix = "${QnnRuntimeEnv.sanitizeToken(modelId)}_"
        val files = dir.listFiles() ?: return
        for (file in files) {
            val name = file.name
            if (file.isFile && name.startsWith(modelPrefix) && !name.startsWith(currentCacheKey)) {
                file.delete()
            }
        }
    }

    fun deleteEpCacheForKey(cacheKey: String) {
        val dir = getEpCacheDir()
        val files = dir.listFiles() ?: return
        for (file in files) {
            if (file.isFile && file.name.startsWith(cacheKey)) {
                file.delete()
            }
        }
    }

    fun deleteEpCacheForModel(modelId: String) {
        val dir = getEpCacheDir()
        val modelPrefix = "${QnnRuntimeEnv.sanitizeToken(modelId)}_"
        val files = dir.listFiles() ?: return
        for (file in files) {
            if (file.isFile && file.name.startsWith(modelPrefix)) {
                file.delete()
            }
        }
    }

    fun clearAllEpCache(): Int {
        val dir = getEpCacheDir()
        var deleted = 0
        dir.listFiles()?.forEach { file ->
            if (file.deleteRecursively()) {
                deleted++
            }
        }
        return deleted
    }

    fun epCacheSizeBytes(): Long {
        val dir = getEpCacheDir()
        val files = dir.listFiles() ?: return 0L
        var total = 0L
        for (file in files) {
            if (file.isFile) {
                total += file.length()
            }
        }
        return total
    }

    private fun cleanExpiredTempDirs() {
        epCacheDir.listFiles()?.forEach { child ->
            if (child.isDirectory && child.name.startsWith("tmp_")) {
                child.deleteRecursively()
            }
        }
    }

    private fun loadBuiltinManifestEntries(): List<EnhanceModelSpec> {
        val opener = assetOpener ?: return emptyList()
        val jsonText = try {
            opener(BUILTIN_MANIFEST_ASSET).use { stream ->
                String(stream.readBytes(), StandardCharsets.UTF_8)
            }
        } catch (t: Throwable) {
            EnhanceLog.e("Failed to read $BUILTIN_MANIFEST_ASSET", t)
            return emptyList()
        }
        return parseBuiltinManifestJson(jsonText, builtinDir)
    }

    private fun loadCustomEntries(): List<EnhanceModelSpec> {
        if (!customIndexFile.isFile) return emptyList()
        return try {
            val text = customIndexFile.readText(StandardCharsets.UTF_8)
            val arr = JSON.parseArray(text) ?: return emptyList()
            val result = ArrayList<EnhanceModelSpec>(arr.size)
            for (i in 0 until arr.size) {
                val obj = arr.getJSONObject(i) ?: continue
                val id = obj.getString("id")?.takeIf { it.isNotBlank() } ?: continue
                val fileName = obj.getString("fileName")?.takeIf { it.isNotBlank() } ?: "$id.onnx"
                val file = File(customDir, fileName)
                val name = obj.getString("displayName").orEmpty().ifBlank { id }
                result.add(
                    EnhanceModelSpec(
                        id = id,
                        displayName = name,
                        displayNameZh = name,
                        description = obj.getString("description").orEmpty(),
                        descriptionZh = obj.getString("descriptionZh").orEmpty(),
                        source = ModelSource.CUSTOM,
                        assetPath = null,
                        localFile = file,
                        architecture = obj.getString("architecture").orEmpty().ifBlank { "Custom ONNX" },
                        scale = obj.getIntValue("scale").let { if (it > 0) it else EnhanceConfig.FIXED_SCALE },
                        tileSize = obj.getIntValue("tileSize").let {
                            if (it > 0) it else EnhanceModelSpec.DEFAULT_TILE_SIZE
                        },
                        overlap = obj.getIntValue("overlap").let {
                            if (it > 0) it else EnhanceModelSpec.DEFAULT_OVERLAP
                        },
                        sizeBytes = obj.getLongValue("sizeBytes"),
                        sha256 = obj.getString("sha256").orEmpty(),
                        isDefault = false,
                        familyId = id,
                        familyName = name,
                        familyNameZh = name,
                        recommendedFor = EnhanceModelSpec.RECOMMENDED_BOTH,
                    )
                )
            }
            result
        } catch (t: Throwable) {
            EnhanceLog.w("Failed to parse $CUSTOM_INDEX_FILENAME", t)
            emptyList()
        }
    }

    private fun saveCustomEntriesLocked() {
        customDir.mkdirs()
        val arr = JSONArray()
        for (spec in models.values) {
            if (spec.source != ModelSource.CUSTOM) continue
            val obj = JSONObject()
            obj["id"] = spec.id
            obj["displayName"] = spec.displayName
            obj["description"] = spec.description
            obj["descriptionZh"] = spec.descriptionZh
            obj["fileName"] = spec.localFile.name
            obj["architecture"] = spec.architecture
            obj["scale"] = spec.scale
            obj["tileSize"] = spec.tileSize
            obj["overlap"] = spec.overlap
            obj["sizeBytes"] = spec.sizeBytes
            obj["sha256"] = spec.sha256
            arr.add(obj)
        }
        val tmpFile = File(customDir, "$CUSTOM_INDEX_FILENAME.tmp")
        tmpFile.writeText(JSON.toJSONString(arr, SerializerFeature.PrettyFormat), StandardCharsets.UTF_8)
        if (customIndexFile.exists()) {
            customIndexFile.delete()
        }
        if (!tmpFile.renameTo(customIndexFile)) {
            tmpFile.copyTo(customIndexFile, overwrite = true)
            tmpFile.delete()
        }
    }

    companion object {
        const val BUILTIN_MANIFEST_ASSET = "enhance_models/manifest.json"
        const val CUSTOM_INDEX_FILENAME = "custom_models.json"
        const val MAX_CUSTOM_MODEL_BYTES = 100L * 1024L * 1024L
        const val MIN_TILE_SIZE = 64
        const val MAX_TILE_SIZE = 1024

        private val LEGACY_MODEL_ALIASES = mapOf(
            "realesr_animevideov3_x2" to "animevideo_v3",
            "animejanai_hd_v3_compact_x2" to "animejanai_compact",
        )

        @JvmStatic
        fun parseBuiltinManifestJson(jsonText: String, builtinDir: File): List<EnhanceModelSpec> {
            val root = JSON.parseObject(jsonText) ?: return emptyList()
            val arr = root.getJSONArray("models") ?: return emptyList()
            val list = ArrayList<EnhanceModelSpec>(arr.size)
            for (i in 0 until arr.size) {
                val obj = arr.getJSONObject(i) ?: continue
                val id = obj.getString("id")?.takeIf { it.isNotBlank() } ?: continue
                val assetPath = obj.getString("assetPath")?.takeIf { it.isNotBlank() } ?: continue
                val assetFileName = File(assetPath).name
                val displayName = obj.getString("displayName").orEmpty().ifBlank { id }
                val displayNameZh = obj.getString("displayNameZh").orEmpty()
                list.add(
                    EnhanceModelSpec(
                        id = id,
                        displayName = displayName,
                        displayNameZh = displayNameZh,
                        description = obj.getString("description").orEmpty(),
                        descriptionZh = obj.getString("descriptionZh").orEmpty(),
                        source = ModelSource.BUILTIN,
                        assetPath = assetPath,
                        localFile = File(builtinDir, assetFileName),
                        architecture = obj.getString("architecture").orEmpty(),
                        scale = obj.getIntValue("scale").let { if (it in 2..4) it else EnhanceConfig.FIXED_SCALE },
                        tileSize = obj.getIntValue("tileSize").let {
                            if (it > 0) it else EnhanceModelSpec.DEFAULT_TILE_SIZE
                        },
                        overlap = obj.getIntValue("overlap").let {
                            if (it > 0) it else EnhanceModelSpec.DEFAULT_OVERLAP
                        },
                        sizeBytes = obj.getLongValue("sizeBytes"),
                        sha256 = obj.getString("sha256").orEmpty(),
                        author = obj.getString("author").orEmpty(),
                        license = obj.getString("license").orEmpty(),
                        sourceUrl = obj.getString("sourceUrl").orEmpty(),
                        isDefault = obj.getBooleanValue("isDefault"),
                        familyId = obj.getString("familyId").orEmpty().ifBlank { id },
                        familyName = obj.getString("familyName").orEmpty().ifBlank { displayName },
                        familyNameZh = obj.getString("familyNameZh").orEmpty().ifBlank { displayNameZh },
                        recommendedFor = obj.getString("recommendedFor").orEmpty().ifBlank {
                            EnhanceModelSpec.RECOMMENDED_BOTH
                        },
                    )
                )
            }
            return list
        }

        /**
         * Enforces the unified ONNX contract for NPU super-resolution models:
         * single 4D static square RGB input in NCHW `[1, 3, H, H]` or NHWC `[1, H, H, 3]`
         * (`64 <= H <= 1024`, FP32 / FP16 / UINT8) -> single 4D output at `s*H` (`s in 2..4`).
         */
        @JvmStatic
        fun validateTensorContract(header: ParsedModelHeader): ModelValidationResult {
            if (header.inputCount != 1 || header.outputCount != 1) {
                return ModelValidationResult.Invalid(
                    "Model must have 1 input and 1 output (found ${header.inputCount} in / ${header.outputCount} out)"
                )
            }
            val validInType = header.inputIsFloat || header.inputIsFloat16 || header.inputIsUint8
            val validOutType = header.outputIsFloat || header.outputIsFloat16 || header.outputIsUint8
            if (!validInType || !validOutType) {
                return ModelValidationResult.Invalid(
                    "Model input and output tensors must be FP32 FLOAT, FP16 FLOAT16, or UINT8"
                )
            }
            val inShape = header.inputShape
            val outShape = header.outputShape
            if (inShape.size != 4 || outShape.size != 4) {
                return ModelValidationResult.Invalid(
                    "Model input/output must be 4D NCHW/NHWC tensors (got ${inShape.size}D -> ${outShape.size}D)"
                )
            }
            if (inShape.any { it <= 0L } || outShape.any { it <= 0L }) {
                return ModelValidationResult.Invalid(
                    "Dynamic tensor dimensions are not supported (${inShape.contentToString()}); please export a static shape such as [1, 3, 256, 256]"
                )
            }
            val inIsNchw = inShape[0] == 1L && inShape[1] == 3L
            val inIsNhwcRgb = inShape[0] == 1L && inShape[3] == 3L && !inIsNchw
            val inIsNhwcLuma = inShape[0] == 1L && inShape[3] == 1L && header.inputIsUint8 && inShape[1] >= MIN_TILE_SIZE
            val inIsNhwc = inIsNhwcRgb || inIsNhwcLuma
            val outIsNchw = outShape[0] == 1L && outShape[1] == 3L
            val outIsNhwcRgb = outShape[0] == 1L && outShape[3] == 3L && !outIsNchw
            val outIsNhwcLuma = outShape[0] == 1L && outShape[3] == 1L && header.outputIsUint8 && outShape[1] >= MIN_TILE_SIZE
            val outIsNhwc = outIsNhwcRgb || outIsNhwcLuma
            if ((!inIsNchw && !inIsNhwc) || (!outIsNchw && !outIsNhwc) || (inIsNhwcLuma != outIsNhwcLuma)) {
                return ModelValidationResult.Invalid(
                    "Expected NCHW [1, 3, H, W], NHWC [1, H, W, 3] RGB, or NHWC [1, H, W, 1] UINT8 Luma tensors, got ${inShape.contentToString()} -> ${outShape.contentToString()}"
                )
            }
            val inH = if (inIsNhwc) inShape[1] else inShape[2]
            val inW = if (inIsNhwc) inShape[2] else inShape[3]
            if (inH != inW) {
                return ModelValidationResult.Invalid(
                    "Static tile input must be square (H == W), got ${inH}x${inW}"
                )
            }
            if (inH < MIN_TILE_SIZE || inH > MAX_TILE_SIZE) {
                return ModelValidationResult.Invalid(
                    "Input tile size $inH is out of supported range [$MIN_TILE_SIZE, $MAX_TILE_SIZE]"
                )
            }
            val outH = if (outIsNhwc) outShape[1] else outShape[2]
            val outW = if (outIsNhwc) outShape[2] else outShape[3]
            val scaleLong = if (inH > 0L) outH / inH else 0L
            if (outH != outW || outH % inH != 0L || scaleLong !in 2L..4L) {
                val ratioDesc = if (outH % inH == 0L) "${outH / inH}x" else "${outH.toFloat() / inH.toFloat()}x"
                return ModelValidationResult.Invalid(
                    "Model upscale factor is $ratioDesc (${inH}x${inW} -> ${outH}x${outW}); only 2x/3x/4x models are supported"
                )
            }
            return ModelValidationResult.Valid(tileSize = inH.toInt(), scale = scaleLong.toInt())
        }

        @JvmStatic
        fun computeEpContextCacheKey(
            spec: EnhanceModelSpec,
            socIdentifier: String,
            ortVersion: String,
        ): String {
            val idToken = QnnRuntimeEnv.sanitizeToken(spec.id)
            val shaPrefix = spec.sha256.take(8).ifBlank { "nosha" }.lowercase(Locale.US)
            val socToken = QnnRuntimeEnv.sanitizeToken(socIdentifier)
            val ortToken = QnnRuntimeEnv.sanitizeToken(ortVersion)
            return "${idToken}_${shaPrefix}_${socToken}_${ortToken}_htp_v3"
        }
        @JvmStatic
        fun computeSha256(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            FileInputStream(file).use { input ->
                val buf = ByteArray(16 * 1024)
                while (true) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    digest.update(buf, 0, read)
                }
            }
            return digest.digest().joinToString("") { "%02x".format(Locale.US, it) }
        }

        private fun stripOnnxExtension(name: String): String {
            val fileName = File(name).name
            return if (fileName.lowercase(Locale.US).endsWith(".onnx")) {
                fileName.dropLast(5)
            } else {
                fileName
            }
        }
    }
}

private object DefaultModelHeaderInspector : ModelHeaderInspector {
    override fun inspect(modelFile: File): ParsedModelHeader {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            Api24OrtModelHeaderInspector.inspect(modelFile)
        } else {
            throw IllegalStateException("ONNX Runtime requires Android API 24+")
        }
    }
}

@RequiresApi(Build.VERSION_CODES.N)
private object Api24OrtModelHeaderInspector {
    fun inspect(modelFile: File): ParsedModelHeader {
        val env = OrtEnvironment.getEnvironment()
        OrtSession.SessionOptions().use { opts ->
            // Pure CPU + NO_OPT: reads graph metadata immediately without triggering QNN compilation.
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT)
            opts.setIntraOpNumThreads(1)
            env.createSession(modelFile.absolutePath, opts).use { session ->
                val inEntries = session.inputInfo.entries.toList()
                val outEntries = session.outputInfo.entries.toList()
                val inTensorInfo = inEntries.firstOrNull()?.value?.info as? TensorInfo
                val outTensorInfo = outEntries.firstOrNull()?.value?.info as? TensorInfo
                val inType = inTensorInfo?.onnxType
                val outType = outTensorInfo?.onnxType
                return ParsedModelHeader(
                    inputCount = session.numInputs.toInt(),
                    outputCount = session.numOutputs.toInt(),
                    inputIsFloat = inType == TensorInfo.OnnxTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    outputIsFloat = outType == TensorInfo.OnnxTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    inputShape = inTensorInfo?.shape ?: LongArray(0),
                    outputShape = outTensorInfo?.shape ?: LongArray(0),
                    inputIsFloat16 = inType == TensorInfo.OnnxTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    outputIsFloat16 = outType == TensorInfo.OnnxTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    inputIsUint8 = inType == TensorInfo.OnnxTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                    outputIsUint8 = outType == TensorInfo.OnnxTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                )
            }
        }
    }
}
