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

import java.io.File
import java.util.Locale

enum class ModelSource {
    BUILTIN,
    CUSTOM,
}

/**
 * Metadata and runtime contract descriptor for a fixed-2x super-resolution ONNX model.
 */
data class EnhanceModelSpec(
    val id: String,
    val displayName: String,
    val displayNameZh: String,
    val description: String,
    val descriptionZh: String,
    val source: ModelSource,
    val assetPath: String?,
    val localFile: File,
    val architecture: String,
    val scale: Int = EnhanceConfig.FIXED_SCALE,
    val tileSize: Int = DEFAULT_TILE_SIZE,
    val overlap: Int = DEFAULT_OVERLAP,
    val sizeBytes: Long = 0L,
    val sha256: String = "",
    val author: String = "",
    val license: String = "",
    val sourceUrl: String = "",
    val isDefault: Boolean = false,
) {
    fun localizedName(isChinese: Boolean): String {
        return if (isChinese && displayNameZh.isNotBlank()) displayNameZh else displayName
    }

    @JvmOverloads
    fun localizedNameForLocale(locale: Locale = Locale.getDefault()): String {
        val isZh = locale.language.equals("zh", ignoreCase = true)
        return localizedName(isZh)
    }

    fun localizedDescription(isChinese: Boolean): String {
        return if (isChinese && descriptionZh.isNotBlank()) descriptionZh else description
    }

    @JvmOverloads
    fun localizedDescriptionForLocale(locale: Locale = Locale.getDefault()): String {
        val isZh = locale.language.equals("zh", ignoreCase = true)
        return localizedDescription(isZh)
    }

    companion object {
        const val DEFAULT_TILE_SIZE = 256
        const val DEFAULT_OVERLAP = 16
    }
}
