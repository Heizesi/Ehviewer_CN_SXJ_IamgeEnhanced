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

import java.util.Locale

/**
 * Active ONNX Runtime execution backend in priority / fallback order.
 */
enum class EnhanceBackend(
    val labelEn: String,
    val labelZh: String,
    val isHardwareAccelerated: Boolean,
) {
    QNN_HTP(
        labelEn = "Hexagon NPU (FP16)",
        labelZh = "Hexagon NPU (FP16)",
        isHardwareAccelerated = true,
    ),
    QNN_GPU(
        labelEn = "Adreno GPU (QNN)",
        labelZh = "Adreno GPU (QNN)",
        isHardwareAccelerated = true,
    ),
    ORT_CPU(
        labelEn = "CPU Fallback (Slow)",
        labelZh = "CPU 兜底模式 (耗时较高)",
        isHardwareAccelerated = false,
    ),
    DISABLED(
        labelEn = "Disabled",
        labelZh = "未启用",
        isHardwareAccelerated = false,
    );

    @JvmOverloads
    fun localizedLabel(locale: Locale = Locale.getDefault()): String {
        val isZh = locale.language.equals("zh", ignoreCase = true)
        return if (isZh) labelZh else labelEn
    }
}
