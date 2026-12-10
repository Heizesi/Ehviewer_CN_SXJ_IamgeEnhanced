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

import android.content.Context
import android.os.Build
import android.os.Process
import android.system.Os
import androidx.annotation.RequiresApi
import java.io.File
import java.util.Locale

/**
 * Probes Android ABI, SDK level, SoC identity, QNN `.so` availability, and injects
 * `ADSP_LIBRARY_PATH` so FastRPC can locate Hexagon HTP Skel binaries in `nativeLibraryDir`.
 */
object QnnRuntimeEnv {

    private const val LIB_QNN_HTP = "libQnnHtp.so"
    private const val LIB_QNN_GPU = "libQnnGpu.so"
    private const val LIB_QNN_SYSTEM = "libQnnSystem.so"
    private const val ADSP_DEFAULT_SUFFIX = "/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/vendor/dsp/cdsp"

    @Volatile
    private var adspEnvInjected = false

    @JvmStatic
    fun isRuntimeSupportedSdk(): Boolean = Build.VERSION.SDK_INT >= Build.VERSION_CODES.N

    @JvmStatic
    fun isArm64Process(): Boolean {
        val is64 = try {
            Process.is64Bit()
        } catch (_: Throwable) {
            true
        }
        if (!is64) return false
        val abis = try {
            Build.SUPPORTED_64_BIT_ABIS
        } catch (_: Throwable) {
            emptyArray()
        }
        return abis.any { it.equals("arm64-v8a", ignoreCase = true) }
    }

    @JvmStatic
    fun resolveSocIdentifier(): String {
        val rawSoc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Api31SocHelper.socModel()
        } else {
            ""
        }
        val cleaned = rawSoc.trim()
        if (cleaned.isNotEmpty() && !cleaned.equals("unknown", ignoreCase = true)) {
            return cleaned
        }
        val hw = safeBuildField { Build.HARDWARE }
        val board = safeBuildField { Build.BOARD }
        return "${hw}_${board}".ifBlank { "unknown_soc" }
    }

    @JvmStatic
    fun resolveSocManufacturer(): String {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val mfg = Api31SocHelper.socManufacturer().trim()
            if (mfg.isNotEmpty() && !mfg.equals("unknown", ignoreCase = true)) {
                return mfg
            }
        }
        return safeBuildField { Build.MANUFACTURER }
    }

    @JvmStatic
    fun sanitizeToken(raw: String): String {
        val sb = StringBuilder(raw.length)
        for (ch in raw) {
            if (ch.isLetterOrDigit() || ch == '_' || ch == '-' || ch == '.') {
                sb.append(ch.lowercaseChar())
            } else {
                sb.append('_')
            }
        }
        return sb.toString().trim('_').ifEmpty { "unknown" }
    }

    /**
     * Returns `false` if the device is clearly a non-Qualcomm SoC or emulator where QNN HTP/GPU
     * probes would waste startup time; returns `true` for Qualcomm and unidentified arm64 boards
     * so QNN can still be probed safely.
     */
    @JvmStatic
    fun shouldAttemptQnn(
        manufacturer: String = resolveSocManufacturer(),
        socIdentifier: String = resolveSocIdentifier(),
        hardware: String = safeBuildField { Build.HARDWARE },
        board: String = safeBuildField { Build.BOARD },
    ): Boolean {
        val combined = "$manufacturer $socIdentifier $hardware $board".lowercase(Locale.US)
        val nonQcomMarkers = listOf(
            "goldfish", "ranchu", "vbox", "emulator",
            "mediatek", "mt6", "dimensity",
            "exynos", "samsung_s5e", "s5e",
            "tensor", "gs101", "gs201", "zuma",
            "kirin", "hisilicon",
        )
        if (nonQcomMarkers.any { combined.contains(it) }) {
            return false
        }
        return true
    }

    @JvmStatic
    fun hasQnnHtpLibrary(context: Context): Boolean = hasNativeLib(context, LIB_QNN_HTP)

    @JvmStatic
    fun hasQnnGpuLibrary(context: Context): Boolean = hasNativeLib(context, LIB_QNN_GPU)

    @JvmStatic
    fun hasQnnSystemLibrary(context: Context): Boolean = hasNativeLib(context, LIB_QNN_SYSTEM)

    @JvmStatic
    fun resolveQnnLibraryPath(context: Context, fileName: String): String {
        val dir = context.applicationInfo?.nativeLibraryDir
        if (!dir.isNullOrBlank()) {
            val candidate = File(dir, fileName)
            if (candidate.isFile) {
                return candidate.absolutePath
            }
        }
        return fileName
    }

    @JvmStatic
    fun resolveQnnHtpPath(context: Context): String = resolveQnnLibraryPath(context, LIB_QNN_HTP)

    @JvmStatic
    fun resolveQnnGpuPath(context: Context): String = resolveQnnLibraryPath(context, LIB_QNN_GPU)

    @JvmStatic
    fun resolveQnnSystemPath(context: Context): String = resolveQnnLibraryPath(context, LIB_QNN_SYSTEM)

    @JvmStatic
    @Synchronized
    fun ensureAdspLibraryPath(context: Context): Boolean {
        if (adspEnvInjected) return true
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) return false

        val nativeLibDir = context.applicationInfo?.nativeLibraryDir
        if (nativeLibDir.isNullOrBlank()) {
            EnhanceLog.w("nativeLibraryDir is empty; cannot inject ADSP_LIBRARY_PATH")
            return false
        }

        val rawCurrent = try {
            Os.getenv("ADSP_LIBRARY_PATH")
        } catch (_: Throwable) {
            null
        }
        val current = rawCurrent?.trim()?.trim(';')
        val desired = if (current.isNullOrBlank()) {
            "$nativeLibDir;$ADSP_DEFAULT_SUFFIX"
        } else if (current.contains(nativeLibDir)) {
            current
        } else {
            "$nativeLibDir;$current;$ADSP_DEFAULT_SUFFIX"
        }

        return try {
            Os.setenv("ADSP_LIBRARY_PATH", desired, true)
            adspEnvInjected = true
            EnhanceLog.i("ADSP_LIBRARY_PATH configured: $desired")
            true
        } catch (t: Throwable) {
            EnhanceLog.w("Failed to set ADSP_LIBRARY_PATH", t)
            false
        }
    }

    private fun hasNativeLib(context: Context, fileName: String): Boolean {
        val dir = context.applicationInfo?.nativeLibraryDir ?: return false
        return File(dir, fileName).isFile
    }

    private inline fun safeBuildField(getter: () -> String?): String {
        return try {
            getter()?.trim().orEmpty()
        } catch (_: Throwable) {
            ""
        }
    }

    @RequiresApi(Build.VERSION_CODES.S)
    private object Api31SocHelper {
        @JvmStatic
        fun socModel(): String = Build.SOC_MODEL.orEmpty()

        @JvmStatic
        fun socManufacturer(): String = Build.SOC_MANUFACTURER.orEmpty()
    }
}
