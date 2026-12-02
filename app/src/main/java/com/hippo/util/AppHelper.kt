/*
 * Copyright 2015 Hippo Seven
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
package com.hippo.util

import android.app.Activity
import android.app.Dialog
import android.app.Service
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.net.Uri
import android.text.TextUtils
import android.view.View
import android.view.inputmethod.InputMethodManager
import android.widget.Toast
import com.hippo.ehviewer.R
import java.lang.RuntimeException

class AppHelper {
    private fun isWifiProxy(context: Context?): Boolean {
        var proxyPort: Int

        var proxyAddress = System.getProperty("http.proxyHost")
        val portStr = System.getProperty("http.proxyPort")
        proxyPort = (if (portStr != null) portStr else "-1").toInt()

        return (!TextUtils.isEmpty(proxyAddress)) && (proxyPort != -1)
    }

    companion object {
        @JvmStatic
        fun sendEmail(
            from: Activity, address: String,
            subject: String?, text: String?
        ) {
            val i = Intent(Intent.ACTION_SENDTO)
            i.setData(Uri.parse("mailto:$address"))
            if (subject != null) {
                i.putExtra(Intent.EXTRA_SUBJECT, subject)
            }
            if (text != null) {
                i.putExtra(Intent.EXTRA_TEXT, text)
            }

            try {
                from.startActivity(i)
            } catch (e: Throwable) {
                ExceptionUtils.throwIfFatal(e)
                Toast.makeText(from, R.string.error_cant_find_activity, Toast.LENGTH_SHORT).show()
            }
        }

        @JvmStatic
        fun share(from: Activity, text: String?): Boolean {
            val sendIntent = Intent()
            sendIntent.setAction(Intent.ACTION_SEND)
            sendIntent.putExtra(Intent.EXTRA_TEXT, text)
            sendIntent.setType("text/plain")
            val chooser = Intent.createChooser(sendIntent, from.getString(R.string.share))

            try {
                from.startActivity(chooser)
                return true
            } catch (e: Throwable) {
                ExceptionUtils.throwIfFatal(e)
                Toast.makeText(from, R.string.error_cant_find_activity, Toast.LENGTH_SHORT).show()
                return false
            }
        }


        @JvmStatic
        fun showSoftInput(context: Context, view: View, requestFocus: Boolean = true) {
            if (requestFocus) {
                view.requestFocus()
            }
            val imm = context.getSystemService(Service.INPUT_METHOD_SERVICE) as InputMethodManager
            imm.showSoftInput(view, 0)
        }

        @JvmStatic
        fun hideSoftInput(activity: Activity) {
            val view = activity.currentFocus
            if (view != null) {
                val imm =
                    activity.getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
                imm.hideSoftInputFromWindow(view.windowToken, 0)
            }
        }

        @JvmStatic
        fun hideSoftInput(dialog: Dialog) {
            val view = dialog.currentFocus
            if (view != null) {
                val imm = dialog.context
                    .getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
                imm.hideSoftInputFromWindow(view.windowToken, 0)
            }
        }

        @JvmStatic
        fun copyPlainText(data: String?, context: Context) {
            // 获取系统剪贴板
            val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            // 创建一个剪贴数据集，包含一个普通文本数据条目（需要复制的数据）,其他的还有
            // newHtmlText、
            // newIntent、
            // newUri、
            // newRawUri
            val clipData = ClipData.newPlainText(null, data)

            // 把数据集设置（复制）到剪贴板
            clipboard.setPrimaryClip(clipData!!)
        }

        @JvmStatic
        fun checkVPN(context: Context): Boolean {
            val connectivityManager =
                context.getSystemService<ConnectivityManager>(ConnectivityManager::class.java)

            val network = connectivityManager.activeNetwork
            //don't know why always returns null:
            val networkInfo = connectivityManager.getNetworkInfo(network)
            val result =
                networkInfo != null && networkInfo.getType() == ConnectivityManager.TYPE_VPN
            if (result) {
                try {
                    Toast.makeText(context, R.string.network_remind, Toast.LENGTH_LONG).show()
                } catch (_: RuntimeException) {
                }
            }
            return !result
        }

        private val SUFFIX_SPLIT_REGEX = Regex("[._-]+")
        private val PRERELEASE_PREFIXES = listOf("alpha", "beta", "rc", "pre", "dev", "snapshot")

        private data class ParsedVersion(val core: List<Long>, val suffixTokens: List<String>, val suffixRank: Int)

        private fun parseVersion(raw: String?): ParsedVersion {
            val cleaned = raw.orEmpty().trim().let {
                if (it.startsWith('v', ignoreCase = true)) it.substring(1) else it
            }.substringBefore('+').trim()
            if (cleaned.isEmpty()) return ParsedVersion(listOf(0L), emptyList(), 0)
            val dashIndex = cleaned.indexOf('-')
            val coreStr = if (dashIndex >= 0) cleaned.substring(0, dashIndex) else cleaned
            val suffixStr = if (dashIndex >= 0) cleaned.substring(dashIndex + 1).trim() else ""
            val core = coreStr.split('.').map { it.takeWhile(Char::isDigit).toLongOrNull() ?: 0L }
            val tokens = if (suffixStr.isEmpty()) emptyList() else {
                suffixStr.split(SUFFIX_SPLIT_REGEX).filter { it.isNotEmpty() }
            }
            val rank = when {
                tokens.isEmpty() -> 0
                PRERELEASE_PREFIXES.any { tokens[0].lowercase().startsWith(it) } -> -1
                else -> 1
            }
            return ParsedVersion(core, tokens, rank)
        }

        private fun compareSuffixTokens(tokens1: List<String>, tokens2: List<String>): Int {
            val len = maxOf(tokens1.size, tokens2.size)
            for (i in 0 until len) {
                val t1 = tokens1.getOrNull(i)
                val t2 = tokens2.getOrNull(i)
                if (t1 == null) {
                    return if (tokens2.drop(i).all { it.toLongOrNull() == 0L }) 0 else -1
                }
                if (t2 == null) {
                    return if (tokens1.drop(i).all { it.toLongOrNull() == 0L }) 0 else 1
                }
                val n1 = t1.toLongOrNull()
                val n2 = t2.toLongOrNull()
                val cmp = if (n1 != null && n2 != null) n1.compareTo(n2) else t1.compareTo(t2, ignoreCase = true)
                if (cmp != 0) return if (cmp < 0) -1 else 1
            }
            return 0
        }

        /** Compares version strings including suffixed tags such as "2.0.2.10-enhance.2". */
        @JvmStatic
        fun compareVersion(version1: String?, version2: String?): Int {
            val v1 = parseVersion(version1)
            val v2 = parseVersion(version2)
            val coreLen = maxOf(v1.core.size, v2.core.size)
            for (i in 0 until coreLen) {
                val p1 = v1.core.getOrElse(i) { 0L }
                val p2 = v2.core.getOrElse(i) { 0L }
                if (p1 != p2) return if (p1 < p2) -1 else 1
            }
            if (v1.suffixRank != v2.suffixRank) {
                return if (v1.suffixRank < v2.suffixRank) -1 else 1
            }
            return compareSuffixTokens(v1.suffixTokens, v2.suffixTokens)
        }
    }
}
