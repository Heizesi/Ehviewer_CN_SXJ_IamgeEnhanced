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

/**
 * Thread-safe diagnostic snapshot rendered by ReadFragment settings and debugging logs.
 */
data class EnhanceDiagnosticsSnapshot(
    val activeBackend: EnhanceBackend,
    val activeModelId: String?,
    val socName: String,
    val ortVersion: String,
    val lastInitMs: Long,
    val lastPageDurationMs: Long,
    val lastTileCount: Int,
    val lastCacheHit: Boolean,
    val epCacheBytes: Long,
    val imageCacheBytes: Long = 0L,
    val fallbackReason: String?,
    val lastSkipReason: String?,
    val completedPages: Long,
    val skippedPages: Long,
    val failedPages: Long,
)

class EnhanceDiagnostics {

    @Volatile
    private var activeBackend: EnhanceBackend = EnhanceBackend.DISABLED

    @Volatile
    private var activeModelId: String? = null

    @Volatile
    private var socName: String = "unknown"

    @Volatile
    private var ortVersion: String = "unknown"

    @Volatile
    private var lastInitMs: Long = 0L

    @Volatile
    private var lastPageDurationMs: Long = 0L

    @Volatile
    private var lastTileCount: Int = 0

    @Volatile
    private var lastCacheHit: Boolean = false

    @Volatile
    private var epCacheBytes: Long = 0L

    @Volatile
    private var imageCacheBytes: Long = 0L

    @Volatile
    private var fallbackReason: String? = null

    @Volatile
    private var lastSkipReason: String? = null

    private var completedPages: Long = 0L
    private var skippedPages: Long = 0L
    private var failedPages: Long = 0L

    @Synchronized
    fun recordEnvironment(socName: String, ortVersion: String) {
        this.socName = socName
        this.ortVersion = ortVersion
    }

    @Synchronized
    fun recordSessionInitialized(
        backend: EnhanceBackend,
        modelId: String?,
        initMs: Long,
        cacheHit: Boolean,
        epCacheBytes: Long,
        fallbackReason: String? = null,
    ) {
        this.activeBackend = backend
        this.activeModelId = modelId
        this.lastInitMs = initMs
        this.lastCacheHit = cacheHit
        this.epCacheBytes = epCacheBytes
        this.fallbackReason = fallbackReason
    }

    @Synchronized
    fun recordPageSuccess(durationMs: Long, tileCount: Int) {
        this.lastPageDurationMs = durationMs
        this.lastTileCount = tileCount
        this.completedPages++
    }

    @Synchronized
    fun recordPageSkipped(reason: GuardSkipReason) {
        this.lastSkipReason = reason.name
        this.skippedPages++
    }

    @Synchronized
    fun recordPageFailure(reason: String?) {
        if (!reason.isNullOrBlank()) {
            this.fallbackReason = reason
        }
        this.failedPages++
    }

    @Synchronized
    fun updateEpCacheBytes(bytes: Long) {
        this.epCacheBytes = bytes.coerceAtLeast(0L)
    }

    @Synchronized
    fun updateImageCacheBytes(bytes: Long) {
        this.imageCacheBytes = bytes.coerceAtLeast(0L)
    }

    @Synchronized
    fun clearSession() {
        this.activeBackend = EnhanceBackend.DISABLED
        this.activeModelId = null
    }

    @Synchronized
    fun snapshot(): EnhanceDiagnosticsSnapshot {
        return EnhanceDiagnosticsSnapshot(
            activeBackend = activeBackend,
            activeModelId = activeModelId,
            socName = socName,
            ortVersion = ortVersion,
            lastInitMs = lastInitMs,
            lastPageDurationMs = lastPageDurationMs,
            lastTileCount = lastTileCount,
            lastCacheHit = lastCacheHit,
            epCacheBytes = epCacheBytes,
            imageCacheBytes = imageCacheBytes,
            fallbackReason = fallbackReason,
            lastSkipReason = lastSkipReason,
            completedPages = completedPages,
            skippedPages = skippedPages,
            failedPages = failedPages,
        )
    }
}
