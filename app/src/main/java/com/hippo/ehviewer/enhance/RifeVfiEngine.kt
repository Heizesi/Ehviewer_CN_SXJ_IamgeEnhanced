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

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.SystemClock
import androidx.annotation.RequiresApi
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Collections
import java.util.UUID
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Packed `384x384` bidirectional optical flow (`RGBA16F` = `du0, dv0, du1, dv1` normalized UV offsets)
 * and occlusion fusion mask (`R8` in `[0..255]`) produced by `Practical-RIFE v4.25-lite` for high-res
 * GPU (`EglEncoderSurface`) or C++ NEON backward warping.
 */
data class VfiFlowMaskField(
    val netSize: Int,
    val flowRgba16f: ByteBuffer,
    val maskR8: ByteBuffer,
    val meanAbsFlow: Float,
    val maxAbsFlow: Float,
    val backend: EnhanceBackend,
)

/**
 * Four-stage anime/CG anti-artifact gate policy for smart up-to-60fps frame interpolation.
 */
object VfiGatePolicy {
    /** Intervals `< 28 ms` (`> 35.7 fps`) are already smooth high-FPS and bypass VFI. */
    const val MIN_INTERP_INTERVAL_MS = 28

    /** Intervals `> 160 ms` represent deliberate anime static holds / pauses and must not jelly-morph. */
    const val MAX_INTERP_INTERVAL_MS = 160

    /** Hard scene-cut thresholds combining `8x8` dirty-block fraction and 64-bit perceptual hash Hamming distance. */
    const val SCENE_CUT_DIRTY_FRACTION = 0.65f
    const val SCENE_CUT_HAMMING_BITS = 22
    const val GLOBAL_FLASH_DIRTY_FRACTION = 0.88f
    const val GLOBAL_FLASH_HAMMING_BITS = 16

    /** Post-flow sanity threshold: reject if mean screen-wide displacement exceeds 18% of canvas in 1 frame. */
    const val MAX_SAFE_MEAN_ABS_FLOW = 0.18f

    /**
     * Resolves integer temporal subdivision count (`1` = no VFI, `2` = 2x midpoint `t=0.5`,
     * `3` = 3x `t=1/3, 2/3` for 10–18fps GIF / anime-on-twos segments).
     */
    @JvmStatic
    fun resolveSubdivisions(intervalMs: Int): Int {
        return when {
            intervalMs < MIN_INTERP_INTERVAL_MS -> 1
            intervalMs <= 54 -> 2 // 18.5..35.7 fps -> 37..60 fps (e.g. 24fps -> 48fps, 30fps -> 60fps)
            intervalMs <= 110 -> 3 // 9..18.2 fps -> 27..54 fps (e.g. 100ms 10fps GIF -> 30fps, 83ms 12fps -> 36fps, 66ms 15fps -> 45fps)
            intervalMs <= MAX_INTERP_INTERVAL_MS -> 2 // 6.25..9 fps -> 12.5..18 fps gentle 2x smoothing
            else -> 1 // > 160 ms deliberate static pause -> keep crisp hold
        }
    }

    /**
     * Zero-cost pre-inference gate checking whether `(prevSrc, curSrc)` is a hard scene cut or zero-motion duplicate.
     */
    @JvmStatic
    @JvmOverloads
    fun shouldInterpolatePair(
        prevSrc: Bitmap,
        prevSignature: Long,
        curSrc: Bitmap,
        curSignature: Long,
        intervalMs: Int,
        format: Int = AnimHeader.FORMAT_WEBP,
        precomputedDiff: TemporalDiffResult? = null,
    ): Int {
        val subdivs = resolveSubdivisions(intervalMs)
        if (subdivs <= 1) return 1
        if (prevSrc.width != curSrc.width || prevSrc.height != curSrc.height) return 1

        val hamming = java.lang.Long.bitCount(prevSignature xor curSignature)
        val diff = precomputedDiff ?: TemporalFrameAnalyzer.analyzeDiff(
            curBitmap = curSrc,
            refBitmap = prevSrc,
            format = format,
            dx = 0,
            dy = 0,
            rfMargin = 0,
        )
        if (diff.isIdentical || diff.totalBlocks <= 0) {
            return 1
        }
        val dirtyFrac = diff.dirtyBlockCount.toFloat() / diff.totalBlocks.toFloat()
        if (dirtyFrac >= SCENE_CUT_DIRTY_FRACTION && hamming >= SCENE_CUT_HAMMING_BITS) {
            return 1
        }
        if (dirtyFrac >= GLOBAL_FLASH_DIRTY_FRACTION && hamming >= GLOBAL_FLASH_HAMMING_BITS) {
            return 1
        }
        return subdivs
    }

    @JvmStatic
    fun isFlowFieldSafe(field: VfiFlowMaskField): Boolean {
        return field.meanAbsFlow.isFinite() &&
            field.maxAbsFlow.isFinite() &&
            field.meanAbsFlow <= MAX_SAFE_MEAN_ABS_FLOW
    }
}

/**
 * Interface for low-res optical flow + occlusion mask estimation and high-res frame synthesis.
 */
interface FrameInterpolator : Closeable {
    fun estimateFlowAndMask(
        prevSrc: Bitmap,
        curSrc: Bitmap,
        timestep: Float,
        perfMode: String = EnhanceConfig.PERF_MODE_BURST,
        isCancelled: () -> Boolean = { false },
        onFirstCompileNotice: (() -> Unit)? = null,
    ): VfiFlowMaskField?

    fun estimateFlowAndMaskInto(
        prevSrc: Bitmap,
        curSrc: Bitmap,
        timestep: Float,
        dstFlowRgba16f: ByteBuffer?,
        dstMaskR8: ByteBuffer?,
        reusePreparedPair: Boolean = false,
        perfMode: String = EnhanceConfig.PERF_MODE_BURST,
        isCancelled: () -> Boolean = { false },
        onFirstCompileNotice: (() -> Unit)? = null,
    ): VfiFlowMaskField? {
        val raw = estimateFlowAndMask(prevSrc, curSrc, timestep, perfMode, isCancelled, onFirstCompileNotice)
            ?: return null
        val flowBytes = raw.netSize * raw.netSize * 4 * 2
        val maskBytes = raw.netSize * raw.netSize
        if (dstFlowRgba16f != null && dstMaskR8 != null &&
            dstFlowRgba16f.capacity() >= flowBytes && dstMaskR8.capacity() >= maskBytes &&
            (dstFlowRgba16f !== raw.flowRgba16f || dstMaskR8 !== raw.maskR8)
        ) {
            val srcFlow = raw.flowRgba16f.duplicate()
            srcFlow.position(0).limit(flowBytes)
            dstFlowRgba16f.clear()
            dstFlowRgba16f.put(srcFlow)
            dstFlowRgba16f.position(0).limit(flowBytes)

            val srcMask = raw.maskR8.duplicate()
            srcMask.position(0).limit(maskBytes)
            dstMaskR8.clear()
            dstMaskR8.put(srcMask)
            dstMaskR8.position(0).limit(maskBytes)

            return raw.copy(flowRgba16f = dstFlowRgba16f, maskR8 = dstMaskR8)
        }
        return raw
    }

    fun warpBlendCpuFallback(
        prevHighRes: Bitmap,
        curHighRes: Bitmap,
        field: VfiFlowMaskField,
        dstHighRes: Bitmap,
    ): Boolean = RifeVfiEngine.warpBlendBitmaps(prevHighRes, curHighRes, field, dstHighRes)

    fun releaseSession() {}
}

/**
 * Static-shape `[1, 7, 384, 384] -> [1, 5, 384, 384]` FP16 `Practical-RIFE v4.25-lite` NPU inference engine.
 *
 * Uses ONNX Runtime + Qualcomm QNN Execution Provider (`QNN_HTP -> QNN_GPU -> ORT_CPU`) with
 * atomic two-stage EPContext compilation caching under `noBackupFilesDir/enhance_qnn_cache/`.
 */
class RifeVfiEngine(
    context: Context,
    private val modelRegistry: EnhanceModelRegistry,
) : FrameInterpolator {

    private val appContext: Context = context.applicationContext

    private var cachedHolder: VfiSessionHolder? = null
    private var inputDirectBuf: ByteBuffer? = null
    private var rawOutDirectBuf: ByteBuffer? = null
    private var flowRgba16fBuf: ByteBuffer? = null
    private var maskR8Buf: ByteBuffer? = null
    private val flowStatsScratch = FloatArray(2)

    @Synchronized
    override fun estimateFlowAndMask(
        prevSrc: Bitmap,
        curSrc: Bitmap,
        timestep: Float,
        perfMode: String,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)?,
    ): VfiFlowMaskField? {
        return estimateFlowAndMaskInto(
            prevSrc = prevSrc,
            curSrc = curSrc,
            timestep = timestep,
            dstFlowRgba16f = null,
            dstMaskR8 = null,
            reusePreparedPair = false,
            perfMode = perfMode,
            isCancelled = isCancelled,
            onFirstCompileNotice = onFirstCompileNotice,
        )
    }

    @Synchronized
    override fun estimateFlowAndMaskInto(
        prevSrc: Bitmap,
        curSrc: Bitmap,
        timestep: Float,
        dstFlowRgba16f: ByteBuffer?,
        dstMaskR8: ByteBuffer?,
        reusePreparedPair: Boolean,
        perfMode: String,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)?,
    ): VfiFlowMaskField? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) return null
        if (prevSrc.isRecycled || curSrc.isRecycled || isCancelled()) return null
        return try {
            estimateWithApi24(
                prevSrc = prevSrc,
                curSrc = curSrc,
                timestep = timestep.coerceIn(0.05f, 0.95f),
                dstFlowRgba16f = dstFlowRgba16f,
                dstMaskR8 = dstMaskR8,
                reusePreparedPair = reusePreparedPair,
                perfMode = perfMode,
                isCancelled = isCancelled,
                onFirstCompileNotice = onFirstCompileNotice,
            )
        } catch (t: Throwable) {
            EnhanceLog.w("RifeVfiEngine.estimateFlowAndMask failed: ${t.message}")
            null
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun estimateWithApi24(
        prevSrc: Bitmap,
        curSrc: Bitmap,
        timestep: Float,
        dstFlowRgba16f: ByteBuffer?,
        dstMaskR8: ByteBuffer?,
        reusePreparedPair: Boolean,
        perfMode: String,
        isCancelled: () -> Boolean,
        onFirstCompileNotice: (() -> Unit)?,
    ): VfiFlowMaskField? {
        val holder = getOrCreateHolder(perfMode, onFirstCompileNotice) ?: return null
        if (isCancelled()) return null

        val netSize = holder.netSize
        val planePixels = netSize * netSize
        val flowCap = planePixels * 4 * 2
        val maskCap = planePixels

        val flowBuf = if (dstFlowRgba16f != null && dstFlowRgba16f.isDirect && dstFlowRgba16f.capacity() >= flowCap) {
            dstFlowRgba16f.clear()
            dstFlowRgba16f
        } else {
            ensureDirectBuffer(flowRgba16fBuf, flowCap).also { flowRgba16fBuf = it }
        }
        val maskBuf = if (dstMaskR8 != null && dstMaskR8.isDirect && dstMaskR8.capacity() >= maskCap) {
            dstMaskR8.clear()
            dstMaskR8
        } else {
            ensureDirectBuffer(maskR8Buf, maskCap).also { maskR8Buf = it }
        }

        if (holder is VfiDirectQnnHolder) {
            val ok = holder.runDirectPair(
                prevSrc = prevSrc,
                curSrc = curSrc,
                timestep = timestep,
                reuseRgbChannels = reusePreparedPair,
                dstFlowBuf = flowBuf,
                dstMaskBuf = maskBuf,
                outStats = flowStatsScratch,
            )
            if (!ok) return null
            flowBuf.position(0).limit(flowCap)
            maskBuf.position(0).limit(maskCap)
            return VfiFlowMaskField(
                netSize = netSize,
                flowRgba16f = flowBuf,
                maskR8 = maskBuf,
                meanAbsFlow = flowStatsScratch[0],
                maxAbsFlow = flowStatsScratch[1],
                backend = holder.backend,
            )
        }

        val inElemBytes = if (holder.inputFp16) 2 else 4
        val outElemBytes = if (holder.outputFp16) 2 else 4
        val canReuseInBuf = reusePreparedPair && inputDirectBuf != null &&
            inputDirectBuf!!.capacity() >= 7 * planePixels * inElemBytes
        val inBuf = ensureDirectBuffer(inputDirectBuf, 7 * planePixels * inElemBytes).also { inputDirectBuf = it }
        val outBuf = ensureDirectBuffer(rawOutDirectBuf, 5 * planePixels * outElemBytes).also { rawOutDirectBuf = it }

        val prepared = if (NativeAnimBridge.isAvailable()) {
            NativeAnimBridge.nativePrepareRifeInput(
                img0Bitmap = prevSrc,
                img1Bitmap = curSrc,
                netSize = netSize,
                timestep = timestep,
                dstDirectBuf = inBuf,
                dstIsFp16 = holder.inputFp16,
                reuseRgbChannels = canReuseInBuf,
            )
        } else {
            prepareRifeInputJvm(prevSrc, curSrc, netSize, timestep, inBuf, holder.inputFp16, canReuseInBuf)
        }
        if (!prepared || isCancelled()) return null

        if (!holder.runInference(inBuf, outBuf)) {
            return null
        }

        val unpacked = if (NativeAnimBridge.isAvailable()) {
            NativeAnimBridge.nativeUnpackRifeOutput(
                srcModelOutBuf = outBuf,
                srcIsFp16 = holder.outputFp16,
                netSize = netSize,
                dstFlowRgba16fBuf = flowBuf,
                dstMaskR8Buf = maskBuf,
                outFlowStats = flowStatsScratch,
            )
        } else {
            unpackRifeOutputJvm(outBuf, holder.outputFp16, netSize, flowBuf, maskBuf, flowStatsScratch)
        }
        if (!unpacked) return null

        flowBuf.position(0).limit(flowCap)
        maskBuf.position(0).limit(maskCap)
        return VfiFlowMaskField(
            netSize = netSize,
            flowRgba16f = flowBuf,
            maskR8 = maskBuf,
            meanAbsFlow = flowStatsScratch[0],
            maxAbsFlow = flowStatsScratch[1],
            backend = holder.backend,
        )
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun getOrCreateHolder(
        perfMode: String,
        onFirstCompileNotice: (() -> Unit)?,
    ): VfiSessionHolder? {
        val cleanPerf = when (perfMode) {
            EnhanceConfig.PERF_MODE_BALANCED -> EnhanceConfig.PERF_MODE_BALANCED
            EnhanceConfig.PERF_MODE_SUSTAINED_HIGH -> EnhanceConfig.PERF_MODE_SUSTAINED_HIGH
            else -> EnhanceConfig.PERF_MODE_BURST
        }
        val existing = cachedHolder
        if (existing != null) {
            if (existing.perfMode == cleanPerf) {
                return existing
            }
            if (existing is VfiDirectQnnHolder) {
                existing.updatePerfMode(cleanPerf)
                return existing
            }
        }
        existing?.close()
        cachedHolder = null

        val t0 = try {
            SystemClock.elapsedRealtime()
        } catch (_: Throwable) {
            System.currentTimeMillis()
        }

        val socId = QnnRuntimeEnv.resolveSocIdentifier()
        val canProbeQnn = QnnRuntimeEnv.isArm64Process() && QnnRuntimeEnv.shouldAttemptQnn()

        // Fast warm Direct QNN ION path: if ort_runtime_version.tag & *_o3_ctx.onnx exist, open direct_qnn_ion
        // without unpacking the 11.9 MiB .onnx asset or instantiating OrtSession!
        if (canProbeQnn && QnnRuntimeEnv.hasQnnHtpLibrary(appContext)) {
            val cachedOrtVer = readCachedOrtVersionTag()
            if (!cachedOrtVer.isNullOrBlank()) {
                QnnRuntimeEnv.ensureAdspLibraryPath(appContext)
                val safeSoc = QnnRuntimeEnv.sanitizeToken(socId)
                val safeOrt = QnnRuntimeEnv.sanitizeToken(cachedOrtVer)
                val cacheKey = "${VFI_MODEL_ID}_${VFI_MODEL_SHA256.take(12)}_${safeSoc}_${safeOrt}_o3"
                val ctxFile = modelRegistry.getEpContextFile(cacheKey)
                if (ctxFile.isFile && ctxFile.length() > 0L) {
                    val direct = tryCreateDirectQnnVfiHolder(ctxFile, cleanPerf)
                    if (direct != null) {
                        modelRegistry.pruneStaleEpCacheForModel(VFI_MODEL_ID, cacheKey)
                        cachedHolder = direct
                        val initMs = ((try { SystemClock.elapsedRealtime() } catch (_: Throwable) { System.currentTimeMillis() }) - t0).coerceAtLeast(0L)
                        EnhanceLog.i(
                            "VFI session ready: model=$VFI_MODEL_ID, backend=${direct.backend}, engine=${direct.engineTag}, " +
                                "size=${direct.netSize}, cacheHit=true, initMs=$initMs",
                        )
                        return direct
                    }
                }
            }
        }

        val modelFile = ensureAssetExtracted() ?: return null
        val env = OrtEnvironment.getEnvironment()
        val ortVersion = try {
            env.version
        } catch (_: Throwable) {
            "ort"
        }

        var directHolder: VfiSessionHolder? = null
        var session: OrtSession? = null
        var backend = EnhanceBackend.ORT_CPU
        var cacheHit = false

        if (canProbeQnn && QnnRuntimeEnv.hasQnnHtpLibrary(appContext)) {
            QnnRuntimeEnv.ensureAdspLibraryPath(appContext)
            val safeSoc = QnnRuntimeEnv.sanitizeToken(socId)
            val safeOrt = QnnRuntimeEnv.sanitizeToken(ortVersion)
            val cacheKey = "${VFI_MODEL_ID}_${VFI_MODEL_SHA256.take(12)}_${safeSoc}_${safeOrt}_o3"
            modelRegistry.pruneStaleEpCacheForModel(VFI_MODEL_ID, cacheKey)
            val ctxFile = modelRegistry.getEpContextFile(cacheKey)

            if (ctxFile.isFile && ctxFile.length() > 0L) {
                directHolder = tryCreateDirectQnnVfiHolder(ctxFile, cleanPerf)
                if (directHolder != null) {
                    backend = EnhanceBackend.QNN_HTP
                    cacheHit = true
                } else {
                    try {
                        session = createQnnHtpRuntimeSession(env, ctxFile, cleanPerf)
                        backend = EnhanceBackend.QNN_HTP
                        cacheHit = true
                    } catch (e: OrtException) {
                        EnhanceLog.w("Stale VFI QNN EPContext cache for $cacheKey; recompiling", e)
                        modelRegistry.deleteEpCacheForKey(cacheKey)
                    }
                }
            }

            if (directHolder == null && session == null) {
                try {
                    onFirstCompileNotice?.invoke()
                } catch (_: Throwable) {
                }
                val tmpDir = File(modelRegistry.getEpCacheDir(), "tmp_vfi_${UUID.randomUUID()}")
                try {
                    tmpDir.mkdirs()
                    val tmpCtx = File(tmpDir, "${cacheKey}_ctx.onnx")
                    createQnnHtpCompileSession(env, modelFile, tmpCtx, cleanPerf).use {
                        // Flush external QNN context .bin
                    }
                    if (!tmpCtx.isFile || tmpCtx.length() == 0L) {
                        throw OrtException("VFI EPContext file not generated")
                    }
                    moveFiles(tmpDir, modelRegistry.getEpCacheDir())
                    directHolder = tryCreateDirectQnnVfiHolder(ctxFile, cleanPerf)
                    if (directHolder == null) {
                        session = createQnnHtpRuntimeSession(env, ctxFile, cleanPerf)
                    }
                    backend = EnhanceBackend.QNN_HTP
                } catch (t: Throwable) {
                    EnhanceLog.w("VFI QNN_HTP unavailable, falling back: ${t.message}")
                    modelRegistry.deleteEpCacheForKey(cacheKey)
                    directHolder?.close()
                    directHolder = null
                    try {
                        session?.close()
                    } catch (_: Throwable) {
                    }
                    session = null
                } finally {
                    tmpDir.deleteRecursively()
                }
            }
        }

        if (directHolder == null && session == null && canProbeQnn && QnnRuntimeEnv.hasQnnGpuLibrary(appContext)) {
            try {
                session = createQnnGpuSession(env, modelFile)
                backend = EnhanceBackend.QNN_GPU
            } catch (t: Throwable) {
                EnhanceLog.w("VFI QNN_GPU unavailable, falling back to CPU: ${t.message}")
                session = null
            }
        }

        if (directHolder == null && session == null) {
            session = createCpuSession(env, modelFile)
            backend = EnhanceBackend.ORT_CPU
        }

        val holder: VfiSessionHolder = directHolder ?: VfiOrtHolder(env, checkNotNull(session), backend, cleanPerf)
        cachedHolder = holder
        val initMs = ((try { SystemClock.elapsedRealtime() } catch (_: Throwable) { System.currentTimeMillis() }) - t0).coerceAtLeast(0L)
        EnhanceLog.i(
            "VFI session ready: model=$VFI_MODEL_ID, backend=$backend, engine=${holder.engineTag}, " +
                "size=${holder.netSize}, cacheHit=$cacheHit, initMs=$initMs",
        )
        return holder
    }

    private fun tryCreateDirectQnnVfiHolder(ctxOnnxFile: File, perfMode: String): VfiDirectQnnHolder? {
        if (!QnnRuntimeEnv.hasQnnSystemLibrary(appContext) || !NativeQnnBridge.isNativeAvailable()) {
            return null
        }
        val ctxBinFile = NativeQnnBridge.resolvePureSingleEpContextBinary(ctxOnnxFile) ?: return null
        val htpPath = QnnRuntimeEnv.resolveQnnHtpPath(appContext)
        val sysPath = QnnRuntimeEnv.resolveQnnSystemPath(appContext)
        val perfProfileInt = NativeQnnBridge.perfModeToProfileInt(perfMode)
        return try {
            val opened = NativeQnnBridge.openRifeSession(
                htpPath = htpPath,
                sysPath = sysPath,
                ctxBinPath = ctxBinFile.absolutePath,
                perfProfile = perfProfileInt,
            ) ?: return null
            VfiDirectQnnHolder(opened, perfMode)
        } catch (t: Throwable) {
            EnhanceLog.w("Direct QNN HTP open failed for $VFI_MODEL_ID; falling back to ORT QNN EP", t)
            null
        }
    }

    private fun readCachedOrtVersionTag(): String? {
        return try {
            val tagFile = File(modelRegistry.getEpCacheDir(), "ort_runtime_version.tag")
            if (!tagFile.isFile) return null
            val text = tagFile.readText(Charsets.UTF_8).trim()
            val expectedPrefix = "${com.hippo.ehviewer.BuildConfig.VERSION_CODE}|"
            if (!text.startsWith(expectedPrefix)) return null
            text.substring(expectedPrefix.length).trim().takeIf { it.isNotEmpty() }
        } catch (_: Throwable) {
            null
        }
    }

    private fun ensureAssetExtracted(): File? {
        val dir = File(appContext.noBackupFilesDir, "enhance_models/builtin").apply { mkdirs() }
        val dst = File(dir, VFI_ASSET_FILENAME)
        if (dst.isFile && dst.length() == VFI_MODEL_SIZE_BYTES) {
            return dst
        }
        val tmp = File(dir, "$VFI_ASSET_FILENAME.tmp")
        return try {
            appContext.assets.open(VFI_ASSET_PATH).use { input ->
                FileOutputStream(tmp).use { output ->
                    input.copyTo(output, 64 * 1024)
                }
            }
            if (dst.exists()) dst.delete()
            if (!tmp.renameTo(dst)) {
                tmp.copyTo(dst, overwrite = true)
                tmp.delete()
            }
            dst.takeIf { it.isFile && it.length() > 0L }
        } catch (t: Throwable) {
            tmp.delete()
            EnhanceLog.w("Failed extracting VFI model asset $VFI_ASSET_PATH: ${t.message}")
            null
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun createQnnHtpCompileSession(
        env: OrtEnvironment,
        rawModelFile: File,
        tmpCtxOnnxFile: File,
        perfMode: String,
    ): OrtSession {
        val htpPath = QnnRuntimeEnv.resolveQnnHtpPath(appContext)
        OrtSession.SessionOptions().use { opts ->
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            opts.addConfigEntry("ep.context_enable", "1")
            opts.addConfigEntry("ep.context_embed_mode", "0")
            opts.addConfigEntry("ep.context_file_path", tmpCtxOnnxFile.absolutePath)
            opts.addQnn(
                mapOf(
                    "backend_path" to htpPath,
                    "htp_performance_mode" to perfMode,
                    "enable_htp_fp16_precision" to "1",
                    "htp_graph_finalization_optimization_mode" to "3",
                ),
            )
            return env.createSession(rawModelFile.absolutePath, opts)
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun createQnnHtpRuntimeSession(
        env: OrtEnvironment,
        ctxOnnxFile: File,
        perfMode: String,
    ): OrtSession {
        val htpPath = QnnRuntimeEnv.resolveQnnHtpPath(appContext)
        OrtSession.SessionOptions().use { opts ->
            opts.addQnn(
                mapOf(
                    "backend_path" to htpPath,
                    "htp_performance_mode" to perfMode,
                    "enable_htp_fp16_precision" to "1",
                ),
            )
            return env.createSession(ctxOnnxFile.absolutePath, opts)
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun createQnnGpuSession(env: OrtEnvironment, rawModelFile: File): OrtSession {
        val gpuPath = QnnRuntimeEnv.resolveQnnGpuPath(appContext)
        OrtSession.SessionOptions().use { opts ->
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            opts.addQnn(mapOf("backend_path" to gpuPath, "precision_mode" to "fp16"))
            return env.createSession(rawModelFile.absolutePath, opts)
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private fun createCpuSession(env: OrtEnvironment, rawModelFile: File): OrtSession {
        OrtSession.SessionOptions().use { opts ->
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            opts.setIntraOpNumThreads(4)
            return env.createSession(rawModelFile.absolutePath, opts)
        }
    }

    private fun moveFiles(srcDir: File, dstDir: File) {
        dstDir.mkdirs()
        srcDir.listFiles()?.forEach { f ->
            if (f.isFile) {
                val dst = File(dstDir, f.name)
                if (dst.exists()) dst.delete()
                if (!f.renameTo(dst)) {
                    f.copyTo(dst, overwrite = true)
                    f.delete()
                }
            }
        }
    }

    private fun ensureDirectBuffer(existing: ByteBuffer?, capacity: Int): ByteBuffer {
        if (existing != null && existing.capacity() >= capacity) {
            existing.clear()
            return existing
        }
        return ByteBuffer.allocateDirect(capacity).order(ByteOrder.nativeOrder())
    }

    @Synchronized
    override fun releaseSession() {
        cachedHolder?.close()
        cachedHolder = null
    }

    @Synchronized
    override fun close() {
        releaseSession()
        inputDirectBuf = null
        rawOutDirectBuf = null
        flowRgba16fBuf = null
        maskR8Buf = null
    }

    private interface VfiSessionHolder : Closeable {
        val backend: EnhanceBackend
        val engineTag: String
        val perfMode: String
        val netSize: Int
        val inputFp16: Boolean
        val outputFp16: Boolean
        fun runInference(inBuf: ByteBuffer, outBuf: ByteBuffer): Boolean
    }

    private class VfiDirectQnnHolder(
        opened: NativeQnnBridge.OpenedRifeSession,
        initialPerfMode: String,
    ) : VfiSessionHolder {
        override val backend: EnhanceBackend = EnhanceBackend.QNN_HTP
        override val engineTag: String = if (opened.ionZeroCopy) "direct_qnn_ion" else "direct_qnn_raw"
        override val netSize: Int = opened.netSize
        override val inputFp16: Boolean = opened.inputFp16
        override val outputFp16: Boolean = opened.outputFp16

        @Volatile
        private var curPerfMode: String = initialPerfMode
        override val perfMode: String get() = curPerfMode

        @Volatile
        private var perfProfileInt: Int = NativeQnnBridge.perfModeToProfileInt(initialPerfMode)

        @Volatile
        private var nativeHandle: Long = opened.handle
        private var hasPreparedRgbPair: Boolean = false

        fun updatePerfMode(newPerfMode: String) {
            curPerfMode = newPerfMode
            perfProfileInt = NativeQnnBridge.perfModeToProfileInt(newPerfMode)
        }

        fun runDirectPair(
            prevSrc: Bitmap,
            curSrc: Bitmap,
            timestep: Float,
            reuseRgbChannels: Boolean,
            dstFlowBuf: ByteBuffer,
            dstMaskBuf: ByteBuffer,
            outStats: FloatArray,
        ): Boolean {
            val h = nativeHandle
            if (h == 0L) return false
            val canReuse = reuseRgbChannels && hasPreparedRgbPair
            val ok = NativeQnnBridge.executeRifePair(
                handle = h,
                img0Bitmap = prevSrc,
                img1Bitmap = curSrc,
                timestep = timestep,
                reuseRgbChannels = canReuse,
                dstFlowRgba16fBuf = dstFlowBuf,
                dstMaskR8Buf = dstMaskBuf,
                perfProfile = perfProfileInt,
                outFlowStats = outStats,
            )
            if (ok) {
                hasPreparedRgbPair = true
            }
            return ok
        }

        override fun runInference(inBuf: ByteBuffer, outBuf: ByteBuffer): Boolean {
            val h = nativeHandle
            if (h == 0L) return false
            return NativeQnnBridge.executeSingleSlotBuffers(h, inBuf, outBuf, 0, perfProfile = perfProfileInt)
        }

        override fun close() {
            val h = nativeHandle
            if (h != 0L) {
                nativeHandle = 0L
                hasPreparedRgbPair = false
                NativeQnnBridge.closeSession(h)
            }
        }
    }

    @RequiresApi(Build.VERSION_CODES.N)
    private class VfiOrtHolder(
        private val env: OrtEnvironment,
        private val session: OrtSession,
        override val backend: EnhanceBackend,
        override val perfMode: String,
    ) : VfiSessionHolder {
        override val engineTag: String = "ort_ep"
        val inputName: String
        val outputName: String
        override val netSize: Int
        override val inputFp16: Boolean
        override val outputFp16: Boolean
        private val inputShape: LongArray
        private val outputShape: LongArray

        init {
            val inEntry = session.inputInfo.entries.first()
            val outEntry = session.outputInfo.entries.first()
            inputName = inEntry.key
            outputName = outEntry.key
            val inInfo = inEntry.value.info as? TensorInfo
            val outInfo = outEntry.value.info as? TensorInfo
            inputFp16 = inInfo?.onnxType == TensorInfo.OnnxTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
            outputFp16 = outInfo?.onnxType == TensorInfo.OnnxTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
            val s = inInfo?.shape
            netSize = if (s != null && s.size == 4 && s[2] > 0L) s[2].toInt() else CANONICAL_NET_SIZE
            inputShape = longArrayOf(1L, 7L, netSize.toLong(), netSize.toLong())
            outputShape = longArrayOf(1L, 5L, netSize.toLong(), netSize.toLong())
        }

        private var boundInBuf: ByteBuffer? = null
        private var boundOutBuf: ByteBuffer? = null
        private var boundInTensor: OnnxTensor? = null
        private var boundOutTensor: OnnxTensor? = null
        private var pinnedOutputSupported: Boolean = true

        override fun runInference(inBuf: ByteBuffer, outBuf: ByteBuffer): Boolean {
            val inBytes = (7 * netSize * netSize * (if (inputFp16) 2 else 4))
            val outBytes = (5 * netSize * netSize * (if (outputFp16) 2 else 4))
            inBuf.position(0).limit(inBytes)
            outBuf.position(0).limit(outBytes)

            if (boundInBuf !== inBuf || boundOutBuf !== outBuf || boundInTensor == null || boundOutTensor == null) {
                clearBoundTensors()
                val inType = if (inputFp16) OnnxJavaType.FLOAT16 else OnnxJavaType.FLOAT
                val outType = if (outputFp16) OnnxJavaType.FLOAT16 else OnnxJavaType.FLOAT
                boundInTensor = OnnxTensor.createTensor(env, inBuf, inputShape, inType)
                boundOutTensor = OnnxTensor.createTensor(env, outBuf, outputShape, outType)
                boundInBuf = inBuf
                boundOutBuf = outBuf
            }

            val inp = checkNotNull(boundInTensor)
            val outp = checkNotNull(boundOutTensor)
            val inputs = Collections.singletonMap(inputName, inp)

            var wrotePinned = false
            if (pinnedOutputSupported) {
                try {
                    session.run(inputs, Collections.singletonMap(outputName, outp)).use {
                        // Pinned output buffer is owned by caller.
                    }
                    wrotePinned = true
                } catch (e: OrtException) {
                    EnhanceLog.w("Pinned VFI ORT output failed on $backend; falling back to copy output", e)
                    pinnedOutputSupported = false
                }
            }

            if (!wrotePinned) {
                session.run(inputs).use { result ->
                    val rawOut = result.get(0) as? OnnxTensor
                        ?: throw IllegalStateException("Unexpected non-tensor VFI ORT output")
                    outBuf.position(0).limit(outBytes)
                    outBuf.put(rawOut.byteBuffer)
                    outBuf.position(0).limit(outBytes)
                }
            }
            return true
        }

        private fun clearBoundTensors() {
            try {
                boundInTensor?.close()
            } catch (_: Throwable) {
            }
            try {
                boundOutTensor?.close()
            } catch (_: Throwable) {
            }
            boundInTensor = null
            boundOutTensor = null
            boundInBuf = null
            boundOutBuf = null
        }

        override fun close() {
            clearBoundTensors()
            try {
                session.close()
            } catch (_: Throwable) {
            }
        }
    }

    companion object {
        const val CANONICAL_NET_SIZE = 384
        const val VFI_MODEL_ID = "rife_v4_25_lite_384"
        private const val VFI_ASSET_FILENAME = "rife_v4_25_lite_384.onnx"
        private const val VFI_ASSET_PATH = "enhance_models/$VFI_ASSET_FILENAME"
        private const val VFI_MODEL_SIZE_BYTES = 11_904_300L
        private const val VFI_MODEL_SHA256 = "a631e1bd2a6737c196b63f2682abe15f29394afa50361fbd5f476cd4fb8985bf"

        @JvmStatic
        fun float32ToFp16Bits(value: Float): Short {
            val fbits = java.lang.Float.floatToRawIntBits(value)
            val sign = (fbits ushr 16) and 0x8000
            val exp = ((fbits ushr 23) and 0xFF) - 127 + 15
            var mant = fbits and 0x007FFFFF
            if (exp <= 0) {
                if (exp < -10) return sign.toShort()
                mant = (mant or 0x00800000) ushr (1 - exp)
                return (sign or ((mant + 0x00001000) ushr 13)).toShort()
            } else if (exp >= 31) {
                return (sign or 0x7C00).toShort()
            }
            return (sign or (exp shl 10) or ((mant + 0x00001000) ushr 13)).toShort()
        }

        @JvmStatic
        fun fp16BitsToFloat32(bitsShort: Short): Float {
            val bits = bitsShort.toInt() and 0xFFFF
            val sign = (bits and 0x8000) shl 16
            val exp = (bits ushr 10) and 0x1F
            val mant = bits and 0x03FF
            val fbits = when (exp) {
                0 -> {
                    if (mant == 0) {
                        sign
                    } else {
                        var m = mant
                        var e = -14 + 127
                        while ((m and 0x0400) == 0) {
                            m = m shl 1
                            e--
                        }
                        m = m and 0x03FF
                        sign or (e shl 23) or (m shl 13)
                    }
                }
                31 -> sign or 0x7F800000 or (mant shl 13)
                else -> sign or ((exp + (127 - 15)) shl 23) or (mant shl 13)
            }
            return java.lang.Float.intBitsToFloat(fbits)
        }

        /**
         * Packs a uniform or dense `(du0, dv0, du1, dv1, mask)` field into a [VfiFlowMaskField]
         * (used by unit tests and pure-JVM fallback).
         */
        @JvmStatic
        fun createConstantFlowField(
            netSize: Int,
            du0: Float,
            dv0: Float,
            du1: Float,
            dv1: Float,
            mask: Float = 0.5f,
            backend: EnhanceBackend = EnhanceBackend.ORT_CPU,
        ): VfiFlowMaskField {
            val pixels = netSize * netSize
            val flowBuf = ByteBuffer.allocateDirect(pixels * 4 * 2).order(ByteOrder.nativeOrder())
            val maskBuf = ByteBuffer.allocateDirect(pixels).order(ByteOrder.nativeOrder())
            val b0 = float32ToFp16Bits(du0)
            val b1 = float32ToFp16Bits(dv0)
            val b2 = float32ToFp16Bits(du1)
            val b3 = float32ToFp16Bits(dv1)
            val sb = flowBuf.asShortBuffer()
            for (i in 0 until pixels) {
                sb.put(b0)
                sb.put(b1)
                sb.put(b2)
                sb.put(b3)
            }
            val maskByte = (mask.coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
            for (i in 0 until pixels) {
                maskBuf.put(i, maskByte)
            }
            flowBuf.position(0).limit(pixels * 4 * 2)
            maskBuf.position(0).limit(pixels)
            val mag = 0.5f * (max(abs(du0), abs(dv0)) + max(abs(du1), abs(dv1)))
            return VfiFlowMaskField(
                netSize = netSize,
                flowRgba16f = flowBuf,
                maskR8 = maskBuf,
                meanAbsFlow = mag,
                maxAbsFlow = mag,
                backend = backend,
            )
        }

        /**
         * High-resolution backward warp + occlusion mask blend (`NativeAnimBridge` C++ fast path
         * with pure Kotlin fallback for Robolectric/JVM tests).
         */
        @JvmStatic
        fun warpBlendBitmaps(
            prevHighRes: Bitmap,
            curHighRes: Bitmap,
            field: VfiFlowMaskField,
            dstHighRes: Bitmap,
        ): Boolean {
            if (prevHighRes.isRecycled || curHighRes.isRecycled || dstHighRes.isRecycled) return false
            val outW = dstHighRes.width
            val outH = dstHighRes.height
            if (outW <= 0 || outH <= 0 ||
                prevHighRes.width != outW || prevHighRes.height != outH ||
                curHighRes.width != outW || curHighRes.height != outH
            ) {
                return false
            }
            if (NativeAnimBridge.isAvailable()) {
                return NativeAnimBridge.nativeWarpBlendHighResBitmaps(
                    bmp0 = prevHighRes,
                    bmp1 = curHighRes,
                    flowRgba16fBuf = field.flowRgba16f,
                    maskR8Buf = field.maskR8,
                    netSize = field.netSize,
                    dstBitmap = dstHighRes,
                )
            }
            return warpBlendBitmapsJvm(prevHighRes, curHighRes, field, dstHighRes)
        }

        private fun warpBlendBitmapsJvm(
            bmp0: Bitmap,
            bmp1: Bitmap,
            field: VfiFlowMaskField,
            dst: Bitmap,
        ): Boolean {
            val outW = dst.width
            val outH = dst.height
            val net = field.netSize
            val planePixels = net * net
            val px0 = IntArray(outW * outH)
            val px1 = IntArray(outW * outH)
            val outPx = IntArray(outW * outH)
            bmp0.getPixels(px0, 0, outW, 0, 0, outW, outH)
            bmp1.getPixels(px1, 0, outW, 0, 0, outW, outH)

            val sb = field.flowRgba16f.duplicate().order(ByteOrder.nativeOrder()).apply { position(0) }.asShortBuffer()
            val flowFp32 = FloatArray(planePixels * 4) { idx -> fp16BitsToFloat32(sb.get(idx)) }
            val mb = field.maskR8.duplicate().apply { position(0) }

            fun sampleArgbRgb(arr: IntArray, fx: Float, fy: Float, outRgb: FloatArray) {
                val cx = fx.coerceIn(0f, (outW - 1).toFloat())
                val cy = fy.coerceIn(0f, (outH - 1).toFloat())
                val x0 = cx.toInt()
                val y0 = cy.toInt()
                val x1 = min(x0 + 1, outW - 1)
                val y1 = min(y0 + 1, outH - 1)
                val wx = cx - x0
                val wy = cy - y0
                val w00 = (1f - wx) * (1f - wy)
                val w10 = wx * (1f - wy)
                val w01 = (1f - wx) * wy
                val w11 = wx * wy
                val c00 = arr[y0 * outW + x0]
                val c10 = arr[y0 * outW + x1]
                val c01 = arr[y1 * outW + x0]
                val c11 = arr[y1 * outW + x1]
                outRgb[0] = ((c00 ushr 16) and 0xFF) * w00 + ((c10 ushr 16) and 0xFF) * w10 +
                    ((c01 ushr 16) and 0xFF) * w01 + ((c11 ushr 16) and 0xFF) * w11
                outRgb[1] = ((c00 ushr 8) and 0xFF) * w00 + ((c10 ushr 8) and 0xFF) * w10 +
                    ((c01 ushr 8) and 0xFF) * w01 + ((c11 ushr 8) and 0xFF) * w11
                outRgb[2] = (c00 and 0xFF) * w00 + (c10 and 0xFF) * w10 +
                    (c01 and 0xFF) * w01 + (c11 and 0xFF) * w11
            }

            val rgb0 = FloatArray(3)
            val rgb1 = FloatArray(3)
            val scaleFx = net.toFloat() / outW.toFloat()
            val scaleFy = net.toFloat() / outH.toFloat()

            for (y in 0 until outH) {
                val nfy = ((y + 0.5f) * scaleFy - 0.5f).coerceIn(0f, (net - 1).toFloat())
                val fy0 = nfy.toInt()
                val fy1 = min(fy0 + 1, net - 1)
                val wy = nfy - fy0
                for (x in 0 until outW) {
                    val nfx = ((x + 0.5f) * scaleFx - 0.5f).coerceIn(0f, (net - 1).toFloat())
                    val fx0 = nfx.toInt()
                    val fx1 = min(fx0 + 1, net - 1)
                    val wx = nfx - fx0
                    val w00 = (1f - wx) * (1f - wy)
                    val w10 = wx * (1f - wy)
                    val w01 = (1f - wx) * wy
                    val w11 = wx * wy

                    val i00 = fy0 * net + fx0
                    val i10 = fy0 * net + fx1
                    val i01 = fy1 * net + fx0
                    val i11 = fy1 * net + fx1

                    val du0 = flowFp32[i00 * 4] * w00 + flowFp32[i10 * 4] * w10 + flowFp32[i01 * 4] * w01 + flowFp32[i11 * 4] * w11
                    val dv0 = flowFp32[i00 * 4 + 1] * w00 + flowFp32[i10 * 4 + 1] * w10 + flowFp32[i01 * 4 + 1] * w01 + flowFp32[i11 * 4 + 1] * w11
                    val du1 = flowFp32[i00 * 4 + 2] * w00 + flowFp32[i10 * 4 + 2] * w10 + flowFp32[i01 * 4 + 2] * w01 + flowFp32[i11 * 4 + 2] * w11
                    val dv1 = flowFp32[i00 * 4 + 3] * w00 + flowFp32[i10 * 4 + 3] * w10 + flowFp32[i01 * 4 + 3] * w01 + flowFp32[i11 * 4 + 3] * w11
                    val m = ((mb.get(i00).toInt() and 0xFF) * w00 +
                        (mb.get(i10).toInt() and 0xFF) * w10 +
                        (mb.get(i01).toInt() and 0xFF) * w01 +
                        (mb.get(i11).toInt() and 0xFF) * w11) / 255f

                    sampleArgbRgb(px0, x + du0 * outW, y + dv0 * outH, rgb0)
                    sampleArgbRgb(px1, x + du1 * outW, y + dv1 * outH, rgb1)
                    val invM = 1f - m
                    val r = (rgb0[0] * m + rgb1[0] * invM).roundToInt().coerceIn(0, 255)
                    val g = (rgb0[1] * m + rgb1[1] * invM).roundToInt().coerceIn(0, 255)
                    val b = (rgb0[2] * m + rgb1[2] * invM).roundToInt().coerceIn(0, 255)
                    outPx[y * outW + x] = -0x1000000 or (r shl 16) or (g shl 8) or b
                }
            }
            dst.setPixels(outPx, 0, outW, 0, 0, outW, outH)
            return true
        }

        private fun prepareRifeInputJvm(
            img0: Bitmap,
            img1: Bitmap,
            netSize: Int,
            timestep: Float,
            dstBuf: ByteBuffer,
            dstIsFp16: Boolean,
            reuseRgbChannels: Boolean = false,
        ): Boolean {
            val plane = netSize * netSize
            if (reuseRgbChannels) {
                if (dstIsFp16) {
                    val sb = dstBuf.duplicate().order(ByteOrder.nativeOrder()).apply { clear() }.asShortBuffer()
                    val tsBits = float32ToFp16Bits(timestep)
                    for (i in 0 until plane) {
                        sb.put(6 * plane + i, tsBits)
                    }
                } else {
                    val fb = dstBuf.duplicate().order(ByteOrder.nativeOrder()).apply { clear() }.asFloatBuffer()
                    for (i in 0 until plane) {
                        fb.put(6 * plane + i, timestep)
                    }
                }
                return true
            }
            val s0 = Bitmap.createScaledBitmap(img0, netSize, netSize, true)
            val s1 = Bitmap.createScaledBitmap(img1, netSize, netSize, true)
            val px0 = IntArray(plane)
            val px1 = IntArray(plane)
            s0.getPixels(px0, 0, netSize, 0, 0, netSize, netSize)
            s1.getPixels(px1, 0, netSize, 0, 0, netSize, netSize)
            if (s0 !== img0) s0.recycle()
            if (s1 !== img1) s1.recycle()

            val inv255 = 1f / 255f
            if (dstIsFp16) {
                val sb = dstBuf.duplicate().order(ByteOrder.nativeOrder()).apply { clear() }.asShortBuffer()
                val tsBits = float32ToFp16Bits(timestep)
                for (i in 0 until plane) {
                    val c0 = px0[i]
                    val c1 = px1[i]
                    sb.put(0 * plane + i, float32ToFp16Bits(((c0 ushr 16) and 0xFF) * inv255))
                    sb.put(1 * plane + i, float32ToFp16Bits(((c0 ushr 8) and 0xFF) * inv255))
                    sb.put(2 * plane + i, float32ToFp16Bits((c0 and 0xFF) * inv255))
                    sb.put(3 * plane + i, float32ToFp16Bits(((c1 ushr 16) and 0xFF) * inv255))
                    sb.put(4 * plane + i, float32ToFp16Bits(((c1 ushr 8) and 0xFF) * inv255))
                    sb.put(5 * plane + i, float32ToFp16Bits((c1 and 0xFF) * inv255))
                    sb.put(6 * plane + i, tsBits)
                }
            } else {
                val fb = dstBuf.duplicate().order(ByteOrder.nativeOrder()).apply { clear() }.asFloatBuffer()
                for (i in 0 until plane) {
                    val c0 = px0[i]
                    val c1 = px1[i]
                    fb.put(0 * plane + i, ((c0 ushr 16) and 0xFF) * inv255)
                    fb.put(1 * plane + i, ((c0 ushr 8) and 0xFF) * inv255)
                    fb.put(2 * plane + i, (c0 and 0xFF) * inv255)
                    fb.put(3 * plane + i, ((c1 ushr 16) and 0xFF) * inv255)
                    fb.put(4 * plane + i, ((c1 ushr 8) and 0xFF) * inv255)
                    fb.put(5 * plane + i, (c1 and 0xFF) * inv255)
                    fb.put(6 * plane + i, timestep)
                }
            }
            return true
        }

        private fun unpackRifeOutputJvm(
            srcBuf: ByteBuffer,
            srcIsFp16: Boolean,
            netSize: Int,
            dstFlow: ByteBuffer,
            dstMask: ByteBuffer,
            outStats: FloatArray,
        ): Boolean {
            val plane = netSize * netSize
            val outSb = dstFlow.duplicate().order(ByteOrder.nativeOrder()).apply { clear() }.asShortBuffer()
            var sumMag = 0.0
            var maxMag = 0f
            if (srcIsFp16) {
                val inSb = srcBuf.duplicate().order(ByteOrder.nativeOrder()).apply { position(0) }.asShortBuffer()
                for (i in 0 until plane) {
                    val b0 = inSb.get(0 * plane + i)
                    val b1 = inSb.get(1 * plane + i)
                    val b2 = inSb.get(2 * plane + i)
                    val b3 = inSb.get(3 * plane + i)
                    val bm = inSb.get(4 * plane + i)
                    outSb.put(i * 4, b0)
                    outSb.put(i * 4 + 1, b1)
                    outSb.put(i * 4 + 2, b2)
                    outSb.put(i * 4 + 3, b3)
                    val m = fp16BitsToFloat32(bm).coerceIn(0f, 1f)
                    dstMask.put(i, (m * 255f + 0.5f).toInt().coerceIn(0, 255).toByte())
                    val mag = 0.5f * (
                        max(abs(fp16BitsToFloat32(b0)), abs(fp16BitsToFloat32(b1))) +
                            max(abs(fp16BitsToFloat32(b2)), abs(fp16BitsToFloat32(b3)))
                        )
                    if (!mag.isFinite()) return false
                    sumMag += mag
                    if (mag > maxMag) maxMag = mag
                }
            } else {
                val inFb = srcBuf.duplicate().order(ByteOrder.nativeOrder()).apply { position(0) }.asFloatBuffer()
                for (i in 0 until plane) {
                    val f0 = inFb.get(0 * plane + i)
                    val f1 = inFb.get(1 * plane + i)
                    val f2 = inFb.get(2 * plane + i)
                    val f3 = inFb.get(3 * plane + i)
                    val fm = inFb.get(4 * plane + i).coerceIn(0f, 1f)
                    if (!f0.isFinite() || !f1.isFinite() || !f2.isFinite() || !f3.isFinite()) return false
                    outSb.put(i * 4, float32ToFp16Bits(f0))
                    outSb.put(i * 4 + 1, float32ToFp16Bits(f1))
                    outSb.put(i * 4 + 2, float32ToFp16Bits(f2))
                    outSb.put(i * 4 + 3, float32ToFp16Bits(f3))
                    dstMask.put(i, (fm * 255f + 0.5f).toInt().coerceIn(0, 255).toByte())
                    val mag = 0.5f * (max(abs(f0), abs(f1)) + max(abs(f2), abs(f3)))
                    sumMag += mag
                    if (mag > maxMag) maxMag = mag
                }
            }
            outStats[0] = (sumMag / plane.toDouble()).toFloat()
            outStats[1] = maxMag
            return true
        }
    }
}
