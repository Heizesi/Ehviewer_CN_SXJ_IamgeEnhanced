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

import android.graphics.Bitmap
import java.io.File
import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets

/**
 * JNI bridge for the direct C++ QNN HTP + rpcmem ION zero-copy execution engine (`sr_qnn.cpp`).
 *
 * Uses ORT's online-compiled `*_ctx_qnn.bin` QNN Context Binary (zero chip-bound blobs shipped
 * in APK), verifies that the sibling `*_ctx.onnx` wrapper contains exclusively a single
 * `EPContext` node (no CPU pre/post nodes left outside QNN), and executes tile grids directly
 * through `libQnnHtp.so` + `QnnMem_register(ION)` + HTP `rpcPollingTime` + `HMX_V2`.
 */
object NativeQnnBridge {

    const val TILE_PACK_STRIDE = 11
    const val ROI_PACK_STRIDE = 9
    const val ROI_MODE_SLIDING = 0
    const val ROI_MODE_ATLAS = 1

    const val PERF_PROFILE_BALANCED = 0
    const val PERF_PROFILE_BURST = 1
    const val PERF_PROFILE_SUSTAINED_HIGH = 2

    const val GRID_STATUS_OK = 0
    const val GRID_STATUS_CANCELLED = 1
    const val GRID_STATUS_FAILED = -1

    private const val MAX_EP_CTX_ONNX_BYTES = 128 * 1024L

    interface CancelCheck {
        fun isCancelled(): Boolean
    }

    data class OpenedSession(
        val handle: Long,
        val tileSize: Int,
        val nativeScale: Int,
        val inputBufferFormat: Int,
        val outputBufferFormat: Int,
        val ionZeroCopy: Boolean,
        val asyncQueueEnabled: Boolean = false,
    )

    data class OpenedRifeSession(
        val handle: Long,
        val netSize: Int,
        val inputFp16: Boolean,
        val outputFp16: Boolean,
        val ionZeroCopy: Boolean,
    )

    data class TileGridStats(
        val status: Int,
        val inferredTiles: Int,
        val solidTiles: Int,
        val smoothTiles: Int,
        val fastRoutedTiles: Int = 0,
        val mildEdgeTiles: Int = 0,
    )

    @JvmStatic
    fun perfModeToProfileInt(perfMode: String): Int = when (perfMode) {
        EnhanceConfig.PERF_MODE_BALANCED -> PERF_PROFILE_BALANCED
        EnhanceConfig.PERF_MODE_SUSTAINED_HIGH -> PERF_PROFILE_SUSTAINED_HIGH
        else -> PERF_PROFILE_BURST
    }
    @Volatile
    private var nativeLoaded = false

    @Volatile
    private var nativeLoadAttempted = false

    @JvmStatic
    fun isNativeAvailable(): Boolean {
        if (nativeLoaded) return true
        if (nativeLoadAttempted) return false
        synchronized(this) {
            if (nativeLoaded) return true
            if (nativeLoadAttempted) return false
            nativeLoadAttempted = true
            nativeLoaded = try {
                NativeTileBridge.ensureLoaded()
                true
            } catch (_: Throwable) {
                false
            }
            return nativeLoaded
        }
    }

    /**
     * Verifies that [ctxOnnxFile] is a pure single-node `EPContext` ONNX wrapper (zero CPU nodes
     * outside the compiled QNN graph) and resolves its sibling `*_qnn.bin` context binary file.
     *
     * Returns `null` if the graph contains non-`EPContext` nodes, multiple partitions, embedded
     * binary without an external `.bin`, or a missing binary file, allowing the caller to fall
     * back cleanly to ORT QNN EP.
     */
    @JvmStatic
    fun resolvePureSingleEpContextBinary(ctxOnnxFile: File): File? {
        if (!ctxOnnxFile.isFile) return null
        val len = ctxOnnxFile.length()
        if (len <= 0L || len > MAX_EP_CTX_ONNX_BYTES) return null
        val bytes = try {
            ctxOnnxFile.readBytes()
        } catch (_: Throwable) {
            return null
        }
        val parsed = inspectSingleEpContextOnnx(bytes) ?: return null
        val dir = ctxOnnxFile.parentFile ?: return null

        // Prefer exact `ep_cache_context` filename recorded inside the EPContext node attribute.
        if (!parsed.epCacheContextName.isNullOrBlank()) {
            val attrName = File(parsed.epCacheContextName).name
            val exact = File(dir, attrName)
            if (exact.isFile && exact.length() > 0L) {
                return exact
            }
        }
        // Fallback: conventional ORT suffix `<ctxBase>_qnn.bin`
        val baseName = ctxOnnxFile.name.removeSuffix(".onnx")
        val conventional = File(dir, "${baseName}_qnn.bin")
        if (conventional.isFile && conventional.length() > 0L) {
            return conventional
        }
        return null
    }

    internal data class SingleEpContextInfo(
        val epCacheContextName: String?,
        val embedMode: Long,
    )

    /**
     * Minimal zero-dependency protobuf scanner for ONNX `ModelProto`:
     * - Field 7 (wire type 2) = `GraphProto`
     * - Inside `GraphProto`: Field 1 (wire type 2) = repeated `NodeProto`
     * - Inside `NodeProto`: Field 4 (wire type 2) = `op_type` (UTF-8), Field 5 (wire type 2) = repeated `AttributeProto`
     * - Inside `AttributeProto`: Field 1 = `name`, Field 3 = `i` (int64), Field 4 = `s` (bytes/string)
     */
    internal fun inspectSingleEpContextOnnx(bytes: ByteArray): SingleEpContextInfo? {
        val graphSlices = ArrayList<IntRange>(1)
        if (!scanProtobufFields(bytes, 0, bytes.size) { fieldNum, wireType, start, end ->
                if (fieldNum == 7 && wireType == 2) {
                    graphSlices.add(start until end)
                }
            }
        ) {
            return null
        }
        if (graphSlices.size != 1) return null
        val gRange = graphSlices[0]

        val nodeSlices = ArrayList<IntRange>(2)
        if (!scanProtobufFields(bytes, gRange.first, gRange.last + 1) { fieldNum, wireType, start, end ->
                if (fieldNum == 1 && wireType == 2) {
                    nodeSlices.add(start until end)
                }
            }
        ) {
            return null
        }
        // Strictly require exactly 1 node in the entire graph (0 CPU pre/post nodes)
        if (nodeSlices.size != 1) return null
        val nRange = nodeSlices[0]

        var opType: String? = null
        var epCacheContext: String? = null
        var embedMode = 0L

        val ok = scanProtobufFields(bytes, nRange.first, nRange.last + 1) { fieldNum, wireType, start, end ->
            if (fieldNum == 4 && wireType == 2) {
                opType = String(bytes, start, end - start, StandardCharsets.UTF_8)
            } else if (fieldNum == 5 && wireType == 2) {
                var attrName: String? = null
                var attrInt = 0L
                var attrStr: String? = null
                scanProtobufFields(bytes, start, end) { aField, aWire, aStart, aEnd ->
                    when {
                        aField == 1 && aWire == 2 -> {
                            attrName = String(bytes, aStart, aEnd - aStart, StandardCharsets.UTF_8)
                        }
                        aField == 3 && aWire == 0 -> {
                            attrInt = readVarintValue(bytes, aStart, aEnd)
                        }
                        aField == 4 && aWire == 2 -> {
                            attrStr = String(bytes, aStart, aEnd - aStart, StandardCharsets.UTF_8)
                        }
                    }
                }
                when (attrName) {
                    "ep_cache_context" -> epCacheContext = attrStr
                    "embed_mode" -> embedMode = attrInt
                }
            }
        }
        if (!ok || opType != "EPContext" || embedMode != 0L) {
            return null
        }
        return SingleEpContextInfo(epCacheContextName = epCacheContext, embedMode = embedMode)
    }

    private fun readVarintValue(buf: ByteArray, start: Int, end: Int): Long {
        var result = 0L
        var shift = 0
        var pos = start
        while (pos < end && shift < 64) {
            val b = buf[pos++].toInt() and 0xFF
            result = result or ((b and 0x7F).toLong() shl shift)
            if ((b and 0x80) == 0) break
            shift += 7
        }
        return result
    }

    private inline fun scanProtobufFields(
        buf: ByteArray,
        startOffset: Int,
        endOffset: Int,
        onField: (fieldNum: Int, wireType: Int, valueStart: Int, valueEnd: Int) -> Unit,
    ): Boolean {
        var pos = startOffset
        while (pos < endOffset) {
            var tag = 0L
            var shift = 0
            while (true) {
                if (pos >= endOffset || shift >= 64) return false
                val b = buf[pos++].toInt() and 0xFF
                tag = tag or ((b and 0x7F).toLong() shl shift)
                if ((b and 0x80) == 0) break
                shift += 7
            }
            val fieldNum = (tag ushr 3).toInt()
            val wireType = (tag and 7L).toInt()
            if (fieldNum <= 0) return false
            when (wireType) {
                0 -> {
                    val vStart = pos
                    while (true) {
                        if (pos >= endOffset) return false
                        val b = buf[pos++].toInt() and 0xFF
                        if ((b and 0x80) == 0) break
                    }
                    onField(fieldNum, wireType, vStart, pos)
                }
                1 -> {
                    if (pos + 8 > endOffset) return false
                    onField(fieldNum, wireType, pos, pos + 8)
                    pos += 8
                }
                2 -> {
                    var length = 0L
                    var lShift = 0
                    while (true) {
                        if (pos >= endOffset || lShift >= 64) return false
                        val b = buf[pos++].toInt() and 0xFF
                        length = length or ((b and 0x7F).toLong() shl lShift)
                        if ((b and 0x80) == 0) break
                        lShift += 7
                    }
                    if (length < 0L || length > (endOffset - pos).toLong()) return false
                    val lenInt = length.toInt()
                    onField(fieldNum, wireType, pos, pos + lenInt)
                    pos += lenInt
                }
                5 -> {
                    if (pos + 4 > endOffset) return false
                    onField(fieldNum, wireType, pos, pos + 4)
                    pos += 4
                }
                else -> return false
            }
        }
        return pos == endOffset
    }

    /**
     * Packs a [TilePlan] into a flat primitive `IntArray` (`11` ints per tile) for zero-allocation
     * JNI transfer into [nativeExecuteTileGrid].
     */
    @JvmStatic
    fun packTilePlan(gridPlan: TilePlan): IntArray {
        val tiles = gridPlan.tiles
        val packed = IntArray(tiles.size * TILE_PACK_STRIDE)
        var offset = 0
        for (i in tiles.indices) {
            val step = tiles[i]
            packed[offset + 0] = step.tx
            packed[offset + 1] = step.ty
            packed[offset + 2] = step.srcX
            packed[offset + 3] = step.srcY
            packed[offset + 4] = step.dstX
            packed[offset + 5] = step.dstY
            packed[offset + 6] = step.validX0
            packed[offset + 7] = step.validY0
            packed[offset + 8] = step.validW
            packed[offset + 9] = step.validH
            var flags = 0
            if (step.hasLeftOverlap) flags = flags or 1
            if (step.hasTopOverlap) flags = flags or 2
            if (step.keepRightOverlap) flags = flags or 4
            if (step.keepBottomOverlap) flags = flags or 8
            packed[offset + 10] = flags
            offset += TILE_PACK_STRIDE
        }
        return packed
    }

    @JvmStatic
    fun packRoiPlans(rois: List<RoiPlan>): IntArray {
        val packed = IntArray(rois.size * ROI_PACK_STRIDE)
        var offset = 0
        for (roi in rois) {
            packed[offset + 0] = roi.roiSrcX
            packed[offset + 1] = roi.roiSrcY
            packed[offset + 2] = roi.dstX
            packed[offset + 3] = roi.dstY
            packed[offset + 4] = roi.validX0
            packed[offset + 5] = roi.validY0
            packed[offset + 6] = roi.validW
            packed[offset + 7] = roi.validH
            var flags = 0
            if (roi.featherLeft) flags = flags or 1
            if (roi.featherTop) flags = flags or 2
            if (roi.featherRight) flags = flags or 4
            if (roi.featherBottom) flags = flags or 8
            packed[offset + 8] = flags
            offset += ROI_PACK_STRIDE
        }
        return packed
    }

    @JvmStatic
    @JvmOverloads
    fun openSession(
        htpPath: String,
        sysPath: String,
        ctxBinPath: String,
        burstMode: Boolean = true,
        perfProfile: Int = if (burstMode) PERF_PROFILE_BURST else PERF_PROFILE_BALANCED,
    ): OpenedSession? {
        if (!isNativeAvailable()) return null
        val outMeta = IntArray(6)
        val handle = nativeOpenSession(htpPath, sysPath, ctxBinPath, perfProfile, outMeta)
        if (handle == 0L) return null

        return OpenedSession(
            handle = handle,
            tileSize = outMeta[0],
            nativeScale = outMeta[1],
            inputBufferFormat = outMeta[2],
            outputBufferFormat = outMeta[3],
            ionZeroCopy = outMeta[4] != 0,
            asyncQueueEnabled = outMeta[5] != 0,
        )
    }

    @JvmStatic
    fun closeSession(handle: Long) {
        if (handle != 0L && nativeLoaded) {
            nativeCloseSession(handle)
        }
    }

    @JvmStatic
    fun relaxPerfToIdle() {
        if (nativeLoaded) {
            nativeRelaxPerfToIdle()
        }
    }

    @JvmStatic
    @JvmOverloads
    fun executeSingleSlotBuffers(
        handle: Long,
        inByteBuffer: ByteBuffer,
        outByteBuffer: ByteBuffer,
        slotIndex: Int,
        burstMode: Boolean = true,
        perfProfile: Int = if (burstMode) PERF_PROFILE_BURST else PERF_PROFILE_BALANCED,
    ): Boolean {
        if (handle == 0L || !nativeLoaded) return false
        return nativeExecuteSingleSlotBuffers(handle, inByteBuffer, outByteBuffer, slotIndex, perfProfile)
    }

    @JvmStatic
    @JvmOverloads
    fun executeTileGrid(
        handle: Long,
        extractSrcBitmap: Bitmap,
        blendAlphaSrcBitmap: Bitmap?,
        dstBitmap: Bitmap,
        gridPlan: TilePlan,
        dirtyMask: BooleanArray?,
        maskBlocks: ByteArray?,
        maskBw: Int,
        maskBh: Int,
        blockOutSize: Int,
        stripHandle: Long,
        srcCoordinateScale: Int,
        unpremultiplyExtractAlpha: Boolean,
        applyAlphaFromSrc: Boolean,
        effectiveTileOutSize: Int,
        overlapOut: Int,
        burstMode: Boolean = true,
        cancelCheck: CancelCheck? = null,
        perfProfile: Int = if (burstMode) PERF_PROFILE_BURST else PERF_PROFILE_BALANCED,
        fastHandle: Long = 0L,
        enafEdgePermille: Int = 0,
        enableTier15: Boolean = false,
    ): TileGridStats {
        if (handle == 0L || !nativeLoaded) {
            return TileGridStats(GRID_STATUS_FAILED, 0, 0, 0)
        }
        val packed = packTilePlan(gridPlan)
        val outStats = IntArray(6)
        val ok = nativeExecuteTileGrid(
            handle = handle,
            extractSrcBitmap = extractSrcBitmap,
            blendAlphaSrcBitmap = blendAlphaSrcBitmap,
            dstBitmap = dstBitmap,
            packedTiles = packed,
            tileCount = gridPlan.tiles.size,
            gridCols = gridPlan.xSlices.size,
            dirtyMask = dirtyMask,
            maskBlocks = maskBlocks,
            maskBw = maskBw,
            maskBh = maskBh,
            blockOutSize = blockOutSize,
            stripHandle = stripHandle,
            srcCoordinateScale = srcCoordinateScale,
            unpremultiplyExtractAlpha = unpremultiplyExtractAlpha,
            applyAlphaFromSrc = applyAlphaFromSrc,
            effectiveTileOutSize = effectiveTileOutSize,
            overlapOut = overlapOut,
            perfProfile = perfProfile,
            fastHandle = fastHandle,
            enafEdgePermille = enafEdgePermille,
            enableTier15 = enableTier15,
            cancelCheck = cancelCheck,
            outStats = outStats,
        )
        if (!ok) {
            return TileGridStats(GRID_STATUS_FAILED, outStats[1], outStats[2], outStats[3], outStats[4], outStats[5])
        }

        return TileGridStats(
            status = outStats[0],
            inferredTiles = outStats[1],
            solidTiles = outStats[2],
            smoothTiles = outStats[3],
            fastRoutedTiles = outStats[4],
            mildEdgeTiles = outStats[5],
        )
    }

    @JvmStatic
    @JvmOverloads
    fun executeRoiAtlas(
        handle: Long,
        extractSrcBitmap: Bitmap,
        blendAlphaSrcBitmap: Bitmap?,
        dstBitmap: Bitmap,
        mode: Int,
        rois: List<RoiPlan>,
        atlasPatchRects: IntArray? = null,
        atlasPatchCount: Int = 0,
        maskBlocks: ByteArray?,
        maskBw: Int,
        maskBh: Int,
        blockOutSize: Int,
        unpremultiplyExtractAlpha: Boolean,
        applyAlphaFromSrc: Boolean,
        effectiveTileOutSize: Int,
        overlapOut: Int,
        cancelCheck: CancelCheck? = null,
        perfProfile: Int = PERF_PROFILE_BURST,
        fastHandle: Long = 0L,
        enafEdgePermille: Int = 0,
        enableTier15: Boolean = false,
    ): TileGridStats {
        if (handle == 0L || !nativeLoaded || rois.isEmpty()) {
            return TileGridStats(GRID_STATUS_FAILED, 0, 0, 0)
        }
        val packedRois = packRoiPlans(rois)
        val outStats = IntArray(6)
        val ok = nativeExecuteRoiAtlas(
            handle = handle,
            extractSrcBitmap = extractSrcBitmap,
            blendAlphaSrcBitmap = blendAlphaSrcBitmap,
            dstBitmap = dstBitmap,
            mode = mode,
            packedRois = packedRois,
            roiCount = rois.size,
            atlasPatchRects = atlasPatchRects,
            atlasPatchCount = atlasPatchCount,
            maskBlocks = maskBlocks,
            maskBw = maskBw,
            maskBh = maskBh,
            blockOutSize = blockOutSize,
            unpremultiplyExtractAlpha = unpremultiplyExtractAlpha,
            applyAlphaFromSrc = applyAlphaFromSrc,
            effectiveTileOutSize = effectiveTileOutSize,
            overlapOut = overlapOut,
            perfProfile = perfProfile,
            fastHandle = fastHandle,
            enafEdgePermille = enafEdgePermille,
            enableTier15 = enableTier15,
            cancelCheck = cancelCheck,
            outStats = outStats,
        )
        if (!ok) {
            return TileGridStats(GRID_STATUS_FAILED, outStats[1], outStats[2], outStats[3], outStats[4], outStats[5])
        }
        return TileGridStats(
            status = outStats[0],
            inferredTiles = outStats[1],
            solidTiles = outStats[2],
            smoothTiles = outStats[3],
            fastRoutedTiles = outStats[4],
            mildEdgeTiles = outStats[5],
        )
    }

    @JvmStatic
    fun openRifeSession(
        htpPath: String,
        sysPath: String,
        ctxBinPath: String,
        perfProfile: Int = PERF_PROFILE_BURST,
    ): OpenedRifeSession? {
        if (!isNativeAvailable()) return null
        val outMeta = IntArray(4)
        val handle = nativeOpenRifeSession(htpPath, sysPath, ctxBinPath, perfProfile, outMeta)
        if (handle == 0L) return null
        return OpenedRifeSession(
            handle = handle,
            netSize = outMeta[0],
            inputFp16 = outMeta[1] != 0,
            outputFp16 = outMeta[2] != 0,
            ionZeroCopy = outMeta[3] != 0,
        )
    }

    @JvmStatic
    fun executeRifePair(
        handle: Long,
        img0Bitmap: Bitmap,
        img1Bitmap: Bitmap,
        timestep: Float,
        reuseRgbChannels: Boolean,
        dstFlowRgba16fBuf: ByteBuffer,
        dstMaskR8Buf: ByteBuffer,
        perfProfile: Int,
        outFlowStats: FloatArray,
    ): Boolean {
        if (handle == 0L || !nativeLoaded) return false
        return nativeExecuteRifePair(
            handle = handle,
            img0Bitmap = img0Bitmap,
            img1Bitmap = img1Bitmap,
            timestep = timestep,
            reuseRgbChannels = reuseRgbChannels,
            dstFlowRgba16fBuf = dstFlowRgba16fBuf,
            dstMaskR8Buf = dstMaskR8Buf,
            perfProfile = perfProfile,
            outFlowStats = outFlowStats,
        )
    }

    @JvmStatic
    private external fun nativeOpenSession(
        htpPath: String,
        sysPath: String,
        ctxBinPath: String,
        perfProfile: Int,
        outMeta: IntArray,
    ): Long

    @JvmStatic
    private external fun nativeCloseSession(handle: Long)

    @JvmStatic
    private external fun nativeRelaxPerfToIdle()

    @JvmStatic
    private external fun nativeExecuteSingleSlotBuffers(
        handle: Long,
        inByteBuffer: ByteBuffer,
        outByteBuffer: ByteBuffer,
        slotIndex: Int,
        perfProfile: Int,
    ): Boolean

    @JvmStatic
    private external fun nativeExecuteTileGrid(
        handle: Long,
        extractSrcBitmap: Bitmap,
        blendAlphaSrcBitmap: Bitmap?,
        dstBitmap: Bitmap,
        packedTiles: IntArray,
        tileCount: Int,
        gridCols: Int,
        dirtyMask: BooleanArray?,
        maskBlocks: ByteArray?,
        maskBw: Int,
        maskBh: Int,
        blockOutSize: Int,
        stripHandle: Long,
        srcCoordinateScale: Int,
        unpremultiplyExtractAlpha: Boolean,
        applyAlphaFromSrc: Boolean,
        effectiveTileOutSize: Int,
        overlapOut: Int,
        perfProfile: Int,
        fastHandle: Long,
        enafEdgePermille: Int,
        enableTier15: Boolean,
        cancelCheck: CancelCheck?,
        outStats: IntArray,
    ): Boolean

    @JvmStatic
    private external fun nativeExecuteRoiAtlas(
        handle: Long,
        extractSrcBitmap: Bitmap,
        blendAlphaSrcBitmap: Bitmap?,
        dstBitmap: Bitmap,
        mode: Int,
        packedRois: IntArray,
        roiCount: Int,
        atlasPatchRects: IntArray?,
        atlasPatchCount: Int,
        maskBlocks: ByteArray?,
        maskBw: Int,
        maskBh: Int,
        blockOutSize: Int,
        unpremultiplyExtractAlpha: Boolean,
        applyAlphaFromSrc: Boolean,
        effectiveTileOutSize: Int,
        overlapOut: Int,
        perfProfile: Int,
        fastHandle: Long,
        enafEdgePermille: Int,
        enableTier15: Boolean,
        cancelCheck: CancelCheck?,
        outStats: IntArray,
    ): Boolean

    @JvmStatic
    private external fun nativeOpenRifeSession(
        htpPath: String,
        sysPath: String,
        ctxBinPath: String,
        perfProfile: Int,
        outMeta: IntArray,
    ): Long

    @JvmStatic
    private external fun nativeExecuteRifePair(
        handle: Long,
        img0Bitmap: Bitmap,
        img1Bitmap: Bitmap,
        timestep: Float,
        reuseRgbChannels: Boolean,
        dstFlowRgba16fBuf: ByteBuffer,
        dstMaskR8Buf: ByteBuffer,
        perfProfile: Int,
        outFlowStats: FloatArray,
    ): Boolean
}
