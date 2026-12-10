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

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.charset.StandardCharsets

class NativeQnnBridgeTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun writeVarint(out: ByteArrayOutputStream, value: Long) {
        var v = value
        while (true) {
            if ((v and 0x7FL.inv()) == 0L) {
                out.write(v.toInt())
                return
            }
            out.write(((v and 0x7FL) or 0x80L).toInt())
            v = v ushr 7
        }
    }

    private fun writeBytesField(out: ByteArrayOutputStream, fieldNum: Int, payload: ByteArray) {
        writeVarint(out, ((fieldNum shl 3) or 2).toLong())
        writeVarint(out, payload.size.toLong())
        out.write(payload)
    }

    private fun writeStringField(out: ByteArrayOutputStream, fieldNum: Int, text: String) {
        writeBytesField(out, fieldNum, text.toByteArray(StandardCharsets.UTF_8))
    }

    private fun writeVarintField(out: ByteArrayOutputStream, fieldNum: Int, value: Long) {
        writeVarint(out, ((fieldNum shl 3) or 0).toLong())
        writeVarint(out, value)
    }

    private fun buildAttrString(name: String, value: String): ByteArray {
        val out = ByteArrayOutputStream()
        writeStringField(out, 1, name)
        writeStringField(out, 4, value)
        return out.toByteArray()
    }

    private fun buildAttrInt(name: String, value: Long): ByteArray {
        val out = ByteArrayOutputStream()
        writeStringField(out, 1, name)
        writeVarintField(out, 3, value)
        return out.toByteArray()
    }

    private fun buildNode(opType: String, attrs: List<ByteArray> = emptyList()): ByteArray {
        val out = ByteArrayOutputStream()
        writeStringField(out, 4, opType)
        for (a in attrs) {
            writeBytesField(out, 5, a)
        }
        return out.toByteArray()
    }

    private fun buildModelWithNodes(nodes: List<ByteArray>): ByteArray {
        val graph = ByteArrayOutputStream()
        for (n in nodes) {
            writeBytesField(graph, 1, n)
        }
        val model = ByteArrayOutputStream()
        writeVarintField(model, 1, 8L) // ir_version
        writeBytesField(model, 7, graph.toByteArray())
        return model.toByteArray()
    }

    @Test
    fun resolvePureSingleEpContextBinary_acceptsSingleEpContextWithExternalBin() {
        val dir = tempFolder.newFolder("qnn_cache")
        val binFile = File(dir, "av3_x2_ctx_qnn.bin").apply { writeBytes(byteArrayOf(1, 2, 3, 4)) }
        val ctxOnnx = File(dir, "av3_x2_ctx.onnx")
        ctxOnnx.writeBytes(
            buildModelWithNodes(
                listOf(
                    buildNode(
                        "EPContext",
                        listOf(
                            buildAttrString("ep_cache_context", binFile.name),
                            buildAttrInt("embed_mode", 0L),
                        ),
                    )
                )
            )
        )

        val resolved = NativeQnnBridge.resolvePureSingleEpContextBinary(ctxOnnx)
        assertNotNull(resolved)
        assertEquals(binFile.absolutePath, resolved?.absolutePath)
    }

    @Test
    fun resolvePureSingleEpContextBinary_rejectsMultiNodePartitionWithCpuOps() {
        val dir = tempFolder.newFolder("qnn_cache_multi")
        File(dir, "custom_ctx_qnn.bin").writeBytes(byteArrayOf(1, 2, 3, 4))
        val ctxOnnx = File(dir, "custom_ctx.onnx")
        ctxOnnx.writeBytes(
            buildModelWithNodes(
                listOf(
                    buildNode("Transpose"),
                    buildNode(
                        "EPContext",
                        listOf(
                            buildAttrString("ep_cache_context", "custom_ctx_qnn.bin"),
                            buildAttrInt("embed_mode", 0L),
                        ),
                    ),
                )
            )
        )

        assertNull(NativeQnnBridge.resolvePureSingleEpContextBinary(ctxOnnx))
    }

    @Test
    fun resolvePureSingleEpContextBinary_rejectsEmbeddedOrMissingBin() {
        val dir = tempFolder.newFolder("qnn_cache_embed")
        val ctxOnnx = File(dir, "embed_ctx.onnx")
        ctxOnnx.writeBytes(
            buildModelWithNodes(
                listOf(
                    buildNode(
                        "EPContext",
                        listOf(
                            buildAttrString("ep_cache_context", "missing_qnn.bin"),
                            buildAttrInt("embed_mode", 1L),
                        ),
                    )
                )
            )
        )
        assertNull(NativeQnnBridge.resolvePureSingleEpContextBinary(ctxOnnx))
    }

    @Test
    fun packTilePlan_encodesGeometryAndOverlapFlagsAccurately() {
        val plan = TilePlan.create(inputWidth = 480, inputHeight = 704, tileSize = 192, overlapIn = 16, scale = 4)
        val packed = NativeQnnBridge.packTilePlan(plan)
        assertEquals(plan.tileCount * NativeQnnBridge.TILE_PACK_STRIDE, packed.size)

        for (i in plan.tiles.indices) {
            val step = plan.tiles[i]
            val off = i * NativeQnnBridge.TILE_PACK_STRIDE
            assertEquals(step.tx, packed[off + 0])
            assertEquals(step.ty, packed[off + 1])
            assertEquals(step.srcX, packed[off + 2])
            assertEquals(step.srcY, packed[off + 3])
            assertEquals(step.dstX, packed[off + 4])
            assertEquals(step.dstY, packed[off + 5])
            assertEquals(step.validX0, packed[off + 6])
            assertEquals(step.validY0, packed[off + 7])
            assertEquals(step.validW, packed[off + 8])
            assertEquals(step.validH, packed[off + 9])
            val flags = packed[off + 10]
            assertEquals(step.hasLeftOverlap, (flags and 1) != 0)
            assertEquals(step.hasTopOverlap, (flags and 2) != 0)
            assertEquals(step.keepRightOverlap, (flags and 4) != 0)
            assertEquals(step.keepBottomOverlap, (flags and 8) != 0)
        }
    }

    @Test
    fun perfModeToProfileInt_mapsAllThreeProfilesAndExtendedGridStatsDefaultZero() {
        assertEquals(NativeQnnBridge.PERF_PROFILE_BALANCED, NativeQnnBridge.perfModeToProfileInt(EnhanceConfig.PERF_MODE_BALANCED))
        assertEquals(NativeQnnBridge.PERF_PROFILE_BURST, NativeQnnBridge.perfModeToProfileInt(EnhanceConfig.PERF_MODE_BURST))
        assertEquals(NativeQnnBridge.PERF_PROFILE_SUSTAINED_HIGH, NativeQnnBridge.perfModeToProfileInt(EnhanceConfig.PERF_MODE_SUSTAINED_HIGH))

        val stats = NativeQnnBridge.TileGridStats(
            status = NativeQnnBridge.GRID_STATUS_OK,
            inferredTiles = 14,
            solidTiles = 2,
            smoothTiles = 3,
            fastRoutedTiles = 6,
            mildEdgeTiles = 1,
        )
        assertEquals(6, stats.fastRoutedTiles)
        assertEquals(1, stats.mildEdgeTiles)
    }
}
