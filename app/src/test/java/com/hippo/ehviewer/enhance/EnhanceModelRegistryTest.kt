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
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileInputStream
import java.io.InputStream

class EnhanceModelRegistryTest {

    @Rule
    @JvmField
    val tempFolder = TemporaryFolder()

    @Test
    fun manifestAssetsMatchRealOnnxFilesAndVerifySha256() {
        val assetsRoot = locateAssetsEnhanceDir()
        val manifestFile = File(assetsRoot, "manifest.json")
        assertTrue("Expected manifest at ${manifestFile.absolutePath}", manifestFile.isFile)

        val sandbox = tempFolder.newFolder("registry_assets")
        val builtinDir = File(sandbox, "builtin")
        val customDir = File(sandbox, "custom")
        val cacheDir = File(sandbox, "ep_cache")

        val registry = EnhanceModelRegistry(
            builtinDir = builtinDir,
            customDir = customDir,
            epCacheDir = cacheDir,
            assetOpener = { assetPath ->
                val rel = assetPath.removePrefix("enhance_models/")
                FileInputStream(File(assetsRoot, rel))
            },
            headerInspector = { valid2xHeader() },
        )

        val models = registry.getAllModels()
        assertEquals(18, models.size)
        val families = registry.getModelFamilies()
        assertEquals(8, families.size)
        assertEquals(
            listOf(
                "animevideo_v3",
                "realcugan_conservative",
                "apisr_rrdb",
                "realesrgan_anime_6b",
                "animejanai_compact",
                "animejanai_ultracompact",
                "animejanai_suc",
                "ehsr_v4",
            ),
            families.map { it.id },
        )

        val expectedSpecs = mapOf(
            "animevideo_v3_x2" to (2 to 256),
            "realesr_animevideov3_x3" to (3 to 192),
            "realesr_animevideov3_x4" to (4 to 192),
            "realcugan_conservative_x2" to (2 to 256),
            "realcugan_conservative_x3" to (3 to 192),
            "realcugan_conservative_x4" to (4 to 192),
            "apisr_rrdb_x2" to (2 to 256),
            "apisr_rrdb_x4" to (4 to 160),
            "realesrgan_anime_6b_x4" to (4 to 160),
            "animejanai_compact_x2" to (2 to 256),
            "animejanai_hd_v3_ultracompact_x2" to (2 to 256),
            "animejanai_hd_v3_suc_x2" to (2 to 256),
            "ehsr_v4_rgb_x2" to (2 to 320),
            "ehsr_v4_rgb_x3" to (3 to 256),
            "ehsr_v4_rgb_x4" to (4 to 256),
            "ehsr_v4_luma_x2" to (2 to 320),
            "ehsr_v4_luma_x3" to (3 to 256),
            "ehsr_v4_luma_x4" to (4 to 256),
        )
        assertEquals(expectedSpecs.keys, models.map { it.id }.toSet())

        for (spec in models) {
            val (expScale, expTile) = expectedSpecs.getValue(spec.id)
            assertEquals("Unexpected scale for ${spec.id}", expScale, spec.scale)
            assertEquals("Unexpected tileSize for ${spec.id}", expTile, spec.tileSize)
            if (spec.id.startsWith("ehsr_v4_")) {
                assertEquals("Expected VTCM-optimal overlap=10 on EhSR v4.5 model ${spec.id}", 10, spec.overlap)
            } else if (expScale == 4 && expTile >= 160) {
                assertEquals("Expected overlap=16 on 4x model ${spec.id}", 16, spec.overlap)
            }
            assertEquals(ModelSource.BUILTIN, spec.source)
            val unpacked = registry.ensureModelFileReady(spec)
            assertTrue(unpacked.isFile)
            assertEquals(spec.sizeBytes, unpacked.length())
            assertEquals(spec.sha256.lowercase(), EnhanceModelRegistry.computeSha256(unpacked).lowercase())
        }
        for (sc in 2..4) {
            val rgb = registry.findModel("ehsr_v4_rgb_x$sc")
            assertNotNull(rgb)
            val luma = registry.findMonochromeCompanion(rgb!!)
            assertNotNull(luma)
            assertEquals("ehsr_v4_luma_x$sc", luma!!.id)
            assertEquals(rgb.tileSize, luma.tileSize)
            assertEquals(rgb.overlap, luma.overlap)
        }
    }

    @Test
    fun tensorContractValidationAccepts2x3x4xStaticFloat4DAndRejectsInvalidContracts() {
        // Valid: 2x (256 -> 512, 512 -> 1024), 3x (192 -> 576), 4x (128 -> 512)
        val valid256 = EnhanceModelRegistry.validateTensorContract(validHeader(256, 2))
        assertTrue(valid256 is ModelValidationResult.Valid)
        assertEquals(256, (valid256 as ModelValidationResult.Valid).tileSize)
        assertEquals(2, valid256.scale)

        val valid512 = EnhanceModelRegistry.validateTensorContract(validHeader(512, 2))
        assertTrue(valid512 is ModelValidationResult.Valid)
        assertEquals(2, (valid512 as ModelValidationResult.Valid).scale)

        val valid3x = EnhanceModelRegistry.validateTensorContract(validHeader(192, 3))
        assertTrue(valid3x is ModelValidationResult.Valid)
        assertEquals(192, (valid3x as ModelValidationResult.Valid).tileSize)
        assertEquals(3, valid3x.scale)

        val valid4x = EnhanceModelRegistry.validateTensorContract(validHeader(128, 4))
        assertTrue(valid4x is ModelValidationResult.Valid)
        assertEquals(128, (valid4x as ModelValidationResult.Valid).tileSize)
        assertEquals(4, valid4x.scale)

        // Valid FP16 models (both 2x 256 and 4x 192)
        val validFp162x = EnhanceModelRegistry.validateTensorContract(
            validHeader(256, 2).copy(
                inputIsFloat = false,
                outputIsFloat = false,
                inputIsFloat16 = true,
                outputIsFloat16 = true,
            )
        )
        assertTrue(validFp162x is ModelValidationResult.Valid)
        assertEquals(256, (validFp162x as ModelValidationResult.Valid).tileSize)
        assertEquals(2, validFp162x.scale)

        val validFp164x = EnhanceModelRegistry.validateTensorContract(
            validHeader(192, 4).copy(
                inputIsFloat = false,
                outputIsFloat = false,
                inputIsFloat16 = true,
                outputIsFloat16 = true,
            )
        )
        assertTrue(validFp164x is ModelValidationResult.Valid)
        assertEquals(192, (validFp164x as ModelValidationResult.Valid).tileSize)
        assertEquals(4, validFp164x.scale)

        // Valid NHWC UINT8 and NHWC FP16 models
        val validNhwcU8 = EnhanceModelRegistry.validateTensorContract(
            ParsedModelHeader(
                inputCount = 1,
                outputCount = 1,
                inputIsFloat = false,
                outputIsFloat = false,
                inputIsUint8 = true,
                outputIsUint8 = true,
                inputShape = longArrayOf(1L, 160L, 160L, 3L),
                outputShape = longArrayOf(1L, 640L, 640L, 3L),
            )
        )
        assertTrue(validNhwcU8 is ModelValidationResult.Valid)
        assertEquals(160, (validNhwcU8 as ModelValidationResult.Valid).tileSize)
        assertEquals(4, validNhwcU8.scale)

        val validNhwcFp16 = EnhanceModelRegistry.validateTensorContract(
            ParsedModelHeader(
                inputCount = 1,
                outputCount = 1,
                inputIsFloat = false,
                outputIsFloat = false,
                inputIsFloat16 = true,
                outputIsFloat16 = true,
                inputShape = longArrayOf(1L, 192L, 192L, 3L),
                outputShape = longArrayOf(1L, 768L, 768L, 3L),
            )
        )
        assertTrue(validNhwcFp16 is ModelValidationResult.Valid)
        assertEquals(192, (validNhwcFp16 as ModelValidationResult.Valid).tileSize)
        assertEquals(4, validNhwcFp16.scale)

        // Reject 1x and 5x models
        val r1x = EnhanceModelRegistry.validateTensorContract(
            validHeader(256, 2).copy(outputShape = longArrayOf(1, 3, 256, 256))
        )
        assertTrue(r1x is ModelValidationResult.Invalid)
        assertTrue((r1x as ModelValidationResult.Invalid).reason.contains("1x"))

        val r5x = EnhanceModelRegistry.validateTensorContract(
            validHeader(128, 4).copy(outputShape = longArrayOf(1, 3, 640, 640))
        )
        assertTrue(r5x is ModelValidationResult.Invalid)
        assertTrue((r5x as ModelValidationResult.Invalid).reason.contains("5x"))

        // Reject dynamic shape (-1)
        val rDyn = EnhanceModelRegistry.validateTensorContract(
            valid2xHeader(256).copy(
                inputShape = longArrayOf(1, 3, -1, -1),
                outputShape = longArrayOf(1, 3, -1, -1),
            )
        )
        assertTrue(rDyn is ModelValidationResult.Invalid)
        assertTrue((rDyn as ModelValidationResult.Invalid).reason.contains("Dynamic"))

        // Reject non-square
        val rNonSquare = EnhanceModelRegistry.validateTensorContract(
            valid2xHeader(256).copy(
                inputShape = longArrayOf(1, 3, 256, 192),
                outputShape = longArrayOf(1, 3, 512, 384),
            )
        )
        assertTrue(rNonSquare is ModelValidationResult.Invalid)

        // Reject non-float dtype
        val rInt = EnhanceModelRegistry.validateTensorContract(
            valid2xHeader(256).copy(inputIsFloat = false)
        )
        assertTrue(rInt is ModelValidationResult.Invalid)

        // Reject multi-input/output
        val rIo = EnhanceModelRegistry.validateTensorContract(
            valid2xHeader(256).copy(inputCount = 2)
        )
        assertTrue(rIo is ModelValidationResult.Invalid)
    }

    @Test
    fun executionPlanResolvesExactDownsampleAndTwoPass2xWithLegacyAliases() {
        val assetsRoot = locateAssetsEnhanceDir()
        val sandbox = tempFolder.newFolder("registry_exec_plan")
        val registry = EnhanceModelRegistry(
            builtinDir = File(sandbox, "builtin"),
            customDir = File(sandbox, "custom"),
            epCacheDir = File(sandbox, "ep_cache"),
            assetOpener = { assetPath ->
                FileInputStream(File(assetsRoot, assetPath.removePrefix("enhance_models/")))
            },
            headerInspector = { valid2xHeader() },
        )

        // Legacy alias normalization
        assertEquals("animevideo_v3", registry.normalizeFamilyOrModelId("animevideo_v3_x2"))
        assertEquals("animevideo_v3", registry.normalizeFamilyOrModelId("realesr_animevideov3_x2"))
        assertEquals("animejanai_compact", registry.normalizeFamilyOrModelId("animejanai_compact_x2"))
        assertEquals("realcugan_conservative", registry.normalizeFamilyOrModelId("realcugan_conservative_x3"))

        // 1) Family with exact 2x/3x/4x models -> exact SinglePass
        val av2 = registry.resolveExecutionPlan("animevideo_v3_x2", 2) as ModelExecutionPlan.SinglePass
        assertEquals("animevideo_v3_x2", av2.spec.id)
        assertEquals(2, av2.targetScale)

        val av3 = registry.resolveExecutionPlan("animevideo_v3", 3) as ModelExecutionPlan.SinglePass
        assertEquals("realesr_animevideov3_x3", av3.spec.id)
        assertEquals(3, av3.targetScale)

        val av4 = registry.resolveExecutionPlan("animevideo_v3", 4) as ModelExecutionPlan.SinglePass
        assertEquals("realesr_animevideov3_x4", av4.spec.id)
        assertEquals(4, av4.targetScale)

        // 2) Family with 2x+4x (APISR) -> 3x picks 4x model downsampled to 3x
        val apisr3 = registry.resolveExecutionPlan("apisr_rrdb", 3) as ModelExecutionPlan.SinglePass
        assertEquals("apisr_rrdb_x4", apisr3.spec.id)
        assertEquals(3, apisr3.targetScale)

        // 3) 4x-only family (Real-ESRGAN Anime 6B) -> 2x & 3x pick 4x model resampled cleanly
        val a6b2 = registry.resolveExecutionPlan("realesrgan_anime_6b", 2) as ModelExecutionPlan.SinglePass
        assertEquals("realesrgan_anime_6b_x4", a6b2.spec.id)
        assertEquals(2, a6b2.targetScale)

        // 4) 2x-only family (AnimeJaNai UltraCompact) -> 3x & 4x fall back to TwoPass2x cascade
        val ultra3 = registry.resolveExecutionPlan("animejanai_ultracompact", 3) as ModelExecutionPlan.TwoPass2x
        assertEquals("animejanai_hd_v3_ultracompact_x2", ultra3.spec2x.id)
        assertEquals(3, ultra3.targetScale)

        val ultra4 = registry.resolveExecutionPlan("animejanai_ultracompact", 4) as ModelExecutionPlan.TwoPass2x
        assertEquals("animejanai_hd_v3_ultracompact_x2", ultra4.spec2x.id)
        assertEquals(4, ultra4.targetScale)
    }

    @Test
    fun customModelImportLifecycleEnforcesSizeLimitContractAndCleanup() {
        val sandbox = tempFolder.newFolder("registry_custom")
        val builtinDir = File(sandbox, "builtin")
        val customDir = File(sandbox, "custom")
        val cacheDir = File(sandbox, "ep_cache")

        var inspectedHeader = valid2xHeader(256)
        val newRegistry = {
            EnhanceModelRegistry(
                builtinDir = builtinDir,
                customDir = customDir,
                epCacheDir = cacheDir,
                assetOpener = { ByteArrayInputStream("""{"schemaVersion":1,"models":[]}""".toByteArray()) },
                headerInspector = { inspectedHeader },
            )
        }
        val registry = newRegistry()

        // 1) Reject declared size > 100 MB immediately
        val oversizedDeclared = registry.importCustomModelStream(
            inputStream = ByteArrayInputStream(byteArrayOf(1, 2, 3)),
            displayName = "too_big.onnx",
            declaredSizeBytes = EnhanceModelRegistry.MAX_CUSTOM_MODEL_BYTES + 1L,
        )
        assertTrue(oversizedDeclared is ModelImportResult.Failure)

        // 2) Reject streamed bytes exceeding limit and remove temp file
        val chunkedZeroStream = object : InputStream() {
            var remaining = EnhanceModelRegistry.MAX_CUSTOM_MODEL_BYTES + 4096L
            override fun read(): Int = if (remaining-- > 0) 0 else -1
            override fun read(b: ByteArray, off: Int, len: Int): Int {
                if (remaining <= 0) return -1
                val count = minOf(remaining, len.toLong()).toInt()
                remaining -= count
                return count
            }
        }
        val oversizedStream = registry.importCustomModelStream(
            inputStream = chunkedZeroStream,
            displayName = "stream_overflow.onnx",
            declaredSizeBytes = -1L,
        )
        assertTrue(oversizedStream is ModelImportResult.Failure)
        assertEquals(0, customDir.listFiles { f -> f.name.endsWith(".tmp") }?.size ?: 0)

        // 3) Reject unsupported 5x model cleanly without keeping artifact
        inspectedHeader = valid2xHeader(256).copy(outputShape = longArrayOf(1, 3, 1280, 1280))
        val badContract = registry.importCustomModelStream(
            inputStream = ByteArrayInputStream("fake_5x_onnx".toByteArray()),
            displayName = "realcugan_5x.onnx",
        )
        assertTrue(badContract is ModelImportResult.Failure)
        assertTrue(registry.getCustomModels().isEmpty())

        // 4) Accept valid 2x model, reload registry, and delete cleanly with EP cache cleanup
        inspectedHeader = valid2xHeader(512)
        val ok = registry.importCustomModelStream(
            inputStream = ByteArrayInputStream("valid_2x_onnx_payload".toByteArray()),
            displayName = "Real-CUGAN Conservative.onnx",
        )
        assertTrue(ok is ModelImportResult.Success)
        val importedSpec = (ok as ModelImportResult.Success).spec
        assertEquals(512, importedSpec.tileSize)
        assertTrue(importedSpec.localFile.isFile)

        val reloaded = newRegistry()
        val found = reloaded.findModel(importedSpec.id)
        assertNotNull(found)
        assertEquals(ModelSource.CUSTOM, found!!.source)

        // Create fake EPContext files belonging to this custom model + another model
        val cacheKey = EnhanceModelRegistry.computeEpContextCacheKey(found, "SM8750", "1.29.0")
        File(cacheDir, "${cacheKey}_ctx.onnx").writeText("ctx")
        File(cacheDir, "${cacheKey}_ctx_qnn.bin").writeText("bin")
        val unrelatedCache = File(cacheDir, "animevideo_v3_x2_abcd1234_sm8750_1.29.0_fp16_v1_ctx.onnx").apply {
            writeText("keep")
        }

        assertTrue(reloaded.deleteCustomModel(found.id))
        assertFalse(importedSpec.localFile.exists())
        assertFalse(File(cacheDir, "${cacheKey}_ctx.onnx").exists())
        assertFalse(File(cacheDir, "${cacheKey}_ctx_qnn.bin").exists())
        assertTrue("Unrelated model cache must not be deleted", unrelatedCache.isFile)
    }

    @Test
    fun epCacheKeyDistinguishesShaSocOrtAndPrunesStaleEntries() {
        val sandbox = tempFolder.newFolder("registry_cache")
        val cacheDir = File(sandbox, "ep_cache").apply { mkdirs() }
        val registry = EnhanceModelRegistry(
            builtinDir = File(sandbox, "builtin"),
            customDir = File(sandbox, "custom"),
            epCacheDir = cacheDir,
            assetOpener = { ByteArrayInputStream("""{"schemaVersion":1,"models":[]}""".toByteArray()) },
            headerInspector = { valid2xHeader() },
        )

        val specV1 = EnhanceModelSpec(
            id = "animevideo_v3_x2",
            displayName = "AnimeVideo",
            displayNameZh = "AnimeVideo",
            description = "",
            descriptionZh = "",
            source = ModelSource.BUILTIN,
            assetPath = "a.onnx",
            localFile = File(sandbox, "a.onnx"),
            architecture = "SRVGG",
            sha256 = "9d1b1d97abcdef",
        )
        val specV2 = specV1.copy(sha256 = "ffffffff11112222")

        val k1 = EnhanceModelRegistry.computeEpContextCacheKey(specV1, "SM8750", "1.29.0")
        val k2 = EnhanceModelRegistry.computeEpContextCacheKey(specV2, "SM8750", "1.29.0")
        val kSoc = EnhanceModelRegistry.computeEpContextCacheKey(specV1, "SM8650", "1.29.0")
        val kOrt = EnhanceModelRegistry.computeEpContextCacheKey(specV1, "SM8750", "1.30.0")

        assertNotEquals(k1, k2)
        assertNotEquals(k1, kSoc)
        assertNotEquals(k1, kOrt)

        File(cacheDir, "${k1}_ctx.onnx").writeText("old")
        File(cacheDir, "${k1}_ctx_qnn.bin").writeText("oldbin")
        File(cacheDir, "${k2}_ctx.onnx").writeText("new")

        registry.pruneStaleEpCacheForModel(specV1.id, k2)
        assertFalse(File(cacheDir, "${k1}_ctx.onnx").exists())
        assertFalse(File(cacheDir, "${k1}_ctx_qnn.bin").exists())
        assertTrue(File(cacheDir, "${k2}_ctx.onnx").isFile)
    }

    @Test
    fun tensorContractAccepts1ChannelNhwcUint8LumaAndRejectsMismatchedChannels() {
        val validLuma2x = EnhanceModelRegistry.validateTensorContract(
            ParsedModelHeader(
                inputCount = 1,
                outputCount = 1,
                inputIsFloat = false,
                outputIsFloat = false,
                inputIsUint8 = true,
                outputIsUint8 = true,
                inputShape = longArrayOf(1L, 384L, 384L, 1L),
                outputShape = longArrayOf(1L, 768L, 768L, 1L),
            )
        )
        assertTrue(validLuma2x is ModelValidationResult.Valid)
        assertEquals(384, (validLuma2x as ModelValidationResult.Valid).tileSize)
        assertEquals(2, validLuma2x.scale)

        val validLuma4x = EnhanceModelRegistry.validateTensorContract(
            ParsedModelHeader(
                inputCount = 1,
                outputCount = 1,
                inputIsFloat = false,
                outputIsFloat = false,
                inputIsUint8 = true,
                outputIsUint8 = true,
                inputShape = longArrayOf(1L, 256L, 256L, 1L),
                outputShape = longArrayOf(1L, 1024L, 1024L, 1L),
            )
        )
        assertTrue(validLuma4x is ModelValidationResult.Valid)
        assertEquals(256, (validLuma4x as ModelValidationResult.Valid).tileSize)
        assertEquals(4, validLuma4x.scale)

        val mismatchedCh = EnhanceModelRegistry.validateTensorContract(
            ParsedModelHeader(
                inputCount = 1,
                outputCount = 1,
                inputIsFloat = false,
                outputIsFloat = false,
                inputIsUint8 = true,
                outputIsUint8 = true,
                inputShape = longArrayOf(1L, 384L, 384L, 1L),
                outputShape = longArrayOf(1L, 768L, 768L, 3L),
            )
        )
        assertTrue(mismatchedCh is ModelValidationResult.Invalid)

        assertEquals(1, NativeTileBridge.channelsPerPixel(NativeTileBridge.BUFFER_FORMAT_NHWC_UINT8_LUMA))
        assertEquals(1, NativeTileBridge.bytesPerChannel(NativeTileBridge.BUFFER_FORMAT_NHWC_UINT8_LUMA))
        assertTrue(NativeTileBridge.isNhwcFormat(NativeTileBridge.BUFFER_FORMAT_NHWC_UINT8_LUMA))
        assertEquals(3, NativeTileBridge.channelsPerPixel(NativeTileBridge.BUFFER_FORMAT_NHWC_UINT8))
    }

    @Test
    fun internalMonochromeCompanionsAreHiddenFromUserFamiliesButResolvedByRgbSpec() {
        val manifestJson = """
            {
              "schemaVersion": 2,
              "models": [
                {
                  "id": "ehsr_v4_rgb_x2",
                  "familyId": "ehsr_v4",
                  "familyName": "EhSR Turbo v4",
                  "familyNameZh": "EhSR 极速 v4",
                  "recommendedFor": "both",
                  "displayName": "EhSR Turbo v4 (2x)",
                  "displayNameZh": "EhSR 极速 v4 (2×)",
                  "assetPath": "enhance_models/ehsr_v4_rgb_x2.onnx",
                  "scale": 2,
                  "tileSize": 384,
                  "overlap": 16
                },
                {
                  "id": "ehsr_v4_luma_x2",
                  "familyId": "ehsr_v4_luma",
                  "familyName": "EhSR Turbo v4 Luma",
                  "familyNameZh": "EhSR 极速 v4 灰度",
                  "recommendedFor": "internal_luma",
                  "displayName": "EhSR Turbo v4 Luma (2x)",
                  "displayNameZh": "EhSR 极速 v4 灰度 (2×)",
                  "assetPath": "enhance_models/ehsr_v4_luma_x2.onnx",
                  "scale": 2,
                  "tileSize": 384,
                  "overlap": 16
                }
              ]
            }
        """.trimIndent()

        val sandbox = tempFolder.newFolder("registry_luma_companion")
        val registry = EnhanceModelRegistry(
            builtinDir = File(sandbox, "builtin"),
            customDir = File(sandbox, "custom"),
            epCacheDir = File(sandbox, "cache"),
            assetOpener = { ByteArrayInputStream(manifestJson.toByteArray()) },
            headerInspector = { valid2xHeader() },
        )
        val families = registry.getModelFamilies()
        assertEquals(listOf("ehsr_v4"), families.map { it.id })
        val rgbSpec = registry.findModel("ehsr_v4_rgb_x2")
        assertNotNull(rgbSpec)
        val lumaSpec = registry.findMonochromeCompanion(rgbSpec!!)
        assertNotNull(lumaSpec)
        assertEquals("ehsr_v4_luma_x2", lumaSpec!!.id)
        assertTrue(lumaSpec.isInternalMonochromeCompanion)
        assertEquals(null, registry.findMonochromeCompanion(lumaSpec))
    }

    private fun valid2xHeader(tileSize: Int = 256): ParsedModelHeader = validHeader(tileSize, 2)

    private fun validHeader(tileSize: Int, scale: Int): ParsedModelHeader {
        val out = tileSize.toLong() * scale.toLong()
        return ParsedModelHeader(
            inputCount = 1,
            outputCount = 1,
            inputIsFloat = true,
            outputIsFloat = true,
            inputShape = longArrayOf(1L, 3L, tileSize.toLong(), tileSize.toLong()),
            outputShape = longArrayOf(1L, 3L, out, out),
        )
    }

    private fun locateAssetsEnhanceDir(): File {
        val candidates = listOf(
            File("src/main/assets/enhance_models"),
            File("app/src/main/assets/enhance_models"),
        )
        return candidates.firstOrNull { File(it, "manifest.json").isFile }
            ?: error("Could not locate src/main/assets/enhance_models from cwd=${File(".").absolutePath}")
    }
}
