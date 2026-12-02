package com.hippo.util

import org.junit.Assert.assertEquals
import org.junit.Test

class AppHelperVersionTest {

    @Test
    fun compareVersion_comparesStandardAndEnhancedSuffixesCorrectly() {
        assertEquals(1, AppHelper.compareVersion("2.0.2.10-enhance.1", "2.0.2.9"))
        assertEquals(1, AppHelper.compareVersion("2.0.2.10-enhance.1", "2.0.2.10"))
        assertEquals(-1, AppHelper.compareVersion("2.0.2.10-enhance.1", "2.0.2.10-enhance.2"))
        assertEquals(-1, AppHelper.compareVersion("2.0.2.10-enhance.2", "2.0.2.10-enhance.10"))
        assertEquals(0, AppHelper.compareVersion("2.0.2.10-enhance.2", "2.0.2.10-enhance.2"))
    }

    @Test
    fun compareVersion_handlesPrereleaseTrailingZerosPrefixAndBuildMetadata() {
        assertEquals(-1, AppHelper.compareVersion("2.0.2.10-rc.1", "2.0.2.10"))
        assertEquals(0, AppHelper.compareVersion("2.0.2", "2.0.2.0"))
        assertEquals(0, AppHelper.compareVersion("v2.0.2.10-enhance.2+build1", "2.0.2.10-enhance.2"))
        assertEquals(0, AppHelper.compareVersion("2.0.2.10-enhance", "2.0.2.10-enhance.0"))
    }

    @Test
    fun compareVersion_handlesNullEmptyAndMalformedStringsWithoutThrowing() {
        assertEquals(-1, AppHelper.compareVersion(null, "1.0"))
        assertEquals(1, AppHelper.compareVersion("1.0", null))
        assertEquals(0, AppHelper.compareVersion(null, ""))
        assertEquals(0, AppHelper.compareVersion("abc", "def"))
        assertEquals(1, AppHelper.compareVersion("2.0.2.10-enhance.1", "non-numeric"))
        assertEquals(-1, AppHelper.compareVersion("1.0-alpha.1", "1.0-enhance.1"))
    }
}
