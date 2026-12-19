package com.roadguard.app.data.update

import com.google.gson.Gson
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression contract for turning a /releases/latest body into an advertised
 * update. Gson fills missing JSON fields with null instead of failing, so
 * the old non-null model happily propagated null tag/htmlUrl into the
 * version comparison (NPE) or the update banner. Every malformed shape
 * below must parse-or-reject without throwing, and a release that carries
 * no APK (a model-only drop) must never be advertised.
 */
class GitHubReleaseValidationTest {

    private val gson = Gson()

    private val goodTag = "\"vv1.0.69\""
    private val goodUrl = "\"https://github.com/hendr15k/RoadGuard/releases/tag/vv1.0.69\""
    private val apkAssets =
        """[{"name":"app-debug.apk","browser_download_url":"https://example.com/app-debug.apk","size":42}]"""

    private fun jsonWith(tagNameJson: String, htmlUrlJson: String, assetsJson: String): String =
        """{"tag_name": $tagNameJson, "html_url": $htmlUrlJson, "assets": $assetsJson}"""

    private fun parse(json: String?) = parseGitHubRelease(json, gson)

    @Test
    fun completeReleasePassesValidation() {
        val release = parse(jsonWith(goodTag, goodUrl, apkAssets))

        assertNotNull(release)
        assertEquals("vv1.0.69", release!!.tagName)
        assertEquals(
            "https://github.com/hendr15k/RoadGuard/releases/tag/vv1.0.69",
            release.htmlUrl
        )
        assertTrue(release.hasApkAsset())
        assertNull(release.validationError())
    }

    @Test
    fun missingOptionalFieldsDoNotRejectAnOtherwiseValidRelease() {
        // No name/body/published_at in this payload — all optional.
        val release = parse(jsonWith(goodTag, goodUrl, apkAssets))

        assertNotNull(release)
        assertNull(release!!.validationError())
    }

    @Test
    fun missingTagNameIsRejectedWithoutCrashing() {
        val release = parse("""{"html_url": $goodUrl, "assets": $apkAssets}""")

        assertNotNull(release)
        assertNull(release!!.tagName)
        assertNotNull(release.validationError())
    }

    @Test
    fun blankTagNameIsRejected() {
        val release = parse(jsonWith("\"   \"", goodUrl, apkAssets))

        assertNotNull(release)
        assertNotNull(release!!.validationError())
    }

    @Test
    fun explicitNullTagNameIsRejected() {
        val release = parse(jsonWith("null", goodUrl, apkAssets))

        assertNotNull(release)
        assertNull(release!!.tagName)
        assertNotNull(release.validationError())
    }

    @Test
    fun missingHtmlUrlIsRejectedWithoutCrashing() {
        val release = parse("""{"tag_name": $goodTag, "assets": $apkAssets}""")

        assertNotNull(release)
        assertNull(release!!.htmlUrl)
        assertNotNull(release.validationError())
    }

    @Test
    fun blankHtmlUrlIsRejected() {
        val release = parse(jsonWith(goodTag, "\"\"", apkAssets))

        assertNotNull(release)
        assertNotNull(release!!.validationError())
    }

    @Test
    fun explicitNullHtmlUrlIsRejected() {
        val release = parse(jsonWith(goodTag, "null", apkAssets))

        assertNotNull(release)
        assertNull(release!!.htmlUrl)
        assertNotNull(release.validationError())
    }

    @Test
    fun unparseableTagNameIsRejected() {
        val release = parse(jsonWith("\"not-a-version\"", goodUrl, apkAssets))

        assertNotNull(release)
        val error = release!!.validationError()
        assertNotNull(error)
        assertTrue(error!!.contains("not-a-version"))
    }

    @Test
    fun modelOnlyReleaseIsNeverAdvertised() {
        val modelAssets =
            """[{"name":"ufld-model.onnx","browser_download_url":"https://example.com/ufld-model.onnx","size":42},""" +
                """{"name":"labels.txt","browser_download_url":"https://example.com/labels.txt","size":7}]"""
        val release = parse(jsonWith("\"v1.0.50-models\"", goodUrl, modelAssets))

        assertNotNull(release)
        assertFalse(release!!.hasApkAsset())
        assertNotNull(release.validationError())
    }

    @Test
    fun releaseWithoutAnyAssetsIsRejected() {
        val missingAssets = parse("""{"tag_name": $goodTag, "html_url": $goodUrl}""")
        val emptyAssets = parse(jsonWith(goodTag, goodUrl, "[]"))

        assertNotNull(missingAssets)
        assertNotNull(missingAssets!!.validationError())
        assertNotNull(emptyAssets)
        assertNotNull(emptyAssets!!.validationError())
    }

    @Test
    fun apkAssetMatchIsCaseInsensitive() {
        val assets =
            """[{"name":"RoadGuard-Debug.APK","browser_download_url":"https://example.com/RoadGuard-Debug.APK","size":42}]"""
        val release = parse(jsonWith(goodTag, goodUrl, assets))

        assertNotNull(release)
        assertTrue(release!!.hasApkAsset())
        assertNull(release.validationError())
    }

    @Test
    fun nullAssetEntriesDoNotCrashValidation() {
        val nullThenApk =
            """[null, {"name":"app-debug.apk","browser_download_url":"https://example.com/app-debug.apk","size":42}]"""
        val withNulls = parse(jsonWith(goodTag, goodUrl, nullThenApk))
        val onlyNulls = parse(jsonWith(goodTag, goodUrl, "[null]"))

        assertNotNull(withNulls)
        assertTrue(withNulls!!.hasApkAsset())
        assertNull(withNulls.validationError())

        assertNotNull(onlyNulls)
        assertFalse(onlyNulls!!.hasApkAsset())
        assertNotNull(onlyNulls.validationError())
    }

    @Test
    fun assetWithMissingFieldsDoesNotCrashValidation() {
        val release = parse(jsonWith(goodTag, goodUrl, "[{}]"))

        assertNotNull(release)
        assertFalse(release!!.hasApkAsset())
        assertNotNull(release.validationError())
    }

    @Test
    fun emptyObjectIsRejectedWithoutCrashing() {
        val release = parse("{}")

        assertNotNull(release)
        assertNull(release!!.tagName)
        assertNull(release.htmlUrl)
        assertNotNull(release.validationError())
    }

    @Test
    fun malformedJsonParsesToNullInsteadOfThrowing() {
        assertNull(parse("{not json"))
        assertNull(parse("""{"tag_name": $goodTag,"""))
        assertNull(parse("\"just a string\""))
    }

    @Test
    fun wronglyShapedJsonParsesToNullInsteadOfThrowing() {
        assertNull(parse("null"))
        assertNull(parse(""))
        assertNull(parse("   "))
        assertNull(parse(null))
        // An array where the single-object endpoint must deliver an object.
        assertNull(parse("[]"))
        // Wrong field types must not escape as JsonSyntaxException.
        assertNull(parse(jsonWith(goodTag, goodUrl, "\"nope\"")))
        assertNull(parse(jsonWith(goodTag, """{"href":"x"}""", apkAssets)))
    }
}
