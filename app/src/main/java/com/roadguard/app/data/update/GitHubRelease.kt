package com.roadguard.app.data.update

import com.google.gson.Gson
import com.google.gson.JsonSyntaxException

/**
 * Null-tolerant mirror of GitHub's /releases/latest payload.
 *
 * Gson fills a *missing* JSON field with null rather than failing, even for
 * Kotlin non-null types (Unsafe allocation, no constructor check). The old
 * model declared `tagName`/`htmlUrl` non-null, so a release without them
 * propagated nulls into the version comparison (NPE) or the update banner
 * (blank download URL). These fields are nullable here on purpose and
 * [GitHubRelease.validationError] decides what may be advertised;
 * [parseGitHubRelease] additionally rejects shapes Gson cannot even map
 * onto this model (arrays, wrongly-typed fields, malformed JSON) by
 * returning null instead of throwing.
 */
data class GitHubRelease(
    @com.google.gson.annotations.SerializedName("tag_name")
    val tagName: String?,
    @com.google.gson.annotations.SerializedName("name")
    val name: String?,
    @com.google.gson.annotations.SerializedName("body")
    val body: String?,
    @com.google.gson.annotations.SerializedName("html_url")
    val htmlUrl: String?,
    @com.google.gson.annotations.SerializedName("assets")
    val assets: List<GitHubAsset?>?,
    @com.google.gson.annotations.SerializedName("published_at")
    val publishedAt: String?
)

data class GitHubAsset(
    @com.google.gson.annotations.SerializedName("name")
    val name: String?,
    @com.google.gson.annotations.SerializedName("browser_download_url")
    val downloadUrl: String?,
    @com.google.gson.annotations.SerializedName("size")
    val size: Long = 0L
) {
    val isApk: Boolean
        get() = name?.trim()?.endsWith(".apk", ignoreCase = true) == true
}

/** True when the release carries at least one APK asset (or a null entry). */
fun GitHubRelease.hasApkAsset(): Boolean = assets.orEmpty().any { it?.isApk == true }

/**
 * Why this release must not be advertised as an app update, or null when it
 * is safe to offer. Besides malformed tags/URLs, a release without any APK
 * asset (e.g. a model-only drop like `v1.0.50-models`) is rejected: the
 * banner's only action opens the release page, so advertising such a
 * release would send users hunting for an APK that does not exist.
 */
fun GitHubRelease.validationError(): String? {
    val tag = tagName
    if (tag.isNullOrBlank()) return "Release is missing tag_name"
    if (parseVersion(tag).scheme == VersionScheme.INVALID) {
        return "Release tag_name is not a valid version: $tag"
    }
    if (htmlUrl.isNullOrBlank()) return "Release is missing html_url"
    if (!hasApkAsset()) return "Release $tag carries no APK asset"
    return null
}

/**
 * Parses a /releases/latest body, returning null for anything that is not a
 * single release object: null/blank/malformed JSON, a JSON array, or fields
 * of the wrong type. [JsonSyntaxException] is the expected Gson failure,
 * but any other runtime failure also maps to null — a broken update payload
 * must degrade to "no update", never to a crash.
 */
internal fun parseGitHubRelease(body: String?, gson: Gson = Gson()): GitHubRelease? {
    if (body.isNullOrBlank()) return null
    return try {
        gson.fromJson(body, GitHubRelease::class.java)
    } catch (e: JsonSyntaxException) {
        null
    } catch (e: RuntimeException) {
        null
    }
}

data class UpdateInfo(
    val tagName: String,
    val versionName: String,
    val releaseNotes: String,
    val downloadUrl: String,
    val isNewer: Boolean
)
