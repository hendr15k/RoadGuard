package com.roadguard.app.data.update

import android.content.Context
import android.util.Log
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.net.HttpURLConnection
import java.net.URL
import javax.inject.Inject
import javax.inject.Singleton

@Singleton
class GitHubApiService @Inject constructor(
    @ApplicationContext private val context: Context
) {

    companion object {
        private const val TAG = "GitHubApiService"
        // /releases/latest statt Listen-Endpoint: die Liste (?per_page=1 +
        // first()) kann einen Prerelease/Draft als "latest" liefern; der
        // latest-Endpoint filtert diese serverseitig heraus. Liefert ein
        // Objekt statt eines Arrays — Parsing unten folgt dem.
        private const val RELEASES_URL = "https://api.github.com/repos/hendr15k/RoadGuard/releases/latest"

        /**
         * Backoff when a rate-limit response (403 or 429) carries neither
         * Retry-After nor a reset stamp. `internal` so the JVM tests assert
         * the production value itself, not a test-local copy.
         */
        internal const val DEFAULT_BACKOFF_MS = 300_000L
    }

    private val rateLimitGate = RateLimitGate()

    /**
     * Fetches the latest published release.
     *
     * Rate limits (403 primary, 429 secondary) arm the backoff gate and fail
     * locally on retry until it expires instead of spending more quota. A
     * 200 body is parsed via [parseGitHubRelease] and then validated:
     * missing/blank tag/html_url, an unparseable tag, or a release with no
     * APK asset (model-only drop) all become failures rather than a
     * propagated success — the caller must not advertise them.
     */
    suspend fun getLatestRelease(): Result<GitHubRelease> = withContext(Dispatchers.IO) {
        val now = System.currentTimeMillis()
        if (rateLimitGate.isBlocked(now)) {
            val remainingSec = rateLimitGate.remainingMs(now) / 1000
            return@withContext Result.failure(
                Exception("Rate limited. Try again in $remainingSec seconds.")
            )
        }

        val connection = try {
            val url = URL(RELEASES_URL)
            url.openConnection() as HttpURLConnection
        } catch (e: Exception) {
            Log.e(TAG, "Exception opening connection", e)
            return@withContext Result.failure(e)
        }

        try {
            connection.requestMethod = "GET"
            connection.setRequestProperty("Accept", "application/vnd.github+json")
            connection.setRequestProperty("User-Agent", "RoadGuard-Android")
            connection.connectTimeout = 10000
            connection.readTimeout = 10000

            val responseCode = connection.responseCode
            if (isRateLimitStatus(responseCode)) {
                // GitHub answers a *primary* rate limit with 403 +
                // X-RateLimit-Reset and no Retry-After at all; secondary
                // limits arrive as 429 (and 403). Both arms the gate. See
                // [rateLimitBackoffMs].
                val nowMs = System.currentTimeMillis()
                val waitMs = rateLimitBackoffMs(
                    retryAfterSeconds = connection.getHeaderField("Retry-After")?.toLongOrNull(),
                    resetEpochSeconds = connection.getHeaderField("X-RateLimit-Reset")?.toLongOrNull(),
                    nowMs = nowMs,
                    defaultMs = DEFAULT_BACKOFF_MS
                )
                rateLimitGate.blockFor(waitMs, nowMs)
                val waitSec = waitMs / 1000
                Log.w(TAG, "Rate limited ($responseCode). Backing off for $waitSec s")
                return@withContext Result.failure(
                    Exception("Rate limited. Try again in $waitSec seconds.")
                )
            }

            if (responseCode == HttpURLConnection.HTTP_OK) {
                val response = connection.inputStream.bufferedReader().use { it.readText() }
                // /releases/latest liefert ein einzelnes Objekt (kein Array).
                // Malformed/wrongly-shaped bodies parse to null; a parsed but
                // incomplete release (missing tag/html_url, no APK asset) is
                // rejected by validationError() instead of being advertised.
                val release = parseGitHubRelease(response)
                    ?: return@withContext Result.failure(Exception("No releases found"))
                release.validationError()?.let { error ->
                    Log.e(TAG, "Rejecting latest release: $error")
                    return@withContext Result.failure(Exception(error))
                }
                Result.success(release)
            } else {
                Log.e(TAG, "HTTP Error: $responseCode")
                Result.failure(Exception("HTTP Error: $responseCode"))
            }
        } catch (e: Exception) {
            Log.e(TAG, "Exception fetching releases", e)
            Result.failure(e)
        } finally {
            connection.disconnect()
        }
    }

    /**
     * Downloads-page URL of the latest valid release, or failure when the
     * release carries none. Unused by the UI (the banner opens
     * [GitHubRelease.htmlUrl] directly); kept so no caller can resurrect the
     * old "success(null)" path.
     */
    suspend fun getLatestApkUrl(): Result<String> = withContext(Dispatchers.IO) {
        getLatestRelease().map { release -> release.htmlUrl.orEmpty() }
    }
}
