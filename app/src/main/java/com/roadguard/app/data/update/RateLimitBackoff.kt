package com.roadguard.app.data.update

/**
 * How long to stop calling the GitHub API after a rate-limit response.
 *
 * GitHub answers a *primary* rate limit with 403 + `X-RateLimit-Reset` and
 * **no** `Retry-After`; secondary/abuse limits tend to arrive as 429 with
 * `Retry-After` (403 also occurs). Both statuses are treated identically
 * ([isRateLimitStatus]). Defaulting a missing `Retry-After` to 60 s made
 * the app retry every minute while the real window is an hour (60
 * requests/h unauthenticated) — and every retry burned one of the remaining
 * requests, so it could never recover.
 *
 * Pure so the header handling is unit-testable without a network or a
 * Context. Values saturate instead of overflowing: a corrupt/absurd header
 * must not wrap the backoff negative and silently lift the gate.
 */
internal fun rateLimitBackoffMs(
    retryAfterSeconds: Long?,
    resetEpochSeconds: Long?,
    nowMs: Long,
    defaultMs: Long
): Long = when {
    retryAfterSeconds != null -> {
        val seconds = retryAfterSeconds.coerceAtLeast(0L)
        if (seconds > Long.MAX_VALUE / 1000L) Long.MAX_VALUE / 1000L * 1000L else seconds * 1000L
    }
    resetEpochSeconds != null -> {
        if (resetEpochSeconds > Long.MAX_VALUE / 1000L) {
            Long.MAX_VALUE / 1000L * 1000L - nowMs
        } else {
            (resetEpochSeconds * 1000L - nowMs).coerceAtLeast(0L)
        }
    }
    else -> defaultMs
}

/** 403 (primary limit) and 429 (secondary limit / Too Many Requests). */
internal fun isRateLimitStatus(responseCode: Int): Boolean =
    responseCode == 403 || responseCode == 429

/** In-memory retry gate: no API call is made until the backoff has elapsed. */
internal class RateLimitGate(private val monotonicNowMs: () -> Long = { android.os.SystemClock.elapsedRealtime() }) {

    @Volatile
    private var blockedUntilMs: Long = 0L

    fun isBlocked(nowMs: Long = monotonicNowMs()): Boolean = nowMs < blockedUntilMs

    fun remainingMs(nowMs: Long = monotonicNowMs()): Long = (blockedUntilMs - nowMs).coerceAtLeast(0L)

    fun blockFor(waitMs: Long, nowMs: Long = monotonicNowMs()) {
        val wait = waitMs.coerceAtLeast(0L)
        blockedUntilMs = if (wait > Long.MAX_VALUE - nowMs) Long.MAX_VALUE else nowMs + wait
    }
}
