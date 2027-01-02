package com.roadguard.app.data.update

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Contract for the rate-limit backoff. GitHub sends a primary rate limit as
 * 403 (or 429) + `X-RateLimit-Reset` with no `Retry-After`; treating the
 * missing header as "60 seconds" made the updater poll once a minute
 * through a one-hour window and spend the remaining quota on the polls.
 *
 * The production-default test pins [GitHubApiService.DEFAULT_BACKOFF_MS]
 * itself — an earlier version only asserted a test-local literal, so the
 * shipped default could regress to a minute without any test noticing.
 */
class RateLimitBackoffTest {

    private val nowMs = 1_700_000_000_000L
    private val default = 300_000L

    @Test
    fun retryAfterWinsWhenPresent() {
        assertEquals(45_000L, rateLimitBackoffMs(45L, null, nowMs, default))
    }

    @Test
    fun aPrimaryLimitUsesTheResetStampNotTheDefault() {
        // Reset 20 minutes in the future.
        val resetEpochSeconds = (nowMs + 20 * 60_000L) / 1000L

        assertEquals(20 * 60_000L, rateLimitBackoffMs(null, resetEpochSeconds, nowMs, default))
    }

    @Test
    fun retryAfterBeatsTheResetStampWhenBothArePresent() {
        val resetEpochSeconds = (nowMs + 20 * 60_000L) / 1000L

        assertEquals(10_000L, rateLimitBackoffMs(10L, resetEpochSeconds, nowMs, default))
    }

    @Test
    fun anAlreadyElapsedResetDoesNotProduceANegativeWait() {
        val resetEpochSeconds = (nowMs - 60_000L) / 1000L

        assertEquals(0L, rateLimitBackoffMs(null, resetEpochSeconds, nowMs, default))
    }

    @Test
    fun withoutAnyHeaderTheDefaultIsUsed() {
        assertEquals(default, rateLimitBackoffMs(null, null, nowMs, default))
    }

    @Test
    fun theProductionDefaultBackoffIsFiveMinutesNotOne() {
        assertEquals(300_000L, GitHubApiService.DEFAULT_BACKOFF_MS)
        assertTrue(
            "a flat minute kept the updater hammering a one-hour rate-limit window",
            GitHubApiService.DEFAULT_BACKOFF_MS >= 5 * 60_000L
        )
    }

    @Test
    fun status429IsRateLimitedJustLike403() {
        assertTrue(isRateLimitStatus(403))
        assertTrue(isRateLimitStatus(429))
        assertFalse(isRateLimitStatus(200))
        assertFalse(isRateLimitStatus(404))
        assertFalse(isRateLimitStatus(500))
    }

    @Test
    fun retryGateBlocksRetriesForTheWholeProductionDefault() {
        var monotonicNow = 10_000L
        val gate = RateLimitGate { monotonicNow }
        val waitMs = rateLimitBackoffMs(null, null, nowMs, GitHubApiService.DEFAULT_BACKOFF_MS)
        gate.blockFor(waitMs)

        assertTrue(gate.isBlocked())
        assertEquals(waitMs, gate.remainingMs())
        monotonicNow += waitMs - 1_000L
        assertTrue(gate.isBlocked())
        monotonicNow += 1_000L
        assertFalse(gate.isBlocked())
    }

    @Test
    fun retryGateBlocksRetriesAfterARetryAfterBackoffAsSentWith429() {
        var monotonicNow = 10_000L
        val gate = RateLimitGate { monotonicNow }
        gate.blockFor(rateLimitBackoffMs(30L, null, nowMs, default))
        monotonicNow += 29_000L
        assertTrue(gate.isBlocked())
        monotonicNow += 1_000L
        assertFalse(gate.isBlocked())
    }

    @Test
    fun retryGateIsOpenByDefaultAndAfterZeroWait() {
        var monotonicNow = 10_000L
        val gate = RateLimitGate { monotonicNow }
        assertFalse(gate.isBlocked())

        gate.blockFor(0L)
        assertFalse(gate.isBlocked())
    }

    @Test
    fun negativeRetryAfterDoesNotProduceANegativeWait() {
        assertEquals(0L, rateLimitBackoffMs(-5L, null, nowMs, default))
    }

    @Test
    fun hugeRateLimitValuesSaturateInsteadOfOverflowingNegative() {
        val saturatedMs = Long.MAX_VALUE / 1000L * 1000L

        assertEquals(saturatedMs, rateLimitBackoffMs(Long.MAX_VALUE, null, nowMs, default))
        assertEquals(
            saturatedMs - nowMs,
            rateLimitBackoffMs(null, Long.MAX_VALUE, nowMs, default)
        )
    }
}
