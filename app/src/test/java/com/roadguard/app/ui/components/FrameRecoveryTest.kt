package com.roadguard.app.ui.components

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression contract for frame-extraction recovery in VideoPreview.
 *
 * The old loop `break`ed out after MAX_CONSECUTIVE_FRAME_FAILURES (5): the
 * coroutine ended, the Job holder still referenced the finished job, so the
 * `job == null` guard in the play listener never restarted it — detection
 * stayed dead until the user paused and played again. Recovery must instead
 * be unbounded in attempts but bounded in pace: exponential, capped,
 * cancellable backoff; periodic retriever rebuild; a degraded flag the UI
 * can surface; and a full reset on the next successful frame.
 */
class FrameRecoveryTest {

    @Test
    fun firstFailureUsesBaseDelay() {
        assertEquals(FRAME_RETRY_BASE_DELAY_MS, frameRetryBackoffMs(1))
    }

    @Test
    fun backoffDoublesPerConsecutiveFailure() {
        var previous = frameRetryBackoffMs(1)
        for (failures in 2..5) {
            val current = frameRetryBackoffMs(failures)
            assertEquals(previous * 2, current)
            previous = current
        }
    }

    @Test
    fun backoffIsCappedSoARetryNeverStallsDetectionForGood() {
        assertEquals(FRAME_RETRY_MAX_DELAY_MS, frameRetryBackoffMs(50))
        assertTrue(frameRetryBackoffMs(8) <= FRAME_RETRY_MAX_DELAY_MS)
    }

    @Test
    fun nonPositiveFailureCountsFallBackToBaseDelay() {
        assertEquals(FRAME_RETRY_BASE_DELAY_MS, frameRetryBackoffMs(0))
        assertEquals(FRAME_RETRY_BASE_DELAY_MS, frameRetryBackoffMs(-3))
    }

    @Test
    fun failureStreakNeverTerminatesAndStaysBounded() {
        val tracker = FrameRecoveryTracker()
        // 50 failures in a row: every single one must still produce a finite,
        // bounded retry delay — the regression was treating #5 as terminal.
        repeat(50) {
            val outcome = tracker.onFailure()
            assertTrue(outcome.retryDelayMs in FRAME_RETRY_BASE_DELAY_MS..FRAME_RETRY_MAX_DELAY_MS)
        }
        assertEquals(50, tracker.consecutiveFailures)
        assertTrue(tracker.isDegraded)
    }

    @Test
    fun degradedIsReportedOnlyForAProlongedStreak() {
        val tracker = FrameRecoveryTracker()
        assertFalse(tracker.onFailure().degraded)
        assertFalse(tracker.onFailure().degraded)
        assertTrue(tracker.onFailure().degraded)
        assertTrue(tracker.isDegraded)
    }

    @Test
    fun retrieverIsReinitializedPeriodicallyDuringALongStreak() {
        val tracker = FrameRecoveryTracker()
        val reinits = (1..9).map { tracker.onFailure().reinitializeRetriever }

        assertEquals(3, reinits.count { it })
        assertTrue(reinits[FRAME_REINITIALIZE_EVERY_FAILURES - 1])
        assertFalse(reinits.first())
        assertFalse(reinits[1])
    }

    @Test
    fun successResetsStreakDegradedFlagAndBackoff() {
        val tracker = FrameRecoveryTracker()
        repeat(4) { tracker.onFailure() }

        tracker.onSuccess()

        assertEquals(0, tracker.consecutiveFailures)
        assertFalse(tracker.isDegraded)
        assertEquals(FRAME_RETRY_BASE_DELAY_MS, tracker.onFailure().retryDelayMs)
    }
}
