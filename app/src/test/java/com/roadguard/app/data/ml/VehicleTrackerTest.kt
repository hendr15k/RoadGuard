package com.roadguard.app.data.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Contract for the shared [VehicleTracker] used by both analyzers.
 *
 * The regression this pins: the analyzers used to stamp TTC/speed samples
 * with the ML Kit CALLBACK time and kept that state across
 * resetDetectionState(), so (a) a late callback deflated the closing speed,
 * (b) a success/failure callback dispatched before a source switch
 * repopulated the new source's track, and (c) out-of-order callbacks
 * corrupted the median/TTC of newer frames.
 */
class VehicleTrackerTest {

    private fun box(left: Int = 100, top: Int = 200, right: Int = 300, bottom: Int = 400) =
        VehicleBox(left, top, right, bottom)

    /** One continuously approaching car: box grows by 10 px per 200 ms frame. */
    private fun boxAt(step: Int): VehicleBox {
        val g = step * 10
        return box(left = 100 - g, top = 200 - g, right = 300 + g, bottom = 400 + g * 2)
    }

    @Test
    fun speedAndTtcUseCaptureTimeNotCallbackTime() {
        val tracker = VehicleTracker()
        // Frames captured 200 ms apart; callbacks land 5 s late. The wall
        // clock must not enter the computation: dt is capture-to-capture.
        val first = tracker.onDetection(tracker.newToken(1_000), box(), 30f)
        assertNotNull(first)
        assertEquals(Float.MAX_VALUE, first!!.timeToCollision, 0f)
        assertEquals(0f, first.relativeSpeed, 0f)
        assertEquals(1_000L, first.timestampMs)

        val second = tracker.onDetection(tracker.newToken(1_200), box(), 26f)
        assertNotNull(second)
        // Median of {30, 26} is 28; dt = 0.2 s (capture), not ~5 s (callback).
        assertEquals(28f, second!!.distanceMeters, 0.001f)
        assertEquals(1_200L, second.timestampMs)
        assertEquals((30f - 28f) / 0.2f, second.relativeSpeed, 0.01f)
        assertEquals(28f / ((30f - 28f) / 0.2f), second.timeToCollision, 0.01f)
    }

    @Test
    fun resetInvalidatesTokensDispatchedBeforeIt() {
        val tracker = VehicleTracker()
        val preReset = tracker.newToken(1_000)
        tracker.onDetection(preReset, box(), 20f)

        tracker.reset()

        assertFalse(tracker.isCurrent(preReset))
        assertNull(
            "late success from before the reset must not repopulate the track",
            tracker.onDetection(preReset, box(), 10f)
        )
        assertEquals(
            VehicleTracker.NoVehicleResult.IGNORED_STALE,
            tracker.onNoVehicle(preReset)
        )
        assertFalse(
            "late failure from before the reset must not apply",
            tracker.onFailure(preReset)
        )

        // A token minted after the reset works normally again.
        val postReset = tracker.newToken(2_000)
        assertTrue(tracker.isCurrent(postReset))
        assertNotNull(tracker.onDetection(postReset, box(), 25f))
    }

    @Test
    fun failedPreResetCallbackDoesNotWipePostResetTrack() {
        val tracker = VehicleTracker()
        tracker.onDetection(tracker.newToken(1_000), box(), 30f)
        val staleFailure = tracker.newToken(1_200) // dispatched, callback lands later

        tracker.reset()
        tracker.onDetection(tracker.newToken(2_000), boxAt(0), 30f)
        tracker.onDetection(tracker.newToken(2_200), boxAt(1), 26f)

        assertFalse(tracker.onFailure(staleFailure))

        // The post-reset track survived: median still blends both samples.
        val third = tracker.onDetection(tracker.newToken(2_400), boxAt(2), 22f)
        assertEquals(26f, third!!.distanceMeters, 0.001f)
    }

    @Test
    fun outOfOrderCallbacksAreRejectedWithoutCorruptingTheTrack() {
        val tracker = VehicleTracker()
        tracker.onDetection(tracker.newToken(1_000), boxAt(0), 30f)
        val lateOlder = tracker.newToken(1_100)
        tracker.onDetection(tracker.newToken(1_200), boxAt(1), 26f)

        // The 1100 callback lands after the 1200 one: rejected, state intact.
        assertNull(tracker.onDetection(lateOlder, boxAt(0), 99f))

        val newest = tracker.onDetection(tracker.newToken(1_400), boxAt(2), 22f)
        assertEquals(26f, newest!!.distanceMeters, 0.001f) // median of {30, 26, 22}
        assertEquals(1_400L, newest.timestampMs)
    }

    @Test
    fun outOfOrderFailureDoesNotClearANewerTrack() {
        val tracker = VehicleTracker()
        tracker.onDetection(tracker.newToken(1_000), boxAt(0), 30f)
        val lateFailure = tracker.newToken(1_100)
        tracker.onDetection(tracker.newToken(1_200), boxAt(1), 26f)

        assertFalse(tracker.onFailure(lateFailure))

        val third = tracker.onDetection(tracker.newToken(1_400), boxAt(2), 22f)
        assertEquals(26f, third!!.distanceMeters, 0.001f)
    }

    @Test
    fun duplicateCaptureTimeIsRejected() {
        val tracker = VehicleTracker()
        assertNotNull(tracker.onDetection(tracker.newToken(1_000), box(), 30f))
        assertNull(
            "a second callback for the same capture instant must not double-feed the median",
            tracker.onDetection(tracker.newToken(1_000), box(), 10f)
        )
    }

    @Test
    fun switchesToANewVehicleResetHistoryAndAnchor() {
        val tracker = VehicleTracker()
        tracker.onDetection(tracker.newToken(1_000), box(left = 100, right = 300), 30f)
        tracker.onDetection(tracker.newToken(1_200), box(left = 100, right = 300), 28f)

        // Disjoint box: a different, nearer vehicle — must not inherit TTC.
        val switched = tracker.onDetection(
            tracker.newToken(1_400), box(left = 700, right = 900), 12f
        )
        assertEquals(12f, switched!!.distanceMeters, 0.001f)
        assertEquals(0f, switched.relativeSpeed, 0f)
        assertEquals(Float.MAX_VALUE, switched.timeToCollision, 0f)
    }

    @Test
    fun failureClearsHistorySoNextVehicleStartsCold() {
        val tracker = VehicleTracker()
        tracker.onDetection(tracker.newToken(1_000), boxAt(0), 30f)
        tracker.onDetection(tracker.newToken(1_200), boxAt(1), 26f)

        assertTrue(tracker.onFailure(tracker.newToken(1_400)))

        val fresh = tracker.onDetection(tracker.newToken(1_600), box(left = 700, right = 900), 15f)
        assertEquals(15f, fresh!!.distanceMeters, 0.001f)
        assertEquals(0f, fresh.relativeSpeed, 0f)
        assertEquals(Float.MAX_VALUE, fresh.timeToCollision, 0f)
    }

    @Test
    fun distanceHistoryIsBoundedToFiveAndMedianSmoothed() {
        val tracker = VehicleTracker()
        var sample: VehicleTracker.Sample? = null
        // Same box (IoU 1.0) with one outlier spike; the window keeps only
        // the last five values, so the spike leaves the median eventually.
        for ((i, d) in listOf(100f, 100f, 100f, 100f, 10f, 14f, 14f).withIndex()) {
            sample = tracker.onDetection(tracker.newToken(1_000L + i * 200), box(), d)
        }
        // Last five accepted: {100, 100, 10, 14, 14} -> median 14.
        assertEquals(14f, sample!!.distanceMeters, 0.001f)
    }

    @Test
    fun noVehicleKeepsYoungTrackAndExpiresOldOneByCaptureTime() {
        val tracker = VehicleTracker()
        tracker.onDetection(tracker.newToken(1_000), box(), 30f)

        assertEquals(
            VehicleTracker.NoVehicleResult.KEPT,
            tracker.onNoVehicle(tracker.newToken(2_000)) // 1.0 s gap
        )
        // Next detection still blends with the kept history (median of 30, 26).
        val afterGap = tracker.onDetection(tracker.newToken(2_200), box(), 26f)
        assertEquals(28f, afterGap!!.distanceMeters, 0.001f)

        assertEquals(
            VehicleTracker.NoVehicleResult.EXPIRED,
            tracker.onNoVehicle(tracker.newToken(5_300)) // 3.1 s after last vehicle
        )
        // Track dropped: the next detection starts cold (no inherited anchor).
        val fresh = tracker.onDetection(tracker.newToken(5_500), box(), 40f)
        assertEquals(40f, fresh!!.distanceMeters, 0.001f)
        assertEquals(0f, fresh.relativeSpeed, 0f)
    }

    @Test
    fun noVehicleBeforeAnyDetectionKeepsEmptyState() {
        val tracker = VehicleTracker()
        assertEquals(
            VehicleTracker.NoVehicleResult.KEPT,
            tracker.onNoVehicle(tracker.newToken(1_000))
        )
        val sample = tracker.onDetection(tracker.newToken(1_200), box(), 33f)
        assertEquals(33f, sample!!.distanceMeters, 0.001f)
    }

    @Test
    fun resetClearsTrackAndHistory() {
        val tracker = VehicleTracker()
        tracker.onDetection(tracker.newToken(1_000), boxAt(0), 30f)
        tracker.onDetection(tracker.newToken(1_200), boxAt(1), 26f)

        tracker.reset()

        // Same boxes as before the reset, but history/anchor start cold.
        val sample = tracker.onDetection(tracker.newToken(2_000), boxAt(2), 22f)
        assertEquals(22f, sample!!.distanceMeters, 0.001f)
        assertEquals(0f, sample.relativeSpeed, 0f)
        assertEquals(Float.MAX_VALUE, sample.timeToCollision, 0f)
    }

    @Test
    fun tokenMintRejectsAStaleGenerationAtomically() {
        val tracker = VehicleTracker()
        val generation = tracker.generation
        tracker.reset()

        assertNull(
            "a frame started before reset must not receive a post-reset token",
            tracker.newTokenIfGeneration(generation, 1_000)
        )
        assertNotNull(tracker.newTokenIfGeneration(tracker.generation, 1_200))
    }

    @Test
    fun backwardWallClockStepResynchronizesInsteadOfStoppingAllSamples() {
        val tracker = VehicleTracker()
        tracker.onDetection(tracker.newToken(10_000), boxAt(0), 30f)
        tracker.onDetection(tracker.newToken(10_200), boxAt(1), 26f)

        // NTP/user clock steps back one hour: a new frame now has a SMALLER
        // capture time but a newer sequence. It must be accepted cold rather
        // than silently dropping every sample until wall time catches up.
        val afterStep = tracker.onDetection(tracker.newToken(1_000), boxAt(2), 22f)
        assertNotNull(afterStep)
        assertEquals(22f, afterStep!!.distanceMeters, 0.001f)
        assertEquals(0f, afterStep.relativeSpeed, 0f)
        assertEquals(Float.MAX_VALUE, afterStep.timeToCollision, 0f)

        // Subsequent frames resume normal capture-to-capture TTC.
        val next = tracker.onDetection(tracker.newToken(1_200), boxAt(3), 20f)
        assertNotNull(next)
        assertEquals(21f, next!!.distanceMeters, 0.001f)
        assertTrue(next.relativeSpeed > 0f)
    }
}
