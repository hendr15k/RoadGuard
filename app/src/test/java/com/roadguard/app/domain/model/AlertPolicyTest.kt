package com.roadguard.app.domain.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * Contract for the alert gate between raw detections and the driver-facing
 * alarm. Raw LaneInfo/VehicleDistance arrive at ~5 Hz from two independent
 * pipelines (live camera or a video file that can be paused), so a single frame
 * must never trigger an alarm, a stale sample must not keep one ringing, and a
 * collision must always outrank a lane drift.
 *
 * The tests below feed the two pipelines independently. Feeding both on every
 * step (as this file used to) can never observe the "only one pipeline
 * published this tick" case that MainViewModel actually produces.
 */
class AlertPolicyTest {

    private lateinit var policy: AlertPolicy

    private val driftingLeft = LaneInfo(
        isDriftingLeft = true,
        confidence = 0.9f,
        leftLaneVisible = true,
        rightLaneVisible = true
    )
    private val driftingRight = LaneInfo(
        isDriftingRight = true,
        confidence = 0.9f,
        leftLaneVisible = true,
        rightLaneVisible = true
    )
    private val tooClose = VehicleDistance(
        distanceMeters = 8f,
        isTooClose = true,
        timeToCollision = 1.5f,
        timestamp = 0L
    )

    @Before
    fun setUp() {
        policy = AlertPolicy()
    }

    private fun feed(
        nowMs: Long,
        laneInfo: LaneInfo? = null,
        distance: VehicleDistance? = null,
        settings: AppSettings = AppSettings()
    ) = policy.evaluate(
        settings = settings,
        // Tests feed logical frames: stamp them fresh so the STALE_MS gate
        // (meant for paused video/stalled pipelines) never fires here.
        laneInfo = laneInfo?.copy(timestamp = nowMs),
        distance = distance?.copy(timestamp = nowMs),
        nowMs = nowMs
    )

    private fun AlertState.typeOrNull(): WarningType? = (this as? AlertState.Warning)?.type
    private fun AlertState.phaseOrNull(): AlertPhase? = (this as? AlertState.Warning)?.phase

    // --- confirmation -------------------------------------------------------

    @Test
    fun aSingleHazardFrameDoesNotAlarm() {
        val evaluation = feed(nowMs = 1_000, laneInfo = driftingLeft)

        assertEquals(WarningType.LaneDepartureLeft, evaluation.state.typeOrNull())
        assertEquals(AlertPhase.CONFIRMING, evaluation.state.phaseOrNull())
        assertNull("no alarm before the confirmation window elapsed", evaluation.signal)
    }

    @Test
    fun aHazardAlarmsAfterItPersistsLongEnough() {
        feed(nowMs = 1_000, laneInfo = driftingLeft)
        val evaluation = feed(nowMs = 1_000 + AlertPolicy.LANE_CONFIRM_MS, laneInfo = driftingLeft)

        assertEquals(WarningType.LaneDepartureLeft, evaluation.state.typeOrNull())
        assertEquals(AlertPhase.ACTIVE, evaluation.state.phaseOrNull())
        assertEquals(WarningType.LaneDepartureLeft, evaluation.signal?.type)
        assertEquals(0, evaluation.signal?.repeatIndex)
    }

    @Test
    fun anIntermittentHazardNeverConfirms() {
        feed(nowMs = 1_000, laneInfo = driftingLeft)
        feed(nowMs = 1_200, laneInfo = null)
        feed(nowMs = 1_400, laneInfo = driftingLeft)
        feed(nowMs = 1_600, laneInfo = null)
        val evaluation = feed(nowMs = 1_800, laneInfo = driftingLeft)

        assertEquals(AlertPhase.CONFIRMING, evaluation.state.phaseOrNull())
        assertNull(evaluation.signal)
    }

    @Test
    fun collisionConfirmsFasterThanLaneDrift() {
        feed(nowMs = 1_000, distance = tooClose)
        val evaluation = feed(nowMs = 1_000 + AlertPolicy.COLLISION_CONFIRM_MS, distance = tooClose)

        assertEquals(WarningType.ForwardCollision, evaluation.state.typeOrNull())
        assertEquals(AlertPhase.ACTIVE, evaluation.state.phaseOrNull())
        assertTrue(AlertPolicy.COLLISION_CONFIRM_MS < AlertPolicy.LANE_CONFIRM_MS)
    }

    // --- priority -----------------------------------------------------------

    @Test
    fun collisionOutranksLaneDeparture() {
        val evaluation = feed(nowMs = 1_100, laneInfo = driftingLeft, distance = tooClose)

        assertEquals(WarningType.ForwardCollision, evaluation.state.typeOrNull())
    }

    @Test
    fun priorityHandoverRestartsConfirmation() {
        feed(nowMs = 1_000, laneInfo = driftingLeft, distance = tooClose)
        val collision = feed(
            nowMs = 1_000 + AlertPolicy.COLLISION_CONFIRM_MS,
            laneInfo = driftingLeft,
            distance = tooClose
        )

        assertEquals(WarningType.ForwardCollision, collision.state.typeOrNull())
        assertEquals(AlertPhase.ACTIVE, collision.state.phaseOrNull())

        // Collision clears, lane drift takes over — it must start from scratch.
        val afterHandover = feed(
            nowMs = 1_200 + AlertPolicy.COLLISION_CONFIRM_MS,
            laneInfo = driftingLeft
        )
        assertEquals(WarningType.LaneDepartureLeft, afterHandover.state.typeOrNull())
        assertEquals(AlertPhase.CONFIRMING, afterHandover.state.phaseOrNull())
        assertNull(afterHandover.signal)
    }

    @Test
    fun switchingDriftDirectionRestartsConfirmation() {
        feed(nowMs = 1_000, laneInfo = driftingLeft)
        feed(nowMs = 1_000 + AlertPolicy.LANE_CONFIRM_MS, laneInfo = driftingLeft)

        val evaluation = feed(nowMs = 1_100 + AlertPolicy.LANE_CONFIRM_MS, laneInfo = driftingRight)

        assertEquals(WarningType.LaneDepartureRight, evaluation.state.typeOrNull())
        assertEquals(AlertPhase.CONFIRMING, evaluation.state.phaseOrNull())
    }

    // --- settings -----------------------------------------------------------

    @Test
    fun aDisabledWarningIsNeverRaised() {
        val laneOff = AppSettings(laneWarningEnabled = false)
        feed(nowMs = 1_000, laneInfo = driftingLeft, distance = tooClose, settings = laneOff)
        val withoutLane = feed(
            nowMs = 2_000,
            laneInfo = driftingLeft,
            distance = tooClose,
            settings = laneOff
        )
        assertEquals(WarningType.ForwardCollision, withoutLane.state.typeOrNull())

        policy.reset()
        val collisionOff = AppSettings(collisionWarningEnabled = false)
        feed(nowMs = 1_000, laneInfo = driftingLeft, distance = tooClose, settings = collisionOff)
        val withoutCollision = feed(
            nowMs = 2_000,
            laneInfo = driftingLeft,
            distance = tooClose,
            settings = collisionOff
        )
        assertEquals(WarningType.LaneDepartureLeft, withoutCollision.state.typeOrNull())
    }

    // --- stale data ---------------------------------------------------------

    @Test
    fun aStaleDistanceSampleDoesNotHoldAnAlarm() {
        val staleAt = 1_000 + AlertPolicy.COLLISION_CONFIRM_MS + AlertPolicy.STALE_MS
        val evaluation = policy.evaluate(
            settings = AppSettings(),
            laneInfo = null,
            // feed() stamps fresh — bypass it to simulate a paused pipeline.
            distance = tooClose.copy(timestamp = tooClose.timestamp),
            nowMs = staleAt
        )

        assertEquals(AlertState.Idle, evaluation.state)
        assertNull(evaluation.signal)
    }

    @Test
    fun detectionFramesThatStopArrivingDropThePendingHazard() {
        feed(nowMs = 1_000, laneInfo = driftingLeft)
        val evaluation = feed(nowMs = 1_000 + AlertPolicy.STALE_MS + 1, laneInfo = driftingLeft)

        assertEquals(
            "a hazard seen once and then silent for STALE_MS must not carry over",
            AlertPhase.CONFIRMING,
            evaluation.state.phaseOrNull()
        )
        assertEquals(0L, (evaluation.state as AlertState.Warning).ageMs)
    }

    @Test
    fun aClearedHazardReturnsToIdle() {
        feed(nowMs = 1_000, laneInfo = driftingLeft)
        feed(nowMs = 1_000 + AlertPolicy.LANE_CONFIRM_MS, laneInfo = driftingLeft)

        val evaluation = feed(nowMs = 2_000 + AlertPolicy.LANE_CONFIRM_MS, laneInfo = null)

        assertEquals(AlertState.Idle, evaluation.state)
        assertNull(evaluation.signal)
    }

    @Test
    fun resetDropsAPendingHazard() {
        feed(nowMs = 1_000, laneInfo = driftingLeft)
        assertEquals(WarningType.LaneDepartureLeft, policy.snapshot(1_000L).typeOrNull())

        policy.reset()

        assertEquals(AlertState.Idle, policy.snapshot(1_000L))
    }

    @Test
    fun aLowConfidenceDriftIsIgnored() {
        val weak = driftingLeft.copy(confidence = 0.1f)

        val evaluation = feed(nowMs = 1_000, laneInfo = weak)

        assertEquals(AlertState.Idle, evaluation.state)
        assertNull(evaluation.signal)
    }

    // --- repeat / escalation ------------------------------------------------

    @Test
    fun aConfirmedAlarmOnlyRepeatsAfterTheConfiguredInterval() {
        feed(nowMs = 1_000, laneInfo = driftingLeft)
        val first = feed(nowMs = 1_000 + AlertPolicy.LANE_CONFIRM_MS, laneInfo = driftingLeft)
        assertEquals(0, first.signal?.repeatIndex)

        val tooSoon = feed(nowMs = 1_000 + AlertPolicy.LANE_CONFIRM_MS + 200, laneInfo = driftingLeft)
        assertNull("no re-alarm inside the repeat interval", tooSoon.signal)

        val later = feed(
            nowMs = 1_000 + AlertPolicy.LANE_CONFIRM_MS +
                (AppSettings().alertRepeatSeconds * 1000).toLong(),
            laneInfo = driftingLeft
        )
        assertEquals(1, later.signal?.repeatIndex)
        assertEquals(1, (later.state as AlertState.Warning).repeatCount)
    }

    @Test
    fun aSpeededUpRepeatSettingAlarmsMoreOften() {
        val settings = AppSettings(alertRepeatSeconds = 0.5f)
        feed(nowMs = 1_000, laneInfo = driftingLeft, settings = settings)
        feed(nowMs = 1_000 + AlertPolicy.LANE_CONFIRM_MS, laneInfo = driftingLeft, settings = settings)

        val evaluation = feed(
            nowMs = 1_000 + AlertPolicy.LANE_CONFIRM_MS + 500,
            laneInfo = driftingLeft,
            settings = settings
        )

        assertEquals(1, evaluation.signal?.repeatIndex)
    }

    @Test
    fun aSustainedCollisionKeepsReAlarmingAndEscalates() {
        val settings = AppSettings(alertRepeatSeconds = 5f)
        feed(nowMs = 1_000, distance = tooClose, settings = settings)
        feed(nowMs = 1_000 + AlertPolicy.COLLISION_CONFIRM_MS, distance = tooClose, settings = settings)

        var lastSignal: AlertSignal? = null
        for (step in 0..6) {
            val nowMs = 1_000 + AlertPolicy.COLLISION_CONFIRM_MS + step * 500L
            lastSignal = feed(
                nowMs = nowMs,
                distance = tooClose.copy(timestamp = nowMs),
                settings = settings
            ).signal ?: lastSignal
        }

        assertTrue(
            "a collision must keep re-alarming even with a long lane repeat interval",
            (lastSignal?.repeatIndex ?: -1) >= 1
        )
        assertTrue("a sustained collision must escalate to urgent", lastSignal?.urgent == true)
    }

    @Test
    fun aStaleLaneSampleNeverConfirmsOrHoldsAnAlarm() {
        // Paused video / stalled pipeline: the lane sample keeps the frame's
        // capture timestamp. Older than STALE_MS it must behave like "no lane".
        // NOTE: feed() stamps samples fresh, so bypass it here to simulate
        // the stale frame — that stamping is exactly what this test avoids.
        val staleAt = AlertPolicy.STALE_MS + 1_000
        val staleEval = policy.evaluate(
            settings = AppSettings(),
            laneInfo = driftingLeft.copy(timestamp = 0L),
            distance = null,
            nowMs = staleAt
        )
        assertEquals(AlertState.Idle, staleEval.state)
        assertNull(staleEval.signal)

        // Fresh samples confirm as before.
        val now = AlertPolicy.STALE_MS + 1_000
        feed(nowMs = now, laneInfo = driftingLeft.copy(timestamp = now))
        val confirmed = feed(
            nowMs = now + AlertPolicy.LANE_CONFIRM_MS,
            laneInfo = driftingLeft.copy(timestamp = now + AlertPolicy.LANE_CONFIRM_MS)
        )
        assertEquals(AlertPhase.ACTIVE, confirmed.state.phaseOrNull())
        assertEquals(WarningType.LaneDepartureLeft, confirmed.signal?.type)
    }

    @Test
    fun aFastClosingVehicleFarAwayIsNotACollision() {
        // isTooClose also covers "closing fast" (ttc < 2.5 s) at 60 m distance.
        // The gate used to accept that as ForwardCollision, outrank every lane
        // departure for minutes and escalate to the urgent pattern without the
        // vehicle ever being near.
        val farButClosing = VehicleDistance(
            distanceMeters = 60f,
            isTooClose = true,
            timeToCollision = 2.0f
        )

        feed(nowMs = 1_000, distance = farButClosing)
        val evaluation = feed(nowMs = 1_000 + AlertPolicy.COLLISION_CONFIRM_MS, distance = farButClosing)

        assertNull("a vehicle 60 m ahead is not a collision", evaluation.signal)
        assertEquals(null, evaluation.state.typeOrNull())
    }

    @Test
    fun aGenuinelyCloseVehicleStillConfirmsAsCollision() {
        val closeEnough = tooClose.copy(distanceMeters = AlertPolicy.COLLISION_TTC_RANGE_M - 1f)

        feed(nowMs = 1_000, distance = closeEnough)
        val evaluation = feed(nowMs = 1_000 + AlertPolicy.COLLISION_CONFIRM_MS, distance = closeEnough)

        assertEquals(WarningType.ForwardCollision, evaluation.state.typeOrNull())
        assertEquals(WarningType.ForwardCollision, evaluation.signal?.type)
    }

    @Test
    fun theUsersOwnFollowingDistanceRaisesTheCollisionRange() {
        // The 30 m floor must not silently override a user who configured a 50 m
        // following distance: a fast-closer at 45 m still alarms for them.
        val settings = AppSettings(minFollowingDistanceMeters = 50f)
        val farButClosing = VehicleDistance(distanceMeters = 45f, isTooClose = true, timeToCollision = 2.0f)

        assertEquals(50f, AlertPolicy.collisionRangeFor(settings), 0.001f)
        assertEquals(30f, AlertPolicy.collisionRangeFor(AppSettings()), 0.001f)

        feed(nowMs = 1_000, distance = farButClosing, settings = settings)
        val evaluation = feed(
            nowMs = 1_000 + AlertPolicy.COLLISION_CONFIRM_MS,
            distance = farButClosing,
            settings = settings
        )

        assertEquals(WarningType.ForwardCollision, evaluation.state.typeOrNull())
        assertEquals(WarningType.ForwardCollision, evaluation.signal?.type)
    }

    // --- independent pipelines ------------------------------------------------

    @Test
    fun aLaneHazardConfirmsWhileTheVehiclePipelineIsSilent() {
        // Live camera: the lane pipeline publishes every frame, the vehicle
        // pipeline only when it sees something. On the ticks where the vehicle
        // hook is not called at all (or carries an empty sample) the lane
        // confirmation window must keep running instead of starting over.
        val farVehicle = VehicleDistance(
            distanceMeters = 80f,
            isTooClose = false,
            timeToCollision = Float.MAX_VALUE
        )
        feed(nowMs = 1_000, laneInfo = driftingLeft, distance = farVehicle)
        feed(nowMs = 1_300, laneInfo = driftingLeft, distance = null)
        val evaluation = feed(nowMs = 2_000, laneInfo = driftingLeft, distance = null)

        assertEquals(WarningType.LaneDepartureLeft, evaluation.state.typeOrNull())
        assertEquals(AlertPhase.ACTIVE, evaluation.state.phaseOrNull())
        assertEquals(WarningType.LaneDepartureLeft, evaluation.signal?.type)
    }

    @Test
    fun aNonHazardVehicleSampleDoesNotRestartTheLaneConfirmation() {
        // A vehicle that is not too close is not a hazard and must not reset
        // the lane hazard's confirmation window.
        val farVehicle = VehicleDistance(distanceMeters = 80f, isTooClose = false)
        feed(nowMs = 1_000, laneInfo = driftingLeft, distance = farVehicle)
        val evaluation = feed(nowMs = 2_000, laneInfo = driftingLeft, distance = farVehicle)

        assertEquals(WarningType.LaneDepartureLeft, evaluation.state.typeOrNull())
        assertEquals(AlertPhase.ACTIVE, evaluation.state.phaseOrNull())
    }

    // --- clock hygiene -------------------------------------------------------

    @Test
    fun aBackwardsClockTickNeverProducesANegativeAge() {
        feed(nowMs = 1_000, laneInfo = driftingLeft)
        val evaluation = feed(nowMs = 500, laneInfo = driftingLeft)

        val warning = evaluation.state as AlertState.Warning
        assertTrue("ageMs must never go negative", warning.ageMs >= 0L)
    }

    @Test
    fun aBackwardsClockTickRestartsConfirmationInsteadOfContinuingIt() {
        feed(nowMs = 1_000, laneInfo = driftingLeft)
        feed(nowMs = 1_000 + AlertPolicy.LANE_CONFIRM_MS, laneInfo = driftingLeft)
        // Confirmed at 2 s; the clock then jumps back before the confirmation
        // window would have elapsed, which is a gap by definition.
        val afterJumpBack = feed(nowMs = 1_050, laneInfo = driftingLeft)

        assertEquals(
            "a backwards jump must not confirm on the old timeline",
            AlertPhase.CONFIRMING,
            afterJumpBack.state.phaseOrNull()
        )
        assertNull(afterJumpBack.signal)
    }

    @Test
    fun aFutureStampedSampleIsNotTreatedAsFreshForever() {
        // A sample stamped ahead of the gate's clock used to compute a negative
        // age that never exceeded STALE_MS, so it stayed fresh forever.
        val evaluation = policy.evaluate(
            settings = AppSettings(),
            laneInfo = driftingLeft.copy(timestamp = 10_000L),
            distance = null,
            nowMs = 1_000L
        )

        assertEquals(AlertState.Idle, evaluation.state)
        assertNull(evaluation.signal)
    }

    @Test
    fun snapshotNeverReportsANegativeAge() {
        feed(nowMs = 5_000, laneInfo = driftingLeft)
        // Reach in via a backwards evaluation, then read the snapshot too.
        feed(nowMs = 4_000, laneInfo = driftingLeft)
        assertTrue(policy.snapshot(4_000L) is AlertState.Idle || policy.snapshot(4_000L) is AlertState.Warning)
        val warning = policy.snapshot(4_000L) as? AlertState.Warning
        if (warning != null) assertTrue(warning.ageMs >= 0L)
    }

    @Test
    fun oneRealFrameMustAgeFromItsTimestampNotFromIdleCalls() {
        val first = feed(nowMs = 1_000L, laneInfo = driftingLeft)
        assertEquals(AlertPhase.CONFIRMING, first.state.phaseOrNull())

        // No further real frame: beyond the absence grace period the pending
        // hazard is dropped instead of ageing into confirmation on wall time.
        val idle = policy.evaluate(AppSettings(), null, null, 1_000L + AlertPolicy.LANE_CONFIRM_MS)
        assertEquals(AlertState.Idle, idle.state)
        assertNull(idle.signal)

        // A later real observation starts a fresh confirmation instead of
        // confirming from the silent gap.
        val later = feed(nowMs = 2_500L, laneInfo = driftingLeft)
        assertEquals(AlertPhase.CONFIRMING, later.state.phaseOrNull())
        assertEquals(0L, (later.state as AlertState.Warning).ageMs)
        assertNull(later.signal)
    }

    @Test
    fun theSameFrameReevaluatedByTheTimerMustNotConfirmOrRepeat() {
        feed(nowMs = 1_000L, laneInfo = driftingLeft.copy(timestamp = 1_000L))
        // The 500 ms timer re-evaluates the stored sample at 2 s with the same
        // capture timestamp and still inside the staleness window. Wall-clock age
        // would reach the confirmation window here; the frame count must not.
        val reevaluated = policy.evaluate(
            settings = AppSettings(),
            laneInfo = driftingLeft.copy(timestamp = 1_000L),
            distance = null,
            nowMs = 1_000L + AlertPolicy.LANE_CONFIRM_MS
        )
        assertEquals(AlertPhase.CONFIRMING, reevaluated.state.phaseOrNull())
        assertNull(reevaluated.signal)
    }

    @Test
    fun snapshotAgeUsesTheCallersClock() {
        feed(nowMs = 1_000L, laneInfo = driftingLeft)
        assertEquals(0L, (policy.snapshot(1_500L) as AlertState.Warning).ageMs)
        assertEquals(AlertState.Idle, policy.snapshot(1_501L))
        assertEquals(AlertState.Idle, policy.snapshot(900L))
    }
}
