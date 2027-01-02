package com.roadguard.app.domain.model

/**
 * Gate between raw detections and the driver-facing alarm.
 *
 * Raw [LaneInfo]/[VehicleDistance] samples arrive at ~5 Hz from two independent
 * pipelines (live camera or a video file that can be paused). Feeding them
 * straight into vibration alarms meant: one spurious frame vibrated, a paused
 * video kept the last alarm ringing forever, and a lane drift could mask an
 * imminent collision. This class fixes all three:
 *
 *  - **Confirmation** — a hazard must persist for a window before alarming
 *    (collisions confirm faster than lane drifts).
 *  - **Staleness** — detections that stop arriving (or distance samples far
 *    older than the current frame) drop the alarm instead of holding it.
 *  - **Priority** — ForwardCollision always outranks a lane departure, and
 *    changing hazard type restarts confirmation.
 *  - **Repeats** — an ongoing hazard re-alarms on a bounded cadence; a
 *    sustained collision re-alarms at the minimum cadence and escalates to
 *    urgent after repeated warnings regardless of the user's repeat setting.
 *
 * Pure JVM: no Android imports, driven by explicit timestamps so it is fully
 * unit-testable.
 */
class AlertPolicy {

    companion object {
        /** A lane departure must be visible this long before the first alarm. */
        const val LANE_CONFIRM_MS = 1_000L

        /** A collision threat alarms twice as fast — it is the deadlier hazard. */
        const val COLLISION_CONFIRM_MS = 500L

        /** A distance sample older than this (relative to the current frame) is stale. */
        const val STALE_MS = 2_000L

        /** Observations further apart than this are treated as unrelated hazards. */
        const val OBSERVATION_GAP_MS = 5_000L

        /** A hazard seen this recently may survive isolated single-frame dropouts. */
        const val ABSENCE_GRACE_MS = 500L

        /** Collision re-alarm cadence, independent of the (lane-oriented) user setting. */
        const val MIN_REPEAT_INTERVAL_MS = 1_000L

        /**
         * A TTC-derived collision risk only counts as a collision inside this
         * range. [VehicleDistance.isTooClose] is also true for a merely
         * fast-closing vehicle (ttc < 2.5 s), and a car 60 m ahead closing at
         * 25 m/s keeps that flag set for minutes: it outranked a simultaneous
         * lane departure and escalated to the urgent collision pattern without
         * ever being near.
         *
         * The user's own following-distance setting (10..50 m) extends the
         * range, so a configured 40/50 m warning is not silently overridden —
         * see [collisionRangeFor].
         */
        const val COLLISION_TTC_RANGE_M = 30f

        /** Effective collision range: never below the user's own threshold. */
        fun collisionRangeFor(settings: AppSettings): Float =
            maxOf(COLLISION_TTC_RANGE_M, settings.minFollowingDistanceMeters)

        /** After this many repeats a sustained collision escalates to urgent. */
        const val ESCALATION_REPEATS = 3

        const val MIN_LANE_CONFIDENCE = 0.4f
    }

    private var current: WarningType? = null
    private var hazardStartMs: Long = 0
    private var confirmedAtMs: Long = 0
    private var lastRepeatMs: Long = 0
    private var repeatCount: Int = 0
    private var lastSeenMs: Long = 0
    private var lastObservationMs: Long = Long.MIN_VALUE
    private var lastCountedLaneMs: Long = Long.MIN_VALUE
    private var lastCountedDistanceMs: Long = Long.MIN_VALUE

    fun snapshot(nowMs: Long): AlertState =
        if (current == null || nowMs < lastSeenMs || nowMs - lastSeenMs > ABSENCE_GRACE_MS) {
            AlertState.Idle
        } else {
            buildState(ageMs = (lastObservationMs - hazardStartMs).coerceAtLeast(0L))
        }

    fun reset() {
        current = null
        hazardStartMs = 0
        confirmedAtMs = 0
        lastRepeatMs = 0
        repeatCount = 0
        lastSeenMs = 0
        lastObservationMs = Long.MIN_VALUE
        lastCountedLaneMs = Long.MIN_VALUE
        lastCountedDistanceMs = Long.MIN_VALUE
    }

    fun evaluate(
        settings: AppSettings,
        laneInfo: LaneInfo? = null,
        distance: VehicleDistance? = null,
        nowMs: Long
    ): AlertEvaluation {
        val laneHazard = laneHazard(settings, laneInfo, nowMs)
        val collisionHazard = collisionHazard(settings, distance, nowMs)
        val hazard = collisionHazard ?: laneHazard

        if (hazard == null) {
            // Brief dropouts (one missed frame) must not reset a pending hazard,
            // but silence that outlives the grace period clears it. The reported
            // age stays frozen at the last real observation: periodic no-sample
            // ticks must not manufacture persistence out of wall-clock time.
            val silenceMs = (nowMs - lastSeenMs).coerceAtLeast(0L)
            if (current == null || silenceMs > ABSENCE_GRACE_MS) {
                reset()
                return AlertEvaluation(AlertState.Idle, null)
            }
            return AlertEvaluation(
                buildState(ageMs = (lastObservationMs - hazardStartMs).coerceAtLeast(0L)),
                null
            )
        }

        val observationMs = if (collisionHazard != null) {
            distance!!.timestamp
        } else {
            laneInfo!!.timestamp
        }
        val alreadyCounted = if (collisionHazard != null) {
            observationMs == lastCountedDistanceMs
        } else {
            observationMs == lastCountedLaneMs
        }
        if (alreadyCounted && current == hazard) {
            // MainViewModel re-evaluates the stored sample on a timer. The same
            // frame must count once: confirmation and repeats advance only when
            // a distinct frame (new capture timestamp) for this hazard arrives.
            return AlertEvaluation(
                buildState(ageMs = (lastObservationMs - hazardStartMs).coerceAtLeast(0L)),
                null
            )
        }

        val gapMs = if (lastObservationMs == Long.MIN_VALUE) {
            Long.MAX_VALUE
        } else {
            observationMs - lastObservationMs
        }
        val gapLimitMs = if (confirmedAtMs > 0L) OBSERVATION_GAP_MS else STALE_MS
        if (current != hazard || gapMs < 0L || gapMs > gapLimitMs) {
            // New hazard, a backwards clock, or a long gap between real frames:
            // confirmation starts over at this observation. A pending hazard
            // expires quicker (STALE_MS) than an already confirmed alarm
            // (OBSERVATION_GAP_MS), matching the previous gate.
            current = hazard
            hazardStartMs = observationMs
            confirmedAtMs = 0
            lastRepeatMs = 0
            repeatCount = 0
        }
        if (collisionHazard != null) {
            lastCountedDistanceMs = observationMs
        } else {
            lastCountedLaneMs = observationMs
        }
        lastObservationMs = observationMs
        lastSeenMs = nowMs

        val ageMs = (observationMs - hazardStartMs).coerceAtLeast(0L)
        val confirmMs = if (hazard is WarningType.ForwardCollision) {
            COLLISION_CONFIRM_MS
        } else {
            LANE_CONFIRM_MS
        }

        if (confirmedAtMs == 0L && ageMs >= confirmMs) {
            confirmedAtMs = observationMs
            lastRepeatMs = observationMs
            return AlertEvaluation(buildState(ageMs), AlertSignal(hazard, 0, urgent = false))
        }

        if (confirmedAtMs > 0L) {
            val interval = if (hazard is WarningType.ForwardCollision) {
                // A sustained collision ignores the (lane-oriented) repeat setting.
                MIN_REPEAT_INTERVAL_MS
            } else {
                // Lane repeats honor the user setting directly (they may choose < 1s).
                (settings.alertRepeatSeconds * 1000).toLong().coerceAtLeast(200L)
            }
            if (observationMs - lastRepeatMs >= interval) {
                repeatCount++
                lastRepeatMs = observationMs
                val urgent = hazard is WarningType.ForwardCollision &&
                    repeatCount >= ESCALATION_REPEATS
                return AlertEvaluation(buildState(ageMs), AlertSignal(hazard, repeatCount, urgent))
            }
        }

        return AlertEvaluation(buildState(ageMs), null)
    }

    private fun elapsedSince(sampleAtMs: Long, nowMs: Long): Long =
        (nowMs - sampleAtMs).coerceAtLeast(0L)

    /**
     * True when the sample is older than [STALE_MS].
     *
     * The coercion alone is not enough: a sample stamped in the FUTURE (clock
     * skew between the analyser that produced it and the clock used here)
     * coerces to 0 and would count as fresh forever. Reject those explicitly.
     */
    private fun isSampleStale(sampleAtMs: Long, nowMs: Long): Boolean =
        sampleAtMs > nowMs || elapsedSince(sampleAtMs, nowMs) > STALE_MS

    private fun collisionHazard(
        settings: AppSettings,
        distance: VehicleDistance?,
        nowMs: Long
    ): WarningType? {
        if (!settings.collisionWarningEnabled) return null
        if (distance == null || !distance.isTooClose) return null
        // A distance sample computed from an old frame must not hold an alarm
        // (e.g. paused video, stalled pipeline). Fresh samples carry the frame's
        // capture timestamp; a sample that never updates is treated as stale.
        if (isSampleStale(distance.timestamp, nowMs)) return null
        // isTooClose also covers a merely fast-closing vehicle (ttc < 2.5 s)
        // that is still far away; only a genuinely close one is a collision.
        // The user's following-distance setting raises the range.
        if (distance.distanceMeters > collisionRangeFor(settings)) return null
        return WarningType.ForwardCollision
    }

    private fun laneHazard(settings: AppSettings, laneInfo: LaneInfo?, nowMs: Long): WarningType? {
        if (!settings.laneWarningEnabled) return null
        if (laneInfo == null || laneInfo.confidence < MIN_LANE_CONFIDENCE) return null
        // Mirror of collisionHazard: a lane sample computed from an old frame
        // (paused video, stalled pipeline) must not hold an alarm forever.
        if (isSampleStale(laneInfo.timestamp, nowMs)) return null
        return when {
            laneInfo.isDriftingLeft -> WarningType.LaneDepartureLeft
            laneInfo.isDriftingRight -> WarningType.LaneDepartureRight
            else -> null
        }
    }

    private fun buildState(ageMs: Long): AlertState {
        val type = current ?: return AlertState.Idle
        return AlertState.Warning(
            type = type,
            phase = if (confirmedAtMs > 0L) AlertPhase.ACTIVE else AlertPhase.CONFIRMING,
            ageMs = ageMs.coerceAtLeast(0L),
            repeatCount = repeatCount
        )
    }
}

enum class AlertPhase { CONFIRMING, ACTIVE }

sealed class AlertState {
    data object Idle : AlertState()
    data class Warning(
        val type: WarningType,
        val phase: AlertPhase,
        val ageMs: Long,
        val repeatCount: Int
    ) : AlertState()
}

/** A driver-facing alarm event: the first alarm has repeatIndex 0, repeats count up. */
data class AlertSignal(val type: WarningType, val repeatIndex: Int, val urgent: Boolean)

data class AlertEvaluation(val state: AlertState, val signal: AlertSignal?)
