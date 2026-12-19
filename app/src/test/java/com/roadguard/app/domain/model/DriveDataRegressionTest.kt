package com.roadguard.app.domain.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression pins for the domain-side fixes of the review batch.
 *
 * Non-finite settings values must fall back to their defaults and
 * finite out-of-range values must clamp; a zero-duration drive must
 * never report a perfect score when it carries incidents; and the
 * HUD snapshot and the persisted record must share one scoring rule
 * that cannot overflow on huge counts.
 */
class DriveDataRegressionTest {

    // --- AppSettings.sanitized(): non-finite values -------------------------

    @Test
    fun nonFiniteRangedSettingsFallBackToTheirDefaults() {
        val defaults = AppSettings()
        for (bad in listOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            val allBad = AppSettings(
                minFollowingDistanceMeters = bad,
                laneDepartureSensitivity = bad,
                alertRepeatSeconds = bad,
                hoodFraction = bad
            ).sanitized()

            assertEquals(defaults.minFollowingDistanceMeters, allBad.minFollowingDistanceMeters, 0f)
            assertEquals(defaults.laneDepartureSensitivity, allBad.laneDepartureSensitivity, 0f)
            assertEquals(defaults.alertRepeatSeconds, allBad.alertRepeatSeconds, 0f)
            assertEquals(defaults.hoodFraction, allBad.hoodFraction, 0f)
        }
    }

    @Test
    fun finiteOutOfRangeSettingsStillClampToTheWindow() {
        val clamped = AppSettings(
            minFollowingDistanceMeters = 500f,
            laneDepartureSensitivity = -3f,
            alertRepeatSeconds = 99f,
            hoodFraction = 0.9f
        ).sanitized()

        assertEquals(AppSettings.MAX_FOLLOWING_DISTANCE_M, clamped.minFollowingDistanceMeters, 0f)
        assertEquals(AppSettings.MIN_SENSITIVITY, clamped.laneDepartureSensitivity, 0f)
        assertEquals(AppSettings.MAX_REPEAT_SECONDS, clamped.alertRepeatSeconds, 0f)
        assertEquals(AppSettings.MAX_HOOD_FRACTION, clamped.hoodFraction, 0f)
    }

    @Test
    fun sanitizeKeepsFiniteValuesInsideTheWindowUntouched() {
        val inside = AppSettings(
            minFollowingDistanceMeters = 33f,
            laneDepartureSensitivity = 0.25f,
            alertRepeatSeconds = 1.5f,
            hoodFraction = 0.12f
        )

        assertEquals(inside, inside.sanitized())
    }

    // --- Zero-duration scoring ----------------------------------------------

    @Test
    fun aZeroDurationDriveWithIncidentsIsNotPerfect() {
        val stats = DriveSessionStats(
            startedAtMs = 10_000L,
            nowMs = 10_000L,
            laneDepartureCount = 1,
            collisionCount = 1
        )

        assertEquals(0L, stats.durationMs)
        assertTrue(
            "incidents on a zero-duration drive must not read as a perfect score",
            stats.safetyScore < 100
        )
    }

    @Test
    fun aZeroDurationDriveWithCollisionsIsNotPerfect() {
        val stats = DriveSessionStats(
            startedAtMs = 5_000L,
            nowMs = 1_000L, // reversed clock: duration clamps to zero
            collisionCount = 2,
            urgentCollisionCount = 1
        )

        assertEquals(0L, stats.durationMs)
        assertTrue(stats.safetyScore < 100)
    }

    @Test
    fun aZeroDurationCleanDriveStaysPerfect() {
        val stats = DriveSessionStats(startedAtMs = 7_000L, nowMs = 7_000L)

        assertEquals(100, stats.safetyScore)
    }

    @Test
    fun safetyScoreOfMatchesTheLiveScoreAtZeroDuration() {
        val laneOnly = DriveRecord.safetyScoreOf(
            startedAtMs = 10_000L,
            endedAtMs = 10_000L,
            laneDepartureCount = 3,
            collisionCount = 0,
            urgentCollisionCount = 0
        )
        val liveLane = DriveSessionStats(
            startedAtMs = 10_000L,
            nowMs = 10_000L,
            laneDepartureCount = 3
        ).safetyScore

        assertEquals(liveLane, laneOnly)
        assertEquals(
            "lane departures at zero duration have no rate window; only collision severity applies",
            100,
            laneOnly
        )

        val collision = DriveRecord.safetyScoreOf(
            startedAtMs = 0L,
            endedAtMs = 0L,
            laneDepartureCount = 0,
            collisionCount = 1,
            urgentCollisionCount = 1
        )
        val liveCollision = DriveSessionStats(
            startedAtMs = 0L,
            nowMs = 0L,
            collisionCount = 1,
            urgentCollisionCount = 1
        ).safetyScore

        assertEquals(liveCollision, collision)
        assertTrue(collision < 100)
    }

    @Test
    fun fromMapsAZeroDurationIncidentDriveBelowPerfect() {
        val stats = DriveSessionStats(
            startedAtMs = 2_000L,
            nowMs = 2_000L,
            collisionCount = 1
        )

        val record = DriveRecord.from(stats, endedAtMs = 2_000L)

        assertEquals(stats.safetyScore, record.safetyScore)
        assertTrue(record.safetyScore < 100)
    }

    // --- Pinned finite behaviour & overflow ---------------------------------

    @Test
    fun finiteScoresStayPinned() {
        // 25 min, 1 lane + 1 collision: rate penalty truncates to 0,
        // severity 10 -> 90 (same pin as DriveArchiverTest).
        assertEquals(
            90,
            DriveSessionStats(
                startedAtMs = 0L,
                nowMs = 25 * 60_000L,
                laneDepartureCount = 1,
                collisionCount = 1
            ).safetyScore
        )
        // 10 min, 1 lane: rate penalty 8 * (1/10) = 0.8 -> 0 -> 100.
        assertEquals(
            100,
            DriveSessionStats(
                startedAtMs = 0L,
                nowMs = 10 * 60_000L,
                laneDepartureCount = 1
            ).safetyScore
        )
        // 1 min, 1 lane: 100 - 8 = 92.
        assertEquals(
            92,
            DriveSessionStats(
                startedAtMs = 0L,
                nowMs = 60_000L,
                laneDepartureCount = 1
            ).safetyScore
        )
        // 5 min, 4 lane: 8 * (4/5) = 6.4 -> 6 -> 94 (DriveArchiverTest).
        assertEquals(
            94,
            DriveRecord.safetyScoreOf(0L, 300_000L, 4, 0, 0)
        )
        // 1 min, 1 collision + 1 urgent: 100 - 8 - 10 - 10 = 72.
        assertEquals(
            72,
            DriveRecord.safetyScoreOf(0L, 60_000L, 0, 1, 1)
        )
    }

    @Test
    fun hugeCountsDoNotOverflowTheScore() {
        val maxed = DriveSessionStats(
            startedAtMs = 0L,
            nowMs = 60_000L,
            laneDepartureCount = Int.MAX_VALUE,
            collisionCount = Int.MAX_VALUE,
            urgentCollisionCount = Int.MAX_VALUE
        )

        assertEquals(0, maxed.safetyScore)
        assertEquals(
            0,
            DriveRecord.safetyScoreOf(
                0L, 60_000L, Int.MAX_VALUE, Int.MAX_VALUE, Int.MAX_VALUE
            )
        )
    }

    @Test
    fun hugeCountsAtZeroDurationDoNotOverflowTheScore() {
        val maxed = DriveSessionStats(
            startedAtMs = 1_000L,
            nowMs = 1_000L,
            laneDepartureCount = Int.MAX_VALUE,
            collisionCount = Int.MAX_VALUE,
            urgentCollisionCount = Int.MAX_VALUE
        )

        assertEquals(0, maxed.safetyScore)
    }

    @Test
    fun totalIncidentsSaturatesInsteadOfOverflowing() {
        val maxed = DriveRecord(
            startedAtMs = 0L,
            endedAtMs = 60_000L,
            laneDepartureCount = Int.MAX_VALUE,
            collisionCount = Int.MAX_VALUE
        )
        val maxedStats = DriveSessionStats(
            startedAtMs = 0L,
            nowMs = 60_000L,
            laneDepartureCount = Int.MAX_VALUE,
            collisionCount = Int.MAX_VALUE
        )

        assertEquals(Int.MAX_VALUE, maxed.totalIncidents)
        assertEquals(Int.MAX_VALUE, maxedStats.totalIncidents)
    }
}
