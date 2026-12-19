package com.roadguard.app.domain.model

data class AppSettings(
    val laneWarningEnabled: Boolean = true,
    val collisionWarningEnabled: Boolean = true,
    val audioAlertsEnabled: Boolean = true,
    val vibrationAlertsEnabled: Boolean = true,
    val minFollowingDistanceMeters: Float = 20f,
    val laneDepartureSensitivity: Float = 0.5f,
    /** Minimum seconds between repeated alarms for the same ongoing hazard. */
    val alertRepeatSeconds: Float = 3f,
    /**
     * Bottom share of the camera frame occupied by the car's own hood/bonnet.
     * The camera sits behind the windshield, so this strip is excluded from
     * lane detection: reflections/edges on the hood must not be read as road.
     */
    val hoodFraction: Float = DEFAULT_HOOD_FRACTION
) {
    companion object {
        const val MIN_FOLLOWING_DISTANCE_M = 10f
        const val MAX_FOLLOWING_DISTANCE_M = 50f
        const val MIN_SENSITIVITY = 0f
        const val MAX_SENSITIVITY = 1f
        const val MIN_REPEAT_SECONDS = 0.5f
        const val MAX_REPEAT_SECONDS = 5f

        /** Default hood band; matches the marker the overlay used to draw. */
        const val DEFAULT_HOOD_FRACTION = 0.08f
        const val MIN_HOOD_FRACTION = 0f
        const val MAX_HOOD_FRACTION = 0.25f
    }
}

/**
 * Clamps every ranged value into the window the Settings UI offers. Stored
 * prefs predate some of these bounds (and nothing stopped a hand-edited prefs
 * XML), so an unclamped 500 m following distance used to silently extend the
 * collision range via AlertPolicy.collisionRangeFor.
 *
 * Non-finite values (NaN, ±Infinity) are not clamped but replaced by their
 * defaults: `coerceIn` compares with `<`/`>`, and NaN compares false against
 * both bounds, so a NaN would survive `coerceIn` untouched and poison every
 * downstream comparison. Finite values still clamp into the window.
 */
fun AppSettings.sanitized(): AppSettings = copy(
    minFollowingDistanceMeters = minFollowingDistanceMeters.finiteOrDefault(20f)
        .coerceIn(
            AppSettings.MIN_FOLLOWING_DISTANCE_M,
            AppSettings.MAX_FOLLOWING_DISTANCE_M
        ),
    laneDepartureSensitivity = laneDepartureSensitivity.finiteOrDefault(0.5f)
        .coerceIn(
            AppSettings.MIN_SENSITIVITY,
            AppSettings.MAX_SENSITIVITY
        ),
    alertRepeatSeconds = alertRepeatSeconds.finiteOrDefault(3f)
        .coerceIn(
            AppSettings.MIN_REPEAT_SECONDS,
            AppSettings.MAX_REPEAT_SECONDS
        ),
    hoodFraction = hoodFraction.finiteOrDefault(AppSettings.DEFAULT_HOOD_FRACTION)
        .coerceIn(
            AppSettings.MIN_HOOD_FRACTION,
            AppSettings.MAX_HOOD_FRACTION
        )
)

/** The value itself when finite, [default] for NaN and ±Infinity. */
private fun Float.finiteOrDefault(default: Float): Float =
    if (isFinite()) this else default
