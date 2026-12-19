package com.roadguard.app.data.ml

import kotlin.math.abs

/**
 * Shared vehicle tracking for [MlDetectionAnalyzer] and [VideoMlAnalyzer]:
 * bounded distance-median smoothing, track identity (IoU / containment) and
 * TTC / relative-speed estimation. Extracted from the two analyzers, which
 * carried byte-identical copies, so the behaviour is JVM-testable in one place.
 *
 * Timing: every input carries the CAPTURE time of its frame (see [Token]).
 * This class deliberately never reads a wall clock — the old copies stamped
 * samples with `System.currentTimeMillis()` inside the ML Kit callback, so a
 * late callback (busy device, slow inference) inflated the apparent sample
 * interval and deflated the closing speed / TTC exactly when it mattered.
 * With capture times the interval between two samples is the interval
 * between the frames, whenever the callbacks land.
 *
 * Stale results: [newToken] stamps each dispatched frame with the current
 * [generation] and a sequence number. [reset] bumps the generation, so a
 * success or failure callback that was dispatched before a source switch is
 * rejected wholesale instead of repopulating the new source's track. Within
 * one generation a high-water mark of accepted capture times rejects
 * out-of-order callbacks (an older frame's callback landing after a newer
 * frame's) — including a late failure, which must not clear a track that
 * newer frames already built.
 *
 * Thread-safety: all state is guarded by this instance's monitor, which is
 * only ever held for short pure arithmetic — never across inference or an
 * ML Kit hand-off — so [reset] called from the main thread cannot stall
 * behind an in-flight frame. Analyzers publish their StateFlow values under
 * `synchronized(tracker)` after re-checking [isCurrent], which serializes
 * "check token, then publish" against reset's "bump generation, then clear
 * flows" (also under this monitor). Lock order is always
 * detectorLock -> tracker; nothing acquires it the other way round.
 */
class VehicleTracker {

    /** Identity of one dispatched frame: generation at dispatch + monotonic sequence + capture time. */
    data class Token(val generation: Long, val sequence: Long, val capturedAtMs: Long)

    /** One accepted vehicle sample, ready to publish. [timestampMs] is capture time. */
    data class Sample(
        val distanceMeters: Float,
        val timeToCollision: Float,
        val relativeSpeed: Float,
        val timestampMs: Long
    )

    enum class NoVehicleResult {
        /** Stale generation or out-of-order capture time: nothing was touched. */
        IGNORED_STALE,

        /** No vehicle, but the track is still young enough to keep. */
        KEPT,

        /** No vehicle for too long: track dropped, caller must clear its flow. */
        EXPIRED
    }

    companion object {
        /** Median window, as before: at most five distances are kept. */
        const val MAX_HISTORY = 5

        const val HISTORY_EXPIRY_SEC = 1.5f
        const val TRACK_EXPIRY_SEC = 3f
    }

    /** Bumped by [reset]; read by analyzers outside the monitor for dispatch gating. */
    @Volatile
    var generation: Long = 0L
        private set

    private var sequence = 0L
    private var lastAcceptedSequence = 0L
    private var prevDistance: Float? = null
    private var prevCaptureMs: Long = 0L
    private var trackedBox: VehicleBox? = null
    /** Capture time of the latest accepted callback (any outcome). */
    private var lastAcceptedCaptureMs: Long = 0L
    /** Capture time of the latest accepted detection — drives the no-vehicle gap check. */
    private var lastVehicleCaptureMs: Long = 0L
    private val distanceHistory = ArrayDeque<Float>(MAX_HISTORY)

    /** Creates the token for a frame about to be dispatched to ML Kit. */
    fun newToken(capturedAtMs: Long): Token = synchronized(this) {
        Token(generation, ++sequence, capturedAtMs)
    }

    /**
     * Atomically checks the dispatch generation and mints the token. The
     * analyzers use this instead of a generation read followed by [newToken],
     * so a reset cannot slip in between and hand a pre-reset frame a token
     * from the new generation.
     */
    @Synchronized
    fun newTokenIfGeneration(expectedGeneration: Long, capturedAtMs: Long): Token? {
        if (generation != expectedGeneration) return null
        return Token(generation, ++sequence, capturedAtMs)
    }

    /** True while [token] belongs to the current generation (no reset since dispatch). */
    fun isCurrent(token: Token): Boolean = token.generation == generation

    /**
     * Drops all tracking state and invalidates every outstanding token.
     * Analyzers call this (together with clearing their flows) on a source
     * switch; callbacks dispatched before the switch then fail the
     * generation check in [onDetection]/[onNoVehicle]/[onFailure].
     */
    @Synchronized
    fun reset() {
        generation++
        distanceHistory.clear()
        prevDistance = null
        prevCaptureMs = 0L
        trackedBox = null
        lastAcceptedCaptureMs = 0L
        lastAcceptedSequence = 0L
        lastVehicleCaptureMs = 0L
    }

    /**
     * Feeds one detection. Returns null when the token is stale (pre-reset)
     * or out of order (capture time not after the latest accepted callback);
     * in both cases the tracker state is left untouched.
     */
    @Synchronized
    fun onDetection(token: Token, box: VehicleBox, rawDistanceMeters: Float): Sample? {
        if (!accepts(token)) return null
        if (markAccepted(token)) {
            // The wall clock stepped backwards (NTP/user change): restart the
            // timing baseline instead of feeding negative dt into TTC/speed.
            distanceHistory.clear()
            prevDistance = null
            prevCaptureMs = 0L
            trackedBox = null
            lastVehicleCaptureMs = 0L
        }

        // Do not blend distance/TTC across different objects. Switching from
        // a far car to a nearer truck otherwise looks like impossible closing
        // speed and immediately triggers a collision warning.
        if (!isSameTrackedVehicle(box)) {
            distanceHistory.clear()
            prevDistance = null
            prevCaptureMs = 0L
        }
        trackedBox = box

        distanceHistory.addLast(rawDistanceMeters)
        if (distanceHistory.size > MAX_HISTORY) distanceHistory.removeFirst()

        // Median is robust to one-frame bounding-box jitter (mean is not).
        val smoothedDistance = median(distanceHistory)
        val ttc = timeToCollision(smoothedDistance, token.capturedAtMs)
        val relativeSpeed = relativeSpeed(smoothedDistance, token.capturedAtMs)

        prevDistance = smoothedDistance
        prevCaptureMs = token.capturedAtMs
        lastVehicleCaptureMs = token.capturedAtMs

        return Sample(
            distanceMeters = smoothedDistance,
            timeToCollision = ttc,
            relativeSpeed = relativeSpeed,
            timestampMs = token.capturedAtMs
        )
    }

    /**
     * Feeds a successful result without a vehicle. The gap is measured
     * between capture times. Past [HISTORY_EXPIRY_SEC] the smoothing history
     * is dropped (the published sample and the previous-distance anchor are
     * kept, as before); past [TRACK_EXPIRY_SEC] the whole track is dropped
     * and the caller must clear its vehicle flow.
     */
    @Synchronized
    fun onNoVehicle(token: Token): NoVehicleResult {
        if (!accepts(token)) return NoVehicleResult.IGNORED_STALE
        if (markAccepted(token)) {
            distanceHistory.clear()
            prevDistance = null
            prevCaptureMs = 0L
            trackedBox = null
            lastVehicleCaptureMs = 0L
            return NoVehicleResult.KEPT
        }

        val gapSec = if (lastVehicleCaptureMs > 0L) {
            (token.capturedAtMs - lastVehicleCaptureMs) / 1000f
        } else {
            0f
        }
        if (gapSec > TRACK_EXPIRY_SEC) {
            distanceHistory.clear()
            prevDistance = null
            prevCaptureMs = 0L
            trackedBox = null
            return NoVehicleResult.EXPIRED
        }
        if (gapSec > HISTORY_EXPIRY_SEC) {
            distanceHistory.clear()
        }
        return NoVehicleResult.KEPT
    }

    /**
     * Feeds a detector failure. The outcome is the same state wipe the
     * analyzers always did — keeping the history after a failure let the next
     * success on a DIFFERENT vehicle inherit the previous one's points and
     * report a speed/TTC computed across two objects. Returns true when the
     * failure was current and applied (caller clears its flow); a stale or
     * out-of-order failure changes nothing and returns false.
     */
    @Synchronized
    fun onFailure(token: Token): Boolean {
        if (!accepts(token)) return false
        markAccepted(token)
        distanceHistory.clear()
        prevDistance = null
        prevCaptureMs = 0L
        trackedBox = null
        lastVehicleCaptureMs = 0L
        return true
    }

    /**
     * Current generation, a sequence strictly newer than the last accepted
     * callback (rejects late out-of-order completions) and not a duplicate
     * capture instant. Accepted callbacks record the sequence and capture
     * time in [markAccepted], which returns true when the wall clock stepped
     * backwards so callers can rebase timing instead of dropping every later
     * sample forever.
     */
    private fun accepts(token: Token): Boolean =
        token.generation == generation &&
            token.sequence > lastAcceptedSequence &&
            token.capturedAtMs != lastAcceptedCaptureMs

    private fun markAccepted(token: Token): Boolean {
        val clockBackwards = token.capturedAtMs < lastAcceptedCaptureMs
        lastAcceptedSequence = token.sequence
        lastAcceptedCaptureMs = token.capturedAtMs
        return clockBackwards
    }

    private fun median(values: Collection<Float>): Float {
        val sorted = values.sorted()
        if (sorted.isEmpty()) return 0f
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 0) (sorted[mid - 1] + sorted[mid]) / 2f else sorted[mid]
    }

    private fun intersectionOverUnion(a: VehicleBox, b: VehicleBox): Float {
        val left = maxOf(a.left, b.left)
        val top = maxOf(a.top, b.top)
        val right = minOf(a.right, b.right)
        val bottom = minOf(a.bottom, b.bottom)
        val intersection = maxOf(0, right - left).toFloat() * maxOf(0, bottom - top).toFloat()
        val union = a.width.toFloat() * a.height.toFloat() +
            b.width.toFloat() * b.height.toFloat() - intersection
        return if (union > 0f) intersection / union else 0f
    }

    /** Centre as integer division, mirroring android.graphics.Rect.centerX/centerY. */
    private fun centerX(box: VehicleBox): Int = (box.left + box.right) / 2
    private fun centerY(box: VehicleBox): Int = (box.top + box.bottom) / 2

    /**
     * A fast-approaching vehicle's box grows quickly, so plain IoU drops it and
     * suppresses the TTC exactly when it matters. Fall back to centre proximity
     * — but only while the new box does not leave the previous one: a nearer
     * vehicle entering the frame also sits near the centre, and inheriting that
     * track blended two objects' distances.
     */
    private fun isSameTrackedVehicle(box: VehicleBox): Boolean {
        val previous = trackedBox ?: return false
        if (intersectionOverUnion(previous, box) > 0.15f) return true
        val dx = abs(centerX(previous) - centerX(box)).toFloat()
        val dy = abs(centerY(previous) - centerY(box)).toFloat()
        val tolerance = maxOf(previous.width, previous.height, box.width, box.height) * 0.35f
        val contained = box.left >= previous.left && box.right <= previous.right &&
            box.top >= previous.top && box.bottom <= previous.bottom
        return contained && dx < tolerance && dy < tolerance
    }

    private fun timeToCollision(currentDistance: Float, currentCaptureMs: Long): Float {
        val prevDist = prevDistance
        val prevT = prevCaptureMs

        if (prevDist == null || prevT == 0L || currentCaptureMs <= prevT) {
            return Float.MAX_VALUE
        }

        val dt = (currentCaptureMs - prevT) / 1000f // seconds, capture-to-capture
        val distanceDelta = prevDist - currentDistance // meters

        if (distanceDelta <= 0.1f || dt <= 0f) {
            return Float.MAX_VALUE // Not approaching or invalid
        }

        val relativeSpeed = distanceDelta / dt // m/s
        val ttc = currentDistance / relativeSpeed // seconds

        return if (ttc > 0 && ttc < 60f) ttc else Float.MAX_VALUE
    }

    private fun relativeSpeed(currentDistance: Float, currentCaptureMs: Long): Float {
        val prevDist = prevDistance
        val prevT = prevCaptureMs

        if (prevDist == null || prevT == 0L || currentCaptureMs <= prevT) {
            return 0f
        }

        val dt = (currentCaptureMs - prevT) / 1000f
        return (prevDist - currentDistance) / dt
    }
}
