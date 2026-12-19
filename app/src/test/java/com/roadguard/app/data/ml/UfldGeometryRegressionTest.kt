package com.roadguard.app.data.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression tests for the UFLD geometry / confidence review fixes.
 *
 * Each case encodes a defect that previously produced a plausible-looking
 * number from rejected evidence:
 *
 *  - [LaneGeometry.fitQuadratic] returned the previous, contaminated fit when
 *    outlier rejection left fewer than three survivors (or when the refit on
 *    the survivors was singular). Callers then measured offset/confidence from
 *    a curve the rejection pass itself had just condemned.
 *  - the offset-history veto: an implausible raw step must reset the median
 *    history instead of entering it, so neither the median nor the gate's
 *    history floor can be satisfied by the jump itself.
 *  - the chosen-side contract of `reAnchor`: paint support/shift bookkeeping
 *    must follow the side the caller chose, not a centre comparison against
 *    the raw (possibly crossed-over) polyline.
 */
class UfldGeometryRegressionTest {

    // --- LaneGeometry.fitQuadratic: rejected fits must not leak -------------

    @Test
    fun fitReturnsNullWhenNoPointSurvivesOutlierRejection() {
        // Zigzag polyline: every point is >25 px from the least-squares fit,
        // so rejection keeps ZERO survivors. The old implementation returned
        // the contaminated first fit anyway; callers measured an offset and
        // confidence from a curve their own rejection pass had condemned.
        val ys = FloatArray(8) { it * 100f }
        val xs = FloatArray(8) { i -> if (i % 2 == 0) 0f else 500f }
        assertNull(
            "a fit whose rejection pass keeps no row must be rejected, not returned",
            LaneGeometry.fitQuadratic(xs, ys)
        )
    }

    @Test
    fun fitReturnsNullWhenTheSurvivorRefitIsSingular() {
        // Three plausible rows at y=200/300 survive rejection; the refit on
        // them alone is singular (only two distinct rows for a quadratic).
        // The old implementation fell back to the pre-rejection fit, which is
        // 15000+ px away from two of the five rows it summarises.
        val xs = floatArrayOf(400f, 430f, 520f, 40000f, 8500f)
        val ys = floatArrayOf(200f, 200f, 300f, 700f, 700f)
        // Premise check: the surviving first fit predicts the first three rows
        // within the 25 px outlier band and misses the last two by far more.
        assertNull(
            "a singular refit on the survivors must reject the fit, not resurrect the contaminated one",
            LaneGeometry.fitQuadratic(xs, ys)
        )
    }

    @Test
    fun fitStillRecoversWhenRejectionKeepsEnoughRows() {
        // Guard against over-rejection: one bad row among twenty must still
        // yield the clean underlying line (pre-existing behaviour).
        val ys = FloatArray(20) { 300f + it * 15f }
        val xs = FloatArray(20) { i -> 0.1f * ys[i] + 100f }
        xs[7] += 400f
        val q = LaneGeometry.fitQuadratic(xs, ys)
        assertNotNull(q)
        assertEquals(100f, q!!.x(0f), 5f)
    }

    @Test
    fun fitRejectsNonFiniteInputInsteadOfReturningARegularisationFreeNumber() {
        // A single non-finite x poisons the normal equations (NaN propagates
        // through every accumulation), so the solve must come back empty.
        val ys = floatArrayOf(100f, 200f, 300f, 400f, 500f)
        val xs = floatArrayOf(100f, 120f, Float.NaN, 160f, 180f)
        assertNull(LaneGeometry.fitQuadratic(xs, ys))
    }

    // --- curveOf must not resurrect a rejected fit --------------------------

    @Test
    fun curveOfIsInvalidWhenTheRobustFitIsRejected() {
        // Span-gate-passing zigzag (span 600 of 720): passesSpanGate alone
        // would accept it, but the robust fit rejects every row, so the
        // domain curve must come back invalid rather than drawn.
        val ys = FloatArray(8) { 50f + it * 85f }          // 50..645
        val xs = FloatArray(8) { i -> if (i % 2 == 0) 100f else 600f }
        val pts = UfldLaneDetector.LanePoints(xs, ys)
        assertTrue(LaneGeometry.passesSpanGate(pts, 720, 0f))
        assertFalse(
            "a span-passing polyline whose fit is rejected must not produce a valid curve",
            LaneGeometry.curveOf(pts, 720, 0f).valid
        )
    }

    // --- implausible-step veto on the shared detector ------------------------

    @Test
    fun anImplausibleRawStepResetsTheOffsetHistory() {
        // The UFLD path never had the step veto the classic path applies:
        // a single bad pair frame could jump the raw offset by more than
        // half a lane and enter the median directly. The veto must drop the
        // whole history and refuse the sample, so the gate stays under its
        // history floor until MIN_HISTORY fresh samples exist.
        val d = UfldLaneDetectorForTest.newDetector()
        val laneWidth = 800f
        repeat(LaneDriftGate.MIN_HISTORY) { d.smoothedOffset(0f, laneWidth) }
        assertEquals(LaneDriftGate.MIN_HISTORY, d.offsetHistorySize())

        // 600 px jump on an 800 px lane: more than MAX_STEP_FRACTION * width.
        d.smoothedOffset(600f, laneWidth)
        assertEquals(
            "the jump sample itself must not enter the history",
            0, d.offsetHistorySize()
        )
        assertFalse(
            "history must stay below the gate floor after the veto",
            d.hasOffsetHistory()
        )
        assertEquals(0f, d.peekSmoothedOffset(), 0.01f)
    }

    @Test
    fun plausibleRawStepsStillAccumulateHistory() {
        val d = UfldLaneDetectorForTest.newDetector()
        val laneWidth = 800f
        d.smoothedOffset(0f, laneWidth)
        d.smoothedOffset(10f, laneWidth)
        d.smoothedOffset(20f, laneWidth)
        assertEquals(3, d.offsetHistorySize())
        assertTrue(d.hasOffsetHistory())
        assertEquals(10f, d.peekSmoothedOffset(), 0.01f)
    }

    @Test
    fun withoutAMeasuredLaneWidthNoStepCanBeJudgedOrVetoed() {
        // LaneDriftGate.isImplausibleStep returns false without a width; the
        // history must behave exactly as before in that case.
        val d = UfldLaneDetectorForTest.newDetector()
        d.smoothedOffset(0f, 0f)
        d.smoothedOffset(5000f, 0f)
        assertEquals(2, d.offsetHistorySize())
    }

    // --- reAnchor side bookkeeping -------------------------------------------

    @Test
    fun reAnchorSideFollowsTheChosenSideNotTheRawCentreComparison() {
        // Chosen LEFT lane whose raw xBottom already sits right of centre
        // (crossed-over decoding): the old `xBottom < width/2` test wrote the
        // paint support into the RIGHT slot, so the left side's coverage was
        // judged against the other lane's paint and vice versa.
        val crossingLeft = UfldLaneDetector.LanePoints(
            floatArrayOf(900f, 880f, 860f),
            floatArrayOf(300f, 500f, 700f)
        )
        assertEquals(
            "L",
            UfldLaneDetectorForTest.reAnchorSide(crossingLeft, isLeft = true, frameWidth = 1280)
        )
        // And the mirror image: chosen RIGHT lane still left of centre.
        val crossingRight = UfldLaneDetector.LanePoints(
            floatArrayOf(300f, 320f, 340f),
            floatArrayOf(300f, 500f, 700f)
        )
        assertEquals(
            "R",
            UfldLaneDetectorForTest.reAnchorSide(crossingRight, isLeft = false, frameWidth = 1280)
        )
    }

    // --- stale pair transitions ----------------------------------------------

    @Test
    fun stalePairTransitionsClearBothPairSlots() {
        // Pair -> single-side and single-side -> pair must both drop the
        // remembered pair: keeping it would let the stale slots re-enter
        // EMA/confidence bookkeeping on the next pair frame (and the pair
        // change detector compares against a pair that no longer applies).
        val d = UfldLaneDetectorForTest.newDetector()
        val pair = Pair(1, 2)
        d.noteModeTransition(pair)
        assertEquals(pair, d.lastPairForTest())

        d.noteModeTransition(null)
        assertNull(
            "entering single-side mode must forget the last pair",
            d.lastPairForTest()
        )

        d.noteModeTransition(pair)
        assertEquals(pair, d.lastPairForTest())
    }
}

/**
 * Test seam for the detector's pure state (no Context, no Bitmap).
 *
 * The production methods under test live on [UfldLaneDetector] itself; this
 * object only constructs the instance and reaches the internal seams. There
 * is deliberately NO reimplementation of the logic here.
 */
internal object UfldLaneDetectorForTest {

    fun newDetector(): UfldLaneDetector =
        UfldLaneDetector.forTest()

    fun reAnchorSide(pts: UfldLaneDetector.LanePoints, isLeft: Boolean, frameWidth: Int): String =
        UfldLaneDetector.reAnchorSideForTest(pts, isLeft, frameWidth)
}
