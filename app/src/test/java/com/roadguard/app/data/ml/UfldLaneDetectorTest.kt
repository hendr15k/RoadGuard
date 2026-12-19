package com.roadguard.app.data.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Contract for UFLD ego-pair selection on the detector itself.
 *
 * The scoring/width logic moved to [EgoLaneGeometry] (covered by
 * [EgoLaneGeometryTest]); this file keeps the detector-level contract: which
 * lanes are candidates at all, and the single-side fallback. All selection
 * calls go to the production companion method
 * [UfldLaneDetector.singleSideLaneOf] — no test-side reimplementation.
 */
class UfldLaneDetectorTest {

    private fun line(xBot: Float, xTop: Float): UfldLaneDetector.LanePoints {
        // Bottom-heavy polyline like a real traced lane (56 rows would be ideal;
        // 8 points suffice for the selection contract).
        val ys = floatArrayOf(700f, 620f, 540f, 460f, 380f, 300f, 220f, 150f)
        val xs = FloatArray(ys.size) { i -> xBot + (xTop - xBot) * (700f - ys[i]) / 550f }
        return UfldLaneDetector.LanePoints(xs, ys)
    }

    @Test
    fun rowAnchorTableHas56Entries() {
        assertEquals(56, UfldLaneDetector.ROW_ANCHORS.size)
        assertEquals(64, UfldLaneDetector.ROW_ANCHORS[0])
        assertEquals(284, UfldLaneDetector.ROW_ANCHORS[55])
    }

    @Test
    fun tensorConstantsMatchValidatedModel() {
        assertEquals(800, UfldLaneDetector.INPUT_W)
        assertEquals(288, UfldLaneDetector.INPUT_H)
        assertEquals(100, UfldLaneDetector.GRIDING_NUM)
        assertEquals(56, UfldLaneDetector.NUM_ROWS)
        assertEquals(4, UfldLaneDetector.NUM_LANES)
    }

    @Test
    fun lanePointsExposeTheLowestDecodedRow() {
        val pts = line(467f, 300f)
        assertEquals(700f, pts.yBottom, 0.01f)
        assertEquals(150f, pts.yTop, 0.01f)
        // xBottom is the x ON the lowest row, not the smallest x.
        assertEquals(467f, pts.xBottom, 0.01f)
    }

    @Test
    fun singleSideLeftReturnsLeftLane() {
        // Only one lane visible (right occluded): single-side fallback fires.
        val lanes = arrayOf<UfldLaneDetector.LanePoints?>(null, line(467f, 300f), null, null)
        val found = UfldLaneDetector.singleSideLaneOf(lanes, 1280, hoodFraction = 0f)
        assertNotNull("single left lane must be found", found)
        assertEquals("L", found!!.first)
    }

    @Test
    fun singleSideRightReturnsRightLane() {
        val lanes = arrayOf<UfldLaneDetector.LanePoints?>(null, null, line(935f, 560f), null)
        val found = UfldLaneDetector.singleSideLaneOf(lanes, 1280, hoodFraction = 0f)
        assertNotNull(found)
        assertEquals("R", found!!.first)
    }

    @Test
    fun singleSideEmptyWhenNothingVisible() {
        val lanes = arrayOf<UfldLaneDetector.LanePoints?>(null, null, null, null)
        assertNull(UfldLaneDetector.singleSideLaneOf(lanes, 1280, hoodFraction = 0f))
    }

    @Test
    fun singleSideEmptyWhenBothSidesPresent() {
        // Both sides visible: the pair path owns it, the fallback must stay out.
        val lanes = arrayOf<UfldLaneDetector.LanePoints?>(null, line(467f, 300f), line(935f, 560f), null)
        assertNull(UfldLaneDetector.singleSideLaneOf(lanes, 1280, hoodFraction = 0f))
    }

    @Test
    fun singleSidePicksTheLongerLane() {
        val short = UfldLaneDetector.LanePoints(floatArrayOf(400f, 410f, 420f), floatArrayOf(500f, 560f, 620f))
        val long = line(430f, 380f)
        val lanes = arrayOf<UfldLaneDetector.LanePoints?>(short, long, null, null)
        assertEquals(long.size, UfldLaneDetector.singleSideLaneOf(lanes, 1280, hoodFraction = 0f)!!.second.size)
    }

    @Test
    fun singleSideIgnoresAStubEvenWhenItIsLonger() {
        // A tall curb fragment on the right must not win the fallback by point
        // count: the overlay span-gates it away, and the geometry path must
        // agree with what is drawn.
        val stub = UfldLaneDetector.LanePoints(
            floatArrayOf(1000f, 1002f, 1004f, 1006f, 1007f, 1009f, 1011f, 1013f, 1015f),
            floatArrayOf(400f, 405f, 410f, 415f, 420f, 425f, 430f, 435f, 440f)
        )
        val real = line(467f, 300f)
        val lanes = arrayOf<UfldLaneDetector.LanePoints?>(null, real, stub, null)
        // Frame 720 high: the 40 px stub fails the span gate, so the right
        // side offers nothing and the pair rules say left-only.
        val found = UfldLaneDetector.singleSideLaneOf(lanes, 1280, 720, hoodFraction = 0f)
        assertNotNull(found)
        assertEquals("L", found!!.first)
    }

    @Test
    fun singleSideEmptyWhenOnlyAStubIsVisible() {
        val stub = UfldLaneDetector.LanePoints(
            floatArrayOf(1000f, 1002f, 1004f),
            floatArrayOf(400f, 410f, 420f)
        )
        val lanes = arrayOf<UfldLaneDetector.LanePoints?>(null, null, stub, null)
        assertNull(UfldLaneDetector.singleSideLaneOf(lanes, 1280, 720, hoodFraction = 0f))
    }

    @Test
    fun mirrorCapStaysBelowTheAlertFloor() {
        // A guessed boundary may be drawn but must never raise a warning, so the
        // mirror ceiling has to stay under the gate's confidence floor.
        assertTrue(
            UfldLaneDetector.MIRROR_CONFIDENCE_CAP < LaneDriftGate.MIN_CONFIDENCE
        )
    }

    @Test
    fun mirroredConfidenceFromProductionEvaluateStaysBelowTheGateFloor() {
        // Strengthened mirror-cap contract: not just the constant, but the
        // confidence the production evaluate() actually computes for a
        // mirrored pair must stay at/below the cap and below the gate floor —
        // and must never warn through LaneDriftGate at any offset.
        //
        // Full-span, perfectly plausible pair: uncapped confidence would be
        // ~0.9, so the cap is what keeps this sample unwarnable.
        val left = line(300f, 300f)
        val right = line(900f, 900f)
        val geometry = EgoLaneGeometry()
        repeat(10) {
            geometry.observeWidth(
                listOf(
                    EgoLaneGeometry.Lane(1, 300f, 40),
                    EgoLaneGeometry.Lane(2, 900f, 40)
                ),
                1280
            )
        }
        val (_, confMirrored) = UfldLaneDetector.evaluateConfidence(
            left = left,
            right = right,
            frameWidth = 1280,
            frameHeight = 720,
            mirrored = true,
            hoodFraction = 0f,
            leftSupport = 1f,
            rightSupport = 1f,
            widthOr = { geometry.widthOr(1280) },
            centerOffset = { xl, xr -> geometry.centerOffset(xl, xr, 1280) },
            singleSideOffset = { x, isLeft -> geometry.singleSideOffset(x, isLeft, 1280) }
        )
        assertTrue(
            "mirrored confidence ($confMirrored) must respect the cap",
            confMirrored <= UfldLaneDetector.MIRROR_CONFIDENCE_CAP + 1e-6f
        )
        assertTrue(
            "mirrored confidence ($confMirrored) must stay below the alert floor",
            confMirrored < LaneDriftGate.MIN_CONFIDENCE
        )
        // The same pair WITHOUT the mirror flag clears the floor: proves the
        // cap (not weak evidence) is what suppresses the warning.
        val (_, confReal) = UfldLaneDetector.evaluateConfidence(
            left = left,
            right = right,
            frameWidth = 1280,
            frameHeight = 720,
            mirrored = false,
            hoodFraction = 0f,
            leftSupport = 1f,
            rightSupport = 1f,
            widthOr = { geometry.widthOr(1280) },
            centerOffset = { xl, xr -> geometry.centerOffset(xl, xr, 1280) },
            singleSideOffset = { x, isLeft -> geometry.singleSideOffset(x, isLeft, 1280) }
        )
        assertTrue(
            "the uncapped confidence ($confReal) must clear the floor for this comparison to mean anything",
            confReal > LaneDriftGate.MIN_CONFIDENCE
        )
        // And through the gate itself, at the maximum possible offset:
        assertFalse(
            LaneDriftGate.isDriftingLeft(
                centerOffset = -1280f,
                frameWidth = 1280,
                sensitivity = 0.5f,
                confidence = confMirrored,
                leftCurveValid = true,
                rightCurveValid = true,
                historySize = LaneDriftGate.MIN_HISTORY,
                laneWidth = geometry.widthOr(1280)
            )
        )
        assertFalse(
            LaneDriftGate.isDriftingRight(
                centerOffset = 1280f,
                frameWidth = 1280,
                sensitivity = 0.5f,
                confidence = confMirrored,
                leftCurveValid = true,
                rightCurveValid = true,
                historySize = LaneDriftGate.MIN_HISTORY,
                laneWidth = geometry.widthOr(1280)
            )
        )
    }

    @Test
    fun gridCellMapsToOfficialLanePosition() {
        // Official UFLD reference (ibaiGorordo port + the conformance doc):
        // loc is the 1-based soft-argmax cell, col_sample_w = (800-1)/(100-1),
        // and x = loc * col_sample_w * W/800 - 1. The trailing `-1` is a single
        // reference PIXEL. The old code subtracted `imageWidth/CFG_W`, which is
        // 1 px at 1280 W but 1.5 px at 1920 W — a resolution-dependent bias.
        val cell = 50
        val expected = (cell * (799f / 99f) * 1280f / 800f) - 1f
        assertEquals(expected, UfldLaneDetector.gridCellToLaneX(cell, 1280), 0.01f)
    }

    @Test
    fun gridCellReferenceOffsetIsResolutionIndependent() {
        // The offset is a fixed pixel, so it must NOT scale with the image width.
        // The old `-imageWidth/CFG_W` subtracted 1.5 px at 1920 and 0.5 px at 640.
        val cellW = (800f - 1f) / (100f - 1f)
        for (w in intArrayOf(640, 1280, 1920, 2160)) {
            val expected = (10f * cellW * w / 800f) - 1f
            assertEquals(
                "x must equal the reference formula at width $w",
                expected,
                UfldLaneDetector.gridCellToLaneX(10, w),
                0.01f
            )
        }
    }

    @Test
    fun leftmostDecodableLaneIsNotClampedToTheEdge() {
        // loc = 1 is the leftmost cell the model can emit. Its x must stay
        // positive (inside the frame), not collapse to 0 — subtracting a whole
        // cell before multiplying drove loc=1 to -1 px, which the caller's
        // coerceIn(0, bitmap.width) clamped to the frame edge.
        val x = UfldLaneDetector.gridCellToLaneX(1, 1280)
        assertTrue("loc=1 must decode inside the frame, was $x", x > 1f)
    }
}
