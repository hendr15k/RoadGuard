package com.roadguard.app.data.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.lang.reflect.Modifier

/**
 * Regression tests for the six classic-CV [LaneDetector] review fixes.
 *
 * The numeric helpers live in [ClassicLaneMath] (pure JVM, exercised here
 * against the real production code paths they were extracted from); the
 * synchronization fix is asserted on the real [LaneDetector] API because
 * Bitmap/BitmapFactory cannot run on the JVM.
 *
 * RED notes (behaviour before the fix):
 * 1. detectLanes(Bitmap) was unsynchronized while reset()/detectLanesFromYUV
 *    were @Synchronized — a source-switch reset could tear the scratch
 *    buffers / history deques of an in-flight Bitmap frame.
 * 2. The Hough fallback blended through its Kalman filters unconditionally;
 *    the ego-pair path re-primes on a jump. A lane change via the fallback
 *    dragged a phantom middle line for 10+ frames.
 * 3. smoothLane appended invalid placeholders to the X history and blended
 *    them, pinning the history average — and the next good curve — toward 0.
 * 4. calculateLaneWidth clamped to absolute 80..500 px and the width prior
 *    learned only inside 100..600 px: resolution-dependent plausibility.
 * 5. computeHomography failure returned diag(0,...,1) and mapBevToPerspective
 *    echoed the input point on a singular/degenerate inverse, mixing BEV
 *    coordinates into perspective fits.
 * 6. The warps used toInt() truncation: source points at -0.3 px passed the
 *    bounds check with a negative bilinear weight.
 */
class ClassicLaneRegressionTest {

    // ------------------------------------------------------------------
    // 1. detectLanes(Bitmap) serialized with reset()/YUV
    // ------------------------------------------------------------------

    @Test
    fun bitmapEntryPointIsSynchronizedLikeResetAndYuv() {
        val expected = LaneDetector::class.java.getMethod("detectLanes", android.graphics.Bitmap::class.java)
        assertTrue(
            "detectLanes(Bitmap) must be @Synchronized (same monitor as reset/YUV)",
            Modifier.isSynchronized(expected.modifiers)
        )
        assertTrue(
            "detectLanesFromYUV must stay @Synchronized",
            Modifier.isSynchronized(
                LaneDetector::class.java.getMethod(
                    "detectLanesFromYUV",
                    ByteArray::class.java,
                    Int::class.javaPrimitiveType!!,
                    Int::class.javaPrimitiveType!!,
                    Int::class.javaPrimitiveType!!
                ).modifiers
            )
        )
        assertTrue(
            "reset() must stay @Synchronized",
            Modifier.isSynchronized(LaneDetector::class.java.getMethod("reset").modifiers)
        )
    }

    // ------------------------------------------------------------------
    // 6. Negative subpixel coordinates must not pass the warp taps
    // ------------------------------------------------------------------

    @Test
    fun bilinearTapRejectsNegativeSubpixels() {
        // The exact old failure: (-0.3).toInt() == 0 passed the >= 0 check
        // with fx == -0.3 (negative weight). Flooring puts it at tap -1.
        assertNull(ClassicLaneMath.bilinearTap(-0.3f, 5f, w = 100, h = 100))
        assertNull(ClassicLaneMath.bilinearTap(5f, -0.3f, w = 100, h = 100))
        assertNull(ClassicLaneMath.bilinearTap(-10.5f, 5f, w = 100, h = 100))
    }

    @Test
    fun bilinearTapFloorsAndKeepsFractionsInUnitRange() {
        val tap = ClassicLaneMath.bilinearTap(12.25f, 7.5f, w = 100, h = 100)!!
        assertEquals(12, tap.x0)
        assertEquals(7, tap.y0)
        assertEquals(0.25f, tap.fx, 0.0001f)
        assertEquals(0.5f, tap.fy, 0.0001f)
        // Last valid tap for a 100-wide frame is x0 = w - 2.
        assertEquals(98, ClassicLaneMath.bilinearTap(98.9f, 0f, w = 100, h = 100)!!.x0)
        assertNull(ClassicLaneMath.bilinearTap(99f, 0f, w = 100, h = 100))
        assertNull(ClassicLaneMath.bilinearTap(Float.NaN, 0f, w = 100, h = 100))
        assertNull(ClassicLaneMath.bilinearTap(0f, Float.POSITIVE_INFINITY, w = 100, h = 100))
        assertNull(ClassicLaneMath.bilinearTap(0f, 0f, w = 1, h = 100))
    }

    @Test
    fun warpGrayRejectsNegativeSourceCoordinates() {
        val w = 4
        val h = 4
        // Identity-ish homography shifted by -0.3 px: every source coordinate
        // in the first column/row goes negative and must stay black instead
        // of smearing the border pixel with a negative weight.
        val m = floatArrayOf(1f, 0f, -0.3f, 0f, 1f, -0.3f, 0f, 0f, 1f)
        val src = IntArray(w * h) { 200 }
        val dst = IntArray(w * h)
        ClassicLaneMath.warpBilinearGray(src, dst, w, h, m)
        for (y in 0 until h) assertEquals("column 0 must stay black at y=$y", 0, dst[y * w])
        for (x in 0 until w) assertEquals("row 0 must stay black at x=$x", 0, dst[x])
        // Interior samples still land on the constant source value.
        assertEquals(200, dst[2 * w + 2])
    }

    @Test
    fun warpMaskRejectsNegativeSourceCoordinates() {
        val w = 4
        val h = 4
        val m = floatArrayOf(1f, 0f, -0.3f, 0f, 1f, -0.3f, 0f, 0f, 1f)
        val src = IntArray(w * h) { 1 }
        val dst = IntArray(w * h)
        ClassicLaneMath.warpBilinearMask(src, dst, w, h, m)
        for (y in 0 until h) assertEquals("column 0 must stay empty at y=$y", 0, dst[y * w])
        for (x in 0 until w) assertEquals("row 0 must stay empty at x=$x", 0, dst[x])
        assertEquals(1, dst[2 * w + 2])
    }

    @Test
    fun warpWithSingularHomographyStaysBlank() {
        val w = 3
        val h = 3
        // Zero matrix: homogeneous denominator 0 everywhere (the old
        // diag(0,0,1) homography failure produced srcX = srcY = 0 samples).
        val zero = FloatArray(9)
        val src = IntArray(w * h) { 255 }
        val dst = IntArray(w * h) { 77 }
        ClassicLaneMath.warpBilinearGray(src, dst, w, h, zero)
        assertTrue("singular warp must leave the frame blank", dst.all { it == 0 })
        ClassicLaneMath.warpBilinearMask(src, dst, w, h, zero)
        assertTrue(dst.all { it == 0 })
    }

    // ------------------------------------------------------------------
    // 5. Singular inverse projections dropped, not identity-echoed
    // ------------------------------------------------------------------

    @Test
    fun applyHomographyPointDropsSingularProjection() {
        val zero = FloatArray(9)
        assertNull(ClassicLaneMath.applyHomographyPoint(zero, 10f, 20f))

        // Denominator vanishing exactly at the queried point.
        val m = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 1f, 0f, 0f)
        assertNull("point on the vanishing line must be dropped", ClassicLaneMath.applyHomographyPoint(m, 0f, 5f))
        val ok = ClassicLaneMath.applyHomographyPoint(m, 2f, 4f)!!
        assertEquals(1f, ok.first, 0.0001f)
        assertEquals(2f, ok.second, 0.0001f)

        val identity = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
        assertEquals(3f to 7f, ClassicLaneMath.applyHomographyPoint(identity, 3f, 7f))
        assertNull(ClassicLaneMath.applyHomographyPoint(identity, Float.NaN, 0f))
        assertNull(ClassicLaneMath.applyHomographyPoint(floatArrayOf(1f, 2f), 0f, 0f))
    }

    // ------------------------------------------------------------------
    // 2. Hough fallback shares the pair path's Kalman jump logic
    // ------------------------------------------------------------------

    @Test
    fun sharedKalmanDecisionReprimesOnJump() {
        assertEquals(
            ClassicLaneMath.KalmanDecision.PRIME,
            ClassicLaneMath.kalmanDecision(primed = false, measuredC = 100f, trackedC = 0f, jumpThreshold = 75f)
        )
        assertEquals(
            ClassicLaneMath.KalmanDecision.PRIME,
            ClassicLaneMath.kalmanDecision(primed = true, measuredC = 300f, trackedC = 100f, jumpThreshold = 75f)
        )
        assertEquals(
            ClassicLaneMath.KalmanDecision.UPDATE,
            ClassicLaneMath.kalmanDecision(primed = true, measuredC = 110f, trackedC = 100f, jumpThreshold = 75f)
        )
        // Exactly at the threshold is still an update (strict > comparison,
        // identical to the pair path's applyKalman).
        assertEquals(
            ClassicLaneMath.KalmanDecision.UPDATE,
            ClassicLaneMath.kalmanDecision(primed = true, measuredC = 175f, trackedC = 100f, jumpThreshold = 75f)
        )
    }

    @Test
    fun sharedTripleKalmanReprimesOnLaneJumpInsteadOfDragging() {
        val kalman = CoeffTripleKalman()
        val w = 800
        val jumpThreshold = w / 8 * 0.75f // the pair-path formula in LaneDetector

        // Prime on the original lane (c = 100).
        val first = kalman.update(a = 0f, b = 0f, c = 100f, jumpThreshold = jumpThreshold)!!
        assertEquals(100f, first.third, 0.0001f)
        assertTrue(kalman.primed)

        // Small step: blended through the Kalman update — result stays
        // between the old value and the measurement, never equal to either.
        val small = kalman.update(a = 0f, b = 0f, c = 110f, jumpThreshold = jumpThreshold)!!
        assertTrue("small step must blend (was ${small.third})", small.third in 100f..110f)
        assertTrue(small.third > 100f && small.third < 110f)

        // Lane change: c jumps 200 px. The shared rule re-primes verbatim;
        // the old fallback's unconditional update would have reported a
        // value still near the old lane (phantom middle line).
        val jumped = kalman.update(a = 0f, b = 0f, c = 310f, jumpThreshold = jumpThreshold)!!
        assertEquals(310f, jumped.third, 0.0001f)
        assertEquals(310f, kalman.values.third, 0.0001f)
    }

    @Test
    fun sharedTripleKalmanIgnoresNonFiniteMeasurements() {
        val kalman = CoeffTripleKalman()
        val unprimed = kalman.update(Float.NaN, 0f, 100f, jumpThreshold = 75f)
        assertFalse(kalman.primed)
        assertNull(
            "an unprimed filter must not turn a non-finite measurement into an x=0 lane",
            unprimed
        )

        kalman.update(0f, 0f, 100f, jumpThreshold = 75f)
        val kept = kalman.update(0f, Float.POSITIVE_INFINITY, 120f, jumpThreshold = 75f)!!
        assertEquals("a NaN/Inf measurement must not poison the filter", 100f, kept.third, 0.0001f)
    }

    // ------------------------------------------------------------------
    // 3. smoothLane: invalid currents never pollute history or blend
    // ------------------------------------------------------------------

    private fun line(
        x: Float,
        valid: Boolean = true,
        polyC: Float = x
    ) = LaneDetector.LaneLine(
        x1 = x, y1 = 10f, x2 = x, y2 = 110f,
        angle = 90f, length = 100f,
        curvature = 0f, valid = valid,
        polyA = 0f, polyB = 0f, polyC = polyC,
        yStart = 10f, yEnd = 110f
    )

    @Test
    fun invalidCurrentNeverEntersHistoryOrBlends() {
        val history = ArrayDeque<Float>()
        val good = line(200f)
        val placeholder = LaneDetector.LaneLine(
            x1 = 0f, y1 = 10f, x2 = 0f, y2 = 110f,
            angle = 90f, length = 100f,
            curvature = 0f, valid = false,
            polyA = 0f, polyB = 0f, polyC = 0f,
            yStart = 10f, yEnd = 110f
        )

        // Seed history with one good detection via the real smoother.
        ClassicLaneMath.smoothLaneLine(good, previous = null, history = history)
        assertEquals(listOf(200f), history.toList())

        // The missed-frame placeholder: returned untouched, history intact.
        val out = ClassicLaneMath.smoothLaneLine(placeholder, previous = good, history = history)
        assertSame("invalid current must pass through unblended", placeholder, out)
        assertEquals("history must not gain the placeholder x", listOf(200f), history.toList())

        // The next good frame blends against the last GOOD curve only —
        // no drag toward the placeholder's zero polynomial.
        val nextGood = line(220f)
        val blended = ClassicLaneMath.smoothLaneLine(nextGood, previous = good, history = history)!!
        assertEquals(listOf(200f, 220f), history.toList())
        // 0.7 * 220 + 0.3 * 200 = 214 (constant curves: x2 == x1 == polyC).
        assertEquals(214f, blended.x2, 0.01f)
        assertEquals(214f, blended.polyC, 0.01f)
        assertTrue(blended.valid)
    }

    @Test
    fun nullCurrentStillYieldsHistoryPlaceholder() {
        val history = ArrayDeque(listOf(180f, 200f))
        val prev = line(200f)
        val out = ClassicLaneMath.smoothLaneLine(null, previous = prev, history = history)!!
        assertFalse(out.valid)
        assertEquals(190f, out.x1, 0.0001f)
        assertEquals(190f, out.x2, 0.0001f)
        assertEquals("null current must not mutate history", listOf(180f, 200f), history.toList())

        // No previous curve at all: still null.
        assertNull(ClassicLaneMath.smoothLaneLine(null, previous = null, history = history))
    }

    @Test
    fun validCurrentWithNonFiniteHistorySampleStillBlends() {
        val history = ArrayDeque<Float>()
        val prev = line(200f)
        val weird = LaneDetector.LaneLine(
            x1 = Float.NaN, y1 = 10f, x2 = Float.NaN, y2 = 110f,
            angle = 90f, length = 100f,
            curvature = 0f, valid = true,
            polyA = 0f, polyB = 0f, polyC = Float.NaN,
            yStart = 10f, yEnd = 110f
        )
        val out = ClassicLaneMath.smoothLaneLine(weird, previous = prev, history = history)
        assertSame("NaN measurement must not poison the previous curve", weird, out)
        assertTrue("NaN x must not enter the history", history.isEmpty())
    }

    // ------------------------------------------------------------------
    // 4. Frame-relative lane width in the original upright image
    // ------------------------------------------------------------------

    @Test
    fun laneWidthBoundsScaleWithFrameWidth() {
        // 1920-wide stream: a real 700 px lane is inside the bounds where
        // the old absolute clamp (500) and learning gate (600) rejected it.
        assertTrue(ClassicLaneMath.isPlausibleLaneWidth(700f, frameWidth = 1920))
        assertEquals(700f, ClassicLaneMath.clampLaneWidth(700f, frameWidth = 1920), 0.01f)

        // Same 500 px span on a 640-wide thumbnail is 78 % of the frame —
        // not an ego lane — where the old clamp accepted it verbatim.
        assertFalse(ClassicLaneMath.isPlausibleLaneWidth(500f, frameWidth = 640))
        assertEquals(416f, ClassicLaneMath.clampLaneWidth(500f, frameWidth = 640), 0.01f)

        // Tiny spans are rejected at any resolution.
        assertFalse(ClassicLaneMath.isPlausibleLaneWidth(50f, frameWidth = 1920))
        assertEquals(153.6f, ClassicLaneMath.clampLaneWidth(50f, frameWidth = 1920), 0.01f)

        // Degenerate frames / measurements never pass.
        assertFalse(ClassicLaneMath.isPlausibleLaneWidth(300f, frameWidth = 0))
        assertEquals(0f, ClassicLaneMath.clampLaneWidth(300f, frameWidth = 0), 0.0001f)
        assertFalse(ClassicLaneMath.isPlausibleLaneWidth(Float.NaN, frameWidth = 1280))
        assertEquals(
            1280 * 0.65f,
            ClassicLaneMath.clampLaneWidth(Float.NaN, frameWidth = 1280),
            0.01f
        )
    }

    @Test
    fun laneWidthLearningIsResolutionIndependent() {
        // Wide stream: the prior must learn a 700 px lane (old gate: > 600
        // never learned).
        val learnedWide = ClassicLaneMath.learnLaneWidth(
            currentPrior = 300f, measuredWidth = 700f, frameWidth = 1920
        )
        assertEquals(340f, learnedWide, 0.01f)

        // Narrow thumbnail: a 500 px span (ego-impossible there) must not
        // move the prior (old gate learned it: 500 <= 600).
        val rejectedNarrow = ClassicLaneMath.learnLaneWidth(
            currentPrior = 300f, measuredWidth = 500f, frameWidth = 640
        )
        assertEquals(300f, rejectedNarrow, 0.0001f)

        // Implausible / non-finite measurements leave the prior untouched.
        assertEquals(
            300f,
            ClassicLaneMath.learnLaneWidth(300f, measuredWidth = 40f, frameWidth = 1280),
            0.0001f
        )
        assertEquals(
            300f,
            ClassicLaneMath.learnLaneWidth(300f, measuredWidth = Float.NaN, frameWidth = 1280),
            0.0001f
        )

        // A zero prior (unprimed) adopts the first plausible measurement.
        assertEquals(
            480f,
            ClassicLaneMath.learnLaneWidth(0f, measuredWidth = 480f, frameWidth = 1280),
            0.0001f
        )
    }

    // ------------------------------------------------------------------
    // Scale conversions (working → original upright), incl. non-upright YUV
    // ------------------------------------------------------------------

    @Test
    fun scaleLaneLineConvertsWorkingToOriginalCoordinates() {
        // 800x600 working <- 1920x1080 upright (scaleX = 2.4, scaleY = 1.8):
        // the anisotropic case. Endpoints, length and polynomial describe the
        // same curve: x(50)=100, x(250)=120.
        val working = LaneDetector.LaneLine(
            x1 = 100f, y1 = 50f, x2 = 120f, y2 = 250f,
            angle = 80f, length = 201f,
            curvature = 0.0002f, valid = true,
            polyA = 0.0001f, polyB = 0.07f, polyC = 96.25f,
            yStart = 50f, yEnd = 250f
        )
        val scaled = ClassicLaneMath.scaleLaneLine(working, scaleX = 2.4f, scaleY = 1.8f)
        assertEquals(240f, scaled.x1, 0.01f)
        assertEquals(90f, scaled.y1, 0.01f)
        assertEquals(288f, scaled.x2, 0.01f)
        assertEquals(450f, scaled.y2, 0.01f)
        assertEquals(90f, scaled.yStart, 0.01f)
        assertEquals(450f, scaled.yEnd, 0.01f)
        assertEquals(working.polyA * 2.4f / (1.8f * 1.8f), scaled.polyA, 0.000001f)
        assertEquals(working.polyB * 2.4f / 1.8f, scaled.polyB, 0.0001f)
        assertEquals(working.polyC * 2.4f, scaled.polyC, 0.01f)

        // The scaled polynomial reproduces the scaled endpoints.
        fun polyX(l: LaneDetector.LaneLine, y: Float) = l.polyA * y * y + l.polyB * y + l.polyC
        assertEquals(scaled.x1, polyX(scaled, scaled.yStart), 0.05f)
        assertEquals(scaled.x2, polyX(scaled, scaled.yEnd), 0.05f)
    }

    @Test
    fun scaleLaneLineHonoursAnisotropicYuvRotation() {
        // Portrait YUV: sensor 1920x1080 rotated to an upright 1080x1920
        // frame, worked at 600x800 (MAX_WORK_WIDTH x MAX_WORK_HEIGHT caps are
        // applied to the UPRIGHT size, so scaleX != scaleY here). The lane
        // width derived from scaled lines is therefore measured in upright
        // pixels — exactly what the frame-relative bounds expect.
        val scaleX = 1080f / 600f
        val scaleY = 1920f / 800f
        val working = LaneDetector.LaneLine(
            x1 = 150f, y1 = 200f, x2 = 180f, y2 = 700f,
            angle = 85f, length = 500f,
            curvature = 0f, valid = true,
            polyA = 0f, polyB = 0.06f, polyC = 138f,
            yStart = 200f, yEnd = 700f
        )
        val scaled = ClassicLaneMath.scaleLaneLine(working, scaleX = scaleX, scaleY = scaleY)
        assertEquals(150f * scaleX, scaled.x1, 0.01f)
        assertEquals(200f * scaleY, scaled.y1, 0.01f)
        assertEquals(700f * scaleY, scaled.y2, 0.01f)
        assertTrue(scaled.x2 in 0f..1080f)
        assertTrue(scaled.y2 in 0f..1920f)
        // Identity scale returns the line untouched (no resampling noise).
        assertSame(working, ClassicLaneMath.scaleLaneLine(working, 1f, 1f))
    }
}
