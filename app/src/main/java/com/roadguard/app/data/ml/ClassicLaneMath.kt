package com.roadguard.app.data.ml

import java.util.Arrays
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.sqrt

/**
 * Pure-JVM math extracted from [LaneDetector] (classic-CV path) so the
 * regression tests can exercise the exact production logic without Android
 * classes. [LaneDetector] delegates here for the review fixes:
 *
 * - [bilinearTap] / [warpBilinearGray] / [warpBilinearMask]: floor-based taps,
 *   so negative subpixel source coordinates are rejected instead of being
 *   truncated into the frame with a negative interpolation weight.
 * - [applyHomographyPoint]: a singular/degenerate projection returns null
 *   instead of echoing the unprojected input point.
 * - [kalmanDecision] + [CoeffTripleKalman]: one jump/re-prime rule shared by
 *   the ego-pair path and the single-lane Hough fallback.
 * - [laneWidthBoundsPx] / [clampLaneWidth] / [learnLaneWidth]: frame-relative
 *   lane-width bounds in the original upright image, replacing the absolute
 *   pixel windows (80..500 px clamp, 100..600 px learning gate).
 * - [smoothLaneLine]: an invalid current placeholder never enters the X
 *   history and is never blended.
 * - [scaleLaneLine]: working-resolution → original-resolution line scaling.
 *
 * No Android types appear here except [LaneDetector.LaneLine], the plain
 * data class the classic path returns.
 */
internal object ClassicLaneMath {

    /** Integer tap origin plus fractional offsets for one bilinear sample. */
    data class BilinearTap(val x0: Int, val y0: Int, val fx: Float, val fy: Float)

    /**
     * Floor-based bilinear tap for a subpixel source coordinate.
     *
     * The previous inline code used `toInt()` (truncation toward zero), so a
     * source point at x = -0.3 landed on tap x0 = 0 with fx = -0.3 — a
     * negative interpolation weight that smeared border pixels into the
     * bird's-eye view instead of rejecting the out-of-frame sample. Flooring
     * keeps fx/fy in [0, 1) and lets the bounds check reject every negative
     * coordinate. Returns null for non-finite coordinates, tiny frames, and
     * taps that would need a pixel outside [0, w) x [0, h).
     */
    fun bilinearTap(srcX: Float, srcY: Float, w: Int, h: Int): BilinearTap? {
        if (w < 2 || h < 2) return null
        if (!srcX.isFinite() || !srcY.isFinite()) return null
        val x0 = floor(srcX).toInt()
        val y0 = floor(srcY).toInt()
        if (x0 < 0 || x0 > w - 2 || y0 < 0 || y0 > h - 2) return null
        return BilinearTap(x0, y0, srcX - x0, srcY - y0)
    }

    /**
     * Project one point through a row-major 3x3 homography.
     *
     * Returns null on a near-zero homogeneous denominator (point on the
     * vanishing line / singular matrix) or a non-finite result. The previous
     * inline code returned the unprojected input point in those cases, which
     * silently mixed bird's-eye coordinates into perspective-space fits and
     * faked a successful projection when no valid inverse existed.
     */
    fun applyHomographyPoint(m: FloatArray, x: Float, y: Float): Pair<Float, Float>? {
        if (m.size < 9) return null
        if (!x.isFinite() || !y.isFinite()) return null
        val denom = m[6] * x + m[7] * y + m[8]
        if (!denom.isFinite() || abs(denom) < 1e-6f) return null
        val px = (m[0] * x + m[1] * y + m[2]) / denom
        val py = (m[3] * x + m[4] * y + m[5]) / denom
        return if (px.isFinite() && py.isFinite()) Pair(px, py) else null
    }

    enum class KalmanDecision { PRIME, UPDATE }

    /**
     * Jump rule shared by the ego-pair path and the single-lane Hough
     * fallback: a measurement further than [jumpThreshold] from the tracked
     * value is a different marking, so the filter re-primes instead of
     * blending two lanes into a phantom middle line.
     */
    fun kalmanDecision(
        primed: Boolean,
        measuredC: Float,
        trackedC: Float,
        jumpThreshold: Float
    ): KalmanDecision =
        if (!primed || abs(measuredC - trackedC) > jumpThreshold) {
            KalmanDecision.PRIME
        } else {
            KalmanDecision.UPDATE
        }

    /**
     * Frame-relative plausibility bounds for a measured ego-lane width in
     * the ORIGINAL upright image, as (minPx, maxPx) derived from the frame
     * width. The old absolute-pixel bounds meant something different on
     * every sensor resolution: a 500 px span is a plausible lane on a
     * 1920 px stream but 78 % of a 640 px thumbnail, and a real 700 px lane
     * on the wide stream could never be reported at all. The fractions
     * mirror the BEV pair gate in [EgoLaneSelector] (0.10..0.75 of the
     * working width), tightened because this measurement happens in the
     * perspective frame at the 75 %-down interpolation row, where a lane
     * legitimately spans less of the width than in the bird's-eye view.
     * The BEV-side learning ([EgoLaneSelector.observeWidth]) is untouched.
     */
    fun laneWidthBoundsPx(frameWidth: Int): Pair<Float, Float> {
        if (frameWidth <= 0) return 0f to 0f
        return frameWidth * 0.08f to frameWidth * 0.65f
    }

    fun isPlausibleLaneWidth(measuredWidth: Float, frameWidth: Int): Boolean {
        if (!measuredWidth.isFinite()) return false
        val (minW, maxW) = laneWidthBoundsPx(frameWidth)
        return maxW > 0f && measuredWidth in minW..maxW
    }

    /**
     * Clamp a measured width into the frame-relative bounds. A non-finite
     * measurement falls back to the upper bound (the widest plausible lane)
     * rather than propagating NaN into the offset/gate math downstream.
     */
    fun clampLaneWidth(rawWidth: Float, frameWidth: Int): Float {
        val (minW, maxW) = laneWidthBoundsPx(frameWidth)
        if (maxW <= 0f) return 0f
        if (!rawWidth.isFinite()) return maxW
        return rawWidth.coerceIn(minW, maxW)
    }

    /**
     * EMA update of the learned lane-width prior (original upright pixels).
     * Only measurements inside the frame-relative bounds move the prior;
     * anything else — including the prior echoed back as the measured
     * width when no lane was valid — leaves it unchanged.
     */
    fun learnLaneWidth(
        currentPrior: Float,
        measuredWidth: Float,
        frameWidth: Int,
        weight: Float = 0.1f
    ): Float {
        if (!isPlausibleLaneWidth(measuredWidth, frameWidth)) return currentPrior
        if (currentPrior <= 0f || !currentPrior.isFinite()) return measuredWidth
        val w = weight.coerceIn(0f, 1f)
        return currentPrior * (1f - w) + measuredWidth * w
    }

    /** One bilinear sample of [src] at BEV pixel (x, y) under homography [m]. */
    private fun bilinearSample(
        src: IntArray, w: Int, h: Int, m: FloatArray, x: Int, y: Int
    ): Float? {
        val (srcX, srcY) = applyHomographyPoint(m, x.toFloat(), y.toFloat()) ?: return null
        val tap = bilinearTap(srcX, srcY, w, h) ?: return null
        val v00 = src[tap.y0 * w + tap.x0].toFloat()
        val v10 = src[tap.y0 * w + tap.x0 + 1].toFloat()
        val v01 = src[(tap.y0 + 1) * w + tap.x0].toFloat()
        val v11 = src[(tap.y0 + 1) * w + tap.x0 + 1].toFloat()
        return v00 * (1f - tap.fx) * (1f - tap.fy) +
            v10 * tap.fx * (1f - tap.fy) +
            v01 * (1f - tap.fx) * tap.fy +
            v11 * tap.fx * tap.fy
    }

    /**
     * Warp [src] into bird's-eye view sampling `BEV ← camera` through the
     * inverse homography [m]. Samples whose source coordinate is negative,
     * non-finite, or outside the frame stay 0 (the destination is pre-filled).
     */
    fun warpBilinearGray(src: IntArray, dst: IntArray, w: Int, h: Int, m: FloatArray): IntArray {
        Arrays.fill(dst, 0, w * h, 0)
        if (m.size < 9) return dst
        for (y in 0 until h) {
            for (x in 0 until w) {
                val interpolated = bilinearSample(src, w, h, m, x, y) ?: continue
                dst[y * w + x] = interpolated.toInt().coerceIn(0, 255)
            }
        }
        return dst
    }

    /**
     * Warp the binary lane-marking mask into bird's-eye view. Bilinear output
     * is thresholded at 0.5 so a marking survives the interpolation instead
     * of vanishing (the gray path truncates, which would drop every sample
     * where not all four taps are set). Out-of-frame samples stay 0.
     */
    fun warpBilinearMask(src: IntArray, dst: IntArray, w: Int, h: Int, m: FloatArray): IntArray {
        Arrays.fill(dst, 0, w * h, 0)
        if (m.size < 9) return dst
        for (y in 0 until h) {
            for (x in 0 until w) {
                val interpolated = bilinearSample(src, w, h, m, x, y) ?: continue
                dst[y * w + x] = if (interpolated >= 0.5f) 1 else 0
            }
        }
        return dst
    }

    /**
     * Temporal smoothing of one lane side (formerly `LaneDetector.smoothLane`).
     *
     * An invalid [current] placeholder (failed trace echoed back with
     * valid=false, x = a fallback constant, polynomial all zeros) is returned
     * untouched: it must never be appended to [history] — one missed frame
     * used to drag the history average toward 0 — and never blended, which
     * pulled the next good curve toward x = 0. [previous] remains the last
     * good curve for the next valid measurement. A null [current] still
     * yields the valid=false placeholder built from the history average so
     * callers can keep drawing the last known position.
     */
    fun smoothLaneLine(
        current: LaneDetector.LaneLine?,
        previous: LaneDetector.LaneLine?,
        history: ArrayDeque<Float>
    ): LaneDetector.LaneLine? {
        if (current == null) {
            if (previous != null && history.isNotEmpty()) {
                val avgX = history.average().toFloat()
                return LaneDetector.LaneLine(
                    x1 = avgX, y1 = previous.y1,
                    x2 = avgX, y2 = previous.y2,
                    angle = previous.angle,
                    length = previous.length,
                    curvature = previous.curvature,
                    polyA = previous.polyA, polyB = previous.polyB, polyC = previous.polyC,
                    yStart = previous.yStart, yEnd = previous.yEnd,
                    valid = false
                )
            }
            return null
        }

        if (!current.valid) return current

        val currentX = (current.x1 + current.x2) / 2f
        if (currentX.isFinite()) {
            history.addLast(currentX)
            if (history.size > 8) history.removeFirst()
        }

        // Only blend with a VALID previous curve (see class doc).
        val prev = previous?.takeIf { it.valid } ?: return current

        val baseAlpha = 0.7f
        // Anchor the span to the CURRENT measurement: blending y1/y2 across
        // frames extrapolated a short curve at a stale longer span far
        // off-frame, and the HUD/offset followed the extrapolation.
        val y1 = current.y1
        val y2 = current.y2

        // Smooth the fitted curve itself, then derive endpoints from that one
        // polynomial, so the overlay draws the same lane the offset logic uses.
        val polyA = current.polyA * baseAlpha + prev.polyA * (1f - baseAlpha)
        val polyB = current.polyB * baseAlpha + prev.polyB * (1f - baseAlpha)
        val polyC = current.polyC * baseAlpha + prev.polyC * (1f - baseAlpha)
        if (!polyA.isFinite() || !polyB.isFinite() || !polyC.isFinite()) return current
        val x1 = polyA * y1 * y1 + polyB * y1 + polyC
        val x2 = polyA * y2 * y2 + polyB * y2 + polyC
        if (!x1.isFinite() || !x2.isFinite()) return current

        return LaneDetector.LaneLine(
            x1 = x1,
            y1 = y1,
            x2 = x2,
            y2 = y2,
            angle = current.angle,
            length = current.length,
            curvature = 2f * polyA,
            valid = current.valid,
            polyA = polyA, polyB = polyB, polyC = polyC,
            yStart = y1, yEnd = y2
        )
    }

    /**
     * Scale a lane from working resolution to the original upright frame.
     * For the polynomial x = a·y² + b·y + c under (x, y) → (x·sX, y·sY),
     * substituting y = y'/sY and multiplying through by sX gives
     * x' = (a·sX/sY²)·y'² + (b·sX/sY)·y' + c·sX.
     */
    fun scaleLaneLine(
        line: LaneDetector.LaneLine,
        scaleX: Float,
        scaleY: Float
    ): LaneDetector.LaneLine {
        if (scaleX == 1f && scaleY == 1f) return line
        val nx1 = line.x1 * scaleX
        val ny1 = line.y1 * scaleY
        val nx2 = line.x2 * scaleX
        val ny2 = line.y2 * scaleY
        val dx = nx2 - nx1
        val dy = ny2 - ny1
        val newLength = sqrt(dx * dx + dy * dy)
        val sYs = scaleY * scaleY
        return LaneDetector.LaneLine(
            x1 = nx1,
            y1 = ny1,
            x2 = nx2,
            y2 = ny2,
            angle = line.angle,
            length = newLength,
            // curvature ≈ 2·a; under x → sX·x, y → sY·y it scales as (sX / sY²)
            curvature = line.curvature * scaleX / sYs,
            valid = line.valid,
            polyA = line.polyA * scaleX / sYs,
            polyB = line.polyB * scaleX / scaleY,
            polyC = line.polyC * scaleX,
            yStart = line.yStart * scaleY,
            yEnd = line.yEnd * scaleY
        )
    }
}

/** Scalar constant-velocity Kalman filter for one polynomial coefficient. */
private class CoeffKalman(initial: Float) {
    var value: Float = initial
    private var velocity: Float = 0f
    private var p: Float = 1f
    private val q: Float = 0.002f   // process noise
    private val r: Float = 8f       // measurement noise (pixel units)

    fun update(measurement: Float): Float {
        // Predict
        value += velocity
        p += q
        // Update
        val k = p / (p + r)
        val innovation = measurement - value
        value += k * innovation
        velocity = 0.7f * velocity + 0.3f * k * innovation
        p *= (1f - k)
        return value
    }

    fun reset(v: Float = 0f) {
        value = v
        velocity = 0f
        p = 1f
    }
}

/**
 * Kalman filter over one lane side's (a, b, c) polynomial triple. Extracted
 * from [LaneDetector] so the ego-pair path and the Hough fallback share a
 * single jump/re-prime implementation ([ClassicLaneMath.kalmanDecision]):
 * the fallback previously blended unconditionally, recreating the phantom
 * middle lane the pair path had already fixed.
 */
internal class CoeffTripleKalman {

    private val kfA = CoeffKalman(0f)
    private val kfB = CoeffKalman(0f)
    private val kfC = CoeffKalman(0f)

    var primed: Boolean = false
        private set

    /** Currently tracked (a, b, c) without applying a new measurement. */
    val values: Triple<Float, Float, Float>
        get() = Triple(kfA.value, kfB.value, kfC.value)

    fun reset() {
        kfA.reset()
        kfB.reset()
        kfC.reset()
        primed = false
    }

    /**
     * Feed one measurement. A jump re-primes the filter to the measurement
     * verbatim; a small step is blended through the scalar Kalman updates.
     * A non-finite measurement never primes or poisons the filter: the
     * tracked values are returned unchanged (zero defaults while unprimed).
     */
    fun update(
        a: Float,
        b: Float,
        c: Float,
        jumpThreshold: Float
    ): Triple<Float, Float, Float> {
        if (!a.isFinite() || !b.isFinite() || !c.isFinite()) {
            return if (primed) values else Triple(0f, 0f, 0f)
        }
        return when (ClassicLaneMath.kalmanDecision(primed, c, kfC.value, jumpThreshold)) {
            ClassicLaneMath.KalmanDecision.PRIME -> {
                kfA.reset(a)
                kfB.reset(b)
                kfC.reset(c)
                primed = true
                Triple(a, b, c)
            }
            ClassicLaneMath.KalmanDecision.UPDATE ->
                Triple(kfA.update(a), kfB.update(b), kfC.update(c))
        }
    }
}
