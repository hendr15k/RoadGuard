package com.roadguard.app.data.ml

import android.content.Context
import android.os.SystemClock
import android.graphics.Bitmap
import android.graphics.Rect
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.ObjectDetector
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import com.roadguard.app.domain.model.LaneInfo
import com.roadguard.app.domain.model.VehicleDistance
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

class VideoMlAnalyzer(
    @Volatile private var vehicleThreshold: Float = 20f,
    @Volatile private var laneSensitivity: Float = 0.5f,
    private val appContext: Context? = null
) {

    fun updateVehicleThreshold(value: Float) {
        vehicleThreshold = value
    }

    fun updateLaneSensitivity(value: Float) {
        laneSensitivity = value
        laneDetector.updateSensitivity(value)
    }

    /** Bottom share of the frame occupied by the car hood; excluded from detection. */
    @Volatile
    private var hoodFraction: Float = 0.08f

    fun updateHoodFraction(value: Float) {
        hoodFraction = value
        laneDetector.updateHoodFraction(value)
        ufldDetector?.updateHoodFraction(value)
    }
    private val objectDetector: ObjectDetector = ObjectDetection.getClient(
        ObjectDetectorOptions.Builder()
            .setDetectorMode(ObjectDetectorOptions.SINGLE_IMAGE_MODE)
            .enableMultipleObjects()
            .build()
    )

    private val laneDetector = LaneDetector(laneSensitivity)
    private var ufldDetector: UfldLaneDetector? = null
    private var ufldRetryAtMs = 0L
    private companion object {
        /** Minimum gap between UFLD (re-)load attempts. */
        private const val UFLD_RETRY_COOLDOWN_MS = 30_000L
    }

    private val _laneInfo = MutableStateFlow<LaneInfo?>(null)
    val laneInfo: StateFlow<LaneInfo?> = _laneInfo.asStateFlow()

    private val _vehicleDistance = MutableStateFlow<VehicleDistance?>(null)
    val vehicleDistance: StateFlow<VehicleDistance?> = _vehicleDistance.asStateFlow()

    @Volatile
    private var lastProcessTime = 0L
    private val processInterval = 200L

    // Shared, JVM-tested tracking (median smoothing, track identity, TTC).
    // All of its state is guarded by the tracker's own monitor and every
    // sample is timestamped with the frame's CAPTURE time, never the
    // callback instant — see VehicleTracker.
    private val vehicleTracker = VehicleTracker()

    // Camera parameters (approximate for typical smartphone) — retained for
    // the (dead) estimateDistanceUnused copy below; VehiclePipeline is live.
    private var focalLengthPixels = 1500f
    private val vehicleHeightMeters = 1.5f

    /** Dead copy of the distance formula: [VehiclePipeline] is the only live path. */
    @Suppress("unused")
    private fun estimateDistanceUnused(boundingBox: Rect, imageHeight: Int): Float {
        val boxHeight = boundingBox.height().toFloat()
        val boxBottom = boundingBox.bottom.toFloat()

        if (boxHeight <= 0) return 100f

        // Method 1: Using known object height and camera focal length
        val distanceByHeight = (focalLengthPixels * vehicleHeightMeters) / boxHeight

        // Method 2: Using position in image (lower in image = closer)
        val horizonY = imageHeight * 0.4f
        val groundY = imageHeight.toFloat()
        val normalizedBottom = (boxBottom - horizonY) / (groundY - horizonY)

        if (normalizedBottom < 0.1f) return 100f

        val distanceByPosition = 5f / maxOf(normalizedBottom, 0.05f)

        // Combine both methods
        val combinedDistance = if (distanceByHeight > 0 && distanceByHeight < 200f) {
            distanceByHeight * 0.6f + distanceByPosition * 0.4f
        } else {
            distanceByPosition
        }

        return combinedDistance.coerceIn(3f, 150f)
    }

    @Volatile
    private var closed = false

    /**
     * Temporal median of classic-CV offsets — same justification as
     * [MlDetectionAnalyzer]: the fallback's per-frame flags warn on single
     * noisy frames, so the offset is re-gated below.
     */
    private val classicOffsetWindow = LaneOffsetWindow()
    @Volatile
    private var classicPrevOffset: Float? = null

    /** Guards the ML Kit detector so close() cannot dispose it mid-frame. */
    private val detectorLock = Any()

    /**
     * One lane sample per frame max: repeated identical emissions re-stamped
     * the alert gate with "now" and held a stale hazard open forever. The
     * sample therefore carries the frame's capture time.
     */

    init {
        // Only construct the runners here; loading maps the model and builds the
        // native interpreter, which must not happen during composition.
        appContext?.let { ctx ->
            try {
                ufldDetector = UfldLaneDetector(ctx)
            } catch (e: Exception) {
                e.printStackTrace()
            }
        }
    }

    private val modelLock = Any()

    /**
     * Dropped temporal state, for a source/mode switch (camera -> video and
     * back). Both detectors and the two offset windows hold the previous
     * source's geometry: [LaneDetector]'s priors and [UfldLaneDetector]'s
     * EMA, ego-width prior and offset median survive a mode change, so the
     * first frames of the new mode are blended with the old lane and the drift
     * gate sees a phantom offset.
     *
     * Thread-safety: called from the main thread on a source switch. This path
     * DOES hold detectorLock across a whole frame, so the reset must not also
     * take it — that would deadlock a switch against an in-flight analysis. The
     * guard lives on the state instead: LaneDetector.reset/detectLanesFromYUV
     * and LaneOffsetWindow.reset/add synchronize on their own monitors, and
     * UfldLaneDetector is @Synchronized end to end.
     *
     * The vehicle flows are cleared under the VehicleTracker monitor — the
     * same monitor that serializes "check token, then publish" on the
     * callback threads — so a success/failure callback dispatched before the
     * reset can neither repopulate the track nor resurrect a stale sample,
     * while a post-reset frame publishes normally. The tracker only holds
     * its monitor for short arithmetic, so this never stalls the main thread.
     * Frames that started before the reset are dropped at publish time by
     * the generation check in analyzeFrameLocked (a reset can only land
     * between frames here, since this path holds detectorLock throughout,
     * but the check also covers a reset racing the post-frame callback).
     */
    fun resetDetectionState() {
        laneDetector.reset()
        classicOffsetWindow.reset()
        classicPrevOffset = null
        ufldDetector?.reset()
        synchronized(vehicleTracker) {
            vehicleTracker.reset()
            _laneInfo.value = null
            _vehicleDistance.value = null
        }
    }

    private fun ensureUfldLoaded(): UfldLaneDetector? {
        ufldDetector?.takeIf { it.isLoaded() }?.let {
            it.updateHoodFraction(hoodFraction)
            return it
        }
        synchronized(modelLock) {
            ufldDetector?.takeIf { it.isLoaded() }?.let {
                it.updateHoodFraction(hoodFraction)
                return it
            }
            // Retry with cooldown instead of a one-shot flag: a model
            // downloaded later (or a transient load failure) previously
            // needed a full process restart to take effect.
            val now = SystemClock.elapsedRealtime()
            if (now - ufldRetryAtMs < UFLD_RETRY_COOLDOWN_MS) return null
            ufldRetryAtMs = now
            try {
                ufldDetector?.loadModel()
            } catch (e: Exception) {
                e.printStackTrace()
            }
        }
        return ufldDetector?.takeIf { it.isLoaded() }?.also {
            it.updateHoodFraction(hoodFraction)
        }
    }

    fun analyzeFrame(bitmap: Bitmap, height: Int) {
        if (closed) {
            bitmap.recycle()
            return
        }
        // The whole frame — lane inference included — is serialized with
        // close(): the lane/TFLite work runs off the ML Kit callback, so a
        // rotation disposing the interpreter mid-detect() would otherwise be a
        // native use-after-free. The bitmap is handed to ML Kit from inside the
        // same lock, so it stays alive across the hand-off.
        synchronized(detectorLock) {
            if (closed) {
                bitmap.recycle()
                return
            }
            analyzeFrameLocked(bitmap, height)
        }
    }

    private fun analyzeFrameLocked(bitmap: Bitmap, height: Int) {
        val currentTime = System.currentTimeMillis()
        // Generation of this frame: a source switch resetting the state
        // between frames (or racing the callback) makes this frame's
        // samples stale; they are dropped at publish/dispatch time below.
        val dispatchGeneration = vehicleTracker.generation
        if (SystemClock.elapsedRealtime() - lastProcessTime < processInterval) {
            bitmap.recycle()
            return
        }
        lastProcessTime = SystemClock.elapsedRealtime()

        // Ownership contract: this method owns `bitmap` after entry and must
        // recycle it on every synchronous exit. The async ML Kit path transfers
        // ownership to its onComplete listener.
        var handedToMlKit = false
        try {
            // UFLD first: direct lane points instead of histogram hunting. Falls
            // back to classic CV when no model is present or no ego pair is
            // found.
            //
            // ORDER MATTERS: classic CV (LaneDetector.detectLanes, ~50-60 ms)
            // must NOT run before UFLD on every frame. detectLanes() costs a
            // full BEV warp + histogram pass even when its result is discarded
            // — on the emulator that starved the UI thread and produced ANRs.
            // Run UFLD first; classic CV only as fallback when UFLD misses.
            val ufld = ensureUfldLoaded()
            var ufldResult: UfldLaneDetector.UfldResult? = null
            if (ufld != null) {
                try {
                    ufldResult = ufld.detect(bitmap)
                } catch (e: Exception) {
                    e.printStackTrace()
                    ufldResult = null
                }
            }
            val ufldOk = ufld != null && ufldResult != null &&
                (ufldResult.left != null || ufldResult.right != null)

            // Lazy classic-CV fallback: only computed when UFLD has no ego
            // pair. Held nullable so the log line and the fallback branch can
            // share one invocation per frame.
            var swResult: LaneDetector.LaneDetectionResult? = null
            fun sw(): LaneDetector.LaneDetectionResult {
                var r = swResult
                if (r == null) {
                    r = laneDetector.detectLanes(bitmap)
                    swResult = r
                }
                return r
            }

            val finalIsDriftingLeft: Boolean
            val finalIsDriftingRight: Boolean
            val finalConfidence: Float
            val finalCenterOffset: Float
            val finalLaneWidth: Float
            val leftMark: String
            val rightMark: String
            val leftCurve: com.roadguard.app.domain.model.LaneCurve
            val rightCurve: com.roadguard.app.domain.model.LaneCurve
            if (ufldOk) {
                // UFLD won: fit curves through its points, derive offset/width
                // from the fitted pair. Classic CV is skipped entirely.
                // Span-gated: stub curves (short y-range, e.g. curb) come
                // back invalid -> that side is not drawn and drops to the
                // classic fallback below instead of floating in the sky.
                val curves = ufldCurvesToDomain(ufldResult!!, bitmap.height)
                val leftOk = curves.first.valid
                val rightOk = curves.second.valid
                if (!leftOk && !rightOk) {
                    // Both stubs: treat as UFLD miss, run classic fallback.
                    val cv = sw()
                    val gate = classicGate(cv, bitmap.width)
                    finalIsDriftingLeft = gate.first
                    finalIsDriftingRight = gate.second
                    finalConfidence = cv.confidence
                    finalCenterOffset = gate.third
                    finalLaneWidth = cv.laneWidth
                    leftMark = if (cv.leftLane?.valid == true) "L" else "-"
                    rightMark = if (cv.rightLane?.valid == true) "R" else "-"
                    leftCurve = cv.leftLane?.let { l ->
                        com.roadguard.app.domain.model.LaneCurve(
                            a = l.polyA, b = l.polyB, c = l.polyC,
                            yStart = l.yStart, yEnd = l.yEnd, valid = l.valid
                        )
                    } ?: com.roadguard.app.domain.model.LaneCurve()
                    rightCurve = cv.rightLane?.let { l ->
                        com.roadguard.app.domain.model.LaneCurve(
                            a = l.polyA, b = l.polyB, c = l.polyC,
                            yStart = l.yStart, yEnd = l.yEnd, valid = l.valid
                        )
                    } ?: com.roadguard.app.domain.model.LaneCurve()
                } else {
                    // Mirrored/hold samples are guesses, not measurements (see
                    // the camera path): read the stale median instead of
                    // polluting it with a fabricated offset.
                    val ufldOff = if (ufldResult.offsetTrusted) {
                        ufld!!.smoothedOffset(ufldResult.offsetPx)
                    } else {
                        ufld!!.peekSmoothedOffset()
                    }
                    val historyLen = ufld.offsetHistorySize()
                    val laneWidthPx = ufld.measuredLaneWidthPx()
                    // Same gate as the camera path ([MlDetectionAnalyzer]): a
                    // stub side that the span gate rejected must not feed the
                    // offset helper and trigger a warning for a lane the
                    // overlay hides, and the mirror fallback is a guess.
                    finalIsDriftingLeft = LaneDriftGate.isDriftingLeft(
                        centerOffset = ufldOff,
                        frameWidth = bitmap.width,
                        sensitivity = laneSensitivity,
                        confidence = ufldResult.confidence,
                        leftCurveValid = leftOk,
                        rightCurveValid = rightOk,
                        historySize = historyLen,
                        laneWidth = laneWidthPx
                    )
                    finalIsDriftingRight = LaneDriftGate.isDriftingRight(
                        centerOffset = ufldOff,
                        frameWidth = bitmap.width,
                        sensitivity = laneSensitivity,
                        confidence = ufldResult.confidence,
                        leftCurveValid = leftOk,
                        rightCurveValid = rightOk,
                        historySize = historyLen,
                        laneWidth = laneWidthPx
                    )
                    finalConfidence = ufldResult.confidence
                    finalCenterOffset = ufldOff
                    finalLaneWidth = laneWidthPx.takeIf { it > 1f } ?: ufldLaneWidth(ufldResult)
                    leftMark = if (ufldResult.left != null && leftOk) "L" else "-"
                    rightMark = if (ufldResult.right != null && rightOk) "R" else "-"
                    leftCurve = curves.first
                    rightCurve = curves.second
                }
            } else {
                val cv = sw()
                val gate = classicGate(cv, bitmap.width)
                finalIsDriftingLeft = gate.first
                finalIsDriftingRight = gate.second
                finalConfidence = cv.confidence
                finalCenterOffset = gate.third
                finalLaneWidth = cv.laneWidth
                leftMark = if (cv.leftLane?.valid == true) "L" else "-"
                rightMark = if (cv.rightLane?.valid == true) "R" else "-"
                leftCurve = cv.leftLane?.let { l ->
                    com.roadguard.app.domain.model.LaneCurve(
                        a = l.polyA, b = l.polyB, c = l.polyC,
                        yStart = l.yStart, yEnd = l.yEnd, valid = l.valid
                    )
                } ?: com.roadguard.app.domain.model.LaneCurve()
                rightCurve = cv.rightLane?.let { l ->
                    com.roadguard.app.domain.model.LaneCurve(
                        a = l.polyA, b = l.polyB, c = l.polyC,
                        yStart = l.yStart, yEnd = l.yEnd, valid = l.valid
                    )
                } ?: com.roadguard.app.domain.model.LaneCurve()
            }
            // Log sw= lazily: evaluating it would run classic CV on every
            // frame even when UFLD won (defeating the lazy fallback above).
            // -1.00 marks "not computed" in the log.
            val swConf = if (swResult != null) sw()?.confidence ?: -1f else -1f
            android.util.Log.d("LaneTracking",
                "sw=%.2f cf=%.2f dL=%b dR=%b lanes=%s offset=%.1f width=%.0f".format(
                    swConf, finalConfidence,
                    finalIsDriftingLeft, finalIsDriftingRight,
                    leftMark + rightMark, finalCenterOffset, finalLaneWidth
                )
            )

            val ufldActive = ufldOk && ufldResult != null
            // imageWidth/Height for the overlay transform: UFLD path has no
            // classic result, so fall back to the raw frame size.
            val refW = swResult?.imageWidth ?: bitmap.width
            val refH = swResult?.imageHeight ?: bitmap.height
            val laneSample = LaneInfo(
                isDriftingLeft = finalIsDriftingLeft,
                isDriftingRight = finalIsDriftingRight,
                confidence = finalConfidence,
                centerOffset = finalCenterOffset,
                laneWidth = finalLaneWidth,
                // smoothLane() returns a stale extrapolation with valid=false for a
                // missed detection; reporting it as "visible" lied in the HUD.
                leftLaneVisible = if (ufldActive) leftMark == "L" else sw()?.leftLane?.valid == true,
                rightLaneVisible = if (ufldActive) rightMark == "R" else sw()?.rightLane?.valid == true,
                leftCurve = leftCurve,
                rightCurve = rightCurve,
                imageWidth = refW,
                imageHeight = refH,
                timestamp = currentTime
            )
            // timestamp = the FRAME's capture time, not the emission instant:
            // for a paused video the frame can be re-analysed seconds after it
            // was captured, and the alert gate expires samples by this value.
            // No same-millisecond guard: the 200 ms throttle already yields one
            // distinct stamp per processed frame.
            // A reset while this frame was in flight makes the sample stale:
            // drop it instead of resurrecting the old source's lane.
            synchronized(vehicleTracker) {
                if (vehicleTracker.generation == dispatchGeneration) {
                    _laneInfo.value = laneSample
                }
            }

            val inputImage = InputImage.fromBitmap(bitmap, 0)
            // Already inside detectorLock (see analyzeFrame); the re-entrant
            // monitor keeps the existing nesting harmless.
            synchronized(detectorLock) {
                // `return` here would skip the finally and leak the bitmap.
                // Atomically check-and-mint so a reset cannot land between
                // the generation gate and token creation.
                if (!closed) {
                    val token = vehicleTracker.newTokenIfGeneration(dispatchGeneration, currentTime)
                    if (token != null) {
                        detectVehicles(inputImage, bitmap, height, bitmap.width, token)
                        handedToMlKit = true
                    }
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        } finally {
            if (!handedToMlKit && !bitmap.isRecycled) bitmap.recycle()
        }
    }

    private fun detectVehicles(inputImage: InputImage, bitmapToRecycle: Bitmap, imageHeight: Int, imageWidth: Int, token: VehicleTracker.Token) {
        objectDetector.process(inputImage)
            .addOnSuccessListener { detectedObjects ->
                // Serialize with close() and other in-flight callbacks: frames
                // can overlap (throttle < ML Kit latency) and the tracking
                // state below is mutated from callback threads. Publication
                // also takes the tracker monitor, so resetDetectionState()
                // cannot interleave between the token check and the emit.
                synchronized(detectorLock) {
                    if (closed) return@addOnSuccessListener
                    processVehicleResult(detectedObjects, imageHeight, imageWidth, token)
                }
            }
            .addOnFailureListener {
                // A failure dispatched before a reset (or landing after a
                // newer frame) is ignored by the tracker: it must not wipe a
                // track the new source already built.
                synchronized(detectorLock) {
                    if (closed) return@addOnFailureListener
                    synchronized(vehicleTracker) {
                        if (vehicleTracker.isCurrent(token) && vehicleTracker.onFailure(token)) {
                            _vehicleDistance.value = null
                        }
                    }
                }
            }
            .addOnCompleteListener {
                try {
                    if (!bitmapToRecycle.isRecycled) bitmapToRecycle.recycle()
                } catch (e: Exception) {
                    e.printStackTrace()
                }
            }
    }

    private val vehiclePipeline = VehiclePipeline()

    private fun processVehicleResult(
        detectedObjects: List<com.google.mlkit.vision.objects.DetectedObject>,
        imageHeight: Int,
        imageWidth: Int,
        token: VehicleTracker.Token
    ) {
        // Delegates label- vs geometry-fallback to the JVM-tested VehiclePipeline.
        // The base ML Kit model never emits Vehicle/Car labels (only
        // fashion/food/home/plants/places), so geometry fallback is required.
        val detections = detectedObjects.map { obj ->
            VehiclePipeline.Detection(
                VehicleBox(obj.boundingBox.left, obj.boundingBox.top, obj.boundingBox.right, obj.boundingBox.bottom),
                obj.labels.map { VehiclePipeline.Label(it.text, it.confidence) }
            )
        }
        val candidate = vehiclePipeline.selectClosestVehicle(detections, imageHeight, imageWidth)
        // Select/estimate are pure; the token check, the tracking update and
        // the publication happen atomically under the tracker monitor, so a
        // reset cannot slip between them. All timing inside the tracker is
        // capture-to-capture (token.capturedAtMs), never callback time.
        synchronized(vehicleTracker) {
            if (closed || !vehicleTracker.isCurrent(token)) return
            val sample = if (candidate != null) {
                // The frame width decides the pixel focal length — see
                // VehiclePipeline.focalLengthPixels.
                val distance = vehiclePipeline.estimateDistance(candidate.boundingBox, imageHeight, imageWidth)
                vehicleTracker.onDetection(token, candidate.boundingBox, distance)
            } else {
                val outcome = vehicleTracker.onNoVehicle(token)
                if (outcome == VehicleTracker.NoVehicleResult.EXPIRED) {
                    _vehicleDistance.value = null
                }
                null
            }
            if (sample != null) {
                _vehicleDistance.value = VehicleDistance(
                    distanceMeters = sample.distanceMeters,
                    isTooClose = sample.distanceMeters < vehicleThreshold || sample.timeToCollision < 2.5f,
                    timeToCollision = sample.timeToCollision,
                    relativeSpeed = sample.relativeSpeed,
                    // The FRAME's capture time, not the ML Kit callback instant: the
                    // whole point of the timestamp is to expire detections whose
                    // frames stopped arriving (paused video / stalled pipeline), and
                    // a callback that lands late must not refresh that.
                    timestamp = sample.timestampMs
                )
            }
        }
    }


    // === UFLD helpers: points -> domain curves / offset / width ===
    // Mirror of MlDetectionAnalyzer: the video path consumes the same raw
    // polylines but owns its own copy (no shared base class yet).

    /**
     * Classic-CV fallback drift, on the same terms as the UFLD path.
     * See [MlDetectionAnalyzer] for why the fallback's own flags are not used.
     */
    private fun classicGate(
        cv: LaneDetector.LaneDetectionResult,
        frameWidth: Int
    ): Triple<Boolean, Boolean, Float> {
        val smoothed = classicOffsetWindow.add(cv.centerOffset)
        val historyLen = classicOffsetWindow.size
        val leftOk = cv.leftLane?.valid == true
        val rightOk = cv.rightLane?.valid == true
        val implausible = classicPrevOffset?.let { prev ->
            LaneDriftGate.isImplausibleStep(prev, smoothed, cv.laneWidth)
        } ?: false
        classicPrevOffset = smoothed
        if (implausible) return Triple(false, false, smoothed)
        val left = LaneDriftGate.isDriftingLeft(
            centerOffset = smoothed,
            frameWidth = frameWidth,
            sensitivity = laneSensitivity,
            confidence = cv.confidence,
            leftCurveValid = leftOk,
            rightCurveValid = rightOk,
            historySize = historyLen,
            laneWidth = cv.laneWidth
        )
        val right = LaneDriftGate.isDriftingRight(
            centerOffset = smoothed,
            frameWidth = frameWidth,
            sensitivity = laneSensitivity,
            confidence = cv.confidence,
            leftCurveValid = leftOk,
            rightCurveValid = rightOk,
            historySize = historyLen,
            laneWidth = cv.laneWidth
        )
        return Triple(left, right, smoothed)
    }

    private fun ufldPointsToCurve(
        pts: UfldLaneDetector.LanePoints?,
        imgH: Int = 0
    ): com.roadguard.app.domain.model.LaneCurve =
        LaneGeometry.curveOf(pts, imgH, hoodFraction)

    private fun ufldCurvesToDomain(
        res: UfldLaneDetector.UfldResult,
        imgH: Int = 0
    ): Pair<com.roadguard.app.domain.model.LaneCurve, com.roadguard.app.domain.model.LaneCurve> {
        return Pair(ufldPointsToCurve(res.left, imgH), ufldPointsToCurve(res.right, imgH))
    }

    private fun ufldLaneCenterX(pts: UfldLaneDetector.LanePoints?): Float? {
        if (pts == null || pts.size == 0) return null
        var maxY = Float.NEGATIVE_INFINITY
        var xAtMaxY = 0f
        for (i in 0 until pts.size) {
            if (pts.y[i] > maxY) {
                maxY = pts.y[i]
                xAtMaxY = pts.x[i]
            }
        }
        return xAtMaxY
    }

    private fun ufldLaneWidth(res: UfldLaneDetector.UfldResult): Float {
        val lx = ufldLaneCenterX(res.left) ?: return 0f
        val rx = ufldLaneCenterX(res.right) ?: return 0f
        return (rx - lx).coerceIn(80f, 500f)
    }

    fun close() {
        closed = true
        // serialize with a frame that is still being processed
        synchronized(detectorLock) {
            try {
                objectDetector.close()
            } catch (e: Exception) {
                e.printStackTrace()
            }
            try {
                ufldDetector?.close()
            } catch (e: Exception) {
                e.printStackTrace()
            }
        }
    }
    
}
