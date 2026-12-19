package com.roadguard.app.ui.components

/**
 * Recovery policy for VideoPreview's frame-extraction loop.
 *
 * The loop used to `break` after five consecutive failures, which ended the
 * coroutine for the rest of the video's lifetime (the Job reference stayed
 * non-null, so the play listener's `job == null` guard never restarted it).
 * Recovery is now unbounded in attempts but bounded in pace: exponential,
 * capped, cancellable backoff, a fresh [android.media.MediaMetadataRetriever]
 * whenever a streak persists, and [FrameRecoveryTracker.isDegraded] so the UI
 * can show a discreet status instead of silently analysing nothing.
 *
 * Pure JVM (no Android types) so the policy is unit-testable without a device.
 */

/** First retry wait after a failed extraction. */
const val FRAME_RETRY_BASE_DELAY_MS = 300L

/** Hard cap for the retry wait — a retry must never stall detection for long. */
const val FRAME_RETRY_MAX_DELAY_MS = 5_000L

/** Failures in a row from which the loop counts as degraded (UI status). */
const val FRAME_DEGRADED_AFTER_FAILURES = 3

/**
 * Every Nth consecutive failure rebuilds the retriever from scratch. A
 * retriever that failed `setDataSource` or hit a corrupt stream can stay
 * broken for its whole lifetime; only a new instance recovers from that.
 */
const val FRAME_REINITIALIZE_EVERY_FAILURES = 3

/** Exponential backoff for [consecutiveFailures] (1-based), capped. */
fun frameRetryBackoffMs(consecutiveFailures: Int): Long {
    if (consecutiveFailures <= 1) return FRAME_RETRY_BASE_DELAY_MS
    var delayMs = FRAME_RETRY_BASE_DELAY_MS
    repeat(consecutiveFailures - 1) {
        delayMs = (delayMs * 2).coerceAtMost(FRAME_RETRY_MAX_DELAY_MS)
    }
    return delayMs
}

/** What the frame loop should do after one failed extraction attempt. */
data class FrameFailureOutcome(
    /** Wait (cancellably) this long before the next attempt. */
    val retryDelayMs: Long,
    /** Release + recreate the retriever before the next attempt. */
    val reinitializeRetriever: Boolean,
    /** The streak is prolonged — surface the degraded status in the UI. */
    val degraded: Boolean
)

/**
 * Streak bookkeeping for one (player, analyzer, URI) binding. A new binding
 * gets a new tracker, so a source/URI/player change can never inherit a stale
 * streak, backoff or degraded flag from the previous video.
 */
class FrameRecoveryTracker {
    var consecutiveFailures: Int = 0
        private set

    var isDegraded: Boolean = false
        private set

    fun onSuccess() {
        consecutiveFailures = 0
        isDegraded = false
    }

    fun onFailure(): FrameFailureOutcome {
        consecutiveFailures += 1
        isDegraded = consecutiveFailures >= FRAME_DEGRADED_AFTER_FAILURES
        return FrameFailureOutcome(
            retryDelayMs = frameRetryBackoffMs(consecutiveFailures),
            reinitializeRetriever = consecutiveFailures % FRAME_REINITIALIZE_EVERY_FAILURES == 0,
            degraded = isDegraded
        )
    }
}
