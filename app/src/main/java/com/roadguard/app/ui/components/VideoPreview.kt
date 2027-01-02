package com.roadguard.app.ui.components

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.SystemClock
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.media3.common.MediaItem
import androidx.media3.common.Player
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.ui.PlayerView
import com.roadguard.app.data.ml.VideoMlAnalyzer
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext

/**
 * Preview + frame feed for the ML analyzer.
 *
 * Concurrency structure: the frame loop runs in a [LaunchedEffect] keyed on
 * (exoPlayer, videoAnalyzer, videoUri). That single binding is the lifecycle
 * contract — when the player is released (URI change), the analyzer instance
 * is swapped, or the composable leaves the tree, Compose cancels the effect
 * first and only then disposes the player, so the loop can never touch a
 * released player, submit to a replaced analyzer, or outlive the composition.
 * Pause is handled inside the loop (each iteration re-reads `isPlaying` on
 * the main thread), not by starting/stopping a detached job from a listener.
 */
@Composable
fun VideoPreview(
    videoUri: Uri,
    modifier: Modifier = Modifier,
    videoAnalyzer: VideoMlAnalyzer? = null
) {
    val context = LocalContext.current
    var isPlaying by remember { mutableStateOf(true) }
    var frameExtractionDegraded by remember { mutableStateOf(false) }

    val exoPlayer = remember(videoUri) {
        ExoPlayer.Builder(context).build().apply {
            setMediaItem(MediaItem.fromUri(videoUri))
            repeatMode = Player.REPEAT_MODE_ALL
            prepare()
            playWhenReady = true
        }
    }

    DisposableEffect(exoPlayer) {
        val listener = object : Player.Listener {
            override fun onIsPlayingChanged(playing: Boolean) {
                isPlaying = playing
            }
        }
        exoPlayer.addListener(listener)
        if (exoPlayer.isPlaying) isPlaying = true

        // Disposal order is guaranteed by Compose: the LaunchedEffect below —
        // declared after this DisposableEffect — is torn down (and its job
        // cancelled) before this onDispose runs, so the frame loop never
        // reads the player after release(). This block only owns the player.
        onDispose {
            try {
                exoPlayer.removeListener(listener)
            } catch (_: Exception) {
            }
            try {
                exoPlayer.release()
            } catch (_: Exception) {
            }
        }
    }

    LaunchedEffect(exoPlayer, videoAnalyzer, videoUri) {
        val analyzer = videoAnalyzer
        if (analyzer != null) {
            try {
                // Frame extraction/decoding and bitmap scaling are blocking:
                // keep them off the composition (Main) dispatcher. Only the
                // player snapshot and the UI status callback hop to Main.
                withContext(Dispatchers.Default) {
                    runFrameProcessingLoop(context, exoPlayer, analyzer) { degraded ->
                        frameExtractionDegraded = degraded
                    }
                }
            } finally {
                frameExtractionDegraded = false
            }
        }
    }

    Box(modifier = modifier) {
        AndroidView(
            factory = { ctx ->
                PlayerView(ctx).apply {
                    player = exoPlayer
                    useController = false
                }
            },
            modifier = Modifier.fillMaxSize()
        )

        if (frameExtractionDegraded) {
            Text(
                text = "Frame extraction retrying…",
                color = Color.White,
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .padding(top = 16.dp)
                    .background(Color.Black.copy(alpha = 0.55f), shape = RoundedCornerShape(12.dp))
                    .padding(horizontal = 10.dp, vertical = 4.dp)
            )
        }

        IconButton(
            onClick = {
                if (isPlaying) {
                    exoPlayer.pause()
                } else {
                    exoPlayer.play()
                }
            },
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(16.dp)
                .background(Color.Black.copy(alpha = 0.5f), shape = CircleShape)
        ) {
            Icon(
                imageVector = if (isPlaying) Icons.Default.Pause else Icons.Default.PlayArrow,
                contentDescription = if (isPlaying) "Pause" else "Play",
                tint = Color.White
            )
        }
    }
}

/**
 * The frame loop. Bound to the surrounding coroutine scope: cancellation
 * (pause of the binding, disposal, player/analyzer/URI change) stops it at the
 * next suspension point and the `finally` releases the retriever. Extraction
 * failures no longer end the loop — [FrameRecoveryTracker] schedules a bounded
 * backoff retry and periodically rebuilds the retriever.
 *
 * The retriever is touched only from this loop, so switching it needs no
 * synchronization beyond the loop itself.
 */
private suspend fun runFrameProcessingLoop(
    context: Context,
    exoPlayer: ExoPlayer,
    videoAnalyzer: VideoMlAnalyzer,
    onDegradedChanged: (Boolean) -> Unit
) {
    var retriever = MediaMetadataRetriever()
    var retrieverInitialized = false
    val tracker = FrameRecoveryTracker()
    var lastProcessedPosition = -1L
    var lastFrameTime = 0L
    try {
        while (currentCoroutineContext().isActive) {
            // ExoPlayer::isPlaying goes through verifyApplicationThread() and
            // throws (not "returns false") once the player has been released
            // — every read below is therefore guarded. `Player.isCommandAvailable`
            // is the supported way to detect a released instance: after
            // release() only COMMAND_RELEASE stays available, so the loop
            // leaves instead of running detached for the rest of the process,
            // holding its MediaMetadataRetriever and hitting a dead player
            // every 300 ms.
            val snapshot = try {
                withContext(Dispatchers.Main) {
                    if (!exoPlayer.isCommandAvailable(Player.COMMAND_RELEASE)) {
                        return@withContext null
                    }
                    Triple(
                        exoPlayer.currentPosition,
                        runCatching { exoPlayer.isPlaying }.getOrDefault(false),
                        exoPlayer.currentMediaItem?.localConfiguration?.uri
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                null
            }
            if (snapshot == null) break
            val (currentPos, isPlayingNow, currentUri) = snapshot

            var pendingRetryDelayMs: Long? = null
            if (isPlayingNow) {
                if (!retrieverInitialized) {
                    try {
                        if (currentUri != null) {
                            retriever.setDataSource(context, currentUri)
                            retrieverInitialized = true
                        }
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        android.util.Log.e("VideoPreview", "Failed to init retriever", e)
                        val outcome = tracker.onFailure()
                        withContext(Dispatchers.Main) { onDegradedChanged(outcome.degraded) }
                        if (outcome.reinitializeRetriever) {
                            retriever = rebuildRetriever(retriever)
                            retrieverInitialized = false
                        }
                        pendingRetryDelayMs = outcome.retryDelayMs
                    }
                }

                if (pendingRetryDelayMs == null && retrieverInitialized) {
                    val currentTime = SystemClock.elapsedRealtime()
                    if (currentPos != lastProcessedPosition && currentTime - lastFrameTime > 300L) {
                        lastProcessedPosition = currentPos
                        lastFrameTime = currentTime
                        val handedOff = try {
                            extractAndSubmitFrame(retriever, currentPos, videoAnalyzer)
                        } catch (e: CancellationException) {
                            throw e
                        } catch (e: Exception) {
                            android.util.Log.e("VideoPreview", "Frame extraction failed", e)
                            false
                        }
                        if (handedOff) {
                            tracker.onSuccess()
                            withContext(Dispatchers.Main) { onDegradedChanged(false) }
                        } else {
                            val outcome = tracker.onFailure()
                            withContext(Dispatchers.Main) { onDegradedChanged(outcome.degraded) }
                            if (outcome.reinitializeRetriever) {
                                retriever = rebuildRetriever(retriever)
                                retrieverInitialized = false
                            }
                            pendingRetryDelayMs = outcome.retryDelayMs
                        }
                    }
                }
            }

            // delay() is both the pacing and the cancellation point: a plain
            // `while (true)` (or a loop over a Flow super-collector, where
            // cancellation is not observed until `collect` returns) would
            // keep running after the composable was disposed. On failure the
            // tracker's capped backoff replaces the normal poll interval, so
            // a permanently broken source is retried at most every
            // FRAME_RETRY_MAX_DELAY_MS instead of in a tight loop.
            delay(pendingRetryDelayMs ?: 300L)
        }
    } finally {
        try {
            retriever.release()
        } catch (e: Exception) {
            android.util.Log.e("VideoPreview", "Failed to release retriever", e)
        }
    }
}

/** Releases [old] and returns a fresh, uninitialized retriever. */
private fun rebuildRetriever(old: MediaMetadataRetriever): MediaMetadataRetriever {
    try {
        old.release()
    } catch (e: Exception) {
        android.util.Log.e("VideoPreview", "Failed to release retriever", e)
    }
    return MediaMetadataRetriever()
}

/**
 * Extracts one frame, brings it to the analysis geometry and hands it to
 * [videoAnalyzer]. Returns whether a frame was actually submitted (ownership of
 * the bitmap transfers to the analyzer, which recycles it).
 */
private suspend fun extractAndSubmitFrame(
    retriever: MediaMetadataRetriever,
    positionMs: Long,
    videoAnalyzer: VideoMlAnalyzer
): Boolean {
    val bitmap = retriever.getFrameAtTime(
        positionMs * 1000,
        MediaMetadataRetriever.OPTION_CLOSEST_SYNC
    ) ?: return false

    // === Bitmap-Lifecycle fix ===
    // createScaledBitmap gibt das Original zurück
    // wenn die Maße passen — wir dürfen NICHT das
    // Original recyclen, weil ExoPlayer es noch
    // referenziert.
    //
    // ASPECT: Der Frame muss seitenrichtig auf
    // 640x360 gebracht werden — NICHT verzerrt.
    // Das alte createScaledBitmap(640,360) hat ein
    // 480x640-Portrait-Posterframe (oder jedes
    // andere Seitenverhältnis) auf Landscape
    // gequetscht: alle Kurven/Offsets danach waren
    // systematisch falsch (VM: Overlay im Himmel).
    // Wir croppen center auf 16:9 und skalieren
    // dann — gleiche Geometrie wie der Player.
    val srcW = bitmap.width
    val srcH = bitmap.height
    val targetW = 640
    val targetH = 360
    val targetAspect = targetW.toFloat() / targetH
    val srcAspect = srcW.toFloat() / srcH.coerceAtLeast(1)
    val cropped: android.graphics.Bitmap
    if (kotlin.math.abs(srcAspect - targetAspect) < 0.02f) {
        cropped = bitmap
    } else if (srcAspect > targetAspect) {
        // Zu breit: Seiten croppen.
        val cropW = (srcH * targetAspect).toInt().coerceIn(1, srcW)
        val x0 = ((srcW - cropW) / 2).coerceAtLeast(0)
        cropped = android.graphics.Bitmap.createBitmap(bitmap, x0, 0, cropW, srcH)
        if (cropped !== bitmap) bitmap.recycle()
    } else {
        // Zu hoch (Portrait-Posterframe): oben/unten croppen.
        val cropH = (srcW / targetAspect).toInt().coerceIn(1, srcH)
        val y0 = ((srcH - cropH) / 2).coerceAtLeast(0)
        cropped = android.graphics.Bitmap.createBitmap(bitmap, 0, y0, srcW, cropH)
        if (cropped !== bitmap) bitmap.recycle()
    }
    val scaledBitmap = if (cropped.width != targetW || cropped.height != targetH) {
        android.graphics.Bitmap.createScaledBitmap(cropped, targetW, targetH, true)
    } else {
        cropped
    }
    if (scaledBitmap !== cropped) cropped.recycle()

    val argbBitmap = scaledBitmap.copy(Bitmap.Config.ARGB_8888, false)
    scaledBitmap.recycle()
    if (argbBitmap == null) return false

    // Ownership is transferred to VideoMlAnalyzer.
    // ML Kit reads InputImage asynchronously, so recycling
    // here is a use-after-recycle on many devices. The analyzer
    // releases it in its onComplete listener (or on any early exit).
    try {
        // A binding change (player/analyzer/URI) or disposal cancels this
        // coroutine; never hand a frame to an analyzer the caller has already
        // replaced or closed.
        currentCoroutineContext().ensureActive()
        videoAnalyzer.analyzeFrame(argbBitmap, argbBitmap.height)
    } catch (e: CancellationException) {
        if (!argbBitmap.isRecycled) argbBitmap.recycle()
        throw e
    } catch (t: Throwable) {
        // The hand-off failed before the analyzer took ownership — release the
        // frame here, otherwise every failed hand-off leaks a 640x360 ARGB
        // bitmap and the loop keeps producing them.
        if (!argbBitmap.isRecycled) argbBitmap.recycle()
        throw t
    }
    return true
}
