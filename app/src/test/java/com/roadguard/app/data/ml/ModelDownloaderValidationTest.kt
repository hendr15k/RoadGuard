package com.roadguard.app.data.ml

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelDownloaderValidationTest {

    @Test
    fun completeDownloadMatchesAnnouncedLengthAndReadCount() {
        assertTrue(ModelDownloader.isCompleteDownload(122_463_920L, 122_463_920L, 122_463_920L))
    }

    @Test
    fun truncatedDownloadIsRejected() {
        assertFalse(
            "EOF before Content-Length must not replace the working model",
            ModelDownloader.isCompleteDownload(122_463_920L, 100_000_000L, 100_000_000L)
        )
    }

    @Test
    fun missingContentLengthAllowsPositiveConsistentFile() {
        assertTrue(ModelDownloader.isCompleteDownload(-1L, 50L, 50L))
        assertFalse(ModelDownloader.isCompleteDownload(-1L, 50L, 49L))
        assertFalse(ModelDownloader.isCompleteDownload(-1L, 0L, 0L))
    }
}
