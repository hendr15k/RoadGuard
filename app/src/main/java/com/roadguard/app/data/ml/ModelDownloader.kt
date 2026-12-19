package com.roadguard.app.data.ml

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

class ModelDownloader(private val context: Context) {

    companion object {
        const val MODEL_DIR = "roadguard_models"
        const val CURRENT_MODEL_FILE = "ufld_tusimple_float16.tflite"

        /**
         * True only when the whole announced body arrived and was written.
         * A stream can EOF before Content-Length without throwing.
         */
        fun isCompleteDownload(contentLength: Long, totalBytes: Long, fileBytes: Long): Boolean {
            if (contentLength >= 0L && totalBytes != contentLength) return false
            return totalBytes > 0L && fileBytes == totalBytes
        }

        // Only source left: UFLD updates without reinstall. The model ships
        // bundled in assets since the model swap; this is the update channel.
        // (DeepLab/MobileNet entries removed with the old model.)
        val modelSources = listOf(
            ModelSource(
                name = "UFLD TuSimple Lane Detection (primary)",
                url = "https://github.com/hendr15k/RoadGuard/releases/download/v1.0.50-models/ufld_tusimple_float16.tflite",
                description = "Ultra-Fast-Lane-Detection, 800x288, up to 4 lanes — primary lane source"
            )
        )
    }

    data class ModelSource(
        val name: String,
        val url: String,
        val description: String
    )

    suspend fun downloadModel(modelUrl: String, fileName: String = CURRENT_MODEL_FILE): Boolean {
        return withContext(Dispatchers.IO) {
            var success = false
            var tempFileRef: File? = null
            val connection = try {
                val url = URL(modelUrl)
                url.openConnection() as HttpURLConnection
            } catch (e: Exception) {
                e.printStackTrace()
                return@withContext false
            }

            try {
                // Prevent path traversal if a caller ever supplies a remote or
                // user-controlled filename. Models are always confined to MODEL_DIR.
                val safeFileName = File(fileName).name
                if (safeFileName.isBlank() || safeFileName == "." || safeFileName == "..") {
                    return@withContext false
                }
                val modelDir = File(context.filesDir, MODEL_DIR)
                if (!modelDir.exists() && !modelDir.mkdirs()) return@withContext false

                val modelFile = File(modelDir, safeFileName)
                // Unique temp file so a retry or a concurrent download cannot
                // delete/clobber another download's in-progress file.
                val tempFile = File.createTempFile("$safeFileName.", ".tmp", modelDir)
                tempFileRef = tempFile

                connection.connectTimeout = 30000
                connection.readTimeout = 30000
                connection.connect()

                if (connection.responseCode != HttpURLConnection.HTTP_OK) {
                    return@withContext false
                }

                val contentLength = connection.contentLengthLong
                val maxSize = 150L * 1024L * 1024L
                if (contentLength > maxSize) {
                    android.util.Log.e("ModelDownloader", "Model too large: $contentLength bytes (max $maxSize)")
                    return@withContext false
                }

                var totalBytes = 0L
                connection.inputStream.use { input ->
                    FileOutputStream(tempFile).use { output ->
                        val buffer = ByteArray(8192)
                        var bytesRead: Int
                        while (input.read(buffer).also { bytesRead = it } != -1) {
                            totalBytes += bytesRead
                            if (totalBytes > maxSize) {
                                android.util.Log.e("ModelDownloader", "Download exceeded max size during transfer")
                                return@withContext false
                            }
                            output.write(buffer, 0, bytesRead)
                        }
                        output.flush()
                    }
                }

                if (tempFile.length() <= 0L) return@withContext false
                // A connection closed early can end the stream without an
                // IOException; accepting that as a complete model replaced the
                // working file and deleted its backup.
                if (!isCompleteDownload(contentLength, totalBytes, tempFile.length())) {
                    android.util.Log.e(
                        "ModelDownloader",
                        "Incomplete download: got $totalBytes of $contentLength bytes, file=${tempFile.length()}"
                    )
                    return@withContext false
                }

                // Move the current model aside instead of deleting it, so a failed
                // rename cannot leave the app with no model at all.
                val backup = File(modelDir, "$safeFileName.bak")
                if (modelFile.exists()) {
                    backup.delete()
                    if (!modelFile.renameTo(backup)) {
                        android.util.Log.e("ModelDownloader", "Failed to move existing model aside")
                        return@withContext false
                    }
                }
                if (!tempFile.renameTo(modelFile)) {
                    android.util.Log.e("ModelDownloader", "Failed to rename temp file to model file")
                    if (backup.exists()) backup.renameTo(modelFile)
                    return@withContext false
                }
                backup.delete()
                success = true
                true
            } catch (e: Exception) {
                e.printStackTrace()
                false
            } finally {
                if (!success) {
                    try {
                        tempFileRef?.delete()
                    } catch (e: Exception) {
                        e.printStackTrace()
                    }
                }
                connection.disconnect()
            }
        }
    }

    suspend fun downloadAllModels(): Map<String, Boolean> {
        val results = mutableMapOf<String, Boolean>()
        for (source in modelSources) {
            val fileNameForSource = source.url.substringAfterLast("/").substringBefore("?")
                .ifBlank { "${source.name.hashCode()}.tflite" }
            val success = downloadModel(source.url, fileNameForSource)
            results[source.name] = success
        }
        return results
    }

    fun getModelFile(fileName: String = CURRENT_MODEL_FILE): File {
        return File(File(context.filesDir, MODEL_DIR), fileName)
    }

    fun hasModel(fileName: String = CURRENT_MODEL_FILE): Boolean {
        return getModelFile(fileName).exists()
    }

    fun getModelPath(fileName: String = CURRENT_MODEL_FILE): String {
        return getModelFile(fileName).absolutePath
    }
}
