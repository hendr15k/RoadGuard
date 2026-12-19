package com.roadguard.app.data.update

import android.content.Context
import android.content.SharedPreferences
import android.util.Log
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import javax.inject.Inject
import javax.inject.Singleton

@Singleton
class UpdateChecker @Inject constructor(
    @ApplicationContext context: Context
) {

    companion object {
        private const val TAG = "UpdateChecker"
        private const val PREFS_NAME = "update_prefs"
        private const val KEY_LAST_SEEN_VERSION = "last_seen_version"
        private const val KEY_UPDATE_DISMISSED = "update_dismissed"
    }

    private val prefs: SharedPreferences = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val apiService = GitHubApiService(context)

    private val _updateState = MutableStateFlow<UpdateState>(UpdateState.Idle)
    val updateState: StateFlow<UpdateState> = _updateState.asStateFlow()

    private val _currentVersion = MutableStateFlow(getCurrentAppVersion(context))
    val currentVersion: StateFlow<String> = _currentVersion.asStateFlow()

    private fun getCurrentAppVersion(context: Context): String {
        return try {
            val packageInfo = context.packageManager.getPackageInfo(context.packageName, 0)
            packageInfo.versionName ?: "1.0"
        } catch (e: Exception) {
            "1.0"
        }
    }

    suspend fun checkForUpdates() {
        _updateState.value = UpdateState.Checking

        apiService.getLatestRelease().fold(
            onSuccess = { release ->
                // Defensive: getLatestRelease already validates, but never
                // let a malformed release reach the comparison or the banner.
                val validationError = release.validationError()
                if (validationError != null) {
                    Log.e(TAG, "Rejecting latest release: $validationError")
                    _updateState.value = UpdateState.Error(validationError)
                    return@fold
                }
                val tagName = release.tagName.orEmpty()
                val downloadUrl = release.htmlUrl.orEmpty()

                Log.d(TAG, "Latest release: $tagName")

                val currentVersionName = _currentVersion.value
                val isNewer = isVersionNewer(tagName, currentVersionName)

                Log.d(TAG, "Comparing versions: release=$tagName vs current=$currentVersionName, isNewer=$isNewer")

                val lastSeenVersion = prefs.getString(KEY_LAST_SEEN_VERSION, null)
                val wasPreviouslySeen = lastSeenVersion == tagName
                val isDismissed = prefs.getBoolean("${KEY_UPDATE_DISMISSED}_$tagName", false)

                val info = UpdateInfo(
                    tagName = tagName,
                    versionName = release.name.orEmpty().ifEmpty { tagName },
                    releaseNotes = release.body ?: "New version available",
                    downloadUrl = downloadUrl,
                    isNewer = true
                )

                if (isNewer && !wasPreviouslySeen) {
                    Log.d(TAG, "New update available: $tagName")
                    prefs.edit().putString(KEY_LAST_SEEN_VERSION, tagName).apply()
                    _updateState.value = UpdateState.UpdateAvailable(info)
                } else if (isNewer && wasPreviouslySeen && !isDismissed) {
                    Log.d(TAG, "Previously seen update still available: $tagName")
                    _updateState.value = UpdateState.UpdateAvailable(info)
                } else if (isDismissed) {
                    Log.d(TAG, "Update $tagName was dismissed by user")
                    _updateState.value = UpdateState.UpToDate
                } else {
                    Log.d(TAG, "App is up to date")
                    _updateState.value = UpdateState.UpToDate
                }
            },
            onFailure = { error ->
                Log.e(TAG, "Failed to check for updates", error)
                _updateState.value = UpdateState.Error(error.message ?: "Unknown error")
            }
        )
    }

    fun dismissUpdate() {
        val currentState = _updateState.value
        if (currentState is UpdateState.UpdateAvailable) {
            prefs.edit()
                .putBoolean("${KEY_UPDATE_DISMISSED}_${currentState.updateInfo.tagName}", true)
                .apply()
            _updateState.value = UpdateState.UpToDate
        }
    }

    fun resetDismissed() {
        val currentState = _updateState.value
        // Ein Editor für alle Removes (vorher: N Editor-Instanzen,
        // N apply()-Calls in einer forEach-Loop → N Disk-IO-Operationen).
        val editor = prefs.edit()
        if (currentState is UpdateState.UpdateAvailable) {
            editor.remove("${KEY_UPDATE_DISMISSED}_${currentState.updateInfo.tagName}")
        } else {
            prefs.all.keys
                .filter { it.startsWith(KEY_UPDATE_DISMISSED) }
                .forEach { key -> editor.remove(key) }
        }
        editor.apply()
        _updateState.value = UpdateState.Idle
    }
}

sealed class UpdateState {
    data object Idle : UpdateState()
    data object Checking : UpdateState()
    data object UpToDate : UpdateState()
    data class UpdateAvailable(val updateInfo: UpdateInfo) : UpdateState()
    data class Error(val message: String) : UpdateState()
}
