package com.roadguard.app.ui.screens

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.roadguard.app.domain.model.AlertPolicy
import com.roadguard.app.domain.model.AlertSignal
import com.roadguard.app.domain.model.AlertState
import com.roadguard.app.domain.model.AppSettings
import com.roadguard.app.domain.model.DriveSession
import com.roadguard.app.domain.model.DriveSessionStats
import com.roadguard.app.domain.model.AlertLogEntry
import com.roadguard.app.domain.model.DriveLog
import com.roadguard.app.domain.model.LaneInfo
import com.roadguard.app.domain.model.VehicleDistance
import com.roadguard.app.domain.model.WarningType
import com.roadguard.app.data.repository.DriveArchiver
import com.roadguard.app.domain.usecase.GetSettingsUseCase
import com.roadguard.app.domain.usecase.UpdateSettingsUseCase
import dagger.hilt.android.lifecycle.HiltViewModel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import javax.inject.Inject

@HiltViewModel
class MainViewModel @Inject constructor(
    private val getSettingsUseCase: GetSettingsUseCase,
    private val updateSettingsUseCase: UpdateSettingsUseCase,
    private val driveArchiver: DriveArchiver
) : ViewModel() {

    val settings: StateFlow<AppSettings> = getSettingsUseCase()

    /** Completed drives, newest first, persisted across app restarts. */
    val driveLog: StateFlow<DriveLog> = driveArchiver.driveLog

    private val _laneInfo = MutableStateFlow<LaneInfo?>(null)
    val laneInfo: StateFlow<LaneInfo?> = _laneInfo.asStateFlow()

    private val _vehicleDistance = MutableStateFlow<VehicleDistance?>(null)
    val vehicleDistance: StateFlow<VehicleDistance?> = _vehicleDistance.asStateFlow()

    private val policy = AlertPolicy()
    private val session = DriveSession()
    private val _alertState = MutableStateFlow<AlertState>(AlertState.Idle)
    val alertState: StateFlow<AlertState> = _alertState.asStateFlow()

    private val _sessionStats = MutableStateFlow(DriveSessionStats())
    val sessionStats: StateFlow<DriveSessionStats> = _sessionStats.asStateFlow()

    private val _alertHistory = MutableStateFlow<List<AlertLogEntry>>(emptyList())
    val alertHistory: StateFlow<List<AlertLogEntry>> = _alertHistory.asStateFlow()

    init {
        session.start(System.currentTimeMillis())
        _sessionStats.value = session.stats(System.currentTimeMillis())
        // Evaluate even when no new sample arrives: a stalled pipeline would
        // otherwise never advance the gate and leave an ACTIVE warning frozen.
        viewModelScope.launch {
            while (isActive) {
                delay(RE_EVALUATE_INTERVAL_MS)
                reevaluate(currentSettings = settings.value, nowMs = System.currentTimeMillis())
            }
        }
    }

    private companion object {
        const val RE_EVALUATE_INTERVAL_MS = 500L
    }

    /**
     * Ends the current drive and files it in the persistent history.
     * The in-memory session resets only when a record was actually
     * stored: a sub-second clean opening is dropped (noise), so the
     * running drive continues instead of being replaced by a new
     * empty one.
     */
    fun finishAndArchiveDrive() {
        val nowMs = System.currentTimeMillis()
        val archived = driveArchiver.archiveNow(session.stats(nowMs), endedAtMs = nowMs)
        if (archived) resetSession()
    }

    fun clearDriveHistory() {
        driveArchiver.clearHistory()
    }

    fun resetSession() {
        val nowMs = System.currentTimeMillis()
        session.reset(nowMs)
        _sessionStats.value = session.stats(nowMs)
        _alertHistory.value = session.log()
        policy.reset()
        _alertState.value = AlertState.Idle
        _activeWarning.value = null
    }

    /** One-shot vibration/sound event emitted exactly when the gate fires. */
    private val _alertSignal = MutableStateFlow<AlertSignal?>(null)
    val alertSignal: StateFlow<AlertSignal?> = _alertSignal.asStateFlow()

    /** Kept for the Composables' StatusBar/WarningOverlay — derived from alertState. */
    private val _activeWarning = MutableStateFlow<WarningType?>(null)
    val activeWarning: StateFlow<WarningType?> = _activeWarning.asStateFlow()

    fun updateLaneInfo(laneInfo: LaneInfo) {
        viewModelScope.launch {
            _laneInfo.value = laneInfo
            reevaluate(nowMs = System.currentTimeMillis(), currentSettings = settings.value)
        }
    }

    fun updateVehicleDistance(distance: VehicleDistance) {
        viewModelScope.launch {
            _vehicleDistance.value = distance
            reevaluate(nowMs = System.currentTimeMillis(), currentSettings = settings.value)
        }
    }

    /**
     * Mirrors the pipeline's "no vehicle in frame" state. The analyzers clear
     * their flow after >3 s without a detection and on a detector failure;
     * dropping that null left the HUD rendering a frozen distance/TTC from the
     * last car seen.
     */
    fun updateVehicleDistanceFrom(distance: VehicleDistance?) {
        if (distance == null) {
            viewModelScope.launch {
                _vehicleDistance.value = null
                reevaluate(nowMs = System.currentTimeMillis(), currentSettings = settings.value)
            }
        } else {
            updateVehicleDistance(distance)
        }
    }

    fun updateSettings(settings: AppSettings) {
        viewModelScope.launch {
            updateSettingsUseCase(settings)
            // Re-evaluate against the settings that were just persisted. Reading
            // the flow back is not guaranteed to have emitted yet, so pass them in.
            reevaluate(nowMs = System.currentTimeMillis(), currentSettings = settings)
        }
    }

    fun clearDetectionState() {
        viewModelScope.launch {
            _laneInfo.value = null
            _vehicleDistance.value = null
            policy.reset()
            _alertState.value = AlertState.Idle
            _activeWarning.value = null
            // Do not clear _alertSignal here — it is consumed by the UI.
        }
    }

    private fun reevaluate(currentSettings: AppSettings, nowMs: Long) {
        val evaluation = policy.evaluate(
            settings = currentSettings,
            laneInfo = _laneInfo.value,
            distance = _vehicleDistance.value,
            nowMs = nowMs
        )
        _alertState.value = evaluation.state
        _activeWarning.value = (evaluation.state as? AlertState.Warning)?.type
        session.recordState(evaluation.state, nowMs)
        if (evaluation.signal != null) {
            _alertSignal.value = evaluation.signal
            // recordSignal() appends the entry first so the history view can
            // see the repeat, then stats() (below) reads the updated counts.
            session.recordSignal(evaluation.signal, nowMs)
            _alertHistory.value = session.log()
        }
        _sessionStats.value = session.stats(nowMs)
    }

    fun consumeAlertSignal() {
        _alertSignal.value = null
    }
}
