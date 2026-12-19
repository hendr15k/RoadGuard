package com.roadguard.app.data.repository

import com.google.gson.Gson
import com.google.gson.reflect.TypeToken
import com.roadguard.app.domain.model.DriveLog
import com.roadguard.app.domain.model.DriveRecord

/**
 * The (de)serialization half of drive-history persistence, pure JVM.
 *
 * Keeping JSON handling out of [DriveLogRepository] is not tidiness:
 * the acceptance rules of the persisted form — newest-first order,
 * bounded length, and a corrupt blob degrading to "no history"
 * instead of a crash on the next app start — are policy, and
 * policy belongs where a plain JUnit test can pin it. The
 * repository then only glues this to SharedPreferences.
 */
object DriveLogCodec {
    private val gson = Gson()
    private val recordListType = object : TypeToken<List<DriveRecord>>() {}.type

    fun serialize(records: List<DriveRecord>): String = gson.toJson(records)

    /**
     * Returns null for absent or unusable input. Callers treat null
     * as "nothing persisted" — a hand-edited or half-written blob
     * must never take the app down on startup.
     */
    fun deserialize(raw: String?): List<DriveRecord>? {
        if (raw == null) return null
        return try {
            val parsed = gson.fromJson<List<DriveRecord?>>(raw, recordListType) ?: return emptyList()
            // A hand-edited or half-written blob can carry null
            // rows, empty {} rows (Gson fills the constructor
            // defaults: a meaningless 0/0 epoch drive) and clean
            // sub-second rows. Per-row filtering keeps every valid
            // meaningful record — in stored order — instead of
            // losing the whole history to one bad row or crashing
            // on a null dereference in the history screen.
            val meaningful = parsed.filterNotNull().filter { it.isMeaningful() }
            // DriveLog.replaceAll documents that input may be oldest-first and
            // keeps the newest rows. Cap only AFTER ordering, otherwise an
            // oldest-first blob > cap silently discards the newest drives.
            meaningful.sortedByDescending { it.startedAtMs }
                .take(DriveLog.DEFAULT_MAX_ENTRIES)
        } catch (e: Exception) {
            null
        }
    }
}
