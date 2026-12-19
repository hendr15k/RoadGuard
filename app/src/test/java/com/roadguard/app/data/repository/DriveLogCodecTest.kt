package com.roadguard.app.data.repository

import com.roadguard.app.domain.model.DriveLog
import com.roadguard.app.domain.model.DriveRecord
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/**
 * The persisted form of the drive history. These tests pin the
 * round trip through the JSON blob: what goes in must come back
 * newest-first and intact, and a corrupt blob must read as "no
 * history" rather than throwing on the next app start.
 */
class DriveLogCodecTest {

    private fun record(startedAtMs: Long, durationMs: Long = 60_000L) =
        DriveRecord(
            startedAtMs = startedAtMs,
            endedAtMs = startedAtMs + durationMs,
            laneDepartureCount = 1,
            collisionCount = 1,
            urgentCollisionCount = 1,
            warningTimeMs = 30_000L,
            safetyScore = 76
        )

    @Test
    fun aRoundTripPreservesEveryFieldAndOrder() {
        val morning = record(1L)
        val evening = record(2L, durationMs = 120_000L)
        val newestFirst = listOf(evening, morning)

        val restored = DriveLogCodec.deserialize(
            DriveLogCodec.serialize(newestFirst)
        )

        assertEquals(newestFirst, restored)
        assertEquals(2, restored?.size)
        assertEquals(76, restored?.first()?.safetyScore)
        assertEquals(120_000L, restored?.first()?.durationMs)
        assertEquals(30_000L, restored?.first()?.warningTimeMs)
    }

    @Test
    fun anEmptyListRoundTrips() {
        val restored = DriveLogCodec.deserialize(DriveLogCodec.serialize(emptyList()))

        assertEquals(emptyList<DriveRecord>(), restored)
    }

    @Test
    fun absentInputReadsAsAbsent() {
        assertNull(DriveLogCodec.deserialize(null))
    }

    @Test
    fun aCorruptBlobReadsAsAbsentInsteadOfThrowing() {
        // What a killed process can leave behind mid-write.
        assertNull(DriveLogCodec.deserialize("{\"startedAtMs\": 1"))
        assertNull(DriveLogCodec.deserialize("not json at all"))
    }

    @Test
    fun anEmptyStringRoundTripsAsAnEmptyLog() {
        // Gson treats "" as an empty array, not as an error — the
        // log reads back empty, which is the safe outcome either way.
        assertEquals(emptyList<DriveRecord>(), DriveLogCodec.deserialize(""))
    }

    @Test
    fun aNullRowIsDropped() {
        // A hand-edited or partially written blob can carry a JSON
        // null where a record object belongs. Gson materializes it
        // as a null element; keeping it would NPE the history screen
        // on dereference. The valid neighbour must survive and the
        // order must not change.
        val raw = """
            [
              {"startedAtMs":2000,"endedAtMs":62000,"laneDepartureCount":1,
               "collisionCount":1,"urgentCollisionCount":1,"warningTimeMs":30000,
               "safetyScore":76},
              null,
              {"startedAtMs":1000,"endedAtMs":61000,"laneDepartureCount":0,
               "collisionCount":0,"urgentCollisionCount":0,"warningTimeMs":0,
               "safetyScore":100}
            ]
        """.trimIndent()

        val restored = DriveLogCodec.deserialize(raw)

        assertEquals(2, restored?.size)
        assertEquals(listOf(2000L, 1000L), restored?.map { it.startedAtMs })
        assertEquals(76, restored?.first()?.safetyScore)
    }

    @Test
    fun aBlobOfOnlyNullRowsReadsAsAnEmptyLog() {
        assertEquals(emptyList<DriveRecord>(), DriveLogCodec.deserialize("[null]"))
    }

    @Test
    fun anEmptyObjectRowIsDropped() {
        // {} carries no startedAtMs/endedAtMs: Gson would build a
        // record from constructor defaults (0/0) — a meaningless
        // epoch drive. Such a row is noise, not data; drop it and
        // keep the valid neighbours in order.
        val raw = """
            [
              {"startedAtMs":2000,"endedAtMs":62000,"laneDepartureCount":1,
               "collisionCount":1,"urgentCollisionCount":1,"warningTimeMs":30000,
               "safetyScore":76},
              {},
              {"startedAtMs":1000,"endedAtMs":61000,"laneDepartureCount":0,
               "collisionCount":0,"urgentCollisionCount":0,"warningTimeMs":0,
               "safetyScore":100}
            ]
        """.trimIndent()

        val restored = DriveLogCodec.deserialize(raw)

        assertEquals(2, restored?.size)
        assertEquals(listOf(2000L, 1000L), restored?.map { it.startedAtMs })
    }

    @Test
    fun aBlobOfOnlyEmptyObjectsReadsAsAnEmptyLog() {
        assertEquals(emptyList<DriveRecord>(), DriveLogCodec.deserialize("[{}]"))
    }

    @Test
    fun mixedRowsKeepEveryValidMeaningfulRecordInOrder() {
        // One blob mixing a good row, a null row, a meaningless
        // epoch row and another good row: every valid meaningful
        // record survives, in the stored order, intact.
        val raw = """
            [
              {"startedAtMs":3000,"endedAtMs":63000,"laneDepartureCount":2,
               "collisionCount":0,"urgentCollisionCount":0,"warningTimeMs":10000,
               "safetyScore":90},
              null,
              {},
              {"startedAtMs":1000,"endedAtMs":61000,"laneDepartureCount":0,
               "collisionCount":1,"urgentCollisionCount":0,"warningTimeMs":5000,
               "safetyScore":82}
            ]
        """.trimIndent()

        val restored = DriveLogCodec.deserialize(raw)

        assertEquals(listOf(3000L, 1000L), restored?.map { it.startedAtMs })
        assertEquals(90, restored?.first()?.safetyScore)
        assertEquals(2, restored?.first()?.laneDepartureCount)
        assertEquals(1, restored?.last()?.collisionCount)
    }

    @Test
    fun aShortCleanRowWithoutIncidentsIsDropped() {
        // A sub-second clean row is app noise (see
        // DriveRecord.isMeaningful), not a drive — it must not be
        // resurrected from storage.
        val raw = """
            [
              {"startedAtMs":5000,"endedAtMs":5500,"laneDepartureCount":0,
               "collisionCount":0,"urgentCollisionCount":0,"warningTimeMs":0,
               "safetyScore":100},
              {"startedAtMs":1000,"endedAtMs":61000,"laneDepartureCount":1,
               "collisionCount":0,"urgentCollisionCount":0,"warningTimeMs":0,
               "safetyScore":92}
            ]
        """.trimIndent()

        val restored = DriveLogCodec.deserialize(raw)

        assertEquals(listOf(1000L), restored?.map { it.startedAtMs })
    }

    @Test
    fun aShortRowWithIncidentsSurvives() {
        // The incident-carrying half of the meaningful rule: a
        // sub-second row WITH an incident is a real (if brief) drive.
        val raw = """
            [
              {"startedAtMs":5000,"endedAtMs":5400,"laneDepartureCount":1,
               "collisionCount":0,"urgentCollisionCount":0,"warningTimeMs":100,
               "safetyScore":50}
            ]
        """.trimIndent()

        val restored = DriveLogCodec.deserialize(raw)

        assertEquals(listOf(5000L), restored?.map { it.startedAtMs })
        assertEquals(1, restored?.first()?.laneDepartureCount)
    }

    @Test
    fun deserializationCapsTheLogAtTheDefaultHistorySize() {
        // Storage bounds the blob, not the parser: a flooded blob stored
        // OLDEST-FIRST must come back capped, keeping the NEWEST rows.
        val rows = (1..40).map { i ->
            """{"startedAtMs":$i,"endedAtMs":${i + 60000},"laneDepartureCount":0,""" +
                """"collisionCount":0,"urgentCollisionCount":0,"warningTimeMs":0,"safetyScore":100}"""
        }
        val raw = rows.joinToString(prefix = "[", postfix = "]")

        val restored = DriveLogCodec.deserialize(raw)

        assertEquals(DriveLog.DEFAULT_MAX_ENTRIES, restored?.size)
        assertEquals(40L, restored?.first()?.startedAtMs)
        assertEquals(11L, restored?.last()?.startedAtMs)
    }
}
