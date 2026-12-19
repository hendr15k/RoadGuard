package com.roadguard.app.data.update

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression contract for update-tag comparison.
 *
 * This repo has shipped tags in several shapes: `v1.0.67`, `vv1.0.67`
 * (installed versionName is "v1.0.67", release tags carry a double v),
 * single-segment `v35`, and one historical `build-<run number>` tag from
 * before the move to v-tags. The comparison must handle all of them without
 * comparing unrelated numbers across schemes, and without overflowing on
 * absurdly large numeric segments.
 */
class VersionComparisonTest {

    @Test
    fun vvAndVTagsWithSameCoreAreEqual() {
        assertEquals(0, parseVersion("vv1.0.67").compareTo(parseVersion("v1.0.67")))
        assertFalse(isVersionNewer("vv1.0.67", "v1.0.67"))
        assertFalse(isVersionNewer("v1.0.67", "vv1.0.67"))
    }

    @Test
    fun vvTagNewerThanOlderVInstall() {
        // The real-world pair: install reports v1.0.67, latest tag is vv1.0.69.
        assertTrue(isVersionNewer("vv1.0.69", "v1.0.67"))
        assertFalse(isVersionNewer("vv1.0.67", "v1.0.69"))
    }

    @Test
    fun bareAndUppercaseVersionsCompareLikePrefixedOnes() {
        assertTrue(isVersionNewer("1.0.68", "v1.0.67"))
        assertTrue(isVersionNewer("v1.0.68", "1.0.67"))
        assertTrue(isVersionNewer("V1.0.68", "v1.0.67"))
        assertFalse(isVersionNewer("1.0.67", "v1.0.67"))
    }

    @Test
    fun singleSegmentTagsParseAsVersion() {
        assertEquals(VersionScheme.SEMVER, parseVersion("v35").scheme)
        assertEquals(0, parseVersion("vv35").compareTo(parseVersion("v35")))
        assertTrue(isVersionNewer("vv35", "vv34"))
    }

    @Test
    fun leadingZerosDoNotMatter() {
        assertEquals(0, parseVersion("v01.00.067").compareTo(parseVersion("v1.0.67")))
        assertFalse(isVersionNewer("v1.0.067", "v1.0.67"))
    }

    @Test
    fun missingSegmentsPadWithZero() {
        assertEquals(0, parseVersion("v1.0").compareTo(parseVersion("v1.0.0")))
        assertEquals(0, parseVersion("v1").compareTo(parseVersion("v1.0.0")))
        assertTrue(isVersionNewer("v1.0.1", "v1.0"))
    }

    @Test
    fun releaseOutranksPrereleaseOfSameCore() {
        assertTrue(isVersionNewer("v1.0.0", "v1.0.0-beta"))
        assertFalse(isVersionNewer("v1.0.0-beta", "v1.0.0"))
    }

    @Test
    fun prereleaseChainFollowsSemVerPrecedence() {
        // SemVer spec example chain. beta.2 < beta.11 only holds numerically;
        // lexicographic comparison would order them the other way round.
        val chain = listOf(
            "v1.0.0-alpha",
            "v1.0.0-alpha.1",
            "v1.0.0-alpha.beta",
            "v1.0.0-beta",
            "v1.0.0-beta.2",
            "v1.0.0-beta.11",
            "v1.0.0-rc.1",
            "v1.0.0"
        )
        for (i in 1 until chain.size) {
            assertTrue("${chain[i]} must be newer than ${chain[i - 1]}", isVersionNewer(chain[i], chain[i - 1]))
            assertFalse("${chain[i - 1]} must not be newer than ${chain[i]}", isVersionNewer(chain[i - 1], chain[i]))
        }
    }

    @Test
    fun numericPrereleaseIdentifiersSortBelowAlphanumericOnes() {
        assertTrue(isVersionNewer("v1.0.0-alpha", "v1.0.0-1"))
        assertFalse(isVersionNewer("v1.0.0-1", "v1.0.0-alpha"))
    }

    @Test
    fun prereleaseOfHigherCoreBeatsLowerRelease() {
        assertTrue(isVersionNewer("v1.0.68-beta.1", "v1.0.67"))
    }

    @Test
    fun buildMetadataDoesNotAffectPrecedence() {
        assertEquals(0, parseVersion("v1.0.0+build.5").compareTo(parseVersion("v1.0.0")))
        assertTrue(isVersionNewer("v1.0.1+build.1", "v1.0.0+9999"))
        assertFalse(isVersionNewer("v1.0.0+9999", "v1.0.0"))
        assertFalse(isVersionNewer("v1.0.0", "v1.0.0+9999"))
    }

    @Test
    fun hugeNumericSegmentsCompareWithoutOverflow() {
        // The old Int-based parser mapped these to 0 (toIntOrNull overflow),
        // silently reporting "not newer".
        val hugePatch = "9".repeat(30)
        assertTrue(isVersionNewer("v1.0.$hugePatch", "v1.0.2"))
        assertFalse(isVersionNewer("v1.0.2", "v1.0.$hugePatch"))
        assertTrue(isVersionNewer("v${"9".repeat(26)}.0.0", "v2.0.0"))

        // Equal huge segments under different prefixes stay equal.
        assertFalse(isVersionNewer("vv1.0.$hugePatch", "v1.0.$hugePatch"))
        assertFalse(isVersionNewer("v1.0.$hugePatch", "vv1.0.$hugePatch"))

        // Same length: the final digit decides (length-then-lexicographic).
        val prefix = "12345678901234567890123456789"
        assertTrue(isVersionNewer("v1.0.${prefix}1", "v1.0.${prefix}0"))
        assertFalse(isVersionNewer("v1.0.${prefix}0", "v1.0.${prefix}1"))

        // More digits beats a lexicographically larger shorter number.
        val longer = "1" + "0".repeat(32) // 33 digits
        val shorterAllNines = "9".repeat(32) // 32 digits
        assertTrue(isVersionNewer("v1.0.$longer", "v1.0.$shorterAllNines"))
    }

    @Test
    fun hugePrereleaseNumbersCompareWithoutOverflow() {
        val huge = "9".repeat(40)
        assertTrue(isVersionNewer("v1.0.0-$huge", "v1.0.0-2"))
        // Still numeric, so still below any alphanumeric identifier.
        assertTrue(isVersionNewer("v1.0.0-alpha", "v1.0.0-$huge"))
    }

    @Test
    fun gitDescribeSuffixIsPrereleaseNotInflatedPatchNumber() {
        // `git describe` output for a build on top of v1.0.46. The old
        // parser concatenated the numbers into patch "46463" and offered
        // this build as an update over the v1.0.46 release itself.
        assertFalse(isVersionNewer("v1.0.46-46-g3bae404", "v1.0.46"))
        assertTrue(isVersionNewer("v1.0.47-46-g3bae404", "v1.0.46"))
    }

    @Test
    fun legacyBuildTagsCompareByBuildNumberAmongThemselves() {
        assertEquals(VersionScheme.LEGACY_BUILD, parseVersion("build-26059104050").scheme)
        assertTrue(isVersionNewer("build-26059104050", "build-26059104049"))
        assertFalse(isVersionNewer("build-26059104049", "build-26059104050"))
        assertFalse(isVersionNewer("build-26059104050", "build-26059104050"))
    }

    @Test
    fun legacyBuildTagNeverPromotesOverVersionedInstall() {
        // build-<CI run number> numbers are unrelated to version numbers;
        // the repo moved from build- tags to v-tags, so a legacy tag must
        // never be advertised over any versioned install.
        assertFalse(isVersionNewer("build-26059104050", "vv1.0.69"))
        assertFalse(isVersionNewer("build-26059104050", "v1.0.67"))
        assertFalse(isVersionNewer("build-26059104050", "1.0.67"))
        assertFalse(isVersionNewer("build-${"9".repeat(21)}", "v0.0.1"))
    }

    @Test
    fun versionedReleaseMigratesLegacyInstallForward() {
        // The other direction is the migration path: an old legacy-build
        // install can always move to a versioned release, even a low one.
        assertTrue(isVersionNewer("vv1.0.69", "build-26059104050"))
        assertTrue(isVersionNewer("v0.0.1", "build-26059104050"))
    }

    @Test
    fun invalidTagsAreNeverNewerAndNeverCrash() {
        val invalid = listOf<String?>(
            null, "", "   ", "abc", "v", "vv", "v1..0", "v1.0-", "v-1",
            "build-", "build-x", "1.0.x", ".1.0", "v1.0.0-", "release-1.0"
        )
        for (tag in invalid) {
            assertEquals(VersionScheme.INVALID, parseVersion(tag).scheme)
            assertFalse("'$tag' must not be newer than a valid version", isVersionNewer(tag, "v1.0.67"))
        }
    }

    @Test
    fun validReleaseIsNewerThanInvalidCurrentVersion() {
        assertTrue(isVersionNewer("v1.0.67", ""))
        assertTrue(isVersionNewer("v1.0.67", "garbage"))
        assertTrue(isVersionNewer("build-5", "garbage"))
        assertFalse(isVersionNewer("garbage", "also-garbage"))
        assertFalse(isVersionNewer(null, null))
    }
}
