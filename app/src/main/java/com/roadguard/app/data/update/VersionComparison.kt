package com.roadguard.app.data.update

/**
 * Ordering for the tag shapes this repo has actually shipped, in release
 * order: `build-<CI run number>` (historical, pre-v-tags), then versioned
 * tags — `v…`, `vv…`, bare or uppercase — following SemVer precedence
 * (release > prerelease of the same core, `+build` metadata ignored).
 * Anything else is [VersionScheme.INVALID] and is never offered as newer.
 *
 * Mixed schemes are never compared number-against-number:
 *  - a `build-<n>` tag's number is a CI run counter, unrelated to any
 *    version number (run 26059104050 vs version 1.0.67), so it must never
 *    be promoted over a versioned install — the repo moved from build-
 *    tags to v-tags and legacy builds are older than every v/vv release;
 *  - a versioned install therefore always migrates forward to a versioned
 *    release, and a legacy-build install migrates forward to any versioned
 *    release (that direction is the intended migration path);
 *  - two legacy build tags still order by their build number, so old
 *    same-scheme installs keep working.
 *
 * Numeric segments are compared as digit strings (length, then
 * lexicographic, after stripping leading zeros), so arbitrarily large
 * segments cannot overflow — the old Int parser turned them into 0.
 * Pure and Context-free so the ordering is JVM-unit-testable without the
 * GitHub API or a device.
 */
internal enum class VersionScheme { INVALID, LEGACY_BUILD, SEMVER }

internal data class ParsedVersion(
    val scheme: VersionScheme,
    /** Core segments as normalized digit strings; empty unless [VersionScheme.SEMVER]. */
    val core: List<String> = emptyList(),
    /** Prerelease identifiers, empty for a plain release. */
    val prerelease: List<String> = emptyList(),
    /** Build number for [VersionScheme.LEGACY_BUILD]. */
    val buildNumber: String = ""
) : Comparable<ParsedVersion> {

    override fun compareTo(other: ParsedVersion): Int {
        val rankThis = schemeRank(scheme)
        val rankOther = schemeRank(other.scheme)
        if (rankThis != rankOther) return rankThis.compareTo(rankOther)
        return when (scheme) {
            VersionScheme.INVALID -> 0
            VersionScheme.LEGACY_BUILD -> compareNumericStrings(buildNumber, other.buildNumber)
            VersionScheme.SEMVER -> compareSemVer(other)
        }
    }

    private fun compareSemVer(other: ParsedVersion): Int {
        val width = maxOf(core.size, other.core.size)
        for (i in 0 until width) {
            val cmp = compareNumericStrings(
                core.getOrElse(i) { "0" },
                other.core.getOrElse(i) { "0" }
            )
            if (cmp != 0) return cmp
        }
        // Same core: a release outranks every prerelease of that core.
        if (prerelease.isEmpty() && other.prerelease.isEmpty()) return 0
        if (prerelease.isEmpty()) return 1
        if (other.prerelease.isEmpty()) return -1
        val preWidth = minOf(prerelease.size, other.prerelease.size)
        for (i in 0 until preWidth) {
            val cmp = comparePrereleaseIdentifiers(prerelease[i], other.prerelease[i])
            if (cmp != 0) return cmp
        }
        // All shared identifiers equal: the shorter prerelease list is older.
        return prerelease.size.compareTo(other.prerelease.size)
    }

    private companion object {
        fun schemeRank(scheme: VersionScheme): Int = when (scheme) {
            VersionScheme.INVALID -> 0
            VersionScheme.LEGACY_BUILD -> 1
            VersionScheme.SEMVER -> 2
        }
    }
}

/** INVALID < LEGACY_BUILD < SEMVER — see the file doc for the rationale. */
internal fun parseVersion(raw: String?): ParsedVersion {
    val text = raw?.trim().orEmpty()
    if (text.isEmpty()) return ParsedVersion(VersionScheme.INVALID)

    legacyBuildNumber(text)?.let { number ->
        return ParsedVersion(VersionScheme.LEGACY_BUILD, buildNumber = number)
    }
    return parseSemVer(text) ?: ParsedVersion(VersionScheme.INVALID)
}

/** True when [candidate] parses and outranks [current]. Never throws. */
internal fun isVersionNewer(candidate: String?, current: String?): Boolean {
    val parsedCandidate = parseVersion(candidate)
    if (parsedCandidate.scheme == VersionScheme.INVALID) return false
    return parsedCandidate > parseVersion(current)
}

private fun legacyBuildNumber(text: String): String? {
    if (!text.startsWith("build-", ignoreCase = true)) return null
    val digits = text.substring(6)
    if (digits.isEmpty() || !digits.all { it.isDigit() }) return null
    return normalizeNumeric(digits)
}

/**
 * Parses the versioned shapes: optional `v`/`vv` prefix (any case), bare
 * digits, a dotted numeric core, an optional `-prerelease` and optional
 * `+build` metadata (validated, then ignored for precedence). A `-` suffix
 * such as `git describe`'s `-46-g3bae404` therefore reads as a prerelease,
 * not as extra patch digits. Returns null for anything malformed.
 */
private fun parseSemVer(text: String): ParsedVersion? {
    // Build metadata: everything from the first '+' is ignored for
    // precedence but must still look like dot-separated identifiers.
    val plusIndex = text.indexOf('+')
    val beforeBuild = if (plusIndex >= 0) {
        val metadata = text.substring(plusIndex + 1)
        if (!isIdentifierList(metadata)) return null
        text.substring(0, plusIndex)
    } else {
        text
    }

    val hyphenIndex = beforeBuild.indexOf('-')
    val coreText = if (hyphenIndex >= 0) beforeBuild.substring(0, hyphenIndex) else beforeBuild
    val prereleaseText = if (hyphenIndex >= 0) beforeBuild.substring(hyphenIndex + 1) else null

    val prerelease: List<String> = when {
        prereleaseText == null -> emptyList()
        isIdentifierList(prereleaseText) -> prereleaseText.split('.')
        else -> return null
    }

    // At most one leading 'v' is part of the version; 'vv' is the same tag
    // with a doubled prefix (stripping all leading v's would also accept
    // 'vvv…', which this repo has never shipped).
    val withoutPrefix = when {
        coreText.startsWith("vv", ignoreCase = true) -> coreText.substring(2)
        coreText.startsWith("v", ignoreCase = true) -> coreText.substring(1)
        else -> coreText
    }
    if (withoutPrefix.isEmpty()) return null

    val segments = withoutPrefix.split('.')
    if (segments.any { segment -> segment.isEmpty() || !segment.all { it.isDigit() } }) {
        return null
    }
    return ParsedVersion(
        scheme = VersionScheme.SEMVER,
        core = segments.map(::normalizeNumeric),
        prerelease = prerelease
    )
}

private fun isIdentifierList(text: String): Boolean {
    if (text.isEmpty()) return false
    return text.split('.').all { part ->
        part.isNotEmpty() && part.all { it.isLetterOrDigit() || it == '-' }
    }
}

/** Strips leading zeros so numbers compare by length, then lexicographic. */
private fun normalizeNumeric(digits: String): String {
    val stripped = digits.trimStart('0')
    return stripped.ifEmpty { "0" }
}

/** Numeric comparison of digit strings of arbitrary length (no overflow). */
private fun compareNumericStrings(a: String, b: String): Int {
    val left = normalizeNumeric(a)
    val right = normalizeNumeric(b)
    if (left.length != right.length) return left.length.compareTo(right.length)
    return left.compareTo(right)
}

/**
 * SemVer prerelease rules: numeric identifiers compare numerically and rank
 * below alphanumeric ones; alphanumeric identifiers compare lexically
 * (ASCII). Normalizing before the digit check keeps `01` == `1`.
 */
private fun comparePrereleaseIdentifiers(a: String, b: String): Int {
    val aNumeric = a.all { it.isDigit() }
    val bNumeric = b.all { it.isDigit() }
    return when {
        aNumeric && bNumeric -> compareNumericStrings(a, b)
        aNumeric -> -1
        bNumeric -> 1
        else -> a.compareTo(b)
    }
}
