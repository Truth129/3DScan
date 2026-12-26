"""Rank candidate lesions against one written finding: how well each stated fact fits, best first.

Every candidate stays in the list. What a stricter matcher would refuse to answer shows here as a
weaker strength and a sentence saying why, so the reader can judge what the sources proposed.
"""

from __future__ import annotations

from .lesion_candidates import IN_PLACE

FITS, NEARLY, NOT, UNKNOWN = "fits", "nearly", "does_not_fit", "not_checked"
STRONG, POSSIBLE, WEAK = "strong", "possible", "weak"

SIZE_RELATIVE, SIZE_ABSOLUTE = 0.20, 2.0  # how far a measured diameter may be from the stated one
RANK_RELATIVE, RANK_ABSOLUTE = 0.15, 1.0  # sizes this close share a rank
HU_TOLERANCE = 15.0
LEVEL_TOLERANCE_MM = 5.0
CONTRAST_HU = 10.0  # denser or less dense than its surroundings by this much
_PENALTY = {FITS: 0.0, UNKNOWN: 0.5, NEARLY: 1.0, NOT: 10.0}
_WORST = (FITS, UNKNOWN, NEARLY, NOT)


def _band(distance, tolerance):
    return (FITS if distance <= tolerance else NEARLY if distance <= 2 * tolerance else NOT), distance / tolerance


def _size(value, candidate, scene):
    low, high = value
    stated = high if low == 0 else low
    off = max(candidate.slice_mm - high, low - candidate.longest_mm, 0.0)
    return _band(off, max(SIZE_ABSOLUTE, SIZE_RELATIVE * stated) + candidate.error_mm)


def _nested(name, other):
    """Whether one of two places can hold the other, such as the liver and one of its segments."""
    if name.startswith("lung_") and other.startswith("lung_") and {name, other} & {"lung_left", "lung_right"}:
        return name.rsplit("_", 1)[1] == other.rsplit("_", 1)[1]
    return name.startswith(other) or other.startswith(name)


def _region(value, candidate, scene):
    for names in value:
        share = scene.fraction(candidate, names)
        if share is not None:
            return (FITS if share >= IN_PLACE else NEARLY if share >= 0.1 else NOT), 2 * (1 - share)
    # Some of the named structures are missing. Lying in one that is there still settles it.
    for names in value:
        present = [name for name in names if name in scene.names]
        if present and scene.fraction(candidate, present) >= IN_PLACE:
            return FITS, 0.0
    # So does lying in another place. "liver" is no answer about its segments, nor "left lung" about its lobes.
    named = [name for names in value for name in names]
    if any(
        max(share) >= IN_PLACE and not name.startswith("vertebrae") and not any(_nested(name, other) for other in named)
        for name, share in candidate.shares.items()
    ):
        return NOT, 4.0
    return UNKNOWN, 1.0


def _side(value, candidate, scene):
    if candidate.side is None:
        return UNKNOWN, 1.0
    return (NEARLY, 1.5) if candidate.side == "midline" else (FITS, 0.0) if candidate.side == value else (NOT, 4.0)


def _hu(value, candidate, scene):
    return (UNKNOWN, 1.0) if candidate.mean_hu is None else _band(abs(candidate.mean_hu - value), HU_TOLERANCE)


def _density(value, candidate, scene):
    if candidate.contrast_hu is None:
        return UNKNOWN, 1.0
    contrast = candidate.contrast_hu * value
    return (FITS, 0.0) if contrast >= CONTRAST_HU else (NEARLY, 1.5) if contrast >= 0 else (NOT, 4.0)


def _level(value, candidate, scene):
    row = scene.level(value)
    if row is None:
        return UNKNOWN, 1.0
    (_, _, bottom), (_, _, top) = candidate.bounds_ras
    return _band(max(row[1] - top, bottom - row[2], 0.0), LEVEL_TOLERANCE_MM)


def _image(value, candidate, scene):
    # A report counts DICOM instances, and the prepared volume does not keep which slice each became.
    return UNKNOWN, 1.0


_CHECKS = {"size": _size, "region": _region, "side": _side, "hu": _hu, "density": _density, "level": _level, "image": _image}


def _by_rank(value, rows):
    """Verdicts for "the largest" and "the smaller of two" among the candidates the other facts allow."""
    place, stated = value
    scope = [candidate for candidate, checks in rows if all(verdict != NOT for fact, (verdict, _) in checks if fact.kind != "size")]
    verdicts = {id(candidate): (NOT, 4.0) for candidate, _ in rows}
    # False marks tend to be small, so with too many candidates the count is read from the largest ones.
    scope.sort(key=lambda candidate: -candidate.slice_mm)
    counted = stated is None or len(scope) == stated
    ordered = scope[:stated] if stated else scope
    if place < 0:
        ordered = ordered[::-1]
    chosen = ordered[abs(place) - 1] if len(ordered) >= abs(place) else None
    for candidate in scope if chosen else ():
        gap = abs(candidate.slice_mm - chosen.slice_mm)
        slack = max(RANK_ABSOLUTE, RANK_RELATIVE * chosen.slice_mm) + max(candidate.error_mm, chosen.error_mm)
        if not counted:
            verdicts[id(candidate)] = (UNKNOWN, 1.0 if candidate is chosen else min(4.0, 1.5 + gap / slack))
        elif candidate is chosen:
            verdicts[id(candidate)] = (FITS, 0.0)
        elif gap <= slack:
            verdicts[id(candidate)] = (NEARLY, 1.0 + gap / slack)
    note = None if counted else f"The text counts {stated} lesions there, and the sources marked {len(scope)}."
    return verdicts, note


def _strength(finding, candidate, checks):
    verdicts = {verdict for _, (verdict, _) in checks}
    if NOT in verdicts:
        return WEAK
    placed = any(verdict == FITS for fact, (verdict, _) in checks if fact.kind in ("region", "side", "level"))
    sized = any(verdict == FITS for fact, (verdict, _) in checks if fact.kind in ("size", "rank"))
    doubtful = finding.notes or finding.unread or candidate.several or candidate.cut_off
    return STRONG if verdicts == {FITS} and placed and sized and not doubtful else POSSIBLE


def rank(finding, scene):
    """Every candidate with its checks and strength, best first, and what limits the match as sentences."""
    rows = [
        (candidate, [(fact, _CHECKS[fact.kind](fact.value, candidate, scene)) for fact in finding.facts if fact.kind != "rank"])
        for candidate in scene.candidates
    ]
    sizes = [fact for fact in finding.facts if fact.kind == "size"]
    if len(sizes) > 1:
        # Of several stated sizes a lesion has one, so the best is its check and the others say nothing.
        for _, checks in rows:
            best = min((entry for entry in checks if entry[0].kind == "size"), key=lambda entry: (_WORST.index(entry[1][0]), entry[1][1]))
            checks[:] = [entry for entry in checks if entry[0].kind != "size" or entry is best]
    notes = list(finding.notes)
    for fact in finding.facts:
        if fact.kind == "rank":
            verdicts, note = _by_rank(fact.value, rows)
            for candidate, checks in rows:
                checks.append((fact, verdicts[id(candidate)]))
            notes += [note] if note else []

    def order(row):
        candidate, checks = row
        score = sum(_PENALTY[verdict] + min(distance, 5.0) for _, (verdict, distance) in checks)
        # Between equals: more sources, then larger, then a fixed place, so a repeat gives the same list.
        return round(score, 6), -len(candidate.marks), -candidate.volume_ml, *(round(float(v), 3) for v in candidate.centroid_ras)

    ranked = [(candidate, checks, _strength(finding, candidate, checks)) for candidate, checks in sorted(rows, key=order)]
    kinds = {fact.kind for fact in finding.facts}
    if finding.facts and not (kinds & {"size", "rank"} and kinds & {"region", "side", "level"}):
        notes.append("A size and a place together tell lesions apart best. The text gives only one of them.")
    equal = [checks for _, checks, _ in ranked if all(verdict == FITS for _, (verdict, _) in checks)] if finding.facts else []
    if len(equal) > 1:
        notes.append(f"{len(equal)} candidates fit everything that could be checked.")
    return ranked, notes
