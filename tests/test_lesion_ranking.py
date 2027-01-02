"""Candidates measured, placed, merged and ranked, on every kind of grid. Synthetic masks only."""

import nibabel as nib
import numpy as np
import pytest

from scan3d import imaging
from scan3d.lesion_candidates import Candidate, Scene, _diameter, _distance, _several, load_mark, merge, save_marks, slice_axis, split
from scan3d.lesion_ranking import rank
from scan3d.lesion_text import read_finding
from lesion_phantom import GRIDS, Lesion, rotation, torso

THREE = (("liver_segment_4", 14.0), ("liver_segment_7", 24.0), ("kidney_left", 11.0))


def place(made, sources=None, organs=None, values=True):
    marks = [mark for name, mask in (sources or {"finder": made.truth > 0}).items() for mark in split(name, mask)[0]]
    scene = Scene(merge(marks), made.affine, made.shape, made.values if values else None)
    for name, mask in (made.organs if organs is None else organs).items():
        scene.place(name, mask)
        points = np.argwhere(mask) @ made.affine[:3, :3].T + made.affine[:3, 3]
        if name.startswith("vertebrae_") and mask.any():
            scene.vertebra(name.removeprefix("vertebrae_"), points.mean(axis=0), points[:, 2].min(), points[:, 2].max())
        elif mask.any():
            scene.organ(name, points.mean(axis=0), len(points))
    scene.settle_sides()
    return scene


def ask(text, scene):
    return rank(read_finding(text), scene)


def first(text, scene):
    ranked, notes = ask(text, scene)
    candidate, checks, strength = ranked[0]
    return scene.where(candidate), strength, {fact.kind: verdict for fact, (verdict, _) in checks}, notes


# ---------------------------------------------------------------- geometry


@pytest.mark.parametrize("spacing", [(2.0, 2.0, 2.5), (1.0, 1.0, 5.0)], ids=["near-isotropic", "anisotropic"])
@pytest.mark.parametrize("kind", GRIDS)
def test_sizes_places_and_sides_hold_on_every_grid(kind, spacing):
    lesions = [Lesion(*item) for item in THREE]
    made = torso(lesions, kind=kind, spacing=spacing)
    scene = place(made)
    assert len(scene.candidates) == 3
    for lesion in lesions:
        candidate = min(scene.candidates, key=lambda c: np.linalg.norm(c.centroid_ras - lesion.centre_ras))
        assert np.linalg.norm(candidate.centroid_ras - lesion.centre_ras) < 1.5
        assert abs(candidate.slice_mm - lesion.size) < 2.5
        assert abs(candidate.volume_ml - lesion.volume_ml) < 0.25 * lesion.volume_ml
        assert scene.where(candidate) == lesion.region
        # The patient's own side, by construction, whatever the scanner's zero.
        assert candidate.side == ("left" if lesion.centre[0] < 0 else "right")
        voxel = np.linalg.solve(made.affine[:3, :3], candidate.point_ras - made.affine[:3, 3])
        assert made.truth[tuple(np.rint(voxel).astype(int))] == lesions.index(lesion) + 1


@pytest.mark.parametrize("kind", GRIDS)
def test_left_and_right_kidney_are_never_swapped(kind):
    scene = place(torso([Lesion("kidney_left", 12.0), Lesion("kidney_right", 12.0)], kind=kind))
    for side, other in (("left", "right"), ("right", "left")):
        for text in (f"12 mm lesion in the {side} kidney", f"12 mm lesion on the {side}"):
            ranked, _ = ask(text, scene)
            assert scene.where(ranked[0][0]) == f"kidney_{side}" and ranked[0][2] == "strong"
            assert scene.where(ranked[1][0]) == f"kidney_{other}" and ranked[1][2] == "weak"


@pytest.mark.parametrize("kind", GRIDS)
def test_left_hepatic_lobe_is_not_the_left_of_the_body(kind):
    """Segment IV is in the left lobe and right of the midline, so a test on x would pick nothing."""
    scene = place(torso([Lesion(*item) for item in THREE], kind=kind))
    where, strength, _, _ = first("the 14 mm lesion in the left lobe of the liver", scene)
    assert (where, strength) == ("liver_segment_4", "strong")
    assert ask("the 14 mm lesion in the left lobe of the liver", scene)[0][0][0].side == "right"


def test_slices_are_the_acquired_ones_whatever_their_array_axis():
    made = torso([Lesion("kidney_left", 12.0)], kind="permuted", spacing=(1.0, 1.0, 5.0))
    assert slice_axis(made.affine) == 0 and slice_axis(torso([]).affine) == 2
    candidate = place(made).candidates[0]
    occupied = np.flatnonzero(made.truth.any(axis=(1, 2)))
    assert candidate.slices == (occupied[0], occupied[-1]) and occupied[0] <= candidate.slice <= occupied[-1]


def test_the_scanner_zero_is_not_the_midline():
    """The patient lies 75 mm off centre, so both lesions have x > 0, and neither is in a kidney."""
    made = torso([Lesion("kidney_left", 10.0, (-55, 20, -75)), Lesion("kidney_right", 18.0, (55, 20, -75))], offset=(75, -20, 150))
    scene = place(made)
    assert all(candidate.centroid_ras[0] > 0 for candidate in scene.candidates)
    assert {candidate.voxels > 200: candidate.side for candidate in scene.candidates} == {False: "left", True: "right"}


def test_the_side_is_unknown_without_a_spine_or_a_paired_organ():
    made = torso([Lesion("kidney_left", 12.0)])
    scene = place(made, organs={"spleen": made.organs["spleen"]})
    assert scene.candidates[0].side is None
    assert first("12 mm lesion on the left", scene)[1:3] == ("possible", {"size": "fits", "side": "not_checked"})


def test_a_side_far_from_the_segmented_spine_is_unknown():
    made = torso([Lesion("kidney_left", 12.0)])
    assert place(made, organs={"vertebrae_T11": made.organs["vertebrae_T11"]}).candidates[0].side is None


# ---------------------------------------------------------------- a rolled body

ROLLED = (150, 150, 128)  # half the size of a scan that a body rolled any way still fits
NEAR = {  # just left and right of the midline, in front of the spine and behind it
    "left": ((-25, 0, -10), (-16, -88, -10)),
    "right": ((25, 0, -10), (16, -88, -10)),
}


def sides_of(**options):
    """The side found for each lesion of NEAR, in the order left, left, right, right."""
    lesions = [Lesion("liver_segment_4", 12.0, centre) for centres in NEAR.values() for centre in centres]
    made = torso(lesions, half=ROLLED, **options)
    scene = place(made)
    assert len(scene.candidates) == 4
    return [min(scene.candidates, key=lambda c: np.linalg.norm(c.centroid_ras - lesion.centre_ras)).side for lesion in lesions]


@pytest.mark.parametrize("roll", [-180, -150, -120, -90, -60, -45, -30, -20, 20, 30, 45, 60, 90, 120, 150, 180])
def test_a_rolled_body_keeps_its_own_left_and_right(roll):
    assert sides_of(roll=roll) == ["left", "left", "right", "right"]


@pytest.mark.parametrize("roll", [-100, 35, 180])
@pytest.mark.parametrize("kind", [*GRIDS, "feet_first"])
def test_a_rolled_body_keeps_its_sides_on_every_grid(kind, roll):
    assert sides_of(roll=roll, kind=kind, spacing=(3.0, 3.0, 4.0)) == ["left", "left", "right", "right"]


def test_a_rolled_body_does_not_make_the_wrong_side_a_strong_match():
    made = torso([Lesion("liver_segment_4", 14.0, (25, 0, -10)), Lesion("liver_segment_2", 30.0, (-25, 0, 40))], half=ROLLED, roll=40)
    ranked, _ = ask("14 mm lesion on the right", place(made))
    assert (ranked[0][0].side, ranked[0][2]) == ("right", "strong")
    assert ask("14 mm lesion on the left", place(made))[0][0][2] == "weak"


PAIRS = {"kidney": (62, 15, -75), "hip": (70, 30, -190), "rib_12": (80, 5, 20), "rib_11": (95, 10, 50)}


def body(points, turn=np.eye(3), pairs=PAIRS, tilt=0.0, spine=lambda z: 0.0, front=(("colon", (15, 70, -40)),), swapped=False):
    """The sides of points in a body made of centres alone: x to its right and y to its front, from its spine.

    `tilt` lifts the right one of every pair by so many degrees, as the two sides of a real body differ.
    `swapped` gives every organ the name of the other side, as a model can in a body recorded back to front.
    """
    scene, offset = Scene([], np.eye(4), (1, 1, 1)), np.array([35.0, -20.0, 150.0])
    for number, z in enumerate(range(-200, 101, 30)):
        centre = turn @ (spine(z), 0, z) + offset
        scene.vertebra(f"T{number}", centre, centre[2] - 13, centre[2] + 13)
    for name, (x, y, z) in pairs.items():
        name, _, number = name.partition("_")
        for side, sign in (("left", 1), ("right", -1)) if swapped else (("left", -1), ("right", 1)):
            centre = rotation((0, 0, 1), tilt) @ (sign * x, 0, 0) + (spine(z), y, z)
            scene.organ("_".join(filter(None, (name, side, number))), turn @ centre + offset, 1000)
    for name, centre in front:
        scene.organ(name, turn @ centre + offset, 1000)
    scene.candidates = [Candidate([], None, centroid_ras=turn @ np.array(point, float) + offset) for point in points]
    scene.settle_sides()
    return [candidate.side for candidate in scene.candidates]


AROUND = [(x, y, -10) for x in range(-120, 121, 3) for y in range(-40, 161, 20) if x]


def scanner_word(x):
    return "midline" if abs(x) < 10 else "right" if x > 0 else "left"


KIDNEY = {"kidney": PAIRS["kidney"]}


@pytest.mark.parametrize(("pairs", "error"), [(PAIRS, 10), (KIDNEY, 15)], ids=["three pairs", "one pair"])
def test_a_body_that_lies_flat_keeps_every_word_that_an_error_of_the_roll_cannot_change(pairs, error):
    for tilt in (-12, -7, -5, 0, 5, 7, 12):
        # Pairs that agree on a roll this small are taken at their word, so a word is lost only where the axes differ.
        doubt = 0 if pairs is PAIRS and abs(tilt) <= 7.5 else error
        for (x, y, _), side in zip(AROUND, body(AROUND, tilt=tilt, pairs=pairs)):
            beside = np.degrees(np.arctan2(abs(x), abs(y)))  # how far off the line through the spine to the front
            assert side in {scanner_word(x), "midline", None}, (tilt, x, y)
            if beside > abs(tilt) + doubt + 0.1:
                assert side == scanner_word(x), (tilt, x, y)


@pytest.mark.parametrize(("pairs", "tilt"), [(PAIRS, 0), (PAIRS, 5), (PAIRS, -5), (PAIRS, 10), (PAIRS, -10), (KIDNEY, 15), (KIDNEY, -15)])
def test_no_roll_gives_the_other_side_but_for_the_known_limit(pairs, tilt):
    """Every 5 degrees, also where the organs' own error and the roll add up, against the known side.

    The known limit: several pairs agree on a roll of at most 7.5 degrees, all are off the same way, and the lesion
    is nearer the midline than that error reaches. Giving no side there would cost bodies that lie flat a tenth of
    their words.
    """
    limit = set()
    for roll in range(-180, 181, 5):
        for (x, y, _), side in zip(AROUND, body(AROUND, rotation((0, 0, 1), roll), pairs=pairs, tilt=tilt)):
            if side == ("left" if x > 0 else "right"):
                assert pairs is PAIRS and abs(roll + tilt) <= 7.5, (roll, x, y)
                assert abs(x) < abs(y) * np.tan(np.radians(abs(tilt))), (roll, x, y)
                limit.add(roll)
            # A lesion well to one side has its side, so unknown is no way out.
            if abs(x) >= 60 and abs(y) <= (100 if abs(tilt) <= 10 else 60):
                assert side == scanner_word(x), (roll, x, y)
    # The rolls it happens at, so that the limit can neither grow nor go unnoticed.
    known = {(4, 5): {-10, -5}, (4, -5): {5, 10}, (4, 10): {-15, -10, -5}, (4, -10): {5, 10, 15}}
    assert limit == known.get((len(pairs), tilt), set())


@pytest.mark.parametrize("sign", [-1, 1])
def test_a_roll_that_the_organs_hide_gives_no_side_near_the_midline(sign):
    """The organs' error takes part of the roll away, so their axis and the scanner's agree on the wrong side."""
    ahead = (("colon", (0, 70, -40)),)
    assert body([(12 * sign, 100, -10)], rotation((0, 0, 1), 30 * sign), tilt=-15 * sign, pairs=KIDNEY, front=ahead) == [None]
    assert body([(12 * sign, 160, -10)], rotation((0, 0, 1), 15 * sign), tilt=-5 * sign) == ["midline"]


@pytest.mark.parametrize("roll", [0, 90, 150, 180, -170])
def test_names_a_model_swapped_do_not_give_the_wrong_side(roll):
    """TotalSegmentator took left for right in public scans turned by 180 degrees. Then the organs lie behind the spine."""
    assert set(body(AROUND, rotation((0, 0, 1), roll), swapped=True)) == {None}


@pytest.mark.parametrize("axis", [(0, 1, 0), (1, 0, 0)])
def test_a_body_recorded_head_for_feet_has_no_side(axis):
    assert set(body(AROUND, rotation(axis, 180))) == {None}


def test_the_midline_follows_a_curved_spine_in_a_rolled_body():
    def curve(z):
        return 30 * np.sin(z / 60)

    points = [(curve(-20) + x, 40, -20) for x in (-30, 0, 30)]
    for roll in (0, 40, 130, -90):
        assert body(points, rotation((0, 0, 1), roll), spine=curve) == ["left", "midline", "right"]


def test_the_side_is_unknown_when_nothing_tells_the_roll():
    """The scanner's own axis is never taken instead, because the lesion would be on the wrong side in a rolled body."""
    point = [(40, 40, -75)]
    assert body(point) == body(point, pairs={"kidney": PAIRS["kidney"]}) == ["right"]
    assert body(point, pairs={}) == body(point, front=()) == [None]


def test_an_organ_that_is_missing_or_cut_off_does_not_tell_the_roll():
    made = torso([Lesion("liver_segment_4", 12.0, (25, 0, -50))], half=ROLLED, roll=50)
    spine = {name: mask for name, mask in made.organs.items() if name.startswith("vertebrae") or name in {"liver", "small_bowel"}}
    left, right = made.organs["kidney_left"], made.organs["kidney_right"]
    assert place(made, organs=spine | {"kidney_left": left, "kidney_right": right}).candidates[0].side == "right"
    assert place(made, organs=spine | {"kidney_left": left}).candidates[0].side is None
    # A speck where a model saw a kidney that is not there, and a kidney of which the scan holds one end.
    speck, end = np.zeros_like(right), right.copy()
    speck[10:13, 10:13, 10:13] = True
    end[:, :, int(np.median(np.argwhere(right)[:, 2])) - 4 :] = False
    for part in (speck, end):
        assert place(made, organs=spine | {"kidney_left": left, "kidney_right": part}).candidates[0].side is None


def test_pairs_that_contradict_each_other_give_no_side():
    scene = Scene([], np.eye(4), (1, 1, 1))
    scene.vertebra("L1", (0, 0, 0), -13, 13)
    scene.organ("colon", (0, 70, 0), 1000)
    scene.candidates = [Candidate([], None, centroid_ras=np.array([60.0, 10.0, 0.0]))]
    for name, x, y in (("kidney", 60, 0), ("hip", 0, 70)):
        scene.organ(f"{name}_left", (-x, -y, 0), 1000)
        scene.organ(f"{name}_right", (x, y, 0), 1000)
    scene.settle_sides()
    assert scene.candidates[0].side is None
    # A third settles which of them is right.
    scene.organ("rib_left_12", (-80, -5, 0), 1000)
    scene.organ("rib_right_12", (80, 5, 0), 1000)
    scene.settle_sides()
    assert scene.candidates[0].side == "right"


def test_a_twisted_body_is_read_at_the_lesions_own_level():
    """On the side, the hips can be rolled further than the chest."""
    scene = Scene([], np.eye(4), (1, 1, 1))
    scene.organ("heart", rotation((0, 0, 1), 20) @ (0, 70, 150), 1000)
    scene.organ("colon", rotation((0, 0, 1), 80) @ (0, 70, -50), 1000)
    for level, z, roll, ribs in (("T8", 200, 20, (6, 7, 8)), ("L5", -100, 80, (10, 11, 12))):
        scene.vertebra(level, (0, 0, z), z - 13, z + 13)
        for rib in ribs:
            across = rotation((0, 0, 1), roll) @ (80, 0, 0)
            scene.organ(f"rib_left_{rib}", -across + (0, 0, z + rib), 1000)
            scene.organ(f"rib_right_{rib}", across + (0, 0, z + rib), 1000)
        scene.candidates += [Candidate([], None, centroid_ras=rotation((0, 0, 1), roll) @ (x, 60, 0) + (0, 0, z)) for x in (-45, 45)]
    scene.settle_sides()
    assert [candidate.side for candidate in scene.candidates] == ["left", "right"] * 2


# ---------------------------------------------------------------- merging


def test_marks_of_one_lesion_from_two_sources_are_one_candidate_naming_both():
    made = torso([Lesion(*item) for item in THREE])
    truth = made.truth > 0
    scene = place(made, {"voxtell": truth, "liver_lesions": np.roll(truth & (made.truth < 3), 1, axis=0)})
    assert sorted(candidate.sources for candidate in scene.candidates) == [["voxtell"], ["voxtell", "liver_lesions"], ["voxtell", "liver_lesions"]]


def test_a_mark_inside_a_larger_one_is_the_same_lesion():
    made = torso([Lesion("liver_segment_7", 30.0)])
    small = torso([Lesion("liver_segment_7", 16.0)]).truth > 0
    scene = place(made, {"a": made.truth > 0, "b": small})
    assert [candidate.sources for candidate in scene.candidates] == [["a", "b"]]


def test_a_mark_over_two_lesions_of_another_source_hides_neither():
    made = torso([Lesion("liver_segment_5", 14.0), Lesion("liver_segment_6", 14.0)])
    both = np.zeros(made.shape, bool)
    found = np.argwhere(made.truth > 0)
    both[tuple(slice(a, b + 1) for a, b in zip(found.min(axis=0), found.max(axis=0)))] = True
    scene = place(made, {"finder": made.truth > 0, "blob": both})
    assert sorted(candidate.sources for candidate in scene.candidates) == [["blob"], ["finder"], ["finder"]]


def test_one_source_never_joins_its_own_marks():
    made = torso([Lesion("liver_segment_7", 30.0)])
    whole = made.truth > 0
    middle = int(np.argwhere(whole)[:, 0].mean())
    halves = whole.copy()
    halves[middle] = False
    scene = place(made, {"whole": whole, "halves": halves})
    assert len(scene.candidates) == 3 or sorted(len(c.marks) for c in scene.candidates) == [1, 2]
    assert all(len(set(candidate.sources)) == len(candidate.sources) for candidate in scene.candidates)


def test_the_size_shown_is_one_a_source_drew_not_a_union():
    made = torso([Lesion("liver_segment_7", 20.0)])
    truth = made.truth > 0
    moved = np.roll(truth, 2, axis=0)
    alone = place(made).candidates[0].slice_mm
    assert place(made, {"a": truth, "b": moved}).candidates[0].slice_mm == pytest.approx(alone)


def test_specks_are_counted_and_an_empty_mask_gives_nothing():
    mask = np.zeros((20, 20, 20), bool)
    assert split("a", mask) == ([], 0)
    mask[2, 2, 2] = mask[8, 8, 8] = True
    mask[12:15, 12:15, 12] = True
    marks, small = split("a", mask)
    assert (len(marks), small) == (1, 2)
    assert merge([]) == [] and Scene([], np.eye(4), mask.shape).candidates == []


def test_a_mark_is_the_piece_the_refine_tool_would_take(tmp_path):
    """Pieces touching only at an edge or a corner are separate, as 3DScan's keep and remove component have them."""
    ct = nib.Nifti1Image(np.zeros((12, 12, 12), np.int16), np.diag([2.0, 2.0, 2.0, 1.0]))
    ct.header.set_xyzt_units("mm")
    nib.save(ct, tmp_path / "ct.nii.gz")
    mask = np.zeros(ct.shape, bool)
    mask[2:5, 2:5, 2:5] = mask[5:8, 5:8, 5:8] = mask[5:8, 2:5, 8:10] = True
    imaging._save_mask(mask, ct, tmp_path / "mask.nii.gz")
    marks, small = split("a", mask)
    assert (len(marks), small) == (3, 0)
    for mark in marks:
        seed = (np.argwhere(mark.mask)[0] + mark.low) * 2.0
        imaging.refine_mask(tmp_path / "ct.nii.gz", tmp_path / "mask.nii.gz", tmp_path / "kept.nii.gz", {"type": "keep_component", "seed_ras": seed.tolist()})
        kept = np.zeros(ct.shape, bool)
        kept[tuple(slice(a, b) for a, b in zip(mark.low, mark.high))] = mark.mask
        np.testing.assert_array_equal(imaging._binary(tmp_path / "kept.nii.gz")[0], kept)


def test_saved_marks_come_back_on_the_scan_grid(tmp_path):
    made = torso([Lesion(*item) for item in THREE], kind="oblique")
    scene = place(made)
    save_marks(tmp_path / "marks.npz", [candidate.shown for candidate in scene.candidates])
    back = sum(load_mark(tmp_path / "marks.npz", index, made.shape) for index in range(3))
    np.testing.assert_array_equal(back, made.truth > 0)
    with pytest.raises(IndexError):
        load_mark(tmp_path / "marks.npz", 3, made.shape)
    with pytest.raises(ValueError, match="does not fit"):
        load_mark(tmp_path / "marks.npz", 0, (4, 4, 4))


# ---------------------------------------------------------------- ranking


def test_every_candidate_stays_in_the_list_best_first():
    scene = place(torso([Lesion(*item) for item in THREE]))
    for text in ("11 mm lesion in the left kidney", "40 mm lesion in the spleen", "no lesion", "gibberish", "Nodule."):
        ranked, _ = ask(text, scene)
        assert len(ranked) == 3, text
    assert first("11 mm lesion in the left kidney", scene)[:2] == ("kidney_left", "strong")
    # Nothing is there, so the list still answers, and says how weak its best is.
    assert first("40 mm lesion in the spleen", scene)[1] == "weak"
    assert ask("9 mm lesion", place(torso([]), {"finder": np.zeros(torso([]).shape, bool)})) == (
        [],
        ["A size and a place together tell lesions apart best. The text gives only one of them."],
    )


def test_strength_says_what_the_text_leaves_open():
    scene = place(torso([Lesion(*item) for item in THREE]))
    assert first("lesion in the left kidney", scene)[1] == "possible"  # nothing checks the size
    assert first("11 mm lesion", scene)[1] == "possible"  # nothing checks the place
    assert first("subcapsular 11 mm lesion in the left kidney", scene)[1] == "possible"  # a word was not understood
    assert first("no 11 mm lesion in the left kidney", scene)[1] == "possible"  # it may not be there


def test_equal_lesions_are_both_shown_as_fitting():
    scene = place(torso([Lesion("liver_segment_5", 14.0), Lesion("liver_segment_7", 14.0), Lesion("kidney_left", 11.0)]))
    ranked, notes = ask("14 mm lesion in the right hepatic lobe", scene)
    assert [strength for _, _, strength in ranked] == ["strong", "strong", "weak"]
    assert any("2 candidates fit everything" in note for note in notes)
    assert first("14 mm lesion in liver segment VII", scene)[:2] == ("liver_segment_7", "strong")


def test_an_organ_that_was_not_segmented_is_not_checked_and_not_absent():
    made = torso([Lesion(*item) for item in THREE])
    scene = place(made, organs={name: mask for name, mask in made.organs.items() if name != "kidney_left"})
    where, strength, checks, _ = first("11 mm lesion in the left kidney", scene)
    assert strength == "possible" and checks == {"size": "fits", "region": "not_checked"}
    # Lying in another organ settles it: neither liver lesion is the kidney's.
    assert [strength for _, _, strength in ask("11 mm lesion in the left kidney", scene)[0]] == ["possible", "weak", "weak"]


def test_a_missing_kidney_mask_never_lets_the_other_kidney_pass():
    made = torso([Lesion("kidney_right", 12.0)])
    scene = place(made, organs={"kidney_right": made.organs["kidney_right"]})
    assert first("12 mm lesion in the left kidney", scene)[1:3] == ("weak", {"size": "fits", "region": "does_not_fit"})


def test_the_liver_alone_says_nothing_about_its_segments():
    made = torso([Lesion("liver_segment_7", 14.0)])
    scene = place(made, organs={"liver": made.organs["liver"]})
    assert first("14 mm lesion in segment VII", scene)[2]["region"] == "not_checked"
    segments = {name: mask for name, mask in made.organs.items() if name.startswith("liver_segment")}
    assert first("14 mm liver lesion", place(made, organs=segments))[2]["region"] == "fits"


def test_whole_lungs_stand_in_for_lobes_only_where_they_can():
    made = torso([Lesion("lung_lower_lobe_left", 12.0)], part="chest")
    left = made.organs["lung_upper_lobe_left"] | made.organs["lung_lower_lobe_left"]
    scene = place(made, organs={"lung_left": left, "lung_right": made.organs["lung_upper_lobe_right"]})
    assert first("12 mm nodule in the left lung", scene)[2]["region"] == "fits"
    assert first("12 mm nodule in the left lower lobe", scene)[2]["region"] == "not_checked"
    assert first("12 mm nodule in the right lower lobe", scene)[2]["region"] == "does_not_fit"


def test_rank_reads_the_count_and_still_answers_when_it_differs():
    scene = place(torso([Lesion("liver_segment_5", 14.0), Lesion("liver_segment_8", 24.0), Lesion("kidney_left", 11.0)]))
    assert first("the smaller of two lesions in the right hepatic lobe", scene)[:2] == ("liver_segment_5", "strong")
    assert first("the larger of two lesions in the right hepatic lobe", scene)[:2] == ("liver_segment_8", "strong")
    where, strength, checks, notes = first("the largest of three lesions in the right hepatic lobe", scene)
    assert (where, strength, checks["rank"]) == ("liver_segment_8", "possible", "not_checked")
    assert any("counts 3 lesions there, and the sources marked 2" in note for note in notes)


def test_false_specks_do_not_become_the_smaller_of_two():
    lesions = [
        Lesion("lung_lower_lobe_right", 20.0),
        Lesion("lung_lower_lobe_right", 13.0, (80, -30, -65)),
        Lesion("lung_lower_lobe_right", 6.0, (60, -45, -5)),
    ]
    scene = place(torso(lesions, part="chest"))
    ranked, _ = ask("the smaller of two nodules in the right lower lobe", scene)
    assert abs(ranked[0][0].slice_mm - lesions[1].size) < 2.5


def test_density_and_hu_are_checked_only_with_a_ct():
    made = torso([Lesion("liver_segment_7", 24.0)])
    checks = first("24 mm hypodense lesion in segment 7, 60 HU", place(made))[2]
    assert checks["density"] == checks["hu"] == "fits"
    assert first("24 mm hyperdense lesion in segment 7", place(made))[1] == "weak"
    checks = first("24 mm hypodense lesion in segment 7, 60 HU", place(made, values=False))[2]
    assert checks["density"] == checks["hu"] == "not_checked"


def test_a_vertebral_level_and_a_slice_number():
    scene = place(torso([Lesion(*item) for item in THREE]))
    assert first("11 mm lesion at the level of L4", scene)[2] == {"size": "fits", "level": "fits"}
    assert first("11 mm lesion in the left kidney (image 30)", scene)[1:3] == ("possible", {"size": "fits", "region": "fits", "image": "not_checked"})


def test_an_organ_mask_with_a_hole_at_the_lesion_still_places_it():
    made = torso([Lesion(*item) for item in THREE])
    scene = place(made, organs={name: mask & (made.truth == 0) for name, mask in made.organs.items()})
    assert first("11 mm lesion in the left kidney", scene)[:2] == ("kidney_left", "strong")


def test_several_stated_sizes_are_each_tried():
    scene = place(torso([Lesion(*item) for item in THREE]))
    ranked, _ = ask("lesions of 11 mm and 24 mm", scene)
    verdicts = [[verdict for fact, (verdict, _) in checks if fact.kind == "size"] for _, checks, _ in ranked]
    assert verdicts[:2] == [["fits"], ["fits"]] and all(len(found) == 1 for found in verdicts)


def test_two_touching_lesions_in_one_mark_are_flagged():
    made = torso([Lesion("liver_segment_7", 22.0, (75, -16, 42)), Lesion("liver_segment_7", 22.0, (54, -16, 42))])
    scene = place(made)
    assert len(scene.candidates) == 1 and scene.candidates[0].several
    assert not place(torso([Lesion("liver_segment_7", 24.0)])).candidates[0].several


def brute_distance(mask, basis):
    inside, outside = np.argwhere(mask) @ basis.T, np.argwhere(~mask) @ basis.T
    return np.sqrt(((inside[:, None] - outside[None]) ** 2).sum(axis=2)).min(axis=1)


@pytest.mark.parametrize("kind", GRIDS)
def test_distances_and_diameters_are_exact_on_every_grid(kind):
    """Both take shortcuts, so they are checked against every pair of voxels."""
    rng = np.random.default_rng(5)
    basis = torso([], kind=kind, spacing=(1.0, 1.5, 3.0)).affine[:3, :3]
    for _ in range(4):
        mask = np.zeros((11, 12, 10), bool)
        mask[2:9, 2:10, 2:8] = rng.random((7, 8, 6)) < 0.55
        np.testing.assert_allclose(_distance(mask, basis)[mask], brute_distance(mask, basis), atol=1e-6)
        ring = _distance(~mask, basis, 4.0)
        np.testing.assert_allclose(ring[~mask], np.minimum(brute_distance(~mask, basis), 4.0), atol=1e-6)
        points = np.argwhere(mask) @ basis.T
        longest = np.sqrt(((points[:, None] - points[None]) ** 2).sum(axis=2)).max()
        length, width = _diameter(mask, basis)
        assert length - width / 2 == pytest.approx(longest)


@pytest.mark.parametrize("tilt", [0, 15])
def test_one_lesion_on_thick_slices_is_not_called_several(tilt):
    """Its deeper voxels meet only at corners here, which counted by shared faces made two parts of one ellipsoid."""
    basis = np.diag([0.8, 0.8, 5.0])
    ijk = np.stack(np.meshgrid(np.arange(44), np.arange(44), np.arange(9), indexing="ij"))
    points = np.tensordot(basis, ijk, 1) - np.array([17.2, 17.2, 20.0])[:, None, None, None]
    own = rotation((1, 0, 0), tilt) @ rotation((0, 0, 1), 30)
    form = own @ np.diag(1 / np.array([8.0, 5.6, 5.6]) ** 2) @ own.T
    assert not _several(np.einsum("ij,iabc,jabc->abc", form, points, points) <= 1, basis)


def test_a_mark_as_large_as_an_organ_is_measured_quickly():
    """A model that floods the liver is a result to show, not one that hangs the search."""
    import time

    ijk = np.stack(np.meshgrid(*(np.arange(n) for n in (220, 180, 200)), indexing="ij"))
    flood = sum(((ijk[axis] - centre) / semi) ** 2 for axis, (centre, semi) in enumerate(((110, 100), (90, 80), (100, 90)))) < 1
    started = time.process_time()
    scene = Scene(merge(split("a", flood)[0]), np.diag([-0.8, -0.8, 1.0, 1.0]), flood.shape, np.zeros(flood.shape, np.int16))
    assert abs(scene.candidates[0].slice_mm - 160) < 2 and time.process_time() - started < 60


def test_a_mark_at_the_scan_edge_is_flagged():
    mask = np.zeros((30, 30, 30), bool)
    mask[0:6, 10:16, 10:16] = True
    assert Scene(merge(split("a", mask)[0]), np.eye(4), mask.shape).candidates[0].cut_off


def test_a_repeat_gives_the_same_order():
    scene = place(torso([Lesion("liver_segment_5", 14.0), Lesion("liver_segment_7", 14.0)]))
    order = [id(row[0]) for row in ask("Nodule.", scene)[0]]
    scene.candidates.reverse()
    assert [id(row[0]) for row in ask("Nodule.", scene)[0]] == order
