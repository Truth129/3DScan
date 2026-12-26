"""Candidates measured, placed, merged and ranked, on every kind of grid. Synthetic masks only."""

import nibabel as nib
import numpy as np
import pytest

from scan3d import imaging
from scan3d.lesion_candidates import Scene, _diameter, _distance, _several, load_mark, merge, save_marks, slice_axis, split
from scan3d.lesion_ranking import rank
from scan3d.lesion_text import read_finding
from lesion_phantom import GRIDS, Lesion, rotation, torso

THREE = (("liver_segment_4", 14.0), ("liver_segment_7", 24.0), ("kidney_left", 11.0))


def place(made, sources=None, organs=None, values=True):
    marks = [mark for name, mask in (sources or {"finder": made.truth > 0}).items() for mark in split(name, mask)[0]]
    scene = Scene(merge(marks), made.affine, made.shape, made.values if values else None)
    for name, mask in (made.organs if organs is None else organs).items():
        scene.place(name, mask)
        if name.startswith("vertebrae_") and mask.any():
            points = np.argwhere(mask) @ made.affine[:3, :3].T + made.affine[:3, 3]
            scene.vertebra(name.removeprefix("vertebrae_"), points.mean(axis=0), points[:, 2].min(), points[:, 2].max())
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
    """The patient lies 75 mm off centre, so both kidneys have x > 0, and no kidney mask gives the side."""
    made = torso([Lesion("kidney_left", 10.0), Lesion("kidney_right", 18.0)], offset=(75, -20, 150))
    scene = place(made, organs={name: mask for name, mask in made.organs.items() if name.startswith("vertebrae")})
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
