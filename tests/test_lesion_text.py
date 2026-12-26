"""Reading a written finding into checkable facts. Hand-written sentences; the first five are printed in arXiv:2612.26666."""

import math

import pytest

from scan3d.lesion_text import LIVER_LOBE, LUNG, read_finding


def size(finding):
    value = finding.get("size")
    return value[0] if value and value[0] == value[1] else value


def region(finding):
    value = finding.get("region")
    return value and set(value[0])


CLEAN, UNREAD, NOTED = "clean", "unread", "noted"
READS = [
    ("Contrast-enhancing metastasis measuring 9 x 8 mm in the cerebellar vermis.", {"size": 9}, UNREAD),
    ("Liver metastasis in the medial right hepatic lobe.", {"region": 4}, UNREAD),
    ("Hypervascular lesion suspicious for HCC in liver segment V/VI", {"region": 2}, CLEAN),
    ("Contrast-enhancing brain metastasis of 8 mm, the smaller of two lesions in the right frontal lobe.", {"size": 8, "rank": (-1, 2)}, UNREAD),
    ("Two hypervascular liver lesions in segments V/VI and VII/VIII are suspicious for multifocal hepatocellular carcinoma (HCC).", {"region": 4}, NOTED),
    ("the 9 mm lesion in the left lobe", {"size": 9, "region": 5}, CLEAN),
    ("6 mm RLL nodule", {"size": 6, "region": 1}, CLEAN),
    ("1.2 cm hypodense lesion in hepatic segment IVa", {"size": 12, "region": 1, "density": -1}, CLEAN),
    ("Solid nodule in the left lower lobe, 11 mm (image 45).", {"size": 11, "region": 1, "image": 45}, CLEAN),
    ("The largest of multiple liver metastases measures 34 x 28 mm.", {"rank": (1, None), "size": 34, "region": 1}, CLEAN),
    ("Right renal cyst measuring 2.5 cm, 8 HU.", {"size": 25, "region": 1, "hu": 8}, CLEAN),
    ("14 mm lesion at the level of L1", {"size": 14, "level": "L1"}, CLEAN),
    ("Second largest nodule in the right lung, 7 mm", {"rank": (2, None), "size": 7, "region": 3}, CLEAN),
    ("Left-sided 5 mm nodule", {"side": "left", "size": 5}, CLEAN),
    ("the larger of two nodules in the right lower lobe", {"rank": (1, 2), "region": 1}, CLEAN),
    ("9 mm lesion in segment VI", {"size": 9, "region": 1}, CLEAN),
    ("8 mm nodule in the spleen", {"size": 8, "region": 1}, CLEAN),
    ("fat-containing lesion, -40 HU, in the left kidney", {"hu": -40, "region": 1}, UNREAD),
    ("No liver lesion.", {"region": 1}, NOTED),
    ("Previously described 9 mm nodule in the right upper lobe has resolved.", {"size": 9, "region": 1}, NOTED),
    ("9 mm nodule in the right upper lobe, previously 6 mm.", {"size": 9, "region": 1}, NOTED),
    ("Multiple pulmonary nodules measuring up to 8 mm.", {"size": (0, 8), "region": 5}, NOTED),
    ("Nodules of 6 mm and 9 mm in the right lower lobe.", {"region": 1}, NOTED),
    ("Nodule.", {}, NOTED),
    ("Lesion in the left middle lobe, 8 mm.", {"size": 8, "region": 2}, NOTED),
    ("Subcapsular 10 mm lesion in the right hepatic lobe", {"size": 10, "region": 4}, UNREAD),
    ("10 mm nodule 15 mm from the pleura in the right upper lobe", {"size": 10, "region": 1}, UNREAD),
    ("<5 mm nodule in the left upper lobe", {"size": (0, 5), "region": 1}, CLEAN),
    ("cyst of more than 2 cm in the right kidney", {"size": (20, math.inf), "region": 1}, CLEAN),
    ("Right-sided liver lesion of 12 mm", {"size": 12, "region": 1}, UNREAD),
]


@pytest.mark.parametrize("text, facts, state", READS, ids=[row[0][:50] for row in READS])
def test_reads_what_it_understands_and_names_the_rest(text, facts, state):
    finding = read_finding(text)
    assert (NOTED if finding.notes else UNREAD if finding.unread else CLEAN) == state, (finding.notes, finding.unread)
    for kind, expected in facts.items():
        found = {"size": size, "region": lambda f: len(region(f) or ())}.get(kind, lambda f, kind=kind: f.get(kind))(finding)
        assert found == expected, kind


@pytest.mark.parametrize(
    "text, names",
    [
        ("9 mm nodule in the lingula", {"lung_upper_lobe_left"}),
        ("lingular nodule, 9 mm", {"lung_upper_lobe_left"}),
        ("12 mm lesion in the caudate lobe", {"liver_segment_1"}),
        ("12 mm lesion in the left lateral section", {"liver_segment_2", "liver_segment_3"}),
        ("12 mm lesion in the right posterior sector of the liver", {"liver_segment_6", "liver_segment_7"}),
        ("12 mm lesion in the right anterior hepatic section", {"liver_segment_5", "liver_segment_8"}),
        ("3 mm focus in the caudate nucleus", None),
    ],
)
def test_the_names_radiologists_use_for_parts_of_a_lobe(text, names):
    finding = read_finding(text)
    assert region(finding) == names
    assert finding.unread == ([] if names else ["caudate", "nucleus"])


def test_the_words_come_back_as_the_reader_typed_them():
    finding = read_finding("Subcapsular 9 MM Lesion in Segment VI, near the Gerota fascia")
    assert [(fact.kind, fact.words) for fact in finding.facts] == [("size", "9 MM"), ("region", "Segment VI")]
    assert finding.unread == ["Subcapsular", "near", "Gerota", "fascia"]


def test_words_in_other_scripts_are_listed_as_not_understood():
    assert read_finding("9 mm lesion in the liver, осмотр повторить").unread == ["осмотр", "повторить"]
    # Lowering this letter changes the text's length, which must not shift the words.
    assert read_finding("İleum 9 mm lesion in the liver").get("size") == (9, 9)


def test_appearance_words_are_listed_apart_because_no_mask_confirms_them():
    finding = read_finding("9 mm spiculated solid nodule in the right upper lobe")
    assert finding.unchecked == ["spiculated", "solid"] and not finding.unread


def test_an_earlier_size_is_set_aside_and_said_so():
    finding = read_finding("9 mm nodule in the right upper lobe, previously 6 mm")
    assert [fact.value for fact in finding.facts if fact.kind == "size"] == [(9, 9)]
    assert any("6 mm" in note for note in finding.notes)
    assert size(read_finding("increased from 6 mm to 9 mm, nodule in the right upper lobe")) == 9
    # With no other size, the past tense is this lesion's.
    assert size(read_finding("the lesion was 9 mm")) == 9


def test_the_sides_are_never_swapped():
    for side, other in (("left", "right"), ("right", "left")):
        assert region(read_finding(f"9 mm lesion in the {side} kidney")) == {f"kidney_{side}"}
        assert region(read_finding(f"9 mm nodule in the {side} upper lobe")) == {f"lung_upper_lobe_{side}"}
        assert region(read_finding(f"9 mm nodule in the {side} lung")) == set(LUNG[side])
        assert region(read_finding(f"9 mm lesion in the {side} hepatic lobe")) == set(LIVER_LOBE[side])
        assert read_finding(f"9 mm nodule on the {side}").get("side") == side
        assert not any(name.endswith(other) for name in read_finding(f"{side} adrenal nodule").places)
    assert region(read_finding("RUL nodule")) == {"lung_upper_lobe_right"} and region(read_finding("LUL nodule")) == {"lung_upper_lobe_left"}


def test_a_side_of_the_liver_is_not_guessed():
    """Segment IV is in the left lobe and right of the midline, so "left" could mean either."""
    finding = read_finding("9 mm lesion on the left of the liver")
    assert finding.get("side") is None and "left" in finding.unread


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1,5 cm lesion in segment VI", (15, 15)),
        ("0,9 cm nodule in the RUL", (9, 9)),
        ("1,5 x 2,0 cm lesion in segment VI", (20, 20)),
        ("1.5 x 2 cm lesion in segment VI", (20, 20)),
        ("15 mm x 2 cm lesion in segment VI", (20, 20)),
        ("1.5cm x 9mm lesion in segment VI", (15, 15)),
        ("lesion smaller than 5 mm in segment VI", (0, 5)),
        ("lesion larger than 2 cm in segment VI", (20, math.inf)),
        ("≤5 mm nodule in the RUL", (0, 5)),
        ("≥ 2 cm lesion in segment VI", (20, math.inf)),
        ("9 mm posterior right lower lobe nodule", (9, 9)),
    ],
)
def test_a_size_is_read_in_the_units_and_bounds_it_is_written_in(text, expected):
    finding = read_finding(text)
    assert [fact.value for fact in finding.facts if fact.kind == "size"] == [expected]
    # No digit of it is left over, and "smaller than" is not "the smallest".
    assert not any(any(char.isdigit() for char in word) for word in finding.unread) and finding.get("rank") is None
    assert finding.places


def test_a_comma_between_segment_numbers_is_a_list():
    finding = read_finding("lesion in segments 5,6, 12 mm")
    assert region(finding) == {"liver_segment_5", "liver_segment_6"} and size(finding) == 12
    finding = read_finding("lesion in segment 5,6 mm")
    assert region(finding) == {"liver_segment_5"} and size(finding) == 6


def test_a_typeset_minus_is_a_minus():
    assert read_finding("lesion of \u221240 HU in the left kidney").get("hu") == -40
    # A comma of thousands is not read, rather than read as 200.
    finding = read_finding("lesion of 1,200 HU in the left kidney")
    assert finding.get("hu") is None and "200" in finding.unread


@pytest.mark.parametrize(
    "text, rank, unread",
    [
        ("12 mm lesion in segment VI, larger than before", None, "larger"),
        ("The lesion in segment VI is now larger, 12 mm", None, "larger"),
        ("9 mm lesion in segment VI in its largest extent", None, None),
        ("the larger lesion in segment VI", (1, None), None),
        ("larger of two lesions in segment VI", (1, 2), None),
        ("2nd largest nodule in the right lung", (2, None), None),
        ("third largest nodule in the right lung", (3, None), None),
    ],
)
def test_a_comparison_with_its_own_past_is_not_a_rank(text, rank, unread):
    finding = read_finding(text)
    assert finding.get("rank") == rank and (unread is None or unread in finding.unread)


def test_an_mr_weighting_or_a_stage_is_not_a_vertebra():
    for text in (
        "T2 hyperintense 9 mm lesion in segment VI",
        "T1-hypointense 9 mm lesion",
        "9 mm lesion, bright on T2",
        "hyperintense at T2-weighted imaging",
        "T2 tumour, 30 mm",
    ):
        finding = read_finding(text)
        assert finding.get("level") is None and any("T" in word for word in finding.unread), text
    assert [read_finding(f"9 mm nodule {place}").get("level") for place in ("at T2", "at the level of T1", "in the T2 vertebra", "at T5", "near L1")] == [
        "T2",
        "T1",
        "T2",
        "T5",
        "L1",
    ]


def test_a_segment_or_lobe_of_another_organ_is_not_the_livers():
    for text in ("9 mm nodule in segment 6 of the right lower lobe", "9 mm nodule, segment 6, RLL"):
        finding = read_finding(text)
        assert region(finding) == {"lung_lower_lobe_right"} and finding.organ == "lung" and "segment" in finding.unread
    assert "liver_segment_6" in read_finding("lung nodule and a cyst in liver segment 6").places
    # Roman figures are the liver's, whatever else the sentence names.
    assert "liver_segment_6" in read_finding("9 mm lesion in segment VI. Lungs clear.").places
    assert region(read_finding("9 mm lesion in the left hemiliver")) == set(LIVER_LOBE["left"])
    for organ, name in (("thyroid", "thyroid_gland"), ("prostate", "prostate")):
        finding = read_finding(f"9 mm nodule in the left lobe of the {organ}")
        assert finding.places == {name} and finding.get("side") == "left"


def test_a_range_of_segments_holds_those_between():
    assert region(read_finding("lesion in segments V-VIII")) == {f"liver_segment_{n}" for n in (5, 6, 7, 8)}
    assert region(read_finding("lesion in segments 2 to 4")) == {f"liver_segment_{n}" for n in (2, 3, 4)}
    # One segment "5/8" or "5-8" is the border of two.
    assert region(read_finding("lesion in segment 5-8")) == {"liver_segment_5", "liver_segment_8"}
    # A count in other numerals is not a segment.
    finding = read_finding("lesion in segment VI and 2 cysts")
    assert region(finding) == {"liver_segment_6"} and "2" in finding.unread


def test_two_places_that_no_lesion_can_share_are_said_so():
    two = ("9 mm lesion in segment VI and a nodule in the liver segment II", "9 mm nodule, RLL and LLL", "9 mm lesion in the liver and the spleen")
    for text in two:
        assert any("more than one place" in note for note in read_finding(text).notes), text
    for text in (
        "9 mm lesion in the right hepatic lobe, segment VI",
        "9 mm nodule in the lingula of the left upper lobe",
        "9 mm nodule in the RLL of the right lung",
    ):
        assert not read_finding(text).notes, text
    assert read_finding("9 mm lesion in segment VI, none in segment VII").notes


def test_the_organ_and_the_noun_choose_what_a_model_is_asked_for():
    assert [read_finding(text).organ for text in ("lesion in segment 6", "RLL nodule", "left renal cyst", "9 mm lesion")] == ["liver", "lung", "kidney", None]
    assert read_finding("lesion between the liver and the right kidney").organ is None
    assert [read_finding(f"9 mm {noun}").noun for noun in ("cyst", "nodule", "tumour", "focus")] == ["cyst", "nodule", "tumor", "lesion"]


@pytest.mark.parametrize("text", ["", "   ", "()", "9", "mm", "x" * 500, "segment", "9 x mm", "\u202e9 mm", "1.2.3 mm lesion"])
def test_odd_text_never_fails(text):
    read_finding(text)
