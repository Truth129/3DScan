"""Read one written finding into facts a mask can be checked against. Rules only, no model.

Whatever the rules do not understand is listed, never dropped, so a reader sees which words had no
part in the match. A finding can hold patient details: nothing here logs it or puts it in an error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re

LUNG = {side: tuple(f"lung_{lobe}_lobe_{side}" for lobe in lobes) for side, lobes in (("left", ("upper", "lower")), ("right", ("upper", "middle", "lower")))}
LIVER = tuple(f"liver_segment_{n}" for n in range(1, 9))
# The left hepatic lobe reaches across the midline, so a liver lobe is always its segments' masks.
LIVER_LOBE = {"left": tuple(f"liver_segment_{n}" for n in (2, 3, 4)), "right": tuple(f"liver_segment_{n}" for n in (5, 6, 7, 8))}
LIVER_SECTIONS = {"left lateral": (2, 3), "left medial": (4,), "right anterior": (5, 8), "right posterior": (6, 7)}
ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8}

# Places named by one mask each: the words, and the mask's name as TotalSegmentator gives it.
_ORGANS = (
    ("spleen|splenic", "spleen"),
    ("pancreas|pancreatic", "pancreas"),
    ("stomach|gastric", "stomach"),
    ("gall ?bladder", "gallbladder"),
    ("duodenum|duodenal", "duodenum"),
    ("colon|colonic", "colon"),
    ("(?:o?esophagus|o?esophageal)", "esophagus"),
    ("(?:urinary )?bladder", "urinary_bladder"),
    ("prostate|prostatic", "prostate"),
    ("thyroid(?: gland)?", "thyroid_gland"),
    ("brain|cerebral", "brain"),
)


@dataclass(frozen=True)
class Fact:
    """One thing the text states, in the reader's own words.

    `value` by kind: size, (low, high) in mm; region, alternative tuples of mask names, each a full
    description of the place; rank, (place, stated count) with place 1 the largest, 2 the second
    largest, 3 the third and -1 the smallest; side, "left" or "right"; hu, a number; density, -1 or 1; level, a
    vertebra such as "L1"; image, a number.
    """

    kind: str
    value: object
    words: str


@dataclass
class Finding:
    facts: list = field(default_factory=list)
    unread: list = field(default_factory=list)  # words that may tell lesions apart and were not understood
    unchecked: list = field(default_factory=list)  # appearance words no mask can confirm
    notes: list = field(default_factory=list)  # why the text may not describe one lesion on this scan
    noun: str = "lesion"

    def get(self, kind):
        return next((fact.value for fact in self.facts if fact.kind == kind), None)

    @property
    def places(self):
        """Every mask name the text's regions use."""
        return {name for fact in self.facts if fact.kind == "region" for names in fact.value for name in names}

    @property
    def organ(self):
        """The one organ the text names, or None."""
        found = {"liver" if name.startswith("liver") else "lung" if name.startswith("lung") else re.sub(r"_(?:left|right)$", "", name) for name in self.places}
        return found.pop() if len(found) == 1 else None


_NUMBER = r"\d+(?:\.\d+)?"
_UNIT = r"(?P<unit>mm|cm|millimet(?:er|re)s?|centimet(?:er|re)s?)"
# A number as typed. "1,5 cm" has a decimal comma, and "segments 5,6 mm" has a list's.
_TYPED = r"\d+(?:[.,]\d{1,2})?(?!\d)"
_DECIMALS = rf"(?<![\w.,]){_TYPED}(?:\s*(?:mm|cm)?\s*(?:x|by|\*)\s*{_TYPED}){{0,2}}\s*-?\s*(?:mm|cm|millimet|centimet|hu\b|hounsfield)"
_COUNTS = {"two": 2, "three": 3, "four": 4, "five": 5, "2": 2, "3": 3, "4": 4, "5": 5}
_ORDER = {"largest": 1, "larger": 1, "biggest": 1, "bigger": 1, "dominant": 1, "smallest": -1, "smaller": -1}
_ORDINAL = {"second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
_NOUNS = {"nodul": "nodule", "mass": "mass", "metas": "metastasis", "cyst": "cyst", "tumou": "tumor", "tumor": "tumor"}
_NOUN = r"(?:lesions?|nodules?|mass(?:es)?|metastas[ie]s|cysts?|tumou?rs?|foc(?:us|i)|deposits?)"
_PRIOR = r"previous(?:ly)?|prior|formerly|compared|versus|vs|was|were|since|earlier"
_NEGATED = r"no|not|none|nor|neither|without|resolved|absent|negative|excluded|denies|never"
_PLURAL = r"lesions|nodules|masses|metastases|cysts|tumou?rs|foci|deposits|multiple|several|numerous|both|bilateral|few|many|innumerable"
_THAN = "less|smaller|more|greater|larger|bigger"
_UNDER = re.compile(r"[<≤]|less|smaller|under|sub|up to|at most|(?:no|not) (?:more|greater|larger|bigger)")
_OVER = re.compile(r"(?:no|not) (?:less|smaller)")
# Words that make "T2" a weighting or a signal. "T2" is also a vertebra and a tumour's stage.
_SIGNAL = r"\w*intens\w*|weight\w*|signal|bright|dark|sequences?|flair|stage[ds]?"
_LUNG_NAMED = r"lungs?|pulmonary|r[uml]l|l[ul]l|lingula\w*|(?:upper|middle|lower)\s+(?:(?:left|right)\s+)?lobes?"
# Other organs whose left and right halves are called lobes.
_LOBED = "thyroid|prostate|prostatic"
# Words that describe how a lesion looks, or join the sentence. They cannot point to another place.
_APPEARANCE = frozenset(
    """round oval irregular lobulated spiculated smooth circumscribed indistinct solid subsolid cystic necrotic enhancing contrast-enhancing
    contrast rim hypervascular hypovascular suspicious indeterminate benign malignant likely probable probably possible metastatic
    simple complex new stable unchanged hcc carcinoma hepatocellular hemangioma haemangioma adenoma granuloma calcified ground-glass""".split()
)
_JOINING = frozenset(
    """a an the in of at on is are there this that and with for to within measuring measures measured measure about approximately approx ca
    size sized seen noted shows showing demonstrates which it its patient's patients patient lobe side sided by up largest diameter long axis
    axial maximum maximal dimension parenchyma body level image slice series located lies lying lie area region organ one find""".split()
)


def _millimetres(match):
    """The largest of "15 mm x 2 cm". A number without a unit has the unit of the one after it."""
    scale, sizes = 10.0 if match.group("unit").startswith("c") else 1.0, []
    for value, unit in reversed(re.findall(rf"({_NUMBER})\s*(mm|cm)?", match.group("values"))):
        scale = {"mm": 1.0, "cm": 10.0}.get(unit, scale)
        sizes.append(float(value) * scale)
    return max(sizes)


def _decimal(match):
    """A decimal comma as a point, unless the comma is a list's, as in "segments 5,6 mm"."""
    listed = re.search(r"\b(?:segments?|seg\.?|images?|im|slices?|series|levels?)\s*$", match.string[: match.start()])
    return match.group(0) if listed else match.group(0).replace(",", ".")


class _Reader:
    """The text with each understood part blanked out as it is taken, so nothing is read twice."""

    def __init__(self, text):
        self.original = f" {' '.join(text.split())} "
        lowered = self.original.lower().replace("×", "x").replace("’", "'")
        # A typeset minus or dash. As another character it would turn -40 HU into 40.
        lowered = re.sub("[–\u2011\u2212]", "-", lowered)
        # Lowering a few letters changes the length; the words are then given back lowered.
        if len(lowered) != len(self.original):
            self.original = lowered
        self.whole = self.rest = re.sub(_DECIMALS, _decimal, lowered)
        self.finding = Finding()

    def words(self, match):
        return self.original[match.start() : match.end()].strip() or match.group(0).strip()

    def take(self, pattern, use):
        """Blank each match. `use` returning False leaves it in the text for a later rule."""
        for match in list(re.finditer(pattern, self.rest)):
            if use(match) is not False:
                self.rest = self.rest[: match.start()] + " " * (match.end() - match.start()) + self.rest[match.end() :]

    def fact(self, kind, value, match):
        self.finding.facts.append(Fact(kind, value, self.words(match)))

    def unread(self, match):
        self.finding.unread.append(self.words(match))

    def region(self, match, *alternatives):
        self.fact("region", tuple(tuple(names) for names in alternatives), match)

    def read(self):
        finding = self.finding
        if match := re.search(rf"\b(?:{_NEGATED})\b", self.rest):
            finding.notes.append(f"The text says “{match.group(0)}”, so it may describe a lesion that is not there.")
        if match := re.search(rf"\b(?:{_PRIOR})\b", self.rest):
            finding.notes.append(f"The text says “{match.group(0)}”, so part of it may describe another scan.")
        if noun := re.search(rf"\b{_NOUN}\b", self.rest):
            finding.noun = next((name for start, name in _NOUNS.items() if noun.group(0).startswith(start)), "lesion")
        # A distance to a landmark looks like a size, so it is taken out first and left unread.
        # "9 mm posterior nodule" is no distance. "9 mm posterior to the vein" is one.
        landmark = r"from|above|below|deep|(?:anterior|posterior|lateral|medial|superior|inferior|caudal|cranial)\s+(?:to|of)"
        self.take(rf"\b{_NUMBER}\s*-?(?:mm|cm)\s+(?:{landmark})\b[^.,;]*?(?=\s+in\s|[.,;]|\s*$)", self.unread)
        self.rank()
        self.sizes()
        self.take(rf"(?<![\w.])(?<!\d,)(?P<value>-?{_NUMBER})\s*(?:hu|hounsfield(?: units)?)\b", lambda m: self.fact("hu", float(m.group("value")), m))
        self.take(r"\b(?:hypo|low)[- ]?(?:dense|density|attenuating|attenuation)\b", lambda m: self.fact("density", -1, m))
        self.take(r"\b(?:hyper|high)[- ]?(?:dense|density|attenuating|attenuation)\b", lambda m: self.fact("density", 1, m))
        self.take(r"\b(?P<at>(?:(?:at|near|level|level of) )*)(?P<level>[ctl]\d{1,2})\b(?P<spine>\s+(?:vertebra\w*|level))?", self.level)
        self.take(r"\b(?:image|slice|im)\s*(?:number |no\.? |#)?(\d+)\b", lambda m: self.fact("image", int(m.group(1)), m))
        self.regions()
        if match := re.search(rf"\b(?:{_PLURAL})\b", self.rest):
            finding.notes.append(f"The text says “{match.group(0)}”, so it may describe more than one lesion.")
        self.rest = re.sub(rf"\b{_NOUN}\b", lambda m: " " * len(m.group(0)), self.rest)
        for match in re.finditer(r"[^\W_][^\W_'/-]*(?:['/-][^\W_]+)*", self.rest):
            word = match.group(0)
            if word in _APPEARANCE:
                finding.unchecked.append(self.words(match))
            elif word not in _JOINING:
                self.unread(match)
        if not finding.facts:
            finding.notes.append("The text states no size, place or density that can be checked.")
        return finding

    def level(self, match):
        """T1 to T4 are vertebrae only where the text says so: "T2" is a weighting, and "T3 tumour" a stage."""
        level = match.group("level")
        if re.fullmatch("t[1-4]", level) and (re.search(rf"\b(?:{_SIGNAL})\b", self.whole) or not (match.group("at") or match.group("spine"))):
            return False
        return self.fact("level", level.upper(), match)

    def rank(self):
        """Before sizes and plurals, because "the smaller of two lesions" is one lesion."""
        named = []

        def use(match):
            word = match.group("word")
            if word == "largest" and re.match(r"\s*(?:axial |transverse |long )?(?:diameter|dimension|extent|axis)", self.rest[match.end() :]):
                return False
            # "Larger than before" and "now larger" compare a lesion with itself. "The larger" and "larger of two" pick one.
            if word in ("larger", "bigger", "smaller") and not (match.group("of") or re.search(r"\bthe\s+$", self.rest[: match.start()])):
                return False
            place = _ORDINAL.get(match.group("place"), 1)
            self.fact("rank", (_ORDER[word] * place, _COUNTS.get(match.group("many"))), match)
            named.append(match.group("what") or "")
            return None

        count = "two|three|four|five|[2-5]|multiple|several|many"
        many = rf"(?P<of>\s+(?:one\s+)?of\s+(?:the\s+|these\s+)?(?P<many>{count})?(?:\s+(?P<what>\w+))?\s+{_NOUN})?"
        self.take(rf"\b(?:(?P<place>{'|'.join(_ORDINAL)})[- ])?(?P<word>{'|'.join(_ORDER)})\b(?!\s+than\b){many}\b", use)
        # "of multiple liver metastases" also names the liver. Past the end, so positions still hold.
        self.rest += " ".join(named) + " "
        self.original += " ".join(named) + " "

    def sizes(self):
        """ "9 mm", "0.9 cm", "31 x 28 mm", "under 5 mm". A size given for an earlier scan is set aside."""
        bound = rf"(?P<bound>[<>]=?|[≤≥]|\b(?:(?:(?:no|not) )?(?:{_THAN}) than|under|over|at least|at most|up to)|\bsub)?\s*-?"
        values = rf"(?P<values>(?<![\w.]){_NUMBER}(?:\s*(?:mm|cm)?\s*(?:x|by|\*)\s*{_NUMBER}){{0,2}})"
        pattern = rf"{bound}\s*{values}\s*-?\s*{_UNIT}\b"
        found = list(re.finditer(pattern, self.rest))
        earlier = r"\b(?:previously|previous|prior|formerly|was|were|versus|vs\.?|from|compared (?:to|with))(?:\s+(?:measured|measuring|about))?\s*$"
        old = {match.start() for match in found if re.search(earlier, self.rest[: match.start()])}
        if len(old) == len(found):
            old = set()  # "The lesion was 9 mm" is this lesion's size.

        def use(match):
            if match.start() in old:
                self.finding.notes.append(f"“{self.words(match)}” was read as an earlier size and not used.")
                return
            size, word = _millimetres(match), match.group("bound")
            under = word and _UNDER.match(word) and not _OVER.match(word)
            low, high = (size, size) if word is None else (0.0, size) if under else (size, math.inf)
            self.fact("size", (low, high), match)

        self.take(pattern, use)
        if sum(fact.kind == "size" for fact in self.finding.facts) > 1:
            self.finding.notes.append("The text gives more than one size. A candidate is checked against each.")

    def regions(self):
        short = {"rul": ("upper", "right"), "rml": ("middle", "right"), "rll": ("lower", "right"), "lul": ("upper", "left"), "lll": ("lower", "left")}
        liver_named = re.search(r"\b(?:(?:hemi-?)?liver|hepatic|couinaud)\b", self.whole) is not None
        lung_named = re.search(rf"\b(?:{_LUNG_NAMED})\b", self.whole) is not None
        other_lobed = re.search(rf"\b(?:{_LOBED})\b", self.whole) is not None and not lung_named and not liver_named

        def lobe(match, side, name):
            if (side, name) == ("left", "middle"):
                self.finding.notes.append("The left lung has no middle lobe.")
                self.region(match, LUNG["left"], ("lung_left",))
            else:
                self.region(match, (f"lung_{name}_lobe_{side}",))

        self.take(rf"\b({'|'.join(short)})\b", lambda m: lobe(m, short[m.group(1)][1], short[m.group(1)][0]))
        self.take(r"\b(left|right)\s+(upper|middle|lower)\s+(?:lung |pulmonary )?lobe(?:\s+of the lung)?\b", lambda m: lobe(m, m.group(1), m.group(2)))

        def segments(match):
            # A lung's segments are numbered too, in these figures, and no mask here names them.
            if lung_named and not liver_named and re.search(r"\d", match.group("list")):
                return False
            # "Segments V-VIII" holds those between. One "segment 5-8" is the border of two.
            through, numbers = "to|through|-" if match.group("plural") else "to|through", []
            for joined, value in re.findall(rf"({through})?\s*([iv]+|\d)", match.group("list")):
                number = ROMAN.get(value) or int(value)
                numbers += [*(range(numbers[-1] + 1, number) if joined and numbers else ()), number]
            return self.region(match, tuple(f"liver_segment_{n}" for n in dict.fromkeys(numbers)))

        # One kind of numeral a list, because "segment VI and 2 cysts" counts the cysts.
        lists = (
            rf"{numeral}(?:\s*(?:/|,?\s*and|&|to|through|-|,)\s*{numeral})*"
            for numeral in (rf"(?:{one})(?:[ab](?:/[ab])?)?" for one in ("|".join(sorted(ROMAN, key=len, reverse=True)), "[1-8]"))
        )
        self.take(rf"\b(?:liver |hepatic |couinaud )?(?:segment(?P<plural>s)?|seg\.?)\s+(?P<list>{'|'.join(lists)})\b(?:\s+of the liver)?", segments)
        self.take(
            r"\b(left|right)\s+(?:(?:hepatic|liver)\s+lobe|hemi-?liver)\b|\b(left|right)\s+lobe\s+of\s+the\s+liver\b",
            lambda m: self.region(m, LIVER_LOBE[m.group(1) or m.group(2)]),
        )
        self.take(r"\blingula(?:r)?(?: segment)?\b", lambda m: self.region(m, ("lung_upper_lobe_left",)))
        self.take(r"\bcaudate(?: lobe)?\b(?!\s+(?:nucleus|head))", lambda m: self.region(m, ("liver_segment_1",)))
        self.take(
            rf"\b({'|'.join(LIVER_SECTIONS)})\s+(?:hepatic |liver )?(?:section|sector)\b",
            lambda m: self.region(m, tuple(f"liver_segment_{n}" for n in LIVER_SECTIONS[m.group(1)])),
        )
        for words, organ in (("kidney|renal", "kidney"), ("adrenal(?: gland)?", "adrenal_gland")):
            self.take(rf"\b(left|right)\s+(?:{words})\b", lambda m, organ=organ: self.region(m, (f"{organ}_{m.group(1)}",)))
            self.take(rf"\b(?:{words}|kidneys)\b" if organ == "kidney" else rf"\b(?:{words}s?)\b", lambda m, organ=organ: self.either(m, organ))
        self.take(r"\b(left|right)\s+(?:lung|pulmonary)\b", lambda m: self.region(m, LUNG[m.group(1)], (f"lung_{m.group(1)}",)))
        # "Left lobe" alone can be the liver's or the lung's, so a candidate in either fits.
        if other_lobed:
            self.take(r"\b(left|right)\s+lobe\b", lambda m: self.fact("side", m.group(1), m))
        self.take(r"\b(left|right)\s+lobe\b", lambda m: self.region(m, LIVER_LOBE[m.group(1)] if liver_named else (*LIVER_LOBE[m.group(1)], *LUNG[m.group(1)])))
        self.take(r"\b(?:liver|hepatic)\b", lambda m: self.organ(m, "liver", ("liver",), LIVER))
        self.take(r"\b(?:lungs?|pulmonary)\b", lambda m: self.organ(m, "lung", (*LUNG["left"], *LUNG["right"]), ("lung_left", "lung_right")))
        for words, name in _ORGANS:
            self.take(rf"\b(?:{words})\b", lambda m, name=name: self.region(m, (name,)))
        # A side of the liver may mean its lobe or the body's side, which disagree in segment IV.
        self.take(r"\b(left|right)(?:[- ]sided)?\b", lambda m: self.unread(m) if liver_named else self.fact("side", m.group(1), m))
        places = [{name for names in fact.value for name in names} for fact in self.finding.facts if fact.kind == "region"]
        sides = {fact.value for fact in self.finding.facts if fact.kind == "side"}
        # Each candidate is checked against every place, so one lesion of two never fits.
        if len(sides) > 1 or any(first.isdisjoint(second) for index, first in enumerate(places) for second in places[index + 1 :]):
            self.finding.notes.append("The text names more than one place, so it may describe more than one lesion.")

    def either(self, match, organ):
        """An unsided organ adds nothing where its side was already named."""
        if not any(name.startswith(organ) for name in self.finding.places):
            self.region(match, (f"{organ}_left", f"{organ}_right"))

    def organ(self, match, prefix, *alternatives):
        if not any(name.startswith(prefix) for name in self.finding.places):
            self.region(match, *alternatives)


def read_finding(text: str) -> Finding:
    """The facts a sentence states, with the words that were not understood or cannot be checked."""
    return _Reader(text).read()
