"""The warnings of the runs and saved corrections a revision's masks came from.

A revision can hold masks of several runs, but only the last run's manifest travels with it. So each
revision lists its warnings with the structures they concern, in `run_warnings`:

    structure_ids  The structures the lines are about. The entry goes when none of them is left.
    warnings       The lines, for the revision's `qc`.
    run_id, task   The run, and the one task of it the lines are about, or None for all of it.
    unnamed        A correction's target. Its lines do not say which segment they mean, which only the
                   correction's own revision makes clear, so a later revision puts the name in front.
    overlap        True for lines from comparing two masks, which hold only while both are as compared.

`after` gives a revision's list from its parent's, and changes neither. So the list of a revision saved
before there was one can be worked out from its history (`of`), without rewriting it.
"""

from __future__ import annotations

import re

from .errors import NotFound

# The lines segmentation.segment writes that name their task; a manifest keeps every task's in one list.
_NAMES_TASK = re.compile(r"(?:Part of|Empty label omitted:) (\w+)")
_CORRECTIONS = frozenset(("nninteractive_correction", "nninteractive_new_structure", "direct_edit_correction", "direct_edit_new_structure"))


def preserved(name):
    return f"Overlap with {name} is preserved; no exclusive sibling relationship was selected"


def emptied(name):
    return f"Replacing overlap leaves {name} empty; inspect this subdivision"


def lines(entries):
    return list(dict.fromkeys(line for entry in entries for line in entry["warnings"]))


def _of_run(revision, manifest, tasks):
    """A run's lines, each with the structures of the task it names. A task that left none has the run's others hold its lines."""
    members = {task: [entry["id"] for entry in revision["structures"] if entry.get("task") == task] for task in tasks}
    everything = [identity for ids in members.values() for identity in ids] if tasks else [entry["id"] for entry in revision["structures"]]
    omitted = [f"Empty label omitted: {label}; inspect scan coverage" for label in (revision.get("operation") or {}).get("empty_labels", ())]
    grouped = {}
    for line in dict.fromkeys([*manifest.get("qc", ()), *omitted]):
        named = _NAMES_TASK.match(line)
        task = named[1] if named and named[1] in members else tasks[0] if len(tasks) == 1 else None
        grouped.setdefault(task, []).append(line)
    return [
        {"structure_ids": members.get(task) or everything, "warnings": found, "run_id": manifest.get("run_id"), "task": task} for task, found in grouped.items()
    ]


def _of_correction(operation):
    """A saved correction's lines: about its target, or about a mask its overlap check compared with it."""
    target = operation["structure_id"]
    compared = {}
    for overlap in operation.get("overlaps", ()):
        compared[preserved(overlap["name"])] = {"structure_ids": [target, overlap["id"]], "unnamed": target}
        compared[emptied(overlap["name"])] = {"structure_ids": [overlap["id"]]}
    entries, own = [], []
    for line in dict.fromkeys(operation.get("warnings", ())):
        if line in compared:
            entries.append({**compared[line], "warnings": [line], "overlap": True})
        else:
            own.append(line)
    return [{"structure_ids": [target], "warnings": own, "unnamed": target}, *entries] if own else entries


def after(entries, revision, parent=None):
    """The list of `revision`, made from `parent`, whose own list is `entries`."""
    operation = revision.get("operation") or {}
    kind = operation.get("type")
    manifest = revision.get("inference_manifest") or {}
    # A run of its own, not the parent's manifest passed on.
    passed_on = parent is not None and (parent.get("inference_manifest") or {}).get("run_id") == manifest.get("run_id")
    ran = kind in ("segment", "include_all_outputs") or (bool(manifest) and not passed_on)
    tasks = list(dict.fromkeys([*(operation.get("options") or {}).get("tasks", ()), *(task["task"] for task in manifest.get("tasks", ()))])) if ran else []
    # A run replaces every structure of its tasks, under the same IDs. Restoring its outputs replaces none.
    left = {entry["id"]: entry.get("name", entry["id"]) for entry in revision["structures"] if kind == "include_all_outputs" or entry.get("task") not in tasks}
    corrected = operation.get("structure_id") if kind in _CORRECTIONS else None
    kept = []
    for entry in entries:
        ids = [identity for identity in entry["structure_ids"] if identity in left]
        if not ids or entry.get("task") in tasks:
            continue
        # A correction compares its target with every other mask again.
        if entry.get("overlap") and (len(ids) < len(entry["structure_ids"]) or corrected in ids):
            continue
        entry = {**entry, "structure_ids": ids}
        if (target := entry.pop("unnamed", None)) is not None:
            entry["warnings"] = [f"{left[target]}: {line}" for line in entry["warnings"]]
        kept.append(entry)
    if ran:
        kept += _of_run(revision, manifest, tasks)
    return kept + _of_correction(operation) if corrected else kept


def of(store, revision):
    """A saved revision's list. One saved without it has it worked out from the revisions it was made from."""
    history = [revision]
    while "run_warnings" not in history[-1] and history[-1].get("parent_id"):
        try:
            history.append(store.revision(revision["case_id"], history[-1]["parent_id"]))
        except NotFound:
            break
    parent = history.pop()
    entries = parent["run_warnings"] if "run_warnings" in parent else after([], parent)
    for child in reversed(history):
        entries, parent = after(entries, child, parent), child
    return entries
