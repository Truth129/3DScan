"""Stands in for Disease Foundation, which cannot be in this repository (CC BY-NC-ND 4.0).

Only the names and shapes scan3d/disease_worker.py relies on are the same. Everything behind them is this
project's own and deliberately simple: the "model" marks bright voxels, so a test knows the right answer.
A test copies this folder into a model folder, where a real run has the pinned download.
"""

import csv
import os
from pathlib import Path

import numpy as np

from disease_foundation import crops as cropping, preprocess

BRIGHT = 500


def region(leaf):
    return " ".join(reversed(leaf.split("_"))) if leaf.startswith("kidney") else leaf


def crop_case(case, hu, masks, organs, foreground_crop):
    box = []
    union = np.any([*masks.values()], axis=0) if masks else np.ones_like(hu, bool)
    for axis in range(3):
        where = np.flatnonzero(union.any(axis=tuple(other for other in range(3) if other != axis)))
        box += [max(int(where[0]) - 7, 0), min(int(where[-1]) + 8, hu.shape[axis])]
    image, masks, _ = preprocess.normalize(hu, masks, box)
    made, issues = cropping.organ_crops(case, image, masks, organs)
    return {"box": box, "crops": made, "issues": issues}


def score_crops(model, keep_mm, heads, crops, prompt_z, device, chunk, out_dir, save_features, save_masks):
    if mode := os.environ.get("FAKE_DISEASE_FOUNDATION"):
        if mode == "memory":
            raise RuntimeError("HIP out of memory. Tried to allocate 20.00 GiB")
        Path(os.environ["FAKE_DISEASE_FOUNDATION_STARTED"]).touch()
        __import__("time").sleep(600)
    folder = Path(out_dir) / "masks"
    folder.mkdir()
    results = []
    for number, crop in enumerate(crops):
        organ, bright = crop["organ_mask"], crop["image"] > BRIGHT
        answers = {"name:bright": organ & bright, "name:whole": organ, "name:none": organ & False}
        index = np.flatnonzero(organ)
        marked = np.array([answers[prompt].reshape(-1)[index] for prompt in prompt_z[crop["organ"]][0]])
        np.savez(folder / f"crop{number}.npz", keep_index=index, masks=np.packbits(marked, axis=1), n=len(index))
        results.append(marked.mean(axis=1))
    return results


def write_case(out_dir, case, crops, issues, results, prompt_z, diseases, fits, extra):
    best = {}
    for crop, result in zip(crops, results):
        key = crop["organ"], crop["leaf"]
        best[key] = np.maximum(best.get(key, 0), result)
    with open(Path(out_dir) / "diseases.csv", "w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["organ", "region", "code", "disease", "score"])
        for (organ, leaf), values in best.items():
            for disease in diseases[organ]:
                share = values[prompt_z[organ][0].index(disease["name"])]
                table.writerow([organ, region(leaf), disease["code"], disease["disease"], float(disease["bias"] + share)])
