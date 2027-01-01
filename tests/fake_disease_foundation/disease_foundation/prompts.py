"""The disease list, from prompts/merlin_test.yaml, which here is JSON."""

import json
from pathlib import Path


def load_diseases(path):
    return json.loads(Path(path).read_text())


def organ_prompts(diseases):
    return [disease["name"] for disease in diseases]


class PromptBank:
    def __init__(self, path):
        self.known = json.loads(Path(path).read_text())

    def __contains__(self, prompt):
        return prompt in self.known

    def __call__(self, prompts, device):
        return prompts, ["name"] * len(prompts)


def load_fits(path, released):
    return json.loads(Path(path).read_text())


def released_diseases(path):
    return set()
