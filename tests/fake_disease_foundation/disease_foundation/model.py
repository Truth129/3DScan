"""Loads its "weights" the unsafe way, as upstream does. The stand-in PyTorch refuses that."""

import torch


def load_model(path, device):
    torch.load(path, map_location="cpu", weights_only=False)
    return Model(), 10.0, []


class Model:
    def encode_prompts(self, vectors, families):
        return vectors
