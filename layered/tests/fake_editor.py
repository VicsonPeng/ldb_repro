"""CPU stand-in for LDBEditor.  It keeps the property that matters for the layer system: an edit's output depends on the
latents it starts from, so reusing a wrong or stale cache changes the result."""
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ldb import EditState


class FakeEditor:
    N, device = 25, "cpu"

    def __init__(self):
        tok = lambda s: SimpleNamespace(input_ids=s.split())
        self.pipe = SimpleNamespace(tokenizer=type("T", (), {"model_max_length": 12, "__call__": lambda _, s: tok(s)})())
        self.edits, self.inversions = [], []

    def _sync(self): pass

    def latent_mask(self, mask, hard=False):
        return F.interpolate(torch.tensor(np.asarray(mask))[None, None], size=(64, 64), mode="area")

    def base(self, prompt="a beach"):
        g = torch.Generator().manual_seed(0)
        return EditState(Image.new("RGB", (8, 8)), {i: torch.randn(1, 4, 64, 64, generator=g) for i in range(self.N + 1)},
                         self.N, prompt)

    def generate(self, prompt, seed=0, guidance=7.5): return self.base(prompt)

    def invert(self, image, prompt=""): return self.base(prompt)

    def invert_latent(self, z, prompt=""):
        self.inversions.append(prompt)
        return {i: z * (i + len(prompt) + 1) / 50 if i < self.N else z for i in range(self.N + 1)}

    def edit(self, state, p):
        self.edits.append(p.prompt)
        r, b, m = self.N - p.n, self.N - 2, self.latent_mask(p.mask)
        g = torch.Generator().manual_seed(p.seed)
        z = state.traj[r] + p.strength * torch.randn(1, 4, 64, 64, generator=g) * m
        out = z * m + state.traj[b] * (1 - m)
        return EditState(state.image, {i: out + i * len(p.prompt) / 100 for i in range(r, self.N + 1)}, self.N,
                         state.prompt, "edit", dict(sec=0.1))
