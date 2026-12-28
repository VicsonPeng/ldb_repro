"""[7] Layer API semantics that the layer system relies on (paper Sec. 3.3)."""
import numpy as np
import torch
from ldb import EditParams
from conftest import pix

M1 = np.zeros((512, 512), np.float32); M1[300:450, 40:240] = 1
M2 = np.zeros((512, 512), np.float32); M2[40:200, 300:480] = 1
L1 = EditParams(mask=M1, prompt="a dog sitting on the grass next to a red ball", seed=11, strength=0.5, n=13)
L2 = EditParams(mask=M2, prompt="a dog sitting on the grass, a kite in the sky", seed=2, strength=0.5, n=13)


def test_determinism(ed, src):
    a, b = ed.edit(src, L1), ed.edit(src, L1)
    assert np.array_equal(pix(a.image), pix(b.image))


def test_apply_layers_equals_manual_chain(ed, src):
    s1, s2 = ed.apply_layers(src, [L1, L2])
    m1 = ed.edit(src, L1); m2 = ed.edit(m1, L2)
    assert np.array_equal(pix(s2.image), pix(m2.image))


def test_later_layer_reuses_cache_and_keeps_earlier_edit(ed, src):
    s1, s2 = ed.apply_layers(src, [L1, L2])
    assert not s2.info["reinverted"]                        # same n: Z_r comes from layer 1's cached trajectory
    drift = np.abs(pix(s2.image) - pix(s1.image))[M1 > 0].mean()
    print(f"\n  layer-1 region drift after layer 2: {drift:.2f}/255")
    assert drift < 4


def test_hide_layer_equals_recompute_without_it(ed, src):
    only2 = ed.apply_layers(src, [L2])[-1]
    d = np.abs(pix(only2.image) - pix(src.image))[M1 > 0].mean()
    assert d < 4                                             # hidden layer-1 edit is gone
    assert np.array_equal(pix(only2.image), pix(ed.edit(src, L2).image))


def test_reinversion_when_later_layer_needs_earlier_step(ed, src):
    s1 = ed.edit(src, L1)
    big = EditParams(mask=M2, prompt=L2.prompt, seed=2, strength=0.5, n=18)
    s2 = ed.edit(s1, big)
    assert s2.info["reinverted"] and s2.info["reinvert_sec"] > 0
    drift = np.abs(pix(s2.image) - pix(s1.image))[M1 > 0].mean()
    print(f"\n  after re-inversion, layer-1 region drift: {drift:.2f}/255")
    assert drift < 8
