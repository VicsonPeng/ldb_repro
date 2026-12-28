"""LayerStack on the real model (needs about 4 GB of free GPU memory).

  CUDA_VISIBLE_DEVICES=<gpu> python -m pytest layered/tests/test_layers_gpu.py -q -s -p no:cacheprovider -W ignore"""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if not torch.cuda.is_available():
    pytest.skip("no CUDA GPU", allow_module_level=True)
from ldb import LDBEditor, EditParams
from layered import LayerStack


def box(y0, y1, x0, x1):
    m = np.zeros((512, 512), np.float32); m[y0:y1, x0:x1] = 1
    return m


def pix(s): return np.asarray(s.image, np.float32)


M1, M2 = box(300, 450, 40, 240), box(40, 200, 300, 480)
L1 = EditParams(mask=M1, prompt="a red ball on the grass", seed=11, strength=0.5, n=18)
L2 = EditParams(mask=M2, prompt="a kite in the sky", seed=2, strength=0.5, n=18)
L3 = EditParams(mask=M1, prompt="a blue ball on the grass", seed=4, strength=0.5, n=18)


@pytest.fixture(scope="module")
def ed(): return LDBEditor()


@pytest.fixture(scope="module")
def base(ed): return ed.generate("a dog sitting on the grass in a park", seed=2)


def test_disjoint_layers_match_group_a_apply_layers(ed, base):
    st = LayerStack(ed, base); st.add(L1); st.add(L2)
    assert np.array_equal(pix(st.render()), pix(ed.apply_layers(base, [L1, L2])[-1]))


def test_cache_policy_matches_group_a_even_when_overlapping(ed, base):
    st = LayerStack(ed, base, reuse="cache"); st.add(L1); st.add(L3)
    assert np.array_equal(pix(st.render()), pix(ed.apply_layers(base, [L1, L3])[-1]))


def test_hide_delete_and_unhide(ed, base):
    st = LayerStack(ed, base); a = st.add(L1); st.add(L2); both = pix(st.render())
    st.set_visible(a, False)
    assert np.array_equal(pix(st.render()), pix(ed.edit(base, L2)))
    st.set_visible(a, True); assert np.array_equal(pix(st.render()), both)


def test_overlap_inverts_once_and_keeps_the_rest(ed, base):
    st = LayerStack(ed, base); st.add(L1); before = pix(st.render())
    top = st.add(L3); after = pix(st.render())
    assert st.report["layers"][-1]["source"] == "invert"
    far = np.ones((512, 512), bool); far[260:490, :280] = False
    drift = np.abs(after - before)[far].mean()
    print(f"\n  invert {st.report['invert_sec']:.2f}s, edit {st.report['edit_sec']:.2f}s, drift far from the mask {drift:.2f}/255")
    assert drift < 8                                       # same bound as the core re-inversion test
    st.update(top, seed=5); st.render(); assert st.report["invert_sec"] == 0


def test_save_load_is_exact(ed, base, tmp_path):
    st = LayerStack(ed, base); st.add(L1); st.add(L3); ref = pix(st.render()); st.save(tmp_path)
    assert np.array_equal(pix(LayerStack.load(ed, tmp_path).render()), ref)
