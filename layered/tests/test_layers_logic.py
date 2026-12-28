"""Bookkeeping of LayerStack, checked with a tiny stand-in for LDBEditor (CPU, no model download, about a second).

The stand-in keeps the property that matters: an edit's output depends on the latents it starts from, so reusing a wrong
or stale cache changes the result."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ldb import EditParams
from layered import LayerStack
from fake_editor import FakeEditor


def box(y0, y1, x0, x1):
    m = np.zeros((512, 512), np.float32); m[y0:y1, x0:x1] = 1
    return m


def P(mask, prompt, **kw):
    return EditParams(mask=mask, prompt=prompt, **{"n": 18, "strength": 0.5, **kw})


A, B, C = box(0, 100, 0, 100), box(200, 300, 200, 300), box(50, 250, 50, 250)     # A, B disjoint; C overlaps both


@pytest.fixture
def ed(): return FakeEditor()


@pytest.fixture
def st(ed): return LayerStack(ed, ed.base())


def same(a, b): return torch.equal(a.latent, b.latent)


def sources(st): return [r["source"] for r in st.report["layers"]]


def test_empty_stack_is_the_base(st):
    assert st.render() is st.base.state


def test_only_changed_layers_are_recomputed(ed, st):
    ids = [st.add(P(m, p)) for m, p in [(A, "one"), (B, "two"), (box(400, 500, 0, 99), "three")]]
    st.render(); assert ed.edits == ["one", "two", "three"]
    ed.edits.clear(); st.render(); assert ed.edits == []
    st.update(ids[1], seed=9); st.render(); assert ed.edits == ["two", "three"]
    ed.edits.clear(); st.set_visible(ids[0], False); st.render(); assert ed.edits == ["two", "three"]
    ed.edits.clear(); st.remove(ids[2]); st.render(); assert ed.edits == []


def test_undo_and_unhide_are_free_with_history_but_not_without(ed):
    for size, expect in [(64, 0), (0, 2)]:
        st = LayerStack(ed, ed.base(), cache_size=size)
        a = st.add(P(A, "one")); st.add(P(B, "two")); ref = st.render()
        st.set_visible(a, False); st.render(); ed.edits.clear()
        assert st.undo(); out = st.render()
        assert same(out, ref) and len(ed.edits) == expect


def test_inversion_only_when_overlapping_or_missing(ed, st):
    st.add(P(A, "one")); st.add(P(B, "two")); st.render()
    assert sources(st) == ["cache", "cache"]
    st.add(P(C, "three")); st.render()
    assert st.report["layers"][-1]["source"] == "invert"
    st.add(P(A, "four", n=23)); st.render()                               # needs Z_2, overlaps C as well
    assert len(ed.inversions) == 2

    st2 = LayerStack(ed, ed.base()); st2.add(P(A, "one", n=8)); st2.add(P(B, "two", n=18)); st2.render()
    assert sources(st2) == ["cache", "invert"]                            # disjoint, but Z_7 was never cached


def test_no_second_inversion_for_content_that_is_already_inverted(st):
    right = box(220, 300, 220, 300)
    st.add(P(A, "one")); st.add(P(box(0, 100, 50, 150), "two")); st.add(P(right, "three")); st.render()
    assert sources(st) == ["cache", "invert", "cache"]
    st.add(P(box(0, 100, 0, 40), "four")); st.render()                    # touches only "one", already part of the inversion
    assert sources(st)[-1] is not None and st.report["layers"][-1]["source"] == "cache"


def test_policies(ed):
    for reuse, expect in [("invert", ["cache", "invert", "invert"]), ("cache", ["cache", "cache", "cache"])]:
        st = LayerStack(ed, ed.base(), reuse=reuse)
        for m, p in [(A, "one"), (B, "two"), (C, "three")]: st.add(P(m, p))
        st.render(); assert sources(st) == expect


def test_inversion_is_paid_once_while_tuning_the_layer_above(ed, st):
    st.add(P(A, "one")); top = st.add(P(A, "two")); st.render()
    assert len(ed.inversions) == 1 and st.report["invert_sec"] > 0
    for s in range(1, 6):
        st.update(top, seed=s); st.render(); assert st.report["invert_sec"] == 0
    assert len(ed.inversions) == 1


def test_result_does_not_depend_on_operation_order(ed):
    direct = LayerStack(ed, ed.base())
    for m, p in [(A, "one"), (B, "two")]: direct.add(P(m, p))
    ref = direct.render()
    st = LayerStack(ed, ed.base())
    a = st.add(P(A, "one")); st.render(); c = st.add(P(A, "tmp")); st.render()     # forces an inversion of layer one
    st.remove(c); st.render(); b = st.add(P(B, "two"), index=0); st.render()
    st.move(b, 1); st.update(a, seed=5); st.render(); st.update(a, seed=0)
    assert same(st.render(), ref)


def test_caption_follows_visible_layers(ed, st):
    a = st.add(P(A, "a boat")); st.add(P(A, "rocks")); top = st.add(P(A, "birds")); st.render()
    assert ed.inversions == ["a beach, a boat", "a beach, a boat, rocks"]
    ed.inversions.clear(); st.set_visible(a, False); st.render()
    assert ed.inversions == ["a beach, rocks"]
    assert st.render().prompt == "a beach, rocks, birds"


def test_caption_keeps_newest_edit_when_too_long(st):
    long = "w1 w2 w3 w4 w5 w6 w7"
    st.add(P(A, long)); st.add(P(B, "x1 x2 x3 x4"))
    assert st.render().prompt == "a beach, x1 x2 x3 x4"


def test_undo_redo(st):
    a = st.add(P(A, "one")); st.update(a, seed=3); st.update(a, seed=4, record=False)
    assert st.layers[0].params.seed == 4
    st.undo(); assert st.layers[0].params.seed == 0
    st.redo(); assert st.layers[0].params.seed == 4
    st.undo(); st.undo(); assert st.layers == [] and not st.undo()
    st.redo(); st.rename(a, "x"); assert not st.redo()                    # a new action clears redo


def test_invalid_input_changes_nothing(st):
    a = st.add(P(A, "one")); before = st.layers
    for bad in [dict(n=0), dict(n=26), dict(n=1), dict(b=3), dict(mask=np.zeros(5))]:
        with pytest.raises(ValueError): st.update(a, **bad)
    with pytest.raises(KeyError): st.remove("nope")
    assert st.layers is before


def test_mask_is_copied_and_empty_mask_is_skipped(ed, st):
    m = A.copy(); st.add(P(m, "one")); ref = st.render(); m[:] = 0
    assert same(st.render(), ref)
    st.add(P(np.zeros((512, 512)), "nothing")); assert same(st.render(), ref)


def test_save_and_load(ed, st, tmp_path):
    st.add(P(A, "one", seed=7), name="第一層"); st.add(P(C, "two")); st.add(P(B, "hidden"), visible=False)
    ref = st.render(); st.save(tmp_path)
    back = LayerStack.load(ed, tmp_path)
    assert same(back.render(), ref)
    assert [(l.id, l.name, l.visible) for l in back.layers] == [(l.id, l.name, l.visible) for l in st.layers]


def test_from_inversion_marks_layers_started_from_an_inverted_trajectory(ed, st):
    a = st.add(P(A, "one")); b = st.add(P(B, "two")); c = st.add(P(C, "three")); d = st.add(P(box(400, 500, 400, 500), "four"))
    st.render()
    assert st.from_inversion == {a: False, b: False, c: True, d: True}   # d reuses c's (inverted) trajectory
    photo = ed.base(); photo.origin = "invert"
    st2 = LayerStack(ed, photo); e = st2.add(P(A, "one")); st2.render()
    assert st2.from_inversion == {e: True}
