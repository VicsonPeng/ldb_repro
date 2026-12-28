"""HTTP interface of the editor, with the CPU stand-in for the model."""
import base64, io, os, sys
import numpy as np
import pytest
from PIL import Image

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
pytest.importorskip("fastapi"); pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from fake_editor import FakeEditor
from layered.ui.server import create_app


def png(a): b = io.BytesIO(); Image.fromarray(a).save(b, "PNG"); return b.getvalue()


def mask_url(y0, y1, x0, x1):
    m = np.zeros((512, 512), np.uint8); m[y0:y1, x0:x1] = 255
    return "data:image/png;base64," + base64.b64encode(png(m)).decode()


@pytest.fixture
def c(tmp_path): return TestClient(create_app(FakeEditor(), str(tmp_path)))


def op(c, name, **kw):
    r = c.post("/api/op", json=dict(op=name, **kw)); assert r.status_code == 200, r.text
    return r.json()


def test_needs_an_image_first(c):
    assert "LDB" in c.get("/").text or c.get("/").status_code == 200
    assert c.get("/api/state").json()["image"] is None
    assert c.post("/api/op", json=dict(op="add")).status_code == 409


def test_edit_session(c):
    s = c.post("/api/generate", json=dict(prompt="a beach", seed=1)).json(); assert s["base"] and s["layers"] == []
    s = op(c, "add"); lid = s["selected"]; assert s["report"]["computed"] == 0               # no mask yet
    assert (s["layers"][0]["n"], s["layers"][0]["strength"]) == (18, 0.5)
    s = op(c, "update", id=lid, params=dict(prompt="boat"), mask=mask_url(0, 99, 0, 99)); assert s["report"]["computed"] == 1
    v = s["layers"][0]["mask_version"]
    s = op(c, "update", id=lid, params=dict(seed=5), record=False); assert s["layers"][0]["mask_version"] == v
    m = np.asarray(Image.open(io.BytesIO(c.get(f"/api/mask/{lid}").content))); assert m[50, 50] == 255 and m[200, 200] == 0
    assert op(c, "visible", id=lid, visible=False)["report"]["layers"] == []
    s = op(c, "undo"); assert s["layers"][0]["visible"] and s["can_redo"]
    assert op(c, "clear")["layers"] == [] and len(op(c, "undo")["layers"]) == 1


def test_bad_requests_are_reported_and_harmless(c):
    c.post("/api/generate", json=dict(prompt="a beach", seed=1)); lid = op(c, "add")["selected"]
    for bad in [dict(op="nope"), dict(op="update", id="x"), dict(op="update", id=lid, params=dict(n=99)),
                dict(op="update", id=lid, params=dict(b=1)), dict(op="update", id=lid, mask="data:,xx")]:
        assert c.post("/api/op", json=bad).status_code == 400, bad
    assert c.get("/api/state").json()["layers"][0]["n"] == 18
    assert c.post("/api/save", json=dict(name="../x")).status_code == 400


def test_upload_save_load(c):
    img = png(np.zeros((300, 600, 3), np.uint8))
    assert c.post("/api/upload", files=dict(file=("a.png", img)), data=dict(prompt="p")).json()["prompt"] == "p"
    assert c.post("/api/upload", files=dict(file=("a.png", b"no"))).status_code == 400
    op(c, "add", params=dict(prompt="cat"), mask=mask_url(0, 50, 0, 50))
    assert c.post("/api/save", json=dict(name="測試_1")).status_code == 200
    op(c, "clear"); assert c.get("/api/projects").json() == ["測試_1"]
    assert c.post("/api/load", json=dict(name="測試_1")).json()["layers"][0]["prompt"] == "cat"
    assert c.post("/api/load", json=dict(name="none")).status_code == 404
