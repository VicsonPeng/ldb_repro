"""Layered editor: FastAPI backend around one LayerStack, plus the page in index.html.

  CUDA_VISIBLE_DEVICES=<gpu> python -m layered.ui.server [--port 7860] [--projects DIR]

Single user, one open image.  It listens on 127.0.0.1 only; from another machine use VS Code port forwarding or
`ssh -L 7860:localhost:7860 <host>`."""
import argparse, base64, io, os, re, threading
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from ldb import EditParams
from layered import LayerStack
from layered.layers import _digest

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = dict(prompt=str, negative_prompt=str, seed=int, n=int, strength=float, guidance=float)   # editable from the page
DEFAULTS = dict(prompt="", seed=0, n=18, strength=0.5)                                            # docs/API.md sec. 6


def png(img: Image.Image) -> bytes:
    b = io.BytesIO(); img.save(b, "PNG"); return b.getvalue()


def data_url(img): return "data:image/png;base64," + base64.b64encode(png(img)).decode()


def read_mask(url: str) -> np.ndarray:
    """Mask sent by the page: PNG data URL, white = edit."""
    img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("L")
    if img.size != (512, 512): raise ValueError(f"mask must be 512x512, got {img.size}")
    return np.asarray(img, np.float32) / 255


def create_app(ed, projects: str) -> FastAPI:
    app = FastAPI(); lock = threading.Lock(); s = {"stack": None}

    def stack() -> LayerStack:
        if s["stack"] is None: raise HTTPException(409, "請先生成或上傳一張圖")
        return s["stack"]

    def view(new_base=False, selected=None):
        st = stack(); out = st.render()
        layers = [dict(id=l.id, name=l.name, visible=l.visible, mask_version=_digest(l.params.mask)[:16],
                       from_inversion=st.from_inversion.get(l.id, False),
                       **{k: getattr(l.params, k) for k in PARAMS}) for l in st.layers]
        r = dict(image=data_url(out.image), layers=layers, N=ed.N, report=st.report, prompt=st.base.state.prompt,
                 can_undo=bool(st._undo), can_redo=bool(st._redo), selected=selected)
        if new_base: r["base"] = data_url(st.base.state.image)
        return r

    def folder(name: str) -> str:
        if not re.fullmatch(r"[\w\-]{1,64}", name): raise HTTPException(400, "專案名稱只能用文字、數字、- 和 _")
        return os.path.join(projects, name)

    @app.get("/")
    def page(): return FileResponse(os.path.join(HERE, "index.html"), headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    def state():
        with lock: return view(True) if s["stack"] else dict(image=None)

    @app.post("/api/generate")
    def generate(prompt: str = Body(...), seed: int = Body(0), guidance: float = Body(7.5)):
        with lock:
            s["stack"] = LayerStack(ed, ed.generate(prompt, seed, guidance=guidance))
            return view(True)

    @app.post("/api/upload")
    def upload(file: UploadFile = File(...), prompt: str = Form("")):
        try: img = ImageOps.exif_transpose(Image.open(file.file)).convert("RGB")
        except Exception: raise HTTPException(400, "讀不到這張圖片")
        with lock:
            s["stack"] = LayerStack(ed, ed.invert(ImageOps.fit(img, (512, 512), Image.LANCZOS), prompt))
            return view(True)

    @app.post("/api/op")
    def op(msg: dict = Body(...)):
        with lock:
            st = stack(); kind, lid, sel = msg.get("op"), msg.get("id"), msg.get("id")
            try:
                changes = {k: PARAMS[k](v) for k, v in (msg.get("params") or {}).items()}
                if msg.get("mask"): changes["mask"] = read_mask(msg["mask"])
                if kind == "add":
                    sel = st.add(EditParams(**{"mask": np.zeros((512, 512), np.float32), **DEFAULTS, **changes}),
                                 name=str(msg.get("name", "")))
                elif kind == "update": st.update(lid, record=bool(msg.get("record", True)), **changes)
                elif kind == "remove": st.remove(lid)
                elif kind == "visible": st.set_visible(lid, msg["visible"])
                elif kind == "rename": st.rename(lid, str(msg["name"]))
                elif kind == "move": st.move(lid, int(msg["index"]))
                elif kind == "clear": st.clear()
                elif kind == "undo": st.undo()
                elif kind == "redo": st.redo()
                else: raise ValueError(f"unknown op {kind!r}")
            except (ValueError, KeyError, TypeError, OSError) as e:
                raise HTTPException(400, str(e))
            return view(selected=sel)

    @app.get("/api/mask/{layer_id}")
    def mask(layer_id: str):
        with lock:
            st = stack()
            try: m = st.layers[st.index(layer_id)].params.mask
            except KeyError: raise HTTPException(404, "沒有這個圖層")
        return Response(png(Image.fromarray((m * 255).round().astype(np.uint8))), media_type="image/png",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/projects")
    def list_projects():
        if not os.path.isdir(projects): return []
        return sorted(d for d in os.listdir(projects) if os.path.isfile(os.path.join(projects, d, "project.json")))

    @app.post("/api/save")
    def save(name: str = Body(..., embed=True)):
        with lock:
            st = stack(); f = folder(name); st.save(f); st.render().image.save(os.path.join(f, "result.png"))
        return dict(saved=f)

    @app.post("/api/load")
    def load(name: str = Body(..., embed=True)):
        f = folder(name)
        if not os.path.isfile(os.path.join(f, "project.json")): raise HTTPException(404, "沒有這個專案")
        with lock:
            s["stack"] = LayerStack.load(ed, f)
            return view(True)

    return app


if __name__ == "__main__":
    import uvicorn
    from ldb import LDBEditor
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--projects", default="out/layered/projects")
    a = ap.parse_args()
    uvicorn.run(create_app(LDBEditor(), a.projects), host="127.0.0.1", port=a.port)
