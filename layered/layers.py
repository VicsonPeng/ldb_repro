"""Layer management on top of the `ldb` core.  Only imports `ldb`; never modifies it.

A layer is an `EditParams` plus a name and a visibility flag.  Layer k edits the output of the previous visible layer
(paper Eq. 2).  Every intermediate result is a `Node` whose key hashes everything that determines it (base image,
policies, and the parameters of all visible layers up to it).  There is therefore no manual invalidation: after any
add / remove / hide / edit / move, `render()` walks the visible layers and recomputes only nodes whose key is new.

Where layer k takes its Z_r / Z_b from (`reuse` policy):
  "auto"    (default) reuse the previous layer's cached trajectory, except when the new mask overlaps an edit made since
            the last inversion, or Z_r is not cached; then invert the previous output (paper Sec. 3.3.1).
            Reason: Z_r cached by an edit with the same n is only "source + injected noise"; that edit's content has not
            formed yet, so an overlapping layer would not see it.
  "invert"  always invert the previous output (the paper's literal description)
  "cache"   invert only if Z_r is missing (what `LDBEditor.apply_layers` does)

Inversion starts from the cached clean latent Z_N, not from the decoded image, which avoids one lossy VAE round trip per
layer.  Inverted trajectories are stored next to, never over, the original one: otherwise the same layers would give
different images depending on the order of the user's operations.
"""
from __future__ import annotations
import hashlib, json, os, time, uuid
from collections import OrderedDict
from dataclasses import dataclass, field, fields, replace
from typing import Dict, List, Optional
import numpy as np
import torch
from PIL import Image
from ldb import EditParams, EditState

REUSE = ("auto", "invert", "cache")
CAPTION = ("concat", "base", "last", "empty")


@dataclass(frozen=True)
class Layer:
    params: EditParams
    name: str = ""
    visible: bool = True
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


@dataclass
class Node:
    """Result of one visible layer (or of the base image)."""
    key: str
    state: EditState
    caption: str                              # prompt describing this image; used if it has to be inverted
    pending: Optional[torch.Tensor] = None    # latent mask of the edits made since the last inversion
    inverted: Optional[EditState] = None      # trajectory obtained by inverting state.latent, filled on demand
    from_inversion: bool = False              # its trajectory comes from a DDIM inversion (uploaded photo or re-inverted)


def _digest(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(f"{p.shape}{p.dtype}".encode()); h.update(np.ascontiguousarray(p).tobytes())
        else:
            h.update(repr(p).encode())
        h.update(b"\0")
    return h.hexdigest()


class LayerStack:
    def __init__(self, ed, base: EditState, reuse: str = "auto", caption: str = "concat", cache_size: int = 64,
                 max_undo: int = 100):
        """cache_size: how many nodes outside the current stack to keep (makes undo / un-hide instant).
        Use cache_size=0 to measure true rebuild cost (RQ3)."""
        if reuse not in REUSE: raise ValueError(f"reuse must be one of {REUSE}")
        if caption not in CAPTION: raise ValueError(f"caption must be one of {CAPTION}")
        if ed.N not in base.traj or base.N != ed.N: raise ValueError("base was made with a different number of steps")
        self.ed, self.reuse, self.caption_mode = ed, reuse, caption
        self.cache_size, self.max_undo = cache_size, max_undo
        self.layers: List[Layer] = []
        self._undo: List[List[Layer]] = []
        self._redo: List[List[Layer]] = []
        self._nodes: "OrderedDict[str, Node]" = OrderedDict()
        self.base = Node(uuid.uuid4().hex, base, base.prompt, from_inversion=base.origin == "invert")
        self.report: dict = {}
        self.from_inversion: Dict[str, bool] = {}   # layer id -> edit started from an inverted trajectory (editor hint)

    # ------------------------------------------------------------------ layer operations
    def add(self, params: EditParams, name: str = "", visible: bool = True, index: Optional[int] = None) -> str:
        """Add a layer (on top by default) and return its id."""
        layer = Layer(self._checked(params), name, visible)
        new = list(self.layers); new.insert(len(new) if index is None else index, layer)
        self._commit(new)
        return layer.id

    def remove(self, layer_id: str):
        i = self.index(layer_id)
        self._commit(self.layers[:i] + self.layers[i + 1:])

    def clear(self):
        """Remove all layers (one undo step)."""
        self._commit([])

    def set_visible(self, layer_id: str, visible: bool):
        self._swap(layer_id, visible=bool(visible))

    def rename(self, layer_id: str, name: str):
        self._swap(layer_id, name=name)

    def update(self, layer_id: str, record: bool = True, **changes):
        """Change any EditParams field.  record=False does not create an undo step (for continuous dragging)."""
        old = self.layers[self.index(layer_id)]
        self._swap(layer_id, record, params=self._checked(replace(old.params, **changes)))

    def move(self, layer_id: str, index: int):
        i = self.index(layer_id); new = list(self.layers); layer = new.pop(i); new.insert(index, layer)
        self._commit(new)

    def undo(self) -> bool:
        if not self._undo: return False
        self._redo.append(self.layers); self.layers = self._undo.pop()
        return True

    def redo(self) -> bool:
        if not self._redo: return False
        self._undo.append(self.layers); self.layers = self._redo.pop()
        return True

    def index(self, layer_id: str) -> int:
        for i, l in enumerate(self.layers):
            if l.id == layer_id: return i
        raise KeyError(f"no layer {layer_id!r}")

    def active(self) -> List[Layer]:
        """Layers that take part in rendering: visible and with a non-empty mask."""
        return [l for l in self.layers if l.visible and l.params.mask.any()]

    def _commit(self, new: List[Layer], record: bool = True):
        if record:
            self._undo = (self._undo + [self.layers])[-self.max_undo:]
        self._redo = []
        self.layers = new

    def _swap(self, layer_id, record=True, **changes):
        i = self.index(layer_id); new = list(self.layers); new[i] = replace(new[i], **changes)
        self._commit(new, record)

    def _checked(self, p: EditParams) -> EditParams:
        """Validate before anything changes, and copy the mask so that later in-place drawing cannot alter a layer."""
        N, b = self.ed.N, self.ed.N - 2 if p.b is None else p.b
        if not (1 <= p.n <= N and N - p.n <= b <= N):
            raise ValueError(f"n={p.n}, b={p.b} invalid for N={N} (need 1 <= n <= N and N - n <= b <= N)")
        mask = np.array(p.mask, dtype=np.float32)
        if mask.ndim == 3: mask = mask[..., 0]
        if mask.ndim != 2: raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
        if mask.size and mask.max() > 1: mask = mask / 255.0
        mask.setflags(write=False)
        return replace(p, mask=mask)

    # ------------------------------------------------------------------ rendering
    def render(self) -> EditState:
        """Return the state after the top visible layer.  `self.report` tells what was recomputed and how long it took."""
        t0 = time.perf_counter(); node = self.base; rows = []; used = []; starts = {}
        for layer in self.active():
            key = _digest(node.key, self.reuse, self.caption_mode,
                          [(f.name, getattr(layer.params, f.name)) for f in fields(EditParams) if f.name != "mask"],
                          layer.params.mask)
            hit = self._nodes.get(key)
            if hit is not None:
                row = dict(id=layer.id, computed=False, source=None, edit_sec=0.0, invert_sec=0.0)
                node = hit
            else:
                node, row = self._apply(node, layer, key)
                self._nodes[key] = node
            used.append(key); rows.append(row); starts[layer.id] = node.from_inversion
        for k in used: self._nodes.move_to_end(k)                        # least recently used first
        while len(self._nodes) > len(used) + self.cache_size:
            self._nodes.popitem(last=False)
        self.report = dict(layers=rows, computed=sum(r["computed"] for r in rows),
                           edit_sec=sum(r["edit_sec"] for r in rows), invert_sec=sum(r["invert_sec"] for r in rows),
                           total_sec=time.perf_counter() - t0)
        self.from_inversion = starts
        return node.state

    def _apply(self, prev: Node, layer: Layer, key: str):
        p = layer.params; m = self.ed.latent_mask(p.mask, p.hard_mask)
        src, inverted, inv_sec = prev.state, False, 0.0
        if self._needs_inversion(prev, p, m):
            if prev.inverted is None:
                t = time.perf_counter()
                traj = self.ed.invert_latent(prev.state.latent, prev.caption)
                self.ed._sync(); inv_sec = time.perf_counter() - t
                prev.inverted = EditState(prev.state.image, traj, prev.state.N, prev.caption, "edit")
            src, inverted = prev.inverted, True
        out = self.ed.edit(src, p)
        out.prompt = self._caption(prev.caption, p.prompt)
        pending = m if inverted or prev.pending is None else torch.maximum(prev.pending, m)
        row = dict(id=layer.id, computed=True, source="invert" if inverted else "cache",
                   edit_sec=out.info["sec"], invert_sec=inv_sec)
        return Node(key, out, out.prompt, pending, from_inversion=inverted or prev.from_inversion), row

    def _needs_inversion(self, prev: Node, p: EditParams, m: torch.Tensor) -> bool:
        if prev is self.base: return False                                # full trajectory, no edits yet
        b = self.ed.N - 2 if p.b is None else p.b
        # N - 2 is included because LDBEditor.ensure_index requires it as well
        if not {self.ed.N - p.n, b, self.ed.N - 2} <= prev.state.traj.keys(): return True
        if self.reuse == "auto": return bool(((prev.pending > 0) & (m > 0)).any())
        return self.reuse == "invert"

    def _caption(self, prev: str, prompt: str) -> str:
        if self.caption_mode == "empty": return ""
        if self.caption_mode == "base": return self.base.caption
        if self.caption_mode == "last" or not prev: return prompt
        text = f"{prev}, {prompt}"
        # CLIP truncates the end, i.e. the newest edit; if too long, describe only the base and the newest edit
        tok = self.ed.pipe.tokenizer
        return text if len(tok(text).input_ids) <= tok.model_max_length else f"{self.base.caption}, {prompt}"

    # ------------------------------------------------------------------ project files
    def save(self, folder: str):
        """project.json + base.png + base.pt (exact latents) + one .npy mask per layer."""
        os.makedirs(os.path.join(folder, "masks"), exist_ok=True)
        s = self.base.state
        s.image.save(os.path.join(folder, "base.png"))
        torch.save({i: z.cpu() for i, z in s.traj.items()}, os.path.join(folder, "base.pt"))
        rows = []
        for l in self.layers:
            np.save(os.path.join(folder, "masks", f"{l.id}.npy"), l.params.mask)
            rows.append(dict(id=l.id, name=l.name, visible=l.visible,
                             params={k: v for k, v in vars(l.params).items() if k != "mask"}))
        meta = dict(version=1, N=s.N, prompt=s.prompt, origin=s.origin, reuse=self.reuse, caption=self.caption_mode,
                    layers=rows)
        with open(os.path.join(folder, "project.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, ed, folder: str, **kw) -> "LayerStack":
        with open(os.path.join(folder, "project.json"), encoding="utf-8") as f:
            meta = json.load(f)
        traj: Dict[int, torch.Tensor] = {i: z.to(ed.device) for i, z in
                                         torch.load(os.path.join(folder, "base.pt"), weights_only=True).items()}
        img = Image.open(os.path.join(folder, "base.png")).convert("RGB")
        st = cls(ed, EditState(img, traj, meta["N"], meta["prompt"], meta["origin"]),
                 **{"reuse": meta["reuse"], "caption": meta["caption"], **kw})
        for r in meta["layers"]:
            mask = np.load(os.path.join(folder, "masks", f"{r['id']}.npy"))
            st.layers.append(Layer(st._checked(EditParams(mask=mask, **r["params"])), r["name"], r["visible"], r["id"]))
        return st
