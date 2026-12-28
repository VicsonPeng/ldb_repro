"""MagicBrush multi-turn sessions (Zhang et al., NeurIPS 2023; CC BY 4.0).  Expected layout: data/MagicBrush/ as
downloaded from Hugging Face `osunlp/MagicBrush` (data/{dev,test}-*.parquet and test_metadata/*.json).

  for s in load("test"): s.image, s.caption, s.turns[k].mask / .instruction / .caption / .local

* The edit region is the TRANSPARENT part of mask_img (alpha = 0); the dataset card calls it "white region".
* `caption` describes the whole image after a turn and is cumulative: it also mentions the edits of earlier turns.
  `local` describes the edited region only, but may mention its surroundings.  Both exist for the test split only.
* Two masks overlap if IoU >= 0.10 (proposal, slide 12)."""
import glob, io, json, os
from dataclasses import dataclass, field
from typing import Iterator, List, Optional
import numpy as np
from PIL import Image

OVERLAP_IOU = 0.10


@dataclass
class Turn:
    index: int                        # 1-based
    instruction: str
    mask: np.ndarray                  # (512, 512) float32, 1 = edit
    target: Image.Image               # MagicBrush's own result (DALL-E 2), for reference only
    caption: Optional[str] = None
    local: Optional[str] = None


@dataclass
class Session:
    id: str
    image: Image.Image                # 512x512 source photo
    caption: Optional[str]
    turns: List[Turn] = field(default_factory=list)


def iou(a, b) -> float:
    a, b = a > 0.5, b > 0.5; u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def _img(cell) -> Image.Image: return Image.open(io.BytesIO(cell["bytes"]))


def _mask(cell) -> np.ndarray:
    im = _img(cell)
    if im.mode != "RGBA": raise ValueError(f"mask without alpha channel: {im.mode}")
    return (np.asarray(im.getchannel("A").resize((512, 512), Image.NEAREST)) == 0).astype(np.float32)


def load(split: str, root: str = "data/MagicBrush", min_turns: int = 1, ids=None) -> Iterator[Session]:
    """Yield sessions in file order, optionally only those in `ids` (much faster: other images are not decoded)."""
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(root, "data", f"{split}-*.parquet")))
    if not files: raise FileNotFoundError(f"no {split} files in {root}/data (see layered/README.md)")
    cap, loc = {}, {}
    if split == "test":
        read = lambda n: json.load(open(os.path.join(root, "test_metadata", n), encoding="utf-8"))
        cap, loc = read("global_descriptions.json"), read("local_descriptions.json")

    def build(rows):
        sid = rows[0]["img_id"]; c, l = cap.get(sid, {}), loc.get(sid, {})
        s = Session(sid, _img(rows[0]["source_img"]).convert("RGB").resize((512, 512), Image.LANCZOS), c.get(f"{sid}-input.png"))
        for r in rows:
            name = f"{sid}-output{r['turn_index']}.png"
            s.turns.append(Turn(r["turn_index"], r["instruction"], _mask(r["mask_img"]),
                                _img(r["target_img"]).convert("RGB").resize((512, 512), Image.LANCZOS), c.get(name), l.get(name)))
        return s

    ids = None if ids is None else set(ids); want = lambda r: len(r) >= min_turns and (ids is None or r[0]["img_id"] in ids)
    rows = []
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=16):
            for r in batch.to_pylist():
                if rows and r["img_id"] != rows[0]["img_id"]:
                    if rows and want(rows): yield build(rows)
                    rows = []
                if r["turn_index"] != len(rows) + 1: raise ValueError(f"turns out of order: {r['img_id']} {r['turn_index']}")
                rows.append(r)
    if rows and want(rows): yield build(rows)
