"""[5] PIE-Bench loader on a synthetic dataset with the official layout (no real data needed).
The reference RLE decoder below is the one in the official PnPInversion evaluation code (utils/utils.py)."""
import json, os
import numpy as np
from PIL import Image
from ldb.pie_bench import PIEBench, mask_decode, clean

SIZES = {"0": 140, "1": 80, "2": 80, "3": 80, "4": 40, "5": 40, "6": 40, "7": 40, "8": 80, "9": 80}
DIRS = {"0": "0_random_140", "1": "1_change_object_80", "2": "2_add_object_80", "3": "3_delete_object_80",
        "4": "4_change_attribute_content_40", "5": "5_change_attribute_pose_40", "6": "6_change_attribute_color_40",
        "7": "7_change_attribute_material_40", "8": "8_change_background_80", "9": "9_change_style_80"}


def official_mask_decode(encoded_mask, image_shape=(512, 512)):
    length = image_shape[0] * image_shape[1]; mask_array = np.zeros((length,))
    for i in range(0, len(encoded_mask), 2):
        splice_len = min(encoded_mask[i + 1], length - encoded_mask[i])
        for j in range(splice_len):
            mask_array[encoded_mask[i] + j] = 1
    mask_array = mask_array.reshape(image_shape[0], image_shape[1])
    mask_array[0, :] = 1; mask_array[-1, :] = 1; mask_array[:, 0] = 1; mask_array[:, -1] = 1
    return mask_array


def rle(m):
    f = m.flatten().astype(np.int8); d = np.diff(np.r_[0, f, 0]); s = np.where(d == 1)[0]; e = np.where(d == -1)[0]
    return [int(v) for p in zip(s, e - s) for v in p]


def test_rle_decode_matches_official(tmp_path):
    rng = np.random.default_rng(0)
    for k in range(5):
        m = np.zeros((512, 512), np.uint8)
        for _ in range(3):
            y, x = rng.integers(0, 450, 2); m[y:y + rng.integers(5, 60), x:x + rng.integers(5, 60)] = 1
        m[-1, -10:] = 1                                     # run touching the end of the buffer
        enc = rle(m)
        assert np.array_equal(mask_decode(enc, pie_border=True), official_mask_decode(enc))
        assert np.array_equal(mask_decode(enc), m.astype(np.float32))


def test_splits_and_items(tmp_path):
    meta = {}; k = 0
    for t, n in SIZES.items():
        os.makedirs(tmp_path / "annotation_images" / DIRS[t], exist_ok=True)
        for j in range(n):
            iid = f"{int(t)}{k:011d}"; k += 1
            Image.new("RGB", (512, 512), (j, 0, 0)).save(tmp_path / "annotation_images" / DIRS[t] / f"{iid}.jpg")
            m = np.zeros((512, 512)); m[10:20, 10:30] = 1
            meta[iid] = dict(image_path=f"{DIRS[t]}/{iid}.jpg", original_prompt="a cat on a sofa",
                             editing_prompt="a [dog] on a [red] sofa", editing_instruction="x", editing_type_id=t,
                             blended_word="cat dog", mask=rle(m))
    json.dump(meta, open(tmp_path / "mapping_file.json", "w"))
    d1, d2 = PIEBench(str(tmp_path)), PIEBench(str(tmp_path))
    sp = d1.splits
    assert len(d1) == 700 and {k: len(v) for k, v in sp.items()} == {"tune": 20, "pilot": 60, "final": 620}
    assert not (set(sp["tune"]) & set(sp["pilot"])) and not (set(sp["pilot"]) & set(sp["final"]))
    assert sp == d2.splits                                   # deterministic
    for t in SIZES:                                          # stratified: 2 tune + 6 pilot per category
        assert sum(meta[i]["editing_type_id"] == t for i in sp["tune"]) == 2
        assert sum(meta[i]["editing_type_id"] == t for i in sp["pilot"]) == 6
    it = d1.item(sp["pilot"][0])
    assert it["tgt_prompt"] == "a dog on a red sofa" and it["mask"].sum() == 200 and it["image"].size == (512, 512)
    groups = {d1.item(i)["type_id"]: d1.item(i)["group"] for i in sp["tune"]}
    assert groups == {"0": None, "1": "object", "2": None, "3": None, "4": "attribute", "5": "structural",
                      "6": "attribute", "7": "attribute", "8": None, "9": None}
    assert clean(" a  [big]  dog ") == "a big dog"
