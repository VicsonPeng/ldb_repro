"""[8] The VLM edit-success judge separates clear successes from no-ops and confetti artifacts.
Cases are built from the editor itself: (n=23, alpha=0.5) dog->cat = clean success; alpha=0 = no change;
(n=8, alpha=1.5) = confetti.  Needs ~17 GB free GPU memory; skipped otherwise."""
import numpy as np
import pytest
import torch
from ldb import EditParams

pytestmark = pytest.mark.vlm


@pytest.fixture(scope="module")
def cases(ed, src, box_mask):
    p = "a cat sitting on the grass in a park"
    return dict(success=[ed.edit(src, EditParams(mask=box_mask, prompt=p, seed=s, strength=0.5, n=23)).image for s in range(3)],
                noop=[src.image],
                confetti=[ed.edit(src, EditParams(mask=box_mask, prompt=p, seed=s, strength=1.5, n=8)).image for s in range(3)])


def test_judge_orders_cases(cases, src):
    free = torch.cuda.mem_get_info()[0] / 2**30
    if free < 17:
        pytest.skip(f"only {free:.1f} GB free")
    from ldb.vlm_judge import EditJudge
    J = EditJudge()
    sp, tp = src.prompt, "a cat sitting on the grass in a park"
    sc = {k: [J(src.image, im, sp, tp) for im in v] for k, v in cases.items()}
    print("\n  P(success):", {k: np.round(v, 2).tolist() for k, v in sc.items()})
    assert min(sc["success"]) >= 0.5 and max(sc["noop"]) < 0.5 and max(sc["confetti"]) < 0.5
