"""Shared fixtures.  Run:  CUDA_VISIBLE_DEVICES=1 python -m pytest tests -v
Heavy models are loaded once per session.  Tests marked `vlm` need ~17 GB free GPU memory (7B judge)."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def pytest_configure(config):
    config.addinivalue_line("markers", "vlm: needs the Qwen2.5-VL-7B judge (~17 GB GPU)")


@pytest.fixture(scope="session")
def ed():
    from ldb import LDBEditor
    return LDBEditor()


@pytest.fixture(scope="session")
def src(ed):
    """A generated source image with its full trajectory."""
    return ed.generate("a dog sitting on the grass in a park", seed=2)


@pytest.fixture(scope="session")
def box_mask():
    m = np.zeros((512, 512), np.float32); m[150:450, 130:380] = 1
    return m


@pytest.fixture(scope="session")
def evaluator():
    from ldb.metrics import Evaluator
    return Evaluator()


def pix(img):
    return np.asarray(img, np.float32)
