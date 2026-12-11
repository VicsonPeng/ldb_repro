"""API demo for Group B (slide 2 / slide 14 scenario): beach -> L1 boat -> L2 rocks -> hide L1 -> rebuild L2.

  python scripts/demo_layers.py            -> out/demo_layers/*.png + timings printed
Shows the three things the layer system needs from the core: per-layer cached states, sequential application,
and rebuilding later layers from an earlier state."""
import os, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ldb import LDBEditor, EditParams

O = "out/demo_layers"; os.makedirs(O, exist_ok=True)
ed = LDBEditor()
base = ed.generate("photo of a beautiful beach with a palm tree, ocean, clear sky", seed=0)
boat = np.zeros((512, 512), np.float32); boat[250:340, 60:260] = 1
rocks = np.zeros((512, 512), np.float32); rocks[380:500, 330:500] = 1
L1 = EditParams(mask=boat, prompt="a white sailing boat on the sea", seed=3, strength=0.75, n=18)
L2 = EditParams(mask=rocks, prompt="a pile of large rocks on the beach", seed=5, strength=0.5, n=13)

s1, s2 = ed.apply_layers(base, [L1, L2])                       # all layers visible
t = time.time(); s2_only = ed.apply_layers(base, [L2])[0]; t_rebuild = time.time() - t   # hide L1 -> rebuild L2 from base
L1b = EditParams(mask=boat, prompt="a red fishing boat on the sea", seed=7, strength=0.75, n=18)
t = time.time(); r1, r2 = ed.apply_layers(base, [L1b, L2]); t_revise = time.time() - t    # revise L1 -> rebuild L2

for name, st in [("0_base", base), ("1_boat", s1), ("2_boat_rocks", s2), ("3_hide_boat", s2_only), ("4_revise_boat", r2)]:
    st.image.save(f"{O}/{name}.png")
print(f"generate {base.info['sec']:.2f}s | L1 {s1.info['sec']:.2f}s L2 {s2.info['sec']:.2f}s "
      f"(L2 re-inverted: {s2.info.get('reinverted', False)}) | hide L1 + rebuild L2 {t_rebuild:.2f}s | revise L1 + rebuild L2 {t_revise:.2f}s")
ims = [Image.open(f"{O}/{n}.png").resize((256, 256)) for n in ["0_base", "1_boat", "2_boat_rocks", "3_hide_boat", "4_revise_boat"]]
c = Image.new("RGB", (256 * 5, 256)); [c.paste(im, (256 * i, 0)) for i, im in enumerate(ims)]; c.save(f"{O}/strip.png")
