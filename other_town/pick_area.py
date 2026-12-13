"""
Ποιο κομμάτι της πόλης να πάρουμε (13 Δεκ 2026): ψάχνει τετράγωνα μεγέθους --size m (προεπιλογή 250 m, όσο περίπου
το Town10: x −130…125, y −85…155) με τα περισσότερα ΨΗΛΑ κτήρια, γιατί εκεί δυσκολεύει το GPS και βοηθάνε τα κτήρια.

«Ψηλό» = τουλάχιστον όσο το διάμεσο ύψος των πραγματικών κτηρίων του Town10 (town10/town10_buildings_clean.json)·
έτσι το όριο βγαίνει από δεδομένα και όχι από το μάτι. Από την άλλη πόλη κρατάμε ό,τι θα κρατούσε και το
town10/clean_buildings.py (ύψος > 5 m, βάση > 50 m², όχι δέντρα), χωρίς να ενώνουμε κομμάτια κτηρίων.
Για σύγκριση τυπώνει και την ίδια μέτρηση για όλο το Town10.

Δεν χρειάζεται CARLA (τρέχει και στο Mac), μόνο το <town>/<town>_buildings.json του export_buildings.py:
    python3 other_town/pick_area.py town13
    python3 other_town/pick_area.py town12 --size 300
Βγάζει τα 5 καλύτερα τετράγωνα (που δεν επικαλύπτονται), με έτοιμο το --area για τα άλλα scripts, και μια εικόνα
<town>/<town>_pick_area.png. ⚠️ Δεν ξέρει αν μέσα υπάρχουν καλοί δρόμοι: κοίτα τα με το look_at.py πριν διαλέξεις.
"""

import argparse
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("town", help="π.χ. town13 (ο φάκελος)")
p.add_argument("--size", type=float, default=250.0, help="πλευρά του τετραγώνου (m)")
p.add_argument("--step", type=float, default=25.0, help="πόσο μετακινείται το τετράγωνο σε κάθε δοκιμή (m)")
a = p.parse_args()


def load(name):
    """Κτήρια της πόλης: x, y, ύψος. Φίλτρο όπως στο town10/clean_buildings.py (MIN_HEIGHT, MIN_BASE, JUNK)."""
    with open(os.path.join(REPO, name, f"{name}_buildings.json")) as f:
        b = json.load(f)["buildings"]
    keep = [x for x in b if abs(x["height"]) > 5.0 and 4 * abs(x["extent_x"] * x["extent_y"]) > 50.0
            and "InstancedFoliageActor" not in x["name"]]
    return np.array([[x["x"], x["y"], abs(x["height"])] for x in keep]).reshape(-1, 3)


with open(os.path.join(REPO, "town10", "town10_buildings_clean.json")) as f:
    clean = json.load(f)
clean = clean["buildings"] if isinstance(clean, dict) else clean
ref = np.array([[x["x"], x["y"], x["height"]] for x in clean])
tall = float(np.median(ref[:, 2]))
ref_tall = ref[ref[:, 2] >= tall]
print(f"Town10: {len(ref)} πραγματικά κτήρια, «ψηλό» = ≥ {tall:.1f} m (το διάμεσο)· ψηλά: {len(ref_tall)}")

b = load(a.town)
t = b[b[:, 2] >= tall]
print(f"{a.town}: {len(b)} κτήρια, ψηλά (≥ {tall:.1f} m): {len(t)}")
if not len(t):
    raise SystemExit("Κανένα ψηλό κτήριο.")

xs = np.arange(np.floor(t[:, 0].min()) - a.size, t[:, 0].max() + a.step, a.step)
ys = np.arange(np.floor(t[:, 1].min()) - a.size, t[:, 1].max() + a.step, a.step)
score = np.zeros((len(xs), len(ys)), int)
for i, x0 in enumerate(xs):
    col = t[(t[:, 0] >= x0) & (t[:, 0] < x0 + a.size)]
    for j, y0 in enumerate(ys):
        score[i, j] = np.count_nonzero((col[:, 1] >= y0) & (col[:, 1] < y0 + a.size))

picks = []
s = score.copy()
while len(picks) < 5 and s.max() > 0:
    i, j = np.unravel_index(np.argmax(s), s.shape)
    x0, y0 = xs[i], ys[j]
    inside = t[(t[:, 0] >= x0) & (t[:, 0] < x0 + a.size) & (t[:, 1] >= y0) & (t[:, 1] < y0 + a.size)]
    picks.append((x0, y0, len(inside), np.median(inside[:, 2]), inside[:, 2].max()))
    # τα τετράγωνα που επικαλύπτουν αυτό βγαίνουν από τη λίστα
    s[(np.abs(xs - x0)[:, None] < a.size) & (np.abs(ys - y0)[None, :] < a.size)] = 0

print(f"\nΤα καλύτερα τετράγωνα {a.size:.0f} × {a.size:.0f} m (Town10 ολόκληρο: {len(ref_tall)} ψηλά κτήρια):")
for k, (x0, y0, n, med, top) in enumerate(picks, 1):
    print(f"  {k}. ψηλά κτήρια {n:3d}, διάμεσο ύψος {med:4.0f} m, ψηλότερο {top:4.0f} m   "
          f"--area {x0:.0f} {x0 + a.size:.0f} {y0:.0f} {y0 + a.size:.0f}   "
          f"(κοίτα: look_at.py {x0 + a.size / 2:.0f} {y0 + a.size / 2:.0f} --top --dist 300)")

import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.patches import Rectangle             # noqa: E402
fig, ax = plt.subplots(figsize=(11, 10))
ax.scatter(b[:, 0], b[:, 1], s=1, c="0.8")
sc = ax.scatter(t[:, 0], t[:, 1], s=4, c=t[:, 2], cmap="viridis")
plt.colorbar(sc, ax=ax, fraction=0.04, label="ύψος κτηρίου (m)")
for k, (x0, y0, *_ ) in enumerate(picks, 1):
    ax.add_patch(Rectangle((x0, y0), a.size, a.size, fill=False, ec="red", lw=1.5))
    ax.text(x0, y0, str(k), color="red", fontsize=12)
ax.set_aspect("equal")
ax.invert_yaxis()
ax.set_title(f"{a.town}: ψηλά κτήρια (≥ {tall:.0f} m) και τα 5 καλύτερα τετράγωνα")
plt.tight_layout()
out = os.path.join(REPO, a.town, f"{a.town}_pick_area.png")
plt.savefig(out, dpi=80)
print(f"\nΕικόνα: {out}")
