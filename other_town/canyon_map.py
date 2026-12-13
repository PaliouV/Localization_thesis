"""
Κάλυψη ουρανού («πόσο urban canyon») ενός κομματιού άλλης πόλης (13 Δεκ 2026), για το μοντέλο GPS profile
(gps_noise_profile.py: ζώνες <80% / 80–90% / >90%). Ίδιος υπολογισμός με το town10/canyon_map.py (36 κατευθύνσεις,
15°, ως 120 m, κεραία 2 m), με δύο διαφορές, γιατί το έδαφος των άλλων πόλεων δεν είναι επίπεδο στο z = 0:
  - τα ύψη των κτηρίων μετριούνται από το z του πιο κοντινού δρόμου (όπως στο building_map.py)
  - τα σημεία δρόμου είναι τα κέντρα λωρίδων του <town>_lanes.csv (ανά 3 m), όχι το πλέγμα του OpenDRIVE
⚠️ Στο Town10 οι κάλυψη βγήκε από τον χάρτη LiDAR με autopilot (town10_lidar_map.npz)· εδώ από τη σάρωση (sweep).

Χωρίς CARLA (Mac), αφού έρθουν από το εργαστήριο τα <town>_lanes.csv και <town>_lidar_map_sweep.npz:
    python3 other_town/canyon_map.py town13
Έξοδος: <town>/<town>_canyon.npz (+ <town>_canyon.png για να το δούμε)
"""

import os
import sys

import numpy as np
from scipy.spatial import cKDTree

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "town10"))
from canyon_map import CELL, MASK_DEG, ROAD_STEP, blocked_fraction, height_grid   # noqa: E402  (ίδιος κώδικας)

name = sys.argv[1] if len(sys.argv) > 1 else "town13"
folder = os.path.join(REPO, name)
lanes = np.genfromtxt(os.path.join(folder, f"{name}_lanes.csv"), delimiter=",", names=True, usecols=("x", "y", "z"))
lane_xy = np.c_[lanes["x"], lanes["y"]]
tree = cKDTree(lane_xy)

points = np.load(os.path.join(folder, f"{name}_lidar_map_sweep.npz"))["points"].astype(float)
_, near = tree.query(points[:, :2])
rel = points.copy()
rel[:, 2] = points[:, 2] - lanes["z"][near]          # ύψος πάνω από τον δρόμο
rel = rel[rel[:, 2] > 0]

grid, gx0, gy0 = height_grid(rel)
# σημεία δρόμου ανά ROAD_STEP m: ένα κέντρο λωρίδας ανά κελί ROAD_STEP × ROAD_STEP
cells = np.floor(lane_xy / ROAD_STEP).astype(np.int64)
_, first = np.unique(cells, axis=0, return_index=True)
rx, ry = lane_xy[first, 0], lane_xy[first, 1]
blocked = blocked_fraction(rx, ry, grid, gx0, gy0)

np.savez_compressed(os.path.join(folder, f"{name}_canyon.npz"), x=rx, y=ry, blocked=blocked)
print(f"{len(rx)} σημεία δρόμου (κελί πλέγματος υψών {CELL} m)")
for lo, hi in [(0, .8), (.8, .9), (.9, 1.01)]:
    print(f"  κρυμμένος ορίζοντας {lo:4.0%}–{min(hi, 1):4.0%}: {np.mean((blocked >= lo) & (blocked < hi)):5.1%} των σημείων")

import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
fig, ax = plt.subplots(figsize=(10, 10))
ax.scatter(rel[::20, 0], rel[::20, 1], s=0.2, c="0.7")
sc = ax.scatter(rx, ry, c=100 * blocked, s=9, cmap="RdYlGn_r", vmin=0, vmax=100)
plt.colorbar(sc, ax=ax, fraction=0.04, label=f"% ορίζοντα κρυμμένο πάνω από {MASK_DEG:.0f}°")
ax.set_aspect("equal")
ax.invert_yaxis()
ax.set_xlabel("CARLA x (m)")
ax.set_ylabel("CARLA y (m)")
ax.set_title(f"{name}: κρυμμένος ουρανός πάνω από 15° (από LiDAR)")
plt.tight_layout()
plt.savefig(os.path.join(folder, f"{name}_canyon.png"), dpi=80)
print(f"Αποθηκεύτηκαν: {name}_canyon.npz, {name}_canyon.png")
