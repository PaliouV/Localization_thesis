"""
Ο χάρτης κτηρίων του Town10, για την κάμερα βάθους κτηρίων του particle_filter.py (4 Δεκ 2026).

Τι μετράει η κάμερα (όταν γίνει η αληθινή, με κάμερα βάθους + σημασιολογική κάμερα): οι 4 κάμερες του BMW_spawn.py
(μπροστά, πίσω, αριστερά, δεξιά, 90° η καθεμία, δηλαδή όλος ο κύκλος γύρω από το αυτοκίνητο). Για κάθε κατεύθυνση
(ακτίνα, ανά RAY_STEP μοίρες), η ΟΡΙΖΟΝΤΙΑ απόσταση από την κάμερα μέχρι το πρώτο κτήριο (ετικέτα Building ή Wall).
Αν δεν υπάρχει κτήριο ως MAX_RANGE m: «τίποτα» (NaN).

Ο χάρτης: τα σημεία του χάρτη LiDAR (town10/town10_lidar_map_sweep.npz) με ετικέτα Building (3) ή Wall (4), σε ύψος
BAND (ύψος δρόμου: αυτό το κομμάτι της πρόσοψης το βλέπει η κάμερα από 3 m και πέρα). Κάτοψη σε πλέγμα CELL m:
κάθε κελί «κτήριο» ή «ελεύθερο». Για κάθε ελεύθερο κελί, η απόσταση από το πιο κοντινό κτήριο (distance transform).
Μια ακτίνα «πηδάει» κάθε φορά σχεδόν όσο αυτή η απόσταση (sphere tracing), οπότε φτάνει γρήγορα στο κτήριο.

Δοκιμή:
    python3 building_map.py
"""

import os

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import town

HERE = os.path.dirname(os.path.abspath(__file__))
MAP_FILE = town.path("lidar_map_sweep.npz")    # town10/town10_lidar_map_sweep.npz, ή της πόλης του --town (town.py)
DEPTH_MAP_FILE = town.path("depth_map.npz")    # συμπλήρωμα (use_depth_map)
GEOMETRY_FILE = os.path.join(HERE, "drives", "camera_front_geometry.json")

CELL = 0.25                  # m: κελί της κάτοψης
BAND = (0.5, 4.0)            # m: ύψος των σημείων του χάρτη που κρατάμε (πάνω από τον δρόμο, z = 0)
BUILDING_TAGS = (3, 4)       # ετικέτες CARLA: Building, Wall
MAX_STEPS = 80               # το πολύ τόσα «πηδήματα» ανά ακτίνα

# Οι 4 κάμερες του BMW_spawn.py, σε συντεταγμένες αυτοκινήτου (x μπροστά, y δεξιά, όπως στο CARLA), από το κουτί του
# BMW (drives/camera_front_geometry.json: extent x 2,306 m, y 1,121 m): μπροστά 0,25·x, πίσω −0,70·x, πλάγια −0,30·x και
# ±0,85·y. Γωνία κάμερας: 0 μπροστά, 90° δεξιά (στο CARLA οι θετικές γωνίες είναι προς τα δεξιά), 180° πίσω, −90° αριστερά.
_BOX_X, _BOX_Y = 2.3055028915405273, 1.1208566427230835
CAMERAS = {"front": (0.25 * _BOX_X, 0.0, 0.0),
           "right": (-0.30 * _BOX_X, 0.85 * _BOX_Y, np.pi / 2),
           "rear": (-0.70 * _BOX_X, 0.0, np.pi),
           "left": (-0.30 * _BOX_X, -0.85 * _BOX_Y, -np.pi / 2)}
HALF_FOV = np.radians(45)    # κάθε κάμερα βλέπει ±45° (fov 90 στο BMW_spawn.py)


def _ground_z(xy):
    """Ύψος του δρόμου κάτω από κάθε σημείο: στο Town10 ο δρόμος είναι στο z = 0 (όπως πριν, ίδια νούμερα). Στις άλλες
    πόλεις (13 Δεκ 2026) το έδαφος ανεβοκατεβαίνει (π.χ. Town13), οπότε το BAND μετριέται από το z του πιο κοντινού
    κέντρου λωρίδας του χάρτη λωρίδων. ⚠️ Για σημεία μακριά από δρόμο (πίσω αυλές) είναι προσέγγιση."""
    if town.IS_TOWN10:
        return 0.0
    lanes = np.genfromtxt(town.path("lanes.csv"), delimiter=",", names=True, usecols=("x", "y", "z"))
    _, index = cKDTree(np.c_[lanes["x"], lanes["y"]]).query(xy)
    return lanes["z"][index]


def _build_grid(files=(MAP_FILE,)):
    """Η κάτοψη των κτηρίων και η απόσταση κάθε κελιού από το πιο κοντινό κτήριο (m). files: ένας ή περισσότεροι
    χάρτες σημείων (ίδια μορφή), που ενώνονται."""
    xy = []
    for f in files:
        data = np.load(f)
        points, tag = data["points"], data["tag"]
        z = points[:, 2] - _ground_z(points[:, :2])
        keep = np.isin(tag, BUILDING_TAGS) & (z >= BAND[0]) & (z <= BAND[1])
        xy.append(points[keep, :2].astype(float))
    xy = np.vstack(xy)
    x0, y0 = np.floor(xy.min(axis=0)) - 5.0
    nx, ny = (np.ceil((xy.max(axis=0) - (x0, y0)) / CELL) + 20 / CELL).astype(int)
    occupied = np.zeros((nx, ny), bool)
    occupied[((xy[:, 0] - x0) / CELL).astype(int), ((xy[:, 1] - y0) / CELL).astype(int)] = True
    distance = ndimage.distance_transform_edt(~occupied) * CELL
    return x0, y0, occupied, distance.astype(np.float32)


X0, Y0, OCCUPIED, DISTANCE = _build_grid()
NX, NY = OCCUPIED.shape
_FLAT = DISTANCE.ravel()


def use_depth_map():
    """Συμπληρώνει τον χάρτη LiDAR με τον χάρτη της κάμερας βάθους (town10/depth_mapping.py, 4 Δεκ 2026): κτήρια που
    το LiDAR δεν βλέπει (π.χ. οι πολυκατοικίες BP_Apartment04_*). Διακόπτης building_depth_map στο config.yaml."""
    global X0, Y0, OCCUPIED, DISTANCE, NX, NY, _FLAT
    if not os.path.exists(DEPTH_MAP_FILE):
        raise SystemExit(f"Δεν υπάρχει το {DEPTH_MAP_FILE}: φτιάχνεται στο εργαστήριο (town10/ ή other_town/depth_mapping.py).")
    X0, Y0, OCCUPIED, DISTANCE = _build_grid((MAP_FILE, DEPTH_MAP_FILE))
    NX, NY = OCCUPIED.shape
    _FLAT = DISTANCE.ravel()


def bearings(step_deg):
    """Οι γωνίες των ακτίνων μέσα σε μία κάμερα (rad, 0 = κέντρο της εικόνας, θετικές προς τα δεξιά): στη μέση κάθε
    κομματιού step_deg μοιρών, π.χ. με 5°: −42,5°, −37,5°, …, +42,5° (18 ακτίνες)."""
    n = int(round(90 / step_deg))
    return np.radians(-45 + step_deg * (np.arange(n) + 0.5))


def _load_c():
    """Η γρήγορη έκδοση σε C (building_cast.c, ίδια νούμερα), αν έχει μεταγλωττιστεί σε αυτόν τον υπολογιστή."""
    import ctypes
    path = os.path.join(HERE, "building_cast.so")
    if not os.path.exists(path):
        return None
    lib = ctypes.CDLL(path)
    dbl, flt = np.ctypeslib.ndpointer(np.float64, flags="C"), np.ctypeslib.ndpointer(np.float32, flags="C")
    lib.cast_rays.argtypes = [dbl, dbl, dbl, dbl, ctypes.c_long, flt, ctypes.c_long, ctypes.c_long, ctypes.c_double,
                              ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double, dbl]
    lib.cast_rays.restype = None
    return lib


_C = _load_c()


def cast(px, py, angle, max_range):
    """Ακτίνες από τα σημεία (px, py) προς τις γωνίες angle (rad, του κόσμου). Όλα πίνακες ίδιου μεγέθους.
    Επιστρέφει την απόσταση ως το πρώτο κτήριο (m), ή NaN αν δεν υπάρχει κτήριο ως max_range (ή βγαίνει από τον χάρτη).
    Σημείο που είναι ήδη μέσα σε κτήριο: απόσταση 0. Με τη C αν υπάρχει (3 φορές πιο γρήγορα), αλλιώς numpy."""
    if _C is None:
        return _cast_numpy(px, py, angle, max_range)
    px, py, angle = np.broadcast_arrays(np.asarray(px, float), np.asarray(py, float), np.asarray(angle, float))
    shape = px.shape
    px, py, angle = (np.ascontiguousarray(a.ravel()) for a in (px, py, angle))
    out = np.empty(len(px))
    pow2 = int(np.log2(CELL) == round(np.log2(CELL)))
    _C.cast_rays(px, py, np.cos(angle), np.sin(angle), len(px), _FLAT, NX, NY, float(X0), float(Y0), CELL, pow2,
                 MAX_STEPS, float(max_range), out)
    return out.reshape(shape)


def _cast_numpy(px, py, angle, max_range):
    """Η αρχική έκδοση (numpy), ίδια νούμερα με τη C."""
    px, py, angle = np.broadcast_arrays(np.asarray(px, float), np.asarray(py, float), np.asarray(angle, float))
    shape = px.shape
    px, py, angle = px.ravel(), py.ravel(), angle.ravel()
    dx, dy = np.cos(angle), np.sin(angle)
    t = np.zeros(len(px))
    result = np.full(len(px), np.nan)
    active = np.arange(len(px))
    safe = 1.5 * CELL                          # το σημείο και το κτήριο μπορεί να μην είναι στο κέντρο του κελιού τους
    for _ in range(MAX_STEPS):
        x = px[active] + t[active] * dx[active]
        y = py[active] + t[active] * dy[active]
        i = ((x - X0) / CELL).astype(int)
        j = ((y - Y0) / CELL).astype(int)
        inside = (i >= 0) & (i < NX) & (j >= 0) & (j < NY)
        d = np.full(len(active), np.inf)
        d[inside] = _FLAT[i[inside] * NY + j[inside]]
        hit = d == 0
        result[active[hit]] = t[active[hit]]
        t[active] += np.maximum(d - safe, 0.5 * CELL)
        active = active[~hit & inside & (t[active] <= max_range)]
        if len(active) == 0:
            break
    result[result > max_range] = np.nan
    return result.reshape(shape)


def camera_rays(x, y, yaw, step_deg, max_range):
    """Η μέτρηση της κάμερας κτηρίων αν το αυτοκίνητο ήταν στο (x, y) με κατεύθυνση yaw (rad). Ένα σημείο ή πίνακες
    (π.χ. όλα τα particles). Επιστρέφει πίνακα (σημεία × ακτίνες): για κάθε κάμερα με τη σειρά του CAMERAS, οι ακτίνες
    της από αριστερά προς τα δεξιά. Τιμή = απόσταση ως το πρώτο κτήριο (m) ή NaN."""
    x, y, yaw = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float), np.atleast_1d(yaw).astype(float)
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    local = bearings(step_deg)
    starts_x, starts_y, angles = [], [], []
    for fwd, right, cam_yaw in CAMERAS.values():
        starts_x.append(np.repeat(x[:, None] + fwd * c - right * s, len(local), axis=1))
        starts_y.append(np.repeat(y[:, None] + fwd * s + right * c, len(local), axis=1))
        angles.append(yaw[:, None] + cam_yaw + local[None, :])
    return cast(np.hstack(starts_x), np.hstack(starts_y), np.hstack(angles), max_range)


if __name__ == "__main__":
    import time
    print(f"κάτοψη: {NX} × {NY} κελιά των {CELL} m, κτήριο στο {100 * OCCUPIED.mean():.1f}% των κελιών")
    drive = os.path.join(HERE, "drives", "drive_2026-10-30_20-45-55.csv")
    data = np.genfromtxt(drive, delimiter=",", names=True)
    gx, gy, gyaw = data["gt_x"][::20], data["gt_y"][::20], np.radians(data["gt_yaw"][::20])
    t0 = time.perf_counter()
    rays = camera_rays(gx, gy, gyaw, 5, 50)
    print(f"αληθινές θέσεις (1 το δευτερόλεπτο, {len(gx)}): {rays.shape[1]} ακτίνες, χρόνος {time.perf_counter() - t0:.2f} s")
    print(f"  ακτίνες που βρίσκουν κτήριο ως 50 m: {100 * np.mean(~np.isnan(rays)):.0f}%, "
          f"απόσταση διάμεση {np.nanmedian(rays):.1f} m")
    print(f"  αληθινή θέση μέσα σε κτήριο του χάρτη: {100 * np.mean(rays[:, 0] == 0):.2f}% των θέσεων")
    for name, k in zip(CAMERAS, range(4)):
        block = rays[:, k * 18:(k + 1) * 18]
        print(f"  {name:5s}: βρίσκει κτήριο {100 * np.mean(~np.isnan(block)):3.0f}%, διάμεση {np.nanmedian(block):5.1f} m")
    px = gx[100] + np.random.default_rng(0).normal(0, 5, 1000)
    py = gy[100] + np.random.default_rng(1).normal(0, 5, 1000)
    pyaw = np.full(1000, gyaw[100])
    t0 = time.perf_counter()
    for _ in range(5):
        camera_rays(px, py, pyaw, 5, 50)
    print(f"1000 σωματίδια × 72 ακτίνες: {(time.perf_counter() - t0) / 5 * 1000:.0f} ms τη φορά")
