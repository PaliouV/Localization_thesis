"""
Profiling του λάθους GPS στο UrbanNav ανά «περιοχή» (27 Νοε 2026, ζήτημα της συνάντησης 13 Νοε).

Μέχρι τώρα κάθε διαδρομή του UrbanNav μετρούσε ΟΛΗ ως μία περιοχή (Medium → MILD, Deep → MODERATE, Harsh → STRONG).
Εδώ κάθε ΔΕΥΤΕΡΟΛΕΠΤΟ παίρνει τη δική του «περιοχή», ανάλογα με το πόσο κλειστό είναι το σημείο όπου ήταν το όχημα,
και μετά μαζεύουμε τα δευτερόλεπτα με ίδια περιοχή από όλες τις διαδρομές.

«Πόσο κλειστό» (από τα αρχεία Skymask του UrbanNav, πλησιέστερο σημείο, έως 5 m μακριά):
  κάλυψη:  ποσοστό των 360 κατευθύνσεων όπου τα κτήρια κρύβουν τον ουρανό πάνω από 15°. ΤΟ ΙΔΙΟ μέτρο με το
           town10/canyon_map.py, άρα μπορεί να μεταφερθεί στο Town10 (εκεί: 36 κατευθύνσεις, LiDAR έως ~107 m ύψος).
  γωνία:   μέση γωνία ανύψωσης των κτηρίων στις 360 κατευθύνσεις (όπως η δοκιμή της 15 Νοε).
  Ερμηνεία των 361 τιμών του Skymask: βλ. gnss_sim/urbannav_skymask.py (δική μας, το README δεν την ορίζει).

Δέκτες (όπως στη ρύθμιση): F9P = ublox.f9p + ublox.f9p.splitter · M8T = ublox.m8t.GC + ublox.m8t.GEJ.
Λάθος: από τα errors_<δέκτης>.csv (gnss_sim/urbannav_errors.py): θέση του δέκτη − πραγματική θέση (SPAN-CPT).
Κατάσταση: κινείται > 2 m/s, στάση < 0,5 m/s (όπως στο gps_noise_v2.py)· ό,τι είναι ανάμεσα μετράει μόνο στο «όλα».

Για κάθε ομάδα («κουτί») τυπώνει: δευτερόλεπτα ανά διαδρομή, πόσες ξεχωριστές «επισκέψεις» (συνεχόμενα δευτερόλεπτα
στο ίδιο κουτί), μέσο / διάμεσο / 95% του 2D λάθους, και σε κίνηση κατά μήκος (μέσο με πρόσημο) και εγκάρσια (τυπική
απόκλιση). ⚠️ Το λάθος αλλάζει αργά (tau ~2–3 λεπτά), άρα 600 δευτερόλεπτα ΔΕΝ είναι 600 ανεξάρτητες τιμές:
κουτιά με λίγες επισκέψεις ή λίγα λεπτά τα σημειώνει με «λίγα».

Γράφει και όλα τα δευτερόλεπτα σε gnss_sim/urbannav/profile_seconds.csv (για το επόμενο βήμα: το μοντέλο θορύβου).

    python3 gnss_sim/urbannav_profile.py
"""

import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import urbannav_errors as un            # noqa: E402
import urbannav_skymask as sky          # noqa: E402

RECEIVERS = {"F9P": ["ublox.f9p", "ublox.f9p.splitter"], "M8T": ["ublox.m8t.GC", "ublox.m8t.GEJ"]}
MASK_DEG = 15.0
MAX_SKY_DIST = 5.0                       # m: πιο μακριά από το πλησιέστερο σημείο Skymask → χωρίς περιοχή
MOVING, STOPPED = 2.0, 0.5               # m/s
COVER_BINS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001]
ANGLE_BINS = [0, 20, 30, 40, 50, 60, 90]
FEW_VISITS, FEW_SECONDS = 5, 300         # κάτω από αυτά: «λίγα» δεδομένα
OUT_CSV = os.path.join(HERE, "urbannav", "profile_seconds.csv")


def route_sky(route):
    """Δευτερόλεπτο UTC → (κάλυψη 0–1, μέση γωνία °), για τα δευτερόλεπτα με σημείο Skymask έως 5 m."""
    a = sky.read_skymask(os.path.join(HERE, "urbannav", route, sky.FILES[route]))
    lat0, lon0 = a[:, 0].mean(), a[:, 1].mean()
    tree = cKDTree(sky.to_xy(a[:, 0], a[:, 1], lat0, lon0))
    truth = un.read_truth(os.path.join(HERE, "urbannav", route))
    secs = np.array(list(truth))
    t = np.array([v[:2] for v in truth.values()])
    dist, idx = tree.query(sky.to_xy(t[:, 0], t[:, 1], lat0, lon0))
    angles = a[idx, 3:363]                                   # 360 κατευθύνσεις (η 361η = η 1η)
    ok = dist < MAX_SKY_DIST
    return {round(s): (c, g) for s, c, g, k in zip(secs, (angles > MASK_DEG).mean(axis=1), angles.mean(axis=1), ok) if k}


def collect():
    """Όλα τα δευτερόλεπτα: ένα λεξικό πινάκων ανά δέκτη."""
    data = {name: [] for name in RECEIVERS}
    for route in sky.FILES:
        sky_of = route_sky(route)
        for name, streams in RECEIVERS.items():
            for stream in streams:
                r = np.genfromtxt(os.path.join(HERE, "urbannav", route, f"errors_{stream}.csv"), delimiter=",",
                                  skip_header=1)
                for utc, e, n, along, cross, speed, _ in r:
                    if np.isnan(e) or round(utc) not in sky_of:
                        continue
                    cover, angle = sky_of[round(utc)]
                    data[name].append((route, stream, utc, cover, angle, e, n, along, cross, speed))
    return {name: np.array(rows, dtype=object) for name, rows in data.items()}


def visits(rows):
    """Πόσες ξεχωριστές επισκέψεις: ομάδες συνεχόμενων δευτερολέπτων (ανά διαδρομή και ροή δέκτη)."""
    count = 0
    for key in {(r, s) for r, s in rows[:, :2]}:
        t = np.sort(rows[(rows[:, 0] == key[0]) & (rows[:, 1] == key[1]), 2].astype(float))
        count += 1 + int(np.sum(np.diff(t) > 1.5)) if len(t) else 0
    return count // 2                                         # δύο ροές ανά δέκτη στο ίδιο όχημα: μετράμε μία φορά


def describe(rows, label):
    e = np.hypot(rows[:, 5].astype(float), rows[:, 6].astype(float))
    per_route = [int(np.sum(rows[:, 0] == r)) // 2 for r in sky.FILES]
    n_visits = visits(rows)
    few = "  ⚠️ λίγα" if n_visits < FEW_VISITS or sum(per_route) < FEW_SECONDS else ""
    speed = rows[:, 9].astype(float)
    mov = speed > MOVING
    along, cross = rows[mov, 7].astype(float), rows[mov, 8].astype(float)
    ac = (f"{np.nanmean(along):+7.1f} {np.nanstd(cross):6.1f}" if mov.sum() > 30 else f"{'—':>7} {'—':>6}")
    print(f"  {label:<9} {' / '.join(f'{n:4d}' for n in per_route)}  {n_visits:4d} | {e.mean():6.1f} {np.median(e):6.1f} "
          f"{np.percentile(e, 95):6.1f} | {ac}{few}")


def table(data, column, bins, fmt, title):
    print(f"\n{title}")
    for name, rows in data.items():
        values = rows[:, column].astype(float)
        speed = rows[:, 9].astype(float)
        for state, sel in (("όλα", np.ones(len(rows), bool)), ("κίνηση", speed > MOVING), ("στάση", speed < STOPPED)):
            print(f"\n {name}, {state}")
            print(f"  {'κουτί':<9} {'δευτ. M / D / H':>21}  επισκ. | {'μέσο':>6} {'διάμ.':>6} {'95%':>6} | "
                  f"{'κ.μήκ.':>7} {'σ εγκ.':>6}   (m)")
            for lo, hi in zip(bins[:-1], bins[1:]):
                part = rows[sel & (values >= lo) & (values < hi)]
                if len(part):
                    describe(part, fmt(lo, hi))


if __name__ == "__main__":
    data = collect()
    with open(OUT_CSV, "w") as f:
        f.write("receiver,route,stream,utc_sec,cover,mean_angle_deg,err_east,err_north,err_along,err_cross,speed\n")
        for name, rows in data.items():
            for r in rows:
                f.write(f"{name},{r[0]},{r[1]},{r[2]:.0f},{r[3]:.4f},{r[4]:.2f},{r[5]:.3f},{r[6]:.3f},{r[7]:.3f},"
                        f"{r[8]:.3f},{r[9]:.3f}\n")
    print(f"όλα τα δευτερόλεπτα → {os.path.relpath(OUT_CSV)}")
    pct = lambda lo, hi: f"{100 * lo:.0f}–{min(100, 100 * hi):.0f}%"
    table(data, 3, COVER_BINS, pct, f"1. Κατά ΚΑΛΥΨΗ (% κατευθύνσεων με κτήρια πάνω από {MASK_DEG:.0f}°, όπως το town10/canyon_map.py)")
    table(data, 4, ANGLE_BINS, lambda lo, hi: f"{lo}–{hi}°", "2. Κατά ΜΕΣΗ ΓΩΝΙΑ των κτηρίων")
    town = np.load(os.path.join(os.path.dirname(HERE), "town10", "town10_canyon.npz"))["blocked"]
    print("\n3. Town10 (town10_canyon.npz, σημεία δρόμου ανά 3 m), πόσα σημεία σε κάθε κουτί κάλυψης:")
    print("  " + "   ".join(f"{pct(lo, hi)}: {100 * np.mean((town >= lo) & (town < hi)):.0f}%"
                           for lo, hi in zip(COVER_BINS[:-1], COVER_BINS[1:])))
