"""
Έλεγχος του ανιχνευτή κτηρίων (building_detector.py) με αληθινή καταγραφή, στο Mac (4 Δεκ 2026). Δεν αλλάζει
τίποτα· μόνο τυπώνει.

Συγκρίνει τις 72 αποστάσεις του ανιχνευτή (drives/<καταγραφή>_buildings.csv, από το εργαστήριο) με τον χάρτη κτηρίων
του φίλτρου (building_map.camera_rays) στην ΑΛΗΘΙΝΗ θέση του αυτοκινήτου την ίδια στιγμή (drives/<καταγραφή>.csv,
ίδιο frame). Πάνω από building_max_range (config.yaml) μετράει ως «δεν είδε», όπως στο φίλτρο.

1. Γεωμετρία. Αν κάτι βγει ΠΡΟΣΟΧΗ, ο ανιχνευτής ή κάποια παραδοχή του θέλει διόρθωση πριν μπει στο φίλτρο.
   - Σειρά ακτίνων: κάθε κάμερα του ανιχνευτή πρέπει να ταιριάζει καλύτερα με την ίδια κάμερα του χάρτη και με την
     ίδια φορά (όχι ανάποδα, όχι με άλλη κάμερα).
   - Βάθος «ευθεία μπροστά»: αν το βάθος του CARLA ήταν η απόσταση από την κάμερα, ο ανιχνευτής θα έβγαζε τις ακτίνες
     στις άκρες της εικόνας μακρύτερες από τον χάρτη (στις 3 ακραίες ακτίνες κάθε πλευράς 19–36%, διάμεσα ~25%),
     ενώ στη μέση σωστές.
   - Χρόνος: η καλύτερη συμφωνία πρέπει να είναι με τη θέση του ίδιου frame (μόνο στιγμές που το αυτοκίνητο κινείται).
2. Πόσο συμφωνούν, για τα νούμερα του φίλτρου (δίπλα οι σημερινές τιμές του config.yaml):
   - όπου βλέπουν κτήριο και οι δύο: πόσο διαφέρουν, ανά απόσταση (building_sigma, building_sigma_rel)
   - ο χάρτης έχει κτήριο αλλά ο ανιχνευτής δεν το βλέπει (κρυμμένο): building_miss_prob του φίλτρου, building_miss
     της ψεύτικης κάμερας
   - ο ανιχνευτής βλέπει κτήριο που ο χάρτης δεν έχει, ή πολύ διαφορετική απόσταση (πάνω από 3 φορές το σ του
     φίλτρου σε εκείνη την απόσταση): building_outlier
Ο ανιχνευτής είναι τέλειος (το CARLA δίνει ακριβές βάθος και ετικέτες), άρα οι διαφορές εδώ είναι του χάρτη (κελιά
0,25 m, ό,τι είδε το LiDAR) και των εμποδίων, όχι λάθη κάμερας. Το λάθος μιας αληθινής κάμερας θέλει δική του πηγή.

    python3 building_detector_check.py drive_2026-12-10_10-00-00
"""

import argparse
import os

import numpy as np

from building_map import CAMERAS, bearings, camera_rays
from pf_config import flat, read_file

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVES_DIR = os.path.join(HERE, "drives")
CAMERA_NAMES = {"front": "μπροστά", "right": "δεξιά", "rear": "πίσω", "left": "αριστερά"}

OFFSETS = range(-6, 7)       # frames (20 το δευτερόλεπτο): ο έλεγχος χρόνου ψάχνει ως ±0,3 s
MOVING = 1.0                 # m/s: ο έλεγχος χρόνου κοιτάει μόνο στιγμές που το αυτοκίνητο κινείται τουλάχιστον τόσο
CAP = 3.0                    # m: στους ελέγχους σειράς και χρόνου, διαφορά πάνω από αυτό μετράει σαν 3 m (για να μην
                             # κρίνουν λίγες τεράστιες διαφορές, π.χ. άλλο κτήριο)
CENTRE, EDGE = 12.5, 32.5    # μοίρες: «μέση» της εικόνας |γωνία| ≤ 12,5°, «άκρες» ≥ 32,5° (3 ακτίνες σε κάθε πλευρά)
PLANAR_LIMIT = 0.10          # οι άκρες >10% μακρύτερες από τη μέση → ΠΡΟΣΟΧΗ (με απόσταση αντί για βάθος: ~25%,
                             # σωστά: ~0%· το 10% είναι απλώς κάπου ανάμεσα)
BINS = (0, 10, 20, 35, 50)   # m: ομάδες απόστασης (του χάρτη) για τις διαφορές
MIN_PAIRS = 30               # λιγότερα ζευγάρια από αυτά: «λίγα δεδομένα», χωρίς απόφαση


def load_detector(path, max_range):
    """Το CSV του ανιχνευτή: frames, αποστάσεις (στιγμές × ακτίνες, NaN = δεν είδε ή πάνω από max_range), πλήθη
    pixels, ονόματα στηλών."""
    with open(path) as f:
        header = f.readline().strip().split(",")
    data = np.atleast_2d(np.genfromtxt(path, delimiter=",", skip_header=1))
    n = (len(header) - 1) // 2
    ranges = data[:, 1:1 + n]
    return data[:, 0].astype(int), np.where(ranges <= max_range, ranges, np.nan), data[:, 1 + n:], header[1:1 + n]


def map_rays(drive, rows, step, max_range):
    """Ο χάρτης στην αληθινή θέση των γραμμών rows του CSV της καταγραφής (στιγμές × ακτίνες)."""
    rows = np.clip(rows, 0, len(drive) - 1)
    return camera_rays(drive["gt_x"][rows], drive["gt_y"][rows], np.radians(drive["gt_yaw"][rows]), step, max_range)


def capped_mean(a, b):
    """Μέση διαφορά |a − b| όπου υπάρχουν και τα δύο, με κάθε διαφορά το πολύ CAP (NaN αν είναι λιγότερα από
    MIN_PAIRS). Μέση και όχι διάμεση: στις πλάγιες κάμερες μια πρόσοψη παράλληλη στον δρόμο δίνει σχεδόν ίδιες
    αποστάσεις και ανάποδα, οπότε τη διαφορά την κάνουν οι λιγότερες στιγμές με γωνίες, κενά και διασταυρώσεις."""
    both = ~np.isnan(a) & ~np.isnan(b)
    return np.mean(np.minimum(np.abs(a - b)[both], CAP)) if both.sum() >= MIN_PAIRS else np.nan


def check(drive_csv, buildings_csv):
    """Όλος ο έλεγχος· τυπώνει, και επιστρέφει τα αποτελέσματα (για τις δοκιμές)."""
    cfg = flat(read_file())
    if cfg.get("building_depth_map"):     # ίδιος χάρτης με το φίλτρο (LiDAR + κάμερα βάθους)
        import building_map
        building_map.use_depth_map()
    step, max_range = cfg["building_ray_step"], cfg["building_max_range"]
    n = len(bearings(step))
    out = {}

    frames, det, _, names = load_detector(buildings_csv, max_range)
    expected = [f"{cam}_{k:02d}" for cam in CAMERAS for k in range(n)]
    if names != expected:
        raise SystemExit(f"Οι στήλες του {buildings_csv} δεν είναι οι ακτίνες του χάρτη ({len(names)} αντί "
                         f"{len(expected)}, ή άλλη σειρά): ο ανιχνευτής και ο χάρτης έχουν διαφορετικές ρυθμίσεις.")
    drive = np.genfromtxt(drive_csv, delimiter=",", names=True)
    if "frame" not in drive.dtype.names:
        raise SystemExit(f"Το {drive_csv} δεν έχει στήλη frame (παλιά μορφή).")
    row_of = {f: i for i, f in enumerate(drive["frame"].astype(int))}
    keep = np.array([f in row_of for f in frames])
    frames, det = frames[keep], det[keep]
    rows = np.array([row_of[f] for f in frames])
    print(f"{os.path.basename(buildings_csv)}: {len(frames)} στιγμές"
          + (f" ({np.sum(~keep)} χωρίς γραμμή στο CSV της καταγραφής: αφέθηκαν)" if np.any(~keep) else ""))
    truth = map_rays(drive, rows, step, max_range)

    # ── 1. Γεωμετρία ──
    print("\n1. Γεωμετρία:")
    blocks = list(CAMERAS)
    order_ok = True
    out["order"] = {}
    for ci, cam in enumerate(blocks):
        mine = det[:, ci * n:(ci + 1) * n]
        scores = []
        for cj, other in enumerate(blocks):
            theirs = truth[:, cj * n:(cj + 1) * n]
            for flip in (False, True):
                score = capped_mean(mine, theirs[:, ::-1] if flip else theirs)
                scores.append((np.inf if np.isnan(score) else score, other, flip))
        scores.sort(key=lambda s: s[0])
        best, second = scores[0], scores[1]
        right = best[1] == cam and not best[2]
        enough = np.isfinite(best[0])
        order_ok &= right or not enough
        out["order"][cam] = (best[1], best[2])
        verdict = "λίγα δεδομένα" if not enough else "εντάξει" if right else "ΠΡΟΣΟΧΗ"
        print(f"   σειρά ακτίνων, κάμερα {CAMERA_NAMES[cam]}: ταιριάζει καλύτερα με {CAMERA_NAMES[best[1]]}"
              f"{' ανάποδα' if best[2] else ''} (μέση διαφορά {best[0]:.2f} m· η επόμενη καλύτερη επιλογή "
              f"{CAMERA_NAMES[second[1]]}{' ανάποδα' if second[2] else ''}: {second[0]:.2f} m) → {verdict}")
    out["order_ok"] = order_ok

    angle = np.abs(np.degrees(np.tile(bearings(step), len(blocks))))
    both = ~np.isnan(det) & ~np.isnan(truth) & (truth > 2.0)
    ratio = np.where(both, det / np.where(both, truth, 1.0), np.nan)
    centre = np.nanmedian(ratio[:, angle <= CENTRE]) if np.any(both[:, angle <= CENTRE]) else np.nan
    edge = np.nanmedian(ratio[:, angle >= EDGE]) if np.any(both[:, angle >= EDGE]) else np.nan
    out["planar"] = (centre, edge)
    stretch = edge / centre - 1
    verdict = "λίγα δεδομένα" if np.isnan(stretch) else "εντάξει" if abs(stretch) <= PLANAR_LIMIT else "ΠΡΟΣΟΧΗ"
    print(f"   βάθος ευθεία μπροστά: ανιχνευτής / χάρτης διάμεσα {centre:.3f} στη μέση της εικόνας, {edge:.3f} στις "
          f"άκρες ({100 * stretch:+.1f}%· αν ήταν απόσταση από την κάμερα: ~+25%) → {verdict}")

    moving = drive["vel"][rows] >= MOVING
    score = {}
    for k in OFFSETS:
        score[k] = capped_mean(det[moving], map_rays(drive, rows[moving] + k, step, max_range))
    known = {k: v for k, v in score.items() if not np.isnan(v)}
    best_k = min(known, key=known.get) if known else None
    out["offset"] = best_k
    if best_k is None:
        print("   χρόνος: λίγα δεδομένα (λίγες στιγμές σε κίνηση)")
    else:
        print(f"   χρόνος ({np.sum(moving)} στιγμές σε κίνηση): η καλύτερη συμφωνία είναι με τη θέση του frame "
              f"{best_k:+d} (μέση διαφορά {known[best_k]:.2f} m· στο ίδιο frame {known.get(0, np.nan):.2f} m, "
              f"±1 frame {known.get(-1, np.nan):.2f} / {known.get(1, np.nan):.2f} m) → "
              f"{'εντάξει' if best_k == 0 else 'ΠΡΟΣΟΧΗ'}")

    # ── 2. Συμφωνία με τον χάρτη ──
    print(f"\n2. Σύγκριση με τον χάρτη στην αληθινή θέση (ακτίνες ως {max_range:g} m):")
    seen, in_map = ~np.isnan(det), ~np.isnan(truth)
    both = seen & in_map
    diff = (det - truth)[both]
    r = truth[both]
    sigma = cfg["building_sigma"] + cfg["building_sigma_rel"] * r
    miss = np.sum(in_map & ~seen) / max(in_map.sum(), 1)
    extra = np.sum(seen & ~in_map) / max(seen.sum(), 1)
    far_off = np.mean(np.abs(diff) > 3 * sigma) if len(diff) else np.nan
    out.update(miss=miss, extra=extra, far_off=far_off, both=int(both.sum()))
    print(f"   ο χάρτης έχει κτήριο στο {100 * in_map.mean():.0f}% των ακτίνων, ο ανιχνευτής βλέπει στο "
          f"{100 * seen.mean():.0f}%, και οι δύο στο {100 * both.mean():.0f}%")
    print(f"   κρυμμένα (ο χάρτης έχει κτήριο, ο ανιχνευτής δεν το βλέπει): {100 * miss:.0f}% αυτών του χάρτη"
          f"   [φίλτρο building_miss_prob {cfg['building_miss_prob']:g}· ψεύτικη κάμερα building_miss "
          f"{cfg['building_miss']:g}]")
    print(f"   ο ανιχνευτής βλέπει κτήριο που ο χάρτης δεν έχει: {100 * extra:.0f}% των μετρήσεών του· "
          f"πολύ διαφορετική απόσταση (> 3σ του φίλτρου): {100 * far_off:.0f}% όσων βλέπουν και οι δύο"
          f"   [φίλτρο building_outlier {cfg['building_outlier']:g}]")
    print(f"   διαφορά ανιχνευτής − χάρτης, ανά απόσταση του χάρτη   [φίλτρο: σ = {cfg['building_sigma']:g} + "
          f"{cfg['building_sigma_rel']:g} × απόσταση]")
    out["bins"] = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        inside = (r >= lo) & (r < hi) if hi < BINS[-1] else (r >= lo) & (r <= hi)
        if inside.sum() < MIN_PAIRS:
            print(f"     {lo:>2}–{hi} m: λίγα δεδομένα ({inside.sum()})")
            continue
        d = diff[inside]
        spread = 1.4826 * np.median(np.abs(d - np.median(d)))     # σ από τη διάμεση απόκλιση (δεν το χαλάνε τα λίγα
                                                                  # τεράστια λάθη)
        typical = float(np.median(r[inside]))                     # η διάμεση απόσταση της ομάδας (όχι η μέση της
        out["bins"].append((lo, hi, int(inside.sum()), float(np.median(d)), float(spread), typical))   # ομάδας)
        print(f"     {lo:>2}–{hi} m ({inside.sum()} ακτίνες, διάμεσα {typical:.1f} m): μέση τάση {np.median(d):+.2f} m, "
              f"σ {spread:.2f} m, 90% κάτω από {np.percentile(np.abs(d), 90):.2f} m   [φίλτρο στα {typical:.1f} m: σ "
              f"{cfg['building_sigma'] + cfg['building_sigma_rel'] * typical:.2f} m]")
    return out


def main():
    parser = argparse.ArgumentParser(description="Ανιχνευτής κτηρίων απέναντι στον χάρτη, στην αληθινή θέση")
    parser.add_argument("drive", help="π.χ. drive_2026-12-10_10-00-00 (με ή χωρίς .csv)")
    parser.add_argument("--buildings", help="άλλο CSV του ανιχνευτή (αλλιώς drives/<καταγραφή>_buildings.csv)")
    args = parser.parse_args()
    drive = os.path.basename(args.drive[:-4] if args.drive.endswith(".csv") else args.drive)
    drive_csv = os.path.join(DRIVES_DIR, f"{drive}.csv")
    buildings_csv = args.buildings or os.path.join(DRIVES_DIR, f"{drive}_buildings.csv")
    for path, how in ((drive_csv, "η καταγραφή"),
                      (buildings_csv, "το CSV του ανιχνευτή: πρώτα building_detector.py στο εργαστήριο (βάθος έχουν "
                                      "μόνο οι καταγραφές από 4 Δεκ 2026)")):
        if not os.path.exists(path):
            raise SystemExit(f"Λείπει το {path}: {how}.")
    check(drive_csv, buildings_csv)


if __name__ == "__main__":
    main()
