"""
Τελικά τρεξίματα της εργασίας (7 Δεκ 2026): τι προσθέτει κάθε αισθητήρας, στους δύο δέκτες.

Καταγραφές: όσες έχουν βάθος (drives/*_buildings.csv), σε δύο ομάδες που δείχνονται χωριστά:
    dev      = οι 9 πάνω στις οποίες ρυθμίστηκαν τα building_temper (α) και η ανάκαμψη
    holdout  = οι 3 της 7 Δεκ 2026, που το φίλτρο δεν είχε δει (κανένα νούμερο δεν ρυθμίστηκε πάνω τους)
Δέκτες:     F9P, M8T (με τις ρυθμίσεις τους από το config.yaml)
Φίλτρα:     1 gps_only · 2 +πυξίδα · 3 +πυξίδα+λωρίδες · 4 +πυξίδα+κτήρια · 5 όλα ·
            6 όλα με το δύσκολο σενάριο λαθών αναγνώρισης · 7 όλα με GPS harder
            (1–6 με GPS profile normal· λωρίδες και κτήρια από τους αληθινούς ανιχνευτές)
Seeds:      0–19
Σύνολο:     12 × 2 × 7 × 20 = 3360 τρεξίματα, 8 μαζί.

Γράφει κάθε τρέξιμο στο final_runs.csv μόλις τελειώσει. Αν σταματήσει, ξανατρέχοντάς το συνεχίζει.
    python3 final_runs.py              # τρέχει (ή συνεχίζει) και τυπώνει τους πίνακες
    python3 final_runs.py --summary    # μόνο οι πίνακες από το CSV
    python3 final_runs.py --town town13   # άλλη πόλη (13 Δεκ 2026): οι καταγραφές drives/town13_drive_*,
                                          # όλες στην ομάδα «town13», αποτελέσματα στο final_runs_town13.csv
"""

import csv
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

import compare_gps_models as cmp     # ίδια ανάγνωση της εξόδου του φίλτρου (PATTERNS)

HERE = os.path.dirname(os.path.abspath(__file__))
TOWN = sys.argv[sys.argv.index("--town") + 1] if "--town" in sys.argv else "town10"
OUT = os.path.join(HERE, "final_runs.csv" if TOWN == "town10" else f"final_runs_{TOWN}.csv")
HOLDOUT = {"drive_2026-12-07_14-34-03.csv", "drive_2026-12-07_15-10-29.csv", "drive_2026-12-07_15-30-03.csv"}
PREFIX = "drive_" if TOWN == "town10" else f"{TOWN}_drive_"     # οι καταγραφές άλλης πόλης: <town>_drive_...
DRIVES = sorted(os.path.basename(p).replace("_buildings.csv", ".csv")
                for p in glob.glob(os.path.join(HERE, "drives", PREFIX + "*_buildings.csv"))
                if os.path.basename(p) != "drive_2026-12-04_14-55-13_buildings.csv")   # δοκιμή 1 λεπτού, όχι καταγραφή
RECEIVERS = ["f9p", "m8t"]
SEEDS = range(20)

NORMAL = ["--gps-model", "profile", "--gps-scenario", "normal"]
LANES = ["--lanes", "--lane-source", "detector"]
BUILD = ["--buildings", "--building-source", "detector"]
# δύσκολο σενάριο λαθών αναγνώρισης (config.yaml: λωρίδες CULane 0.25 / 0.13 / 0.21, κτήρια 0.2 / 0.2)
HARD = ["--camera-seg-miss", "0.25", "--camera-false-line", "0.13", "--camera-type-flip", "0.21",
        "--building-seg-miss", "0.2", "--building-seg-false", "0.2"]
# Νύχτα (12 Δεκ 2026): οι κάμερες semantic / βάθους του CARLA δεν αλλάζουν με το φως, οπότε η νύχτα μπαίνει μόνο ως
# μεγαλύτερα λάθη αναγνώρισης και βάθους στον «κόσμο». Το φίλτρο μένει όπως ρυθμίστηκε για τη μέρα. Πηγές:
#   λωρίδες: CLRNet (arXiv 2203.10350, Πίνακας 1, CULane, ResNet18): F1 κανονικές 93,3, νύχτα 75,1. Με την ίδια
#     αναλογία precision / recall με το δύσκολο σενάριο (0,87 / 0,75): recall 0,70, precision 0,81 → χαμένες 0.30,
#     λάθος γραμμή 0.19 (δικός μας υπολογισμός). ⚠️ Συνεχής / διακεκομμένη: πηγή για νύχτα δεν βρέθηκε, 0.21 όπως το δύσκολο.
#   κτήρια: ACDC (arXiv 2104.13395, Πίνακας XXXIII, DeepLabv3+ για νύχτα): building IoU 85,0 (μέρα 92,7). Με την
#     αναλογία χαμένα / ψεύτικα 1,7 (Xiang 2019, όπως τη μέρα): 0.10 χαμένα, 0.06 ψεύτικα (δικός μας υπολογισμός).
#   βάθος: md4all (Gasperini 2023, arXiv 2308.09711, Πίνακας 1, nuScenes, md4all-AD με επίβλεψη LiDAR): absRel μέρα
#     0,121 → νύχτα 0,182 (×1,51), μεγάλα λάθη 1 − δ1: 12,0% → 24,7% (×2,06). Οι δικές μας τιμές επί αυτά:
#     σ 7% → 10.6%, μεγάλα λάθη 4% → 8.2% (δικός μας υπολογισμός).
NIGHT = ["--camera-seg-miss", "0.30", "--camera-false-line", "0.19", "--camera-type-flip", "0.21",
         "--building-seg-miss", "0.10", "--building-seg-false", "0.06",
         "--building-range-noise", "0.106", "--building-range-outlier", "0.082"]
# Βροχή (13 Δεκ 2026): όπως η νύχτα, μόνο στον «κόσμο». Πηγές:
#   λωρίδες: VPGNet (arXiv 1710.06288, Πίνακας 5, F1 ανά είδος γραμμής): η βροχή δεν βγαίνει χειρότερη από τη μέρα
#     χωρίς βροχή (μέσος όρος 4 ειδών ~0,61 έναντι ~0,55· νύχτα ~0,48) → μένουν οι τιμές της μέρας. ⚠️ Μικρό σύνολο
#     δεδομένων και άλλη μετρική (εντοπισμός + είδος), οπότε είναι ένδειξη, όχι ακριβές νούμερο.
#   κτήρια: ACDC (arXiv 2104.13395, Πίνακας XI, DeepLabv3+ για βροχή): building IoU 93,9, όσο τη μέρα (92,7) → τιμές μέρας.
#   βάθος: md4all (arXiv 2308.09711, Πίνακας 1, nuScenes, md4all-AD με επίβλεψη LiDAR): absRel 0,121 → 0,156 (×1,30),
#     μεγάλα λάθη 1 − δ1: 12,0% → 17,2% (×1,44) → σ 7% → 9.1%, μεγάλα λάθη 4% → 5.7% (δικός μας υπολογισμός).
#   Ολίσθηση τροχών στη βροχή: δεν μπαίνει (πηγή με νούμερο δεν βρέθηκε· σε κανονική οδήγηση ~0,14% της ταχύτητας,
#   arXiv 2505.04438 §IV-B.3, μικρότερο από το λάθος κλίμακας 0,5% και τον θόρυβο 5 cm/s που έχουμε ήδη).
RAIN = ["--building-range-noise", "0.091", "--building-range-outlier", "0.057"]
SETUP = {
    "1_gps_only": NORMAL + ["--no-compass", "--no-lanes", "--no-buildings"],
    "2_compass": NORMAL + ["--compass", "--no-lanes", "--no-buildings"],
    "3_lanes": NORMAL + ["--compass"] + LANES + ["--no-buildings"],
    "4_buildings": NORMAL + ["--compass", "--no-lanes"] + BUILD,
    "5_all": NORMAL + ["--compass"] + LANES + BUILD,
    "6_all_hard_rec": NORMAL + ["--compass"] + LANES + BUILD + HARD,
    "7_all_gps_harder": ["--gps-model", "profile", "--gps-scenario", "harder", "--compass"] + LANES + BUILD,
    "8_all_night": NORMAL + ["--compass"] + LANES + BUILD + NIGHT,
    "9_all_rain": NORMAL + ["--compass"] + LANES + BUILD + RAIN,
}
FIELDS = ["receiver", "setup", "group", "drive", "seed"] + list(cmp.PATTERNS) + ["found_s"]


def run(receiver, setup, drive, seed):
    import re, subprocess
    out = subprocess.run([sys.executable, os.path.join(HERE, "particle_filter.py"), "--receiver", receiver,
                          "--csv", drive, "--seed", str(seed), "--town", TOWN] + SETUP[setup],
                         capture_output=True, text=True, cwd=HERE).stdout
    group = TOWN if TOWN != "town10" else "holdout" if drive in HOLDOUT else "dev"
    row = {"receiver": receiver, "setup": setup, "group": group,
           "drive": drive, "seed": seed}
    for name, pattern in cmp.PATTERNS.items():
        m = re.search(pattern, out)
        row[name] = float(m.group(1)) if m else np.nan
    m = re.search(rf"βρήκε τη θέση .*στα {cmp.NUM} s", out)
    row["found_s"] = float(m.group(1)) if m else np.nan
    return row


def done_keys():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as f:
        return {(r["receiver"], r["setup"], r["drive"], int(r["seed"])) for r in csv.DictReader(f)}


def summary():
    with open(OUT) as f:
        rows = list(csv.DictReader(f))
    print(f"\n{len(rows)} τρεξίματα. Κάθε κελί: μέσος όρος (καταγραφές × seeds). "
          f"μέσα95 = πόσο συχνά το αυτοκίνητο ήταν μέσα στον κύκλο 95% του φίλτρου.")
    for receiver in RECEIVERS:
        for group in ("holdout", "dev", TOWN):
            part_g = [r for r in rows if r["receiver"] == receiver and r["group"] == group]
            if not part_g:
                continue
            print(f"\n{receiver.upper()} · {group} ({len({r['drive'] for r in part_g})} καταγραφές)")
            print(f"  {'φίλτρο':<17} {'n':>4} | {'GPS':>5} | {'μέσο':>5} {'διάμ.':>5} {'95%':>5} {'μέγ.':>6} | "
                  f"{'μέσα95':>6} {'σίγ.λάθ':>7} | {'χειρότ.':>7}")
            for setup in SETUP:
                part = [r for r in part_g if r["setup"] == setup]
                if not part:
                    continue
                v = lambda k: np.array([float(r[k]) for r in part])
                print(f"  {setup:<17} {len(part):4d} | {np.nanmean(v('gps_mean')):5.2f} | "
                      f"{np.nanmean(v('mean')):5.2f} {np.nanmean(v('median')):5.2f} {np.nanmean(v('p95')):5.2f} "
                      f"{np.nanmean(v('max')):6.2f} | {np.nanmean(v('inside')):5.1f}% {np.nanmean(v('wrong')):6.1f}% | "
                      f"{np.nanmax(v('mean')):7.2f}")


if __name__ == "__main__":
    if "--summary" not in sys.argv:
        missing = HOLDOUT - set(DRIVES) if TOWN == "town10" else set()
        if not DRIVES:
            sys.exit(f"Καμία καταγραφή {PREFIX}* με _buildings.csv στο drives/")
        if missing:
            sys.exit(f"Λείπουν καταγραφές hold-out: {sorted(missing)}")
        skip = done_keys()
        jobs = [(r, s, d, k) for r in RECEIVERS for s in SETUP for d in DRIVES for k in SEEDS
                if (r, s, d, k) not in skip]
        print(f"{TOWN}: {len(DRIVES)} καταγραφές, {len(jobs)} τρεξίματα να γίνουν "
              f"({len(skip)} υπάρχουν ήδη)", flush=True)
        new_file = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as f, ThreadPoolExecutor(max_workers=8) as pool:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            futures = [pool.submit(run, *job) for job in jobs]
            for i, fut in enumerate(as_completed(futures), 1):
                writer.writerow(fut.result())
                f.flush()
                if i % 50 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}", flush=True)
    summary()
