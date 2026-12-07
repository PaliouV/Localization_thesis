"""
Σύγκριση του παλιού και του νέου θορύβου GPS στο φίλτρο (29 Νοε 2026, branch gps-noise-profile).
Δέκτης: F9P (προεπιλογή) ή M8T με --receiver m8t (3 Δεκ 2026).

Θόρυβος GPS:  v2 (παλιό, ζώνες με το χέρι) · profile normal · profile harder («ένα σκαλοπάτι πάνω»)
Φίλτρο:       «μόνο GPS» (χωρίς λωρίδες, χωρίς πυξίδα) · «πλήρες» (λωρίδες από τον ανιχνευτή + πυξίδα) ·
              «πλήρες + κτήρια» (full_b, 6 Δεκ 2026: + κτήρια από τον αληθινό ανιχνευτή, μόνο στις καταγραφές με βάθος)
Καταγραφές:   όσες έχουν αρχείο ανιχνευτή λωρίδων (drives/*_lanes.csv): 18 στις 6 Δεκ 2026, οι 9 με βάθος
Seeds:        0–19

Κάθε τρέξιμο ~6 s· 3 × 2 × 9 × 20 = 1080 τρεξίματα, 8 μαζί → ~15 λεπτά στο Mac.
Γράφει κάθε τρέξιμο στο compare_gps_models.csv (M8T: compare_gps_models_m8t.csv), μία γραμμή μόλις τελειώσει,
και στο τέλος τυπώνει περίληψη.
Αν σταματήσει στη μέση, ξανατρέχοντάς το συνεχίζει από εκεί που έμεινε (παραλείπει ό,τι υπάρχει ήδη στο CSV).

    python3 compare_gps_models.py              # τρέχει (ή συνεχίζει) και τυπώνει περίληψη
    python3 compare_gps_models.py --summary    # μόνο η περίληψη από το CSV
    python3 compare_gps_models.py --receiver m8t [--summary]    # το ίδιο για τον M8T (δικό του CSV)
"""

import csv
import glob
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RECEIVER = sys.argv[sys.argv.index("--receiver") + 1] if "--receiver" in sys.argv else "f9p"
if RECEIVER not in ("f9p", "m8t"):
    sys.exit("--receiver: f9p ή m8t")
OUT = os.path.join(HERE, "compare_gps_models.csv" if RECEIVER == "f9p" else f"compare_gps_models_{RECEIVER}.csv")
DRIVES = sorted(os.path.basename(p).replace("_lanes.csv", ".csv") for p in glob.glob(os.path.join(HERE, "drives", "*_lanes.csv")))
SEEDS = range(20)
NOISE = {"v2": ["--gps-model", "v2"],
         "normal": ["--gps-model", "profile", "--gps-scenario", "normal"],
         "harder": ["--gps-model", "profile", "--gps-scenario", "harder"]}
SETUP = {"gps_only": ["--no-lanes", "--no-compass"],
         "full": ["--lanes", "--lane-source", "detector", "--compass"],
         # 6 Δεκ 2026: και με κτήρια (αληθινός ανιχνευτής), μόνο στις καταγραφές με βάθος (drives/*_buildings.csv)
         "full_b": ["--lanes", "--lane-source", "detector", "--compass", "--buildings", "--building-source", "detector"]}
WITH_DEPTH = {os.path.basename(p).replace("_buildings.csv", ".csv")
              for p in glob.glob(os.path.join(HERE, "drives", "*_buildings.csv"))}
NUM = r"(-?[\d.]+)"
PATTERNS = {
    "gps_mean": rf"gps: μέσο {NUM}",
    "mean": rf"θέση: μέσο {NUM}",
    "median": rf"θέση: .*διάμεσο {NUM}",
    "rmse": rf"RMSE {NUM}",
    "p95": rf"θέση: .*κάτω από {NUM}",
    "max": rf"θέση: .*μέγιστο {NUM}",
    "inside": rf"απλώματος το {NUM}%",
    "wrong": rf"σίγουρο αλλά λάθος .*: {NUM}%",
    "wrong_longest": rf"μεγαλύτερο επεισόδιο {NUM} s",
    "lane_ok": rf"σωστή λωρίδα: {NUM} %",
}
FIELDS = ["noise", "setup", "drive", "seed"] + list(PATTERNS) + ["found_s"]


def run(noise, setup, drive, seed):
    out = subprocess.run([sys.executable, os.path.join(HERE, "particle_filter.py"), "--receiver", RECEIVER,
                          "--csv", drive, "--seed", str(seed)] + NOISE[noise] + SETUP[setup],
                         capture_output=True, text=True, cwd=HERE).stdout
    row = {"noise": noise, "setup": setup, "drive": drive, "seed": seed}
    for name, pattern in PATTERNS.items():
        m = re.search(pattern, out)
        row[name] = float(m.group(1)) if m else np.nan
    m = re.search(rf"βρήκε τη θέση .*στα {NUM} s", out)
    row["found_s"] = float(m.group(1)) if m else np.nan      # nan = δεν τη βρήκε (ή το τρέξιμο απέτυχε)
    return row


def done_keys():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as f:
        return {(r["noise"], r["setup"], r["drive"], int(r["seed"])) for r in csv.DictReader(f)}


def summary():
    with open(OUT) as f:
        rows = list(csv.DictReader(f))
    print(f"\nδέκτης {RECEIVER}, {len(rows)} τρεξίματα. Κάθε κελί: μέσος όρος στα τρεξίματα (καταγραφές × seeds).")
    print(f"  {'φίλτρο':<9} {'θόρυβος':<7} {'n':>4} | {'GPS':>5} | {'μέσο':>5} {'διάμ.':>5} {'95%':>5} {'μέγ.':>5} | "
          f"{'μέσα95':>6} {'σίγ.λάθ':>7} | {'βρήκε s':>7} {'δεν βρ.':>7}")
    for setup in SETUP:
        for noise in NOISE:
            part = [r for r in rows if r["noise"] == noise and r["setup"] == setup]
            if not part:
                continue
            v = lambda k: np.array([float(r[k]) for r in part])
            found = v("found_s")
            print(f"  {setup:<9} {noise:<7} {len(part):4d} | {np.nanmean(v('gps_mean')):5.2f} | "
                  f"{np.nanmean(v('mean')):5.2f} {np.nanmean(v('median')):5.2f} {np.nanmean(v('p95')):5.2f} "
                  f"{np.nanmean(v('max')):5.2f} | {np.nanmean(v('inside')):5.1f}% {np.nanmean(v('wrong')):6.1f}% | "
                  f"{np.nanmedian(found):7.0f} {np.mean(np.isnan(found)) * 100:6.1f}%")


if __name__ == "__main__":
    if "--summary" not in sys.argv:
        skip = done_keys()
        jobs = [(n, s, d, k) for s in SETUP for n in NOISE for d in DRIVES for k in SEEDS
                if (n, s, d, k) not in skip and (s != "full_b" or d in WITH_DEPTH)]
        print(f"{len(DRIVES)} καταγραφές, {len(jobs)} τρεξίματα να γίνουν ({len(skip)} υπάρχουν ήδη)", flush=True)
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
