"""
Ξαναρύθμιση της εμπιστοσύνης στην πυξίδα (compass_sigma), 8 Δεκ 2026.

Γιατί: τα τελικά τρεξίματα (final_runs.py) έδειξαν ότι η πυξίδα μόνη της χαλάει το «μόνο GPS» του F9P
(2.41 → 3.71 m). Αιτία: το λάθος της πυξίδας αλλάζει αργά (tau 130 s), ενώ το φίλτρο παίρνει κάθε μέτρηση
(1 Hz) σαν ανεξάρτητη με compass_sigma 15° (ρύθμιση 15 Νοε 2026, με τις παλιές καταγραφές και το παλιό GPS).

Μόνο στις 9 καταγραφές ανάπτυξης (final_runs.py: dev)· οι 3 hold-out ΔΕΝ μπαίνουν.
Δέκτες F9P, M8T · φίλτρα 2_compass και 5_all · compass_sigma 15, 30, 45, 60, 90° · seeds 0–4.
9 × 2 × 2 × 5 × 5 = 900 τρεξίματα, 8 μαζί.

    python3 retune_compass.py              # τρέχει (ή συνεχίζει) και τυπώνει πίνακα
    python3 retune_compass.py --summary
"""

import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

import final_runs as fr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "retune_compass.csv")
DRIVES = [d for d in fr.DRIVES if d not in fr.HOLDOUT]
SETUPS = ["2_compass", "5_all"]
SIGMAS = [15, 30, 45, 60, 90]
SEEDS = range(5)
FIELDS = ["sigma"] + fr.FIELDS


def run_one(receiver, setup, sigma, drive, seed):
    import re, subprocess
    out = subprocess.run([sys.executable, os.path.join(HERE, "particle_filter.py"), "--receiver", receiver,
                          "--csv", drive, "--seed", str(seed)] + fr.SETUP[setup] + ["--compass-sigma", str(sigma)],
                         capture_output=True, text=True, cwd=HERE).stdout
    row = {"sigma": sigma, "receiver": receiver, "setup": setup, "group": "dev", "drive": drive, "seed": seed}
    for name, pattern in fr.cmp.PATTERNS.items():
        m = re.search(pattern, out)
        row[name] = float(m.group(1)) if m else np.nan
    m = re.search(rf"βρήκε τη θέση .*στα {fr.cmp.NUM} s", out)
    row["found_s"] = float(m.group(1)) if m else np.nan
    return row


def summary():
    with open(OUT) as f:
        rows = list(csv.DictReader(f))
    print(f"\n{len(rows)} τρεξίματα (9 καταγραφές ανάπτυξης × 5 seeds ανά κελί).")
    for receiver in fr.RECEIVERS:
        for setup in SETUPS:
            print(f"\n{receiver.upper()} · {setup}")
            print(f"  {'σ πυξίδας':>9} | {'μέσο':>5} {'διάμ.':>5} {'95%':>5} | {'μέσα95':>6} {'σίγ.λάθ':>7} | {'χειρότ.':>7}")
            for sigma in SIGMAS:
                part = [r for r in rows if r["receiver"] == receiver and r["setup"] == setup and int(r["sigma"]) == sigma]
                if not part:
                    continue
                v = lambda k: np.array([float(r[k]) for r in part])
                print(f"  {sigma:>8}° | {np.nanmean(v('mean')):5.2f} {np.nanmean(v('median')):5.2f} "
                      f"{np.nanmean(v('p95')):5.2f} | {np.nanmean(v('inside')):5.1f}% {np.nanmean(v('wrong')):6.1f}% | "
                      f"{np.nanmax(v('mean')):7.2f}")


if __name__ == "__main__":
    if "--summary" not in sys.argv:
        skip = set()
        if os.path.exists(OUT):
            with open(OUT) as f:
                skip = {(r["receiver"], r["setup"], int(r["sigma"]), r["drive"], int(r["seed"])) for r in csv.DictReader(f)}
        jobs = [(r, s, g, d, k) for r in fr.RECEIVERS for s in SETUPS for g in SIGMAS for d in DRIVES for k in SEEDS
                if (r, s, g, d, k) not in skip]
        print(f"{len(DRIVES)} καταγραφές ανάπτυξης, {len(jobs)} τρεξίματα να γίνουν ({len(skip)} υπάρχουν ήδη)", flush=True)
        new_file = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as f, ThreadPoolExecutor(max_workers=8) as pool:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            futures = [pool.submit(run_one, *job) for job in jobs]
            for i, fut in enumerate(as_completed(futures), 1):
                writer.writerow(fut.result())
                f.flush()
                if i % 50 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}", flush=True)
    summary()
