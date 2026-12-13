"""
Γρήγορος έλεγχος μιας καταγραφής του BMW_spawn.py (με ή χωρίς --cameras), στον ίδιο υπολογιστή.

Ελέγχει:
  - το CSV: διάρκεια προσομοίωσης, βήμα χρόνου, στάσεις
  - πόσο αργή ήταν η καταγραφή: πραγματικός χρόνος (από το όνομα του CSV ως την τελευταία εγγραφή του)
  - τις εικόνες, αν υπάρχουν: πλήθος ανά κάμερα, κάθε πόσα frames, αν ταιριάζουν με τα frames του CSV,
    χώρος, και ότι ένα δείγμα από κάθε είδος ανοίγει σωστά
  - το βάθος (καταγραφές από 4 Δεκ 2026, χωρίς κανονική RGB): κάθε εικόνα βάθους έχει semantic με το ίδιο frame,
    οι 4 κάμερες σώθηκαν στις ίδιες στιγμές, και οι αποστάσεις του δείγματος είναι λογικές

    ~/carla-env/bin/python check_recording.py                       (η πιο πρόσφατη καταγραφή)
    ~/carla-env/bin/python check_recording.py drive_2026-10-30_10-00-00.csv

Οι καταγραφές είναι στον φάκελο drives/ (από 9 Νοε 2026). Αρκεί το όνομα· ψάχνει και στον κεντρικό φάκελο.
Οι εικόνες: φάκελος με το ίδιο όνομα με το CSV, δίπλα του (ή, για παλιές καταγραφές, στον κεντρικό φάκελο).
"""

import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVES_DIR = os.path.join(HERE, "drives")
if len(sys.argv) > 1:
    csv_path = sys.argv[1]
    if not os.path.exists(csv_path):
        csv_path = os.path.join(DRIVES_DIR, os.path.basename(csv_path))
else:   # η πιο πρόσφατη, από το drives/ ή τον κεντρικό φάκελο (η ώρα είναι στο όνομα)
    candidates = (glob.glob(os.path.join(DRIVES_DIR, "*drive_*.csv")) + glob.glob(os.path.join(HERE, "drive_*.csv")))
    candidates = [c for c in candidates if not c.endswith(("_lanes.csv", "_buildings.csv"))]
    csv_path = max(candidates, key=os.path.getmtime)
print("Καταγραφή:", csv_path)

# ─── CSV ────────────────────────────────────────────────────────────────────
data = np.genfromtxt(csv_path, delimiter=",", names=True, invalid_raise=False)
sim_s = data["sim_time"][-1] - data["sim_time"][0]
steps = np.round(np.diff(data["sim_time"]), 3)
print(f"\nCSV: {len(data)} γραμμές, {sim_s / 60:.1f} λεπτά προσομοίωσης, "
      f"βήμα {np.median(steps)} s (διαφορετικά βήματα: {np.sum(steps != np.median(steps))})")
print(f"     σταματημένο {np.mean(data['vel'] < 0.5) * 100:.0f}% του χρόνου")
has_frame = "frame" in data.dtype.names
if not has_frame:
    print("     ΠΡΟΣΟΧΗ: δεν έχει στήλη frame (παλιά μορφή) — οι εικόνες δεν μπορούν να αντιστοιχιστούν")

# Πραγματικός χρόνος: η ώρα έναρξης είναι στο όνομα του CSV, το τέλος είναι η τελευταία εγγραφή του.
base = os.path.basename(csv_path)          # drive_... ή, σε άλλη πόλη (13 Δεκ 2026), town13_drive_...
start = time.mktime(time.strptime(base[base.index("drive_") + len("drive_"):-len(".csv")], "%Y-%m-%d_%H-%M-%S"))
real_s = os.path.getmtime(csv_path) - start
ratio = sim_s / real_s if real_s > 0 else float("nan")
print(f"\nΤαχύτητα: {real_s / 60:.1f} λεπτά πραγματικού χρόνου → {ratio:.2f} λεπτά προσομοίωσης ανά λεπτό")
print(f"          άρα 30 λεπτά προσομοίωσης θέλουν ~{30 / ratio:.0f} λεπτά πραγματικού χρόνου")

# ─── Εικόνες ────────────────────────────────────────────────────────────────
img_dir = csv_path[:-len(".csv")]
if not os.path.isdir(img_dir):   # παλιές καταγραφές: οι εικόνες έμειναν στον κεντρικό φάκελο
    img_dir = os.path.join(HERE, os.path.basename(img_dir))
folders = sorted(glob.glob(os.path.join(img_dir, "*")))
if not folders:
    print("\nΕικόνες: καμία (καταγραφή χωρίς --cameras)")
    sys.exit()

csv_frames = set(data["frame"].astype(int)) if has_frame else set()
total_mb = 0.0
print(f"\nΕικόνες στο {img_dir}/:")
for folder in folders:
    files = sorted(glob.glob(os.path.join(folder, "*.*")))
    frames = np.array(sorted(int(os.path.splitext(os.path.basename(f))[0]) for f in files))
    mb = sum(os.path.getsize(f) for f in files) / 1e6
    total_mb += mb
    gaps = np.diff(frames)
    gap_text = ", ".join(f"{g}:{n}" for g, n in zip(*np.unique(gaps, return_counts=True))) if len(gaps) else "—"
    missing = sum(f not in csv_frames for f in frames) if has_frame else "?"
    print(f"  {os.path.basename(folder):<15} {len(files):6d} εικόνες ({len(files) / sim_s:.1f}/s), "
          f"{mb:8.1f} MB ({mb / max(len(files), 1):.2f} MB/εικόνα) | κενά σε frames {gap_text} | "
          f"χωρίς γραμμή στο CSV: {missing}")
print(f"  ΣΥΝΟΛΟ {total_mb / 1000:.1f} GB → για 30 λεπτά προσομοίωσης ~{total_mb / 1000 * 1800 / sim_s:.0f} GB")

# Βάθος (από 4 Δεκ 2026): ο ανιχνευτής κτηρίων διαβάζει μαζί το βάθος και τη semantic του ΙΔΙΟΥ frame, και τις 4
# κάμερες της ίδιας στιγμής. Άρα: κάθε εικόνα βάθους πρέπει να έχει semantic με το ίδιο frame, και οι 4 κάμερες
# βάθους να έχουν σωθεί στα ίδια frames.
depth_folders = [f for f in folders if os.path.basename(f).endswith("_depth")]
if depth_folders:
    def frames_in(folder):
        return {int(os.path.splitext(os.path.basename(f))[0]) for f in glob.glob(os.path.join(folder, "*.png"))}

    print("\nΒάθος:")
    depth_frames = {}
    for folder in depth_folders:
        name = os.path.basename(folder)[:-len("_depth")]
        depth_frames[name] = frames_in(folder)
        without = depth_frames[name] - frames_in(os.path.join(img_dir, f"{name}_semantic"))
        print(f"  {name:<6} {len(depth_frames[name]):6d} εικόνες βάθους, χωρίς semantic στο ίδιο frame: {len(without)}")
    same = len({frozenset(f) for f in depth_frames.values()}) == 1
    print(f"  οι κάμερες βάθους σώθηκαν στα ίδια frames: {'ναι' if same else 'ΟΧΙ'}")

# Ανοίγουν οι εικόνες; (ένα δείγμα από κάθε είδος που υπάρχει· οι καταγραφές από 4 Δεκ 2026 δεν έχουν rgb)
try:
    import cv2
    for kind, ext in (("rgb", "jpg"), ("semantic", "png"), ("depth", "png")):
        sample = sorted(glob.glob(os.path.join(img_dir, f"front_{kind}", f"*.{ext}")))
        if sample:
            im = cv2.imread(sample[len(sample) // 2], cv2.IMREAD_UNCHANGED)
            extra = ""
            if kind == "semantic":
                extra = f", κατηγορίες: {sorted(np.unique(im).tolist())}"
            elif kind == "depth":                     # cm σε 16 bit· 65535 = πολύ μακριά (ουρανός)
                far = im == 65535
                meters = im[~far] / 100.0
                extra = f", {im.dtype}, «πολύ μακριά» (ουρανός) {100 * far.mean():.0f}% των pixels"
                if meters.size:
                    extra += (f", οι υπόλοιπες αποστάσεις: ελάχιστη {meters.min():.2f} m, διάμεση {np.median(meters):.1f} m, "
                              f"μέγιστη {meters.max():.1f} m")
            print(f"  δείγμα front_{kind}: σχήμα {im.shape}{extra}")
except ImportError:
    print("  (χωρίς cv2: δεν ελέγχθηκε αν ανοίγουν οι εικόνες)")
