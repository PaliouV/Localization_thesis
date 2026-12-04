"""
Ανιχνευτής κτηρίων από τις κάμερες βάθους και τις σημασιολογικές κάμερες (4 Δεκ 2026). Τρέχει στο PC του
εργαστηρίου, όπου είναι οι εικόνες. Χρειάζεται μόνο numpy και cv2 (όπως ο ανιχνευτής λωρίδων).

Μετράει ό,τι και ο χάρτης κτηρίων του φίλτρου (building_map.py): 72 ακτίνες γύρω από το αυτοκίνητο (4 κάμερες × 18,
μία κάθε 5°), και σε καθεμία την ΟΡΙΖΟΝΤΙΑ απόσταση από την κάμερα ως το πιο κοντινό κομμάτι κτηρίου (ετικέτα 3
Building ή 4 Wall, sources/CARLA_ref_sensors_ue4-dev.md:833–834) σε ύψος 0,5–4 m πάνω από τον δρόμο.

Όταν κάτι στέκεται μπροστά από το κτήριο (απόφαση 4 Δεκ 2026, «Α»): μετράμε ό,τι φαίνεται από το κτήριο μέσα στη
ζώνη 0,5–4 m, π.χ. το κτήριο πάνω από ένα βανάκι. «Δεν είδα κτήριο» (nan) μόνο όταν η ζώνη κρύβεται όλη.
Η ίδια ιδέα (πάνω από τα εμπόδια φαίνονται τα κτήρια): Wei, Cappelle, Ruichek, ITSC 2013, σ. 809 (κάθετο laser για
το πάνω μέρος των προσόψεων, γιατί ψηλά υπάρχουν λιγότερα εμπόδια απ' ό,τι στο έδαφος).

Για κάθε στιγμή με εικόνα βάθους (1 το δευτερόλεπτο, βλ. BMW_spawn.py) και σε κάθε κάμερα:
  1. Για κάθε ακτίνα (γωνία α από τη μέση της εικόνας, θετική προς τα δεξιά, όπως στο building_map.bearings), η
     στήλη της εικόνας που κοιτάει προς τα εκεί: u = 640 + 640·tan α (εστιακή απόσταση 640 pixels: πλάτος 1280
     pixels, οπτικό πεδίο 90°).
  2. Σε αυτή τη στήλη, για κάθε pixel: βάθος d (m, ευθεία μπροστά από την κάμερα: «z-buffer», ίδια πηγή, γραμμή 55)
     → ύψος πάνω από τον δρόμο = ύψος κάμερας + d·(480 − v)/640 (κάμερα οριζόντια, δρόμος επίπεδος, όπως και στον
     ανιχνευτή λωρίδων)· οριζόντια απόσταση = d / cos α.
  3. Κρατάει τα pixels «κτήριο/τοίχος» με ύψος 0,5–4 m· η πιο κοντινή οριζόντια απόσταση είναι η μέτρηση.
Βγάζει ΤΕΛΕΙΕΣ μετρήσεις: λάθος και απώλειες μπαίνουν στο Mac, όπως στις λωρίδες (απόφαση 9 Νοε 2026).
⚠️ Να ελεγχθεί με τις πρώτες αληθινές εικόνες (building_detector_check.py, στο Mac): ότι το βάθος είναι πράγματι
ευθεία μπροστά (και όχι απόσταση από την κάμερα), ότι οι ακτίνες δεν βγαίνουν ανάποδα, και ότι εικόνα και θέση
είναι της ίδιας στιγμής.

Αποτέλεσμα: drives/<καταγραφή>_buildings.csv, μία γραμμή ανά στιγμή που έχουν και οι 4 κάμερες βάθος και
σημασιολογική εικόνα:
  frame
  front_00 … front_17, right_00 … right_17, rear_00 … rear_17, left_00 … left_17: απόσταση (m) ή nan
  front_00_px … left_17_px: πόσα pixels κτηρίου μέσα στη ζώνη είδε η ακτίνα (0 = δεν είδε). Για να μπορούμε
      αργότερα, στο Mac, να δούμε τις ακτίνες που είδαν μόνο ένα μικρό κομμάτι κτηρίου, χωρίς νέο τρέξιμο εδώ.
Σειρά ακτίνων ίδια με το building_map.camera_rays: κάμερες μπροστά, δεξιά, πίσω, αριστερά· σε κάθε κάμερα από
αριστερά προς τα δεξιά (ακτίνα k: γωνία −45° + 5°·(k + 0,5)). Το CSV έχει ΟΛΕΣ τις αποστάσεις, και πάνω από 50 m:
το όριο (building_max_range) το βάζει όποιος το διαβάζει, ώστε να αλλάζει χωρίς νέο τρέξιμο εδώ.

Χρήση (από τον φάκελο του repo, στο εργαστήριο· θέλει το drives/camera_front_geometry.json, που είναι στο git):
    ~/carla-env/bin/python building_detector.py <καταγραφή> --debug 20
    π.χ. ~/carla-env/bin/python building_detector.py drive_2026-12-10_10-00-00 --debug 20
--debug N: σώζει και N εικόνες ελέγχου στο drives/<καταγραφή>_buildings_debug/: οι 4 κάμερες δίπλα δίπλα με τη σειρά
αριστερά, μπροστά, δεξιά, πίσω (όλος ο κύκλος γύρω από το αυτοκίνητο), σε μισό μέγεθος. Πορτοκαλί: κτήριο/τοίχος·
κίτρινο: κτήριο/τοίχος μέσα στη ζώνη 0,5–4 m· σκούρο μπλε: πολύ μακριά (ουρανός)· γαλάζιες γραμμές: οι στήλες των
ακτίνων· κόκκινο τετράγωνο: το σημείο που μέτρησε κάθε ακτίνα.
"""

import argparse
import csv
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVES_DIR = os.path.join(HERE, "drives")
GEOMETRY_FILE = os.path.join(DRIVES_DIR, "camera_front_geometry.json")   # ύψος κάμερας (lane_detector.py --from-carla)

WIDTH, HEIGHT, FOV_DEG = 1280, 960, 90           # όπως στο BMW_spawn.py
FOCAL = WIDTH / (2 * np.tan(np.radians(FOV_DEG / 2)))   # = 640 pixels
CX, CY = WIDTH / 2, HEIGHT / 2                   # η μέση της εικόνας: εκεί κοιτάει ο άξονας της κάμερας

# Ίδια με τον χάρτη του φίλτρου (building_map.py, config.yaml)· ο έλεγχος στο Mac (building_detector_check.py) ελέγχει
# ότι ταιριάζουν. Γράφονται εδώ και όχι με import από το building_map, γιατί εκείνο φτιάχνει τον χάρτη μόλις φορτωθεί
# (θέλει scipy και το αρχείο του χάρτη): εδώ χρειάζονται μόνο numpy και cv2.
CAMERA_ORDER = ("front", "right", "rear", "left")   # η σειρά του building_map.CAMERAS
CAMERA_NAMES = {"front": "μπροστά", "right": "δεξιά", "rear": "πίσω", "left": "αριστερά"}
RAY_STEP = 5.0                                   # μοίρες ανάμεσα στις ακτίνες (config.yaml: building_ray_step)
BAND = (0.5, 4.0)                                # m πάνω από τον δρόμο (building_map.BAND)
BUILDING_TAGS = (3, 4)                           # Building, Wall (building_map.BUILDING_TAGS)
REPORT_RANGE = 50.0                              # m: μόνο για τις εκτυπώσεις εδώ (config.yaml: building_max_range)
FAR_CM = 65535                                   # BMW_spawn.depth_to_cm: πιο μακριά από ~655 m (π.χ. ουρανός)

# Οι ακτίνες μιας κάμερας (rad, 0 = η μέση της εικόνας, θετικές προς τα δεξιά): όπως building_map.bearings(RAY_STEP).
BEARINGS = np.radians(-45 + RAY_STEP * (np.arange(int(round(90 / RAY_STEP))) + 0.5))
# Η στήλη κάθε ακτίνας: το pixel που περιέχει το σημείο u = CX + FOCAL·tan α. Το pixel i πιάνει από i ως i + 1, με
# κέντρο το i + 0,5, άρα ο άξονας της κάμερας περνάει ανάμεσα στις στήλες 639 και 640. ⚠️ Αυτό είναι παραδοχή (δεν
# ελέγχθηκε στο CARLA)· αν είναι λάθος, η γωνία αλλάζει μισό pixel, το πολύ 0,05°: στα 50 m, 4 cm στο πλάι.
COLUMNS = np.floor(CX + FOCAL * np.tan(BEARINGS)).astype(int)
# Οριζόντια απόσταση ενός pixel της στήλης = βάθος / cos(γωνία του κέντρου της στήλης)· η γωνία αυτή διαφέρει από τη
# γωνία της ακτίνας λιγότερο από μισό pixel (ίδιο μέγεθος με το παραπάνω).
STRETCH = np.sqrt(1 + ((COLUMNS + 0.5 - CX) / FOCAL) ** 2)
# Πόσο ανεβαίνει η ματιά κάθε σειράς της εικόνας ανά m βάθους (> 0 πάνω από τον ορίζοντα, που είναι στη μέση).
ROW_SLOPE = (CY - (np.arange(HEIGHT) + 0.5)) / FOCAL

DEBUG_ORDER = ("left", "front", "right", "rear")  # εικόνες ελέγχου: όλος ο κύκλος, από τα αριστερά του αυτοκινήτου


# ─── Μία κάμερα ─────────────────────────────────────────────────────────────────────────────────────────
def camera_ranges(tags, depth_cm, height):
    """Μία κάμερα: η σημασιολογική εικόνα (ετικέτες) και η εικόνα βάθους (cm) του ίδιου frame, και το ύψος της κάμερας
    (m). Για κάθε ακτίνα της, από αριστερά προς τα δεξιά, επιστρέφει: την οριζόντια απόσταση ως το πιο κοντινό
    κομμάτι κτηρίου μέσα στη ζώνη BAND (m, ή NaN), πόσα τέτοια pixels είδε, και σε ποια σειρά της εικόνας ήταν το πιο
    κοντινό (−1 αν δεν είδε)."""
    t = tags[:, COLUMNS]
    raw = depth_cm[:, COLUMNS]
    d = raw / 100.0                                      # m, ευθεία μπροστά από την κάμερα
    h = height + d * ROW_SLOPE[:, None]                  # m πάνω από τον δρόμο
    building = np.isin(t, BUILDING_TAGS) & (raw != FAR_CM) & (h >= BAND[0]) & (h <= BAND[1])
    horizontal = np.where(building, d * STRETCH, np.inf)
    row = np.argmin(horizontal, axis=0)
    nearest = horizontal[row, np.arange(len(COLUMNS))]
    seen = np.isfinite(nearest)
    return np.where(seen, nearest, np.nan), building.sum(axis=0), np.where(seen, row, -1)


# ─── Οι εικόνες μιας καταγραφής ─────────────────────────────────────────────────────────────────────────
def complete_frames(img_dir):
    """Οι στιγμές (frames) που έχουν εικόνα βάθους ΚΑΙ σημασιολογική και στις 4 κάμερες, και πόσες στιγμές με εικόνα
    βάθους δεν έχουν κάποια από αυτές (αυτές παραλείπονται: καλύτερα καμία μέτρηση παρά μισή)."""
    def frames_in(folder):
        return {int(os.path.splitext(os.path.basename(p))[0]) for p in glob.glob(os.path.join(folder, "*.png"))}

    depth = {cam: frames_in(os.path.join(img_dir, f"{cam}_depth")) for cam in CAMERA_ORDER}
    semantic = {cam: frames_in(os.path.join(img_dir, f"{cam}_semantic")) for cam in CAMERA_ORDER}
    any_depth = set().union(*depth.values())
    complete = sorted(f for f in any_depth if all(f in depth[c] and f in semantic[c] for c in CAMERA_ORDER))
    return complete, len(any_depth) - len(complete)


def image_paths(img_dir, frame):
    """(σημασιολογική, βάθος) για κάθε κάμερα, με τη σειρά CAMERA_ORDER."""
    return [(os.path.join(img_dir, f"{cam}_semantic", f"{frame}.png"),
             os.path.join(img_dir, f"{cam}_depth", f"{frame}.png")) for cam in CAMERA_ORDER]


def read_pair(sem_path, dep_path):
    """Οι δύο εικόνες μιας κάμερας, ή (None, None) αν κάποια δεν ανοίγει. Αν ανοίγουν αλλά δεν έχουν τη μορφή του
    BMW_spawn.py (960 × 1280, βάθος 16 bit), σταματάει: τότε κάτι είναι λάθος σε όλη την καταγραφή."""
    tags = cv2.imread(sem_path, cv2.IMREAD_UNCHANGED)
    depth = cv2.imread(dep_path, cv2.IMREAD_UNCHANGED)
    if tags is None or depth is None:
        return None, None
    if tags.shape != (HEIGHT, WIDTH) or depth.shape != (HEIGHT, WIDTH) or depth.dtype != np.uint16:
        raise ValueError(f"Απρόσμενη μορφή εικόνας: {sem_path} {tags.shape} {tags.dtype}, {dep_path} {depth.shape} "
                         f"{depth.dtype} (περίμενα {HEIGHT} × {WIDTH}, το βάθος σε 16 bit)")
    return tags, depth


def process(job):
    """Μία στιγμή, οι 4 κάμερες → (frame, 72 αποστάσεις, 72 πλήθη pixels), ή (frame, None, None) αν κάποια εικόνα
    δεν άνοιγε."""
    frame, img_dir, height = job
    ranges, counts = [], []
    for sem_path, dep_path in image_paths(img_dir, frame):
        tags, depth = read_pair(sem_path, dep_path)
        if tags is None:
            return frame, None, None
        r, n, _ = camera_ranges(tags, depth, height)
        ranges.append(r)
        counts.append(n)
    return frame, np.concatenate(ranges), np.concatenate(counts)


# ─── Εικόνα ελέγχου ─────────────────────────────────────────────────────────────────────────────────────
def debug_image(img_dir, frame, height, out_path):
    """Οι 4 κάμερες μιας στιγμής δίπλα δίπλα (χρώματα: βλ. την αρχή του αρχείου)."""
    paths = dict(zip(CAMERA_ORDER, image_paths(img_dir, frame)))
    panels = []
    for cam in DEBUG_ORDER:
        tags, depth = read_pair(*paths[cam])
        far = depth == FAR_CM
        h = height + depth / 100.0 * ROW_SLOPE[:, None]
        building = np.isin(tags, BUILDING_TAGS) & ~far
        in_band = building & (h >= BAND[0]) & (h <= BAND[1])
        img = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)  # γκρι: όλα τα άλλα (χρώματα σε σειρά μπλε, πράσινο, κόκκινο)
        img[far] = (70, 30, 0)                           # σκούρο μπλε: πολύ μακριά
        img[building] = (0, 100, 190)                    # πορτοκαλί: κτήριο/τοίχος έξω από τη ζώνη
        img[in_band] = (0, 220, 255)                     # κίτρινο: κτήριο/τοίχος μέσα στη ζώνη 0,5–4 m
        small = img[::2, ::2].copy()                     # μισό μέγεθος
        _, _, rows = camera_ranges(tags, depth, height)
        for col, row in zip(COLUMNS // 2, rows):
            small[:, col] = (255, 200, 0)                # γαλάζιο: η στήλη της ακτίνας
            if row >= 0:
                r = row // 2
                small[max(r - 4, 0):r + 5, max(col - 4, 0):col + 5] = (0, 0, 255)   # κόκκινο: το σημείο που μέτρησε
        cv2.putText(small, cam, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        panels.append(small)
    strip = np.hstack(panels)
    cv2.putText(strip, f"frame {frame}", (10, HEIGHT // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.imwrite(out_path, strip)


# ─── Όλη η καταγραφή ────────────────────────────────────────────────────────────────────────────────────
def run(img_dir, out_csv, height, debug=0, debug_dir=None):
    """Όλες οι στιγμές του φακέλου img_dir → το CSV out_csv (και debug εικόνες ελέγχου στο debug_dir)."""
    frames, incomplete = complete_frames(img_dir)
    if not frames:
        raise SystemExit(f"Δεν βρήκα στιγμές με βάθος και σημασιολογική και στις 4 κάμερες στο {img_dir}/ "
                         f"(οι καταγραφές πριν τις 4 Δεκ 2026 δεν έχουν βάθος).")
    print(f"{len(frames)} στιγμές με εικόνες και στις 4 κάμερες, κάμερα σε ύψος {height:.3f} m"
          + (f" · {incomplete} στιγμές με βάθος όπου λείπει κάποια εικόνα: παραλείπονται" if incomplete else ""))

    with ProcessPoolExecutor() as pool:
        results = list(pool.map(process, [(f, img_dir, height) for f in frames], chunksize=20))
    good = [r for r in results if r[1] is not None]
    unreadable = len(results) - len(good)

    names = [f"{cam}_{k:02d}" for cam in CAMERA_ORDER for k in range(len(BEARINGS))]
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame"] + names + [n + "_px" for n in names])
        for frame, ranges, counts in good:
            w.writerow([frame] + [f"{v:.3f}" for v in ranges] + [int(n) for n in counts])
    print(f"→ {out_csv}" + (f" ({unreadable} στιγμές με εικόνα που δεν άνοιγε: παραλείφθηκαν)" if unreadable else ""))
    if not good:
        return

    ranges = np.array([r[1] for r in good])              # στιγμές × 72
    near = ranges <= REPORT_RANGE                        # (το nan δίνει False)
    n = len(BEARINGS)
    per_cam = ", ".join(f"{CAMERA_NAMES[cam]} {100 * near[:, k * n:(k + 1) * n].mean():.0f}%"
                        for k, cam in enumerate(CAMERA_ORDER))
    median = f", διάμεση απόσταση {np.median(ranges[near]):.1f} m" if near.any() else ""
    print(f"οι ακτίνες είδαν κτήριο ως {REPORT_RANGE:.0f} m: {100 * near.mean():.0f}% ({per_cam}){median}")

    if debug and debug_dir:
        # Μετά το CSV, και χωρίς να το χαλάσει αν κάτι πάει στραβά εδώ.
        try:
            os.makedirs(debug_dir, exist_ok=True)
            picks = sorted({good[k][0] for k in np.linspace(0, len(good) - 1, debug).astype(int)})
            for frame in picks:
                debug_image(img_dir, frame, height, os.path.join(debug_dir, f"{frame}.png"))
            print(f"εικόνες ελέγχου ({len(picks)}) → {debug_dir}")
        except Exception as e:                           # noqa: BLE001 — οι εικόνες ελέγχου δεν είναι απαραίτητες
            print(f"ΠΡΟΣΟΧΗ: οι εικόνες ελέγχου δεν φτιάχτηκαν ({e!r}). Το CSV είναι κανονικά γραμμένο.")


def find_images(drive):
    """Ο φάκελος των εικόνων: δίπλα στο CSV της καταγραφής (drives/) ή, για παλιές καταγραφές, στον κεντρικό φάκελο."""
    for base in (DRIVES_DIR, HERE):
        folder = os.path.join(base, drive)
        if os.path.isdir(folder):
            return folder
    raise SystemExit(f"Δεν βρήκα τον φάκελο {drive}/ ούτε στο drives/ ούτε στον κεντρικό φάκελο.")


def main():
    parser = argparse.ArgumentParser(description="Ανιχνευτής κτηρίων (βάθος + σημασιολογική) → "
                                                 "drives/<καταγραφή>_buildings.csv")
    parser.add_argument("drive", help="π.χ. drive_2026-12-10_10-00-00 (με ή χωρίς .csv)")
    parser.add_argument("--debug", type=int, default=0, help="πόσες εικόνες ελέγχου να σώσει")
    args = parser.parse_args()
    if not os.path.exists(GEOMETRY_FILE):
        raise SystemExit("Λείπει το drives/camera_front_geometry.json (ύψος κάμερας): lane_detector.py --from-carla.")
    with open(GEOMETRY_FILE) as f:
        height = json.load(f)["height"]
    drive = os.path.basename(args.drive[:-4] if args.drive.endswith(".csv") else args.drive)
    img_dir = find_images(drive)
    print(f"{drive}: εικόνες στο {img_dir}/")
    debug_dir = os.path.join(DRIVES_DIR, f"{drive}_buildings_debug") if args.debug else None
    run(img_dir, os.path.join(DRIVES_DIR, f"{drive}_buildings.csv"), height, args.debug, debug_dir)


if __name__ == "__main__":
    main()
