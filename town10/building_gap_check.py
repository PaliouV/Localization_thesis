"""
Τι είναι τα «κενά» του χάρτη κτηρίων (4 Δεκ 2026): σημεία όπου ο ανιχνευτής κτηρίων (κάμερα βάθους + semantic)
βλέπει κτήριο ή τοίχο, αλλά ο χάρτης LiDAR (town10_lidar_map_sweep.npz) δεν έχει κανένα κτήριο εκεί κοντά.

Στην καταγραφή drive_2026-12-04_15-14-49 βρέθηκαν ~4900 τέτοιες ακτίνες, μαζεμένες σε λίγα μέρη, ενώ η σάρωση του
LiDAR πέρασε 6–25 m μακριά. Ο χάρτης κρατάει μόνο ό,τι το LiDAR ονόμασε Building / Wall / Bridge, οπότε από το Mac
δεν φαίνεται τι είναι. Αυτό το script απαντάει με δύο τρόπους:

1. ΠΟΙΟ ΑΝΤΙΚΕΙΜΕΝΟ: ρωτάει το CARLA για όλα τα αντικείμενα της πόλης (get_environment_objects) και βρίσκει σε ποιο
   κουτί πέφτει κάθε σημείο κενού. Τυπώνει όνομα, κατηγορία και αν το LiDAR χτύπησε ποτέ αυτό το αντικείμενο (id στο
   «obj» του χάρτη). Το ίδιο κάνει και για σημεία όπου ανιχνευτής και χάρτης συμφωνούν, για σύγκριση: αν εκεί τα id
   ταιριάζουν, τότε η σύγκριση των id είναι έγκυρη. ⚠️ Δεν είναι ελεγμένο ότι τα id του LiDAR και των αντικειμένων
   είναι ίδια· γι' αυτό η σύγκριση.
2. ΦΩΤΟΓΡΑΦΙΕΣ: για τα 5 μέρη με τα περισσότερα κενά, βάζει μια κανονική (RGB) κάμερα ακριβώς εκεί που ήταν η κάμερα
   του αυτοκινήτου τη στιγμή της καταγραφής και βγάζει φωτογραφία. Κόκκινες γραμμές: οι ακτίνες του κενού. Πράσινες:
   ακτίνες όπου χάρτης και ανιχνευτής συμφωνούν. Ο καιρός / τα άλλα οχήματα μπορεί να διαφέρουν από την καταγραφή.

Τρέχει στο εργαστήριο, με το CARLA ανοιχτό στο Town10HD_Opt και ΚΑΜΙΑ καταγραφή να τρέχει:
    ~/carla-env/bin/python town10/building_gap_check.py drive_2026-12-04_15-14-49
Στο Mac (χωρίς CARLA) μόνο ο υπολογισμός των κενών, για έλεγχο:
    python3 town10/building_gap_check.py drive_2026-12-04_15-14-49 --no-carla

Έξοδος: drives/gap_check/<καταγραφή>_report.txt και drives/gap_check/<καταγραφή>_<frame>_<κάμερα>.jpg (μικρά αρχεία,
ανεβαίνουν στο git: ο φάκελος δεν ξεκινά με drive_, οπότε δεν τον αγνοεί το .gitignore).
"""

import argparse
import os
import queue
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
import building_map as bm                     # noqa: E402
from building_detector_check import load_detector   # noqa: E402

GAP = 2.0          # m: σημείο του ανιχνευτή πιο μακριά από αυτό από κάθε κτήριο του χάρτη = κενό του χάρτη
AGREE = 0.5        # m: ανιχνευτής και χάρτης διαφέρουν λιγότερο από αυτό = συμφωνούν
MAX_RANGE = 50.0   # m: όπως το φίλτρο (building_max_range)
CELL = 25.0        # m: μέγεθος «μέρους» για να μαζευτούν τα κενά
PHOTOS = 5
MARGIN = 0.5       # m: γύρω από το κουτί ενός αντικειμένου
WIDTH, HEIGHT, FOCAL = 1280, 960, 640.0


def load(drive):
    path = os.path.join(REPO, "drives", drive)
    frames, det, _, _ = load_detector(path + "_buildings.csv", MAX_RANGE)
    data = np.genfromtxt(path + ".csv", delimiter=",", names=True)
    row_of = {f: i for i, f in enumerate(data["frame"].astype(int))}
    keep = np.array([f in row_of for f in frames])
    frames, det = frames[keep], det[keep]
    rows = np.array([row_of[f] for f in frames])
    x, y, yaw = data["gt_x"][rows], data["gt_y"][rows], np.radians(data["gt_yaw"][rows])
    return frames, det, x, y, yaw


def rays(x, y, yaw):
    """Αρχή και γωνία κάθε ακτίνας (στιγμές × 72), όπως στο building_map.camera_rays."""
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    loc = bm.bearings(5)
    sx, sy, ang = [], [], []
    for fwd, right, cam_yaw in bm.CAMERAS.values():
        sx.append(np.repeat(x[:, None] + fwd * c - right * s, len(loc), 1))
        sy.append(np.repeat(y[:, None] + fwd * s + right * c, len(loc), 1))
        ang.append(yaw[:, None] + cam_yaw + loc[None, :])
    return np.hstack(sx), np.hstack(sy), np.hstack(ang)


def map_distance(px, py):
    """Απόσταση κάθε σημείου από το πιο κοντινό κτήριο του χάρτη (m)."""
    i = ((px - bm.X0) / bm.CELL).astype(int)
    j = ((py - bm.Y0) / bm.CELL).astype(int)
    ok = (i >= 0) & (i < bm.NX) & (j >= 0) & (j < bm.NY)
    out = np.full(px.shape, np.inf)
    out[ok] = bm.DISTANCE[i[ok], j[ok]]
    return out


def find_gaps(drive):
    frames, det, x, y, yaw = load(drive)
    sx, sy, ang = rays(x, y, yaw)
    mp = bm.camera_rays(x, y, yaw, 5, MAX_RANGE)
    px, py = sx + np.nan_to_num(det) * np.cos(ang), sy + np.nan_to_num(det) * np.sin(ang)
    gap = np.isfinite(det) & (map_distance(px, py) > GAP)
    agree = np.isfinite(det) & np.isfinite(mp) & (np.abs(det - mp) < AGREE)
    return dict(frames=frames, det=det, x=x, y=y, yaw=yaw, px=px, py=py, gap=gap, agree=agree)


def places(g):
    """Τα μέρη (κελιά CELL m) με τα περισσότερα κενά, και σε καθένα η στιγμή + κάμερα με τα περισσότερα."""
    m, k = np.nonzero(g["gap"])
    cell = np.c_[np.floor(g["px"][m, k] / CELL), np.floor(g["py"][m, k] / CELL)].astype(int)
    keys, inv, counts = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = []
    for c in np.argsort(-counts)[:PHOTOS]:
        sel = inv == c
        cam = k[sel] // 18
        pairs, n = np.unique(np.c_[m[sel], cam], axis=0, return_counts=True)
        moment, camera = pairs[np.argmax(n)]
        out.append(dict(centre=((keys[c][0] + 0.5) * CELL, (keys[c][1] + 0.5) * CELL), rays=int(counts[c]),
                        moment=int(moment), camera=int(camera)))
    return out, len(keys)


def label_name(carla, value):
    for name in dir(carla.CityObjectLabel):
        try:
            if not name.startswith("_") and int(getattr(carla.CityObjectLabel, name)) == int(value):
                return name
        except (TypeError, ValueError):               # π.χ. τα λεξικά names / values του enum
            continue
    return str(value)


def inside(objs, px, py):
    """Για κάθε σημείο: τα αντικείμενα (δείκτες) που το κουτί τους, σε κάτοψη, το περιέχει (± MARGIN) και που φτάνουν
    στο ύψος 0,5–4 m πάνω από τον δρόμο (z του δρόμου ≈ 0 στο Town10, όπως και ο χάρτης)."""
    hits = [[] for _ in px]
    for n, o in enumerate(objs):
        b = o.bounding_box
        if b.location.z + b.extent.z < 0.5 or b.location.z - b.extent.z > 4.0:
            continue
        a = np.radians(b.rotation.yaw)
        dx, dy = px - b.location.x, py - b.location.y
        u = dx * np.cos(a) + dy * np.sin(a)
        v = -dx * np.sin(a) + dy * np.cos(a)
        for i in np.flatnonzero((np.abs(u) <= b.extent.x + MARGIN) & (np.abs(v) <= b.extent.y + MARGIN)):
            hits[i].append(n)
    return hits


def objects_report(carla, world, g, lines):
    objs = list(world.get_environment_objects(carla.CityObjectLabel.Any))
    lidar_ids = set(np.load(bm.MAP_FILE)["obj"].tolist())
    lines.append(f"Αντικείμενα της πόλης: {len(objs)}. Διαφορετικά id που χτύπησε το LiDAR (κτήρια/τοίχοι): {len(lidar_ids)}")
    for title, mask in (("ΚΕΝΑ του χάρτη", g["gap"]), ("ΣΥΜΦΩΝΟΥΝ (για σύγκριση)", g["agree"])):
        m, k = np.nonzero(mask)
        if len(m) > 4000:                              # αρκεί ένα δείγμα
            pick = np.random.default_rng(0).choice(len(m), 4000, replace=False)
            m, k = m[pick], k[pick]
        hits = inside(objs, g["px"][m, k], g["py"][m, k])
        none = sum(1 for h in hits if not h)
        count = {}
        for h in hits:
            for n in h:
                count[n] = count.get(n, 0) + 1
        lines.append(f"\n{title}: {len(m)} σημεία· σε κανένα κουτί αντικειμένου: {100 * none / max(len(m), 1):.0f}%")
        lines.append("   σημεία | κατηγορία | το LiDAR το χτύπησε; | όνομα (id)")
        for n, c in sorted(count.items(), key=lambda kv: -kv[1])[:25]:
            o = objs[n]
            lines.append(f"   {c:6d} | {label_name(carla, o.type):12s} | {'ναι' if o.id in lidar_ids else 'ΟΧΙ':4s} | "
                         f"{o.name} ({o.id})")


def photos(carla, world, g, spots, out_dir, drive, lines):
    import cv2
    from building_detector import COLUMNS
    height = 1.717275905609131                     # drives/camera_front_geometry.json: ύψος κάμερας από τον δρόμο
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(WIDTH))
    bp.set_attribute("image_size_y", str(HEIGHT))
    bp.set_attribute("fov", "90")
    sync = world.get_settings().synchronous_mode
    cams = list(bm.CAMERAS.items())
    lines.append("\nΦωτογραφίες (κόκκινο: ακτίνα κενού, πράσινο: συμφωνούν):")
    for n, s in enumerate(spots):
        i, c = s["moment"], s["camera"]
        name, (fwd, right, cam_yaw) = cams[c]
        x, y, yaw = g["x"][i], g["y"][i], g["yaw"][i]
        cx, cy = x + fwd * np.cos(yaw) - right * np.sin(yaw), y + fwd * np.sin(yaw) + right * np.cos(yaw)
        wp = world.get_map().get_waypoint(carla.Location(x=float(cx), y=float(cy)), project_to_road=True)
        tf = carla.Transform(carla.Location(x=float(cx), y=float(cy), z=wp.transform.location.z + height),
                             carla.Rotation(pitch=0, yaw=float(np.degrees(yaw + cam_yaw))))
        cam = world.spawn_actor(bp, tf)
        q = queue.Queue()
        cam.listen(q.put)
        try:
            img = None
            for _ in range(10):                        # οι πρώτες εικόνες μπορεί να είναι πριν φορτώσουν οι υφές
                if sync:
                    world.tick()
                img = q.get(timeout=10.0)
        finally:
            cam.stop()
            cam.destroy()
        a = np.frombuffer(img.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3].copy()
        for k in range(18):
            col = int(COLUMNS[k])
            if g["gap"][i, c * 18 + k]:
                a[:, max(col - 1, 0):col + 2] = (0, 0, 255)
            elif g["agree"][i, c * 18 + k]:
                a[:, max(col - 1, 0):col + 2] = (0, 200, 0)
        f = f"{drive}_{g['frames'][i]}_{name}.jpg"
        cv2.imwrite(os.path.join(out_dir, f), a, [cv2.IMWRITE_JPEG_QUALITY, 85])
        lines.append(f"   {n + 1}. μέρος γύρω από ({s['centre'][0]:.0f}, {s['centre'][1]:.0f}), {s['rays']} ακτίνες κενού "
                     f"→ {f} (αυτοκίνητο στο {x:.1f}, {y:.1f})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("drive", nargs="?", default="drive_2026-12-04_15-14-49")
    p.add_argument("--no-carla", action="store_true", help="μόνο ο υπολογισμός των κενών (π.χ. στο Mac)")
    a = p.parse_args()
    drive = a.drive[:-4] if a.drive.endswith(".csv") else a.drive

    g = find_gaps(drive)
    spots, n_cells = places(g)
    seen = np.isfinite(g["det"]).sum()
    lines = [f"{drive}: {len(g['frames'])} στιγμές. Ακτίνες όπου ο ανιχνευτής βλέπει κτήριο: {seen}; από αυτές κενά του "
             f"χάρτη (πάνω από {GAP:g} m από κάθε κτήριο του χάρτη): {g['gap'].sum()} ({100 * g['gap'].sum() / seen:.1f}%), "
             f"σε {n_cells} μέρη των {CELL:g} m."]
    for s in spots:
        lines.append(f"   γύρω από ({s['centre'][0]:.0f}, {s['centre'][1]:.0f}): {s['rays']} ακτίνες· φωτογραφία: "
                     f"frame {g['frames'][s['moment']]}, κάμερα {list(bm.CAMERAS)[s['camera']]}")

    if not a.no_carla:
        import carla
        client = carla.Client("localhost", 2000)
        client.set_timeout(30.0)
        world = client.get_world()
        if "Town10" not in world.get_map().name:
            raise SystemExit(f"Ο χάρτης είναι {world.get_map().name}, όχι Town10HD_Opt.")
        out_dir = os.path.join(REPO, "drives", "gap_check")
        os.makedirs(out_dir, exist_ok=True)
        objects_report(carla, world, g, lines)
        photos(carla, world, g, spots, out_dir, drive, lines)
        with open(os.path.join(out_dir, f"{drive}_report.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        lines.append(f"\n→ {out_dir}/")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
