"""
Χάρτης κτηρίων από ΚΑΜΕΡΑ ΒΑΘΟΥΣ (4 Δεκ 2026), για να συμπληρωθεί ο χάρτης LiDAR (town10_lidar_map_sweep.npz).

Γιατί: το building_gap_check.py έδειξε ότι κάποια κανονικά κτήρια (οι πολυκατοικίες BP_Apartment04_*, μερικά
ProceduralBuilding40/41) λείπουν από τον χάρτη LiDAR, ενώ η κάμερα τα βλέπει. Πιθανή αιτία (⚠️ δεν επιβεβαιώθηκε): το
LiDAR του CARLA περνάει μέσα από αυτά τα μοντέλα. Η κάμερα βάθους βλέπει ό,τι φαίνεται, όπως ο ανιχνευτής.

Πώς (όπως το lidar_mapping.py --sweep): το αυτοκίνητο μεταφέρεται σε κάθε σημείο κάθε λωρίδας (ανά --step m) και σε
καθένα οι 4 κάμερες του BMW_spawn.py (ίδιες θέσεις, 1280×960, fov 90) βγάζουν semantic + βάθος. Κάθε pixel με ετικέτα
Building (3) ή Wall (4), ως --max-depth m, γυρίζει σε σημείο 3D του κόσμου (με τη θέση της κάμερας τη στιγμή της
εικόνας). Ένα σημείο ανά κυβάκι 25 cm, όπως ο χάρτης LiDAR. Αποθήκευση στην ίδια μορφή (points, tag, obj, traj).

Τρέχει στο εργαστήριο, με το CARLA ανοιχτό στο Town10HD_Opt και ΚΑΜΙΑ καταγραφή να τρέχει (βάζει το CARLA σε
synchronous mode και το επαναφέρει στο τέλος):
    ~/carla-env/bin/python town10/depth_mapping.py
Ctrl+C σταματάει νωρίτερα και σώζει ό,τι έχει μαζευτεί. Έξοδος: town10/town10_depth_map.npz (ανεβαίνει στο git).
"""

import argparse
import os
import queue

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.05
VOXEL = 0.25
TAGS = (3, 4)                      # Building, Wall (όπως ο ανιχνευτής)
WIDTH, HEIGHT, FOV = 1280, 960, 90
FOCAL = WIDTH / (2 * np.tan(np.radians(FOV / 2)))
CX, CY = WIDTH / 2, HEIGHT / 2


def depth_meters(bgra):
    """Εικόνα βάθους του CARLA (B, G, R, A) → μέτρα (επίπεδο βάθος, z-buffer), όπως στο BMW_spawn.py."""
    p = bgra.astype(np.uint32)
    return 1000.0 * (p[:, :, 2] + p[:, :, 1] * 256 + p[:, :, 0] * 65536) / (256 ** 3 - 1)


def back_project(tags, depth, matrix, stride, max_depth):
    """Pixels κτηρίου/τοίχου → σημεία 3D του κόσμου. Κάμερα CARLA: x μπροστά, y δεξιά, z πάνω· το βάθος είναι η
    απόσταση κατά x. matrix: 4×4 από τον αισθητήρα στον κόσμο (image.transform.get_matrix())."""
    v, u = np.mgrid[0:HEIGHT:stride, 0:WIDTH:stride]
    t, d = tags[v, u], depth[v, u]
    keep = np.isin(t, TAGS) & (d < max_depth)
    d, u, v, t = d[keep], u[keep], v[keep], t[keep]
    local = np.stack([d, d * (u + 0.5 - CX) / FOCAL, -d * (v + 0.5 - CY) / FOCAL, np.ones_like(d)])
    world = np.einsum("ij,jn->ni", np.asarray(matrix, dtype=float)[:3], local)
    return world, t


def main():
    import carla
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=float, default=2.0, help="απόσταση ανάμεσα στα σημεία των λωρίδων (m)")
    p.add_argument("--stride", type=int, default=2, help="κάθε πόσα pixels (2 = 1 στα 4)")
    p.add_argument("--max-depth", type=float, default=60.0, help="m: πιο μακριά δεν κρατιέται")
    p.add_argument("--out", default="town10_depth_map.npz")
    a = p.parse_args()

    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)
    world = client.get_world()
    if "Town10" not in world.get_map().name:
        raise SystemExit(f"Ο χάρτης είναι {world.get_map().name}, όχι Town10HD_Opt.")
    original = world.get_settings()
    actors, kept, pending, traj = [], np.empty((0, 4), np.int64), [], []
    try:
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = DT
        world.apply_settings(s)
        lib = world.get_blueprint_library()
        route = [w.transform for w in world.get_map().generate_waypoints(a.step)]
        vehicle = None
        # Μπαίνει σε σημείο εκκίνησης του χάρτη (όπως το lidar_mapping.py): στα σημεία των λωρίδων το CARLA δεν το
        # δέχεται (πάνω στην άσφαλτο = σύγκρουση με το έδαφος). Μετά μεταφέρεται, χωρίς φυσική.
        for tf in world.get_map().get_spawn_points():
            vehicle = world.try_spawn_actor(lib.find("vehicle.bmw.grandtourer"), tf)
            if vehicle is not None:
                break
        if vehicle is None:
            raise RuntimeError("Δεν μπόρεσα να βάλω το αυτοκίνητο.")
        actors.append(vehicle)
        vehicle.set_simulate_physics(False)

        # οι 4 κάμερες του BMW_spawn.py
        box = vehicle.bounding_box
        roof_z = box.location.z + box.extent.z + 0.05
        pos = {"front": (box.location.x + 0.25 * box.extent.x, 0.0, 0),
               "rear": (box.location.x - 0.70 * box.extent.x, 0.0, 180),
               "left": (box.location.x - 0.30 * box.extent.x, -0.85 * box.extent.y, -90),
               "right": (box.location.x - 0.30 * box.extent.x, 0.85 * box.extent.y, 90)}
        cams = []
        for name, (x, y, yaw) in pos.items():
            tf = carla.Transform(carla.Location(x=x, y=y, z=roof_z), carla.Rotation(pitch=0, yaw=yaw))
            pair = []
            for kind in ("semantic_segmentation", "depth"):
                bp = lib.find(f"sensor.camera.{kind}")
                bp.set_attribute("image_size_x", str(WIDTH))
                bp.set_attribute("image_size_y", str(HEIGHT))
                bp.set_attribute("fov", str(FOV))
                cam = world.spawn_actor(bp, tf, attach_to=vehicle)
                actors.append(cam)
                q = queue.Queue()
                cam.listen(q.put)
                pair.append(q)
            cams.append((name, pair[0], pair[1]))

        def image_of(q, frame):
            while True:                                 # πετάει παλιές εικόνες μέχρι το σωστό frame
                img = q.get(timeout=20.0)
                if img.frame >= frame:
                    return img

        print(f"Σάρωση σε {len(route)} σημεία λωρίδων (ανά {a.step} m). Ctrl+C για νωρίτερο τέλος.")
        for n, tf in enumerate(route):
            vehicle.set_transform(tf)
            frame = world.tick()
            for name, q_sem, q_dep in cams:
                sem, dep = image_of(q_sem, frame), image_of(q_dep, frame)
                if sem.frame != dep.frame:
                    continue                            # δεν ταιριάζουν: καλύτερα τίποτα
                tags = np.frombuffer(sem.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, 2]
                depth = depth_meters(np.frombuffer(dep.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4))
                pts, t = back_project(tags, depth, dep.transform.get_matrix(), a.stride, a.max_depth)
                pending.append(np.column_stack([np.floor(pts / VOXEL).astype(np.int64), t.astype(np.int64)]))
            loc = vehicle.get_location()
            traj.append((loc.x, loc.y))
            if n % 100 == 0 and pending:
                allp = np.vstack([kept] + pending)
                _, first = np.unique(allp[:, :3], axis=0, return_index=True)
                kept, pending = allp[first], []
                print(f"  {n:5d}/{len(route)} σημεία   κυβάκια: {len(kept):8d}")
    except KeyboardInterrupt:
        print("\nΣταμάτησε από τον χρήστη: σώζω ό,τι μαζεύτηκε.")
    finally:
        world.apply_settings(original)
        for actor in reversed(actors):
            actor.destroy()

    if pending:
        allp = np.vstack([kept] + pending)
        _, first = np.unique(allp[:, :3], axis=0, return_index=True)
        kept = allp[first]
    out = os.path.join(HERE, a.out)
    np.savez_compressed(out, points=((kept[:, :3] + 0.5) * VOXEL).astype(np.float32), tag=kept[:, 3].astype(np.uint8),
                        obj=np.zeros(len(kept), np.uint32), traj=np.array(traj, np.float32))
    print(f"Αποθηκεύτηκε: {out}: {len(kept)} κυβάκια, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
