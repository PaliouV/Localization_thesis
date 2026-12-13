"""
Χάρτης κτηρίων από κάμερα βάθους ενός κομματιού άλλης πόλης (13 Δεκ 2026): όπως το town10/depth_mapping.py (ίδιες
4 κάμερες, ίδια συνάρτηση back_project, ίδια μορφή), μόνο στα σημεία λωρίδων μέσα στην περιοχή (+ MARGIN).

Στο εργαστήριο, με το CARLA ανοιχτό και ΚΑΝΕΝΑ άλλο script:
    ~/carla-env/bin/python other_town/depth_mapping.py --town Town13 --area 6767 7035 4261 4942
Ctrl+C σταματάει νωρίτερα και σώζει ό,τι μαζεύτηκε. Έξοδος: <town>/<town>_depth_map.npz
"""

import argparse
import os
import queue
import sys

import carla
import numpy as np

from common import add_area_args, area_waypoints, connect, folder_name, save_points, spawn_hero, wait_tiles

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "town10"))
from depth_mapping import DT, FOV, HEIGHT, VOXEL, WIDTH, back_project, depth_meters   # noqa: E402  (ίδιος κώδικας)

p = argparse.ArgumentParser()
add_area_args(p)
p.add_argument("--step", type=float, default=2.0)
p.add_argument("--stride", type=int, default=2)
p.add_argument("--max-depth", type=float, default=60.0)
a = p.parse_args()

client, world = connect(a.town)
name = folder_name(a.town)
out = os.path.join(REPO, name, f"{name}_depth_map.npz")
os.makedirs(os.path.dirname(out), exist_ok=True)
route = [w.transform for w in area_waypoints(world, a.area, a.step)]
if not route:
    raise SystemExit("Κανένα σημείο λωρίδας στην περιοχή.")

original = world.get_settings()
actors, pending, traj = [], [], []
kept = np.empty((0, 4), np.int64)
try:
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = DT
    world.apply_settings(s)
    lib = world.get_blueprint_library()
    vehicle, _ = spawn_hero(world, a.area, physics=False)
    actors.append(vehicle)
    vehicle.set_transform(route[0])

    box = vehicle.bounding_box
    roof_z = box.location.z + box.extent.z + 0.05
    pos = {"front": (box.location.x + 0.25 * box.extent.x, 0.0, 0),
           "rear": (box.location.x - 0.70 * box.extent.x, 0.0, 180),
           "left": (box.location.x - 0.30 * box.extent.x, -0.85 * box.extent.y, -90),
           "right": (box.location.x - 0.30 * box.extent.x, 0.85 * box.extent.y, 90)}
    cams = []
    for cam_name, (x, y, yaw) in pos.items():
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
        cams.append((cam_name, pair[0], pair[1]))

    def image_of(q, frame):
        while True:
            img = q.get(timeout=20.0)
            if img.frame >= frame:
                return img

    print("Περιμένω να φορτώσει η περιοχή...", flush=True)
    wait_tiles(world)
    print(f"Σάρωση σε {len(route)} σημεία λωρίδων (ανά {a.step} m). Ctrl+C για νωρίτερο τέλος.", flush=True)
    for n, tf in enumerate(route):
        vehicle.set_transform(tf)
        frame = world.tick()
        for cam_name, q_sem, q_dep in cams:
            sem, dep = image_of(q_sem, frame), image_of(q_dep, frame)
            if sem.frame != dep.frame:
                continue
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
            print(f"  {n:5d}/{len(route)} σημεία   κυβάκια: {len(kept):8d}", flush=True)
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
save_points(out, kept, VOXEL, traj, obj=np.zeros(len(kept)))
print(f"Αποθηκεύτηκε: {out}: {len(kept)} κυβάκια, {os.path.getsize(out) / 1e6:.1f} MB")
