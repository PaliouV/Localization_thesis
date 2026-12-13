"""
Χάρτης κτηρίων LiDAR ενός κομματιού άλλης πόλης (13 Δεκ 2026): όπως το town10/lidar_mapping.py --sweep (ίδιο semantic
LiDAR, ίδιο κυβάκι 25 cm, ίδια μορφή αρχείου), μόνο στα σημεία λωρίδων μέσα στην περιοχή (+ MARGIN).

Το αυτοκίνητο (hero) μεταφέρεται σε κάθε σημείο λωρίδας ανά --step m, χωρίς φυσική, και παίρνει μία σάρωση 360°.

Στο εργαστήριο, με το CARLA ανοιχτό και ΚΑΝΕΝΑ άλλο script (βάζει synchronous mode, το επαναφέρει στο τέλος):
    ~/carla-env/bin/python other_town/lidar_mapping.py --town Town13 --area 6767 7035 4261 4942
Ctrl+C σταματάει νωρίτερα και σώζει ό,τι μαζεύτηκε. Έξοδος: <town>/<town>_lidar_map_sweep.npz
"""

import argparse
import os
import queue

import carla
import numpy as np

from common import add_area_args, area_waypoints, connect, folder_name, save_points, spawn_hero, wait_tiles

DT = 0.05
VOXEL = 0.25
KEEP = [carla.CityObjectLabel.Buildings, carla.CityObjectLabel.Walls, carla.CityObjectLabel.Bridge]
KEEP_TAGS = np.array([int(t) for t in KEEP], dtype=np.uint32)
POINT = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("cos", "f4"), ("obj", "u4"), ("tag", "u4")])

parser = argparse.ArgumentParser()
add_area_args(parser)
parser.add_argument("--step", type=float, default=2.0, help="απόσταση ανάμεσα στα σημεία (m), όπως στο Town10")
args = parser.parse_args()

client, world = connect(args.town)
name = folder_name(args.town)
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), name, f"{name}_lidar_map_sweep.npz")
os.makedirs(os.path.dirname(out), exist_ok=True)
route = [w.transform for w in area_waypoints(world, args.area, args.step)]
if not route:
    raise SystemExit("Κανένα σημείο λωρίδας στην περιοχή.")

original = world.get_settings()
actors, pending, traj = [], [], []
kept = np.empty((0, 5), dtype=np.int64)
try:
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = DT
    world.apply_settings(s)

    vehicle, _ = spawn_hero(world, args.area, physics=False)
    actors.append(vehicle)
    vehicle.set_transform(route[0])
    lib = world.get_blueprint_library()
    lidar_bp = lib.find("sensor.lidar.ray_cast_semantic")
    lidar_bp.set_attribute("channels", "64")
    lidar_bp.set_attribute("range", "120")
    lidar_bp.set_attribute("points_per_second", "500000")
    lidar_bp.set_attribute("rotation_frequency", str(1 / DT))
    lidar_bp.set_attribute("upper_fov", "60")
    lidar_bp.set_attribute("lower_fov", "-15")
    lidar = world.spawn_actor(lidar_bp, carla.Transform(carla.Location(z=2.5)), attach_to=vehicle)
    actors.append(lidar)
    measurements = queue.Queue()
    lidar.listen(measurements.put)
    print("Περιμένω να φορτώσει η περιοχή...", flush=True)
    wait_tiles(world)
    while not measurements.empty():
        measurements.get()
    spectator = world.get_spectator()

    print(f"Σάρωση σε {len(route)} σημεία λωρίδων (ανά {args.step} m). Ctrl+C για νωρίτερο τέλος.", flush=True)
    for step, tf in enumerate(route):
        vehicle.set_transform(tf)
        frame = world.tick()
        while True:                                   # η σάρωση αυτού του tick (πετάει τυχόν παλιότερες)
            m = measurements.get(timeout=20.0)
            if m.frame >= frame:
                break
        pts = np.frombuffer(m.raw_data, dtype=POINT)
        pts = pts[np.isin(pts["tag"], KEEP_TAGS)]
        if len(pts):
            local = np.stack([pts["x"], pts["y"], pts["z"], np.ones(len(pts), "f4")])
            world_xyz = (np.array(m.transform.get_matrix()) @ local)[:3].T
            pending.append(np.column_stack([np.floor(world_xyz / VOXEL).astype(np.int64), pts["tag"], pts["obj"]]))
        loc = vehicle.get_location()
        traj.append((loc.x, loc.y))
        spectator.set_transform(carla.Transform(loc + carla.Location(z=70), carla.Rotation(pitch=-90)))
        if step % 100 == 0 and pending:
            everything = np.vstack([kept] + pending)
            _, first = np.unique(everything[:, :4], axis=0, return_index=True)
            kept, pending = everything[first], []
            print(f"  {step:6d}/{len(route)}   κυβάκια: {len(kept):8d}", flush=True)
except KeyboardInterrupt:
    print("\nΣταμάτησε από τον χρήστη: σώζω ό,τι μαζεύτηκε.")
finally:
    world.apply_settings(original)
    for a in reversed(actors):
        a.destroy()

if pending:
    everything = np.vstack([kept] + pending)
    _, first = np.unique(everything[:, :4], axis=0, return_index=True)
    kept = everything[first]
save_points(out, kept, VOXEL, traj)
print(f"Αποθηκεύτηκε: {out}: {len(kept)} κυβάκια, {os.path.getsize(out) / 1e6:.1f} MB")
if len(kept) == 0:
    print("ΠΡΟΣΟΧΗ: κανένα κτήριο. Ίσως δεν φόρτωσε η περιοχή (wait_tiles στο common.py).")
