"""
Κοινά κομμάτια για τα scripts του other_town/ (13 Δεκ 2026): άλλη πόλη του CARLA, μόνο ένα ΚΟΜΜΑΤΙ της (--area).

Γιατί κομμάτι: τα Town12 / Town13 είναι Large Maps (~10 × 10 km). Ολόκληρα θα ήθελαν ώρες χαρτογράφησης και GB
χαρτών. Παίρνουμε ένα ορθογώνιο μεγέθους περίπου όσο το Town10 (~250 × 250 m) και όλα (λωρίδες, κτήρια, οδήγηση)
μένουν μέσα του.

Large Maps (docs CARLA, large_map_overview): φορτώνεται μόνο ό,τι είναι κοντά στο όχημα με role_name "hero"
(tile_stream_distance, προεπιλογή 2 km)· τα άλλα οχήματα πιο μακριά από actor_active_distance γίνονται «κοιμισμένα».
Γι' αυτό το δικό μας αυτοκίνητο είναι πάντα "hero" και, μόλις μπει στην περιοχή, περιμένουμε λίγο να φορτώσει.
"""

import time

import numpy as np

MARGIN = 60.0     # m: ο χάρτης (λωρίδες, κτήρια) πιάνει και λίγο έξω από την περιοχή, για τις άκρες της
                  # (η κάμερα βάθους βλέπει ως 50 m). ⚠️ Δική μας επιλογή.


def add_area_args(parser):
    parser.add_argument("--town", required=True, help="π.χ. Town13 (όπως στο client.get_available_maps())")
    parser.add_argument("--area", type=float, nargs=4, metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"), required=True,
                        help="το κομμάτι της πόλης, σε μέτρα CARLA")


def folder_name(town):
    """Town13 → town13 (ο φάκελος και το πρόθεμα των αρχείων, όπως town10/town10_...)."""
    return town.lower().replace("_opt", "").replace("hd", "")


def inside(x, y, area, margin=0.0):
    x_min, x_max, y_min, y_max = area
    return (x_min - margin <= x <= x_max + margin) and (y_min - margin <= y <= y_max + margin)


def connect(town):
    """Σύνδεση και φόρτωση της πόλης αν δεν είναι ήδη φορτωμένη. Οι Large Maps θέλουν πολύ χρόνο (timeout 300 s)."""
    import carla
    client = carla.Client("localhost", 2000)
    client.set_timeout(300.0)
    world = client.get_world()
    if town.lower() not in world.get_map().name.lower():
        print(f"Φορτώνω {town} (μπορεί να πάρει λίγα λεπτά)...", flush=True)
        world = client.load_world(town)
    print(f"Χάρτης: {world.get_map().name}", flush=True)
    return client, world


def area_waypoints(world, area, step, margin=MARGIN):
    """Τα σημεία λωρίδων (ανά step m) μέσα στην περιοχή (+ margin)."""
    return [w for w in world.get_map().generate_waypoints(step)
            if inside(w.transform.location.x, w.transform.location.y, area, margin)]


def spawn_hero(world, area, physics=True):
    """Το BMW, με role_name "hero" (για τις Large Maps), σε σημείο εκκίνησης μέσα στην περιοχή. Αν δεν υπάρχει
    κανένα ελεύθερο, μπαίνει σε όποιο σημείο εκκίνησης βρει (μετά το μεταφέρει ο καλών)."""
    import random
    import carla
    bp = world.get_blueprint_library().find("vehicle.bmw.grandtourer")
    bp.set_attribute("role_name", "hero")
    points = world.get_map().get_spawn_points()
    mine = [p for p in points if inside(p.location.x, p.location.y, area)]
    random.shuffle(mine)
    for tf in mine + random.sample(points, min(20, len(points))):
        vehicle = world.try_spawn_actor(bp, tf)
        if vehicle is not None:
            if not physics:
                vehicle.set_simulate_physics(False)
            return vehicle, tf in mine
    raise RuntimeError("Δεν μπόρεσα να βάλω το αυτοκίνητο.")


def wait_tiles(world, seconds=15.0):
    """Αφήνει το CARLA να φορτώσει τα κομμάτια της Large Map γύρω από το hero (σε synchronous mode με ticks)."""
    end = time.time() + seconds
    while time.time() < end:
        world.tick()
        time.sleep(0.05)


def save_points(path, kept, voxel, traj, obj=None):
    """Ίδια μορφή με τους χάρτες του Town10 (points, tag, obj, traj)."""
    np.savez_compressed(path, points=((kept[:, :3] + 0.5) * voxel).astype(np.float32),
                        tag=kept[:, 3].astype(np.uint8),
                        obj=(kept[:, 4] if obj is None else obj).astype(np.uint32),
                        traj=np.array(traj, dtype=np.float32))


def area_route(world, area, length, rng, step=5.0):
    """Τυχαία διαδρομή ΜΕΣΑ στην περιοχή, για να την ακολουθήσει το autopilot (TrafficManager.set_path), ώστε η
    καταγραφή να μη φύγει από το κομμάτι που χαρτογραφήσαμε.

    Πώς: ο γράφος του χάρτη (map.get_topology(): κομμάτια λωρίδων από αρχή σε τέλος). Κρατάμε όσα κομμάτια είναι
    ολόκληρα μέσα στην περιοχή και πετάμε, ξανά και ξανά, όσα οδηγούν σε αδιέξοδο (κομμάτι που βγαίνει έξω). Μετά
    τυχαίος περίπατος: σε κάθε διασταύρωση ένα τυχαίο από τα επόμενα κομμάτια, ώσπου να μαζευτούν length m.
    Επιστρέφει (σημείο εκκίνησης carla.Transform, λίστα carla.Location ανά step m)."""
    edges, exits = [], []
    for w1, w2 in world.get_map().get_topology():
        pts = [w1] + w1.next_until_lane_end(step)
        if all(inside(w.transform.location.x, w.transform.location.y, area) for w in pts + [w2]):
            edges.append(pts)
            exits.append(w2.transform)
    if not edges:
        raise RuntimeError("Κανένα κομμάτι δρόμου ολόκληρο μέσα στην περιοχή: μεγαλύτερη περιοχή;")
    # επόμενα κομμάτια: όσα ξεκινάνε εκεί που τελειώνει αυτό (το τέλος του ενός και η αρχή του άλλου είναι το ίδιο
    # σημείο στον γράφο του CARLA· ανοχή 0,5 m) και με την ίδια περίπου κατεύθυνση (όχι η αντίθετη λωρίδα)
    starts = np.array([(e[0].transform.location.x, e[0].transform.location.y) for e in edges])
    ends = np.array([(t.location.x, t.location.y) for t in exits])
    yaw_in = np.radians([e[0].transform.rotation.yaw for e in edges])
    yaw_out = np.radians([t.rotation.yaw for t in exits])
    near = np.hypot(ends[:, None, 0] - starts[None, :, 0], ends[:, None, 1] - starts[None, :, 1]) <= 0.5
    same_way = np.cos(yaw_out[:, None] - yaw_in[None, :]) > 0.5          # διαφορά κατεύθυνσης < 60°
    succ = [list(np.nonzero(row)[0]) for row in near & same_way]
    alive = set(range(len(edges)))
    while True:                                       # πετάμε τα αδιέξοδα, ώσπου να μη μείνει κανένα
        dead = {k for k in alive if not any(n in alive and n != k for n in succ[k])}
        if not dead:
            break
        alive -= dead
    if not alive:
        raise RuntimeError("Η περιοχή δεν έχει κλειστό κύκλο δρόμων: μεγαλύτερη περιοχή;")
    print(f"Διαδρομή: {len(alive)} από {len(edges)} κομμάτια δρόμου μέσα στην περιοχή χωρίς αδιέξοδο")
    k = int(rng.choice(sorted(alive)))
    start = edges[k][0].transform
    path, total = [], 0.0
    while total < length:
        path += [w.transform.location for w in edges[k][1:]]
        total += step * (len(edges[k]) - 1)
        k = int(rng.choice([n for n in succ[k] if n in alive and n != k]))
    return start, path
