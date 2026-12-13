import time
import random
import threading
import carla
import csv
import math
import numpy as np
import cv2 as cv2
import argparse
import os
import queue

parser = argparse.ArgumentParser()
parser.add_argument("--cameras", action="store_true", help="CAMERAS MALAKA")
parser.add_argument("--minutes", type=float, default=None,
                    help="σταματάει μόνο του μετά από τόσα λεπτά προσομοίωσης (χωρίς αυτό: μέχρι το Ctrl+C)")
parser.add_argument("--traffic", type=int, default=0,
                    help="τόσα άλλα οχήματα με autopilot στην πόλη (6 Δεκ 2026· 0 = κανένα, όπως πριν)")
# Άλλη πόλη, μόνο ένα κομμάτι της (13 Δεκ 2026, other_town/common.py). Χωρίς αυτά: ακριβώς όπως πριν (Town10).
parser.add_argument("--town", default=None, help="π.χ. Town13· φορτώνει την πόλη αν χρειάζεται")
parser.add_argument("--area", type=float, nargs=4, default=None, metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                    help="η καταγραφή μένει μέσα σε αυτό το κομμάτι (μέτρα CARLA)· θέλει --town")
args = parser.parse_args()
if (args.town is None) != (args.area is None):
    raise SystemExit("Τα --town και --area δίνονται μαζί.")
if args.area is not None:
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "other_town"))
    import common as other_town
if args.cameras:
    print("BROKOLOKO EVALES KAMERA")


client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
if args.area is not None:
    client, world = other_town.connect(args.town)     # timeout 300 s, φορτώνει την πόλη (Large Maps)


blueprint_library = world.get_blueprint_library()
car = blueprint_library.find('vehicle.bmw.grandtourer')
gps = blueprint_library.find('sensor.other.gnss')
imu = blueprint_library.find('sensor.other.imu')

spawn_points = world.get_map().get_spawn_points()
if args.area is None:
    random_spawn = random.choice(spawn_points)
    vehicle = world.try_spawn_actor(car, random_spawn)
    if vehicle is None:
        raise RuntimeError("Could not spawn vehicle - spawn point may be occupied.")
else:
    # hero (Large Maps: φορτώνεται ό,τι είναι γύρω του), μεταφέρεται στην αρχή μιας τυχαίας διαδρομής μέσα στην
    # περιοχή· η διαδρομή φτάνει για --minutes με 20 m/s (περισσεύει: στα 30 λεπτά ~36 km).
    vehicle, _ = other_town.spawn_hero(world, args.area, physics=False)   # φυσική μόλις φορτώσει η περιοχή
    route_start, route_path = other_town.area_route(world, args.area, 20.0 * 60 * (args.minutes or 60),
                                                    np.random.default_rng())
    route_start.location.z += 0.5
    vehicle.set_transform(route_start)
    random_spawn = route_start

tm = client.get_trafficmanager()

original_settings = world.get_settings()

settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)
tm.set_synchronous_mode(True)

if args.area is not None:
    other_town.wait_tiles(world)                       # φορτώνει η περιοχή (αλλιώς δεν υπάρχει έδαφος να πατήσει)
    vehicle.set_simulate_physics(True)
vehicle.set_autopilot(True, tm.get_port())
if args.area is not None:
    tm.auto_lane_change(vehicle, False)                # μένει στις λωρίδες της διαδρομής
    tm.set_path(vehicle, route_path)                   # ακολουθεί τη διαδρομή μέσα στην περιοχή
tm.vehicle_percentage_speed_difference(vehicle, 30)   # 10% πιο αργά από το όριο ταχύτητας
tm.distance_to_leading_vehicle(vehicle, 5.0)           # μεγαλύτερη απόσταση ασφαλείας
tm.ignore_lights_percentage(vehicle, 0)                  # σταματάει στα φανάρια (στάσεις για το GPS «σταματημένο»)
tm.ignore_signs_percentage(vehicle, 0)                   # υπακούει στις πινακίδες

# Άλλα οχήματα (6 Δεκ 2026, --traffic N): για να κρύβουν κτήρια και γραμμές όπως σε αληθινό δρόμο. Μπαίνουν σε τυχαία
# σημεία εκκίνησης (όχι εκεί που μπήκε το δικό μας) και τα οδηγεί το ίδιο Traffic Manager. Μόνο τετράτροχα
# (αυτοκίνητα, βαν, φορτηγά, λεωφορεία), όπως το generate_traffic.py του CARLA.
traffic_ids = []
if args.traffic > 0:
    kinds = [bp for bp in blueprint_library.filter("vehicle.*")
             if bp.has_attribute("number_of_wheels") and int(bp.get_attribute("number_of_wheels")) == 4]
    free = [sp for sp in spawn_points if sp.location.distance(random_spawn.location) > 10.0]
    if args.area is not None:
        # μόνο μέσα στην περιοχή· όσα απομακρυνθούν πάνω από 400 m «κοιμούνται» και ξαναμπαίνουν 25–300 m από
        # εμάς (Large Maps: actor_active_distance, set_respawn_dormant_vehicles), για να μην αραιώσει η κίνηση
        free = [sp for sp in free if other_town.inside(sp.location.x, sp.location.y, args.area, other_town.MARGIN)]
        s_ = world.get_settings()
        s_.actor_active_distance = 400.0
        world.apply_settings(s_)
        tm.set_respawn_dormant_vehicles(True)
        tm.set_boundaries_respawn_dormant_vehicles(25.0, 300.0)
    random.shuffle(free)
    batch = []
    for sp in free[:args.traffic]:
        bp = random.choice(kinds)
        if bp.has_attribute("color"):
            bp.set_attribute("color", random.choice(bp.get_attribute("color").recommended_values))
        bp.set_attribute("role_name", "traffic")
        batch.append(carla.command.SpawnActor(bp, sp).then(
            carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))
    for result in client.apply_batch_sync(batch, True):
        if not result.error:
            traffic_ids.append(result.actor_id)
    print(f"Άλλα οχήματα: {len(traffic_ids)} (ζητήθηκαν {args.traffic})")


state = {"gps": "...", "imu": "..."}
render_lock = threading.Lock()
last_render_time = 0
RENDER_INTERVAL = 0.2  # seconds between redraws

def render():
    global last_render_time
    with render_lock:
        now = time.time()
        if now - last_render_time < RENDER_INTERVAL:
            return
        last_render_time = now
        print("\033[2A\033[KGPS: " + state["gps"])
        print("\033[K" + "IMU: " + state["imu"], flush=True)

def on_gnss(event):
    state["gps"] = f"lat={event.latitude:+.6f}, lon={event.longitude:+.6f}"
    state["gps_raw"] = (event.latitude, event.longitude, event.altitude)

    render()

def on_imu(event):
    state["imu"] = f"accel=({event.accelerometer.x:+6.2f}, {event.accelerometer.y:+6.2f}, {event.accelerometer.z:+6.2f})"
    state["imu_raw"] = (event.accelerometer.x, event.accelerometer.y, event.accelerometer.z, event.gyroscope.x, event.gyroscope.y, event.gyroscope.z, event.compass)

    render()

print()
print()

sensor_transform = carla.Transform(carla.Location(x=1.0, z=2.0))
gnss_sensor = world.try_spawn_actor(gps, sensor_transform, attach_to=vehicle)
if gnss_sensor is None:
    raise RuntimeError("Could not spawn GNSS sensor.")
gnss_sensor.listen(on_gnss)

imu_sensor = world.try_spawn_actor(imu, sensor_transform, attach_to=vehicle)
if imu_sensor is None:
    raise RuntimeError("Could not spawn IMU sensor.")
imu_sensor.listen(on_imu)

cameras = []                                      # (κατεύθυνση, είδος, αισθητήρας, ουρά) — άδεια χωρίς --cameras
if args.cameras:
    box = vehicle.bounding_box
    roof_z = box.location.z + box.extent.z + 0.05
    POS = {"front": (box.location.x + 0.25 * box.extent.x, 0.0),
        "rear": (box.location.x - 0.70 * box.extent.x, 0.0),
        "left": (box.location.x - 0.30 * box.extent.x, -0.85 * box.extent.y),
        "right": (box.location.x - 0.30 * box.extent.x, 0.85 * box.extent.y)}
    YAW = {"front": 0, "right": 90, "rear": 180, "left": -90}   # CARLA: yaw 90 = προς τα δεξιά του οχήματος

    # Σε κάθε θέση δύο κάμερες, στο ίδιο ακριβώς σημείο (από 4 Δεκ 2026):
    #   semantic: ο αριθμός κατηγορίας κάθε pixel (π.χ. 24 = βαφή του δρόμου): για τις λωρίδες και τα κτήρια.
    #             Το CARLA τον παίρνει από τον 3D κόσμο, όχι από την κανονική εικόνα.
    #   depth:    η απόσταση κάθε pixel από την κάμερα: για τα κτήρια (πόσο μακριά είναι). Σώζεται 1 φορά το
    #             δευτερόλεπτο (βλ. DEPTH_EVERY).
    # Η κανονική (RGB) βγήκε στις 4 Δεκ 2026: δεν τη χρησιμοποιούσε τίποτα και έπιανε ~27 από τα ~30 GB κάθε
    # καταγραφής 30 λεπτών. Οι παλιές καταγραφές την έχουν· ο κώδικάς της είναι στο git (commit 6e71e40).
    camera_bps = {"semantic": blueprint_library.find('sensor.camera.semantic_segmentation'),
                  "depth": blueprint_library.find('sensor.camera.depth')}
    for bp in camera_bps.values():
        bp.set_attribute('image_size_x', '1280')
        bp.set_attribute('image_size_y', '960')
        bp.set_attribute('fov', '90')
        bp.set_attribute('sensor_tick', '0.1')       # 10 εικόνες το δευτερόλεπτο (και το βάθος: βλ. DEPTH_EVERY)

    for name in POS:
        x, y = POS[name]
        tf = carla.Transform(carla.Location(x=x, y=y, z=roof_z), carla.Rotation(pitch=0, yaw=YAW[name]))
        for kind, bp in camera_bps.items():           # semantic και βάθος στο ίδιο ακριβώς σημείο
            cam = world.spawn_actor(bp, tf, attach_to=vehicle)
            q = queue.Queue()
            cam.listen(q.put)
            cameras.append((name, kind, cam, q))


# Οι καταγραφές γράφονται στον φάκελο drives/ (από 9 Νοε 2026), μαζί με τους φακέλους των εικόνων τους.
DRIVES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drives")
os.makedirs(DRIVES_DIR, exist_ok=True)
prefix = "" if args.area is None else other_town.folder_name(args.town) + "_"     # π.χ. town13_drive_...
csv_name = os.path.join(DRIVES_DIR, prefix + time.strftime("drive_%Y-%m-%d_%H-%M-%S.csv"))   # π.χ. drives/drive_2026-09-24_18-05-12.csv
csv_file = open(csv_name, "w", newline="")
print("Καταγραφή στο:", csv_name)
writer = csv.writer (csv_file)
writer.writerow(["frame", "sim_time", "gt_x", "gt_y", "gt_yaw", "vel", "gps_lat", "gps_lon", "gps_alt", "acc_x",
                 "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "compass"])

# Εικόνες: φάκελος με το ίδιο όνομα με το CSV, και μέσα ένας υποφάκελος ανά κάμερα (π.χ. front_semantic/).
img_dir = csv_name[:-len(".csv")]
for name, kind, cam, q in cameras:
    os.makedirs(os.path.join(img_dir, f"{name}_{kind}"), exist_ok=True)

# Βάθος: σώζεται 1 στις 10 εικόνες, δηλαδή 1 φορά το δευτερόλεπτο, όσο συχνά χρησιμοποιεί τα κτήρια το φίλτρο
# (απόφαση 4 Δεκ 2026· και τις 10 θα ήταν έως ~180 GB ανά 30 λεπτά). Η κάμερα όμως βγάζει 10 τη στιγμή, όπως η
# semantic: έτσι κάθε εικόνα βάθους έχει semantic με το ΙΔΙΟ frame (ο ανιχνευτής κτηρίων τις διαβάζει μαζί). Με άλλο
# sensor_tick οι στιγμές των δύο θα μπορούσαν να ξεφεύγουν μεταξύ τους.
DEPTH_EVERY = 10
depth_count = {}                                          # ανά κάμερα: πόσες εικόνες βάθους έχουν φτάσει


def depth_to_cm(pixels):
    """Εικόνα βάθους του CARLA (B, G, R, A) → απόσταση σε cm, ακέραιοι 16 bit. Το CARLA γράφει την απόσταση κάθε pixel
    από την κάμερα (z-buffer) στα R, G, B: μέτρα = 1000 · (R + G·256 + B·256²) / (256³ − 1)
    (sources/CARLA_ref_sensors_ue4-dev.md, «Depth camera»). Σε cm: ακρίβεια 1 cm, ως ~655 m· ό,τι είναι πιο μακριά
    (π.χ. ο ουρανός, 1000 m) γίνεται 65535."""
    p = pixels.astype(np.uint32)
    meters = 1000.0 * (p[:, :, 2] + p[:, :, 1] * 256 + p[:, :, 0] * 65536) / (256 ** 3 - 1)
    return np.minimum(np.round(meters * 100), 65535).astype(np.uint16)


def save_images():
    """Σώζει όσες εικόνες έχουν φτάσει στις ουρές. Όνομα αρχείου = frame της εικόνας (ίδιο με τη στήλη frame του CSV)."""
    for name, kind, cam, q in cameras:
        while not q.empty():                              # μόνο ό,τι έχει ήδη φτάσει — δεν περιμένουμε
            image = q.get()
            if kind == "depth":
                depth_count[name] = depth_count.get(name, 0) + 1
                if (depth_count[name] - 1) % DEPTH_EVERY:  # σώζονται η 1η, η 11η, η 21η, ...: 1 φορά το δευτερόλεπτο
                    continue
            pixels = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))   # B, G, R, A
            folder = os.path.join(img_dir, f"{name}_{kind}")
            if kind == "semantic":                        # ο αριθμός κατηγορίας είναι στο κόκκινο κανάλι
                tags = np.ascontiguousarray(pixels[:, :, 2])
                cv2.imwrite(os.path.join(folder, f"{image.frame}.png"), tags)
            else:                                         # βάθος: PNG 16 bit, σε cm (βλ. depth_to_cm)
                cv2.imwrite(os.path.join(folder, f"{image.frame}.png"), depth_to_cm(pixels))

start_time = None                                         # χρόνος προσομοίωσης στην αρχή (για το --minutes)
last_location = (float("nan"),) * 3                     # για το μήνυμα αν χαθεί το αυτοκίνητο
try:
    while True:
        frame = world.tick()
        save_images()                                     # χωρίς --cameras η λίστα είναι άδεια: δεν κάνει τίποτα
        sim_time = world.get_snapshot().timestamp.elapsed_seconds
        if start_time is None:
            start_time = sim_time
        if args.minutes is not None and sim_time - start_time >= args.minutes * 60:
            print(f"\nΤέλος: {args.minutes} λεπτά προσομοίωσης.")
            break                                         # το finally κάνει το καθάρισμα, όπως με το Ctrl+C
        if not vehicle.is_alive:
            # 6 Δεκ 2026: με --traffic 50 το CARLA κατέστρεψε μία φορά το δικό μας αυτοκίνητο στη μέση της καταγραφής
            # (αιτία άγνωστη). Τότε η καταγραφή τελειώνει κανονικά με ό,τι γράφτηκε ως εκεί, για να συνεχίσουν οι επόμενες.
            print(f"\nΠΡΟΣΟΧΗ: το αυτοκίνητό μας καταστράφηκε από το CARLA στα {sim_time - start_time:.0f} s προσομοίωσης· "
                  f"τελευταία θέση x={last_location[0]:.1f}, y={last_location[1]:.1f}, z={last_location[2]:.1f}. "
                  f"Η καταγραφή σταματά εδώ.", flush=True)
            break
        t = vehicle.get_transform()
        last_location = (t.location.x, t.location.y, t.location.z)
        if args.area is not None and not other_town.inside(t.location.x, t.location.y, args.area, other_town.MARGIN):
            # έξω από τον χάρτη που φτιάξαμε: το φίλτρο δεν θα είχε λωρίδες / κτήρια. Η καταγραφή σταματά εδώ.
            print(f"\nΠΡΟΣΟΧΗ: το αυτοκίνητο βγήκε από την περιοχή (x={t.location.x:.1f}, y={t.location.y:.1f}) "
                  f"στα {sim_time - start_time:.0f} s. Η καταγραφή σταματά εδώ.", flush=True)
            break
        v = vehicle.get_velocity()
        speed = math.sqrt(v.x**2 + v.y**2 + v.z**2)

        if "gps_raw" not in state or "imu_raw" not in state:
            #time.sleep(0.1)
            continue
        writer.writerow([frame, sim_time, t.location.x, t.location.y, t.rotation.yaw, speed] + list(state["gps_raw"]) + list(state["imu_raw"]))
        #time.sleep(0.1)

except KeyboardInterrupt:
    pass
finally:
    # Κάμερες: πρώτα σταματάνε (αλλιώς, μόλις το CARLA γυρίσει σε asynchronous, θα έβγαζαν συνέχεια
    # νέες εικόνες), μετά σώζονται όσες έμειναν στις ουρές, και στο τέλος καταστρέφονται.
    for name, kind, cam, q in cameras:
        cam.stop()
    save_images()
    for name, kind, cam, q in cameras:
        cam.destroy()

    world.apply_settings(original_settings)   # το CARLA γυρίζει όπως ήταν (asynchronous)
    tm.set_synchronous_mode(False)            # και το autopilot
    csv_file.close()
    if traffic_ids:                           # πρώτα τα άλλα οχήματα, για να μη μείνουν στον κόσμο αν κάτι πάει στραβά
        client.apply_batch([carla.command.DestroyActor(a) for a in traffic_ids])
    for actor in (gnss_sensor, imu_sensor, vehicle):
        if actor.is_alive:                    # το αυτοκίνητο μπορεί να το έχει ήδη καταστρέψει το CARLA
            actor.destroy()
