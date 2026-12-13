"""
Χάρτης λωρίδων ενός κομματιού άλλης πόλης (13 Δεκ 2026): ίδιο με το town10/export_lanes.py, μόνο μέσα στην περιοχή
(+ MARGIN του common.py). Έξοδος: <town>/<town>_lanes.csv (π.χ. town13/town13_lanes.csv), ίδιες στήλες με το Town10.

Στο εργαστήριο, με το CARLA ανοιχτό (φορτώνει μόνο του την πόλη αν χρειάζεται):
    ~/carla-env/bin/python other_town/export_lanes.py --town Town13 --area 6767 7035 4261 4942
"""

import argparse
import csv
import os

from common import add_area_args, area_waypoints, connect, folder_name

STEP = 1.0   # m, όπως στο Town10

parser = argparse.ArgumentParser()
add_area_args(parser)
args = parser.parse_args()

client, world = connect(args.town)
waypoints = area_waypoints(world, args.area, STEP)
name = folder_name(args.town)
out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), name)
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, f"{name}_lanes.csv")

with open(path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["road_id", "section_id", "lane_id", "s", "lane_type", "is_junction",
                     "x", "y", "z", "yaw", "width",
                     "left_x", "left_y", "right_x", "right_y",
                     "left_marking", "left_color", "right_marking", "right_color"])
    for w in waypoints:
        t = w.transform
        right = t.get_right_vector()
        half = w.lane_width / 2
        left_m, right_m = w.left_lane_marking, w.right_lane_marking
        writer.writerow([w.road_id, w.section_id, w.lane_id, round(w.s, 3), str(w.lane_type), w.is_junction,
                         round(t.location.x, 3), round(t.location.y, 3), round(t.location.z, 3),
                         round(t.rotation.yaw, 3), round(w.lane_width, 3),
                         round(t.location.x - right.x * half, 3), round(t.location.y - right.y * half, 3),
                         round(t.location.x + right.x * half, 3), round(t.location.y + right.y * half, 3),
                         str(left_m.type), str(left_m.color), str(right_m.type), str(right_m.color)])

print(f"{len(waypoints)} σημεία λωρίδων στην περιοχή. Αποθηκεύτηκε: {path}")
if not waypoints:
    print("ΠΡΟΣΟΧΗ: κανένα σημείο. Λάθος περιοχή ή λάθος πόλη;")
