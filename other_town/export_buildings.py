"""
Όλα τα κτήρια μιας πόλης (κουτιά: κέντρο, διαστάσεις, ύψος), για να διαλέξουμε ΠΟΙΟ κομμάτι θα πάρουμε (13 Δεκ 2026).
Ίδιο με το town13/export_buildings.py, για οποιαδήποτε πόλη. Έξοδος: <town>/<town>_buildings.json.

⚠️ Στις Large Maps δεν ξέρουμε αν το get_environment_objects δίνει ΟΛΑ τα κτήρια ή μόνο όσα είναι φορτωμένα γύρω από
την κάμερα / το hero. Γι' αυτό τυπώνει πόσα βρήκε και σε ποια έκταση: αν η έκταση είναι μόνο ~2–4 km, πήρε μόνο τα
φορτωμένα (τότε: μετακίνησε την κάμερα με το look_at.py σε άλλο σημείο και ξανατρέξε με --append).

Στο εργαστήριο, με το CARLA ανοιχτό:
    ~/carla-env/bin/python other_town/export_buildings.py --town Town13
Μετά (και στο Mac): python3 other_town/pick_area.py town13
"""

import argparse
import json
import os

import carla

from common import connect, folder_name

p = argparse.ArgumentParser()
p.add_argument("--town", required=True)
p.add_argument("--append", action="store_true", help="προσθέτει στα κτήρια που υπάρχουν ήδη στο αρχείο")
a = p.parse_args()

client, world = connect(a.town)
name = folder_name(a.town)
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), name, f"{name}_buildings.json")
os.makedirs(os.path.dirname(out), exist_ok=True)

found = {}
if a.append and os.path.exists(out):
    with open(out) as f:
        found = {b["id"]: b for b in json.load(f)["buildings"]}
for obj in world.get_environment_objects(carla.CityObjectLabel.Buildings):
    box = obj.bounding_box
    found[obj.id] = dict(id=obj.id, name=obj.name, x=box.location.x, y=box.location.y, z=box.location.z,
                         extent_x=box.extent.x, extent_y=box.extent.y, extent_z=box.extent.z, yaw=box.rotation.yaw,
                         height=2 * box.extent.z, top_z=box.location.z + box.extent.z,
                         bottom_z=box.location.z - box.extent.z)
buildings = list(found.values())
with open(out, "w") as f:
    json.dump(dict(map=world.get_map().name, buildings=buildings), f)

xs, ys = [b["x"] for b in buildings], [b["y"] for b in buildings]
print(f"Κτήρια: {len(buildings)}")
if buildings:
    print(f"Έκταση: x {min(xs):.0f} … {max(xs):.0f}, y {min(ys):.0f} … {max(ys):.0f} "
          f"({(max(xs) - min(xs)) / 1000:.1f} × {(max(ys) - min(ys)) / 1000:.1f} km)")
print(f"Αποθηκεύτηκε: {out}")
