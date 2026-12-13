"""
Ποια πόλη (χάρτη) χρησιμοποιούν το φίλτρο και οι χάρτες του (13 Δεκ 2026).

Προεπιλογή: town στο config.yaml (town10). Με --town <όνομα> στη γραμμή εντολών του particle_filter.py αλλάζει.
Το διαβάζουμε εδώ, πριν από το pf_config, γιατί το lane_map.py και το building_map.py φορτώνουν τους χάρτες τους
τη στιγμή του import (πριν διαβαστούν οι ρυθμίσεις).

Κάθε πόλη έχει τον φάκελό της (<town>/) με τα ίδια αρχεία:
    <town>_lanes.csv              χάρτης λωρίδων          (εργαστήριο: other_town/export_lanes.py ή town10/export_lanes.py)
    <town>_lidar_map_sweep.npz    χάρτης κτηρίων LiDAR    (εργαστήριο: other_town/lidar_mapping.py)
    <town>_depth_map.npz          χάρτης κτηρίων βάθους   (εργαστήριο: other_town/depth_mapping.py)
    <town>_canyon.npz             κάλυψη ουρανού          (Mac: other_town/canyon_map.py)
"""

import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def _current():
    argv = sys.argv
    for k, a in enumerate(argv):
        if a == "--town" and k + 1 < len(argv):
            return argv[k + 1]
        if a.startswith("--town="):
            return a.split("=", 1)[1]
    with open(os.path.join(HERE, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f).get("town", "town10")


TOWN = _current()
IS_TOWN10 = TOWN == "town10"


def path(name):
    """Αρχείο της πόλης, π.χ. path("lanes.csv") → town13/town13_lanes.csv."""
    return os.path.join(HERE, TOWN, f"{TOWN}_{name}")
