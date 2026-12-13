"""
Λάθος βαθμονόμησης των καμερών (9 Δεκ 2026): κομμάτι του «κόσμου», όχι του φίλτρου.

Τι είναι: η κάμερα δεν είναι ΑΚΡΙΒΩΣ εκεί και προς τα εκεί που νομίζει το φίλτρο. Σε κάθε διαδρομή κάθε κάμερα
(front, right, rear, left) έχει ένα ΣΤΑΘΕΡΟ μικρό λάθος: 3 γωνίες (yaw δεξιά-αριστερά, pitch πάνω-κάτω, roll γέρσιμο)
με τυπικό μέγεθος calib_angle μοίρες, και θέση (μπροστά, πλάι, ύψος) με τυπικό μέγεθος calib_pos m. Το φίλτρο
συνεχίζει να πιστεύει τις ονομαστικές θέσεις.

Πηγές για το μέγεθος (έρευνα 9 Δεκ 2026, assumption_sources_2026-12-09.json, ελεγμένα στην πηγή):
  - SensorX2car (arXiv 2301.07279, Sec. IV-A.3, Table II): στο KITTI η εκτίμηση κάμερας → αυτοκίνητο κυμαίνεται
    roll 1,11°, pitch 0,17°, yaw 0,47° (τυπική απόκλιση ανά διαδρομή)
  - NVIDIA DriveWorks 6.0.3 (Calibration, Output Requirements): ακρίβεια pitch/yaw < 0,20°, roll < 0,25°, ύψος < 3 cm
  - Lee et al. (arXiv 2008.03722, Table I): ύψος 0,6–1,4 cm
  - EP1492999B1: 0,6° λάθος yaw → 1 m πλάγιο λάθος στα 100 m
  Προεπιλογή 0,3° και 2 cm: ⚠️ δική μας επιλογή μέσα σε αυτά τα εύρη.

Πώς μπαίνει (οι ανιχνευτές έτρεξαν με τις κάμερες στη σωστή θέση, άρα το λάθος προστίθεται στις μετρήσεις τους):
  - λωρίδες (μπροστινή κάμερα): η γραμμή που βρήκε ο ανιχνευτής ξαναπροβάλλεται με την «αληθινή» (στραβή) κάμερα και
    ξαναγυρίζει στο έδαφος με την ονομαστική, όπως κάνει ο ανιχνευτής (επίπεδος δρόμος, κάμερα σε ύψος h, κλίση 0°)
    → αλλάζουν η πλάγια απόσταση και η γωνία (lane_shift)
  - κτήρια (4 κάμερες): το yaw στρίβει τις ακτίνες (η απόσταση στη στραμμένη γωνία, από τις διπλανές ακτίνες) και
    η θέση μετακινεί την αρχή τους (− μετατόπιση πάνω στην ακτίνα). ⚠️ Πρώτης τάξης: σωστό για τοίχο κάθετο στην
    ακτίνα. Pitch, roll και ύψος σχεδόν δεν αλλάζουν την οριζόντια απόσταση από κατακόρυφο τοίχο (< 0,5% με 0,3°),
    οπότε στα κτήρια αγνοούνται.
Δικά του «ζάρια» ([seed, 9]), τα ίδια για τις λωρίδες και τα κτήρια (η μπροστινή κάμερα είναι μία). Με 0 και 0 δεν
αλλάζει τίποτα.
"""

import numpy as np

CAMERA_NAMES = ("front", "right", "rear", "left")     # η σειρά του building_map.CAMERAS


def calibration_errors(seed, angle_deg, pos_m):
    """Ανά κάμερα: dict(yaw, pitch, roll σε rad, dx, dy, dz σε m). Τραβιούνται πάντα όλα (ίδια σειρά)."""
    rng = np.random.default_rng(None if seed is None else [seed, 9])
    draws = rng.normal(0, 1, (len(CAMERA_NAMES), 6))
    out = {}
    for name, d in zip(CAMERA_NAMES, draws):
        yaw, pitch, roll = np.radians(angle_deg) * d[:3]
        dx, dy, dz = pos_m * d[3:]
        out[name] = dict(yaw=yaw, pitch=pitch, roll=roll, dx=dx, dy=dy, dz=dz)
    return out


def _rotation(yaw, pitch, roll):
    """Από την ονομαστική στην αληθινή κάμερα. Άξονες: x μπροστά, y δεξιά, z πάνω· yaw θετικό προς τα δεξιά."""
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def lane_shift(signed_offset, angle_deg, err, height, forward, near=3.0, far=15.0):
    """Πόσο αλλάζει η μέτρηση μιας γραμμής λωρίδας λόγω του λάθους βαθμονόμησης err της μπροστινής κάμερας.
    signed_offset: η πλάγια θέση της γραμμής στο σημείο αναφοράς του αυτοκινήτου (m, + δεξιά, − αριστερά)·
    angle_deg: η γωνία της (+ = στρίβει δεξιά)· height, forward: ύψος της κάμερας και πόσο μπροστά από το σημείο
    αναφοράς είναι (drives/camera_front_geometry.json). Επιστρέφει (Δ πλάγιας θέσης m, Δ γωνίας μοίρες)."""
    t = np.tan(np.radians(angle_deg))
    x = np.linspace(near, far, 13)                                   # m μπροστά από την κάμερα (όπως ο ανιχνευτής)
    ground = np.stack([x, signed_offset + t * (x + forward), np.full_like(x, -height)])
    rot = _rotation(err["yaw"], err["pitch"], err["roll"])
    p = rot.T @ (ground - np.array([[err["dx"]], [err["dy"]], [err["dz"]]]))   # στο σύστημα της αληθινής κάμερας
    below = -p[2] / p[0]                                             # (v − CY) / FOCAL
    x2 = height / below                                              # πίσω στο έδαφος με την ονομαστική κάμερα
    y2 = x2 * p[1] / p[0]
    b, a = np.polyfit(x2, y2, 1)
    return (a + b * (-forward)) - signed_offset, np.degrees(np.arctan(b)) - angle_deg


def shift_building_rays(ranges, errs, bearings_rad, cam_yaws):
    """Οι ακτίνες κτηρίων (σειρά: κάμερα × ακτίνα, όπως building_map.camera_rays) όπως θα τις μετρούσαν οι στραβές
    κάμερες. bearings_rad: οι γωνίες μέσα σε μία κάμερα· cam_yaws: η ονομαστική κατεύθυνση κάθε κάμερας (rad)."""
    n = len(bearings_rad)
    step = bearings_rad[1] - bearings_rad[0]
    out = np.array(ranges, float)
    for c, name in enumerate(CAMERA_NAMES):
        r = out[c * n:(c + 1) * n].copy()
        e = errs[name]
        # yaw: η ακτίνα k κοιτάει στην πραγματικότητα στη γωνία bearings[k] + yaw → απόσταση από τις διπλανές ακτίνες
        pos = np.arange(n) + e["yaw"] / step
        lo = np.clip(np.floor(pos).astype(int), 0, n - 1)
        hi = np.clip(lo + 1, 0, n - 1)
        frac = np.clip(pos - lo, 0.0, 1.0)
        same_wall = np.isfinite(r[lo]) & np.isfinite(r[hi]) & (np.abs(r[hi] - r[lo]) < 2.0)
        nearest = np.where(frac < 0.5, r[lo], r[hi])
        rotated = np.where(same_wall, r[lo] + frac * (r[hi] - r[lo]), nearest)
        # θέση: η ακτίνα ξεκινάει από (dx, dy) → η απόσταση μικραίνει κατά τη μετατόπιση πάνω στην ακτίνα
        phi = cam_yaws[c] + bearings_rad + e["yaw"]
        out[c * n:(c + 1) * n] = rotated - (e["dx"] * np.cos(phi) + e["dy"] * np.sin(phi))
    return out


if __name__ == "__main__":
    # Δοκιμή: με μηδέν λάθος δεν αλλάζει τίποτα· 0,6° yaw → ~1 m στα 100 m (EP1492999B1)
    zero = dict(yaw=0, pitch=0, roll=0, dx=0, dy=0, dz=0)
    print("μηδέν:", lane_shift(1.75, 2.0, zero, 1.717, 0.576))
    e = dict(zero, yaw=np.radians(0.6))
    print("yaw 0,6°: Δ πλάγια στο σημείο αναφοράς, Δ γωνία:", lane_shift(1.75, 0.0, e, 1.717, 0.576),
          "· στα 100 m:", 100 * np.tan(np.radians(0.6)))
    for k in ("pitch", "roll"):
        print(f"{k} 0,3°:", lane_shift(1.75, 0.0, dict(zero, **{k: np.radians(0.3)}), 1.717, 0.576))
    print("ύψος +2 cm:", lane_shift(1.75, 0.0, dict(zero, dz=0.02), 1.717, 0.576))
    print("λάθη seed 0 (0,3°, 2 cm):", {k: {a: round(float(np.degrees(v) if a in ("yaw", "pitch", "roll") else v), 3)
                                            for a, v in d.items()} for k, d in calibration_errors(0, 0.3, 0.02).items()})
