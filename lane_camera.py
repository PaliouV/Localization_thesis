"""
«Ψεύτικη» κάμερα λωρίδων (βήμα 3, 9 Νοε 2026): είναι κομμάτι του «κόσμου», όχι του φίλτρου.

Τι κάνει: στην ΑΛΗΘΙΝΗ θέση του αυτοκινήτου, βρίσκει από τον χάρτη (lane_map.py) πόσο απέχει από την αριστερή
και τη δεξιά γραμμή της λωρίδας, και το «χαλάει» όπως μια πραγματική κάμερα λωρίδων:
  - λάθος σε κάθε μέτρηση: τυπική απόκλιση 15 cm (Tao 2016: Mobileye σε αυτοκίνητο, ~10–22 cm)
  - σταθερό λάθος σε όλη τη διαδρομή, ένα για κάθε πλευρά: τυχαίο από −10 έως +10 cm (Tao 2016: μέσο λάθος
    από −0,10 έως +0,10 m, μαζί με το λάθος του χάρτη· ο δικός μας χάρτης είναι τέλειος, οπότε το προσθέτουμε)
  - «δεν είδα» (None) όπου η γραμμή δεν είναι βαμμένη (π.χ. μέσα σε διασταυρώσεις): η κάμερα βλέπει μόνο βαφή
  - προαιρετικά, επιπλέον τυχαίες απώλειες (για τα πειράματα: π.χ. 25% ή 50% των μετρήσεων)
Το φίλτρο ΔΕΝ ξέρει ούτε τα 15 cm ούτε το σταθερό λάθος (έχει το δικό του σ, όπως με το GPS).

Αργότερα τη θέση της παίρνει ο πραγματικός ανιχνευτής (CSV από το εργαστήριο, από τη semantic κάμερα).
Αυτός θα δίνει «τέλειες» μετρήσεις, και το ίδιο λάθος θα προστίθεται εδώ, στο Mac.

Απλοποιήσεις:
  - η απόσταση μετριέται κάθετα στον δρόμο (βλ. lane_map.expected_line_distances)
  - η γωνία λωρίδας και το είδος της γραμμής (10–11 Νοε 2026) βγαίνουν από ξεχωριστή συνάρτηση
    (measure_type_and_angle), με δικά τους «ζάρια», για να μην αλλάζουν οι μετρήσεις απόστασης
  - δεν «κρύβουν» αυτοκίνητα τις γραμμές: αυτό θα το έχει ο πραγματικός ανιχνευτής

Δοκιμή:
    python3 lane_camera.py
"""

import numpy as np

from pf_config import read_file

from lane_map import LINE_BROKEN, LINE_DOUBLE, LINE_SOLID, expected_line_distances, expected_line_types_and_angle

# Τα νούμερα του «κόσμου» της κάμερας (λάθος απόστασης, γωνίας, είδους γραμμής) είναι στο config.yaml (camera).
# Εδώ διαβάζονται ως προεπιλογές· το particle_filter.py τα περνάει στις κάμερες, μαζί με ό,τι άλλαξαν τα flags.
DEFAULTS = {name[len("camera_"):]: value for name, value in read_file()["camera"].items()}
# Ο ανιχνευτής δεν γράφει (ακόμα) αν η γραμμή είναι συνεχής ή διακεκομμένη. Το βγάζουμε από το πόσα σημεία της είδε
# (ένα ανά σειρά εικόνας, το πολύ ~293): πολλά = συνεχής, λίγα = διακεκομμένη, ενδιάμεσα = «δεν ξέρω».
SOLID_MIN_POINTS, BROKEN_MAX_POINTS = 230, 180
LANE_WIDTH = 3.5   # m: τυπικό πλάτος λωρίδας (για τη «λάθος γραμμή»)


class FakeLaneCamera:
    def __init__(self, seed=None, **settings):
        """seed: τα «ζάρια» της κάμερας (δικά της, ανεξάρτητα από του GPS και του φίλτρου, με το ίδιο seed).
        settings: ό,τι αλλάζει από το config.yaml (camera), χωρίς το πρόθεμα camera_. Π.χ. noise: λάθος σε κάθε
        μέτρηση (m)· offset_max: όριο του σταθερού λάθους (m)· extra_loss: πιθανότητα να χαθεί επιπλέον μια μέτρηση."""
        s = self.s = {**DEFAULTS, **settings}
        noise_sigma, offset_max, extra_loss = s["noise"], s["offset_max"], s["extra_loss"]
        # [seed, 2]: άλλη σειρά τυχαίων αριθμών από το GPS (που χρησιμοποιεί σκέτο seed), αλλιώς θα είχαν το ίδιο «ζάρι»
        self.rng = np.random.default_rng(None if seed is None else [seed, 2])
        self.noise_sigma = noise_sigma
        self.extra_loss = extra_loss
        # Σταθερό λάθος: μία φορά για όλη τη διαδρομή, ένα για κάθε πλευρά
        self.offset_left = self.rng.uniform(-offset_max, offset_max)
        self.offset_right = self.rng.uniform(-offset_max, offset_max)
        # Είδος και γωνία: άλλη σειρά τυχαίων αριθμών ([seed, 5]), ώστε οι μετρήσεις απόστασης να μένουν ίδιες με πριν
        self.rng_extra = np.random.default_rng(None if seed is None else [seed, 5])

    def measure_type_and_angle(self, x, y, yaw, frame=None):
        """Είδος της αριστερής και της δεξιάς γραμμής και γωνία της λωρίδας, στην ΑΛΗΘΙΝΗ θέση, με λάθη σαν του ανιχνευτή.
        Επιστρέφει (είδος αριστερά, είδος δεξιά, γωνία σε μοίρες). Είδος: LINE_BROKEN / LINE_SOLID / LINE_DOUBLE ή None
        («δεν ξέρω»). Γωνία: θετική = η λωρίδα πάει προς τα δεξιά του αυτοκινήτου· None αν δεν υπάρχει."""
        u = self.rng_extra.random(4)                         # τραβιούνται πάντα, για να μένει ίδια η σειρά
        noise, tail = self.rng_extra.normal(0, self.s["angle_noise"]), self.rng_extra.normal(0, self.s["angle_tail"])
        left_type, right_type, angle = expected_line_types_and_angle(x, y, yaw)
        has_line = left_type[0] != 0 or right_type[0] != 0
        value = float(np.degrees(angle[0])) + noise + (tail if u[3] < self.s["angle_tail_prob"] else 0.0)
        return (self._degrade(int(left_type[0]), u[0]), self._degrade(int(right_type[0]), u[1]),
                value if (has_line and u[2] < self.s["angle_available"]) else None)

    def _degrade(self, true_type, u):
        """Το είδος όπως θα το έλεγε ο ανιχνευτής (u: τυχαίος αριθμός 0–1)."""
        if true_type == LINE_SOLID:
            if u < self.s["solid_as_solid"]:
                return LINE_SOLID
            return LINE_BROKEN if u < self.s["solid_as_solid"] + self.s["solid_as_broken"] else None
        if true_type == LINE_BROKEN:
            return LINE_BROKEN if u < self.s["broken_as_broken"] else None
        return LINE_DOUBLE if true_type == LINE_DOUBLE else None      # η άβαφη (0) δεν έχει είδος

    def measure(self, x, y, yaw, frame=None):
        """Μία εικόνα. x, y, yaw: η ΑΛΗΘΙΝΗ θέση και κατεύθυνση (yaw σε rad). frame: δεν χρησιμοποιείται εδώ
        (υπάρχει για να έχει την ίδια μορφή με την DetectorLaneCamera).
        Επιστρέφει (αριστερά m ή None, δεξιά m ή None). None = «δεν είδα γραμμή»."""
        left, right, left_painted, right_painted = expected_line_distances(x, y, yaw)
        # Οι τυχαίοι αριθμοί τραβιούνται σε ΚΑΘΕ εικόνα, για να μένει ίδια η σειρά τους ό,τι κι αν βγει
        noise_left, noise_right = self.rng.normal(0, self.noise_sigma, 2)
        lost_left, lost_right = self.rng.random(2) < self.extra_loss

        measured_left = left + self.offset_left + noise_left
        measured_right = right + self.offset_right + noise_right
        if not left_painted or lost_left:
            measured_left = None
        if not right_painted or lost_right:
            measured_right = None
        return measured_left, measured_right


class DetectorLaneCamera:
    """Η κάμερα λωρίδων από τον ΠΡΑΓΜΑΤΙΚΟ ανιχνευτή (lane_detector.py, στο εργαστήριο, από τη semantic κάμερα).
    Διαβάζει το drives/<καταγραφή>_lanes.csv: για κάθε εικόνα (frame), την απόσταση από την αριστερή και τη δεξιά
    γραμμή και αν τις είδε. Ο ανιχνευτής δίνει «τέλειες» μετρήσεις, οπότε εδώ, στο Mac, προστίθεται το ΙΔΙΟ λάθος
    με την FakeLaneCamera (15 cm + σταθερό έως ±10 cm + προαιρετικές επιπλέον απώλειες, απόφαση 9 Νοε 2026).
    «Δεν είδα» = ό,τι δεν είδε ο ανιχνευτής (διασταυρώσεις, αυτοκίνητα μπροστά, βέλη, διαβάσεις κ.λπ.)."""

    def __init__(self, drive_csv_path, seed=None, **settings):
        s = self.s = {**DEFAULTS, **settings}       # όπως η FakeLaneCamera: config.yaml (camera) και ό,τι άλλαξε
        noise_sigma, offset_max, extra_loss = s["noise"], s["offset_max"], s["extra_loss"]
        lanes_path = drive_csv_path[:-len(".csv")] + "_lanes.csv"
        det = np.genfromtxt(lanes_path, delimiter=",", names=True)
        # frame → (αριστερά, δεξιά), με None όπου ο ανιχνευτής δεν είδε γραμμή
        self.by_frame = {}
        self.extra_by_frame = {}     # frame → (είδος αριστερά, είδος δεξιά, γωνία αριστερά ή None, γωνία δεξιά ή None)
        has_extra = "left_kind" in det.dtype.names          # τα CSV πριν τις 9 Νοε 2026 δεν έχουν είδος και angle_ok
        # Από 11 Νοε 2026 ο ανιχνευτής γράφει ο ίδιος τον τύπο της γραμμής (left_type / right_type: 0 δεν ξέρω,
        # 1 διακεκομμένη, 2 συνεχής, 3 διπλή), από τα κενά της βαφής. Στα παλιότερα CSV τον βγάζουμε από τα σημεία.
        has_type = "left_type" in det.dtype.names
        for row in det:
            left = float(row["left_dist"]) if row["left_ok"] == 1 else None
            right = float(row["right_dist"]) if row["right_ok"] == 1 else None
            self.by_frame[int(row["frame"])] = (left, right)
            if has_extra:
                if has_type:
                    left_type, right_type = int(row["left_type"]) or None, int(row["right_type"]) or None
                else:
                    left_type = self._line_type(int(row["left_kind"]), row["left_points"])
                    right_type = self._line_type(int(row["right_kind"]), row["right_points"])
                self.extra_by_frame[int(row["frame"])] = (
                    left_type, right_type,
                    float(row["left_angle_deg"]) if row["left_angle_ok"] == 1 else None,
                    float(row["right_angle_deg"]) if row["right_angle_ok"] == 1 else None)
        # Ίδια «ζάρια» και ίδιο λάθος με την FakeLaneCamera
        self.rng = np.random.default_rng(None if seed is None else [seed, 2])
        self.noise_sigma = noise_sigma
        self.extra_loss = extra_loss
        self.offset_left = self.rng.uniform(-offset_max, offset_max)
        self.offset_right = self.rng.uniform(-offset_max, offset_max)
        self.rng_extra = np.random.default_rng(None if seed is None else [seed, 5])   # για το λάθος της γωνίας
        # Λάθη αναγνώρισης (6 Δεκ 2026): δικά τους «ζάρια» ([seed, 7]), ώστε με 0 να μένουν ίδια όλα τα άλλα.
        self.rng_seg = np.random.default_rng(None if seed is None else [seed, 7])
        # Λάθος βαθμονόμησης της μπροστινής κάμερας (9 Δεκ 2026, camera_calibration.py): σταθερό σε όλη τη διαδρομή.
        # Με 0 και 0 δεν αλλάζει τίποτα (και δεν τραβιούνται άλλα «ζάρια» από αυτά).
        self.calib = None
        if s.get("calib_angle", 0.0) or s.get("calib_pos", 0.0):
            import json, os
            from camera_calibration import calibration_errors
            geometry_path = os.path.join(os.path.dirname(os.path.abspath(lanes_path)), "camera_front_geometry.json")
            with open(geometry_path) as f:
                geometry = json.load(f)
            self.calib = calibration_errors(seed, s["calib_angle"], s["calib_pos"])["front"]
            self.calib_height, self.calib_forward = geometry["height"], geometry["forward"]

    def _calib_shift(self, signed_offset, angle_deg):
        """(Δ πλάγιας θέσης m, Δ γωνίας μοίρες) λόγω βαθμονόμησης· (0, 0) χωρίς λάθος βαθμονόμησης."""
        if self.calib is None:
            return 0.0, 0.0
        from camera_calibration import lane_shift
        return lane_shift(signed_offset, angle_deg, self.calib, self.calib_height, self.calib_forward)

    @staticmethod
    def _line_type(kind, points):
        """ΜΟΝΟ για τα CSV πριν τις 11 Νοε 2026 (χωρίς left_type / right_type).
        Είδος γραμμής από το CSV του ανιχνευτή: kind 2 = διπλή· kind 1 = μία γραμμή, συνεχής ή διακεκομμένη
        ανάλογα με το πόσα σημεία της είδε· αλλιώς None («δεν ξέρω»)."""
        if kind == 2:
            return LINE_DOUBLE
        if kind == 1 and points >= SOLID_MIN_POINTS:
            return LINE_SOLID
        if kind == 1 and points <= BROKEN_MAX_POINTS:
            return LINE_BROKEN
        return None

    def measure_type_and_angle(self, x, y, yaw, frame=None):
        """Είδος των δύο γραμμών και γωνία της λωρίδας από τον ανιχνευτή, στο frame (ή στο διπλανό). x, y, yaw ΔΕΝ
        χρησιμοποιούνται. Στη γωνία προστίθεται λάθος Ν(0, camera_angle_noise) ανά πλευρά· με δύο πλευρές, ο μέσος όρος τους.
        Επιστρέφει (είδος αριστερά, είδος δεξιά, γωνία σε μοίρες ή None), όπως η FakeLaneCamera."""
        noise = self.rng_extra.normal(0, self.s["angle_noise"], 2)     # τραβιούνται πάντα, για να μένει ίδια η σειρά
        found = next((self.extra_by_frame[f] for f in (frame, frame + 1, frame - 1) if f in self.extra_by_frame), None)
        if found is None:
            return None, None, None
        left_type, right_type, left_angle, right_angle = found
        # Λάθος είδους γραμμής (camera_type_flip, 6 Δεκ 2026): συνεχής ↔ διακεκομμένη. Πηγές: ELAS (Berriel et al.,
        # arXiv 1806.05984, σ. 10–11: 93,1% σωστά) και LVLane (arXiv 2307.06853, Table II) → ~7% λάθος.
        flip = self.rng_seg.random(2) < self.s.get("type_flip", 0.0)
        swap = {LINE_SOLID: LINE_BROKEN, LINE_BROKEN: LINE_SOLID}
        left_type = swap.get(left_type, left_type) if flip[0] else left_type
        right_type = swap.get(right_type, right_type) if flip[1] else right_type
        # βαθμονόμηση: η γωνία κάθε γραμμής αλλάζει (η πλάγια θέση από το measure· εδώ αρκεί η γωνία)
        dist = self.by_frame.get(frame) or self.by_frame.get(frame + 1) or self.by_frame.get(frame - 1) or (None, None)
        if left_angle is not None:
            left_angle += self._calib_shift(-(dist[0] if dist[0] is not None else 1.75), left_angle)[1]
        if right_angle is not None:
            right_angle += self._calib_shift(dist[1] if dist[1] is not None else 1.75, right_angle)[1]
        angles = [a + n for a, n in ((left_angle, noise[0]), (right_angle, noise[1])) if a is not None]
        return left_type, right_type, (float(np.mean(angles)) if angles else None)

    def measure(self, x, y, yaw, frame=None):
        """Μία εικόνα: η μέτρηση του ανιχνευτή στο frame (ή στο διπλανό: η κάμερα βγάζει εικόνα κάθε 2ο βήμα).
        x, y, yaw ΔΕΝ χρησιμοποιούνται (ο ανιχνευτής δεν ξέρει την αλήθεια). Επιστρέφει (αριστερά ή None, δεξιά ή None)."""
        found = None
        for f in (frame, frame + 1, frame - 1):
            if f in self.by_frame:
                found = self.by_frame[f]
                break
        noise_left, noise_right = self.rng.normal(0, self.noise_sigma, 2)
        lost_left, lost_right = self.rng.random(2) < self.extra_loss
        if found is None:
            return None, None
        left, right = found
        if self.calib is not None:              # βαθμονόμηση: η πλάγια απόσταση κάθε γραμμής αλλάζει λίγο
            extra = next((self.extra_by_frame[f] for f in (frame, frame + 1, frame - 1) if f in self.extra_by_frame),
                         (None, None, None, None))
            if left is not None:
                left -= self._calib_shift(-left, extra[2] or 0.0)[0]
            if right is not None:
                right += self._calib_shift(right, extra[3] or 0.0)[0]
        measured_left = None if (left is None or lost_left) else left + self.offset_left + noise_left
        measured_right = None if (right is None or lost_right) else right + self.offset_right + noise_right
        # Λάθη αναγνώρισης (6 Δεκ 2026): χαμένη γραμμή (camera_seg_miss) και λάθος γραμμή (camera_false_line: ο
        # ανιχνευτής πιάνει την επόμενη γραμμή προς τα έξω, μία λωρίδα πιο μακριά, 3,5 m). Πηγές: CLRNet / LaneATT
        # (TuSimple FN ~2–3%, FP ~2–4%) έως CULane (recall ~75%, precision ~87%). Τραβιούνται πάντα 4 αριθμοί.
        u = self.rng_seg.random(4)
        miss, false = self.s.get("seg_miss", 0.0), self.s.get("false_line", 0.0)
        if measured_left is not None:
            measured_left = None if u[0] < miss else measured_left + (LANE_WIDTH if u[2] < false else 0.0)
        if measured_right is not None:
            measured_right = None if u[1] < miss else measured_right + (LANE_WIDTH if u[3] < false else 0.0)
        return measured_left, measured_right


if __name__ == "__main__":
    import os

    drive = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drives", "drive_2026-10-30_20-45-55.csv")
    data = np.genfromtxt(drive, delimiter=",", names=True)
    rows = range(0, len(data), 2)          # 10 εικόνες το δευτερόλεπτο = κάθε 2η γραμμή της καταγραφής (20 Hz)

    for extra_loss in [0.0, 0.5]:
        camera = FakeLaneCamera(seed=0, extra_loss=extra_loss)
        errors_left, errors_right, seen_left, seen_right = [], [], [], []
        for i in rows:
            x, y, yaw = data["gt_x"][i], data["gt_y"][i], np.radians(data["gt_yaw"][i])
            true_left, true_right, _, _ = expected_line_distances(x, y, yaw)
            m_left, m_right = camera.measure(x, y, yaw)
            seen_left.append(m_left is not None)
            seen_right.append(m_right is not None)
            if m_left is not None:
                errors_left.append(m_left - true_left)
            if m_right is not None:
                errors_right.append(m_right - true_right)
        errors_left, errors_right = np.array(errors_left), np.array(errors_right)
        print(f"\nεπιπλέον απώλειες {100 * extra_loss:.0f}% ({len(rows)} εικόνες):")
        print(f"  σταθερό λάθος που διαλέχτηκε: αριστερά {100 * camera.offset_left:+.1f} cm, "
              f"δεξιά {100 * camera.offset_right:+.1f} cm")
        print(f"  είδε γραμμή: αριστερά {100 * np.mean(seen_left):.0f}%, δεξιά {100 * np.mean(seen_right):.0f}% των εικόνων")
        print(f"  λάθος (μέτρηση − αλήθεια): αριστερά μέσο {100 * errors_left.mean():+.1f} cm, "
              f"τυπ. απόκλιση {100 * errors_left.std():.1f} cm· δεξιά μέσο {100 * errors_right.mean():+.1f} cm, "
              f"τυπ. απόκλιση {100 * errors_right.std():.1f} cm")
