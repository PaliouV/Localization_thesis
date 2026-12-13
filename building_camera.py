"""
Η κάμερα βάθους κτηρίων του «κόσμου» (4 Δεκ 2026): τι θα μετρούσε η κάμερα, με λάθη. Το φίλτρο δεν ξέρει αυτά τα λάθη.

Μέτρηση (βλ. building_map.py): οι 4 κάμερες του αυτοκινήτου, ακτίνες ανά ray_step μοίρες· για κάθε ακτίνα, η οριζόντια
απόσταση ως το πρώτο κτήριο, ή «τίποτα» (NaN) αν δεν υπάρχει κτήριο ως max_range m.

Ψεύτικη κάμερα (όπως η ψεύτικη κάμερα λωρίδων): μετράει στον χάρτη κτηρίων από την ΑΛΗΘΙΝΗ θέση, και προσθέτει:
  - λάθος απόστασης: τυχαίο σε κάθε ακτίνα, με τυπικό μέγεθος range_noise × απόσταση
  - χαμένες ακτίνες: με πιθανότητα miss η ακτίνα δεν βλέπει το κτήριο (δέντρο ή αυτοκίνητο μπροστά του, λάθος της
    σημασιολογικής κάμερας)
Το range_noise έχει πηγή (μονή κάμερα με νευρωνικό, BTS· βλ. config.yaml). Το miss είναι όσο μέτρησε ο αληθινός
ανιχνευτής (6–7%). Από 6 Δεκ 2026 η ψεύτικη κάμερα μένει μόνο για σύγκριση με τον αληθινό ανιχνευτή.
Είναι αισιόδοξη: μετράει στον ίδιο χάρτη που χρησιμοποιεί και το φίλτρο, και τα εμπόδια είναι τυχαία ανά ακτίνα (στην
πραγματικότητα ένα δέντρο κρύβει πολλές διπλανές ακτίνες μαζί). Λέει αν τα κτήρια αξίζουν, όχι πόσο καλά θα πάνε.
Αργότερα: η αληθινή, από τις εικόνες της κάμερας βάθους και της σημασιολογικής (καταγραφές στο εργαστήριο).
"""

import numpy as np

from building_map import camera_rays


class FakeBuildingCamera:
    def __init__(self, seed, range_noise, miss, max_range, ray_step):
        # [seed, 6]: δική της σειρά τυχαίων αριθμών (το GPS έχει σκέτο seed, οι τροχοί [seed, 4], η κάμερα λωρίδων [seed, 2])
        self.rng = np.random.default_rng([seed, 6])
        self.range_noise = range_noise
        self.miss = miss
        self.max_range = max_range
        self.ray_step = ray_step

    def measure(self, x, y, yaw):
        """Η μέτρηση στην αληθινή θέση (x, y) με κατεύθυνση yaw (rad): πίνακας με μία απόσταση ανά ακτίνα (m) ή NaN."""
        true = camera_rays(x, y, yaw, self.ray_step, self.max_range)[0]
        noise = self.rng.normal(0, 1, len(true))             # τραβιούνται πάντα όλα, για να μένει ίδια η σειρά
        lost = self.rng.random(len(true)) < self.miss
        measured = true + noise * self.range_noise * np.nan_to_num(true)
        measured[lost | (measured > self.max_range)] = np.nan
        return np.maximum(measured, 0.0)


class DetectorBuildingCamera:
    """Η κάμερα κτηρίων από τον ΠΡΑΓΜΑΤΙΚΟ ανιχνευτή (building_detector.py, στο εργαστήριο, από τις εικόνες βάθους +
    semantic), 4 Δεκ 2026. Διαβάζει το drives/<καταγραφή>_buildings.csv: για κάθε στιγμή με εικόνα βάθους (frame), μία
    απόσταση ανά ακτίνα, με την ίδια σειρά ακτίνων με το building_map.camera_rays (ελεγμένο με building_detector_check.py).
    Πάνω από max_range → «τίποτα», όπως στον χάρτη.
    Το βάθος του CARLA δεν έχει θόρυβο, οπότε εδώ, όπως και στην κάμερα λωρίδων από τον ανιχνευτή, προστίθεται το ΙΔΙΟ
    λάθος απόστασης με την ψεύτικη κάμερα (range_noise × απόσταση· πηγή στο config.yaml). Χαμένες ακτίνες ΔΕΝ
    προστίθενται: τις έχει ήδη ο ανιχνευτής (κτήρια κρυμμένα πίσω από δέντρα, κολόνες κ.λπ.)."""

    def __init__(self, drive_csv_path, seed, range_noise, max_range, ray_step, seg_miss=0.0, seg_false=0.0,
                 outlier=0.0, calib_angle=0.0, calib_pos=0.0):
        from building_map import CAMERAS, bearings
        path = drive_csv_path[:-len(".csv")] + "_buildings.csv"
        with open(path) as f:
            header = f.readline().strip().split(",")
        n = len(CAMERAS) * len(bearings(ray_step))
        expected = [f"{cam}_{k:02d}" for cam in CAMERAS for k in range(len(bearings(ray_step)))]
        if header[1:1 + n] != expected:
            raise SystemExit(f"Οι ακτίνες του {path} δεν είναι αυτές του χάρτη με building_ray_step {ray_step}.")
        data = np.genfromtxt(path, delimiter=",", skip_header=1)
        ranges = data[:, 1:1 + n]
        ranges[ranges > max_range] = np.nan
        self.by_frame = {int(f): r for f, r in zip(data[:, 0], ranges)}
        self.rng = np.random.default_rng([seed, 6])           # ίδια «ζάρια» με την ψεύτικη
        self.range_noise = range_noise
        self.max_range = max_range
        self.rng_seg = np.random.default_rng([seed, 8])       # λάθη αναγνώρισης: δικά τους «ζάρια»
        self.seg_miss, self.seg_false = seg_miss, seg_false
        # Μεγάλα λάθη βάθους (9 Δεκ 2026): δικά τους «ζάρια» ([seed, 10]), ώστε με 0 να μένουν ίδια όλα τα άλλα.
        self.outlier = outlier
        self.rng_out = np.random.default_rng([seed, 10])
        # Λάθος βαθμονόμησης των 4 καμερών (camera_calibration.py): σταθερό σε όλη τη διαδρομή· με 0 και 0 τίποτα.
        self.calib = None
        if calib_angle or calib_pos:
            from camera_calibration import calibration_errors
            self.calib = calibration_errors(seed, calib_angle, calib_pos)
            self.bearings = bearings(ray_step)
            self.cam_yaws = [CAMERAS[name][2] for name in CAMERAS]

    def measure(self, x, y, yaw, frame=None):
        """Η μέτρηση της στιγμής frame, ή None αν εκείνη τη στιγμή δεν σώθηκε εικόνα βάθους (σώζεται 1 τη στιγμή).
        x, y, yaw ΔΕΝ χρησιμοποιούνται (είναι εδώ για να μοιάζει με την ψεύτικη)."""
        true = self.by_frame.get(frame)
        if true is None:
            return None
        if self.calib is not None:
            from camera_calibration import shift_building_rays
            true = shift_building_rays(true, self.calib, self.bearings, self.cam_yaws)
        noise = self.rng.normal(0, 1, len(true))
        measured = true + noise * self.range_noise * np.nan_to_num(true)
        # Μεγάλα λάθη βάθους (9 Δεκ 2026): με πιθανότητα outlier η ακτίνα έχει λάθος πάνω από 20–25%, μισές φορές
        # προς τα πάνω (× 1,25–1,6), μισές προς τα κάτω (× 0,6–0,8). Πηγή: BTS (arXiv 1907.10326, Table 2, KITTI
        # 0–50 m): δ1 = 0,964 → 3,6% των pixels έχουν λόγο μέτρησης / αλήθειας έξω από το 1/1,25–1,25, ενώ το κανονικό
        # λάθος 7% δίνει ~0,3%. Και: τα μεγάλα λάθη μαζεύονται στις άκρες των αντικειμένων (Ramamonjisoa, arXiv
        # 2002.12730, Fig. 2). ⚠️ Το μέγεθος (1,25–1,6 / 0,6–0,8) και το μισό-μισό είναι δική μας επιλογή.
        u = self.rng_out.random((3, len(true)))             # τραβιούνται πάντα
        factor = np.where(u[1] < 0.5, 1.25 + 0.35 * u[2], 0.6 + 0.2 * u[2])
        measured = np.where(u[0] < self.outlier, np.nan_to_num(true) * factor, measured)
        measured[~np.isfinite(true)] = np.nan
        # Λάθη αναγνώρισης (6 Δεκ 2026): το νευρωνικό που ξεχωρίζει τα κτήρια κάνει λάθη, η semantic του CARLA όχι.
        #   seg_miss: η ακτίνα χάνει το κτήριο → «τίποτα»·
        #   seg_false: η ακτίνα βλέπει «κτήριο» που δεν είναι (τοίχος, φράχτης, δέντρο, όχημα): πιο κοντά από το
        #   αληθινό, σε τυχαία απόσταση από 2 m ως το αληθινό κτήριο (ή ως max_range αν δεν υπάρχει).
        # Πηγή του μεγέθους: building IoU 92,7 (DeepLabv3+, Cityscapes val, GSCNN arXiv 1907.05740 Table 1) → FP + FN
        # ≈ 1/0,927 − 1 ≈ 8% των σωστών· ⚠️ το μοίρασμα μισό-μισό είναι παραδοχή. Πιο αδύναμο μοντέλο: IoU 70,85
        # (DeepLabV3, CARLA2Real arXiv 2410.18238 Table 5) → ~41%, ~20% το καθένα.
        u = self.rng_seg.random((3, len(true)))             # τραβιούνται πάντα
        far = np.where(np.isfinite(measured), measured, self.max_range)
        false = u[1] < self.seg_false
        measured = np.where(false, 2.0 + u[2] * np.maximum(far - 2.0, 0.0), measured)
        measured[(u[0] < self.seg_miss) & ~false] = np.nan
        measured[measured > self.max_range] = np.nan
        return np.maximum(measured, 0.0)
