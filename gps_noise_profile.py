"""
Μοντέλο θορύβου GPS από το profiling του UrbanNav (branch gps-noise-profile, 29 Νοε 2026). ΠΡΟΣ ΔΟΚΙΜΗ.

Η ιδέα (του Βάιου): το λάθος να είναι τυχαίο, αλλά με τιμές από το ίδιο σύνολο με το λάθος της πραγματικότητας.

  1. Ζώνες από τα ΚΤΗΡΙΑ του χάρτη, όχι ορθογώνια με το χέρι: κάλυψη = % κατευθύνσεων όπου τα κτήρια κρύβουν τον
     ουρανό πάνω από 15° (town10/town10_canyon.npz, το πλησιέστερο σημείο δρόμου). Τρεις ζώνες: <80%, 80–90%, >90%.
  2. Για κάθε ζώνη, η ΛΙΣΤΑ με τα πραγματικά λάθη (μέγεθος, m) του UrbanNav στα δευτερόλεπτα με την ίδια κάλυψη
     (gnss_sim/urbannav/profile_seconds.csv, από το gnss_sim/urbannav_profile.py). Αυτή είναι η «μορφή» του λάθους.
  3. «Κατάταξη»: ένας αριθμός u (0–1) λέει σε ποια θέση της ταξινομημένης λίστας είμαστε (π.χ. 0,7 = στο 70%).
     Λάθος = η τιμή της λίστας της τωρινής ζώνης σε αυτή τη θέση. Όταν αλλάζει ζώνη, το u μένει ίδιο και αλλάζει
     μόνο η λίστα → ομαλή μετάβαση.
  4. Το u αλλάζει ΣΙΓΑ ΣΙΓΑ: βγαίνει από ένα αργό τυχαίο διάνυσμα z = (z1, z2) (δύο Gauss–Markov στη σειρά, βλ.
     TAU). Το μέγεθος |z|
     δίνει το u (u = 1 − exp(−|z|²/2), άρα u ομοιόμορφο στο 0–1) και η κατεύθυνση του z δίνει την κατεύθυνση του
     λάθους (στον χάρτη, όχι ως προς τον δρόμο: στα δεδομένα του F9P κατά μήκος / εγκάρσια είναι σχεδόν ίδια,
     μέσο κατά μήκος −1,1 m).

Σενάρια: "normal" = κάθε ζώνη παίρνει τη λίστα της ίδιας κάλυψης.
         "harder" = «ένα σκαλοπάτι πάνω»: <80% → λίστα 80–90%, 80–90% → λίστα >90%, >90% → λίστα >95%.

Γέφυρα: όπως στο gps_noise_v2.py (ζώνη NO_SIGNAL → καμία θέση, και 1–5 s μετά). Θα το ξαναδούμε.

ΜΟΝΟ F9P προς το παρόν. Ο M8T θέλει απόφαση: στα δεδομένα το λάθος του είναι κυρίως «πίσω από το αυτοκίνητο»
(κατά μήκος μέσο −49 m), δηλαδή το «μένει πίσω» είναι ήδη μέσα στη λίστα (κίνδυνος να μετρηθεί δύο φορές).

Ίδια χρήση με το gps_noise_v2.GpsNoise:
    noise = ProfileGpsNoise("f9p", seed=1, scenario="normal")
    fix = noise.step(x, y, yaw_deg, speed)   # (x_gps, y_gps) ή None
"""

import csv
import math
import os

import numpy as np
from scipy.spatial import cKDTree

from gps_noise_v2 import REACQUIRE, ZONES, zone_level

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE_CSV = os.path.join(HERE, "gnss_sim", "urbannav", "profile_seconds.csv")
CANYON_NPZ = os.path.join(HERE, "town10", "town10_canyon.npz")

ZONE_EDGES = [0.8, 0.9]           # όρια κάλυψης: <80%, 80–90%, >90%
HARDEST = 0.95                    # «σκαλοπάτι πάνω» από το >90%: η λίστα του >95%

# Πόσο αργά αλλάζει το λάθος. Δεδομένα F9P (29 Νοε), συσχέτιση του λάθους (ανατολή) με τον εαυτό του μετά από
#   1 s: 0,997   10 s: 0,91   30 s: 0,68   60 s: 0,36
# Ένα απλό Gauss–Markov δεν τα πιάνει όλα μαζί (με tau 95 s: 0,99 / 0,90 / 0,73 / 0,53): είναι πιο «νευρικό» από
# δευτερόλεπτο σε δευτερόλεπτο και θυμάται περισσότερο στο λεπτό. Δύο Gauss–Markov στη σειρά (το δεύτερο εξομαλύνει
# το πρώτο), με T = 26 s το καθένα, δίνουν (1 + t/T)·exp(−t/T) = 0,999 / 0,94 / 0,68 / 0,33: κοντά στα δεδομένα.
TAU = {"f9p": 26.0}

# Αλλαγή ζώνης (29 Νοε): ο χάρτης κάλυψης «τρεμοπαίζει» (αλλαγή ζώνης ~κάθε 12 s στις καταγραφές) και με απότομη
# αλλαγή λίστας το λάθος πηδούσε (μέσο 0,6 m, έως 5 m στο «σκαλοπάτι πάνω»), κάτι που ο πραγματικός F9P δεν κάνει.
# Γι' αυτό κάθε λίστα έχει ένα «βάρος» που πηγαίνει σιγά σιγά (σταθερά χρόνου ZONE_SMOOTH) στο 1 για την τωρινή ζώνη
# και στο 0 για τις άλλες. Λάθος = Σ βάρος · (τιμή της λίστας στη θέση u).
ZONE_SMOOTH = 5.0                 # s. ΠΑΡΑΔΟΧΗ (δική μας επιλογή)
RECEIVER_NAME = {"f9p": "F9P", "m8t": "M8T"}


def read_lists(receiver):
    """Οι ταξινομημένες λίστες λάθους (m) ανά κομμάτι κάλυψης, από το profile_seconds.csv."""
    cover, error = [], []
    with open(PROFILE_CSV) as f:
        for row in csv.DictReader(f):
            if row["receiver"] == RECEIVER_NAME[receiver]:
                cover.append(float(row["cover"]))
                error.append(math.hypot(float(row["err_east"]), float(row["err_north"])))
    cover, error = np.array(cover), np.array(error)
    edges = [0.0] + ZONE_EDGES + [1.01]
    lists = [np.sort(error[(cover >= lo) & (cover < hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
    lists.append(np.sort(error[cover >= HARDEST]))
    return lists                   # [<80%, 80–90%, >90%, >95%]


class TownCover:
    """Κάλυψη σε κάθε σημείο του Town10 (πλησιέστερο σημείο δρόμου του town10_canyon.npz, ανά 3 m)."""

    def __init__(self):
        t = np.load(CANYON_NPZ)
        self.tree = cKDTree(np.c_[t["x"], t["y"]])
        self.blocked = t["blocked"]

    def zone(self, x, y):
        """0 = <80%, 1 = 80–90%, 2 = >90%."""
        return int(np.searchsorted(ZONE_EDGES, self.blocked[self.tree.query([x, y])[1]], side="right"))


class ProfileGpsNoise:
    def __init__(self, receiver, seed=None, scenario="normal", zones=ZONES, dt=1.0):
        if receiver not in TAU:
            raise ValueError(f"Το ProfileGpsNoise έχει μόνο {list(TAU)} προς το παρόν (ο M8T θέλει απόφαση)")
        if scenario not in ("normal", "harder"):
            raise ValueError("scenario: normal ή harder")
        self.lists = read_lists(receiver)
        self.shift = 1 if scenario == "harder" else 0
        self.cover = TownCover()
        self.zones = zones         # μόνο για τη γέφυρα (NO_SIGNAL)
        self.dt = dt
        self.alpha = math.exp(-dt / TAU[receiver])
        self.rng = np.random.default_rng(seed)
        a = self.alpha
        self.scale = (1 + a) / math.sqrt(1 + a * a)   # ώστε το z να έχει διασπορά 1 (δύο στάδια: (1+a²)/(1+a)²)
        self.v = self.rng.standard_normal(2)          # πρώτο στάδιο
        self.w = self.v.copy()                        # δεύτερο στάδιο (εξομαλυμένο)
        for _ in range(int(20 * TAU[receiver] / dt)): # «ζέσταμα»: συνηθισμένη τιμή από την πρώτη μέτρηση
            self._advance()
        self.no_fix_left = 0.0
        self.last_zone = None      # για έλεγχο / εκτύπωση
        self.weights = None        # βάρος κάθε λίστας (αλλαγή ζώνης σιγά σιγά)
        self.blend = 1 - math.exp(-dt / ZONE_SMOOTH)

    def _advance(self):
        a = self.alpha
        self.v = a * self.v + math.sqrt(1 - a * a) * self.rng.standard_normal(2)
        self.w = a * self.w + (1 - a) * self.v
        self.z = self.scale * self.w

    def step(self, x, y, yaw_deg, speed):
        """Ένα δείγμα GPS. Επιστρέφει (x_gps, y_gps) ή None (γέφυρα). yaw_deg, speed: δεν χρειάζονται εδώ."""
        # Το αργό διάνυσμα αλλάζει σε κάθε δείγμα, και κάτω από τη γέφυρα (ο χρόνος περνάει)
        self._advance()

        if zone_level(x, y, self.zones) == "NO_SIGNAL":
            self.no_fix_left = self.rng.uniform(*REACQUIRE)
            return None
        if self.no_fix_left > 0:
            self.no_fix_left -= self.dt
            return None

        zone = self.cover.zone(x, y)
        self.last_zone = zone
        target = np.zeros(len(self.lists))
        target[zone + self.shift] = 1.0
        if self.weights is None:                           # πρώτη μέτρηση: κατευθείαν στην τωρινή ζώνη
            self.weights = target
        else:
            self.weights = self.weights + self.blend * (target - self.weights)
        r = math.hypot(*self.z)
        u = 1.0 - math.exp(-r * r / 2)                     # θέση στη σειρά (0–1)
        size = sum(w * float(np.quantile(values, u))       # η τιμή κάθε λίστας σε αυτή τη θέση, με το βάρος της
                   for w, values in zip(self.weights, self.lists))
        direction = self.z / r if r > 0 else np.array([1.0, 0.0])
        return x + size * direction[0], y + size * direction[1]
