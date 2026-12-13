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

F9P: τα παραπάνω. M8T (3 Δεκ): «δέκτης με αδράνεια» + κενά + επαναφορές, με πίνακες από τα δεδομένα, βλ. παρακάτω
(στο M8T τα σενάρια αλλάζουν τους πίνακες κενών / επαναφορών ανά ζώνη με τον ίδιο τρόπο).

Ίδια χρήση με το gps_noise_v2.GpsNoise:
    noise = ProfileGpsNoise("f9p", seed=1, scenario="normal")
    fix = noise.step(x, y, yaw_deg, speed)   # (x_gps, y_gps) ή None
"""

import csv
import math
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

from gps_noise_v2 import REACQUIRE, ZONES, zone_level
import town

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE_CSV = os.path.join(HERE, "gnss_sim", "urbannav", "profile_seconds.csv")
CANYON_NPZ = town.path("canyon.npz")   # town10/town10_canyon.npz, ή της πόλης του --town (town.py, 13 Δεκ 2026)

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
RECEIVER_STREAMS = {"m8t": ["ublox.m8t.GC", "ublox.m8t.GEJ"]}   # όπως στο gnss_sim/urbannav_profile.py
MOVING, STOPPED = 2.0, 0.5        # m/s, όπως στο profiling και στο gps_noise_v2.py

# ── M8T (2–3 Δεκ 2026): «δέκτης με αδράνεια» ─────────────────────────────────────────────────────────────────────
# Τι δείχνουν τα δεδομένα (UrbanNav, M8T GC + GEJ, 3 διαδρομές, θέση του δέκτη ανά δευτερόλεπτο, read_m8t):
#  1. Πόσο μετακινείται η θέση του δέκτη σε 1 s («ταχύτητα του δέκτη») εξηγείται κυρίως από τη ΔΙΚΗ ΤΟΥ ταχύτητα 1 s πριν:
#         v_δέκτη(t) = a · v_δέκτη(t−1) + b · v_αυτοκινήτου(t) + θόρυβος (2D, λευκός)
#     όλα μαζί: a 0,83, b 0,07, R² 0,83 (μόνο «ένα μέρος της ταχύτητας του αυτοκινήτου», το παλιό «κράτημα»: R² 0,31).
#     ΚΑΜΙΑ έλξη προς τη σωστή θέση (μετρημένη ≈ 0 σε κάθε μέγεθος λάθους): διορθώνεται μόνο με «επαναφορές» (3).
#     Τα a, b, θόρυβος εξαρτώνται από το πόσο μακριά είναι και από την ταχύτητα (πίνακας από τα δεδομένα), π.χ. σε κίνηση:
#         κοντά (< 10 m):    ακολουθεί με ~85% της ταχύτητας του αυτοκινήτου      (b/(1−a))
#         μακριά (> 100 m):  σχεδόν «παγωμένος», ~14%
#     Άρα όταν χαθεί, μένει χαμένος, και όταν είναι σωστός, μένει σωστός (όπως στα δεδομένα: πολλά πολύ μικρά ΚΑΙ πολλά
#     πολύ μεγάλα λάθη). Σε στάση συνεχίζει λίγο και «τρέμει» (δεδομένα: αλλαγή ανά s σε στάση, διάμεσο 0,85 m).
#  2. Κενά: δευτερόλεπτα χωρίς θέση (129 κενά σε 9030 δευτερόλεπτα, συνήθως 1 s, έως 66 s)· πιο συχνά όταν είναι μακριά
#     και στα ανοιχτά (π.χ. > 100 m: ανοιχτό 5,2%/s, κλειστό 1,4%/s).
#  3. «Επαναφορά» (|Δλάθος| > 25 m σε ≤ 3 s και το λάθος πέφτει κάτω από το μισό) σχεδόν ΜΟΝΟ μετά από κενό: σε κανονικό
#     δευτερόλεπτο 0–3,5%, μετά από κενό όταν είναι > 100 m μακριά: ανοιχτό 8/9, κλειστό 15/29. Μετά: λάθος από τη λίστα
#     των επαναφορών (κατά μήκος / εγκάρσια, διάμεσο |λάθος| ~10 m). Άλλα μεγάλα πηδήματα (όχι επαναφορές): μόλις 3.
# Το μοντέλο κάνει ακριβώς αυτά, με πίνακες ανά ζώνη (κενά, επαναφορές) και ανά απόσταση × ταχύτητα (a, b, θόρυβος),
# που υπολογίζονται από τα δεδομένα κάθε φορά που φορτώνει (read_m8t).
#
# Ταχύτητα (3 Δεκ, «universal»: να δουλεύει όπως κι αν πηγαίνει το αυτοκίνητο, όρια ΜΟΝΟ από τα δεδομένα): ο θόρυβος
# μεγαλώνει με την ταχύτητα (όλα μαζί: 0,48 m σε στάση, ~0,7 στα 0,3–3 m/s, ~0,84 στα 3–5, 0,9–1,4 στα 5–12 m/s).
# Σε κίνηση τα δείγματα κόβονται σε M8T_SPEED_PIECES κομμάτια με ΙΣΑ δεδομένα (2 → όριο η διάμεσος, 4,4 m/s) και οι
# τιμές ενώνονται με ευθεία ανάμεσα στα κέντρα των κομματιών (~2 και ~6,5 m/s)· έξω από αυτά μένουν ίδιες (καμία
# προέκταση: τα δεδομένα φτάνουν τα 11,5 m/s = 41 km/h). Πόσα κομμάτια: έλεγχος «άφησε μία διαδρομή έξω» (φτιάχνεται
# από τις 2, προβλέπει το επόμενο βήμα του δέκτη στην 3η, log-likelihood ανά δείγμα): 2 κομμάτια ομαλά −2,484
# (καλύτερο), 1 κομμάτι −2,497, ο παλιός πίνακας (όριο 3 m/s) −2,495, 3 κομμάτια −2,495, 4–6 κομμάτια −2,53 έως −2,62
# (μαθαίνουν θόρυβο). Κενά και επαναφορές ΔΕΝ δείχνουν σταθερή εξάρτηση από την ταχύτητα αφού ληφθούν υπόψη ζώνη και
# απόσταση (κενά παρατηρημένα / αναμενόμενα: 0,82 / 1,01 / 0,74 / 1,45 στα 0–0,3 / 0,3–3 / 3–6 / 6–12 m/s), οπότε
# μένουν ανά ζώνη × απόσταση.
#
# Ρύθμιση με 2 «κουμπιά»: το μοντέλο «οδηγεί» τις ΙΔΙΕΣ διαδρομές του Hong Kong (ίδιες στροφές, σταματήματα, ταχύτητες,
# κάλυψη ανά δευτερόλεπτο) και συγκρίνεται με τον πραγματικό M8T στα ίδια δευτερόλεπτα: 17 μετρήσεις όλα μαζί (λάθος σε
# κίνηση διάμεσο / 95% και σε στάση ανά ζώνη, «πόσο πίσω» ανά ζώνη, αλλαγή ανά s, συσχέτιση 10/30/60 s) ΚΑΙ 16 ανά
# ταχύτητα (τρίτα των πραγματικών δευτερολέπτων σε κίνηση: 2–4,4 / 4,4–6,6 / > 6,6 m/s· λάθος διάμεσο / 95%, «πόσο
# πίσω», αλλαγή ανά s διάμεσο / 95%, και αλλαγή ανά s σε στάση). Πλέγμα 12 seeds, τα καλύτερα ξανά με 30 seeds:
# b ×1,2 και θόρυβος ×1,0 (ο θόρυβος ×1,1 του παλιού πίνακα δεν χρειάζεται πια).
# Τρέμουλο της θέσης (δεν συσσωρεύεται): 0,3 m, από τη συσχέτιση των υπολοίπων (−0,09 σε 1 s).
# Τελικός έλεγχος (30 seeds): πόσες πραγματικές μετρήσεις πέφτουν μέσα στο εύρος 10–90% των seeds
#                                  νέο (κομμάτια ταχύτητας)   παλιό (ένας πίνακας > 3 m/s, θόρυβος ×1,1)
#   Hong Kong, όλα μαζί            15 / 18                    16 / 18
#   Hong Kong, ανά ταχύτητα        13 / 19                    10 / 19
#   διαδρομή που ΔΕΝ είδε          44 / 106                   43 / 106   (φτιαγμένο από τις άλλες 2, κάθε μία με τη σειρά)
#   |λάθος| p10/25/50/75/90/95: νέο 8/19/47/105/194/258, παλιό 9/20/49/114/211/281, δεδομένα 7/18/48/134/238/288 m.
# Τι διορθώθηκε: στα αργά (2–4,4 m/s) η αλλαγή ανά s ήταν πολύ μεγάλη (2,73 m, δεδομένα 2,41)· τώρα 2,47.
# Τι μένει: στα γρήγορα (> 6,6 m/s) λιγότερο πίσω (39 m, δεδομένα 53) και πιο ομαλό (5,5 / 6,4 m)· σε στάση «τρέμει»
# περισσότερο (1,16 / 0,85 m)· και κυρίως ο πραγματικός M8T διαφέρει πολύ από διαδρομή σε διαδρομή (φτιαγμένο από τις
# άλλες δύο, στο harsh δίνει 2–3 φορές μικρότερα λάθη, στο deep μεγαλύτερα): είναι ένας «μέσος» M8T των 3 διαδρομών.
# Town10 (19 οδηγήσεις × 30 seeds): normal 23 / 30 μετρήσεις μέσα στα όρια των 6 πραγματικών καταγραφών (όσα βγαίνουν
# έξω, όλα προς το πιο εύκολο: το Town10 είναι πιο ανοιχτό και πιο αργό), harder 30 / 30· μέγιστο λάθος 408 / 525 m
# (πραγματικός έως 539 m).
# Ιστορικό (2 Δεκ): «λίστες + αργή αλλαγή» και «σέρνεται / προλαβαίνει» (πριόνι) δεν έπιαναν μαζί μέγεθος, «πόσο πίσω»
# ανά ταχύτητα και μνήμη (π.χ. πριόνι: πίσω σε 2–4 m/s 33 m, δεδομένα 14 m).
M8T_JUMP = 25.0                   # m: «μεγάλο πήδημα» σε 1 s (εκτός από την εκτίμηση των a, b)
M8T_STOPPED = 0.3                 # m/s: κάτω από αυτό το αυτοκίνητο στέκεται (για τα a, b, θόρυβο)
M8T_SPEED_PIECES = 2              # σε κίνηση: κομμάτια ταχύτητας με ΙΣΑ δεδομένα, όρια από τα δεδομένα (βλ. παραπάνω)
M8T_ERR_EDGES = [10.0, 30.0, 100.0]   # m: πόσο μακριά (για τα a, b, θόρυβο)
M8T_RESET_EDGES = [30.0, 100.0]   # m: πόσο μακριά (για κενά και επαναφορές, ανά ζώνη)
M8T_MAX_MISSING = 3               # s: επαναφορά «μετά από κενό» μετριέται για κενά έως 3 s
M8T_B_SCALE = 1.2                 # ρύθμιση (βλ. παραπάνω)
M8T_SIGMA_SCALE = 1.0             # ρύθμιση (βλ. παραπάνω): με τα κομμάτια ταχύτητας δεν χρειάζεται πια (ήταν ×1,1)
M8T_JITTER = 0.3                  # m, τρέμουλο της θέσης ανά άξονα (βλ. παραπάνω)


def zone_lists(cover, value):
    """Ταξινομημένες λίστες ανά κομμάτι κάλυψης: [<80%, 80–90%, >90%, >95%]."""
    cover, value = np.asarray(cover), np.asarray(value)
    edges = [0.0] + ZONE_EDGES + [1.01]
    lists = [np.sort(value[(cover >= lo) & (cover < hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
    lists.append(np.sort(value[cover >= HARDEST]))
    return lists


def read_rows(receiver):
    with open(PROFILE_CSV) as f:
        return [row for row in csv.DictReader(f) if row["receiver"] == RECEIVER_NAME[receiver]]


def read_lists(receiver):
    """F9P: μέγεθος του λάθους (m), όλα τα δευτερόλεπτα, ανά κομμάτι κάλυψης."""
    rows = read_rows(receiver)
    return zone_lists([float(r["cover"]) for r in rows],
                      [math.hypot(float(r["err_east"]), float(r["err_north"])) for r in rows])


def read_m8t():
    """Οι πίνακες του M8T από τα δεδομένα (βλ. σχόλια πάνω από το M8T_JUMP). Χρειάζεται τα errors_<δέκτης>.csv και την
    πραγματική τροχιά (*_raw.txt) του UrbanNav στο gnss_sim/urbannav/<διαδρομή>/, και την κάλυψη από το
    profile_seconds.csv. Ομάδες: 0–2 οι ζώνες, 3 = κάλυψη ≥ 95% (για το «σκαλοπάτι πάνω»)."""
    sys.path.insert(0, os.path.join(HERE, "gnss_sim"))
    import urbannav_errors as un
    cover = {(r["route"], round(float(r["utc_sec"]))): float(r["cover"]) for r in read_rows("m8t")}
    groups = lambda c: [int(np.searchsorted(ZONE_EDGES, c, side="right"))] + ([3] if c >= HARDEST else [])
    X, Y, S, N0 = [], [], [], []           # για τα a, b, θόρυβο
    D = []                                 # ομάδα, κουτί απόστασης, κενό;, κενό ≤ 3 s;, επαναφορά;
    drop_len, post = [], []                # διάρκεια κενών· (κατά μήκος, εγκάρσια) μετά από επαναφορά (+ = αριστερά)
    for route in sorted({r for r, _ in cover}):
        truth = un.read_truth(os.path.join(HERE, "gnss_sim", "urbannav", route))
        secs = sorted(truth)
        lat0, lon0 = truth[secs[0]][:2]
        car = {round(t): np.array(un.to_xy(*truth[t][:2], lat0, lon0)) for t in secs}
        for stream in RECEIVER_STREAMS["m8t"]:
            e = np.genfromtxt(os.path.join(HERE, "gnss_sim", "urbannav", route, f"errors_{stream}.csv"), delimiter=",",
                              skip_header=1)
            t = np.round(e[:, 0]).astype(int)
            ok = ~np.isnan(e[:, 1])
            rx = {t[i]: car[t[i]] + e[i, 1:3] for i in range(len(e)) if ok[i] and t[i] in car}
            for k in rx:                                   # 1. ταχύτητα του δέκτη
                if k - 1 in rx and k - 2 in rx and k - 1 in car:
                    vr, vr0, vc = rx[k] - rx[k - 1], rx[k - 1] - rx[k - 2], car[k] - car[k - 1]
                    if math.hypot(*vr) > M8T_JUMP or math.hypot(*vr0) > M8T_JUMP:
                        continue
                    X.append(np.r_[vr0, vc])
                    Y.append(vr)
                    S.append(math.hypot(*vc))
                    N0.append(math.hypot(*(rx[k - 1] - car[k - 1])))
            for i in range(len(e) - 1):                    # 2–3. κενά και επαναφορές
                c = cover.get((route, t[i]))
                if not ok[i] or c is None:
                    continue
                j = i + 1
                while j < len(e) and not ok[j]:
                    j += 1
                if j >= len(e):
                    continue
                missing = t[j] - t[i] - 1
                if missing > 0:
                    drop_len.append(missing)
                n0, n1 = math.hypot(*e[i, 1:3]), math.hypot(*e[j, 1:3])
                reset = math.hypot(*(e[j, 1:3] - e[i, 1:3])) > M8T_JUMP and n1 < 0.5 * n0
                for g in groups(c):
                    D.append((g, np.searchsorted(M8T_RESET_EDGES, n0), missing > 0, missing <= M8T_MAX_MISSING, reset))
                if reset and missing <= M8T_MAX_MISSING and t[j] - 1 in car and t[j] + 1 in car:
                    v = car[t[j] + 1] - car[t[j] - 1]
                    if math.hypot(*v) > 1:                 # ως προς την κατεύθυνση κίνησης
                        u = v / math.hypot(*v)
                        post.append((e[j, 1:3] @ u, -e[j, 1] * u[1] + e[j, 2] * u[0]))
                    else:                                  # σταματημένο: όλο «κατά μήκος» (η κατεύθυνση τυχαία στο μοντέλο)
                        post.append((n1, 0.0))
    X, Y, S, N0 = np.array(X), np.array(Y), np.array(S), np.array(N0)

    def fit(m):
        """a, b, θόρυβος (ελάχιστα τετράγωνα, οι δύο άξονες μαζί) στα δείγματα m."""
        A = np.r_[np.c_[X[m, 0], X[m, 2]], np.c_[X[m, 1], X[m, 3]]]
        y = np.r_[Y[m, 0], Y[m, 1]]
        with np.errstate(all="ignore"):               # ψευδο-προειδοποιήσεις του numpy 2 στο macOS· οι τιμές είναι σωστές
            coef = np.linalg.lstsq(A, y, rcond=None)[0]
            return coef[0], coef[1], (y - A @ coef).std()

    eb = np.searchsorted(M8T_ERR_EDGES, N0)
    moving = S >= M8T_STOPPED
    # όρια των κομματιών ταχύτητας: ίσα κομμάτια των δεδομένων σε κίνηση (2 κομμάτια → η διάμεσος, ~4,4 m/s)
    speed_edges = np.r_[M8T_STOPPED, np.percentile(S[moving], np.linspace(0, 100, M8T_SPEED_PIECES + 1)[1:-1]), np.inf]
    stop = np.zeros((len(M8T_ERR_EDGES) + 1, 3))                       # a, b, θόρυβος με το αυτοκίνητο σταματημένο
    move = np.zeros((len(M8T_ERR_EDGES) + 1, M8T_SPEED_PIECES, 4))     # ανά κομμάτι: κέντρο ταχύτητας, a, b, θόρυβος
    for i in range(stop.shape[0]):
        stop[i] = fit((eb == i) & ~moving)
        for k in range(M8T_SPEED_PIECES):
            m = (eb == i) & (S >= speed_edges[k]) & (S < speed_edges[k + 1])
            move[i, k] = (np.median(S[m]), *fit(m))
    D = np.array(D, dtype=float)
    shape = (4, len(M8T_RESET_EDGES) + 1)
    p_drop, p_reset_drop, p_reset = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for g in range(shape[0]):
        for b in range(shape[1]):
            m = (D[:, 0] == g) & (D[:, 1] == b)
            p_drop[g, b] = D[m, 2].mean() if m.any() else 0.0
            md = m & (D[:, 2] == 1) & (D[:, 3] == 1)
            p_reset_drop[g, b] = D[md, 4].mean() if md.any() else 0.0
            mc = m & (D[:, 2] == 0)
            p_reset[g, b] = D[mc, 4].mean() if mc.any() else 0.0
    return dict(stop=stop, move=move, speed_edges=speed_edges, p_drop=p_drop, p_reset_drop=p_reset_drop,
                p_reset=p_reset, drop_len=np.sort(drop_len), post=np.array(post))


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
        if receiver not in ("f9p", "m8t"):
            raise ValueError("ProfileGpsNoise: f9p ή m8t")
        if scenario not in ("normal", "harder"):
            raise ValueError("scenario: normal ή harder")
        self.receiver = receiver
        self.shift = 1 if scenario == "harder" else 0
        self.cover = TownCover()
        self.zones = zones         # μόνο για τη γέφυρα (NO_SIGNAL)
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.no_fix_left = 0.0
        self.last_zone = None      # για έλεγχο / εκτύπωση
        self.weights = None        # βάρος κάθε λίστας (αλλαγή ζώνης σιγά σιγά)
        self.blend = 1 - math.exp(-dt / ZONE_SMOOTH)
        if receiver == "f9p":
            self.lists = read_lists(receiver)
            self.alpha = math.exp(-dt / TAU[receiver])
            a = self.alpha
            self.scale = (1 + a) / math.sqrt(1 + a * a)   # ώστε το z να έχει διασπορά 1 (δύο στάδια: (1+a²)/(1+a)²)
            self.v = self.rng.standard_normal(2)          # πρώτο στάδιο
            self.w = self.v.copy()                        # δεύτερο στάδιο (εξομαλυμένο)
            for _ in range(int(20 * TAU[receiver] / dt)): # «ζέσταμα»: συνηθισμένη τιμή από την πρώτη μέτρηση
                self._advance()
        else:
            self.m8t = read_m8t()
            self.car_prev = None   # αληθινή θέση στο προηγούμενο δείγμα (για την ταχύτητα του αυτοκινήτου)
            self.rx = None         # θέση του δέκτη· None = χωρίς ιστορικό (αρχή ή μετά τη γέφυρα)
            self.vrx = None        # ταχύτητα του δέκτη (m ανά δείγμα)
            self.drop_left = 0     # δείγματα κενού που μένουν
            self.reset_after = False   # το τωρινό κενό τελειώνει με επαναφορά

    # ── F9P ──
    def _advance(self):
        a = self.alpha
        self.v = a * self.v + math.sqrt(1 - a * a) * self.rng.standard_normal(2)
        self.w = a * self.w + (1 - a) * self.v
        self.z = self.scale * self.w

    def _zone_weights(self, x, y):
        zone = self.cover.zone(x, y)
        self.last_zone = zone
        target = np.zeros(4)
        target[zone + self.shift] = 1.0
        if self.weights is None:                           # πρώτη μέτρηση: κατευθείαν στην τωρινή ζώνη
            self.weights = target
        else:
            self.weights = self.weights + self.blend * (target - self.weights)
        return self.weights

    def step(self, x, y, yaw_deg, speed):
        """Ένα δείγμα GPS. Επιστρέφει (x_gps, y_gps) ή None (γέφυρα). yaw_deg, speed: μόνο για τον M8T."""
        if self.receiver == "m8t":
            return self._step_m8t(x, y, yaw_deg, speed)
        # Το αργό διάνυσμα αλλάζει σε κάθε δείγμα, και κάτω από τη γέφυρα (ο χρόνος περνάει)
        self._advance()
        if zone_level(x, y, self.zones) == "NO_SIGNAL":
            self.no_fix_left = self.rng.uniform(*REACQUIRE)
            return None
        if self.no_fix_left > 0:
            self.no_fix_left -= self.dt
            return None
        weights = self._zone_weights(x, y)
        r = math.hypot(*self.z)
        u = 1.0 - math.exp(-r * r / 2)                     # θέση στη σειρά (0–1)
        size = sum(w * float(np.quantile(values, u))       # η τιμή κάθε λίστας σε αυτή τη θέση, με το βάρος της
                   for w, values in zip(weights, self.lists))
        direction = self.z / r if r > 0 else np.array([1.0, 0.0])
        return x + size * direction[0], y + size * direction[1]

    def _post_reset(self, car, vc):
        """Θέση του δέκτη αμέσως μετά από επαναφορά: (κατά μήκος, εγκάρσια) από τη λίστα των δεδομένων."""
        along, cross = self.m8t["post"][self.rng.integers(len(self.m8t["post"]))]
        n = math.hypot(*vc)
        if n > 0.3:
            u = vc / n
        else:                                              # σταματημένο: τυχαία κατεύθυνση
            ang = self.rng.uniform(0, 2 * math.pi)
            u = np.array([math.cos(ang), math.sin(ang)])
        left = np.array([u[1], -u[0]])                     # αριστερά στο CARLA: (sin, −cos) της κατεύθυνσης
        return car + along * u + cross * left

    def _motion(self, far, car_speed):
        """a, b, θόρυβος για «πόσο μακριά» far και ταχύτητα αυτοκινήτου car_speed (m ανά δείγμα). Σταματημένο: οι τιμές
        της στάσης. Σε κίνηση: ευθεία γραμμή ανάμεσα στα κέντρα των κομματιών ταχύτητας· πριν από το πρώτο και μετά το
        τελευταίο κέντρο, η τιμή του κομματιού (καμία προέκταση έξω από τα δεδομένα)."""
        if car_speed < M8T_STOPPED:
            return self.m8t["stop"][far]
        piece = self.m8t["move"][far]
        return tuple(float(np.interp(car_speed, piece[:, 0], piece[:, j])) for j in (1, 2, 3))

    def _step_m8t(self, x, y, yaw_deg, speed):
        car = np.array([x, y], dtype=float)
        car_prev = self.car_prev if self.car_prev is not None else car
        vc = car - car_prev                                # ταχύτητα του αυτοκινήτου (m ανά δείγμα)
        self.car_prev = car
        # Τυχαίοι αριθμοί σε ΚΑΘΕ δείγμα (ίδια σειρά ό,τι κι αν γίνει)
        noise, jitter = self.rng.standard_normal(2), M8T_JITTER * self.rng.standard_normal(2)
        drop_u, len_u, reset_u, reset2_u = self.rng.random(4)
        if zone_level(x, y, self.zones) == "NO_SIGNAL":    # γέφυρα: όπως στο gps_noise_v2.py, μετά από την αρχή
            self.no_fix_left = self.rng.uniform(*REACQUIRE)
            self.rx = None
            return None
        if self.no_fix_left > 0:
            self.no_fix_left -= self.dt
            return None
        weights = self._zone_weights(x, y)
        if self.rx is None:
            self.rx, self.vrx = self._post_reset(car, vc), vc.copy()
            return tuple(self.rx + jitter)
        # 1. αδράνεια: a, b, θόρυβος από τον πίνακα (πόσο μακριά ήταν στο προηγούμενο δείγμα × ταχύτητα αυτοκινήτου)
        far = int(np.searchsorted(M8T_ERR_EDGES, math.hypot(*(self.rx - car_prev))))
        a, b, sigma = self._motion(far, math.hypot(*vc))
        self.vrx = a * self.vrx + M8T_B_SCALE * b * vc + M8T_SIGMA_SCALE * sigma * noise
        self.rx = self.rx + self.vrx
        # 2–3. κενά και επαναφορές (πίνακες ανά ζώνη, με τα βάρη της αλλαγής ζώνης)
        if self.drop_left > 0:
            self.drop_left -= 1
            if self.drop_left > 0:
                return None
            if self.reset_after:                           # το κενό τελείωσε με επαναφορά
                self.reset_after = False
                self.rx, self.vrx = self._post_reset(car, vc), vc.copy()
            return tuple(self.rx + jitter)
        box = int(np.searchsorted(M8T_RESET_EDGES, math.hypot(*(self.rx - car))))
        if drop_u < float(weights @ self.m8t["p_drop"][:, box]):     # αρχίζει κενό: αυτό + (διάρκεια − 1) δείγματα
            self.drop_left = max(int(round(float(np.quantile(self.m8t["drop_len"], len_u)))), 1)
            self.reset_after = reset_u < float(weights @ self.m8t["p_reset_drop"][:, box])
            return None
        if reset2_u < float(weights @ self.m8t["p_reset"][:, box]):
            self.rx, self.vrx = self._post_reset(car, vc), vc.copy()
        return tuple(self.rx + jitter)
