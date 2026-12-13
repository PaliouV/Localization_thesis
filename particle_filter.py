import os
import time as timer

import numpy as np
from gps_noise_v2 import ZONES, GpsNoise
from lane_camera import DetectorLaneCamera, FakeLaneCamera
from pf_config import load_settings, print_settings
from compass_noise import CompassNoise
from lane_map import LANES, expected_line_distances, expected_line_types_and_angle, nearest_lane_point, outside_lanes

# Ρυθμίσεις: config.yaml και από πάνω τα flags της εντολής (pf_config.py, 15 Νοε 2026).
cfg = load_settings()

# Ρυθμίσεις του φίλτρου για κάθε δέκτη GPS. Είναι αυτό που «πιστεύει» το φίλτρο για το GPS,
# ΟΧΙ τα νούμερα του θορύβου (gps_noise_v2.py): αυτά είναι ο «πραγματικός κόσμος», που το φίλτρο δεν ξέρει.
# gps_sigma: ξαναρυθμίστηκε 7 Νοε 2026, με το φίλτρο όπως είναι τώρα (systematic resample + bias από τις στάσεις).
#   Επιλογή στις 4 καταγραφές με φανάρια (21 Οκτ 20:33, 20:46, 21:01, 21:13: tune_pf.py), έλεγχος στις 30 Οκτ
#   (με κάμερα: evaluate_pf.py).
#   F9P: 12. Τα 8, 10, 12 έδωσαν σχεδόν ίδιο λάθος· στον έλεγχο το 12 βγήκε λίγο καλύτερο.
#   M8T: 200, από 15. Ο M8T κάνει μεγάλα λάθη που κρατάνε λεπτά (καθυστέρηση), οπότε τραβάει το φίλτρο λάθος·
#     με 200 το ακούει λίγο (ρύθμιση: 68 → 22 m, έλεγχος 30 Οκτ: ~11 m καλύτερο). Με 1000 (σχεδόν καθόλου GPS)
#     βγήκε χειρότερο. ⚠️ Το κέρδος στηρίζεται στο dead reckoning, που στην προσομοίωση είναι καλύτερο από το
#     πραγματικό, και στο bias από τις στάσεις (σε διαδρομή χωρίς στάσεις το 200 βγήκε χειρότερο από το 15).
#   Το μεγάλο σ (μεγαλύτερο από το πραγματικό λάθος του GPS) αντισταθμίζει ότι διαδοχικές μετρήσεις έχουν το ίδιο
#   αργό λάθος, ενώ το φίλτρο τις μετράει σαν ανεξάρτητες. Δοκιμάστηκε και σ που αλλάζει μόνο του
#   (IAE, Mohamed 1999) και βγήκε χειρότερο, γιατί το λάθος του GPS στην πόλη αλλάζει αργά (Wen et al. 2021).
# pos_sigma (πόσο απλώνονται τα particles στην αρχή): δοκιμάστηκε 5–7 Νοε 2026.
#   F9P: 3 (δοκιμάστηκαν 3, 5, 8, 12, 20· το 3 ήταν το καλύτερο).
#   M8T: 5, από 50. Δοκιμάστηκαν 5, 15, 50, με επιλογή στις 4 καταγραφές με φανάρια (21 Οκτ) και έλεγχο
#   στις 30 Οκτ (και 21 Οκτ). Το 5 και το 15 βγήκαν κοντά, με το 5 λίγο καλύτερο, και τα δύο καθαρά καλύτερα
#   από το 50. Ο M8T σχεδόν δεν ακούει το GPS, άρα μετράει πολύ η αρχή: μαζεμένο σύννεφο γύρω από την πρώτη μέτρηση.
# pos_sigma_buildings: η αρχή όταν είναι ανοιχτά τα κτήρια (buildings), 4 Δεκ 2026. Με buildings το --pos-sigma δεν
# αλλάζει την αρχή· την αλλάζει το --pos-sigma-buildings.
#   M8T: 20. Η πρώτη μέτρηση του M8T μπορεί να απέχει δεκάδες m. Με αρχή 5 m κανένα σωματίδιο δεν είναι κοντά στο
#   αυτοκίνητο, και τα κτήρια διαλέγουν το «λιγότερο λάθος» σημείο: το φίλτρο γίνεται σίγουρο σε λάθος θέση. Με
#   φαρδύτερη αρχή κάποια σωματίδια πέφτουν κοντά στο αυτοκίνητο, και τα κτήρια τα αναγνωρίζουν.
#   Το 20 βγαίνει από τα δεδομένα του M8T (UrbanNav, gnss_sim/urbannav/profile_seconds.csv, 6 καταγραφές): διάμεσο
#   λάθος 18,3 m στο πρώτο λεπτό κάθε καταγραφής και 27,7 m σε ανοιχτά σημεία (κάλυψη ουρανού < 80%) → σ 15,5–23,5 m
#   (λάθος σε 2 διαστάσεις με σ ανά άξονα: διάμεσο = 1,18 σ).
#   Δοκιμή 4 Δεκ με την ψεύτικη κάμερα (9 καταγραφές × seeds 0–4, προφίλ GPS normal, λωρίδες ανιχνευτή + πυξίδα): μέσο
#   λάθος 3,70 m χωρίς κτήρια, 4,23 m με κτήρια και αρχή 5 m, 0,90 m με 20 m. Το 30 έδωσε 1,07 m, ίδιο ανά τρέξιμο
#   (η διαφορά έρχεται μόνο από τις αρχές ~70 m, όπου κερδίζει πότε το ένα πότε το άλλο).
#   ⚠️ Πολύ μακρινές πρώτες μετρήσεις (100+ m, σπάνιες στα δεδομένα) δεν τις καλύπτει ούτε το 20 ούτε το 30.
#   F9P: 3, όσο το pos_sigma· με κτήρια και 3 m βελτιώθηκε σε κάθε τρέξιμο της ίδιας δοκιμής.
#   Χωρίς κτήρια μένει το pos_sigma: εκεί τίποτα δεν διαλέγει το σωστό σημείο μέσα σε φαρδύ σύννεφο, και η φαρδιά
#   αρχή ήταν χειρότερη (3 Δεκ 2026: 5 / 15 / 30 / 50 m).
# Οι τιμές είναι στο config.yaml (filter: f9p / m8t).

# Τι «πιστεύει» το φίλτρο για την ταχύτητα και το γυροσκόπιο. Βγαίνουν από τους ΑΙΣΘΗΤΗΡΕΣ, όχι από ρύθμιση σε
# μια διαδρομή, γι' αυτό είναι ίδια για κάθε δέκτη και κάθε χάρτη: ο πραγματικός θόρυβος (πηγές πιο κάτω,
# στον θόρυβο του «κόσμου») επί 2, για περιθώριο ασφαλείας σε ό,τι δεν έχουμε προβλέψει.
# Τα νούμερα των αισθητήρων και το safety είναι στο config.yaml (sensors, filter).
GYRO_READING_NOISE = np.radians(cfg.gyro_noise_density * np.sqrt(20))   # rad/s (θόρυβος μίας μέτρησης στα 20 Hz)
VELOCITY_SIGMA = cfg.safety * cfg.speed_noise          # m/s   (0,05 → 0,10)
TURN_RATE_SIGMA = cfg.safety * GYRO_READING_NOISE      # rad/s (≈ 0,0023 → 0,0046)

# Εκτίμηση του bias του γυροσκοπίου από τις στάσεις (αλλαγή 6 Νοε 2026). Όταν οι τροχοί λένε 0, το αυτοκίνητο
# δεν στρίβει, άρα ό,τι δείχνει το γυροσκόπιο είναι bias + θόρυβος. Το φίλτρο κρατάει τον μέσο όρο αυτών των
# μετρήσεων, αλλά στην αρχή τον εμπιστεύεται λίγο: εκτίμηση = άθροισμα / (πλήθος + STANDSTILL_WEIGHT).
# Το STANDSTILL_WEIGHT βγαίνει από το datasheet του MTi-10 (σελ. 2): (θόρυβος μίας μέτρησης / τυπικό bias)².
# Με λίγες μετρήσεις στάσης η εκτίμηση μένει κοντά στο 0. Μετά από 720 (36 s στάσης συνολικά) την εμπιστεύεται
# κατά το μισό, και όσο μαζεύονται περισσότερες, όλο και περισσότερο.
BIAS_TYPICAL = np.radians(cfg.gyro_bias_stability / 3600)   # rad/s (in-run bias stability 18 °/h)
STANDSTILL_WEIGHT = (GYRO_READING_NOISE / BIAS_TYPICAL) ** 2   # = 720 μετρήσεις

# Κάμερα λωρίδων (9 Νοε 2026). Αρχικά: σ 0,4 m (Tao 2016, σ. 141) και κάθε εικόνα (10 τη στιγμή). Έτσι το φίλτρο
# χανόταν στα μισά τρεξίματα: εμπιστευόταν πολύ την κάμερα 10 φορές τη στιγμή (διαδοχικές εικόνες λένε σχεδόν το ίδιο,
# όπως το «διπλομέτρημα» του GPS), και τα particles «στέγνωναν» σε λάθος λωρίδα. Δοκιμές (4 καταγραφές με φανάρια,
# έλεγχος στις 30 Οκτ) έδωσαν:
#   LANE_EVERY 20: η κάμερα χρησιμοποιείται 1 φορά τη στιγμή (κάθε 20ό βήμα)
#   LANE_SIGMA 1,0 m: πόσο λάθος «πιστεύει» το φίλτρο ότι κάνει η απόσταση από τη γραμμή
#   LANE_JITTER 0,1 m: λίγος θόρυβος στη θέση των particles μετά από κάθε resample της κάμερας, για να μένει ποικιλία
#     (ιδέα: Χριστοδούλου 2026, τυπ. σ. 31)· ήταν το πιο σημαντικό από τα τρία
#   heading_gate (στο SETTINGS): η κάμερα χρησιμοποιείται μόνο αφού το φίλτρο βρει την κατεύθυνσή του, δηλαδή όταν
#     |μέσος όρος των e^(i·yaw)| ≥ heading_gate (0,94 ≈ 20° άπλωμα, 0,985 ≈ 10°). Αλλιώς ένα particle που κοιτάει
#     ΑΝΑΠΟΔΑ στη διπλανή λωρίδα βλέπει τις ίδιες αποστάσεις, και ο M8T «κλείδωνε» ανάποδα από την αρχή.
# Το πραγματικό λάθος του κόσμου (lane_camera.py) είναι 15 cm + σταθερό έως ±10 cm· το φίλτρο δεν το ξέρει.
LANE_EVERY = cfg.lane_every
LANE_JITTER = cfg.lane_jitter
# Είδος γραμμής και γωνία λωρίδας (10–11 Νοε 2026). Η απόσταση από τις γραμμές είναι ίδια σε κάθε λωρίδα, οπότε το
# φίλτρο γλιστρούσε στη διπλανή. Το ΕΙΔΟΣ (διπλή / συνεχής / διακεκομμένη) λέει ποια λωρίδα είναι· η ΓΩΝΙΑ της λωρίδας
# κρατάει την κατεύθυνση, που αλλιώς γλιστράει σιγά σιγά (μόνο γυροσκόπιο).
# LANE_TYPE_WRONG: πόσο πιθανό θεωρεί το φίλτρο ότι η κάμερα είπε λάθος είδος. Όχι 0: ένα λάθος είδος δεν πρέπει να
#   «σκοτώνει» τα σωστά particles.
# LANE_ANGLE_SIGMA: πόσο εμπιστεύεται τη γωνία (μοίρες). LANE_ANGLE_OUTLIER: πιθανότητα η γωνία να είναι εντελώς λάθος
#   (π.χ. σε στροφή ή διασταύρωση)· έτσι μια τέτοια μέτρηση απλώς δεν μετράει, αντί να χαλάει το φίλτρο.
# Ρύθμιση: στις 4 καταγραφές με φανάρια (21 Οκτ), ψεύτικη κάμερα, 40 τρεξίματα ανά ρύθμιση. Είδος 0,2–0,3 και γωνία
#   σ 0,75–1,5° βγήκαν σχεδόν ίδια· διαλέχτηκε 0,2 και 1,5° (το πιο «ανεκτικό», αν μια πραγματική κάμερα κάνει
#   μεγαλύτερο λάθος από το 1° της ψεύτικης). Έλεγχος στις 4 καταγραφές με κάμερα (πραγματικός ανιχνευτής):
#   F9P 1,08 → 0,75 m, στη σωστή λωρίδα 91% → 99% του χρόνου· M8T 5,0 → 4,9 m, 58% → 70%.
LANE_TYPE_WRONG = cfg.lane_type_wrong
LANE_ANGLE_SIGMA = cfg.lane_angle_sigma      # μοίρες
LANE_ANGLE_OUTLIER = cfg.lane_angle_outlier

# Περιορισμός δρόμου (3 Δεκ 2026, διακόπτης road). Το αυτοκίνητο είναι πάντα πάνω σε λωρίδα οδήγησης: στις 19 καταγραφές
# (863.923 θέσεις) η αληθινή θέση δεν βγήκε ποτέ έξω από τις λωρίδες του χάρτη (town10_lanes.csv)· το πιο κοντά στην
# άκρη που έφτασε ήταν 1,06 m μέσα. Άρα ένα σωματίδιο έξω από τις λωρίδες (σε κτήριο, πεζοδρόμιο, πάρκο) σίγουρα κάνει
# λάθος. Χωρίς τον κανόνα το φίλτρο δεν το ξέρει, και με κακή αρχή (π.χ. M8T) το σύννεφο μπορεί να μείνει μέσα σε κτήρια.
# Πώς: 1 φορά το δευτερόλεπτο (ROAD_EVERY), για κάθε σωματίδιο, πόσο έξω από λωρίδα είναι (lane_map.outside_lanes:
# απόσταση από το πιο κοντινό κέντρο λωρίδας μείον το μισό πλάτος της). Βάρος exp(-έξω²/2σ²) με σ = ROAD_SIGMA: μέσα σε
# λωρίδα 1, 1 m έξω ~0,14, 2 m έξω ~0,0003 (σχεδόν σκληρό όριο· το σ είναι επιλογή, όχι ρύθμιση σε καταγραφές).
# Αν είναι όλα μέσα, δεν γίνεται τίποτα (ούτε resample). Αν είναι ΟΛΑ έξω, επίσης τίποτα: ο χάρτης λέει μόνο ότι όλα
# κάνουν λάθος, όχι ποιο είναι πιο σωστό. Πρώτη μορφή (3 Δεκ): τότε κρατούσε όσα ήταν πιο κοντά σε δρόμο. Στον M8T,
# όταν όλο το σύννεφο έστριβε σε λάθος σημείο, έμενε ένα μόνο σωματίδιο (άπλωμα 0 m), που έπεφτε στον πιο κοντινό δρόμο,
# συχνά λάθος, και έμενε εκεί σίγουρο: 2 τρεξίματα που πήγαιναν καλά (από 45) δεν βρήκαν ποτέ τη θέση.
# Δοκιμή με αυτή τη μορφή (3 Δεκ, νέος θόρυβος GPS, πλήρες φίλτρο, 9 καταγραφές × 5 seeds, ανοιχτό έναντι κλειστού):
#   F9P: καμία ουσιαστική διαφορά (το σύννεφό του σχεδόν ποτέ δεν βγαίνει από τον δρόμο).
#   M8T: χειρότερα (μέσο λάθος 3,7 → 6,1 m, σωστή λωρίδα 91 → 87%, 2 τρεξίματα δεν βρήκαν ποτέ τη θέση). Αιτία: όταν
#   ξεκινάει μακριά, το GPS τον τραβάει σιγά σιγά προς τη σωστή θέση ΜΕΣΑ από τα κτήρια. Με τον κανόνα, μόλις το σύννεφο
#   ακουμπήσει τον πρώτο δρόμο, ό,τι φεύγει από αυτόν κόβεται, και μένει κλειδωμένο σε λάθος δρόμο (17:52 seed 0: 47 m
#   μακριά στα 20 s και 50–95 m μέχρι το τέλος· χωρίς τον κανόνα τη βρήκε στα 138 s). Γι' αυτό ο διακόπτης είναι κλειστός.
ROAD_EVERY = cfg.road_every
ROAD_SIGMA = cfg.road_sigma

# Κάμερα βάθους κτηρίων (4 Δεκ 2026, διακόπτης buildings). Γιατί: οι λωρίδες διορθώνουν τη θέση ΕΓΚΑΡΣΙΑ (σε ποια
# λωρίδα), όχι ΚΑΤΑ ΜΗΚΟΣ του δρόμου, γιατί οι γραμμές μοιάζουν ίδιες σε όλο το μήκος του. Τα κτήρια γύρω γύρω (γωνίες,
# κενά ανάμεσά τους, το κτήριο στο τέλος του δρόμου) αλλάζουν από σημείο σε σημείο.
# Μέτρηση: building_map.py (72 ακτίνες γύρω από το αυτοκίνητο, σε καθεμία η απόσταση ως το πρώτο κτήριο ή «τίποτα»).
# Για τώρα ψεύτικη κάμερα (building_camera.py), που μετράει στον ίδιο χάρτη με το φίλτρο: αισιόδοξη.
# Πώς: 1 φορά το δευτερόλεπτο (BUILDING_EVERY), για κάθε σωματίδιο, τι θα μετρούσε η κάμερα αν το αυτοκίνητο ήταν εκεί,
# και σε κάθε ακτίνα:
#   κάμερα και χάρτης βρίσκουν κτήριο: exp(-λάθος²/2σ²), με σ = BUILDING_SIGMA + BUILDING_SIGMA_REL × μετρημένη απόσταση
#     (ίδιο σ για όλα τα σωματίδια), ανακατεμένο με μια μικρή σταθερή πιθανότητα (BUILDING_OUTLIER) για τις εντελώς
#     λάθος ακτίνες, όπως η γωνία λωρίδας
#   η κάμερα βρίσκει κτήριο, ο χάρτης όχι: BUILDING_OUTLIER
#   ο χάρτης έχει κτήριο, η κάμερα δεν το βρίσκει: BUILDING_MISS_PROB (κρυμμένο πίσω από δέντρο ή αυτοκίνητο)
#   κανένας από τους δύο: 1
# Οι ακτίνες πολλαπλασιάζονται (άθροισμα λογαρίθμων) σαν να ήταν ανεξάρτητες. ⚠️ Δεν είναι (διπλανές ακτίνες βλέπουν την
# ίδια πρόσοψη), οπότε το φίλτρο μπορεί να γίνει πιο σίγουρο απ' όσο πρέπει. Τα νούμερα (config.yaml) είναι επιλογές για
# την πρώτη δοκιμή, όχι ρύθμιση.
# Μπαίνει πριν από τις λωρίδες: έτσι μετά το resample των κτηρίων έρχεται και το LANE_JITTER των λωρίδων (όταν τρέχουν).
BUILDING_EVERY = cfg.building_every
BUILDING_SIGMA = cfg.building_sigma           # m
BUILDING_SIGMA_REL = cfg.building_sigma_rel
BUILDING_OUTLIER = cfg.building_outlier
BUILDING_MISS_PROB = cfg.building_miss_prob

np.random.seed(cfg.seed)   # ίδια «ζάρια» σε κάθε τρέξιμο, για να συγκρίνονται οι ρυθμίσεις δίκαια

# Οι καταγραφές είναι στον φάκελο drives/ (από 9 Νοε 2026). Με --csv δίνεις μόνο το όνομα της καταγραφής·
# αν δώσεις ολόκληρη διαδρομή αρχείου που υπάρχει, χρησιμοποιείται αυτή.
DRIVES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drives")
csv_path = cfg.csv if os.path.exists(cfg.csv) else os.path.join(DRIVES_DIR, cfg.csv)
data = np.genfromtxt(csv_path, delimiter=",", names=True)


N = cfg.particles

def create_particles(gps_x, gps_y, pos_sigma, N, compass_yaw=None, compass_sigma=None, wheel_sigma=None):
    # Στήλες: x, y, yaw (rad). Με wheel_sigma (--wheel-scale-learn) και 4η: το λάθος κλίμακας των τροχών k (βλ. wheel_prior).
    particles = np.zeros((N, 3 if wheel_sigma is None else 4))
    xs = np.random.normal(gps_x, pos_sigma, N)
    ys = np.random.normal(gps_y, pos_sigma, N)
    if compass_yaw is None:
        # Χωρίς πυξίδα: κάθε κατεύθυνση εξίσου πιθανή. Το φίλτρο βρίσκει τη σωστή όταν το αυτοκίνητο κινηθεί.
        yaws = np.random.uniform(0, 2 * np.pi, N)   # rad
    else:
        # Με --compass-start: γύρω από την ένδειξη της πυξίδας, με άπλωμα όσο την εμπιστεύεται το φίλτρο.
        yaws = np.random.normal(compass_yaw, compass_sigma, N)   # rad

    particles[:, 0] = xs
    particles[:,1] = ys
    particles[:, 2]=yaws
    if wheel_sigma is not None:
        particles[:, 3] = np.random.normal(0, wheel_sigma, N)
    return particles


def predict(particles, velocity, duration, velocity_sigma, turn_rate, turn_rate_sigma, wheel_step_sigma=0.0):
    # Με 4η στήλη (--wheel-scale-learn): κάθε σωματίδιο διορθώνει τη μετρημένη ταχύτητα με το δικό του k,
    # αφού μετρημένη = (1 + k) × αληθινή. Στο τέλος το k του αλλάζει λίγο στην τύχη (wheel_step_sigma).
    learn = particles.shape[1] == 4
    mean_velocity = velocity / (1 + particles[:, 3]) if learn else velocity
    particle_velocity = np.random.normal(mean_velocity,  velocity_sigma, N)
    particle_turnrate = np.random.normal(turn_rate, turn_rate_sigma, N)

    dx = particle_velocity * duration * np.cos(particles[:, 2])
    dy = particle_velocity * duration * np.sin(particles[:, 2])

    particles[:, 0] = particles[:, 0] + dx
    particles[:, 1] = particles[:, 1] + dy
    particles[:, 2] = particles[:, 2] + particle_turnrate * duration
    if learn:
        particles[:, 3] = particles[:, 3] + np.random.normal(0, wheel_step_sigma, N)
    return particles


def update(particles, gps_x, gps_y, gps_sigma):
    diff_x = particles[:, 0] - gps_x
    diff_y = particles[:, 1] - gps_y
    distance = np.sqrt(diff_x**2 + diff_y**2)
    # Βάρη σε σχέση με το πιο κοντινό particle (αλλαγή 7 Νοε 2026). Αν το GPS πέσει πολύ μακριά από ΟΛΑ τα particles
    # (~580 m με gps_sigma 15), το exp(-d²/2σ²) στρογγυλεύεται σε 0 για όλα, η διαίρεση πιο κάτω δίνει NaN και το
    # resample σταματάει με σφάλμα. Αφαιρώντας την απόσταση του πιο κοντινού, εκείνο παίρνει βάρος 1 και τα άλλα
    # λιγότερο. Μετά τη διαίρεση με το άθροισμα τα βάρη βγαίνουν ίδια με πριν, άρα στις κανονικές περιπτώσεις
    # δεν αλλάζει τίποτα. Στην ακραία περίπτωση το φίλτρο πιστεύει το GPS: κρατάει τα particles που είναι πιο κοντά του.
    weights = np.exp(-(distance**2 - np.min(distance)**2) / (2*gps_sigma**2))
    weights = weights/np.sum(weights)
    return weights



def compass_update(particles, measured_yaw, compass_sigma):
    # Πυξίδα (15 Νοε 2026): βάρος ανάλογα με το πόσο απέχει η κατεύθυνση του particle από την ένδειξη (rad).
    # Η διαφορά γωνιών «τυλίγεται» στο −180°…+180° (το 359° απέχει 2° από το 1°, όχι 358°).
    diff = np.arctan2(np.sin(particles[:, 2] - measured_yaw), np.cos(particles[:, 2] - measured_yaw))
    weights = np.exp(-(diff**2 - np.min(diff**2)) / (2 * compass_sigma**2))   # ίδιο κόλπο με το update του GPS
    return weights / np.sum(weights)


def lane_update(particles, measured_left, measured_right, lane_sigma, left_type=None, right_type=None, lane_angle=None):
    """Βάρη από την κάμερα λωρίδων. measured_left / measured_right: απόσταση από την αριστερή / δεξιά γραμμή (m),
    ή None αν η κάμερα δεν είδε γραμμή. Για κάθε particle: πόσο θα απείχε από τις γραμμές αν το αυτοκίνητο ήταν εκεί
    (από τον χάρτη, lane_map.py), και βάρος exp(-d²/2σ²), όπως με το GPS. Με δύο γραμμές: το γινόμενο των δύο.
    Προαιρετικά (10–11 Νοε 2026), πολλαπλασιάζονται και:
      left_type / right_type: το είδος της γραμμής που είδε η κάμερα (ή None). Particle που ο χάρτης του λέει το ίδιο
        είδος παίρνει 1 − LANE_TYPE_WRONG, αλλιώς LANE_TYPE_WRONG.
      lane_angle: η γωνία της λωρίδας ως προς το αυτοκίνητο (μοίρες, ή None). Βάρος exp(-λάθος²/2σ²), ανακατεμένο με
        μια μικρή σταθερή πιθανότητα (LANE_ANGLE_OUTLIER) για τις εντελώς λάθος μετρήσεις.
    Τα βάρη πολλαπλασιάζονται ως άθροισμα λογαρίθμων (log_weights), για να μη γίνονται 0 από τους πολλούς παράγοντες."""
    expected_left, expected_right, _, _ = expected_line_distances(particles[:, 0], particles[:, 1], particles[:, 2])
    squared = np.zeros(N)
    if measured_left is not None:
        squared += (expected_left - measured_left) ** 2
    if measured_right is not None:
        squared += (expected_right - measured_right) ** 2
    log_weights = -squared / (2 * lane_sigma**2)

    if left_type is not None or right_type is not None or lane_angle is not None:
        map_left, map_right, map_angle = expected_line_types_and_angle(particles[:, 0], particles[:, 1], particles[:, 2])
        # Είδος: μόνο για την πλευρά όπου η κάμερα είδε γραμμή ΚΑΙ ξέρει το είδος της
        for measured, seen_type, map_type in ((measured_left, left_type, map_left), (measured_right, right_type, map_right)):
            if measured is not None and seen_type is not None:
                log_weights += np.where(map_type == seen_type, np.log(1 - LANE_TYPE_WRONG), np.log(LANE_TYPE_WRONG))
        if lane_angle is not None:
            difference = np.radians(lane_angle) - map_angle
            error = np.degrees(np.arctan2(np.sin(difference), np.cos(difference)))      # μοίρες, στο [-180, 180]
            log_weights += np.log((1 - LANE_ANGLE_OUTLIER) * np.exp(-0.5 * (error / LANE_ANGLE_SIGMA) ** 2)
                                  + LANE_ANGLE_OUTLIER)

    # Όπως στο update του GPS: σε σχέση με το particle που ταιριάζει καλύτερα, για να μη βγουν ποτέ όλα 0.
    weights = np.exp(log_weights - np.max(log_weights))
    weights = weights / np.sum(weights)
    return weights


def road_update(particles, road_sigma):
    """Βάρη από τον περιορισμό δρόμου (3 Δεκ 2026· εξήγηση στο ROAD_EVERY, πιο πάνω). None (= δεν αλλάζει τίποτα) αν
    όλα τα σωματίδια είναι μέσα σε λωρίδα, ή αν είναι ΟΛΑ έξω: τότε ο χάρτης δεν λέει ποιο είναι το σωστό."""
    outside = outside_lanes(particles[:, 0], particles[:, 1])      # m έξω από λωρίδα (0 = μέσα)
    if np.all(outside == 0) or np.all(outside > 0):
        return None
    weights = np.exp(-outside**2 / (2 * road_sigma**2))           # μέσα σε λωρίδα 1 (υπάρχει τουλάχιστον ένα)
    return weights / np.sum(weights)


def building_update(particles, measured):
    """Βάρη από την κάμερα κτηρίων (4 Δεκ 2026· εξήγηση στο BUILDING_EVERY, πιο πάνω). measured: μία απόσταση ανά ακτίνα
    (m), ή NaN όπου η κάμερα δεν είδε κτήριο."""
    expected = camera_rays(particles[:, 0], particles[:, 1], particles[:, 2], cfg.building_ray_step,
                           cfg.building_max_range)                       # σωματίδια × ακτίνες, NaN = χωρίς κτήριο
    seen, in_map = ~np.isnan(measured), ~np.isnan(expected)
    error = (expected - measured) / (BUILDING_SIGMA + BUILDING_SIGMA_REL * measured)   # NaN όπου λείπει κάποιο από τα δύο
    log_p = np.where(seen & in_map, np.log((1 - BUILDING_OUTLIER) * np.exp(-0.5 * error ** 2) + BUILDING_OUTLIER), 0.0)
    log_p[seen & ~in_map] = np.log(BUILDING_OUTLIER)
    log_p[~seen & in_map] = np.log(BUILDING_MISS_PROB)
    # building_temper (α, 6 Δεκ 2026): οι 72 ακτίνες ΔΕΝ είναι ανεξάρτητες (διπλανές βλέπουν τον ίδιο τοίχο, με το ίδιο
    # λάθος), οπότε το άθροισμα τις μετράει «πολλές φορές» και το φίλτρο γίνεται υπερβολικά σίγουρο. Thrun, Burgard, Fox
    # 2005, Probabilistic Robotics, §6.3.4 (σ. 138): p(z|x,m)^α με α < 1. α = 1: όπως πριν.
    raw = np.sum(log_p, axis=1)
    log_weights = cfg.building_temper * raw
    weights = np.exp(log_weights - np.max(log_weights))               # όπως στις λωρίδες: σε σχέση με το καλύτερο
    # Για την ανάκαμψη (recover): πόσο καλά εξηγεί το σύννεφο τη μέτρηση, ως μέση πιθανότητα ΑΝΑ ακτίνα (γεωμετρικός
    # μέσος), ώστε να μη χάνεται στο 0 με 72 ακτίνες. log της μέσης πιθανότητας των σωματιδίων / πλήθος ακτίνων.
    top = np.max(raw)
    fit = np.exp((top + np.log(np.mean(np.exp(raw - top)))) / raw_rays) if (raw_rays := log_p.shape[1]) else 1.0
    return weights / np.sum(weights), fit


def systematic_resample(weights):
    """Ίδιο με το filterpy.monte_carlo.systematic_resample (ίδια σημεία, ίδιο np.random.random()), αλλά με
    np.searchsorted αντί για βρόχο Python: 14 φορές πιο γρήγορο (9 Δεκ 2026). Για κάθε θέση, το πρώτο particle
    που το αθροιστικό του βάρος την ξεπερνάει, όπως κάνει ο βρόχος του filterpy."""
    n = len(weights)
    positions = (np.random.random() + np.arange(n)) / n
    indexes = np.searchsorted(np.cumsum(weights), positions, side="right")
    if indexes[-1] >= n:                       # το filterpy εδώ σταματάει με IndexError
        raise IndexError("systematic_resample: τα βάρη δεν αθροίζουν σε 1")
    return indexes


def resample(particles, weights):
    # systematic, όχι multinomial (αλλαγή 6 Νοε 2026). Τα βάρη είναι σχεδόν ίσα (ESS ~ 998 από 1000), και τότε:
    #   multinomial: διαλέγει στην τύχη και κρατάει ~630 διαφορετικά particles, τα άλλα χάνονται κάθε δευτερόλεπτο,
    #   systematic: διαλέγει με ίσα βήματα και κρατάει ~985 διαφορετικά.
    # Με περισσότερη ποικιλία το φίλτρο διορθώνει καλύτερα την κατεύθυνσή του (F9P: καλύτερο και στις 7 καταγραφές).
    # Και η Χριστοδούλου 2026 (τυπ. σ. 31) χρησιμοποιεί systematic resampling.
    indexes = systematic_resample(weights)
    particles = particles[indexes]
    weights = np.ones(N)/N
    return particles, weights


def estimate(particles):
    est_x = np.mean(particles[:, 0])
    est_y = np.mean(particles[:, 1])
    mean_cos = np.mean(np.cos(particles[:, 2]))
    mean_sin = np.mean(np.sin(particles[:, 2]))
    est_yaw = np.arctan2(mean_sin, mean_cos)
    return est_x, est_y, est_yaw


# Μετρικές απέναντι στην αληθινή θέση (27 Νοε 2026, ζήτημα της συνάντησης 13 Νοε). Δεν αλλάζουν το φίλτρο:
# μόνο μετράνε. Τυπώνονται στο τέλος και φαίνονται ζωντανά στο παράθυρο του --show.
INSIDE_95 = 5.991          # χ² με 2 βαθμούς ελευθερίας στο 95%: όριο της έλλειψης του 95%
WRONG_ERROR = 3.0          # m: «σίγουρο αλλά λάθος» = λάθος πάνω από 3 m ...
WRONG_SPREAD = 1.5         # m: ... ενώ το άπλωμα των σωματιδίων είναι κάτω από 1,5 m (όπως στο try_stuck_fixes.py)
FOUND_ERROR = 2.0          # m: το φίλτρο «βρήκε» τη θέση όταν το λάθος μένει κάτω από 2 m ...
FOUND_HOLD = 10.0          # s: ... για τουλάχιστον 10 s συνέχεια


def step_metrics(particles, est_x, est_y, true_x, true_y, true_yaw):
    """Οι μετρικές ενός βήματος: λάθος, κατά μήκος και εγκάρσια, άπλωμα, και αν η αλήθεια είναι μέσα στο 95%."""
    dx, dy = est_x - true_x, est_y - true_y
    cov = np.cov(particles[:, :2].T) + 1e-9 * np.eye(2)       # άπλωμα των σωματιδίων (το 1e-9 για να αντιστρέφεται)
    truth_offset = np.array([true_x - est_x, true_y - est_y])
    return dict(
        error=np.hypot(dx, dy),
        along=dx * np.cos(true_yaw) + dy * np.sin(true_yaw),    # + = το φίλτρο είναι μπροστά από το αυτοκίνητο
        cross=-dx * np.sin(true_yaw) + dy * np.cos(true_yaw),   # + = δεξιά του αυτοκινήτου (στο CARLA το y είναι προς τα δεξιά)
        spread=np.sqrt(cov[0, 0] + cov[1, 1]),
        inside=truth_offset @ np.linalg.solve(cov, truth_offset) < INSIDE_95,
        cov=cov)



# Με buildings ανοιχτά η αρχή είναι φαρδύτερη (pos_sigma_buildings· εξήγηση στην αρχή του αρχείου).
pos_sigma = cfg.pos_sigma_buildings if cfg.buildings else cfg.pos_sigma
gps_sigma = cfg.gps_sigma
velocity_sigma = VELOCITY_SIGMA if cfg.velocity_sigma is None else cfg.velocity_sigma
turn_rate_sigma = TURN_RATE_SIGMA if cfg.turn_rate_sigma is None else cfg.turn_rate_sigma
lane_sigma = cfg.lane_sigma
duration = 0.05

# Το λάθος κλίμακας των τροχών μέσα στο φίλτρο (3 Δεκ 2026). Διακόπτης wheel_scale_learn, ανά δέκτη στο config.yaml.
# Ο «κόσμος» (πιο κάτω) βάζει στους τροχούς ένα ΣΤΑΘΕΡΟ λάθος κλίμακας k σε κάθε διαδρομή. Χωρίς αυτό, το φίλτρο το
# περνάει για τυχαίο θόρυβο κάθε βήματος, που ισοφαρίζεται με τον χρόνο, ενώ το σταθερό λάθος μαζεύεται. Έτσι, με k ≠ 0,
# το φίλτρο μένει πίσω ή πάει μπροστά στον δρόμο, και είναι πιο σίγουρο απ' όσο πρέπει. F9P, νέος θόρυβος GPS,
# 9 καταγραφές × 10 seeds: η αλήθεια ήταν μέσα στο 95% του απλώματος μόνο το 84% του χρόνου, σχεδόν μόνο κατά μήκος.
# Με τον διακόπτη ανοιχτό, κάθε σωματίδιο έχει 4η στήλη: το δικό του k. Ξεκινάει τυχαίο, με τυπικό μέγεθος από τις
# πηγές (wheel_scale_sigma, το ίδιο νούμερο με τον «κόσμο», όπως με το bias του γυροσκοπίου). ΔΕΝ ξεκινάει από την
# τιμή που έβγαλαν τα ζάρια του κόσμου. Τα σωματίδια με σωστό k μένουν κοντά στο GPS και στις λωρίδες και επιβιώνουν
# στα resample, οπότε το φίλτρο «μαθαίνει» το k όσο οδηγεί.
# wheel_step_sigma: σε κάθε βήμα το k κάθε σωματιδίου αλλάζει λίγο στην τύχη. Αλλιώς, μετά από πολλά resample, όλα τα
# σωματίδια καταλήγουν με το ίδιο k και αυτό δεν διορθώνεται πια. Μέγεθος: σε wheel_scale_drift δευτερόλεπτα η αλλαγή
# φτάνει όσο το τυπικό k (επιλογή, όχι ρύθμιση σε καταγραφές).
# Αποτελέσματα (νέος θόρυβος GPS, πλήρες φίλτρο = λωρίδες από τον ανιχνευτή + πυξίδα, 9 καταγραφές × 10 seeds):
#   F9P: η αλήθεια μέσα στο 95% του απλώματος 84 → 93% του χρόνου, διάμεσο λάθος 0,64 → 0,50 m, σωστή λωρίδα ίδια.
#     Στο τέλος το k του φίλτρου απέχει ~0,07% από του κόσμου. Έλεγχος ότι δεν «κλέβει»: με το k του κόσμου επίτηδες
#     ±2% (4 φορές το τυπικό) το βρίσκει κι αυτό, αλλά σε ~10 λεπτά· χωρίς τη μάθηση η αλήθεια ήταν μέσα μόνο ~10%.
#   M8T: χειρότερα (μέσα 83 → 77%, σωστή λωρίδα 89,5 → 83%). Το φίλτρο του M8T σχεδόν δεν ακούει το GPS (gps_sigma 200),
#     άρα δεν έχει κάτι που να του λέει πόσο προχώρησε στον δρόμο, και το k δεν μαθαίνεται.
#   Απόφαση 3 Δεκ 2026: ανοιχτό στον F9P, κλειστό (προς το παρόν) στον M8T. Κλειστό = το φίλτρο ακριβώς όπως πριν.
wheel_prior = cfg.wheel_scale_sigma if cfg.wheel_scale_learn else None
wheel_step_sigma = cfg.wheel_scale_sigma * np.sqrt(duration / cfg.wheel_scale_drift)

# Θόρυβος γυροσκοπίου: ο «κόσμος», ΟΧΙ το φίλτρο (το φίλτρο δεν τα ξέρει αυτά, έχει το δικό του turn_rate_sigma).
# Xsens MTi-10 (το IMU του UrbanNav), datasheet MTi 10-series σελ. 2:
#   noise density 0.03 °/s/√Hz      → τυχαίο λάθος σε κάθε μέτρηση στα 20 Hz: 0.03·√20 ≈ 0.13 °/s
#   in-run bias stability 18 °/h    → bias, ΣΤΑΘΕΡΟ σε όλη τη διαδρομή (απλοποίηση)
# Το αρχικό bias (0.2 °/s) θεωρούμε ότι αφαιρέθηκε με βαθμονόμηση, με το αυτοκίνητο σταματημένο πριν ξεκινήσει.
gyro_noise_sigma = np.radians(cfg.gyro_noise_density * np.sqrt(20))   # rad/s
gyro_bias_sigma = np.radians(cfg.gyro_bias_stability / 3600)   # rad/s (18 μοίρες την ώρα → ανά δευτερόλεπτο)
gyro_bias = np.random.normal(0, gyro_bias_sigma)    # μία φορά, για όλη τη διαδρομή

# Θόρυβος ταχύτητας (αισθητήρες τροχών): επίσης ο «κόσμος», ΟΧΙ το φίλτρο (το φίλτρο έχει το δικό του velocity_sigma).
# Gao 2007 (διδακτορικό, Calgary, UCGE 20255; ελέγχθηκε 10 Δεκ 2026): σ. 37–38, εξ. 3.6: τυπικό λάθος του αισθητήρα
# τροχών 3,2 cm/s, μετρημένο σε πραγματικό αυτοκίνητο απέναντι σε GPS, με δείγματα στα 20 Hz (όπως εμείς)·
# συμπεράσματα σ. 191: «3–5 cm/s». Εμείς 5 cm/s, το πάνω άκρο. (Η παλιά παραπομπή «Gao, Petovello & Cannon 2006,
# ION NTM, Πίνακας 2» δεν βρέθηκε, ούτε στη βιβλιογραφία του διδακτορικού.)
# Όταν το αυτοκίνητο στέκεται, ο τροχός δεν γυρίζει, άρα η μέτρηση είναι ακριβώς 0.
speed_noise_sigma = cfg.speed_noise    # m/s
stopped_speed = 0.01        # m/s: κάτω από αυτό θεωρούμε ότι στέκεται (το CARLA τότε δίνει < 0.0001, όχι ακριβώς 0)
# Λάθος κλίμακας (αλλαγή 9 Νοε 2026): μετρημένη = (1 + k) × αληθινή. Η ακτίνα του λάστιχου αλλάζει με τη φθορά, την
# πίεση, το φορτίο και τη θερμοκρασία, οπότε οι τροχοί μετράνε λίγο λάθος την ταχύτητα. Το k είναι ΣΤΑΘΕΡΟ σε κάθε
# διαδρομή (Gao 2007, διδακτορικό, Calgary, UCGE 20255, §5.3 σ. 75: «random constant»· μέγεθος δεν δίνει) και τυχαίο,
# με τυπική απόκλιση 0,5% (≈95% των διαδρομών μέσα σε ±1%). Πηγές για το μέγεθος (ελέγχθηκαν 9 Δεκ 2026):
#   Stephen 2000 (MSc, Calgary), Πίνακας 3.7 σ. 80: η ακτίνα αλλάζει ~1 mm ανά psi πίεσης, ~5 mm με τη φθορά,
#     ~1 mm ανά 100 kg φορτίο, δηλαδή με ακτίνα ~0,31 m ≈ 0,3% ανά psi και 1,6–3% για όλη τη φθορά (δικός μας
#     υπολογισμός)· σ. 132: η κλίμακα άλλαξε πάνω από 1% μετά από ρύθμιση της πίεσης.
#   Carlson 2004 (διδακτορικό, Stanford), σ. 32: η ακτίνα αλλάζει λιγότερο από 1 mm (~0,3%) για 20% αλλαγή πίεσης.
#   Οι δύο διαφωνούν για την πίεση. Καμία πηγή δεν δίνει πώς μοιράζεται το λάθος ανάμεσα σε διαδρομές:
#   ⚠️ το 0,5% είναι δική μας επιλογή μέσα σε αυτά τα μεγέθη. Δικά του «ζάρια» ([seed, 4]). Με --wheel-scale δίνεις σταθερή τιμή (για τα πειράματα: 0, ±1%, ±2%).
if cfg.wheel_scale is not None:
    wheel_scale = cfg.wheel_scale
else:
    wheel_scale = np.random.default_rng([cfg.seed, 4]).normal(0, cfg.wheel_scale_sigma)

estimates = []
truths = []
gps_fixes = []

particles = None

# Ο θόρυβος GPS έχει δικά του «ζάρια», με το ίδιο seed. warm_start: ρεαλιστική πρώτη μέτρηση (αλλαγή 7 Νοε 2026):
# το αργό λάθος του GPS ξεκινάει από τη συνηθισμένη του τιμή, όχι από 0 (βλ. GpsNoise στο gps_noise_v2.py).
# Με gps_zones false όλη η πόλη έχει το ίδιο επίπεδο (gps_level), χωρίς ζώνες.
zones = ZONES if cfg.gps_zones else [dict(name="whole town", x_min=-1e9, x_max=1e9, y_min=-1e9, y_max=1e9, level=cfg.gps_level)]
# Άλλη πόλη (--town, 13 Δεκ 2026): οι ζώνες με το χέρι (ZONES) είναι συντεταγμένες του Town10, άρα δεν ισχύουν. Μόνο
# το μοντέλο profile, που παίρνει τις ζώνες από τα κτήρια (<town>_canyon.npz)· χωρίς γέφυρα χωρίς σήμα.
if cfg.town != "town10":
    if cfg.gps_model != "profile":
        raise SystemExit("Σε άλλη πόλη μόνο --gps-model profile (οι ζώνες του v2 είναι του Town10).")
    zones = [dict(name="whole town", x_min=-1e9, x_max=1e9, y_min=-1e9, y_max=1e9, level="MODERATE")]
# gps_model (29 Νοε 2026): v2 = το παλιό μοντέλο· profile = το νέο από το profiling του UrbanNav (gps_noise_profile.py),
# με ζώνες από τα κτήρια (εκεί δεν χρειάζεται warm_start: ξεκινάει πάντα «ζεστό»). Η γέφυρα (NO_SIGNAL) ίδια και στα δύο.
if cfg.gps_model == "profile":
    from gps_noise_profile import ProfileGpsNoise
    receiver = ProfileGpsNoise(cfg.receiver, seed=cfg.seed, scenario=cfg.gps_scenario, zones=zones)
else:
    receiver = GpsNoise(cfg.receiver, seed=cfg.seed, zones=zones, warm_start=cfg.gps_warm_start)

# Η πυξίδα του «κόσμου» (compass_noise.py): αργό λάθος, ίδιο σε όλη την πόλη (δεν ακολουθεί τις ζώνες του GPS).
# Δικά της «ζάρια» ([seed, 5]). Το φίλτρο ξέρει μόνο το compass_sigma του, όχι το λάθος που έβγαλαν τα ζάρια.
compass_world = None
compass_sigma = np.radians(cfg.compass_sigma)   # rad
if cfg.compass:
    compass_world = CompassNoise(seed=[cfg.seed, 5], sigma=cfg.compass_noise_sigma, tau=cfg.compass_noise_tau)
compass_errors = []        # το λάθος της πυξίδας σε κάθε μέτρηση (για την εκτύπωση στο τέλος)

# Η κάμερα λωρίδων του «κόσμου» (lane_camera.py): μετράει στην ΑΛΗΘΙΝΗ θέση, με λάθος 15 cm + σταθερό λάθος.
# Δικά της «ζάρια», με το ίδιο seed. 10 εικόνες τη στιγμή = κάθε 2ο βήμα της καταγραφής (20 Hz).
# Με --lane-source detector: οι μετρήσεις του πραγματικού ανιχνευτή (drives/<καταγραφή>_lanes.csv), με το ίδιο λάθος.
camera = None
camera_settings = {name[len("camera_"):]: value for name, value in vars(cfg).items() if name.startswith("camera_")}
if cfg.lanes:
    if cfg.lane_source == "fake":
        camera = FakeLaneCamera(seed=cfg.seed, **camera_settings)
    else:
        camera = DetectorLaneCamera(csv_path, seed=cfg.seed, **camera_settings)
heading_gate = cfg.heading_gate
lane_measurements = 0      # πόσες εικόνες είδαν τουλάχιστον μία γραμμή (για την εκτύπωση στο τέλος)
lane_images = 0            # πόσες εικόνες συνολικά

# Η κάμερα κτηρίων του «κόσμου» (building_camera.py, 4 Δεκ 2026): για τώρα ψεύτικη, μετράει στην ΑΛΗΘΙΝΗ θέση.
# Δικά της «ζάρια» ([seed, 6]). Ο χάρτης κτηρίων φορτώνεται μόνο με τον διακόπτη ανοιχτό.
depth_camera = None
building_seen = []         # ανά μέτρηση: τι μέρος των ακτίνων είδε κτήριο (για την εκτύπωση στο τέλος)
# Με --building-source detector: οι μετρήσεις του πραγματικού ανιχνευτή (drives/<καταγραφή>_buildings.csv), μόνο στις
# στιγμές που έχουν εικόνα βάθους (1 τη στιγμή), με το ίδιο λάθος απόστασης.
if cfg.buildings:
    from building_camera import DetectorBuildingCamera, FakeBuildingCamera
    from building_map import camera_rays
    if cfg.building_depth_map:            # χάρτης LiDAR + χάρτης κάμερας βάθους (κτήρια που λείπουν από το LiDAR)
        import building_map
        building_map.use_depth_map()
    if cfg.building_source == "fake":
        depth_camera = FakeBuildingCamera(cfg.seed, cfg.building_range_noise, cfg.building_miss, cfg.building_max_range,
                                          cfg.building_ray_step)
    else:
        depth_camera = DetectorBuildingCamera(csv_path, cfg.seed, cfg.building_range_noise, cfg.building_max_range,
                                              cfg.building_ray_step, cfg.building_seg_miss, cfg.building_seg_false,
                                              cfg.building_range_outlier, cfg.camera_calib_angle, cfg.camera_calib_pos)

view = None   # το παράθυρο του --show
if cfg.show:
    from pf_view import open_view, update_view
    view = open_view(cfg.receiver)
last_fix, last_fix_time = None, 0.0   # η τελευταία μέτρηση GPS και πότε ήρθε (για το --show)
stopped_gyro_sum = 0.0     # άθροισμα των μετρήσεων του γυροσκοπίου όταν οι τροχοί λένε 0 (για το bias)
stopped_gyro_count = 0     # πόσες τέτοιες μετρήσεις

# Χρόνος (--timing, 20 Νοε 2026): πόσο κρατάει κάθε κομμάτι του βήματος του φίλτρου. Μετράει μόνο το φίλτρο, όχι τον
# «κόσμο» (θόρυβος GPS, πυξίδας) ούτε τη ζωγραφική του --show. Οι μετρήσεις των καμερών (λωρίδες, κτήρια) μετριούνται
# χωριστά: στην πραγματικότητα τις βγάζει ο ανιχνευτής, όχι το φίλτρο.
FILTER_PARTS = ["πρόβλεψη", "GPS", "πυξίδα", "κτήρια", "λωρίδες", "δρόμος", "εκτίμηση"]
step_parts = []            # ένα λεξικό ανά βήμα: κομμάτι → δευτερόλεπτα
metrics_log = []           # ανά βήμα: χρόνος, λάθος, κατά μήκος, εγκάρσια, άπλωμα, μέσα στο 95%


def lap(part, name, t):
    """Γράφει στο part πόσο κράτησε το κομμάτι name από τη στιγμή t και επιστρέφει την τωρινή στιγμή."""
    now = timer.perf_counter()
    part[name] = now - t
    return now


used_in_stop = set()      # ποιοι αισθητήρες χρησιμοποιήθηκαν ήδη στην τωρινή στάση (stop_skip_*)
w_slow = w_fast = None    # ανάκαμψη (recover): οι δύο μέσοι όροι του ταιριάσματος των κτηρίων
recent_fix = recent_yaw = None
recovered = 0             # πόσα σωματίδια ξαναρίχτηκαν συνολικά
for i in range(len(data)):
    velocity = data["vel"][i]
    gt_x = data["gt_x"][i]
    gt_y = data["gt_y"][i]
    gt_yaw = data["gt_yaw"][i]
    turn_rate = data["gyro_z"][i] + gyro_bias + np.random.normal(0, gyro_noise_sigma)   # μετρημένο, όχι τέλειο

    # Μετρημένη ταχύτητα (για το φίλτρο). Η αληθινή velocity μένει για τον θόρυβο του GPS, που είναι ο «κόσμος».
    if velocity < stopped_speed:
        measured_velocity = 0
    else:
        measured_velocity = (1 + wheel_scale) * velocity + np.random.normal(0, speed_noise_sigma)

    if i % 20 == 0:
        fix = receiver.step(gt_x, gt_y, gt_yaw, velocity)
    else:
        fix = None

    # Bias του γυροσκοπίου: το φίλτρο το εκτιμά μόνο από τους δικούς του αισθητήρες (τροχοί + γυροσκόπιο),
    # όχι από το gyro_bias του «κόσμου», που δεν το ξέρει.
    if measured_velocity == 0:
        stopped_gyro_sum += turn_rate
        stopped_gyro_count += 1
    estimated_gyro_bias = stopped_gyro_sum / (stopped_gyro_count + STANDSTILL_WEIGHT)
    corrected_turn_rate = turn_rate - estimated_gyro_bias

    # Πυξίδα: 1 μέτρηση το δευτερόλεπτο. Στο CARLA compass − 90° = αληθινό yaw (ελεγμένο στις καταγραφές)·
    # ο «κόσμος» της προσθέτει το αργό λάθος του.
    measured_yaw = None
    if compass_world is not None and i % cfg.compass_every == 0:
        measured_yaw = compass_world.step(data["compass"][i] - np.pi / 2)
        compass_errors.append(compass_world.error)

    if particles is None:
        if fix is not None:
            if cfg.compass_start and measured_yaw is not None:
                particles = create_particles(fix[0], fix[1], pos_sigma, N, measured_yaw, compass_sigma, wheel_sigma=wheel_prior)
            else:
                particles = create_particles(fix[0], fix[1], pos_sigma, N, wheel_sigma=wheel_prior)
        continue
    part, t = {}, timer.perf_counter()
    particles = predict(particles, measured_velocity, duration, velocity_sigma, corrected_turn_rate, turn_rate_sigma,
                        wheel_step_sigma)
    t = lap(part, "πρόβλεψη", t)
    # Στάσεις (6 Δεκ 2026, διακόπτες stop_skip_cameras / stop_skip_gps): όταν το αυτοκίνητο στέκεται, κάθε αισθητήρας
    # χρησιμοποιείται ΜΙΑ φορά ανά στάση. Η ίδια εικόνα / το ίδιο αργό λάθος του GPS ξανά και ξανά δεν είναι νέα
    # πληροφορία· αλλιώς το φίλτρο, μετά από ένα λεπτό στάση, είναι σίγουρο σαν να είχε 60 ανεξάρτητες μετρήσεις.
    stopped = measured_velocity == 0
    if not stopped:
        used_in_stop = set()
    skip_cameras = cfg.stop_skip_cameras and stopped
    skip_gps = cfg.stop_skip_gps and stopped
    if fix is not None:
        gps_fixes.append((fix[0], fix[1], gt_x, gt_y))
        recent_fix = fix
    if measured_yaw is not None:
        recent_yaw = measured_yaw
    if fix is not None and not (skip_gps and "gps" in used_in_stop):
        if skip_gps:
            used_in_stop.add("gps")
        weights = update(particles, fix[0], fix[1], gps_sigma)
        particles, weights = resample(particles, weights)
        t = lap(part, "GPS", t)
    if measured_yaw is not None and not (skip_gps and "compass" in used_in_stop):
        if skip_gps:
            used_in_stop.add("compass")
        weights = compass_update(particles, measured_yaw, compass_sigma)
        particles, weights = resample(particles, weights)
        t = lap(part, "πυξίδα", t)
    # Ψεύτικη: κάθε BUILDING_EVERY βήματα, στην αληθινή θέση (κόσμος). Ανιχνευτής: όποτε το frame έχει εικόνα βάθους.
    measured_ranges = None
    if depth_camera is not None and cfg.building_source == "fake" and i % BUILDING_EVERY == 0:
        measured_ranges = depth_camera.measure(gt_x, gt_y, np.radians(gt_yaw))
    elif depth_camera is not None and cfg.building_source == "detector":
        measured_ranges = depth_camera.measure(gt_x, gt_y, np.radians(gt_yaw), frame=int(data["frame"][i]))
    if measured_ranges is not None and not (skip_cameras and "buildings" in used_in_stop):
        if skip_cameras:
            used_in_stop.add("buildings")
        building_seen.append(np.mean(~np.isnan(measured_ranges)))
        t = lap(part, "κτήρια (μέτρηση)", t)
        weights, fit = building_update(particles, measured_ranges)
        particles, weights = resample(particles, weights)
        if cfg.recover:
            # Ανάκαμψη (6 Δεκ 2026, augmented MCL: Thrun, Burgard, Fox 2005, §8.3.5, Table 8.3). Δύο μέσοι όροι του πόσο
            # καλά ταιριάζει η μέτρηση των κτηρίων: αργός (w_slow) και γρήγορος (w_fast). Αν ο γρήγορος πέσει κάτω από
            # τον αργό, το σύννεφο μάλλον είναι σε λάθος μέρος, και ένα μέρος του (1 − w_fast / w_slow) ξαναρίχνεται
            # φαρδιά γύρω από το τελευταίο GPS (recover_spread m), με κατεύθυνση από την πυξίδα.
            w_slow = fit if w_slow is None else w_slow + cfg.recover_slow * (fit - w_slow)
            w_fast = fit if w_fast is None else w_fast + cfg.recover_fast * (fit - w_fast)
            ratio = w_fast / w_slow          # recover_ratio: ξαναρίχνει μόνο όταν πέσει κάτω από αυτό (1 = όπως ο Thrun)
            n_new = int(N * (1.0 - ratio)) if ratio < cfg.recover_ratio else 0
            if n_new > 0 and recent_fix is not None:
                pick = np.random.choice(N, n_new, replace=False)
                particles[pick, 0] = np.random.normal(recent_fix[0], cfg.recover_spread, n_new)
                particles[pick, 1] = np.random.normal(recent_fix[1], cfg.recover_spread, n_new)
                if recent_yaw is not None:
                    particles[pick, 2] = np.random.normal(recent_yaw, compass_sigma, n_new)
                recovered += n_new
        t = lap(part, "κτήρια", t)
    if camera is not None and i % LANE_EVERY == 0:
        # Η ψεύτικη κάμερα μετράει στην αληθινή θέση (κόσμος)· ο ανιχνευτής χρησιμοποιεί μόνο το frame της εικόνας.
        frame = int(data["frame"][i]) if "frame" in data.dtype.names else i   # οι καταγραφές πριν τις 30 Οκτ δεν έχουν frame
        measured_left, measured_right = camera.measure(gt_x, gt_y, np.radians(gt_yaw), frame=frame)
        left_type, right_type, lane_angle = camera.measure_type_and_angle(gt_x, gt_y, np.radians(gt_yaw), frame=frame)
        if not cfg.lane_type:
            left_type = right_type = None
        if not cfg.lane_angle:
            lane_angle = None
        lane_images += 1
        t = lap(part, "κάμερα (μέτρηση)", t)
        # Έχει βρει το φίλτρο την κατεύθυνσή του; (πόσο «μαζεμένες» είναι οι κατευθύνσεις των particles)
        heading_known = np.hypot(np.mean(np.cos(particles[:, 2])), np.mean(np.sin(particles[:, 2]))) >= heading_gate
        if (measured_left is not None or measured_right is not None) and heading_known \
                and not (skip_cameras and "lanes" in used_in_stop):
            if skip_cameras:
                used_in_stop.add("lanes")
            lane_measurements += 1
            weights = lane_update(particles, measured_left, measured_right, lane_sigma, left_type, right_type, lane_angle)
            particles, weights = resample(particles, weights)
            particles[:, 0] += np.random.normal(0, LANE_JITTER, N)
            particles[:, 1] += np.random.normal(0, LANE_JITTER, N)
        t = lap(part, "λωρίδες", t)
    if cfg.road and i % ROAD_EVERY == 0:
        weights = road_update(particles, ROAD_SIGMA)
        if weights is not None:
            particles, weights = resample(particles, weights)
        t = lap(part, "δρόμος", t)
    est_x, est_y, est_yaw = estimate(particles)
    t = lap(part, "εκτίμηση", t)
    step_parts.append(part)
    estimates.append((est_x, est_y, est_yaw))
    truths.append((gt_x, gt_y, np.radians(gt_yaw)))

    time = data["sim_time"][i] - data["sim_time"][0]   # s από την αρχή της καταγραφής
    metrics = step_metrics(particles, est_x, est_y, gt_x, gt_y, np.radians(gt_yaw))
    metrics_log.append((time, metrics["error"], metrics["along"], metrics["cross"], metrics["spread"], metrics["inside"]))
    if fix is not None:
        last_fix, last_fix_time = fix, time
    if view is not None and time >= cfg.start * 60:
        if not update_view(view, particles, (gt_x, gt_y), (est_x, est_y), last_fix, last_fix_time, time, metrics):
            view = None   # έκλεισες το παράθυρο: το φίλτρο συνεχίζει χωρίς ζωγραφική

estimates = np.array(estimates)
truths = np.array(truths)
gps_fixes = np.array(gps_fixes)

#---------filter error------------

diff_x = estimates[:, 0] - truths[:, 0]
diff_y = estimates[:, 1] - truths[:, 1]
filter_error = np.sqrt(diff_x**2 + diff_y**2)

#----------gps error---------------

diff_x = gps_fixes[:, 0] - gps_fixes[:, 2]
diff_y = gps_fixes[:, 1] - gps_fixes[:, 3]
gps_error = np.sqrt(diff_x**2 + diff_y**2)

#----------print--------------------
print("δέκτης:", cfg.receiver)
print("φίλτρο: μέσο", round(np.mean(filter_error), 2), "m, μέγιστο", round(np.max(filter_error), 2), "m")
print("gps: μέσο", round(np.mean(gps_error), 2), "m, μέγιστο", round(np.max(gps_error), 2), "m")
# Λάθος κατεύθυνσης του φίλτρου (15 Νοε 2026): εκτίμηση − αλήθεια, τυλιγμένο στο −180°…+180°.
heading_error = np.abs(np.degrees(np.arctan2(np.sin(estimates[:, 2] - truths[:, 2]), np.cos(estimates[:, 2] - truths[:, 2]))))
print("κατεύθυνση: διάμεσο λάθος", round(float(np.median(heading_error)), 1), "°, στο 95% του χρόνου κάτω από",
      round(float(np.percentile(heading_error, 95)), 1), "°")
if compass_world is not None:
    print("πυξίδα: τυπικό λάθος", round(float(np.degrees(np.sqrt(np.mean(np.square(compass_errors))))), 1),
          "°, μέγιστο", round(float(np.degrees(np.max(np.abs(compass_errors)))), 1), "°")
# Σωστή λωρίδα (11 Νοε 2026): το ζητούμενο της διπλωματικής είναι «να ξέρουμε σε ποια λωρίδα είμαστε».
# Στη θέση της ΑΛΗΘΕΙΑΣ παίρνουμε από τον χάρτη το κέντρο και την κατεύθυνση της λωρίδας. Η εκτίμηση είναι στη σωστή
# λωρίδα αν απέχει από αυτό το κέντρο, κάθετα στον δρόμο, λιγότερο από μισό πλάτος λωρίδας (1,75 m).
# Μετράμε μόνο εκτός διασταυρώσεων (εκεί οι λωρίδες διασταυρώνονται και δεν έχει νόημα).
_, lane_index = nearest_lane_point(truths[:, 0], truths[:, 1])
true_lane = LANES[lane_index]
true_lane_yaw = np.radians(true_lane["yaw"])
side_error = np.abs(-(estimates[:, 0] - true_lane["x"]) * np.sin(true_lane_yaw)
                    + (estimates[:, 1] - true_lane["y"]) * np.cos(true_lane_yaw))
outside_junctions = ~true_lane["is_junction"]
print("σωστή λωρίδα:", round(100 * np.mean(side_error[outside_junctions] < 1.75), 1),
      "% του χρόνου (εκτός διασταυρώσεων), πλάγιο λάθος διάμεσο", round(float(np.median(side_error[outside_junctions])), 2), "m")
# Εκτός δρόμου (3 Δεκ 2026): πόσο συχνά η εκτίμηση ήταν έξω από τις λωρίδες του χάρτη (π.χ. μέσα σε κτήριο), με ή χωρίς
# τον περιορισμό δρόμου. Η αλήθεια δεν βγαίνει ποτέ έξω (βλ. ROAD_EVERY).
estimate_outside = outside_lanes(estimates[:, 0], estimates[:, 1])
print(f"εκτός δρόμου: η εκτίμηση ήταν έξω από τις λωρίδες του χάρτη το {100 * np.mean(estimate_outside > 0):.1f}% "
      f"του χρόνου, το πολύ {estimate_outside.max():.1f} m έξω")

# Μετρικές απέναντι στην αλήθεια (27 Νοε 2026)
m_time, m_err, m_along, m_cross, m_spread, m_inside = np.array(metrics_log, dtype=float).T
print(f"θέση: μέσο {m_err.mean():.2f} m, διάμεσο {np.median(m_err):.2f} m, RMSE {np.sqrt(np.mean(m_err ** 2)):.2f} m, "
      f"στο 95% του χρόνου κάτω από {np.percentile(m_err, 95):.2f} m, μέγιστο {m_err.max():.2f} m")
for name, values, sign in (("κατά μήκος", m_along, "+ = μπροστά από το αυτοκίνητο"), ("εγκάρσια", m_cross, "+ = δεξιά")):
    print(f"{name}: διάμεσο |λάθος| {np.median(np.abs(values)):.2f} m, στο 95% κάτω από {np.percentile(np.abs(values), 95):.2f} m, "
          f"μέσο με πρόσημο {values.mean():+.2f} m ({sign})")
print(f"ειλικρίνεια: η αλήθεια ήταν μέσα στο 95% του απλώματος το {100 * m_inside.mean():.1f}% του χρόνου (σωστό: κοντά στο 95%)· "
      f"άπλωμα διάμεσο {np.median(m_spread):.2f} m, λάθος διάμεσο {np.median(m_err):.2f} m")
wrong = (m_err > WRONG_ERROR) & (m_spread < WRONG_SPREAD)
longest = run = 0
for k in range(len(wrong)):
    run = run + 1 if wrong[k] else 0
    longest = max(longest, run)
print(f"σίγουρο αλλά λάθος (λάθος > {WRONG_ERROR:g} m, άπλωμα < {WRONG_SPREAD:g} m): {100 * wrong.mean():.1f}% του χρόνου, "
      f"μεγαλύτερο επεισόδιο {longest * duration:.0f} s")
hold = int(round(FOUND_HOLD / duration))
good = m_err < FOUND_ERROR
found = next((k for k in range(len(good) - hold + 1) if good[k:k + hold].all()), None)
print(f"βρήκε τη θέση (λάθος < {FOUND_ERROR:g} m για {FOUND_HOLD:g} s συνέχεια): "
      + ("δεν τη βρήκε" if found is None else f"στα {m_time[found]:.0f} s από την αρχή της καταγραφής"))
if camera is not None:
    print("κάμερα λωρίδων: χρησιμοποιήθηκε σε", round(100 * lane_measurements / lane_images), "% των εικόνων (1 τη στιγμή)")
if depth_camera is not None:
    print(f"κάμερα κτηρίων: οι ακτίνες είδαν κτήριο το {100 * np.mean(building_seen):.0f}% των φορών (1 μέτρηση τη στιγμή)")
if cfg.recover:
    print(f"ανάκαμψη: ξαναρίχτηκαν {recovered} σωματίδια συνολικά")
if cfg.wheel_scale_learn:
    print(f"τροχοί: λάθος κλίμακας του κόσμου {100 * wheel_scale:+.2f}%, το φίλτρο το βρήκε {100 * np.mean(particles[:, 3]):+.2f}% "
          f"(άπλωμα των σωματιδίων {100 * np.std(particles[:, 3]):.2f}%)")

if cfg.timing:
    total = np.array([sum(v for k, v in p.items() if k in FILTER_PARTS) for p in step_parts]) * 1000   # ms ανά βήμα
    print(f"χρόνος του φίλτρου σε αυτόν τον υπολογιστή ({N} σωματίδια, {len(total)} βήματα των 0,05 s):")
    for name in FILTER_PARTS + ["κάμερα (μέτρηση)", "κτήρια (μέτρηση)"]:
        ms = np.array([p[name] for p in step_parts if name in p]) * 1000
        if len(ms):
            print(f"  {name:<17} {ms.mean():7.3f} ms κάθε φορά, τρέχει στο {100 * len(ms) / len(total):3.0f}% των βημάτων")
    print(f"  ένα βήμα:  μέσο {total.mean():.3f} ms, στο 99% κάτω από {np.percentile(total, 99):.3f} ms, "
          f"χειρότερο {total.max():.3f} ms (διαθέσιμα: 50 ms)")
    print(f"  ανά σωματίδιο: {1000 * total.mean() / N:.3f} μs (μέσο βήμα / {N})")
    print(f"  πιο γρήγορα από τον πραγματικό χρόνο: {50 / total.mean():.0f} φορές")

cfg.velocity_sigma, cfg.turn_rate_sigma, cfg.wheel_scale = velocity_sigma, turn_rate_sigma, wheel_scale   # ό,τι ίσχυσε τελικά
print_settings(cfg)


# particles = create_particles(10, 20, 3, N)
# particles = predict(particles, 5, 1, 0.5, 0.1, 0.02)
# weights = update(particles, 14, 24, 3)
# particles, weights =resample(particles, weights)
# est_x, est_y, est_yaw = estimate(particles)
# print(est_x, est_y, np.degrees(est_yaw))

