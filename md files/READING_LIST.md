# Reading List

Πηγές/άρθρα που έχουν προταθεί για διάβασμα κατά τη διάρκεια της διπλωματικής, με ημερομηνία που συζητήθηκαν. Νεότερα πρώτα.

---

## 2026-12-13 — Πηγές που χρησιμοποιεί ο κώδικας (Οκτ–Δεκ 2026) και δεν ήταν σημειωμένες εδώ

Μαζεύτηκαν από τα σχόλια του κώδικα και του `config.yaml`. Η ακριβής θέση (σελίδα / πίνακας) είναι γραμμένη και δίπλα στην πηγή μέσα στον κώδικα· όσες ελέγχθηκαν στις 9 Δεκ είναι και στο `assumption_sources_2026-12-09.json`. ⚠️ = διαβάστηκε μόνο εν μέρει.

**Τροχοί, γυροσκόπιο, πυξίδα**
- **Gao, J. (2007).** *Development of a Precise GPS/INS/On-Board Vehicle Sensors Integrated Vehicular Positioning System.* PhD, Univ. of Calgary, UCGE 20255 — https://www.ucalgary.ca/engo_webdocs/MEC/07.20255.JianchenGao.pdf — σ. 37–38 εξ. 3.6: θόρυβος τροχών 3,2 cm/s στα 20 Hz· σ. 191: 3–5 cm/s· §5.3 σ. 75: λάθος κλίμακας = σταθερό ανά διαδρομή.
- **Stephen, J. (2000).** MSc, Univ. of Calgary, UCGE 20140 — https://www.ucalgary.ca/engo_webdocs/GL/00.20140.JStephen.pdf — Πίν. 3.7 σ. 80 (ακτίνα τροχού: πίεση, φθορά, φορτίο)· σ. 132 (κλίμακα >1% μετά από ρύθμιση πίεσης).
- **Carlson, C. R. (2004).** *Estimation with Applications for Automobile Dead Reckoning and Control.* PhD, Stanford — https://ddl.stanford.edu/sites/g/files/sbiybj25996/files/media/file/2004_thesis_carlson_estimation_with_applications_for_automobile_dead_reckoning_control_0.pdf — σ. 32: ακτίνα < 1 mm για 20% αλλαγή πίεσης.
- **Xsens MTi-10 series, leaflet (Rev. D, 2017)** — https://platformselect.autonomoustuff.com/wp-content/uploads/2019/05/mti-10-series-whitelabel.pdf — σ. 2: γυροσκόπιο 0,03 °/s/√Hz, bias stability 18 °/h.
- **Godha, S. (2006).** MSc, Univ. of Calgary, UCGE 20239 — https://www.ucalgary.ca/engo_webdocs/MEC/06.20239.SGodha.pdf — Παράρτημα A, Πίν. A.1 σ. 208: πυξίδα στην πόλη 6,5° (στάση) / 8,5° (κίνηση).
- ⚠️ **Wu & Wang (2019).** J. Navigation 72 (διαταραχές πυξίδας σε αυτοκίνητο, μόνο η περίληψη) — https://www.cambridge.org/core/journals/journal-of-navigation/article/adaptive-antidisturbance-method-for-magnetometer-and-ins-integration-in-a-road-vehicle/F7210028F8EFD21B6F075AC5471A5936
- **"Do We Still Need to Work on Odometry for Autonomous Driving?"** (ICRA 2025 workshop), arXiv 2505.04438 — https://arxiv.org/pdf/2505.04438 — §IV-B.3: ολίσθηση σε κανονική οδήγηση ~0,14% της ταχύτητας· Πίν. I/III: dead reckoning ~0,2% της απόστασης.
- **Niu et al., Wheel-INS**, arXiv 1912.07805 — https://arxiv.org/pdf/1912.07805 — Πίν. III: ODO/INS 1,1–1,6% της απόστασης (για τους περιορισμούς).

**GPS**
- **Mohamed (1999)**, IAE (προσαρμοστικό φίλτρο Kalman) — δοκιμάστηκε και απορρίφθηκε (σχόλιο στο particle_filter.py). ⚠️ πλήρης αναφορά να συμπληρωθεί.
- **u-blox ZED-F9P Integration Manual (UBX-18010802)** — https://cdn.sparkfun.com/assets/learn_tutorials/2/7/8/1/ZED-F9P_IntegrationManual_UBX-18010802.pdf — §3.2.3, §3.12.3: η λύση βγαίνει λίγο μετά, χωρίς νούμερο σε ms.
- **u-blox 8 / M8 Receiver Description (UBX-13003221)** — https://cdn.sparkfun.com/assets/0/9/4/3/5/u-blox8-M8_ReceiverDescrProtSpec__UBX-13003221__Public.pdf

**Λωρίδες**
- **Tao (2016)** — σ. 141: λάθος απόστασης από τη γραμμή (Mobileye ~10–22 cm). ⚠️ πλήρης αναφορά να συμπληρωθεί.
- **CLRNet** (Zheng et al., 2022), arXiv 2203.10350 — https://arxiv.org/abs/2203.10350 — Πίν. 1 (CULane): F1 κανονικές 93,3, νύχτα 75,1, σύνολο 79,6.
- **LaneATT** και τα σύνολα **TuSimple / CULane** — εύκολο / δύσκολο σενάριο λαθών αναγνώρισης. ⚠️ πλήρεις αναφορές να συμπληρωθούν.
- **Berriel et al., ELAS**, arXiv 1806.05984 — https://arxiv.org/abs/1806.05984 — σ. 10–11: 93,1% σωστό είδος γραμμής.
- **LVLane**, arXiv 2307.06853 — https://arxiv.org/abs/2307.06853 — Πίν. II: είδος γραμμής.
- **Rose, C. (2010).** MS, Auburn — https://eng.auburn.edu/~dmbevly/FHWA_AU_EAR/Rose_MS_Thesis — Σχ. 3.32 σ. 59: γωνία λωρίδας ~1–2°.
- **Cudrano et al. (2020)**, arXiv 2002.12685 — https://arxiv.org/abs/2002.12685 — Πίν. I: μέσο λάθος γωνίας 1,6–3,9°.
- **VPGNet** (Lee et al., 2017), arXiv 1710.06288 — https://arxiv.org/abs/1710.06288 — Πίν. 5: λωρίδες χωρίς βροχή / βροχή / δυνατή βροχή / νύχτα.

**Κτήρια και βάθος**
- **GSCNN** (2019), arXiv 1907.05740 — https://arxiv.org/abs/1907.05740 — Πίν. 1: DeepLabv3+ building IoU 92,7 (Cityscapes).
- **CARLA2Real**, arXiv 2410.18238 — https://arxiv.org/abs/2410.18238 — Πίν. 5: IoU 70,85 (αδύναμο νευρωνικό).
- **Xiang et al. (2019)**, arXiv 1907.11394 — https://arxiv.org/pdf/1907.11394 — Πίν. 4: building precision 96,1 / recall 93,4.
- **ACDC** (Sakaridis et al.), arXiv 2104.13395 — https://arxiv.org/abs/2104.13395 — Πίν. XI (βροχή: building 93,9) και XXXIII (νύχτα: building 85,0).
- **BTS** (Lee et al.), arXiv 1907.10326 — https://arxiv.org/abs/1907.10326 — Πίν. 2 (KITTI 0–50 m): AbsRel 0,056, δ1 0,964.
- **Ramamonjisoa et al. (2020)**, arXiv 2002.12730 — https://arxiv.org/abs/2002.12730 — Σχ. 2: μεγάλα λάθη βάθους στις άκρες.
- **md4all** (Gasperini et al., ICCV 2023), arXiv 2308.09711 — https://arxiv.org/abs/2308.09711 — Πίν. 1 (nuScenes): βάθος μέρα / νύχτα / βροχή.

**Βαθμονόμηση καμερών**
- **SensorX2car**, arXiv 2301.07279 — https://arxiv.org/pdf/2301.07279.pdf — Sec. IV-A.3, Πίν. II.
- **NVIDIA DriveWorks 6.0.3, Calibration (Output Requirements)** — https://developer.nvidia.com/docs/drive/driveworks/archives/6.0.3/nvsdk_dw_html/calibration_usecase_features.html — pitch/yaw < 0,20°, roll < 0,25°, ύψος < 3 cm.
- **Lee et al.**, arXiv 2008.03722 — https://arxiv.org/pdf/2008.03722 — Πίν. I: ύψος 0,6–1,4 cm.

**Φίλτρο**
- **Probabilistic Robotics (Thrun, Burgard, Fox)** — υπάρχει ήδη πιο κάτω· επιπλέον ενότητες που χρησιμοποιεί ο κώδικας: §6.3.4 (το α, χαλάρωση για εξαρτημένες μετρήσεις), §8.3.5 (Augmented MCL, ανάκαμψη του M8T).

---

## 2026-08-24 — ΝΕΕΣ ΠΗΓΕΣ από τη βιβλιογραφική έρευνα (session 5)

Βρέθηκαν κατά την ανάλυση των urban-canyon πηγών. **Όλες ανοιχτές/δωρεάν.** Πλήρης ανάλυση: [`GPS_RESEARCH_REPORT.md`](GPS_RESEARCH_REPORT.md).

- ⭐ **Groves, P.D. (2011). "Shadow Matching: A New GNSS Positioning Technique for Urban Canyons." *Journal of Navigation* 64(3), 417-430** — https://discovery.ucl.ac.uk/1308009/1/1308009_JNav%20Shadow%202011.pdf
  **Η πιο πολύτιμη πηγή που βρέθηκε.** Περιέχει: (α) τη διάκριση multipath (~1 m) vs NLOS (δεκάδες μέτρα), (β) την επιβεβαίωση της ανισοτροπίας εγκάρσιου/κατά μήκος σφάλματος, (γ) πλήρη ανάλυση UERE (σύνολο 2.6 m), (δ) την πρόταση που δικαιολογεί ολόκληρη τη διπλωματική: για βαθιά urban canyons το συμβατικό GNSS δεν μπορεί να προσδιορίσει λωρίδα κυκλοφορίας. **Διάβασέ το ολόκληρο — είναι μόνο 14 σελίδες.**
- **Wen & Hsu, "3D LiDAR Aided GNSS NLOS Mitigation"** — https://arxiv.org/abs/2112.06108 *(ήταν [S4], τώρα διαβασμένο)* — πραγματικές μετρήσεις Χονγκ Κονγκ με u-blox: 31 m μέσο σφάλμα, 178 m μέγιστο.
- **"Simulation-based Analysis of Multipath Delay Distributions in Urban Canyons"** — https://arxiv.org/pdf/2006.14873 — κατώφλι: μέσο ύψος κτηρίων 40-45 m → λιγότεροι από 4 δορυφόροι → κανένα στίγμα.
- **GPS.gov, "GPS Accuracy"** — https://www.gps.gov/gps-accuracy — επίσημη βάση αναφοράς (≤3 m οριζόντια, 95%).
- **CARLA `GnssSensor.cpp`** — https://github.com/carla-simulator/carla/blob/master/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Sensor/GnssSensor.cpp — επιβεβαιώνει ότι ο θόρυβος του CARLA είναι λευκός Gaussian χωρίς χρονική συσχέτιση.
- **CARLA issue #4235** — https://github.com/carla-simulator/carla/issues/4235 — γνωστά σφάλματα εκατοντάδων μέτρων στις μετατροπές x/y ↔ lat/lon.

---

## 2026-08-24 — Observation model: πώς η κάμερα δίνει θέση (ΕΚΚΡΕΜΕΙ — ο χρήστης ζήτησε υπενθύμιση)

- **Probabilistic Robotics (Thrun), Κεφ. 6 — Measurement Models**, ειδικά η ενότητα για **landmark / feature-based models** (range + bearing). *Ο ακριβής αριθμός ενότητας δεν έχει επιβεβαιωθεί — τσέκαρε τα περιεχόμενα.* Ο χρήστης **έχει** το βιβλίο.

**Γιατί:** είναι το θεωρητικό υπόβαθρο του observation model της διπλωματικής. Συζητήθηκε στο session 5: η κάμερα δεν μετράει απόσταση, μετράει **γωνία** (bearing) — κάθε particle προβλέπει τι γωνίες θα έβλεπε από τη θέση του βάσει χάρτη, και συγκρίνεται με την πραγματική μέτρηση. Κλασικό bearing-only localization. Καλύπτει και το **data association** (ποια γωνία του χάρτη αντιστοιχεί σε ποιο κτήριο που βλέπω) — το κομμάτι που η Δέσποινα έλυσε με KD-tree.

**Σημείωση:** αυτό προστίθεται στα κεφ. 2, 4, 8 που ήδη ήταν στη λίστα. Προτεινόμενη σειρά: 4.3 (Particle Filter) → 6 (Measurement Models) → 8 (Monte Carlo Localization).

---

## 2026-07-27 — Urban canyon GPS error (για να υπολογίσεις πόσο noise να προσομοιώσεις στο CARLA)

- ~~[Urban canyon effect / DOP overview](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9857474)~~ — ❌ **ΑΚΥΡΗ ΠΗΓΗ, ΑΓΝΟΗΣΕ ΤΗΝ.** Ελέγχθηκε 24 Αυγ 2026: **δεν είναι επιστημονικό άρθρο**, είναι δίπλωμα ευρεσιτεχνίας USPTO σε σαρωμένες εικόνες. Μπήκε από λάθος στη λίστα. Αντικαταστάθηκε από το Groves 2011 παραπάνω.
- [Characterization and mitigation of urban GNSS multipath effects on smartphones (ScienceDirect)](https://www.sciencedirect.com/science/article/abs/pii/S0263224123013301) — ⚠️ **ΚΛΕΙΔΩΜΕΝΟ (paywall, HTTP 403)** — δεν επαληθεύτηκε. Η αρχική περιγραφή («multipath έως ~30m, NLOS δεκάδες-εκατοντάδες μέτρα») **δεν προέρχεται από ανάγνωση του κειμένου** — μην την αναφέρεις ως τεκμηριωμένη. Τα μεγέθη επιβεβαιώνονται ανεξάρτητα από Wen & Hsu / Groves.
- [Measuring GNSS Multipath Distributions in Urban Canyon Environments](https://ieeexplore.ieee.org/document/6873332/) — **Xie & Petovello (2015), IEEE TIM 64(2):366-377.** ⚠️ **ΚΛΕΙΔΩΜΕΝΟ** — δεν επαληθεύτηκε. Η περιγραφή «RMS ~3m» **δεν επιβεβαιώθηκε**. Το ΠΑΜΑΚ πιθανότατα έχει συνδρομή IEEE Xplore — αξίζει να το κατεβάσεις από εκεί.
- [3D LiDAR Aided GNSS NLOS Mitigation in Urban Canyons (arXiv)](https://arxiv.org/pdf/2112.06108) — ακραία σφάλματα έως ~60m (π.χ. είσοδος tunnel)
- [Statistical Multipath Model Based on Experimental GNSS Data in Static Urban Canyon (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5948528/) — στατιστικό μοντέλο σφάλματος, πιο τυπικό από απλό Gaussian
- [Simulating GNSS multipath in urban environments using 3D ray tracing for automotive applications (ScienceDirect)](https://www.sciencedirect.com/science/article/pii/S1574119226000799) — πιο κοντά στο δικό σου use-case (automotive simulation)

**Γιατί:** να καταλάβεις το φαινόμενο urban canyon και να διαλέξεις ρεαλιστικές τιμές `noise_lat_stddev`/`noise_lon_stddev` για το GNSS blueprint στο CARLA όταν προσομοιώνεις "κακό" GPS.

---

## Παλαιότερες πηγές (από sessions 2-3, ημερομηνία σύστασης όχι ακριβώς γνωστή — προστέθηκαν εδώ αναδρομικά)

- **Roger Labbe — "Kalman and Bayesian Filters in Python", Chapter 12 (Particle Filters)** — repo: https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python · διάβασέ το με εικόνες μέσω nbviewer: https://nbviewer.org/github/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/12-Particle-Filters.ipynb — βασική αναφορά για το filterpy, σε εξέλιξη ανάγνωσης
- **Cyrill Stachniss — "Robot Mapping" / Particle Filters (YouTube)** — Particle Filter & Monte Carlo Localization video: https://www.youtube.com/watch?v=MsYlueVDLI0 · όλα τα μαθήματα (hub): https://www.ipb.uni-bonn.de/teaching/ — καλή δωρεάν εισαγωγή σε Particle Filters στη ρομποτική
- **3Blue1Brown — "Essence of Linear Algebra" (YouTube playlist)** — https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab — οπτική διαίσθηση για πίνακες, χρήσιμο για το αδύναμο σου σημείο στα μαθηματικά
- **Probabilistic Robotics (Thrun, Burgard, Fox), Ch. 2, 4, 8** — επίσημη σελίδα: https://mitpress.mit.edu/9780262201629/probabilistic-robotics/ (πλήρες βιβλίο όχι δωρεάν — δες βιβλιοθήκη UoM) · δωρεάν σχετικό tech report του Thrun: https://www.cs.cmu.edu/~thrun/papers/thrun.probrob.pdf — βαρύ σύγγραμμα αναφοράς για Bayesian state estimation
- **Kuutti et al. — localization survey [18]** — δωρεάν PDF: https://people.computing.clemson.edu/~jmarty/projects/lowLatencyNetworking/papers/RecentEdgeML-5GMEC/SurveyofStateoftheArtlocalizationForAutonomousVehicles.pdf — το πιο αναφερόμενο paper στη διπλωματική της Δέσποινας
- **Despoina Christodoulou's thesis** (Feb 2026, ίδιο σχολείο) — δεν υπάρχει δημόσιο link· αρχείο ήδη διαθέσιμο τοπικά. PF localization για BFMC όχημα, η κύρια πηγή αναφοράς για δομή/μεθοδολογία

---

*Πρόσθεσε νέα entries πάντα στην κορυφή, με ημερομηνία, ώστε να μένει χρονολογικό.*
