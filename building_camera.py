"""
Η κάμερα βάθους κτηρίων του «κόσμου» (4 Δεκ 2026): τι θα μετρούσε η κάμερα, με λάθη. Το φίλτρο δεν ξέρει αυτά τα λάθη.

Μέτρηση (βλ. building_map.py): οι 4 κάμερες του αυτοκινήτου, ακτίνες ανά ray_step μοίρες· για κάθε ακτίνα, η οριζόντια
απόσταση ως το πρώτο κτήριο, ή «τίποτα» (NaN) αν δεν υπάρχει κτήριο ως max_range m.

Ψεύτικη κάμερα (όπως η ψεύτικη κάμερα λωρίδων): μετράει στον χάρτη κτηρίων από την ΑΛΗΘΙΝΗ θέση, και προσθέτει:
  - λάθος απόστασης: τυχαίο σε κάθε ακτίνα, με τυπικό μέγεθος range_noise × απόσταση
  - χαμένες ακτίνες: με πιθανότητα miss η ακτίνα δεν βλέπει το κτήριο (δέντρο ή αυτοκίνητο μπροστά του, λάθος της
    σημασιολογικής κάμερας)
⚠️ Τα δύο νούμερα (config.yaml, building_camera) είναι προσωρινά, χωρίς πηγή ακόμα.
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
