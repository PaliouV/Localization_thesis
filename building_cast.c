/* Γρήγορη έκδοση του building_map.cast (ray casting κτηρίων), 9 Δεκ 2026.
   Βγάζει ΑΚΡΙΒΩΣ τα ίδια νούμερα με την έκδοση numpy: ίδια αριθμητική float64, βήμα-βήμα. Προχωράει 8 ακτίνες μαζί
   (είναι ανεξάρτητες), ώστε ο επεξεργαστής να δουλεύει παράλληλα. Το x / cell γίνεται x * (1 / cell) μόνο όταν το
   cell είναι δύναμη του 2 (τότε είναι ακριβώς ίσα).
   Μεταγλώττιση (μία φορά, σε κάθε υπολογιστή· αν λείπει το .so, το building_map.py χρησιμοποιεί το numpy):
       cc -O3 -ffp-contract=off -shared -fPIC -o building_cast.so building_cast.c
   Το -ffp-contract=off χρειάζεται: χωρίς αυτό ο compiler ενώνει πολλαπλασιασμό + πρόσθεση (fma) και τα νούμερα
   αλλάζουν στο τελευταίο ψηφίο. */
#include <math.h>

#define L 8
void cast_rays(const double *px, const double *py, const double *dxs, const double *dys, long n,
               const float *flat, long nx, long ny, double x0, double y0, double cell, int pow2,
               int max_steps, double max_range, double *out)
{
    const double safe = 1.5 * cell, step_min = 0.5 * cell, inv = 1.0 / cell;
    long ray[L]; double t[L], ox[L], oy[L], dx[L], dy[L]; int steps[L], live[L];
    long next = 0;
    for (int k = 0; k < L; k++) {
        live[k] = next < n;
        if (live[k]) { ray[k] = next; ox[k] = px[next]; oy[k] = py[next]; dx[k] = dxs[next]; dy[k] = dys[next];
                       t[k] = 0.0; steps[k] = 0; next++; }
    }
    int nlive = 0; for (int k = 0; k < L; k++) nlive += live[k];
    while (nlive) {
        for (int k = 0; k < L; k++) {
            if (!live[k]) continue;
            double x = ox[k] + t[k] * dx[k];
            double y = oy[k] + t[k] * dy[k];
            long i = (long)(pow2 ? (x - x0) * inv : (x - x0) / cell);
            long j = (long)(pow2 ? (y - y0) * inv : (y - y0) / cell);
            double res; int done = 0;
            if (!(i >= 0 && i < nx && j >= 0 && j < ny)) { res = NAN; done = 1; }
            else {
                double d = (double)flat[i * ny + j];
                if (d == 0.0) { res = (t[k] > max_range) ? NAN : t[k]; done = 1; }
                else {
                    double st = d - safe;
                    t[k] += (st > step_min) ? st : step_min;
                    if (!(t[k] <= max_range) || ++steps[k] >= max_steps) { res = NAN; done = 1; }
                }
            }
            if (done) {
                out[ray[k]] = res;
                if (next < n) { ray[k] = next; ox[k] = px[next]; oy[k] = py[next]; dx[k] = dxs[next]; dy[k] = dys[next];
                                t[k] = 0.0; steps[k] = 0; next++; }
                else { live[k] = 0; nlive--; }
            }
        }
    }
}
