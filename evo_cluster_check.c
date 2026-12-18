// Regression: Clustering muss klar getrennte Gruppen in hochdimensionalen Genraum (mit viel Rauschen) finden.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "Model/EvoCluster.h"

static unsigned long long rs = 12345;
static int bad_sd = 0;
static double ur(void){ rs = rs * 6364136223846793005ULL + 1442695040888963407ULL; return ((rs >> 11) & ((1ULL << 53) - 1)) / 9007199254740992.0; }
static double nr(void){ double u = ur() + 1e-12, v = ur(); return sqrt(-2.0 * log(u)) * cos(6.2831853 * v); }

#define D (EVO_CL_TRAITS + EVO_CL_MARKERS)

// ngroups Gruppen verschiedener Groesse und Dichte; sep = Abstand der Gruppenmitten in Streuungen auf den "echten" Dimensionen
static int run(int ngroups, const int* cnt, const double* spread, int outliers, double sep, int nsig_traits, int nsig_markers, int verbose, int* sizes_out){
    int n = outliers;
    for(int g = 0; g < ngroups; g++) n += cnt[g];
    double* raw = malloc(sizeof(double) * (size_t)n * D);
    double* gen = calloc((size_t)n, sizeof(double));
    unsigned char* sx = calloc((size_t)n, 1);
    double mu[8][D];
    for(int g = 0; g < ngroups; g++)
        for(int j = 0; j < D; j++){
            int sig = j < nsig_traits || (j >= EVO_CL_TRAITS && j < EVO_CL_TRAITS + nsig_markers);
            mu[g][j] = sig ? sep * nr() : 0.0;
        }
    int i = 0;
    for(int g = 0; g < ngroups; g++)
        for(int c = 0; c < cnt[g]; c++, i++)
            for(int j = 0; j < D; j++) raw[(size_t)i * D + j] = mu[g][j] + spread[g] * nr();
    for(int o = 0; o < outliers; o++, i++)
        for(int j = 0; j < D; j++) raw[(size_t)i * D + j] = 3.0 * sep * nr();
    evo_cluster_result r;
    memset(&r, 0, sizeof(r));
    evo_cluster_rows(raw, n, gen, sx, 1, 0, 1.0, &r);
    int k = r.k;
    if(verbose){
        printf("  k=%d gruppen=%d n=%d  Groessen:", k, ngroups, n);
        for(int c = 0; c < k; c++) printf(" %d", r.size[c]);
        printf("\n");
    }
    if(sizes_out) for(int c = 0; c < k && c < 8; c++) sizes_out[c] = r.size[c];
    // Reinheit: Anteil der Punkte einer Gruppe im haeufigsten Cluster
    double purity = 0.0;
    i = 0;
    for(int g = 0; g < ngroups; g++){
        int hist[EVO_CL_MAX] = {0};
        for(int c = 0; c < cnt[g]; c++, i++) hist[r.label[i]]++;
        int m = 0;
        for(int c = 0; c < EVO_CL_MAX; c++) if(hist[c] > m) m = hist[c];
        purity += (double)m / cnt[g];
    }
    if(verbose){ printf("  mittlere Reinheit %.3f  Silhouette:", purity / ngroups); for(int q = 1; q <= EVO_CL_MAX; q++) printf(" %.2f", r.gap[q]); printf("\n"); }
    // Streuung je Cluster: endlich, >= 0 und bei echten Gauss-Gruppen > 0 (Grundlage von "Kern +- Sigma" im Stammbaum)
    for(int c = 0; c < k; c++) for(int j = 0; j < EVO_CL_TRAITS; j++){
        double sdv = r.trait_sd[c][j];
        if(!(sdv >= 0.0) || !isfinite(sdv) || (r.size[c] > 20 && j == 0 && sdv <= 0.0)){ printf("  FEHLER: trait_sd[%d][%d]=%g\n", c, j, sdv); bad_sd = 1; }
    }
    evo_cluster_free(&r);
    free(raw); free(gen); free(sx);
    return k;
}

int main(void){
    int fails = 0;
    // Szenario wie im Screenshot: 4 Gruppen, sehr unterschiedliche Groesse/Dichte, Ausreisser
    int cnt[4] = {1500, 1100, 160, 420};
    double spread[4] = {1.0, 1.6, 0.6, 0.9};
    for(int variant = 0; variant < 6; variant++){
        double sep = variant % 3 == 0 ? 3.0 : (variant % 3 == 1 ? 2.2 : 1.6);
        int nt = variant < 3 ? 8 : 14, nm = variant < 3 ? 6 : 12;
        printf("Variante %d (Abstand %.1f, %d Merkmale, %d Marker)\n", variant, sep, nt, nm);
        rs = 1000 + variant;
        int k = run(4, cnt, spread, 60, sep, nt, nm, 1, NULL);
        int lo = variant == 1 || variant == 2 ? 2 : 3; /* 2 Signaldimensionen, schwache Trennung: nur Mehrteilung verlangt */
        if(k < lo || k > 6){ printf("  FEHLER: k=%d, erwartet %d..6\n", k, lo); fails++; }
    }
    // Kein Cluster in reinem Rauschen
    int one[1] = {2000};
    double sp1[1] = {1.0};
    rs = 77;
    int k = run(1, one, sp1, 0, 0.0, 8, 6, 1, NULL);
    if(k > 2){ printf("FEHLER: Rauschen ergibt k=%d\n", k); fails++; }
    if(bad_sd) fails++;
    printf(fails ? "EvoCluster Regression: FEHLER\n" : "EvoCluster Regression: OK\n");
    return fails ? 1 : 0;
}
