#ifndef EVOCLUSTER_H
#define EVOCLUSTER_H

// Genetische Cluster-Analyse einer Art im Evolutions-Modus, angelehnt an die Populationsgenetik:
//  - Merkmale: die Gene (Koerper, Fortpflanzung, Aussehen, ...) plus die Netz-Form (Neuronen, Schichten, GRU).
//  - Marker: die geerbten Netz-Gewichte als sehr viele, weitgehend neutrale Loci (wie SNPs). Eine feste
//    Zufallsprojektion fasst sie zu EVO_CL_MARKERS Werten zusammen; Verwandte teilen die meisten Gewichte und
//    landen nah beieinander, getrennte Linien (oder andere Netz-Formen) weit auseinander.
//  - Beide Bloecke standardisiert und gleich gewichtet, dann PCA (wie die PCA-Plots der Humangenetik).
//  - Cluster: k-means auf den Hauptkomponenten (wie find.clusters / DAPC in adegenet), K = 1..EVO_CL_MAX nach
//    der Gap-Statistik (Tibshirani et al. 2001): nur so viele Cluster, wie sich deutlich besser trennen lassen als
//    in strukturlosen Referenzdaten gleicher Ausdehnung. K = 1 heisst: keine klare Gliederung.
//  - Kennzahlen: F_ST-Analogon (Varianzanteil zwischen den Clustern, getrennt fuer Merkmale und Marker),
//    UPGMA-Baum der Cluster, Paarungs-Akzeptanz zwischen Clustern (biologischer Artbegriff: wuerden sie sich paaren?),
//    Verteilung auf die Quadranten. Kein GUI-Code hier.

#include <stdbool.h>
#include "Evolution.h"

#define EVO_CL_MAX     8
#define EVO_CL_MARKERS 24
#define EVO_CL_TRAITS  (EVO_GENES + 3)   // Gene + Neuronen, Schichten, GRU

typedef struct evo_cluster_result{
    int    species;
    int    n;                 // analysierte (lebende) Agenten
    int    k;                 // gewaehlte Clusterzahl (0 = zu wenige Agenten)
    int    pcs;               // fuer k-means genutzte Hauptkomponenten
    long long step;
    int*   agent;             // [n] Index in w->agents
    int*   label;             // [n] Cluster 0..k-1 (nach Groesse sortiert, 0 = groesster)
    float* pc;                // [n*2] Werte auf PC1, PC2
    float* pos;               // [n*2] Position in der Welt
    double var_pc[2];         // erklaerter Varianzanteil PC1, PC2
    double gap[EVO_CL_MAX + 1];   // Gap-Statistik je K (Index = K), NAN = nicht gerechnet
    double gap_s[EVO_CL_MAX + 1]; // ihre Standardabweichung (Referenz-Streuung)
    double fst_all, fst_traits, fst_markers;
    int    size[EVO_CL_MAX];
    double gen[EVO_CL_MAX];                       // mittlere Generation
    double sexual[EVO_CL_MAX];                    // Anteil sexueller Agenten
    int    quad[EVO_CL_MAX][4];                   // Mitglieder je Quadrant
    double trait_mean[EVO_CL_MAX][EVO_CL_TRAITS]; // Mittelwert je Merkmal
    double trait_z[EVO_CL_MAX][EVO_CL_TRAITS];    // Abweichung vom Artmittel in Standardabweichungen
    double accept[EVO_CL_MAX][EVO_CL_MAX];        // Anteil zufaelliger Paare (A, B), die sich akzeptieren
    double dist[EVO_CL_MAX][EVO_CL_MAX];          // Abstand der Cluster-Zentren (standardisiert)
    // UPGMA: Verschmelzung j verbindet Knoten merge[j][0] und merge[j][1] (0..k-1 = Cluster, k+i = Verschmelzung i)
    int    merge[EVO_CL_MAX][2];
    double merge_h[EVO_CL_MAX];
} evo_cluster_result;

extern const char* evo_cl_trait_names[EVO_CL_TRAITS];   // deutsche Kurznamen

void evo_cluster_compute(const evo_world* w, int species, evo_cluster_result* r);
void evo_cluster_free(evo_cluster_result* r);

#endif
