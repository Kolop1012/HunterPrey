#ifndef EVOCLUSTER_H
#define EVOCLUSTER_H

// Genetische Cluster-Analyse einer Art im Evolutions-Modus, angelehnt an die Populationsgenetik:
//  - Merkmale: die Gene (Koerper, Fortpflanzung, Aussehen, ...) plus die Netz-Form (Neuronen, Schichten, GRU).
//  - Marker: die geerbten Netz-Gewichte als sehr viele, weitgehend neutrale Loci (wie SNPs). Eine feste
//    Zufallsprojektion fasst sie zu EVO_CL_MARKERS Werten zusammen; Verwandte teilen die meisten Gewichte und
//    landen nah beieinander, getrennte Linien (oder andere Netz-Formen) weit auseinander.
//  - Beide Bloecke standardisiert und gleich gewichtet, dann PCA (wie die PCA-Plots der Humangenetik).
//  - Cluster: k-means auf den Hauptkomponenten (wie find.clusters / DAPC in adegenet), K = 1..EVO_CL_MAX nach
//    der Silhouette (Rousseeuw 1987): nur so viele Cluster, wie sich deutlich besser trennen lassen als
//    in strukturlosen Referenzdaten gleicher Ausdehnung. K = 1 heisst: keine klare Gliederung.
//  - Kennzahlen: F_ST-Analogon (Varianzanteil zwischen den Clustern, getrennt fuer Merkmale und Marker),
//    UPGMA-Baum der Cluster, Paarungs-Akzeptanz zwischen Clustern (biologischer Artbegriff: wuerden sie sich paaren?),
//    Verteilung auf die Quadranten. Kein GUI-Code hier.

#include <stdbool.h>
#include <stddef.h>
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
    double gap[EVO_CL_MAX + 1];   // Silhouette je K (Index = K), NAN = nicht gerechnet
    double gap_s[EVO_CL_MAX + 1]; // ihre Standardabweichung (Referenz-Streuung)
    double fst_all, fst_traits, fst_markers;
    int    size[EVO_CL_MAX];
    double gen[EVO_CL_MAX];                       // mittlere Generation
    double sexual[EVO_CL_MAX];                    // Anteil sexueller Agenten
    int    quad[EVO_CL_MAX][4];                   // Mitglieder je Quadrant
    double trait_mean[EVO_CL_MAX][EVO_CL_TRAITS]; // Mittelwert je Merkmal
    double trait_sd[EVO_CL_MAX][EVO_CL_TRAITS];   // Standardabweichung je Merkmal im Cluster (Streuung der Mitglieder)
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
// Clustering aus gespeicherten Zeilen (je Agent EVO_CL_TRAITS + EVO_CL_MARKERS Werte, siehe evo_cluster_row). gap_mult skaliert die
// Toleranz der Silhouetten-Regel: 1 = wie evo_cluster_compute, kleiner = mehr Cluster (feiner), groesser = weniger (groeber).
// Ohne Welt: keine Paarungs-Akzeptanz, keine Viertel. Ergebnis: label/k/size/gen/sexual/trait_mean.
void evo_cluster_row(const evo_agent* a, double* row);
void evo_cluster_rows(const double* raw, int n, const double* gen, const unsigned char* sexual, long long step,
                      int species, double gap_mult, evo_cluster_result* r);

#define EVO_GENETICS_BINS 16
#define EVO_GENETICS_ALL (-1)

typedef enum {
    EVO_GENETICS_CONTINUOUS, EVO_GENETICS_INTEGER, EVO_GENETICS_BOOLEAN
} evo_genetics_kind;

typedef struct evo_genetics_bin {
    double lower, upper;
    size_t count;
    double frequency;       // Anteil an den gueltigen Werten dieses Merkmals
} evo_genetics_bin;

typedef struct evo_genetics_trait {
    evo_genetics_kind kind;
    size_t count;           // endliche Werte; bei count == 0 sind min/max/mean NAN
    double min, max, mean;
    int bins;
    evo_genetics_bin bin[EVO_GENETICS_BINS];
} evo_genetics_trait;

// Verteilungsmerkmale: die EVO_CL_TRAITS Gene/Formen, danach die geerbten Mutationsraten (Index
// EVO_CL_TRAITS + k = rate[k], gleiche Namen/Reihenfolge wie evo_cl_trait_names). Die Cluster-Analyse
// selbst nutzt die Raten nicht.
#define EVO_GENETICS_TRAITS (EVO_CL_TRAITS + EVO_RATE_COUNT)

typedef struct evo_genetics_snapshot {
    long long step;
    size_t count;           // ausgewaehlte lebende Agenten
    int trait_count;        // EVO_GENETICS_TRAITS mit evo_gene_rates, sonst EVO_CL_TRAITS
    evo_genetics_trait trait[EVO_GENETICS_TRAITS];
} evo_genetics_snapshot;
extern const char* evo_genetics_trait_name(int trait);   // auch fuer Raten ("Rate ...")

typedef enum {
    EVO_GENETICS_OK, EVO_GENETICS_INVALID, EVO_GENETICS_NO_MEMORY
} evo_genetics_status;

// species: EVO_GENETICS_ALL oder EVO_HUNTER/EVO_PREY; cluster: EVO_GENETICS_ALL
// oder ein Label aus result. Bei Cluster-Auswahl muss result zur selben, seit der
// Berechnung unveraenderten Welt gehoeren (bei Verbundwelten: vorbereitete Ansicht).
// Die Welt darf waehrend des Aufrufs nicht veraendert werden.
// Kontinuierliche Intervalle sind [lower, upper), das letzte rechts geschlossen;
// Integer-Intervalle sind beidseitig geschlossen. Bool hat immer die Klassen 0 und 1.
// Leere Merkmale haben keine Bins (ausser Bool); konstante Werte genau einen Bin.
// Ergebnis enthaelt keine Agentenzeiger; bei Fehler ist *out NULL.
evo_genetics_status evo_genetics_snapshot_create(const evo_world* w, int species,
    const evo_cluster_result* result, int cluster, evo_genetics_snapshot** out);
void evo_genetics_snapshot_free(evo_genetics_snapshot* snapshot);

#endif
