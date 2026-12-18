#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "EvoCluster.h"

// Genetische Cluster-Analyse (Beschreibung in EvoCluster.h und evolution.md).

const char* evo_cl_trait_names[EVO_CL_TRAITS] = {
    "Groesse", "Muskel", "Sicht", "Schwelle", "Invest", "Fruchtbar", "Mutation", "sexuell",
    "Verdrahtung", "Hebb", "Hebb A", "Hebb B", "Hebb C", "Hebb D",
    "Ecken", "Zacken", "Farbton", "Vorliebe Ecken", "Vorliebe Zacken", "Vorliebe Farbton",
    "Toleranz", "Gewichts-Mut.", "Mut.-Schritt", "Verbind.-Mut.", "Formmut.", "Neuronen/Formmut.",
    "Rauschen neu", "Hebb-Mut.", "Hebb-Grenze", "Eingaben", "Gras-Praezision", "Neuronen", "Schichten", "GRU"};

#define D_ALL (EVO_CL_TRAITS + EVO_CL_MARKERS)
#define PC_MAX 10

static void trait_values(const evo_agent* a, double* row){
    evo_genome_values(&a->g, row);
    row[EVO_GENES] = a->born.L.hidden;
    row[EVO_GENES + 1] = a->born.L.layers;
    row[EVO_GENES + 2] = a->born.L.memory;
}

const char* evo_genetics_trait_name(int trait){
    static char names[EVO_RATE_COUNT][40];
    if(trait < 0 || trait >= EVO_GENETICS_TRAITS) return "";
    if(trait < EVO_CL_TRAITS) return evo_cl_trait_names[trait];
    int k = trait - EVO_CL_TRAITS;
    if(!names[k][0]) snprintf(names[k], sizeof(names[k]), "Rate %s", evo_cl_trait_names[k]);
    return names[k];
}

void evo_genetics_snapshot_free(evo_genetics_snapshot* snapshot){
    free(snapshot);
}

evo_genetics_status evo_genetics_snapshot_create(const evo_world* w, int species,
    const evo_cluster_result* result, int cluster, evo_genetics_snapshot** out){
    if(!out) return EVO_GENETICS_INVALID;
    *out = NULL;
    if(!w || w->count < 0 || (w->count && !w->agents) ||
       (species != EVO_GENETICS_ALL && species != EVO_HUNTER && species != EVO_PREY) ||
       cluster < EVO_GENETICS_ALL) return EVO_GENETICS_INVALID;
    if(cluster != EVO_GENETICS_ALL &&
       (!result || result->n < 0 || result->k <= cluster || cluster >= EVO_CL_MAX ||
        (result->n && (!result->agent || !result->label)) ||
        (result->species != EVO_HUNTER && result->species != EVO_PREY) ||
        (species != EVO_GENETICS_ALL && species != result->species)))
        return EVO_GENETICS_INVALID;

    size_t capacity = (size_t)(cluster == EVO_GENETICS_ALL ? w->count : result->n);
    if(capacity > SIZE_MAX / sizeof(double) / EVO_GENETICS_TRAITS) return EVO_GENETICS_NO_MEMORY;
    evo_genetics_snapshot* s = calloc(1, sizeof(*s));
    if(!s) return EVO_GENETICS_NO_MEMORY;
    double* values = capacity ? malloc(capacity * EVO_GENETICS_TRAITS * sizeof(double)) : NULL;
    if(capacity && !values){ free(s); return EVO_GENETICS_NO_MEMORY; }
    s->step = w->step;
    s->trait_count = w->eff.evo_gene_rates ? EVO_GENETICS_TRAITS : EVO_CL_TRAITS;

    for(size_t i = 0; i < capacity; i++){
        int index = cluster == EVO_GENETICS_ALL ? (int)i : result->agent[i];
        if(index < 0 || index >= w->count){
            free(values); free(s); return EVO_GENETICS_INVALID;
        }
        if(cluster != EVO_GENETICS_ALL && result->label[i] != cluster) continue;
        const evo_agent* a = &w->agents[index];
        if(!a->alive || (species != EVO_GENETICS_ALL && a->species != species)) continue;
        if(cluster != EVO_GENETICS_ALL && a->species != result->species) continue;
        double* row = values + s->count * EVO_GENETICS_TRAITS;
        trait_values(a, row);
        for(int k = 0; k < EVO_RATE_COUNT; k++) row[EVO_CL_TRAITS + k] = a->g.rate[k];
        s->count++;
    }

    for(int j = 0; j < s->trait_count; j++){
        evo_genetics_trait* t = &s->trait[j];
        t->kind = j >= EVO_CL_TRAITS ? EVO_GENETICS_CONTINUOUS : j == 7 || j == EVO_GENES - 1 ? EVO_GENETICS_BOOLEAN :
                  j == EVO_GENES - 2 || j >= EVO_GENES ? EVO_GENETICS_INTEGER :
                  EVO_GENETICS_CONTINUOUS;
        t->min = t->max = t->mean = NAN;
        long double mean = 0.0L;
        for(size_t i = 0; i < s->count; i++){
            double v = values[i * EVO_GENETICS_TRAITS + j];
            if(!isfinite(v)) continue;
            if(!t->count) t->min = t->max = v;
            if(v < t->min) t->min = v;
            if(v > t->max) t->max = v;
            t->count++;
            mean += ((long double)v - mean) / (long double)t->count;
        }
        if(t->count) t->mean = (double)mean;
        if(t->kind == EVO_GENETICS_BOOLEAN){
            t->bins = 2;
            t->bin[0].lower = t->bin[0].upper = 0.0;
            t->bin[1].lower = t->bin[1].upper = 1.0;
        } else if(t->count){
            long double span = (long double)t->max - (long double)t->min;
            if(t->kind == EVO_GENETICS_INTEGER) span += 1.0L;
            t->bins = t->min == t->max ? 1 :
                t->kind == EVO_GENETICS_INTEGER && span < EVO_GENETICS_BINS ? (int)span : EVO_GENETICS_BINS;
            for(int b = 0; b < t->bins; b++){
                if(t->kind == EVO_GENETICS_INTEGER){
                    t->bin[b].lower = (double)((long double)t->min + ceill(span * b / t->bins));
                    t->bin[b].upper = (double)((long double)t->min + ceill(span * (b + 1) / t->bins) - 1.0L);
                } else {
                    t->bin[b].lower = (double)((long double)t->min + span * b / t->bins);
                    t->bin[b].upper = (double)((long double)t->min + span * (b + 1) / t->bins);
                }
            }
        }
        for(size_t i = 0; i < s->count; i++){
            double v = values[i * EVO_GENETICS_TRAITS + j];
            if(!isfinite(v)) continue;
            int b = 0;
            if(t->kind == EVO_GENETICS_BOOLEAN) b = v != 0.0;
            else if(t->bins > 1){
                long double span = (long double)t->max - (long double)t->min;
                if(t->kind == EVO_GENETICS_INTEGER) span += 1.0L;
                b = (int)(((long double)v - (long double)t->min) / span * t->bins);
                if(b >= t->bins) b = t->bins - 1;
            }
            t->bin[b].count++;
        }
        for(int b = 0; b < t->bins; b++)
            t->bin[b].frequency = t->count ? (double)t->bin[b].count / (double)t->count : 0.0;
    }
    free(values);
    *out = s;
    return EVO_GENETICS_OK;
}

static uint64_t mix64(uint64_t x){
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static double urand_cl(uint64_t* s){
    *s = mix64(*s);
    return (double)(*s >> 11) * (1.0 / 9007199254740992.0);
}

// Marker: feste, dünn besetzte Zufallsprojektion der geerbten Gewichte (+1/0/-1 mit 1/4, 1/2, 1/4).
// Die Projektion haengt von der Netz-Form ab: andere Form = andere Loci = unkorreliert.
static void marker_signature(const neural_net* n, double* out){
    const nn_layout* L = &n->L;
    uint64_t shape = mix64(((uint64_t)L->input << 40) ^ ((uint64_t)L->hidden << 24) ^ ((uint64_t)L->layers << 12) ^ (uint64_t)L->memory);
    for(int j = 0; j < EVO_CL_MARKERS; j++) out[j] = 0.0;
    for(int k = 0; k < L->param_count; k++){
        double w = n->p[k];
        if(w == 0.0 || !nn_is_weight(L, k)) continue;
        // je Marker 3 eigene Bits (nicht ueberlappend): 0 -> +w, 1 -> -w, sonst nichts (je 1/4, 1/4, 1/2)
        uint64_t h[2];
        h[0] = mix64(shape ^ ((uint64_t)k * 0x632BE59BD9B4E019ull));
        h[1] = mix64(h[0]);
        for(int j = 0; j < EVO_CL_MARKERS; j++){
            unsigned r = (unsigned)((h[j / 21] >> (3 * (j % 21))) & 7u);
            if(r == 0) out[j] += w;
            else if(r == 1) out[j] -= w;
        }
    }
}

// Jacobi-Eigenzerlegung einer symmetrischen d x d Matrix a (wird zerstoert); Eigenwerte in ev, Vektoren als Spalten in v.
static void jacobi_eigen(double* a, int d, double* ev, double* v){
    for(int i = 0; i < d; i++) for(int j = 0; j < d; j++) v[i * d + j] = i == j ? 1.0 : 0.0;
    for(int sweep = 0; sweep < 60; sweep++){
        double off = 0.0;
        for(int i = 0; i < d; i++) for(int j = i + 1; j < d; j++) off += a[i * d + j] * a[i * d + j];
        if(off < 1e-18) break;
        for(int p = 0; p < d; p++){
            for(int q = p + 1; q < d; q++){
                double apq = a[p * d + q];
                if(fabs(apq) < 1e-15) continue;
                double theta = (a[q * d + q] - a[p * d + p]) / (2.0 * apq);
                double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for(int k = 0; k < d; k++){
                    double akp = a[k * d + p], akq = a[k * d + q];
                    a[k * d + p] = c * akp - s * akq;
                    a[k * d + q] = s * akp + c * akq;
                }
                for(int k = 0; k < d; k++){
                    double apk = a[p * d + k], aqk = a[q * d + k];
                    a[p * d + k] = c * apk - s * aqk;
                    a[q * d + k] = s * apk + c * aqk;
                }
                for(int k = 0; k < d; k++){
                    double vkp = v[k * d + p], vkq = v[k * d + q];
                    v[k * d + p] = c * vkp - s * vkq;
                    v[k * d + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    for(int i = 0; i < d; i++) ev[i] = a[i * d + i];
}

// k-means mit k-means++-Start; gibt die Summe der quadrierten Abstaende zurueck.
static double kmeans(const double* x, int n, int d, int k, int* label, double* cent, uint64_t* rng){
    if(n <= 0 || k <= 0) return 0.0;
    double* dmin = malloc(sizeof(double) * (size_t)n);
    int first = (int)(urand_cl(rng) * n);
    memcpy(cent, x + (size_t)first * d, sizeof(double) * (size_t)d);
    for(int i = 0; i < n; i++){
        double s = 0.0;
        for(int j = 0; j < d; j++){ double t = x[(size_t)i * d + j] - cent[j]; s += t * t; }
        dmin[i] = s;
    }
    for(int c = 1; c < k; c++){
        double tot = 0.0;
        for(int i = 0; i < n; i++) tot += dmin[i];
        double r = urand_cl(rng) * tot;
        int pick = n - 1;
        for(int i = 0; i < n; i++){ r -= dmin[i]; if(r <= 0.0){ pick = i; break; } }
        for(int j = 0; j < d; j++) cent[(size_t)c * d + j] = x[(size_t)pick * d + j];
        for(int i = 0; i < n; i++){
            double s = 0.0;
            for(int j = 0; j < d; j++){ double t = x[(size_t)i * d + j] - cent[(size_t)c * d + j]; s += t * t; }
            if(s < dmin[i]) dmin[i] = s;
        }
    }
    free(dmin);
    int* cnt = malloc(sizeof(int) * (size_t)k);
    double rss = 0.0;
    for(int it = 0; it < 100; it++){
        bool changed = false;
        rss = 0.0;
        for(int i = 0; i < n; i++){
            int best = 0;
            double bd = 1e300;
            for(int c = 0; c < k; c++){
                double s = 0.0;
                for(int j = 0; j < d; j++){ double t = x[(size_t)i * d + j] - cent[(size_t)c * d + j]; s += t * t; }
                if(s < bd){ bd = s; best = c; }
            }
            if(it == 0 || label[i] != best){ changed = true; label[i] = best; }
            rss += bd;
        }
        if(!changed) break;
        memset(cent, 0, sizeof(double) * (size_t)k * d);
        memset(cnt, 0, sizeof(int) * (size_t)k);
        for(int i = 0; i < n; i++){
            cnt[label[i]]++;
            for(int j = 0; j < d; j++) cent[(size_t)label[i] * d + j] += x[(size_t)i * d + j];
        }
        for(int c = 0; c < k; c++){
            if(cnt[c] == 0){   // leerer Cluster: zufaelligen Punkt nehmen
                int pick = (int)(urand_cl(rng) * n);
                memcpy(cent + (size_t)c * d, x + (size_t)pick * d, sizeof(double) * (size_t)d);
            } else {
                for(int j = 0; j < d; j++) cent[(size_t)c * d + j] /= cnt[c];
            }
        }
    }
    free(cnt);
    return rss;
}

static void cluster_core(const double* raw, int n, const double* gen_v, const unsigned char* sex_v, uint64_t step,
                         int species, double gap_mult, evo_cluster_result* r, const evo_world* w);

void evo_cluster_free(evo_cluster_result* r){
    free(r->agent); free(r->label); free(r->pc); free(r->pos);
    memset(r, 0, sizeof(*r));
}

void evo_cluster_compute(const evo_world* w, int species, evo_cluster_result* r){
    evo_cluster_free(r);
    r->species = species;
    r->step = w->step;
    for(int k = 0; k <= EVO_CL_MAX; k++) r->gap[k] = r->gap_s[k] = NAN;
    int n = 0;
    for(int i = 0; i < w->count; i++) if(w->agents[i].alive && w->agents[i].species == species) n++;
    r->n = n;
    if(n == 0) return;
    r->agent = malloc(sizeof(int) * (size_t)n);
    r->label = calloc((size_t)n, sizeof(int));
    r->pc = calloc((size_t)n * 2, sizeof(float));
    r->pos = malloc(sizeof(float) * (size_t)n * 2);
    n = 0;
    for(int i = 0; i < w->count; i++){
        const evo_agent* a = &w->agents[i];
        if(!a->alive || a->species != species) continue;
        r->agent[n] = i;
        r->pos[2 * n] = (float)a->pos[0];
        r->pos[2 * n + 1] = (float)a->pos[1];
        n++;
    }

    // Rohdaten: Merkmale | Marker
    const int D = D_ALL;
    double* raw = malloc(sizeof(double) * (size_t)n * D);
    double* gen_v = malloc(sizeof(double) * (size_t)n);
    unsigned char* sex_v = malloc((size_t)n);
    #pragma omp parallel for schedule(dynamic, 16)
    for(int s = 0; s < n; s++){
        const evo_agent* a = &w->agents[r->agent[s]];
        double* row = raw + (size_t)s * D;
        trait_values(a, row);
        marker_signature(&a->born, row + EVO_CL_TRAITS);
        gen_v[s] = a->generation;
        sex_v[s] = a->g.sexual ? 1 : 0;
    }
    cluster_core(raw, n, gen_v, sex_v, (uint64_t)w->step, species, 1.0, r, w);
    free(raw); free(gen_v); free(sex_v);
}

void evo_cluster_row(const evo_agent* a, double* row){
    trait_values(a, row);
    marker_signature(&a->born, row + EVO_CL_TRAITS);
}

void evo_cluster_rows(const double* raw, int n, const double* gen, const unsigned char* sexual, long long step,
                      int species, double gap_mult, evo_cluster_result* r){
    evo_cluster_free(r);
    r->species = species;
    r->step = (int)step;
    for(int k = 0; k <= EVO_CL_MAX; k++) r->gap[k] = r->gap_s[k] = NAN;
    r->n = n;
    if(n <= 0) return;
    r->label = calloc((size_t)n, sizeof(int));
    r->pc = calloc((size_t)n * 2, sizeof(float));
    if(!r->label || !r->pc){ evo_cluster_free(r); return; }
    cluster_core(raw, n, gen, sexual, (uint64_t)step, species, gap_mult, r, NULL);
}

// Kern: Clustering aus Rohzeilen (Merkmale | Marker). w darf NULL sein (dann keine Paarungs-Akzeptanz/Viertel).
static void cluster_core(const double* raw, int n, const double* gen_v, const unsigned char* sex_v, uint64_t step,
                         int species, double gap_mult, evo_cluster_result* r, const evo_world* w){
    const int D = D_ALL;
    double mean[D_ALL], sd[D_ALL];
    for(int j = 0; j < D; j++){
        // zwei Durchgaenge: bei einem Gen, das alle gleich haben, ist die Varianz so genau 0 (die Formel
        // "Mittel der Quadrate minus Quadrat des Mittels" laesst dort Rundungsreste, die als Streuung zaehlen wuerden)
        double s = 0.0;
        for(int i = 0; i < n; i++) s += raw[(size_t)i * D + j];
        mean[j] = s / n;
        double var = 0.0;
        bool constant = true;
        double first = raw[j];
        for(int i = 0; i < n; i++){
            double v = raw[(size_t)i * D + j];
            if(v != first) constant = false;
            var += (v - mean[j]) * (v - mean[j]);
        }
        var /= n;
        sd[j] = !constant && isfinite(var) && var > 1e-24 * (1.0 + mean[j] * mean[j]) ? sqrt(var) : 0.0;
    }
    // Standardisieren; Marker-Block so gewichtet, dass er gleich viel Gesamtvarianz traegt wie die Merkmale
    int live_traits = 0, live_markers = 0;
    for(int j = 0; j < EVO_CL_TRAITS; j++) if(sd[j] > 0.0) live_traits++;
    for(int j = EVO_CL_TRAITS; j < D; j++) if(sd[j] > 0.0) live_markers++;
    double wm = live_markers > 0 && live_traits > 0 ? sqrt((double)live_traits / live_markers) : 1.0;
    double* x = malloc(sizeof(double) * (size_t)n * D);
    for(int i = 0; i < n; i++)
        for(int j = 0; j < D; j++){
            double z = sd[j] > 0.0 ? (raw[(size_t)i * D + j] - mean[j]) / sd[j] : 0.0;
            x[(size_t)i * D + j] = j >= EVO_CL_TRAITS ? z * wm : z;
        }

    // PCA
    double* cov = calloc((size_t)D * D, sizeof(double));
    for(int i = 0; i < n; i++){
        const double* row = x + (size_t)i * D;
        for(int a = 0; a < D; a++){
            if(row[a] == 0.0) continue;
            for(int b = a; b < D; b++) cov[a * D + b] += row[a] * row[b];
        }
    }
    for(int a = 0; a < D; a++) for(int b = a; b < D; b++){ cov[a * D + b] /= n; cov[b * D + a] = cov[a * D + b]; }
    double ev[D_ALL];
    double* vec = malloc(sizeof(double) * (size_t)D * D);
    jacobi_eigen(cov, D, ev, vec);
    int order[D_ALL];
    for(int j = 0; j < D; j++) order[j] = j;
    for(int a = 0; a < D; a++) for(int b = a + 1; b < D; b++) if(ev[order[b]] > ev[order[a]]){ int t = order[a]; order[a] = order[b]; order[b] = t; }
    double tot = 0.0;
    for(int j = 0; j < D; j++) if(ev[j] > 0.0) tot += ev[j];
    int pcs = 0;
    double cum = 0.0;
    while(pcs < PC_MAX && pcs < D && tot > 0.0){
        cum += ev[order[pcs]] > 0.0 ? ev[order[pcs]] : 0.0;
        pcs++;
        if(cum >= 0.9 * tot && pcs >= 2) break;
    }
    if(pcs < 1) pcs = 1;
    r->pcs = pcs;
    r->var_pc[0] = tot > 0.0 ? ev[order[0]] / tot : 0.0;
    r->var_pc[1] = tot > 0.0 && D > 1 ? ev[order[1]] / tot : 0.0;
    double* sc = malloc(sizeof(double) * (size_t)n * pcs);
    for(int i = 0; i < n; i++)
        for(int c = 0; c < pcs; c++){
            double s = 0.0;
            for(int j = 0; j < D; j++) s += x[(size_t)i * D + j] * vec[j * D + order[c]];
            sc[(size_t)i * pcs + c] = s;
            if(c < 2) r->pc[2 * i + c] = (float)s;
        }

    // K nach der Silhouette (Rousseeuw 1987) auf einer gleichmaessigen Stichprobe: s(K) = mittel (b-a)/max(a,b) mit
    // a = mittlerer Abstand zum eigenen, b = zum naechsten fremden Cluster. Anders als die Gap-Statistik haengt sie
    // nicht von einem Referenzquader ab, den Ausreisser und viele Rausch-Hauptkomponenten aufblaehen, und findet
    // auch kleine dichte Gruppen neben grossen diffusen. K = 1 gilt als Wert SIL_NONE (keine substanzielle Struktur,
    // Kaufman & Rousseeuw: < 0.25..0.5). Gewaehlt wird das kleinste K, dessen Silhouette hoechstens
    // gap_mult * SIL_SLACK unter dem Besten liegt (gap_mult 0 = bestes K, gross = groeber).
    int kmax = n / 5 < EVO_CL_MAX ? n / 5 : EVO_CL_MAX;
    if(kmax < 1) kmax = 1;
    int* lab = malloc(sizeof(int) * (size_t)n);
    int* best_lab = malloc(sizeof(int) * (size_t)n);
    int* klabs = malloc(sizeof(int) * (size_t)n * (EVO_CL_MAX + 1));
    double* cent = malloc(sizeof(double) * (size_t)EVO_CL_MAX * pcs);
    uint64_t rng = 0xC0FFEEull ^ step ^ ((uint64_t)species << 32);
    for(int k = 1; k <= kmax; k++){
        double best_rss = 1e300;
        int restarts = k == 1 ? 1 : 8;
        for(int rs = 0; rs < restarts; rs++){
            double rss = kmeans(sc, n, pcs, k, lab, cent, &rng);
            if(rss < best_rss){ best_rss = rss; memcpy(klabs + (size_t)k * n, lab, sizeof(int) * (size_t)n); }
        }
    }
    #define SIL_NONE 0.15
    #define SIL_SLACK 0.02
    #define SIL_SAMPLE 1200
    int m = n < SIL_SAMPLE ? n : SIL_SAMPLE;
    int* idx = malloc(sizeof(int) * (size_t)m);
    for(int i = 0; i < m; i++) idx[i] = (int)((long long)i * n / m);
    r->gap[1] = SIL_NONE;
    r->gap_s[1] = 0.0;
    for(int k = 2; k <= kmax; k++){
        const int* kl = klabs + (size_t)k * n;
        double total = 0.0;
        for(int ii = 0; ii < m; ii++){
            int i = idx[ii];
            double sum[EVO_CL_MAX] = {0};
            int cn[EVO_CL_MAX] = {0};
            for(int jj = 0; jj < m; jj++){
                int j = idx[jj];
                if(j == i) continue;
                double d2 = 0.0;
                for(int c = 0; c < pcs; c++){ double q = sc[(size_t)i * pcs + c] - sc[(size_t)j * pcs + c]; d2 += q * q; }
                sum[kl[j]] += sqrt(d2);
                cn[kl[j]]++;
            }
            int own = kl[i];
            if(cn[own] == 0) continue;
            double aa = sum[own] / cn[own], bb = 1e300;
            for(int c = 0; c < k; c++) if(c != own && cn[c] > 0){ double v = sum[c] / cn[c]; if(v < bb) bb = v; }
            if(bb < 1e299 && fmax(aa, bb) > 0.0) total += (bb - aa) / fmax(aa, bb);
        }
        r->gap[k] = total / m;
        r->gap_s[k] = 0.0;
    }
    free(idx);
    double best_sil = r->gap[1];
    for(int k = 2; k <= kmax; k++) if(r->gap[k] > best_sil) best_sil = r->gap[k];
    int best_k = kmax;
    for(int k = 1; k <= kmax; k++){
        if(r->gap[k] >= best_sil - gap_mult * SIL_SLACK - 1e-12){ best_k = k; break; }
    }
    memcpy(best_lab, klabs + (size_t)best_k * n, sizeof(int) * (size_t)n);
    free(klabs);
    int k = best_k;
    // nach Groesse sortieren
    int cnt[EVO_CL_MAX] = {0}, map[EVO_CL_MAX], ord[EVO_CL_MAX];
    for(int i = 0; i < n; i++) cnt[best_lab[i]]++;
    for(int c = 0; c < k; c++) ord[c] = c;
    for(int a = 0; a < k; a++) for(int b = a + 1; b < k; b++) if(cnt[ord[b]] > cnt[ord[a]]){ int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
    for(int c = 0; c < k; c++) map[ord[c]] = c;
    for(int i = 0; i < n; i++) r->label[i] = map[best_lab[i]];
    r->k = k;

    // Kennzahlen je Cluster
    double cen[EVO_CL_MAX][D_ALL];
    memset(cen, 0, sizeof(cen));
    for(int i = 0; i < n; i++){
        int c = r->label[i];
        r->size[c]++;
        r->gen[c] += gen_v[i];
        r->sexual[c] += sex_v[i] ? 1.0 : 0.0;
        if(w && r->pos){
            int qx = r->pos[2 * i] >= 0.5 * w->cfg.border_length, qy = r->pos[2 * i + 1] >= 0.5 * w->cfg.border_length;
            r->quad[c][qy * 2 + qx]++;
        }
        for(int j = 0; j < D; j++) cen[c][j] += x[(size_t)i * D + j];
        for(int j = 0; j < EVO_CL_TRAITS; j++) r->trait_mean[c][j] += raw[(size_t)i * D + j];
    }
    for(int c = 0; c < k; c++){
        double s = r->size[c] > 0 ? 1.0 / r->size[c] : 0.0;
        r->gen[c] *= s;
        r->sexual[c] *= s;
        for(int j = 0; j < D; j++) cen[c][j] *= s;
        for(int j = 0; j < EVO_CL_TRAITS; j++){
            r->trait_mean[c][j] *= s;
            r->trait_z[c][j] = sd[j] > 0.0 ? (r->trait_mean[c][j] - mean[j]) / sd[j] : 0.0;
        }
    }
    // Streuung je Merkmal im Cluster (Population, zweiter Durchlauf wegen Rundungsfehlern)
    for(int i = 0; i < n; i++){
        int c = r->label[i];
        for(int j = 0; j < EVO_CL_TRAITS; j++){ double dv = raw[(size_t)i * D + j] - r->trait_mean[c][j]; r->trait_sd[c][j] += dv * dv; }
    }
    for(int c = 0; c < k; c++)
        for(int j = 0; j < EVO_CL_TRAITS; j++) r->trait_sd[c][j] = r->size[c] > 0 ? sqrt(r->trait_sd[c][j] / r->size[c]) : 0.0;
    // F_ST-Analogon: Varianzanteil zwischen den Clustern (Merkmale, Marker, alles)
    double tot_t = 0.0, tot_m = 0.0, bet_t = 0.0, bet_m = 0.0;
    for(int i = 0; i < n; i++)
        for(int j = 0; j < D; j++){
            double v = x[(size_t)i * D + j];
            if(j < EVO_CL_TRAITS) tot_t += v * v; else tot_m += v * v;
        }
    for(int c = 0; c < k; c++)
        for(int j = 0; j < D; j++){
            double b = r->size[c] * cen[c][j] * cen[c][j];
            if(j < EVO_CL_TRAITS) bet_t += b; else bet_m += b;
        }
    r->fst_traits = tot_t > 0.0 ? bet_t / tot_t : 0.0;
    r->fst_markers = tot_m > 0.0 ? bet_m / tot_m : 0.0;
    r->fst_all = tot_t + tot_m > 0.0 ? (bet_t + bet_m) / (tot_t + tot_m) : 0.0;

    // Abstaende der Zentren + Paarungs-Akzeptanz (zufaellige Paare)
    int* first = malloc(sizeof(int) * (size_t)(k + 1));
    int* byc = malloc(sizeof(int) * (size_t)n);
    first[0] = 0;
    for(int c = 0; c < k; c++) first[c + 1] = first[c] + r->size[c];
    int fill[EVO_CL_MAX];
    for(int c = 0; c < k; c++) fill[c] = first[c];
    for(int i = 0; i < n; i++) byc[fill[r->label[i]]++] = i;
    for(int a = 0; a < k; a++){
        for(int b = 0; b < k; b++){
            double d2 = 0.0;
            for(int j = 0; j < D; j++){ double t = cen[a][j] - cen[b][j]; d2 += t * t; }
            r->dist[a][b] = sqrt(d2);
            int na = r->size[a], nb = r->size[b];
            if(!w || na == 0 || nb == 0 || (a == b && na < 2)){ r->accept[a][b] = NAN; continue; }
            int ok = 0, tries = 400;
            for(int t = 0; t < tries; t++){
                int i = byc[first[a] + (int)(urand_cl(&rng) * na)];
                int j = byc[first[b] + (int)(urand_cl(&rng) * nb)];
                if(i == j){ t--; continue; }
                if(evo_mates_accept(&w->agents[r->agent[i]].g, &w->agents[r->agent[j]].g)) ok++;
            }
            r->accept[a][b] = (double)ok / tries;
        }
    }
    free(first);
    free(byc);

    // UPGMA ueber die Cluster-Zentren (gewichtet mit der Clustergroesse)
    if(k > 1){
        double dm[2 * EVO_CL_MAX][2 * EVO_CL_MAX];
        int node[2 * EVO_CL_MAX], wsize[2 * EVO_CL_MAX];
        bool act[2 * EVO_CL_MAX];
        for(int a = 0; a < k; a++){
            node[a] = a; wsize[a] = r->size[a]; act[a] = true;
            for(int b = 0; b < k; b++) dm[a][b] = r->dist[a][b];
        }
        int nodes = k;
        for(int m = 0; m < k - 1; m++){
            int ba = -1, bb = -1;
            double bd = 1e300;
            for(int a = 0; a < nodes; a++) if(act[a]) for(int b = a + 1; b < nodes; b++) if(act[b] && dm[a][b] < bd){ bd = dm[a][b]; ba = a; bb = b; }
            if(ba < 0 || bb < 0){
                // keine gueltigen Abstaende (z. B. NaN): Baum unvollstaendig lassen statt ausserhalb zu schreiben
                for(int q = m; q < k - 1; q++){ r->merge[q][0] = r->merge[q][1] = -1; r->merge_h[q] = NAN; }
                break;
            }
            r->merge[m][0] = node[ba];
            r->merge[m][1] = node[bb];
            r->merge_h[m] = bd;
            int nn = nodes++;
            node[nn] = k + m;
            wsize[nn] = wsize[ba] + wsize[bb];
            act[nn] = true; act[ba] = act[bb] = false;
            for(int c = 0; c < nn; c++){
                if(!act[c]) continue;
                double d = (wsize[ba] * dm[ba][c] + wsize[bb] * dm[bb][c]) / (double)(wsize[ba] + wsize[bb]);
                dm[nn][c] = dm[c][nn] = d;
            }
            dm[nn][nn] = 0.0;
        }
    }

    free(x); free(cov); free(vec); free(sc); free(lab); free(best_lab); free(cent);
}
