#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "EvoLineage.h"

#define LIN_D (EVO_CL_TRAITS + EVO_CL_MARKERS)

// Ein Agent im Puffer: komplettes Genom (Merkmale + Marker), Generation, Geschlechtsflag und Linien (vorher/nachher).
typedef struct lin_rec{
    float v[LIN_D];
    float gen;
    int tag, tag2, out;
    long long id;
    unsigned char sex;
} lin_rec;

static char lin_atexit_path[300];

static void lin_atexit(void){
    if(lin_atexit_path[0]) remove(lin_atexit_path);
}

double evo_lineage_gap_mult(int level){
    if(level < 0) level = 0;
    if(level >= EVO_LIN_LEVEL_MAX) return 0.0;
    return ldexp(1.0, EVO_LIN_LEVEL_DEFAULT - level);
}

void evo_lineage_init(evo_lineage* L){
    memset(L, 0, sizeof(*L));
    L->next_due = 1;
    L->level = EVO_LIN_LEVEL_DEFAULT;
}

static void free_species(evo_lin_species* sp){
    for(int i = 0; i < sp->n; i++) free(sp->node[i].edge);
    free(sp->node);
    free(sp->last);
    memset(sp, 0, sizeof(*sp));
}

void evo_lineage_free(evo_lineage* L){
    for(int s = 0; s < 2; s++){ free_species(&L->sp[s]); free_species(&L->orig[s]); }
    if(L->buf){
        fclose(L->buf);
        remove(L->buf_path);
        if(strcmp(lin_atexit_path, L->buf_path) == 0) lin_atexit_path[0] = 0;
    }
    free(L->snap);
    for(int s = 0; s < 2; s++) free(L->members[s]);
    memset(L, 0, sizeof(*L));
    L->next_due = 1;
    L->level = EVO_LIN_LEVEL_DEFAULT;
}

int evo_lineage_shown_recs(const evo_lineage* L){ return L->orig_valid ? L->shown_recs : L->rec_count; }
int evo_lineage_shown_last(const evo_lineage* L){ return L->orig_valid ? L->shown_last : L->last_epoch; }

void evo_lineage_clear(evo_lineage* L){
    evo_lineage_free(L);
}

bool evo_lineage_due(const evo_lineage* L, int epoch){
    return !L->error && epoch >= L->next_due;
}

static int level_of(double v){
    if(!isfinite(v)) v = 0.0;
    int q = (int)lround(2.0 * log2(fabs(v) * 8.0 + 1.0));
    return v < 0.0 ? -q : q;
}

void evo_lineage_levels(const float* trait, signed char* q){
    for(int j = 0; j < EVO_CL_TRAITS; j++){
        int v = level_of(trait[j]);
        q[j] = (signed char)(v > 127 ? 127 : (v < -127 ? -127 : v));
    }
}

unsigned evo_lineage_key(const float* trait){
    // Weiche Rundung: je Gen eine logarithmische Stufe (halbe Zweierpotenzen) mit Vorzeichen, dann FNV-1a
    unsigned h = 2166136261u;
    for(int j = 0; j < EVO_CL_TRAITS; j++){
        double v = trait[j];
        if(!isfinite(v)) v = 0.0;
        int q = (int)lround(2.0 * log2(fabs(v) * 8.0 + 1.0));
        if(v < 0.0) q = -q;
        h ^= (unsigned)(q & 0xff);
        h *= 16777619u;
    }
    return (h ^ (h >> 24)) & 0xffffffu;
}

void evo_lineage_name(const evo_lin_node* n, char* out, size_t cap){
    if(n->key_dup > 0) snprintf(out, cap, "%06X.%d", n->key, n->key_dup + 1);
    else snprintf(out, cap, "%06X", n->key);
}

static bool reserve_nodes(evo_lin_species* s, int need){
    if(need <= s->cap) return true;
    int cap = s->cap ? s->cap * 2 : 64;
    while(cap < need) cap *= 2;
    evo_lin_node* v = realloc(s->node, sizeof(evo_lin_node) * (size_t)cap);
    if(v == NULL) return false;
    s->node = v;
    s->cap = cap;
    return true;
}

static bool reserve_lineages(evo_lin_species* s, int need){
    if(need <= s->last_cap) return true;
    int cap = s->last_cap ? s->last_cap * 2 : 64;
    while(cap < need) cap *= 2;
    int* v = realloc(s->last, sizeof(int) * (size_t)cap);
    if(v == NULL) return false;
    for(int i = s->last_cap; i < cap; i++) v[i] = -1;
    s->last = v;
    s->last_cap = cap;
    return true;
}

static void ingest_core(int* err, evo_lin_species* s, int epoch, int rec, int k, const int* size, const double* gen,
                        const double* sexual, const double (*trait)[EVO_CL_TRAITS], const double (*trait_sd)[EVO_CL_TRAITS], int n, const int* label,
                        const int* tag, const int* tag2, int* new_tag){
    for(int i = 0; i < n; i++) new_tag[i] = -1;
    if(k <= 0 || n <= 0) return;
    if(!reserve_nodes(s, s->n + k)){ *err = 1; return; }
    // Mitglieder je Cluster (Zaehlsortierung)
    int* start = calloc((size_t)k + 1, sizeof(int));
    int* order = malloc(sizeof(int) * (size_t)n);
    double* cnt = calloc((size_t)(s->lineages > 0 ? s->lineages : 1), sizeof(double));
    int* claimed = calloc((size_t)(s->lineages > 0 ? s->lineages : 1), sizeof(int));
    int* lineage_of = malloc(sizeof(int) * (size_t)k);
    int* touched = malloc(sizeof(int) * (size_t)(s->lineages > 0 ? s->lineages : 1));
    if(!start || !order || !cnt || !claimed || !lineage_of || !touched){
        free(start); free(order); free(cnt); free(claimed); free(lineage_of); free(touched);
        *err = 2;
        return;
    }
    for(int i = 0; i < n; i++) if(label[i] >= 0 && label[i] < k) start[label[i] + 1]++;
    for(int c = 0; c < k; c++) start[c + 1] += start[c];
    int* fill = malloc(sizeof(int) * (size_t)k);
    if(!fill){ free(start); free(order); free(cnt); free(claimed); free(lineage_of); free(touched); *err = 2; return; }
    memcpy(fill, start, sizeof(int) * (size_t)k);
    for(int i = 0; i < n; i++) if(label[i] >= 0 && label[i] < k) order[fill[label[i]]++] = i;
    free(fill);

    int base = s->n;
    int new_lineages = s->lineages;
    for(int c = 0; c < k && c < EVO_CL_MAX; c++){
        evo_lin_node* nd = &s->node[base + c];
        memset(nd, 0, sizeof(*nd));
        nd->epoch = epoch;
        nd->rec = rec;
        nd->size = size[c];
        nd->gen = (float)gen[c];
        nd->sexual = (float)sexual[c];
        for(int j = 0; j < EVO_CL_TRAITS; j++) nd->trait[j] = (float)trait[c][j];
        if(trait_sd) for(int j = 0; j < EVO_CL_TRAITS; j++) nd->trait_sd[j] = (float)trait_sd[c][j];
        nd->key = evo_lineage_key(nd->trait);
        for(int p = 0; p < c; p++) if(s->node[base + p].key == nd->key) nd->key_dup++;
        int members = start[c + 1] - start[c];
        // Linien der Mitglieder zaehlen (nur Linien mit vorhandenem Knoten sind bekannt)
        int nt = 0;
        double valid = 0.0;
        for(int q = start[c]; q < start[c + 1]; q++){
            int ts[2] = {tag[order[q]], tag2 ? tag2[order[q]] : -1};
            for(int u = 0; u < 2; u++)
                if(ts[u] < 0 || ts[u] >= s->lineages || s->last[ts[u]] < 0) ts[u] = -1;
            int known = (ts[0] >= 0) + (ts[1] >= 0);
            if(known == 0) continue;
            double wgt = 1.0 / known;
            // Elternteil ohne bekannte Linie: der Anteil des Kinds, der unbekannt ist, bleibt unbekannt
            if(tag2 && tag2[order[q]] >= 0) wgt = 0.5;
            for(int u = 0; u < 2; u++){
                int t = ts[u];
                if(t < 0) continue;
                if(cnt[t] == 0.0){
                    touched[nt++] = t;
                }
                cnt[t] += wgt;
                valid += wgt;
            }
        }
        for(int a = 0; a < nt; a++) for(int b = a + 1; b < nt; b++)
            if(cnt[touched[b]] > cnt[touched[a]] || (cnt[touched[b]] == cnt[touched[a]] && touched[b] < touched[a])){
                int t = touched[a]; touched[a] = touched[b]; touched[b] = t;
            }
        nd->untagged = members > 0 ? (float)((members - valid) / members) : 1.0f;
        if(nt > 0){
            nd->edge = malloc(sizeof(evo_lin_edge) * (size_t)nt);
            if(!nd->edge){
                for(int p = 0; p < c; p++) free(s->node[base + p].edge);
                *err = 1;
                free(start); free(order); free(cnt); free(claimed); free(lineage_of); free(touched);
                return;
            }
            for(int a = 0; a < nt; a++){
                nd->edge[a].src = s->last[touched[a]];
                nd->edge[a].share = (float)(cnt[touched[a]] / members);
            }
            nd->nedges = nt;
        }
        // Linie: staerkste bisherige Linie mit genug Anteil, die nicht schon ein groesserer Cluster fortfuehrt
        int lin = -1;
        for(int a = 0; a < nt; a++){
            double share = cnt[touched[a]] / members;
            if(share < EVO_LIN_MIN_CONTINUE) break;
            if(!claimed[touched[a]]){ lin = touched[a]; claimed[touched[a]] = 1; break; }
        }
        if(lin < 0) lin = new_lineages++;
        nd->lineage = lin;
        lineage_of[c] = lin;
        for(int a = 0; a < nt; a++) cnt[touched[a]] = 0.0;
    }
    // Kanten zeigen auf Knoten frueherer Epochen; erst jetzt werden die "letzten Knoten" der Linien umgesetzt
    if(!reserve_lineages(s, new_lineages)){
        *err = 1;
        for(int c = 0; c < k && c < EVO_CL_MAX; c++) free(s->node[base + c].edge);
        free(start); free(order); free(cnt); free(claimed); free(lineage_of); free(touched);
        return;
    }
    for(int c = 0; c < k; c++) s->last[lineage_of[c]] = base + c;
    s->lineages = new_lineages;
    s->n = base + k;
    for(int i = 0; i < n; i++) new_tag[i] = label[i] >= 0 && label[i] < k ? lineage_of[label[i]] : -1;
    free(start); free(order); free(cnt); free(claimed); free(lineage_of); free(touched);
}

void evo_lineage_ingest(evo_lineage* L, int species, int epoch, int rec, int k, const int* size, const double* gen,
                        const double* sexual, const double (*trait)[EVO_CL_TRAITS], int n, const int* label,
                        const int* tag, const int* tag2, int* new_tag){
    ingest_core(&L->error, &L->sp[species], epoch, rec, k, size, gen, sexual, trait, NULL, n, label, tag, tag2, new_tag);
}

static bool buf_open(evo_lineage* L){
    if(L->buf) return true;
    const char* dir = getenv("TEMP");
    if(!dir || !*dir) dir = getenv("TMP");
    if(!dir || !*dir) dir = ".";
    snprintf(L->buf_path, sizeof(L->buf_path), "%s\\hunterprey_lineage_%u_%x.tmp", dir, (unsigned)time(NULL), (unsigned)(size_t)L);
    L->buf = fopen(L->buf_path, "w+b");
    if(!L->buf){ L->buf_error = 1; return false; }
    snprintf(lin_atexit_path, sizeof(lin_atexit_path), "%s", L->buf_path);
    static int reg = 0;
    if(!reg){ reg = 1; atexit(lin_atexit); }
    return true;
}

// Genome aller Agenten einer Art in den Puffer schreiben (Fehler: buf_error, das Protokoll selbst laeuft weiter)
static void buf_write(evo_lineage* L, int species, int epoch, int rec, long long step, int n, evo_agent** ag,
                      const int* tag, const int* tag2, const int* out){
    if(L->buf_error || n <= 0 || !buf_open(L)) return;
    lin_rec* rows = malloc(sizeof(lin_rec) * (size_t)n);
    if(!rows){ L->buf_error = 1; return; }
    #pragma omp parallel for schedule(dynamic, 64)
    for(int i = 0; i < n; i++){
        double d[LIN_D];
        evo_cluster_row(ag[i], d);
        for(int j = 0; j < LIN_D; j++) rows[i].v[j] = (float)d[j];
        rows[i].gen = (float)ag[i]->generation;
        rows[i].sex = ag[i]->g.sexual ? 1 : 0;
        rows[i].id = ag[i]->id;
        rows[i].tag = tag[i]; rows[i].tag2 = tag2[i]; rows[i].out = out[i];
    }
    if(L->nsnap == L->snap_cap){
        int cap = L->snap_cap ? L->snap_cap * 2 : 64;
        evo_lin_snap* v = realloc(L->snap, sizeof(evo_lin_snap) * (size_t)cap);
        if(!v){ free(rows); L->buf_error = 1; return; }
        L->snap = v; L->snap_cap = cap;
    }
    fseek(L->buf, 0, SEEK_END);
    long long off = (long long)ftell(L->buf);
    size_t wr = fwrite(rows, sizeof(lin_rec), (size_t)n, L->buf);
    if(wr != (size_t)n || fflush(L->buf) != 0){ L->buf_error = 1; free(rows); return; }
    free(rows);
    evo_lin_snap* s = &L->snap[L->nsnap++];
    s->rec = rec; s->epoch = epoch; s->species = species; s->step = step; s->n = n; s->off = off;
}
bool evo_lineage_follow_sensitive(const evo_lineage* L, const evo_world* w, evo_agent** map,
                                  const evo_cluster_result* original, int species){
    int n = original->n;
    double* raw = malloc(sizeof(double) * (size_t)n * LIN_D);
    double* gen = malloc(sizeof(double) * (size_t)n);
    unsigned char* sex = malloc((size_t)n);
    if(!raw || !gen || !sex){ free(raw); free(gen); free(sex); return false; }
    #pragma omp parallel for schedule(dynamic, 64)
    for(int i = 0; i < n; i++){
        const evo_agent* a = map[original->agent[i]];
        double row[LIN_D];
        evo_cluster_row(a, row);
        for(int j = 0; j < LIN_D; j++) raw[(size_t)i * LIN_D + j] = (float)row[j];
        gen[i] = (float)a->generation;
        sex[i] = a->g.sexual ? 1 : 0;
    }
    evo_cluster_result r = {0};
    evo_cluster_rows(raw, n, gen, sex, (long long)w->step, species, evo_lineage_gap_mult(L->level), &r);
    bool ok = r.n == n && r.k > 0 && r.label;
    if(ok) evo_lineage_follow_clusters(map, original->agent, r.label, n, r.k);
    evo_cluster_free(&r);
    free(raw); free(gen); free(sex);
    return ok;
}

void evo_lineage_record(evo_lineage* L, evo_world* w, int epoch){
    evo_prepare_view(w);
    int total = w->count;
    evo_agent** map = malloc(sizeof(evo_agent*) * (size_t)(total > 0 ? total : 1));
    if(map == NULL){ L->error = 2; return; }
    int m = 0;
    if(w->is_composite){
        for(int q = 0; q < 4; q++){
            evo_world* c = w->quarter_worlds[q];
            for(int i = 0; i < c->count && m < total; i++) if(c->agents[i].alive) map[m++] = &c->agents[i];
        }
    } else {
        for(int i = 0; i < total; i++) map[m++] = &w->agents[i];
    }
    if(m != total){ free(map); L->error = 2; return; }

    int rec = L->rec_count;
    for(int sp = 0; sp < 2; sp++){
        evo_cluster_result r = {0};
        evo_cluster_compute(w, sp, &r);
        if(r.n > 0 && r.k > 0){
            int* tag = malloc(sizeof(int) * (size_t)r.n);
            int* nt = malloc(sizeof(int) * (size_t)r.n);
            int* tag2 = malloc(sizeof(int) * (size_t)r.n);
            if(tag && nt && tag2){
                for(int i = 0; i < r.n; i++){ tag[i] = map[r.agent[i]]->lin; tag2[i] = map[r.agent[i]]->lin2; }
                // Die Aufnahme gilt immer den aufgezeichneten Originalen (bei aktiver Neuberechnung liegen sie in orig)
                ingest_core(&L->error, L->orig_valid ? &L->orig[sp] : &L->sp[sp], epoch, rec, r.k, r.size, r.gen, r.sexual,
                            (const double (*)[EVO_CL_TRAITS])r.trait_mean, (const double (*)[EVO_CL_TRAITS])r.trait_sd, r.n, r.label, tag, tag2, nt);
                if(L->tracking){
                    if(L->orig_valid){
                        if(!evo_lineage_follow_sensitive(L, w, map, &r, sp)) L->tracking_error = true;
                    } else evo_lineage_follow_clusters(map, r.agent, r.label, r.n, r.k);
                }
                evo_agent** ag = malloc(sizeof(evo_agent*) * (size_t)r.n);
                if(ag){
                    for(int i = 0; i < r.n; i++) ag[i] = map[r.agent[i]];
                    buf_write(L, sp, epoch, rec, (long long)w->step, r.n, ag, tag, tag2, nt);
                    free(ag);
                } else L->buf_error = 1;
                for(int i = 0; i < r.n; i++){ map[r.agent[i]]->lin = nt[i]; map[r.agent[i]]->lin2 = -1; }
            } else L->error = 2;
            free(tag2);
            free(tag);
            free(nt);
        }
        evo_cluster_free(&r);
    }
    free(map);
    L->rec_count++;
    L->last_epoch = epoch;
    long long step = w->cfg.evo_lineage_every;
    L->next_due = epoch + (int)(step < 1 ? 1 : (step > 1000000 ? 1000000 : step));
}

static int member_cmp(const void* a, const void* b){
    long long x = ((const evo_lin_member*)a)->id, y = ((const evo_lin_member*)b)->id;
    return x < y ? -1 : x > y;
}

void evo_lineage_follow_clusters(evo_agent** agents, const int* index, const int* label, int n, int k){
    if(k < 1 || k > EVO_CL_MAX) return;
    bool tracked[EVO_CL_MAX] = {false};
    for(int i = 0; i < n; i++)
        if(label[i] >= 0 && label[i] < k && agents[index[i]]->lin_track)
            tracked[label[i]] = true;
    for(int i = 0; i < n; i++)
        if(label[i] >= 0 && label[i] < k)
            agents[index[i]]->lin_track = tracked[label[i]];
}

static bool selected_member(const evo_lineage* L, const evo_agent* a, int sp, int lineage){
    if(!a->alive || a->species != sp) return false;
    if(!L->orig_valid) return a->lin == lineage;
    evo_lin_member key = {a->id, 0};
    const evo_lin_member* m = bsearch(&key, L->members[sp], (size_t)L->member_count[sp],
                                      sizeof(key), member_cmp);
    return m && m->lineage == lineage;
}

int evo_lineage_select(evo_lineage* L, evo_world* w, int species, int node, bool track){
    if(!L || !w || species < 0 || species > 1 || node < 0 || node >= L->sp[species].n) return -1;
    const evo_lin_node* nd = &L->sp[species].node[node];
    if(nd->rec != L->rec_count - 1 ||
       (L->orig_valid && (L->member_rec[species] != nd->rec || !L->members[species]))) return -1;
    int count = 0, worlds = w->is_composite ? 4 : 1;
    for(int pass = 0; pass < 2; pass++){
        if(pass && count == 0) return 0;
        for(int q = 0; q < worlds; q++){
            evo_world* c = w->is_composite ? w->quarter_worlds[q] : w;
            for(int i = 0; i < c->count; i++){
                evo_agent* a = &c->agents[i];
                bool selected = selected_member(L, a, species, nd->lineage);
                if(!pass) count += selected;
                else if(track) a->lin_track = selected;
                else a->lin_mark = selected;
            }
        }
    }
    if(track){ L->tracking = true; L->marked = false; L->tracking_error = false; }
    else { L->marked = true; L->mark_rec = nd->rec; }
    if(w->is_composite) evo_prepare_view(w);
    return count;
}

void evo_lineage_selection_clear(evo_lineage* L, evo_world* w){
    if(!L || !w) return;
    int worlds = w->is_composite ? 4 : 1;
    for(int q = 0; q < worlds; q++){
        evo_world* c = w->is_composite ? w->quarter_worlds[q] : w;
        for(int i = 0; i < c->count; i++) c->agents[i].lin_track = c->agents[i].lin_mark = false;
    }
    L->tracking = L->marked = L->tracking_error = false;
    if(w->is_composite) evo_prepare_view(w);
}

evo_lin_kind evo_lineage_kind(const evo_lin_species* s, int node){
    const evo_lin_node* nd = &s->node[node];
    if(nd->nedges == 0) return EVO_LIN_FOUNDER;
    int own = 0;
    for(int e = 0; e < nd->nedges; e++) if(s->node[nd->edge[e].src].lineage == nd->lineage) own = 1;
    if(nd->nedges >= 2) return EVO_LIN_MERGE;
    return own ? EVO_LIN_CONTINUES : EVO_LIN_SPLIT;
}

bool evo_lineage_extinct(const evo_lineage* L, int species, int lineage){
    const evo_lin_species* s = &L->sp[species];
    if(lineage < 0 || lineage >= s->lineages || s->last[lineage] < 0) return true;
    return s->node[s->last[lineage]].epoch < evo_lineage_shown_last(L);
}

void evo_lineage_analysis_free(evo_lin_analysis* a){
    for(int i = 0; i < a->ntrack; i++) free(a->track[i].ret);
    free(a->track);
    memset(a, 0, sizeof(*a));
}

typedef struct an_track{
    signed char q[EVO_CL_TRAITS];   // Signatur des letzten Knotens
    int last_rec, last_epoch, used_rec;
    int first_epoch, nodes, key_dup;
    unsigned key;
    int nret, ret_cap;
    evo_lin_return* ret;
} an_track;

bool evo_lineage_analyze(const evo_lineage* L, int species, evo_lin_analysis* out){
    memset(out, 0, sizeof(*out));
    out->species = species;
    out->recorded = evo_lineage_shown_recs(L);
    out->ok = true;
    const evo_lin_species* s = &L->sp[species];
    an_track* T = NULL;
    int nt = 0, cap = 0;
    for(int i = 0; i < s->n && out->ok; i++){
        const evo_lin_node* nd = &s->node[i];
        signed char q[EVO_CL_TRAITS];
        evo_lineage_levels(nd->trait, q);
        int best = -1, bestd = 0;
        for(int t = 0; t < nt; t++){
            if(T[t].used_rec == nd->rec) continue;
            int d = 0, j;
            for(j = 0; j < EVO_CL_TRAITS; j++){
                int df = abs(q[j] - T[t].q[j]);
                if(df > EVO_LIN_MATCH_TOL) break;
                d += df;
            }
            if(j < EVO_CL_TRAITS) continue;
            if(best < 0 || d < bestd || (d == bestd && T[t].last_rec > T[best].last_rec)){ best = t; bestd = d; }
        }
        if(best < 0){
            if(nt == cap){
                int nc = cap ? cap * 2 : 64;
                an_track* v = realloc(T, sizeof(an_track) * (size_t)nc);
                if(!v){ out->ok = false; break; }
                T = v; cap = nc;
            }
            an_track* a = &T[nt++];
            memset(a, 0, sizeof(*a));
            a->first_epoch = nd->epoch;
            a->used_rec = -1;
            a->key = nd->key; a->key_dup = nd->key_dup;
            best = nt - 1;
        } else if(nd->rec - T[best].last_rec > 1){
            an_track* a = &T[best];
            if(a->nret == a->ret_cap){
                int nc = a->ret_cap ? a->ret_cap * 2 : 4;
                evo_lin_return* v = realloc(a->ret, sizeof(evo_lin_return) * (size_t)nc);
                if(!v){ out->ok = false; break; }
                a->ret = v; a->ret_cap = nc;
            }
            a->ret[a->nret].gone_epoch = a->last_epoch;
            a->ret[a->nret].back_epoch = nd->epoch;
            a->ret[a->nret].missing = nd->rec - a->last_rec - 1;
            a->nret++;
        }
        an_track* a = &T[best];
        memcpy(a->q, q, sizeof(q));
        a->last_rec = a->used_rec = nd->rec;
        a->last_epoch = nd->epoch;
        a->nodes++;
    }
    out->tracks = nt;
    int keep = 0;
    for(int t = 0; t < nt; t++) if(T[t].nret > 0) keep++;
    if(out->ok && keep > 0){
        out->track = calloc((size_t)keep, sizeof(evo_lin_track));
        if(!out->track) out->ok = false;
    }
    for(int t = 0; t < nt; t++){
        an_track* a = &T[t];
        if(a->nodes == 1) out->single++;
        else if(a->nret == 0) out->continuous++;
        if(a->nret > 0 && out->ok){
            evo_lin_track* o = &out->track[out->ntrack++];
            o->key = a->key; o->key_dup = a->key_dup;
            o->first_epoch = a->first_epoch; o->last_epoch = a->last_epoch;
            o->nodes = a->nodes; o->nret = a->nret; o->ret = a->ret;
            a->ret = NULL;
            out->returning++;
            out->returns += o->nret;
        }
        free(a->ret);
    }
    free(T);
    if(!out->ok){ evo_lineage_analysis_free(out); out->ok = false; }
    return out->ok;
}

// ---- Neuberechnung aus dem Genom-Puffer ----

static int cmp_u64(const void* a, const void* b){
    unsigned long long x = *(const unsigned long long*)a, y = *(const unsigned long long*)b;
    return x < y ? -1 : (x > y);
}

evo_lin_job* evo_lineage_job_create(const evo_lineage* L, int level){
    if(!L->buf || L->nsnap <= 0) return NULL;
    fflush(L->buf);
    evo_lin_job* j = calloc(1, sizeof(*j));
    if(!j) return NULL;
    j->member_rec[0] = j->member_rec[1] = -1;
    j->snap = malloc(sizeof(evo_lin_snap) * (size_t)L->nsnap);
    if(!j->snap){ free(j); return NULL; }
    memcpy(j->snap, L->snap, sizeof(evo_lin_snap) * (size_t)L->nsnap);
    j->nsnap = L->nsnap;
    j->level = level;
    snprintf(j->path, sizeof(j->path), "%s", L->buf_path);
    for(int i = 0; i < j->nsnap; i++){
        if(j->snap[i].rec + 1 > j->recs) j->recs = j->snap[i].rec + 1;
        if(j->snap[i].epoch > j->last_epoch) j->last_epoch = j->snap[i].epoch;
    }
    return j;
}

void evo_lineage_job_discard(evo_lin_job* j){
    if(!j) return;
    for(int s = 0; s < 2; s++) free_species(&j->out[s]);
    for(int s = 0; s < 2; s++) free(j->members[s]);
    free(j->snap);
    free(j);
}

void evo_lineage_job_run(evo_lin_job* j){
    int err = 0;
    double gm = evo_lineage_gap_mult(j->level);
    FILE* f = fopen(j->path, "rb");
    int* pmap[2] = {NULL, NULL};
    int pn[2] = {0, 0}, prec[2] = {-2, -2};
    j->ok = f != NULL;
    for(int si = 0; si < j->nsnap && j->ok; si++){
        if(j->cancel){ j->ok = false; break; }
        const evo_lin_snap* sn = &j->snap[si];
        int n = sn->n, sp = sn->species;
        lin_rec* rows = malloc(sizeof(lin_rec) * (size_t)n);
        double* raw = malloc(sizeof(double) * (size_t)n * LIN_D);
        double* gen = malloc(sizeof(double) * (size_t)n);
        unsigned char* sex = malloc((size_t)n);
        int* tag = malloc(sizeof(int) * (size_t)n);
        int* tag2 = malloc(sizeof(int) * (size_t)n);
        int* nt = malloc(sizeof(int) * (size_t)n);
        unsigned long long* pairs = malloc(sizeof(unsigned long long) * (size_t)n);
        if(!rows || !raw || !gen || !sex || !tag || !tag2 || !nt || !pairs ||
           fseek(f, (long)sn->off, SEEK_SET) != 0 || fread(rows, sizeof(lin_rec), (size_t)n, f) != (size_t)n) j->ok = false;
        if(j->ok){
            bool chain = prec[sp] == sn->rec - 1;
            for(int i = 0; i < n; i++){
                for(int c = 0; c < LIN_D; c++) raw[(size_t)i * LIN_D + c] = rows[i].v[c];
                gen[i] = rows[i].gen;
                sex[i] = rows[i].sex;
                int a = rows[i].tag, b = rows[i].tag2;
                tag[i] = chain && a >= 0 && a < pn[sp] ? pmap[sp][a] : -1;
                tag2[i] = chain && b >= 0 && b < pn[sp] ? pmap[sp][b] : -1;
            }
            evo_cluster_result r = {0};
            evo_cluster_rows(raw, n, gen, sex, sn->step, sp, gm, &r);
            if(r.n > 0 && r.k > 0){
                ingest_core(&err, &j->out[sp], sn->epoch, sn->rec, r.k, r.size, r.gen, r.sexual,
                            (const double (*)[EVO_CL_TRAITS])r.trait_mean, (const double (*)[EVO_CL_TRAITS])r.trait_sd, n, r.label, tag, tag2, nt);
                if(err) j->ok = false;
                if(j->ok && sn->rec == j->recs - 1){
                    j->members[sp] = malloc(sizeof(evo_lin_member) * (size_t)n);
                    if(!j->members[sp]) j->ok = false;
                    else {
                        for(int i = 0; i < n; i++){
                            j->members[sp][i].id = rows[i].id;
                            j->members[sp][i].lineage = nt[i];
                        }
                        qsort(j->members[sp], (size_t)n, sizeof(evo_lin_member), member_cmp);
                        j->member_count[sp] = n;
                        j->member_rec[sp] = sn->rec;
                    }
                }
            } else j->ok = false;
            evo_cluster_free(&r);
            // Zuordnung "Linie der Originalaufnahme -> neue Linie" (Mehrheit) fuer die naechste Epoche
            free(pmap[sp]); pmap[sp] = NULL; pn[sp] = 0; prec[sp] = sn->rec;
            if(j->ok){
                int m = 0, maxo = -1;
                for(int i = 0; i < n; i++) if(rows[i].out >= 0 && nt[i] >= 0){
                    pairs[m++] = ((unsigned long long)rows[i].out << 32) | (unsigned)nt[i];
                    if(rows[i].out > maxo) maxo = rows[i].out;
                }
                qsort(pairs, (size_t)m, sizeof(pairs[0]), cmp_u64);
                pmap[sp] = malloc(sizeof(int) * (size_t)(maxo + 1 > 0 ? maxo + 1 : 1));
                if(pmap[sp]){
                    pn[sp] = maxo + 1;
                    for(int o = 0; o <= maxo; o++) pmap[sp][o] = -1;
                    for(int a = 0; a < m;){
                        int b = a;
                        while(b < m && (pairs[b] >> 32) == (pairs[a] >> 32)) b++;
                        int best = -1, bestc = 0;
                        for(int c = a; c < b;){
                            int d = c;
                            while(d < b && pairs[d] == pairs[c]) d++;
                            if(d - c > bestc){ bestc = d - c; best = (int)(pairs[c] & 0xffffffffu); }
                            c = d;
                        }
                        pmap[sp][(int)(pairs[a] >> 32)] = best;
                        a = b;
                    }
                } else j->ok = false;
            }
        }
        free(rows); free(raw); free(gen); free(sex); free(tag); free(tag2); free(nt); free(pairs);
        j->progress = si + 1;
    }
    if(f) fclose(f);
    free(pmap[0]); free(pmap[1]);
    j->done = 1;
}

void evo_lineage_restore(evo_lineage* L){
    if(L->orig_valid){
        for(int s = 0; s < 2; s++){
            free_species(&L->sp[s]);
            L->sp[s] = L->orig[s];
            memset(&L->orig[s], 0, sizeof(L->orig[s]));
        }
        for(int s = 0; s < 2; s++){
            free(L->members[s]);
            L->members[s] = NULL;
            L->member_count[s] = 0;
            L->member_rec[s] = -1;
        }
        L->orig_valid = false;
    }
    L->level = EVO_LIN_LEVEL_DEFAULT;
    L->view_gen++;
}

bool evo_lineage_job_apply(evo_lineage* L, evo_lin_job* j){
    if(!j) return false;
    if(!j->done || !j->ok || j->cancel){ evo_lineage_job_discard(j); return false; }
    if(j->level == EVO_LIN_LEVEL_DEFAULT){
        evo_lineage_restore(L);
        evo_lineage_job_discard(j);
        return true;
    }
    for(int s = 0; s < 2; s++){
        if(L->orig_valid) free_species(&L->sp[s]);
        else { L->orig[s] = L->sp[s]; memset(&L->sp[s], 0, sizeof(L->sp[s])); }
        L->sp[s] = j->out[s];
        memset(&j->out[s], 0, sizeof(j->out[s]));
        free(L->members[s]);
        L->members[s] = j->members[s];
        L->member_count[s] = j->member_count[s];
        L->member_rec[s] = j->member_rec[s];
        j->members[s] = NULL;
    }
    L->orig_valid = true;
    L->level = j->level;
    L->shown_recs = j->recs;
    L->shown_last = j->last_epoch;
    L->view_gen++;
    evo_lineage_job_discard(j);
    return true;
}
