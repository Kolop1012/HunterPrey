#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "Model/Config.h"
#include "Model/Evolution.h"
#include "Model/EvoCluster.h"
#include "Model/EvoLineage.h"

static int fails = 0;
#define CHECK(c, msg) do{ if(!(c)){ printf("FAIL: %s (line %d)\n", msg, __LINE__); fails++; } }while(0)

static double TR[8][EVO_CL_TRAITS];

// Eine Epoche: Cluster c hat size[c] Agenten, deren Tags aus tagsrc[c] (Liste je Agent) kommen.
static void feed(evo_lineage* L, int epoch, int rec, int k, int* nsz, int** tags, int* out_tag){
    int n = 0, size[8];
    int label[256], tag[256];
    double gen[8], sex[8];
    for(int c = 0; c < k; c++){
        size[c] = nsz[c]; gen[c] = 1.0; sex[c] = 0.0;
        for(int j = 0; j < nsz[c]; j++){ label[n] = c; tag[n] = tags[c][j]; n++; }
    }
    evo_lineage_ingest(L, EVO_PREY, epoch, rec, k, size, gen, sex, (const double (*)[EVO_CL_TRAITS])TR, n, label, tag, NULL, out_tag);
    L->rec_count = rec + 1;
    L->last_epoch = epoch;
}

int main(void){
    {
        evo_agent a[6] = {0};
        evo_agent* p[6];
        int idx[6] = {0, 1, 2, 3, 4, 5};
        int split[6] = {0, 1, 1, 2, 2, 2};
        int merge[6] = {0, 0, 1, 1, 2, 2};
        for(int i = 0; i < 6; i++) p[i] = &a[i];
        a[0].lin_track = a[1].lin_track = true;
        evo_lineage_follow_clusters(p, idx, split, 6, 3);
        CHECK(a[0].lin_track && a[1].lin_track && a[2].lin_track && !a[3].lin_track, "Verfolgung folgt beiden Abspaltungen");
        evo_lineage_follow_clusters(p, idx, merge, 6, 3);
        CHECK(a[3].lin_track && !a[4].lin_track && !a[5].lin_track, "Verfolgung folgt Verschmelzung, nicht fremdem Cluster");
    }
    evo_lineage L;
    evo_lineage_init(&L);
    memset(TR, 0, sizeof(TR));
    int out[256];
    const evo_lin_species* sp = &L.sp[EVO_PREY];

    // Epoche 1: ein Cluster ohne Vorfahren -> Gruender
    int a1[10]; for(int i = 0; i < 10; i++) a1[i] = -1;
    int* t1[1] = {a1}; int n1[1] = {10};
    feed(&L, 1, 0, 1, n1, t1, out);
    CHECK(sp->n == 1 && evo_lineage_kind(sp, 0) == EVO_LIN_FOUNDER, "Gruender");
    int l0 = sp->node[0].lineage;
    CHECK(out[0] == l0, "Agenten erhalten die Linie");

    // Epoche 2: Cluster A (8 Agenten, Linie l0) und B (4 Agenten, Linie l0) -> A setzt fort, B spaltet ab
    int a2[8], b2[4];
    for(int i = 0; i < 8; i++) a2[i] = l0;
    for(int i = 0; i < 4; i++) b2[i] = l0;
    int* t2[2] = {a2, b2}; int n2[2] = {8, 4};
    feed(&L, 2, 1, 2, n2, t2, out);
    CHECK(sp->n == 3, "zwei neue Knoten");
    int cont = 0, split = 0;
    for(int i = 1; i < 3; i++){
        evo_lin_kind k = evo_lineage_kind(sp, i);
        if(k == EVO_LIN_CONTINUES) cont++;
        if(k == EVO_LIN_SPLIT) split++;
    }
    CHECK(cont == 1 && split == 1, "eine Fortsetzung und eine Abspaltung");
    CHECK(sp->node[1].lineage == l0, "groesster Cluster behaelt die Linie");
    int ls = sp->node[2].lineage;
    CHECK(ls != l0 && sp->node[2].nedges == 1 && sp->node[sp->node[2].edge[0].src].lineage == l0, "Abspaltung zeigt auf Eltern");

    // Epoche 3: ein Cluster aus beiden Linien -> Verschmelzung; Zuwanderer (-1) bleiben ohne Kante
    int a3[14];
    for(int i = 0; i < 7; i++) a3[i] = l0;
    for(int i = 7; i < 12; i++) a3[i] = ls;
    a3[12] = a3[13] = -1;
    int* t3[1] = {a3}; int n3[1] = {14};
    feed(&L, 3, 2, 1, n3, t3, out);
    const evo_lin_node* m = &sp->node[sp->n - 1];
    CHECK(evo_lineage_kind(sp, sp->n - 1) == EVO_LIN_MERGE && m->nedges == 2, "Verschmelzung");
    CHECK(fabs(m->untagged - 2.0 / 14.0) < 1e-6, "Zuwanderer ohne Vorfahren-Linie");
    CHECK(evo_lineage_extinct(&L, EVO_PREY, ls) == 0 || sp->last[ls] >= 0, "Linie ls bekannt");
    CHECK(evo_lineage_extinct(&L, EVO_PREY, ls), "ls ausgestorben (endet vor der letzten Epoche)");
    CHECK(!evo_lineage_extinct(&L, EVO_PREY, l0), "l0 lebt");

    // Epoche 4: nur Zuwanderer -> neuer Gruender, die alte Linie stirbt aus
    int a4[6]; for(int i = 0; i < 6; i++) a4[i] = -1;
    int* t4[1] = {a4}; int n4[1] = {6};
    feed(&L, 4, 3, 1, n4, t4, out);
    CHECK(evo_lineage_kind(sp, sp->n - 1) == EVO_LIN_FOUNDER, "Zuwanderer gruenden neue Linie");
    CHECK(evo_lineage_extinct(&L, EVO_PREY, l0), "l0 ausgestorben");

    // Namen: gleiche Gene -> gleicher Schluessel, aber verschiedene Linien-Nummern (Kollision ist erlaubt)
    float ta[EVO_CL_TRAITS], tb[EVO_CL_TRAITS];
    for(int i = 0; i < EVO_CL_TRAITS; i++) ta[i] = tb[i] = 0.5f;
    CHECK(evo_lineage_key(ta) == evo_lineage_key(tb) && evo_lineage_key(ta) < (1u << 24), "Schluessel stabil, 24 Bit");
    tb[0] = 50.0f;
    CHECK(evo_lineage_key(ta) != evo_lineage_key(tb), "andere Gene -> anderer Schluessel");
    int a5[2] = {-1, -1}, b5[2] = {-1, -1};
    for(int i = 0; i < EVO_CL_TRAITS; i++) TR[0][i] = TR[1][i] = 0.5;
    int* t5[2] = {a5, b5}; int n5[2] = {2, 2};
    feed(&L, 5, 4, 2, n5, t5, out);
    {
        const evo_lin_node* p = &sp->node[sp->n - 2]; const evo_lin_node* q = &sp->node[sp->n - 1];
        char s1[24], s2[24];
        evo_lineage_name(p, s1, sizeof s1); evo_lineage_name(q, s2, sizeof s2);
        CHECK(p->key == q->key && p->lineage != q->lineage && strcmp(s1, s2) != 0, "Namenskollision wird gekennzeichnet");
    }

    // Alle Epochen bleiben erhalten (> 2048), fruehe Epochen sind abrufbar, Abspaltung/Verschmelzung im Wechsel
    evo_lineage_clear(&L);
    int prev = -1;
    const int EPOCHS = 3000;
    for(int e = 0; e < EPOCHS; e++){
        int ar[8];
        for(int i = 0; i < 8; i++) ar[i] = prev;
        int* tt[1] = {ar}; int nn[1] = {8};
        int* t2[2] = {ar, ar}; int n2b[2] = {5, 3};
        if(e % 100 == 50) feed(&L, e + 1, L.rec_count, 2, n2b, t2, out);   // Abspaltung
        else feed(&L, e + 1, L.rec_count, 1, nn, tt, out);
        prev = out[0];
    }
    CHECK(L.rec_count == EPOCHS && L.error == 0, "alle Epochen im Protokoll, kein Fehler");
    CHECK(sp->node[0].epoch == 1 && sp->node[0].rec == 0, "erste Epoche abrufbar");
    int found_early = 0, splits = 0;
    for(int i = 0; i < sp->n; i++){
        if(sp->node[i].epoch == 51) found_early = 1;
        if(evo_lineage_kind(sp, i) == EVO_LIN_SPLIT) splits++;
    }
    CHECK(found_early && splits == EPOCHS / 100, "fruehe Abspaltung (Epoche 51) und alle Abspaltungen erhalten");
    CHECK(sp->lineages == 1 + EPOCHS / 100, "Linien-Anzahl");
    CHECK(sp->node[sp->n - 1].rec == EPOCHS - 1, "juengster Eintrag");

    // Zwei Eltern: Kinder mit lin = A, lin2 = B tragen je 1/2 zu beiden Linien -> Verschmelzung mit zwei Kanten
    evo_lineage_clear(&L);
    {
        int fa[6], fb[6];
        for(int i = 0; i < 6; i++) fa[i] = fb[i] = -1;
        int* f2[2] = {fa, fb}; int fn[2] = {6, 6};
        feed(&L, 1, 0, 2, fn, f2, out);
        int la = sp->node[0].lineage, lb = sp->node[1].lineage;
        CHECK(la != lb, "zwei Gruender");
        int c1[10], c2[10];
        for(int i = 0; i < 10; i++){ c1[i] = la; c2[i] = lb; }
        int* t1c[1] = {c1}; int n1c[1] = {10};
        int labels[10] = {0};
        double gen[1] = {1.0}, sex[1] = {1.0};
        int size[1] = {10};
        int nt[10];
        evo_lineage_ingest(&L, EVO_PREY, 2, 1, 1, size, gen, sex, (const double (*)[EVO_CL_TRAITS])TR, 10, labels, c1, c2, nt);
        (void)t1c; (void)n1c;
        const evo_lin_node* mm = &sp->node[sp->n - 1];
        CHECK(mm->nedges == 2 && evo_lineage_kind(sp, sp->n - 1) == EVO_LIN_MERGE, "beide Eltern-Linien ergeben eine Verschmelzung");
        CHECK(fabs(mm->edge[0].share - 0.5) < 1e-6 && fabs(mm->edge[1].share - 0.5) < 1e-6, "je Elternteil die Haelfte");
        CHECK(mm->untagged < 1e-6, "alle Kinder haben bekannte Vorfahren");
        // ein Elternteil unbekannt (Zuwanderer-Kopie ohne Linie): nur der halbe Anteil ist bekannt
        int d2[10];
        for(int i = 0; i < 10; i++) d2[i] = -1;
        evo_lineage_ingest(&L, EVO_PREY, 3, 2, 1, size, gen, sex, (const double (*)[EVO_CL_TRAITS])TR, 10, labels, c1, d2, nt);
        mm = &sp->node[sp->n - 1];
        CHECK(fabs(mm->untagged - 0.0) < 1e-6, "ohne zweiten Elternteil zaehlt der eine voll");
    }
    // leer
    evo_lineage_clear(&L);
    CHECK(L.rec_count == 0 && sp->n == 0, "leer");
    evo_lineage_free(&L);

    // Viele Vorfahren: 6 Linien, eine davon mit 2.5 %: alle Kanten bleiben erhalten (keine Obergrenze, kein Mindestanteil)
    {
        evo_lineage M;
        evo_lineage_init(&M);
        const evo_lin_species* ms = &M.sp[EVO_PREY];
        int f[6] = {-1, -1, -1, -1, -1, -1}, o6[256];
        int* ft[6] = {f, f + 1, f + 2, f + 3, f + 4, f + 5};
        int fn[6] = {1, 1, 1, 1, 1, 1};
        {
            int label[6], tag[6], size[6] = {1, 1, 1, 1, 1, 1};
            double g[6] = {1, 1, 1, 1, 1, 1}, sx[6] = {0};
            for(int i = 0; i < 6; i++){ label[i] = i; tag[i] = -1; }
            (void)ft; (void)fn;
            evo_lineage_ingest(&M, EVO_PREY, 1, 0, 6, size, g, sx, (const double (*)[EVO_CL_TRAITS])TR, 6, label, tag, NULL, o6);
            M.rec_count = 1; M.last_epoch = 1;
        }
        int src[6]; for(int i = 0; i < 6; i++) src[i] = ms->node[i].lineage;
        int cntv[6] = {120, 30, 20, 15, 10, 5};
        int label[256], tag[256], n = 0;
        for(int l = 0; l < 6; l++) for(int j = 0; j < cntv[l]; j++){ label[n] = 0; tag[n] = src[l]; n++; }
        int size[1] = {n};
        double g[1] = {1}, sx[1] = {0};
        evo_lineage_ingest(&M, EVO_PREY, 2, 1, 1, size, g, sx, (const double (*)[EVO_CL_TRAITS])TR, n, label, tag, NULL, o6);
        const evo_lin_node* mn = &ms->node[ms->n - 1];
        CHECK(mn->nedges == 6, "alle 6 Vorfahren-Linien bleiben als Kanten");
        CHECK(mn->nedges == 6 && fabs(mn->edge[5].share - 5.0 / 200.0) < 1e-6, "auch der Anteil unter 10 % bleibt");
        CHECK(mn->nedges == 6 && mn->edge[0].share >= mn->edge[1].share && mn->edge[4].share >= mn->edge[5].share, "absteigend sortiert");
        CHECK(evo_lineage_kind(ms, ms->n - 1) == EVO_LIN_MERGE, "viele Vorfahren: Verschmelzung");
        evo_lineage_free(&M);
    }
    // Analyse: Wiederkehr aehnlicher Cluster
    {
        const double A = 1.0, A2 = 1.3, B = 3.0, X = 9.0, Y = 27.0;
        evo_lineage M;
        evo_lin_analysis an;
        // ein Cluster mit Merkmalswert v (alle Gene gleich)
        #define NODE(sp_, rec_, ep_, v_) do{ int sz_[1] = {1}, lb_[1] = {0}, tg_[1] = {-1}, o_[1]; double g_[1] = {1}, sx_[1] = {0}; \
            for(int j_ = 0; j_ < EVO_CL_TRAITS; j_++) TR[0][j_] = (v_); \
            evo_lineage_ingest(&M, (sp_), (ep_), (rec_), 1, sz_, g_, sx_, (const double (*)[EVO_CL_TRAITS])TR, 1, lb_, tg_, NULL, o_); \
            if(M.rec_count < (rec_) + 1){ M.rec_count = (rec_) + 1; } M.last_epoch = (ep_); }while(0)
        // A, A, (Luecke B B), A: eine Rueckkehr mit 2 fehlenden Epochen
        evo_lineage_init(&M);
        NODE(EVO_PREY, 0, 1, A); NODE(EVO_PREY, 1, 2, A); NODE(EVO_PREY, 2, 3, B); NODE(EVO_PREY, 3, 4, B); NODE(EVO_PREY, 4, 5, A);
        CHECK(evo_lineage_analyze(&M, EVO_PREY, &an) && an.ok, "Analyse laeuft");
        CHECK(an.tracks == 2 && an.returning == 1 && an.returns == 1 && an.continuous == 1, "Rueckkehr nach Abwesenheit, B durchgehend");
        CHECK(an.ntrack == 1 && an.track[0].ret[0].gone_epoch == 2 && an.track[0].ret[0].back_epoch == 5 && an.track[0].ret[0].missing == 2, "Epochen der Rueckkehr");
        evo_lineage_analysis_free(&an);
        // durchgehend, mit Rundungs-Rauschen (eine Stufe) und ausgelassenen Epochen (every=2): keine Rueckkehr
        evo_lineage_free(&M); evo_lineage_init(&M);
        NODE(EVO_PREY, 0, 1, A); NODE(EVO_PREY, 1, 3, A2); NODE(EVO_PREY, 2, 5, A); NODE(EVO_PREY, 3, 7, A2);
        evo_lineage_analyze(&M, EVO_PREY, &an);
        CHECK(an.tracks == 1 && an.returning == 0 && an.continuous == 1, "durchgehend (Rauschen, ausgelassene Epochen) ist keine Rueckkehr");
        evo_lineage_analysis_free(&an);
        // mehrere Rueckkehren: A X A Y A
        evo_lineage_free(&M); evo_lineage_init(&M);
        NODE(EVO_PREY, 0, 1, A); NODE(EVO_PREY, 1, 2, X); NODE(EVO_PREY, 2, 3, A); NODE(EVO_PREY, 3, 4, Y); NODE(EVO_PREY, 4, 5, A);
        evo_lineage_analyze(&M, EVO_PREY, &an);
        CHECK(an.returning == 1 && an.returns == 2 && an.track[0].nret == 2 && an.track[0].nodes == 3, "zwei Rueckkehren derselben Spur");
        evo_lineage_analysis_free(&an);
        // Arten getrennt: Beute A, Hunter A, Beute A -> nur Beute hat eine Luecke
        evo_lineage_free(&M); evo_lineage_init(&M);
        NODE(EVO_PREY, 0, 1, A); NODE(EVO_HUNTER, 1, 2, A); NODE(EVO_PREY, 2, 3, A);
        evo_lineage_analyze(&M, EVO_PREY, &an);
        CHECK(an.returning == 1 && an.track[0].ret[0].missing == 1, "Beute: Luecke");
        evo_lineage_analysis_free(&an);
        evo_lineage_analyze(&M, EVO_HUNTER, &an);
        CHECK(an.tracks == 1 && an.returning == 0, "Hunter wird nicht mit Beute verknuepft");
        evo_lineage_analysis_free(&an);
        // Namens-Kollision: gleicher Hex-Name, aber andere Signatur -> getrennte Spuren; A kehrt zurueck
        evo_lineage_free(&M); evo_lineage_init(&M);
        NODE(EVO_PREY, 0, 1, A); NODE(EVO_PREY, 1, 2, B); NODE(EVO_PREY, 2, 3, A);
        for(int i = 0; i < M.sp[EVO_PREY].n; i++) M.sp[EVO_PREY].node[i].key = 0xABCDEF;
        evo_lineage_analyze(&M, EVO_PREY, &an);
        CHECK(an.tracks == 2 && an.returning == 1, "gleicher Name allein ist keine Gleichheit");
        evo_lineage_analysis_free(&an);
        // zwei aehnliche Cluster in derselben Epoche sind zwei Spuren
        evo_lineage_free(&M); evo_lineage_init(&M);
        {
            int sz[2] = {1, 1}, lb[2] = {0, 1}, tg[2] = {-1, -1}, o[2]; double g[2] = {1, 1}, sx[2] = {0, 0};
            for(int c = 0; c < 2; c++) for(int j = 0; j < EVO_CL_TRAITS; j++) TR[c][j] = A;
            evo_lineage_ingest(&M, EVO_PREY, 1, 0, 2, sz, g, sx, (const double (*)[EVO_CL_TRAITS])TR, 2, lb, tg, NULL, o);
            M.rec_count = 1; M.last_epoch = 1;
        }
        evo_lineage_analyze(&M, EVO_PREY, &an);
        CHECK(an.tracks == 2 && an.returning == 0, "zwei aehnliche Cluster einer Epoche");
        evo_lineage_analysis_free(&an);
        // leer
        evo_lineage_free(&M); evo_lineage_init(&M);
        CHECK(evo_lineage_analyze(&M, EVO_PREY, &an) && an.tracks == 0 && an.recorded == 0, "leerer Verlauf");
        evo_lineage_analysis_free(&an);
        evo_lineage_free(&M);
        #undef NODE
    }
    // Echte Welt: Kinder erben die Linie, Viertelwelten bekommen die Marken zurueck
    for(int iso = 0; iso < 2; iso++){
        sim_config c;
        cfg_defaults(&c);
        c.evo_mode = true;
        c.evo_quadrants = true;
        c.evo_isolated_quarters = iso;
        c.evo_sexual_start = 1.0;
        c.evo_mate_output = false;
        c.evo_start_hunters = 30; c.evo_start_prey = 120;
        c.evo_max_agents = 600;
        c.border_length = 400;
        cfg_validate(&c);
        evo_world* w = evo_create(&c, 7);
        evo_lineage R;
        evo_lineage_init(&R);
        for(int e = 1; e <= 3; e++){
            for(int s = 0; s < 150; s++) evo_step(w);
            evo_lineage_record(&R, w, e);
        }
        {
            evo_lin_job* j = evo_lineage_job_create(&R, EVO_LIN_LEVEL_MAX);
            CHECK(j != NULL, "Auswahl: Neuberechnung angelegt");
            if(j){
                evo_lineage_job_run(j);
                CHECK(evo_lineage_job_apply(&R, j), "Auswahl: Neuberechnung uebernommen");
                int node = -1;
                for(int i = 0; i < R.sp[EVO_PREY].n; i++)
                    if(R.sp[EVO_PREY].node[i].rec == R.rec_count - 1){ node = i; break; }
                CHECK(node >= 0, "Auswahl: aktueller Beuteknoten vorhanden");
                if(node >= 0){
                    int expected = R.sp[EVO_PREY].node[node].size;
                    int marked = evo_lineage_select(&R, w, EVO_PREY, node, false);
                    CHECK(marked == expected && R.marked, "Neuberechneter Cluster markiert genau seine lebenden IDs");
                    int tracked = evo_lineage_select(&R, w, EVO_PREY, node, true);
                    CHECK(tracked == expected && R.tracking && !R.marked, "Neuberechneter Cluster wird verfolgt");
                    int actual = 0;
                    int accurate = 1;
                    for(int i = 0; i < w->count; i++){
                        const evo_agent* a = &w->agents[i];
                        if(!a->alive) continue;
                        if(a->lin_track) actual++;
                        int wanted = 0;
                        if(a->species == EVO_PREY)
                            for(int m = 0; m < R.member_count[EVO_PREY]; m++)
                                if(R.members[EVO_PREY][m].id == a->id
                                   && R.members[EVO_PREY][m].lineage == R.sp[EVO_PREY].node[node].lineage)
                                    wanted = 1;
                        if(a->lin_track != wanted) accurate = 0;
                    }
                    CHECK(actual == expected, "Arena-Ansicht und Viertelwelten zeigen dieselbe Auswahl");
                    CHECK(accurate, "Jede ausgewaehlte ID gehoert zum richtigen Cluster und zur richtigen Art");
                    evo_lineage_selection_clear(&R, w);
                    CHECK(!R.marked && !R.tracking, "Clear Tracking loescht beide Modi");
                }
                evo_lineage_restore(&R);
                int orig_node = -1;
                for(int i = 0; i < R.sp[EVO_PREY].n; i++)
                    if(R.sp[EVO_PREY].node[i].rec == R.rec_count - 1){ orig_node = i; break; }
                if(orig_node >= 0){
                    CHECK(evo_lineage_select(&R, w, EVO_PREY, orig_node, false) == R.sp[EVO_PREY].node[orig_node].size,
                          "Standardansicht markiert den Original-Cluster");
                    evo_lineage_selection_clear(&R, w);
                } else CHECK(0, "Standardansicht: aktueller Knoten");
            }
        }
        int tagged = 0, alive = 0;
        for(int i = 0; i < w->count; i++) if(w->agents[i].alive){ alive++; if(w->agents[i].lin >= 0) tagged++; }
        printf("iso=%d alive=%d tagged=%d nodes=%d/%d\n", iso, alive, tagged, R.sp[0].n, R.sp[1].n);
        CHECK(R.rec_count == 3 && R.sp[0].n + R.sp[1].n >= 3, "Welt protokolliert");
        int two = 0;
        for(int e2 = 4; e2 <= 12; e2++){
            for(int s = 0; s < 1500; s++) evo_step(w);
            evo_prepare_view(w);
            for(int i = 0; i < w->count; i++) if(w->agents[i].alive && w->agents[i].lin2 >= 0) two++;
        }
        printf("  Agenten mit zwei Eltern-Linien: %d, Geburten %d/%d\n", two, (int)w->st[0].births, (int)w->st[1].births);
        CHECK(two > 0, "sexuelle Kinder tragen die Linie des zweiten Elternteils");
        CHECK(tagged == alive, "alle Lebenden tragen eine Linie (auch Viertelwelten)");
        // Empfindlichkeit: Neuberechnung aus dem Genom-Puffer
        {
            CHECK(R.buf != NULL && R.nsnap >= 3 && !R.buf_error, "Genom-Puffer geschrieben");
            int orig_n[2] = {R.sp[0].n, R.sp[1].n};
            int nodes_at[3] = {0, 0, 0};
            int levels[3] = {0, EVO_LIN_LEVEL_DEFAULT, EVO_LIN_LEVEL_MAX};
            for(int li = 0; li < 3; li++){
                evo_lin_job* job = evo_lineage_job_create(&R, levels[li]);
                CHECK(job != NULL, "Job");
                if(!job) continue;
                evo_lineage_job_run(job);
                CHECK(job->ok && job->done, "Neuberechnung ok");
                CHECK(evo_lineage_job_apply(&R, job), "Neuberechnung uebernommen");
                nodes_at[li] = R.sp[0].n + R.sp[1].n;
                CHECK(R.sp[0].n >= 1 && R.sp[1].n >= 1 && R.level == levels[li], "beide Arten neu berechnet");
                for(int s2 = 0; s2 < 2; s2++){
                    int sum = 0;
                    for(int q = 0; q < R.sp[s2].n; q++) sum += R.sp[s2].node[q].size;
                    int expect = 0;
                    for(int q = 0; q < R.nsnap; q++) if(R.snap[q].species == s2) expect += R.snap[q].n;
                    CHECK(sum == expect, "jeder Agent liegt in genau einem Cluster");
                }
            }
            printf("  Knoten Stufe 0/4/8: %d/%d/%d\n", nodes_at[0], nodes_at[1], nodes_at[2]);
            CHECK(nodes_at[0] <= nodes_at[2], "grober klassifiziert: nicht mehr Knoten als fein");
            CHECK(nodes_at[1] == orig_n[0] + orig_n[1], "Standard-Stufe: Originale unveraendert");
            for(int s2 = 0; s2 < 2; s2++) CHECK(R.orig[s2].n == orig_n[s2] || !R.orig_valid, "Originale bleiben erhalten");
            evo_lineage_restore(&R);
            CHECK(!R.orig_valid && R.sp[0].n == orig_n[0] && R.sp[1].n == orig_n[1] && R.level == EVO_LIN_LEVEL_DEFAULT,
                  "Zurueck auf Standard stellt die Originale wieder her");
            // Aufzeichnen waehrend einer Neuberechnung veraendert nur die Originale
            evo_lin_job* job = evo_lineage_job_create(&R, EVO_LIN_LEVEL_MAX);
            evo_lineage_job_run(job);
            evo_lineage_job_apply(&R, job);
            int shown = R.sp[0].n + R.sp[1].n;
            for(int s = 0; s < 150; s++) evo_step(w);
            evo_lineage_record(&R, w, 4);
            CHECK(R.sp[0].n + R.sp[1].n == shown && R.orig[0].n + R.orig[1].n > orig_n[0] + orig_n[1], "neue Epoche landet in den Originalen");
            CHECK(evo_lineage_shown_recs(&R) == 3 && R.rec_count == 4, "Anzeige nennt ihren Umfang");
            CHECK(evo_lineage_select(&R, w, EVO_PREY, R.sp[EVO_PREY].n - 1, true) < 0,
                  "Veralteter neuberechneter Knoten kann nicht verfolgt werden");
            evo_lineage_restore(&R);
            CHECK(R.sp[0].n + R.sp[1].n > orig_n[0] + orig_n[1], "Wiederherstellung enthaelt die neue Epoche");
        }
        {
            evo_lin_job* j = evo_lineage_job_create(&R, EVO_LIN_LEVEL_MAX);
            CHECK(j != NULL, "Verfolgung: Neuberechnung angelegt");
            if(j){
                evo_lineage_job_run(j);
                CHECK(evo_lineage_job_apply(&R, j), "Verfolgung: Neuberechnung uebernommen");
                evo_prepare_view(w);
                printf("  Feinste Stufe zuletzt:");
                for(int ni = 0; ni < R.sp[EVO_PREY].n; ni++)
                    if(R.sp[EVO_PREY].node[ni].rec == R.rec_count - 1) printf(" %d", R.sp[EVO_PREY].node[ni].size);
                printf("\n");
                int node = -1;
                for(int ni = 0; ni < R.sp[EVO_PREY].n && node < 0; ni++){
                    const evo_lin_node* nd = &R.sp[EVO_PREY].node[ni];
                    if(nd->rec != R.rec_count - 1) continue;
                    for(int i = 0; i < w->count && node < 0; i++){
                        const evo_agent* a = &w->agents[i];
                        if(!a->alive || a->species != EVO_PREY) continue;
                        int same = 0, different = 0;
                        for(int m = 0; m < R.member_count[EVO_PREY]; m++)
                            if(R.members[EVO_PREY][m].id == a->id)
                                same = R.members[EVO_PREY][m].lineage == nd->lineage;
                        if(!same) continue;
                        for(int x = 0; x < w->count && !different; x++){
                            const evo_agent* b = &w->agents[x];
                            if(!b->alive || b->species != EVO_PREY || b->lin != a->lin) continue;
                            for(int m = 0; m < R.member_count[EVO_PREY]; m++)
                                if(R.members[EVO_PREY][m].id == b->id
                                   && R.members[EVO_PREY][m].lineage != nd->lineage) different = 1;
                        }
                        if(different) node = ni;
                    }
                }
                CHECK(node >= 0, "Neuberechnung spaltet einen Original-Cluster");
                if(node >= 0){
                    int selected = evo_lineage_select(&R, w, EVO_PREY, node, true);
                    CHECK(selected > 0, "Abgespaltener Cluster ausgewaehlt");
                    int n = w->count;
                    unsigned char* before = malloc((size_t)n);
                    CHECK(before != NULL, "Verfolgungs-Testpuffer");
                    if(before){
                        for(int i = 0; i < n; i++) before[i] = w->agents[i].lin_track;
                        evo_lineage_record(&R, w, 5);
                        evo_prepare_view(w);
                        int same = w->count == n && !R.tracking_error;
                        for(int i = 0; i < n && i < w->count; i++)
                            if(w->agents[i].lin_track != before[i]) same = 0;
                        CHECK(same, "Verfolgung bleibt beim selben feinen Cluster, statt im Original-Cluster aufzugehen");
                        free(before);
                    }
                    evo_lineage_selection_clear(&R, w);
                }
            }
        }
        evo_lineage_free(&R);
        evo_destroy(w);
    }
    printf(fails ? "FAILED %d\n" : "OK\n", fails);
    return fails != 0;
}
