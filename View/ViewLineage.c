#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include "../Model/Evolution.h"
#include "../Model/EvoCluster.h"
#include "../Model/EvoLineage.h"
#include "../Control/App.h"
#include "View.h"

// Abstammungs-Fenster (Evolutions-Modus): Stammbaum der genetischen Cluster ueber alle protokollierten Epochen
// (Model/EvoLineage.c). Je Art ein Feld; x = Protokoll-Epoche, y = Linie (Abspaltungen stehen unter ihrer
// Eltern-Linie). Jeder Knoten ist ein Cluster einer Epoche, Kanten sind die beobachteten Vorfahren-Anteile.
// Das Fenster liest das Protokoll direkt (gleicher Thread wie die Simulation, nie waehrend eines Protokoll-
// Schritts) und merkt sich nur Linien-Nummern, nie Knoten-Indizes, weil Ausduennen diese umnummeriert.
// Mausrad: vertikal scrollen, Alt+Rad: horizontal, Strg+Rad: Spaltenbreite, Umschalt+Rad: Zoom um den Mauszeiger; Ziehen verschiebt.
// Rechtsklick: Analyze; auf einem aktuellen Knoten bei Pause 'Mark in arena' und 'Track tribe'.
// Auf leerem Grund loescht 'Clear Tracking' bei Pause beide Hervorhebungen.

#define LIN_HEAD 84
#define LIN_FOOT 96
#define LIN_LANE_BASE 34
#define LIN_LANE lin_lane
#define LIN_ZOOM ((double)lin_lane / LIN_LANE_BASE)
#define LIN_PLOT_TOP 40
#define LIN_PAD 22

static HWND lin_window = NULL;
static int lin_colw = 34;
static int lin_lane = LIN_LANE_BASE;
static int lin_xoff[2], lin_yoff[2];
static bool lin_follow[2] = {true, true};
static int lin_hover_species = -1, lin_hover_node = -1, lin_hover_lineage = -1;
static bool lin_drag = false;
static int lin_drag_species = -1, lin_drag_x, lin_drag_y;

// Empfindlichkeits-Regler: Stufe 0..EVO_LIN_LEVEL_MAX; die Neuberechnung laeuft in einem Arbeits-Thread
static int lin_slider = -1;                 // Zielstufe waehrend des Ziehens/Rechnens (-1 = die angezeigte)
static bool lin_slider_drag = false;
static evo_lin_job* lin_job = NULL;
static HANDLE lin_thread = NULL;
static const wchar_t* lin_msg = NULL;

static const COLORREF lin_colors[EVO_CL_MAX] = {
    RGB(76, 201, 240), RGB(247, 37, 133), RGB(255, 209, 102), RGB(6, 214, 160),
    RGB(179, 136, 255), RGB(255, 159, 28), RGB(229, 229, 229), RGB(138, 201, 38)};

// Zwischenspeicher der Anordnung (neu berechnet, sobald sich das Protokoll aendert)
typedef struct lin_layout{
    int* lane;        // [lineages] Zeile oder -1
    int* first;       // [lineages] erster Knoten
    int lanes, lineages, nodes, rec_count, view_gen;
} lin_layout;
static lin_layout lin_lay[2];


static void fill_rect(HDC dc, int l, int t, int r, int b, COLORREF c){
    HBRUSH br = CreateSolidBrush(c);
    RECT rc = {l, t, r, b};
    FillRect(dc, &rc, br);
    DeleteObject(br);
}

static int block_height(int h){ int v = (h - LIN_HEAD - LIN_FOOT) / 2; return v < 120 ? 120 : v; }

static void block_rect(int s, int w, int h, RECT* r){
    int bh = block_height(h);
    r->left = 10; r->right = w - 10;
    r->top = LIN_HEAD + s * bh;
    r->bottom = r->top + bh - 6;
}

static void plot_rect(const RECT* b, RECT* p){
    p->left = b->left + 4; p->right = b->right - 4;
    p->top = b->top + LIN_PLOT_TOP; p->bottom = b->bottom - 4;
}

static void free_layout(lin_layout* l){
    free(l->lane);
    free(l->first);
    memset(l, 0, sizeof(*l));
}

static int primary_parent_lineage(const evo_lin_species* sp, int first){
    const evo_lin_node* nd = &sp->node[first];
    int best = -1;
    float share = 0.0f;
    for(int e = 0; e < nd->nedges; e++){
        int l = sp->node[nd->edge[e].src].lineage;
        if(l != nd->lineage && nd->edge[e].share > share){ share = nd->edge[e].share; best = l; }
    }
    return best;
}

// Linien als verkettete Liste: eine Abspaltung kommt direkt hinter den letzten Nachkommen ihrer Eltern-Linie.
static void build_layout(const evo_lineage* L, int species){
    const evo_lin_species* sp = &L->sp[species];
    lin_layout* lay = &lin_lay[species];
    if(lay->lane && lay->nodes == sp->n && lay->lineages == sp->lineages && lay->rec_count == L->rec_count && lay->view_gen == L->view_gen) return;
    free_layout(lay);
    int n = sp->lineages;
    lay->lineages = n; lay->nodes = sp->n; lay->rec_count = L->rec_count; lay->view_gen = L->view_gen;
    if(n <= 0) return;
    lay->lane = malloc(sizeof(int) * (size_t)n);
    lay->first = malloc(sizeof(int) * (size_t)n);
    int* next = malloc(sizeof(int) * (size_t)n);
    int* tail = malloc(sizeof(int) * (size_t)n);
    int* parent = malloc(sizeof(int) * (size_t)n);
    if(!lay->lane || !lay->first || !next || !tail || !parent){
        free(next); free(tail); free(parent);
        free_layout(lay);
        return;
    }
    for(int i = 0; i < n; i++){ lay->first[i] = -1; lay->lane[i] = -1; next[i] = -1; tail[i] = i; parent[i] = -1; }
    for(int i = sp->n - 1; i >= 0; i--) lay->first[sp->node[i].lineage] = i;
    int head = -1, last = -1;
    for(int l = 0; l < n; l++){
        if(lay->first[l] < 0) continue;
        int p = primary_parent_lineage(sp, lay->first[l]);
        if(p >= 0 && (p >= n || lay->first[p] < 0 || p > l)) p = -1;
        parent[l] = p;
        int after;
        if(p >= 0) after = tail[p]; else after = last;
        if(after < 0){ next[l] = head; head = l; if(last < 0) last = l; }
        else { next[l] = next[after]; next[after] = l; if(after == last) last = l; }
        // der Teilbaum aller Vorfahren endet jetzt bei l, wenn er vorher bei "after" endete
        for(int a = p, guard = 0; a >= 0 && guard < n; a = parent[a], guard++) if(tail[a] == after) tail[a] = l;
        if(p < 0) tail[l] = l;
    }
    int lane = 0;
    for(int l = head; l >= 0; l = next[l]) lay->lane[l] = lane++;
    lay->lanes = lane;
    free(next); free(tail); free(parent);
}

static int node_x(const RECT* plot, int s, int rec){ return plot->left + LIN_PAD + rec * lin_colw - lin_xoff[s]; }
static int node_y(const RECT* plot, int s, const lin_layout* lay, int lineage){
    return plot->top + lay->lane[lineage] * LIN_LANE + LIN_LANE / 2 - lin_yoff[s];
}

static double clamp01(double v){ return isfinite(v) ? (v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v)) : 0.5; }

// Durchschnitts-Symbol: Mittelwert der Aussehens-Gene (Ecken, Zacken, Farbton), gleiche Form- und Farbregeln wie die
// Agenten im Weltfenster (3..8 Ecken, ab Zacken > 0.08 ein Stern, sexuell = weisser Rand).
static void draw_icon_look(HDC dc, int species, const evo_lin_node* nd, int cx, int cy, int r, double alpha, double l0, double l1, double l2){
    l0 = clamp01(l0); l1 = clamp01(l1); l2 = clamp01(l2);
    int corners = 3 + (int)floor(l0 * 5.0 + 0.5);
    if(corners < 3) corners = 3;
    if(corners > 8) corners = 8;
    bool star = l1 > 0.08;
    double inner = 1.0 - 0.6 * l1;
    POINT pts[16];
    int n = 0;
    for(int k = 0; k < corners; k++){
        double ang = -1.5707963 + 6.2831853 * k / corners;
        pts[n].x = cx + (int)lround(cos(ang) * r); pts[n].y = cy + (int)lround(sin(ang) * r); n++;
        if(star){
            double mid = ang + 3.1415927 / corners;
            pts[n].x = cx + (int)lround(cos(mid) * r * inner); pts[n].y = cy + (int)lround(sin(mid) * r * inner); n++;
        }
    }
    COLORREF fill = view_look_color(species, l2);
    COLORREF line = nd->sexual >= 0.5f ? RGB(255, 255, 255) : RGB(20, 20, 20);
    if(alpha < 1.0){ fill = blend_color(DASH_PANEL, fill, alpha); line = blend_color(DASH_PANEL, line, alpha); }
    HBRUSH br = CreateSolidBrush(fill);
    HPEN pen = CreatePen(PS_SOLID, 1, line);
    HGDIOBJ ob = SelectObject(dc, br), op = SelectObject(dc, pen);
    Polygon(dc, pts, n);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(br);
    DeleteObject(pen);
}

static void draw_icon(HDC dc, int species, const evo_lin_node* nd, int cx, int cy, int r, double alpha){
    draw_icon_look(dc, species, nd, cx, cy, r, alpha, nd->trait[EVO_LIN_LOOK], nd->trait[EVO_LIN_LOOK + 1], nd->trait[EVO_LIN_LOOK + 2]);
}

// Kern +- Standardabweichung: zwei blasse Geister (alle Aussehens-Gene und die Groesse um +1 / -1 Sigma verschoben)
// hinter dem Mittelwert-Koerper. Enge Cluster sehen wie ein einzelner Koerper aus, vielfaeltige wie ein Buendel.
static void draw_icon_spread(HDC dc, int species, const evo_lin_node* nd, int cx, int cy, int r, double alpha){
    double rel = 0.0;
    float m = nd->trait[0], s = nd->trait_sd[0];
    if(isfinite(m) && isfinite(s) && m > 1e-9f) rel = s / m;
    if(rel > 0.6) rel = 0.6;
    const float* sd = nd->trait_sd;
    bool any = rel > 0.0;
    for(int j = 0; j < 3 && !any; j++) if(isfinite(sd[EVO_LIN_LOOK + j]) && sd[EVO_LIN_LOOK + j] > 0.02f) any = true;
    if(any){
        for(int sg = 1; sg >= -1; sg -= 2){
            double lk[3];
            for(int j = 0; j < 3; j++){
                double d = isfinite(sd[EVO_LIN_LOOK + j]) ? sd[EVO_LIN_LOOK + j] : 0.0;
                lk[j] = nd->trait[EVO_LIN_LOOK + j] + sg * d;
            }
            int gr = (int)lround(r * (1.0 + sg * rel));
            if(gr < 2) gr = 2;
            draw_icon_look(dc, species, nd, cx, cy, gr, alpha * 0.3, lk[0], lk[1], lk[2]);
        }
    }
    draw_icon(dc, species, nd, cx, cy, r, alpha);
}

// Wichtigkeit eines Knotens: Mitgliederzahl relativ zur groessten Gruppe derselben Art in derselben Epoche (0..1).
// Wichtige Arten: volle Deckkraft und etwas groesser; kleine Arten blass, kleiner und als Gruppe vieler Koerper gezeichnet.
static double node_importance(const evo_lin_node* nd, const int* maxsize){
    int m = maxsize[nd->rec];
    if(m <= 0 || nd->size <= 0) return 0.0;
    return sqrt((double)nd->size / (double)m);
}

// Deckkraft des ganzen Knotens (Scheibe, Symbol, Name, Kanten); Ausblendung durch Hover wirkt ebenfalls gleichmaessig.
static double node_alpha(double imp, bool lit){
    return (0.25 + 0.75 * imp) * (lit ? 1.0 : 0.35);
}

// Skala des ganzen Knotens: 0.6 (unwichtig) .. 1.2 (wichtig)
static double node_scale(double imp){ return 0.6 + 0.6 * imp; }

// Koerpergroesse relativ zur groessten Koerpergen-Groesse dieser Art im Protokoll (wahre relative Groesse, mind. 0.35)
static double body_factor(const evo_lin_node* nd, float maxbody){
    if(maxbody <= 0.0f || !isfinite(nd->trait[0])) return 1.0;
    double f = nd->trait[0] / maxbody;
    return f < 0.35 ? 0.35 : (f > 1.0 ? 1.0 : f);
}

static void draw_icon_group(HDC dc, int species, const evo_lin_node* nd, int cx, int cy, double imp, double alpha, double bodyf){
    int R = (int)(10.0 * LIN_ZOOM * node_scale(imp) * bodyf + 0.5);
    if(R < 3) R = 3;
    if(imp >= 0.4){ draw_icon_spread(dc, species, nd, cx, cy, R, alpha); return; }
    // sehr kleine Arten: 2..10 kleine Koerper, die zusammen etwa den Platz eines grossen einnehmen
    int k = 2 + (int)((0.4 - imp) / 0.4 * 8.0 + 0.5);
    if(k > 10) k = 10;
    int br = (int)(R * 0.75 / sqrt((double)k) + 0.5);
    if(br < 2) br = 2;
    for(int j = 0; j < k; j++){
        double d = (R - br) * sqrt((j + 0.5) / k), a = j * 2.3999632;
        draw_icon(dc, species, nd, cx + (int)lround(cos(a) * d), cy + (int)lround(sin(a) * d), br, alpha);
    }
}

static void draw_disc(HDC dc, int cx, int cy, int r, COLORREF fill, COLORREF line){
    HBRUSH br = CreateSolidBrush(fill);
    HPEN pen = CreatePen(PS_SOLID, 1, line);
    HGDIOBJ ob = SelectObject(dc, br), op = SelectObject(dc, pen);
    Ellipse(dc, cx - r, cy - r, cx + r + 1, cy + r + 1);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(br);
    DeleteObject(pen);
}

static void draw_ring(HDC dc, int cx, int cy, int r, COLORREF color){
    HPEN pen = CreatePen(PS_SOLID, 1, color);
    HGDIOBJ ob = SelectObject(dc, GetStockObject(NULL_BRUSH)), op = SelectObject(dc, pen);
    Ellipse(dc, cx - r, cy - r, cx + r + 1, cy + r + 1);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(pen);
}

static void clamp_scroll(int s, const RECT* plot, const lin_layout* lay, const evo_lineage* L){
    int maxx = evo_lineage_shown_recs(L) * lin_colw + 2 * LIN_PAD - (plot->right - plot->left);
    int maxy = lay->lanes * LIN_LANE + 8 - (plot->bottom - plot->top);
    if(maxx < 0) maxx = 0;
    if(maxy < 0) maxy = 0;
    if(lin_follow[s]) lin_xoff[s] = maxx;
    if(lin_xoff[s] > maxx) lin_xoff[s] = maxx;
    if(lin_xoff[s] < 0) lin_xoff[s] = 0;
    if(lin_yoff[s] > maxy) lin_yoff[s] = maxy;
    if(lin_yoff[s] < 0) lin_yoff[s] = 0;
}

static int node_radius(const evo_lin_node* nd){
    double r = 3.0 + 1.1 * log10(1.0 + nd->size) * 3.0;
    return r > 11.0 ? 11 : (int)r;
}

static bool node_lit(int species, const evo_lin_node* nd){
    return lin_hover_species != species || lin_hover_lineage < 0 || nd->lineage == lin_hover_lineage;
}

static void draw_species(HDC dc, const evo_lineage* L, int species, int slot, int w, int h){
    const evo_lin_species* sp = &L->sp[species];
    const lin_layout* lay = &lin_lay[species];
    RECT b, plot;
    block_rect(slot, w, h, &b);
    plot_rect(&b, &plot);
    fill_round_rect(dc, b.left, b.top, b.right, b.bottom, 6, DASH_PANEL, DASH_BORDER);
    int extinct = 0, live = 0;
    for(int l = 0; l < sp->lineages; l++){
        if(sp->last[l] < 0) continue;
        if(evo_lineage_extinct(L, species, l)) extinct++; else live++;
    }
    wchar_t t[400];
    swprintf(t, 400, L"%ls  ·  %d Knoten  ·  %d Linien (%d lebend, %d ausgestorben)", species == EVO_HUNTER ? L"Hunter" : L"Preys",
             sp->n, live + extinct, live, extinct);
    put_text(dc, b.left + 8, b.top + 4, font_bold, species == EVO_HUNTER ? DASH_HUNTER : DASH_PREY, ALIGN_LEFT, t);
    if(sp->n == 0 || lay->lane == NULL){
        put_text(dc, b.left + 8, b.top + 44, font_text, DASH_TEXT_DIM, ALIGN_LEFT,
                 L"Noch keine Daten: das Protokoll fuellt sich nach jeder Epoche (Einstellung \"Abstammung protokollieren\").");
        return;
    }
    int* maxsize = calloc((size_t)(evo_lineage_shown_recs(L) + 1), sizeof(int));
    if(maxsize == NULL) return;
    for(int i = 0; i < sp->n; i++){
        int rc = sp->node[i].rec;
        if(rc >= 0 && rc <= evo_lineage_shown_recs(L) && sp->node[i].size > maxsize[rc]) maxsize[rc] = sp->node[i].size;
    }
    float maxbody = 0.0f;
    for(int i = 0; i < sp->n; i++) if(isfinite(sp->node[i].trait[0]) && sp->node[i].trait[0] > maxbody) maxbody = sp->node[i].trait[0];
    int saved = SaveDC(dc);
    IntersectClipRect(dc, plot.left, plot.top - 16, plot.right, plot.bottom);
    // Epochen-Achse
    int step = 1;
    while(step * lin_colw < 64) step *= 2;
    // Achse aus den Knoten dieser Art (jede Protokoll-Nummer hat mindestens einen, solange die Art Cluster hat)
    int last_axis = -1;
    for(int i = 0; i < sp->n; i++){
        const evo_lin_node* an = &sp->node[i];
        if(an->rec == last_axis || an->rec % step) continue;
        last_axis = an->rec;
        int x = node_x(&plot, species, an->rec);
        if(x < plot.left - 40 || x > plot.right + 40) continue;
        draw_line(dc, x, plot.top, x, plot.bottom, DASH_GRID);
        swprintf(t, 32, L"E%d", an->epoch);
        put_text(dc, x, plot.top - 16, font_small, DASH_TEXT_DIM, ALIGN_CENTER, t);
    }
    // Kanten
    bool icons = lin_colw >= 24;
    for(int i = 0; i < sp->n; i++){
        const evo_lin_node* nd = &sp->node[i];
        int x = node_x(&plot, species, nd->rec);
        if(x < plot.left - 4 * lin_colw - 40 && nd->nedges == 0) continue;
        int y = node_y(&plot, species, lay, nd->lineage);
        COLORREF col = lin_colors[nd->lineage % EVO_CL_MAX];
        bool lit = node_lit(species, nd);
        double imp_to = node_importance(nd, maxsize);
        for(int e = 0; e < nd->nedges; e++){
            const evo_lin_node* src = &sp->node[nd->edge[e].src];
            int sx = node_x(&plot, species, src->rec), sy = node_y(&plot, species, lay, src->lineage);
            if(sx > plot.right + 40 || x < plot.left - 40) continue;
            int widthpx = 1 + (int)(2.0f * nd->edge[e].share + 0.5f); // jede Kante sichtbar, auch kleine Anteile
            double ei = node_importance(src, maxsize);
            if(imp_to < ei) ei = imp_to;
            HPEN pen = CreatePen(PS_SOLID, widthpx, blend_color(DASH_PANEL, col, 0.8 * node_alpha(ei, lit)));
            HGDIOBJ op = SelectObject(dc, pen);
            MoveToEx(dc, sx, sy, NULL);
            LineTo(dc, x, y);
            SelectObject(dc, op);
            DeleteObject(pen);
        }
    }
    // Knoten
    for(int i = 0; i < sp->n; i++){
        const evo_lin_node* nd = &sp->node[i];
        int x = node_x(&plot, species, nd->rec), y = node_y(&plot, species, lay, nd->lineage);
        if(x < plot.left - 20 || x > plot.right + 20 || y < plot.top - LIN_LANE || y > plot.bottom + LIN_LANE) continue;
        COLORREF col = lin_colors[nd->lineage % EVO_CL_MAX];
        bool lit = node_lit(species, nd);
        evo_lin_kind kind = evo_lineage_kind(sp, i);
        COLORREF ring = kind == EVO_LIN_MERGE ? RGB(255, 255, 255) : (kind == EVO_LIN_FOUNDER ? DASH_RECORD : col);
        if(icons){
            double imp = node_importance(nd, maxsize);
            double alpha = node_alpha(imp, lit);
            int rb = (int)(13.0 * LIN_ZOOM * node_scale(imp) + 0.5);
            draw_disc(dc, x, y, rb, blend_color(DASH_PANEL, col, 0.35 * alpha), blend_color(DASH_PANEL, ring, alpha));
            draw_icon_group(dc, species, nd, x, y, imp, alpha, body_factor(nd, maxbody));
        } else {
            int r = node_radius(nd);
            double imp = node_importance(nd, maxsize);
            double al = node_alpha(imp, lit);
            draw_disc(dc, x, y, (int)(r * LIN_ZOOM * node_scale(imp) + 0.5), blend_color(DASH_PANEL, col, al), blend_color(DASH_PANEL, ring, al));
        }
        if(i == lin_hover_node && lin_hover_species == species){
            int r = (int)ceil((icons ? 13.0 : node_radius(nd)) * LIN_ZOOM * node_scale(node_importance(nd, maxsize))) + 3;
            draw_ring(dc, x, y, r, RGB(255, 255, 255));
        }
    }
    // Linienende: Name rechts vom letzten Knoten, Kreuz bei ausgestorbenen
    for(int l = 0; l < sp->lineages; l++){
        int i = sp->last[l];
        if(i < 0) continue;
        const evo_lin_node* nd = &sp->node[i];
        int x = node_x(&plot, species, nd->rec), y = node_y(&plot, species, lay, l);
        if(x < plot.left - 20 || x > plot.right + 20 || y < plot.top - LIN_LANE || y > plot.bottom + LIN_LANE) continue;
        bool dead = evo_lineage_extinct(L, species, l);
        char nm[24];
        wchar_t wn[40];
        evo_lineage_name(nd, nm, sizeof(nm));
        swprintf(wn, 40, L"L%d %hs", l, nm);
        bool lit = lin_hover_species != species || lin_hover_lineage < 0 || lin_hover_lineage == l;
        double la = node_alpha(node_importance(nd, maxsize), lit);
        if(dead){
            int cx = x + 18;
            draw_line(dc, cx - 4, y - 4, cx + 4, y + 4, blend_color(DASH_PANEL, DASH_ALERT, la));
            draw_line(dc, cx - 4, y + 4, cx + 4, y - 4, blend_color(DASH_PANEL, DASH_ALERT, la));
        }
        put_text(dc, x + (dead ? 28 : 18), y - 7, font_small, blend_color(DASH_PANEL, DASH_TEXT_DIM, la), ALIGN_LEFT, wn);
    }
    RestoreDC(dc, saved);
    free(maxsize);
}

static const wchar_t* kind_text(evo_lin_kind k){
    switch(k){
        case EVO_LIN_FOUNDER: return L"Gruender (keine bekannten Vorfahren: Zuwanderung/neu)";
        case EVO_LIN_CONTINUES: return L"Fortsetzung";
        case EVO_LIN_SPLIT: return L"Abspaltung";
        default: return L"Verschmelzung mehrerer Linien";
    }
}

static void draw_footer(HDC dc, const evo_lineage* L, int w, int h){
    int y = h - LIN_FOOT + 4;
    fill_round_rect(dc, 10, y, w - 10, h - 6, 6, DASH_PANEL, DASH_BORDER);
    wchar_t t[600];
    if(lin_hover_species >= 0 && lin_hover_node >= 0 && lin_hover_node < L->sp[lin_hover_species].n){
        const evo_lin_species* sp = &L->sp[lin_hover_species];
        const evo_lin_node* nd = &sp->node[lin_hover_node];
        char nm[24];
        evo_lineage_name(nd, nm, sizeof(nm));
        swprintf(t, 600, L"%ls  ·  Epoche %d  ·  Linie L%d  ·  Name %hs  ·  %d Agenten  ·  Generation %.1f  ·  sexuell %.0f%%",
                 lin_hover_species == EVO_HUNTER ? L"Hunter" : L"Preys", nd->epoch, nd->lineage, nm, nd->size, nd->gen, 100.0 * nd->sexual);
        put_text(dc, 20, y + 6, font_bold, DASH_TEXT, ALIGN_LEFT, t);
        wchar_t from[300] = L"";
        int shown = 0;
        for(int e = 0; e < nd->nedges; e++){
            wchar_t part[60];
            swprintf(part, 60, L"%lsL%d %.1f%%", e ? L", " : L"", sp->node[nd->edge[e].src].lineage, 100.0 * nd->edge[e].share);
            if(wcslen(from) + wcslen(part) > 240) break;
            wcscat(from, part);
            shown++;
        }
        if(shown < nd->nedges){
            wchar_t more[40];
            swprintf(more, 40, L" (+%d weitere, alle gespeichert)", nd->nedges - shown);
            wcscat(from, more);
        }
        swprintf(t, 600, L"%ls  ·  Vorfahren: %ls  ·  ohne bekannte Vorfahren-Linie %.0f%%  ·  Ø Ecken %.1f, Zacken %.2f, Farbton %.2f (Mittelwerte)",
                 kind_text(evo_lineage_kind(sp, lin_hover_node)), nd->nedges ? from : L"keine", 100.0 * nd->untagged,
                 3.0 + 5.0 * clamp01(nd->trait[EVO_LIN_LOOK]), clamp01(nd->trait[EVO_LIN_LOOK + 1]), clamp01(nd->trait[EVO_LIN_LOOK + 2]));
        put_text(dc, 20, y + 28, font_text, DASH_TEXT_DIM, ALIGN_LEFT, t);
    } else {
        put_text(dc, 20, y + 6, font_bold, DASH_TEXT, ALIGN_LEFT, L"Maus ueber einen Knoten: Details");
    }
    put_text(dc, 20, y + 50, font_small, DASH_TEXT_DIM, ALIGN_LEFT,
             L"Knoten = Cluster einer Epoche (Aehnlichkeits-Schaetzung, keine echte Art). Kanten = beobachtete Vorfahren-Anteile (Linien-Marken der Mitglieder). Symbol = DURCHSCHNITT der Aussehens-Gene des Clusters, kein einzelnes Tier.");
    put_text(dc, 20, y + 68, font_small, DASH_TEXT_DIM, ALIGN_LEFT,
             L"Ring: weiss = Verschmelzung, gelb = Gruender, Kreuz = ausgestorben. Hex-Name = gerundete Mittelgene (kein eindeutiger Schluessel; .2 = gleicher Name in derselben Epoche). Nur im Speicher (nicht gespeichert). Bei Paarung zaehlen beide Eltern-Linien je zur Haelfte; Zuwanderer-Kopien erben nur die Linie ihres Vorbilds.");
}

static int slider_level(const evo_lineage* L){
    return lin_slider >= 0 ? lin_slider : (L ? L->level : EVO_LIN_LEVEL_DEFAULT);
}

static void slider_geom(int w, int* x0, int* x1, int* y){ *x0 = w - 460; *x1 = w - 40; *y = 74; }

static int slider_x(int w, int level){
    int x0, x1, y;
    slider_geom(w, &x0, &x1, &y);
    return x0 + (x1 - x0) * level / EVO_LIN_LEVEL_MAX;
}

static bool slider_hit(int w, int mx, int my){
    int x0, x1, y;
    slider_geom(w, &x0, &x1, &y);
    return mx >= x0 - 12 && mx <= x1 + 12 && my >= y - 14 && my <= y + 14;
}

static int slider_from_x(int w, int mx){
    int x0, x1, y;
    slider_geom(w, &x0, &x1, &y);
    int v = (int)lround((double)(mx - x0) * EVO_LIN_LEVEL_MAX / (double)(x1 - x0));
    return v < 0 ? 0 : (v > EVO_LIN_LEVEL_MAX ? EVO_LIN_LEVEL_MAX : v);
}

static void draw_slider(HDC dc, const evo_lineage* L, int w){
    int x0, x1, y;
    slider_geom(w, &x0, &x1, &y);
    int lv = slider_level(L);
    wchar_t t[300];
    const wchar_t* what = lv == EVO_LIN_LEVEL_DEFAULT ? L"Standard = aufgezeichnete Cluster" : (lv > EVO_LIN_LEVEL_DEFAULT ? L"enger" : L"groeber");
    if(lin_job != NULL) swprintf(t, 300, L"Empfindlichkeit %d/%d (%ls)  |  berechne %d/%d ...", lv, EVO_LIN_LEVEL_MAX, what, lin_job->progress, lin_job->nsnap);
    else swprintf(t, 300, L"Empfindlichkeit %d/%d (%ls)", lv, EVO_LIN_LEVEL_MAX, what);
    put_text(dc, x0 - 120, 50, font_bold, DASH_TEXT, ALIGN_LEFT, t);
    fill_rect(dc, x0, y - 2, x1, y + 2, DASH_BORDER);
    for(int i = 0; i <= EVO_LIN_LEVEL_MAX; i++){
        int x = slider_x(w, i);
        fill_rect(dc, x - 1, y - (i == EVO_LIN_LEVEL_DEFAULT ? 8 : 5), x + 2, y + (i == EVO_LIN_LEVEL_DEFAULT ? 8 : 5), i == EVO_LIN_LEVEL_DEFAULT ? lin_colors[0] : DASH_TEXT_DIM);
    }
    int kx = slider_x(w, lv);
    fill_rect(dc, kx - 5, y - 10, kx + 6, y + 10, lin_job ? DASH_TEXT_DIM : DASH_TEXT);
    put_text(dc, x0 - 120, 70, font_small, DASH_TEXT_DIM, ALIGN_LEFT, L"weniger Cluster");
    put_text(dc, x1 + 12, 70, font_small, DASH_TEXT_DIM, ALIGN_LEFT, L"mehr Cluster");
    const wchar_t* note = NULL;
    if(L && L->tracking_error) note = L"Verfolgung: Cluster-Neuberechnung fehlgeschlagen; nur direkte Nachkommen";
    else if(lin_msg) note = lin_msg;
    else if(L && L->buf_error) note = L"Genom-Puffer-Fehler: neuere Epochen sind nicht neu berechenbar";
    else if(L && L->orig_valid && L->rec_count > L->shown_recs) {
        swprintf(t, 300, L"Neuberechnung enthaelt %d von %d Epochen - Regler erneut loslassen aktualisiert", L->shown_recs, L->rec_count);
        note = t;
    }
    if(note) put_text(dc, w - 16, 28, font_small, DASH_ALERT, ALIGN_RIGHT, note);
}

static void paint(HDC hdc, int w, int h){
    HDC dc = CreateCompatibleDC(hdc);
    HBITMAP bmp = CreateCompatibleBitmap(hdc, w, h);
    HGDIOBJ old = SelectObject(dc, bmp);
    fill_rect(dc, 0, 0, w, h, DASH_BACKGROUND);
    SetBkMode(dc, TRANSPARENT);
    const evo_lineage* L = app_lineage();
    wchar_t t[300];
    if(L == NULL || L->last_epoch == 0){
        put_text(dc, 16, 8, font_bold, DASH_TEXT, ALIGN_LEFT, L"Abstammung");
        put_text(dc, 16, 32, font_text, DASH_TEXT_DIM, ALIGN_LEFT,
                 L"Noch keine protokollierte Epoche. Das Protokoll wird nach jeder Epoche geschrieben, sobald \"Abstammung protokollieren\" an ist.");
    } else {
        swprintf(t, 300, L"Abstammung  ·  %d Epochen im Protokoll (bis Epoche %d, alle erhalten, nur im Speicher)", evo_lineage_shown_recs(L), evo_lineage_shown_last(L));
        put_text(dc, 16, 8, font_bold, DASH_TEXT, ALIGN_LEFT, t);
        draw_slider(dc, L, w);
        put_text(dc, 16, 32, font_small, DASH_TEXT_DIM, ALIGN_LEFT,
                 L"Rad: vertikal  ·  Alt+Rad: seitwaerts  ·  Umschalt+Rad: Zoom  ·  Strg+Rad: Spalten  ·  Ziehen: verschieben");
        for(int slot = 0; slot < 2; slot++){
            int species = slot == 0 ? EVO_PREY : EVO_HUNTER;
            build_layout(L, species);
            RECT b, plot;
            block_rect(slot, w, h, &b);
            plot_rect(&b, &plot);
            if(lin_lay[species].lane) clamp_scroll(species, &plot, &lin_lay[species], L);
            draw_species(dc, L, species, slot, w, h);
        }
        if(L->error) put_text(dc, w - 16, 8, font_bold, DASH_ALERT, ALIGN_RIGHT, L->error == 1 ? L"FEHLER: Speicher voll - Protokoll angehalten" : L"FEHLER: Protokoll einer Epoche unvollstaendig (Speicher)");
        draw_footer(dc, L, w, h);
    }
    BitBlt(hdc, 0, 0, w, h, dc, 0, 0, SRCCOPY);
    SelectObject(dc, old);
    DeleteObject(bmp);
    DeleteDC(dc);
}

static void hover_at(int mx, int my){
    const evo_lineage* L = app_lineage();
    RECT rc;
    GetClientRect(lin_window, &rc);
    int hs = -1, hn = -1, hl = -1;
    if(L){
        for(int slot = 0; slot < 2 && hn < 0; slot++){
            int species = slot == 0 ? EVO_PREY : EVO_HUNTER;
            const evo_lin_species* sp = &L->sp[species];
            const lin_layout* lay = &lin_lay[species];
            RECT b, plot;
            block_rect(slot, rc.right, rc.bottom, &b);
            plot_rect(&b, &plot);
            if(mx < plot.left || mx >= plot.right || my < plot.top || my >= plot.bottom || lay->lane == NULL) continue;
            int hit = (int)ceil(fmax(15.0, 16.0 * LIN_ZOOM));
            int best = hit * hit;
            for(int i = 0; i < sp->n; i++){
                const evo_lin_node* nd = &sp->node[i];
                int dx = mx - node_x(&plot, species, nd->rec), dy = my - node_y(&plot, species, lay, nd->lineage);
                if(dx * dx + dy * dy < best){ best = dx * dx + dy * dy; hs = species; hn = i; hl = nd->lineage; }
            }
        }
    }
    if(hs != lin_hover_species || hn != lin_hover_node){
        lin_hover_species = hs; lin_hover_node = hn; lin_hover_lineage = hl;
        InvalidateRect(lin_window, NULL, FALSE);
    }
}

static int slot_at(int y, int h){
    int bh = block_height(h);
    return y >= LIN_HEAD + bh ? 1 : 0;
}

// ---- Analyse-Fenster: Textzusammenfassung der Wiederkehr aehnlicher Cluster ----
// Der Text wird beim Oeffnen aus dem Protokoll berechnet und als Momentaufnahme gehalten (kein Zugriff auf das
// laufende Protokoll danach); erneut "Analyze" waehlen aktualisiert ihn.
static HWND an_window = NULL;
static wchar_t** an_lines = NULL;
static int an_n = 0, an_cap = 0, an_scroll = 0;

static void an_clear(void){
    for(int i = 0; i < an_n; i++) free(an_lines[i]);
    free(an_lines);
    an_lines = NULL;
    an_n = an_cap = an_scroll = 0;
}

static void an_add(const wchar_t* fmt, ...){
    wchar_t buf[400];
    va_list ap;
    va_start(ap, fmt);
    _vsnwprintf(buf, 399, fmt, ap);
    va_end(ap);
    buf[399] = 0;
    if(an_n == an_cap){
        int nc = an_cap ? an_cap * 2 : 64;
        wchar_t** v = realloc(an_lines, sizeof(wchar_t*) * (size_t)nc);
        if(!v) return;
        an_lines = v; an_cap = nc;
    }
    wchar_t* c = malloc(sizeof(wchar_t) * (wcslen(buf) + 1));
    if(!c) return;
    wcscpy(c, buf);
    an_lines[an_n++] = c;
}

static void an_species(const evo_lineage* L, int species){
    evo_lin_analysis a;
    an_add(L"");
    an_add(L"=== %ls ===", species == EVO_PREY ? L"Preys" : L"Hunter");
    if(!evo_lineage_analyze(L, species, &a)){
        an_add(L"FEHLER: Speicher reichte fuer die Analyse nicht.");
        return;
    }
    if(a.recorded < 3 || a.tracks == 0){
        an_add(L"Zu wenig Verlauf: %d protokollierte Epochen (mindestens 3 noetig, damit eine Rueckkehr sichtbar werden kann).", a.recorded);
        evo_lineage_analysis_free(&a);
        return;
    }
    an_add(L"%d protokollierte Epochen, %d verschiedene Cluster-Spuren: %d nur einmal gesehen, %d durchgehend, %d mit Rueckkehr (%d Rueckkehren).",
           a.recorded, a.tracks, a.single, a.continuous, a.returning, a.returns);
    if(a.returning == 0){
        an_add(L"Keine Wiederkehr gefunden: kein Cluster verschwand fuer mindestens eine protokollierte Epoche und kam dann aehnlich zurueck.");
    }
    for(int i = 0; i < a.ntrack; i++){
        const evo_lin_track* t = &a.track[i];
        wchar_t nm[24];
        if(t->key_dup > 0) swprintf(nm, 24, L"%06X.%d", t->key, t->key_dup + 1);
        else swprintf(nm, 24, L"%06X", t->key);
        an_add(L"");
        an_add(L"Cluster %ls: erster Auftritt Epoche %d, letzter Epoche %d, %d Auftritte, %d Rueckkehr%ls", nm, t->first_epoch, t->last_epoch,
               t->nodes, t->nret, t->nret == 1 ? L"" : L"en");
        for(int r = 0; r < t->nret; r++)
            an_add(L"    weg nach Epoche %d, zurueck in Epoche %d (%d protokollierte Epochen ohne aehnlichen Cluster)",
                   t->ret[r].gone_epoch, t->ret[r].back_epoch, t->ret[r].missing);
    }
    evo_lineage_analysis_free(&a);
}

static void an_build(void){
    an_clear();
    const evo_lineage* L = app_lineage();
    an_add(L"Wiederkehr aehnlicher Cluster (GESCHAETZT)");
    if(L == NULL || evo_lineage_shown_recs(L) == 0){
        an_add(L"Kein Verlauf vorhanden: noch keine protokollierte Epoche (\"Abstammung protokollieren\" einschalten).");
        return;
    }
    an_add(L"Kriterium: Ein Cluster gilt als derselbe wie ein frueherer, wenn die gerundeten Durchschnitts-Gene (dieselben Stufen wie beim Hex-Namen)");
    an_add(L"in jedem Gen hoechstens %d Stufe abweichen (Rundungs-Rauschen). Gleicher Name allein genuegt nicht; Kollisionen bleiben getrennt.", EVO_LIN_MATCH_TOL);
    an_add(L"Rueckkehr = mindestens eine protokollierte Epoche ohne aehnlichen Cluster, danach wieder einer. Preys und Hunter werden getrennt betrachtet.");
    an_add(L"Grenzen: Das ist Aehnlichkeit der Durchschnitts-Gene, KEINE beobachtete Abstammung und kein Beweis, dass eine Art ausstarb oder zurueckkam");
    an_add(L"(es kann Konvergenz sein, ein Cluster unter der Erkennungsschwelle oder k-means-Rauschen). Schleichende Drift wird durch die Verkettung mitgenommen.");
    an_add(L"Es zaehlen nur protokollierte Epochen (%d, bis Epoche %d); ausgelassene Epochen (Abstand > 1) und Zeiten ohne Protokoll sind unsichtbar.", evo_lineage_shown_recs(L), evo_lineage_shown_last(L));
    an_species(L, EVO_PREY);
    an_species(L, EVO_HUNTER);
}

static LRESULT CALLBACK analysis_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp){
    if(msg == WM_ERASEBKGND) return 1;
    if(msg == WM_GETMINMAXINFO){
        MINMAXINFO* m = (MINMAXINFO*)lp;
        m->ptMinTrackSize.x = 500;
        m->ptMinTrackSize.y = 300;
        return 0;
    }
    if(msg == WM_PAINT){
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);
        RECT rc;
        GetClientRect(hwnd, &rc);
        int w = rc.right, h = rc.bottom;
        if(w > 0 && h > 0){
            HDC dc = CreateCompatibleDC(hdc);
            HBITMAP bmp = CreateCompatibleBitmap(hdc, w, h);
            HGDIOBJ old = SelectObject(dc, bmp);
            fill_rect(dc, 0, 0, w, h, DASH_BACKGROUND);
            SetBkMode(dc, TRANSPARENT);
            int lh = 20, vis = (h - 16) / lh;
            int maxs = an_n - vis;
            if(maxs < 0) maxs = 0;
            if(an_scroll > maxs) an_scroll = maxs;
            if(an_scroll < 0) an_scroll = 0;
            for(int i = 0; i < vis + 1 && an_scroll + i < an_n; i++){
                const wchar_t* ln = an_lines[an_scroll + i];
                bool head = an_scroll + i == 0 || (ln[0] == L'=');
                put_text(dc, 14, 8 + i * lh, head ? font_bold : font_text, head ? DASH_TEXT : DASH_TEXT_DIM, ALIGN_LEFT, ln);
            }
            if(maxs > 0){
                int th = h - 16, bh = th * vis / an_n;
                if(bh < 20) bh = 20;
                int by = 8 + (th - bh) * an_scroll / maxs;
                fill_rect(dc, w - 8, by, w - 3, by + bh, DASH_BORDER);
            }
            BitBlt(hdc, 0, 0, w, h, dc, 0, 0, SRCCOPY);
            SelectObject(dc, old);
            DeleteObject(bmp);
            DeleteDC(dc);
        }
        EndPaint(hwnd, &ps);
        return 0;
    }
    if(msg == WM_SIZE){ InvalidateRect(hwnd, NULL, FALSE); return 0; }
    if(msg == WM_MOUSEWHEEL){
        an_scroll -= ((short)HIWORD(wp) / WHEEL_DELTA) * 3;
        InvalidateRect(hwnd, NULL, FALSE);
        return 0;
    }
    if(msg == WM_KEYDOWN){
        if(wp == VK_ESCAPE){ DestroyWindow(hwnd); return 0; }
        if(wp == VK_DOWN) an_scroll++;
        else if(wp == VK_UP) an_scroll--;
        else if(wp == VK_NEXT) an_scroll += 15;
        else if(wp == VK_PRIOR) an_scroll -= 15;
        else if(wp == VK_HOME) an_scroll = 0;
        else if(wp == VK_END) an_scroll = an_n;
        InvalidateRect(hwnd, NULL, FALSE);
        return 0;
    }
    if(msg == WM_DESTROY){
        an_clear();
        an_window = NULL;
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void analysis_open(void){
    an_build();
    if(an_window != NULL){
        ShowWindow(an_window, SW_SHOWNORMAL);
        SetForegroundWindow(an_window);
        InvalidateRect(an_window, NULL, FALSE);
        return;
    }
    static bool registered = false;
    if(!registered) registered = register_window_class(L"HunterPreyLineageAnalysis", analysis_proc);
    if(!registered){ an_clear(); return; }
    init_fonts();
    an_window = CreateWindowExW(0, L"HunterPreyLineageAnalysis", L"Abstammung - Analyse", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT, 1100, 640, NULL, NULL, GetModuleHandleW(NULL), NULL);
    if(an_window == NULL) an_clear();
}

static DWORD WINAPI lin_thread_proc(LPVOID p){
    evo_lineage_job_run((evo_lin_job*)p);
    return 0;
}

static void job_stop(void){
    if(lin_job == NULL) return;
    lin_job->cancel = 1;
    if(lin_thread){
        WaitForSingleObject(lin_thread, INFINITE);
        CloseHandle(lin_thread);
        lin_thread = NULL;
    }
    evo_lineage_job_discard(lin_job);
    lin_job = NULL;
}

// Nach einem Wechsel der angezeigten Daten: Hover ungueltig, Analyse-Text neu
static void data_changed(void){
    lin_hover_species = lin_hover_node = lin_hover_lineage = -1;
    if(an_window != NULL){
        an_build();
        InvalidateRect(an_window, NULL, FALSE);
    }
    if(lin_window != NULL) InvalidateRect(lin_window, NULL, FALSE);
}

// Regler losgelassen: Zielstufe uebernehmen. Standard stellt die Originale sofort wieder her; sonst rechnet ein Thread neu.
static void level_commit(HWND hwnd){
    evo_lineage* L = (evo_lineage*)app_lineage();
    job_stop();
    lin_msg = NULL;
    if(L == NULL){ lin_slider = -1; return; }
    int target = slider_level(L);
    bool stale = L->orig_valid && L->rec_count > L->shown_recs;
    if(target == L->level && !stale){ lin_slider = -1; InvalidateRect(hwnd, NULL, FALSE); return; }
    if(target == EVO_LIN_LEVEL_DEFAULT){
        evo_lineage_restore(L);
        lin_slider = -1;
        data_changed();
        return;
    }
    lin_job = evo_lineage_job_create(L, target);
    if(lin_job == NULL){
        lin_msg = L"Kein Genom-Puffer vorhanden (nichts protokolliert oder Datei nicht schreibbar)";
        lin_slider = -1;
        InvalidateRect(hwnd, NULL, FALSE);
        return;
    }
    lin_thread = CreateThread(NULL, 0, lin_thread_proc, lin_job, 0, NULL);
    if(lin_thread == NULL){
        evo_lineage_job_discard(lin_job);
        lin_job = NULL;
        lin_msg = L"Neuberechnung konnte nicht gestartet werden";
        lin_slider = -1;
        InvalidateRect(hwnd, NULL, FALSE);
        return;
    }
    SetTimer(hwnd, 1, 100, NULL);
    InvalidateRect(hwnd, NULL, FALSE);
}

static void job_poll(HWND hwnd){
    if(lin_job == NULL) return;
    if(!lin_job->done){ InvalidateRect(hwnd, NULL, FALSE); return; }
    WaitForSingleObject(lin_thread, INFINITE);
    CloseHandle(lin_thread);
    lin_thread = NULL;
    bool ok = evo_lineage_job_apply((evo_lineage*)app_lineage(), lin_job);
    lin_job = NULL;
    lin_slider = -1;
    lin_msg = ok ? NULL : L"Neuberechnung fehlgeschlagen (Puffer nicht lesbar oder Speicher)";
    SetTimer(hwnd, 1, 500, NULL);
    data_changed();
}

static LRESULT CALLBACK lineage_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp){
    static int shown_rec = -1, shown_last = -1;
    if(msg == WM_GETMINMAXINFO){
        MINMAXINFO* m = (MINMAXINFO*)lp;
        m->ptMinTrackSize.x = 900;
        m->ptMinTrackSize.y = 640;
        return 0;
    }
    if(msg == WM_PAINT){
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(hwnd, &ps);
        RECT rc;
        GetClientRect(hwnd, &rc);
        if(rc.right > 0 && rc.bottom > 0) paint(dc, rc.right, rc.bottom);
        EndPaint(hwnd, &ps);
        return 0;
    }
    if(msg == WM_SIZE){ InvalidateRect(hwnd, NULL, FALSE); return 0; }
    if(msg == WM_TIMER){
        job_poll(hwnd);
        const evo_lineage* L = app_lineage();
        int rec = L ? L->rec_count : -1, last = L ? L->last_epoch : -1;
        if(rec != shown_rec || last != shown_last){
            shown_rec = rec; shown_last = last;
            // Knoten-Indizes sind nach dem Ausduennen ungueltig
            if(lin_hover_species >= 0) lin_hover_node = -1;
            InvalidateRect(hwnd, NULL, FALSE);
        }
        return 0;
    }
    if(msg == WM_MOUSEMOVE){
        int x = (short)LOWORD(lp), y = (short)HIWORD(lp);
        if(lin_slider_drag){
            RECT rs;
            GetClientRect(hwnd, &rs);
            int lv = slider_from_x(rs.right, x);
            if(lv != lin_slider){ lin_slider = lv; InvalidateRect(hwnd, NULL, FALSE); }
        } else if(lin_drag && (wp & MK_LBUTTON)){
            lin_xoff[lin_drag_species] -= x - lin_drag_x;
            lin_yoff[lin_drag_species] -= y - lin_drag_y;
            lin_follow[lin_drag_species] = false;
            lin_drag_x = x; lin_drag_y = y;
            InvalidateRect(hwnd, NULL, FALSE);
        } else {
            hover_at(x, y);
        }
        return 0;
    }
    if(msg == WM_RBUTTONUP){
        POINT pt = {(short)LOWORD(lp), (short)HIWORD(lp)};
        hover_at(pt.x, pt.y);
        evo_lineage* L = app_lineage_rw();
        bool paused = view_evo_is_paused();
        bool node = L != NULL && lin_hover_node >= 0 && lin_hover_species >= 0 && lin_hover_node < L->sp[lin_hover_species].n;
        bool latest = node && L->sp[lin_hover_species].node[lin_hover_node].rec == L->rec_count - 1
            && L->last_epoch == app.last_epoch_done;
        bool ok = latest && (!L->orig_valid || (L->member_rec[lin_hover_species] == L->rec_count - 1
                                                  && L->members[lin_hover_species]));
        int msp = lin_hover_species, mn = lin_hover_node;
        int generation = L ? L->view_gen : -1, recs = L ? L->rec_count : -1;
        ClientToScreen(hwnd, &pt);
        HMENU menu = CreatePopupMenu();
        AppendMenuW(menu, MF_STRING, 1, L"Analyze");
        if(node){
            AppendMenuW(menu, MF_STRING | (ok && paused ? 0 : MF_GRAYED), 2, L"Mark in arena");
            AppendMenuW(menu, MF_STRING | (ok && paused ? 0 : MF_GRAYED), 3, L"Track tribe");
        } else {
            AppendMenuW(menu, MF_STRING | (paused && L != NULL ? 0 : MF_GRAYED), 4, L"Clear Tracking");
        }
        int cmd = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, NULL);
        DestroyMenu(menu);
        if(cmd == 1) analysis_open();
        else if((cmd == 2 || cmd == 3) && L && ok && paused && view_evo_is_paused()
                && L == app_lineage_rw() && L->view_gen == generation && L->rec_count == recs){
            int selected = evo_lineage_select(L, app.evo, msp, mn, cmd == 3);
            lin_msg = selected < 0 ? L"Aufnahme ist nicht mehr aktuell" :
                      selected == 0 ? L"Keine aufgenommenen Mitglieder leben noch" : NULL;
            view_evo_redraw();
            InvalidateRect(hwnd, NULL, FALSE);
        } else if(cmd == 4 && L && paused && view_evo_is_paused() && L == app_lineage_rw()){
            evo_lineage_selection_clear(L, app.evo);
            view_evo_redraw();
        }
        return 0;
    }
    if(msg == WM_LBUTTONDOWN){
        RECT rc;
        GetClientRect(hwnd, &rc);
        int y = (short)HIWORD(lp);
        if(slider_hit(rc.right, (short)LOWORD(lp), y)){
            lin_slider_drag = true;
            lin_slider = slider_from_x(rc.right, (short)LOWORD(lp));
            SetCapture(hwnd);
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }
        lin_drag = true;
        lin_drag_species = slot_at(y, rc.bottom) == 0 ? EVO_PREY : EVO_HUNTER;
        lin_drag_x = (short)LOWORD(lp); lin_drag_y = y;
        SetCapture(hwnd);
        return 0;
    }
    if(msg == WM_LBUTTONUP){
        if(lin_slider_drag){ lin_slider_drag = false; ReleaseCapture(); level_commit(hwnd); return 0; }
        lin_drag = false;
        ReleaseCapture();
        return 0;
    }
    if(msg == WM_MOUSEWHEEL){
        POINT pt = {(short)LOWORD(lp), (short)HIWORD(lp)};
        ScreenToClient(hwnd, &pt);
        RECT rc;
        GetClientRect(hwnd, &rc);
        int species = slot_at(pt.y, rc.bottom) == 0 ? EVO_PREY : EVO_HUNTER;
        int notch = (short)HIWORD(wp) / WHEEL_DELTA;
        if(notch == 0) return 0;
        if(LOWORD(wp) & MK_CONTROL){
            lin_colw += notch * 4;
            if(lin_colw < 6) lin_colw = 6;
            if(lin_colw > 90) lin_colw = 90;
        } else if(LOWORD(wp) & MK_SHIFT){
            // Zoom um den Mauszeiger: Spaltenbreite und Zeilenhoehe gemeinsam, der Punkt unter dem Zeiger bleibt stehen
            RECT b, plot;
            block_rect(species == EVO_PREY ? 0 : 1, rc.right, rc.bottom, &b);
            plot_rect(&b, &plot);
            if(pt.x < plot.left || pt.x >= plot.right || pt.y < plot.top || pt.y >= plot.bottom) return 0;
            double f = pow(1.15, notch);
            int nc = (int)lround(lin_colw * f), nl = (int)lround(lin_lane * f);
            if(nc == lin_colw) nc += notch > 0 ? 1 : -1;
            if(nl == lin_lane) nl += notch > 0 ? 1 : -1;
            if(nc < 6) nc = 6;
            if(nc > 160) nc = 160;
            if(nl < 12) nl = 12;
            if(nl > 120) nl = 120;
            for(int s = 0; s < 2; s++){
                RECT other, p;
                block_rect(s == EVO_PREY ? 0 : 1, rc.right, rc.bottom, &other);
                plot_rect(&other, &p);
                int ax = s == species ? pt.x : (p.left + p.right) / 2;
                int ay = s == species ? pt.y : (p.top + p.bottom) / 2;
                double recf = (double)(ax - p.left - LIN_PAD + lin_xoff[s]) / lin_colw;
                double lanef = (double)(ay - p.top + lin_yoff[s]) / lin_lane;
                lin_xoff[s] = (int)lround(recf * nc - (ax - p.left - LIN_PAD));
                lin_yoff[s] = (int)lround(lanef * nl - (ay - p.top));
                lin_follow[s] = false;
            }
            lin_colw = nc; lin_lane = nl;
        } else if(GetKeyState(VK_MENU) < 0){
            lin_xoff[species] -= notch * 3 * lin_colw;
            lin_follow[species] = false;
        } else {
            lin_yoff[species] -= notch * 3 * LIN_LANE;
        }
        InvalidateRect(hwnd, NULL, FALSE);
        return 0;
    }
    if(msg == WM_KEYDOWN && wp == VK_ESCAPE){ DestroyWindow(hwnd); return 0; }
    if(msg == WM_DESTROY){
        KillTimer(hwnd, 1);
        job_stop();
        lin_slider = -1; lin_slider_drag = false; lin_msg = NULL;
        for(int s = 0; s < 2; s++) free_layout(&lin_lay[s]);
        lin_window = NULL;
        lin_hover_species = lin_hover_node = lin_hover_lineage = -1;
        lin_drag = false;
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

void view_lineage_open(HWND owner){
    (void)owner;
    if(lin_window != NULL){
        ShowWindow(lin_window, SW_SHOWNORMAL);
        SetForegroundWindow(lin_window);
        InvalidateRect(lin_window, NULL, FALSE);
        return;
    }
    static bool registered = false;
    if(!registered) registered = register_window_class(L"HunterPreyLineage", lineage_proc);
    if(!registered) return;
    init_fonts();
    lin_follow[0] = lin_follow[1] = true;
    lin_xoff[0] = lin_xoff[1] = lin_yoff[0] = lin_yoff[1] = 0;
    lin_window = CreateWindowExW(0, L"HunterPreyLineage", L"Abstammung", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT, 1500, 960, NULL, NULL, GetModuleHandleW(NULL), NULL);
    if(lin_window != NULL) SetTimer(lin_window, 1, 500, NULL);
}
