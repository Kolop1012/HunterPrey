#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include "../Model/Config.h"
#include "../Model/NeuralLogic.h"
#include "../Model/Evolution.h"
#include "View.h"
#include "../Control/App.h"

// Gehirn-Ansicht (Evolutions-Modus): ein eigenes Fenster je angeklicktem Agenten (Pause + Klick im Weltfenster).
// Spalten von links nach rechts: Inputs | Encoder-Schichten | GRU | Ausgaenge.
//   Kreis   = Neuron, Fuellung = aktuelle Aktivierung (blau positiv, rot negativ)
//   Quadrat = GRU-Neuron, Fuellung = Gedaechtnis h
//   Linie   = vorhandene Verbindung (Gewicht != 0), Dicke und Kraeftigkeit = |Gewicht|, Farbe = Vorzeichen
//   Bogen rechts vom GRU = Rueckkopplung (U), GRU-Verbindungen zeigen das staerkste der drei Gates.
// Die Ansicht haelt eine Kopie (Netz, Inputs, h) und frischt sie aus der Welt auf, solange der Agent lebt;
// stirbt er, bleibt der letzte Stand stehen. Maus ueber einem Knoten: nur dessen Verbindungen, mit Wert.

#define BRAIN_MAX 8
#define BRAIN_W 1400
#define BRAIN_H 1000
#define BRAIN_TOP 78
#define BRAIN_BOTTOM 54
#define BRAIN_REFRESH 0.1   // Sekunden zwischen zwei Auffrischungen, solange die Simulation laeuft

typedef struct brain_view{
    HWND       hwnd;
    long long  id;
    int        species;
    bool       alive;
    neural_net net;
    double     in[EVO_INPUT];
    double*    h;           // Gedaechtnis h (Laenge = memory des Netzes, waechst mit)
    int        h_cap;
    double     energy;      // Anteil der Kapazitaet
    long long  age;
    int        generation, children, synapses;
    double     hebb_rate;
    bool       grass_precision;
    int        mate_idx, invest_idx, pump_idx; // Index der optionalen Ausgaenge (-1 = nicht vorhanden)
    double     invest_net;             // aktuelle Investition laut Netz
    // Knoten-Positionen (beim Zeichnen gesetzt, fuer die Maus)
    int        n_nodes;
    int*       nx;
    int*       ny;
    int        hover;       // Knoten unter der Maus (-1 = keiner)
    bool       tracking;
} brain_view;

static brain_view views[BRAIN_MAX];
static bool brain_class_ok = false;
static double last_refresh = 0.0;

static const wchar_t* core_input_names[EVO_CORE_INPUT] = {
    L"Naechster Hunter", L"Naechstes Prey", L"Naechste Wand", L"Naechstes Grasfeld", L"Gras unter Koerper"
};
static const wchar_t* slot_value_names[EVO_SLOT_VALUES] = {L"dx", L"dy", L"vx", L"vy", L"Groesse", L"Ecken", L"Zacken", L"Farbton"};
static const wchar_t* tail_names[EVO_TAIL] = {L"Wand unten", L"Wand oben", L"Wand links", L"Wand rechts", L"eigenes vx",
    L"eigenes vy", L"Energie", L"Gras unter Koerper", L"Gras in Sicht", L"Gras rechts-links", L"Gras unten-oben"};

#define COL_POS  RGB(80, 170, 255)
#define COL_NEG  RGB(255, 95, 85)
#define COL_NODE RGB(52, 57, 72)

// ---------- Knoten-Nummerierung: Inputs | Encoder (Schicht fuer Schicht) | GRU | Ausgaenge ----------
static int node_enc(const nn_layout* L, int l, int k){ return L->input + l * L->hidden + k; }
static int node_gru(const nn_layout* L, int m){ return L->input + L->layers * L->hidden + m; }
static int node_out(const nn_layout* L, int o){ return L->input + L->layers * L->hidden + L->memory + o; }
static int node_count(const nn_layout* L){ return L->input + L->layers * L->hidden + L->memory + L->output; }

// Neuron-Werte aller Knoten (Inputs, Encoder neu gerechnet aus den letzten Inputs, h, Ausgaenge aus h)
static void node_values(const brain_view* v, double* val){
    const nn_layout* L = &v->net.L;
    const neural_net* n = &v->net;
    int H = L->hidden, M = L->memory;
    for(int i = 0; i < L->input; i++) val[i] = v->in[i];
    double* enc = val + L->input;
    for(int k = 0; k < H; k++){
        double s = NN_B_H(L, n, 0, k);
        for(int i = 0; i < L->input; i++) s += NN_W_IN(L, n, k, i) * v->in[i];
        enc[k] = tanh(s);
    }
    for(int l = 1; l < L->layers; l++){
        const double* below = enc + (l - 1) * H;
        for(int k = 0; k < H; k++){
            double s = NN_B_H(L, n, l, k);
            for(int j = 0; j < H; j++) s += NN_W_H(L, n, l - 1, k, j) * below[j];
            enc[l * H + k] = below[k] + tanh(s);
        }
    }
    double* gru = enc + L->layers * H;
    for(int m = 0; m < M; m++) gru[m] = v->h[m];
    double* out = gru + M;
    for(int o = 0; o < L->output; o++){
        double s = NN_B_OUT(L, n, o);
        for(int m = 0; m < M; m++) s += NN_W_OUT(L, n, o, m) * v->h[m];
        out[o] = tanh(s);   // im Evolutions-Modus alle Ausgaenge begrenzt (auch die Paarungsbereitschaft)
    }
}

// Kurzname eines Ausgangs
static const wchar_t* output_name(const brain_view* v, int o){
    if(o == 0) return L"Wunsch x";
    if(o == 1) return L"Wunsch y";
    if(o == v->mate_idx) return L"Paarung";
    if(o == v->invest_idx) return L"Investition";
    if(o == v->pump_idx) return L"Koerpergroesse";
    return L"?";
}

static void node_name(const brain_view* v, int node, wchar_t* buf, size_t size){
    const nn_layout* L = &v->net.L;
    if(node < L->input){
        if(node < EVO_CORE_INPUT){
            swprintf(buf, size, L"Input: %ls", core_input_names[node]);
        } else {
            int sensor = node - EVO_CORE_INPUT;
            if(sensor < NN_NEIGHBOURS * EVO_SLOT_VALUES){
                int slot = sensor / EVO_SLOT_VALUES;
                swprintf(buf, size, L"Input: Nachbar %d, %ls", slot + 1, slot_value_names[sensor % EVO_SLOT_VALUES]);
            } else {
                swprintf(buf, size, L"Input: %ls", tail_names[sensor - NN_NEIGHBOURS * EVO_SLOT_VALUES]);
            }
        }
        return;
    }
    node -= L->input;
    if(node < L->layers * L->hidden){
        swprintf(buf, size, L"Encoder %d, Neuron %d", node / L->hidden + 1, node % L->hidden + 1);
        return;
    }
    node -= L->layers * L->hidden;
    if(node < L->memory){
        swprintf(buf, size, L"GRU-Neuron %d (Gedaechtnis h)", node + 1);
        return;
    }
    node -= L->memory;
    if(node == v->mate_idx) swprintf(buf, size, L"Ausgang Paarung (Flanke <= 0.1 auf >= 0.9)");
    else if(node == v->invest_idx) swprintf(buf, size, L"Ausgang Investition (-1..+1 = %.0f..%.0f %% der Energie, gerade %.0f %%)",
        100 * EVO_INVEST_MIN, 100 * EVO_INVEST_MAX, 100 * v->invest_net);
    else if(node == v->pump_idx) swprintf(buf, size, L"Ausgang Koerpergroesse (-1..+1 = Masse 0.2..5.0)");
    else swprintf(buf, size, L"Ausgang %ls", output_name(v, node));
}

// ---------- Verbindungen ----------
typedef struct edge{
    int a, b;        // Knoten (von, nach)
    double w;
    bool arc;        // Rueckkopplung im GRU
} edge;

static edge* edges = NULL;
static int edges_cap = 0;

static void push_edge(int* n, int a, int b, double w, bool arc){
    if(*n >= edges_cap){
        edges_cap = edges_cap ? edges_cap * 2 : 4096;
        edges = realloc(edges, sizeof(edge) * (size_t)edges_cap);
    }
    edges[(*n)++] = (edge){a, b, w, arc};
}

// staerkstes der drei GRU-Gates (mit Vorzeichen); 0 = keine Verbindung
static double gate_pick(double z, double r, double n){
    double best = z;
    if(fabs(r) > fabs(best)) best = r;
    if(fabs(n) > fabs(best)) best = n;
    return best;
}

static int collect_edges(const brain_view* v){
    const nn_layout* L = &v->net.L;
    const neural_net* n = &v->net;
    int H = L->hidden, M = L->memory, count = 0;
    for(int k = 0; k < H; k++)
        for(int i = 0; i < L->input; i++){
            double w = NN_W_IN(L, n, k, i);
            if(w != 0.0) push_edge(&count, i, node_enc(L, 0, k), w, false);
        }
    for(int l = 1; l < L->layers; l++)
        for(int k = 0; k < H; k++)
            for(int j = 0; j < H; j++){
                double w = NN_W_H(L, n, l - 1, k, j);
                if(w != 0.0) push_edge(&count, node_enc(L, l - 1, j), node_enc(L, l, k), w, false);
            }
    for(int m = 0; m < M; m++){
        for(int k = 0; k < H; k++){
            double w = gate_pick(NN_GRU_W(L, n, NN_GATE_Z, m, k), NN_GRU_W(L, n, NN_GATE_R, m, k), NN_GRU_W(L, n, NN_GATE_N, m, k));
            if(w != 0.0) push_edge(&count, node_enc(L, L->layers - 1, k), node_gru(L, m), w, false);
        }
        for(int k = 0; k < M; k++){
            double w = gate_pick(NN_GRU_U(L, n, NN_GATE_Z, m, k), NN_GRU_U(L, n, NN_GATE_R, m, k), NN_GRU_U(L, n, NN_GATE_N, m, k));
            if(w != 0.0) push_edge(&count, node_gru(L, k), node_gru(L, m), w, true);
        }
    }
    for(int o = 0; o < L->output; o++)
        for(int m = 0; m < M; m++){
            double w = NN_W_OUT(L, n, o, m);
            if(w != 0.0) push_edge(&count, node_gru(L, m), node_out(L, o), w, false);
        }
    return count;
}

static int cmp_edge(const void* pa, const void* pb){
    double a = fabs(((const edge*)pa)->w), b = fabs(((const edge*)pb)->w);
    return a < b ? -1 : (a > b ? 1 : 0);
}

// Stifte: Vorzeichen x Dicke (1..4) x Kraeftigkeit (8 Stufen) x gedimmt.
// Dicke und Kraeftigkeit relativ zu edge_ref (95 %-Quantil der |Gewichte| dieses Netzes), damit auch ein Netz
// mit lauter grossen oder lauter kleinen Gewichten die Unterschiede zeigt.
static HPEN pens[2][4][8][2];
static double edge_ref = 1.0;

static HPEN edge_pen(double w, bool dim, bool boost){
    double a = fabs(w) / edge_ref;
    if(!(a >= 0.0)) a = 1.0;   // NaN (ungueltiges Gewicht) nicht als Array-Index verwenden
    if(a > 1.0) a = 1.0;
    if(boost && a < 0.45) a = 0.45;   // Verbindungen des Knotens unter der Maus: immer gut sichtbar
    int width = 1 + (int)(3.99 * a * a);
    if(width > 4) width = 4;
    int shade = (int)(7.99 * a);
    int sg = w >= 0.0 ? 0 : 1;
    HPEN* p = &pens[sg][width - 1][shade][dim ? 1 : 0];
    if(*p == NULL){
        COLORREF base = sg == 0 ? COL_POS : COL_NEG;
        COLORREF c = blend_color(DASH_BACKGROUND, base, 0.18 + 0.82 * (shade + 0.5) / 8.0);
        if(dim) c = blend_color(DASH_BACKGROUND, c, 0.12);
        *p = CreatePen(PS_SOLID, width, c);
    }
    return *p;
}

static COLORREF value_color(double a){
    double t = fabs(a);
    if(t > 1.0) t = 1.0;
    return blend_color(COL_NODE, a >= 0.0 ? COL_POS : COL_NEG, t);
}

// ---------- Zeichnen ----------
static void column_layout(int n, int top, int bottom, int* ys, int* spacing){
    double avail = bottom - top;
    double sp = n > 0 ? avail / n : avail;
    if(sp > 34.0) sp = 34.0;
    double y0 = top + 0.5 * (avail - sp * n) + 0.5 * sp;
    for(int i = 0; i < n; i++) ys[i] = (int)lround(y0 + i * sp);
    *spacing = (int)sp;
}

static void layout_nodes(brain_view* v, int W, int Hh){
    const nn_layout* L = &v->net.L;
    int n = node_count(L);
    if(v->n_nodes != n){
        free(v->nx); free(v->ny);
        v->nx = malloc(sizeof(int) * (size_t)n);
        v->ny = malloc(sizeof(int) * (size_t)n);
        v->n_nodes = n;
        v->hover = -1;
    }
    int top = BRAIN_TOP, bottom = Hh - BRAIN_BOTTOM;
    int xin = 150, xout = W - 150;
    int arcroom = 150;
    int ncol = L->layers + 1;   // Encoder-Schichten + GRU
    double span = (double)(xout - arcroom - xin) / ncol;
    // Pflichtsinne zuerst, danach Nachbargruppen und die benannten Eigenwerte; kleine Netze zeigen nur vorhandene Inputs.
    int tail_sp = 13, gap = 3;
    int core_count = L->input < EVO_CORE_INPUT ? L->input : EVO_CORE_INPUT;
    int sensor_count = L->input - core_count;
    int neighbor_capacity = NN_NEIGHBOURS * EVO_SLOT_VALUES;
    int neighbor_count = sensor_count < neighbor_capacity ? sensor_count : neighbor_capacity;
    int tail_count = sensor_count - neighbor_count;
    if(tail_count > EVO_TAIL) tail_count = EVO_TAIL;
    int neighbor_groups = (neighbor_count + EVO_SLOT_VALUES - 1) / EVO_SLOT_VALUES;
    int tail_h = (core_count + tail_count) * tail_sp + 20;
    double nb_sp = neighbor_count > 0
        ? (double)(bottom - top - tail_h - (neighbor_groups > 0 ? neighbor_groups - 1 : 0) * gap) / neighbor_count
        : 0.0;
    if(nb_sp > 6.0) nb_sp = 6.0;
    double y = top;
    for(int i = 0; i < core_count; i++){
        v->nx[i] = xin;
        v->ny[i] = (int)lround(y);
        y += tail_sp;
    }
    y += 10;
    for(int i = 0; i < neighbor_count; i++){
        if(i > 0 && i % EVO_SLOT_VALUES == 0) y += gap;
        int node = EVO_CORE_INPUT + i;
        v->nx[node] = xin;
        v->ny[node] = (int)lround(y);
        y += nb_sp;
    }
    y += 10;
    for(int t = 0; t < tail_count; t++){
        int i = EVO_CORE_INPUT + neighbor_capacity + t;
        v->nx[i] = xin;
        v->ny[i] = (int)lround(y);
        y += tail_sp;
    }
    // Platz fuer die groesste Spalte: Encoder, GRU oder Ausgaenge (bis zu 4 mit Paarung/Investition; ein
    // geschrumpftes Netz kann weniger Neuronen haben als Ausgaenge)
    int col_max = L->hidden;
    if(L->memory > col_max) col_max = L->memory;
    if(L->output > col_max) col_max = L->output;
    if(col_max < 2) col_max = 2;
    int* ys = malloc(sizeof(int) * (size_t)col_max);
    int sp;
    for(int l = 0; l < L->layers; l++){
        column_layout(L->hidden, top, bottom, ys, &sp);
        for(int k = 0; k < L->hidden; k++){
            v->nx[node_enc(L, l, k)] = xin + (int)lround((l + 1) * span);
            v->ny[node_enc(L, l, k)] = ys[k];
        }
    }
    column_layout(L->memory, top, bottom, ys, &sp);
    for(int m = 0; m < L->memory; m++){
        v->nx[node_gru(L, m)] = xin + (int)lround(ncol * span);
        v->ny[node_gru(L, m)] = ys[m];
    }
    column_layout(L->output, top + (bottom - top) / 3, bottom - (bottom - top) / 3, ys, &sp);
    for(int o = 0; o < L->output; o++){
        v->nx[node_out(L, o)] = xout;
        v->ny[node_out(L, o)] = ys[o];
    }
    free(ys);
}

static int node_radius(const nn_layout* L, int node, int Hh){
    if(node < L->input) return 2;
    int avail = Hh - BRAIN_TOP - BRAIN_BOTTOM;
    int n = node < node_gru(L, 0) ? L->hidden : (node < node_out(L, 0) ? L->memory : 2);
    int r = (int)(0.32 * avail / (n > 0 ? n : 1));
    if(node >= node_out(L, 0)) r = 11;
    return r < 3 ? 3 : (r > 11 ? 11 : r);
}

static void draw_edge(HDC dc, const brain_view* v, const edge* e, int gru_half){
    int x1 = v->nx[e->a], y1 = v->ny[e->a], x2 = v->nx[e->b], y2 = v->ny[e->b];
    if(!e->arc){
        MoveToEx(dc, x1, y1, NULL);
        LineTo(dc, x2, y2);
        return;
    }
    int xr = x1 + gru_half;
    POINT p[4];
    if(e->a == e->b){
        p[0] = (POINT){xr, y1 - 3}; p[1] = (POINT){xr + 22, y1 - 14};
        p[2] = (POINT){xr + 22, y1 + 14}; p[3] = (POINT){xr, y1 + 3};
    } else {
        int b = 18 + (int)fmin(0.35 * abs(y2 - y1), 120.0);
        p[0] = (POINT){xr, y1}; p[1] = (POINT){xr + b, y1};
        p[2] = (POINT){xr + b, y2}; p[3] = (POINT){xr, y2};
    }
    PolyBezier(dc, p, 4);
}

static void paint_brain(brain_view* v, HDC hdc, int W, int Hh){
    HDC dc = CreateCompatibleDC(hdc);
    HBITMAP bmp = CreateCompatibleBitmap(hdc, W, Hh);
    HGDIOBJ old = SelectObject(dc, bmp);
    RECT all = {0, 0, W, Hh};
    HBRUSH bg = CreateSolidBrush(DASH_BACKGROUND);
    FillRect(dc, &all, bg);
    DeleteObject(bg);
    SetBkMode(dc, TRANSPARENT);

    const nn_layout* L = &v->net.L;
    if(v->net.p == NULL || L->param_count == 0){
        put_text(dc, 20, 20, font_text, DASH_TEXT, ALIGN_LEFT, L"kein Netz");
        goto blit;
    }
    layout_nodes(v, W, Hh);
    int n_nodes = node_count(L);
    double* val = malloc(sizeof(double) * (size_t)n_nodes);
    node_values(v, val);
    int ne = collect_edges(v);
    qsort(edges, (size_t)ne, sizeof(edge), cmp_edge);
    // Inputs ohne jede Verbindung werden blass gezeichnet
    bool* used = calloc((size_t)n_nodes, sizeof(bool));
    for(int k = 0; k < ne; k++){ used[edges[k].a] = true; used[edges[k].b] = true; }
    int hv = v->hover;
    int gru_half = L->memory > 0 ? node_radius(L, node_gru(L, 0), Hh) : 4;
    {
        // Bezugsgroesse fuer die Liniendicke: 95 %-Quantil der |Gewichte| (edges ist schon nach |w| sortiert)
        double q = ne > 0 ? fabs(edges[(int)(0.95 * (ne - 1))].w) : 1.0;
        edge_ref = q > 1e-6 && isfinite(q) ? q : 1.0;
    }
    // Restverbindungen der Encoder (Neuron k gibt seinen Wert unveraendert an Neuron k der naechsten Schicht
    // weiter, das Netz addiert nur dazu): duenn grau gestrichelt. Neu gewachsene Schichten haben anfangs
    // nur diese.
    {
        HPEN res = CreatePen(PS_DOT, 1, hv >= 0 ? RGB(40, 44, 56) : RGB(95, 102, 120));
        HGDIOBJ orp = SelectObject(dc, res);
        for(int l = 1; l < L->layers; l++)
            for(int k = 0; k < L->hidden; k++){
                MoveToEx(dc, v->nx[node_enc(L, l - 1, k)], v->ny[node_enc(L, l - 1, k)], NULL);
                LineTo(dc, v->nx[node_enc(L, l, k)], v->ny[node_enc(L, l, k)]);
            }
        SelectObject(dc, orp);
        DeleteObject(res);
    }

    // Verbindungen: schwache zuerst, starke obenauf; mit Hover nur die des Knotens kraeftig
    HGDIOBJ open = SelectObject(dc, GetStockObject(NULL_BRUSH));
    HGDIOBJ opn = SelectObject(dc, edge_pen(0.0, false, false));
    for(int k = 0; k < ne; k++){
        const edge* e = &edges[k];
        bool mine = hv < 0 || e->a == hv || e->b == hv;
        if(hv >= 0 && mine) continue;
        SelectObject(dc, edge_pen(e->w, hv >= 0, false));
        draw_edge(dc, v, e, gru_half);
    }
    if(hv >= 0){
        for(int k = 0; k < ne; k++){
            const edge* e = &edges[k];
            if(e->a != hv && e->b != hv) continue;
            SelectObject(dc, edge_pen(e->w, false, true));
            draw_edge(dc, v, e, gru_half);
        }
    }
    SelectObject(dc, opn);
    SelectObject(dc, open);

    // Knoten
    HPEN rim = CreatePen(PS_SOLID, 1, RGB(150, 158, 178));
    HPEN rim_hi = CreatePen(PS_SOLID, 2, DASH_RECORD);
    HGDIOBJ op = SelectObject(dc, rim);
    for(int i = 0; i < n_nodes; i++){
        int r = node_radius(L, i, Hh);
        int x = v->nx[i], y = v->ny[i];
        if(i < L->input){
            COLORREF c = used[i] ? value_color(val[i]) : blend_color(DASH_BACKGROUND, COL_NODE, 0.6);
            if(used[i] && fabs(val[i]) < 0.02) c = RGB(95, 102, 120);
            HBRUSH b = CreateSolidBrush(c);
            RECT rc = {x - r, y - 1, x + r + 1, y + 2};
            if(i == hv){ rc.left -= 2; rc.right += 2; rc.top -= 2; rc.bottom += 2; }
            FillRect(dc, &rc, b);
            DeleteObject(b);
            continue;
        }
        HBRUSH b = CreateSolidBrush(value_color(val[i]));
        HGDIOBJ ob = SelectObject(dc, b);
        SelectObject(dc, i == hv ? rim_hi : rim);
        bool square = i >= node_gru(L, 0) && i < node_out(L, 0);
        if(square) Rectangle(dc, x - r, y - r, x + r + 1, y + r + 1);
        else Ellipse(dc, x - r, y - r, x + r + 1, y + r + 1);
        SelectObject(dc, ob);
        DeleteObject(b);
    }
    SelectObject(dc, op);
    DeleteObject(rim);
    DeleteObject(rim_hi);

    // Beschriftung: Spalten, Input-Gruppen, Eigenwerte, Ausgaenge
    wchar_t t[512];
    int xin = v->nx[0];
    put_text(dc, xin, BRAIN_TOP - 22, font_small, DASH_TEXT_DIM, ALIGN_CENTER, L"Inputs");
    for(int k = 0; k < EVO_CORE_INPUT && k < L->input; k++)
        put_text(dc, xin - 10, v->ny[k] - 7, font_small, DASH_TEXT_DIM, ALIGN_RIGHT, core_input_names[k]);
    for(int l = 0; l < L->layers; l++){
        swprintf(t, 512, L"Encoder %d", l + 1);
        put_text(dc, v->nx[node_enc(L, l, 0)], BRAIN_TOP - 22, font_small, DASH_TEXT_DIM, ALIGN_CENTER, t);
    }
    if(L->memory > 0) put_text(dc, v->nx[node_gru(L, 0)], BRAIN_TOP - 22, font_small, DASH_TEXT_DIM, ALIGN_CENTER, L"GRU");
    put_text(dc, v->nx[node_out(L, 0)], BRAIN_TOP - 22, font_small, DASH_TEXT_DIM, ALIGN_CENTER, L"Ausgaenge");
    int hunters_first = v->species == EVO_PREY;   // Preys: erst 5 Hunter, dann 27 Preys; Hunter umgekehrt
    int neighbor_count = L->input > EVO_CORE_INPUT ? L->input - EVO_CORE_INPUT : 0;
    if(neighbor_count > NN_NEIGHBOURS * EVO_SLOT_VALUES) neighbor_count = NN_NEIGHBOURS * EVO_SLOT_VALUES;
    int neighbor_groups = (neighbor_count + EVO_SLOT_VALUES - 1) / EVO_SLOT_VALUES;
    for(int s = 0; s < neighbor_groups; s += 1){
        bool hunter = hunters_first ? s < NN_SLOT_HUNTERS : s >= NN_NEIGHBOURS - NN_SLOT_HUNTERS;
        int first = hunters_first ? (hunter ? 0 : NN_SLOT_HUNTERS) : (hunter ? NN_NEIGHBOURS - NN_SLOT_HUNTERS : 0);
        int nr = s - first + 1;
        if(nr != 1 && nr % 4 != 0) continue;   // nicht jede Gruppe beschriften, sonst zu eng
        swprintf(t, 512, L"%ls %d", hunter ? L"Hunter" : L"Prey", nr);
        int node = EVO_CORE_INPUT + s * EVO_SLOT_VALUES;
        int last = node + EVO_SLOT_VALUES - 1;
        if(last >= L->input) last = L->input - 1;
        int y = v->ny[node] + (v->ny[last] - v->ny[node]) / 2 - 7;
        put_text(dc, xin - 10, y, font_small, hunter ? DASH_HUNTER : DASH_PREY, ALIGN_RIGHT, t);
    }
    int tail_start = EVO_CORE_INPUT + NN_NEIGHBOURS * EVO_SLOT_VALUES;
    for(int i = tail_start; i < L->input; i++){
        int k = i - tail_start;
        put_text(dc, xin - 10, v->ny[i] - 7, font_small, DASH_TEXT_DIM, ALIGN_RIGHT, tail_names[k]);
    }
    for(int o = 0; o < L->output; o++){
        int i = node_out(L, o);
        if(o == v->invest_idx) swprintf(t, 512, L"%ls %+.2f (%.0f %%)", output_name(v, o), val[i], 100 * v->invest_net);
        else swprintf(t, 512, L"%ls %+.2f", output_name(v, o), val[i]);
        put_text(dc, v->nx[i] + 16, v->ny[i] - 7, font_small, DASH_TEXT, ALIGN_LEFT, t);
    }

    // Kopf
    swprintf(t, 512, L"%ls #%lld%ls  ·  Generation %d  ·  Alter %lld  ·  Energie %.0f %%  ·  Kinder %d",
        v->species == EVO_HUNTER ? L"Hunter" : L"Prey", v->id, v->alive ? L"" : L"  (tot, letzter Stand)",
        v->generation, v->age, 100.0 * v->energy, v->children);
    put_text(dc, 20, 12, font_bold, v->species == EVO_HUNTER ? DASH_HUNTER : DASH_PREY, ALIGN_LEFT, t);
    swprintf(t, 512, L"Netz: %d Inputs  ->  %d x %d Encoder  ->  %d GRU  ->  %d Ausgaenge  ·  %d Verbindungen  ·  Hebb %.4f  ·  Gras: %ls",
        L->input, L->layers, L->hidden, L->memory, L->output, ne, v->hebb_rate,
        v->grass_precision ? L"Einzelzelle" : L"Koerpermittel");
    put_text(dc, 20, 36, font_small, DASH_TEXT_DIM, ALIGN_LEFT, t);

    // Hover-Info
    if(hv >= 0 && hv < n_nodes){
        wchar_t name[160];
        node_name(v, hv, name, 160);
        int nin = 0, nout = 0;
        for(int k = 0; k < ne; k++){ if(edges[k].b == hv) nin++; if(edges[k].a == hv) nout++; }
        bool passes = hv >= L->input && hv < node_enc(L, L->layers - 1, 0);   // gibt seinen Wert an die naechste Schicht weiter
        swprintf(t, 512, L"%ls  ·  Wert %+.3f  ·  %d Verbindungen hinein, %d hinaus%ls", name, val[hv], nin, nout,
            passes ? L" (+ Weitergabe)" : L"");
        int x = v->nx[hv] + 14, y = v->ny[hv] - 26;
        int tw = text_width(dc, font_small, t);
        if(x + tw + 16 > W) x = W - tw - 16;
        if(y < BRAIN_TOP - 4) y = BRAIN_TOP - 4;
        fill_round_rect(dc, x - 6, y - 3, x + tw + 6, y + 17, 5, DASH_PANEL, DASH_BORDER);
        put_text(dc, x, y, font_small, DASH_TEXT, ALIGN_LEFT, t);
    }

    // Legende
    put_text(dc, 20, Hh - 38, font_small, DASH_TEXT_DIM, ALIGN_LEFT,
        L"Kreis = Neuron, Quadrat = GRU-Neuron, Fuellung = aktueller Wert (blau +, rot -)  ·  Linie = Verbindung, blau = positiv, rot = negativ,"
        L" Dicke = |Gewicht| (relativ zu den staerksten 5 % dieses Netzes)");
    swprintf(t, 512, L"Bogen = Rueckkopplung im GRU (staerkstes der drei Gates)  ·  grau gestrichelt = Weitergabe zwischen Encoder-Schichten"
        L"  ·  Maus ueber Knoten = nur seine Verbindungen  ·  Esc schliesst  ·  Dicke voll ab |w| = %.2f", edge_ref);
    put_text(dc, 20, Hh - 20, font_small, DASH_TEXT_DIM, ALIGN_LEFT, t);
    free(val);
    free(used);

blit:
    BitBlt(hdc, 0, 0, W, Hh, dc, 0, 0, SRCCOPY);
    SelectObject(dc, old);
    DeleteObject(bmp);
    DeleteDC(dc);
}

static brain_view* view_of(HWND hwnd){
    for(int k = 0; k < BRAIN_MAX; k++) if(views[k].hwnd == hwnd) return &views[k];
    return NULL;
}

static int hit_node(const brain_view* v, int mx, int my, int Hh){
    if(v->nx == NULL) return -1;
    const nn_layout* L = &v->net.L;
    int best = -1;
    double bd = 1e30;
    for(int i = 0; i < v->n_nodes; i++){
        double dx = mx - v->nx[i], dy = my - v->ny[i];
        double d = dx * dx + dy * dy;
        int r = node_radius(L, i, Hh) + (i < L->input ? 2 : 3);
        if(i < L->input && (fabs(dy) > 2.5 || fabs(dx) > r + 2)) continue;   // Inputs liegen dicht: nur genau auf der Zeile
        if(i >= L->input && d > (double)r * r) continue;
        if(d < bd){ bd = d; best = i; }
    }
    return best;
}

static void view_release(brain_view* v){
    nn_free(&v->net);
    free(v->nx); free(v->ny);
    free(v->h);
    memset(v, 0, sizeof(*v));
}

static LRESULT CALLBACK brain_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam){
    brain_view* v = view_of(hwnd);
    if(msg == WM_ERASEBKGND) return 1;
    if(msg == WM_PAINT){
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);
        RECT rc;
        GetClientRect(hwnd, &rc);
        if(v && rc.right > 50 && rc.bottom > 50) paint_brain(v, hdc, rc.right, rc.bottom);
        EndPaint(hwnd, &ps);
        return 0;
    }
    if(msg == WM_MOUSEMOVE && v){
        if(!v->tracking){
            TRACKMOUSEEVENT tme = {sizeof(tme), TME_LEAVE, hwnd, 0};
            TrackMouseEvent(&tme);
            v->tracking = true;
        }
        RECT rc;
        GetClientRect(hwnd, &rc);
        int h = hit_node(v, (short)LOWORD(lparam), (short)HIWORD(lparam), rc.bottom);
        if(h != v->hover){
            v->hover = h;
            InvalidateRect(hwnd, NULL, FALSE);
        }
        return 0;
    }
    if(msg == WM_MOUSELEAVE && v){
        v->tracking = false;
        if(v->hover >= 0){
            v->hover = -1;
            InvalidateRect(hwnd, NULL, FALSE);
        }
        return 0;
    }
    if(msg == WM_KEYDOWN && wparam == VK_ESCAPE){
        DestroyWindow(hwnd);
        return 0;
    }
    if(msg == WM_DESTROY){
        if(v) view_release(v);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

// Kopie des Agenten in die Ansicht
static void snapshot(brain_view* v, const evo_world* w, int i){
    const evo_agent* a = &w->agents[i];
    v->alive = a->alive;
    v->species = a->species;
    nn_from_f(&v->net, &a->brain);
    for(int k = 0; k < EVO_INPUT; k++) v->in[k] = w->inputs[(size_t)i * EVO_INPUT + k];
    int M = a->brain.L.memory;
    if(M > v->h_cap){
        double* nh = realloc(v->h, sizeof(double) * (size_t)M);
        if(nh == NULL){ M = v->h_cap; } else { v->h = nh; v->h_cap = M; }
    }
    if(v->h_cap > 0) memset(v->h, 0, sizeof(double) * (size_t)v->h_cap);
    if(a->h) for(int m = 0; m < M; m++) v->h[m] = a->h[m];
    v->energy = a->energy / evo_capacity(w, a);
    v->age = a->age;
    v->generation = a->generation;
    v->children = a->children;
    v->synapses = a->synapses;
    v->hebb_rate = a->g.hebb_rate;
    v->grass_precision = a->g.grass_precision;
    v->mate_idx = evo_mate_index(&w->cfg);
    v->invest_idx = evo_invest_index(&w->cfg);
    v->pump_idx = evo_pump_index(&w->cfg, a->species);
    v->invest_net = a->invest_net;
}

void view_brain_open(const evo_world* w, int agent_index){
    if(agent_index < 0 || agent_index >= w->count || !w->agents[agent_index].alive) return;
    const evo_agent* a = &w->agents[agent_index];
    for(int k = 0; k < BRAIN_MAX; k++){
        if(views[k].hwnd && views[k].id == a->id){
            ShowWindow(views[k].hwnd, SW_RESTORE);
            SetForegroundWindow(views[k].hwnd);
            return;
        }
    }
    if(!brain_class_ok){
        brain_class_ok = register_window_class(L"HunterPreyBrain", brain_proc);
        if(!brain_class_ok) return;
    }
    int slot = -1;
    for(int k = 0; k < BRAIN_MAX; k++) if(views[k].hwnd == NULL){ slot = k; break; }
    if(slot < 0){
        DestroyWindow(views[0].hwnd);   // voll: das aelteste Fenster weicht
        slot = 0;
    }
    brain_view* v = &views[slot];
    memset(v, 0, sizeof(*v));
    v->id = a->id;
    v->hover = -1;
    snapshot(v, w, agent_index);
    wchar_t title[96];
    swprintf(title, 96, L"Gehirn: %ls #%lld", a->species == EVO_HUNTER ? L"Hunter" : L"Prey", a->id);
    init_fonts();
    v->hwnd = CreateWindowExW(0, L"HunterPreyBrain", title, WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT, BRAIN_W, BRAIN_H, NULL, NULL, GetModuleHandleW(NULL), NULL);
    if(v->hwnd == NULL) view_release(v);
}

void view_brain_update(const evo_world* w, bool force){
    bool any = false;
    for(int k = 0; k < BRAIN_MAX; k++) if(views[k].hwnd){ any = true; break; }
    if(!any) return;
    double now = now_seconds();
    if(!force && now - last_refresh < BRAIN_REFRESH) return;
    last_refresh = now;
    app_prepare_evo_view();
    for(int k = 0; k < BRAIN_MAX; k++){
        brain_view* v = &views[k];
        if(!v->hwnd || !v->alive) continue;
        int found = -1;
        for(int i = 0; i < w->count; i++){
            if(w->agents[i].alive && w->agents[i].id == v->id){ found = i; break; }
        }
        if(found >= 0) snapshot(v, w, found);
        else v->alive = false;   // gestorben: letzter Stand bleibt
        InvalidateRect(v->hwnd, NULL, FALSE);
    }
}

bool view_brain_tracks(long long id){
    for(int k = 0; k < BRAIN_MAX; k++) if(views[k].hwnd && views[k].id == id) return true;
    return false;
}
