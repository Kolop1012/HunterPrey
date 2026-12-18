#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include "../Model/Config.h"
#include "../Model/Evolution.h"
#include "../Model/EvoCluster.h"
#include "View.h"
#include "../Control/App.h"

// Fenster der genetischen Cluster-Analyse (Evolutions-Modus). Oeffnet sich bei jeder Pause (oder mit G) und
// rechnet beide Arten neu (evo_cluster_compute in Model/EvoCluster.c). Je Art eine Zeile:
//   PCA-Bild (PC1 gegen PC2, Farbe = Cluster) | Karte der Welt (wo die Cluster leben) | Tabelle je Cluster,
//   darunter Paarungs-Matrix, UPGMA-Baum und BIC-Kurve. Maus ueber einer Tabellenzeile hebt den Cluster hervor.
// Leertaste im Fenster wird an das Weltfenster weitergegeben (Pause aus).

#define CL_W 1780
#define CL_H 1010
#define CL_BLOCK 482
#define CL_TOP 40
#define CL_PANEL 400
#define CL_TABLE_X 860
#define CL_ROW 24

static HWND cl_window = NULL;
static HWND cl_owner = NULL;
static evo_cluster_result cl_res[2];
static double cl_border = 1000.0;
static bool cl_quadrants = false;
static long long cl_step = 0;
static int cl_hover_species = -1, cl_hover_cluster = -1;

static const COLORREF cl_colors[EVO_CL_MAX] = {
    RGB(76, 201, 240), RGB(247, 37, 133), RGB(255, 209, 102), RGB(6, 214, 160),
    RGB(179, 136, 255), RGB(255, 159, 28), RGB(229, 229, 229), RGB(138, 201, 38)};

static COLORREF dim(COLORREF c){ return blend_color(DASH_BACKGROUND, c, 0.18); }

static void wide(const char* s, wchar_t* out, size_t n){
    size_t k = 0;
    for(; s[k] && k + 1 < n; k++) out[k] = (wchar_t)(unsigned char)s[k];
    out[k] = 0;
}

static void fill_rect(HDC dc, int l, int t, int r, int b, COLORREF c){
    HBRUSH br = CreateSolidBrush(c);
    RECT rc = {l, t, r, b};
    FillRect(dc, &rc, br);
    DeleteObject(br);
}

static void panel(HDC dc, int x, int y, int w, int h, const wchar_t* title){
    fill_round_rect(dc, x, y, x + w, y + h, 6, DASH_PANEL, DASH_BORDER);
    if(title) put_text(dc, x + 8, y + 4, font_small, DASH_TEXT_DIM, ALIGN_LEFT, title);
}

static bool highlighted(int species, int c){
    return cl_hover_species != species || cl_hover_cluster < 0 || cl_hover_cluster == c;
}

static void draw_points(HDC dc, const evo_cluster_result* r, int species, int x0, int y0, int size, bool pca){
    if(r->n == 0) return;
    double lo[2] = {1e30, 1e30}, hi[2] = {-1e30, -1e30};
    if(pca){
        for(int i = 0; i < r->n; i++) for(int d = 0; d < 2; d++){
            double v = r->pc[2 * i + d];
            if(v < lo[d]) lo[d] = v;
            if(v > hi[d]) hi[d] = v;
        }
        // gleicher Massstab auf beiden Achsen, damit Abstaende stimmen
        double span = fmax(hi[0] - lo[0], hi[1] - lo[1]);
        if(span < 1e-9) span = 1.0;
        for(int d = 0; d < 2; d++){ double m = 0.5 * (lo[d] + hi[d]); lo[d] = m - 0.55 * span; hi[d] = m + 0.55 * span; }
    } else {
        lo[0] = lo[1] = 0.0;
        hi[0] = hi[1] = cl_border;
    }
    int pad = 14;
    double s = (size - 2 * pad) / (hi[0] - lo[0]);
    // erst die nicht hervorgehobenen, dann die hervorgehobenen
    for(int pass = 0; pass < 2; pass++){
        for(int i = 0; i < r->n; i++){
            int c = r->k > 0 ? r->label[i] : 0;
            bool hl = highlighted(species, c);
            if((pass == 1) != hl) continue;
            double vx = pca ? r->pc[2 * i] : r->pos[2 * i], vy = pca ? r->pc[2 * i + 1] : r->pos[2 * i + 1];
            int px = x0 + pad + (int)((vx - lo[0]) * s);
            int py = pca ? y0 + size - pad - (int)((vy - lo[1]) * s) : y0 + pad + (int)((vy - lo[1]) * s);
            COLORREF col = hl ? cl_colors[c] : dim(cl_colors[c]);
            fill_rect(dc, px - 2, py - 2, px + 2, py + 2, col);
        }
    }
}

static void draw_species(HDC dc, int species, int y0){
    const evo_cluster_result* r = &cl_res[species];
    wchar_t t[512];
    COLORREF head = species == EVO_HUNTER ? DASH_HUNTER : DASH_PREY;
    if(r->n < 2 || r->k == 0){
        swprintf(t, 512, L"%ls  ·  %d Agenten  ·  zu wenige fuer eine Analyse", species == EVO_HUNTER ? L"Hunter" : L"Preys", r->n);
        put_text(dc, 20, y0, font_bold, head, ALIGN_LEFT, t);
        return;
    }
    int kcalc = 0;
    for(int k = 1; k <= EVO_CL_MAX; k++) if(r->gap[k] == r->gap[k]) kcalc = k;
    bool capped = r->k > 1 && r->k == kcalc;   // die Gap-Kurve steigt bis zum Ende: wohl noch mehr Gruppen
    swprintf(t, 512, L"%ls  ·  %d Agenten  ·  K = %d Cluster%ls  ·  F_ST %.2f  (Merkmale %.2f, Marker %.2f)",
        species == EVO_HUNTER ? L"Hunter" : L"Preys", r->n, r->k, capped ? L" (Obergrenze, vermutlich mehr Familien)" : L"",
        r->fst_all, r->fst_traits, r->fst_markers);
    put_text(dc, 20, y0, font_bold, head, ALIGN_LEFT, t);

    int py = y0 + 26;
    swprintf(t, 512, L"PCA  ·  PC1 %.0f %%  ·  PC2 %.0f %% der Varianz", 100 * r->var_pc[0], 100 * r->var_pc[1]);
    panel(dc, 20, py, CL_PANEL, CL_PANEL, t);
    draw_points(dc, r, species, 20, py + 10, CL_PANEL - 10, true);
    panel(dc, 440, py, CL_PANEL, CL_PANEL, L"Karte: wo die Cluster leben");
    if(cl_quadrants){
        int mid = 440 + 14 + (CL_PANEL - 10 - 28) / 2;
        int midy = py + 10 + 14 + (CL_PANEL - 10 - 28) / 2;
        draw_line(dc, mid, py + 24, mid, py + CL_PANEL - 14, DASH_AXIS);
        draw_line(dc, 454, midy, 440 + CL_PANEL - 14, midy, DASH_AXIS);
    }
    draw_points(dc, r, species, 440, py + 10, CL_PANEL - 10, false);

    // Tabelle
    int x = CL_TABLE_X, y = py;
    put_text(dc, x + 24, y, font_small, DASH_TEXT_DIM, ALIGN_LEFT, L"Cluster");
    int tx = cl_quadrants ? x + 490 : x + 340;   // Spalte "kennzeichnend"
    put_text(dc, x + 190, y, font_small, DASH_TEXT_DIM, ALIGN_RIGHT, L"Anzahl");
    put_text(dc, x + 245, y, font_small, DASH_TEXT_DIM, ALIGN_RIGHT, L"Gen.");
    put_text(dc, x + 310, y, font_small, DASH_TEXT_DIM, ALIGN_RIGHT, L"sexuell");
    if(cl_quadrants) put_text(dc, x + 330, y, font_small, DASH_TEXT_DIM, ALIGN_LEFT, L"Q1 / Q2 / Q3 / Q4");
    put_text(dc, tx, y, font_small, DASH_TEXT_DIM, ALIGN_LEFT, L"kennzeichnend (Mittelwert, Abweichung vom Artmittel)");
    for(int c = 0; c < r->k; c++){
        int ry = y + 20 + c * CL_ROW;
        bool hl = highlighted(species, c);
        COLORREF txt = hl ? DASH_TEXT : DASH_TEXT_DIM;
        if(cl_hover_species == species && cl_hover_cluster == c) fill_rect(dc, x - 4, ry - 3, CL_W - 20, ry + CL_ROW - 5, DASH_BORDER);
        fill_rect(dc, x, ry + 2, x + 14, ry + 16, cl_colors[c]);
        swprintf(t, 512, L"Cluster %d", c + 1);
        put_text(dc, x + 24, ry, font_text, txt, ALIGN_LEFT, t);
        swprintf(t, 512, L"%d (%.0f %%)", r->size[c], 100.0 * r->size[c] / r->n);
        put_text(dc, x + 190, ry, font_text, txt, ALIGN_RIGHT, t);
        swprintf(t, 512, L"%.1f", r->gen[c]);
        put_text(dc, x + 245, ry, font_text, txt, ALIGN_RIGHT, t);
        swprintf(t, 512, L"%.0f %%", 100 * r->sexual[c]);
        put_text(dc, x + 310, ry, font_text, txt, ALIGN_RIGHT, t);
        if(cl_quadrants){
            int s = r->size[c] > 0 ? r->size[c] : 1;
            swprintf(t, 512, L"%2.0f / %2.0f / %2.0f / %2.0f %%", 100.0 * r->quad[c][0] / s, 100.0 * r->quad[c][1] / s,
                100.0 * r->quad[c][2] / s, 100.0 * r->quad[c][3] / s);
            put_text(dc, x + 330, ry, font_text, txt, ALIGN_LEFT, t);
        }
        // die auffaelligsten Merkmale (|z| >= 0.3), so viele wie in die Zeile passen (hoechstens drei)
        wchar_t traits[256] = L"";
        int room = CL_W - 36 - tx;
        bool used[EVO_CL_TRAITS] = {false};
        for(int m = 0; m < 3; m++){
            int b = -1;
            for(int j = 0; j < EVO_CL_TRAITS; j++) if(!used[j] && (b < 0 || fabs(r->trait_z[c][j]) > fabs(r->trait_z[c][b]))) b = j;
            if(b < 0 || fabs(r->trait_z[c][b]) < 0.3) break;
            used[b] = true;
            wchar_t name[40], part[80];
            wide(evo_cl_trait_names[b], name, 40);
            swprintf(part, 80, L"%ls%ls %.3g (%+.1fσ)", m ? L"  ·  " : L"", name, r->trait_mean[c][b], r->trait_z[c][b]);
            wchar_t trial[256];
            swprintf(trial, 256, L"%ls%ls", traits, part);
            if(text_width(dc, font_small, trial) > room) break;
            wcscpy(traits, trial);
        }
        if(traits[0] == 0) wcscpy(traits, L"(nur in den Markern verschieden)");
        put_text(dc, tx, ry, font_small, txt, ALIGN_LEFT, traits);
    }

    // Paarungs-Matrix, UPGMA-Baum, BIC
    int by = y + 20 + EVO_CL_MAX * CL_ROW + 12;
    int bh = py + CL_PANEL - by;
    int mw = 250, tw = 330, bw = CL_W - 20 - CL_TABLE_X - mw - tw - 20;
    panel(dc, x, by, mw, bh, L"Paarung: Anteil akzeptierter Paare");
    {
        int cell = (bh - 44) / (r->k > 0 ? r->k : 1);
        if(cell > 34) cell = 34;
        int mx = x + 30, my = by + 34;
        for(int a = 0; a < r->k; a++){
            fill_rect(dc, mx - 20, my + a * cell + cell / 2 - 5, mx - 10, my + a * cell + cell / 2 + 5, cl_colors[a]);
            fill_rect(dc, mx + a * cell + cell / 2 - 5, my - 14, mx + a * cell + cell / 2 + 5, my - 4, cl_colors[a]);
            for(int b = 0; b < r->k; b++){
                double v = r->accept[a][b];
                COLORREF c = v == v ? blend_color(RGB(60, 30, 40), RGB(80, 200, 120), v) : DASH_GRID;
                fill_rect(dc, mx + b * cell + 1, my + a * cell + 1, mx + (b + 1) * cell - 1, my + (a + 1) * cell - 1, c);
                if(cell >= 26 && v == v){
                    swprintf(t, 512, L"%.0f", 100 * v);
                    put_text(dc, mx + b * cell + cell / 2, my + a * cell + cell / 2 - 7, font_small, DASH_TEXT, ALIGN_CENTER, t);
                }
            }
        }
    }
    panel(dc, x + mw + 10, by, tw, bh, L"UPGMA-Baum der Cluster (Abstand der Zentren)");
    if(r->k > 1){
        // Blaetter in der Reihenfolge des Baums
        int leaf_order[EVO_CL_MAX], nl = 0;
        int stack[2 * EVO_CL_MAX], sp = 0;
        stack[sp++] = r->k + r->k - 2;
        bool tree_ok = true;
        for(int m = 0; m < r->k - 1; m++)
            if(r->merge[m][0] < 0 || r->merge[m][1] < 0 || r->merge[m][0] >= r->k + m || r->merge[m][1] >= r->k + m) tree_ok = false;
        while(tree_ok && sp > 0 && sp < 2 * EVO_CL_MAX - 1 && nl < EVO_CL_MAX){
            int nd = stack[--sp];
            if(nd < 0 || nd > 2 * r->k - 2){ tree_ok = false; break; }
            if(nd < r->k){ leaf_order[nl++] = nd; continue; }
            stack[sp++] = r->merge[nd - r->k][1];
            stack[sp++] = r->merge[nd - r->k][0];
        }
        if(!tree_ok || nl != r->k){
            put_text(dc, x + mw + 20, by + 40, font_small, DASH_TEXT_DIM, ALIGN_LEFT, L"Baum nicht verfuegbar");
            goto tree_done;
        }
        double ny[2 * EVO_CL_MAX], nx[2 * EVO_CL_MAX];
        double hmax = r->merge_h[r->k - 2] > 1e-9 ? r->merge_h[r->k - 2] : 1.0;
        int tx0 = x + mw + 10 + 40, tx1 = x + mw + 10 + tw - 20;
        int ty0 = by + 32, ty1 = by + bh - 12;
        for(int i = 0; i < nl; i++){
            int lf = leaf_order[i];
            ny[lf] = ty0 + (ty1 - ty0) * (i + 0.5) / nl;
            nx[lf] = tx0;
            fill_rect(dc, tx0 - 22, (int)ny[lf] - 5, tx0 - 12, (int)ny[lf] + 5, cl_colors[lf]);
        }
        for(int m = 0; m < r->k - 1; m++){
            int a = r->merge[m][0], b = r->merge[m][1], nd = r->k + m;
            nx[nd] = tx0 + (tx1 - tx0) * r->merge_h[m] / hmax;
            ny[nd] = 0.5 * (ny[a] + ny[b]);
            draw_line(dc, (int)nx[a], (int)ny[a], (int)nx[nd], (int)ny[a], DASH_TEXT_DIM);
            draw_line(dc, (int)nx[b], (int)ny[b], (int)nx[nd], (int)ny[b], DASH_TEXT_DIM);
            draw_line(dc, (int)nx[nd], (int)ny[a], (int)nx[nd], (int)ny[b], DASH_TEXT_DIM);
            swprintf(t, 512, L"%.1f", r->merge_h[m]);
            put_text(dc, (int)nx[nd] + 3, (int)ny[nd] - 7, font_small, DASH_TEXT_DIM, ALIGN_LEFT, t);
        }
    } else {
        put_text(dc, x + mw + 20, by + 40, font_small, DASH_TEXT_DIM, ALIGN_LEFT, L"nur ein Cluster");
    }
tree_done:
    panel(dc, x + mw + tw + 20, by, bw, bh, L"Gap-Statistik je K (gelb = gewaehlt)");
    {
        // Gap(K) mit Fehlerbalken s(K); gewaehlt ist das kleinste K mit Gap(K) >= Gap(K+1) - s(K+1)
        double lo = 1e300, hi = -1e300;
        int kmax = 0;
        for(int k = 1; k <= EVO_CL_MAX; k++) if(r->gap[k] == r->gap[k]){
            kmax = k;
            lo = fmin(lo, r->gap[k] - r->gap_s[k]);
            hi = fmax(hi, r->gap[k] + r->gap_s[k]);
        }
        if(kmax >= 1){
            int gx0 = x + mw + tw + 40, gx1 = x + mw + tw + 20 + bw - 16, gy0 = by + 30, gy1 = by + bh - 26;
            double span = hi - lo > 1e-9 ? hi - lo : 1.0;
            int px = -1, pyy = -1;
            for(int k = 1; k <= kmax; k++){
                int cx = kmax > 1 ? gx0 + (gx1 - gx0) * (k - 1) / (kmax - 1) : (gx0 + gx1) / 2;
                int cy = gy1 - (int)((gy1 - gy0) * (r->gap[k] - lo) / span);
                int e0 = gy1 - (int)((gy1 - gy0) * (r->gap[k] + r->gap_s[k] - lo) / span);
                int e1 = gy1 - (int)((gy1 - gy0) * (r->gap[k] - r->gap_s[k] - lo) / span);
                draw_line(dc, cx, e0, cx, e1, DASH_AXIS);
                if(px >= 0) draw_line(dc, px, pyy, cx, cy, DASH_TEXT_DIM);
                fill_rect(dc, cx - 3, cy - 3, cx + 4, cy + 4, k == r->k ? DASH_RECORD : DASH_TEXT_DIM);
                swprintf(t, 512, L"%d", k);
                put_text(dc, cx, gy1 + 6, font_small, k == r->k ? DASH_RECORD : DASH_TEXT_DIM, ALIGN_CENTER, t);
                px = cx; pyy = cy;
            }
        }
    }
}

static void paint(HDC hdc, int W, int H){
    HDC dc = CreateCompatibleDC(hdc);
    HBITMAP bmp = CreateCompatibleBitmap(hdc, W, H);
    HGDIOBJ old = SelectObject(dc, bmp);
    fill_rect(dc, 0, 0, W, H, DASH_BACKGROUND);
    SetBkMode(dc, TRANSPARENT);
    wchar_t t[512];
    swprintf(t, 512, L"Genetische Cluster  ·  Step %lld  ·  Merkmale = Gene + Netz-Form, Marker = geerbte Gewichte (Zufallsprojektion)"
        L"  ·  PCA, dann k-means mit K nach der Gap-Statistik  ·  Rechtsklick auf Clusterzeile: Verteilungen, auf leere Flaeche: Abstammung", cl_step);
    put_text(dc, 20, 12, font_small, DASH_TEXT_DIM, ALIGN_LEFT, t);
    draw_species(dc, EVO_PREY, CL_TOP);
    draw_species(dc, EVO_HUNTER, CL_TOP + CL_BLOCK);
    BitBlt(hdc, 0, 0, W, H, dc, 0, 0, SRCCOPY);
    SelectObject(dc, old);
    DeleteObject(bmp);
    DeleteDC(dc);
}

static void hover_at(int mx, int my){
    int hs = -1, hc = -1;
    for(int s = 0; s < 2; s++){
        int species = s == 0 ? EVO_PREY : EVO_HUNTER;
        int y = CL_TOP + s * CL_BLOCK + 26 + 20;
        for(int c = 0; c < cl_res[species].k; c++){
            int ry = y + c * CL_ROW;
            if(mx >= CL_TABLE_X - 4 && my >= ry - 3 && my < ry + CL_ROW - 5){ hs = species; hc = c; }
        }
    }
    if(hs != cl_hover_species || hc != cl_hover_cluster){
        cl_hover_species = hs;
        cl_hover_cluster = hc;
        InvalidateRect(cl_window, NULL, FALSE);
    }
}

static LRESULT CALLBACK cluster_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam){
    if(msg == WM_ERASEBKGND) return 1;
    if(msg == WM_PAINT){
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);
        RECT rc;
        GetClientRect(hwnd, &rc);
        paint(hdc, rc.right, rc.bottom);
        EndPaint(hwnd, &ps);
        return 0;
    }
    if(msg == WM_MOUSEMOVE){
        hover_at((short)LOWORD(lparam), (short)HIWORD(lparam));
        return 0;
    }
    if(msg == WM_RBUTTONUP){
        int x = (short)LOWORD(lparam), y = (short)HIWORD(lparam);
        hover_at(x, y);
        int species = cl_hover_species, cluster = cl_hover_cluster;
        HMENU menu = CreatePopupMenu();
        if(!menu) return 0;
        if(species < 0 || cluster < 0){
            AppendMenuW(menu, MF_STRING, 2, L"Show lineage");
            POINT lp = {x, y};
            ClientToScreen(hwnd, &lp);
            int pick = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON, lp.x, lp.y, 0, hwnd, NULL);
            DestroyMenu(menu);
            if(pick == 2) view_lineage_open(cl_owner);
            return 0;
        }
        bool available = view_evo_is_paused() && app.evo && app.evo->step == cl_step;
        AppendMenuW(menu, MF_STRING | (available ? MF_ENABLED : MF_GRAYED), 1, L"Show genetic distributions");
        POINT pt = {x, y};
        ClientToScreen(hwnd, &pt);
        int choice = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, NULL);
        DestroyMenu(menu);
        if(choice == 1 && view_evo_is_paused() && app.evo && app.evo->step == cl_step){
            app_prepare_evo_view();
            view_distribution_open(app.evo, &cl_res[species], cluster, hwnd);
        }
        return 0;
    }
    if(msg == WM_KEYDOWN){
        if(wparam == VK_ESCAPE){ DestroyWindow(hwnd); return 0; }
        if(cl_owner) SendMessageW(cl_owner, msg, wparam, lparam);   // Leertaste usw. gelten fuer die Welt
        return 0;
    }
    if(msg == WM_DESTROY){
        cl_window = NULL;
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

bool view_cluster_latest(int species, long long step, int* k, double* fst){
    if(species < 0 || species > 1 || cl_step != step || cl_res[species].n == 0) return false;
    *k = cl_res[species].k;
    *fst = cl_res[species].fst_all;
    return true;
}

void view_cluster_show(const evo_world* w, HWND owner){
    if(owner != NULL) cl_owner = owner;
    evo_cluster_compute(w, EVO_PREY, &cl_res[EVO_PREY]);
    evo_cluster_compute(w, EVO_HUNTER, &cl_res[EVO_HUNTER]);
    cl_border = w->cfg.border_length;
    cl_quadrants = w->cfg.evo_quadrants || w->is_composite;
    cl_step = w->step;
    cl_hover_species = cl_hover_cluster = -1;
    if(cl_window == NULL){
        static bool registered = false;
        if(!registered) registered = register_window_class(L"HunterPreyCluster", cluster_proc);
        if(!registered) return;
        init_fonts();
        cl_window = CreateWindowExW(0, L"HunterPreyCluster", L"Genetische Cluster", WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT, CW_USEDEFAULT, CL_W, CL_H, NULL, NULL, GetModuleHandleW(NULL), NULL);
        if(cl_window == NULL) return;
        ShowWindow(cl_window, SW_SHOWNOACTIVATE);   // Fokus bleibt beim Weltfenster (Leertaste = weiter)
    }
    InvalidateRect(cl_window, NULL, FALSE);
}
