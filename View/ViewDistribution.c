#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include "../Model/Evolution.h"
#include "../Model/EvoCluster.h"
#include "View.h"

#define DIST_BINS 16
#define DIST_ROW 19
#define DIST_HEADER 76

typedef struct dist_trait{
    double min, max, mean;
    int bins[DIST_BINS];
    int bins_n, count;
    bool categorical;
} dist_trait;

typedef struct dist_species{
    int count, selected, scroll;
    dist_trait traits[EVO_GENETICS_TRAITS];
    int trait_n;
    HWND combo;
} dist_species;

typedef struct dist_window{
    dist_species species[2];
    bool shown[2];
    int cluster;
    long long step;
} dist_window;

static bool snapshot(dist_window* d, const evo_world* w, const evo_cluster_result* cluster, int selected){
    d->step = w->step;
    d->cluster = selected;
    for(int s = 0; s < 2; s++){
        if(cluster && s != cluster->species) continue;
        evo_genetics_snapshot* snap = NULL;
        evo_genetics_status status = evo_genetics_snapshot_create(w, s, cluster, selected, &snap);
        if(status != EVO_GENETICS_OK) return false;
        d->shown[s] = true;
        d->species[s].count = snap->count;
        d->species[s].trait_n = snap->trait_count;
        for(int g = 0; g < snap->trait_count; g++){
            dist_trait* dest = &d->species[s].traits[g];
            dest->min = snap->trait[g].min;
            dest->max = snap->trait[g].max;
            dest->mean = snap->trait[g].mean;
            dest->count = snap->trait[g].count;
            dest->bins_n = snap->trait[g].bins < DIST_BINS ? snap->trait[g].bins : DIST_BINS;
            dest->categorical = snap->trait[g].kind == EVO_GENETICS_BOOLEAN;
            for(int b = 0; b < dest->bins_n && b < DIST_BINS; b++) dest->bins[b] = snap->trait[g].bin[b].count;
            if(dest->categorical){ dest->min = 0.0; dest->max = 1.0; }
        }
        evo_genetics_snapshot_free(snap);
    }
    return d->shown[0] || d->shown[1];
}

static const COLORREF colors[EVO_CL_MAX] = {
    RGB(76, 201, 240), RGB(247, 37, 133), RGB(255, 209, 102), RGB(6, 214, 160),
    RGB(179, 136, 255), RGB(255, 159, 28), RGB(229, 229, 229), RGB(138, 201, 38)};

static void rect(HDC dc, int l, int t, int r, int b, COLORREF color){
    RECT rc = {l, t, r, b};
    HBRUSH brush = CreateSolidBrush(color);
    FillRect(dc, &rc, brush);
    DeleteObject(brush);
}

static void name_wide(int gene, wchar_t* text, size_t n){
    const char* name = evo_genetics_trait_name(gene);
    size_t i = 0;
    while(name[i] && i + 1 < n){ text[i] = (unsigned char)name[i]; i++; }
    text[i] = 0;
}

static int shown_count(const dist_window* d){ return (d->shown[0] ? 1 : 0) + (d->shown[1] ? 1 : 0); }
static int species_at(const dist_window* d, int y, int height){
    if(shown_count(d) == 1) return d->shown[EVO_PREY] ? EVO_PREY : EVO_HUNTER;
    return y < DIST_HEADER + (height - DIST_HEADER) / 2 ? EVO_PREY : EVO_HUNTER;
}
static void block_rect(const dist_window* d, int species, int width, int height, RECT* r){
    int count = shown_count(d), h = (height - DIST_HEADER - 8) / count;
    int index = count == 2 && species == EVO_HUNTER ? 1 : 0;
    *r = (RECT){10, DIST_HEADER + index * h, width - 10, DIST_HEADER + (index + 1) * h - 8};
}

static int visible_rows(const RECT* r){
    int n = (r->bottom - (r->top + 68) - 8) / DIST_ROW;
    return n > 0 ? n : 1;
}

static void clamp_scroll(dist_species* s, int visible){
    int max = s->trait_n - visible;
    if(max < 0) max = 0;
    if(s->scroll < 0) s->scroll = 0;
    if(s->scroll > max) s->scroll = max;
}

static void layout(HWND hwnd, dist_window* d){
    RECT client;
    GetClientRect(hwnd, &client);
    for(int s = 0; s < 2; s++) if(d->shown[s] && d->species[s].combo){
        RECT r;
        block_rect(d, s, client.right, client.bottom, &r);
        int width = r.right - r.left, left_width = width * 45 / 100;
        int x = r.left + left_width + 14;
        int w = width * 26 / 100 - 22;
        if(w < 100) w = 100;
        SetWindowPos(d->species[s].combo, NULL, x, r.top + 34, w, 320, SWP_NOZORDER | SWP_NOACTIVATE);
        clamp_scroll(&d->species[s], visible_rows(&r));
    }
}

static void draw_block(HDC dc, dist_window* d, int species, const RECT* r){
    dist_species* ds = &d->species[species];
    int width = r->right - r->left;
    int left_w = width * 45 / 100, mid_w = width * 26 / 100;
    int x0 = r->left, x1 = x0 + left_w, x2 = x1 + mid_w, x3 = r->right;
    int rows_top = r->top + 68, rows_bottom = r->bottom - 8;
    fill_round_rect(dc, x0, r->top, x3, r->bottom, 6, DASH_PANEL, DASH_BORDER);
    wchar_t text[256];
    swprintf(text, 256, L"%ls  ·  n = %d%ls", species == EVO_PREY ? L"Preys" : L"Hunter", ds->count,
             d->cluster >= 0 ? L"  ·  Cluster" : L"");
    put_text(dc, x0 + 10, r->top + 7, font_bold, species == EVO_PREY ? DASH_PREY : DASH_HUNTER, ALIGN_LEFT, text);
    put_text(dc, x0 + 10, r->top + 39, font_small, DASH_TEXT_DIM, ALIGN_LEFT, L"Alle Gene: Zeile anklicken / Mausrad");
    put_text(dc, x2 + 10, r->top + 39, font_small, DASH_TEXT_DIM, ALIGN_LEFT, L"Durchschnittliches Genom");
    if(!ds->count){
        put_text(dc, x0 + 12, rows_top + 8, font_text, DASH_TEXT_DIM, ALIGN_LEFT, L"Keine lebenden Agenten");
        return;
    }

    int saved = SaveDC(dc);
    IntersectClipRect(dc, x0 + 2, rows_top, x1 - 4, rows_bottom);
    int label_width = left_w * 36 / 100;
    if(label_width < 115) label_width = 115;
    int grid_x = x0 + label_width, grid_w = x1 - grid_x - 8;
    for(int g = ds->scroll; g < ds->trait_n; g++){
        int y = rows_top + (g - ds->scroll) * DIST_ROW;
        if(y >= rows_bottom) break;
        if(g == ds->selected) rect(dc, x0 + 4, y, x1 - 5, y + DIST_ROW - 1, DASH_BORDER);
        name_wide(g, text, 256);
        put_text(dc, x0 + 10, y + 1, font_small, DASH_TEXT, ALIGN_LEFT, text);
        const dist_trait* t = &ds->traits[g];
        int max = 0;
        for(int b = 0; b < t->bins_n; b++) if(t->bins[b] > max) max = t->bins[b];
        for(int b = 0; b < t->bins_n; b++){
            int l = grid_x + b * grid_w / t->bins_n;
            int rr = grid_x + (b + 1) * grid_w / t->bins_n - 1;
            double intensity = max ? sqrt((double)t->bins[b] / max) : 0.0;
            rect(dc, l, y + 3, rr, y + DIST_ROW - 3, blend_color(DASH_GRID, colors[g % EVO_CL_MAX], intensity));
        }
    }
    RestoreDC(dc, saved);

    const dist_trait* selected = &ds->traits[ds->selected];
    int left = x1 + 20, right = x2 - 16;
    int top = rows_top + 22, bottom = r->bottom - 52;
    if(bottom < top + 20) bottom = top + 20;
    int highest = 0;
    for(int b = 0; b < selected->bins_n; b++) if(selected->bins[b] > highest) highest = selected->bins[b];
    swprintf(text, 256, L"Anteil je Klasse  ·  Maximum %.1f %%", selected->count ? 100.0 * highest / selected->count : 0.0);
    put_text(dc, left, rows_top, font_small, DASH_TEXT_DIM, ALIGN_LEFT, text);
    draw_line(dc, left, bottom, right, bottom, DASH_AXIS);
    for(int b = 0; b < selected->bins_n; b++){
        int l = left + b * (right - left) / selected->bins_n;
        int rr = left + (b + 1) * (right - left) / selected->bins_n - 1;
        int bar_h = highest ? (int)((double)selected->bins[b] * (bottom - top) / highest) : 0;
        if(bar_h) rect(dc, l, bottom - bar_h, rr, bottom, colors[ds->selected % EVO_CL_MAX]);
    }
    if(selected->count) swprintf(text, 256, L"%.4g", selected->min);
    else wcscpy(text, L"-");
    put_text(dc, left, bottom + 5, font_small, DASH_TEXT_DIM, ALIGN_LEFT, text);
    if(selected->count) swprintf(text, 256, L"%.4g", selected->max);
    else wcscpy(text, L"-");
    put_text(dc, right, bottom + 5, font_small, DASH_TEXT_DIM, ALIGN_RIGHT, text);
    const wchar_t* caption = L"Originalwerte (min .. max)";
    if(ds->selected == 7) caption = L"0 = asexuell  ·  1 = sexuell";
    else if(ds->selected == 30) caption = L"0 = Flaeche  ·  1 = Einzelzelle";
    else if(ds->selected >= EVO_CL_TRAITS) caption = L"Rate = Faktor auf die Mutationsstaerke (1 = unveraendert)";
    put_text(dc, left, bottom + 23, font_small, DASH_TEXT_DIM, ALIGN_LEFT, caption);

    saved = SaveDC(dc);
    IntersectClipRect(dc, x2 + 4, rows_top, x3 - 4, rows_bottom);
    for(int g = ds->scroll; g < ds->trait_n; g++){
        int y = rows_top + (g - ds->scroll) * DIST_ROW;
        if(y >= rows_bottom) break;
        wchar_t name[80], value[100];
        name_wide(g, name, 80);
        if(!ds->traits[g].count) wcscpy(value, L"-");
        else if(ds->traits[g].categorical)
            swprintf(value, 100, L"%.1f %% %ls", 100.0 * ds->traits[g].mean, g == 7 ? L"sexuell" : L"Einzelzelle");
        else swprintf(value, 100, L"%.5g", ds->traits[g].mean);
        if(g == ds->selected) rect(dc, x2 + 5, y, x3 - 5, y + DIST_ROW - 1, DASH_BORDER);
        put_text(dc, x2 + 10, y + 1, font_small, DASH_TEXT, ALIGN_LEFT, name);
        put_text(dc, x3 - 10, y + 1, font_small, DASH_TEXT, ALIGN_RIGHT, value);
    }
    RestoreDC(dc, saved);
}

static void paint(HWND hwnd, dist_window* d, HDC hdc){
    RECT client;
    GetClientRect(hwnd, &client);
    int w = client.right, h = client.bottom;
    if(w <= 0 || h <= 0) return;
    HDC dc = CreateCompatibleDC(hdc);
    HBITMAP bmp = CreateCompatibleBitmap(hdc, w, h);
    HGDIOBJ old = SelectObject(dc, bmp);
    rect(dc, 0, 0, w, h, DASH_BACKGROUND);
    SetBkMode(dc, TRANSPARENT);
    wchar_t title[128];
    if(d->cluster >= 0) swprintf(title, 128, L"Genetic Distribution  ·  Cluster %d  ·  Step %lld", d->cluster + 1, d->step);
    else swprintf(title, 128, L"Genetic Distribution  ·  Step %lld", d->step);
    put_text(dc, 16, 8, font_bold, DASH_TEXT, ALIGN_LEFT, title);
    put_text(dc, 16, 32, font_small, DASH_TEXT_DIM, ALIGN_LEFT,
             L"Momentaufnahme  ·  Zeilen: eigener min..max-Bereich, Farbe relativ zur haeufigsten Klasse  ·  Mausrad scrollt");
    for(int s = 0; s < 2; s++) if(d->shown[s]){
        RECT r;
        block_rect(d, s, w, h, &r);
        draw_block(dc, d, s, &r);
    }
    BitBlt(hdc, 0, 0, w, h, dc, 0, 0, SRCCOPY);
    SelectObject(dc, old);
    DeleteObject(bmp);
    DeleteDC(dc);
}

static LRESULT CALLBACK dist_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp){
    dist_window* d = (dist_window*)GetWindowLongPtrW(hwnd, GWLP_USERDATA);
    if(msg == WM_GETMINMAXINFO){
        MINMAXINFO* m = (MINMAXINFO*)lp;
        m->ptMinTrackSize.x = 1000;
        m->ptMinTrackSize.y = 600;
        return 0;
    }
    if(msg == WM_ERASEBKGND) return 1;
    if(msg == WM_PAINT){
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(hwnd, &ps);
        if(d) paint(hwnd, d, dc);
        EndPaint(hwnd, &ps);
        return 0;
    }
    if(msg == WM_SIZE && d){ layout(hwnd, d); InvalidateRect(hwnd, NULL, FALSE); return 0; }
    if(msg == WM_COMMAND && d && HIWORD(wp) == CBN_SELCHANGE){
        int s = LOWORD(wp) - 300;
        if(s >= 0 && s < 2 && d->shown[s]){
            int gene = (int)SendMessageW(d->species[s].combo, CB_GETCURSEL, 0, 0);
            if(gene >= 0 && gene < d->species[s].trait_n){
                d->species[s].selected = gene;
                d->species[s].scroll = gene;
                layout(hwnd, d);
                InvalidateRect(hwnd, NULL, FALSE);
            }
        }
        return 0;
    }
    if(msg == WM_MOUSEWHEEL && d){
        POINT pt = {(short)LOWORD(lp), (short)HIWORD(lp)};
        ScreenToClient(hwnd, &pt);
        RECT client, r;
        GetClientRect(hwnd, &client);
        int s = species_at(d, pt.y, client.bottom);
        block_rect(d, s, client.right, client.bottom, &r);
        d->species[s].scroll -= (short)HIWORD(wp) / WHEEL_DELTA * 3;
        clamp_scroll(&d->species[s], visible_rows(&r));
        InvalidateRect(hwnd, NULL, FALSE);
        return 0;
    }
    if(msg == WM_LBUTTONDOWN && d){
        int x = (short)LOWORD(lp), y = (short)HIWORD(lp);
        RECT client, r;
        GetClientRect(hwnd, &client);
        int s = species_at(d, y, client.bottom);
        block_rect(d, s, client.right, client.bottom, &r);
        int gene = d->species[s].scroll + (y - r.top - 68) / DIST_ROW;
        if(y >= r.top + 68 && y < r.bottom && x >= r.left && x < r.left + (r.right - r.left) * 45 / 100
           && gene >= 0 && gene < d->species[s].trait_n){
            d->species[s].selected = gene;
            SendMessageW(d->species[s].combo, CB_SETCURSEL, gene, 0);
            InvalidateRect(hwnd, NULL, FALSE);
        }
        return 0;
    }
    if(msg == WM_KEYDOWN && wp == VK_ESCAPE){ DestroyWindow(hwnd); return 0; }
    if(msg == WM_NCDESTROY){ SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0); free(d); }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

void view_distribution_open(const evo_world* w, const evo_cluster_result* cluster, int selected, HWND owner){
    if(!w) return;
    init_fonts();
    if(!register_window_class(L"HunterPreyDistribution", dist_proc)){
        MessageBoxW(owner, L"Das Verteilungsfenster konnte nicht registriert werden.", L"Genetic Distribution", MB_OK | MB_ICONERROR);
        return;
    }
    dist_window* d = calloc(1, sizeof(*d));
    if(!d || !snapshot(d, w, cluster, selected)){
        free(d);
        MessageBoxW(owner, L"Die Verteilungen konnten nicht erstellt werden.", L"Genetic Distribution", MB_OK | MB_ICONERROR);
        return;
    }
    HWND hwnd = CreateWindowExW(0, L"HunterPreyDistribution", L"Genetic Distribution",
        WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT, CW_USEDEFAULT, 1500, 1000,
        NULL, NULL, GetModuleHandleW(NULL), NULL);
    if(!hwnd){
        free(d);
        MessageBoxW(owner, L"Das Verteilungsfenster konnte nicht geoeffnet werden.", L"Genetic Distribution", MB_OK | MB_ICONERROR);
        return;
    }
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, (LONG_PTR)d);
    for(int s = 0; s < 2; s++) if(d->shown[s]){
        HWND combo = CreateWindowExW(0, L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | WS_VSCROLL | CBS_DROPDOWNLIST | WS_TABSTOP,
            0, 0, 100, 320, hwnd, (HMENU)(INT_PTR)(300 + s), GetModuleHandleW(NULL), NULL);
        if(!combo){
            MessageBoxW(owner, L"Die Genauswahl konnte nicht erstellt werden.", L"Genetic Distribution", MB_OK | MB_ICONERROR);
            DestroyWindow(hwnd);
            return;
        }
        d->species[s].combo = combo;
        SendMessageW(combo, WM_SETFONT, (WPARAM)font_text, TRUE);
        for(int g = 0; g < d->species[s].trait_n; g++){
            wchar_t name[80];
            name_wide(g, name, 80);
            SendMessageW(combo, CB_ADDSTRING, 0, (LPARAM)name);
        }
        SendMessageW(combo, CB_SETCURSEL, 0, 0);
    }
    layout(hwnd, d);
    ShowWindow(hwnd, SW_SHOWNORMAL);
}
