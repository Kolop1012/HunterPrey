#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include "../Model/Config.h"
#include "../Model/Evolution.h"
#include "View.h"
#include "../Control/App.h"
#include "../Model/EvoLineage.h"

// Fenster des Evolutions-Modus: links die Welt (Gras als Bild, Agenten als Kreise), rechts Kennzahlen und
// die Populationen im Verlauf. Tempo per Schieberegler (logarithmisch 10..100 000 Steps/s, ganz rechts = maximal)
// oder Tasten (Pfeil hoch/runter, Ende = maximal), Leertaste = Pause, V = Rendering an/aus (App). Die View liest
// die Welt nur.

static HWND evo_window = NULL;
static double evo_speed = 0.0;       // Steps pro Sekunde, 0 = so schnell wie moeglich
static bool evo_paused = false;
bool view_evo_is_paused(void){ return evo_paused && app.render_running && app.evo != NULL; }
static bool evo_dirty = true;
void view_evo_redraw(void){ evo_dirty = true; }
static unsigned* grass_pixels = NULL;
static int grass_pixels_n = 0;
static int grass_failed_n = 0;
static arena_resize evo_arena = ARENA_RESIZE_INIT;
static int evo_panel_scroll = 0;
static int evo_panel_bottom = 0;
static void rs_release(void);

#define EVO_PANEL_WIDTH 780
#define EVO_PANEL_X (WINDOW_PADDING + evo_arena.size + 40)
#define EVO_RADIUS_SCALE 1.1

// Ausschnitt: zoom 1 = ganze Welt; Mausrad zoomt um den Mauszeiger, Ziehen verschiebt, Pos1 = ganze Welt.
// Alles wird massstabsgetreu gezeichnet (Koerper, Gras, Abstaende im selben Verhaeltnis wie in der Simulation).
static double view_zoom = 1.0;
static double view_cx = -1.0, view_cy = -1.0;   // Mitte des Ausschnitts in Weltkoordinaten (-1 = noch nicht gesetzt)
static double view_world = 1000.0;              // Kantenlaenge der Welt (fuer die Eingabe)
static bool view_drag = false;
static bool view_press = false;                 // linke Taste in der Welt gedrueckt (Klick oder Ziehen)
static const evo_world* evo_cur = NULL;         // Welt des laufenden Frames (fuer den Klick auf einen Agenten)
static int view_drag_x, view_drag_y;
static double view_drag_cx, view_drag_cy;

static double view_span(void){ return view_world / view_zoom; }
static double view_scale(void){ return (double)evo_arena.size / view_span(); }
static void view_clamp(void){
    double half = 0.5 * view_span();
    if(view_cx < half) view_cx = half;
    if(view_cy < half) view_cy = half;
    if(view_cx > view_world - half) view_cx = view_world - half;
    if(view_cy > view_world - half) view_cy = view_world - half;
}
static double view_x0(void){ return view_cx - 0.5 * view_span(); }
static double view_y0(void){ return view_cy - 0.5 * view_span(); }
static bool in_arena(int x, int y){
    return x >= WINDOW_PADDING && x < WINDOW_PADDING + evo_arena.size && y >= WINDOW_PADDING && y < WINDOW_PADDING + evo_arena.size;
}
static int evo_pick(const evo_world* w, int mx, int my){
    double s = view_scale();
    double wx = view_x0() + (mx - WINDOW_PADDING) / s, wy = view_y0() + (my - WINDOW_PADDING) / s;
    int best = -1;
    double bd = 1e30;
    for(int i = 0; i < w->count; i++){
        const evo_agent* a = &w->agents[i];
        if(!a->alive) continue;
        double dx = a->pos[0] - wx, dy = a->pos[1] - wy;
        double d = sqrt(dx * dx + dy * dy) * s;
        double reach = evo_radius(w, a) * s * EVO_RADIUS_SCALE + 8.0;
        if(d <= reach && d < bd){ bd = d; best = i; }
    }
    return best;
}
#define EVO_FRAME_RATE 30.0

// Tempo-Schieberegler
#define EVO_SLIDER_X0 (EVO_PANEL_X + 10)
#define EVO_SLIDER_X1 (EVO_PANEL_X + 520)
#define EVO_SLIDER_Y  (WINDOW_PADDING + 128)
#define EVO_SPEED_LOG_MIN 1.0    // 10 Steps/s
#define EVO_SPEED_LOG_MAX 5.0    // 100 000 Steps/s
#define EVO_SLIDER_MAX_ZONE 0.94 // rechts davon: so schnell wie moeglich
static bool evo_slider_drag = false;

static int evo_slider_x(void){
    double t = evo_speed <= 0.0 ? 1.0 : (log10(evo_speed) - EVO_SPEED_LOG_MIN) / (EVO_SPEED_LOG_MAX - EVO_SPEED_LOG_MIN) * EVO_SLIDER_MAX_ZONE;
    t = t < 0 ? 0 : (t > 1 ? 1 : t);
    return EVO_SLIDER_X0 + (int)(t * (EVO_SLIDER_X1 - EVO_SLIDER_X0));
}

static void evo_slider_set(int x){
    double t = (double)(x - EVO_SLIDER_X0) / (double)(EVO_SLIDER_X1 - EVO_SLIDER_X0);
    t = t < 0 ? 0 : (t > 1 ? 1 : t);
    if(t >= EVO_SLIDER_MAX_ZONE) evo_speed = 0.0;
    else evo_speed = pow(10.0, EVO_SPEED_LOG_MIN + t / EVO_SLIDER_MAX_ZONE * (EVO_SPEED_LOG_MAX - EVO_SPEED_LOG_MIN));
    evo_dirty = true;
}

static bool evo_slider_hit(int x, int y){
    y += evo_panel_scroll;
    return x >= EVO_SLIDER_X0 - 12 && x <= EVO_SLIDER_X1 + 12 && y >= EVO_SLIDER_Y - 16 && y <= EVO_SLIDER_Y + 16;
}

static int evo_panel_scroll_max(HWND hwnd){
    RECT r;
    GetClientRect(hwnd, &r);
    int max = evo_panel_bottom - r.bottom + 12;
    return max > 0 ? max : 0;
}

static void draw_slider(HDC dc){
    HPEN track = CreatePen(PS_SOLID, 3, RGB(90, 110, 90));
    HGDIOBJ op = SelectObject(dc, track);
    MoveToEx(dc, EVO_SLIDER_X0, EVO_SLIDER_Y, NULL);
    LineTo(dc, EVO_SLIDER_X1, EVO_SLIDER_Y);
    static const struct { double v; const wchar_t* label; } ticks[] = {{10, L"10"}, {100, L"100"}, {1000, L"1k"}, {10000, L"10k"}, {100000, L"100k"}};
    for(int k = 0; k < 5; k++){
        double t = (log10(ticks[k].v) - EVO_SPEED_LOG_MIN) / (EVO_SPEED_LOG_MAX - EVO_SPEED_LOG_MIN) * EVO_SLIDER_MAX_ZONE;
        int x = EVO_SLIDER_X0 + (int)(t * (EVO_SLIDER_X1 - EVO_SLIDER_X0));
        MoveToEx(dc, x, EVO_SLIDER_Y - 6, NULL);
        LineTo(dc, x, EVO_SLIDER_Y + 6);
        put_text(dc, x, EVO_SLIDER_Y + 10, font_small, RGB(90, 90, 90), ALIGN_CENTER, ticks[k].label);
    }
    put_text(dc, EVO_SLIDER_X1, EVO_SLIDER_Y + 10, font_small, RGB(90, 90, 90), ALIGN_CENTER, L"max");
    SelectObject(dc, op);
    DeleteObject(track);
    HBRUSH knob = CreateSolidBrush(RGB(40, 140, 60));
    HGDIOBJ ob = SelectObject(dc, knob);
    int kx = evo_slider_x();
    Ellipse(dc, kx - 9, EVO_SLIDER_Y - 9, kx + 10, EVO_SLIDER_Y + 10);
    SelectObject(dc, ob);
    DeleteObject(knob);
}

static LRESULT CALLBACK evo_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam){
    if(msg == WM_CLOSE){
        app.render_running = false;
        ShowWindow(hwnd, SW_HIDE);
        printf("  Fenster geschlossen, die Evolution laeuft ohne Anzeige weiter (Konsole: Strg+C beendet)\n");
        return 0;
    }
    if(msg == WM_DESTROY){
        rs_release();
        if(evo_window == hwnd) evo_window = NULL;
        return 0;
    }
    if(msg == WM_ERASEBKGND) return 1;
    if(msg == WM_GETMINMAXINFO){
        arena_resize_min_track(hwnd, (MINMAXINFO*)lparam, EVO_PANEL_WIDTH);
        return 0;
    }
    if(msg == WM_SIZE){
        if(wparam != SIZE_MINIMIZED){
            RECT r;
            GetClientRect(hwnd, &r);
            arena_resize_fit(&evo_arena, r.right, r.bottom, EVO_PANEL_WIDTH);
            int max = evo_panel_scroll_max(hwnd);
            if(evo_panel_scroll > max) evo_panel_scroll = max;
            evo_dirty = true;
        }
        return 0;
    }
    if(msg == WM_SETCURSOR && LOWORD(lparam) == HTCLIENT){
        POINT p;
        GetCursorPos(&p);
        ScreenToClient(hwnd, &p);
        if(evo_arena.dragging || arena_resize_hit(&evo_arena, p.x, p.y)){
            SetCursor(LoadCursorW(NULL, (LPCWSTR)IDC_SIZENWSE));
            return TRUE;
        }
    }
    if(msg == WM_PAINT){
        PAINTSTRUCT ps;
        BeginPaint(hwnd, &ps);
        EndPaint(hwnd, &ps);
        evo_dirty = true;
        return 0;
    }
    if(msg == WM_LBUTTONDOWN){
        int mx = (short)LOWORD(lparam), my = (short)HIWORD(lparam);
        if(arena_resize_begin(&evo_arena, mx, my)){
            SetCapture(hwnd);
        } else if(evo_slider_hit(mx, my)){
            evo_slider_drag = true;
            SetCapture(hwnd);
            evo_slider_set(mx);
        } else if(in_arena(mx, my)){
            view_press = true;
            view_drag = false;
            view_drag_x = mx; view_drag_y = my;
            view_drag_cx = view_cx; view_drag_cy = view_cy;
            SetCapture(hwnd);
        }
        return 0;
    }
    if(msg == WM_MOUSEMOVE && evo_arena.dragging){
        RECT r;
        GetClientRect(hwnd, &r);
        arena_resize_move(&evo_arena, (short)LOWORD(lparam), (short)HIWORD(lparam), r.right, r.bottom, EVO_PANEL_WIDTH);
        evo_dirty = true;
        return 0;
    }
    if(msg == WM_LBUTTONUP && evo_arena.dragging){
        evo_arena.dragging = false;
        ReleaseCapture();
        return 0;
    }
    if(msg == WM_MOUSEMOVE && view_press){
        int mx = (short)LOWORD(lparam), my = (short)HIWORD(lparam);
        // erst ab 4 px Bewegung ist es Ziehen (sonst Klick); Ziehen nur, wenn hineingezoomt
        if(!view_drag && view_zoom > 1.0 && abs(mx - view_drag_x) + abs(my - view_drag_y) > 4) view_drag = true;
        if(!view_drag) return 0;
        double s = view_scale();
        view_cx = view_drag_cx - ((short)LOWORD(lparam) - view_drag_x) / s;
        view_cy = view_drag_cy - ((short)HIWORD(lparam) - view_drag_y) / s;
        view_clamp();
        evo_dirty = true;
        return 0;
    }
    if(msg == WM_LBUTTONUP && view_press){
        int mx = (short)LOWORD(lparam), my = (short)HIWORD(lparam);
        bool click = !view_drag;
        view_press = false;
        view_drag = false;
        ReleaseCapture();
        // Pause + Klick: naechsten lebenden Agenten unter dem Mauszeiger suchen und sein Gehirn zeigen
        if(click && in_arena(mx, my) && evo_paused && evo_cur != NULL){
            app_prepare_evo_view();
            const evo_world* w = evo_cur;
            int best = evo_pick(w, mx, my);
            if(best >= 0){
                view_brain_open(w, best);
                evo_dirty = true;
            }
        }
        return 0;
    }
    if(msg == WM_MOUSEWHEEL){
        POINT pt = {(short)LOWORD(lparam), (short)HIWORD(lparam)};
        ScreenToClient(hwnd, &pt);
        if(!in_arena(pt.x, pt.y)){
            if(pt.x >= EVO_PANEL_X - 8){
                int max = evo_panel_scroll_max(hwnd);
                evo_panel_scroll -= GET_WHEEL_DELTA_WPARAM(wparam) / WHEEL_DELTA * 60;
                if(evo_panel_scroll < 0) evo_panel_scroll = 0;
                if(evo_panel_scroll > max) evo_panel_scroll = max;
                evo_dirty = true;
            }
            return 0;
        }
        // Weltpunkt unter dem Mauszeiger bleibt beim Zoomen an seiner Stelle
        double s = view_scale();
        double wx = view_x0() + (pt.x - WINDOW_PADDING) / s, wy = view_y0() + (pt.y - WINDOW_PADDING) / s;
        int notches = GET_WHEEL_DELTA_WPARAM(wparam) / WHEEL_DELTA;
        double z = view_zoom * pow(1.25, notches);
        view_zoom = z < 1.0 ? 1.0 : (z > 32.0 ? 32.0 : z);
        s = view_scale();
        view_cx = wx - (pt.x - WINDOW_PADDING) / s + 0.5 * view_span();
        view_cy = wy - (pt.y - WINDOW_PADDING) / s + 0.5 * view_span();
        view_clamp();
        evo_dirty = true;
        return 0;
    }
    if(msg == WM_MOUSEMOVE && evo_slider_drag){
        evo_slider_set((short)LOWORD(lparam));
        return 0;
    }
    if(msg == WM_LBUTTONUP && evo_slider_drag){
        evo_slider_drag = false;
        ReleaseCapture();
        return 0;
    }
    if(msg == WM_CAPTURECHANGED){
        evo_arena.dragging = false;
        evo_slider_drag = false;
        if((HWND)lparam != hwnd) view_press = false;
        view_drag = false;
        return 0;
    }
    if(msg == WM_KEYDOWN){
        if(wparam == VK_UP) evo_speed = evo_speed <= 0.0 ? 0.0 : evo_speed * 2.0;
        if(wparam == VK_DOWN) evo_speed = evo_speed <= 0.0 ? 2000.0 : (evo_speed / 2.0 < 1.0 ? 1.0 : evo_speed / 2.0);
        if(wparam == VK_END) evo_speed = 0.0;
        if(wparam == VK_SPACE){ evo_paused = !evo_paused; view_dashboard_repaint(); }
        if(wparam == 'G' && evo_cur != NULL){
            app_prepare_evo_view();
            view_cluster_show(evo_cur, hwnd);
        }
        if(wparam == VK_HOME){ view_zoom = 1.0; view_cx = view_cy = 0.5 * view_world; }
        if(evo_speed > 100000.0) evo_speed = 0.0;
        evo_dirty = true;
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

static bool ensure_window(void){
    if(evo_window != NULL){
        if(!IsWindowVisible(evo_window)) ShowWindow(evo_window, SW_SHOWNOACTIVATE);   // nach Schliessen per V wieder da
        return true;
    }
    if(!register_window_class(L"HunterPreyEvo", evo_proc)) return false;
    init_fonts();
    evo_window = CreateWindowExW(0, L"HunterPreyEvo", L"HunterPrey Evolution", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT, WINDOW_WIDTH, WINDOW_HEIGHT, NULL, NULL, GetModuleHandleW(NULL), NULL);
    return evo_window != NULL;
}

static COLORREF mix(COLORREF a, COLORREF b, double t){
    t = t < 0 ? 0 : (t > 1 ? 1 : t);
    return RGB((int)(GetRValue(a) + (GetRValue(b) - GetRValue(a)) * t),
               (int)(GetGValue(a) + (GetGValue(b) - GetGValue(a)) * t),
               (int)(GetBValue(a) + (GetBValue(b) - GetBValue(a)) * t));
}

// Farbe aus dem Farbton-Gen: Mitte = klassische Artfarbe, Rand = Nachbartoene
// (Hunter: orange - rot - magenta, Preys: tuerkis - blau - violett).
static COLORREF look_color(int species, double t){
    COLORREF stops[2][3] = {{RGB(230, 120, 20), RGB(200, 30, 20), RGB(185, 30, 150)},
                            {RGB(20, 160, 170), RGB(30, 70, 210), RGB(125, 50, 210)}};
    const COLORREF* s = stops[species == EVO_HUNTER ? 0 : 1];
    return t < 0.5 ? mix(s[0], s[1], 2.0 * t) : mix(s[1], s[2], 2.0 * t - 1.0);
}

COLORREF view_look_color(int species, double t){ return look_color(species, t); }

// ===== Welt als Pixelbild =====
// Gras und Agenten werden in einen 32-Bit-Puffer in Anzeigegroesse gerastert und mit einem einzigen
// BitBlt ins Fenster gebracht. GDI zahlt je Polygon einen festen Preis (Pinsel, Stift, Aufruf); bei 100 000 Agenten
// waren das mehrere hundert ms je Bild. Hier: Gras je Pixelzeile parallel, Agenten in waagrechten Streifen parallel
// (jeder Thread schreibt nur in seine Streifen, ein Agent ueber zwei Streifen wird in beiden geclippt gezeichnet).

#define RS_STRIPS 50
static uint32_t* rs_pix = NULL;            // Pixel des Weltbilds (0x00RRGGBB), gehoert zur DIB-Section rs_bmp
static HBITMAP rs_bmp = NULL;
static HDC rs_dc = NULL;
static int rs_size = ARENA_SIZE;
static int* rs_cells = NULL;
static int rs_failed_size = 0;

static uint32_t px_rgb(COLORREF c){ return (uint32_t)(GetBValue(c) | (GetGValue(c) << 8) | (GetRValue(c) << 16)); }

static bool rs_ensure(HDC like){
    int size = evo_arena.size;
    if(rs_bmp != NULL && rs_size == size) return true;
    BITMAPINFO bi;
    memset(&bi, 0, sizeof(bi));
    bi.bmiHeader.biSize = sizeof(bi.bmiHeader);
    bi.bmiHeader.biWidth = size;
    bi.bmiHeader.biHeight = -size;   // von oben nach unten
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    void* bits = NULL;
    HBITMAP bitmap = CreateDIBSection(like, &bi, DIB_RGB_COLORS, &bits, NULL, 0);
    HDC dc = CreateCompatibleDC(like);
    int* cells = malloc(2 * sizeof(*cells) * (size_t)size);
    HGDIOBJ selected = (dc && bitmap) ? SelectObject(dc, bitmap) : NULL;
    if(!bitmap || !bits || !dc || !cells || !selected || selected == HGDI_ERROR){
        if(dc) DeleteDC(dc);
        if(bitmap) DeleteObject(bitmap);
        free(cells);
        if(rs_failed_size != size) fprintf(stderr, "Weltbild %d x %d konnte nicht angelegt werden\n", size, size);
        rs_failed_size = size;
        return false;
    }
    GdiFlush();
    if(rs_dc) DeleteDC(rs_dc);
    if(rs_bmp) DeleteObject(rs_bmp);
    free(rs_cells);
    rs_bmp = bitmap;
    rs_pix = bits;
    rs_dc = dc;
    rs_cells = cells;
    rs_size = size;
    rs_failed_size = 0;
    return true;
}

// Gras: Farbe je sichtbarer Zelle einmal, dann je Pixel nachschlagen (scharfe Bloecke wie vorher).
static bool rs_grass(const evo_world* w){
    int G = w->grid;
    if(grass_pixels_n != G * G){
        unsigned* pixels = malloc(sizeof(*pixels) * (size_t)G * (size_t)G);
        if(!pixels){
            if(grass_failed_n != G) fprintf(stderr, "Grasbild fuer Raster %d x %d konnte nicht angelegt werden\n", G, G);
            grass_failed_n = G;
            return false;
        }
        free(grass_pixels);
        grass_pixels = pixels;
        grass_pixels_n = G * G;
        grass_failed_n = 0;
    }
    double gm = evo_grass_reference(w);
    COLORREF barren = RGB(214, 200, 170), fertile_empty = RGB(196, 206, 150), full = RGB(40, 140, 50);
    double cell = w->cfg.border_length / G, s = view_scale(), x0 = view_x0(), y0 = view_y0();
    int* col_cell = rs_cells;
    int* row_cell = rs_cells + rs_size;
    for(int p = 0; p < rs_size; p++){
        int cx = (int)floor((x0 + (p + 0.5) / s) / cell), cy = (int)floor((y0 + (p + 0.5) / s) / cell);
        col_cell[p] = cx >= 0 && cx < G ? cx : -1;
        row_cell[p] = cy >= 0 && cy < G ? cy : -1;
    }
    int c0 = G, c1 = -1, r0 = G, r1 = -1;
    for(int p = 0; p < rs_size; p++){
        if(col_cell[p] >= 0){ if(col_cell[p] < c0) c0 = col_cell[p]; if(col_cell[p] > c1) c1 = col_cell[p]; }
        if(row_cell[p] >= 0){ if(row_cell[p] < r0) r0 = row_cell[p]; if(row_cell[p] > r1) r1 = row_cell[p]; }
    }
    // je Viertel: kleinster und groesster Graswert -> schwaechstes bzw. staerkstes Gruen
    double qlo[4], qhi[4];
    for(int q = 0; q < 4; q++){ qlo[q] = 1e300; qhi[q] = -1e300; }
    for(int k = 0; k < G * G; k++){
        int q = w->cell_q[k];
        if(w->grass[k] < qlo[q]) qlo[q] = w->grass[k];
        if(w->grass[k] > qhi[q]) qhi[q] = w->grass[k];
    }
    (void)gm;
    #pragma omp parallel for schedule(static)
    for(int r = r0; r <= r1; r++){
        for(int c = c0; c <= c1; c++){
            int k = r * G + c;
            int q = w->cell_q[k];
            double span = qhi[q] - qlo[q];
            double t = span > 1e-12 ? (w->grass[k] - qlo[q]) / span : 0.0;
            COLORREF col = mix(barren, fertile_empty, w->fertility[k]);
            col = mix(col, full, t);
            grass_pixels[k] = px_rgb(col);
        }
    }
    uint32_t bg = px_rgb(RGB(232, 244, 228));
    #pragma omp parallel for schedule(static)
    for(int y = 0; y < rs_size; y++){
        uint32_t* row = rs_pix + (size_t)y * rs_size;
        int cy = row_cell[y];
        if(cy < 0){ for(int x = 0; x < rs_size; x++) row[x] = bg; continue; }
        const unsigned* src = grass_pixels + (size_t)cy * G;
        for(int x = 0; x < rs_size; x++) row[x] = col_cell[x] >= 0 ? src[col_cell[x]] : bg;
    }
    return true;
}

// Was ein Agent zum Zeichnen braucht (vorab parallel aus der Welt gelesen).
typedef struct rs_agent{
    float x, y, r;          // Bildpunkt der Mitte und Radius in Pixeln
    uint32_t fill, line;
    float heading, inner;
    unsigned char corners, star;
    unsigned char alpha;    // 255 = deckend; kleiner: durchscheinend (Abstammungs-Markierung/-Verfolgung)
    unsigned char emph;
} rs_agent;
static rs_agent* rs_ag = NULL;
static int rs_ag_cap = 0;
static int* rs_bucket = NULL;   // Agenten je Streifen: rs_bstart[s] .. rs_bstart[s+1]
static int rs_bucket_cap = 0;
static int rs_bstart[RS_STRIPS + 1];

static void rs_release(void){
    GdiFlush();
    if(rs_dc) DeleteDC(rs_dc);
    if(rs_bmp) DeleteObject(rs_bmp);
    free(rs_cells);
    free(rs_ag);
    free(rs_bucket);
    free(grass_pixels);
    rs_dc = NULL;
    rs_bmp = NULL;
    rs_pix = NULL;
    rs_cells = NULL;
    rs_ag = NULL;
    rs_bucket = NULL;
    grass_pixels = NULL;
    rs_size = ARENA_SIZE;
    rs_failed_size = rs_ag_cap = rs_bucket_cap = grass_pixels_n = grass_failed_n = 0;
}

static inline uint32_t rs_mix(uint32_t dst, uint32_t src, int al){
    uint32_t r = 0;
    for(int sh = 0; sh <= 16; sh += 8){
        int d = (dst >> sh) & 255, s = (src >> sh) & 255;
        r |= (uint32_t)((d * (255 - al) + s * al) / 255) << sh;
    }
    return r;
}

static inline void rs_put(int x, int y, int ylo, int yhi, uint32_t c, int al){
    if(x >= 0 && x < rs_size && y >= ylo && y < yhi && y >= 0 && y < rs_size){
        uint32_t* p = &rs_pix[(size_t)y * rs_size + x];
        *p = al >= 255 ? c : rs_mix(*p, c, al);
    }
}

// Linie (1 px, DDA) nur innerhalb der Zeilen [ylo, yhi)
static void rs_line(float xa, float ya, float xb, float yb, int ylo, int yhi, uint32_t c, int al){
    float dx = xb - xa, dy = yb - ya;
    int n = (int)ceilf(fmaxf(fabsf(dx), fabsf(dy)));
    if(n < 1) n = 1;
    for(int k = 0; k <= n; k++){
        float t = (float)k / n;
        rs_put((int)floorf(xa + dx * t), (int)floorf(ya + dy * t), ylo, yhi, c, al);
    }
}

// Agent als gefuelltes Vieleck/Stern (gerade-ungerade-Regel je Zeile) mit 1-px-Rand, geclippt auf [ylo, yhi).
static void rs_draw_agent(const rs_agent* a, int ylo, int yhi){
    const int al = a->alpha;
    if(a->r < 2.0f){
        int cx = (int)floorf(a->x), cy = (int)floorf(a->y);
        float nx = cx + 0.5f - a->x, ny = cy + 0.5f - a->y;
        if(nx * nx + ny * ny > a->r * a->r){
            float dx = fmaxf(0.0f, fmaxf(-a->x, a->x - rs_size));
            float dy = fmaxf(0.0f, fmaxf(-a->y, a->y - rs_size));
            if(dx * dx + dy * dy > a->r * a->r) return;
            if(cx < 0) cx = 0; else if(cx >= rs_size) cx = rs_size - 1;
            if(cy < 0) cy = 0; else if(cy >= rs_size) cy = rs_size - 1;
            rs_put(cx, cy, ylo, yhi, a->fill, al);
            return;
        }
        int x0 = (int)floorf(a->x - a->r), x1 = (int)floorf(a->x + a->r);
        int y0 = (int)floorf(a->y - a->r), y1 = (int)floorf(a->y + a->r);
        for(int y = y0; y <= y1; y++) for(int x = x0; x <= x1; x++){
            float dx = x + 0.5f - a->x, dy = y + 0.5f - a->y;
            if(dx * dx + dy * dy <= a->r * a->r) rs_put(x, y, ylo, yhi, a->fill, al);
        }
        return;
    }
    float px[16], py[16];
    int n = 0;
    for(int k = 0; k < a->corners; k++){
        float ang = a->heading + 6.2831853f * k / a->corners;
        px[n] = a->x + cosf(ang) * a->r; py[n] = a->y + sinf(ang) * a->r; n++;
        if(a->star){
            float mid = ang + 3.1415927f / a->corners;
            px[n] = a->x + cosf(mid) * a->r * a->inner; py[n] = a->y + sinf(mid) * a->r * a->inner; n++;
        }
    }
    int y0 = (int)floorf(a->y - a->r), y1 = (int)ceilf(a->y + a->r);
    if(y0 < ylo) y0 = ylo;
    if(y1 > yhi - 1) y1 = yhi - 1;
    for(int y = y0; y <= y1; y++){
        float sy = y + 0.5f, xs[16];
        int m = 0;
        for(int k = 0; k < n; k++){
            int j = k + 1 < n ? k + 1 : 0;
            float ya = py[k], yb = py[j];
            if((ya <= sy && yb > sy) || (yb <= sy && ya > sy)) xs[m++] = px[k] + (sy - ya) / (yb - ya) * (px[j] - px[k]);
        }
        for(int u = 1; u < m; u++){ float v = xs[u]; int q = u - 1; while(q >= 0 && xs[q] > v){ xs[q + 1] = xs[q]; q--; } xs[q + 1] = v; }
        uint32_t* row = rs_pix + (size_t)y * rs_size;
        for(int u = 0; u + 1 < m; u += 2){
            int xa = (int)ceilf(xs[u] - 0.5f), xb = (int)floorf(xs[u + 1] - 0.5f);
            if(xa < 0) xa = 0;
            if(xb > rs_size - 1) xb = rs_size - 1;
            for(int x = xa; x <= xb; x++) row[x] = al >= 255 ? a->fill : rs_mix(row[x], a->fill, al);
        }
    }
    for(int k = 0; k < n; k++){
        int j = k + 1 < n ? k + 1 : 0;
        rs_line(px[k], py[k], px[j], py[j], ylo, yhi, a->line, al);
    }
}

static void rs_agents(const evo_world* w){
    double scale = view_scale(), x0 = view_x0(), y0 = view_y0(), span = view_span();
    int n = w->count;
    // Abstammungs-Hervorhebung: Markierung nur bei Pause, Verfolgung immer; alle anderen Agenten durchscheinend
    const evo_lineage* lin = app_lineage();
    bool mark_on = lin != NULL && view_evo_is_paused() && lin->marked && lin->mark_rec == lin->rec_count - 1;
    bool emph_on = lin != NULL && (mark_on || lin->tracking);
    if(rs_ag_cap < n){
        free(rs_ag);
        rs_ag = malloc(sizeof(rs_agent) * (size_t)n);
        rs_ag_cap = rs_ag ? n : 0;
        if(rs_ag == NULL) return;
    }
    #pragma omp parallel for schedule(static)
    for(int i = 0; i < n; i++){
        const evo_agent* a = &w->agents[i];
        rs_agent* d = &rs_ag[i];
        d->r = -1.0f;
        d->alpha = 255;
        d->emph = 1;
        if(!a->alive) continue;
        if(emph_on){ d->emph = mark_on ? a->lin_mark : a->lin_track; d->alpha = d->emph ? 255 : 56; }
        double rw = evo_radius(w, a) * EVO_RADIUS_SCALE;
        if(a->pos[0] < x0 - rw || a->pos[0] > x0 + span + rw || a->pos[1] < y0 - rw || a->pos[1] > y0 + span + rw) continue;
        d->r = (float)(rw * scale);
        d->x = (float)((a->pos[0] - x0) * scale);
        d->y = (float)((a->pos[1] - y0) * scale);
        COLORREF base = look_color(a->species, a->g.look[2]);
        if(d->r < 2.0f){ d->fill = px_rgb(base); continue; }
        double e = a->energy / evo_capacity(w, a);
        d->fill = px_rgb(mix(RGB(250, 250, 250), base, 0.35 + 0.65 * e));   // blass = hungrig
        d->line = a->g.sexual ? px_rgb(RGB(255, 255, 255)) : px_rgb(RGB(20, 20, 20));   // sexuell: weisser Rand
        d->corners = (unsigned char)(3 + (int)floor(a->g.look[0] * 5.0 + 0.5));   // 3..8 Ecken
        d->inner = (float)(1.0 - 0.6 * a->g.look[1]);                            // Zacken: Vieleck -> Stern
        d->star = a->g.look[1] > 0.08;
        d->heading = (float)((a->vel[0] != 0.0 || a->vel[1] != 0.0) ? atan2(a->vel[1], a->vel[0]) : -1.5707963);
    }
    // in Streifen einsortieren (seriell, Reihenfolge = Index, damit Ueberdeckungen stabil sind)
    const int H = (rs_size + RS_STRIPS - 1) / RS_STRIPS;
    memset(rs_bstart, 0, sizeof(rs_bstart));
    int total = 0;
    for(int i = 0; i < n; i++){
        if(rs_ag[i].r < 0.0f) continue;
        float rr = rs_ag[i].r + 1.0f;
        int s0 = (int)floorf((rs_ag[i].y - rr) / H), s1 = (int)floorf((rs_ag[i].y + rr) / H);
        if(s0 < 0) s0 = 0;
        if(s1 > RS_STRIPS - 1) s1 = RS_STRIPS - 1;
        for(int st = s0; st <= s1; st++){ rs_bstart[st + 1]++; total++; }
    }
    for(int st = 0; st < RS_STRIPS; st++) rs_bstart[st + 1] += rs_bstart[st];
    if(rs_bucket_cap < total){
        free(rs_bucket);
        rs_bucket = malloc(sizeof(int) * (size_t)total);
        rs_bucket_cap = rs_bucket ? total : 0;
        if(rs_bucket == NULL) return;
    }
    int fill[RS_STRIPS];
    memcpy(fill, rs_bstart, sizeof(fill));
    for(int i = 0; i < n; i++){
        if(rs_ag[i].r < 0.0f) continue;
        float rr = rs_ag[i].r + 1.0f;
        int s0 = (int)floorf((rs_ag[i].y - rr) / H), s1 = (int)floorf((rs_ag[i].y + rr) / H);
        if(s0 < 0) s0 = 0;
        if(s1 > RS_STRIPS - 1) s1 = RS_STRIPS - 1;
        for(int st = s0; st <= s1; st++) rs_bucket[fill[st]++] = i;
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for(int st = 0; st < RS_STRIPS; st++){
        int lo = st * H, hi = (st + 1) * H;
        if(hi > rs_size) hi = rs_size;
        // hervorgehobene Agenten zuletzt, damit durchscheinende sie nicht abdunkeln
        for(int pass = 0; pass < (emph_on ? 2 : 1); pass++)
            for(int q = rs_bstart[st]; q < rs_bstart[st + 1]; q++){
                const rs_agent* ra = &rs_ag[rs_bucket[q]];
                if(emph_on && (int)ra->emph != pass) continue;
                rs_draw_agent(ra, lo, hi);
            }
    }
}

// Gelber Ring um Agenten mit offener Gehirn-Ansicht (wenige, daher GDI)
static void draw_brain_rings(HDC dc, const evo_world* w){
    for(int i = 0; i < w->count && rs_ag != NULL && i < rs_ag_cap; i++){
        const evo_agent* a = &w->agents[i];
        if(!a->alive || rs_ag[i].r < 0.0f || !view_brain_tracks(a->id)) continue;
        int x = WINDOW_PADDING + (int)lround(rs_ag[i].x), y = WINDOW_PADDING + (int)lround(rs_ag[i].y);
        int rr = (int)lround(rs_ag[i].r) + 5;
        HPEN ring = CreatePen(PS_SOLID, 2, RGB(255, 200, 0));
        HGDIOBJ orn = SelectObject(dc, ring), obr = SelectObject(dc, GetStockObject(NULL_BRUSH));
        Ellipse(dc, x - rr, y - rr, x + rr + 1, y + rr + 1);
        SelectObject(dc, orn);
        SelectObject(dc, obr);
        DeleteObject(ring);
    }
}

static void draw_history(HDC dc, const evo_world* w, int x0, int y0, int width, int height, int species, COLORREF color, const wchar_t* title){
    fill_round_rect(dc, x0, y0, x0 + width, y0 + height, 6, RGB(250, 250, 250), RGB(200, 200, 200));
    put_text(dc, x0 + 8, y0 + 4, font_small, RGB(60, 60, 60), ALIGN_LEFT, title);
    int n = w->hist_count;
    if(n < 2) return;
    float vmax = 1.0f;
    for(int k = 0; k < n; k++) if(w->hist_pop[species][k] > vmax) vmax = w->hist_pop[species][k];
    wchar_t t[32];
    swprintf(t, 32, L"%.0f", (double)vmax);
    put_text(dc, x0 + width - 8, y0 + 4, font_small, RGB(120, 120, 120), ALIGN_RIGHT, t);
    HPEN pen = CreatePen(PS_SOLID, 2, color);
    HGDIOBJ op = SelectObject(dc, pen);
    int top = y0 + 22, bottom = y0 + height - 8;
    for(int k = 0; k < n; k++){
        int x = x0 + 8 + (int)((double)k / (double)(n - 1) * (width - 16));
        int y = bottom - (int)(w->hist_pop[species][k] / vmax * (bottom - top));
        if(k == 0) MoveToEx(dc, x, y, NULL); else LineTo(dc, x, y);
    }
    SelectObject(dc, op);
    DeleteObject(pen);
}

static void draw_panel(HDC dc, const evo_world* w, int epoch){
    int x = EVO_PANEL_X, y = WINDOW_PADDING;
    wchar_t t[256];
    put_text(dc, x, y, font_title, RGB(20, 60, 20), ALIGN_LEFT, L"Evolution (ohne Backprop)");
    y += 40;
    if(w->is_composite)
        swprintf(t, 256, L"Epoche %d  ·  Step %lld  ·  Phasen Q1-4: %hs / %hs / %hs / %hs", epoch, w->step,
                 evo_phase_name(w->quarter_worlds[0]->phase), evo_phase_name(w->quarter_worlds[1]->phase),
                 evo_phase_name(w->quarter_worlds[2]->phase), evo_phase_name(w->quarter_worlds[3]->phase));
    else swprintf(t, 256, L"Epoche %d  ·  Step %lld  ·  Phase: %hs%ls", epoch, w->step, evo_phase_name(w->phase),
                  w->phase == EVO_PHASE_RAMP ? L" " : L"");
    put_text(dc, x, y, font_text, RGB(30, 30, 30), ALIGN_LEFT, t);
    y += 24;
    if(!w->is_composite && w->phase == EVO_PHASE_RAMP){
        swprintf(t, 256, L"Uebergang zu normal: %.0f %%", 100.0 * w->easy);
        put_text(dc, x, y, font_text, RGB(30, 30, 30), ALIGN_LEFT, t);
        y += 24;
    }
    if(evo_speed > 0.0) swprintf(t, 256, L"Tempo: %.0f Steps/s%ls", evo_speed, evo_paused ? L"  ·  PAUSE" : L"");
    else swprintf(t, 256, L"Tempo: maximal%ls", evo_paused ? L"  ·  PAUSE" : L"");
    put_text(dc, x, y, font_bold, RGB(30, 30, 30), ALIGN_LEFT, t);
    put_text(dc, x + 260, y + 2, font_small, RGB(90, 90, 90), ALIGN_LEFT, L"Leertaste = Pause  ·  V = Fast Training  ·  Mausrad = Zoom, Ziehen = verschieben, Pos1 = ganze Welt  ·  Pause + Klick auf Agent = Gehirn  ·  G = Cluster");
    draw_slider(dc);
    y = EVO_SLIDER_Y + 36;
    for(int s = 0; s < 2; s++){
        const evo_species_stats* st = &w->st[s];
        COLORREF col = s == EVO_HUNTER ? RGB(170, 30, 20) : RGB(30, 60, 170);
        if(w->cfg.evo_quadrants || w->is_composite)
            swprintf(t, 256, L"%ls: %d lebend (Q1 %d · Q2 %d · Q3 %d · Q4 %d)  ·  Generation bis %d", s == EVO_HUNTER ? L"Hunter" : L"Preys",
                     st->alive, st->alive_q[0], st->alive_q[1], st->alive_q[2], st->alive_q[3], st->max_generation);
        else
            swprintf(t, 256, L"%ls: %d lebend  ·  Generation bis %d", s == EVO_HUNTER ? L"Hunter" : L"Preys", st->alive, st->max_generation);
        put_text(dc, x, y, font_bold, col, ALIGN_LEFT, t);
        y += 24;
        swprintf(t, 256, L"Geburten %lld  ·  gefressen %lld  ·  verhungert %lld  ·  Alter %lld  ·  Zuwanderer %lld",
                 st->births, st->deaths_eaten, st->deaths_starved, st->deaths_age, st->immigrants);
        put_text(dc, x, y, font_small, RGB(50, 50, 50), ALIGN_LEFT, t);
        y += 20;
        double base = evo_baseline_survival(w, s);
        if(w->is_composite) swprintf(t, 256, L"Ueberlebensdauer gesamt %.0f Steps  ·  Basislinien gesamt %.0f",
                                     evo_survival(w, s), base);
        else if(w->phase == EVO_PHASE_BASELINE) swprintf(t, 256, L"Ueberlebensdauer %.0f Steps (Basislinie wird gemessen)", evo_survival(w, s));
        else swprintf(t, 256, L"Ueberlebensdauer %.0f Steps  ·  Basislinie %.0f  ·  Ziel leicht->normal %.0f",
                      evo_survival(w, s), base, base * w->cfg.evo_easy_target);
        put_text(dc, x, y, font_small, RGB(50, 50, 50), ALIGN_LEFT, t);
        y += 20;
        swprintf(t, 256, L"Groesse %.2f  ·  Muskel %.2f  ·  Sicht %.2f  ·  Schwelle %.2f  ·  Invest %.2f",
                 st->mean[0], st->mean[1], st->mean[2], st->mean[3], st->mean[4]);
        put_text(dc, x, y, font_small, RGB(50, 50, 50), ALIGN_LEFT, t);
        y += 20;
        swprintf(t, 256, L"Fruchtbar nach %.0f  ·  Mutation %.3f  ·  sexuell %.0f %%  ·  Energie %.0f %%  ·  Tempo %.0f %%",
                 st->mean[5], st->mean[6], 100.0 * st->mean[7], 100.0 * st->mean_energy, 100.0 * st->mean_speed);
        put_text(dc, x, y, font_small, RGB(50, 50, 50), ALIGN_LEFT, t);
        y += 20;
        swprintf(t, 256, L"Netz %.1f x %.1f Schichten, GRU %.1f, Inputs %.0f  ·  Verbindungen %.0f %%  ·  Hebb %.4f  ·  Partner-Toleranz %.2f",
                 st->mean_hidden, st->mean_layers, st->mean_memory, st->mean[29], 100.0 * st->mean_density, st->mean[9], st->mean[20]);
        put_text(dc, x, y, font_small, RGB(50, 50, 50), ALIGN_LEFT, t);
        y += 32;
    }
    {
        // Stagnation: veraendert sich die Population noch? (Ereignisse je Art, siehe update_stagnation in Evolution.c)
        y -= 8;
        bool drifts = w->stag_drift > 0.0;
        if(drifts) swprintf(t, 256, L"Stagnation %.0f %%  ·  ueber der Schwelle: Welt-Drift %.3f je Fenster", 100.0 * w->stagnation, w->stag_drift);
        else swprintf(t, 256, L"Stagnation %.0f %%", 100.0 * w->stagnation);
        put_text(dc, x, y, font_bold, drifts ? RGB(190, 40, 0) : RGB(30, 30, 30), ALIGN_LEFT, t);
        if(w->cfg.evo_grass_cap){
            wchar_t gt[128];
            swprintf(gt, 128, L"Gras gesamt %.0f / Grenze %.0f", w->grass_total, w->grass_limit);
            put_text(dc, x + 420, y + 2, font_small, w->grass_total >= 0.999 * w->grass_limit ? RGB(190, 40, 0) : RGB(50, 50, 50), ALIGN_LEFT, gt);
        }
        y += 22;
        for(int s = 0; s < 2; s++){
            const long long* n = w->stag_count[s];
            wchar_t per[48];
            if(w->stag_steps[s] >= 0.0) swprintf(per, 48, L"%.0f Steps je Ereignis", w->stag_steps[s]);
            else swprintf(per, 48, L"kein Ereignis");
            swprintf(t, 256, L"%ls %.0f %%  ·  %ls (voll bei %.0f)  ·  letztes Fenster: Geburten %lld, gefressen %lld, verhungert %lld, Alter %lld, Zuwanderer %lld",
                     s == EVO_HUNTER ? L"Hunter" : L"Preys", 100.0 * w->stag_species[s], per, w->eff.evo_stagnation_scale * w->eff.evo_max_age,
                     n[EVO_STAG_BIRTHS], n[EVO_STAG_EATEN], n[EVO_STAG_STARVED], n[EVO_STAG_AGED], n[EVO_STAG_IMMIGRANTS]);
            put_text(dc, x, y, font_small, RGB(50, 50, 50), ALIGN_LEFT, t);
            y += 20;
        }
        y += 28;
    }
    if(w->cfg.evo_world_drift || w->cfg.evo_world_drift_all){
        // Welt-Drift durch Zuwanderung: geltender Faktor je Welt-Wert (die ersten EVO_DRIFT_BASIC, Reihenfolge wie drift_table)
        static const wchar_t* names[EVO_DRIFT_BASIC] = {L"Gras-Energie", L"Wachstum", L"Aussaat", L"Wandern", L"Grundumsatz",
            L"Bewegung", L"Lenken", L"Sicht", L"Neuron", L"Verbindung", L"Grasen", L"Gras->Energie", L"Beute->Energie",
            L"Koerperwert", L"Hoechstalter", L"Geburtsverlust", L"Beutegroesse"};
        y -= 8;
        put_text(dc, x, y, font_bold, RGB(110, 60, 0), ALIGN_LEFT,
                 w->is_composite ? L"Welt-Drift: Mittelwert der Viertel (x eingestellter Wert)" : L"Welt-Drift durch Zuwanderung (x eingestellter Wert)");
        y += 22;
        for(int k = 0; k < EVO_DRIFT_BASIC; ){
            int len = 0;
            for(int n = 0; n < 6 && k < EVO_DRIFT_BASIC; n++, k++){
                len += swprintf(t + len, 256 - len, L"%ls%ls x%.2f", n > 0 ? L"  ·  " : L"", names[k], w->drift_f[k]);
            }
            put_text(dc, x, y, font_small, RGB(50, 50, 50), ALIGN_LEFT, t);
            y += 20;
        }
        if(w->cfg.evo_world_drift_all){
            // alle Werte driften einzeln: die beiden staerksten Abweichungen nennen (alle stehen im Log)
            int lo = 0, hi = 0;
            for(int k = 1; k < EVO_DRIFT_COUNT; k++){
                if(w->drift_f[k] < w->drift_f[lo]) lo = k;
                if(w->drift_f[k] > w->drift_f[hi]) hi = k;
            }
            swprintf(t, 256, L"Alle %d Werte einzeln  ·  am staerksten gesunken: %hs x%.2f  ·  gestiegen: %hs x%.2f",
                     EVO_DRIFT_COUNT, evo_drift_name(lo), w->drift_f[lo], evo_drift_name(hi), w->drift_f[hi]);
            put_text(dc, x, y, font_small, RGB(50, 50, 50), ALIGN_LEFT, t);
            y += 20;
        }
        y += 8;
    }
    put_text(dc, x, y, font_small, RGB(90, 90, 90), ALIGN_LEFT,
             L"Formen: rote Toene = Hunter, blaue Toene = Preys; Ecken, Zacken und Farbton sind Aussehens-Gene. Blass = hungrig, weisser Rand = sexuell.");
    y += 30;
    draw_history(dc, w, x, y, 720, 170, EVO_PREY, RGB(30, 70, 210), L"Preys");
    y += 180;
    draw_history(dc, w, x, y, 720, 170, EVO_HUNTER, RGB(200, 30, 20), L"Hunter");
    evo_panel_bottom = y + 170;
}

static void draw_world(const evo_world* w, int epoch){
    HDC hdc = GetDC(evo_window);
    RECT rect;
    GetClientRect(evo_window, &rect);
    int width = rect.right, height = rect.bottom;
    HDC dc = CreateCompatibleDC(hdc);
    HBITMAP bmp = CreateCompatibleBitmap(hdc, width, height);
    HGDIOBJ old = SelectObject(dc, bmp);
    HBRUSH bg = CreateSolidBrush(RGB(232, 244, 228));
    FillRect(dc, &rect, bg);
    DeleteObject(bg);
    SetBkMode(dc, TRANSPARENT);
    if(rs_ensure(hdc)){
        GdiFlush();
        if(rs_grass(w)){
            rs_agents(w);
            GdiFlush();
            BitBlt(dc, WINDOW_PADDING, WINDOW_PADDING, evo_arena.size, evo_arena.size, rs_dc, 0, 0, SRCCOPY);
            draw_brain_rings(dc, w);
        }
    }
    HPEN border = CreatePen(PS_SOLID, 3, RGB(0, 0, 0));
    HGDIOBJ op = SelectObject(dc, border), ob = SelectObject(dc, GetStockObject(NULL_BRUSH));
    Rectangle(dc, WINDOW_PADDING, WINDOW_PADDING, WINDOW_PADDING + evo_arena.size, WINDOW_PADDING + evo_arena.size);
    SelectObject(dc, op);
    SelectObject(dc, ob);
    DeleteObject(border);
    if(w->cfg.evo_quadrants || w->is_composite){
        // Quadrantengrenzen (in Weltkoordinaten, folgen Zoom und Ausschnitt)
        double s = view_scale(), half = 0.5 * w->cfg.border_length;
        int mx = WINDOW_PADDING + (int)lround((half - view_x0()) * s);
        int my = WINDOW_PADDING + (int)lround((half - view_y0()) * s);
        HPEN qp = CreatePen(PS_DOT, 1, RGB(60, 60, 60));
        HGDIOBJ oq = SelectObject(dc, qp);
        if(in_arena(mx, WINDOW_PADDING)){ MoveToEx(dc, mx, WINDOW_PADDING, NULL); LineTo(dc, mx, WINDOW_PADDING + evo_arena.size); }
        if(in_arena(WINDOW_PADDING, my)){ MoveToEx(dc, WINDOW_PADDING, my, NULL); LineTo(dc, WINDOW_PADDING + evo_arena.size, my); }
        SelectObject(dc, oq);
        DeleteObject(qp);
        const wchar_t* names[4] = {L"Q1", L"Q2", L"Q3", L"Q4"};
        for(int q = 0; q < 4; q++){
            int lx = WINDOW_PADDING + (int)lround(((q & 1 ? half : 0.0) - view_x0()) * s) + 6;
            int ly = WINDOW_PADDING + (int)lround(((q & 2 ? half : 0.0) - view_y0()) * s) + 4;
            if(in_arena(lx, ly)) put_text(dc, lx, ly, font_small, RGB(40, 40, 40), ALIGN_LEFT, names[q]);
        }
    }
    if(view_zoom > 1.0){
        wchar_t zt[64];
        swprintf(zt, 64, L"Zoom %.1fx", view_zoom);
        put_text(dc, WINDOW_PADDING + evo_arena.size - 8, WINDOW_PADDING + evo_arena.size - 40, font_small, RGB(30, 30, 30), ALIGN_RIGHT, zt);
    }
    int saved = SaveDC(dc);
    IntersectClipRect(dc, EVO_PANEL_X - 8, 0, width, height);
    SetViewportOrgEx(dc, 0, -evo_panel_scroll, NULL);
    draw_panel(dc, w, epoch);
    RestoreDC(dc, saved);
    int max_scroll = evo_panel_scroll_max(evo_window);
    if(evo_panel_scroll > max_scroll){
        evo_panel_scroll = max_scroll;
        RECT panel = {EVO_PANEL_X - 8, 0, width, height};
        HBRUSH panel_bg = CreateSolidBrush(RGB(232, 244, 228));
        FillRect(dc, &panel, panel_bg);
        DeleteObject(panel_bg);
        saved = SaveDC(dc);
        IntersectClipRect(dc, EVO_PANEL_X - 8, 0, width, height);
        SetViewportOrgEx(dc, 0, -evo_panel_scroll, NULL);
        draw_panel(dc, w, epoch);
        RestoreDC(dc, saved);
    }
    if(max_scroll > 0){
        int bar_top = 18, bar_height = height - 24;
        int thumb = (int)((double)bar_height * height / (height + max_scroll));
        if(thumb < 20) thumb = 20;
        if(thumb > bar_height) thumb = bar_height;
        int y = bar_top + (bar_height - thumb) * evo_panel_scroll / max_scroll;
        RECT track = {width - 8, bar_top, width - 3, bar_top + bar_height};
        RECT handle = {width - 8, y, width - 3, y + thumb};
        HBRUSH bg = CreateSolidBrush(RGB(205, 215, 205));
        HBRUSH fg = CreateSolidBrush(RGB(80, 120, 80));
        FillRect(dc, &track, bg);
        FillRect(dc, &handle, fg);
        DeleteObject(bg);
        DeleteObject(fg);
        put_text(dc, width - 12, 1, font_small, RGB(70, 90, 70), ALIGN_RIGHT, L"Panel: Mausrad");
    }
    arena_resize_draw(dc, &evo_arena);
    BitBlt(hdc, 0, 0, width, height, dc, 0, 0, SRCCOPY);
    SelectObject(dc, old);
    DeleteObject(bmp);
    DeleteDC(dc);
    ReleaseDC(evo_window, hdc);
}

// Einmal je Step aufrufen. Zeichnet hoechstens EVO_FRAME_RATE mal pro Sekunde und bremst auf evo_speed.
void view_evo_frame(const evo_world* w, int epoch){
    if(!app.render_running || !ensure_window()) return;
    if(view_world != w->cfg.border_length || view_cx < 0.0){
        view_world = w->cfg.border_length;
        view_cx = view_cy = 0.5 * view_world;
    }
    view_clamp();
    evo_cur = w;
    static double last_draw = 0.0, next_step = 0.0, last_pump = 0.0;
    double now = now_seconds();
    if(now - last_pump > 0.01){
        process_window_messages();
        last_pump = now;
    }
    if(!app.render_running) return;
    view_brain_update(w, false);
    // hoechstens EVO_FRAME_RATE Bilder je Sekunde, und Zeichnen bekommt hoechstens ein Viertel der Zeit
    // (bei sehr vielen Agenten dauert ein Bild laenger; dann werden die Pausen dazwischen laenger)
    static double draw_cost = 0.0;
    double gap = 3.0 * draw_cost > 1.0 / EVO_FRAME_RATE ? 3.0 * draw_cost : 1.0 / EVO_FRAME_RATE;
    if(evo_dirty || now - last_draw >= gap){
        double t0 = now_seconds();
        app_prepare_evo_view();
        draw_world(w, epoch);
        last_draw = now_seconds();
        draw_cost = last_draw - t0;
        evo_dirty = false;
    }
    if(evo_paused && app.render_running){
        app_prepare_evo_view();
        view_cluster_show(w, evo_window);   // jede Pause: Cluster neu rechnen
    }
    while(evo_paused && app.render_running){
        process_window_messages();
        if(evo_dirty){ app_prepare_evo_view(); draw_world(w, epoch); evo_dirty = false; view_brain_update(w, true); }
        Sleep(15);
    }
    if(evo_speed > 0.0){
        if(next_step < now - 0.1) next_step = now;
        next_step += 1.0 / evo_speed;
        while(app.render_running && now_seconds() < next_step){
            process_window_messages();
            double left = next_step - now_seconds();
            if(left > 0.002) Sleep((DWORD)(left * 1000.0 * 0.8));
        }
    }
}
