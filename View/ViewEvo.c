#include <stdio.h>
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

// Fenster des Evolutions-Modus: links die Welt (Gras als Bild, Agenten als Kreise), rechts Kennzahlen und
// die Populationen im Verlauf. Tempo per Schieberegler (logarithmisch 10..100 000 Steps/s, ganz rechts = maximal)
// oder Tasten (Pfeil hoch/runter, Ende = maximal), Leertaste = Pause, V = Rendering an/aus (App). Die View liest
// die Welt nur.

static HWND evo_window = NULL;
static double evo_speed = 0.0;       // Steps pro Sekunde, 0 = so schnell wie moeglich
static bool evo_paused = false;
static bool evo_dirty = true;
static unsigned* grass_pixels = NULL;
static int grass_pixels_n = 0;

#define EVO_PANEL_X (WINDOW_PADDING + ARENA_SIZE + 40)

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
static double view_scale(void){ return (double)ARENA_SIZE / view_span(); }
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
    return x >= WINDOW_PADDING && x < WINDOW_PADDING + ARENA_SIZE && y >= WINDOW_PADDING && y < WINDOW_PADDING + ARENA_SIZE;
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
    return x >= EVO_SLIDER_X0 - 12 && x <= EVO_SLIDER_X1 + 12 && y >= EVO_SLIDER_Y - 16 && y <= EVO_SLIDER_Y + 16;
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
    if(msg == WM_ERASEBKGND) return 1;
    if(msg == WM_PAINT){
        PAINTSTRUCT ps;
        BeginPaint(hwnd, &ps);
        EndPaint(hwnd, &ps);
        evo_dirty = true;
        return 0;
    }
    if(msg == WM_LBUTTONDOWN){
        int mx = (short)LOWORD(lparam), my = (short)HIWORD(lparam);
        if(evo_slider_hit(mx, my)){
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
        if(click && evo_paused && evo_cur != NULL){
            const evo_world* w = evo_cur;
            double s = view_scale();
            double wx = view_x0() + (mx - WINDOW_PADDING) / s, wy = view_y0() + (my - WINDOW_PADDING) / s;
            int best = -1;
            double bd = 1e30;
            for(int i = 0; i < w->count; i++){
                const evo_agent* a = &w->agents[i];
                if(!a->alive) continue;
                double dx = a->pos[0] - wx, dy = a->pos[1] - wy;
                double d = sqrt(dx * dx + dy * dy) * s;   // in Pixeln
                double reach = evo_radius(w, a) * s * 1.3 + 8.0;
                if(d <= reach && d < bd){ bd = d; best = i; }
            }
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
        if(!in_arena(pt.x, pt.y)) return 0;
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
        evo_slider_drag = false;
        if((HWND)lparam != hwnd) view_press = false;
        view_drag = false;
        return 0;
    }
    if(msg == WM_KEYDOWN){
        if(wparam == VK_UP) evo_speed = evo_speed <= 0.0 ? 0.0 : evo_speed * 2.0;
        if(wparam == VK_DOWN) evo_speed = evo_speed <= 0.0 ? 2000.0 : (evo_speed / 2.0 < 1.0 ? 1.0 : evo_speed / 2.0);
        if(wparam == VK_END) evo_speed = 0.0;
        if(wparam == VK_SPACE) evo_paused = !evo_paused;
        if(wparam == 'G' && evo_cur != NULL) view_cluster_show(evo_cur, hwnd);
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

static void draw_grass(HDC dc, const evo_world* w){
    int G = w->grid;
    if(grass_pixels_n != G * G){
        free(grass_pixels);
        grass_pixels = malloc(sizeof(unsigned) * (size_t)G * (size_t)G);
        grass_pixels_n = G * G;
    }
    double gm = evo_grass_reference(w);
    COLORREF barren = RGB(214, 200, 170), fertile_empty = RGB(196, 206, 150), full = RGB(40, 140, 50);
    // sichtbare Zellen [c0, c1) x [r0, r1), als scharfe Bloecke (keine Glaettung)
    double cell = w->cfg.border_length / G, s = view_scale();
    int c0 = (int)floor(view_x0() / cell), c1 = (int)ceil((view_x0() + view_span()) / cell);
    int r0 = (int)floor(view_y0() / cell), r1 = (int)ceil((view_y0() + view_span()) / cell);
    if(c0 < 0) c0 = 0;
    if(r0 < 0) r0 = 0;
    if(c1 > G) c1 = G;
    if(r1 > G) r1 = G;
    int nw = c1 - c0, nh = r1 - r0;
    if(nw <= 0 || nh <= 0) return;
    for(int r = 0; r < nh; r++){
        for(int cc = 0; cc < nw; cc++){
            int k = (r0 + r) * G + (c0 + cc);
            // kahl -> fruchtbar, aber abgegrast -> volles Gras
            // Farbe je Quadrant auf dessen eigene Gras-Energie bezogen: jeder Quadrant sieht aus wie seine alte Arena
            double qm = w->cfg.evo_quadrants ? w->gq[w->cell_q[k]].grass_max : gm;
            COLORREF c = mix(barren, fertile_empty, w->fertility[k]);
            c = mix(c, full, w->grass[k] / (qm > 1e-12 ? qm : gm));
            grass_pixels[r * nw + cc] = (unsigned)(GetBValue(c) | (GetGValue(c) << 8) | (GetRValue(c) << 16));
        }
    }
    BITMAPINFO bi;
    memset(&bi, 0, sizeof(bi));
    bi.bmiHeader.biSize = sizeof(bi.bmiHeader);
    bi.bmiHeader.biWidth = nw;
    bi.bmiHeader.biHeight = -nh;   // von oben nach unten
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    int dx = WINDOW_PADDING + (int)lround((c0 * cell - view_x0()) * s);
    int dy = WINDOW_PADDING + (int)lround((r0 * cell - view_y0()) * s);
    int dw = (int)lround(nw * cell * s), dh = (int)lround(nh * cell * s);
    SaveDC(dc);
    IntersectClipRect(dc, WINDOW_PADDING, WINDOW_PADDING, WINDOW_PADDING + ARENA_SIZE, WINDOW_PADDING + ARENA_SIZE);
    SetStretchBltMode(dc, COLORONCOLOR);
    StretchDIBits(dc, dx, dy, dw, dh, 0, 0, nw, nh, grass_pixels, &bi, DIB_RGB_COLORS, SRCCOPY);
    RestoreDC(dc, -1);
}

// Farbe aus dem Farbton-Gen: Mitte = klassische Artfarbe, Rand = Nachbartoene
// (Hunter: orange - rot - magenta, Preys: tuerkis - blau - violett).
static COLORREF look_color(int species, double t){
    COLORREF stops[2][3] = {{RGB(230, 120, 20), RGB(200, 30, 20), RGB(185, 30, 150)},
                            {RGB(20, 160, 170), RGB(30, 70, 210), RGB(125, 50, 210)}};
    const COLORREF* s = stops[species == EVO_HUNTER ? 0 : 1];
    return t < 0.5 ? mix(s[0], s[1], 2.0 * t) : mix(s[1], s[2], 2.0 * t - 1.0);
}

// Form aus den Aussehens-Genen: 3..8 Ecken, Zacken machen aus dem Vieleck einen Stern, gedreht in Laufrichtung.
static void draw_shape(HDC dc, int x, int y, int r, const evo_agent* a){
    int corners = 3 + (int)floor(a->g.look[0] * 5.0 + 0.5);
    double inner = 1.0 - 0.6 * a->g.look[1];   // Radius der Zwischenpunkte (1 = Vieleck)
    bool star = a->g.look[1] > 0.08;
    double heading = (a->vel[0] != 0.0 || a->vel[1] != 0.0) ? atan2(a->vel[1], a->vel[0]) : -1.5707963;
    POINT pts[16];
    int n = 0;
    for(int k = 0; k < corners; k++){
        double ang = heading + 6.283185307179586 * k / corners;
        pts[n].x = x + (int)lround(cos(ang) * r);
        pts[n].y = y + (int)lround(sin(ang) * r);
        n++;
        if(star){
            double mid = ang + 3.141592653589793 / corners;
            pts[n].x = x + (int)lround(cos(mid) * r * inner);
            pts[n].y = y + (int)lround(sin(mid) * r * inner);
            n++;
        }
    }
    Polygon(dc, pts, n);
}

static void draw_agents(HDC dc, const evo_world* w){
    double scale = view_scale();
    double x0 = view_x0(), y0 = view_y0(), span = view_span();
    for(int i = 0; i < w->count; i++){
        const evo_agent* a = &w->agents[i];
        if(!a->alive) continue;
        double rw = evo_radius(w, a);
        if(a->pos[0] < x0 - rw || a->pos[0] > x0 + span + rw || a->pos[1] < y0 - rw || a->pos[1] > y0 + span + rw) continue;
        int x = WINDOW_PADDING + (int)lround((a->pos[0] - x0) * scale);
        int y = WINDOW_PADDING + (int)lround((a->pos[1] - y0) * scale);
        // wie die alte Ansicht: 1.3-fach, mindestens 5 px bei einer 1000er-Arena auf 800 px.
        // Die Mindestgroesse waechst mit dem Zoom mit, damit eine Arena-Kante (bei Quadranten: eine
        // Quadranten-Kante) auf ganzem Fenster genau so aussieht wie frueher.
        double arena = w->cfg.evo_quadrants ? 0.5 * w->cfg.border_length : w->cfg.border_length;
        double rmin = 5.0 * scale * arena / ARENA_SIZE;
        double rd = rw * scale * 1.3;
        int r = (int)lround(rd > rmin ? rd : rmin);
        if(r < 2){
            // zu klein fuer eine Form: ein Punkt in der Artfarbe
            COLORREF c = look_color(a->species, a->g.look[2]);
            HBRUSH b = CreateSolidBrush(c);
            RECT pr = {x - 1, y - 1, x + 2, y + 2};
            FillRect(dc, &pr, b);
            DeleteObject(b);
            continue;
        }
        double e = a->energy / evo_capacity(w, a);
        COLORREF base = look_color(a->species, a->g.look[2]);
        COLORREF fill = mix(RGB(250, 250, 250), base, 0.35 + 0.65 * e);   // blass = hungrig
        HBRUSH brush = CreateSolidBrush(fill);
        // sexuelle Agenten mit weissem Rand, ungeschlechtliche mit dunklem
        HPEN pen = CreatePen(PS_SOLID, 1, a->g.sexual ? RGB(255, 255, 255) : RGB(20, 20, 20));
        HGDIOBJ ob = SelectObject(dc, brush), op = SelectObject(dc, pen);
        draw_shape(dc, x, y, r, a);
        SelectObject(dc, ob);
        SelectObject(dc, op);
        DeleteObject(brush);
        DeleteObject(pen);
        if(view_brain_tracks(a->id)){
            // Agent mit offener Gehirn-Ansicht: gelber Ring
            HPEN ring = CreatePen(PS_SOLID, 2, RGB(255, 200, 0));
            HGDIOBJ orn = SelectObject(dc, ring), obr = SelectObject(dc, GetStockObject(NULL_BRUSH));
            int rr = r + 5;
            Ellipse(dc, x - rr, y - rr, x + rr + 1, y + rr + 1);
            SelectObject(dc, orn);
            SelectObject(dc, obr);
            DeleteObject(ring);
        }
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
    swprintf(t, 256, L"Epoche %d  ·  Step %lld  ·  Phase: %hs%ls", epoch, w->step, evo_phase_name(w->phase),
             w->phase == EVO_PHASE_RAMP ? L" " : L"");
    put_text(dc, x, y, font_text, RGB(30, 30, 30), ALIGN_LEFT, t);
    y += 24;
    if(w->phase == EVO_PHASE_RAMP){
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
        if(w->cfg.evo_quadrants)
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
        if(w->phase == EVO_PHASE_BASELINE) swprintf(t, 256, L"Ueberlebensdauer %.0f Steps (Basislinie wird gemessen)", evo_survival(w, s));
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
        swprintf(t, 256, L"Netz %.1f x %.1f Schichten, GRU %.1f  ·  Verbindungen %.0f %%  ·  Hebb %.4f  ·  Partner-Toleranz %.2f",
                 st->mean_hidden, st->mean_layers, st->mean_memory, 100.0 * st->mean_density, st->mean[9], st->mean[20]);
        put_text(dc, x, y, font_small, RGB(50, 50, 50), ALIGN_LEFT, t);
        y += 32;
    }
    {
        // Stagnation: steckt die Welt fest? (Anzeichen je Art, siehe update_stagnation in Evolution.c)
        y -= 8;
        bool drifts = w->stag_drift > 0.0;
        if(drifts) swprintf(t, 256, L"Stagnation %.0f %%  ·  ueber der Schwelle: Welt-Drift %.3f je Fenster", 100.0 * w->stagnation, w->stag_drift);
        else swprintf(t, 256, L"Stagnation %.0f %%", 100.0 * w->stagnation);
        put_text(dc, x, y, font_bold, drifts ? RGB(190, 40, 0) : RGB(30, 30, 30), ALIGN_LEFT, t);
        y += 22;
        const double* ph = w->stag_part[EVO_HUNTER];
        const double* pp = w->stag_part[EVO_PREY];
        swprintf(t, 256, L"Hunter %.0f %% (konstant %.0f, kaum Umsatz %.0f, alt & kinderlos %.0f, stehen %.0f)  ·  Preys %.0f %% (konstant %.0f, kaum Umsatz %.0f, alt & kinderlos %.0f)",
                 100.0 * w->stag_species[EVO_HUNTER], 100.0 * ph[EVO_STAG_CONSTANT], 100.0 * ph[EVO_STAG_TURNOVER], 100.0 * ph[EVO_STAG_OLD], 100.0 * ph[EVO_STAG_STILL],
                 100.0 * w->stag_species[EVO_PREY], 100.0 * pp[EVO_STAG_CONSTANT], 100.0 * pp[EVO_STAG_TURNOVER], 100.0 * pp[EVO_STAG_OLD]);
        put_text(dc, x, y, font_small, RGB(50, 50, 50), ALIGN_LEFT, t);
        y += 28;
    }
    if(w->cfg.evo_world_drift || w->cfg.evo_world_drift_all){
        // Welt-Drift durch Zuwanderung: geltender Faktor je Welt-Wert (die ersten EVO_DRIFT_BASIC, Reihenfolge wie drift_table)
        static const wchar_t* names[EVO_DRIFT_BASIC] = {L"Gras-Energie", L"Wachstum", L"Aussaat", L"Wandern", L"Grundumsatz",
            L"Bewegung", L"Lenken", L"Sicht", L"Neuron", L"Verbindung", L"Grasen", L"Gras->Energie", L"Beute->Energie",
            L"Koerperwert", L"Hoechstalter", L"Geburtsverlust", L"Beutegroesse"};
        y -= 8;
        put_text(dc, x, y, font_bold, RGB(110, 60, 0), ALIGN_LEFT, L"Welt-Drift durch Zuwanderung (x eingestellter Wert)");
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
    draw_grass(dc, w);
    draw_agents(dc, w);
    HPEN border = CreatePen(PS_SOLID, 3, RGB(0, 0, 0));
    HGDIOBJ op = SelectObject(dc, border), ob = SelectObject(dc, GetStockObject(NULL_BRUSH));
    Rectangle(dc, WINDOW_PADDING, WINDOW_PADDING, WINDOW_PADDING + ARENA_SIZE, WINDOW_PADDING + ARENA_SIZE);
    SelectObject(dc, op);
    SelectObject(dc, ob);
    DeleteObject(border);
    if(w->cfg.evo_quadrants){
        // Quadrantengrenzen (in Weltkoordinaten, folgen Zoom und Ausschnitt)
        double s = view_scale(), half = 0.5 * w->cfg.border_length;
        int mx = WINDOW_PADDING + (int)lround((half - view_x0()) * s);
        int my = WINDOW_PADDING + (int)lround((half - view_y0()) * s);
        HPEN qp = CreatePen(PS_DOT, 1, RGB(60, 60, 60));
        HGDIOBJ oq = SelectObject(dc, qp);
        if(in_arena(mx, WINDOW_PADDING)){ MoveToEx(dc, mx, WINDOW_PADDING, NULL); LineTo(dc, mx, WINDOW_PADDING + ARENA_SIZE); }
        if(in_arena(WINDOW_PADDING, my)){ MoveToEx(dc, WINDOW_PADDING, my, NULL); LineTo(dc, WINDOW_PADDING + ARENA_SIZE, my); }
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
        put_text(dc, WINDOW_PADDING + ARENA_SIZE - 8, WINDOW_PADDING + ARENA_SIZE - 20, font_small, RGB(30, 30, 30), ALIGN_RIGHT, zt);
    }
    draw_panel(dc, w, epoch);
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
    if(evo_dirty || now - last_draw >= 1.0 / EVO_FRAME_RATE){
        draw_world(w, epoch);
        last_draw = now_seconds();
        evo_dirty = false;
    }
    if(evo_paused && app.render_running) view_cluster_show(w, evo_window);   // jede Pause: Cluster neu rechnen
    while(evo_paused && app.render_running){
        process_window_messages();
        if(evo_dirty){ draw_world(w, epoch); evo_dirty = false; view_brain_update(w, true); }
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
