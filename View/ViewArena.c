#include <stdio.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <windows.h>
#include "../Model/Config.h"
#include "../Model/NeuralLogic.h"
#include "../Model/Simulation.h"
#include "../Model/Training.h"
#include "View.h"
#include "../Control/App.h"

static HWND render_window = NULL;
static bool slider_dragging = false;
static bool arena_dirty = false;
static int last_draw_epoch = 0;
static int last_draw_step = 0;
static arena_resize arena_view = ARENA_RESIZE_INIT;
static int pov_size = 640;
#define ARENA_PANEL_WIDTH 720

// Wiedergabe-Geschwindigkeit der Arena: 1x = SPEED_STEPS_PER_SECOND Simulationsschritte pro Sekunde. Der Regler
// (logarithmisch, SPEED_LOG_MIN..SPEED_LOG_MAX als Zehnerpotenz) bremst nur die Darstellung; die Simulation selbst
// bleibt unveraendert. Ueber der Rechengeschwindigkeit laeuft die Simulation einfach so schnell sie kann.
#define SPEED_STEPS_PER_SECOND 100.0
#define SPEED_LOG_MIN -1.3
#define SPEED_LOG_MAX 2.0
#define SLIDER_X0 (WINDOW_PADDING + arena_view.size + 50)
#define SLIDER_X1 (SLIDER_X0 + 400)
#define SLIDER_Y 130
#define MAX_FRAME_RATE 60.0

// AgentPOV-Ansicht rechts neben der Arena: Sichtkreis des gewaehlten Agenten,
// seine wahrgenommenen Nachbarn und seine Wunschrichtung.
#define POV_X0 SLIDER_X0
#define POV_Y0 190
#define POV_SIZE pov_size

static double view_speed = 1.0;

static int slider_x_for_speed(double speed){
    double t = (log10(speed) - SPEED_LOG_MIN) / (SPEED_LOG_MAX - SPEED_LOG_MIN);
    return SLIDER_X0 + (int)(clamp(t, 0.0, 1.0) * (double)(SLIDER_X1 - SLIDER_X0));
}

static void slider_set_from_x(int x){
    double t = clamp((double)(x - SLIDER_X0) / (double)(SLIDER_X1 - SLIDER_X0), 0.0, 1.0);
    double exponent = SPEED_LOG_MIN + t * (SPEED_LOG_MAX - SPEED_LOG_MIN);
    if(fabs(exponent) < 0.04) exponent = 0.0;
    view_speed = pow(10.0, exponent);
    arena_dirty = true;
}

static bool slider_hit(int x, int y){
    return x >= SLIDER_X0 - 12 && x <= SLIDER_X1 + 12 && abs(y - SLIDER_Y) <= 16;
}

// Farbe wie in der Arena: Hunter schwarz; Prey gelb wenn ein Hunter es sieht ohne Gegensehen,
// rot bei gegenseitigem Sichtkontakt, hellblau wenn ungesehen.
static COLORREF agent_color(const arena* a, int i){
    if(sim_is_hunter(a, i)) return RGB(0, 0, 0);
    bool seen_by_hunter = false;
    bool mutual_sight = false;
    for(int h = 0; h < a->hunter_slots; h++){
        if(a->agents[h].tot) continue;
        double d = distance_agents(a, h, i);
        if(!sim_can_see(a, a->agents, h, i, d)) continue;
        seen_by_hunter = true;
        if(sim_can_see(a, a->agents, i, h, d)){
            mutual_sight = true;
            break;
        }
    }
    return mutual_sight ? RGB(255, 0, 0) : (seen_by_hunter ? RGB(255, 220, 0) : RGB(120, 210, 255));
}

static int world_to_screen(const arena* a, double value){
    return WINDOW_PADDING + (int)((value / a->cfg.border_length) * (double)arena_view.size);
}

// Gelaende (Hoehenkarte in Grautoenen, Hoehlen dunkelbraun) als Bild, neu nur bei neuem Gelaende.
static HBITMAP terrain_bitmap = NULL;
static int terrain_drawn_version = -1;
static const arena* terrain_drawn_arena = NULL;
static int terrain_drawn_size = 0;
static int terrain_failed_size = 0;

static void draw_terrain(HDC hdc, const arena* a){
    if(a->hill_count == 0 && a->cave_count == 0) return;
    if(terrain_bitmap == NULL || terrain_drawn_version != a->terrain_version || terrain_drawn_arena != a
       || terrain_drawn_size != arena_view.size){
        int size = arena_view.size;
        BITMAPINFO bi;
        memset(&bi, 0, sizeof(bi));
        bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bi.bmiHeader.biWidth = size;
        bi.bmiHeader.biHeight = -size;
        bi.bmiHeader.biPlanes = 1;
        bi.bmiHeader.biBitCount = 32;
        bi.bmiHeader.biCompression = BI_RGB;
        void* bits = NULL;
        HBITMAP bitmap = CreateDIBSection(hdc, &bi, DIB_RGB_COLORS, &bits, NULL, 0);
        if(bitmap == NULL || bits == NULL){
            if(bitmap) DeleteObject(bitmap);
            if(terrain_failed_size != size) fprintf(stderr, "Gelaendebild %d x %d konnte nicht angelegt werden\n", size, size);
            terrain_failed_size = size;
            return;
        }
        uint32_t* px = (uint32_t*)bits;
        double scale = a->cfg.border_length / (double)size;
        #pragma omp parallel for schedule(static)
        for(int y = 0; y < size; y++){
            for(int x = 0; x < size; x++){
                double wx = ((double)x + 0.5) * scale;
                double wy = ((double)y + 0.5) * scale;
                int r, g, b;
                if(sim_cave_of(a, wx, wy) >= 0){
                    r = 95; g = 75; b = 55;
                } else {
                    int grey = 225 - (int)(125.0 * sim_height(a, wx, wy, NULL, NULL));
                    r = g = b = grey;
                }
                px[(size_t)y * size + x] = ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
            }
        }
        if(terrain_bitmap) DeleteObject(terrain_bitmap);
        terrain_bitmap = bitmap;
        terrain_drawn_size = size;
        terrain_failed_size = 0;
        terrain_drawn_version = a->terrain_version;
        terrain_drawn_arena = a;
    }
    HDC mem = CreateCompatibleDC(hdc);
    if(mem == NULL){
        fprintf(stderr, "Gelaende-Zeichenflaeche konnte nicht angelegt werden\n");
        return;
    }
    HGDIOBJ old = SelectObject(mem, terrain_bitmap);
    BitBlt(hdc, WINDOW_PADDING, WINDOW_PADDING, arena_view.size, arena_view.size, mem, 0, 0, SRCCOPY);
    SelectObject(mem, old);
    DeleteDC(mem);
}

static void draw_speed_slider(HDC hdc){
    HPEN track_pen = CreatePen(PS_SOLID, 3, RGB(90, 90, 90));
    HGDIOBJ old_pen = SelectObject(hdc, track_pen);
    MoveToEx(hdc, SLIDER_X0, SLIDER_Y, NULL);
    LineTo(hdc, SLIDER_X1, SLIDER_Y);
    static const struct { double speed; const char* label; } ticks[] = {{0.1, "0.1x"}, {1.0, "1x"}, {10.0, "10x"}, {100.0, "100x"}};
    for(int i = 0; i < 4; i++){
        int x = slider_x_for_speed(ticks[i].speed);
        MoveToEx(hdc, x, SLIDER_Y - 6, NULL);
        LineTo(hdc, x, SLIDER_Y + 6);
        TextOutA(hdc, x - 10, SLIDER_Y + 12, ticks[i].label, (int)strlen(ticks[i].label));
    }
    SelectObject(hdc, old_pen);
    DeleteObject(track_pen);

    HBRUSH knob_brush = CreateSolidBrush(RGB(40, 120, 220));
    HGDIOBJ old_brush = SelectObject(hdc, knob_brush);
    int knob_x = slider_x_for_speed(view_speed);
    Ellipse(hdc, knob_x - 9, SLIDER_Y - 9, knob_x + 9, SLIDER_Y + 9);
    SelectObject(hdc, old_brush);
    DeleteObject(knob_brush);

    char label[96];
    snprintf(label, sizeof(label), "Wiedergabe-Geschwindigkeit: %.2fx (%.0f Steps/s)", view_speed, SPEED_STEPS_PER_SECOND * view_speed);
    TextOutA(hdc, SLIDER_X0, SLIDER_Y - 40, label, (int)strlen(label));
}

static void draw_arrow(HDC hdc, int cx, int cy, double dx, double dy, int length_px, int width, COLORREF color){
    double len = sqrt(dx * dx + dy * dy);
    if(len < 1e-9) return;
    double ux = dx / len, uy = dy / len;
    int ex = cx + (int)(ux * length_px + 0.5);
    int ey = cy + (int)(uy * length_px + 0.5);
    HPEN pen = CreatePen(PS_SOLID, width, color);
    HGDIOBJ old_pen = SelectObject(hdc, pen);
    MoveToEx(hdc, cx, cy, NULL);
    LineTo(hdc, ex, ey);
    // Pfeilspitze
    double back = 10.0, spread = 0.45;
    double bx = ex - ux * back, by = ey - uy * back;
    MoveToEx(hdc, ex, ey, NULL);
    LineTo(hdc, (int)(bx - uy * back * spread + 0.5), (int)(by + ux * back * spread + 0.5));
    MoveToEx(hdc, ex, ey, NULL);
    LineTo(hdc, (int)(bx + uy * back * spread + 0.5), (int)(by - ux * back * spread + 0.5));
    SelectObject(hdc, old_pen);
    DeleteObject(pen);
}

// Die AgentPOV-Ansicht: in der Mitte der gewaehlte Agent, um ihn herum der Sichtkreis.
// Punkte = die bis zu 5 Nachbarn, die sein Netz wirklich als Input bekommt (Linien zur Mitte).
// Fetter Pfeil = Wunschgeschwindigkeit (Netz-Output), duenner blauer Pfeil = aktuelle Geschwindigkeit.
static void draw_agent_pov(HDC hdc, const arena* a){
    int i = app.selected_agent;
    if(i < 0 || i >= a->count_agents) return;
    if(a->agents[i].tot) return;

    int cx = POV_X0 + POV_SIZE / 2;
    int cy = POV_Y0 + POV_SIZE / 2;
    int r = POV_SIZE / 2 - 16;
    double sight = sim_sight_radius(a, i);
    // Everything-Mode: Eingang ist die ganze Arena -> Skala = Arena-Diagonale.
    double range = a->cfg.everything_mode ? a->cfg.border_length * 1.4142135623730951 : sight;
    double scale = (double)r / range;

    // Panel-Hintergrund
    fill_round_rect(hdc, POV_X0 - 8, POV_Y0 - 34, POV_X0 + POV_SIZE + 8, POV_Y0 + POV_SIZE + 30, 10, RGB(245, 245, 245), RGB(160, 160, 160));

    int saved = SaveDC(hdc);
    IntersectClipRect(hdc, POV_X0, POV_Y0, POV_X0 + POV_SIZE, POV_Y0 + POV_SIZE);

    // Sichtkreis
    HPEN circle_pen = CreatePen(PS_SOLID, 1, RGB(150, 150, 150));
    HGDIOBJ old_pen = SelectObject(hdc, circle_pen);
    HGDIOBJ old_brush = SelectObject(hdc, GetStockObject(NULL_BRUSH));
    Ellipse(hdc, cx - r, cy - r, cx + r, cy + r);
    SelectObject(hdc, old_brush);
    SelectObject(hdc, old_pen);
    DeleteObject(circle_pen);

    // Arena-Waende innerhalb des Sichtkreises (Wandabstaende sind Input 20-23)
    HPEN wall_pen = CreatePen(PS_SOLID, 2, RGB(60, 60, 60));
    old_pen = SelectObject(hdc, wall_pen);
    double wx[2] = {cx - a->agents[i].pos[0] * scale, cx + (a->cfg.border_length - a->agents[i].pos[0]) * scale};
    for(int k = 0; k < 2; k++){
        if(wx[k] >= POV_X0 - 2 && wx[k] <= POV_X0 + POV_SIZE + 2){
            MoveToEx(hdc, (int)wx[k], POV_Y0, NULL);
            LineTo(hdc, (int)wx[k], POV_Y0 + POV_SIZE);
        }
    }
    double wy[2] = {cy - a->agents[i].pos[1] * scale, cy + (a->cfg.border_length - a->agents[i].pos[1]) * scale};
    for(int k = 0; k < 2; k++){
        if(wy[k] >= POV_Y0 - 2 && wy[k] <= POV_Y0 + POV_SIZE + 2){
            MoveToEx(hdc, POV_X0, (int)wy[k], NULL);
            LineTo(hdc, POV_X0 + POV_SIZE, (int)wy[k]);
        }
    }
    SelectObject(hdc, old_pen);
    DeleteObject(wall_pen);

    // Wahrgenommene Nachbarn: normal die 5 Input-Slots (schwarze Punkte, Linie zur Mitte);
    // im Everything-Mode alle lebenden Agenten als Punkte (rot = Hunter, blau = Prey), ohne Linien.
    if(a->cfg.everything_mode){
        for(int o = 0; o < a->count_agents; o++){
            if(o == i || (sim_is_prey(a, o) && a->agents[o].tot)) continue;
            int ox = cx + (int)((a->agents[o].pos[0] - a->agents[i].pos[0]) * scale + 0.5);
            int oy = cy + (int)((a->agents[o].pos[1] - a->agents[i].pos[1]) * scale + 0.5);
            if(ox < POV_X0 || ox > POV_X0 + POV_SIZE || oy < POV_Y0 || oy > POV_Y0 + POV_SIZE) continue;
            HBRUSH dot = CreateSolidBrush(sim_is_hunter(a, o) ? RGB(170, 50, 40) : RGB(50, 60, 170));
            old_brush = SelectObject(hdc, dot);
            Ellipse(hdc, ox - 4, oy - 4, ox + 4, oy + 4);
            SelectObject(hdc, old_brush);
            DeleteObject(dot);
        }
    } else {
    int idx[NN_NEIGHBOURS];
    double dist[NN_NEIGHBOURS];
    sim_visible_neighbours(a, a->agents, i, idx, dist);
    for(int k = 0; k < NN_NEIGHBOURS; k++){
        int o = idx[k];
        if(o < 0) continue;
        int ox = cx + (int)((a->agents[o].pos[0] - a->agents[i].pos[0]) * scale + 0.5);
        int oy = cy + (int)((a->agents[o].pos[1] - a->agents[i].pos[1]) * scale + 0.5);
        draw_line(hdc, cx, cy, ox, oy, RGB(40, 40, 40));
        HBRUSH dot = CreateSolidBrush(RGB(30, 30, 30));
        old_brush = SelectObject(hdc, dot);
        Ellipse(hdc, ox - 5, oy - 5, ox + 5, oy + 5);
        SelectObject(hdc, old_brush);
        DeleteObject(dot);
    }
    }

    // Pfeile: Wunschrichtung (Netz-Output) und aktuelle Geschwindigkeit
    if(a->step_active[i]){
        double wish_x = a->step_mean[i][0];
        double wish_y = a->step_mean[i][1];
        draw_arrow(hdc, cx, cy, wish_x, wish_y, (int)(0.42 * r), 3, RGB(0, 120, 40));
        double ms = sim_max_speed(a, i);
        draw_arrow(hdc, cx, cy, a->agents[i].vel[0] / ms, a->agents[i].vel[1] / ms, (int)(0.30 * r), 1, RGB(60, 110, 220));
    }

    // Der Agent selbst in der Mitte
    COLORREF color = agent_color(a, i);
    HBRUSH brush = CreateSolidBrush(color);
    HPEN pen = CreatePen(PS_SOLID, 1, RGB(0, 0, 0));
    old_brush = SelectObject(hdc, brush);
    old_pen = SelectObject(hdc, pen);
    Ellipse(hdc, cx - 8, cy - 8, cx + 8, cy + 8);
    SelectObject(hdc, old_brush);
    SelectObject(hdc, old_pen);
    DeleteObject(brush);
    DeleteObject(pen);

    RestoreDC(hdc, saved);

    // Beschriftung
    wchar_t text[160];
    swprintf(text, 160, L"Agent #%d (%s)  |  Score %.3f  |  Sippe %d",
             i, sim_is_hunter(a, i) ? L"Hunter" : L"Prey", a->agents[i].score, sim_brain_slot(a, i));
    put_text(hdc, POV_X0, POV_Y0 - 28, font_bold, RGB(20, 20, 20), ALIGN_LEFT, text);
    put_text(hdc, POV_X0, POV_Y0 + POV_SIZE + 8, font_small, RGB(80, 80, 80), ALIGN_LEFT,
             a->step_active[i] ? L"gruener Pfeil = Wunschrichtung (Netz), blauer = aktuelle Geschwindigkeit"
                               : L"keine Aktion in diesem Step");
}

static void draw_arena(arena* a, int epoch, int step){
    HDC hdc = GetDC(render_window);
    RECT rect;
    GetClientRect(render_window, &rect);

    HBRUSH background = CreateSolidBrush(RGB(220, 220, 220));
    FillRect(hdc, &rect, background);
    DeleteObject(background);
    draw_terrain(hdc, a);

    HPEN border_pen = CreatePen(PS_SOLID, 3, RGB(0, 0, 0));
    HGDIOBJ old_pen = SelectObject(hdc, border_pen);
    HGDIOBJ old_brush = SelectObject(hdc, GetStockObject(NULL_BRUSH));
    Rectangle(hdc, WINDOW_PADDING, WINDOW_PADDING, WINDOW_PADDING + arena_view.size, WINDOW_PADDING + arena_view.size);
    SelectObject(hdc, old_brush);
    SelectObject(hdc, old_pen);
    DeleteObject(border_pen);

    for(int i = 0; i < a->count_agents; i++){
        if(a->agents[i].tot) continue;

        COLORREF color = agent_color(a, i);
        HBRUSH brush = CreateSolidBrush(color);
        HPEN pen = CreatePen(PS_SOLID, 1, color);
        old_brush = SelectObject(hdc, brush);
        old_pen = SelectObject(hdc, pen);

        int x = world_to_screen(a, a->agents[i].pos[0]);
        int y = world_to_screen(a, a->agents[i].pos[1]);
        int r = (int)((a->cfg.body_radius / a->cfg.border_length) * (double)arena_view.size);
        if(r < 4) r = 4;

        Ellipse(hdc, x - r, y - r, x + r, y + r);

        SelectObject(hdc, old_brush);
        SelectObject(hdc, old_pen);
        DeleteObject(brush);
        DeleteObject(pen);

        // Energie-Balken ueber dem Hunter (Regel Energie)
        if(a->cfg.rule_energy && sim_is_hunter(a, i)){
            RECT bar_bg = {x - r, y - r - 7, x + r, y - r - 3};
            RECT bar = {x - r, y - r - 7, x - r + (int)(2.0 * r * a->agents[i].energy + 0.5), y - r - 3};
            HBRUSH bg = CreateSolidBrush(RGB(60, 60, 60));
            HBRUSH fg = CreateSolidBrush(a->agents[i].energy > 0.25 ? RGB(40, 200, 70) : RGB(230, 120, 30));
            FillRect(hdc, &bar_bg, bg);
            FillRect(hdc, &bar, fg);
            DeleteObject(bg);
            DeleteObject(fg);
        }

        if(i == app.selected_agent){
            HPEN highlight = CreatePen(PS_SOLID, 3, RGB(0, 220, 60));
            old_pen = SelectObject(hdc, highlight);
            old_brush = SelectObject(hdc, GetStockObject(NULL_BRUSH));
            Ellipse(hdc, x - r - 4, y - r - 4, x + r + 4, y + r + 4);
            SelectObject(hdc, old_pen);
            SelectObject(hdc, old_brush);
            DeleteObject(highlight);
        }
    }

    char info[128];
    snprintf(info, sizeof(info), "Epoche: %d | Step: %d | Rekord: %.4f", epoch, step, a->record_hunter_score);
    SetBkMode(hdc, TRANSPARENT);
    TextOutA(hdc, 10, 10, info, (int)strlen(info));
    if(app.selected_agent >= 0) draw_agent_pov(hdc, a);
    draw_speed_slider(hdc);
    arena_resize_draw(hdc, &arena_view);

    ReleaseDC(render_window, hdc);
}

static LRESULT CALLBACK arena_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam){
    if(msg == WM_CLOSE || msg == WM_DESTROY){
        if(msg == WM_DESTROY){
            if(terrain_bitmap) DeleteObject(terrain_bitmap);
            terrain_bitmap = NULL;
            terrain_drawn_arena = NULL;
            terrain_drawn_size = 0;
            terrain_drawn_version = -1;
            terrain_failed_size = 0;
            if(render_window == hwnd) render_window = NULL;
        }
        app.render_running = false;
        ShowWindow(hwnd, SW_HIDE);
        PostQuitMessage(0);
        return 0;
    }
    if(msg == WM_KEYDOWN && wparam == VK_RETURN){
        app.skip_current_epoch = true;
        return 0;
    }
    if(msg == WM_ERASEBKGND) return 1;
    if(msg == WM_GETMINMAXINFO){
        arena_resize_min_track(hwnd, (MINMAXINFO*)lparam, ARENA_PANEL_WIDTH);
        return 0;
    }
    if(msg == WM_SIZE){
        if(wparam != SIZE_MINIMIZED){
            RECT r;
            GetClientRect(hwnd, &r);
            arena_resize_fit(&arena_view, r.right, r.bottom, ARENA_PANEL_WIDTH);
            pov_size = r.bottom - POV_Y0 - 40;
            if(pov_size > 640) pov_size = 640;
            if(pov_size < 40) pov_size = 40;
            arena_dirty = true;
        }
        return 0;
    }
    if(msg == WM_SETCURSOR && LOWORD(lparam) == HTCLIENT){
        POINT p;
        GetCursorPos(&p);
        ScreenToClient(hwnd, &p);
        if(arena_view.dragging || arena_resize_hit(&arena_view, p.x, p.y)){
            SetCursor(LoadCursorW(NULL, (LPCWSTR)IDC_SIZENWSE));
            return TRUE;
        }
    }
    if(msg == WM_PAINT){
        PAINTSTRUCT ps;
        BeginPaint(hwnd, &ps);
        EndPaint(hwnd, &ps);
        arena_dirty = true;
        return 0;
    }
    if(msg == WM_MOUSEMOVE){
        if(arena_view.dragging){
            RECT r;
            GetClientRect(hwnd, &r);
            arena_resize_move(&arena_view, (short)LOWORD(lparam), (short)HIWORD(lparam), r.right, r.bottom, ARENA_PANEL_WIDTH);
            arena_dirty = true;
        } else if(slider_dragging) slider_set_from_x((int)(short)LOWORD(lparam));
        return 0;
    }
    if(msg == WM_LBUTTONDOWN){
        int mx = (int)(short)LOWORD(lparam);
        int my = (int)(short)HIWORD(lparam);
        if(arena_resize_begin(&arena_view, mx, my)){
            SetCapture(hwnd);
            return 0;
        }
        if(slider_hit(mx, my)){
            slider_dragging = true;
            SetCapture(hwnd);
            slider_set_from_x(mx);
            return 0;
        }
        // Klick in die Arena waehlt den naechsten Agenten fuer die AgentPOV-Ansicht.
        arena* a = app.a;
        if(a != NULL && mx >= WINDOW_PADDING && mx <= WINDOW_PADDING + arena_view.size
           && my >= WINDOW_PADDING && my <= WINDOW_PADDING + arena_view.size){
            double wx = ((double)(mx - WINDOW_PADDING) / (double)arena_view.size) * a->cfg.border_length;
            double wy = ((double)(my - WINDOW_PADDING) / (double)arena_view.size) * a->cfg.border_length;
            double best = a->cfg.border_length * 0.04; // Klickradius ~3% der Arena
            int pick = -1;
            for(int i = 0; i < a->count_agents; i++){
                if(a->agents[i].tot) continue;
                double dx = a->agents[i].pos[0] - wx;
                double dy = a->agents[i].pos[1] - wy;
                double d = sqrt(dx * dx + dy * dy);
                if(d < best){ best = d; pick = i; }
            }
            app.selected_agent = pick;  // -1 = Klick ins Leere loescht die Auswahl
            if(pick >= 0) app.selected_is_hunter = sim_is_hunter(a, pick) ? 1 : 0;
            arena_dirty = true;
        }
        return 0;
    }
    if(msg == WM_LBUTTONUP){
        if(arena_view.dragging || slider_dragging){
            arena_view.dragging = false;
            slider_dragging = false;
            ReleaseCapture();
        }
        return 0;
    }
    if(msg == WM_CAPTURECHANGED){
        arena_view.dragging = false;
        slider_dragging = false;
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

static bool init_render_window(void){
    if(render_window != NULL) return app.render_running;

    if(!register_window_class(L"AgentArenaWindow", arena_proc)) return false;
    init_fonts();

    render_window = CreateWindowExW(
        0,
        L"AgentArenaWindow",
        L"Agent Arena",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        WINDOW_WIDTH,
        WINDOW_HEIGHT,
        NULL,
        NULL,
        GetModuleHandleW(NULL),
        NULL
    );

    return render_window != NULL;
}

// Wird einmal pro Simulationsschritt aufgerufen. Zeichnet (hoechstens MAX_FRAME_RATE mal pro Sekunde) und wartet
// dann bis zum Zeitpunkt des naechsten Schritts; der Zeitplan summiert sich auf, kurze Verzoegerungen gleichen sich aus.
void view_arena_frame(arena* a, int epoch, int step){
    if(!app.render_running || !init_render_window()) return;
    last_draw_epoch = epoch;
    last_draw_step = step;
    process_window_messages();
    if(!app.render_running) return;
    app_fix_selection(a, false);  // z.B. ausgewaehltes Prey gefangen -> anderes Prey zeigen

    static double next_step_time = 0.0;
    static double last_draw_time = 0.0;
    double now = now_seconds();
    double step_time = 1.0 / (SPEED_STEPS_PER_SECOND * view_speed);
    if(next_step_time < now - 0.1) next_step_time = now;
    if(arena_dirty || step_time >= 1.0 / MAX_FRAME_RATE || now - last_draw_time >= 1.0 / MAX_FRAME_RATE){
        draw_arena(a, epoch, step);
        arena_dirty = false;
        last_draw_time = now_seconds();
    }
    next_step_time += step_time;
    while(app.render_running){
        now = now_seconds();
        if(now >= next_step_time) break;
        process_window_messages();
        if(arena_dirty){
            draw_arena(a, last_draw_epoch, last_draw_step);
            arena_dirty = false;
            last_draw_time = now_seconds();
        }
        double current_step_time = 1.0 / (SPEED_STEPS_PER_SECOND * view_speed);
        if(next_step_time - now > current_step_time) next_step_time = now + current_step_time;
        if(next_step_time - now_seconds() > 0.002) Sleep(1);
    }
}
