#include <stdio.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <windows.h>
#include "Config.h"
#include "Simulation.h"
#include "Training.h"
#include "Render.h"

static HWND render_window = NULL;
bool render_running = true;
bool skip_current_epoch = false;
bool force_render = false;
static bool v_prev_state = false;
bool mouse_left_held = false;
int mouse_screen_x = 0;
int mouse_screen_y = 0;
int controlled_prey_index = -1;
bool mouse_right_held = false;

static void toggle_render_mode(void){
    force_render = !force_render;
    if(force_render){
        printf("  [V] Rendering aktiviert\n");
    } else {
        render_start_epoch = 2000000000;
        skip_current_epoch = true;
        printf("  [V] Fast Training aktiviert\n");
    }
}

void process_global_hotkeys(void){
    bool v_now = (GetAsyncKeyState('V') & 0x8000) != 0;
    if(v_now && !v_prev_state) toggle_render_mode();
    v_prev_state = v_now;
}


#define L(x) L##x
#define WIDE(str) L##str

static HWND dashboard_window = NULL;
static int dashboard_epoch = 0;
static int dashboard_step = 0;

static void close_render(void){
    render_running = false;
    PostQuitMessage(0);
}

static int arena_screen_to_world_x(int screen_x){
    double wx = ((double)(screen_x - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
    return clamp(wx, BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
}

static LRESULT CALLBACK window_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam){
    if(msg == WM_CLOSE){
        close_render();
        return 0;
    }
    if(hwnd != render_window) return DefWindowProc(hwnd, msg, wparam, lparam);
    if(msg == WM_DESTROY){
        render_running = false;
        PostQuitMessage(0);
        return 0;
    }
    if(msg == WM_KEYDOWN && wparam == VK_RETURN){
        skip_current_epoch = true;
        return 0;
    }
    if(msg == WM_KEYDOWN && wparam == 'V'){
        toggle_render_mode();
        v_prev_state = true;
        return 0;
    }
    if(msg == WM_KEYDOWN && wparam == 'C'){
        prey_only_mode = !prey_only_mode;
        return 0;
    }
    if(msg == WM_MOUSEMOVE){
        mouse_screen_x = (int)(short)LOWORD(lparam);
        mouse_screen_y = (int)(short)HIWORD(lparam);
        return 0;
    }
    if(msg == WM_LBUTTONDOWN){
        mouse_left_held = true;
        mouse_screen_x = (int)(short)LOWORD(lparam);
        mouse_screen_y = (int)(short)HIWORD(lparam);
        if(prey_only_mode){
            double wy = ((double)(mouse_screen_y - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
            double best = 1e30;
            controlled_prey_index = -1;
            for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
                if(agents[i].tot) continue;
                double dx = agents[i].pos[0] - arena_screen_to_world_x(mouse_screen_x);
                double dy = agents[i].pos[1] - wy;
                double d = sqrt(dx*dx + dy*dy);
                if(d < best){ best = d; controlled_prey_index = i; }
            }
        }
        return 0;
    }
    if(msg == WM_LBUTTONUP){
        mouse_left_held = false;
        controlled_prey_index = -1;
        return 0;
    }
    if(msg == WM_RBUTTONDOWN){
        mouse_right_held = true;
        return 0;
    }
    if(msg == WM_RBUTTONUP){
        mouse_right_held = false;
        return 0;
    }
    return DefWindowProc(hwnd, msg, wparam, lparam);
}

static HINSTANCE window_instance(void){
    static HINSTANCE instance = NULL;
    if(instance == NULL) instance = GetModuleHandle(NULL);
    return instance;
}

static bool register_window_class(const wchar_t* class_name, WNDPROC proc){
    WNDCLASSW wc = {0};
    wc.lpfnWndProc = proc;
    wc.hInstance = window_instance();
    wc.lpszClassName = class_name;
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    return RegisterClassW(&wc) != 0 || GetLastError() == ERROR_CLASS_ALREADY_EXISTS;
}


static void process_window_messages(void);
void render_init_dashboard(void);

static void process_window_messages(void){
    MSG msg;
    while(PeekMessage(&msg, NULL, 0, 0, PM_REMOVE)){
        TranslateMessage(&msg);
        DispatchMessage(&msg);
    }
}

typedef struct chart_series{
    const wchar_t* label;
    const double* data;
    COLORREF color;
    bool visible;
} chart_series;

typedef struct dashboard_style{
    COLORREF background;
    COLORREF panel;
    COLORREF border;
    COLORREF grid;
    COLORREF text;
    COLORREF text_dim;
    COLORREF accent;
} dashboard_style;

static const dashboard_style dark_style = {
    RGB(24, 27, 34),
    RGB(31, 35, 45),
    RGB(55, 61, 76),
    RGB(46, 51, 64),
    RGB(224, 228, 238),
    RGB(148, 156, 176),
    RGB(90, 170, 255)
};

static void select_color(HDC hdc, COLORREF color){
    SetTextColor(hdc, color);
    SetBkColor(hdc, color);
}

static void draw_text(HDC hdc, int x, int y, const wchar_t* text, COLORREF color){
    select_color(hdc, color);
    TextOutW(hdc, x, y, text, (int)wcslen(text));
}

static void draw_number_text(HDC hdc, int x, int y, double value, const wchar_t* format, COLORREF color){
    wchar_t buffer[64];
    swprintf(buffer, 64, format, value);
    draw_text(hdc, x, y, buffer, color);
}

static void draw_pill(HDC hdc, int x, int y, int width, const wchar_t* label, COLORREF color){
    HBRUSH fill = CreateSolidBrush(color);
    HBRUSH old_brush = (HBRUSH)SelectObject(hdc, fill);
    HPEN pen = CreatePen(PS_SOLID, 1, color);
    HPEN old_pen = (HPEN)SelectObject(hdc, pen);
    int text_width = (int)ceil(wcslen(label) * 6.6);
    int height = 18;
    int pill_width = width > text_width + 14 ? width : text_width + 14;
    RoundRect(hdc, x, y, x + pill_width, y + height, 10, 10);
    SelectObject(hdc, GetStockObject(NULL_BRUSH));
    select_color(hdc, dark_style.background);
    TextOutW(hdc, x + 7, y + 2, label, (int)wcslen(label));
    SelectObject(hdc, old_brush);
    SelectObject(hdc, old_pen);
    DeleteObject(fill);
    DeleteObject(pen);
}

static void chart_range(const chart_series* series, int series_count, double* min_value, double* max_value){
    double lo = 1e30;
    double hi = -1e30;
    for(int s = 0; s < series_count; s++){
        if(!series[s].visible) continue;
        const double* data = series[s].data;
        for(int i = 0; i < capt_history_count; i++){
            if(data[i] < lo) lo = data[i];
            if(data[i] > hi) hi = data[i];
        }
    }
    if(!(lo < hi)){
        lo = 0.0;
        hi = 1.0;
    }
    double pad = 0.05 * (hi - lo);
    *min_value = lo - pad;
    *max_value = hi + pad;
}

static void draw_chart(HDC hdc, int left, int top, int width, int height, const wchar_t* title,
                       const chart_series* series, int series_count){
    double min_value, max_value;
    chart_range(series, series_count, &min_value, &max_value);
    int visible_count = capt_history_count;
    int start = 0;
    int plot_left = left + 8;
    int plot_top = top + 26;
    int legend_top = top + 8;
    int plot_width = width - 16;
    int plot_height = height - 50;
    int plot_bottom = plot_top + plot_height;
    int zero_y = plot_top + plot_height - (int)((0.0 - min_value) / (max_value - min_value) * plot_height);
    zero_y = clamp(zero_y, plot_top, plot_bottom);

    HBRUSH panel = CreateSolidBrush(dark_style.panel);
    HBRUSH old_brush = (HBRUSH)SelectObject(hdc, panel);
    HPEN border = CreatePen(PS_SOLID, 1, dark_style.border);
    HPEN old_pen = (HPEN)SelectObject(hdc, border);
    Rectangle(hdc, left, top, left + width, top + height);
    SelectObject(hdc, old_brush);
    SelectObject(hdc, old_pen);
    DeleteObject(panel);
    DeleteObject(border);

    draw_text(hdc, left + 10, top + 7, title, dark_style.text);

    int legend_x = plot_left;
    for(int s = 0; s < series_count; s++){
        if(!series[s].visible) continue;
        HPEN line = CreatePen(PS_SOLID, 2, series[s].color);
        old_pen = (HPEN)SelectObject(hdc, line);
        MoveToEx(hdc, legend_x, legend_top + 4, NULL);
        LineTo(hdc, legend_x + 16, legend_top + 4);
        SelectObject(hdc, old_pen);
        DeleteObject(line);
        draw_text(hdc, legend_x + 20, legend_top - 2, series[s].label, dark_style.text_dim);
        legend_x += 20 + (int)(wcslen(series[s].label) * 6.6) + 16;
    }

    HPEN grid = CreatePen(PS_SOLID, 1, dark_style.grid);
    old_pen = (HPEN)SelectObject(hdc, grid);
    for(int g = 1; g < 4; g++){
        int y = plot_top + plot_height * g / 4;
        MoveToEx(hdc, plot_left, y, NULL);
        LineTo(hdc, plot_left + plot_width, y);
    }
    MoveToEx(hdc, plot_left, plot_bottom, NULL);
    LineTo(hdc, plot_left + plot_width, plot_bottom);
    if(min_value < 0.0 && max_value > 0.0){
        HPEN zero = CreatePen(PS_SOLID, 1, dark_style.border);
        HPEN prev = (HPEN)SelectObject(hdc, zero);
        MoveToEx(hdc, plot_left, zero_y, NULL);
        LineTo(hdc, plot_left + plot_width, zero_y);
        SelectObject(hdc, prev);
        DeleteObject(zero);
    }
    SelectObject(hdc, old_pen);
    DeleteObject(grid);

    if(capt_history_count > 0){
        double points = (double)(visible_count - 1);
        if(points < 1.0) points = 1.0;
        for(int s = 0; s < series_count; s++){
            if(!series[s].visible) continue;
            const double* data = series[s].data;
            HPEN line = CreatePen(PS_SOLID, 2, series[s].color);
            old_pen = (HPEN)SelectObject(hdc, line);
            HBRUSH none = (HBRUSH)SelectObject(hdc, GetStockObject(NULL_BRUSH));
            MoveToEx(hdc, plot_left, plot_bottom - (int)((data[start] - min_value) / (max_value - min_value) * plot_height), NULL);
            for(int i = 1; i < visible_count; i++){
                double value = data[start + i];
                int x = plot_left + (int)((double)i / points * plot_width);
                int y = plot_bottom - (int)((value - min_value) / (max_value - min_value) * plot_height);
                LineTo(hdc, x, y);
            }
            SelectObject(hdc, none);
            SelectObject(hdc, old_pen);
            DeleteObject(line);
        }
    }

    draw_number_text(hdc, plot_left, plot_top + 2, max_value, L"%.3g", dark_style.text_dim);
    draw_number_text(hdc, plot_left, plot_bottom - 14, min_value, L"%.3g", dark_style.text_dim);
    wchar_t epoch_label[64];
    swprintf(epoch_label, 64, L"Epoche %d", capt_history_count);
    draw_text(hdc, plot_left + plot_width - (int)wcslen(epoch_label) * 6, plot_top + 2, epoch_label, dark_style.text_dim);

    int footer_y = top + height - 14;
    int fx = left + 10;
    for(int s = 0; s < series_count; s++){
        if(!series[s].visible) continue;
        int label_w = (int)(wcslen(series[s].label) * 6.6) + 12;
        draw_text(hdc, fx, footer_y, series[s].label, series[s].color);
        draw_text(hdc, fx + label_w - 6, footer_y, L":", dark_style.text_dim);
        draw_number_text(hdc, fx + label_w + 6, footer_y, series[s].data[capt_history_count - 1], L"%.4g", dark_style.text);
        fx += label_w + 80;
    }
}

static LRESULT CALLBACK dashboard_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam){
    switch(msg){
    case WM_CLOSE:
        close_render();
        return 0;
    case WM_SIZE:
        InvalidateRect(hwnd, NULL, TRUE);
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);
        RECT client;
        GetClientRect(hwnd, &client);
        int client_w = client.right - client.left;
        int client_h = client.bottom - client.top;
        HDC mem_dc = CreateCompatibleDC(hdc);
        HBITMAP bitmap = CreateCompatibleBitmap(hdc, client_w, client_h);
        HGDIOBJ old_bitmap = SelectObject(mem_dc, bitmap);

        HBRUSH background = CreateSolidBrush(dark_style.background);
        HBRUSH old_brush = (HBRUSH)SelectObject(mem_dc, background);
        HPEN pen = CreatePen(PS_SOLID, 1, dark_style.background);
        HPEN old_pen = (HPEN)SelectObject(mem_dc, pen);
        Rectangle(mem_dc, 0, 0, client_w, client_h);
        SelectObject(mem_dc, old_brush);
        SelectObject(mem_dc, old_pen);
        DeleteObject(background);
        DeleteObject(pen);

        static double scaled_prey_history[MAX_EPOCH_HISTORY];
        static double loss_history_a[MAX_EPOCH_HISTORY];
        static double loss_history_c[MAX_EPOCH_HISTORY];
        static double steps_history[MAX_EPOCH_HISTORY];
        static double rl_history[MAX_EPOCH_HISTORY];
        static double seconds_history[MAX_EPOCH_HISTORY];
        for(int i = 0; i < capt_history_count; i++){
            scaled_prey_history[i] = prey_hof_avg_history[i] * prey_hof_graph_scale;
            loss_history_a[i] = 0.0;
            loss_history_c[i] = 0.0;
            steps_history[i] = 0.0;
            rl_history[i] = 0.0;
            seconds_history[i] = 0.0;
        }

        int header_h = 74;
        HBRUSH header_brush = CreateSolidBrush(dark_style.panel);
        old_brush = (HBRUSH)SelectObject(mem_dc, header_brush);
        pen = CreatePen(PS_SOLID, 1, dark_style.border);
        old_pen = (HPEN)SelectObject(mem_dc, pen);
        Rectangle(mem_dc, 10, 10, client_w - 10, header_h);
        SelectObject(mem_dc, old_brush);
        SelectObject(mem_dc, old_pen);
        DeleteObject(header_brush);
        DeleteObject(pen);

        draw_text(mem_dc, 22, 18, L"HunterPrey Dashboard", dark_style.text);
        wchar_t info[256];
        swprintf(info, 256, L"Epoche %d  |  Step %d  |  Rekord %.4f  |  Hunter-AVG %.4f  |  Prey-AVG %.4f",
                 dashboard_epoch, dashboard_step, agents_per_time, last_epoch_hof_avg, last_epoch_prey_hof_avg);
        draw_text(mem_dc, 22, 40, info, dark_style.text_dim);
        swprintf(info, 256, L"ActorLoss %.4f  |  CriticLoss %.4f  |  Updates %d  |  Alive %d",
                 last_epoch_actor_loss, last_epoch_critic_loss, last_epoch_rl_updates, alive_prey);
        draw_text(mem_dc, 22, 56, info, dark_style.text_dim);

        int pill_x = client_w - 40;
        if(last_epoch_culled){
            pill_x -= 120;
            draw_pill(mem_dc, pill_x, 20, 110, L"Hunter MERZ", RGB(255, 96, 96));
        }
        if(last_epoch_prey_culled){
            pill_x -= 120;
            draw_pill(mem_dc, pill_x, 20, 110, L"Prey MERZ", RGB(255, 170, 80));
        }
        if(prey_only_mode){
            pill_x -= 130;
            draw_pill(mem_dc, pill_x, 20, 120, L"PREY-ONLY", RGB(90, 170, 255));
        }
        pill_x -= 140;
        draw_pill(mem_dc, pill_x, 20, 130, L"V = Rendering", dark_style.accent);

        int top = header_h + 22;
        int gap = 12;
        int cols = client_w >= 1100 ? 3 : 2;
        int cell_w = (client_w - 20 - gap * (cols - 1)) / cols;
        int cell_h = 250;
        if(client_w >= 1100) cell_h = (client_h - top - 12 - gap) / 2;

        chart_series captures[] = {
            {L"Rekord", capt_history, RGB(240, 200, 80), true},
            {L"Hunter-AVG", hof_avg_history, RGB(90, 220, 140), true},
            {L"Prey-AVG", scaled_prey_history, RGB(110, 180, 255), true},
        };
        chart_series hunter_vs_prey[] = {
            {L"Hunter-AVG", hof_avg_history, RGB(90, 220, 140), true},
            {L"Prey-AVG", scaled_prey_history, RGB(110, 180, 255), true},
        };
        chart_series losses[] = {
            {L"ActorLoss", loss_history_a, RGB(255, 140, 170), false},
            {L"CriticLoss", loss_history_c, RGB(255, 200, 90), false},
        };
        chart_series steps[] = {
            {L"Steps", steps_history, RGB(150, 150, 255), false},
        };
        chart_series rl[] = {
            {L"Updates", rl_history, RGB(90, 230, 220), false},
        };
        chart_series seconds[] = {
            {L"Sekunden", seconds_history, RGB(230, 150, 230), false},
        };

        draw_chart(mem_dc, 10, top, cell_w, cell_h, L"Scores", captures, 3);
        draw_chart(mem_dc, 10 + cell_w + gap, top, cell_w, cell_h, L"Hunter vs Prey", hunter_vs_prey, 2);

        int row2 = top + cell_h + gap;
        int col3 = 10 + (cell_w + gap) * 2;
        draw_chart(mem_dc, col3, top, cell_w, cell_h, L"RL-Verluste", losses, 2);
        draw_chart(mem_dc, 10, row2, cell_w, cell_h, L"Steps pro Epoche", steps, 1);
        draw_chart(mem_dc, 10 + cell_w + gap, row2, cell_w, cell_h, L"RL-Updates pro Epoche", rl, 1);
        draw_chart(mem_dc, col3, row2, cell_w, cell_h, L"Dauer pro Epoche", seconds, 1);

        BitBlt(hdc, 0, 0, client_w, client_h, mem_dc, 0, 0, SRCCOPY);
        SelectObject(mem_dc, old_bitmap);
        DeleteObject(bitmap);
        DeleteDC(mem_dc);
        EndPaint(hwnd, &ps);
        return 0;
    }
    }
    return DefWindowProc(hwnd, msg, wparam, lparam);
}

void render_init_dashboard(void){
    if(dashboard_window != NULL || !register_window_class(L"HunterPreyDashboard", dashboard_proc)) return;
    dashboard_window = CreateWindowExW(
        0,
        L"HunterPreyDashboard",
        L"HunterPrey Dashboard",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        1400,
        860,
        NULL,
        NULL,
        window_instance(),
        NULL
    );
}

void render_dashboard(void){
    if(dashboard_window == NULL || !render_running) return;
    InvalidateRect(dashboard_window, NULL, FALSE);
    UpdateWindow(dashboard_window);
}
static bool init_render_window(void){
    if(render_window != NULL) return render_running;

    if(!register_window_class(L"AgentArenaWindow", window_proc)) return false;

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
        window_instance(),
        NULL
    );

    return render_window != NULL;
}

static int world_to_screen(double value){
    double drawable = (double)ARENA_SIZE;
    return WINDOW_PADDING + (int)((value / BORDER_LENGTH) * drawable);
}

static void render_capt_graph(HDC hdc){
    HPEN axis_pen = CreatePen(PS_SOLID, 2, RGB(0, 0, 0));
    HGDIOBJ old_pen = SelectObject(hdc, axis_pen);
    HGDIOBJ old_brush = SelectObject(hdc, GetStockObject(NULL_BRUSH));

    Rectangle(hdc, GRAPH_X, GRAPH_Y, GRAPH_X + GRAPH_WIDTH, GRAPH_Y + GRAPH_HEIGHT);

    char title[] = "Hunter-Score (gruen)";
    TextOut(hdc, GRAPH_X, GRAPH_Y - 25, title, (int)strlen(title));

    double max_value = agents_per_time;
    for(int i = 0; i < capt_history_count; i++){
        double scaled_prey_hof = prey_hof_avg_history[i] * prey_hof_graph_scale;
        if(capt_history[i] > max_value) max_value = capt_history[i];
        if(hof_avg_history[i] > max_value) max_value = hof_avg_history[i];
        if(scaled_prey_hof > max_value) max_value = scaled_prey_hof;
    }
    if(max_value < 0.1) max_value = 0.1;

    int visible_count = capt_history_count < GRAPH_WIDTH ? capt_history_count : GRAPH_WIDTH;
    int start = capt_history_count - visible_count;

    HPEN hof_avg_pen = CreatePen(PS_SOLID, 2, RGB(0, 180, 60));
    old_pen = SelectObject(hdc, hof_avg_pen);
    for(int i = 1; i < visible_count; i++){
        double v1 = hof_avg_history[start + i - 1];
        double v2 = hof_avg_history[start + i];
        int x1 = GRAPH_X + (int)(((double)(i - 1) / (double)(visible_count - 1)) * GRAPH_WIDTH);
        int x2 = GRAPH_X + (int)(((double)i / (double)(visible_count - 1)) * GRAPH_WIDTH);
        int y1 = GRAPH_Y + GRAPH_HEIGHT - (int)((v1 / max_value) * GRAPH_HEIGHT);
        int y2 = GRAPH_Y + GRAPH_HEIGHT - (int)((v2 / max_value) * GRAPH_HEIGHT);
        MoveToEx(hdc, x1, y1, NULL);
        LineTo(hdc, x2, y2);
    }

    char label[128];
    snprintf(label, sizeof(label), "max %.3f | Hunter-AVG %.3f", max_value, last_epoch_hof_avg);
    TextOut(hdc, GRAPH_X, GRAPH_Y + GRAPH_HEIGHT + 10, label, (int)strlen(label));

    SelectObject(hdc, old_brush);
    SelectObject(hdc, old_pen);
    DeleteObject(axis_pen);
    DeleteObject(hof_avg_pen);
}

void render_agents(int epoch, int step){
    if(!render_running || !init_render_window()) return;
    render_init_dashboard();
    dashboard_epoch = epoch;
    dashboard_step = step;

    process_window_messages();
    if(!render_running) return;

    HDC hdc = GetDC(render_window);
    RECT rect;
    GetClientRect(render_window, &rect);

    HBRUSH background = CreateSolidBrush(RGB(220, 220, 220));
    FillRect(hdc, &rect, background);
    DeleteObject(background);

    HPEN border_pen = CreatePen(PS_SOLID, 3, RGB(0, 0, 0));
    HGDIOBJ old_pen = SelectObject(hdc, border_pen);
    HGDIOBJ old_brush = SelectObject(hdc, GetStockObject(NULL_BRUSH));
    Rectangle(hdc, WINDOW_PADDING, WINDOW_PADDING, WINDOW_PADDING + ARENA_SIZE, WINDOW_PADDING + ARENA_SIZE);
    SelectObject(hdc, old_brush);
    SelectObject(hdc, old_pen);
    DeleteObject(border_pen);

    for(int i = 0; i < COUNT_AGENTS; i++){
        if(is_prey(i) && agents[i].tot) continue;

        bool prey_in_hunter_sight = false;
        if(is_prey(i)){
            for(int h = 0; h < HUNTER_COUNT; h++){
                if(distance_agents(h, i) <= SIGHT_RADIUS){
                    prey_in_hunter_sight = true;
                    break;
                }
            }
        }
        COLORREF color = is_hunter(i) ? RGB(0, 0, 0) : (prey_in_hunter_sight ? RGB(255, 0, 0) : RGB(120, 210, 255));
        HBRUSH brush = CreateSolidBrush(color);
        HPEN pen = CreatePen(PS_SOLID, 1, color);
        old_brush = SelectObject(hdc, brush);
        old_pen = SelectObject(hdc, pen);

        int x = world_to_screen(agents[i].pos[0]);
        int y = world_to_screen(agents[i].pos[1]);
        int r = (int)((BODY_RADIUS / BORDER_LENGTH) * (double)ARENA_SIZE);
        if(r < 4) r = 4;

        Ellipse(hdc, x - r, y - r, x + r, y + r);

        SelectObject(hdc, old_brush);
        SelectObject(hdc, old_pen);
        DeleteObject(brush);
        DeleteObject(pen);

        if(i == controlled_prey_index){
            HPEN highlight = CreatePen(PS_SOLID, 3, RGB(0, 220, 60));
            old_pen = SelectObject(hdc, highlight);
            old_brush = SelectObject(hdc, GetStockObject(NULL_BRUSH));
            Ellipse(hdc, x - r - 4, y - r - 4, x + r + 4, y + r + 4);
            SelectObject(hdc, old_pen);
            SelectObject(hdc, old_brush);
            DeleteObject(highlight);
        }
        if(is_hunter(i) && mouse_right_held){
            HPEN highlight = CreatePen(PS_SOLID, 3, RGB(255, 140, 0));
            old_pen = SelectObject(hdc, highlight);
            old_brush = SelectObject(hdc, GetStockObject(NULL_BRUSH));
            Ellipse(hdc, x - r - 4, y - r - 4, x + r + 4, y + r + 4);
            SelectObject(hdc, old_pen);
            SelectObject(hdc, old_brush);
            DeleteObject(highlight);
        }
    }

    wchar_t info[128];
    swprintf(info, sizeof(info) / sizeof(info[0]), L"Epoche: %d | Step: %d | Rekord: %.4f%s", epoch, step, agents_per_time, prey_only_mode ? L" | PREY-ONLY" : L"");
    select_color(hdc, dark_style.text);
    TextOutW(hdc, 10, 10, info, (int)wcslen(info));


    render_capt_graph(hdc);

    ReleaseDC(render_window, hdc);
    render_dashboard();
    Sleep(10);
}
