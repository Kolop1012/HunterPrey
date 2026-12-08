#include <stdio.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include "Config.h"
#include "Simulation.h"
#include "Training.h"
#include "Render.h"

static HWND render_window = NULL;
static HWND dashboard_window = NULL;
bool render_running = true;
bool skip_current_epoch = false;
bool force_render = false;
static bool v_prev_state = false;
bool mouse_left_held = false;
int mouse_screen_x = 0;
int mouse_screen_y = 0;
int controlled_prey_index = -1;
bool mouse_right_held = false;

static void pump_windows(void);

// Wiedergabe-Geschwindigkeit der Arena: 1x = SPEED_STEPS_PER_SECOND Simulationsschritte pro Sekunde. Der Regler
// (logarithmisch, SPEED_LOG_MIN..SPEED_LOG_MAX als Zehnerpotenz) bremst nur die Darstellung; die Simulation selbst
// bleibt unveraendert. Ueber der Rechengeschwindigkeit laeuft die Simulation einfach so schnell sie kann.
#define SPEED_STEPS_PER_SECOND 100.0
#define SPEED_LOG_MIN -1.3
#define SPEED_LOG_MAX 2.0
#define SLIDER_X0 (WINDOW_PADDING + ARENA_SIZE + 50)
#define SLIDER_X1 (SLIDER_X0 + 400)
#define SLIDER_Y 130
#define MAX_FRAME_RATE 60.0

static double view_speed = 1.0;
static bool slider_dragging = false;
static bool arena_dirty = false;
static int last_draw_epoch = 0;
static int last_draw_step = 0;

static double now_seconds(void){
    LARGE_INTEGER frequency, counter;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)frequency.QuadPart;
}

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
    pump_windows();
}

static LRESULT CALLBACK window_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam){
    if(msg == WM_CLOSE || msg == WM_DESTROY){
        render_running = false;
        ShowWindow(hwnd, SW_HIDE);
        PostQuitMessage(0);
        return 0;
    }
    if(msg == WM_KEYDOWN && wparam == VK_RETURN){
        skip_current_epoch = true;
        return 0;
    }
    if(msg == WM_KEYDOWN && wparam == 'C'){
        prey_only_mode = !prey_only_mode;
        return 0;
    }
    if(msg == WM_ERASEBKGND) return 1;
    if(msg == WM_PAINT){
        PAINTSTRUCT ps;
        BeginPaint(hwnd, &ps);
        EndPaint(hwnd, &ps);
        arena_dirty = true;
        return 0;
    }
    if(msg == WM_MOUSEMOVE){
        mouse_screen_x = (int)(short)LOWORD(lparam);
        mouse_screen_y = (int)(short)HIWORD(lparam);
        if(slider_dragging) slider_set_from_x(mouse_screen_x);
        return 0;
    }
    if(msg == WM_LBUTTONDOWN){
        mouse_screen_x = (int)(short)LOWORD(lparam);
        mouse_screen_y = (int)(short)HIWORD(lparam);
        if(slider_hit(mouse_screen_x, mouse_screen_y)){
            slider_dragging = true;
            SetCapture(hwnd);
            slider_set_from_x(mouse_screen_x);
            return 0;
        }
        mouse_left_held = true;
        if(prey_only_mode){
            double wx = ((double)(mouse_screen_x - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
            double wy = ((double)(mouse_screen_y - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
            double best = 1e30;
            controlled_prey_index = -1;
            for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
                if(agents[i].tot) continue;
                double dx = agents[i].pos[0] - wx;
                double dy = agents[i].pos[1] - wy;
                double d = sqrt(dx*dx + dy*dy);
                if(d < best){ best = d; controlled_prey_index = i; }
            }
        }
        return 0;
    }
    if(msg == WM_LBUTTONUP){
        if(slider_dragging){
            slider_dragging = false;
            ReleaseCapture();
            return 0;
        }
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
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

static void process_window_messages(void){
    MSG msg;
    while(PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)){
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

static bool register_window_class(const wchar_t* class_name, WNDPROC proc){
    WNDCLASSW wc = {0};
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = proc;
    wc.hInstance = GetModuleHandleW(NULL);
    wc.lpszClassName = class_name;
    wc.hCursor = LoadCursorW(NULL, (LPCWSTR)IDC_ARROW);
    return RegisterClassW(&wc) != 0 || GetLastError() == ERROR_CLASS_ALREADY_EXISTS;
}

enum {
    METRIC_BEST_HUNTER,
    METRIC_RECORD,
    METRIC_HUNTER_AVG,
    METRIC_PREY_AVG,
    METRIC_ACTOR_LOSS,
    METRIC_CRITIC_LOSS,
    METRIC_UPDATES,
    METRIC_STEPS,
    METRIC_STEP_LIMIT,
    METRIC_CATCH,
    METRIC_CATCH_VS_HOF_PREYS,
    METRIC_CATCH_HOF_HUNTERS,
    METRIC_ACTION_STD,
    METRIC_SECONDS,
    METRIC_COUNT
};

#define DASH_BACKGROUND RGB(15, 17, 23)
#define DASH_PANEL      RGB(24, 27, 36)
#define DASH_BORDER     RGB(42, 47, 61)
#define DASH_GRID       RGB(36, 41, 54)
#define DASH_AXIS       RGB(70, 77, 97)
#define DASH_TEXT       RGB(230, 233, 240)
#define DASH_TEXT_DIM   RGB(139, 147, 167)
#define DASH_HUNTER     RGB(255, 159, 67)
#define DASH_PREY       RGB(84, 160, 255)
#define DASH_RECORD     RGB(255, 209, 102)
#define DASH_ACTOR      RGB(165, 130, 255)
#define DASH_CRITIC     RGB(255, 107, 129)
#define DASH_UPDATES    RGB(46, 213, 190)
#define DASH_STEPS      RGB(120, 224, 143)
#define DASH_STD        RGB(254, 202, 87)
#define DASH_SECONDS    RGB(160, 174, 208)
#define DASH_ALERT      RGB(255, 107, 129)

static double metric_history[METRIC_COUNT][MAX_EPOCH_HISTORY];
static int metric_count = 0;
static int metric_first_epoch = 1;
static int dashboard_epoch = 0;
static bool dashboard_rendering = false;
static bool dashboard_dirty = false;
static ULONGLONG dashboard_last_paint = 0;

static HFONT font_small = NULL;
static HFONT font_text = NULL;
static HFONT font_bold = NULL;
static HFONT font_value = NULL;
static HFONT font_title = NULL;

typedef enum { ALIGN_LEFT, ALIGN_CENTER, ALIGN_RIGHT } text_align;

typedef struct axis_scale{
    double lo;
    double step;
    int ticks;
} axis_scale;

typedef struct chart_series{
    const wchar_t* label;
    int metric;
    COLORREF color;
} chart_series;

typedef struct chart_def{
    const wchar_t* title;
    int series_count;
    chart_series series[3];
    bool dual_axis;
    bool from_zero;
} chart_def;

static const chart_def charts[] = {
    {L"Score pro Epoche (Durchschnitt)", 2, {{L"Hunter (links)", METRIC_HUNTER_AVG, DASH_HUNTER}, {L"Prey (rechts)", METRIC_PREY_AVG, DASH_PREY}}, true, false},
    {L"Fangquote in % (gefangene Preys)", 3, {{L"Normal", METRIC_CATCH, DASH_STEPS}, {L"gegen HOF-Preys", METRIC_CATCH_VS_HOF_PREYS, DASH_HUNTER}, {L"HOF-Hunter", METRIC_CATCH_HOF_HUNTERS, DASH_PREY}}, false, true},
    {L"Hunter-Score pro Epoche", 2, {{L"Bester Hunter", METRIC_BEST_HUNTER, DASH_HUNTER}, {L"Rekord", METRIC_RECORD, DASH_RECORD}}, false, true},
    {L"Loss pro Update", 2, {{L"Actor (links)", METRIC_ACTOR_LOSS, DASH_ACTOR}, {L"Critic (rechts)", METRIC_CRITIC_LOSS, DASH_CRITIC}}, true, true},
    {L"RL-Updates pro Epoche", 1, {{L"Updates", METRIC_UPDATES, DASH_UPDATES}}, false, true},
    {L"Steps pro Epoche", 2, {{L"Steps", METRIC_STEPS, DASH_STEPS}, {L"Limit", METRIC_STEP_LIMIT, DASH_SECONDS}}, false, true},
    {L"Action-STD (Exploration)", 1, {{L"Action-STD", METRIC_ACTION_STD, DASH_STD}}, false, true},
    {L"Dauer pro Epoche", 1, {{L"Sekunden", METRIC_SECONDS, DASH_SECONDS}}, false, true},
};
#define CHART_COUNT ((int)(sizeof(charts) / sizeof(charts[0])))

static HFONT make_font(int pixels, int weight){
    return CreateFontW(-pixels, 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                       CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
}

static void init_fonts(void){
    if(font_text != NULL) return;
    font_small = make_font(12, FW_NORMAL);
    font_text = make_font(13, FW_NORMAL);
    font_bold = make_font(14, FW_SEMIBOLD);
    font_value = make_font(21, FW_SEMIBOLD);
    font_title = make_font(20, FW_SEMIBOLD);
}

static int text_width(HDC hdc, HFONT font, const wchar_t* text){
    SIZE size = {0, 0};
    HGDIOBJ old_font = SelectObject(hdc, font);
    GetTextExtentPoint32W(hdc, text, (int)wcslen(text), &size);
    SelectObject(hdc, old_font);
    return size.cx;
}

static void put_text(HDC hdc, int x, int y, HFONT font, COLORREF color, text_align align, const wchar_t* text){
    HGDIOBJ old_font = SelectObject(hdc, font);
    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, color);
    SetTextAlign(hdc, TA_TOP | (align == ALIGN_CENTER ? TA_CENTER : (align == ALIGN_RIGHT ? TA_RIGHT : TA_LEFT)));
    TextOutW(hdc, x, y, text, (int)wcslen(text));
    SelectObject(hdc, old_font);
}

static void fill_round_rect(HDC hdc, int left, int top, int right, int bottom, int radius, COLORREF fill, COLORREF border){
    HBRUSH brush = CreateSolidBrush(fill);
    HPEN pen = CreatePen(PS_SOLID, 1, border);
    HGDIOBJ old_brush = SelectObject(hdc, brush);
    HGDIOBJ old_pen = SelectObject(hdc, pen);
    RoundRect(hdc, left, top, right, bottom, radius, radius);
    SelectObject(hdc, old_brush);
    SelectObject(hdc, old_pen);
    DeleteObject(brush);
    DeleteObject(pen);
}

static void draw_line(HDC hdc, int x1, int y1, int x2, int y2, COLORREF color){
    HPEN pen = CreatePen(PS_SOLID, 1, color);
    HGDIOBJ old_pen = SelectObject(hdc, pen);
    MoveToEx(hdc, x1, y1, NULL);
    LineTo(hdc, x2, y2);
    SelectObject(hdc, old_pen);
    DeleteObject(pen);
}

static COLORREF blend_color(COLORREF a, COLORREF b, double amount){
    return RGB((int)(GetRValue(a) * amount + GetRValue(b) * (1.0 - amount)),
               (int)(GetGValue(a) * amount + GetGValue(b) * (1.0 - amount)),
               (int)(GetBValue(a) * amount + GetBValue(b) * (1.0 - amount)));
}

static void format_value(wchar_t* buffer, size_t size, double value){
    double magnitude = fabs(value);
    if(!isfinite(value)) swprintf(buffer, size, L"\u2013");
    else if(magnitude >= 1e6) swprintf(buffer, size, L"%.2fM", value / 1e6);
    else if(value == floor(value) || magnitude >= 1000.0) swprintf(buffer, size, L"%.0f", value);
    else if(magnitude >= 100.0) swprintf(buffer, size, L"%.1f", value);
    else if(magnitude >= 1.0) swprintf(buffer, size, L"%.3f", value);
    else swprintf(buffer, size, L"%.4f", value);
}

static void format_tick(wchar_t* buffer, size_t size, double value, double step){
    double magnitude = fabs(value);
    if(magnitude < step * 1e-6) swprintf(buffer, size, L"0");
    else if(magnitude >= 1e6) swprintf(buffer, size, L"%.4gM", value / 1e6);
    else if(magnitude >= 1e4) swprintf(buffer, size, L"%.4gk", value / 1e3);
    else {
        int decimals = step >= 1.0 ? 0 : (int)ceil(-log10(step) - 1e-9);
        if(decimals > 6) decimals = 6;
        swprintf(buffer, size, L"%.*f", decimals, value);
    }
}

static double nice_number(double value){
    double magnitude = pow(10.0, floor(log10(value)));
    double fraction = value / magnitude;
    if(fraction <= 1.0 + 1e-9) return magnitude;
    if(fraction <= 2.0 + 1e-9) return 2.0 * magnitude;
    if(fraction <= 5.0 + 1e-9) return 5.0 * magnitude;
    return 10.0 * magnitude;
}

static axis_scale make_axis(double lo, double hi, int fixed_ticks){
    axis_scale axis;
    double step = nice_number((hi - lo) / (double)(fixed_ticks > 0 ? fixed_ticks : 4));
    for(;;){
        axis.lo = floor(lo / step + 1e-9) * step;
        int needed = (int)ceil((hi - axis.lo) / step - 1e-9);
        if(needed < 1) needed = 1;
        if(fixed_ticks <= 0){ axis.ticks = needed; break; }
        if(needed <= fixed_ticks){ axis.ticks = fixed_ticks; break; }
        step = nice_number(step * 1.5);
    }
    axis.step = step;
    return axis;
}

static double last_metric_value(int metric){
    for(int i = metric_count - 1; i >= 0; i--){
        if(isfinite(metric_history[metric][i])) return metric_history[metric][i];
    }
    return NAN;
}

static bool series_axis(const chart_def* chart, int first, int last, int fixed_ticks, axis_scale* axis){
    double lo = 1e300, hi = -1e300;
    for(int s = first; s <= last; s++){
        const double* data = metric_history[chart->series[s].metric];
        for(int i = 0; i < metric_count; i++){
            if(!isfinite(data[i])) continue;
            if(data[i] < lo) lo = data[i];
            if(data[i] > hi) hi = data[i];
        }
    }
    bool has_data = lo <= hi;
    if(!has_data){ lo = 0.0; hi = 1.0; }
    if(chart->from_zero && lo > 0.0) lo = 0.0;
    if(hi - lo < 1e-12 * (fabs(hi) + fabs(lo)) || hi == lo){
        double pad = fabs(hi) > 1e-12 ? fabs(hi) * 0.1 : 1.0;
        hi += pad;
        if(!(chart->from_zero && lo == 0.0)) lo -= pad;
    }
    *axis = make_axis(lo, hi, fixed_ticks);
    return has_data;
}

static void draw_series(HDC hdc, const double* data, COLORREF color, const axis_scale* axis, int left, int top, int width, int height){
    static POINT points[2 * MAX_EPOCH_HISTORY];
    int point_count = 0;
    double span = axis->step * (double)axis->ticks;
    double x_scale = metric_count > 1 ? (double)width / (double)(metric_count - 1) : 0.0;
    int bucket_x = -1, bucket_min = 0, bucket_max = 0, bucket_last = 0;
    for(int i = 0; i < metric_count; i++){
        if(!isfinite(data[i])) continue;
        int x = left + (int)((double)i * x_scale + 0.5);
        int y = top + height - (int)((data[i] - axis->lo) / span * (double)height + 0.5);
        if(x == bucket_x){
            if(y < bucket_min) bucket_min = y;
            if(y > bucket_max) bucket_max = y;
            bucket_last = y;
            continue;
        }
        if(bucket_x >= 0 && bucket_min != bucket_max){
            points[point_count++] = (POINT){bucket_x, bucket_min};
            points[point_count++] = (POINT){bucket_x, bucket_max};
            points[point_count++] = (POINT){bucket_x, bucket_last};
        }
        if(point_count > 2 * MAX_EPOCH_HISTORY - 8) break;
        points[point_count++] = (POINT){x, y};
        bucket_x = x;
        bucket_min = bucket_max = bucket_last = y;
    }
    if(bucket_x >= 0 && bucket_min != bucket_max && point_count <= 2 * MAX_EPOCH_HISTORY - 4){
        points[point_count++] = (POINT){bucket_x, bucket_min};
        points[point_count++] = (POINT){bucket_x, bucket_max};
        points[point_count++] = (POINT){bucket_x, bucket_last};
    }
    if(point_count == 0) return;

    HPEN pen = CreatePen(PS_SOLID, metric_count * 3 > width ? 1 : 2, color);
    HBRUSH brush = CreateSolidBrush(color);
    HGDIOBJ old_pen = SelectObject(hdc, pen);
    HGDIOBJ old_brush = SelectObject(hdc, brush);
    if(point_count == 1) Ellipse(hdc, points[0].x - 3, points[0].y - 3, points[0].x + 4, points[0].y + 4);
    else Polyline(hdc, points, point_count);
    SelectObject(hdc, old_pen);
    SelectObject(hdc, old_brush);
    DeleteObject(pen);
    DeleteObject(brush);
}

static void draw_chart(HDC hdc, int left, int top, int width, int height, const chart_def* chart){
    const int pad = 14;
    wchar_t text[64];
    fill_round_rect(hdc, left, top, left + width, top + height, 10, DASH_PANEL, DASH_BORDER);
    put_text(hdc, left + pad, top + 10, font_bold, DASH_TEXT, ALIGN_LEFT, chart->title);

    int legend_x = left + pad;
    int legend_y = top + 33;
    for(int s = 0; s < chart->series_count; s++){
        const chart_series* series = &chart->series[s];
        fill_round_rect(hdc, legend_x, legend_y + 4, legend_x + 10, legend_y + 14, 4, series->color, series->color);
        legend_x += 16;
        put_text(hdc, legend_x, legend_y, font_text, DASH_TEXT_DIM, ALIGN_LEFT, series->label);
        legend_x += text_width(hdc, font_text, series->label) + 6;
        format_value(text, 64, last_metric_value(series->metric));
        put_text(hdc, legend_x, legend_y, font_text, DASH_TEXT, ALIGN_LEFT, text);
        legend_x += text_width(hdc, font_text, text) + 18;
    }

    bool dual = chart->dual_axis && chart->series_count == 2;
    axis_scale axis_left, axis_right;
    bool has_data = series_axis(chart, 0, dual ? 0 : chart->series_count - 1, 0, &axis_left);
    if(dual){
        has_data = series_axis(chart, 1, 1, axis_left.ticks, &axis_right) || has_data;
    }

    int label_width_left = 0, label_width_right = 0;
    for(int k = 0; k <= axis_left.ticks; k++){
        format_tick(text, 64, axis_left.lo + axis_left.step * (double)k, axis_left.step);
        int w = text_width(hdc, font_small, text);
        if(w > label_width_left) label_width_left = w;
        if(!dual) continue;
        format_tick(text, 64, axis_right.lo + axis_right.step * (double)k, axis_right.step);
        w = text_width(hdc, font_small, text);
        if(w > label_width_right) label_width_right = w;
    }

    int plot_left = left + pad + label_width_left + 8;
    int plot_right = left + width - pad - (dual ? label_width_right + 8 : 4);
    int plot_top = top + 64;
    int plot_bottom = top + height - 44;
    int plot_width = plot_right - plot_left;
    int plot_height = plot_bottom - plot_top;
    if(plot_width < 20 || plot_height < 20) return;

    for(int k = 0; k <= axis_left.ticks; k++){
        int y = plot_bottom - (int)((double)k / (double)axis_left.ticks * (double)plot_height + 0.5);
        double value = axis_left.lo + axis_left.step * (double)k;
        bool is_base = k == 0 || fabs(value) < axis_left.step * 1e-6;
        draw_line(hdc, plot_left, y, plot_right + 1, y, is_base ? DASH_AXIS : DASH_GRID);
        format_tick(text, 64, value, axis_left.step);
        put_text(hdc, plot_left - 8, y - 8, font_small, dual ? chart->series[0].color : DASH_TEXT_DIM, ALIGN_RIGHT, text);
        if(!dual) continue;
        format_tick(text, 64, axis_right.lo + axis_right.step * (double)k, axis_right.step);
        put_text(hdc, plot_right + 8, y - 8, font_small, chart->series[1].color, ALIGN_LEFT, text);
    }

    if(metric_count > 0){
        int span = metric_count - 1;
        int tick_step = span > 0 ? (int)nice_number((double)span / 5.0) : 1;
        if(tick_step < 1) tick_step = 1;
        int last_label_right = -100000;
        for(int epoch = ((metric_first_epoch + tick_step - 1) / tick_step) * tick_step; epoch <= metric_first_epoch + span; epoch += tick_step){
            int x = span > 0 ? plot_left + (int)((double)(epoch - metric_first_epoch) / (double)span * (double)plot_width + 0.5) : plot_left;
            swprintf(text, 64, L"%d", epoch);
            int half = text_width(hdc, font_small, text) / 2;
            if(x - half < last_label_right + 10) continue;
            draw_line(hdc, x, plot_bottom, x, plot_bottom + 5, DASH_AXIS);
            put_text(hdc, x, plot_bottom + 7, font_small, DASH_TEXT_DIM, ALIGN_CENTER, text);
            last_label_right = x + half;
        }
    }
    put_text(hdc, plot_left + plot_width / 2, plot_bottom + 23, font_small, DASH_TEXT_DIM, ALIGN_CENTER, L"Epoche");

    if(!has_data){
        put_text(hdc, plot_left + plot_width / 2, plot_top + plot_height / 2 - 8, font_text, DASH_TEXT_DIM, ALIGN_CENTER, L"Noch keine Daten");
        return;
    }

    int saved = SaveDC(hdc);
    IntersectClipRect(hdc, plot_left - 3, plot_top - 3, plot_right + 4, plot_bottom + 4);
    for(int s = chart->series_count - 1; s >= 0; s--){
        draw_series(hdc, metric_history[chart->series[s].metric], chart->series[s].color,
                    (dual && s == 1) ? &axis_right : &axis_left, plot_left, plot_top, plot_width, plot_height);
    }
    RestoreDC(hdc, saved);
}

static int draw_pill(HDC hdc, int right, int top, const wchar_t* label, COLORREF color){
    int width = text_width(hdc, font_text, label) + 24;
    fill_round_rect(hdc, right - width, top, right, top + 24, 24, blend_color(color, DASH_PANEL, 0.18), blend_color(color, DASH_PANEL, 0.55));
    put_text(hdc, right - width / 2, top + 3, font_text, color, ALIGN_CENTER, label);
    return right - width - 8;
}

static void draw_card(HDC hdc, int left, int top, int width, int height, const wchar_t* label, const wchar_t* value, COLORREF color){
    fill_round_rect(hdc, left, top, left + width, top + height, 10, DASH_PANEL, DASH_BORDER);
    int saved = SaveDC(hdc);
    IntersectClipRect(hdc, left + 4, top + 2, left + width - 4, top + height - 2);
    put_text(hdc, left + 14, top + 9, font_small, DASH_TEXT_DIM, ALIGN_LEFT, label);
    put_text(hdc, left + 14, top + 27, font_value, color, ALIGN_LEFT, value);
    RestoreDC(hdc, saved);
}

static void paint_dashboard(HDC hdc, int width, int height){
    const int margin = 16, gap = 12;
    wchar_t text[256];
    RECT full = {0, 0, width, height};
    HBRUSH background = CreateSolidBrush(DASH_BACKGROUND);
    FillRect(hdc, &full, background);
    DeleteObject(background);

    put_text(hdc, margin, 12, font_title, DASH_TEXT, ALIGN_LEFT, L"HunterPrey Dashboard");
    swprintf(text, 256, L"%d Agenten  \u00b7  %d J\u00e4ger  \u00b7  Netz %d \u00d7 %d  \u00b7  N-Step %d  \u00b7  Preys %ls",
             COUNT_AGENTS, HUNTER_COUNT, NN_HIDDEN_RT, NN_LAYERS_RT, RL_N_STEP, preys_are_team ? L"als Team" : L"einzeln");
    put_text(hdc, margin, 42, font_text, DASH_TEXT_DIM, ALIGN_LEFT, text);

    int pill_right = width - margin;
    pill_right = draw_pill(hdc, pill_right, 14, dashboard_rendering ? L"Rendering" : L"Fast Training", dashboard_rendering ? DASH_STEPS : DASH_PREY);
    if(prey_only_mode) pill_right = draw_pill(hdc, pill_right, 14, L"Prey-Only", DASH_STD);
    if(last_epoch_kind == EPOCH_HOF_HUNTERS) pill_right = draw_pill(hdc, pill_right, 14, L"HOF-Hunter", DASH_HUNTER);
    if(last_epoch_kind == EPOCH_HOF_PREYS) pill_right = draw_pill(hdc, pill_right, 14, L"HOF-Preys", DASH_PREY);
    if(last_epoch_culled) pill_right = draw_pill(hdc, pill_right, 14, L"Hunter gemerzt", DASH_ALERT);
    if(last_epoch_prey_culled) pill_right = draw_pill(hdc, pill_right, 14, L"Preys gemerzt", DASH_ALERT);
    put_text(hdc, width - margin, 44, font_small, DASH_TEXT_DIM, ALIGN_RIGHT, L"V: Rendering an/aus");

    static const struct { const wchar_t* label; int metric; COLORREF color; } cards[] = {
        {L"Epoche", -1, DASH_TEXT},
        {L"Rekord", METRIC_RECORD, DASH_RECORD},
        {L"Fangquote %", METRIC_CATCH, DASH_STEPS},
        {L"Hunter-AVG", METRIC_HUNTER_AVG, DASH_HUNTER},
        {L"Prey-AVG", METRIC_PREY_AVG, DASH_PREY},
        {L"Actor-Loss", METRIC_ACTOR_LOSS, DASH_ACTOR},
        {L"Critic-Loss", METRIC_CRITIC_LOSS, DASH_CRITIC},
        {L"Sekunden / Epoche", METRIC_SECONDS, DASH_SECONDS},
    };
    const int card_count = (int)(sizeof(cards) / sizeof(cards[0]));
    int card_top = 72, card_height = 62;
    for(int c = 0; c < card_count; c++){
        int card_left = margin + (int)((long long)(width - 2 * margin + gap) * c / card_count);
        int card_right = margin + (int)((long long)(width - 2 * margin + gap) * (c + 1) / card_count) - gap;
        if(cards[c].metric < 0) swprintf(text, 256, L"%d / %d", dashboard_epoch, EPOCHS);
        else format_value(text, 256, last_metric_value(cards[c].metric));
        draw_card(hdc, card_left, card_top, card_right - card_left, card_height, cards[c].label, text, cards[c].color);
    }

    int charts_top = card_top + card_height + gap;
    int columns = (width - 2 * margin + gap) / (320 + gap);
    if(columns < 1) columns = 1;
    if(columns > 4) columns = 4;
    int rows = (CHART_COUNT + columns - 1) / columns;
    int cell_height = (height - charts_top - margin - gap * (rows - 1)) / rows;
    if(cell_height < 190) cell_height = 190;
    for(int c = 0; c < CHART_COUNT; c++){
        int column = c % columns, row = c / columns;
        int cell_left = margin + (int)((long long)(width - 2 * margin + gap) * column / columns);
        int cell_right = margin + (int)((long long)(width - 2 * margin + gap) * (column + 1) / columns) - gap;
        draw_chart(hdc, cell_left, charts_top + row * (cell_height + gap), cell_right - cell_left, cell_height, &charts[c]);
    }
}

static LRESULT CALLBACK dashboard_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam){
    if(msg == WM_CLOSE){
        ShowWindow(hwnd, SW_MINIMIZE);
        return 0;
    }
    if(msg == WM_ERASEBKGND) return 1;
    if(msg == WM_GETMINMAXINFO){
        MINMAXINFO* info = (MINMAXINFO*)lparam;
        info->ptMinTrackSize.x = 720;
        info->ptMinTrackSize.y = 560;
        return 0;
    }
    if(msg == WM_PAINT){
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);
        RECT client;
        GetClientRect(hwnd, &client);
        int width = client.right - client.left;
        int height = client.bottom - client.top;
        if(width > 0 && height > 0){
            HDC buffer_dc = CreateCompatibleDC(hdc);
            HBITMAP buffer = CreateCompatibleBitmap(hdc, width, height);
            HGDIOBJ old_bitmap = SelectObject(buffer_dc, buffer);
            paint_dashboard(buffer_dc, width, height);
            BitBlt(hdc, 0, 0, width, height, buffer_dc, 0, 0, SRCCOPY);
            SelectObject(buffer_dc, old_bitmap);
            DeleteObject(buffer);
            DeleteDC(buffer_dc);
        }
        EndPaint(hwnd, &ps);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

void render_init_dashboard(void){
    if(dashboard_window != NULL || !register_window_class(L"HunterPreyDashboard", dashboard_proc)) return;
    init_fonts();
    dashboard_window = CreateWindowExW(
        0,
        L"HunterPreyDashboard",
        L"HunterPrey Dashboard",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        1440,
        900,
        NULL,
        NULL,
        GetModuleHandleW(NULL),
        NULL
    );
    process_window_messages();
}

void render_dashboard(void){
    dashboard_dirty = false;
    dashboard_last_paint = GetTickCount64();
    if(dashboard_window == NULL || IsIconic(dashboard_window)) return;
    InvalidateRect(dashboard_window, NULL, FALSE);
    UpdateWindow(dashboard_window);
}

void dashboard_record_epoch(int epoch, double seconds, bool rendered){
    if(metric_count == MAX_EPOCH_HISTORY){
        for(int m = 0; m < METRIC_COUNT; m++){
            memmove(metric_history[m], metric_history[m] + 1, sizeof(double) * (MAX_EPOCH_HISTORY - 1));
        }
        metric_count--;
    }
    int i = metric_count++;
    metric_first_epoch = epoch - i;
    bool hunters_live = last_epoch_kind != EPOCH_HOF_HUNTERS && !prey_only_mode;
    bool preys_live = last_epoch_kind != EPOCH_HOF_PREYS;
    double catch_percent = 100.0 * last_epoch_catch_fraction;
    metric_history[METRIC_BEST_HUNTER][i] = hunters_live ? best_hunter_score : NAN;
    metric_history[METRIC_RECORD][i] = record_hunter_score;
    metric_history[METRIC_HUNTER_AVG][i] = hunters_live ? last_epoch_hunter_avg : NAN;
    metric_history[METRIC_PREY_AVG][i] = preys_live ? last_epoch_prey_avg : NAN;
    metric_history[METRIC_CATCH][i] = last_epoch_kind == EPOCH_NORMAL && !prey_only_mode ? catch_percent : NAN;
    metric_history[METRIC_CATCH_VS_HOF_PREYS][i] = last_epoch_kind == EPOCH_HOF_PREYS ? catch_percent : NAN;
    metric_history[METRIC_CATCH_HOF_HUNTERS][i] = last_epoch_kind == EPOCH_HOF_HUNTERS ? catch_percent : NAN;
    metric_history[METRIC_ACTOR_LOSS][i] = last_epoch_actor_loss;
    metric_history[METRIC_CRITIC_LOSS][i] = last_epoch_critic_loss;
    metric_history[METRIC_UPDATES][i] = (double)last_epoch_rl_updates;
    metric_history[METRIC_STEPS][i] = (double)last_epoch_steps;
    metric_history[METRIC_STEP_LIMIT][i] = (double)current_step_limit;
    metric_history[METRIC_ACTION_STD][i] = current_action_std;
    metric_history[METRIC_SECONDS][i] = seconds;
    dashboard_epoch = epoch;
    dashboard_rendering = rendered;
    dashboard_dirty = true;
}

static void pump_windows(void){
    static ULONGLONG last_pump = 0;
    if(dashboard_window == NULL && render_window == NULL) return;
    ULONGLONG now = GetTickCount64();
    if(now - last_pump < 15) return;
    last_pump = now;
    process_window_messages();
    if(dashboard_dirty && now - dashboard_last_paint >= 100) render_dashboard();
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
        GetModuleHandleW(NULL),
        NULL
    );

    return render_window != NULL;
}

static int world_to_screen(double value){
    double drawable = (double)ARENA_SIZE;
    return WINDOW_PADDING + (int)((value / BORDER_LENGTH) * drawable);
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

static void draw_arena(int epoch, int step){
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

        // Prey von einem Hunter gesehen: gelb, wenn es diesen Hunter nicht sieht, rot bei gegenseitigem Sichtkontakt.
        bool seen_by_hunter = false;
        bool mutual_sight = false;
        if(is_prey(i)){
            for(int h = 0; h < HUNTER_COUNT; h++){
                double d = distance_agents(h, i);
                if(d > sight_radius_for_agent(h)) continue;
                seen_by_hunter = true;
                if(d <= sight_radius_for_agent(i)){
                    mutual_sight = true;
                    break;
                }
            }
        }
        COLORREF color = is_hunter(i) ? RGB(0, 0, 0) : (mutual_sight ? RGB(255, 0, 0) : (seen_by_hunter ? RGB(255, 220, 0) : RGB(120, 210, 255)));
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

    char info[128];
    snprintf(info, sizeof(info), "Epoche: %d | Step: %d | Rekord: %.4f%s", epoch, step, record_hunter_score, prey_only_mode ? " | PREY-ONLY" : "");
    SetBkMode(hdc, TRANSPARENT);
    TextOutA(hdc, 10, 10, info, (int)strlen(info));
    draw_speed_slider(hdc);

    ReleaseDC(render_window, hdc);
}

// Wird einmal pro Simulationsschritt aufgerufen. Zeichnet (hoechstens MAX_FRAME_RATE mal pro Sekunde) und wartet
// dann bis zum Zeitpunkt des naechsten Schritts; der Zeitplan summiert sich auf, kurze Verzoegerungen gleichen sich aus.
void render_agents(int epoch, int step){
    if(!render_running || !init_render_window()) return;
    last_draw_epoch = epoch;
    last_draw_step = step;
    process_window_messages();
    if(!render_running) return;

    static double next_step_time = 0.0;
    static double last_draw_time = 0.0;
    double now = now_seconds();
    double step_time = 1.0 / (SPEED_STEPS_PER_SECOND * view_speed);
    if(next_step_time < now - 0.1) next_step_time = now;
    if(arena_dirty || step_time >= 1.0 / MAX_FRAME_RATE || now - last_draw_time >= 1.0 / MAX_FRAME_RATE){
        draw_arena(epoch, step);
        arena_dirty = false;
        last_draw_time = now_seconds();
    }
    next_step_time += step_time;
    while(render_running){
        now = now_seconds();
        if(now >= next_step_time) break;
        process_window_messages();
        if(arena_dirty){
            draw_arena(last_draw_epoch, last_draw_step);
            arena_dirty = false;
            last_draw_time = now_seconds();
        }
        double current_step_time = 1.0 / (SPEED_STEPS_PER_SECOND * view_speed);
        if(next_step_time - now > current_step_time) next_step_time = now + current_step_time;
        if(next_step_time - now_seconds() > 0.002) Sleep(1);
    }
}
