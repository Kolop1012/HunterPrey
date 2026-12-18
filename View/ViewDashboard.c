#include <stdio.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include "../Model/Config.h"
#include "../Model/NeuralLogic.h"
#include "../Model/Simulation.h"
#include "../Model/Training.h"
#include "../Model/Evolution.h"
#include "View.h"
#include "../Control/App.h"

static HWND dashboard_window = NULL;
static arena* dash_arena = NULL;

enum {
    METRIC_BEST_HUNTER,
    METRIC_RECORD,
    METRIC_HUNTER_AVG,
    METRIC_PREY_AVG,
    METRIC_ACTOR_LOSS,
    METRIC_NN_HIDDEN,
    METRIC_NN_MEMORY,
    METRIC_NN_LAYERS,
    METRIC_ANCHOR_HUNTERS,
    METRIC_ANCHOR_PREYS,
    METRIC_PBT_LR,
    METRIC_PBT_N_STEP,
    METRIC_CRITIC_EV,
    METRIC_UPDATES,
    METRIC_STEPS,
    METRIC_STEP_LIMIT,
    METRIC_CATCH,
    METRIC_CATCH_VS_HOF_PREYS,
    METRIC_CATCH_HOF_HUNTERS,
    METRIC_ACTION_STD,
    METRIC_SECONDS,
    // Evolutions-Modus
    EVO_M_PREY, EVO_M_HUNTER,
    EVO_M_SURV_H, EVO_M_SURV_P,
    EVO_M_PREY_BIRTHS, EVO_M_PREY_EATEN, EVO_M_HUNTER_BIRTHS, EVO_M_HUNTER_STARVED,
    EVO_M_SIZE_H, EVO_M_SIZE_P, EVO_M_MUSCLE_H, EVO_M_MUSCLE_P, EVO_M_SIGHT_H, EVO_M_SIGHT_P,
    EVO_M_FERT_H, EVO_M_FERT_P, EVO_M_SEXUAL_H, EVO_M_SEXUAL_P, EVO_M_HEBB_H, EVO_M_HEBB_P,
    EVO_M_DENSITY_H, EVO_M_DENSITY_P, EVO_M_HIDDEN_H, EVO_M_HIDDEN_P, EVO_M_MEMORY_P,
    EVO_M_LAYERS_H, EVO_M_LAYERS_P, EVO_M_MEMORY_H,
    EVO_M_THRESH_H, EVO_M_THRESH_P, EVO_M_INVEST_H, EVO_M_INVEST_P, EVO_M_TOL_H, EVO_M_TOL_P, EVO_M_SPEED_H, EVO_M_SPEED_P,
    EVO_M_GRASS, EVO_M_COST, EVO_M_GEN_P, EVO_M_STEP,
    EVO_M_CL_K_H, EVO_M_CL_K_P, EVO_M_CL_FST_H, EVO_M_CL_FST_P,
    EVO_M_MATE_H, EVO_M_MATE_P,
    EVO_M_STAG, EVO_M_STAG_H, EVO_M_STAG_P,
    METRIC_COUNT
};

static double metric_history[METRIC_COUNT][MAX_EPOCH_HISTORY];
static int metric_count = 0;
static int metric_first_epoch = 1;
static int dashboard_epoch = 0;
static bool dashboard_rendering = false;
static bool dashboard_dirty = false;
static ULONGLONG dashboard_last_paint = 0;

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
    {L"Netzform (Sippen-Mittel)", 3, {{L"Encoder-Breite", METRIC_NN_HIDDEN, DASH_ACTOR}, {L"GRU-Breite", METRIC_NN_MEMORY, DASH_PBT}, {L"Schichten", METRIC_NN_LAYERS, DASH_RECORD}}, false, true},
    {L"RL-Updates / Actor-Loss", 2, {{L"Updates (links)", METRIC_UPDATES, DASH_UPDATES}, {L"Actor-Loss (rechts)", METRIC_ACTOR_LOSS, DASH_ACTOR}}, true, true},
    {L"Fortschritt gegen Anker (0..1)", 2, {{L"Hunter", METRIC_ANCHOR_HUNTERS, DASH_HUNTER}, {L"Preys", METRIC_ANCHOR_PREYS, DASH_PREY}}, false, true},
    {L"PBT-Mittel der Sippen", 2, {{L"N-Step (links)", METRIC_PBT_N_STEP, DASH_PBT}, {L"Lernrate x1000 (rechts)", METRIC_PBT_LR, DASH_RECORD}}, true, true},
    {L"Critic-Qualitaet / Exploration", 2, {{L"Critic Expl. Var. (links)", METRIC_CRITIC_EV, DASH_PBT}, {L"Action-STD (rechts)", METRIC_ACTION_STD, DASH_STD}}, true, true},
};
#define CHART_COUNT ((int)(sizeof(charts) / sizeof(charts[0])))

// Evolutions-Modus: eigener Satz Diagramme (Werte je Epoche, Gene als Mittel der Lebenden)
static const chart_def evo_charts[] = {
    {L"Populationen", 2, {{L"Preys (links)", EVO_M_PREY, DASH_PREY}, {L"Hunter (rechts)", EVO_M_HUNTER, DASH_HUNTER}}, true, true},
    {L"Ueberlebensdauer (Steps)", 2, {{L"Hunter (links)", EVO_M_SURV_H, DASH_HUNTER}, {L"Preys (rechts)", EVO_M_SURV_P, DASH_PREY}}, true, true},
    {L"Preys je Epoche", 2, {{L"Geburten", EVO_M_PREY_BIRTHS, DASH_PREY}, {L"gefressen", EVO_M_PREY_EATEN, DASH_ALERT}}, false, true},
    {L"Hunter je Epoche", 2, {{L"Geburten", EVO_M_HUNTER_BIRTHS, DASH_HUNTER}, {L"verhungert", EVO_M_HUNTER_STARVED, DASH_ALERT}}, false, true},
    {L"Stagnation (%; hoch = Population veraendert sich nicht)", 3, {{L"Welt", EVO_M_STAG, DASH_RECORD}, {L"Hunter", EVO_M_STAG_H, DASH_HUNTER}, {L"Preys", EVO_M_STAG_P, DASH_PREY}}, false, true},
    {L"Tempo (Anteil des Hoechsttempos)", 2, {{L"Hunter", EVO_M_SPEED_H, DASH_HUNTER}, {L"Preys", EVO_M_SPEED_P, DASH_PREY}}, false, true},
    {L"Gen: Groesse (Masse)", 2, {{L"Hunter", EVO_M_SIZE_H, DASH_HUNTER}, {L"Preys", EVO_M_SIZE_P, DASH_PREY}}, false, true},
    {L"Gen: Muskel (1 = schnell, 0 = wendig)", 2, {{L"Hunter", EVO_M_MUSCLE_H, DASH_HUNTER}, {L"Preys", EVO_M_MUSCLE_P, DASH_PREY}}, false, true},
    {L"Gen: Sicht (x Grundweite)", 2, {{L"Hunter", EVO_M_SIGHT_H, DASH_HUNTER}, {L"Preys", EVO_M_SIGHT_P, DASH_PREY}}, false, true},
    {L"Gen: Fortpflanzungs-Schwelle (Anteil Speicher)", 2, {{L"Hunter", EVO_M_THRESH_H, DASH_HUNTER}, {L"Preys", EVO_M_THRESH_P, DASH_PREY}}, false, true},
    {L"Investition ins Kind (Anteil Energie; Gen bzw. Netz)", 2, {{L"Hunter", EVO_M_INVEST_H, DASH_HUNTER}, {L"Preys", EVO_M_INVEST_P, DASH_PREY}}, false, true},
    {L"Gen: fruchtbar nach (Steps)", 2, {{L"Hunter (links)", EVO_M_FERT_H, DASH_HUNTER}, {L"Preys (rechts)", EVO_M_FERT_P, DASH_PREY}}, true, true},
    {L"Paarungsbereit (% mit 3. Ausgang >= 0.9)", 2, {{L"Hunter", EVO_M_MATE_H, DASH_HUNTER}, {L"Preys", EVO_M_MATE_P, DASH_PREY}}, false, true},
    {L"Sexuell (%)", 2, {{L"Hunter", EVO_M_SEXUAL_H, DASH_HUNTER}, {L"Preys", EVO_M_SEXUAL_P, DASH_PREY}}, false, true},
    {L"Gen: Partner-Toleranz (2 = jeder, klein = waehlerisch)", 2, {{L"Hunter", EVO_M_TOL_H, DASH_HUNTER}, {L"Preys", EVO_M_TOL_P, DASH_PREY}}, false, true},
    {L"Hebb-Staerke", 2, {{L"Hunter", EVO_M_HEBB_H, DASH_HUNTER}, {L"Preys", EVO_M_HEBB_P, DASH_PREY}}, false, true},
    {L"Verbindungen (% der moeglichen)", 2, {{L"Hunter", EVO_M_DENSITY_H, DASH_HUNTER}, {L"Preys", EVO_M_DENSITY_P, DASH_PREY}}, false, true},
    {L"Netzform Preys", 3, {{L"Encoder-Breite", EVO_M_HIDDEN_P, DASH_ACTOR}, {L"GRU-Breite", EVO_M_MEMORY_P, DASH_PBT}, {L"Schichten", EVO_M_LAYERS_P, DASH_RECORD}}, false, true},
    {L"Netzform Hunter", 3, {{L"Encoder-Breite", EVO_M_HIDDEN_H, DASH_ACTOR}, {L"GRU-Breite", EVO_M_MEMORY_H, DASH_PBT}, {L"Schichten", EVO_M_LAYERS_H, DASH_RECORD}}, false, true},
    {L"Genetische Cluster K (live)", 2, {{L"Hunter", EVO_M_CL_K_H, DASH_HUNTER}, {L"Preys", EVO_M_CL_K_P, DASH_PREY}}, false, true},
    {L"F_ST zwischen Clustern (live)", 2, {{L"Hunter", EVO_M_CL_FST_H, DASH_HUNTER}, {L"Preys", EVO_M_CL_FST_P, DASH_PREY}}, false, true},
    {L"Gras gesamt / Kostenfaktor", 2, {{L"Gras (links)", EVO_M_GRASS, DASH_STEPS}, {L"Kosten x (rechts)", EVO_M_COST, DASH_RECORD}}, true, true},
};
#define EVO_CHART_COUNT ((int)(sizeof(evo_charts) / sizeof(evo_charts[0])))
static const evo_world* dash_evo = NULL;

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

// ===== Knopf "Live-Cluster" (Evolutions-Modus) =====
static RECT live_cluster_rect = {0, 0, 0, 0};
static RECT distribution_rect = {0, 0, 0, 0};

static void draw_live_cluster_button(HDC hdc, int left, int top){
    const wchar_t* label = app.evo_live_cluster ? L"\u25CF Live-Cluster: an" : L"\u25CB Live-Cluster: aus";
    COLORREF color = app.evo_live_cluster ? DASH_STEPS : DASH_TEXT_DIM;
    int width = text_width(hdc, font_text, label) + 28;
    fill_round_rect(hdc, left, top, left + width, top + 26, 12,
                    blend_color(color, DASH_PANEL, app.evo_live_cluster ? 0.25 : 0.10), blend_color(color, DASH_PANEL, 0.55));
    put_text(hdc, left + width / 2, top + 4, font_text, color, ALIGN_CENTER, label);
    live_cluster_rect.left = left; live_cluster_rect.top = top;
    live_cluster_rect.right = left + width; live_cluster_rect.bottom = top + 26;
}

// ===== A/B-Umschalter oben rechts =====
#define TAB_W 86
#define TAB_H 26
#define TAB_MARGIN 12

static RECT tab_rect(int which, int width){
    RECT r;
    r.right = width - TAB_MARGIN - which * (TAB_W + 6);
    r.left = r.right - TAB_W;
    r.top = 14;
    r.bottom = r.top + TAB_H;
    return r;
}

static void draw_tabs(HDC hdc, int width){
    if(app.evo != NULL) return;   // Evolutions-Modus: keine Parameter-Ansicht
    const wchar_t* names[2] = {L"Parameter", L"Dashboard"};
    for(int i = 0; i < 2; i++){
        RECT r = tab_rect(i, width);
        bool active = (i == 0) == (app.dashboard_mode == DASH_PARAMS);
        COLORREF color = active ? DASH_STEPS : DASH_TEXT_DIM;
        fill_round_rect(hdc, r.left, r.top, r.right, r.bottom, 12,
                        blend_color(color, DASH_PANEL, active ? 0.25 : 0.10),
                        blend_color(color, DASH_PANEL, 0.55));
        put_text(hdc, (r.left + r.right) / 2, r.top + 5, font_text, color, ALIGN_CENTER, names[i]);
    }
}

static void draw_chart_grid(HDC hdc, int width, int height, int charts_top, const chart_def* list, int count){
    const int margin = 16, gap = 12;
    int columns = (width - 2 * margin + gap) / (320 + gap);
    if(columns < 1) columns = 1;
    if(columns > 4) columns = 4;
    int rows = (count + columns - 1) / columns;
    int cell_height = (height - charts_top - margin - gap * (rows - 1)) / rows;
    if(cell_height < 190) cell_height = 190;
    for(int c = 0; c < count; c++){
        int column = c % columns, row = c / columns;
        int cell_left = margin + (int)((long long)(width - 2 * margin + gap) * column / columns);
        int cell_right = margin + (int)((long long)(width - 2 * margin + gap) * (column + 1) / columns) - gap;
        draw_chart(hdc, cell_left, charts_top + row * (cell_height + gap), cell_right - cell_left, cell_height, &list[c]);
    }
}

static void paint_evo_dashboard(HDC hdc, int width, int height){
    const int margin = 16, gap = 12;
    wchar_t text[256];
    app_prepare_evo_view();
    const evo_world* w = app.evo;
    put_text(hdc, margin, 12, font_title, DASH_TEXT, ALIGN_LEFT, L"HunterPrey Evolution");
    draw_live_cluster_button(hdc, margin + text_width(hdc, font_title, L"HunterPrey Evolution") + 24, 12);
    {
        bool paused = view_evo_is_paused();
        const wchar_t* label = L"Genetic Distribution";
        int bw = text_width(hdc, font_text, label) + 28;
        distribution_rect = (RECT){margin, 68, margin + bw, 94};
        COLORREF color = paused ? DASH_STEPS : DASH_TEXT_DIM;
        fill_round_rect(hdc, margin, 68, margin + bw, 94, 12,
                        blend_color(color, DASH_PANEL, paused ? 0.25 : 0.08), DASH_BORDER);
        put_text(hdc, margin + bw / 2, 72, font_text, color, ALIGN_CENTER, label);
        put_text(hdc, margin + bw + 12, 72, font_small, DASH_TEXT_DIM, ALIGN_LEFT,
                 paused ? L"Momentaufnahme der lebenden Population" : L"Nur in Pause verfuegbar");
    }
    if(w->is_composite)
        swprintf(text, 256, L"Step %lld  \u00b7  Phasen Q1-4: %hs / %hs / %hs / %hs  \u00b7  %d Preys, %d Hunter",
                 w->step, evo_phase_name(w->quarter_worlds[0]->phase), evo_phase_name(w->quarter_worlds[1]->phase),
                 evo_phase_name(w->quarter_worlds[2]->phase), evo_phase_name(w->quarter_worlds[3]->phase),
                 w->st[EVO_PREY].alive, w->st[EVO_HUNTER].alive);
    else swprintf(text, 256, L"Step %lld  \u00b7  Phase: %hs  \u00b7  %d Preys, %d Hunter  \u00b7  Generation bis %d (Preys) / %d (Hunter)",
                  w->step, evo_phase_name(w->phase), w->st[EVO_PREY].alive, w->st[EVO_HUNTER].alive,
                  w->st[EVO_PREY].max_generation, w->st[EVO_HUNTER].max_generation);
    put_text(hdc, margin, 42, font_text, DASH_TEXT_DIM, ALIGN_LEFT, text);
    int pill_right = width - margin;
    pill_right = draw_pill(hdc, pill_right, 14, dashboard_rendering ? L"Rendering" : L"Fast Training", dashboard_rendering ? DASH_STEPS : DASH_PREY);
    if(!w->is_composite && w->phase != EVO_PHASE_NORMAL) pill_right = draw_pill(hdc, pill_right, 14, w->phase == EVO_PHASE_RAMP ? L"Uebergang" : L"leichter Start", DASH_RECORD);
    put_text(hdc, width - margin, 44, font_small, DASH_TEXT_DIM, ALIGN_RIGHT, L"V: Rendering an/aus");

    static const struct { const wchar_t* label; int metric; COLORREF color; } cards[] = {
        {L"Epoche", -1, DASH_TEXT},
        {L"Preys", EVO_M_PREY, DASH_PREY},
        {L"Hunter", EVO_M_HUNTER, DASH_HUNTER},
        {L"Ueberleben Preys", EVO_M_SURV_P, DASH_PREY},
        {L"Ueberleben Hunter", EVO_M_SURV_H, DASH_HUNTER},
        {L"Generation Preys", EVO_M_GEN_P, DASH_PBT},
        {L"Kostenfaktor", EVO_M_COST, DASH_RECORD},
        {L"Sekunden / Epoche", METRIC_SECONDS, DASH_SECONDS},
    };
    const int card_count = (int)(sizeof(cards) / sizeof(cards[0]));
    int card_top = 102, card_height = 62;
    for(int c = 0; c < card_count; c++){
        int card_left = margin + (int)((long long)(width - 2 * margin + gap) * c / card_count);
        int card_right = margin + (int)((long long)(width - 2 * margin + gap) * (c + 1) / card_count) - gap;
        if(cards[c].metric < 0) swprintf(text, 256, L"%d / %d", dashboard_epoch, w->cfg.epochs);
        else format_value(text, 256, last_metric_value(cards[c].metric));
        draw_card(hdc, card_left, card_top, card_right - card_left, card_height, cards[c].label, text, cards[c].color);
    }
    draw_chart_grid(hdc, width, height, card_top + card_height + gap, evo_charts, EVO_CHART_COUNT);
}

static void paint_dashboard(HDC hdc, int width, int height){
    const int margin = 16, gap = 12;
    wchar_t text[256];
    RECT full = {0, 0, width, height};
    HBRUSH background = CreateSolidBrush(DASH_BACKGROUND);
    FillRect(hdc, &full, background);
    DeleteObject(background);

    if(app.evo != NULL){
        paint_evo_dashboard(hdc, width, height);
        return;
    }
    put_text(hdc, margin, 12, font_title, DASH_TEXT, ALIGN_LEFT, L"HunterPrey Dashboard");
    if(dash_arena != NULL){
        swprintf(text, 256, L"%d Agenten  \u00b7  %d J\u00e4ger  \u00b7  Encoder \u00d8 %.0f \u00d7 %.1f  \u00b7  GRU \u00d8 %.0f  \u00b7  N-Step \u00d8 %.1f",
                 dash_arena->count_agents, dash_arena->cfg.hunter_count, dash_arena->mean_hidden, dash_arena->mean_layers, dash_arena->mean_memory, dash_arena->mean_n_step);
        put_text(hdc, margin, 42, font_text, DASH_TEXT_DIM, ALIGN_LEFT, text);
    }
    draw_tabs(hdc, width);

    int pill_right = width - margin - 2 * (TAB_W + 6) - 8;
    pill_right = draw_pill(hdc, pill_right, 14, dashboard_rendering ? L"Rendering" : L"Fast Training", dashboard_rendering ? DASH_STEPS : DASH_PREY);
    if(dash_arena != NULL){
        if(dash_arena->last_epoch_kind == EPOCH_HOF_HUNTERS) pill_right = draw_pill(hdc, pill_right, 14, L"HOF-Hunter", DASH_HUNTER);
        if(dash_arena->last_epoch_kind == EPOCH_HOF_PREYS) pill_right = draw_pill(hdc, pill_right, 14, L"HOF-Preys", DASH_PREY);
        if(dash_arena->last_epoch_culled) pill_right = draw_pill(hdc, pill_right, 14, L"Hunter gemerzt", DASH_ALERT);
        if(dash_arena->last_epoch_prey_culled) pill_right = draw_pill(hdc, pill_right, 14, L"Preys gemerzt", DASH_ALERT);
        if(dash_arena->last_epoch_kind == EPOCH_ANCHOR_PREYS) pill_right = draw_pill(hdc, pill_right, 14, L"Anker-Test Hunter", DASH_HUNTER);
        if(dash_arena->last_epoch_kind == EPOCH_ANCHOR_HUNTERS) pill_right = draw_pill(hdc, pill_right, 14, L"Anker-Test Preys", DASH_PREY);
        if(dash_arena->last_epoch_plateau[0]) pill_right = draw_pill(hdc, pill_right, 14, L"Plateau Hunter", DASH_ALERT);
        if(dash_arena->last_epoch_plateau[1]) pill_right = draw_pill(hdc, pill_right, 14, L"Plateau Preys", DASH_ALERT);
    }
    put_text(hdc, width - margin, 44, font_small, DASH_TEXT_DIM, ALIGN_RIGHT, L"V: Rendering an/aus");

    static const struct { const wchar_t* label; int metric; COLORREF color; } cards[] = {
        {L"Epoche", -1, DASH_TEXT},
        {L"Rekord", METRIC_RECORD, DASH_RECORD},
        {L"Fangquote %", METRIC_CATCH, DASH_STEPS},
        {L"Hunter-AVG", METRIC_HUNTER_AVG, DASH_HUNTER},
        {L"Prey-AVG", METRIC_PREY_AVG, DASH_PREY},
        {L"Actor-Loss", METRIC_ACTOR_LOSS, DASH_ACTOR},
        {L"Lernrate \u00d8 x1000", METRIC_PBT_LR, DASH_PBT},
        {L"Sekunden / Epoche", METRIC_SECONDS, DASH_SECONDS},
    };
    const int card_count = (int)(sizeof(cards) / sizeof(cards[0]));
    int card_top = 72, card_height = 62;
    for(int c = 0; c < card_count; c++){
        int card_left = margin + (int)((long long)(width - 2 * margin + gap) * c / card_count);
        int card_right = margin + (int)((long long)(width - 2 * margin + gap) * (c + 1) / card_count) - gap;
        if(cards[c].metric < 0) swprintf(text, 256, L"%d / %d", dashboard_epoch, dash_arena != NULL ? dash_arena->cfg.epochs : 0);
        else format_value(text, 256, last_metric_value(cards[c].metric));
        draw_card(hdc, card_left, card_top, card_right - card_left, card_height, cards[c].label, text, cards[c].color);
    }

    draw_chart_grid(hdc, width, height, card_top + card_height + gap, charts, CHART_COUNT);
}

// ===== param_adjust_view =====
// Kind-Controls (STATIC-Label + EDIT) aus der Registry, 3 Spalten.
#define PARAM_CTRL_MAX 200
#define IDC_PARAM_EDIT_BASE 3000
#define IDC_PARAM_APPLY    3100
#define IDC_PARAM_REVERT   3101
#define IDC_PARAM_STATUS   3102
#define PARAM_COLS 5
#define PARAM_ROW_H 30
#define PARAM_TOP 84

static HWND param_labels[PARAM_CTRL_MAX];
static HWND param_edits[PARAM_CTRL_MAX];
static HWND param_apply = NULL;
static HWND param_revert = NULL;
static HWND param_status = NULL;
static int param_control_count = 0;
static int param_map[PARAM_CTRL_MAX];   // Feld -> Registry-Index (nur Parameter des RL-Modus)
static int param_btn_y = 0;

// Bypass-Symbol: unten neben den Knoepfen; auf ein Feld ziehen pausiert dessen Automatisierung, nochmal ziehen hebt es auf.
static bool bypass_dragging = false;
static HWND bypass_ghost = NULL;
#define BYPASS_COLOR RGB(232, 140, 40)
#define AUTO_COLOR   RGB(205, 225, 250)
#define BYPASS_FILL  RGB(255, 214, 160)
static HBRUSH brush_auto = NULL, brush_bypass = NULL;

static RECT bypass_chip_rect(void){
    RECT r = {320, param_btn_y, 470, param_btn_y + 30};
    return r;
}

static void param_controls_create(HWND parent){
    if(param_apply != NULL) return;
    init_fonts();
    int n = 0;
    for(int r = 0; r < cfg_param_count() && n < PARAM_CTRL_MAX; r++){
        if(cfg_param_visible(cfg_param_at(r), false)) param_map[n++] = r;
    }
    param_control_count = n;
    int col_w = (1440 - 32) / PARAM_COLS;
    int rows = (n + PARAM_COLS - 1) / PARAM_COLS;
    for(int i = 0; i < n; i++){
        const cfg_param* p = cfg_param_at(param_map[i]);
        int col = i / rows;
        int row = i % rows;
        int x = 16 + col * col_w;
        int y = PARAM_TOP + row * PARAM_ROW_H;
        wchar_t label[96];
        swprintf(label, 96, L"%ls%ls", p->label,
                 p->apply == CFG_RESTART ? L" (Reset)" : (p->apply == CFG_EPOCH ? L" (Epoche)" : L""));
        param_labels[i] = CreateWindowExW(0, L"STATIC", label, WS_CHILD | SS_LEFTNOWORDWRAP,
            x, y + 4, col_w - 86, 20, parent, NULL, GetModuleHandleW(NULL), NULL);
        if(p->type == CFG_T_BOOL){
            param_edits[i] = CreateWindowExW(0, L"BUTTON", L"", WS_CHILD | BS_AUTOCHECKBOX | WS_TABSTOP,
                x + col_w - 56, y + 2, 18, 20, parent, (HMENU)(INT_PTR)(IDC_PARAM_EDIT_BASE + i), GetModuleHandleW(NULL), NULL);
        } else {
            param_edits[i] = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | ES_AUTOHSCROLL | WS_TABSTOP,
                x + col_w - 82, y, 74, 23, parent, (HMENU)(INT_PTR)(IDC_PARAM_EDIT_BASE + i), GetModuleHandleW(NULL), NULL);
        }
        SendMessageW(param_labels[i], WM_SETFONT, (WPARAM)font_small, TRUE);
        SendMessageW(param_edits[i], WM_SETFONT, (WPARAM)font_text, TRUE);
    }
    int btn_y = PARAM_TOP + rows * PARAM_ROW_H + 12;
    param_btn_y = btn_y;
    param_apply = CreateWindowExW(0, L"BUTTON", L"Uebernehmen", WS_CHILD | BS_PUSHBUTTON,
        16, btn_y, 140, 30, parent, (HMENU)(INT_PTR)IDC_PARAM_APPLY, GetModuleHandleW(NULL), NULL);
    param_revert = CreateWindowExW(0, L"BUTTON", L"Zuruecksetzen", WS_CHILD | BS_PUSHBUTTON,
        164, btn_y, 140, 30, parent, (HMENU)(INT_PTR)IDC_PARAM_REVERT, GetModuleHandleW(NULL), NULL);
    param_status = CreateWindowExW(0, L"STATIC", L"", WS_CHILD | SS_LEFTNOWORDWRAP,
        486, btn_y + 7, 900, 20, parent, (HMENU)(INT_PTR)IDC_PARAM_STATUS, GetModuleHandleW(NULL), NULL);
    SendMessageW(param_apply, WM_SETFONT, (WPARAM)font_bold, TRUE);
    SendMessageW(param_revert, WM_SETFONT, (WPARAM)font_text, TRUE);
    SendMessageW(param_status, WM_SETFONT, (WPARAM)font_text, TRUE);
}

static void param_controls_show(bool show){
    int cmd = show ? SW_SHOW : SW_HIDE;
    for(int i = 0; i < param_control_count; i++){
        if(param_labels[i]) ShowWindow(param_labels[i], cmd);
        if(param_edits[i]) ShowWindow(param_edits[i], cmd);
    }
    if(param_apply) ShowWindow(param_apply, cmd);
    if(param_revert) ShowWindow(param_revert, cmd);
    if(param_status) ShowWindow(param_status, cmd);
}

static void param_controls_populate(void){
    wchar_t value[64];
    for(int i = 0; i < param_control_count; i++){
        const cfg_param* p = cfg_param_at(param_map[i]);
        // Laufende Automatisierung: das Feld zeigt den aktuellen Wert der Kurve.
        if(app.a != NULL && app_auto_state(p->key) == 1) cfg_set(&app.pending_cfg, p, cfg_get(&app.a->cfg, p));
        if(p->type == CFG_T_BOOL){
            SendMessageW(param_edits[i], BM_SETCHECK, cfg_get(&app.pending_cfg, p) != 0.0 ? BST_CHECKED : BST_UNCHECKED, 0);
        } else {
            cfg_format(&app.pending_cfg, p, value, 64);
            SetWindowTextW(param_edits[i], value);
        }
    }
}

static void param_controls_apply(HWND parent){
    wchar_t wide[64];
    char narrow[64];
    wchar_t overwritten[256] = L"";
    for(int i = 0; i < param_control_count; i++){
        const cfg_param* p = cfg_param_at(param_map[i]);
        if(p->type == CFG_T_BOOL){
            cfg_set(&app.pending_cfg, p, SendMessageW(param_edits[i], BM_GETCHECK, 0, 0) == BST_CHECKED ? 1.0 : 0.0);
            continue;
        }
        GetWindowTextW(param_edits[i], wide, 64);
        WideCharToMultiByte(CP_UTF8, 0, wide, -1, narrow, sizeof(narrow), NULL, NULL);
        double v;
        if(!cfg_parse(p, narrow, &v)){
            wchar_t msg[160];
            swprintf(msg, 160, L"Ungueltiger Wert bei \"%ls\"", p->label);
            SetWindowTextW(param_status, msg);
            SetFocus(param_edits[i]);
            return;
        }
        // Von Hand geaendert, aber die Automatisierung laeuft: wuerde zur naechsten Epoche ueberschrieben.
        if(app.a != NULL && app_auto_state(p->key) == 1 && v != cfg_get(&app.a->cfg, p)){
            size_t len = wcslen(overwritten);
            if(len < 200) swprintf(overwritten + len, 256 - len, L"%ls%ls", len > 0 ? L", " : L"", p->label);
        }
        cfg_set(&app.pending_cfg, p, v);
    }
    app_apply_pending(parent);
    if(overwritten[0] != L'\0'){
        wchar_t msg[400];
        swprintf(msg, 400, L"Automatisiert, wird ueberschrieben: %ls  \u2192  Bypass-Symbol auf das Feld ziehen", overwritten);
        param_controls_populate();
        SetWindowTextW(param_status, msg);
        InvalidateRect(parent, NULL, TRUE);
        return;
    }
    param_controls_populate();
    SetWindowTextW(param_status, app.pending_valid
        ? L"Uebernommen (markierte Werte gelten ab naechster Epoche)"
        : L"Uebernommen");
    InvalidateRect(parent, NULL, TRUE);
}

static void set_dashboard_mode(HWND hwnd, dashboard_mode mode){
    app.dashboard_mode = mode;
    param_controls_create(hwnd);
    param_controls_show(mode == DASH_PARAMS);
    if(mode == DASH_PARAMS) param_controls_populate();
    InvalidateRect(hwnd, NULL, TRUE);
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
    if((msg == WM_CTLCOLOREDIT || msg == WM_CTLCOLORSTATIC || msg == WM_CTLCOLORBTN) && app.dashboard_mode == DASH_PARAMS){
        int i = GetDlgCtrlID((HWND)lparam) - IDC_PARAM_EDIT_BASE;
        if(i >= 0 && i < param_control_count){
            int state = app_auto_state(cfg_param_at(param_map[i])->key);
            if(state != 0){
                if(brush_auto == NULL) brush_auto = CreateSolidBrush(AUTO_COLOR);
                if(brush_bypass == NULL) brush_bypass = CreateSolidBrush(BYPASS_FILL);
                SetBkColor((HDC)wparam, state == 2 ? BYPASS_FILL : AUTO_COLOR);
                return (LRESULT)(state == 2 ? brush_bypass : brush_auto);
            }
        }
        return DefWindowProcW(hwnd, msg, wparam, lparam);
    }
    if(msg == WM_MOUSEMOVE && bypass_dragging){
        POINT pt = {(short)LOWORD(lparam), (short)HIWORD(lparam)};
        ClientToScreen(hwnd, &pt);
        if(bypass_ghost) SetWindowPos(bypass_ghost, HWND_TOPMOST, pt.x + 12, pt.y + 10, 0, 0, SWP_NOSIZE | SWP_NOACTIVATE);
        return 0;
    }
    if(msg == WM_LBUTTONUP && bypass_dragging){
        bypass_dragging = false;
        ReleaseCapture();
        if(bypass_ghost){ DestroyWindow(bypass_ghost); bypass_ghost = NULL; }
        POINT pt = {(short)LOWORD(lparam), (short)HIWORD(lparam)};
        ClientToScreen(hwnd, &pt);
        int hit = -1;
        for(int i = 0; i < param_control_count && hit < 0; i++){
            RECT re, rl;
            GetWindowRect(param_edits[i], &re);
            GetWindowRect(param_labels[i], &rl);
            if(PtInRect(&re, pt) || PtInRect(&rl, pt)) hit = i;
        }
        if(hit >= 0){
            const cfg_param* p = cfg_param_at(param_map[hit]);
            int state = app_toggle_auto_bypass(p->key);
            wchar_t msg_text[200];
            if(state < 0) swprintf(msg_text, 200, L"\"%ls\" ist nicht automatisiert", p->label);
            else if(state == 1) swprintf(msg_text, 200, L"Bypass: \"%ls\" folgt nicht mehr der Automatisierung, der Wert im Feld gilt", p->label);
            else swprintf(msg_text, 200, L"\"%ls\" folgt wieder der Automatisierung (ab naechster Epoche)", p->label);
            SetWindowTextW(param_status, msg_text);
            if(state >= 0){
                param_controls_populate();
                InvalidateRect(param_edits[hit], NULL, TRUE);
            }
        }
        return 0;
    }
    if(msg == WM_CAPTURECHANGED && bypass_dragging){
        bypass_dragging = false;
        if(bypass_ghost){ DestroyWindow(bypass_ghost); bypass_ghost = NULL; }
        return 0;
    }
    if(msg == WM_LBUTTONDOWN){
        int mx = (int)(short)LOWORD(lparam);
        int my = (int)(short)HIWORD(lparam);
        RECT chip = bypass_chip_rect();
        if(app.dashboard_mode == DASH_PARAMS && mx >= chip.left && mx <= chip.right && my >= chip.top && my <= chip.bottom){
            bypass_dragging = true;
            SetCapture(hwnd);
            POINT pt = {mx, my};
            ClientToScreen(hwnd, &pt);
            bypass_ghost = CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_TOPMOST | WS_EX_NOACTIVATE, L"STATIC", L"\u21B7 Bypass",
                WS_POPUP | WS_BORDER | SS_CENTER | SS_CENTERIMAGE, pt.x + 12, pt.y + 10, 100, 24, hwnd, NULL, GetModuleHandleW(NULL), NULL);
            if(bypass_ghost){
                SendMessageW(bypass_ghost, WM_SETFONT, (WPARAM)font_bold, TRUE);
                ShowWindow(bypass_ghost, SW_SHOWNOACTIVATE);
            }
            return 0;
        }
        if(app.evo != NULL && mx >= live_cluster_rect.left && mx <= live_cluster_rect.right &&
           my >= live_cluster_rect.top && my <= live_cluster_rect.bottom){
            app.evo_live_cluster = !app.evo_live_cluster;
            printf("  [Live-Cluster] %s\n", app.evo_live_cluster ? "an: Cluster-Analyse nach jeder Epoche" : "aus");
            dashboard_dirty = true;
            InvalidateRect(hwnd, NULL, FALSE);
            return 0;
        }
        if(app.evo != NULL && mx >= distribution_rect.left && mx <= distribution_rect.right &&
           my >= distribution_rect.top && my <= distribution_rect.bottom){
            if(view_evo_is_paused()){
                app_prepare_evo_view();
                view_distribution_open(app.evo, NULL, -1, hwnd);
            }
            return 0;
        }
        RECT client;
        GetClientRect(hwnd, &client);
        int width = client.right - client.left;
        for(int i = 0; i < 2 && app.evo == NULL; i++){
            RECT r = tab_rect(i, width);
            if(mx >= r.left && mx <= r.right && my >= r.top && my <= r.bottom){
                set_dashboard_mode(hwnd, i == 0 ? DASH_PARAMS : DASH_METRICS);
                return 0;
            }
        }
        return 0;
    }
    if(msg == WM_COMMAND){
        int id = LOWORD(wparam);
        if(id == IDC_PARAM_APPLY && HIWORD(wparam) == BN_CLICKED){
            param_controls_apply(hwnd);
            return 0;
        }
        if(id == IDC_PARAM_REVERT && HIWORD(wparam) == BN_CLICKED){
            app.pending_cfg = app.a->cfg;
            param_controls_populate();
            SetWindowTextW(param_status, L"Aktuelle Werte geladen");
            return 0;
        }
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
            if(app.dashboard_mode == DASH_PARAMS){
                RECT full = {0, 0, width, height};
                HBRUSH background = CreateSolidBrush(DASH_BACKGROUND);
                FillRect(buffer_dc, &full, background);
                DeleteObject(background);
                put_text(buffer_dc, 16, 12, font_title, DASH_TEXT, ALIGN_LEFT, L"Parameter anpassen");
                put_text(buffer_dc, 16, 44, font_text, DASH_TEXT_DIM, ALIGN_LEFT,
                    L"Wirken sofort  \u00b7  (Epoche) = ab naechster Epoche  \u00b7  (Reset) = setzt Training zurueck  \u00b7  "
                    L"blau = automatisiert, orange = Bypass (Symbol unten aufs Feld ziehen, nochmal ziehen hebt ihn auf)");
                draw_tabs(buffer_dc, width);
                RECT chip = bypass_chip_rect();
                HBRUSH chip_brush = CreateSolidBrush(BYPASS_COLOR);
                HPEN chip_pen = CreatePen(PS_SOLID, 1, RGB(170, 90, 20));
                HGDIOBJ ob = SelectObject(buffer_dc, chip_brush), op = SelectObject(buffer_dc, chip_pen);
                RoundRect(buffer_dc, chip.left, chip.top, chip.right, chip.bottom, 14, 14);
                SelectObject(buffer_dc, ob);
                SelectObject(buffer_dc, op);
                DeleteObject(chip_brush);
                DeleteObject(chip_pen);
                put_text(buffer_dc, (chip.left + chip.right) / 2, chip.top + 6, font_bold, RGB(255, 255, 255), ALIGN_CENTER, L"\u21B7 Bypass ziehen");
            } else {
                paint_dashboard(buffer_dc, width, height);
            }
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

void view_dashboard_create(void){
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

void view_dashboard_repaint(void){
    dashboard_dirty = false;
    dashboard_last_paint = GetTickCount64();
    if(dashboard_window == NULL || IsIconic(dashboard_window)) return;
    InvalidateRect(dashboard_window, NULL, FALSE);
    UpdateWindow(dashboard_window);
}

void view_dashboard_tick(void){
    ULONGLONG now = GetTickCount64();
    if(dashboard_dirty && now - dashboard_last_paint >= 100) view_dashboard_repaint();
}

static int dash_new_row(int epoch){
    if(metric_count == MAX_EPOCH_HISTORY){
        for(int m = 0; m < METRIC_COUNT; m++){
            memmove(metric_history[m], metric_history[m] + 1, sizeof(double) * (MAX_EPOCH_HISTORY - 1));
        }
        metric_count--;
    }
    int i = metric_count++;
    metric_first_epoch = epoch - i;
    for(int m = 0; m < METRIC_COUNT; m++) metric_history[m][i] = NAN;
    return i;
}

void dashboard_record_evo_epoch(const evo_world* w, int epoch, double seconds, bool rendered){
    static long long prev[2][4];   // Geburten, gefressen, verhungert je Art beim letzten Aufruf
    dash_evo = w;
    int i = dash_new_row(epoch);
    const evo_species_stats* h = &w->st[EVO_HUNTER];
    const evo_species_stats* p = &w->st[EVO_PREY];
    metric_history[EVO_M_PREY][i] = p->alive;
    metric_history[EVO_M_HUNTER][i] = h->alive;
    metric_history[EVO_M_SURV_H][i] = evo_survival(w, EVO_HUNTER);
    metric_history[EVO_M_SURV_P][i] = evo_survival(w, EVO_PREY);
    metric_history[EVO_M_PREY_BIRTHS][i] = (double)(p->births - prev[EVO_PREY][0]);
    metric_history[EVO_M_PREY_EATEN][i] = (double)(p->deaths_eaten - prev[EVO_PREY][1]);
    metric_history[EVO_M_HUNTER_BIRTHS][i] = (double)(h->births - prev[EVO_HUNTER][0]);
    metric_history[EVO_M_HUNTER_STARVED][i] = (double)(h->deaths_starved - prev[EVO_HUNTER][2]);
    for(int s = 0; s < 2; s++){
        prev[s][0] = w->st[s].births;
        prev[s][1] = w->st[s].deaths_eaten;
        prev[s][2] = w->st[s].deaths_starved;
    }
    metric_history[EVO_M_SIZE_H][i] = h->mean[0];
    metric_history[EVO_M_SIZE_P][i] = p->mean[0];
    metric_history[EVO_M_MUSCLE_H][i] = h->mean[1];
    metric_history[EVO_M_MUSCLE_P][i] = p->mean[1];
    metric_history[EVO_M_SIGHT_H][i] = h->mean[2];
    metric_history[EVO_M_SIGHT_P][i] = p->mean[2];
    metric_history[EVO_M_STAG][i] = 100.0 * w->stagnation;
    metric_history[EVO_M_STAG_H][i] = 100.0 * w->stag_species[EVO_HUNTER];
    metric_history[EVO_M_STAG_P][i] = 100.0 * w->stag_species[EVO_PREY];
    metric_history[EVO_M_SPEED_H][i] = h->mean_speed;
    metric_history[EVO_M_SPEED_P][i] = p->mean_speed;
    metric_history[EVO_M_TOL_H][i] = h->mean[20];
    metric_history[EVO_M_TOL_P][i] = p->mean[20];
    metric_history[EVO_M_THRESH_H][i] = h->mean[3];
    metric_history[EVO_M_THRESH_P][i] = p->mean[3];
    // Investition: was tatsaechlich gilt (mit evo_invest_output der Netz-Wunsch, sonst das Gen)
    metric_history[EVO_M_INVEST_H][i] = w->cfg.evo_invest_output ? h->mean_invest_net : h->mean[4];
    metric_history[EVO_M_INVEST_P][i] = w->cfg.evo_invest_output ? p->mean_invest_net : p->mean[4];
    metric_history[EVO_M_FERT_H][i] = h->mean[5];
    metric_history[EVO_M_FERT_P][i] = p->mean[5];
    metric_history[EVO_M_SEXUAL_H][i] = 100.0 * h->mean[7];
    metric_history[EVO_M_SEXUAL_P][i] = 100.0 * p->mean[7];
    metric_history[EVO_M_HEBB_H][i] = h->mean[9];
    metric_history[EVO_M_HEBB_P][i] = p->mean[9];
    metric_history[EVO_M_DENSITY_H][i] = 100.0 * h->mean_density;
    metric_history[EVO_M_DENSITY_P][i] = 100.0 * p->mean_density;
    metric_history[EVO_M_HIDDEN_H][i] = h->mean_hidden;
    metric_history[EVO_M_HIDDEN_P][i] = p->mean_hidden;
    metric_history[EVO_M_MEMORY_P][i] = p->mean_memory;
    metric_history[EVO_M_MEMORY_H][i] = h->mean_memory;
    metric_history[EVO_M_LAYERS_P][i] = p->mean_layers;
    metric_history[EVO_M_LAYERS_H][i] = h->mean_layers;
    double grass = 0.0;
    for(int k = 0; k < w->grid * w->grid; k++) grass += w->grass[k];
    metric_history[EVO_M_GRASS][i] = grass;
    metric_history[EVO_M_COST][i] = w->cfg.evo_easy_cost_factor + (1.0 - w->cfg.evo_easy_cost_factor) * w->easy;
    metric_history[EVO_M_GEN_P][i] = p->max_generation;
    metric_history[EVO_M_STEP][i] = (double)w->step;
    metric_history[EVO_M_MATE_H][i] = w->cfg.evo_mate_output ? 100.0 * h->mate_share : NAN;
    metric_history[EVO_M_MATE_P][i] = w->cfg.evo_mate_output ? 100.0 * p->mate_share : NAN;

    {
        // Live-Cluster: nur wenn die Analyse zu diesem Step gerechnet wurde, sonst Luecke
        int k;
        double fst;
        bool hk = app.evo_live_cluster && view_cluster_latest(EVO_HUNTER, w->step, &k, &fst);
        metric_history[EVO_M_CL_K_H][i] = hk ? k : NAN;
        metric_history[EVO_M_CL_FST_H][i] = hk ? fst : NAN;
        bool pk = app.evo_live_cluster && view_cluster_latest(EVO_PREY, w->step, &k, &fst);
        metric_history[EVO_M_CL_K_P][i] = pk ? k : NAN;
        metric_history[EVO_M_CL_FST_P][i] = pk ? fst : NAN;
    }
    metric_history[METRIC_SECONDS][i] = seconds;
    dashboard_epoch = epoch;
    dashboard_rendering = rendered;
    dashboard_dirty = true;
}

void dashboard_set_rendering(bool rendered){
    if(dashboard_rendering == rendered) return;
    dashboard_rendering = rendered;
    dashboard_dirty = true;
}

void dashboard_record_epoch(arena* a, int epoch, double seconds, bool rendered){
    dash_arena = a;
    if(metric_count == MAX_EPOCH_HISTORY){
        for(int m = 0; m < METRIC_COUNT; m++){
            memmove(metric_history[m], metric_history[m] + 1, sizeof(double) * (MAX_EPOCH_HISTORY - 1));
        }
        metric_count--;
    }
    int i = metric_count++;
    metric_first_epoch = epoch - i;
    bool hunters_live = a->last_epoch_kind != EPOCH_HOF_HUNTERS;
    bool preys_live = a->last_epoch_kind != EPOCH_HOF_PREYS;
    double catch_percent = 100.0 * a->last_epoch_catch_fraction;
    metric_history[METRIC_BEST_HUNTER][i] = hunters_live ? a->best_hunter_score : NAN;
    metric_history[METRIC_RECORD][i] = a->record_hunter_score;
    metric_history[METRIC_HUNTER_AVG][i] = hunters_live ? a->last_epoch_hunter_avg : NAN;
    metric_history[METRIC_PREY_AVG][i] = preys_live ? a->last_epoch_prey_avg : NAN;
    metric_history[METRIC_CATCH][i] = a->last_epoch_kind == EPOCH_NORMAL ? catch_percent : NAN;
    metric_history[METRIC_CATCH_VS_HOF_PREYS][i] = a->last_epoch_kind == EPOCH_HOF_PREYS ? catch_percent : NAN;
    metric_history[METRIC_CATCH_HOF_HUNTERS][i] = a->last_epoch_kind == EPOCH_HOF_HUNTERS ? catch_percent : NAN;
    metric_history[METRIC_ACTOR_LOSS][i] = a->last_epoch_actor_loss;
    metric_history[METRIC_NN_HIDDEN][i] = a->mean_hidden;
    metric_history[METRIC_NN_MEMORY][i] = a->mean_memory;
    metric_history[METRIC_NN_LAYERS][i] = a->mean_layers;
    metric_history[METRIC_ANCHOR_HUNTERS][i] = a->last_anchor_score[0];
    metric_history[METRIC_ANCHOR_PREYS][i] = a->last_anchor_score[1];
    metric_history[METRIC_PBT_LR][i] = 1000.0 * a->mean_actor_lr;
    metric_history[METRIC_PBT_N_STEP][i] = a->mean_n_step;
    metric_history[METRIC_CRITIC_EV][i] = a->mean_critic_ev;
    metric_history[METRIC_UPDATES][i] = (double)a->last_epoch_rl_updates;
    metric_history[METRIC_STEPS][i] = (double)a->last_epoch_steps;
    metric_history[METRIC_STEP_LIMIT][i] = (double)a->current_step_limit;
    metric_history[METRIC_ACTION_STD][i] = a->current_action_std;
    metric_history[METRIC_SECONDS][i] = seconds;
    dashboard_epoch = epoch;
    dashboard_rendering = rendered;
    dashboard_dirty = true;
}
