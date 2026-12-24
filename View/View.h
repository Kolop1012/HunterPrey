#ifndef VIEW_H
#define VIEW_H

#include <stdbool.h>
#include <stddef.h>
#include <windows.h>
#include "../Model/Config.h"

struct arena;
typedef struct arena arena;

// ===== Gemeinsame Farben (Dashboard-Stil) =====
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
#define DASH_PBT        RGB(255, 107, 129)
#define DASH_UPDATES    RGB(46, 213, 190)
#define DASH_STEPS      RGB(120, 224, 143)
#define DASH_STD        RGB(254, 202, 87)
#define DASH_SECONDS    RGB(160, 174, 208)
#define DASH_ALERT      RGB(255, 107, 129)

// ===== Gemeinsame Fonts =====
extern HFONT font_small;
extern HFONT font_text;
extern HFONT font_bold;
extern HFONT font_value;
extern HFONT font_title;
HFONT make_font(int pixels, int weight);
void init_fonts(void);

// ===== Zeichen-Helfer =====
typedef enum { ALIGN_LEFT, ALIGN_CENTER, ALIGN_RIGHT } text_align;
int      text_width(HDC hdc, HFONT font, const wchar_t* text);
void     put_text(HDC hdc, int x, int y, HFONT font, COLORREF color, text_align align, const wchar_t* text);
void     fill_round_rect(HDC hdc, int left, int top, int right, int bottom, int radius, COLORREF fill, COLORREF border);
void     draw_line(HDC hdc, int x1, int y1, int x2, int y2, COLORREF color);
COLORREF blend_color(COLORREF a, COLORREF b, double amount);
void     format_value(wchar_t* buffer, size_t size, double value);
void     format_tick(wchar_t* buffer, size_t size, double value, double step);
double   nice_number(double value);
double   now_seconds(void);

typedef struct axis_scale{
    double lo;
    double step;
    int ticks;
} axis_scale;
axis_scale make_axis(double lo, double hi, int fixed_ticks);

// ===== Fenster-Infrastruktur =====
bool register_window_class(const wchar_t* class_name, WNDPROC proc);
void process_window_messages(void);
void view_pump_events(void);   // Nachrichten pumpen + Dashboard-Repaint-Takt

typedef struct arena_resize{
    int size, preferred, drag_size, drag_x, drag_y;
    bool dragging;
} arena_resize;

#define ARENA_RESIZE_INIT {ARENA_SIZE, ARENA_SIZE, 0, 0, 0, false}
#define ARENA_RENDER_MAX 4096
void arena_resize_fit(arena_resize* r, int width, int height, int panel_width);
bool arena_resize_hit(const arena_resize* r, int x, int y);
bool arena_resize_begin(arena_resize* r, int x, int y);
void arena_resize_move(arena_resize* r, int x, int y, int width, int height, int panel_width);
void arena_resize_draw(HDC dc, const arena_resize* r);
void arena_resize_min_track(HWND hwnd, MINMAXINFO* info, int panel_width);

// ===== Arena-Fenster =====
// Ein Frame pro Simulationsschritt (mit interner Wiedergabe-Bremsung).
void view_arena_frame(arena* a, int epoch, int step);

// ===== Evolutions-Fenster =====
struct evo_world;
void view_evo_frame(const struct evo_world* w, int epoch);
bool view_evo_is_paused(void);
void view_evo_redraw(void);   // Arena beim naechsten Durchlauf (auch in der Pause) neu zeichnen

// ===== Gehirn-Ansicht (Evolutions-Modus, ViewBrain.c) =====
// Pause + Klick auf einen Agenten oeffnet ein Fenster mit seinem Netz (bis zu 8 gleichzeitig).
void view_brain_open(const struct evo_world* w, int agent_index);
void view_brain_update(const struct evo_world* w, bool force);   // Kopien auffrischen (gedrosselt, force = sofort)
bool view_brain_tracks(long long id);

// ===== Genetische Cluster (Evolutions-Modus, ViewCluster.c) =====
// Rechnet beide Arten neu und zeigt sie (oeffnet das Fenster bei Bedarf, ohne den Fokus zu nehmen).
// Tasten im Cluster-Fenster gehen an owner (das Weltfenster).
void view_cluster_show(const struct evo_world* w, HWND owner);   // owner NULL = bisherigen behalten
// Ergebnis der letzten Rechnung fuer eine Art (false = noch keine oder nicht von diesem Step)
bool view_cluster_latest(int species, long long step, int* k, double* fst);

struct evo_cluster_result;
void view_distribution_open(const struct evo_world* w, const struct evo_cluster_result* cluster, int selected, HWND owner);
void view_lineage_open(HWND owner);
COLORREF view_look_color(int species, double t);

// ===== Dashboard-Fenster =====
void view_dashboard_create(void);
void view_dashboard_repaint(void);
void view_dashboard_tick(void);
void dashboard_record_epoch(arena* a, int epoch, double seconds, bool rendered);
void dashboard_record_evo_epoch(const struct evo_world* w, int epoch, double seconds, bool rendered);
void dashboard_set_rendering(bool rendered);

// ===== Start-Konfigurationsfenster (modal) =====
// Befuellt cfg ueber die GUI; checkpoint_out erhaelt den gewaehlten Checkpoint-Pfad oder "".
// Rueckgabe false = abgebrochen/beendet.
bool view_config_run(sim_config* cfg, char* checkpoint_out, size_t checkpoint_size);

#endif
