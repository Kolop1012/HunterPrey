#include <stdio.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include <commctrl.h>
#include "../Model/Config.h"
#include "../Model/NeuralLogic.h"
#include "../Model/Persistence.h"
#include "View.h"
#include "../Control/App.h"

// Startfenster (modal): Preset-Auswahl, Checkpoint-Auswahl und ein Eingabefeld
// je Registry-Parameter. "Training starten" uebernimmt die Werte in cfg_target.

#define CFG_EDIT_MAX 256
#define IDC_CFG_EDIT_BASE 6000
#define IDC_PRESET_COMBO   4100
#define IDC_PRESET_SELECT  4101
#define IDC_PRESET_NAME    4102
#define IDC_PRESET_SAVE    4103
#define IDC_SESSION_COMBO  4104
#define IDC_CFG_TRAIN      4105
#define IDC_CFG_QUIT       4106
#define IDC_CFG_STATUS     4107
#define IDC_AUTO_TOGGLE    4108
#define IDC_AUTO_COMBO     4109
#define IDC_AUTO_SELECT    4110
#define IDC_AUTO_MAX       4111
#define IDC_AUTO_START     4112
#define IDC_PRESET_RANDOM  4113

#define CFG_COLS 6
#define CFG_COL_W 290
#define CFG_WIN_W (16 + CFG_COLS * CFG_COL_W + 30)
#define CFG_ROW_H 26
#define CFG_GRID_TOP 92

static sim_config* cfg_target = NULL;
static char* ckpt_out = NULL;
static size_t ckpt_out_size = 0;
static bool cfg_accepted = false;

static HWND preset_combo = NULL;
static HWND preset_name_edit = NULL;
static HWND session_combo = NULL;
static HWND cfg_status = NULL;
static HWND cfg_edits[CFG_EDIT_MAX];
static HWND cfg_labels[CFG_EDIT_MAX];
static int cfg_edit_count = 0;
static int cfg_btn_y = 0;

// Evolutions-Modus: der Schalter "EVOLUTIONS-MODUS" zeigt nur die Parameter dieses Modus (cfg_param_visible)
// und faerbt das Fenster hellgruen.
static bool evo_view = false;
static bool auto_mode;   // (Definition weiter unten)
static HWND cfg_train_btn = NULL, session_label = NULL;
static HBRUSH evo_brush = NULL;
#define EVO_BG RGB(214, 240, 208)

// ===== Anordnung: Kategorien (Ueberschrift + Felder), spaltenweise von oben nach unten =====
// Reihenfolge und Gruppen kommen aus cfg_layout_items() (Config.c). Eine Ueberschrift belegt eine Zeile; eine
// Gruppe, die in eine Spalte passt, wird nicht auf zwei Spalten verteilt.
#define CFG_ITEMS_MAX 400
#define CFG_HEADERS_MAX 40
static HWND cfg_headers[CFG_HEADERS_MAX];
static HFONT cfg_header_font = NULL;

// Setzt col/row fuer alle Eintraege bei gegebener Zeilenzahl; Rueckgabe: benoetigte Spalten.
static int cfg_place(const cfg_layout_item* items, int n, int rows, int* col, int* row){
    int c = 0, r = 0;
    for(int k = 0; k < n; k++){
        if(items[k].param < 0 && r > 0){
            int size = 1;                          // Ueberschrift + Felder der Gruppe
            while(k + size < n && items[k + size].param >= 0) size++;
            r++;                                   // Leerzeile vor einer neuen Gruppe
            // Gruppe zusammenhalten, wenn sie in eine Spalte passt; Ueberschrift nie in der letzten Zeile
            if(r >= rows - 1 || (size <= rows && r + size > rows)){ c++; r = 0; }
        }
        col[k] = c;
        row[k] = r;
        r++;
        if(r >= rows){ c++; r = 0; }
    }
    return r == 0 ? c : c + 1;
}

static int cfg_rows_for(bool evo){
    cfg_layout_item items[CFG_ITEMS_MAX];
    int col[CFG_ITEMS_MAX], row[CFG_ITEMS_MAX];
    int n = cfg_layout_items(evo, items, CFG_ITEMS_MAX);
    int rows = (n + CFG_COLS - 1) / CFG_COLS;
    if(rows < 1) rows = 1;
    while(cfg_place(items, n, rows, col, row) > CFG_COLS) rows++;
    return rows;
}

static int cfg_max_rows(void){
    int a = cfg_rows_for(false), b = cfg_rows_for(true);
    return a > b ? a : b;
}

static void cfg_create_headers(HWND hwnd, HINSTANCE inst){
    if(cfg_header_font == NULL){
        cfg_header_font = CreateFontW(-15, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                                      CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
    }
    for(int h = 0; h < CFG_HEADERS_MAX; h++){
        cfg_headers[h] = CreateWindowExW(0, L"STATIC", L"", WS_CHILD | SS_LEFTNOWORDWRAP,
            0, 0, CFG_COL_W - 16, 20, hwnd, NULL, inst, NULL);
        SendMessageW(cfg_headers[h], WM_SETFONT, (WPARAM)cfg_header_font, FALSE);
    }
}

static bool cfg_is_header(HWND w){
    for(int h = 0; h < CFG_HEADERS_MAX; h++) if(cfg_headers[h] == w) return true;
    return false;
}

// Ordnet die Felder des aktuellen Modus nach Kategorien an und versteckt alles andere.
static void cfg_layout_fields(void){
    cfg_layout_item items[CFG_ITEMS_MAX];
    int col[CFG_ITEMS_MAX], row[CFG_ITEMS_MAX];
    int n = cfg_layout_items(evo_view, items, CFG_ITEMS_MAX);
    int rows = cfg_rows_for(evo_view);
    cfg_place(items, n, rows, col, row);
    bool* shown = calloc((size_t)(cfg_edit_count > 0 ? cfg_edit_count : 1), sizeof(bool));
    int h = 0;
    for(int k = 0; k < n; k++){
        int x = 16 + col[k] * CFG_COL_W;
        int y = CFG_GRID_TOP + row[k] * CFG_ROW_H;
        if(items[k].param < 0){
            if(h >= CFG_HEADERS_MAX || cfg_headers[h] == NULL) continue;
            SetWindowTextW(cfg_headers[h], items[k].header);
            SetWindowPos(cfg_headers[h], NULL, x, y + 6, 0, 0, SWP_NOSIZE | SWP_NOZORDER);
            ShowWindow(cfg_headers[h], auto_mode ? SW_HIDE : SW_SHOW);
            h++;
            continue;
        }
        int i = items[k].param;
        if(i >= cfg_edit_count) continue;
        const cfg_param* p = cfg_param_at(i);
        shown[i] = true;
        SetWindowPos(cfg_labels[i], NULL, x, y + 4, 0, 0, SWP_NOSIZE | SWP_NOZORDER);
        if(p->type == CFG_T_BOOL) SetWindowPos(cfg_edits[i], NULL, x + CFG_COL_W - 60, y + 2, 0, 0, SWP_NOSIZE | SWP_NOZORDER);
        else SetWindowPos(cfg_edits[i], NULL, x + CFG_COL_W - 88, y, 0, 0, SWP_NOSIZE | SWP_NOZORDER);
    }
    for(; h < CFG_HEADERS_MAX; h++) if(cfg_headers[h]) ShowWindow(cfg_headers[h], SW_HIDE);
    for(int i = 0; i < cfg_edit_count; i++){
        bool vis = shown[i] && !auto_mode;
        ShowWindow(cfg_labels[i], vis ? SW_SHOW : SW_HIDE);
        ShowWindow(cfg_edits[i], vis ? SW_SHOW : SW_HIDE);
    }
    free(shown);
    if(session_combo) ShowWindow(session_combo, evo_view ? SW_HIDE : SW_SHOW);
    if(session_label) ShowWindow(session_label, evo_view ? SW_HIDE : SW_SHOW);
    if(cfg_train_btn) SetWindowTextW(cfg_train_btn, evo_view ? L"Evolution starten" : L"Training starten");
    if(cfg_edit_count > 0) InvalidateRect(GetParent(cfg_labels[0]), NULL, TRUE);
}

static void cfg_set_evo_view(HWND hwnd, bool on){
    evo_view = on;
    cfg_layout_fields();
    InvalidateRect(hwnd, NULL, TRUE);
}

// ===== Tooltips: Erklaerung je Parameter beim Ueberfahren von Beschriftung oder Feld =====
// comctl32 wird zur Laufzeit geladen, damit der Build-Befehl gleich bleibt.
static HWND cfg_tooltip = NULL;

static void cfg_create_tooltips(HWND hwnd, HINSTANCE inst){
    HMODULE cc = LoadLibraryW(L"comctl32.dll");
    if(cc == NULL) return;
    typedef BOOL (WINAPI *icc_fn)(const INITCOMMONCONTROLSEX*);
    icc_fn icc = (icc_fn)(void*)GetProcAddress(cc, "InitCommonControlsEx");
    if(icc != NULL){
        INITCOMMONCONTROLSEX x = {sizeof(x), ICC_WIN95_CLASSES};
        icc(&x);
    }
    cfg_tooltip = CreateWindowExW(WS_EX_TOPMOST, TOOLTIPS_CLASSW, NULL, WS_POPUP | TTS_ALWAYSTIP | TTS_NOPREFIX,
        CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT, hwnd, NULL, inst, NULL);
    if(cfg_tooltip == NULL) return;
    SendMessageW(cfg_tooltip, TTM_SETMAXTIPWIDTH, 0, 440);
    SendMessageW(cfg_tooltip, TTM_SETDELAYTIME, TTDT_AUTOPOP, 30000);
    SendMessageW(cfg_tooltip, TTM_SETDELAYTIME, TTDT_INITIAL, 350);
    for(int i = 0; i < cfg_edit_count; i++){
        HWND parts[2] = {cfg_labels[i], cfg_edits[i]};
        for(int k = 0; k < 2; k++){
            TOOLINFOW ti;
            memset(&ti, 0, sizeof(ti));
            ti.cbSize = TTTOOLINFOW_V2_SIZE;   // ohne Manifest laeuft comctl32 v5; die volle Groesse lehnt es ab
            ti.uFlags = TTF_IDISHWND | TTF_SUBCLASS;
            ti.hwnd = hwnd;
            ti.uId = (UINT_PTR)parts[k];
            ti.lpszText = LPSTR_TEXTCALLBACKW;
            SendMessageW(cfg_tooltip, TTM_ADDTOOLW, 0, (LPARAM)&ti);
        }
    }
}

// Text erst beim Anzeigen bauen: Erklaerung + Schluessel, Bereich und wann eine Aenderung wirkt.
static bool cfg_tooltip_text(NMHDR* hdr){
    if(cfg_tooltip == NULL || hdr->hwndFrom != cfg_tooltip || hdr->code != TTN_GETDISPINFOW) return false;
    NMTTDISPINFOW* d = (NMTTDISPINFOW*)hdr;
    HWND child = (HWND)d->hdr.idFrom;
    static wchar_t text[2400];
    for(int i = 0; i < cfg_edit_count; i++){
        if(child != cfg_labels[i] && child != cfg_edits[i]) continue;
        const cfg_param* p = cfg_param_at(i);
        const wchar_t* help = cfg_param_help(p->key);
        const wchar_t* when = p->apply == CFG_LIVE ? L"sofort" : (p->apply == CFG_EPOCH ? L"ab naechster Epoche" : L"Neustart des Trainings");
        wchar_t range[96];
        if(p->type == CFG_T_BOOL) swprintf(range, 96, L"an/aus");
        else if(p->max >= CFG_NO_MAX) swprintf(range, 96, L"ab %g", p->min);
        else swprintf(range, 96, L"%g bis %g", p->min, p->max);
        // im Evolutions-Modus zusaetzlich: ist der Wert genetisch veraenderlich?
        swprintf(text, 2400, L"%ls%ls%ls\n\n%hs  \u00b7  %ls  \u00b7  Aenderung im Lauf: %ls",
                 help != NULL ? help : p->label, evo_view ? L"\n\n" : L"", evo_view ? cfg_param_genetics(p->key) : L"",
                 p->key, range, when);
        d->lpszText = text;
        return true;
    }
    return false;
}

static HBRUSH cfg_bg_brush(void){
    if(!evo_view) return GetSysColorBrush(COLOR_3DFACE);
    if(evo_brush == NULL) evo_brush = CreateSolidBrush(EVO_BG);
    return evo_brush;
}

// ===== Ansicht "Automatisierung" =====
// Statt der Parameterfelder: Auswahlliste + "Auswaehlen" + Max-Feld, darunter ein Diagramm (x = Epoche,
// y = Wert relativ zu einem Referenzwert je Linie). Jede Automatisierung ist eine Linie vom eingestellten Wert
// (Epoche 1) zum Max-Wert; der Punkt am Ende verschiebt Max (y) und Ziel-Epoche (x), der Punkt in der Mitte
// biegt die Kurve. Rechtsklick auf den Endpunkt entfernt die Automatisierung. Der Startpunkt (Epoche 1) ist der
// eingestellte Wert des Parameters: ihn ziehen oder das Feld "Start" aendern schreibt ins Parameterfeld.
static bool auto_mode = false;
static HWND auto_toggle = NULL, auto_combo = NULL, auto_select = NULL, auto_max_label = NULL, auto_max_edit = NULL, auto_hint = NULL,
            auto_start_label = NULL, auto_start_edit = NULL;
static const cfg_param* auto_cands[CFG_EDIT_MAX];
static int auto_cand_count = 0;
static double auto_ref[CFG_AUTO_MAX];   // y-Skala je Linie: y = Wert / ref, Achse 0 .. 1.5
static int auto_active = -1;
static int drag_kind = 0;               // 0 nichts, 1 Endpunkt, 2 Mittelpunkt, 3 Startpunkt
static int drag_index = -1;
static double drag_xmax = 0.0;          // waehrend des Ziehens feste x-Skala
static bool auto_edit_guard = false;
static const COLORREF auto_colors[CFG_AUTO_MAX] = {
    RGB(31, 119, 180), RGB(214, 39, 40), RGB(44, 160, 44), RGB(255, 127, 14),
    RGB(148, 103, 189), RGB(23, 190, 207), RGB(140, 86, 75), RGB(227, 119, 194)
};
#define AUTO_Y_RANGE 1.5
static void auto_refresh_all(void);
static void auto_sync_controls(void);

static session_option sessions[MAX_SESSION_OPTIONS];
static int session_count = 0;

static void cfg_populate_fields(void){
    wchar_t value[64];
    for(int i = 0; i < cfg_edit_count; i++){
        const cfg_param* p = cfg_param_at(i);
        if(p->type == CFG_T_BOOL){
            SendMessageW(cfg_edits[i], BM_SETCHECK, cfg_get(cfg_target, p) != 0.0 ? BST_CHECKED : BST_UNCHECKED, 0);
        } else {
            cfg_format(cfg_target, p, value, 64);
            SetWindowTextW(cfg_edits[i], value);
        }
    }
}

static void cfg_fill_presets(const char* select_name){
    char names[64][64];
    int n = cfg_list_presets(names, 64);
    SendMessageW(preset_combo, CB_RESETCONTENT, 0, 0);
    int sel = -1;
    for(int i = 0; i < n; i++){
        wchar_t wide[64];
        MultiByteToWideChar(CP_UTF8, 0, names[i], -1, wide, 64);
        SendMessageW(preset_combo, CB_ADDSTRING, 0, (LPARAM)wide);
        if(select_name != NULL && strcmp(names[i], select_name) == 0) sel = i;
    }
    if(sel >= 0) SendMessageW(preset_combo, CB_SETCURSEL, sel, 0);
}

static void cfg_fill_sessions(const sim_config* c){
    session_count = persistence_list_sessions(c->nn_layers, cfg_nn_input(c), cfg_rule_mask(c), sessions, MAX_SESSION_OPTIONS);
    SendMessageW(session_combo, CB_RESETCONTENT, 0, 0);
    SendMessageW(session_combo, CB_ADDSTRING, 0, (LPARAM)L"Neues Training (Zufallsnetze)");
    for(int i = 0; i < session_count; i++){
        wchar_t item[400];
        swprintf(item, 400, L"%hs  |  Epoche %d  |  %d Agenten, %d Jaeger  |  Netz %dx%d, GRU %d  |  Rekord %.3f",
                 sessions[i].session, sessions[i].epoch, sessions[i].count_agents, sessions[i].hunter_count,
                 sessions[i].nn_hidden, sessions[i].nn_layers, sessions[i].nn_memory, sessions[i].record);
        SendMessageW(session_combo, CB_ADDSTRING, 0, (LPARAM)item);
    }
    SendMessageW(session_combo, CB_SETCURSEL, 0, 0);
}

static void cfg_set_status(const wchar_t* text){
    SetWindowTextW(cfg_status, text);
}

// Liest alle EDIT-Felder in cfg_target. Bei einem Fehler: Statusmeldung + Fokus, false.
static wchar_t cfg_adjust_report[512];
static int cfg_adjust_count = 0;

static bool cfg_fields_to_config(void){
    wchar_t wide[64];
    char narrow[64];
    for(int i = 0; i < cfg_edit_count; i++){
        const cfg_param* p = cfg_param_at(i);
        if(p->type == CFG_T_BOOL){
            cfg_set(cfg_target, p, SendMessageW(cfg_edits[i], BM_GETCHECK, 0, 0) == BST_CHECKED ? 1.0 : 0.0);
            continue;
        }
        GetWindowTextW(cfg_edits[i], wide, 64);
        WideCharToMultiByte(CP_UTF8, 0, wide, -1, narrow, sizeof(narrow), NULL, NULL);
        double v;
        if(!cfg_parse(p, narrow, &v)){
            wchar_t msg[160];
            swprintf(msg, 160, L"Ungueltiger Wert bei \"%ls\"", p->label);
            cfg_set_status(msg);
            SetFocus(cfg_edits[i]);
            return false;
        }
        cfg_set(cfg_target, p, v);
    }
    // Was angepasst werden musste, wird angezeigt (nichts wird stillschweigend geaendert) und ins Feld zurueckgeschrieben.
    cfg_adjust_count = cfg_validate_report(cfg_target, cfg_adjust_report, 512);
    if(cfg_adjust_count > 0){
        wchar_t msg[560];
        swprintf(msg, 560, L"Angepasst: %ls", cfg_adjust_report);
        cfg_set_status(msg);
        printf("Config angepasst: %ls\n", cfg_adjust_report);
        cfg_populate_fields();
    }
    return true;
}

static void cfg_combo_text(HWND combo, int index, char* out, int size){
    wchar_t wide[256];
    int len = (int)SendMessageW(combo, CB_GETLBTEXT, index, (LPARAM)wide);
    if(len <= 0){ out[0] = '\0'; return; }
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, out, size, NULL, NULL);
}

static void cfg_on_select_preset(void){
    int sel = (int)SendMessageW(preset_combo, CB_GETCURSEL, 0, 0);
    if(sel < 0) return;
    char name[64];
    cfg_combo_text(preset_combo, sel, name, sizeof(name));
    if(cfg_load_preset(cfg_target, name)){
        cfg_populate_fields();
        cfg_set_evo_view(GetParent(preset_combo), cfg_target->evo_mode);
        cfg_fill_sessions(cfg_target);   // Netzgroesse kann sich geaendert haben
        auto_active = cfg_target->auto_count > 0 ? 0 : -1;
        auto_refresh_all();
        auto_sync_controls();
        if(auto_mode) InvalidateRect(GetParent(preset_combo), NULL, TRUE);
        wchar_t msg[80];
        swprintf(msg, 80, L"Preset \"%hs\" geladen", name);
        wchar_t w[64];
        MultiByteToWideChar(CP_UTF8, 0, name, -1, w, 64);
        SetWindowTextW(preset_name_edit, w);
    } else {
        cfg_set_status(L"Preset konnte nicht geladen werden");
    }
}

static void cfg_on_random_preset(HWND hwnd){
    if(!cfg_fields_to_config()) return;
    static unsigned int rng = 0;
    if(rng == 0) rng = (unsigned int)GetTickCount() ^ (unsigned int)GetCurrentProcessId();
    cfg_randomize(cfg_target, &rng);
    cfg_adjust_count = cfg_validate_report(cfg_target, cfg_adjust_report, 512);
    cfg_populate_fields();
    cfg_fill_sessions(cfg_target);
    auto_refresh_all();
    auto_sync_controls();
    if(auto_mode) InvalidateRect(hwnd, NULL, TRUE);
    SendMessageW(preset_combo, CB_SETCURSEL, (WPARAM)-1, 0);
    SetWindowTextW(preset_name_edit, L"");
    if(cfg_adjust_count > 0){
        wchar_t msg[560];
        swprintf(msg, 560, L"Zufalls-Preset (ungespeichert); angepasst: %ls", cfg_adjust_report);
        cfg_set_status(msg);
    } else cfg_set_status(L"Zufalls-Preset (ungespeichert)");
}

static void cfg_on_save_preset(void){
    wchar_t wide[64];
    char name[64];
    GetWindowTextW(preset_name_edit, wide, 64);
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, name, sizeof(name), NULL, NULL);
    // unzulaessige Zeichen entfernen
    char clean[64];
    int n = 0;
    for(const char* c = name; *c && n < 63; c++){
        if(strchr("\\/:*?\"<>|", *c) == NULL && *c > ' ') clean[n++] = *c;
    }
    clean[n] = '\0';
    if(n == 0){
        cfg_set_status(L"Kein Preset-Name angegeben");
        SetFocus(preset_name_edit);
        return;
    }
    if(!cfg_fields_to_config()) return;
    if(cfg_save_preset(cfg_target, clean)){
        cfg_fill_presets(clean);
        wchar_t msg[80];
        swprintf(msg, 80, L"Preset \"%hs\" gespeichert", clean);
        cfg_set_status(msg);
    } else {
        cfg_set_status(L"Preset konnte nicht gespeichert werden");
    }
}

static void cfg_on_train(HWND hwnd){
    if(!cfg_fields_to_config()) return;
    if(cfg_adjust_count > 0){
        wchar_t msg[640];
        swprintf(msg, 640, L"Diese Eingaben passten nicht zusammen oder lagen ausserhalb des Moeglichen und wurden angepasst:\n\n%ls\n\nSo starten?", cfg_adjust_report);
        if(MessageBoxW(hwnd, msg, L"Konfiguration angepasst", MB_OKCANCEL | MB_ICONINFORMATION) != IDOK) return;
    }
    int sel = (int)SendMessageW(session_combo, CB_GETCURSEL, 0, 0);
    if(sel > 0 && sel - 1 < session_count){
        const session_option* o = &sessions[sel - 1];
        if(o->nn_input != cfg_nn_input(cfg_target)){
            MessageBoxW(hwnd, L"Die Netzgroesse des gewaehlten Checkpoints passt nicht zur Konfiguration.",
                        L"Checkpoint", MB_OK | MB_ICONWARNING);
            return;
        }
        snprintf(ckpt_out, ckpt_out_size, "%s", o->path);
    } else {
        ckpt_out[0] = '\0';
    }
    int preset_sel = (int)SendMessageW(preset_combo, CB_GETCURSEL, 0, 0);
    char preset_name[64] = "";
    if(preset_sel >= 0) cfg_combo_text(preset_combo, preset_sel, preset_name, sizeof(preset_name));
    gui_state_save(preset_name);
    cfg_accepted = true;
    DestroyWindow(hwnd);
}

// Startwert eines Parameters = aktueller Inhalt seines Eingabefelds (sonst der Wert in cfg_target).
static double auto_start_value(const cfg_param* p){
    for(int i = 0; i < cfg_edit_count; i++){
        if(cfg_param_at(i) != p) continue;
        wchar_t wide[64];
        char narrow[64];
        GetWindowTextW(cfg_edits[i], wide, 64);
        WideCharToMultiByte(CP_UTF8, 0, wide, -1, narrow, sizeof(narrow), NULL, NULL);
        double v;
        if(cfg_parse(p, narrow, &v)) return v;
        break;
    }
    return cfg_get(cfg_target, p);
}

// Startwert setzen = Parameterfeld beschreiben (einzige Quelle fuer den Wert in Epoche 1).
static void auto_set_start_value(const cfg_param* p, double v){
    sim_config temp = *cfg_target;
    cfg_set(&temp, p, p->type == CFG_T_INT ? floor(v + 0.5) : v);
    for(int i = 0; i < cfg_edit_count; i++){
        if(cfg_param_at(i) != p) continue;
        wchar_t w[64];
        cfg_format(&temp, p, w, 64);
        SetWindowTextW(cfg_edits[i], w);
        return;
    }
    *cfg_target = temp;
}

static void auto_update_ref(int k){
    const cfg_param* p = cfg_param_find(cfg_target->autos[k].key);
    double start = p != NULL ? fabs(auto_start_value(p)) : 0.0;
    double m = fabs(cfg_target->autos[k].max_value);
    double r = start > m ? start : m;
    auto_ref[k] = r > 1e-9 ? r : 1.0;
}

static void auto_refresh_all(void){
    for(int k = 0; k < cfg_target->auto_count; k++) auto_update_ref(k);
    if(auto_active >= cfg_target->auto_count) auto_active = cfg_target->auto_count - 1;
}

static double auto_xmax(void){
    if(drag_kind != 0) return drag_xmax;
    double m = 100.0;
    for(int k = 0; k < cfg_target->auto_count; k++){
        double e = (double)cfg_target->autos[k].end_epoch * 1.25;
        if(e > m) m = e;
    }
    return ceil(m / 50.0) * 50.0;
}

static RECT auto_plot_rect(void){
    RECT r;
    r.left = 80;
    r.top = CFG_GRID_TOP + 46;
    r.right = CFG_WIN_W - 50;
    r.bottom = cfg_btn_y - 40;
    return r;
}

static int auto_px(RECT r, double epoch){
    return r.left + (int)((epoch - 1.0) / (auto_xmax() - 1.0) * (double)(r.right - r.left) + 0.5);
}

static int auto_py(RECT r, double value, double ref){
    double u = value / ref;
    if(u < 0.0) u = 0.0;
    if(u > AUTO_Y_RANGE) u = AUTO_Y_RANGE;
    return r.bottom - (int)(u / AUTO_Y_RANGE * (double)(r.bottom - r.top) + 0.5);
}

// Max-Feld mit der aktiven Automatisierung abgleichen (ohne EN_CHANGE-Rueckkopplung).
static void auto_sync_controls(void){
    auto_edit_guard = true;
    if(auto_active >= 0 && auto_active < cfg_target->auto_count){
        const cfg_automation* au = &cfg_target->autos[auto_active];
        wchar_t w[64];
        swprintf(w, 64, L"%g", au->max_value);
        SetWindowTextW(auto_max_edit, w);
        const cfg_param* p = cfg_param_find(au->key);
        if(p != NULL && GetFocus() != auto_start_edit){
            swprintf(w, 64, L"%g", auto_start_value(p));
            SetWindowTextW(auto_start_edit, w);
        }
        for(int c = 0; c < auto_cand_count; c++){
            if(auto_cands[c] == p) SendMessageW(auto_combo, CB_SETCURSEL, c, 0);
        }
    } else {
        SetWindowTextW(auto_max_edit, L"");
        SetWindowTextW(auto_start_edit, L"");
    }
    auto_edit_guard = false;
}

static void auto_paint(HDC target){
    RECT plot = auto_plot_rect();
    RECT area = {plot.left - 70, plot.top - 4, plot.right + 40, plot.bottom + 34};
    int w = area.right - area.left, h = area.bottom - area.top;
    HDC dc = CreateCompatibleDC(target);
    HBITMAP bmp = CreateCompatibleBitmap(target, w, h);
    HGDIOBJ old_bmp = SelectObject(dc, bmp);
    SetViewportOrgEx(dc, -area.left, -area.top, NULL);
    FillRect(dc, &area, cfg_bg_brush());
    FillRect(dc, &plot, (HBRUSH)GetStockObject(WHITE_BRUSH));
    SetBkMode(dc, TRANSPARENT);
    HGDIOBJ old_font = SelectObject(dc, font_small);

    // Gitter + x-Achse (Epochen)
    HPEN grid = CreatePen(PS_SOLID, 1, RGB(225, 225, 225));
    HPEN frame = CreatePen(PS_SOLID, 1, RGB(120, 120, 120));
    HGDIOBJ old_pen = SelectObject(dc, grid);
    double xmax = auto_xmax();
    for(int k = 0; k <= 5; k++){
        double epoch = 1.0 + (xmax - 1.0) * (double)k / 5.0;
        int x = auto_px(plot, epoch);
        MoveToEx(dc, x, plot.top, NULL);
        LineTo(dc, x, plot.bottom);
        wchar_t t[32];
        swprintf(t, 32, L"%.0f", epoch);
        SetTextColor(dc, RGB(80, 80, 80));
        TextOutW(dc, x - 10, plot.bottom + 4, t, (int)wcslen(t));
    }
    for(int k = 0; k <= 3; k++){
        int y = plot.bottom - (plot.bottom - plot.top) * k / 3;
        MoveToEx(dc, plot.left, y, NULL);
        LineTo(dc, plot.right, y);
        // y-Beschriftung in Einheiten der aktiven Linie
        if(auto_active >= 0 && auto_active < cfg_target->auto_count){
            wchar_t t[32];
            swprintf(t, 32, L"%g", auto_ref[auto_active] * AUTO_Y_RANGE * (double)k / 3.0);
            SetTextColor(dc, auto_colors[auto_active]);
            TextOutW(dc, plot.left - 66, y - 7, t, (int)wcslen(t));
        }
    }
    SetTextColor(dc, RGB(80, 80, 80));
    TextOutW(dc, (plot.left + plot.right) / 2 - 20, plot.bottom + 18, L"Epoche", 6);
    SelectObject(dc, frame);
    SelectObject(dc, GetStockObject(NULL_BRUSH));
    Rectangle(dc, plot.left, plot.top, plot.right + 1, plot.bottom + 1);

    // Linien, Punkte, Legende
    for(int k = 0; k < cfg_target->auto_count; k++){
        const cfg_automation* au = &cfg_target->autos[k];
        const cfg_param* p = cfg_param_find(au->key);
        if(p == NULL) continue;
        double start = auto_start_value(p);
        bool active = k == auto_active;
        HPEN pen = CreatePen(PS_SOLID, active ? 3 : 2, auto_colors[k]);
        SelectObject(dc, pen);
        for(int s2 = 0; s2 <= 160; s2++){
            double epoch = 1.0 + (xmax - 1.0) * (double)s2 / 160.0;
            int x = auto_px(plot, epoch);
            int y = auto_py(plot, cfg_automation_value(au, start, (int)(epoch + 0.5)), auto_ref[k]);
            if(s2 == 0) MoveToEx(dc, x, y, NULL); else LineTo(dc, x, y);
        }
        HBRUSH fill = CreateSolidBrush(auto_colors[k]);
        SelectObject(dc, fill);
        int ex = auto_px(plot, au->end_epoch), ey = auto_py(plot, au->max_value, auto_ref[k]);
        double mid_epoch = 1.0 + (au->end_epoch - 1.0) / 2.0;
        int mx = auto_px(plot, mid_epoch), my = auto_py(plot, start + (au->max_value - start) * au->bend, auto_ref[k]);
        int r_end = active ? 7 : 5, r_mid = active ? 5 : 4;
        Ellipse(dc, ex - r_end, ey - r_end, ex + r_end + 1, ey + r_end + 1);
        int sx = auto_px(plot, 1.0), sy = auto_py(plot, start, auto_ref[k]);
        Rectangle(dc, sx - r_mid, sy - r_mid, sx + r_mid + 1, sy + r_mid + 1);   // Startpunkt (Epoche 1)
        SelectObject(dc, GetStockObject(WHITE_BRUSH));
        Ellipse(dc, mx - r_mid, my - r_mid, mx + r_mid + 1, my + r_mid + 1);
        wchar_t legend[200];
        swprintf(legend, 200, L"%ls:  %g \u2192 %g  bis Epoche %d", p->label, start, au->max_value, au->end_epoch);
        SetTextColor(dc, auto_colors[k]);
        SelectObject(dc, active ? font_bold : font_small);
        TextOutW(dc, plot.left + 10, plot.top + 8 + k * 18, legend, (int)wcslen(legend));
        SelectObject(dc, font_small);
        SelectObject(dc, old_pen);
        DeleteObject(pen);
        DeleteObject(fill);
    }
    if(cfg_target->auto_count == 0){
        SetTextColor(dc, RGB(130, 130, 130));
        const wchar_t* t = L"Noch keine Automatisierung: Parameter oben auswaehlen und \"Auswaehlen\" klicken.";
        TextOutW(dc, plot.left + 20, (plot.top + plot.bottom) / 2, t, (int)wcslen(t));
    }

    SelectObject(dc, old_font);
    SelectObject(dc, old_pen);
    DeleteObject(grid);
    DeleteObject(frame);
    SetViewportOrgEx(dc, 0, 0, NULL);
    BitBlt(target, area.left, area.top, w, h, dc, 0, 0, SRCCOPY);
    SelectObject(dc, old_bmp);
    DeleteObject(bmp);
    DeleteDC(dc);
}

static void auto_invalidate(HWND hwnd){
    RECT plot = auto_plot_rect();
    RECT area = {plot.left - 70, plot.top - 4, plot.right + 40, plot.bottom + 34};
    InvalidateRect(hwnd, &area, FALSE);
}

// Trifft (x, y) einen Punkt? kind: 1 Endpunkt, 2 Mittelpunkt, 3 Startpunkt. Die aktive Linie zuerst.
static int auto_hit(int x, int y, int* kind){
    RECT plot = auto_plot_rect();
    for(int pass = 0; pass < 2; pass++){
        for(int k = 0; k < cfg_target->auto_count; k++){
            if((pass == 0) != (k == auto_active)) continue;
            const cfg_automation* au = &cfg_target->autos[k];
            const cfg_param* p = cfg_param_find(au->key);
            if(p == NULL) continue;
            double start = auto_start_value(p);
            int ex = auto_px(plot, au->end_epoch), ey = auto_py(plot, au->max_value, auto_ref[k]);
            int mx = auto_px(plot, 1.0 + (au->end_epoch - 1.0) / 2.0), my = auto_py(plot, start + (au->max_value - start) * au->bend, auto_ref[k]);
            if((x - ex) * (x - ex) + (y - ey) * (y - ey) <= 81){ *kind = 1; return k; }
            if((x - mx) * (x - mx) + (y - my) * (y - my) <= 64){ *kind = 2; return k; }
            int sx = auto_px(plot, 1.0), sy = auto_py(plot, start, auto_ref[k]);
            if((x - sx) * (x - sx) + (y - sy) * (y - sy) <= 81){ *kind = 3; return k; }
        }
    }
    return -1;
}

static void auto_drag_to(int x, int y){
    if(drag_index < 0 || drag_index >= cfg_target->auto_count) return;
    RECT plot = auto_plot_rect();
    cfg_automation* au = &cfg_target->autos[drag_index];
    const cfg_param* p = cfg_param_find(au->key);
    if(p == NULL) return;
    double u = (double)(plot.bottom - y) / (double)(plot.bottom - plot.top) * AUTO_Y_RANGE;
    if(u < 0.0) u = 0.0;
    if(u > AUTO_Y_RANGE) u = AUTO_Y_RANGE;
    double value = u * auto_ref[drag_index];
    if(drag_kind == 1){
        double epoch = 1.0 + (double)(x - plot.left) / (double)(plot.right - plot.left) * (auto_xmax() - 1.0);
        int e = (int)(epoch + 0.5);
        au->end_epoch = e < 2 ? 2 : (e > (int)auto_xmax() ? (int)auto_xmax() : e);
        if(p->type == CFG_T_INT) value = floor(value + 0.5);
        else value = round(value / auto_ref[drag_index] * 1000.0) / 1000.0 * auto_ref[drag_index];   // 3 Stellen relativ
        au->max_value = value;
        auto_sync_controls();
    } else if(drag_kind == 2){
        double start = auto_start_value(p);
        double span = au->max_value - start;
        if(fabs(span) > 1e-12){
            double b = (value - start) / span;
            au->bend = b < 0.02 ? 0.02 : (b > 0.98 ? 0.98 : b);
        }
    } else if(drag_kind == 3){
        if(p->type != CFG_T_INT) value = round(value / auto_ref[drag_index] * 1000.0) / 1000.0 * auto_ref[drag_index];
        auto_set_start_value(p, value);
        auto_sync_controls();
    }
}

static void auto_on_select(HWND hwnd){
    int sel = (int)SendMessageW(auto_combo, CB_GETCURSEL, 0, 0);
    if(sel < 0 || sel >= auto_cand_count) return;
    const cfg_param* p = auto_cands[sel];
    for(int k = 0; k < cfg_target->auto_count; k++){
        if(strcmp(cfg_target->autos[k].key, p->key) == 0){
            auto_active = k;
            auto_sync_controls();
            SetFocus(auto_max_edit);
            auto_invalidate(hwnd);
            return;
        }
    }
    if(cfg_target->auto_count >= CFG_AUTO_MAX){
        cfg_set_status(L"Hoechstens 8 Automatisierungen");
        return;
    }
    cfg_automation* au = &cfg_target->autos[cfg_target->auto_count];
    memset(au, 0, sizeof(*au));
    snprintf(au->key, sizeof(au->key), "%s", p->key);
    double start = auto_start_value(p);
    au->max_value = start != 0.0 ? start * 2.0 : 1.0;
    if(p->type == CFG_T_INT) au->max_value = floor(au->max_value + 0.5);
    double epochs = auto_start_value(cfg_param_find("epochs"));
    au->end_epoch = epochs >= 4 ? (int)(epochs / 2) : 100;
    au->bend = 0.5;
    auto_active = cfg_target->auto_count++;
    auto_update_ref(auto_active);
    auto_sync_controls();
    SetFocus(auto_max_edit);
    SendMessageW(auto_max_edit, EM_SETSEL, 0, -1);
    auto_invalidate(hwnd);
}

static void auto_on_max_changed(HWND hwnd){
    if(auto_edit_guard || auto_active < 0 || auto_active >= cfg_target->auto_count) return;
    wchar_t wide[64];
    char narrow[64];
    GetWindowTextW(auto_max_edit, wide, 64);
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, narrow, sizeof(narrow), NULL, NULL);
    char* end;
    double v = strtod(narrow, &end);
    if(end == narrow) return;
    cfg_target->autos[auto_active].max_value = v;
    if(fabs(v) > auto_ref[auto_active] * AUTO_Y_RANGE * 0.95) auto_update_ref(auto_active);
    auto_invalidate(hwnd);
}

static void auto_on_start_changed(HWND hwnd){
    if(auto_edit_guard || auto_active < 0 || auto_active >= cfg_target->auto_count) return;
    const cfg_param* p = cfg_param_find(cfg_target->autos[auto_active].key);
    if(p == NULL) return;
    wchar_t wide[64];
    char narrow[64];
    GetWindowTextW(auto_start_edit, wide, 64);
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, narrow, sizeof(narrow), NULL, NULL);
    double v;
    if(!cfg_parse(p, narrow, &v)) return;
    auto_set_start_value(p, v);
    if(fabs(v) > auto_ref[auto_active] * AUTO_Y_RANGE * 0.95) auto_update_ref(auto_active);
    auto_invalidate(hwnd);
}

static void auto_remove(int k){
    for(int j = k; j + 1 < cfg_target->auto_count; j++){
        cfg_target->autos[j] = cfg_target->autos[j + 1];
        auto_ref[j] = auto_ref[j + 1];
    }
    cfg_target->auto_count--;
    if(auto_active == k) auto_active = cfg_target->auto_count - 1;
    else if(auto_active > k) auto_active--;
    auto_sync_controls();
}

static void auto_set_mode(HWND hwnd, bool on){
    auto_mode = on;
    cfg_layout_fields();
    HWND autos[] = {auto_combo, auto_select, auto_start_label, auto_start_edit, auto_max_label, auto_max_edit, auto_hint};
    for(int i = 0; i < 7; i++) ShowWindow(autos[i], on ? SW_SHOW : SW_HIDE);
    SetWindowTextW(auto_toggle, on ? L"\u25C2 Parameter" : L"Automatisierung \u25B8");
    if(on){
        auto_refresh_all();
        if(auto_active < 0 && cfg_target->auto_count > 0) auto_active = 0;
        auto_sync_controls();
    }
    InvalidateRect(hwnd, NULL, TRUE);
}

static BOOL CALLBACK set_child_font(HWND child, LPARAM lparam){
    SendMessageW(child, WM_SETFONT, (WPARAM)lparam, TRUE);
    return TRUE;
}

static void cfg_create_controls(HWND hwnd){
    HINSTANCE inst = GetModuleHandleW(NULL);
    CreateWindowExW(0, L"STATIC", L"Preset:", WS_CHILD | WS_VISIBLE | SS_LEFTNOWORDWRAP,
        16, 19, 50, 18, hwnd, NULL, inst, NULL);
    preset_combo = CreateWindowExW(0, L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
        70, 15, 220, 200, hwnd, (HMENU)(INT_PTR)IDC_PRESET_COMBO, inst, NULL);
    CreateWindowExW(0, L"BUTTON", L"Auswaehlen", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
        298, 14, 100, 25, hwnd, (HMENU)(INT_PTR)IDC_PRESET_SELECT, inst, NULL);
    CreateWindowExW(0, L"STATIC", L"Name:", WS_CHILD | WS_VISIBLE | SS_LEFTNOWORDWRAP,
        410, 19, 45, 18, hwnd, NULL, inst, NULL);
    preset_name_edit = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | WS_VISIBLE,
        458, 15, 140, 24, hwnd, (HMENU)(INT_PTR)IDC_PRESET_NAME, inst, NULL);
    CreateWindowExW(0, L"BUTTON", L"Preset speichern", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
        606, 14, 130, 25, hwnd, (HMENU)(INT_PTR)IDC_PRESET_SAVE, inst, NULL);
    CreateWindowExW(0, L"BUTTON", L"Zufalls-Preset", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
        750, 14, 130, 25, hwnd, (HMENU)(INT_PTR)IDC_PRESET_RANDOM, inst, NULL);
    cfg_status = CreateWindowExW(0, L"STATIC", L"", WS_CHILD | WS_VISIBLE | SS_LEFTNOWORDWRAP,
        894, 19, CFG_WIN_W - 894 - 230, 18, hwnd, (HMENU)(INT_PTR)IDC_CFG_STATUS, inst, NULL);
    auto_toggle = CreateWindowExW(0, L"BUTTON", L"Automatisierung \u25B8", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
        CFG_WIN_W - 46 - 160, 14, 160, 25, hwnd, (HMENU)(INT_PTR)IDC_AUTO_TOGGLE, inst, NULL);

    session_label = CreateWindowExW(0, L"STATIC", L"Netze laden:", WS_CHILD | WS_VISIBLE | SS_LEFTNOWORDWRAP,
        16, 55, 84, 18, hwnd, NULL, inst, NULL);
    session_combo = CreateWindowExW(0, L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
        104, 51, 720, 300, hwnd, (HMENU)(INT_PTR)IDC_SESSION_COMBO, inst, NULL);

    int n = cfg_param_count();
    if(n > CFG_EDIT_MAX) n = CFG_EDIT_MAX;
    cfg_edit_count = n;
    int rows = (n + CFG_COLS - 1) / CFG_COLS;
    int col_w = CFG_COL_W;
    for(int i = 0; i < n; i++){
        const cfg_param* p = cfg_param_at(i);
        int col = i / rows;
        int row = i % rows;
        int x = 16 + col * col_w;
        int y = CFG_GRID_TOP + row * CFG_ROW_H;
        HWND label = CreateWindowExW(0, L"STATIC", p->label, WS_CHILD | WS_VISIBLE | SS_LEFTNOWORDWRAP | SS_NOTIFY,
            x, y + 4, col_w - 92, 20, hwnd, NULL, inst, NULL);
        cfg_labels[i] = label;
        if(p->type == CFG_T_BOOL){
            cfg_edits[i] = CreateWindowExW(0, L"BUTTON", L"", WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX | WS_TABSTOP,
                x + col_w - 60, y + 2, 18, 20, hwnd, (HMENU)(INT_PTR)(IDC_CFG_EDIT_BASE + i), inst, NULL);
        } else {
            cfg_edits[i] = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL | WS_TABSTOP,
                x + col_w - 88, y, 80, 23, hwnd, (HMENU)(INT_PTR)(IDC_CFG_EDIT_BASE + i), inst, NULL);
        }
        SendMessageW(label, WM_SETFONT, (WPARAM)font_small, TRUE);
        SendMessageW(cfg_edits[i], WM_SETFONT, (WPARAM)font_text, TRUE);
    }

    int btn_y = CFG_GRID_TOP + cfg_max_rows() * CFG_ROW_H + 14;
    cfg_btn_y = btn_y;
    (void)rows;

    // Automatisierungs-Ansicht (anfangs versteckt): Auswahlliste, die wichtigsten Parameter oben
    auto_combo = CreateWindowExW(0, L"COMBOBOX", L"", WS_CHILD | CBS_DROPDOWNLIST | WS_VSCROLL,
        16, CFG_GRID_TOP, 380, 400, hwnd, (HMENU)(INT_PTR)IDC_AUTO_COMBO, inst, NULL);
    auto_cand_count = cfg_automation_candidates(auto_cands, CFG_EDIT_MAX);
    for(int c = 0; c < auto_cand_count; c++) SendMessageW(auto_combo, CB_ADDSTRING, 0, (LPARAM)auto_cands[c]->label);
    if(auto_cand_count > 0) SendMessageW(auto_combo, CB_SETCURSEL, 0, 0);
    auto_select = CreateWindowExW(0, L"BUTTON", L"Auswaehlen", WS_CHILD | BS_PUSHBUTTON,
        404, CFG_GRID_TOP - 1, 110, 25, hwnd, (HMENU)(INT_PTR)IDC_AUTO_SELECT, inst, NULL);
    auto_start_label = CreateWindowExW(0, L"STATIC", L"Start:", WS_CHILD | SS_LEFTNOWORDWRAP,
        526, CFG_GRID_TOP + 4, 40, 18, hwnd, NULL, inst, NULL);
    auto_start_edit = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | ES_AUTOHSCROLL,
        568, CFG_GRID_TOP, 96, 24, hwnd, (HMENU)(INT_PTR)IDC_AUTO_START, inst, NULL);
    auto_max_label = CreateWindowExW(0, L"STATIC", L"Max:", WS_CHILD | SS_LEFTNOWORDWRAP,
        676, CFG_GRID_TOP + 4, 36, 18, hwnd, NULL, inst, NULL);
    auto_max_edit = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | ES_AUTOHSCROLL,
        714, CFG_GRID_TOP, 96, 24, hwnd, (HMENU)(INT_PTR)IDC_AUTO_MAX, inst, NULL);
    auto_hint = CreateWindowExW(0, L"STATIC",
        L"Startpunkt ziehen: Wert in Epoche 1  \u00b7  Endpunkt: Max und Ziel-Epoche  \u00b7  Mittelpunkt: Kurve biegen  \u00b7  Rechtsklick auf Endpunkt: entfernen",
        WS_CHILD | SS_LEFTNOWORDWRAP, 824, CFG_GRID_TOP + 4, CFG_WIN_W - 824 - 40, 18, hwnd, NULL, inst, NULL);
    HWND train = cfg_train_btn = CreateWindowExW(0, L"BUTTON", L"Training starten", WS_CHILD | WS_VISIBLE | BS_DEFPUSHBUTTON,
        16, btn_y, 160, 32, hwnd, (HMENU)(INT_PTR)IDC_CFG_TRAIN, inst, NULL);
    CreateWindowExW(0, L"BUTTON", L"Beenden", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
        184, btn_y, 110, 32, hwnd, (HMENU)(INT_PTR)IDC_CFG_QUIT, inst, NULL);

    // Schrift fuer alle Kind-Controls
    EnumChildWindows(hwnd, set_child_font, (LPARAM)font_text);
    cfg_create_headers(hwnd, inst);
    cfg_create_tooltips(hwnd, inst);
    SendMessageW(train, WM_SETFONT, (WPARAM)font_bold, TRUE);
}

static LRESULT CALLBACK config_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam){
    if(msg == WM_CREATE){
        cfg_create_controls(hwnd);
        char last_preset[64];
        gui_state_load(last_preset, sizeof(last_preset));
        cfg_fill_presets(last_preset[0] != '\0' ? last_preset : NULL);
        cfg_fill_sessions(cfg_target);
        cfg_populate_fields();
        cfg_set_evo_view(hwnd, cfg_target->evo_mode);
        if(last_preset[0] != '\0'){
            wchar_t w[64];
            MultiByteToWideChar(CP_UTF8, 0, last_preset, -1, w, 64);
            SetWindowTextW(preset_name_edit, w);
        }
        return 0;
    }
    if(msg == WM_NOTIFY && cfg_tooltip_text((NMHDR*)lparam)) return 0;
    if(msg == WM_COMMAND){
        int id = LOWORD(wparam);
        if(id == IDC_PRESET_SELECT && HIWORD(wparam) == BN_CLICKED){ cfg_on_select_preset(); return 0; }
        if(id == IDC_PRESET_SAVE && HIWORD(wparam) == BN_CLICKED){ cfg_on_save_preset(); return 0; }
        if(id == IDC_PRESET_RANDOM && HIWORD(wparam) == BN_CLICKED){ cfg_on_random_preset(hwnd); return 0; }
        if(id == IDC_CFG_TRAIN && HIWORD(wparam) == BN_CLICKED){ cfg_on_train(hwnd); return 0; }
        if(id == IDC_CFG_QUIT && HIWORD(wparam) == BN_CLICKED){ DestroyWindow(hwnd); return 0; }
        if(id == IDC_AUTO_TOGGLE && HIWORD(wparam) == BN_CLICKED){ auto_set_mode(hwnd, !auto_mode); return 0; }
        if(id == IDC_AUTO_SELECT && HIWORD(wparam) == BN_CLICKED){ auto_on_select(hwnd); return 0; }
        if(id == IDC_AUTO_MAX && HIWORD(wparam) == EN_CHANGE){ auto_on_max_changed(hwnd); return 0; }
        if(id == IDC_AUTO_START && HIWORD(wparam) == EN_CHANGE){ auto_on_start_changed(hwnd); return 0; }
        // Netzform-Felder: Checkpoint-Liste live aktualisieren. Alle vier form-relevanten Felder
        // werden aktuell eingelesen (cfg_target selbst wird erst bei Train/Save beschrieben).
        if(id >= IDC_CFG_EDIT_BASE && id < IDC_CFG_EDIT_BASE + cfg_edit_count
           && (HIWORD(wparam) == EN_KILLFOCUS || HIWORD(wparam) == BN_CLICKED)){
            int pi = id - IDC_CFG_EDIT_BASE;
            const cfg_param* p = cfg_param_at(pi);
            if(strcmp(p->key, "evo_mode") == 0 && HIWORD(wparam) == BN_CLICKED){
                cfg_set_evo_view(hwnd, SendMessageW(cfg_edits[pi], BM_GETCHECK, 0, 0) == BST_CHECKED);
                return 0;
            }
            static const char* shape_keys[] = {"nn_hidden", "nn_layers", "everything_mode", "agent_input_cap"};
            bool is_shape = false;
            for(int k = 0; k < 4; k++) is_shape = is_shape || strcmp(p->key, shape_keys[k]) == 0;
            if(is_shape){
                sim_config temp = *cfg_target;
                wchar_t wide[64];
                for(int j = 0; j < cfg_edit_count; j++){
                    const cfg_param* fp = cfg_param_at(j);
                    bool is_related = false;
                    for(int k = 0; k < 4; k++) is_related = is_related || strcmp(fp->key, shape_keys[k]) == 0;
                    if(!is_related) continue;
                    if(fp->type == CFG_T_BOOL){
                        cfg_set(&temp, fp, SendMessageW(cfg_edits[j], BM_GETCHECK, 0, 0) == BST_CHECKED ? 1.0 : 0.0);
                    } else {
                        char narrow[64];
                        GetWindowTextW(cfg_edits[j], wide, 64);
                        WideCharToMultiByte(CP_UTF8, 0, wide, -1, narrow, sizeof(narrow), NULL, NULL);
                        double v;
                        if(cfg_parse(fp, narrow, &v)) cfg_set(&temp, fp, v);
                    }
                }
                cfg_validate(&temp);
                // Everything-Mode hebt nn_hidden auf die Input-Groesse an -> Feld direkt nachziehen.
                if(strcmp(p->key, "everything_mode") == 0 || strcmp(p->key, "agent_input_cap") == 0){
                    for(int j = 0; j < cfg_edit_count; j++){
                        const cfg_param* hp = cfg_param_at(j);
                        if(strcmp(hp->key, "nn_hidden") == 0){
                            cfg_format(&temp, hp, wide, 64);
                            SetWindowTextW(cfg_edits[j], wide);
                            break;
                        }
                    }
                }
                cfg_fill_sessions(&temp);
            }
            return 0;
        }
        return 0;
    }
    if(msg == WM_PAINT){
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);
        FillRect(hdc, &ps.rcPaint, cfg_bg_brush());
        if(auto_mode) auto_paint(hdc);
        EndPaint(hwnd, &ps);
        return 0;
    }
    if(msg == WM_ERASEBKGND) return 1;   // Hintergrund malt WM_PAINT
    if(msg == WM_CTLCOLORSTATIC && cfg_is_header((HWND)lparam)){
        SetTextColor((HDC)wparam, evo_view ? RGB(30, 100, 40) : RGB(30, 80, 150));
        SetBkColor((HDC)wparam, evo_view ? EVO_BG : GetSysColor(COLOR_3DFACE));
        return (LRESULT)cfg_bg_brush();
    }
    if(msg == WM_CTLCOLORSTATIC && evo_view){
        SetBkColor((HDC)wparam, EVO_BG);
        return (LRESULT)cfg_bg_brush();
    }
    if(auto_mode && msg == WM_LBUTTONDOWN){
        int kind = 0;
        int k = auto_hit((short)LOWORD(lparam), (short)HIWORD(lparam), &kind);
        if(k >= 0){
            auto_active = k;
            drag_xmax = auto_xmax();
            drag_kind = kind;
            drag_index = k;
            SetCapture(hwnd);
            auto_sync_controls();
            auto_invalidate(hwnd);
        }
        return 0;
    }
    if(auto_mode && msg == WM_MOUSEMOVE && drag_kind != 0){
        auto_drag_to((short)LOWORD(lparam), (short)HIWORD(lparam));
        auto_invalidate(hwnd);
        return 0;
    }
    if(msg == WM_LBUTTONUP && drag_kind != 0){
        drag_kind = 0;
        drag_index = -1;
        ReleaseCapture();
        auto_refresh_all();
        auto_invalidate(hwnd);
        return 0;
    }
    if(auto_mode && msg == WM_RBUTTONDOWN){
        int kind = 0;
        int k = auto_hit((short)LOWORD(lparam), (short)HIWORD(lparam), &kind);
        if(k >= 0 && kind == 1){
            auto_remove(k);
            auto_invalidate(hwnd);
        }
        return 0;
    }
    if(msg == WM_CLOSE){
        DestroyWindow(hwnd);
        return 0;
    }
    if(msg == WM_DESTROY){
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wparam, lparam);
}

bool view_config_run(sim_config* cfg, char* checkpoint_out, size_t checkpoint_size){
    cfg_target = cfg;
    ckpt_out = checkpoint_out;
    ckpt_out_size = checkpoint_size;
    ckpt_out[0] = '\0';
    cfg_accepted = false;
    session_count = 0;
    auto_mode = false;
    auto_active = -1;
    drag_kind = 0;

    if(!register_window_class(L"HunterPreyConfig", config_proc)) return false;
    init_fonts();

    // Hoehe fuer den laengeren der beiden Modi (RL / Evolution); die Felder kennt das Fenster erst nach WM_CREATE.
    int rows = cfg_max_rows();
    int win_h = CFG_GRID_TOP + rows * CFG_ROW_H + 14 + 32 + 60;
    HWND hwnd = CreateWindowExW(
        0,
        L"HunterPreyConfig",
        L"HunterPrey Konfiguration",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        CFG_WIN_W,
        win_h,
        NULL,
        NULL,
        GetModuleHandleW(NULL),
        NULL
    );
    if(hwnd == NULL) return false;

    MSG msg;
    while(GetMessageW(&msg, NULL, 0, 0) > 0){
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return cfg_accepted;
}
