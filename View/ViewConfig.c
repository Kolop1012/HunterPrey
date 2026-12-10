#include <stdio.h>
#include <stdbool.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include "../Model/Config.h"
#include "../Model/NeuralLogic.h"
#include "../Model/Persistence.h"
#include "View.h"
#include "../Control/App.h"

// Startfenster (modal): Preset-Auswahl, Checkpoint-Auswahl und ein Eingabefeld
// je Registry-Parameter. "Training starten" uebernimmt die Werte in cfg_target.

#define CFG_EDIT_MAX 80
#define IDC_CFG_EDIT_BASE 4000
#define IDC_PRESET_COMBO   4100
#define IDC_PRESET_SELECT  4101
#define IDC_PRESET_NAME    4102
#define IDC_PRESET_SAVE    4103
#define IDC_SESSION_COMBO  4104
#define IDC_CFG_TRAIN      4105
#define IDC_CFG_QUIT       4106
#define IDC_CFG_STATUS     4107

#define CFG_COLS 4
#define CFG_ROW_H 30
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
static int cfg_edit_count = 0;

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
    cfg_validate(cfg_target);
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
        cfg_fill_sessions(cfg_target);   // Netzgroesse kann sich geaendert haben
        wchar_t msg[80];
        swprintf(msg, 80, L"Preset \"%hs\" geladen", name);
        wchar_t w[64];
        MultiByteToWideChar(CP_UTF8, 0, name, -1, w, 64);
        SetWindowTextW(preset_name_edit, w);
    } else {
        cfg_set_status(L"Preset konnte nicht geladen werden");
    }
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
    cfg_status = CreateWindowExW(0, L"STATIC", L"", WS_CHILD | WS_VISIBLE | SS_LEFTNOWORDWRAP,
        750, 19, 460, 18, hwnd, (HMENU)(INT_PTR)IDC_CFG_STATUS, inst, NULL);

    CreateWindowExW(0, L"STATIC", L"Netze laden:", WS_CHILD | WS_VISIBLE | SS_LEFTNOWORDWRAP,
        16, 55, 84, 18, hwnd, NULL, inst, NULL);
    session_combo = CreateWindowExW(0, L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
        104, 51, 720, 300, hwnd, (HMENU)(INT_PTR)IDC_SESSION_COMBO, inst, NULL);

    int n = cfg_param_count();
    if(n > CFG_EDIT_MAX) n = CFG_EDIT_MAX;
    cfg_edit_count = n;
    int rows = (n + CFG_COLS - 1) / CFG_COLS;
    int col_w = 300;
    for(int i = 0; i < n; i++){
        const cfg_param* p = cfg_param_at(i);
        int col = i / rows;
        int row = i % rows;
        int x = 16 + col * col_w;
        int y = CFG_GRID_TOP + row * CFG_ROW_H;
        HWND label = CreateWindowExW(0, L"STATIC", p->label, WS_CHILD | WS_VISIBLE | SS_LEFTNOWORDWRAP,
            x, y + 4, col_w - 92, 20, hwnd, NULL, inst, NULL);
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

    int btn_y = CFG_GRID_TOP + rows * CFG_ROW_H + 14;
    HWND train = CreateWindowExW(0, L"BUTTON", L"Training starten", WS_CHILD | WS_VISIBLE | BS_DEFPUSHBUTTON,
        16, btn_y, 160, 32, hwnd, (HMENU)(INT_PTR)IDC_CFG_TRAIN, inst, NULL);
    CreateWindowExW(0, L"BUTTON", L"Beenden", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
        184, btn_y, 110, 32, hwnd, (HMENU)(INT_PTR)IDC_CFG_QUIT, inst, NULL);

    // Schrift fuer alle Kind-Controls
    EnumChildWindows(hwnd, set_child_font, (LPARAM)font_text);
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
        if(last_preset[0] != '\0'){
            wchar_t w[64];
            MultiByteToWideChar(CP_UTF8, 0, last_preset, -1, w, 64);
            SetWindowTextW(preset_name_edit, w);
        }
        return 0;
    }
    if(msg == WM_COMMAND){
        int id = LOWORD(wparam);
        if(id == IDC_PRESET_SELECT && HIWORD(wparam) == BN_CLICKED){ cfg_on_select_preset(); return 0; }
        if(id == IDC_PRESET_SAVE && HIWORD(wparam) == BN_CLICKED){ cfg_on_save_preset(); return 0; }
        if(id == IDC_CFG_TRAIN && HIWORD(wparam) == BN_CLICKED){ cfg_on_train(hwnd); return 0; }
        if(id == IDC_CFG_QUIT && HIWORD(wparam) == BN_CLICKED){ DestroyWindow(hwnd); return 0; }
        // Netzform-Felder: Checkpoint-Liste live aktualisieren. Alle vier form-relevanten Felder
        // werden aktuell eingelesen (cfg_target selbst wird erst bei Train/Save beschrieben).
        if(id >= IDC_CFG_EDIT_BASE && id < IDC_CFG_EDIT_BASE + cfg_edit_count
           && (HIWORD(wparam) == EN_KILLFOCUS || HIWORD(wparam) == BN_CLICKED)){
            int pi = id - IDC_CFG_EDIT_BASE;
            const cfg_param* p = cfg_param_at(pi);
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

    if(!register_window_class(L"HunterPreyConfig", config_proc)) return false;
    init_fonts();

    int n = cfg_param_count();
    int rows = (n + CFG_COLS - 1) / CFG_COLS;
    int win_h = CFG_GRID_TOP + rows * CFG_ROW_H + 14 + 32 + 60;
    HWND hwnd = CreateWindowExW(
        0,
        L"HunterPreyConfig",
        L"HunterPrey Konfiguration",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        1230,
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
