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

static LRESULT CALLBACK window_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam){
    if(msg == WM_CLOSE || msg == WM_DESTROY){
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

static void process_window_messages(void){
    MSG msg;
    while(PeekMessage(&msg, NULL, 0, 0, PM_REMOVE)){
        TranslateMessage(&msg);
        DispatchMessage(&msg);
    }
}

static bool init_render_window(void){
    if(render_window != NULL) return render_running;

    HINSTANCE instance = GetModuleHandle(NULL);
    WNDCLASS wc = {0};
    wc.lpfnWndProc = window_proc;
    wc.hInstance = instance;
    wc.lpszClassName = "AgentArenaWindow";
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);

    RegisterClass(&wc);

    render_window = CreateWindowEx(
        0,
        "AgentArenaWindow",
        "Agent Arena",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        WINDOW_WIDTH,
        WINDOW_HEIGHT,
        NULL,
        NULL,
        instance,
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

    char info[128];
    snprintf(info, sizeof(info), "Epoche: %d | Step: %d | Rekord: %.4f%s", epoch, step, agents_per_time, prey_only_mode ? " | PREY-ONLY" : "");
    SetBkMode(hdc, TRANSPARENT);
    TextOut(hdc, 10, 10, info, (int)strlen(info));


    render_capt_graph(hdc);

    ReleaseDC(render_window, hdc);
    Sleep(10);
}
