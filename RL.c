#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include <windows.h>
#include <string.h>
#include <omp.h>

#define START_COUNT_AGENTS 10 // = count prey + hunter
#define SIGHT_RADIUS 50.0 //sichtweite (kreisförmiger sichtbereich)
#define BODY_RADIUS 2.0 //radius des körpers (agenten sind kreisförmig)
#define START_MAX_SPEED_HUNTER 500.0
#define START_MAX_SPEED_PREY 500.0
#define BORDER_LENGTH 300.0 // quadratische arena mit dieser kantenlänge
#define START_EPOCHS 500
#define MAX_COUNT_AGENTS 500
#define HUNTER_INDEX 0

#define MAX_STEPS_PER_EPOCH 5000

#define DT 0.01


#define EAT_TOLERANCE (1.0 * BODY_RADIUS)
#define START_RENDER_AFTER_EPOCH 100
#define WINDOW_WIDTH 2100
#define WINDOW_HEIGHT 1100
#define ARENA_SIZE 800
#define WINDOW_PADDING 50
#define GRAPH_X 800
#define GRAPH_Y 80
#define GRAPH_WIDTH 260
#define GRAPH_HEIGHT 560
#define MAX_EPOCH_HISTORY 10000
#define RECENT_HUNTER_HISTORY 5
#define HOF_SIZE 16

#define STICHPROBEN_GROESSE 4
#define MERZ_FAKTOR 0.5
#define HOF_QUEUE_SIZE 100
#define MUT_RATE 0.005

// INPUT-Dimensionen (28 total):
// Hunter: 3 nächste Preys + 2 nächste Hunter-Kollegen (je dist, relX, relY, speed) = 20
// Prey:   1 nächster Hunter + bis zu 4 Teammates               (je dist, relX, relY, speed) = 20
// Wandabstände (oben, unten, links, rechts) normiert auf SIGHT_RADIUS              =  4
// Recurrent memory state (letzte 4 Outputs des vorherigen Frames)                  =  4
#define NN_INPUT       28
#define NN_HIDDEN      28  // Standardwert Neuronen pro Hidden Layer
#define NN_OUTPUT       7  // normed_direction[2] + speed[1] + memory[4]
#define NN_MAX_HIDDEN  64  // Max Neuronen pro Hidden Layer (Struct-Groesse)
#define NN_MAX_LAYERS   5  // Max Anzahl Hidden Layer (Struct-Groesse)
#define RL_GAMMA 0.99
#define ACTOR_LR 0.0004
#define CRITIC_LR 0.0010
#define ACTION_STD 0.20
#define VALUE_CLIP 20.0
#define GRAD_CLIP 5.0

typedef struct neural_net{
    double w_in[NN_MAX_HIDDEN][NN_INPUT];                       // Gewichte Input -> H1
    double w_h[NN_MAX_LAYERS-1][NN_MAX_HIDDEN][NN_MAX_HIDDEN];  // Gewichte H(l) -> H(l+1)
    double b_h[NN_MAX_LAYERS][NN_MAX_HIDDEN];                   // Bias aller Hidden Layer
    double w_out[NN_OUTPUT][NN_MAX_HIDDEN];                     // Gewichte H_last -> Output
    double b_out[NN_OUTPUT];                                    // Bias Output
}neural_net;

typedef struct hunter_hof_entry {
    neural_net brain;
    double score_sum;
    int descendant_count;
    char origin;
} hunter_hof_entry;

typedef struct rl_transition{
    bool active;
    bool terminal;
    double input[NN_INPUT];
    double mean[NN_OUTPUT];
    double action[NN_OUTPUT];
    double reward;
    double next_input[NN_INPUT];
} rl_transition;

typedef struct agent{
    bool tot; //true wenn gegessen. für hunter agenten immer true
    double pos[2]; //position in der arena
    double normed_direction[2]; //normierter richtungsvektor
    double speed; //geschwindigkeit 0 bis MAX_SPEED
    neural_net* brain; //neurales netz bzw gehirn des agenten

    double score;
    double memory_state[4];
    int hof_parent_index;
}agent;

static int COUNT_AGENTS = START_COUNT_AGENTS;
static int EPOCHS = START_EPOCHS;
static int HUNTER_COUNT = 1;
static int NN_HIDDEN_RT = NN_HIDDEN;
static int NN_LAYERS_RT = 3;
static int RL_N_STEP = 100;
static int ACTION_STD_CUTOFF_EPOCH = 500;
static double current_action_std = ACTION_STD;
static double MAX_SPEED_HUNTER = START_MAX_SPEED_HUNTER;
static double MAX_SPEED_PREY = START_MAX_SPEED_PREY;
static agent agents[MAX_COUNT_AGENTS];
static neural_net brains[MAX_COUNT_AGENTS];
static neural_net critics[MAX_COUNT_AGENTS];
static neural_net all_time_best_hunter_brain;
static neural_net recent_hunter_brains[RECENT_HUNTER_HISTORY];
static double recent_hunter_scores[RECENT_HUNTER_HISTORY];
static int recent_hunter_count = 0;
static int recent_hunter_index = 0;
static double agents_per_time = 0.0;
static double capt = 0.0;
static double capt_history[MAX_EPOCH_HISTORY];
static double hof_avg_history[MAX_EPOCH_HISTORY];
static double prey_hof_avg_history[MAX_EPOCH_HISTORY];
static double prey_hof_graph_scale = 1.0;
static bool prey_hof_graph_scale_ready = false;
static int capt_history_count = 0;
static double next_mutation_strength = 0.05;
static bool all_time_best_hunter_brain_valid = false;
static neural_net epoch_worst_hunter_brain;
static bool epoch_worst_hunter_brain_valid = false;
static neural_net epoch_worst_prey_brain;
static bool epoch_worst_prey_brain_valid = false;
static bool preys_are_team = false;
static int render_start_epoch = START_RENDER_AFTER_EPOCH;
static HWND render_window = NULL;
static bool render_running = true;
static bool skip_current_epoch = false;
static bool force_render = false;
static bool v_prev_state = false;
static bool prey_only_mode = false;
static bool mouse_left_held = false;
static int mouse_screen_x = 0;
static int mouse_screen_y = 0;
static int controlled_prey_index = -1;
static bool mouse_right_held = false;

static hunter_hof_entry hunter_hof[HOF_SIZE];
static hunter_hof_entry prey_hof[HOF_SIZE];
static neural_net worst_hunter_hof[HOF_SIZE];
static neural_net worst_prey_hof[HOF_SIZE];
static int hof_fill_count = 0;
static int prey_hof_fill_count = 0;
static neural_net hunter_hof_queue[HOF_QUEUE_SIZE];
static double hunter_hof_queue_scores[HOF_QUEUE_SIZE];
static char   hunter_hof_queue_origins[HOF_QUEUE_SIZE];
static neural_net prey_hof_queue[HOF_QUEUE_SIZE];
static double prey_hof_queue_scores[HOF_QUEUE_SIZE];
static char   prey_hof_queue_origins[HOF_QUEUE_SIZE];
static double last_epoch_fresh_elite_scores[HOF_SIZE];
static char   last_epoch_fresh_elite_origins[HOF_SIZE];
static char   last_epoch_queue_sub_origins[HOF_SIZE];
static double last_epoch_prey_fresh_elite_scores[HOF_SIZE];
static char   last_epoch_prey_fresh_elite_origins[HOF_SIZE];
static char   last_epoch_prey_queue_sub_origins[HOF_SIZE];
static int hof_queue_write = 0;
static int hof_queue_count = 0;
static int prey_hof_queue_write = 0;
static int prey_hof_queue_count = 0;
static int worst_hunter_hof_count = 0;
static int worst_hunter_hof_index = 0;
static int worst_prey_hof_count = 0;
static int worst_prey_hof_index = 0;
static bool last_epoch_culled = false;
static int last_epoch_fresh_elites = 0;
static double last_epoch_hof_avg = 0.0;
static bool last_epoch_beat_avg = false;
static bool last_epoch_prey_culled = false;
static bool PUSH_AWAY = true;
static bool prey_in_hunter_sight_prev[MAX_COUNT_AGENTS][MAX_COUNT_AGENTS];
static int  hunter_prey_entry_count[MAX_COUNT_AGENTS][MAX_COUNT_AGENTS];
static double hunter_score[MAX_COUNT_AGENTS];
static int last_epoch_prey_fresh_elites = 0;
static double last_epoch_prey_hof_avg = 0.0;
static bool last_epoch_prey_beat_avg = false;
static double last_epoch_actor_loss = 0.0;
static double last_epoch_critic_loss = 0.0;
static int last_epoch_rl_updates = 0;

static double distance_agents(int a, int b);

static bool is_hunter(int index){
    return index >= 0 && index < HUNTER_COUNT;
}

static bool is_prey(int index){
    return index >= HUNTER_COUNT && index < COUNT_AGENTS;
}

static double max_speed_for_agent(int index){
    return is_hunter(index) ? MAX_SPEED_HUNTER : MAX_SPEED_PREY;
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

static void process_global_hotkeys(void){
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

static void render_agents(int epoch, int step){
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

static double rand01(void){
    return (double)rand() / (double)RAND_MAX;
}

static double rand_range(double min, double max){
    return min + (max - min) * rand01();
}

static double rand_normal(void){
    double u1 = rand01();
    double u2 = rand01();
    if(u1 < 0.000001) u1 = 0.000001;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.14159265358979323846 * u2);
}

static double clamp(double value, double min, double max){
    if(value < min) return min;
    if(value > max) return max;
    return value;
}

static double activation(double x){
    return tanh(x);
}

static void normalize2(double v[2]){
    double length = sqrt(v[0] * v[0] + v[1] * v[1]);
    if(length > 0.000001){
        v[0] /= length;
        v[1] /= length;
    }else{
        v[0] = 1.0;
        v[1] = 0.0;
    }
}

static void randomize_brain(neural_net* brain){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        brain->b_h[0][h] = rand_range(-0.5, 0.5);
        for(int i = 0; i < NN_INPUT; i++) brain->w_in[h][i] = rand_range(-1.0, 1.0);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            brain->b_h[l+1][h] = rand_range(-0.5, 0.5);
            for(int prev = 0; prev < H; prev++) brain->w_h[l][h][prev] = rand_range(-1.0, 1.0);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        brain->b_out[o] = rand_range(-0.5, 0.5);
        for(int h = 0; h < H; h++) brain->w_out[o][h] = rand_range(-1.0, 1.0);
    }
}

static void mutate_brain(neural_net* brain, double strength){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        brain->b_h[0][h] += rand_range(-strength, strength);
        for(int i = 0; i < NN_INPUT; i++) brain->w_in[h][i] += rand_range(-strength, strength);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            brain->b_h[l+1][h] += rand_range(-strength, strength);
            for(int prev = 0; prev < H; prev++) brain->w_h[l][h][prev] += rand_range(-strength, strength);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        brain->b_out[o] += rand_range(-strength, strength);
        for(int h = 0; h < H; h++) brain->w_out[o][h] += rand_range(-strength, strength);
    }
}

static void copy_brain(neural_net* dest, const neural_net* src){
    *dest = *src;
}

static void average_brains_by_indices(neural_net* dest, int* indices, int count){
    memset(dest, 0, sizeof(neural_net));
    if(count <= 0) return;
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int w = 0; w < count; w++){
        const neural_net* src = agents[indices[w]].brain;
        for(int h = 0; h < H; h++){
            dest->b_h[0][h] += src->b_h[0][h];
            for(int i = 0; i < NN_INPUT; i++) dest->w_in[h][i] += src->w_in[h][i];
        }
        for(int l = 0; l < L-1; l++){
            for(int h = 0; h < H; h++){
                dest->b_h[l+1][h] += src->b_h[l+1][h];
                for(int prev = 0; prev < H; prev++) dest->w_h[l][h][prev] += src->w_h[l][h][prev];
            }
        }
        for(int o = 0; o < NN_OUTPUT; o++){
            dest->b_out[o] += src->b_out[o];
            for(int h = 0; h < H; h++) dest->w_out[o][h] += src->w_out[o][h];
        }
    }
    double inv = 1.0 / (double)count;
    for(int h = 0; h < H; h++){
        dest->b_h[0][h] *= inv;
        for(int i = 0; i < NN_INPUT; i++) dest->w_in[h][i] *= inv;
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            dest->b_h[l+1][h] *= inv;
            for(int prev = 0; prev < H; prev++) dest->w_h[l][h][prev] *= inv;
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        dest->b_out[o] *= inv;
        for(int h = 0; h < H; h++) dest->w_out[o][h] *= inv;
    }
}

static void calculate_centroid_brain(neural_net* result, neural_net hof_array[], int count){
    memset(result, 0, sizeof(neural_net));
    if(count <= 0) return;
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    double inv = 1.0 / (double)count;
    for(int w = 0; w < count; w++){
        const neural_net* src = &hof_array[w];
        for(int h = 0; h < H; h++){
            result->b_h[0][h] += src->b_h[0][h] * inv;
            for(int i = 0; i < NN_INPUT; i++) result->w_in[h][i] += src->w_in[h][i] * inv;
        }
        for(int l = 0; l < L-1; l++){
            for(int h = 0; h < H; h++){
                result->b_h[l+1][h] += src->b_h[l+1][h] * inv;
                for(int prev = 0; prev < H; prev++) result->w_h[l][h][prev] += src->w_h[l][h][prev] * inv;
            }
        }
        for(int o = 0; o < NN_OUTPUT; o++){
            result->b_out[o] += src->b_out[o] * inv;
            for(int h = 0; h < H; h++) result->w_out[o][h] += src->w_out[o][h] * inv;
        }
    }
}

static void push_away_from_bad_brain(neural_net* target, const neural_net* bad_brain, double alpha){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        target->b_h[0][h] += alpha * (target->b_h[0][h] - bad_brain->b_h[0][h]);
        for(int i = 0; i < NN_INPUT; i++)
            target->w_in[h][i] += alpha * (target->w_in[h][i] - bad_brain->w_in[h][i]);
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            target->b_h[l+1][h] += alpha * (target->b_h[l+1][h] - bad_brain->b_h[l+1][h]);
            for(int prev = 0; prev < H; prev++)
                target->w_h[l][h][prev] += alpha * (target->w_h[l][h][prev] - bad_brain->w_h[l][h][prev]);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        target->b_out[o] += alpha * (target->b_out[o] - bad_brain->b_out[o]);
        for(int h = 0; h < H; h++)
            target->w_out[o][h] += alpha * (target->w_out[o][h] - bad_brain->w_out[o][h]);
    }
}

static void weighted_average_brain(neural_net* dest, const neural_net* a, const neural_net* b, const neural_net* c){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        dest->b_h[0][h] = 0.5*a->b_h[0][h] + 0.25*b->b_h[0][h] + 0.25*c->b_h[0][h];
        for(int i = 0; i < NN_INPUT; i++)
            dest->w_in[h][i] = 0.5*a->w_in[h][i] + 0.25*b->w_in[h][i] + 0.25*c->w_in[h][i];
    }
    for(int l = 0; l < L-1; l++){
        for(int h = 0; h < H; h++){
            dest->b_h[l+1][h] = 0.5*a->b_h[l+1][h] + 0.25*b->b_h[l+1][h] + 0.25*c->b_h[l+1][h];
            for(int prev = 0; prev < H; prev++)
                dest->w_h[l][h][prev] = 0.5*a->w_h[l][h][prev] + 0.25*b->w_h[l][h][prev] + 0.25*c->w_h[l][h][prev];
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        dest->b_out[o] = 0.5*a->b_out[o] + 0.25*b->b_out[o] + 0.25*c->b_out[o];
        for(int h = 0; h < H; h++)
            dest->w_out[o][h] = 0.5*a->w_out[o][h] + 0.25*b->w_out[o][h] + 0.25*c->w_out[o][h];
    }
}

static void update_recent_hunter_history(int hunter_index, double score){
    recent_hunter_brains[recent_hunter_index] = *agents[hunter_index].brain;
    recent_hunter_scores[recent_hunter_index] = score;
    recent_hunter_index = (recent_hunter_index + 1) % RECENT_HUNTER_HISTORY;
    if(recent_hunter_count < RECENT_HUNTER_HISTORY){
        recent_hunter_count++;
    }
}

static void build_hunter_base_brain(neural_net* dest){
    if(!all_time_best_hunter_brain_valid || recent_hunter_count == 0){
        *dest = *agents[HUNTER_INDEX].brain;
        return;
    }

    int best_index = 0;
    int second_best_index = 0;

    for(int i = 1; i < recent_hunter_count; i++){
        if(recent_hunter_scores[i] > recent_hunter_scores[best_index]){
            best_index = i;
        }
    }

    second_best_index = best_index;
    for(int i = 0; i < recent_hunter_count; i++){
        if(i == best_index) continue;
        if(second_best_index == best_index || recent_hunter_scores[i] > recent_hunter_scores[second_best_index]){
            second_best_index = i;
        }
    }

    //weighted_average_brain(dest, &all_time_best_hunter_brain, &recent_hunter_brains[best_index], &recent_hunter_brains[second_best_index]);
    weighted_average_brain(dest, &all_time_best_hunter_brain, &all_time_best_hunter_brain, &all_time_best_hunter_brain);
}

static void forward_brain_cached(neural_net* brain, double input[NN_INPUT], double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN], double output[NN_OUTPUT]){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    for(int h = 0; h < H; h++){
        double sum = brain->b_h[0][h];
        for(int i = 0; i < NN_INPUT; i++) sum += brain->w_in[h][i] * input[i];
        hidden[0][h] = activation(sum);
    }
    for(int l = 1; l < L; l++){
        for(int h = 0; h < H; h++){
            double sum = brain->b_h[l][h];
            for(int prev = 0; prev < H; prev++) sum += brain->w_h[l-1][h][prev] * hidden[l-1][prev];
            hidden[l][h] = activation(sum);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        double sum = brain->b_out[o];
        for(int h = 0; h < H; h++) sum += brain->w_out[o][h] * hidden[L-1][h];
        output[o] = activation(sum);
    }
}

static void forward_brain(neural_net* brain, double input[NN_INPUT], double output[NN_OUTPUT]){
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    forward_brain_cached(brain, input, hidden, output);
}

static void backprop_brain(neural_net* brain, double input[NN_INPUT], double d_output[NN_OUTPUT], double lr){
    int H = NN_HIDDEN_RT, L = NN_LAYERS_RT;
    double hidden[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    double output[NN_OUTPUT];
    double out_delta[NN_OUTPUT];
    double hidden_delta[NN_MAX_LAYERS][NN_MAX_HIDDEN];
    forward_brain_cached(brain, input, hidden, output);
    for(int o = 0; o < NN_OUTPUT; o++){
        double g = clamp(d_output[o], -GRAD_CLIP, GRAD_CLIP);
        out_delta[o] = g * (1.0 - output[o] * output[o]);
    }
    for(int h = 0; h < H; h++){
        double sum = 0.0;
        for(int o = 0; o < NN_OUTPUT; o++) sum += brain->w_out[o][h] * out_delta[o];
        hidden_delta[L-1][h] = sum * (1.0 - hidden[L-1][h] * hidden[L-1][h]);
    }
    for(int l = L - 2; l >= 0; l--){
        for(int h = 0; h < H; h++){
            double sum = 0.0;
            for(int next = 0; next < H; next++) sum += brain->w_h[l][next][h] * hidden_delta[l+1][next];
            hidden_delta[l][h] = sum * (1.0 - hidden[l][h] * hidden[l][h]);
        }
    }
    for(int o = 0; o < NN_OUTPUT; o++){
        brain->b_out[o] -= lr * out_delta[o];
        for(int h = 0; h < H; h++) brain->w_out[o][h] -= lr * out_delta[o] * hidden[L-1][h];
    }
    for(int l = L - 1; l >= 1; l--){
        for(int h = 0; h < H; h++){
            brain->b_h[l][h] -= lr * hidden_delta[l][h];
            for(int prev = 0; prev < H; prev++) brain->w_h[l-1][h][prev] -= lr * hidden_delta[l][h] * hidden[l-1][prev];
        }
    }
    for(int h = 0; h < H; h++){
        brain->b_h[0][h] -= lr * hidden_delta[0][h];
        for(int i = 0; i < NN_INPUT; i++) brain->w_in[h][i] -= lr * hidden_delta[0][h] * input[i];
    }
}

static double critic_value(neural_net* critic, double input[NN_INPUT]){
    double output[NN_OUTPUT];
    forward_brain(critic, input, output);
    return output[0] * VALUE_CLIP;
}

static void train_critic(neural_net* critic, double input[NN_INPUT], double target_value){
    double output[NN_OUTPUT];
    double d_output[NN_OUTPUT] = {0.0};
    forward_brain(critic, input, output);
    double prediction = output[0] * VALUE_CLIP;
    double error = prediction - clamp(target_value, -VALUE_CLIP, VALUE_CLIP);
    d_output[0] = error * VALUE_CLIP;
    backprop_brain(critic, input, d_output, CRITIC_LR);
    last_epoch_critic_loss += error * error;
}

static void train_actor(neural_net* actor, double input[NN_INPUT], double mean[NN_OUTPUT], double action[NN_OUTPUT], double advantage){
    double d_output[NN_OUTPUT] = {0.0};
    double adv = clamp(advantage, -VALUE_CLIP, VALUE_CLIP);
    double inv_var = 1.0 / (current_action_std * current_action_std);
    for(int o = 0; o < NN_OUTPUT; o++) d_output[o] = -adv * (action[o] - mean[o]) * inv_var;
    backprop_brain(actor, input, d_output, ACTOR_LR);
    last_epoch_actor_loss += fabs(adv);
}

static void train_n_step_transition(int agent_index, rl_transition* buffer, int start, int count){
    double target_value = 0.0;
    double discount = 1.0;
    int last_index = start;
    for(int k = 0; k < count; k++){
        int idx = (start + k) % RL_N_STEP;
        rl_transition* transition = &buffer[idx];
        if(!transition->active) break;
        target_value += discount * transition->reward;
        last_index = idx;
        if(transition->terminal) break;
        discount *= RL_GAMMA;
    }
    rl_transition* first = &buffer[start];
    rl_transition* last = &buffer[last_index];
    if(!last->terminal) target_value += discount * critic_value(&critics[agent_index], last->next_input);
    double current_value = critic_value(&critics[agent_index], first->input);
    double advantage = target_value - current_value;
    train_critic(&critics[agent_index], first->input, target_value);
    train_actor(agents[agent_index].brain, first->input, first->mean, first->action, advantage);
    first->active = false;
    last_epoch_rl_updates++;
}

static double hof_avg_score(hunter_hof_entry* hof, int index){
    return hof[index].descendant_count > 0 ? hof[index].score_sum / (double)hof[index].descendant_count : -1e30;
}

static void clone_hof_to_agents(void){
    if(!prey_only_mode){
        for(int h = 0; h < HUNTER_COUNT; h++){
            int parent_idx = h % HOF_SIZE;
            agents[h].hof_parent_index = parent_idx;
            copy_brain(agents[h].brain, &hunter_hof[parent_idx].brain);
        }
    }
    for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
        int parent_idx = (i - HUNTER_COUNT) % HOF_SIZE;
        agents[i].hof_parent_index = parent_idx;
        copy_brain(agents[i].brain, &prey_hof[parent_idx].brain);
    }
}

static void sort_hof_worst_first(hunter_hof_entry* hof, int sorted[HOF_SIZE]){
    for(int i = 0; i < HOF_SIZE; i++) sorted[i] = i;
    for(int i = 0; i < HOF_SIZE - 1; i++){
        for(int j = 0; j < HOF_SIZE - 1 - i; j++){
            if(hof_avg_score(hof, sorted[j]) > hof_avg_score(hof, sorted[j + 1])){
                int tmp = sorted[j];
                sorted[j] = sorted[j + 1];
                sorted[j + 1] = tmp;
            }
        }
    }
}

static void update_hunter_hof_from_rl(void){
    if(HUNTER_COUNT <= 0) return;
    double hof_total_score = 0.0;
    int hof_total_descendants = 0;
    for(int i = 0; i < HOF_SIZE; i++){
        hof_total_score += hunter_hof[i].score_sum;
        hof_total_descendants += hunter_hof[i].descendant_count;
    }
    double hof_avg = hof_total_descendants > 0 ? hof_total_score / (double)hof_total_descendants : -1e30;
    last_epoch_hof_avg = hof_total_descendants > 0 ? hof_avg : 0.0;

    for(int h = 0; h < HUNTER_COUNT; h++){
        int parent_idx = agents[h].hof_parent_index;
        if(parent_idx >= 0 && parent_idx < HOF_SIZE){
            hunter_hof[parent_idx].score_sum += hunter_score[h];
            hunter_hof[parent_idx].descendant_count++;
        }
    }

    int best_h = 0;
    for(int h = 1; h < HUNTER_COUNT; h++){
        if(hunter_score[h] > hunter_score[best_h]) best_h = h;
    }
    last_epoch_beat_avg = hof_total_descendants == 0 || hunter_score[best_h] > hof_avg;
    if(last_epoch_beat_avg){
        int best_pidx = agents[best_h].hof_parent_index;
        char best_origin = (best_pidx >= 0 && best_pidx < HOF_SIZE) ? hunter_hof[best_pidx].origin : 'R';
        hunter_hof_queue[hof_queue_write] = *agents[best_h].brain;
        hunter_hof_queue_scores[hof_queue_write] = hunter_score[best_h];
        hunter_hof_queue_origins[hof_queue_write] = best_origin;
        hof_queue_write = (hof_queue_write + 1) % HOF_QUEUE_SIZE;
        if(hof_queue_count < HOF_QUEUE_SIZE) hof_queue_count++;
    }

    int min_samples = hunter_hof[0].descendant_count;
    for(int i = 1; i < HOF_SIZE; i++){
        if(hunter_hof[i].descendant_count < min_samples) min_samples = hunter_hof[i].descendant_count;
    }
    last_epoch_culled = false;
    last_epoch_fresh_elites = 0;
    if(min_samples < STICHPROBEN_GROESSE) return;

    int sorted_hof[HOF_SIZE];
    for(int i = 0; i < HOF_SIZE; i++) sorted_hof[i] = i;
    for(int i = 0; i < HOF_SIZE - 1; i++){
        for(int j = 0; j < HOF_SIZE - 1 - i; j++){
            if(hof_avg_score(hunter_hof, sorted_hof[j]) < hof_avg_score(hunter_hof, sorted_hof[j + 1])){
                int tmp = sorted_hof[j]; sorted_hof[j] = sorted_hof[j + 1]; sorted_hof[j + 1] = tmp;
            }
        }
    }

    int kill_count = (int)(HOF_SIZE * MERZ_FAKTOR);
    if(kill_count < 1) kill_count = 1;
    int keep_count = HOF_SIZE - kill_count;
    int from_queue_n = kill_count / 2;
    int from_clones  = kill_count / 4;
    int from_mutated = kill_count - from_queue_n - from_clones;

    int queue_order[HOF_QUEUE_SIZE];
    for(int q = 0; q < hof_queue_count; q++)
        queue_order[q] = (hof_queue_write - hof_queue_count + q + HOF_QUEUE_SIZE) % HOF_QUEUE_SIZE;
    for(int a = 0; a < hof_queue_count - 1; a++)
        for(int b = 0; b < hof_queue_count - 1 - a; b++)
            if(hunter_hof_queue_scores[queue_order[b]] < hunter_hof_queue_scores[queue_order[b + 1]]){
                int tmp = queue_order[b]; queue_order[b] = queue_order[b + 1]; queue_order[b + 1] = tmp;
            }

    last_epoch_culled = true;
    last_epoch_fresh_elites = 0;
    int queue_used = 0;

    for(int i = 0; i < from_queue_n; i++){
        int slot = sorted_hof[keep_count + i];
        if(i < hof_queue_count){
            hunter_hof[slot].brain = hunter_hof_queue[queue_order[i]];
            hunter_hof[slot].origin = 'N';
            last_epoch_fresh_elite_scores[last_epoch_fresh_elites] = hunter_hof_queue_scores[queue_order[i]];
            last_epoch_fresh_elite_origins[last_epoch_fresh_elites] = 'N';
            last_epoch_queue_sub_origins[last_epoch_fresh_elites] = hunter_hof_queue_origins[queue_order[i]];
            queue_used++;
        } else {
            int src = sorted_hof[i % keep_count];
            hunter_hof[slot].brain = hunter_hof[src].brain;
            hunter_hof[slot].origin = 'E';
            last_epoch_fresh_elite_scores[last_epoch_fresh_elites] = hof_avg_score(hunter_hof, src);
            last_epoch_fresh_elite_origins[last_epoch_fresh_elites] = 'E';
            last_epoch_queue_sub_origins[last_epoch_fresh_elites] = 'E';
        }
        hunter_hof[slot].score_sum = 0.0;
        hunter_hof[slot].descendant_count = 0;
        last_epoch_fresh_elites++;
    }

    for(int i = 0; i < from_clones; i++){
        int slot = sorted_hof[keep_count + from_queue_n + i];
        int src = sorted_hof[i % keep_count];
        hunter_hof[slot].brain = hunter_hof[src].brain;
        hunter_hof[slot].origin = 'E';
        hunter_hof[slot].score_sum = 0.0;
        hunter_hof[slot].descendant_count = 0;
        last_epoch_fresh_elite_scores[last_epoch_fresh_elites] = hof_avg_score(hunter_hof, src);
        last_epoch_fresh_elite_origins[last_epoch_fresh_elites] = 'E';
        last_epoch_queue_sub_origins[last_epoch_fresh_elites] = 'E';
        last_epoch_fresh_elites++;
    }

    for(int i = 0; i < from_mutated; i++){
        int slot = sorted_hof[keep_count + from_queue_n + from_clones + i];
        if(queue_used > 0){
            int qi = queue_order[i % queue_used];
            hunter_hof[slot].brain = hunter_hof_queue[qi];
            mutate_brain(&hunter_hof[slot].brain, 0.05);
            hunter_hof[slot].origin = 'M';
            last_epoch_fresh_elite_scores[last_epoch_fresh_elites] = hunter_hof_queue_scores[qi];
            last_epoch_queue_sub_origins[last_epoch_fresh_elites] = hunter_hof_queue_origins[qi];
        } else {
            int src = sorted_hof[i % keep_count];
            hunter_hof[slot].brain = hunter_hof[src].brain;
            mutate_brain(&hunter_hof[slot].brain, 0.05);
            hunter_hof[slot].origin = 'M';
            last_epoch_fresh_elite_scores[last_epoch_fresh_elites] = hof_avg_score(hunter_hof, src);
            last_epoch_queue_sub_origins[last_epoch_fresh_elites] = 'E';
        }
        hunter_hof[slot].score_sum = 0.0;
        hunter_hof[slot].descendant_count = 0;
        last_epoch_fresh_elite_origins[last_epoch_fresh_elites] = 'M';
        last_epoch_fresh_elites++;
    }

    for(int i = 0; i < HOF_SIZE; i++){
        hunter_hof[i].score_sum = 0.0;
        hunter_hof[i].descendant_count = 0;
    }
    hof_queue_count = 0;
    hof_queue_write = 0;
}

static void update_prey_hof_from_rl(void){
    int prey_count = COUNT_AGENTS - HUNTER_COUNT;
    if(prey_count <= 0) return;
    double hof_total_score = 0.0;
    int hof_total_descendants = 0;
    for(int i = 0; i < HOF_SIZE; i++){
        hof_total_score += prey_hof[i].score_sum;
        hof_total_descendants += prey_hof[i].descendant_count;
    }
    double hof_avg = hof_total_descendants > 0 ? hof_total_score / (double)hof_total_descendants : -1e30;
    last_epoch_prey_hof_avg = hof_total_descendants > 0 ? hof_avg : 0.0;

    for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
        int parent_idx = agents[i].hof_parent_index;
        if(parent_idx >= 0 && parent_idx < HOF_SIZE){
            prey_hof[parent_idx].score_sum += agents[i].score;
            prey_hof[parent_idx].descendant_count++;
        }
    }

    int best_p = HUNTER_COUNT;
    for(int i = HUNTER_COUNT + 1; i < COUNT_AGENTS; i++){
        if(agents[i].score > agents[best_p].score) best_p = i;
    }
    last_epoch_prey_beat_avg = hof_total_descendants == 0 || agents[best_p].score > hof_avg;
    if(last_epoch_prey_beat_avg){
        int best_pidx = agents[best_p].hof_parent_index;
        char best_origin = (best_pidx >= 0 && best_pidx < HOF_SIZE) ? prey_hof[best_pidx].origin : 'R';
        prey_hof_queue[prey_hof_queue_write] = *agents[best_p].brain;
        prey_hof_queue_scores[prey_hof_queue_write] = agents[best_p].score;
        prey_hof_queue_origins[prey_hof_queue_write] = best_origin;
        prey_hof_queue_write = (prey_hof_queue_write + 1) % HOF_QUEUE_SIZE;
        if(prey_hof_queue_count < HOF_QUEUE_SIZE) prey_hof_queue_count++;
    }

    int min_samples = prey_hof[0].descendant_count;
    for(int i = 1; i < HOF_SIZE; i++){
        if(prey_hof[i].descendant_count < min_samples) min_samples = prey_hof[i].descendant_count;
    }
    last_epoch_prey_culled = false;
    last_epoch_prey_fresh_elites = 0;
    if(min_samples < STICHPROBEN_GROESSE) return;

    int sorted_hof[HOF_SIZE];
    for(int i = 0; i < HOF_SIZE; i++) sorted_hof[i] = i;
    for(int i = 0; i < HOF_SIZE - 1; i++){
        for(int j = 0; j < HOF_SIZE - 1 - i; j++){
            if(hof_avg_score(prey_hof, sorted_hof[j]) < hof_avg_score(prey_hof, sorted_hof[j + 1])){
                int tmp = sorted_hof[j]; sorted_hof[j] = sorted_hof[j + 1]; sorted_hof[j + 1] = tmp;
            }
        }
    }

    int kill_count = (int)(HOF_SIZE * MERZ_FAKTOR);
    if(kill_count < 1) kill_count = 1;
    int keep_count = HOF_SIZE - kill_count;
    int from_queue_n = kill_count / 2;
    int from_clones  = kill_count / 4;
    int from_mutated = kill_count - from_queue_n - from_clones;

    int queue_order[HOF_QUEUE_SIZE];
    for(int q = 0; q < prey_hof_queue_count; q++)
        queue_order[q] = (prey_hof_queue_write - prey_hof_queue_count + q + HOF_QUEUE_SIZE) % HOF_QUEUE_SIZE;
    for(int a = 0; a < prey_hof_queue_count - 1; a++)
        for(int b = 0; b < prey_hof_queue_count - 1 - a; b++)
            if(prey_hof_queue_scores[queue_order[b]] < prey_hof_queue_scores[queue_order[b + 1]]){
                int tmp = queue_order[b]; queue_order[b] = queue_order[b + 1]; queue_order[b + 1] = tmp;
            }

    last_epoch_prey_culled = true;
    last_epoch_prey_fresh_elites = 0;
    int queue_used = 0;

    for(int i = 0; i < from_queue_n; i++){
        int slot = sorted_hof[keep_count + i];
        if(i < prey_hof_queue_count){
            prey_hof[slot].brain = prey_hof_queue[queue_order[i]];
            prey_hof[slot].origin = 'N';
            last_epoch_prey_fresh_elite_scores[last_epoch_prey_fresh_elites] = prey_hof_queue_scores[queue_order[i]];
            last_epoch_prey_fresh_elite_origins[last_epoch_prey_fresh_elites] = 'N';
            last_epoch_prey_queue_sub_origins[last_epoch_prey_fresh_elites] = prey_hof_queue_origins[queue_order[i]];
            queue_used++;
        } else {
            int src = sorted_hof[i % keep_count];
            prey_hof[slot].brain = prey_hof[src].brain;
            prey_hof[slot].origin = 'E';
            last_epoch_prey_fresh_elite_scores[last_epoch_prey_fresh_elites] = hof_avg_score(prey_hof, src);
            last_epoch_prey_fresh_elite_origins[last_epoch_prey_fresh_elites] = 'E';
            last_epoch_prey_queue_sub_origins[last_epoch_prey_fresh_elites] = 'E';
        }
        prey_hof[slot].score_sum = 0.0;
        prey_hof[slot].descendant_count = 0;
        last_epoch_prey_fresh_elites++;
    }

    for(int i = 0; i < from_clones; i++){
        int slot = sorted_hof[keep_count + from_queue_n + i];
        int src = sorted_hof[i % keep_count];
        prey_hof[slot].brain = prey_hof[src].brain;
        prey_hof[slot].origin = 'E';
        prey_hof[slot].score_sum = 0.0;
        prey_hof[slot].descendant_count = 0;
        last_epoch_prey_fresh_elite_scores[last_epoch_prey_fresh_elites] = hof_avg_score(prey_hof, src);
        last_epoch_prey_fresh_elite_origins[last_epoch_prey_fresh_elites] = 'E';
        last_epoch_prey_queue_sub_origins[last_epoch_prey_fresh_elites] = 'E';
        last_epoch_prey_fresh_elites++;
    }

    for(int i = 0; i < from_mutated; i++){
        int slot = sorted_hof[keep_count + from_queue_n + from_clones + i];
        if(queue_used > 0){
            int qi = queue_order[i % queue_used];
            prey_hof[slot].brain = prey_hof_queue[qi];
            mutate_brain(&prey_hof[slot].brain, 0.05);
            prey_hof[slot].origin = 'M';
            last_epoch_prey_fresh_elite_scores[last_epoch_prey_fresh_elites] = prey_hof_queue_scores[qi];
            last_epoch_prey_queue_sub_origins[last_epoch_prey_fresh_elites] = prey_hof_queue_origins[qi];
        } else {
            int src = sorted_hof[i % keep_count];
            prey_hof[slot].brain = prey_hof[src].brain;
            mutate_brain(&prey_hof[slot].brain, 0.05);
            prey_hof[slot].origin = 'M';
            last_epoch_prey_fresh_elite_scores[last_epoch_prey_fresh_elites] = hof_avg_score(prey_hof, src);
            last_epoch_prey_queue_sub_origins[last_epoch_prey_fresh_elites] = 'E';
        }
        prey_hof[slot].score_sum = 0.0;
        prey_hof[slot].descendant_count = 0;
        prey_hof[slot].origin = 'M';
        last_epoch_prey_fresh_elite_origins[last_epoch_prey_fresh_elites] = 'M';
        last_epoch_prey_fresh_elites++;
    }

    for(int i = 0; i < HOF_SIZE; i++){
        prey_hof[i].score_sum = 0.0;
        prey_hof[i].descendant_count = 0;
    }
    prey_hof_queue_count = 0;
    prey_hof_queue_write = 0;
}

static void reset_agent_positions(void){
    for(int i = 0; i < COUNT_AGENTS; i++){
        agents[i].tot = is_hunter(i);
        agents[i].pos[0] = rand_range(0.0, BORDER_LENGTH);
        agents[i].pos[1] = rand_range(0.0, BORDER_LENGTH);
        agents[i].normed_direction[0] = rand_range(-1.0, 1.0);
        agents[i].normed_direction[1] = rand_range(-1.0, 1.0);
        normalize2(agents[i].normed_direction);
        agents[i].speed = 0.0;
        agents[i].score = 0.0;
        for(int m = 0; m < 4; m++) agents[i].memory_state[m] = 0.0;
        agents[i].hof_parent_index = -1;
    }
}

static double distance_agents_in_state(const agent state[], int a, int b){
    double dx = state[a].pos[0] - state[b].pos[0];
    double dy = state[a].pos[1] - state[b].pos[1];
    return sqrt(dx * dx + dy * dy);
}

static double distance_agents(int a, int b){
    return distance_agents_in_state(agents, a, b);
}

static void fill_input_for_agent_from_state(const agent state[], int index, double input[NN_INPUT]){
    for(int i = 0; i < NN_INPUT; i++){
        input[i] = 0.0;
    }

    int input_index = 0;
    int nearest[5] = {-1, -1, -1, -1, -1};
    double nearest_dist[5] = {1e30, 1e30, 1e30, 1e30, 1e30};

    if(is_hunter(index)){
        // Slots 0-2: 3 nächste Preys
        for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
            if(state[i].tot) continue;
            double d = distance_agents_in_state(state, index, i);
            if(d > SIGHT_RADIUS) continue;
            for(int k = 0; k < 3; k++){
                if(d < nearest_dist[k]){
                    for(int s = 2; s > k; s--){
                        nearest_dist[s] = nearest_dist[s - 1];
                        nearest[s] = nearest[s - 1];
                    }
                    nearest_dist[k] = d;
                    nearest[k] = i;
                    break;
                }
            }
        }
        // Slots 3-4: 2 nächste Hunter-Kollegen
        for(int h = 0; h < HUNTER_COUNT; h++){
            if(h == index) continue;
            double d = distance_agents_in_state(state, index, h);
            if(d > SIGHT_RADIUS) continue;
            for(int k = 3; k < 5; k++){
                if(d < nearest_dist[k]){
                    for(int s = 4; s > k; s--){
                        nearest_dist[s] = nearest_dist[s - 1];
                        nearest[s] = nearest[s - 1];
                    }
                    nearest_dist[k] = d;
                    nearest[k] = h;
                    break;
                }
            }
        }
    } else {
        double nearest_hunter_dist = 1e30;
        int nearest_hunter = -1;
        for(int h = 0; h < HUNTER_COUNT; h++){
            double d = distance_agents_in_state(state, index, h);
            if(d <= SIGHT_RADIUS && d < nearest_hunter_dist){
                nearest_hunter_dist = d;
                nearest_hunter = h;
            }
        }
        nearest[0] = nearest_hunter;
        if(nearest_hunter >= 0) nearest_dist[0] = nearest_hunter_dist;

        if(preys_are_team){
            int team_count = 0;
            for(int i = HUNTER_COUNT; i < COUNT_AGENTS && team_count < 4; i++){
                if(i == index || state[i].tot) continue;
                double d = distance_agents_in_state(state, index, i);
                if(d > SIGHT_RADIUS) continue;
                for(int k = 1; k <= 4; k++){
                    if(d < nearest_dist[k]){
                        for(int s = 4; s > k; s--){
                            nearest_dist[s] = nearest_dist[s - 1];
                            nearest[s] = nearest[s - 1];
                        }
                        nearest_dist[k] = d;
                        nearest[k] = i;
                        team_count++;
                        break;
                    }
                }
            }
        }
    }

    // Inputs 0-19: 5 Nachbarn × 4 Werte (dist, rel_x, rel_y, speed)
    for(int k = 0; k < 5; k++){
        int other = nearest[k];
        if(other >= 0){
            input[input_index++] = clamp(nearest_dist[k] / SIGHT_RADIUS, 0.0, 1.0);
            input[input_index++] = clamp((state[other].pos[0] - state[index].pos[0]) / SIGHT_RADIUS, -1.0, 1.0);
            input[input_index++] = clamp((state[other].pos[1] - state[index].pos[1]) / SIGHT_RADIUS, -1.0, 1.0);
            input[input_index++] = state[other].speed / max_speed_for_agent(other);
        } else {
            input_index += 4;
        }
    }

    // Inputs 20-23: Wand-Abstände oben/unten/links/rechts normiert auf SIGHT_RADIUS
    input[input_index++] = clamp((BORDER_LENGTH - state[index].pos[1]) / SIGHT_RADIUS, 0.0, 1.0);
    input[input_index++] = clamp(state[index].pos[1]                   / SIGHT_RADIUS, 0.0, 1.0);
    input[input_index++] = clamp(state[index].pos[0]                   / SIGHT_RADIUS, 0.0, 1.0);
    input[input_index++] = clamp((BORDER_LENGTH - state[index].pos[0]) / SIGHT_RADIUS, 0.0, 1.0);
    // Inputs 24-27: Memory (wird extern befüllt)
}


void epoche(int epoch, bool render){ //parameter gegebenenfalls anpassen
    skip_current_epoch = false;
    reset_agent_positions();
    clone_hof_to_agents();

    if(ACTION_STD_CUTOFF_EPOCH > 1 && epoch <= ACTION_STD_CUTOFF_EPOCH){
        current_action_std = 0.20 - (0.20 - 0.01) * (double)(epoch - 1) / (double)(ACTION_STD_CUTOFF_EPOCH - 1);
    } else {
        current_action_std = 0.01;
    }

    last_epoch_actor_loss = 0.0;
    last_epoch_critic_loss = 0.0;
    last_epoch_rl_updates = 0;
    last_epoch_culled = false;
    last_epoch_prey_culled = false;
    last_epoch_fresh_elites = 0;
    last_epoch_prey_fresh_elites = 0;

    int initial_prey_count = COUNT_AGENTS - HUNTER_COUNT;
    int alive_prey = initial_prey_count;
    int step = 0;
    rl_transition* n_step_buffer = calloc((size_t)COUNT_AGENTS * (size_t)RL_N_STEP, sizeof(rl_transition));
    if(n_step_buffer == NULL) return;
    int n_step_head[MAX_COUNT_AGENTS] = {0};
    int n_step_count[MAX_COUNT_AGENTS] = {0};
    int hunter_catches[MAX_COUNT_AGENTS] = {0};
    double hunter_wall_penalty[MAX_COUNT_AGENTS] = {0.0};
    memset(prey_in_hunter_sight_prev, 0, sizeof(prey_in_hunter_sight_prev));
    memset(hunter_prey_entry_count, 0, sizeof(hunter_prey_entry_count));
    memset(hunter_score, 0, sizeof(hunter_score));

    while(alive_prey > 1 && step < MAX_STEPS_PER_EPOCH && (!render || !skip_current_epoch)){
        process_global_hotkeys();
        if(force_render && !render) break;
        agent previous_agents[MAX_COUNT_AGENTS];
        bool eaten[MAX_COUNT_AGENTS] = {false};
        int eating_hunter[MAX_COUNT_AGENTS];
        double prey_catch_reward[MAX_COUNT_AGENTS] = {0.0};
        bool step_active[MAX_COUNT_AGENTS] = {false};
        double step_input[MAX_COUNT_AGENTS][NN_INPUT];
        double step_mean[MAX_COUNT_AGENTS][NN_OUTPUT];
        double step_action[MAX_COUNT_AGENTS][NN_OUTPUT];
        double step_noise[MAX_COUNT_AGENTS][NN_OUTPUT];
        double hunter_score_before[MAX_COUNT_AGENTS];
        memcpy(previous_agents, agents, sizeof(agent) * COUNT_AGENTS);
        memcpy(hunter_score_before, hunter_score, sizeof(double) * COUNT_AGENTS);
        for(int i = 0; i < COUNT_AGENTS; i++){
            eating_hunter[i] = -1;
            for(int o = 0; o < NN_OUTPUT; o++) step_noise[i][o] = rand_normal() * current_action_std;
        }

        #pragma omp parallel for schedule(static)
        for(int i = 0; i < COUNT_AGENTS; i++){
            if(is_prey(i) && agents[i].tot) continue;
            if(prey_only_mode && is_hunter(i)) continue;

            fill_input_for_agent_from_state(previous_agents, i, step_input[i]);
            for(int m = 0; m < 4; m++) step_input[i][NN_INPUT - 4 + m] = agents[i].memory_state[m];
            forward_brain(agents[i].brain, step_input[i], step_mean[i]);
            for(int o = 0; o < NN_OUTPUT; o++) step_action[i][o] = clamp(step_mean[i][o] + step_noise[i][o], -1.0, 1.0);
            step_active[i] = true;
            for(int m = 0; m < 4; m++) agents[i].memory_state[m] = clamp(step_action[i][3 + m], -1.0, 1.0);

            double angle = atan2(step_action[i][1], step_action[i][0]);
            agents[i].normed_direction[0] = cos(angle);
            agents[i].normed_direction[1] = sin(angle);
            agents[i].speed = ((step_action[i][2] + 1.0) * 0.5) * max_speed_for_agent(i);

            agents[i].pos[0] += agents[i].normed_direction[0] * agents[i].speed * DT;
            agents[i].pos[1] += agents[i].normed_direction[1] * agents[i].speed * DT;
            agents[i].pos[0] = clamp(agents[i].pos[0], BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
            agents[i].pos[1] = clamp(agents[i].pos[1], BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
        }

        if(prey_only_mode && mouse_left_held && controlled_prey_index >= HUNTER_COUNT && !agents[controlled_prey_index].tot){
            double wx = ((double)(mouse_screen_x - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
            double wy = ((double)(mouse_screen_y - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
            agents[controlled_prey_index].pos[0] = clamp(wx, BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
            agents[controlled_prey_index].pos[1] = clamp(wy, BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
        }

        if(prey_only_mode && mouse_right_held){
            double wx = ((double)(mouse_screen_x - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
            double wy = ((double)(mouse_screen_y - WINDOW_PADDING) / (double)ARENA_SIZE) * BORDER_LENGTH;
            for(int h = 0; h < HUNTER_COUNT; h++){
                agents[h].pos[0] = clamp(wx, BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
                agents[h].pos[1] = clamp(wy, BODY_RADIUS, BORDER_LENGTH - BODY_RADIUS);
            }
        }

        if(!prey_only_mode){
            for(int h = 0; h < HUNTER_COUNT; h++){
                for(int p = HUNTER_COUNT; p < COUNT_AGENTS; p++){
                    if(agents[p].tot) continue;
                    bool in_sight = distance_agents(h, p) <= SIGHT_RADIUS;
                    if(in_sight && !prey_in_hunter_sight_prev[h][p]){
                        hunter_prey_entry_count[h][p]++;
                    }
                    prey_in_hunter_sight_prev[h][p] = in_sight;
                }
            }
        }

        if(!prey_only_mode || mouse_right_held){
        #pragma omp parallel for schedule(static)
        for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
            if(agents[i].tot) continue;
            double best_distance = EAT_TOLERANCE;
            for(int h = 0; h < HUNTER_COUNT; h++){
                double d = distance_agents(h, i);
                if(d <= best_distance){
                    eaten[i] = true;
                    eating_hunter[i] = h;
                    best_distance = d;
                }
            }
        }

        for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
            if(eaten[i] && !agents[i].tot){
                agents[i].tot = true;
                agents[i].score = (double)step * DT;
                if(eating_hunter[i] >= 0){
                    int h = eating_hunter[i];
                    hunter_catches[h]++;
                    // Regel 1: Seltenheitsbonus (alive_prey noch vor Dekrement)
                    hunter_score[h] += (1.0 / (double)alive_prey) * (double)initial_prey_count;
                    // Regel 2: Bonus für Sichtkontakte anderer Jäger mit dieser Beute
                    for(int j = 0; j < HUNTER_COUNT; j++){
                        if(j != h) hunter_score[h] += (double)hunter_prey_entry_count[j][i];
                    }
                    // Regel 3: Erstkontakt-Direktfang-Bonus
                    if(hunter_prey_entry_count[h][i] == 1){
                        hunter_score[h] += (double)initial_prey_count;
                    }
                }
                // Prey-Penalties (umgekehrtes Schema)
                double penalty = 0.0;
                // Regel 1: -alive_prey (früh gefangen = viele übrig = große Strafe)
                penalty -= (double)alive_prey;
                // Regel 2: +Gesamtsichtkontakte aller Jäger (viele Sichter = kleinere Strafe)
                for(int j = 0; j < HUNTER_COUNT; j++){
                    penalty += (double)hunter_prey_entry_count[j][i];
                }
                // Regel 3: -initial_prey_count wenn Fänger direkt beim ersten Sichtkontakt fing
                if(eating_hunter[i] >= 0 && hunter_prey_entry_count[eating_hunter[i]][i] == 1){
                    penalty -= (double)initial_prey_count;
                }
                prey_catch_reward[i] = penalty;
                agents[i].score = penalty;
                alive_prey--;
            }
        }

        for(int h = 0; h < HUNTER_COUNT; h++){
            double hunter_left = agents[h].pos[0];
            double hunter_right = BORDER_LENGTH - agents[h].pos[0];
            double hunter_bottom = agents[h].pos[1];
            double hunter_top = BORDER_LENGTH - agents[h].pos[1];
            double hunter_wall_dist = hunter_left;
            if(hunter_right < hunter_wall_dist) hunter_wall_dist = hunter_right;
            if(hunter_bottom < hunter_wall_dist) hunter_wall_dist = hunter_bottom;
            if(hunter_top < hunter_wall_dist) hunter_wall_dist = hunter_top;
            if(hunter_wall_dist <= BODY_RADIUS){
                hunter_wall_penalty[h] += DT*5.0;
            }
        }
        } // end if(!prey_only_mode)

        for(int i = 0; i < COUNT_AGENTS; i++){
            if(!step_active[i]) continue;
            double reward = is_hunter(i) ? -0.001 : 0.001;
            bool terminal = false;
            if(is_hunter(i)){
                if(!prey_only_mode){
                    reward += hunter_score[i] - hunter_score_before[i];
                }
            } else {
                if(agents[i].tot){
                    reward = prey_catch_reward[i];
                    terminal = true;
                }
            }
            if(alive_prey <= 1) terminal = true;
            double next_input[NN_INPUT];
            fill_input_for_agent_from_state(agents, i, next_input);
            for(int m = 0; m < 4; m++) next_input[NN_INPUT - 4 + m] = agents[i].memory_state[m];
            if(n_step_count[i] == RL_N_STEP){
                train_n_step_transition(i, &n_step_buffer[(size_t)i * (size_t)RL_N_STEP], n_step_head[i], RL_N_STEP);
                n_step_count[i]--;
            }
            rl_transition* transition = &n_step_buffer[(size_t)i * (size_t)RL_N_STEP + (size_t)n_step_head[i]];
            transition->active = true;
            transition->terminal = terminal;
            transition->reward = reward;
            memcpy(transition->input, step_input[i], sizeof(double) * NN_INPUT);
            memcpy(transition->mean, step_mean[i], sizeof(double) * NN_OUTPUT);
            memcpy(transition->action, step_action[i], sizeof(double) * NN_OUTPUT);
            memcpy(transition->next_input, next_input, sizeof(double) * NN_INPUT);
            n_step_head[i] = (n_step_head[i] + 1) % RL_N_STEP;
            n_step_count[i]++;
            if(terminal){
                while(n_step_count[i] > 0){
                    int oldest = (n_step_head[i] - n_step_count[i] + RL_N_STEP) % RL_N_STEP;
                    train_n_step_transition(i, &n_step_buffer[(size_t)i * (size_t)RL_N_STEP], oldest, n_step_count[i]);
                    n_step_count[i]--;
                }
            }
        }

        if(render){
            render_agents(epoch, step);
        }

        step++;
    }

    for(int i = 0; i < COUNT_AGENTS; i++){
        while(n_step_count[i] > 0){
            int oldest = (n_step_head[i] - n_step_count[i] + RL_N_STEP) % RL_N_STEP;
            train_n_step_transition(i, &n_step_buffer[(size_t)i * (size_t)RL_N_STEP], oldest, n_step_count[i]);
            n_step_count[i]--;
        }
    }
    free(n_step_buffer);

    double time = (double)step * DT;
    if(time <= 0.0) time = DT;
    for(int i = HUNTER_COUNT; i < COUNT_AGENTS; i++){
        if(!agents[i].tot) agents[i].score = time;
    }
    int best_hunter_index = 0;
    double current_agents_per_time = hunter_score[0];
    for(int h = 1; h < HUNTER_COUNT; h++){
        if(hunter_score[h] > current_agents_per_time){
            current_agents_per_time = hunter_score[h];
            best_hunter_index = h;
        }
    }
    capt = current_agents_per_time;
    if(capt_history_count < MAX_EPOCH_HISTORY){
        capt_history[capt_history_count++] = capt;
    }else{
        memmove(capt_history, capt_history + 1, sizeof(double) * (MAX_EPOCH_HISTORY - 1));
        memmove(hof_avg_history, hof_avg_history + 1, sizeof(double) * (MAX_EPOCH_HISTORY - 1));
        memmove(prey_hof_avg_history, prey_hof_avg_history + 1, sizeof(double) * (MAX_EPOCH_HISTORY - 1));
        capt_history[MAX_EPOCH_HISTORY - 1] = capt;
        hof_avg_history[MAX_EPOCH_HISTORY - 1] = last_epoch_hof_avg;
        prey_hof_avg_history[MAX_EPOCH_HISTORY - 1] = last_epoch_prey_hof_avg;
    }
    if(current_agents_per_time > agents_per_time){
        agents_per_time = current_agents_per_time;
        all_time_best_hunter_brain = *agents[best_hunter_index].brain;
        all_time_best_hunter_brain_valid = true;
    }
    if(!prey_only_mode){
        update_hunter_hof_from_rl();
    } else {
        last_epoch_hof_avg = 0.0;
        last_epoch_beat_avg = false;
    }
    update_prey_hof_from_rl();
    if(capt_history_count > 0){
        hof_avg_history[capt_history_count - 1] = last_epoch_hof_avg;
        prey_hof_avg_history[capt_history_count - 1] = last_epoch_prey_hof_avg;
    }
    if(last_epoch_rl_updates > 0){
        last_epoch_actor_loss /= (double)last_epoch_rl_updates;
        last_epoch_critic_loss /= (double)last_epoch_rl_updates;
    }
    if(!prey_hof_graph_scale_ready && capt_history_count >= 10){
        double hunter_peak = 0.0;
        double prey_peak = 0.0;
        for(int i = 0; i < 10; i++){
            if(hof_avg_history[i] > hunter_peak) hunter_peak = hof_avg_history[i];
            if(prey_hof_avg_history[i] > prey_peak) prey_peak = prey_hof_avg_history[i];
        }
        if(prey_peak > 0.000001 && hunter_peak > 0.000001) prey_hof_graph_scale = hunter_peak / prey_peak;
        prey_hof_graph_scale_ready = true;
    }



}




int main(){
    printf("Anzahl Agenten: "); scanf("%d", &COUNT_AGENTS); printf("\n");
    printf("Anzahl Epochen: "); scanf("%d", &EPOCHS); printf("\n");
    printf("Rendern ab Epoche: "); scanf("%d", &render_start_epoch); printf("\n");
    printf("Anzahl Jaeger: "); scanf("%d", &HUNTER_COUNT); printf("\n");
    printf("Max Speed Hunter (Standard 500): "); scanf("%lf", &MAX_SPEED_HUNTER); printf("\n");
    printf("Max Speed Prey: "); scanf("%lf", &MAX_SPEED_PREY); printf("\n");
    { int tmp = 0; printf("Preys als Team (0=nein, 1=ja): "); scanf("%d", &tmp); printf("\n"); preys_are_team = (tmp != 0); }
    { int tmp = NN_HIDDEN; printf("Neuronen pro Hidden Layer (Standard %d, Max %d): ", NN_HIDDEN, NN_MAX_HIDDEN); scanf("%d", &tmp); printf("\n"); NN_HIDDEN_RT = (tmp >= 1 && tmp <= NN_MAX_HIDDEN) ? tmp : NN_HIDDEN; }
    { int tmp = 3; printf("Anzahl Hidden Layer (1-%d, Standard 3): ", NN_MAX_LAYERS); scanf("%d", &tmp); printf("\n"); NN_LAYERS_RT = (tmp >= 1 && tmp <= NN_MAX_LAYERS) ? tmp : 3; }
    { int tmp = 100; printf("N-Step Backpropagation (1-%d, Standard 100): ", MAX_STEPS_PER_EPOCH); scanf("%d", &tmp); printf("\n"); RL_N_STEP = (tmp >= 1 && tmp <= MAX_STEPS_PER_EPOCH) ? tmp : 100; }
    { int tmp = 500; printf("Action-STD Cutoff Epoche (Standard 500): "); scanf("%d", &tmp); printf("\n"); ACTION_STD_CUTOFF_EPOCH = (tmp >= 1) ? tmp : 500; }

    if(COUNT_AGENTS < 2) COUNT_AGENTS = 2;
    if(COUNT_AGENTS > MAX_COUNT_AGENTS) COUNT_AGENTS = MAX_COUNT_AGENTS;
    if(HUNTER_COUNT < 1) HUNTER_COUNT = 1;
    if(HUNTER_COUNT >= COUNT_AGENTS) HUNTER_COUNT = COUNT_AGENTS - 1;
    if(MAX_SPEED_HUNTER <= 0.0) MAX_SPEED_HUNTER = START_MAX_SPEED_HUNTER;
    if(MAX_SPEED_PREY <= 0.0) MAX_SPEED_PREY = START_MAX_SPEED_PREY;

    srand((unsigned)time(NULL));

    for(int i = 0; i < COUNT_AGENTS; i++){
        agents[i].brain = &brains[i];
        randomize_brain(agents[i].brain);
        randomize_brain(&critics[i]);
    }
    for(int i = 0; i < HOF_SIZE; i++){
        randomize_brain(&hunter_hof[i].brain);
        hunter_hof[i].score_sum = 0.0;
        hunter_hof[i].descendant_count = 0;
        hunter_hof[i].origin = 'E';
        randomize_brain(&prey_hof[i].brain);
        prey_hof[i].score_sum = 0.0;
        prey_hof[i].descendant_count = 0;
        prey_hof[i].origin = 'E';
    }

    for(int e = 0; e < EPOCHS; e++){
        process_global_hotkeys();
        bool render = (force_render || (e + 1) >= render_start_epoch) && render_running;
        epoche(e + 1, render);
        char culled_str[64] = "";
        if(last_epoch_culled || last_epoch_prey_culled){
            if(last_epoch_culled && last_epoch_prey_culled){
                snprintf(culled_str, sizeof(culled_str), " - Hunters GEMERZT! Preys GEMERZT!");
            } else if(last_epoch_culled){
                snprintf(culled_str, sizeof(culled_str), " - Hunters GEMERZT!");
            } else {
                snprintf(culled_str, sizeof(culled_str), " - Preys GEMERZT!");
            }
        }
        printf("Epoche %d | Rekord: %.4f | Hunter-AVG: %.4f | Prey-AVG: %.4f | ActorLoss: %.6f | CriticLoss: %.6f | Updates: %d%s\n",
               e + 1, agents_per_time, last_epoch_hof_avg, last_epoch_prey_hof_avg, last_epoch_actor_loss, last_epoch_critic_loss, last_epoch_rl_updates,
               culled_str);
    }


}