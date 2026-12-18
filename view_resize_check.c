// gcc -O2 -fopenmp view_resize_check.c Control/App.c Model/Simulation.c Model/Training.c Model/NeuralLogic.c Model/Config.c Model/Persistence.c Model/Population.c Model/Evolution.c Model/EvoCluster.c View/View.c View/ViewDashboard.c View/ViewConfig.c View/ViewBrain.c View/ViewCluster.c -o view_resize_check.exe -lgdi32
#include "View/ViewArena.c"
#include "View/ViewEvo.c"

#define CHECK(expr) do { if(!(expr)){ fprintf(stderr, "Fehler Zeile %d: %s\n", __LINE__, #expr); return 0; } } while(0)

static HWND test_window(const wchar_t* name, WNDPROC proc, int width, int height){
    if(!register_window_class(name, proc)) return NULL;
    RECT r = {0, 0, width, height};
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    return CreateWindowExW(0, name, L"Resize check", WS_OVERLAPPEDWINDOW,
                           0, 0, r.right - r.left, r.bottom - r.top, NULL, NULL, GetModuleHandleW(NULL), NULL);
}

static int check_rl(void){
    HWND h = test_window(L"ResizeCheckRL", arena_proc, 1700, 950);
    CHECK(h);
    arena* a = calloc(1, sizeof(*a));
    CHECK(a);
    a->cfg.border_length = 1000.0;
    a->count_agents = a->hunter_slots = 1;
    a->agents[0].pos[0] = 250.0;
    a->agents[0].pos[1] = 500.0;
    a->hill_count = 1;
    a->hill_pos[0][0] = a->hill_pos[0][1] = 500.0;
    a->hill_sigma[0] = 200.0;
    a->hill_amp[0] = 1.0;
    app.a = a;
    render_window = h;
    app.selected_agent = -1;
    init_fonts();
    draw_arena(a, 1, 1);
    CHECK(arena_view.size == ARENA_SIZE);
    BITMAP bm;
    CHECK(GetObjectW(terrain_bitmap, sizeof(bm), &bm) && bm.bmWidth == ARENA_SIZE && bm.bmHeight == ARENA_SIZE);
    int c = WINDOW_PADDING + arena_view.size;
    SendMessageW(h, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(c - 4, c - 4));
    CHECK(arena_view.dragging);
    SendMessageW(h, WM_MOUSEMOVE, MK_LBUTTON, MAKELPARAM(c - 104, c - 104));
    SendMessageW(h, WM_LBUTTONUP, 0, MAKELPARAM(c - 104, c - 104));
    CHECK(arena_view.size == 700 && !arena_view.dragging);
    CHECK(world_to_screen(a, 250.0) == WINDOW_PADDING + 175);
    SendMessageW(h, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(WINDOW_PADDING + 175, WINDOW_PADDING + 350));
    CHECK(app.selected_agent == 0);
    CHECK(SLIDER_X0 == WINDOW_PADDING + 700 + 50);
    app.selected_agent = -1;
    draw_arena(a, 1, 1);
    CHECK(GetObjectW(terrain_bitmap, sizeof(bm), &bm) && bm.bmWidth == 700 && bm.bmHeight == 700);
    SetWindowPos(h, NULL, 0, 0, 1100, 700, SWP_NOMOVE | SWP_NOZORDER);
    CHECK(arena_view.size < 700 && arena_view.size > 0);
    SetWindowPos(h, NULL, 0, 0, 1800, 1000, SWP_NOMOVE | SWP_NOZORDER);
    CHECK(arena_view.size == 700);
    c = WINDOW_PADDING + arena_view.size;
    SendMessageW(h, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(c - 4, c - 4));
    SendMessageW(h, WM_MOUSEMOVE, MK_LBUTTON, MAKELPARAM(c - 1000, c - 1000));
    CHECK(arena_view.size == 180);
    SendMessageW(h, WM_MOUSEMOVE, MK_LBUTTON, MAKELPARAM(c + 1000, c + 1000));
    RECT r;
    GetClientRect(h, &r);
    CHECK(arena_view.size <= r.bottom - WINDOW_PADDING - 12);
    CHECK(arena_view.size <= r.right - WINDOW_PADDING - ARENA_PANEL_WIDTH);
    SendMessageW(h, WM_LBUTTONUP, 0, MAKELPARAM(c + 1000, c + 1000));
    SetWindowPos(h, NULL, 0, 0, 2600, 1500, SWP_NOMOVE | SWP_NOZORDER);
    c = WINDOW_PADDING + arena_view.size;
    SendMessageW(h, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(c - 4, c - 4));
    int delta = 1201 - arena_view.size;
    SendMessageW(h, WM_MOUSEMOVE, MK_LBUTTON, MAKELPARAM(c - 4 + delta, c - 4 + delta));
    SendMessageW(h, WM_LBUTTONUP, 0, MAKELPARAM(c - 4 + delta, c - 4 + delta));
    CHECK(arena_view.size == 1201);
    draw_arena(a, 1, 1);
    CHECK(GetObjectW(terrain_bitmap, sizeof(bm), &bm) && bm.bmWidth == 1201 && bm.bmHeight == 1201);
    CHECK(world_to_screen(a, 500.0) == WINDOW_PADDING + 600);
    arena_resize limit = ARENA_RESIZE_INIT;
    limit.preferred = ARENA_RENDER_MAX + 1000;
    arena_resize_fit(&limit, 10000, 10000, ARENA_PANEL_WIDTH);
    CHECK(limit.size == ARENA_RENDER_MAX);
    app.a = NULL;
    render_window = NULL;
    free(a);
    DestroyWindow(h);
    return 1;
}

static int check_evo(void){
    HWND h = test_window(L"ResizeCheckEvo", evo_proc, 1800, 950);
    CHECK(h);
    view_world = 1000.0;
    view_cx = view_cy = 500.0;
    view_zoom = 1.0;
    CHECK(evo_arena.size == ARENA_SIZE);
    int c = WINDOW_PADDING + evo_arena.size;
    SendMessageW(h, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(c - 4, c - 4));
    CHECK(evo_arena.dragging && !view_press);
    SendMessageW(h, WM_MOUSEMOVE, MK_LBUTTON, MAKELPARAM(c - 204, c - 204));
    SendMessageW(h, WM_LBUTTONUP, 0, MAKELPARAM(c - 204, c - 204));
    CHECK(evo_arena.size == 600 && !evo_arena.dragging);
    CHECK(fabs(view_scale() - 0.6) < 1e-8);
    CHECK(EVO_PANEL_X == WINDOW_PADDING + 600 + 40);
    CHECK(in_arena(WINDOW_PADDING + 599, WINDOW_PADDING + 599));
    CHECK(!in_arena(WINDOW_PADDING + 600, WINDOW_PADDING + 599));
    POINT p = {WINDOW_PADDING + 150, WINDOW_PADDING + 240};
    double wx = view_x0() + (p.x - WINDOW_PADDING) / view_scale();
    double wy = view_y0() + (p.y - WINDOW_PADDING) / view_scale();
    POINT screen = p;
    ClientToScreen(h, &screen);
    SendMessageW(h, WM_MOUSEWHEEL, MAKEWPARAM(0, WHEEL_DELTA), MAKELPARAM(screen.x, screen.y));
    CHECK(fabs(wx - (view_x0() + (p.x - WINDOW_PADDING) / view_scale())) < 1e-8);
    CHECK(fabs(wy - (view_y0() + (p.y - WINDOW_PADDING) / view_scale())) < 1e-8);
    double old_cx = view_cx;
    SendMessageW(h, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(p.x, p.y));
    SendMessageW(h, WM_MOUSEMOVE, MK_LBUTTON, MAKELPARAM(p.x + 30, p.y));
    SendMessageW(h, WM_LBUTTONUP, 0, MAKELPARAM(p.x + 30, p.y));
    CHECK(fabs(view_cx - (old_cx - 30.0 / view_scale())) < 1e-8);
    evo_panel_bottom = 1600;
    POINT panel = {EVO_PANEL_X + 40, 100};
    ClientToScreen(h, &panel);
    SendMessageW(h, WM_MOUSEWHEEL, MAKEWPARAM(0, -WHEEL_DELTA), MAKELPARAM(panel.x, panel.y));
    CHECK(evo_panel_scroll == 60);
    CHECK(evo_slider_hit(EVO_SLIDER_X0, EVO_SLIDER_Y - evo_panel_scroll));
    CHECK(view_zoom == 1.25);
    evo_panel_scroll = 0;
    sim_config cfg;
    cfg_defaults(&cfg);
    cfg.evo_mode = true;
    cfg.evo_grid = 8;
    cfg.evo_start_hunters = cfg.evo_start_prey = 1;
    cfg.evo_min_hunters = cfg.evo_min_prey = 0;
    cfg.evo_max_agents = 20;
    cfg.border_length = 1000.0;
    evo_world* w = evo_create(&cfg, 42);
    CHECK(w && w->count > 0);
    int agent = -1;
    for(int i = 0; i < w->count; i++){
        if(w->agents[i].alive && agent < 0) agent = i;
        w->agents[i].pos[0] = w->agents[i].pos[1] = 0.0;
    }
    CHECK(agent >= 0);
    w->agents[agent].pos[0] = view_cx;
    w->agents[agent].pos[1] = view_cy;
    CHECK(evo_pick(w, WINDOW_PADDING + evo_arena.size / 2, WINDOW_PADDING + evo_arena.size / 2) == agent);
    evo_window = h;
    draw_world(w, 1);
    CHECK(evo_panel_bottom > 0);
    BITMAP bm;
    CHECK(rs_size == 600 && GetObjectW(rs_bmp, sizeof(bm), &bm) && bm.bmWidth == 600 && bm.bmHeight == 600);
    SetWindowPos(h, NULL, 0, 0, 2600, 1500, SWP_NOMOVE | SWP_NOZORDER);
    c = WINDOW_PADDING + evo_arena.size;
    SendMessageW(h, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(c - 4, c - 4));
    SendMessageW(h, WM_MOUSEMOVE, MK_LBUTTON, MAKELPARAM(c - 4 + 601, c - 4 + 601));
    SendMessageW(h, WM_LBUTTONUP, 0, MAKELPARAM(c - 4 + 601, c - 4 + 601));
    CHECK(evo_arena.size == 1201);
    draw_world(w, 1);
    CHECK(rs_size == 1201 && GetObjectW(rs_bmp, sizeof(bm), &bm) && bm.bmWidth == 1201 && bm.bmHeight == 1201);
    view_zoom = 1.0;
    view_cx = view_cy = 500.0;
    for(int k = 0; k < w->grid * w->grid; k++){
        w->grass[k] = k % w->grid;
        w->fertility[k] = 0.5;
    }
    GdiFlush();
    CHECK(rs_grass(w));
    CHECK(rs_pix[(size_t)100 * rs_size + 148] == rs_pix[(size_t)100 * rs_size + 149]);
    CHECK(rs_pix[(size_t)100 * rs_size + 149] != rs_pix[(size_t)100 * rs_size + 150]);
    CHECK(rs_pix[(size_t)100 * rs_size + 150] == rs_pix[(size_t)100 * rs_size + 151]);
    uint32_t neighbour = rs_pix[(size_t)100 * rs_size + 601];
    rs_agent dot = {0};
    dot.x = 600.5f; dot.y = 100.5f; dot.r = 0.1f; dot.fill = 1;
    rs_draw_agent(&dot, 0, rs_size);
    CHECK(rs_pix[(size_t)100 * rs_size + 600] == 1 && rs_pix[(size_t)100 * rs_size + 601] == neighbour);
    w->agents[agent].pos[0] = view_x0() + 600.5 / view_scale();
    w->agents[agent].pos[1] = view_y0() + 1200.5 / view_scale();
    GdiFlush();
    CHECK(rs_grass(w));
    uint32_t background = rs_pix[(size_t)1200 * rs_size + 600];
    rs_agents(w);
    CHECK(rs_pix[(size_t)1200 * rs_size + 600] != background);
    CHECK(evo_pick(w, WINDOW_PADDING + 600, WINDOW_PADDING + 1200) == agent);
    HDC dc = GetDC(h);
    CHECK(dc);
    DWORD gdi_before = GetGuiResources(GetCurrentProcess(), GR_GDIOBJECTS);
    for(int i = 0; i < 8; i++){
        evo_arena.size = i % 2 ? 1201 : 601;
        CHECK(rs_ensure(dc) && rs_size == evo_arena.size);
    }
    GdiFlush();
    CHECK(GetGuiResources(GetCurrentProcess(), GR_GDIOBJECTS) <= gdi_before);
    ReleaseDC(h, dc);
    SetWindowPos(h, NULL, 0, 0, 1800, 500, SWP_NOMOVE | SWP_NOZORDER);
    draw_world(w, 1);
    CHECK(evo_panel_scroll_max(h) > 0);
    panel.x = EVO_PANEL_X + 40; panel.y = 100;
    ClientToScreen(h, &panel);
    SendMessageW(h, WM_MOUSEWHEEL, MAKEWPARAM(0, -WHEEL_DELTA), MAKELPARAM(panel.x, panel.y));
    CHECK(evo_panel_scroll > 0);
    draw_world(w, 1);
    evo_destroy(w);
    evo_window = NULL;
    c = WINDOW_PADDING + evo_arena.size;
    SendMessageW(h, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(c - 4, c - 4));
    SendMessageW(h, WM_CAPTURECHANGED, 0, 0);
    CHECK(!evo_arena.dragging);
    DestroyWindow(h);
    return 1;
}

int main(void){
    if(!check_rl() || !check_evo()) return 1;
    puts("Arena-Groesse, Auswahl, Zoom, Verschieben und Fenstergrenzen: OK");
    return 0;
}
