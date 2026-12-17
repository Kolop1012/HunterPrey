// gcc -O2 -fopenmp evo_render_check.c Control/App.c Model/Simulation.c Model/Training.c Model/NeuralLogic.c Model/Config.c Model/Persistence.c Model/Population.c Model/Evolution.c Model/EvoCluster.c View/View.c View/ViewArena.c View/ViewDashboard.c View/ViewConfig.c View/ViewBrain.c View/ViewCluster.c -o evo_render_check.exe -lgdi32
#include "View/ViewEvo.c"

static int close_enough(double a, double b){ return fabs(a - b) < 1e-5; }

static int pixels(void){
    int n = 0;
    for(int k = 0; k < ARENA_SIZE * ARENA_SIZE; k++) if(rs_pix[k]) n++;
    return n;
}

static int check_small_pixels(void){
    rs_agent a = {0};
    a.x = a.y = 40.5f;
    a.fill = 1;
    a.r = 0.1f;
    rs_draw_agent(&a, 0, ARENA_SIZE);
    if(pixels() != 1) return 0;
    memset(rs_pix, 0, sizeof(*rs_pix) * ARENA_SIZE * ARENA_SIZE);
    a.r = 0.8f;
    rs_draw_agent(&a, 0, ARENA_SIZE);
    if(pixels() != 1) return 0;
    memset(rs_pix, 0, sizeof(*rs_pix) * ARENA_SIZE * ARENA_SIZE);
    a.r = 1.2f;
    rs_draw_agent(&a, 0, ARENA_SIZE);
    if(pixels() != 5) return 0;
    memset(rs_pix, 0, sizeof(*rs_pix) * ARENA_SIZE * ARENA_SIZE);
    a.x = -0.1f; a.y = 40.5f; a.r = 0.2f;
    rs_draw_agent(&a, 0, ARENA_SIZE);
    if(pixels() != 1 || rs_pix[40 * ARENA_SIZE] != 1) return 0;
    memset(rs_pix, 0, sizeof(*rs_pix) * ARENA_SIZE * ARENA_SIZE);
    a.x = -0.3f;
    rs_draw_agent(&a, 0, ARENA_SIZE);
    return pixels() == 0;
}

static int check_strips(void){
    size_t bytes = sizeof(*rs_pix) * ARENA_SIZE * ARENA_SIZE;
    uint32_t* whole = malloc(bytes);
    if(!whole) return 0;
    rs_agent a = {0};
    const int h = ARENA_SIZE / RS_STRIPS;
    a.x = 40.0f; a.y = (float)h; a.r = 0.1f; a.fill = 1;
    memset(rs_pix, 0, bytes);
    rs_draw_agent(&a, 0, ARENA_SIZE);
    memcpy(whole, rs_pix, bytes);
    memset(rs_pix, 0, bytes);
    rs_draw_agent(&a, 0, h);
    rs_draw_agent(&a, h, 2 * h);
    int ok = memcmp(whole, rs_pix, bytes) == 0 && pixels() == 1;
    a.r = 3.2f; a.corners = 5; a.line = 2;
    memset(rs_pix, 0, bytes);
    rs_draw_agent(&a, 0, ARENA_SIZE);
    memcpy(whole, rs_pix, bytes);
    memset(rs_pix, 0, bytes);
    rs_draw_agent(&a, 0, h);
    rs_draw_agent(&a, h, 2 * h);
    ok = ok && memcmp(whole, rs_pix, bytes) == 0 && pixels() > 1;
    free(whole);
    return ok;
}

static int check_scale(void){
    evo_world* w = calloc(1, sizeof(*w));
    if(!w) return 0;
    evo_agent agents[2] = {0};
    w->agents = agents; w->count = 2;
    w->cfg.border_length = w->eff.border_length = 1000.0;
    w->eff.body_radius = 1.0; w->eff.evo_capacity = 10.0;
    for(int i = 0; i < 2; i++){
        agents[i].alive = true;
        agents[i].species = i == 0 ? EVO_PREY : EVO_HUNTER;
        agents[i].g.size = i == 0 ? 1.0 : 4.0;
        agents[i].g.look[0] = agents[i].g.look[2] = 0.5;
        agents[i].pos[0] = agents[i].pos[1] = i == 0 ? 450.0 : 550.0;
    }
    view_world = 1000.0; view_cx = view_cy = 500.0; view_zoom = 1.0;
    rs_agents(w);
    int ok = close_enough(rs_ag[0].r, 1.1 * view_scale()) && close_enough(rs_ag[1].r, 2.2 * view_scale());
    view_zoom = 4.0;
    rs_agents(w);
    ok = ok && close_enough(rs_ag[0].r, 1.1 * view_scale()) && close_enough(rs_ag[1].r, 2.2 * view_scale());
    w->cfg.evo_quadrants = true;
    rs_agents(w);
    ok = ok && close_enough(rs_ag[0].r, 1.1 * view_scale()) && close_enough(rs_ag[1].r, 2.2 * view_scale());
    agents[0].pos[0] = view_x0() - 1.05; agents[0].pos[1] = 500.0;
    rs_agents(w);
    ok = ok && rs_ag[0].r > 0.0f;
    agents[0].pos[0] = view_x0() - 1.11;
    rs_agents(w);
    ok = ok && rs_ag[0].r < 0.0f;
    w->is_composite = true;
    for(int q = 0; q < 4; q++){
        w->quarter_worlds[q] = calloc(1, sizeof(*w));
        if(!w->quarter_worlds[q]) ok = 0;
        else {
            w->quarter_worlds[q]->eff.body_radius = q == 3 ? 3.0 : 1.0;
            w->quarter_worlds[q]->eff.evo_capacity = 10.0;
        }
    }
    if(ok){
        agents[0].pos[0] = agents[0].pos[1] = 450.0;
        rs_agents(w);
        ok = close_enough(rs_ag[0].r, 1.1 * view_scale()) && close_enough(rs_ag[1].r, 6.6 * view_scale());
    }
    for(int q = 0; q < 4; q++) free(w->quarter_worlds[q]);
    free(w);
    return ok;
}

int main(void){
    rs_pix = calloc((size_t)ARENA_SIZE * ARENA_SIZE, sizeof(*rs_pix));
    if(!rs_pix) return 1;
    if(!check_small_pixels()){ fprintf(stderr, "Kleine Koerper fehlgeschlagen\n"); return 1; }
    if(!check_strips()){ fprintf(stderr, "Streifen fehlgeschlagen\n"); return 1; }
    if(!check_scale()){ fprintf(stderr, "Koerper-Massstab fehlgeschlagen\n"); return 1; }
    free(rs_pix); free(rs_ag); free(rs_bucket);
    puts("Agenten-Massstab, Pixel und Zoom: OK");
    return 0;
}
