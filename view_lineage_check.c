// gcc -O2 -fopenmp view_lineage_check.c Control/App.c Model/Simulation.c Model/Training.c Model/NeuralLogic.c Model/Config.c Model/Persistence.c Model/Population.c Model/Evolution.c Model/EvoCluster.c Model/EvoLineage.c View/View.c View/ViewArena.c View/ViewDashboard.c View/ViewConfig.c View/ViewEvo.c View/ViewBrain.c View/ViewCluster.c View/ViewDistribution.c -o view_lineage_check.exe -lgdi32
#include "View/ViewLineage.c"

int main(void){
    HWND hwnd = CreateWindowW(L"STATIC", L"", WS_OVERLAPPEDWINDOW, 20, 20, 1100, 850,
                              NULL, NULL, GetModuleHandleW(NULL), NULL);
    if(!hwnd){ fprintf(stderr, "Testfenster konnte nicht angelegt werden\n"); return 1; }
    RECT rc, b, p, ob, op;
    GetClientRect(hwnd, &rc);
    block_rect(0, rc.right, rc.bottom, &b);
    plot_rect(&b, &p);
    block_rect(1, rc.right, rc.bottom, &ob);
    plot_rect(&ob, &op);
    POINT pt = {(p.left + p.right) / 2, (p.top + p.bottom) / 2}, screen = pt;
    ClientToScreen(hwnd, &screen);
    lin_xoff[EVO_PREY] = 100; lin_yoff[EVO_PREY] = 70;
    lin_xoff[EVO_HUNTER] = 300; lin_yoff[EVO_HUNTER] = 120;
    int oldcol = lin_colw, oldlane = lin_lane;
    double x = (double)(pt.x - p.left - LIN_PAD + lin_xoff[EVO_PREY]) / oldcol;
    double y = (double)(pt.y - p.top + lin_yoff[EVO_PREY]) / oldlane;
    int otherx = (op.left + op.right) / 2, othery = (op.top + op.bottom) / 2;
    double ox = (double)(otherx - op.left - LIN_PAD + lin_xoff[EVO_HUNTER]) / oldcol;
    double oy = (double)(othery - op.top + lin_yoff[EVO_HUNTER]) / oldlane;
    lineage_proc(hwnd, WM_MOUSEWHEEL, MAKEWPARAM(MK_SHIFT, WHEEL_DELTA), MAKELPARAM(screen.x, screen.y));
    int ok = lin_colw > oldcol && lin_lane > oldlane
        && fabs(x * lin_colw - lin_xoff[EVO_PREY] - (pt.x - p.left - LIN_PAD)) <= 0.51
        && fabs(y * lin_lane - lin_yoff[EVO_PREY] - (pt.y - p.top)) <= 0.51
        && fabs(ox * lin_colw - lin_xoff[EVO_HUNTER] - (otherx - op.left - LIN_PAD)) <= 0.51
        && fabs(oy * lin_lane - lin_yoff[EVO_HUNTER] - (othery - op.top)) <= 0.51;
    int lane = lin_lane, offset = lin_yoff[EVO_PREY];
    lineage_proc(hwnd, WM_MOUSEWHEEL, MAKEWPARAM(0, WHEEL_DELTA), MAKELPARAM(screen.x, screen.y));
    ok = ok && lin_yoff[EVO_PREY] == offset - 3 * lane;
    int col = lin_colw;
    lineage_proc(hwnd, WM_MOUSEWHEEL, MAKEWPARAM(MK_CONTROL, WHEEL_DELTA), MAKELPARAM(screen.x, screen.y));
    ok = ok && lin_colw == col + 4 && lin_lane == lane;
    DestroyWindow(hwnd);
    if(!ok){ fprintf(stderr, "Stammbaum-Zoom oder Scrollen fehlgeschlagen\n"); return 1; }
    puts("Stammbaum-Zoom und Scrollen: OK");
    return 0;
}
