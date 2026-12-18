#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include "../Model/Config.h"
#include "View.h"

HFONT font_small = NULL;
HFONT font_text = NULL;
HFONT font_bold = NULL;
HFONT font_value = NULL;
HFONT font_title = NULL;

double now_seconds(void){
    LARGE_INTEGER frequency, counter;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)frequency.QuadPart;
}

HFONT make_font(int pixels, int weight){
    return CreateFontW(-pixels, 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                       CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
}

void init_fonts(void){
    if(font_text != NULL) return;
    font_small = make_font(12, FW_NORMAL);
    font_text = make_font(13, FW_NORMAL);
    font_bold = make_font(14, FW_SEMIBOLD);
    font_value = make_font(21, FW_SEMIBOLD);
    font_title = make_font(20, FW_SEMIBOLD);
}

int text_width(HDC hdc, HFONT font, const wchar_t* text){
    SIZE size = {0, 0};
    HGDIOBJ old_font = SelectObject(hdc, font);
    GetTextExtentPoint32W(hdc, text, (int)wcslen(text), &size);
    SelectObject(hdc, old_font);
    return size.cx;
}

void put_text(HDC hdc, int x, int y, HFONT font, COLORREF color, text_align align, const wchar_t* text){
    HGDIOBJ old_font = SelectObject(hdc, font);
    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, color);
    SetTextAlign(hdc, TA_TOP | (align == ALIGN_CENTER ? TA_CENTER : (align == ALIGN_RIGHT ? TA_RIGHT : TA_LEFT)));
    TextOutW(hdc, x, y, text, (int)wcslen(text));
    SelectObject(hdc, old_font);
}

void fill_round_rect(HDC hdc, int left, int top, int right, int bottom, int radius, COLORREF fill, COLORREF border){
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

void draw_line(HDC hdc, int x1, int y1, int x2, int y2, COLORREF color){
    HPEN pen = CreatePen(PS_SOLID, 1, color);
    HGDIOBJ old_pen = SelectObject(hdc, pen);
    MoveToEx(hdc, x1, y1, NULL);
    LineTo(hdc, x2, y2);
    SelectObject(hdc, old_pen);
    DeleteObject(pen);
}

void arena_resize_fit(arena_resize* r, int width, int height, int panel_width){
    int max_width = width - WINDOW_PADDING - panel_width;
    int max_height = height - WINDOW_PADDING - 12;
    int limit = max_width < max_height ? max_width : max_height;
    if(limit > ARENA_RENDER_MAX) limit = ARENA_RENDER_MAX;
    if(limit < 1) limit = 1;
    int minimum = limit < 180 ? limit : 180;
    r->size = r->preferred < minimum ? minimum : r->preferred;
    if(r->size > limit) r->size = limit;
}

bool arena_resize_hit(const arena_resize* r, int x, int y){
    int corner = WINDOW_PADDING + r->size;
    return x >= corner - 18 && x <= corner + 8 && y >= corner - 18 && y <= corner + 8;
}

bool arena_resize_begin(arena_resize* r, int x, int y){
    if(!arena_resize_hit(r, x, y)) return false;
    r->dragging = true;
    r->drag_size = r->size;
    r->drag_x = x;
    r->drag_y = y;
    return true;
}

void arena_resize_move(arena_resize* r, int x, int y, int width, int height, int panel_width){
    int dx = x - r->drag_x, dy = y - r->drag_y;
    int delta = abs(dx) >= abs(dy) ? dx : dy;
    r->preferred = r->drag_size + delta;
    arena_resize_fit(r, width, height, panel_width);
    r->preferred = r->size;
}

void arena_resize_draw(HDC dc, const arena_resize* r){
    int c = WINDOW_PADDING + r->size;
    RECT box = {c - 18, c - 18, c + 1, c + 1};
    HBRUSH bg = CreateSolidBrush(RGB(245, 245, 245));
    FillRect(dc, &box, bg);
    DeleteObject(bg);
    draw_line(dc, c - 14, c - 3, c - 3, c - 14, RGB(40, 40, 40));
    draw_line(dc, c - 9, c - 3, c - 3, c - 9, RGB(40, 40, 40));
    draw_line(dc, c - 4, c - 3, c - 3, c - 4, RGB(40, 40, 40));
    put_text(dc, c - 22, c - 20, font_small, RGB(30, 30, 30), ALIGN_RIGHT, L"Groesse ziehen");
}

void arena_resize_min_track(HWND hwnd, MINMAXINFO* info, int panel_width){
    RECT r = {0, 0, WINDOW_PADDING + 180 + panel_width, 320};
    AdjustWindowRectEx(&r, (DWORD)GetWindowLongPtrW(hwnd, GWL_STYLE), FALSE,
                       (DWORD)GetWindowLongPtrW(hwnd, GWL_EXSTYLE));
    info->ptMinTrackSize.x = r.right - r.left;
    info->ptMinTrackSize.y = r.bottom - r.top;
}

COLORREF blend_color(COLORREF a, COLORREF b, double amount){
    return RGB((int)(GetRValue(a) * amount + GetRValue(b) * (1.0 - amount)),
               (int)(GetGValue(a) * amount + GetGValue(b) * (1.0 - amount)),
               (int)(GetBValue(a) * amount + GetBValue(b) * (1.0 - amount)));
}

void format_value(wchar_t* buffer, size_t size, double value){
    double magnitude = fabs(value);
    if(!isfinite(value)) swprintf(buffer, size, L"\u2013");
    else if(magnitude >= 1e6) swprintf(buffer, size, L"%.2fM", value / 1e6);
    else if(value == floor(value) || magnitude >= 1000.0) swprintf(buffer, size, L"%.0f", value);
    else if(magnitude >= 100.0) swprintf(buffer, size, L"%.1f", value);
    else if(magnitude >= 1.0) swprintf(buffer, size, L"%.3f", value);
    else swprintf(buffer, size, L"%.4f", value);
}

void format_tick(wchar_t* buffer, size_t size, double value, double step){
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

double nice_number(double value){
    double magnitude = pow(10.0, floor(log10(value)));
    double fraction = value / magnitude;
    if(fraction <= 1.0 + 1e-9) return magnitude;
    if(fraction <= 2.0 + 1e-9) return 2.0 * magnitude;
    if(fraction <= 5.0 + 1e-9) return 5.0 * magnitude;
    return 10.0 * magnitude;
}

axis_scale make_axis(double lo, double hi, int fixed_ticks){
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

bool register_window_class(const wchar_t* class_name, WNDPROC proc){
    WNDCLASSW wc = {0};
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = proc;
    wc.hInstance = GetModuleHandleW(NULL);
    wc.lpszClassName = class_name;
    wc.hCursor = LoadCursorW(NULL, (LPCWSTR)IDC_ARROW);
    return RegisterClassW(&wc) != 0 || GetLastError() == ERROR_CLASS_ALREADY_EXISTS;
}

void process_window_messages(void){
    MSG msg;
    while(PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)){
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

void view_pump_events(void){
    static ULONGLONG last_pump = 0;
    ULONGLONG now = GetTickCount64();
    if(now - last_pump < 15) return;
    last_pump = now;
    process_window_messages();
    view_dashboard_tick();
}
