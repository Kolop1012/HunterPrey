#include <stdio.h>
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
