#ifndef RENDER_H
#define RENDER_H

#include <stdbool.h>

extern bool render_running;
extern bool skip_current_epoch;
extern bool force_render;
extern bool mouse_left_held;
extern bool mouse_right_held;
extern int mouse_screen_x;
extern int mouse_screen_y;
extern int controlled_prey_index;

void process_global_hotkeys(void);
void render_agents(int epoch, int step);
void render_init_dashboard(void);
void dashboard_record_epoch(int epoch, double seconds, bool rendered);
void render_dashboard(void);

#endif
