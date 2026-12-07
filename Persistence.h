#ifndef PERSISTENCE_H
#define PERSISTENCE_H

#include <stdbool.h>

void persistence_select_start(void);
void persistence_begin_session(unsigned seed);
void persistence_log_epoch(int epoch, double seconds, bool rendered);
bool persistence_save_checkpoint(int epoch);
void persistence_end_session(int last_epoch);

#endif
