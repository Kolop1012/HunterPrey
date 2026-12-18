#ifndef MOVEMENT_H
#define MOVEMENT_H

#include <math.h>

static inline double energy_fraction(double energy, double capacity){
    if(!(capacity > 0.0) || !(energy > 0.0)) return 0.0;
    return energy >= capacity ? 1.0 : energy / capacity;
}

static inline void limit_velocity(double vel[2], double maximum){
    double v2 = vel[0] * vel[0] + vel[1] * vel[1];
    if(v2 > maximum * maximum){
        double scale = maximum / sqrt(v2);
        vel[0] *= scale;
        vel[1] *= scale;
    }
}

#endif
