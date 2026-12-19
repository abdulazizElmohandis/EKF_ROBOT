# GNSS availability flag, published by sensor_noise once per GPS output tick
# (i.e. at the configured noisy GPS rate), whether or not a fix was emitted.
Header header
bool outage_active    # true while inside a configured outage window
int32 window_index    # index of the active window in the config, -1 if none
float64 t_rel         # [s] time since experiment start (NaN before the start)
