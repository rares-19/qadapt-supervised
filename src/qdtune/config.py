"""All constants of the project in one place.

Physical parameter ranges follow Table 2 (QArray simulator) and Table 3 (gym
environment) of De Nicolo et al., "Action-Factored Multi-Agent Reinforcement
Learning for Scalable Quantum Device Tuning", arXiv:2607.09422.
Only the parameters that apply to a double dot without barrier gates are used.
"""

# measurement window
SCAN_WIDTH = 4.0        # volts covered by one CSD, per axis
SCAN_RES = 32           # pixels per axis

# tuning range of one episode 
BOX_HALF_WIDTH = 10.0   # plunger voltages stay within +-10 V of the box centre
TARGET_SHIFT = 0.5      # target placed anywhere in the central 50% of the box

# target state
TARGET_CHARGE = (1, 1)  # one electron in each dot
SENSOR_SETPOINT = 0.55  # keeps the charge sensor on the flank of a Coulomb peak

# randomised device parameters: (min, max), sampled uniformly
PARAM_RANGES = {
    "lever_arm":     (0.95, 1.0),    # gate -> own dot              (Table 2)
    "cross_talk":    (0.3, 0.7),     # gate -> neighbouring dot     (Table 2)
    "dot_dot":       (0.0, 0.2),     # dot <-> dot capacitance      (Table 2)
    "dot_sensor":    (0.035, 0.05),  # dot -> sensor coupling       (Table 2)
    "gate_sensor":   (0.01, 0.03),   # plunger -> sensor coupling   (chosen, small)
    "temperature":   (50.0, 200.0),  # mK                           (Table 2)
    "peak_width":    (0.05, 0.3),    # Coulomb peak width           (Table 2: 0-0.4)
    "white_noise":   (1e-3, 8e-3),   # additive white noise         (chosen)
    "telegraph_amp": (0.0, 5e-4),    # random telegraph noise       (chosen)
}

# convergence radii, as a fraction of the tuning range (paper Table 1)
CONVERGENCE_RADII = (0.02, 0.05, 0.10)