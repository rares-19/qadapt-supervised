"""A randomised, charge-sensed double quantum dot built on QArray.

Simplifications with respect to QADAPT:
  * two dots and two plunger gates; no barrier gates, so no tunnel-coupling target;
  * the sensor gate is compensated with the true virtual-gate row (standard lab
    practice), so the sensor stays sensitive while the plungers move.

Convention: in QArray the dot occupation grows as gate voltages become MORE NEGATIVE.
"""
from dataclasses import dataclass, asdict

import numpy as np
from qarray import ChargeSensedDotArray, TelegraphNoise, WhiteNoise

from . import config as C

@dataclass(frozen=True)
class DeviceParams:
    """Everything needed to rebuild one simulated device exactly."""
    lever_1: float
    lever_2: float
    cross_talk_12: float    
    cross_talk_21: float    
    dot_dot: float
    dot_sensor_1: float
    dot_sensor_2: float
    gate_sensor_1: float
    gate_sensor_2: float
    temperature: float
    peak_width: float
    white_noise: float
    telegraph_amp: float
    target_shift_1: float 
    target_shift_2: float

    def to_dict(self) -> dict:
        return asdict(self)
    
def sample_params(rng: np.random.Generator, ranges: dict = C.PARAM_RANGES) -> DeviceParams:
    """Draw one random device. Pass different `ranges` for out-of-distribution tests."""
    u = lambda key: float(rng.uniform(*ranges[key]))
    shift = lambda: float(rng.uniform(-C.TARGET_SHIFT, C.TARGET_SHIFT) * C.BOX_HALF_WIDTH)
    return DeviceParams(
        lever_1=u("lever_arm"), lever_2=u("lever_arm"),
        cross_talk_12=u("cross_talk"), cross_talk_21=u("cross_talk"),
        dot_dot=u("dot_dot"),
        dot_sensor_1=u("dot_sensor"), dot_sensor_2=u("dot_sensor"),
        gate_sensor_1=u("gate_sensor"), gate_sensor_2=u("gate_sensor"),
        temperature=u("temperature"), peak_width=u("peak_width"),
        white_noise=u("white_noise"), telegraph_amp=u("telegraph_amp"),
        target_shift_1=shift(), target_shift_2=shift(),
)
    
class Device:
    """One simulated double dot. Measures CSDs and knows its own target."""

    def __init__(self, params: DeviceParams):
        self.params = p = params

        # create the QArray model from given parameter specification
        noise = (WhiteNoise(amplitude=p.white_noise)
                 + TelegraphNoise(amplitude=p.telegraph_amp, p01=1e-3, p10=1e-2))
        self._model = ChargeSensedDotArray(
            Cdd=[[0.0, p.dot_dot], [p.dot_dot, 0.0]],
            Cgd=[[p.lever_1, p.cross_talk_12, 0.0],
                 [p.cross_talk_21, p.lever_2, 0.0]],
            Cds=[[p.dot_sensor_1, p.dot_sensor_2]],
            Cgs=[[p.gate_sensor_1, p.gate_sensor_2, 1.0]],
            coulomb_peak_width=p.peak_width, T=p.temperature, noise_model=noise,
            algorithm="default", implementation="rust",
        )

        # true virtual-gate matrix
        full = np.asarray(self._model.compute_optimal_virtual_gate_matrix())
        self.virtual_matrix = full[:2, :2].copy()

        # compensate only the sensor
        sensor_only = np.eye(3)
        sensor_only[2, :2] = full[2, :2]
        self._model.gate_voltage_composer.virtual_gate_matrix = sensor_only

        # find the target v* = centre of the (1,1) region
        v_opt = np.asarray(self._model.optimal_Vg([*C.TARGET_CHARGE, C.SENSOR_SETPOINT]))
        self._sensor_voltage = float(v_opt[2])
        self.target = self._centre_of_target_region(v_opt[:2])

        # place the tuning box around the target, shifted by a random amount
        self.box_centre = self.target - np.array([p.target_shift_1, p.target_shift_2])

        # number of CSDs measured so far: the cost metric of the paper
        self.n_scans = 0
    
    def charge_state(self, v: np.ndarray) -> tuple:
        """Ground-truth occupation (n1, n2) at v. Simulation-only: used for labels and plots."""
        n = self._model.ground_state_open(self._full_voltage(v)[None, :])
        return tuple(int(x) for x in np.rint(np.asarray(n)[0]))

    def _full_voltage(self, v: np.ndarray) -> np.ndarray:
        """(P1, P2) -> (P1, P2, sensor gate): the sensor gate stays at its setpoint."""
        return np.array([v[0], v[1], self._sensor_voltage])

    def _centre_of_target_region(self, guess: np.ndarray, width: float = 3.0, res: int = 61) -> np.ndarray:
        """Centroid of the TARGET_CHARGE region on a fine grid around QArray's estimate.

        QArray's optimal_Vg can land on the edge of the region once the sensor is
        coupled, so we take the geometric centre of the region instead.
        """
        axis = np.linspace(-width / 2, width / 2, res)
        d1, d2 = np.meshgrid(axis, axis)
        points = np.stack([guess[0] + d1.ravel(), guess[1] + d2.ravel(),
                           np.full(d1.size, self._sensor_voltage)], axis=1)
        n = np.rint(np.asarray(self._model.ground_state_open(points)))
        inside = np.all(n == np.array(C.TARGET_CHARGE), axis=1)
        if not inside.any():
            raise RuntimeError("target charge region not found near QArray's estimate")
        return points[inside, :2].mean(axis=0)
    
    
    
        # coordinates 
    def normalise(self, v: np.ndarray) -> np.ndarray:
        """Plunger voltages -> [-1, 1] within the tuning box (what the agent is told)."""
        return (np.asarray(v) - self.box_centre) / C.BOX_HALF_WIDTH

    def denormalise(self, u: np.ndarray) -> np.ndarray:
        """[-1, 1] -> plunger voltages; values outside the box are clipped to its edge."""
        return self.box_centre + np.clip(u, -1.0, 1.0) * C.BOX_HALF_WIDTH

    def random_position(self, rng: np.random.Generator) -> np.ndarray:
        """A uniformly random point inside the tuning box (where an episode starts)."""
        return self.denormalise(rng.uniform(-1.0, 1.0, size=2))
    
        # measurement
    def measure_csd(self, v: np.ndarray) -> np.ndarray:
        """Measure a SCAN_RES x SCAN_RES charge-sensor image centred on plunger voltages v."""
        self.n_scans += 1
        half = C.SCAN_WIDTH / 2
        grid = self._model.gate_voltage_composer.do2d(
            "vP1", -half, half, C.SCAN_RES, "vP2", -half, half, C.SCAN_RES)
        z, _ = self._model.charge_sensor_open(grid + self._full_voltage(v))
        return z[..., 0].astype(np.float32)

    def distance_to_target(self, v: np.ndarray) -> float:
        """Euclidean distance (in volts) from v to the target v*."""
        return float(np.linalg.norm(np.asarray(v) - self.target))
    

def preprocess(z: np.ndarray) -> np.ndarray:
    """Raw sensor image -> 2-channel network input: (normalised signal, |gradient|)."""
    z = (z - z.mean()) / (z.std() + 1e-6)
    grad = np.hypot(*np.gradient(z))
    grad = grad / (grad.max() + 1e-6)
    return np.stack([z, grad]).astype(np.float32)  