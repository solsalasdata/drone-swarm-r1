"""Modelos de sensores ruidosos y fusión con filtro de Kalman (hipótesis H3).

Cada dron tiene:
- GPS: mide su posición absoluta con ruido gaussiano N(0, gps_sigma²) por eje.
- Odometría/IMU: conoce el desplazamiento que realizó, con ruido N(0, odom_sigma²).
- LIDAR: percibe obstáculos en una ventana local; cada celda puede invertirse
  con probabilidad `lidar_flip_prob` (falsos positivos / negativos).

El filtro de Kalman fusiona la predicción por odometría con la medición GPS.
Como los ejes son independientes, se usa un filtro escalar por eje.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class SensorConfig:
    mode: str = "perfecto"  # "perfecto" | "gps" (GPS crudo) | "kalman" (GPS + odometría fusionados)
    gps_sigma: float = 0.0
    odom_sigma: float = 0.1
    lidar_flip_prob: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("perfecto", "gps", "kalman"):
            raise ValueError(f"Modo de sensor desconocido: {self.mode}")


class KalmanFilter2D:
    """Filtro de Kalman lineal para posición 2D con entrada de control.

    Modelo: x_k = x_{k-1} + u_k + w,  w ~ N(0, Q)
            z_k = x_k + v,            v ~ N(0, R)
    """

    def __init__(self, q: float, r: float, x0: np.ndarray, p0: float = 1.0):
        self.q = max(q, 1e-6)
        self.r = max(r, 1e-6)
        self.x = np.asarray(x0, dtype=np.float64).copy()
        self.p = np.full(2, p0, dtype=np.float64)

    def predict(self, u: np.ndarray) -> None:
        self.x = self.x + u
        self.p = self.p + self.q

    def update(self, z: np.ndarray) -> None:
        k = self.p / (self.p + self.r)
        self.x = self.x + k * (z - self.x)
        self.p = (1.0 - k) * self.p


class PositionSensor:
    """Estimación de posición de un dron según el modo de sensor configurado."""

    def __init__(self, cfg: SensorConfig, gps_rng: np.random.Generator, odom_rng: np.random.Generator):
        # Flujos aleatorios separados: la secuencia de ruido GPS es la misma con o sin Kalman
        self.cfg = cfg
        self.gps_rng = gps_rng
        self.odom_rng = odom_rng
        self.kf: KalmanFilter2D | None = None
        self.estimate = np.zeros(2)

    def _gps(self, true_pos: np.ndarray) -> np.ndarray:
        return np.asarray(true_pos + self.gps_rng.normal(0.0, self.cfg.gps_sigma, size=2), dtype=np.float64)

    def reset(self, true_pos: np.ndarray) -> np.ndarray:
        true_pos = true_pos.astype(np.float64)
        if self.cfg.mode == "perfecto":
            self.estimate = true_pos.copy()
        elif self.cfg.mode == "gps":
            self.estimate = self._gps(true_pos)
        else:
            z = self._gps(true_pos)
            self.kf = KalmanFilter2D(self.cfg.odom_sigma**2, self.cfg.gps_sigma**2, z, p0=self.cfg.gps_sigma**2 + 1e-3)
            self.estimate = self.kf.x.copy()
        return self.estimate

    def step(self, true_pos: np.ndarray, displacement: np.ndarray) -> np.ndarray:
        true_pos = true_pos.astype(np.float64)
        if self.cfg.mode == "perfecto":
            self.estimate = true_pos.copy()
        elif self.cfg.mode == "gps":
            self.estimate = self._gps(true_pos)
        else:
            assert self.kf is not None
            odom = displacement + self.odom_rng.normal(0.0, self.cfg.odom_sigma, size=2)
            self.kf.predict(odom)
            self.kf.update(self._gps(true_pos))
            self.estimate = self.kf.x.copy()
        return self.estimate


def noisy_lidar(window: np.ndarray, flip_prob: float, rng: np.random.Generator) -> np.ndarray:
    """Invierte cada celda de la ventana con probabilidad `flip_prob`."""
    if flip_prob <= 0:
        return window
    flips = rng.random(window.shape) < flip_prob
    return np.where(flips, 1.0 - window, window).astype(window.dtype)
