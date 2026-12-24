"""First-principles 2D time-dependent Schrodinger equation solver (Split-Step Fourier).

Units are natural: hbar = m = 1.  The wave function lives on a periodic grid of
shape (ny, nx) spanning [x_min, x_max) x [y_min, y_max).  Propagation uses the
second-order unitary Strang splitting

    psi(t+dt) = exp(-i V dt / 2) F^-1 [ exp(-i k^2 dt / 2) F [ exp(-i V dt / 2) psi(t) ] ]

which preserves the norm exactly (to round-off) on closed / periodic domains.
Open domains use a smooth imaginary absorbing potential near the edges so that
outgoing probability is collected instead of wrapping around.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HBAR = 1.0
MASS = 1.0


@dataclass
class Grid:
    """Uniform periodic 2D grid with precomputed spectral kinetic operator."""

    nx: int = 320
    ny: int = 240
    x_min: float = -20.0
    x_max: float = 20.0
    y_min: float = -15.0
    y_max: float = 15.0
    X: np.ndarray = field(init=False, repr=False)
    Y: np.ndarray = field(init=False, repr=False)
    K2: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.dx = (self.x_max - self.x_min) / self.nx
        self.dy = (self.y_max - self.y_min) / self.ny
        self.x = self.x_min + self.dx * np.arange(self.nx)
        self.y = self.y_min + self.dy * np.arange(self.ny)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        kx = 2.0 * np.pi * np.fft.fftfreq(self.nx, d=self.dx)
        ky = 2.0 * np.pi * np.fft.fftfreq(self.ny, d=self.dy)
        KX, KY = np.meshgrid(kx, ky)
        self.KX, self.KY = KX, KY
        self.K2 = KX**2 + KY**2
        self.area = self.dx * self.dy

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)


def gaussian_packet(
    grid: Grid,
    x0: float,
    y0: float,
    sigma: float,
    kx0: float = 0.0,
    ky0: float = 0.0,
    sigma_y: float | None = None,
) -> np.ndarray:
    """Normalised Gaussian wavepacket with carrier momentum (kx0, ky0)."""
    sy = sigma if sigma_y is None else sigma_y
    env = np.exp(-((grid.X - x0) ** 2) / (4.0 * sigma**2) - ((grid.Y - y0) ** 2) / (4.0 * sy**2))
    psi = env * np.exp(1j * (kx0 * (grid.X - x0) + ky0 * (grid.Y - y0)))
    return normalize(psi, grid)


def normalize(psi: np.ndarray, grid: Grid) -> np.ndarray:
    n = np.sqrt(np.sum(np.abs(psi) ** 2) * grid.area)
    return psi / n if n > 0 else psi


# ---------------------------------------------------------------------------
# Potential primitives (all return real arrays on the grid)
# ---------------------------------------------------------------------------


def wall_with_slits(
    grid: Grid,
    x_wall: float,
    thickness: float,
    slit_width: float,
    slit_spacing: float,
    n_slits: int = 2,
    height: float = 400.0,
    softness: float = 0.12,
) -> np.ndarray:
    """Vertical repulsive wall pierced by n_slits openings (smooth tanh edges)."""
    in_wall = 0.25 * (
        1.0 + np.tanh((grid.X - (x_wall - thickness / 2)) / softness)
    ) * (1.0 + np.tanh(((x_wall + thickness / 2) - grid.X) / softness))
    offsets = (np.arange(n_slits) - (n_slits - 1) / 2.0) * slit_spacing
    open_mask = np.zeros_like(grid.Y)
    for yc in offsets:
        open_mask = np.maximum(
            open_mask,
            0.25
            * (1.0 + np.tanh((grid.Y - (yc - slit_width / 2)) / softness))
            * (1.0 + np.tanh(((yc + slit_width / 2) - grid.Y) / softness)),
        )
    return height * in_wall * (1.0 - open_mask)


def rectangular_barrier(
    grid: Grid, x_center: float, thickness: float, height: float, softness: float = 0.15
) -> np.ndarray:
    """Smooth rectangular barrier spanning the full height of the domain."""
    left = 0.5 * (1.0 + np.tanh((grid.X - (x_center - thickness / 2)) / softness))
    right = 0.5 * (1.0 + np.tanh(((x_center + thickness / 2) - grid.X) / softness))
    return height * left * right


def atom_corral(
    grid: Grid,
    radius: float,
    n_atoms: int,
    atom_sigma: float = 0.45,
    atom_height: float = 60.0,
    cx: float = 0.0,
    cy: float = 0.0,
    ellipse: float = 1.0,
) -> np.ndarray:
    """Ring of Gaussian repulsive 'atoms' (ellipse>1 stretches along x)."""
    V = np.zeros(grid.shape)
    for i in range(n_atoms):
        a = 2.0 * np.pi * i / n_atoms
        ax = cx + radius * ellipse * np.cos(a)
        ay = cy + radius * np.sin(a)
        V += atom_height * np.exp(-((grid.X - ax) ** 2 + (grid.Y - ay) ** 2) / (2 * atom_sigma**2))
    return V


def harmonic_potential(
    grid: Grid, omega_x: float, omega_y: float, cx: float = 0.0, cy: float = 0.0
) -> np.ndarray:
    return 0.5 * (omega_x**2 * (grid.X - cx) ** 2 + omega_y**2 * (grid.Y - cy) ** 2)


def coulomb_potential(
    grid: Grid, charge: float, softening: float = 0.6, cx: float = 0.0, cy: float = 0.0
) -> np.ndarray:
    """Regularised Coulomb potential  charge / sqrt(r^2 + a^2)  (charge<0 attractive)."""
    r2 = (grid.X - cx) ** 2 + (grid.Y - cy) ** 2
    return charge / np.sqrt(r2 + softening**2)


def _segment_distance(grid: Grid, p0: tuple[float, float], p1: tuple[float, float]) -> np.ndarray:
    ax, ay = p0
    bx, by = p1
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = np.clip(((grid.X - ax) * vx + (grid.Y - ay) * vy) / L2, 0.0, 1.0)
    return np.hypot(grid.X - (ax + t * vx), grid.Y - (ay + t * vy))


def waveguide_channel(
    grid: Grid,
    path: list[tuple[float, float]],
    half_width: float,
    depth: float,
    softness: float = 0.25,
) -> np.ndarray:
    """Attractive channel of given half-width following a polyline path."""
    d = np.full(grid.shape, np.inf)
    for a, b in zip(path[:-1], path[1:], strict=True):
        d = np.minimum(d, _segment_distance(grid, a, b))
    return -depth * 0.5 * (1.0 - np.tanh((d - half_width) / softness))


def absorbing_layer(
    grid: Grid, width: float = 3.0, strength: float = 6.0, power: int = 3
) -> np.ndarray:
    """Smooth imaginary potential W >= 0 that is zero in the interior."""
    def ramp(coord: np.ndarray, lo: float, hi: float) -> np.ndarray:
        left = np.clip((lo + width - coord) / width, 0.0, 1.0)
        right = np.clip((coord - (hi - width)) / width, 0.0, 1.0)
        return np.maximum(left, right) ** power

    wx = ramp(grid.X, grid.x_min, grid.x_max)
    wy = ramp(grid.Y, grid.y_min, grid.y_max)
    return strength * np.maximum(wx, wy)


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


@dataclass
class Observables:
    time: float
    norm: float
    x_mean: float
    y_mean: float
    dx: float
    dy: float
    kinetic: float
    potential: float
    energy: float
    absorbed: float
    transmission: float
    reflection: float

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.__dict__.items()}


class Schrodinger2D:
    """Split-step Fourier propagator for the 2D TDSE with optional absorber."""

    def __init__(
        self,
        grid: Grid,
        potential: np.ndarray,
        psi0: np.ndarray,
        dt: float = 0.004,
        absorber: np.ndarray | None = None,
        split_x: float | None = None,
    ) -> None:
        self.grid = grid
        self.V = np.asarray(potential, dtype=float)
        self.psi = np.asarray(psi0, dtype=complex).copy()
        self.dt = float(dt)
        self.W = np.zeros(grid.shape) if absorber is None else np.asarray(absorber, float)
        self.split_x = split_x
        self.time = 0.0
        self.steps = 0
        self.absorbed_left = 0.0
        self.absorbed_right = 0.0
        self._V_half = np.exp(-0.5j * self.V * self.dt / HBAR)
        self._abs_half = np.exp(-0.5 * self.W * self.dt / HBAR)
        self._K_full = np.exp(-1j * HBAR * grid.K2 * self.dt / (2.0 * MASS))
        self.absorbed_field = np.zeros(grid.shape)

    def _record_loss(self, before: np.ndarray, after: np.ndarray) -> None:
        """Accumulate probability removed by the absorber, attributed by side."""
        g = self.grid
        lost = (np.abs(before) ** 2 - np.abs(after) ** 2) * g.area
        self.absorbed_field += lost
        if self.split_x is None:
            self.absorbed_right += float(lost.sum())
        else:
            left = self.split_x > g.X
            self.absorbed_left += float(lost[left].sum())
            self.absorbed_right += float(lost[~left].sum())

    def step(self, n: int = 1) -> None:
        vh = self._V_half * self._abs_half
        for _ in range(n):
            psi = vh * self.psi
            if self.W.any():
                self._record_loss(self.psi, psi)
            psi = np.fft.ifft2(self._K_full * np.fft.fft2(psi))
            nxt = vh * psi
            if self.W.any():
                self._record_loss(psi, nxt)
            psi = nxt
            self.psi = psi
            self.steps += 1
        self.time = self.steps * self.dt

    def probability(self) -> np.ndarray:
        return np.abs(self.psi) ** 2

    def norm(self) -> float:
        return float(np.sum(self.probability()) * self.grid.area)

    def side_probabilities(self) -> tuple[float, float]:
        """(reflection, transmission) including probability absorbed on each side."""
        g = self.grid
        p = self.probability() * g.area
        if self.split_x is None:
            return 0.0, 0.0
        left = self.split_x > g.X
        R = float(p[left].sum()) + self.absorbed_left
        T = float(p[~left].sum()) + self.absorbed_right
        return R, T

    def observables(self) -> Observables:
        g = self.grid
        p = self.probability()
        norm = float(p.sum() * g.area)
        w = p / max(p.sum(), 1e-300)
        xm = float((w * g.X).sum())
        ym = float((w * g.Y).sum())
        dx = float(np.sqrt(max((w * (g.X - xm) ** 2).sum(), 0.0)))
        dy = float(np.sqrt(max((w * (g.Y - ym) ** 2).sum(), 0.0)))
        psi_k = np.fft.fft2(self.psi)
        pk = np.abs(psi_k) ** 2
        kinetic = float((pk * HBAR**2 * g.K2 / (2 * MASS)).sum() / pk.sum())
        potential = float((p * self.V).sum() / p.sum())
        R, T = self.side_probabilities()
        absorbed = self.absorbed_left + self.absorbed_right
        return Observables(
            time=self.time,
            norm=norm,
            x_mean=xm,
            y_mean=ym,
            dx=dx,
            dy=dy,
            kinetic=kinetic,
            potential=potential,
            energy=kinetic + potential,
            absorbed=absorbed,
            transmission=T,
            reflection=R,
        )


def transmission_coefficient_1d(energy: float, v0: float, width: float) -> float:
    """Analytic rectangular-barrier transmission for a plane wave (hbar = m = 1)."""
    if energy <= 0:
        return 0.0
    if abs(energy - v0) < 1e-12:
        return 1.0 / (1.0 + v0 * width**2 / 4.0)
    if energy < v0:
        kappa = np.sqrt(2 * MASS * (v0 - energy)) / HBAR
        return float(1.0 / (1.0 + v0**2 * np.sinh(kappa * width) ** 2 / (4 * energy * (v0 - energy))))
    k2 = np.sqrt(2 * MASS * (energy - v0)) / HBAR
    return float(1.0 / (1.0 + v0**2 * np.sin(k2 * width) ** 2 / (4 * energy * (energy - v0))))
