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

import math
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
        if self.nx < 1 or self.ny < 1 or not (
            self.x_min < self.x_max and self.y_min < self.y_max
            and np.isfinite([self.x_min, self.x_max, self.y_min, self.y_max]).all()
        ):
            raise ValueError("Grid dimensions must be positive and bounds finite and ordered")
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
    if not np.isfinite([x0, y0, sigma, sy, kx0, ky0]).all() or min(sigma, sy) <= 0:
        raise ValueError("Packet parameters must be finite and widths positive")
    for axis, carrier, spacing in (("x", kx0, grid.dx), ("y", ky0, grid.dy)):
        nyquist = math.pi / spacing
        if abs(carrier) >= nyquist:
            raise ValueError(
                f"Carrier along {axis} is aliased. Use |k{axis}0| < {nyquist:.8g} "
                f"(Nyquist bound) or refine the grid"
            )
    env = np.exp(-((grid.X - x0) ** 2) / (4.0 * sigma**2) - ((grid.Y - y0) ** 2) / (4.0 * sy**2))
    psi = env * np.exp(1j * (kx0 * (grid.X - x0) + ky0 * (grid.Y - y0)))
    return normalize(psi, grid)


def normalize(psi: np.ndarray, grid: Grid) -> np.ndarray:
    n = np.sqrt(np.sum(np.abs(psi) ** 2) * grid.area)
    if not np.isfinite(n) or n <= 0:
        raise ValueError("The packet must have a finite nonzero norm on this grid")
    return psi / n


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
    if L2 == 0:
        return np.hypot(grid.X - ax, grid.Y - ay)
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
    x_mean: float | None
    y_mean: float | None
    dx: float | None
    dy: float | None
    kinetic: float | None
    potential: float | None
    energy: float | None
    absorbed: float
    transmission: float
    reflection: float
    initial_norm: float
    split_x: float | None

    def as_dict(self) -> dict[str, float | None]:
        total = self.norm + self.absorbed
        return {
            **vars(self),
            "norm_plus_absorbed": total,
            "probability_error": total - self.initial_norm,
            "right_probability": self.transmission if self.split_x is not None else None,
            "left_probability": self.reflection if self.split_x is not None else None,
        }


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
        def real_field(a: np.ndarray, name: str) -> np.ndarray:
            if np.iscomplexobj(a) or not np.isfinite(a).all():
                raise ValueError(f"{name} must be real and finite")
            return np.broadcast_to(np.asarray(a, dtype=float), grid.shape).copy()

        self.V = real_field(potential, "potential")
        self.psi = np.asarray(psi0, dtype=complex).copy()
        if self.psi.shape != grid.shape:
            raise ValueError("Initial wavefunction must match the grid")
        self.initial_norm = self.norm()
        if not 0 < self.initial_norm < math.inf:
            raise ValueError("Initial norm must be positive and finite")
        self.dt = float(dt)
        self.W = np.zeros(grid.shape) if absorber is None else real_field(absorber, "absorber")
        if np.any(self.W < 0):
            raise ValueError("The absorber must be nonnegative")
        if split_x is not None and not math.isfinite(split_x):
            raise ValueError("The probability split position must be finite")
        self.split_x = split_x
        self._cut = 0 if split_x is None else int(np.searchsorted(grid.x, split_x))
        self.time = self._extra_time = 0.0
        self.steps = self._regular_steps = 0
        self._regular = self._operators(self.dt)
        self.absorbed_field = np.zeros(grid.shape)

    def _operators(self, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Time step must be positive and finite")
        half = np.exp((-1j * self.V - self.W) * (dt / (2 * HBAR)))
        kinetic = np.exp(-1j * HBAR * self.grid.K2 * dt / (2 * MASS))
        # A half step multiplies density by exp(-W dt/hbar). Exclude phase roundoff.
        loss = -np.expm1(-self.W * dt / HBAR) * self.grid.area if self.W.any() else None
        return half, kinetic, loss

    @property
    def absorbed_left(self) -> float:
        return float(self.absorbed_field[:, :self._cut].sum())

    @property
    def absorbed_right(self) -> float:
        return float(self.absorbed_field[:, self._cut:].sum())

    def step(self, n: int = 1, *, dt: float | None = None) -> None:
        """Take n steps. A temporary step size leaves the regular propagator intact."""
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("Step count must be a nonnegative integer")
        half, kinetic, loss = self._regular if dt is None else self._operators(dt)
        for _ in range(n):
            if loss is not None:
                self.absorbed_field += self.probability() * loss
            psi = np.fft.ifft2(kinetic * np.fft.fft2(half * self.psi))
            if loss is not None:
                self.absorbed_field += np.abs(psi) ** 2 * loss
            self.psi = half * psi
        self.steps += n
        if dt is None:
            self._regular_steps += n
        else:
            self._extra_time += n * dt
        self.time = self._regular_steps * self.dt + self._extra_time

    def probability(self) -> np.ndarray:
        return np.abs(self.psi) ** 2

    def norm(self) -> float:
        return float(np.sum(self.probability()) * self.grid.area)

    def side_probabilities(self) -> tuple[float, float]:
        """Finite-time left and right weights including losses on each side."""
        if self.split_x is None:
            return 0.0, 0.0
        p = self.probability() * self.grid.area + self.absorbed_field
        return float(p[:, :self._cut].sum()), float(p[:, self._cut:].sum())

    def observables(self) -> Observables:
        g = self.grid
        p = self.probability()
        norm = float(p.sum() * g.area)
        xm = ym = dx = dy = kinetic = potential = energy = None
        if norm > 0:
            w = p / p.sum()
            xm = float((w * g.X).sum())
            ym = float((w * g.Y).sum())
            dx = float(np.sqrt((w * (g.X - xm) ** 2).sum()))
            dy = float(np.sqrt((w * (g.Y - ym) ** 2).sum()))
            pk = np.abs(np.fft.fft2(self.psi)) ** 2
            kinetic = float((pk * HBAR**2 * g.K2 / (2 * MASS)).sum() / pk.sum())
            potential = float((w * self.V).sum())
            energy = kinetic + potential
        left, right = self.side_probabilities()
        return Observables(
            time=self.time, norm=norm, x_mean=xm, y_mean=ym, dx=dx, dy=dy,
            kinetic=kinetic, potential=potential, energy=energy,
            absorbed=float(self.absorbed_field.sum()),
            transmission=right, reflection=left,
            initial_norm=self.initial_norm, split_x=self.split_x,
        )


def transmission_coefficient_1d(energy: float, v0: float, width: float) -> float:
    """Plane-wave transmission through an ideal sharp rectangular barrier."""
    if not all(map(math.isfinite, (energy, v0, width))) or width < 0:
        raise ValueError("Use finite inputs and a nonnegative barrier width")
    if energy <= 0:
        return 0.0
    if width == 0 or v0 == 0:
        return 1.0
    # Factor out q so both sides have the same continuous limit at E = V0.
    q = math.sqrt(2 * MASS * abs(energy - v0)) * width / HBAR
    a = abs(v0) * width / HBAR * math.sqrt(MASS / (2 * energy))
    if energy < v0 and q > 20:
        # sinh(q) = exp(q)/2 within double precision here. Avoid overflow.
        log_ratio = math.log(a) + q - math.log(2 * q)
        r = math.exp(-2 * abs(log_ratio))
        return (r if log_ratio >= 0 else 1.0) / (1.0 + r)
    factor = math.sinh if energy < v0 else math.sin
    ratio = 1.0 if q == 0 else factor(q) / q
    return (1.0 / math.hypot(1.0, a * ratio)) ** 2
