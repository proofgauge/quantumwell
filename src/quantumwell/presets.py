"""Declarative preset table for quantumwell studio scenes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from quantumwell.physics import (
    Grid,
    Schrodinger2D,
    absorbing_layer,
    atom_corral,
    coulomb_potential,
    gaussian_packet,
    harmonic_potential,
    rectangular_barrier,
    wall_with_slits,
    waveguide_channel,
)


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    subtitle: str
    grid: dict[str, Any]
    packet: dict[str, float]
    potential: Callable[[Grid, dict[str, float]], np.ndarray]
    params: dict[str, float]
    dt: float
    duration: float
    snapshot: float
    absorber: bool = True
    split: tuple[str, float] | None = None  # ("wall", x) finite-time side split
    detector_x: float | None = None
    histogram: str = "detector"  # detector | marginal-y
    trail: bool = False
    tunable: dict[str, tuple[float, float]] = field(default_factory=dict)


def _double_slit(g: Grid, p: dict[str, float]) -> np.ndarray:
    return wall_with_slits(
        g, p["wall_x"], 0.6, p["slit_width"], p["slit_spacing"], n_slits=2, height=p["v0"]
    )


def _tunneling(g: Grid, p: dict[str, float]) -> np.ndarray:
    return rectangular_barrier(g, p["barrier_x"], p["thickness"], p["v0"])


def _corral(g: Grid, p: dict[str, float]) -> np.ndarray:
    return atom_corral(g, p["radius"], int(p["n_atoms"]), atom_height=p["v0"], ellipse=1.25)


def _harmonic(g: Grid, p: dict[str, float]) -> np.ndarray:
    return harmonic_potential(g, p["omega_x"], p["omega_y"])


def _coulomb(g: Grid, p: dict[str, float]) -> np.ndarray:
    return coulomb_potential(g, p["charge"], softening=p["softening"], cx=p["cx"])


def _smooth_bend(
    xa: float, xb: float, ya: float, yb: float, n: int = 40
) -> list[tuple[float, float]]:
    """Cosine-eased S-bend from (xa, ya) to (xb, yb)."""
    pts = []
    for x in np.linspace(xa, xb, n):
        u = (x - xa) / (xb - xa)
        pts.append((float(x), float(ya + (yb - ya) * (0.5 - 0.5 * np.cos(np.pi * u)))))
    return pts


def _mach_zehnder(g: Grid, p: dict[str, float]) -> np.ndarray:
    d = p["arm"]
    upper = (
        [(-19.0, 0.0), (-8.0, 0.0)]
        + _smooth_bend(-8.0, -4.0, 0.0, d)[1:]
        + [(4.0, d)]
        + _smooth_bend(4.0, 8.0, d, 0.0)[1:]
        + [(19.0, 0.0)]
    )
    lower = (
        [(-8.0, 0.0)]
        + _smooth_bend(-8.0, -4.0, 0.0, -d)[1:]
        + [(4.0, -d)]
        + _smooth_bend(4.0, 8.0, -d, 0.0)[1:]
    )
    V = waveguide_channel(g, upper, p["half_width"], p["depth"])
    V = np.minimum(V, waveguide_channel(g, lower, p["half_width"], p["depth"]))
    # phase shifter: a shallow bump in the lower arm
    V = V + p["phase_bump"] * np.exp(-(g.X**2) / 2.0 - ((g.Y + d) ** 2) / 0.8)
    return V


PRESETS: dict[str, Preset] = {
    "double-slit": Preset(
        key="double-slit",
        title="Double-Slit Interference",
        subtitle="Twin slits and time-integrated probability in the screen strip",
        grid={"nx": 384, "ny": 288, "x_min": -20.0, "x_max": 20.0, "y_min": -15.0, "y_max": 15.0},
        packet={"x0": -12.0, "y0": 0.0, "sigma": 2.2, "kx0": 6.0, "ky0": 0.0},
        potential=_double_slit,
        params={"wall_x": -4.0, "slit_width": 1.1, "slit_spacing": 4.0, "v0": 300.0},
        dt=0.003,
        duration=5.0,
        snapshot=4.6,
        detector_x=13.0,
        trail=False,
    ),
    "quantum-tunneling": Preset(
        key="quantum-tunneling",
        title="Quantum Barrier Scattering",
        subtitle="Finite-time right and left probabilities include absorption on each side",
        grid={"nx": 384, "ny": 192, "x_min": -24.0, "x_max": 24.0, "y_min": -12.0, "y_max": 12.0},
        packet={"x0": -12.0, "y0": 0.0, "sigma": 2.6, "kx0": 4.0, "ky0": 0.0},
        potential=_tunneling,
        params={"barrier_x": 0.0, "thickness": 1.0, "v0": 10.0},
        dt=0.003,
        duration=5.0,
        snapshot=4.6,
        split=("wall", 0.0),
        histogram="marginal-y",
    ),
    "quantum-corral": Preset(
        key="quantum-corral",
        title="Quantum Corral",
        subtitle="Elliptical ring of repulsive atoms traps standing-wave eigenmodes (STM corral)",
        grid={"nx": 288, "ny": 288, "x_min": -12.0, "x_max": 12.0, "y_min": -12.0, "y_max": 12.0},
        packet={"x0": -3.0, "y0": 1.0, "sigma": 1.1, "kx0": 3.0, "ky0": 1.2},
        potential=_corral,
        params={"radius": 7.0, "n_atoms": 48, "v0": 60.0},
        dt=0.003,
        duration=9.0,
        snapshot=7.5,
        absorber=False,
    ),
    "harmonic-coherent": Preset(
        key="harmonic-coherent",
        title="Anisotropic Harmonic Trap",
        subtitle="Displaced packet in a 2D trap (wx : wy = 1 : 1.5)",
        grid={"nx": 288, "ny": 288, "x_min": -12.0, "x_max": 12.0, "y_min": -12.0, "y_max": 12.0},
        packet={"x0": -5.0, "y0": 0.0, "sigma": 1 / np.sqrt(2), "sigma_y": 1 / np.sqrt(3), "kx0": 0.0, "ky0": 4.5},
        potential=_harmonic,
        params={"omega_x": 1.0, "omega_y": 1.5},
        dt=0.004,
        duration=6.3,
        snapshot=4.2,
        absorber=False,
        trail=True,
    ),
    "coulomb-scattering": Preset(
        key="coulomb-scattering",
        title="Coulomb Scattering",
        subtitle="Wavepacket deflected by a regularised attractive 1/r potential; Rutherford shadow & rings",
        grid={"nx": 384, "ny": 288, "x_min": -20.0, "x_max": 20.0, "y_min": -15.0, "y_max": 15.0},
        packet={"x0": -13.0, "y0": 2.5, "sigma": 1.8, "kx0": 4.5, "ky0": 0.0},
        potential=_coulomb,
        params={"charge": -14.0, "softening": 0.7, "cx": 0.0},
        dt=0.003,
        duration=5.6,
        snapshot=4.6,
        split=("wall", 0.0),
    ),
    "mach-zehnder": Preset(
        key="mach-zehnder",
        title="Mach-Zehnder Interferometer",
        subtitle="Waveguide beam splitter sends the packet along two arms that recombine with a phase shift",
        grid={"nx": 384, "ny": 240, "x_min": -20.0, "x_max": 20.0, "y_min": -12.5, "y_max": 12.5},
        packet={"x0": -15.0, "y0": 0.0, "sigma": 1.6, "kx0": 4.0, "ky0": 0.0},
        potential=_mach_zehnder,
        params={"arm": 5.0, "half_width": 1.0, "depth": 16.0, "phase_bump": 3.0},
        dt=0.003,
        duration=6.0,
        snapshot=4.8,
        detector_x=12.0,
    ),
}


def get_preset(key: str) -> Preset:
    if key not in PRESETS:
        raise KeyError(f"unknown preset {key!r}; choose from {', '.join(PRESETS)}")
    return PRESETS[key]


def list_presets() -> list[Preset]:
    return list(PRESETS.values())


def build_simulation(
    preset: Preset | str,
    k0: float | None = None,
    v0: float | None = None,
    slit_spacing: float | None = None,
    sigma: float | None = None,
    dt: float | None = None,
) -> Schrodinger2D:
    """Instantiate a solver for a preset with optional studio overrides."""
    p = get_preset(preset) if isinstance(preset, str) else preset
    params = dict(p.params)
    if v0 is not None and not {"v0", "depth"}.intersection(params):
        raise ValueError(f"{p.key} has no adjustable wall height or guide depth")
    if slit_spacing is not None and not {"slit_spacing", "arm"}.intersection(params):
        raise ValueError(f"{p.key} has no adjustable slit spacing or arm offset")
    if any(v is not None and not np.isfinite(v) for v in (k0, v0, slit_spacing, sigma)):
        raise ValueError("Preset overrides must be finite")
    if slit_spacing is not None and slit_spacing < 0:
        raise ValueError("Spacing must be nonnegative")
    grid = Grid(**p.grid)
    if v0 is not None and "v0" in params:
        params["v0"] = float(v0)
    if v0 is not None and "depth" in params:
        params["depth"] = float(v0)
    if slit_spacing is not None and "slit_spacing" in params:
        params["slit_spacing"] = float(slit_spacing)
    if slit_spacing is not None and "arm" in params:
        params["arm"] = float(slit_spacing)
    packet = dict(p.packet)
    if k0 is not None:
        packet["kx0"] = float(k0)
    if sigma is not None:
        packet["sigma"] = float(sigma)
        packet.pop("sigma_y", None)
    V = p.potential(grid, params)
    psi0 = gaussian_packet(grid, **packet)
    absorber = absorbing_layer(grid) if p.absorber else None
    split_x = p.split[1] if p.split else None
    sim = Schrodinger2D(grid, V, psi0, dt=p.dt if dt is None else dt, absorber=absorber, split_x=split_x)
    sim.preset = p  # type: ignore[attr-defined]
    sim.packet = packet  # type: ignore[attr-defined]
    sim.params = params  # type: ignore[attr-defined]
    return sim


def with_duration(p: Preset, duration: float) -> Preset:
    return replace(p, duration=duration)
