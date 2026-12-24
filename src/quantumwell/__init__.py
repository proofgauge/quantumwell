"""quantumwell: CPU-only 2D time-dependent Schrodinger wavepacket simulator."""

from quantumwell.physics import (
    Grid,
    Observables,
    Schrodinger2D,
    absorbing_layer,
    gaussian_packet,
    transmission_coefficient_1d,
)
from quantumwell.presets import PRESETS, Preset, build_simulation, get_preset, list_presets

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "Grid",
    "Observables",
    "Preset",
    "Schrodinger2D",
    "__version__",
    "absorbing_layer",
    "build_simulation",
    "gaussian_packet",
    "get_preset",
    "list_presets",
    "transmission_coefficient_1d",
]
