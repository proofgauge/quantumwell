"""Separate FFT sampling limits from time integration and normalization."""

from dataclasses import replace
from statistics import NormalDist

import numpy as np
import pytest

from quantumwell.cli import main
from quantumwell.physics import Grid, Schrodinger2D, gaussian_packet, waveguide_channel
from quantumwell.presets import get_preset
from quantumwell.renderer import simulate


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("ratio", [-1.1, -1, 1, 1.1])
def test_nyquist_is_axis_specific(axis, ratio):
    g = Grid(nx=32, ny=24, x_min=-4, x_max=4, y_min=-6, y_max=6)
    k = ratio * np.pi / getattr(g, "d" + axis)
    with pytest.raises(ValueError, match="Nyquist"):
        gaussian_packet(g, 0, 0, 1, **{f"k{axis}0": k})


def test_gaussian_spectral_tail_matches_independent_cdf():
    p = get_preset("harmonic-coherent")
    packet = {**p.packet, "kx0": 37.0, "ky0": -36.5}
    data = simulate(replace(p, packet=packet), until=0).sampling()
    inside = 1.0
    for axis, sigma in [("x", packet["sigma"]), ("y", packet["sigma_y"])]:
        k = packet[f"k{axis}0"]
        dist = NormalDist(k, 1 / (2 * sigma))
        bound = np.pi / data["d" + axis]
        inside *= dist.cdf(bound) - dist.cdf(-bound)
    assert data["initial_spectral_tail"] == pytest.approx(1 - inside, abs=1e-14)


def test_final_frame_does_not_require_retaining_intermediate_fields():
    full = simulate("harmonic-coherent", until=0.021, capture=7)
    live = simulate("harmonic-coherent", until=0.021, capture=7, retain_frames=False)
    assert not live.frames and len(full.frames) == 7
    assert full.trail == live.trail and len(live.trail) == 7
    np.testing.assert_array_equal(full.sim.psi, live.sim.psi)


def test_duplicate_waveguide_vertex_and_invalid_cut():
    g = Grid(nx=32, ny=24)
    a, b = (-2, 0), (2, 0)
    np.testing.assert_array_equal(
        waveguide_channel(g, [a, a, b], 1, 3), waveguide_channel(g, [a, b], 1, 3)
    )
    with pytest.raises(ValueError, match="split"):
        Schrodinger2D(g, np.zeros(g.shape), np.ones(g.shape), split_x=np.nan)


def test_cli_rejects_aliased_packet(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["measure", "quantum-tunneling", "--k0", "30", "--time", "0", "--json"])
    captured = capsys.readouterr()
    assert exc.value.code == 2 and not captured.out and "Nyquist" in captured.err
