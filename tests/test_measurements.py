"""Independent conservation, scattering and time-sampling checks."""

import json
from dataclasses import replace

import numpy as np
import pytest

from quantumwell import (
    Grid,
    Schrodinger2D,
    build_simulation,
    get_preset,
    transmission_coefficient_1d,
)
from quantumwell.cli import main
from quantumwell.renderer import hud_lines, simulate
from quantumwell.studio import render_studio_payload


@pytest.mark.parametrize("energy", [2.0, 9.999999999, 10.0, 10.000000001, 15.0])
def test_transmission_from_matching_wave_and_derivative(energy):
    # Solve continuity at x=0 and x=L for reflected, internal and transmitted amplitudes.
    width, v0 = 1.0, 10.0
    k = np.sqrt(2 * energy)
    q = np.sqrt(2 * (energy - v0) + 0j)
    c, s = np.cos(q * width), np.sin(q * width)
    system = [
        [1, -1, 0, 0],
        [-1j * k, 0, -1, 0],
        [0, c, s / q if q else width, -1],
        [0, -q * s, c, -1j * k],
    ]
    r, _, _, t = np.linalg.solve(system, [-1, -1j * k, 0, 0])
    assert abs(t) ** 2 + abs(r) ** 2 == pytest.approx(1.0, abs=1e-13)
    assert transmission_coefficient_1d(energy, v0, width) == pytest.approx(abs(t) ** 2, rel=1e-12)


def test_opaque_barrier_and_resonance():
    with np.errstate(over="raise"):
        assert transmission_coefficient_1d(1, 10, 10000) == 0
    assert transmission_coefficient_1d(10 + np.pi**2 / 2, 10, 1) == pytest.approx(1)
    with pytest.raises(ValueError):
        transmission_coefficient_1d(5, 10, -1)


def test_uniform_absorption_including_partial_step():
    g = Grid(16, 12, -2, 2, -1, 1)
    sim = Schrodinger2D(g, np.sin(g.X), np.ones(g.shape), dt=0.1, absorber=0.6, split_x=0)
    sim.step(3)
    sim.step(dt=0.04)
    sim.step(2)
    assert sim.time == pytest.approx(0.54)
    expected = 8.0 * np.exp(-2 * 0.6 * 0.54)
    o = sim.observables()
    assert o.norm == pytest.approx(expected, abs=1e-12)
    assert o.absorbed == pytest.approx(8 - expected, abs=1e-12)
    assert o.reflection + o.transmission == pytest.approx(8.0, abs=1e-12)
    assert abs(o.as_dict()["probability_error"]) < 1e-12


def test_loss_is_nonnegative_and_only_on_absorbing_cells():
    g = Grid(16, 16, -2, 2, -2, 2)
    sim = Schrodinger2D(g, np.sin(g.X), np.ones(g.shape) / 4, absorber=np.where(g.X < -1, 1e-20, 0))
    sim.step(40)
    assert np.all(sim.absorbed_field[sim.W == 0] == 0)
    assert np.all(sim.absorbed_field[sim.W > 0] > 0)


def test_exhausted_wave_has_no_conditional_energy():
    g = Grid(8, 8)
    sim = Schrodinger2D(g, 0, np.ones(g.shape), absorber=1e7)
    sim.step()
    data = json.loads(json.dumps(sim.observables().as_dict(), allow_nan=False))
    assert data["norm"] == 0 and data["energy"] is None
    assert data["absorbed"] == pytest.approx(sim.initial_norm)


def test_screen_matches_free_fourier_solution_at_every_sample():
    p = replace(
        get_preset("double-slit"),
        grid=dict(nx=96, ny=64, x_min=-6, x_max=6, y_min=-4, y_max=4),
        packet=dict(x0=-1, y0=0, sigma=0.5, kx0=2),
        potential=lambda g, _: np.zeros(g.shape),
        absorber=False, detector_x=1.0, snapshot=0.857, dt=0.05,
    )
    initial = build_simulation(p)
    g = initial.grid
    spectral = np.fft.fft2(initial.psi)
    times = [*np.arange(18) * p.dt, p.snapshot]
    profiles = []
    for t in times:
        psi = np.fft.ifft2(spectral * np.exp(-0.5j * t * g.K2))
        profiles.append((np.abs(psi[:, np.abs(g.x - 1) < 0.35]) ** 2).sum(axis=1) * g.dx)
    reference = np.zeros(g.ny)
    for i, delta in enumerate(np.diff(times)):
        reference += 0.5 * delta * (profiles[i] + profiles[i + 1])
    for count in (0, 1, 3, 30):
        run = simulate(p, capture=count)
        assert run.sim.time == p.snapshot
        np.testing.assert_allclose(run.detector, reference, atol=1e-14)
        assert run.detector.sum() * g.dy < p.snapshot
        assert len(run.frames) == min(count, len(times))
        if count:
            assert run.frames[-1][0] == p.snapshot


def test_live_frames_have_no_future_screen_or_absorption():
    p = replace(get_preset("double-slit"), snapshot=0.017)
    seen = []

    def check_frame(run):
        seen.append(run.sim.time)
        direct = simulate(p, until=run.sim.time)
        np.testing.assert_allclose(run.detector, direct.detector)
        assert hud_lines(run) == hud_lines(direct)
        assert run.sim.observables().absorbed == direct.sim.observables().absorbed
        if not run.sim.time:
            assert not run.detector.any()

    assert not simulate(p, capture=4, on_frame=check_frame).frames
    assert seen == pytest.approx([0.0, 0.006, 0.012, 0.017])


def test_harmonic_ground_state_widths_remain_constant():
    sim = build_simulation("harmonic-coherent")
    sim.step(200)
    o = sim.observables()
    assert [o.dx, o.dy] == pytest.approx([1 / np.sqrt(2), 1 / np.sqrt(3)], abs=5e-6)


def test_cli_and_studio_zero_time(capsys):
    assert main(["measure", "double-slit", "--time", "0", "--json", "--screen"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["steps"] == data["time"] == data["screen"]["dwell_time"] == 0
    assert len(data["screen"]["dwell_density"]) == len(data["screen"]["y"])
    studio = render_studio_payload({"preset": ["double-slit"], "time": ["0"]})
    assert studio["observables"]["time"] == 0
    assert studio["observables"]["norm"] == pytest.approx(1)


@pytest.mark.parametrize(
    "flags", [["--dt", "0"], ["--time", "-1"], ["--time", "nan"], ["--sigma", "0"], ["--screen"]]
)
def test_cli_invalid_measurement(flags, capsys):
    with pytest.raises(SystemExit) as error:
        main(["measure", "quantum-tunneling", "--json", *flags])
    assert error.value.code == 2 and capsys.readouterr().out == ""


@pytest.mark.parametrize("argument", [{"v0": 2}, {"slit_spacing": 2}])
def test_unsupported_controls_are_rejected(argument):
    with pytest.raises(ValueError, match="no adjustable"):
        build_simulation("harmonic-coherent", **argument)


@pytest.mark.parametrize("option", [{"time": ["-1"]}, {"dt": ["0"]}, {"time": ["inf"]}])
def test_studio_rejects_invalid_times(option):
    with pytest.raises(ValueError):
        render_studio_payload(option)
