"""Tests for quantumwell physics, presets, renderer, CLI and studio."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from quantumwell import (
    PRESETS,
    Grid,
    Schrodinger2D,
    build_simulation,
    gaussian_packet,
    get_preset,
    list_presets,
    transmission_coefficient_1d,
)
from quantumwell.cli import main as cli_main
from quantumwell.physics import harmonic_potential
from quantumwell.renderer import (
    domain_colour,
    render_demo_gif,
    render_frame,
    render_preset_frame,
    render_proof_sheet,
    simulate,
)
from quantumwell.studio import create_studio_server, presets_payload, render_studio_payload


def test_gaussian_packet_normalised() -> None:
    g = Grid(128, 96, -10, 10, -7.5, 7.5)
    psi = gaussian_packet(g, 0, 0, 1.5, 3.0, 1.0)
    assert abs(np.sum(np.abs(psi) ** 2) * g.area - 1.0) < 1e-12


def test_free_packet_group_velocity_and_spreading() -> None:
    g = Grid(256, 64, -20, 20, -5, 5)
    sigma, k0 = 2.0, 3.0
    sim = Schrodinger2D(g, np.zeros(g.shape), gaussian_packet(g, -8, 0, sigma, k0), dt=0.005)
    t = 2.0
    sim.step(int(t / sim.dt))
    o = sim.observables()
    assert o.x_mean == pytest.approx(-8 + k0 * t, abs=1e-3)
    # exact free Gaussian spreading: dx(t) = sigma * sqrt(1 + t^2 / (4 sigma^4))
    assert o.dx == pytest.approx(sigma * np.sqrt(1 + t**2 / (4 * sigma**4)), rel=1e-3)


@pytest.mark.parametrize("key", ["quantum-corral", "harmonic-coherent"])
def test_unitary_norm_conservation_closed_domain(key: str) -> None:
    sim = build_simulation(key)
    sim.step(800)
    assert abs(sim.norm() - 1.0) < 1e-10


def test_norm_plus_absorbed_conserved_open_domain() -> None:
    sim = build_simulation("double-slit")
    sim.step(int(3.6 / sim.dt))
    o = sim.observables()
    assert o.absorbed > 0.0
    assert abs(o.norm + o.absorbed - 1.0) < 1e-8


def test_energy_conservation_harmonic() -> None:
    sim = build_simulation("harmonic-coherent")
    e0 = sim.observables().energy
    es = []
    for _ in range(10):
        sim.step(150)
        es.append(sim.observables().energy)
    assert max(abs(e - e0) for e in es) / abs(e0) < 1e-5


def test_energy_conservation_free_packet_with_barrier_before_impact() -> None:
    sim = build_simulation("quantum-tunneling")
    e0 = sim.observables().energy
    sim.step(300)
    assert abs(sim.observables().energy - e0) < 1e-4


def test_harmonic_coherent_state_period() -> None:
    sim = build_simulation("harmonic-coherent")
    p = get_preset("harmonic-coherent")
    period = 2 * np.pi / p.params["omega_x"]
    x0 = sim.observables().x_mean
    sim.step(round(period / sim.dt))
    o = sim.observables()
    assert o.x_mean == pytest.approx(x0, abs=0.05)
    assert o.y_mean == pytest.approx(0.0, abs=0.05)


def test_tunneling_transmission_between_zero_and_one() -> None:
    sim = build_simulation("quantum-tunneling")
    p = get_preset("quantum-tunneling")
    e = sim.observables().energy
    assert p.params["v0"] > e  # classically forbidden
    sim.step(int(p.snapshot / sim.dt))
    R, T = sim.side_probabilities()
    assert 0.0 < T < 1.0
    assert 0.0 < R < 1.0
    assert pytest.approx(1.0, abs=1e-6) == R + T


def test_transmission_decreases_with_barrier_height() -> None:
    ts = []
    for v0 in (9.0, 12.0, 20.0):
        sim = build_simulation("quantum-tunneling", v0=v0)
        sim.step(int(4.6 / sim.dt))
        ts.append(sim.side_probabilities()[1])
    assert ts[0] > ts[1] > ts[2]


def test_analytic_barrier_transmission_limits() -> None:
    assert transmission_coefficient_1d(8.0, 10.0, 1.0) == pytest.approx(0.0464, abs=1e-3)
    assert transmission_coefficient_1d(50.0, 10.0, 0.0) == pytest.approx(1.0)
    assert 0 < transmission_coefficient_1d(12.0, 10.0, 1.0) < 1


def _peaks(v: np.ndarray, thresh: float = 0.15) -> list[int]:
    sm = np.convolve(v, np.ones(5) / 5, mode="same")
    return [
        i
        for i in range(2, len(v) - 2)
        if sm[i] > sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > thresh * sm.max()
    ]


def test_double_slit_interference_peaks() -> None:
    run = simulate("double-slit")
    assert run.detector is not None
    peaks = _peaks(run.detector)
    assert len(peaks) >= 5
    y = run.sim.grid.y[peaks]
    assert np.min(np.abs(y)) < 0.3  # central bright fringe on axis


def test_double_slit_single_wall_blocks() -> None:
    sim = build_simulation("double-slit", v0=1e4)
    g = sim.grid
    sim.step(int(3.2 / sim.dt))
    behind = np.abs(sim.psi) ** 2
    # inside the wall material, away from the two slit openings
    inside_wall = (np.abs(g.X + 4.0) < 0.1) & (np.abs(g.Y) > 3.5) & (np.abs(g.Y) < 6.0)
    assert behind[inside_wall].max() < 1e-3 * behind.max()
    # probability that made it past the wall is concentrated near the slit openings
    past = g.x > -3.0
    col = behind[:, past].sum(axis=1)
    near_axis = np.abs(g.y) < 4.5
    assert col[near_axis].sum() > 0.6 * col.sum()


def test_corral_confines_probability() -> None:
    sim = build_simulation("quantum-corral")
    sim.step(int(9.0 / sim.dt))
    g = sim.grid
    outside = (g.X / 1.25) ** 2 + g.Y**2 > 8.6**2
    assert np.sum(np.abs(sim.psi) ** 2 * outside) * g.area < 0.02


def test_coulomb_attraction_deflects_toward_centre() -> None:
    sim = build_simulation("coulomb-scattering")
    y0 = sim.observables().y_mean
    sim.step(int(4.6 / sim.dt))
    assert sim.observables().y_mean < y0 - 1.0


def test_potential_shapes() -> None:
    g = Grid(64, 64, -5, 5, -5, 5)
    V = harmonic_potential(g, 1.0, 2.0)
    assert V.min() == pytest.approx(0.0, abs=0.05)
    assert V.shape == g.shape


def test_presets_table() -> None:
    assert len(PRESETS) == 6
    assert [p.key for p in list_presets()] == [
        "double-slit",
        "quantum-tunneling",
        "quantum-corral",
        "harmonic-coherent",
        "coulomb-scattering",
        "mach-zehnder",
    ]
    with pytest.raises(KeyError):
        get_preset("nope")


def test_domain_colour_shape_and_phase_hue() -> None:
    g = Grid(32, 32, -4, 4, -4, 4)
    psi = np.exp(1j * g.X)
    rgb = domain_colour(psi, np.zeros(g.shape))
    assert rgb.shape == (32, 32, 3) and rgb.dtype == np.uint8
    zero = domain_colour(np.zeros_like(psi), np.zeros(g.shape))
    assert zero.max() < 20  # dark background where probability vanishes


@pytest.mark.parametrize("key", list(PRESETS))
def test_render_each_preset(key: str, tmp_path: Path) -> None:
    img = render_preset_frame(key, 480, 270)
    assert img.size == (480, 270)
    arr = np.asarray(img)
    assert arr.std() > 10


def test_render_frame_from_run() -> None:
    run = simulate("mach-zehnder")
    img = render_frame(run, 640, 360, compact=True)
    assert img.size == (640, 360)


def test_proof_sheet(tmp_path: Path) -> None:
    out, hud = render_proof_sheet(tmp_path / "sheet.png", tile_w=400, tile_h=225)
    with Image.open(out) as im:
        assert im.size == (400 * 3 + 8, 225 * 2 + 8)
    assert len(hud) == 6


def test_demo_gif(tmp_path: Path) -> None:
    out = render_demo_gif(tmp_path / "demo.gif", frames=6)
    with Image.open(out) as im:
        assert im.size == (480, 270)
        assert im.n_frames == 6
    assert out.stat().st_size < 8 * 1024 * 1024


def test_cli_list(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list"]) == 0
    assert "double-slit" in capsys.readouterr().out


def test_cli_render_and_measure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "r.png"
    assert cli_main(["render", "quantum-tunneling", "-o", str(out), "--v0", "12", "--width", "480", "--height", "270"]) == 0
    with Image.open(out) as image:
        assert image.size == (480, 270)
    assert cli_main(["measure", "quantum-tunneling", "--json"]) == 0
    data = json.loads(capsys.readouterr().out.split("Saved")[-1].split("\n", 1)[-1])
    assert 0 < data["transmission"] < 1
    assert abs(data["norm_plus_absorbed"] - 1) < 1e-8
    assert cli_main(["measure", "harmonic-coherent"]) == 0
    assert "energy" in capsys.readouterr().out


def test_cli_sheet_and_demo(tmp_path: Path) -> None:
    assert cli_main(["sheet", "-o", str(tmp_path / "s.png")]) == 0
    assert (tmp_path / "s.png").exists()


def test_studio_payloads() -> None:
    payload = presets_payload()
    assert len(payload) == 6
    res = render_studio_payload({"preset": ["double-slit"], "k0": ["5.0"], "time": ["0.5"]})
    assert res["image_base64"]
    assert any(k == "INT |psi|^2" for k, _ in res["hud"])


def test_studio_http_server() -> None:
    server = create_studio_server("127.0.0.1", 0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode()
        assert "quantumwell studio" in html
        presets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/presets").read())
        assert len(presets) == 6
        data = json.loads(
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/render?preset=quantum-corral&time=0.3"
            ).read()
        )
        assert data["observables"]["norm"] == pytest.approx(1.0, abs=1e-9)
        with pytest.raises(urllib.error.HTTPError) as failure:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/render?preset=bad")
        failure.value.close()
        with pytest.raises(urllib.error.HTTPError) as failure:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/missing")
        failure.value.close()
    finally:
        server.shutdown()
        server.server_close()
