"""Domain-coloured rendering of 2D quantum wavepackets with telemetry HUD."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from quantumwell.physics import Schrodinger2D
from quantumwell.presets import PRESETS, Preset, build_simulation, get_preset

_SANS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_MONO = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]

BG = (6, 8, 16)
PANEL = (11, 15, 28)
TEXT = (232, 238, 250)
MUTED = (140, 158, 190)
ACCENT = (80, 220, 255)
AMBER = (255, 184, 92)
WALL = np.array([214.0, 222.0, 238.0])
WELL = np.array([46.0, 96.0, 150.0])


def font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _MONO if mono else _SANS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    h6 = (h % 1.0) * 6.0
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def domain_colour(psi: np.ndarray, V: np.ndarray, ref: float | None = None, gamma: float = 0.36) -> np.ndarray:
    """Hue = arg(psi), brightness = |psi|^2 (tone-mapped); potential walls overlaid."""
    rho = np.abs(psi) ** 2
    scale = ref if ref is not None else float(np.percentile(rho, 99.75))
    # logarithmic tone map: keeps faint tunnelling / diffraction tails luminous
    ratio = np.clip(rho / max(scale, 1e-300), 0.0, None)
    c = 40.0
    val = np.clip(np.log1p(c * ratio) / np.log1p(c), 0.0, 1.0)
    val = 0.025 + 0.975 * val
    hue = (np.angle(psi) + np.pi) / (2.0 * np.pi)
    sat = 0.95 * np.clip(val * 1.5, 0.0, 1.0)
    rgb = hsv_to_rgb(hue, sat, val) * 255.0

    vmax = float(np.percentile(V, 99.5))
    if V.min() < -1e-9:
        well = np.clip(-V / -float(V.min()), 0.0, 1.0)
        a = (0.45 * well)[..., None]
        rgb = rgb * (1 - a) + WELL * a
        edge = np.hypot(*np.gradient(well))
        e = np.clip(edge * 3.0, 0, 1)[..., None]
        rgb = rgb * (1 - 0.55 * e) + np.array([130.0, 205.0, 255.0]) * 0.55 * e
    if vmax > 1e-9:
        wall = np.clip(V / vmax, 0.0, 1.0)
        if V.min() >= -1e-6 and float(np.median(V)) > 0.2 * vmax:
            # smooth confining bowl (e.g. harmonic trap): equipotential contours only
            lv = (V / vmax * 14.0) % 1.0
            line = np.clip(1.0 - np.minimum(lv, 1.0 - lv) * 12.0, 0.0, 1.0) * np.clip(wall * 3, 0, 1)
            a = (0.22 * line)[..., None]
            rgb = rgb * (1 - a) + np.array([150.0, 170.0, 210.0]) * a
        else:
            a = (0.70 * wall**0.7)[..., None]
            rgb = rgb * (1 - a) + WALL * a
    return np.clip(rgb, 0, 255).astype(np.uint8)[::-1]


@dataclass
class Run:
    preset: Preset
    sim: Schrodinger2D
    frames: list[tuple[float, np.ndarray]] = field(default_factory=list)
    detector: np.ndarray | None = None
    trail: list[tuple[float, float]] = field(default_factory=list)
    ref: float | None = None

    def sampling(self) -> dict:
        """Reproduce the grid and packet. Estimate spectral loss before sampling."""
        grid = self.sim.grid
        packet = self.sim.packet
        # The continuum Gaussian has momentum standard deviation 1/(2 sigma).
        # Integrate the two tails analytically on each independent axis.
        bounds = {}
        tails = []
        for axis, spacing in (("x", grid.dx), ("y", grid.dy)):
            limit = math.pi / spacing
            bounds[axis] = limit
            carrier = packet.get(f"k{axis}0", 0.0)
            sigma = packet.get("sigma_y", packet["sigma"]) if axis == "y" else packet["sigma"]
            tails.append(sum(
                0.5 * math.erfc(math.sqrt(2) * sigma * (limit + sign * carrier))
                for sign in (-1, 1)
            ))
        return {
            "grid": dict(self.preset.grid), "dx": grid.dx, "dy": grid.dy,
            "packet": dict(packet), "parameters": dict(self.sim.params),
            "nyquist": bounds,
            "initial_spectral_tail": tails[0] + tails[1] - tails[0] * tails[1],
        }


def simulate(
    preset: Preset | str,
    until: float | None = None,
    capture: int = 0,
    k0: float | None = None,
    v0: float | None = None,
    slit_spacing: float | None = None,
    sigma: float | None = None,
    dt: float | None = None,
    on_frame: Callable[[Run], None] | None = None,
    retain_frames: bool = True,
) -> Run:
    """Sample the evolving state. A callback consumes each live frame instead of storing it."""
    p = get_preset(preset) if isinstance(preset, str) else preset
    t_end = p.snapshot if until is None else until
    if not math.isfinite(t_end) or t_end < 0:
        raise ValueError("Evolution time must be finite and nonnegative")
    if not isinstance(capture, (int, np.integer)) or capture < 0:
        raise ValueError("Capture count must be nonnegative")
    sim = build_simulation(p, k0=k0, v0=v0, slit_spacing=slit_spacing, sigma=sigma, dt=dt)
    run = Run(preset=p, sim=sim)
    g = sim.grid
    if p.detector_x is not None:
        cols = np.abs(g.x - p.detector_x) < 0.35
        if not cols.any():
            raise ValueError("No grid point lies in the detector strip")

        def strip_density() -> np.ndarray:
            return (np.abs(sim.psi[:, cols]) ** 2).sum(axis=1) * g.dx

        run.detector = np.zeros(g.ny)
        previous = strip_density()
    steps = t_end / sim.dt
    if not math.isfinite(steps):
        raise ValueError("Requested step count is too large")
    nearest = round(steps)
    if math.isclose(steps, nearest, rel_tol=1e-14):
        full, tail = nearest, 0.0
    else:
        full = math.floor(steps)
        tail = t_end - full * sim.dt
    total = full + int(tail > 0)
    samples = {total} if capture == 1 else set(
        np.rint(np.linspace(0, total, min(capture, total + 1))).astype(int)
    )
    if on_frame is not None:
        run.ref = float(np.percentile(sim.probability(), 99.75))
    for index in range(total + 1):
        if index:
            delta = tail if index > full else sim.dt
            sim.step(dt=tail if index > full else None)
            if run.detector is not None:
                current = strip_density()
                run.detector += (previous + current) * (0.5 * delta)
                previous = current
        if index in samples:
            if p.trail:
                o = sim.observables()
                if o.x_mean is not None and o.y_mean is not None:
                    run.trail.append((o.x_mean, o.y_mean))
            if on_frame is not None:
                on_frame(run)
            elif retain_frames:
                run.frames.append((sim.time, sim.psi.copy()))
    run.ref = float(np.percentile(sim.probability(), 99.75))
    return run


def hud_lines(run: Run) -> list[tuple[str, str]]:
    o = run.sim.observables()
    lines = [
        ("t", f"{o.time:.5g}"),
        ("INT |psi|^2", f"{o.norm:.6f}"),
        ("<E> live", f"{o.energy:.3f}" if o.energy is not None else "-"),
        ("<x>, <y>", f"{o.x_mean:+.2f}, {o.y_mean:+.2f}" if o.norm else "-"),
        ("Dx, Dy", f"{o.dx:.2f}, {o.dy:.2f}" if o.norm else "-"),
    ]
    if run.preset.absorber:
        lines.insert(2, ("absorbed", f"{o.absorbed:.6f}"))
    if o.split_x is not None:
        lines[-1] = ("right / left", f"{o.transmission:.3f} / {o.reflection:.3f}")
    return lines


def _draw_histogram(draw: ImageDraw.ImageDraw, run: Run, box: tuple[int, int, int, int], s: float) -> None:
    x0, y0, x1, y1 = box
    sim = run.sim
    g = sim.grid
    p = run.preset
    draw.rectangle(box, fill=PANEL, outline=(40, 52, 80))
    f = font(max(8, int(11 * s)), mono=True)
    if p.detector_x is not None and run.detector is not None:
        vals = run.detector / max(run.detector.max(), 1e-300)
        label = "dwell D(y)"
        vertical = True
    else:
        prof = (np.abs(sim.psi) ** 2).sum(axis=0)
        vals = prof / max(prof.max(), 1e-300)
        label = "marginal P(x)"
        vertical = False
    draw.text((x0 + 6 * s, y0 + 4 * s), label, fill=MUTED, font=f)
    top = y0 + int(20 * s)
    if vertical:
        h = y1 - top - 4
        n = len(vals)
        step = h / n
        for i, v in enumerate(vals):
            yy = top + h - (i + 0.5) * step
            w = v * (x1 - x0 - 12 * s)
            col = (120, 230, 255) if v < 0.85 else (255, 240, 200)
            draw.line([(x0 + 5 * s, yy), (x0 + 5 * s + w, yy)], fill=col, width=max(1, int(np.ceil(step))))
    else:
        w = x1 - x0 - 12 * s
        h = y1 - top - 6 * s
        n = len(vals)
        pts = [(x0 + 6 * s + i * w / (n - 1), top + h - v * h) for i, v in enumerate(vals)]
        draw.polygon([(x0 + 6 * s, top + h), *pts, (x1 - 6 * s, top + h)], fill=(26, 70, 100))
        draw.line(pts, fill=(120, 230, 255), width=max(1, int(2 * s)))
        if p.split is not None:
            sx = x0 + 6 * s + (p.split[1] - g.x_min) / (g.x_max - g.x_min) * w
            draw.line([(sx, top), (sx, top + h)], fill=AMBER, width=1)


def render_frame(
    run: Run,
    width: int = 960,
    height: int = 540,
    psi: np.ndarray | None = None,
    compact: bool = False,
) -> Image.Image:
    """Compose field, histogram and HUD into one image."""
    p = run.preset
    sim = run.sim
    s = min(width / 960, height / 540)
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    header = int(48 * s)
    footer = int(60 * s)
    side = int(width * 0.18)
    fx0, fy0 = int(10 * s), header
    fx1, fy1 = width - side - int(16 * s), height - footer
    field = domain_colour(sim.psi if psi is None else psi, sim.V, ref=run.ref)
    fim = Image.fromarray(field).resize((fx1 - fx0, fy1 - fy0), Image.Resampling.LANCZOS)
    img.paste(fim, (fx0, fy0))
    draw.rectangle([fx0, fy0, fx1 - 1, fy1 - 1], outline=(40, 52, 80))

    g = sim.grid
    if run.trail:
        pts = [
            (
                fx0 + (x - g.x_min) / (g.x_max - g.x_min) * (fx1 - fx0),
                fy1 - (y - g.y_min) / (g.y_max - g.y_min) * (fy1 - fy0),
            )
            for x, y in run.trail
        ]
        if len(pts) > 1:
            draw.line(pts, fill=(255, 255, 255), width=1)
    if p.detector_x is not None:
        dxp = fx0 + (p.detector_x - g.x_min) / (g.x_max - g.x_min) * (fx1 - fx0)
        for yy in range(fy0 + 2, fy1 - 2, 8):
            draw.line([(dxp, yy), (dxp, yy + 4)], fill=(255, 210, 120), width=1)

    hx0 = width - side - int(4 * s)
    _draw_histogram(draw, run, (hx0, fy0, width - int(10 * s), fy1), s)

    ft = font(max(10, int(21 * s)))
    fs = font(max(8, int(12 * s)))
    tx = int(12 * s)
    draw.text((tx, int(5 * s)), p.title, fill=TEXT, font=ft)
    tw = draw.textlength(p.title, font=ft)
    if compact:
        draw.text((tx + tw + int(14 * s), int(14 * s)), p.key, fill=MUTED, font=font(10, mono=True))
    else:
        sx = tx + tw + int(16 * s)
        avail = width - sx - int(12 * s)
        sub = p.subtitle
        while sub and draw.textlength(sub, font=fs) > avail:
            sub = sub[:-2]
        if sub != p.subtitle:
            sub = sub.rstrip(" ,;") + "..."
        draw.text((sx, int(13 * s)), sub, fill=MUTED, font=fs)
    fm = font(max(8, int(12 * s)), mono=True)
    fv = font(max(9, int(15 * s)), mono=True)
    lines = hud_lines(run)
    cw = (width - int(20 * s)) / len(lines)
    yb = height - footer + int(6 * s)
    for i, (k, v) in enumerate(lines):
        x = int(10 * s + i * cw)
        draw.text((x, yb), k, fill=MUTED, font=fm)
        draw.text((x, yb + int(16 * s)), v, fill=AMBER if k == "right / left" else ACCENT, font=fv)
    return img


def render_preset_frame(preset: str, width: int = 960, height: int = 540, **kw: float) -> Image.Image:
    run = simulate(preset, capture=24 if get_preset(preset).trail else 0, retain_frames=False, **kw)
    return render_frame(run, width, height)


def render_proof_sheet(path: str | Path, tile_w: int = 800, tile_h: int = 450) -> tuple[Path, dict[str, list[tuple[str, str]]]]:
    sheet = Image.new("RGB", (tile_w * 3 + 8, tile_h * 2 + 8), (3, 4, 9))
    hud: dict[str, list[tuple[str, str]]] = {}
    for i, key in enumerate(PRESETS):
        run = simulate(key, capture=24 if PRESETS[key].trail else 0, retain_frames=False)
        tile = render_frame(run, tile_w, tile_h)
        hud[key] = hud_lines(run)
        sheet.paste(tile, (4 + (i % 3) * tile_w, 4 + (i // 3) * tile_h))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG", optimize=True)
    return out, hud


def render_demo_gif(
    path: str | Path, frames: int = 60, fps: int = 10, width: int = 480, height: int = 270
) -> Path:
    """Double-slit diffraction followed by barrier tunneling, 480x270."""
    seq: list[Image.Image] = []
    if frames < 2 or fps <= 0:
        raise ValueError("Use at least two frames and a positive frame rate")

    def append_frame(run: Run) -> None:
        seq.append(render_frame(run, width, height, compact=True))

    half = frames // 2
    for key, count in (("double-slit", half), ("quantum-tunneling", frames - half)):
        simulate(key, until=PRESETS[key].duration, capture=count, on_frame=append_frame)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = [im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in seq]
    pal[0].save(
        out,
        save_all=True,
        append_images=pal[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    return out
