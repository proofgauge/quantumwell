"""Command-line interface for quantumwell."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from quantumwell.presets import PRESETS, list_presets
from quantumwell.renderer import (
    hud_lines,
    render_demo_gif,
    render_frame,
    render_proof_sheet,
    simulate,
)
from quantumwell.studio import serve_studio


def _add_physics_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--k0", type=float, default=None, help="Initial carrier momentum kx0.")
    p.add_argument("--v0", type=float, default=None, help="Barrier/wall height (or guide depth).")
    p.add_argument("--slit-spacing", type=float, default=None, help="Slit separation (MZ: arm offset).")
    p.add_argument("--sigma", type=float, default=None, help="Wavepacket width sigma.")
    p.add_argument("--dt", type=float, default=None, help="Time step.")
    p.add_argument("--time", type=float, default=None, help="Evolution time (default: preset snapshot).")


def _kw(args: argparse.Namespace) -> dict[str, float | None]:
    return {
        "k0": args.k0,
        "v0": args.v0,
        "slit_spacing": args.slit_spacing,
        "sigma": args.sigma,
        "dt": args.dt,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantumwell",
        description="CPU-only 2D time-dependent Schrodinger wavepacket simulator (split-step Fourier).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the 6 studio presets.")

    pr = sub.add_parser("render", help="Render a preset to a PNG image.")
    pr.add_argument("preset", choices=list(PRESETS))
    pr.add_argument("-o", "--output", default="quantumwell.png")
    _add_physics_flags(pr)
    pr.add_argument("--width", type=int, default=960)
    pr.add_argument("--height", type=int, default=540)

    pm = sub.add_parser("measure", help="Propagate a preset and print quantum observables.")
    pm.add_argument("preset", choices=list(PRESETS))
    _add_physics_flags(pm)
    pm.add_argument("--json", action="store_true", dest="as_json")

    pm.add_argument("--screen", action="store_true",
                    help="Include strip dwell density (--json with double-slit or mach-zehnder).")

    ps = sub.add_parser("sheet", help="Render the 3x2 proof sheet of all 6 presets.")
    ps.add_argument("-o", "--output", default="docs/proof-sheet.png")

    pd = sub.add_parser("demo", help="Render the 480x270 10 fps demo GIF (double slit + tunneling).")
    pd.add_argument("-o", "--output", default="docs/demo.gif")
    pd.add_argument("--frames", type=int, default=60)
    pd.add_argument("--fps", type=int, default=10)

    pst = sub.add_parser("studio", help="Launch the dark-mode local web studio.")
    pst.add_argument("--host", default="127.0.0.1")
    pst.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "measure" and args.screen and (
        not args.as_json or PRESETS[args.preset].detector_x is None
    ):
        parser.error("--screen requires --json and a preset with a detector")
    try:
        return _run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace) -> int:

    if args.command == "list":
        for p in list_presets():
            print(f"{p.key:20s}  t={p.snapshot:4.1f}  dt={p.dt:.3f}  {p.title}")
        return 0

    if args.command == "render":
        run = simulate(args.preset, until=args.time, capture=24 if PRESETS[args.preset].trail else 0, retain_frames=False, **_kw(args))
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        render_frame(run, args.width, args.height).save(out, format="PNG")
        print(f"Saved {out} | " + "  ".join(f"{k}={v}" for k, v in hud_lines(run)))
        return 0

    if args.command == "measure":
        run = simulate(args.preset, until=args.time, **_kw(args))
        sim = run.sim
        payload = {
            "preset": args.preset,
            "dt": sim.dt,
            "steps": sim.steps,
            **sim.observables().as_dict(),
        }
        if args.screen and run.detector is not None:
            payload["screen"] = {
                "x": run.preset.detector_x, "y": sim.grid.y.tolist(),
                "dwell_density": run.detector.tolist(),
                "dwell_time": float(run.detector.sum() * sim.grid.dy),
            }
        if args.as_json:
            payload["sampling"] = run.sampling()
            print(json.dumps(payload, indent=2, allow_nan=False))
        else:
            payload["initial_spectral_tail"] = run.sampling()["initial_spectral_tail"]
            print(f"Preset: {args.preset}")
            for k, v in payload.items():
                if k not in {"preset", "reflection", "transmission"}:
                    value = "-" if v is None else f"{v:.6g}"
                    print(f"  {k:20s} {value}")
        return 0

    if args.command == "sheet":
        out, hud = render_proof_sheet(args.output)
        print(f"Saved proof sheet to {out} ({len(hud)} presets)")
        for key, lines in hud.items():
            print(f"  {key:20s} " + "  ".join(f"{k}={v}" for k, v in lines))
        return 0

    if args.command == "demo":
        out = render_demo_gif(args.output, frames=args.frames, fps=args.fps)
        print(f"Saved demo GIF to {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")
        return 0

    if args.command == "studio":
        serve_studio(host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
