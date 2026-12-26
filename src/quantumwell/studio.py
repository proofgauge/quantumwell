"""Interactive dark-mode local web studio for quantumwell (stdlib HTTP server)."""

from __future__ import annotations

import base64
import io
import json
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from quantumwell.presets import get_preset, list_presets
from quantumwell.renderer import hud_lines, render_frame, simulate

STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>quantumwell studio - 2D Schrodinger Wavepacket Simulator</title>
<style>
:root { color-scheme: dark; }
  :root {
    --bg: #060810; --panel: #0d1220; --border: #23304a;
    --text: #e8eefa; --muted: #8c9ebe; --accent: #50dcff; --amber: #ffb85c;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100vh;
    display: flex; flex-direction: column;
  }
  header {
    padding: 14px 24px; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center; background: #090d18;
  }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.4px; }
  header span { color: var(--muted); font-size: 13px; font-family: ui-monospace, monospace; }
  main { display: grid; grid-template-columns: 310px 1fr; gap: 20px; padding: 20px 24px; flex: 1; }
  .controls {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px; display: flex; flex-direction: column; gap: 15px;
  }
  label { display: flex; flex-direction: column; gap: 6px; font-size: 13px; color: var(--muted); }
  label .row { display: flex; justify-content: space-between; color: var(--text); font-weight: 600; }
  select, input[type="range"] {
    width: 100%; background: #080c16; color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 8px;
  }
  input[type="range"] { padding: 0; accent-color: var(--accent); }
  button {
    background: linear-gradient(135deg, #0ea5e9, #50dcff); color: #05101f;
    border: none; border-radius: 8px; padding: 11px 14px; font-weight: 700; cursor: pointer; font-size: 14px;
  }
  button:disabled { opacity: 0.6; cursor: wait; }
  .viewport {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; display: flex; flex-direction: column; gap: 14px;
  }
  .metrics { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; }
  .card { background: #080c16; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .card .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .card .v { font-size: 18px; font-weight: 700; font-family: ui-monospace, monospace; color: var(--accent); margin-top: 4px; }
  #frame { width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #04060c; }
  .status { font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }
  .hint { font-size: 12px; color: var(--muted); line-height: 1.5; }

@media (max-width: 1100px) {
  header { flex-wrap: wrap; gap: 8px; padding: 14px; }
  main { grid-template-columns: minmax(0, 1fr); padding: 12px; gap: 12px; }
  main > *, label, input, select { min-width: 0; }
  .metrics { grid-template-columns: repeat(auto-fit, minmax(min(138px, 100%), 1fr)); }
  .card { overflow-wrap: anywhere; }
  .row { flex-wrap: wrap; }
  .controls, .viewport { padding: 12px; }
}
</style>
</head>
<body>
<header>
  <h1>quantumwell studio</h1>
  <span>2D TDSE &middot; Split-Step Fourier &middot; hue = arg(&psi;), brightness = |&psi;|&sup2;</span>
</header>
<main>
  <aside class="controls">
    <label><span class="row"><span>Preset</span></span><select id="preset"></select></label>
    <label>
      <span class="row"><span>Momentum k&#8320;</span><span id="k0Val">preset</span></span>
      <input id="k0" type="range" min="0" max="9" step="0.1" value="4" />
    </label>
    <label>
      <span class="row"><span>Wall height / guide depth</span><span id="v0Val">preset</span></span>
      <input id="v0" type="range" min="2" max="400" step="1" value="10" />
    </label>
    <label>
      <span class="row"><span>Slit spacing / arm offset</span><span id="slitVal">preset</span></span>
      <input id="slit" type="range" min="2" max="8" step="0.1" value="4" />
    </label>
    <label>
      <span class="row"><span>Wavepacket width &sigma;</span><span id="sigmaVal">preset</span></span>
      <input id="sigma" type="range" min="0.6" max="3.5" step="0.05" value="2" />
    </label>
    <label>
      <span class="row"><span>Time step &Delta;t</span><span id="dtVal">0.003</span></span>
      <input id="dt" type="range" min="0.001" max="0.01" step="0.0005" value="0.003" />
    </label>
    <label>
      <span class="row"><span>Evolution time</span><span id="timeVal">preset</span></span>
      <input id="time" type="range" min="0" max="1.6" step="0.05" value="1" />
    </label>
    <button id="runBtn">Propagate Wavepacket</button>
    <button id="resetBtn" style="background:#1b2740;color:var(--text)">Reset to Preset</button>
    <div id="status" class="status">Ready</div>
    <div class="hint">Units &#8463; = m = 1. Sliders marked "preset" use the preset value until moved.</div>
  </aside>
  <section class="viewport">
    <div class="metrics" id="metrics"></div>
    <img id="frame" alt="Quantum wavepacket render" />
  </section>
</main>
<script>
const ids = ["k0", "v0", "slit", "sigma", "dt", "time"];
const el = {};
ids.forEach(i => el[i] = document.getElementById(i));
const presetsEl = document.getElementById("preset");
const runBtn = document.getElementById("runBtn");
const statusEl = document.getElementById("status");
let presetMap = {};
let touched = {};

function syncLabels() {
  ids.forEach(i => {
    const v = Number(el[i].value);
    const txt = (i === "time") ? v.toFixed(2) + " x snapshot" : (i === "dt" ? v.toFixed(4) : v.toFixed(2));
    document.getElementById(i + "Val").textContent = el[i].disabled ? "n/a" : (touched[i] || i === "dt") ? txt : "preset";
  });
}

function applyPreset() {
  const p = presetMap[presetsEl.value];
  touched = {};
  if (p) {
    el.v0.disabled = p.v0 === null;
    el.slit.disabled = p.slit_spacing === null;
    el.k0.value = p.k0; el.v0.value = p.v0; el.slit.value = p.slit_spacing;
    el.sigma.value = p.sigma; el.dt.value = p.dt; el.time.value = 1;
  }
  syncLabels();
}

async function run() {
  runBtn.disabled = true;
  statusEl.textContent = "Solving 2D TDSE with split-step Fourier...";
  const q = new URLSearchParams({ preset: presetsEl.value, dt: el.dt.value, time: el.time.value });
  ["k0", "v0", "slit", "sigma"].forEach(i => { if (touched[i]) q.set(i, el[i].value); });
  const t0 = performance.now();
  const res = await fetch("/api/render?" + q.toString());
  const data = await res.json();
  if (data.error) { statusEl.textContent = "Error: " + data.error; runBtn.disabled = false; return; }
  document.getElementById("frame").src = "data:image/png;base64," + data.image_base64;
  const m = document.getElementById("metrics");
  m.innerHTML = "";
  data.hud.forEach(([k, v]) => {
    const c = document.createElement("div");
    c.className = "card";
    c.innerHTML = '<div class="k"></div><div class="v"></div>';
    c.children[0].textContent = k;
    c.children[1].textContent = v;
    if (k === "right / left") c.children[1].style.color = "var(--amber)";
    m.appendChild(c);
  });
  statusEl.textContent = "Solved in " + ((performance.now() - t0) / 1000).toFixed(2) + " s";
  runBtn.disabled = false;
}

presetsEl.addEventListener("change", () => { applyPreset(); run(); });
ids.forEach(i => el[i].addEventListener("input", () => { touched[i] = true; syncLabels(); }));
runBtn.addEventListener("click", run);
document.getElementById("resetBtn").addEventListener("click", () => { applyPreset(); run(); });

fetch("/api/presets").then(r => r.json()).then(list => {
  list.forEach(p => {
    presetMap[p.key] = p;
    const opt = document.createElement("option");
    opt.value = p.key;
    opt.textContent = p.title;
    presetsEl.appendChild(opt);
  });
  applyPreset();
  run();
});
</script>
</body>
</html>
"""


def presets_payload() -> list[dict[str, Any]]:
    out = []
    for p in list_presets():
        out.append(
            {
                "key": p.key,
                "title": p.title,
                "subtitle": p.subtitle,
                "k0": p.packet["kx0"],
                "v0": p.params.get("v0", p.params.get("depth")),
                "slit_spacing": p.params.get("slit_spacing", p.params.get("arm")),
                "sigma": p.packet["sigma"],
                "dt": p.dt,
                "snapshot": p.snapshot,
            }
        )
    return out


def _opt_float(q: dict[str, list[str]], key: str) -> float | None:
    if key not in q or q[key][0] == "":
        return None
    value = float(q[key][0])
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def render_studio_payload(q: dict[str, list[str]]) -> dict[str, Any]:
    key = q.get("preset", ["double-slit"])[0]
    p = get_preset(key)
    dt = _opt_float(q, "dt")
    if dt is not None and not 0.0005 <= dt <= 0.02:
        raise ValueError("Studio dt must lie between 0.0005 and 0.02")
    tf = _opt_float(q, "time")
    if tf is not None and not 0 <= tf <= 3:
        raise ValueError("Studio time multiplier must lie between 0 and 3")
    until = p.snapshot * tf if tf is not None else None
    run = simulate(
        p,
        until=until,
        capture=24 if p.trail else 0,
        retain_frames=False,
        k0=_opt_float(q, "k0"),
        v0=_opt_float(q, "v0"),
        slit_spacing=_opt_float(q, "slit"),
        sigma=_opt_float(q, "sigma"),
        dt=dt,
    )
    img = render_frame(run, 960, 540)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    o = run.sim.observables()
    return {
        "preset": key,
        "image_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "hud": hud_lines(run),
        "observables": o.as_dict(),
        "sampling": run.sampling(),
    }


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _send(self, body: bytes, ctype: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(json.dumps(payload).encode("utf-8"), "application/json", status)

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif url.path == "/api/presets":
            self._json(presets_payload())
        elif url.path == "/api/render":
            try:
                self._json(render_studio_payload(parse_qs(url.query)))
            except (KeyError, ValueError) as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        else:
            self._json({"error": "Not found"}, HTTPStatus.NOT_FOUND)


def create_studio_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def serve_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = create_studio_server(host=host, port=port)
    print(f"quantumwell studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
