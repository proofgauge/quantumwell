# quantumwell

CPU-only 2D **time-dependent Schrödinger equation** (TDSE) wavepacket simulator solved with the
**split-step Fourier method** (SSFM) in pure NumPy, with luminous complex-phase domain colouring,
live quantum observables, a finite-time probability budget, a CLI and a dark-mode local studio.

![demo](docs/demo.gif)

![proof sheet](docs/proof-sheet.png)

## Physics

In natural units $\hbar = m = 1$ the 2D TDSE reads

$$
i\,\partial_t \psi(x,y,t) = \hat H \psi = \left[-\tfrac12 \nabla^2 + V(x,y)\right]\psi .
$$

Each time step is advanced with the second-order unitary Strang splitting

$$
\psi(t+\Delta t) = e^{-i V \Delta t / 2\hbar}\;
\mathcal F^{-1}\!\left[e^{-i \hbar k^2 \Delta t / 2m}\;
\mathcal F\!\left[e^{-i V \Delta t / 2\hbar}\,\psi(t)\right]\right],
$$

where $\mathcal F$ is the 2D FFT. Because every factor is unitary, the total probability
$\iint |\psi|^2\,dx\,dy = 1$ is preserved to round-off on closed or periodic domains, and the
energy expectation $\langle E\rangle = \langle T\rangle + \langle V\rangle$ is conserved up to the
splitting error. The kinetic energy is evaluated spectrally,
$\langle T\rangle = \sum_k \tfrac{\hbar^2 k^2}{2m}\,|\tilde\psi_k|^2 / \sum_k |\tilde\psi_k|^2$.

Open scattering domains add a smooth imaginary absorbing potential $-iW(x,y)$ near the edges.
Each half step removes the fraction $1-\exp(-W\Delta t/\hbar)$ of the density at that cell.
The HUD separates the live norm from this accumulated loss. Mean position, widths and energy
describe the surviving wave and are undefined (JSON `null`) if it disappears entirely.
The absorber reduces periodic wraparound but cannot perfectly emulate an infinite domain.
Check convergence by reducing the step and increasing grid resolution and box size.

Initial states are Gaussian wavepackets
$\psi_0 \propto \exp\!\big(-(x-x_0)^2/4\sigma_x^2 - (y-y_0)^2/4\sigma_y^2\big)\,e^{i(k_{x0}x + k_{y0}y)}$.

**Domain colouring:** hue encodes the quantum phase $\arg\psi(x,y)$, brightness encodes the
probability density $|\psi(x,y)|^2$ through a logarithmic tone map, and the potential $V(x,y)$ is
overlaid as translucent walls (or equipotential contours for smooth traps).

## Check the initial spatial resolution

```bash
quantumwell measure quantum-tunneling --time 0 --k0 25 --json
```

The sampling block records the grid, effective packet and potential inputs.
Here the grid spacing is 0.125, so the x carrier must satisfy
`|kx0| < π / 0.125 ≈ 25.133`. Higher carriers alias to another frequency
and are rejected. The packet also has spectral width. For this deliberately
under-resolved example, `sampling.initial_spectral_tail` is about 0.245.
Roughly 24.5% of the ideal Gaussian's momentum probability lies outside the
grid's Nyquist rectangle. A normalized sampled state can still have this error.

The estimate integrates independent Gaussian momentum densities with standard
deviations `1/(2 σx)` and `1/(2 σy)`. It describes only the initial continuum
packet. It cannot detect boundary truncation or frequencies generated later by
the potential. Refine the spatial grid and compare observables before drawing
conclusions. Reducing only the timestep leaves the spatial bound unchanged.

For a final still with a trail, use `simulate(..., capture=24, retain_frames=False)`.
This keeps the sampled positions and avoids retaining the intermediate complex
wavefunctions. The default Python API retains requested frames as before.

## Presets

| preset | description |
|---|---|
| `double-slit` | Gaussian packet diffracting through twin slits, interference fringes and a time-integrated strip dwell density |
| `quantum-tunneling` | Smooth barrier scattering. The default packet has mean energy below the nominal barrier height |
| `quantum-corral` | Elliptical ring of repulsive atoms trapping standing-wave interference (STM quantum corral style) |
| `harmonic-coherent` | Coherent packet with $\sigma_i = 1/\sqrt{2\omega_i}$ in an anisotropic trap. A custom width can produce squeezing |
| `coulomb-scattering` | Wavepacket deflected by a regularised attractive $1/r$ potential with diffraction rings |
| `mach-zehnder` | Attractive waveguide beam splitter / interferometer with a phase shifter in the lower arm |

## Install & usage

```bash
pip install .
quantumwell list
quantumwell render double-slit -o double-slit.png
quantumwell render quantum-tunneling --v0 14 --k0 4.2 -o tunneling.png
quantumwell measure quantum-tunneling --json
quantumwell measure quantum-tunneling --time 0 --json
quantumwell measure double-slit --time 4.6 --json --screen > screen.json
quantumwell sheet -o docs/proof-sheet.png
quantumwell demo -o docs/demo.gif
quantumwell studio --port 8765
```

`render` and `measure` accept `--k0`, `--v0`, `--slit-spacing`, `--sigma`, `--dt` and `--time`.
Only walls and waveguides accept height or depth changes. Spacing sets the distance
between slit centres, or the offset of each interferometer arm from the central axis.
Studio disables controls with no effect. The CLI reports an error for such overrides.

The studio (`quantumwell studio`) serves a dark-mode page on `127.0.0.1` with sliders for preset,
momentum $k_0$, barrier height $V_0$, slit spacing, wavepacket width $\sigma$, time step and
evolution time. Studio time is a multiple of the preset snapshot time. CLI time is absolute.
Zero returns the initial state. A final shorter step reaches targets between regular steps.

## Reading measurements

For a quick check, run `quantumwell measure quantum-tunneling --time 0.01 --dt 0.003 --json`.
Expect four steps, a final time of 0.01, and a `probability_error` near zero. This residual is
`norm + absorbed - initial_norm` and also works for custom initial states with a non-unit norm.

- **Barrier**. `left_probability` and `right_probability` include live and absorbed probability on
  each side of `split_x` (the boundary belongs to the right). Initially the incident packet is
  on the left. Only interpret the sides as reflected and transmitted after separation.
  The old JSON keys `reflection` and `transmission` remain aliases on split domains, and remain
  zero on unsplit domains where the new keys are `null`.
- **Plane-wave check**. `transmission_coefficient_1d(10, 10, 1)` gives $1/6$ because the exact
  threshold limit for a sharp barrier is $[1+m V_0 L^2/(2\hbar^2)]^{-1}$. A finite packet
  has a spread of energies, and the rendered barrier has smooth edges. The two experiments
  need not give the same result.
- **Double slit and interferometer**. `--screen` exports `screen.y`, `screen.dwell_density` and their spatial
  integral `screen.dwell_time`. The strip measures how long probability stays nearby.
  It counts repeated visits and does not model absorption, particle detections or outgoing flux.

$$
D(y_j)=\int_0^t \sum_{|x_i-x_d|<0.35}|\psi(x_i,y_j,t')|^2\,\Delta x\,dt'.
$$

Every propagation step contributes a trapezoid, independently of the frame rate.
The graph scales to the current peak. JSON exports unscaled data so
$\sum_j D(y_j)\,\Delta y$ is in time units and is bounded by the elapsed time for a unit packet.
With the default double slit the free flight estimate to the strip is $25/6$.
The snapshot at 4.6 shows five prominent fringes and a dwell time of about 0.02064.
Use `--time 3.2` for the earlier wavefront.

## Layout

```
src/quantumwell/physics.py    grid, potentials, SSFM propagator, observables, absorber bookkeeping
src/quantumwell/presets.py    declarative table of the six presets
src/quantumwell/renderer.py   domain colouring, histograms, HUD, proof sheet, demo GIF
src/quantumwell/cli.py        command-line interface
src/quantumwell/studio.py     stdlib HTTP studio
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT (c) 2026 proofgauge

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `quantumwell studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```

## GIF timing and export

Use `demo --fps 24` for a 24 fps timeline. The default is 10 fps. Accepted rates
are integers from 1 to 100. GIF stores time in 10 ms units. Rounding each frame
boundary keeps the cumulative error within 5 ms. For example, six frames at
24 fps take 250 ms. Identical frames may merge. Some viewers impose a longer
minimum delay, especially above 50 fps.

The encoder writes a temporary GIF alongside the destination, then replaces
the target once encoding succeeds. Use a regular file, allow room for the new
GIF and avoid concurrent writers. The frames are still held in memory.

Run `python -m pytest -q tests/test_gif_output.py` for the export checks.
