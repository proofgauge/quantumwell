# quantumwell

CPU-only 2D **time-dependent Schrödinger equation** (TDSE) wavepacket simulator solved with the
**split-step Fourier method** (SSFM) in pure NumPy, with luminous complex-phase domain colouring,
live quantum observables, transmission / reflection probabilities, a CLI and a dark-mode local studio.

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
The probability removed by the absorber is accumulated and attributed to the reflection or
transmission side, so $R + T = 1$ holds even after outgoing packets leave the box.
Initial states are Gaussian wavepackets
$\psi_0 \propto \exp\!\big(-(x-x_0)^2/4\sigma^2 - (y-y_0)^2/4\sigma^2\big)\,e^{i(k_{x0}x + k_{y0}y)}$.

**Domain colouring:** hue encodes the quantum phase $\arg\psi(x,y)$, brightness encodes the
probability density $|\psi(x,y)|^2$ through a logarithmic tone map, and the potential $V(x,y)$ is
overlaid as translucent walls (or equipotential contours for smooth traps).

## Presets

| preset | description |
|---|---|
| `double-slit` | Gaussian packet diffracting through twin slits, interference fringes and a time-integrated detector-screen histogram |
| `quantum-tunneling` | Packet with $E < V_0$ hitting a barrier: standing-wave reflection plus an evanescently tunneled transmitted packet, live $T$ / $R$ |
| `quantum-corral` | Elliptical ring of repulsive atoms trapping standing-wave interference (STM quantum corral style) |
| `harmonic-coherent` | Anisotropic 2D harmonic trap with an oscillating coherent packet and Lissajous centroid trail |
| `coulomb-scattering` | Wavepacket deflected by a regularised attractive $1/r$ potential with diffraction rings |
| `mach-zehnder` | Attractive waveguide beam splitter / interferometer with a phase shifter in the lower arm |

## Install & usage

```bash
pip install .
quantumwell list
quantumwell render double-slit -o double-slit.png
quantumwell render quantum-tunneling --v0 14 --k0 4.2 -o tunneling.png
quantumwell measure quantum-tunneling --json
quantumwell sheet -o docs/proof-sheet.png
quantumwell demo -o docs/demo.gif
quantumwell studio --port 8765
```

`render` and `measure` accept `--k0`, `--v0`, `--slit-spacing`, `--sigma`, `--dt` and `--time`.

The studio (`quantumwell studio`) serves a dark-mode page on `127.0.0.1` with sliders for preset,
momentum $k_0$, barrier height $V_0$, slit spacing, wavepacket width $\sigma$, time step and
evolution time, plus live telemetry ($\int|\psi|^2$, $T/R$, $\langle E\rangle$, $\langle x\rangle$, $\Delta x$).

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
