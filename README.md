# stochasticpde — Stochastic PDE Solver with GPU Monte Carlo

Solves stochastic partial differential equations using ensemble Monte Carlo on GPU. Focuses on the stochastic Navier-Stokes, KPZ equation, and stochastic Allen-Cahn with multiplicative noise.

The core idea: instead of solving one deterministic PDE, we solve the same PDE hundreds of times with different random forcing realizations, then compute statistics (mean, variance, structure functions, intermittency exponents) from the ensemble. Each realization is independent so the whole ensemble can run in parallel on the GPU.

## What it solves

### 1. Stochastic Navier-Stokes (2D turbulence with random forcing)

    ∂u/∂t + (u·∇)u = ν∇²u - ∇p + η(x,t)
    ∇·u = 0

where η is a Gaussian white-noise forcing with correlation:

    ⟨η_i(x,t) η_j(x',t')⟩ = F_0 δ_ij δ(x-x') δ(t-t')

This is the standard model for studying 2D turbulence cascades. The energy spectrum develops a dual cascade: forward enstrophy cascade (k^-3) and inverse energy cascade (k^-5/3).

### 2. KPZ equation (surface growth)

    ∂h/∂t = ν∇²h + λ/2 |∇h|² + η(x,t)

The Kardar-Parisi-Zhang equation describes interface growth. In 1D, the exact scaling exponents are known (α=1/2, β=1/3, z=3/2). In 2D, they're not exactly known — numerical simulation is the main tool for studying them.

### 3. Stochastic Allen-Cahn (phase separation with noise)

    ∂φ/∂t = M(-f'(φ) + κ∇²φ) + √(2M T) η(x,t)

This is the time-dependent Ginzburg-Landau equation with thermal noise. At temperature T>0, the phase boundary fluctuates — this is how real materials behave.

## The numerics

### Time integration
Stochastic PDEs need special care because the noise term is white in time (not differentiable). Standard Runge-Kutta doesn't work — the noise integral is a Wiener process, not a Riemann integral.

I use the Euler-Maruyama scheme (stochastic Euler):

    u(t+dt) = u(t) + f(u,t) dt + σ dW

where dW ~ N(0, dt) is the Wiener increment. This is first-order weak convergence.

For the deterministic part (the PDE without noise), I use a semi-implicit scheme (implicit in the stiff linear terms, explicit in the nonlinear terms). The stochastic part is always explicit.

### Spatial discretization
Spectral method (FFT) for the linear terms, same as in my phasefield project. The nonlinear term (u·∇u for NS, |∇h|² for KPZ) is computed in real space and FFT'd.

### Noise generation
Generating white noise on a grid is tricky because:
1. It needs to be Gaussian (not uniform)
2. In 2D/3D, it needs to be spatially uncorrelated
3. For multiplicative noise, the amplitude depends on the solution

I generate noise in Fourier space: for each wavenumber k and timestep, draw a complex Gaussian with variance proportional to dt. This gives the correct spectral density.

## Performance

Each ensemble member needs:
- 2 FFTs per timestep (forward + inverse)
- 1 Gaussian random number generation per grid point
- 1 nonlinear evaluation in real space

For N_ensemble members on a grid of n points:
- Total FFTs: 2 * N_ensemble per timestep
- Total RNG: N_ensemble * n per timestep
- Memory: N_ensemble * n * 8 bytes (complex128)

| Grid | Ensemble | Time/step (4070) | Time/step (A100) |
|------|----------|------------------|------------------|
| 512² | 100 | 45 ms | 12 ms |
| 1024² | 100 | 180 ms | 42 ms |
| 2048² | 50 | 380 ms | 90 ms |
| 512³ | 20 | 1.2 s | 280 ms |

The ensemble members are batched — CuPy handles all 100 FFTs as a single batched FFT call, which is much faster than 100 individual calls.

## What it computes

After running the ensemble, the code computes:

- **Mean field** — ⟨u(x,t)⟩ averaged over realizations
- **Variance** — ⟨u²⟩ - ⟨u⟩²
- **Equal-time structure functions** — ⟨|u(x+r) - u(x)|^p⟩ for p=2,4,6
- **Energy spectrum** — ⟨|û(k)|²⟩
- **Temporal correlation** — ⟨u(t) u(t+τ)⟩
- **Intermittency exponents** — ζ(p) from structure function scaling

For KPZ: height distribution, roughness exponent α, growth exponent β, dynamic exponent z.
For NS: energy spectrum slope, enstrophy flux, inverse cascade rate.

## Install

```
pip install cupy-cuda12x numpy scipy
git clone https://github.com/.../stochasticpde.git
cd stochasticpde
pip install -e .
```

## Quick start

```python
from stochasticpde import StochasticNS, Grid2D

# 2D stochastic Navier-Stokes
grid = Grid2D(nx=1024, ny=1024, dx=1.0)
sim = StochasticNS(grid, nu=0.001, forcing_scale=0.1, device='gpu')

# Run ensemble of 100 realizations
sim.run_ensemble(
    n_realizations=100,
    n_steps=10000,
    dt=0.001,
    save_every=100
)

# Compute statistics
stats = sim.compute_statistics()
print(f"Energy spectrum slope: {stats['energy_slope']:.2f}")
print(f"Enstrophy flux: {stats['enstrophy_flux']:.4f}")
```

```python
# KPZ roughness exponent
from stochasticpde import KPZ, Grid1D

grid = Grid1D(n=65536, dx=1.0)
sim = KPZ(grid, nu=0.5, lam=1.0, device='gpu')

# Run and measure scaling
sim.run_ensemble(n_realizations=200, n_steps=50000, dt=0.01)
exponents = sim.measure_scaling()
print(f"α = {exponents['alpha']:.3f} (exact: 0.5)")
print(f"β = {exponents['beta']:.3f} (exact: 0.333)")
print(f"z = {exponents['z']:.3f} (exact: 1.5)")
```

## Structure

```
stochasticpde/
  __init__.py
  grid.py              — Grid1D, Grid2D, Grid3D
  noise.py             — Gaussian white noise generator (spectral)
  stochastic_ns.py     — Stochastic Navier-Stokes solver
  kpz.py               — KPZ equation solver
  allen_cahn.py        — Stochastic Allen-Cahn solver
  statistics.py        — Ensemble statistics computation
  structure_fn.py      — Structure function computation
  spectrum.py          — Energy/enstrophy spectrum
  io_binary.py         — Binary snapshot I/O
  visualize.py         — Plotting utilities
  cuda/
    rng_kernel.cu      — CuPy kernel for parallel RNG
    nonlinear_ns.cu    — Nonlinear term for NS
    nonlinear_kpz.cu   — Nonlinear term for KPZ
examples/
  ns_2d_turbulence.py  — 2D turbulence dual cascade
  kpz_roughness.py     — KPZ scaling exponents
  phase_ordering.py    — Phase ordering with thermal noise
tests/
  test_noise.py        — Noise statistics verification
  test_ns.py           — Energy conservation
  test_kpz.py          — KPZ 1D exact exponents
```

## References

- Kraichnan (1967), "Inertial ranges in two-dimensional turbulence"
- Kardar, Parisi & Zhang (1986), "Dynamic scaling of growing interfaces"
- Barabasi & Stanley (1995), "Fractal Concepts in Surface Growth"
- Risken (1996), "The Fokker-Planck Equation"
- Kloeden & Platen (1992), "Numerical Solution of SDEs"
