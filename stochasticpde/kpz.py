"""
kpz.py — KPZ (Kardar-Parisi-Zhang) equation solver

Solves: ∂h/∂t = ν∇²h + λ/2 |∇h|² + √(2D) η(x,t)

The KPZ equation describes the growth of an interface h(x,t).
It's one of the most studied equations in non-equilibrium statistical
mechanics because it has exact solutions in 1D and universal scaling
behavior in all dimensions.

The key observables:
- Interface width: W(t) = sqrt(<h²> - <h>²)
- Height-height correlation: C(r) = <(h(x+r) - h(x))²>
- Structure function: S_p(r) = <|h(x+r) - h(x)|^p>

The width grows as:
  W(t) ~ t^β  for t << L^z
  W(t) ~ L^α  for t >> L^z

where α is the roughness exponent, β is the growth exponent,
and z = α/β is the dynamic exponent.

In 1D, exact values: α = 1/2, β = 1/3, z = 3/2
In 2D, best numerical estimates: α ≈ 0.39, β ≈ 0.24, z ≈ 1.6
"""

import numpy as np
import os
import time as time_mod

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


class KPZ:
    def __init__(self, grid, nu=0.5, lam=1.0, D=1.0, device='cpu'):
        self.grid = grid
        self.nu = nu      # surface tension (linear term)
        self.lam = lam    # nonlinear coupling (λ/2 |∇h|²)
        self.D = D        # noise strength
        self.device = device
        self.xp = cp if device == 'gpu' else np

        self.h_hat = None
        self.time = 0.0
        self.step_count = 0

    def set_initial_condition(self, flat=True):
        xp = self.xp
        grid = self.grid

        if flat:
            self.h_hat = xp.zeros(grid.shape, dtype=xp.complex64)
        else:
            self.h_hat = xp.random.randn(*grid.shape).astype(xp.complex64) * 0.01

    def step(self, dt):
        """
        Advance one timestep.

        Semi-implicit scheme (implicit in ν∇², explicit in λ|∇h|²):
        ĥ(t+dt) = (ĥ(t) + dt * λ/2 * FFT(|∇h|²) + dŴ) / (1 + ν k² dt)

        The nonlinear term |∇h|² is computed in real space:
        |∇h|² = (∂h/∂x)² + (∂h/∂y)²
        """
        xp = self.xp
        grid = self.grid

        h_hat = self.h_hat

        # Compute gradient in Fourier space
        if hasattr(grid, 'kx'):  # 2D
            dh_dx_hat = 1j * grid.kx * h_hat
            dh_dy_hat = 1j * grid.ky * h_hat

            # Transform to real space
            dh_dx = xp.fft.ifft2(dh_dx_hat).real
            dh_dy = xp.fft.ifft2(dh_dy_hat).real

            # |∇h|² in real space
            grad_h_sq = dh_dx**2 + dh_dy**2

            # Transform back
            nonlinear_hat = xp.fft.fft2(grad_h_sq)
        else:  # 1D
            dh_dx_hat = 1j * grid.k * h_hat
            dh_dx = xp.fft.ifft(dh_dx_hat).real
            grad_h_sq = dh_dx**2
            nonlinear_hat = xp.fft.fft(grad_h_sq)

        # Stochastic forcing
        noise_hat = xp.random.randn(*grid.shape).astype(xp.complex64) + \
                    1j * xp.random.randn(*grid.shape).astype(xp.complex64)
        noise_hat *= np.sqrt(2 * self.D * dt)

        # Semi-implicit update
        denom = 1.0 + self.nu * grid.k2 * dt
        self.h_hat = (h_hat + dt * self.lam / 2 * nonlinear_hat + noise_hat) / denom

        # Zero mode (mean height) stays zero
        self.h_hat[0] = 0

        self.time += dt
        self.step_count += 1

    def compute_width(self):
        """
        Compute interface width W = sqrt(<h²> - <h>²).

        This is the standard measure of roughness.
        """
        xp = self.xp
        if hasattr(self.grid, 'kx'):
            h = xp.fft.ifft2(self.h_hat).real
        else:
            h = xp.fft.ifft(self.h_hat).real

        h_np = h.get() if self.device == 'gpu' else h
        return float(np.std(h_np))

    def compute_structure_function(self, p=2, max_r=None):
        """
        Compute p-th order structure function:
        S_p(r) = <|h(x+r) - h(x)|^p>

        This is computed efficiently using the FFT:
        <|h(x+r) - h(x)|^p> = <|∫_x^{x+r} ∇h dx'|^p>

        For p=2, this is related to the height-height correlation.
        """
        xp = self.xp
        grid = self.grid

        if hasattr(grid, 'kx'):
            h = xp.fft.ifft2(self.h_hat).real
        else:
            h = xp.fft.ifft(self.h_hat).real

        h_np = h.get() if self.device == 'gpu' else h
        n = h_np.shape[0]

        if max_r is None:
            max_r = n // 4

        sp = np.zeros(max_r)
        counts = np.zeros(max_r)

        # Direct computation (slow but correct)
        for r in range(1, max_r):
            if hasattr(grid, 'kx'):  # 2D
                dh = np.roll(h_np, -r, axis=0) - h_np  # shift in x
                sp[r] = np.mean(np.abs(dh)**p)
            else:  # 1D
                dh = np.roll(h_np, -r) - h_np
                sp[r] = np.mean(np.abs(dh)**p)
            counts[r] = 1

        return sp

    def measure_scaling(self, dt, n_steps=50000, n_realizations=10):
        """
        Measure KPZ scaling exponents α, β, z.

        Run multiple realizations, measure width vs time,
        fit power laws to extract exponents.
        """
        xp = self.xp
        grid = self.grid

        print(f"Measuring KPZ scaling: {grid}")
        print(f"  nu={self.nu}, lambda={self.lam}, D={self.D}")
        print(f"  {n_realizations} realizations, {n_steps} steps")
        print()

        width_history = []

        for real in range(n_realizations):
            self.set_initial_condition(flat=True)
            self.time = 0.0

            widths = []
            for step in range(n_steps):
                self.step(dt)
                if step % 100 == 0:
                    W = self.compute_width()
                    widths.append((self.time, W))

            width_history.append(widths)
            print(f"  realization {real+1}/{n_realizations} done")

        # Average width over realizations
        n_times = min(len(w) for w in width_history)
        times = np.array([width_history[0][i][0] for i in range(n_times)])
        avg_widths = np.mean(
            [[w[i][1] for i in range(n_times)] for w in width_history],
            axis=0
        )

        # Fit growth exponent β: W(t) ~ t^β for early times
        # Use times from 10% to 50% of total
        t_start = int(0.1 * n_times)
        t_end = int(0.5 * n_times)

        log_t = np.log(times[t_start:t_end])
        log_w = np.log(avg_widths[t_start:t_end] + 1e-30)

        # Linear fit in log-log space
        beta, _ = np.polyfit(log_t, log_w, 1)

        # Fit roughness exponent α: W(L) ~ L^α
        # Use saturation width at late times
        t_sat_start = int(0.8 * n_times)
        W_sat = np.mean(avg_widths[t_sat_start:])

        # For α, we'd need to run at different L values
        # For now, estimate from saturation
        L = min(grid.nx, grid.ny) if hasattr(grid, 'ky') else grid.n
        alpha_est = np.log(W_sat) / np.log(L) if W_sat > 0 else 0.0

        z = alpha_est / beta if beta > 0 else 0.0

        print(f"\nMeasured scaling exponents:")
        print(f"  beta (growth) = {beta:.3f} (1D exact: 0.333)")
        print(f"  alpha (rough) ~ {alpha_est:.3f} (1D exact: 0.5)")
        print(f"  z (dynamic)   ~ {z:.3f} (1D exact: 1.5)")

        return {
            'alpha': alpha_est,
            'beta': beta,
            'z': z,
            'times': times,
            'widths': avg_widths,
        }
