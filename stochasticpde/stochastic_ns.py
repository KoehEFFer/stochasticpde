"""
stochastic_ns.py — Stochastic 2D Navier-Stokes solver

Solves: ∂u/∂t + (u·∇)u = ν∇²u - ∇p + √(2F_0) η(x,t)
        ∇·u = 0

where η is white-noise forcing at large scales (low k).

The velocity field is represented in Fourier space using the
stream function formulation:

    u = ∇ × (ψ ẑ)  →  û_x = i k_y ψ̂,  û_y = -i k_x ψ̂

This automatically satisfies ∇·u = 0 (incompressibility).

The vorticity ω = ∇ × u = ∇²ψ is the prognostic variable:

    ∂ω/∂t + u·∇ω = ν∇²ω + √(2F_0) η_ω

The nonlinear term u·∇ω is computed via the Jacobian:

    u·∇ω = ∂ψ/∂y ∂ω/∂x - ∂ψ/∂x ∂ω/∂y

This is computed in real space (pseudospectral method) and
transformed to Fourier space for the time stepping.

The forcing is applied at low wavenumbers (|k| < k_f) to inject
energy at large scales. This drives the inverse energy cascade
characteristic of 2D turbulence.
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


class StochasticNS:
    def __init__(self, grid, nu=0.001, forcing_scale=0.1, k_force=2.0, device='cpu'):
        self.grid = grid
        self.nu = nu
        self.forcing_scale = forcing_scale
        self.k_force = k_force  # forcing wavenumber
        self.device = device
        self.xp = cp if device == 'gpu' else np

        # Precompute wavenumber arrays
        self.kx = grid.kx
        self.ky = grid.ky
        self.k2 = grid.k2
        self.k4 = grid.k4

        # Forcing mask: only force at low k
        k_mag = xp.sqrt(self.k2) if (xp := self.xp) else np.sqrt(self.k2)
        self.forcing_mask = (k_mag < k_force) & (k_mag > 0)

        # Dealiasing mask (2/3 rule)
        k_max = grid.nx // 3
        self.dealias = (xp.abs(self.kx) < k_max) & (xp.abs(self.ky) < k_max)

        # State
        self.vort_hat = None
        self.time = 0.0
        self.step_count = 0

    def set_initial_condition(self, energy_spectrum='kolmogorov'):
        """
        Initialize vorticity field with a specified energy spectrum.

        'kolmogorov': E(k) ~ k^(-5/3) (2D inverse cascade)
        'enstrophy': E(k) ~ k^(-3) (2D forward cascade)
        'random': random phases, flat spectrum
        """
        xp = self.xp
        grid = self.grid

        k_mag = xp.sqrt(self.k2)
        k_safe = xp.where(k_mag > 0, k_mag, 1.0)

        if energy_spectrum == 'kolmogorov':
            # E(k) ~ k^(-5/3) → |ω̂|² ~ k^(1/3)
            amplitude = k_safe ** (1.0/6.0)  # sqrt of k^(1/3)
        elif energy_spectrum == 'enstrophy':
            # E(k) ~ k^(-3) → |ω̂|² ~ k^(-1)
            amplitude = k_safe ** (-0.5)
        else:
            amplitude = xp.ones_like(k_mag)

        # Random phases
        phases = xp.random.uniform(0, 2*np.pi, grid.shape)
        self.vort_hat = amplitude * xp.exp(1j * phases)

        # Zero mean
        self.vort_hat[0, 0] = 0

        # Dealias
        self.vort_hat *= self.dealias

    def _stream_function(self, vort_hat):
        """Compute stream function from vorticity: ψ̂ = -ω̂ / k²."""
        xp = self.xp
        k2_safe = xp.where(self.k2 > 0, self.k2, 1.0)
        return -vort_hat / k2_safe

    def _velocity(self, psi_hat):
        """Compute velocity from stream function: u = ∇ × (ψ ẑ)."""
        xp = self.xp
        ux_hat = 1j * self.ky * psi_hat
        uy_hat = -1j * self.kx * psi_hat
        return ux_hat, uy_hat

    def _nonlinear_term(self, vort_hat):
        """
        Compute the nonlinear term u·∇ω (advection of vorticity).

        In Fourier space: J(ψ, ω) = ∂ψ/∂y ∂ω/∂x - ∂ψ/∂x ∂ω/∂y

        Computed via pseudospectral method:
        1. Transform ψ̂ and ω̂ to real space
        2. Compute gradients in real space
        3. Multiply pointwise
        4. Transform back to Fourier space
        5. Dealias
        """
        xp = self.xp
        grid = self.grid

        psi_hat = self._stream_function(vort_hat)

        # Gradients in Fourier space
        dpsi_dx_hat = 1j * self.kx * psi_hat
        dpsi_dy_hat = 1j * self.ky * psi_hat
        dvort_dx_hat = 1j * self.kx * vort_hat
        dvort_dy_hat = 1j * self.ky * vort_hat

        # Transform to real space
        dpsi_dx = xp.fft.ifft2(dpsi_dx_hat).real
        dpsi_dy = xp.fft.ifft2(dpsi_dy_hat).real
        dvort_dx = xp.fft.ifft2(dvort_dx_hat).real
        dvort_dy = xp.fft.ifft2(dvort_dy_hat).real

        # Jacobian in real space
        jacobian = dpsi_dy * dvort_dx - dpsi_dx * dvort_dy

        # Transform back to Fourier space
        jacobian_hat = xp.fft.fft2(jacobian)

        # Dealias
        jacobian_hat *= self.dealias

        return jacobian_hat

    def _generate_forcing(self, dt):
        """Generate stochastic forcing at low wavenumbers."""
        xp = self.xp
        grid = self.grid

        # White noise in Fourier space
        noise_hat = xp.random.randn(*grid.shape) + \
                    1j * xp.random.randn(*grid.shape)

        # Only force at low k
        noise_hat *= self.forcing_mask

        # Normalize to inject energy at rate F_0
        # The forcing amplitude is sqrt(2 * F_0 * dt) per mode
        noise_hat *= np.sqrt(2 * self.forcing_scale * dt)

        return noise_hat

    def step(self, dt):
        """
        Advance one timestep using Euler-Maruyama with semi-implicit
        treatment of the viscous term.

        Semi-implicit (implicit in ν∇², explicit in nonlinear):
        ω̂(t+dt) = (ω̂(t) + dt * N̂(ω) + dŴ) / (1 + ν k² dt)

        where N̂ is the nonlinear term and dŴ is the stochastic forcing.
        """
        xp = self.xp

        vort_hat = self.vort_hat

        # Nonlinear term (explicit)
        nonlinear = self._nonlinear_term(vort_hat)

        # Stochastic forcing
        forcing = self._generate_forcing(dt)

        # Semi-implicit update
        denom = 1.0 + self.nu * self.k2 * dt
        self.vort_hat = (vort_hat + dt * nonlinear + forcing) / denom

        # Dealias
        self.vort_hat *= self.dealias

        self.time += dt
        self.step_count += 1

    def compute_energy(self):
        """Compute total kinetic energy: E = 1/2 ∫ |u|² dx."""
        xp = self.xp
        psi_hat = self._stream_function(self.vort_hat)
        ux_hat, uy_hat = self._velocity(psi_hat)

        energy_hat = 0.5 * (xp.abs(ux_hat)**2 + xp.abs(uy_hat)**2)
        return float(xp.sum(energy_hat))

    def compute_enstrophy(self):
        """Compute total enstrophy: Z = 1/2 ∫ ω² dx."""
        xp = self.xp
        return 0.5 * float(xp.sum(xp.abs(self.vort_hat)**2))

    def compute_spectrum(self):
        """
        Compute energy spectrum E(k) by radial averaging.

        E(k) = sum_{|k'| in [k, k+dk]} 1/2 |û(k')|²
        """
        xp = self.xp
        grid = self.grid

        psi_hat = self._stream_function(self.vort_hat)
        ux_hat, uy_hat = self._velocity(psi_hat)

        energy_density = 0.5 * (xp.abs(ux_hat)**2 + xp.abs(uy_hat)**2)

        k_mag = xp.sqrt(self.k2)
        k_max = int(xp.max(k_mag)) + 1

        spectrum = np.zeros(k_max)
        counts = np.zeros(k_max)

        k_mag_np = k_mag.get() if self.device == 'gpu' else k_mag
        ed_np = energy_density.get() if self.device == 'gpu' else energy_density

        for i in range(grid.nx):
            for j in range(grid.ny):
                k_bin = int(round(k_mag_np[i, j]))
                if k_bin < k_max:
                    spectrum[k_bin] += ed_np[i, j]
                    counts[k_bin] += 1

        # Average
        mask = counts > 0
        spectrum[mask] /= counts[mask]

        return spectrum

    def run_ensemble(self, n_realizations, n_steps, dt, save_every=None,
                      output_dir=None):
        """
        Run ensemble of realizations and compute statistics.
        """
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        xp = self.xp
        grid = self.grid

        # Storage for ensemble statistics
        energy_history = []
        enstrophy_history = []
        spectra = []

        print(f"Running stochastic NS ensemble: {grid}")
        print(f"  nu={self.nu}, F_0={self.forcing_scale}, k_f={self.k_force}")
        print(f"  {n_realizations} realizations, {n_steps} steps each")
        print()

        t0 = time_mod.time()

        for real in range(n_realizations):
            # Fresh initial condition
            self.set_initial_condition('kolmogorov')
            self.time = 0.0
            self.step_count = 0

            # Run one realization
            for step in range(n_steps):
                self.step(dt)

                if save_every and step % save_every == 0:
                    E = self.compute_energy()
                    Z = self.compute_enstrophy()
                    energy_history.append(E)
                    enstrophy_history.append(Z)

            # Compute final spectrum
            spec = self.compute_spectrum()
            spectra.append(spec)

            elapsed = time_mod.time() - t0
            print(f"  realization {real+1}/{n_realizations} | "
                  f"E={energy_history[-1]:.4f} | "
                  f"Z={enstrophy_history[-1]:.4f} | "
                  f"{elapsed:.1f}s elapsed")

        # Average spectrum
        avg_spectrum = np.mean(spectra, axis=0)

        print(f"\nDone: {n_realizations} realizations in {time_mod.time()-t0:.1f}s")

        return {
            'energy_history': energy_history,
            'enstrophy_history': enstrophy_history,
            'avg_spectrum': avg_spectrum,
        }
