"""
noise.py — Gaussian white noise generation for stochastic PDEs

Generating spatially correlated noise on a GPU grid is trickier
than it sounds. The naive approach — fill a grid with random numbers —
gives the wrong spectral density because the grid spacing determines
the noise amplitude.

The correct approach for white noise with correlation:

    ⟨η(x) η(x')⟩ = δ(x - x')

is to generate in Fourier space:

    η̂(k) = sqrt(2D/dt) * (ξ_r + i ξ_i) / sqrt(dx^d)

where ξ_r, ξ_i ~ N(0,1) are independent Gaussians, D is the noise
strength, dt is the timestep, dx^d is the volume element, and d is
the spatial dimension.

This ensures the correct continuum limit: as dx → 0, the noise
variance per grid point grows as 1/dx^d, but the total noise
integral stays finite.

For multiplicative noise η(x,t) * g(u), we generate the noise
field first, then multiply by the state-dependent amplitude g(u).
"""

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


def white_noise_1d(n, dx, dt, D=1.0, device='cpu'):
    """
    Generate 1D white noise field.

    Returns noise with correct spectral density:
    ⟨η̂(k) η̂*(k')⟩ = 2D * δ(k-k') / (dt * dx)

    In Fourier space, each mode gets independent real and imaginary
    parts drawn from N(0, sqrt(D/(dt*dx))).
    """
    xp = cp if device == 'gpu' else np

    # Generate in Fourier space
    # For rfft, the output has n//2+1 complex values
    # The variance needs to account for the one-sided spectrum
    sigma = np.sqrt(D / (dt * dx))

    noise_hat = sigma * (xp.random.randn(n).astype(xp.float32) +
                          1j * xp.random.randn(n).astype(xp.float32))

    # Transform to real space
    noise = xp.fft.ifft(noise_hat).real

    return noise


def white_noise_2d(nx, ny, dx, dy, dt, D=1.0, device='cpu'):
    """
    Generate 2D white noise field.

    Each Fourier mode gets independent complex Gaussian noise.
    The normalization ensures the correct continuum limit.
    """
    xp = cp if device == 'gpu' else np

    sigma = np.sqrt(D / (dt * dx * dy))

    noise_hat = sigma * (xp.random.randn(nx, ny).astype(xp.float32) +
                          1j * xp.random.randn(nx, ny).astype(xp.float32))

    noise = xp.fft.ifft2(noise_hat).real

    return noise


def white_noise_3d(nx, ny, nz, dx, dt, D=1.0, device='cpu'):
    """Generate 3D white noise field."""
    xp = cp if device == 'gpu' else np

    sigma = np.sqrt(D / (dt * dx**3))

    noise_hat = sigma * (xp.random.randn(nx, ny, nz).astype(xp.float32) +
                          1j * xp.random.randn(nx, ny, nz).astype(xp.float32))

    noise = xp.fft.ifftn(noise_hat).real

    return noise


def wiener_increment_2d(nx, ny, dx, dy, dt, D=1.0, device='cpu'):
    """
    Generate a Wiener increment dW for 2D stochastic PDE.

    dW = sqrt(2D * dt) * η(x) * dx * dy

    This is the discrete approximation to the stochastic integral
    ∫ η(x,t) dt which converges to a Wiener process.

    The factor dx*dy converts from "noise per unit area" to
    "noise per grid cell".
    """
    xp = cp if device == 'gpu' else np

    # Generate standard Gaussian noise
    dW = xp.random.randn(nx, ny).astype(xp.float32)

    # Scale to correct variance
    # Var(dW) = 2D * dt * dx * dy for each grid cell
    dW *= np.sqrt(2 * D * dt * dx * dy)

    return dW


def colored_noise_2d(nx, ny, dx, dy, dt, D=1.0, correlation_length=1.0,
                      device='cpu'):
    """
    Generate spatially correlated (colored) noise.

    Instead of delta-correlated white noise, this generates noise
    with a Gaussian correlation function:

    ⟨η(x) η(x')⟩ = D / (2π ξ²) * exp(-|x-x'|² / (2ξ²))

    where ξ is the correlation length.

    In Fourier space, this has a Gaussian envelope:
    ⟨|η̂(k)|²⟩ = D * exp(-k² ξ² / 2)

    This is used for noise with finite spatial correlation
    (e.g., turbulent forcing at a specific scale).
    """
    xp = cp if device == 'gpu' else np

    # Generate white noise in Fourier space
    white_hat = xp.random.randn(nx, ny).astype(xp.float32) + \
                1j * xp.random.randn(nx, ny).astype(xp.float32)

    # Apply correlation filter
    kx = xp.fft.fftfreq(nx, d=dx) * 2 * xp.pi
    ky = xp.fft.fftfreq(ny, d=dy) * 2 * xp.pi
    KX, KY = xp.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2

    # Gaussian filter in Fourier space
    filter_hat = xp.exp(-K2 * correlation_length**2 / 2)

    # Apply filter and normalize
    colored_hat = white_hat * xp.sqrt(filter_hat)

    # Transform to real space
    noise = xp.fft.ifft2(colored_hat).real

    # Scale to correct amplitude
    sigma = np.sqrt(D / (dt * dx * dy))
    noise *= sigma

    return noise
