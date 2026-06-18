"""
grid.py — Domain discretization with wavenumber arrays

Same idea as in the phasefield project but extended to 1D, 2D, 3D.
Precomputes k² and k⁴ for spectral methods.
"""

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


class Grid1D:
    def __init__(self, n, dx=1.0, device='cpu'):
        self.n = n
        self.dx = dx
        self.L = n * dx
        self.device = device
        xp = cp if device == 'gpu' else np

        k = xp.fft.fftfreq(n, d=dx) * 2 * xp.pi
        self.k = k
        self.k2 = k**2
        self.k4 = k**2 ** 2

    @property
    def shape(self):
        return (self.n,)


class Grid2D:
    def __init__(self, nx, ny=None, dx=1.0, dy=None, device='cpu'):
        self.nx = nx
        self.ny = ny if ny is not None else nx
        self.dx = dx
        self.dy = dy if dy is not None else dx
        self.Lx = nx * self.dx
        self.ly = self.ny * self.dy
        self.device = device
        xp = cp if device == 'gpu' else np

        kx = xp.fft.fftfreq(nx, d=dx) * 2 * xp.pi
        ky = xp.fft.fftfreq(self.ny, d=self.dy) * 2 * xp.pi
        self.kx, self.ky = xp.meshgrid(kx, ky, indexing='ij')
        self.k2 = self.kx**2 + self.ky**2
        self.k4 = self.k2**2

    @property
    def shape(self):
        return (self.nx, self.ny)


class Grid3D:
    def __init__(self, nx, ny=None, nz=None, dx=1.0, device='cpu'):
        self.nx = nx
        self.ny = ny if ny is not None else nx
        self.nz = nz if nz is not None else nx
        self.dx = dx
        self.device = device
        xp = cp if device == 'gpu' else np

        kx = xp.fft.fftfreq(nx, d=dx) * 2 * xp.pi
        ky = xp.fft.fftfreq(self.ny, d=dx) * 2 * xp.pi
        kz = xp.fft.fftfreq(self.nz, d=dx) * 2 * xp.pi
        self.kx, self.ky, self.kz = xp.meshgrid(kx, ky, kz, indexing='ij')
        self.k2 = self.kx**2 + self.ky**2 + self.kz**2
        self.k4 = self.k2**2

    @property
    def shape(self):
        return (self.nx, self.ny, self.nz)
