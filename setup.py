# stochasticpde
import numpy

setup(
    name="stochasticpde",
    version="0.1.0",
    description="Stochastic PDE solver with GPU ensemble Monte Carlo",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20",
        "scipy>=1.7",
    ],
    extras_require={
        "gpu": ["cupy-cuda12x>=12.0"],
    },
)
