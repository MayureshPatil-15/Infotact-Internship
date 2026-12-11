"""Aero Twin — Member 3: Data Ingestion & Meshing Package.

30-day modular Scientific Machine Learning (SciML) data & meshing pipeline
for 3D turbine blade Physics-Informed Neural Networks (PINNs) and real-time
Three.js thermal field streaming.
"""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
__version__ = "0.1.0"
__all__ = ["PACKAGE_ROOT", "__version__"]
