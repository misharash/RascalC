"""
Functions to create lsstypes covariance objects/files from different RascalC-related sources.
Adapted from desi-clustering:clustering_statistics/tools/convert_rascalc_txt.py originally written by Qinxun Li
"""

from pathlib import Path

import numpy as np
import numpy.typing as npt
from typing import Iterable, Callable
from lsstypes import CovarianceMatrix, Count2CorrelationPole, Count2CorrelationPoles, ObservableTree
from ..cov_utils import load_cov_legendre


def lsstypes_covariance_from_numpy_array_legendre(cov_array: npt.NDArray[np.float64], srange: tuple[float, float], sstep: float, ells: Iterable[int]) -> CovarianceMatrix:
    """
    Convert a Legendre NumPy array covariance into a :class:`lsstypes.CovarianceMatrix`.
    The array needs to have the ordering by multipoles (top-level) and then by radial bins (see :func:`RascalC.cov_utils.convert_cov_legendre`).
    """
    value = np.array(cov_array)
    edges = np.arange(srange[0], srange[1] + sstep / 2., sstep)
    nbins = len(edges) - 1
    if value.shape != (nbins * len(ells),) * 2:
        raise ValueError(f'Expected a {nbins * len(ells)}^2 matrix for {nbins} s-bins and ells {ells}, got {value.shape}')
    if not np.all(np.isfinite(value)):
        raise ValueError(f'Covariance contains non-finite entries') # this should not happen with RascalC, but just in case
    if not np.allclose(value, value.T, rtol=1e-10, atol=0.):
        raise ValueError(f'Covariance is not symmetric') # this should not happen with RascalC either, but just in case
    s_edges = np.column_stack([edges[:-1], edges[1:]])
    s = np.mean(s_edges, axis=-1)
    # Only the binning matters for matching the covariance to the data vector; the correlation function values can be left unknown (NaN)
    poles = Count2CorrelationPoles([Count2CorrelationPole(s=s, s_edges=s_edges, value=np.full(nbins, np.nan), ell=ell) for ell in ells])
    return CovarianceMatrix(value=value, observable=poles)



def lsstypes_covariance_from_txt_legendre(cov_txt_fn: str | Path, srange: tuple[float, float], sstep: float, ells: Iterable[int]) -> CovarianceMatrix:
    """
    Convert a Legendre text covariance to a :class:`lsstypes.CovarianceMatrix`.
    The text covariance file is expected to be in the format produced by :func:`RascalC.cov_utils.save_cov_legendre`, ordered by multipoles (top-level) and then by radial bins.
    """
    return lsstypes_covariance_from_numpy_array_legendre(np.loadtxt(cov_txt_fn), srange, sstep, ells)



def lsstypes_covariance_from_rascalc_legendre(rascalc_fn: str | Path, srange: tuple[float, float], sstep: float, ells: Iterable[int], print_function: Callable[[str], None] = print) -> CovarianceMatrix:
    """
    Convert a RascalC Rescaled_Covariance_Matrices_Legendre*.npz file to a :class:`lsstypes.CovarianceMatrix`.
    """
    return lsstypes_covariance_from_numpy_array_legendre(load_cov_legendre(rascalc_fn, max(ells), print_function=print_function), srange, sstep, ells)



def export_lsstypes_covariance_from_numpy_array_legendre(cov_array: npt.NDArray[np.float64], cov_lsstypes_fn: str | Path, srange: tuple[float, float], sstep: float, ells: Iterable[int], tracer: str, recon: bool):
    """
    Convert one Legendre NumPy array covariance to a :class:`lsstypes.CovarianceMatrix` HDF5 (.h5) file as expected by e.g. desi-clustering fitting pipeline.
    The array needs to have the ordering by multipoles (top-level) and then by radial bins (see :func:`RascalC.cov_utils.convert_cov_legendre`).
    The tracer needs to be a "simple" tracer.
    """
    covariance = lsstypes_covariance_from_numpy_array_legendre(cov_array, srange, sstep, ells)
    covariance = covariance.clone(observable=ObservableTree([covariance.observable], observables=['correlation2' + 'recon' * recon], tracers=[(tracer,) * 2]))
    Path(cov_lsstypes_fn).parent.mkdir(parents=True, exist_ok=True)
    covariance.write(cov_lsstypes_fn)



def export_lsstypes_covariance_from_txt_legendre(cov_txt_fn: str | Path, cov_lsstypes_fn: str | Path, srange: tuple[float, float], sstep: float, ells: Iterable[int], tracer: str, recon: bool):
    """
    Convert one Legendre text covariance to a :class:`lsstypes.CovarianceMatrix` HDF5 (.h5) file as expected by e.g. desi-clustering fitting pipeline.
    The text covariance file is expected to be in the format produced by :func:`RascalC.cov_utils.save_cov_legendre`, ordered by multipoles (top-level) and then by radial bins.
    The tracer needs to be a "simple" tracer.
    """
    export_lsstypes_covariance_from_numpy_array_legendre(np.loadtxt(cov_txt_fn), cov_lsstypes_fn, srange, sstep, ells, tracer, recon)



def export_lsstypes_covariance_from_rascalc_legendre(rascalc_fn: str | Path, cov_lsstypes_fn: str | Path, srange: tuple[float, float], sstep: float, ells: Iterable[int], tracer: str, recon: bool, print_function: Callable[[str], None] = print):
    """
    Convert a RascalC Rescaled_Covariance_Matrices_Legendre*.npz file to a :class:`lsstypes.CovarianceMatrix` HDF5 (.h5) file as expected by e.g. desi-clustering fitting pipeline.
    The tracer needs to be a "simple" tracer.
    """
    export_lsstypes_covariance_from_numpy_array_legendre(load_cov_legendre(rascalc_fn, max(ells), print_function=print_function), cov_lsstypes_fn, srange, sstep, ells, tracer, recon)