"""
Quick smoke test of ``RascalC.run_cov`` after installation.
Uses a small periodic box of uniform random points and analytic (pair-counting-free) RR counts, so it needs neither Corrfunc nor long computations.
The integration is far too short to converge; only checks that the pipeline runs and returns a sane (finite, symmetric) covariance of the right shape.
"""

import os

import numpy as np
import pytest
from pycorr import NaturalTwoPointEstimator
from pycorr.twopoint_counter import AnalyticTwoPointCounter

import RascalC

BOXSIZE = 50.
N_POINTS = 5000
S_EDGES = np.linspace(2, 12, 6) # 5 separation bins
MU_EDGES = np.linspace(-1, 1, 11) # 10 bins from -1 to 1, wrapped to 5 bins in [0, 1]
N_S_BINS = len(S_EDGES) - 1
N_MU_BINS = (len(MU_EDGES) - 1) // 2
MAX_L = 2


@pytest.fixture(scope="module")
def estimator():
    def counter(size): return AnalyticTwoPointCounter("smu", (S_EDGES, MU_EDGES), boxsize=BOXSIZE, size1=size)
    return NaturalTwoPointEstimator(D1D2=counter(N_POINTS), R1R2=counter(5 * N_POINTS)) # the estimator also carries the number of data points


@pytest.mark.parametrize("mode, expected_size", [
    ("s_mu", N_S_BINS * N_MU_BINS),
    ("legendre_projected", (MAX_L // 2 + 1) * N_S_BINS),
    ("legendre_accumulated", (MAX_L // 2 + 1) * N_S_BINS),
])
def test_run_cov_smoke(mode, expected_size, estimator, tmp_path):
    rng = np.random.default_rng(42)
    positions = rng.uniform(0, BOXSIZE, (N_POINTS, 3))
    out_dir = tmp_path / "out"
    tmp_dir = tmp_path / "tmp"

    results = RascalC.run_cov(
        mode, nthread=1, N2=5, N3=5, N4=5, n_loops=2, loops_per_sample=1,
        out_dir=str(out_dir), tmp_dir=str(tmp_dir),
        randoms_positions1=positions, randoms_weights1=np.ones(N_POINTS),
        allcounts_11=estimator, xi_table_11=estimator,
        boxsize=BOXSIZE, xi_cut_s=10, sampling_grid_size=11, seed=42, max_l=MAX_L if mode != "s_mu" else None,
    )

    cov = results["full_theory_covariance"]
    assert cov.shape == (expected_size, expected_size)
    assert np.all(np.isfinite(cov))
    assert np.allclose(cov, cov.T)
    assert os.path.isfile(results["path"])
    assert (out_dir / "log.txt").is_file()
    assert not tmp_dir.exists() # temporary directory is cleaned up after the normal execution
