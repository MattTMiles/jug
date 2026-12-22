"""
Optimized Fitter -- general-purpose timing model parameter fitting.
==================================================================

Fits any combination of timing model parameters (spin, DM, astrometry,
binary, FD, solar wind, JUMPs, DMX) using weighted least squares with
PINT-style damping and full nonlinear validation.

Entry Points
-------------
``fit_parameters_optimized(par_file, tim_file, fit_params, ...)``
    File-based entry point.  Parses par/tim, builds setup, runs iterations.

``fit_parameters_optimized_cached(setup, ...)``
    Cached entry point (used by the GUI / session layer).  Reuses a
    ``GeneralFitSetup`` that was built once from ``_build_general_fit_setup_from_cache``.

Internal Structure
------------------
1. **Setup** -- ``_build_setup_common`` / ``_build_general_fit_setup_from_files`` /
   ``_build_general_fit_setup_from_cache`` compute all expensive delays once and
   bundle them into a ``GeneralFitSetup`` dataclass.

2. **Iteration** -- ``_run_general_fit_iterations`` takes a setup and runs the
   WLS + damping loop: build design matrix, solve, validate step against full
   nonlinear model, repeat until convergence.

3. **Helpers** -- ``_update_param``, ``_reconvert_ecliptic_to_equatorial``,
   ``compute_dm_delay_fast``, ``_solve_gls_augmented_svd``,
   ``_drop_degenerate_jumps``, ``_build_jump_masks``,
   ``_compute_full_model_residuals``.

Usage Example
-------------
>>> from jug.fitting.optimized_fitter import fit_parameters_optimized
>>> result = fit_parameters_optimized(
...     par_file="J1909.par", tim_file="J1909.tim",
...     fit_params=['F0', 'F1', 'RAJ', 'DECJ']
... )
>>> print(f"Fitted F0: {result['final_params']['F0']:.15f} Hz")
>>> print(f"Final RMS: {result['final_rms']:.6f} mus")
"""

# Ensure JAX is configured for x64 precision
from jug.utils.jax_setup import ensure_jax_x64
ensure_jax_x64()
import logging
import os

import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Literal
import time
import math
import warnings
from dataclasses import dataclass

from jug.residuals.simple_calculator import compute_residuals_simple
from jug.residuals.engine_conventions import EngineConventionProfile
from jug.io.par_reader import parse_par_file, validate_par_timescale, _parse_float, get_longdouble
from jug.io.tim_reader import parse_tim_file_mjds
from jug.fitting.derivatives_dm import compute_dm_derivatives
from jug.utils.constants import K_DM_SEC, SECS_PER_DAY
from jug.fitting.wls_fitter import wls_solve_svd
from jug.fitting.binary_registry import compute_binary_delay, compute_binary_derivatives
from jug.utils.units import (
    native_derivative_to_fit_column,
    validate_column_units,
)
import scipy.linalg as _scipy_linalg

# Import ParameterSpec system for spec-driven routing
from jug.model.parameter_spec import (
    is_spin_param,
    is_dm_param,
    is_jump_param,
    get_spin_params_from_list,
    get_dm_params_from_list,
    get_binary_params_from_list,
    get_astrometry_params_from_list,
    get_fd_params_from_list,
    get_sw_params_from_list,
    canonicalize_param_name,
    validate_fit_param,
)
from jug.utils.constants import HIGH_PRECISION_PARAMS

logger = logging.getLogger(__name__)


def _emit(msg: str, verbose: bool = False) -> None:
    """Report a setup/fit progress message.

    Quiet by default for API use: the message goes to the module logger at
    INFO, which prints nothing unless the caller configures logging (e.g.
    ``logging.basicConfig(level=logging.INFO)`` or
    ``logging.getLogger("jug").setLevel(logging.INFO)``). Callers that ask
    for ``verbose=True`` also get it echoed on stdout, matching the rest of
    the verbose progress output in this module.
    """
    logger.info(msg)
    if verbose:
        print(msg)

FDColumnMode = Literal["tempo2_delay", "delay_only", "pint_phase_scaled"]

# ``tempo2_delay`` and ``delay_only`` are aliases: both return raw log(f)^n delay
# derivatives (tempo2-style FD in delay space).  Defaults differ by compatibility
# only so callers can document intent; only ``pint_phase_scaled`` changes physics.
_DELAY_DERIVATIVE_MODES = frozenset({"tempo2_delay", "delay_only"})


@dataclass(frozen=True)
class DesignMatrixResult:
    """Raw analytic fitter basis M and its coordinate metadata.

    Sign contract: r(theta + delta) ~= r(theta) - matrix @ delta.
    Stored arrays are copies marked read-only. ``row_tokens`` are alignment
    fingerprints in session row order, not stable TOA identities.
    """

    matrix: np.ndarray
    labels: tuple[str, ...]
    column_units: tuple[str, ...]
    reference_fit_values: tuple[float, ...]
    row_tokens: tuple[str, ...]
    unit_convention: Literal["pint-vela"]
    compatibility: Literal["pint", "tempo2"]
    construction: Literal["analytic-fitter"]
    residuals_us: np.ndarray
    errors_us: np.ndarray

    def __post_init__(self) -> None:
        nrow, ncol = self.matrix.shape
        if (
            len(self.labels) != ncol
            or len(self.column_units) != ncol
            or len(self.reference_fit_values) != ncol
        ):
            raise ValueError("DesignMatrixResult column metadata must match matrix.")
        if (
            len(self.row_tokens) != nrow
            or self.residuals_us.shape != (nrow,)
            or self.errors_us.shape != (nrow,)
        ):
            raise ValueError("DesignMatrixResult row metadata must match matrix.")


def _interim_row_tokens(mjd_int: np.ndarray, mjd_frac: np.ndarray) -> tuple[str, ...]:
    """Interim per-row alignment tokens (not stable TOA identities).

    Token: "<index:06d>|<mjd_int>|<mjd_frac:.15f>" in session row order.
    Reordering rows changes tokens; use only for alignment/fingerprinting.
    """
    return tuple(
        f"{i:06d}|{int(mi)}|{float(mf):.15f}"
        for i, (mi, mf) in enumerate(zip(np.asarray(mjd_int), np.asarray(mjd_frac)))
    )


def _normalize_fd_column_mode(
    fd_column_mode: str | None,
    *,
    compatibility: str,
) -> FDColumnMode:
    """Resolve FD design-matrix convention for fitter and export APIs.

    Modes
    -----
    tempo2_delay / delay_only
        Identical: ``d(delay)/d(FDn) = log(f/1 GHz)^n`` (tempo2 delay convention).
        Default for ``compatibility="tempo2"`` is ``tempo2_delay``; for pint
        mode it is ``delay_only`` (conservative; does not enable PINT chain rule).
    pint_phase_scaled
        Above multiplied by ``f(t)/F0`` (PINT phase chain rule on FD columns).
    """
    if fd_column_mode is None:
        return "delay_only"

    norm = str(fd_column_mode).strip().lower().replace("-", "_")
    aliases = {
        "tempo2": "tempo2_delay",
        "tempo2_delay": "tempo2_delay",
        "delay_only": "delay_only",
        "legacy_delay": "delay_only",
        "pint_phase_scaled": "pint_phase_scaled",
        "pint_phase": "pint_phase_scaled",
        "phase_scaled": "pint_phase_scaled",
    }
    if norm not in aliases:
        raise ValueError(
            f"Unknown fd_column_mode={fd_column_mode!r}. "
            "Expected one of: 'tempo2_delay', 'delay_only', 'pint_phase_scaled'."
        )
    return aliases[norm]  # type: ignore[return-value]


def _is_delay_derivative_fd_mode(fd_column_mode: FDColumnMode) -> bool:
    return fd_column_mode in _DELAY_DERIVATIVE_MODES


def _instantaneous_spin_frequency_hz(params: Dict[str, Any], tdb_mjd: np.ndarray) -> np.ndarray:
    """Evaluate f(t) = F0 + F1*dt + F2*dt^2/2 + ... in Hz."""
    pepoch = float(params.get("PEPOCH", tdb_mjd[0]))
    dt_sec = (np.asarray(tdb_mjd, dtype=np.float64) - pepoch) * SECS_PER_DAY
    freq = np.zeros_like(dt_sec, dtype=np.float64)
    for order in range(21):
        key = f"F{order}"
        if key not in params:
            if order == 0:
                freq.fill(1.0)
            break
        coeff = float(params[key])
        if order == 0:
            freq += coeff
        else:
            freq += coeff * (dt_sec ** order) / float(math.factorial(order))
    return freq


def _compute_fd_derivatives_for_mode(
    *,
    params: Dict[str, Any],
    freq_mhz: np.ndarray,
    fit_params: List[str],
    tdb_mjd: np.ndarray,
    fd_column_mode: FDColumnMode,
) -> Dict[str, np.ndarray]:
    """Compute FD derivative columns with explicit convention dispatch."""
    from jug.fitting.designmatrix_assembly import compute_fd_derivatives_for_mode

    return compute_fd_derivatives_for_mode(
        params=params,
        freq_mhz=freq_mhz,
        fit_params=fit_params,
        tdb_mjd=tdb_mjd,
        fd_column_mode=fd_column_mode,
    )


# When a full Gauss-Newton step makes the fit worse, re-solve the same linear
# problem from the trial point and add the result, up to this many times, before
# falling back to shorter steps. This follows curved valleys that no straight
# step can: in a near-circular DD orbit whose T0 is hundreds of orbits from the
# data, PB and OMDOT are almost degenerate and the (dPB/PB)^2 term alone is
# microseconds, so every shorter step is rejected too (J1811-2405).
_MAX_CURVATURE_CORRECTIONS = 4


def _format_longdouble(value: np.longdouble) -> str:
    """Format a longdouble scalar without routing through float64."""
    return np.format_float_scientific(
        np.longdouble(value),
        precision=24,
        unique=False,
        trim='0',
    )


def _update_param(params: Dict, param: str, value: float) -> None:
    """Update a parameter value, keeping _high_precision cache consistent.

    When the fitter updates a high-precision parameter (F0, F1, PEPOCH, etc.),
    the ``_high_precision`` string cache must also be updated. Otherwise,
    ``get_longdouble()`` returns the stale prefit value from the cache instead
    of the fitted value, causing phase-computation errors of order 100 ns for
    F0 over multi-year data spans.

    For ecliptic parameters (ELONG, ELAT, PMELONG, PMELAT), update the
    internal ``_ecliptic_*`` keys and reconvert to equatorial coordinates
    so that delay models (which use RAJ/DECJ) stay consistent.

    Parameters
    ----------
    params : dict
        Parameter dictionary (modified in-place).
    param : str
        Parameter name.
    value : float
        New parameter value (float64).
    """
    param_upper = param.upper()

    if param_upper in ('ELONG', 'ELAT', 'PMELONG', 'PMELAT'):
        from jug.io.astrometry_state import sync_ecliptic_public_to_internal
        sync_ecliptic_public_to_internal(params, {param_upper: value})
        return

    hp_value = None
    if param_upper in HIGH_PRECISION_PARAMS:
        hp_value = np.longdouble(value)
        params[param_upper] = hp_value
    else:
        params[param_upper] = value
    # Keep _high_precision in sync so get_longdouble() returns the fitted
    # value during iterations (otherwise compute_phase_residuals uses stale
    # F0/F1 from the original par file, breaking the nonlinear model).
    hp = params.setdefault('_high_precision', {})
    if param_upper in HIGH_PRECISION_PARAMS:
        hp[param_upper] = _format_longdouble(hp_value)

    if param_upper == "RAJ":
        params["_raj_rad"] = float(value)
    elif param_upper == "DECJ":
        params["_decj_rad"] = float(value)


def _reconvert_ecliptic_to_equatorial(params: Dict) -> None:
    """Reconvert ecliptic coords to equatorial after an ecliptic param update."""
    from jug.io.astrometry_state import reconvert_ecliptic_to_equatorial
    reconvert_ecliptic_to_equatorial(params)


@dataclass
class GeneralFitSetup:
    """
    Setup data for general parameter fitting.
    
    This bundles all arrays needed for the iteration loop,
    separating expensive setup from fast iterations.
    
    Attributes
    ----------
    params : dict
        Initial parameter dictionary
    fit_param_list : list of str
        Parameters to fit
    param_values_start : list of float
        Initial parameter values
    toas_mjd : np.ndarray
        TOA times in MJD
    freq_mhz : np.ndarray
        Barycentric frequencies in MHz
    errors_us : np.ndarray
        TOA uncertainties in microseconds
    errors_sec : np.ndarray
        TOA uncertainties in seconds
    weights : np.ndarray
        TOA weights (1/sigma^2)
    dt_sec_cached : np.ndarray
        Precomputed time differences (float64, for backward compat)
    dt_sec_ld : np.ndarray or None
        Precomputed time differences in longdouble (for phase precision)
    tdb_mjd : np.ndarray
        TDB times in MJD
    initial_dm_delay : np.ndarray or None
        Initial DM delay (for DM fitting)
    dm_params : list of str
        DM parameters being fit (empty if none)
    spin_params : list of str
        Spin parameters being fit
    binary_params : list of str
        Binary parameters being fit (empty if none)
    astrometry_params : list of str
        Astrometry parameters being fit (empty if none)
    roemer_shapiro_sec : np.ndarray or None
        Roemer + Shapiro delays in seconds (legacy, for backward compatibility)
    prebinary_delay_sec : np.ndarray or None
        Pre-binary delays in seconds (roemer_shapiro + DM + SW + tropo, PINT-compatible)
    ssb_obs_pos_ls : np.ndarray or None
        SSB to observatory position in light-seconds (for astrometry fitting)
    """
    params: Dict[str, float]
    fit_param_list: List[str]
    compatibility: str
    fd_column_mode: FDColumnMode
    param_values_start: List[float]
    toas_mjd: np.ndarray
    freq_mhz: np.ndarray
    errors_us: np.ndarray
    errors_sec: np.ndarray
    weights: np.ndarray
    dt_sec_cached: np.ndarray
    dt_sec_ld: Optional[np.ndarray]  # longdouble version for phase precision
    tdb_mjd: np.ndarray
    initial_dm_delay: Optional[np.ndarray]
    dm_params: List[str]
    spin_params: List[str]
    binary_params: List[str]
    astrometry_params: List[str]
    fd_params: List[str]  # FD parameters being fit
    sw_params: List[str]  # Solar wind parameters being fit
    roemer_shapiro_sec: Optional[np.ndarray]
    prebinary_delay_sec: Optional[np.ndarray]  # PINT-compatible pre-binary time
    initial_binary_delay: Optional[np.ndarray]  # For binary fitting iteration
    ssb_obs_pos_ls: Optional[np.ndarray]
    obs_sun_pos_ls: Optional[np.ndarray]  # Sun position relative to observer (for Shapiro recomputation)
    obs_planet_pos_ls: Optional[dict]  # Planet positions relative to observer (for planet Shapiro)
    initial_astrometric_delay: Optional[np.ndarray]  # For astrometry fitting iteration
    initial_fd_delay: Optional[np.ndarray]  # For FD fitting iteration
    initial_sw_delay: Optional[np.ndarray]  # For SW fitting iteration
    sw_geometry_pc: Optional[np.ndarray]  # Solar wind geometry factor per TOA
    toa_flags: Optional[List[Dict[str, str]]]  # Per-TOA flags from tim file
    ecorr_whitener: object  # ECORRWhitener or None (for block-diagonal covariance)
    # Red/DM noise Fourier basis and prior (Phase 1 integration)
    red_noise_basis: Optional[np.ndarray]  # (n_toa, 2*n_harmonics) Fourier design matrix
    red_noise_prior: Optional[np.ndarray]  # (2*n_harmonics,) diagonal prior variances
    dm_noise_basis: Optional[np.ndarray]   # (n_toa, 2*n_harmonics) chromatic Fourier design matrix
    dm_noise_prior: Optional[np.ndarray]   # (2*n_harmonics,) diagonal prior variances
    chromatic_noise_basis: Optional[np.ndarray]   # (n_toa, 2*n_harmonics) chromatic Fourier design matrix
    chromatic_noise_prior: Optional[np.ndarray]   # (2*n_harmonics,) diagonal prior variances
    ecorr_basis: Optional[np.ndarray]      # (n_toa, n_epochs) quantization matrix
    ecorr_prior: Optional[np.ndarray]      # (n_epochs,) ECORR^2 prior variances (s^2)
    # Band noise (multiple frequency bands)
    band_noise_bases: Optional[List[np.ndarray]]   # list of (n_toa, 2*n_harmonics) per band
    band_noise_priors: Optional[List[np.ndarray]]  # list of (2*n_harmonics,) per band
    band_noise_labels: Optional[List[str]]         # e.g. ["BandNoise_0_1000", "BandNoise_1000_2000"]
    # Group noise (multiple backend groups)
    group_noise_bases: Optional[List[np.ndarray]]  # list of (n_toa, 2*n_harmonics) per group
    group_noise_priors: Optional[List[np.ndarray]] # list of (2*n_harmonics,) per group
    group_noise_labels: Optional[List[str]]        # e.g. ["GroupNoise_CPSR2_20CM"]
    # DMX design matrix (Phase 2 integration)
    dmx_design_matrix: Optional[np.ndarray]  # (n_toa, n_dmx_ranges) DMX design matrix
    dmx_labels: Optional[List[str]]          # DMX parameter labels
    initial_dmx_delay: Optional[np.ndarray]  # Initial DMX delay for deterministic DMX fitting
    # DMJUMP design matrix
    dmjump_design_matrix: Optional[np.ndarray]  # (n_toa, n_dmjumps) DMJUMP design matrix
    dmjump_labels: Optional[List[str]]          # DMJUMP parameter labels
    # JUMP masks {JUMP1: bool_mask, JUMP2: bool_mask, ...}
    jump_masks: Optional[Dict[str, np.ndarray]]
    # FDJUMP masks and metadata
    fdjump_masks: Optional[Dict[str, np.ndarray]]
    fdjump_params: List[str]
    initial_fdjump_delay: Optional[np.ndarray]  # For FDJUMP fitting iteration
    # JUMP phase offsets from par file (longdouble, F0 * JUMP_value per TOA)
    jump_phase: Optional[np.ndarray]
    # TZR phase for correct pulse numbering (longdouble scalar)
    tzr_phase: Optional[float]
    # Noise configuration (Phase 3 integration)
    noise_config: object  # NoiseConfig or None
    binary_plan: object = None  # BinaryDelayPlan (cached); built lazily if None
    # Cached (core, residual_fn, jac_fn) bundles keyed by _residual_delta_jax_cache_key
    residual_delta_jax_cache: dict | None = None


# =============================================================================
# Parameter Routing Helpers (spec-driven replacements for startswith checks)
# =============================================================================

def _get_param_default_value(param: str) -> float:
    """
    Get default value for a parameter not found in .par file.

    This is the spec-driven replacement for:
        if param.startswith('F') and param[1:].isdigit(): default = 0.0
        elif param.startswith('DM') and ...: default = 0.0

    Parameters
    ----------
    param : str
        Parameter name

    Returns
    -------
    float or None
        Default value if known, None if no default available

    Notes
    -----
    Spin and DM parameters default to 0.0 (higher-order terms often missing).
    Returns None for unknown parameters to trigger an error.
    """
    if is_spin_param(param):
        return 0.0
    elif is_dm_param(param):
        return 0.0
    else:
        return None  # No default - will raise error


def _format_param_value_for_print(param: str, value: float, uncertainty: float = None) -> str:
    """
    Format parameter value for printing.

    This is the spec-driven replacement for startswith checks in print statements.

    Parameters
    ----------
    param : str
        Parameter name
    value : float
        Parameter value
    uncertainty : float, optional
        Uncertainty (if available)

    Returns
    -------
    str
        Formatted string
    """
    if is_spin_param(param) and abs(value) < 1e-10:
        if uncertainty is not None:
            return f"  {param} = {value:.20e} +/- {uncertainty:.6e}"
        else:
            if value != 0:
                return f"  {param} = {value:.20e}"
            else:
                return f"  {param} = {value:.15f}"
    elif is_dm_param(param):
        if uncertainty is not None:
            return f"  {param} = {value:.10f} +/- {uncertainty:.6e} pc cm^-^3"
        else:
            return f"  {param} = {value:.10f} pc cm^-^3"
    else:
        if uncertainty is not None:
            return f"  {param} = {value:.15f} +/- {uncertainty:.6e}"
        else:
            return f"  {param} = {value:.15f}"


def compute_dm_delay_fast(tdb_mjd: np.ndarray, freq_mhz: np.ndarray,
                          dm_params: Dict[str, float], dm_epoch: float) -> np.ndarray:
    """Fast computation of DM delay without file I/O.

    Parameters
    ----------
    tdb_mjd : np.ndarray
        TDB times in MJD
    freq_mhz : np.ndarray
        Barycentric frequencies in MHz
    dm_params : dict
        DM parameters {'DM': value, 'DM1': value, ...}
    dm_epoch : float
        DMEPOCH in MJD

    Returns
    -------
    dm_delay_sec : np.ndarray
        DM delay in seconds
    """
    from jug.fitting.forward_delay import _dm_delay

    return _dm_delay(np, tdb_mjd, freq_mhz, dm_params, dm_epoch)


def _has_gpu():
    """Check whether JAX has a GPU backend available (cached)."""
    if not hasattr(_has_gpu, '_result'):
        _has_gpu._result = jax.default_backend() != 'cpu'
    return _has_gpu._result


def _gls_cov_from_factors(factors, compute_noise_cov=False):
    """Materialize covariance from saved SVD factors.

    Performs exactly the operations _solve_gls_augmented_svd used to do
    inline (bitwise-identical results); split out so the per-iteration
    solve can skip the O(n_total^2)+ covariance work and only the final
    consumer pays for it once.

    Returns (cov, cov_all) with the same layout as the solver outputs.
    """
    Vt = factors['Vt']
    S_inv = factors['S_inv']
    col_norm = factors['col_norm']
    n_tcols = factors['n_tcols']
    n_total = factors['n_total']
    t0 = factors['t0']

    cov_norm = (Vt.T * S_inv**2) @ Vt
    inv_cn = 1.0 / col_norm
    cov_full = cov_norm * np.outer(inv_cn, inv_cn)
    cov_timing = cov_full[:n_tcols, :n_tcols]
    cov = cov_timing[t0:, t0:]
    cov_all = np.zeros((n_total, n_total))
    cov_all[:n_tcols, :n_tcols] = cov_timing
    if compute_noise_cov:
        np.fill_diagonal(
            cov_all[n_tcols:, n_tcols:],
            np.diag(cov_full[n_tcols:, n_tcols:])
        )
    return cov, cov_all

def _gls_marginalized_chi2(r, Ni, F_noise, L_sigma, Cinv_one=None, one_Cinv_one=None):
    """Marginalized GLS chi^2: r^T C^{-1} r with C = N + F phi F^T (Woodbury).

    Uses the precomputed Sigma = F^T N^{-1} F + phi^{-1} Cholesky factor.
    This is the actual objective the augmented solve minimizes over timing
    parameters, so it is the correct step-acceptance metric for GLS damping.

    When Cinv_one (= C^{-1} 1) and one_Cinv_one (= 1^T C^{-1} 1) are given,
    the constant-offset direction is PROFILED OUT analytically:
    chi2 -> chi2 - (1^T C^{-1} r)^2 / (1^T C^{-1} 1). This is required for
    base/trial comparisons because the residuals carry an N-weighted-mean
    gauge that shifts with the trial parameters while the solve's OFFSET
    column makes the true objective offset-invariant; without profiling the
    metric picks up a spurious always-positive (delta-mean)^2 * 1^T C^{-1} 1
    term that biases the damping loop toward rejecting good full steps.
    """
    u = F_noise.T @ (r * Ni)
    chi2 = float(r @ (r * Ni)
                 - u @ _scipy_linalg.cho_solve(L_sigma, u, check_finite=False))
    if Cinv_one is not None and one_Cinv_one is not None and one_Cinv_one > 0:
        chi2 -= float(r @ Cinv_one) ** 2 / one_Cinv_one
    return chi2

def _gls_param_sigmas(factors):
    """Per-parameter 1-sigma uncertainties (timing params, offset excluded)
    from the augmented-SVD factors, without materializing the full covariance.

    diag(cov) in normalized space is sum_k (Vt[k,i] * S_inv[k])^2; divide by
    col_norm^2 to undo column normalization. Used by the scale-aware GLS
    convergence test (delta_i / sigma_i), where the old mixed-unit norm test
    was dimensionally meaningless (||p|| dominated by epoch-valued params).

    """
    Vt = factors['Vt']
    S_inv = factors['S_inv']
    col_norm = factors['col_norm']
    var_norm = np.einsum('ki,k->i', Vt ** 2, S_inv ** 2)
    var = var_norm / col_norm ** 2
    return np.sqrt(np.maximum(var[factors['t0']:factors['n_tcols']], 0.0))

def _solve_gls_augmented_svd(M_timing, F_noise, residuals, sigma,
                             phiinv_noise, has_offset, n_timing_params,
                             precomputed=None, compute_noise_cov=False,
                             M_full=None, defer_cov=False):
    """Solve GLS timing+noise fit using the augmented system with SVD.

    Builds the N^{-1}-whitened augmented system and solves via SVD:

      [M/σ, F/σ]   [δp]   [r/σ]
      [   B    ] × [a ] = [ 0 ]

    where B has √(φ^{-1}) on the diagonal for noise prior constraints.

    This is mathematically equivalent to Woodbury-marginalized GLS, but
    the augmented SVD naturally regularises the ill-conditioned
    timing-noise trade-off directions that plague the 44×44 Woodbury
    Cholesky.  The SVD distributes degeneracy into noise coefficient
    dimensions, producing timing corrections that are stable under
    nonlinear re-evaluation.

    Parameters
    ----------
    M_timing : (n_toa, n_timing_cols) unweighted timing design matrix
    F_noise : (n_toa, n_noise) unweighted noise basis functions
    residuals : (n_toa,) residuals in seconds
    sigma : (n_toa,) TOA uncertainties in seconds
    phiinv_noise : (n_noise,) inverse prior variance for noise coefficients
    has_offset : bool
    n_timing_params : int
    precomputed : dict or None
        If provided, must contain 'Ni' and 'L_sigma' for Wiener-filter
        noise recomputation.
    compute_noise_cov : bool
        If True, compute approximate noise posterior covariance diagonal.

    Returns
    -------
    delta_params, cov, delta_params_all, cov_all, noise_coeffs, factors

    When ``defer_cov`` is True, cov and cov_all are returned as None and
    ``factors`` carries the SVD products needed to materialize them later
    via _gls_cov_from_factors (bitwise-identical). When False, cov/cov_all
    are computed here exactly as before and factors is None.

    ``M_full``: optional pre-assembled [M_timing, F_noise] array (e.g. the
    iteration's design matrix); when provided the hstack copy is skipped.
    Must contain exactly the same values.
    """
    n_toa, n_tcols = M_timing.shape
    n_noise = F_noise.shape[1]
    n_total = n_tcols + n_noise

    # N^{-1} whitening
    if precomputed is not None:
        Ni = precomputed['Ni']
    else:
        Ni = 1.0 / (sigma ** 2)
    sig_inv = np.sqrt(Ni)  # 1/sigma

    # Build full design matrix and apply column normalization (PINT-style).
    # Timing columns span ~20 orders of magnitude in norm, which destroys
    # SVD precision without normalization. Normalizing reduces cond(A)
    # from ~1e18 to ~1e6.
    if M_full is not None and M_full.shape == (n_toa, n_total):
        M_aug = M_full
    else:
        M_aug = np.hstack([M_timing, F_noise])
    col_norm = np.sqrt(np.sum(M_aug**2, axis=0))
    col_norm[col_norm == 0] = 1.0
    M_aug_n = M_aug / col_norm  # normalized columns

    # N^{-1}-whiten the normalized design matrix
    M_w = M_aug_n * sig_inv[:, None]  # (n_toa, n_total)
    r_w = residuals * sig_inv         # (n_toa,)

    # Prior constraint rows B: (n_noise, n_total)
    # B[i, n_tcols+i] = sqrt(phiinv[i] / col_norm[n_tcols+i]^2)
    # because normalization absorbs col_norm into the parameter scale.
    phiinv_n = phiinv_noise / (col_norm[n_tcols:] ** 2)

    # --- Robust pinning of data-unresolvable noise coefficients ------------
    # A noise coefficient whose normalized prior precision vastly exceeds the
    # data information in its (unit-norm, whitened) column cannot be moved from
    # its prior mean of 0 by the data -- it is already pinned. Left uncapped,
    # such a column (e.g. a SWAMP=-20 PLSWNoise component -> phiinv_n ~ 1e40)
    # adds a prior-constraint row of magnitude sqrt(phiinv_n) ~ 1e20 that
    # dominates the augmented matrix's largest singular value, lifting the
    # relative rank threshold (1e-20 * S[0]) above genuine timing directions.
    # The SVD then discards real constraints and the GLS solve never converges
    # (J0030+0451 PLSWNoise: 100-iter limit cycle, wrong PX, inflated sigmas).
    # PINT stays stable because its normal-equations Cholesky pins such
    # coefficients via a large diagonal without any rank-threshold coupling.
    # Cap each coefficient's prior precision at SUPP x its column data
    # information: it remains pinned (suppression >= SUPP ~ 1e13, residual
    # contribution < ~1e-3 ns) while S[0] stays data-scaled so real directions
    # survive. Columns the data can constrain (phiinv_n <~ data info) are below
    # the cap and untouched, so ordinary fits are bit-unchanged. The noise
    # component stays fully in the model and its marginalization.
    if n_noise > 0:
        _data_info = np.sum(M_w[:, n_tcols:] ** 2, axis=0)
        _live = _data_info[_data_info > 0]
        _di_ref = np.median(_live) if _live.size else 1.0
        _phiinv_n_cap = 1e13 * np.maximum(_data_info, _di_ref * 1e-6)
        phiinv_n = np.minimum(phiinv_n, _phiinv_n_cap)

    B_rows = np.zeros((n_noise, n_total))
    B_rows[np.arange(n_noise), n_tcols + np.arange(n_noise)] = np.sqrt(phiinv_n)

    # Stack: A = [M_w; B], b = [r_w; 0]
    A = np.vstack([M_w, B_rows])
    b = np.concatenate([r_w, np.zeros(n_noise)])

    # SVD solve in normalized space
    U, S, Vt = _scipy_linalg.svd(A, full_matrices=False)
    # Relative SVD truncation threshold. Default 1e-20 keeps ~every direction
    # (after column normalization cond(A)~1e6, so genuine timing directions sit
    # at S/S[0] >~ 1e-6 and nothing is dropped). On ILL-CONDITIONED binary blocks
    # (edge-on / near-circular) the degenerate near-null directions fall far
    # below that floor; keeping them lets the fit OVERFIT those directions
    # (validated: lower in-sample chi2 but WORSE held-out cross-validation vs
    # PINT). Raising the threshold to ~1e-9..1e-7 truncates only the genuinely
    # data-unresolvable directions -> regularization, while leaving well-
    # conditioned fits (floor ~1e-6) bit-unchanged. Env-tunable for sweeping.
    _svd_thr = float(os.environ.get("JUG_GLS_SVD_THRESH", "1e-20"))
    threshold = _svd_thr * S[0]
    # Optional Tikhonov ridge (soft shrinkage of the GN step toward the current
    # par values -- a weak prior), distinct from the hard SVD truncation above.
    # Default 0 = unchanged. S_inv = S/(S^2 + (ridge*S[0])^2). For sweeping a
    # regularizer that damps overfit of degenerate binary directions without
    # truncating; verify it does not regress well-generalizing pulsars (J1017).
    _ridge = float(os.environ.get("JUG_GLS_RIDGE", "0"))
    if _ridge > 0.0:
        _lam2 = (_ridge * S[0]) ** 2
        S_inv = S / (S ** 2 + _lam2)
    else:
        S_inv = np.where(S > threshold, 1.0 / S, 0.0)
    y_norm = Vt.T @ (S_inv * (U.T @ b))

    # Un-normalize to get physical parameter corrections
    delta_all = y_norm / col_norm

    delta_timing = delta_all[:n_tcols]
    noise_coeffs = delta_all[n_tcols:]

    t0 = 1 if has_offset else 0
    delta_params = delta_timing[t0:]

    factors = {
        'Vt': Vt, 'S_inv': S_inv, 'col_norm': col_norm,
        'n_tcols': n_tcols, 'n_total': n_total, 't0': t0,
    }
    if defer_cov:
        return delta_params, None, delta_all, None, noise_coeffs, factors

    # Covariance from SVD: un-normalize by outer product of 1/col_norm
    cov, cov_all = _gls_cov_from_factors(factors, compute_noise_cov)
    return delta_params, cov, delta_all, cov_all, noise_coeffs, factors


def _compute_FtNiF_sparse(F_noise, Ni, blocks):
    """Compute F^T N^{-1} F exploiting block sparsity structure.

    For ECORR (disjoint 0/1 indicators), the self-block is diagonal.
    For masked blocks (band/group noise), only TOAs within the mask contribute.
    Cross-blocks between non-overlapping masks are zero and skipped.
    """
    n_noise = F_noise.shape[1]
    FtNiF = np.zeros((n_noise, n_noise))

    for i, bi in enumerate(blocks):
        si, ni = bi['offset'], bi['ncols']
        Fi = F_noise[:, si:si+ni]

        # Self-block
        if bi['type'] == 'ecorr':
            # ECORR is 0/1 indicators with disjoint groups → diagonal
            for k, idx in enumerate(bi['group_indices']):
                FtNiF[si+k, si+k] = np.sum(Ni[idx])
        elif bi['type'] == 'masked':
            m = bi['mask']
            Fi_m = Fi[m]
            Ni_m = Ni[m]
            FtNiF[si:si+ni, si:si+ni] = Fi_m.T @ (Fi_m * Ni_m[:, None])
        else:  # dense
            FtNiF[si:si+ni, si:si+ni] = Fi.T @ (Fi * Ni[:, None])

        # Cross-blocks with subsequent blocks
        for j in range(i+1, len(blocks)):
            bj = blocks[j]
            sj, nj = bj['offset'], bj['ncols']
            Fj = F_noise[:, sj:sj+nj]

            # Determine overlapping TOA mask
            if bi['type'] == 'masked' and bj['type'] == 'masked':
                overlap = bi['mask'] & bj['mask']
                if not np.any(overlap):
                    continue
                cross = Fi[overlap].T @ (Fj[overlap] * Ni[overlap, None])
            elif bi['type'] == 'masked':
                m = bi['mask']
                cross = Fi[m].T @ (Fj[m] * Ni[m, None])
            elif bj['type'] == 'masked':
                m = bj['mask']
                cross = Fi[m].T @ (Fj[m] * Ni[m, None])
            elif bi['type'] == 'ecorr':
                # ECORR cross dense/masked: sum within each group
                cross = np.zeros((ni, nj))
                for k, idx in enumerate(bi['group_indices']):
                    cross[k, :] = Ni[idx] @ Fj[idx]
            elif bj['type'] == 'ecorr':
                cross = np.zeros((ni, nj))
                for k, idx in enumerate(bj['group_indices']):
                    cross[:, k] = Fi[idx].T @ Ni[idx]
            else:
                cross = Fi.T @ (Fj * Ni[:, None])

            FtNiF[si:si+ni, sj:sj+nj] = cross
            FtNiF[sj:sj+nj, si:si+ni] = cross.T

    return FtNiF


def _precompute_woodbury_products(F_noise, sigma, phiinv_noise, noise_block_info=None):
    """Precompute constant Woodbury products for reuse across iterations.

    Since F_noise (noise basis) and sigma (TOA errors) don't change between
    iterations, FtNiF and L_sigma can be computed once.

    Parameters
    ----------
    F_noise : (n_toa, n_noise) noise basis matrix
    sigma : (n_toa,) TOA uncertainties
    phiinv_noise : (n_noise,) inverse prior variance
    noise_block_info : list of dict, optional
        Block structure for sparse-aware FtNiF computation. Each dict has:
        - 'offset': column offset in F_noise
        - 'ncols': number of columns
        - 'type': 'dense', 'ecorr', or 'masked'
        - 'mask': (n_toa,) bool array for 'masked' type
        - 'group_indices': list of arrays for 'ecorr' type

    Returns
    -------
    dict with keys: Ni, FtNiF, L_sigma, F_j (GPU), Ni_j (GPU)
    """
    n_noise = F_noise.shape[1]
    Ni = 1.0 / (sigma ** 2)

    if noise_block_info is not None:
        FtNiF = _compute_FtNiF_sparse(F_noise, Ni, noise_block_info)
    elif _has_gpu():
        F_j = jnp.asarray(F_noise)
        Ni_j = jnp.asarray(Ni)
        NiF_j = F_j * Ni_j[:, None]
        FtNiF = np.asarray(F_j.T @ NiF_j)
    else:
        NiF = F_noise * Ni[:, None]
        FtNiF = F_noise.T @ NiF

    # GPU-resident copies for per-iteration products
    if _has_gpu():
        F_j = jnp.asarray(F_noise)
        Ni_j = jnp.asarray(Ni)
    else:
        F_j = None
        Ni_j = None

    Sigma = FtNiF.copy()
    Sigma[np.diag_indices(n_noise)] += phiinv_noise
    try:
        L_sigma = _scipy_linalg.cho_factor(Sigma, lower=True, check_finite=False)
    except _scipy_linalg.LinAlgError:
        Sigma[np.diag_indices(n_noise)] += 1e-10 * np.max(np.diag(Sigma))
        L_sigma = _scipy_linalg.cho_factor(Sigma, lower=True, check_finite=False)

    return {
        'Ni': Ni, 'FtNiF': FtNiF, 'L_sigma': L_sigma,
        'F_j': F_j, 'Ni_j': Ni_j,
    }


def fit_parameters_optimized(
    par_file: Path,
    tim_file: Path,
    fit_params: List[str],
    max_iter: int = 100,
    convergence_threshold: float = 1e-14,
    clock_dir: str | None = None,
    verbose: bool = True,
    device: Optional[str] = None,
    compatibility: str = "pint",
    engine_conventions: EngineConventionProfile | None = None,
    fd_column_mode: str | None = None,
    fit_dmx: bool = True,
) -> Dict:
    """
    Fit timing model parameters to TOA data.

    This is the file-based entry point. For repeated fits with the same
    pulsar (e.g. in the GUI), use :func:`fit_parameters_optimized_cached`
    which reuses precomputed setup arrays.

    Handles any combination of spin, DM, astrometry, binary, FD, solar-wind,
    JUMP, and DMX parameters.

    Parameters
    ----------
    par_file : Path
        Path to .par file
    tim_file : Path
        Path to .tim file
    fit_params : list of str
        Parameters to fit (e.g., ['F0', 'F1', 'RAJ', 'DECJ'])
    max_iter : int
        Maximum iterations
    convergence_threshold : float
        Convergence threshold on parameter changes
    clock_dir : str or None
        Path to clock correction files. If None, uses the
        data/clock directory in the JUG package installation.
    verbose : bool
        Print progress to stdout
    device : str, optional
        Device preference: 'cpu', 'gpu', or 'auto'.
        If None, uses global preference (default: 'cpu').
    fd_column_mode : str, optional
        FD derivative convention in fitter design-matrix columns:
        ``tempo2_delay``/``delay_only`` for delay derivatives or
        ``pint_phase_scaled`` for PINT-style phase-chain scaling.
        If omitted, defaults by compatibility mode.
    fit_dmx : bool or str, default True
        Controls which DMX_* bins are auto-added as fitted timing parameters.
        - True (default): fit each DMX bin iff it is flagged free in the PAR.
        - False: fit no DMX bins (PAR delays still applied).
        - "all": force-fit every DMX bin regardless of flags.

    Returns
    -------
    result : dict
        - 'final_params': Fitted parameter dict
        - 'uncertainties': Parameter uncertainties
        - 'final_rms': Final RMS in microseconds
        - 'iterations': Number of iterations
        - 'converged': Whether fit converged
        - 'total_time': Total fitting time
        - 'covariance': Covariance matrix

    Examples
    --------
    >>> result = fit_parameters_optimized(
    ...     par_file=Path("J1909.par"),
    ...     tim_file=Path("J1909.tim"),
    ...     fit_params=['F0', 'F1']
    ... )
    >>> print(f"F0 = {result['final_params']['F0']:.15f} Hz")
    """
    # Set default clock directory relative to package installation
    if clock_dir is None:
        module_dir = Path(__file__).parent
        clock_dir = str(module_dir.parent.parent / "data" / "clock")

    return _fit_parameters_general(
        par_file, tim_file, fit_params, max_iter, convergence_threshold,
        clock_dir, verbose, device, compatibility, engine_conventions, fd_column_mode,
        fit_dmx=fit_dmx,
    )


def _compute_designmatrix_from_setup(
    setup: GeneralFitSetup,
    fit_params: List[str],
) -> np.ndarray:
    """Assemble the raw analytic fitter basis from cached derivative blocks.

    Columns are the fitter timing basis in seconds per PINT/Vela fit unit,
    with the fitter sign convention r(theta+d) ~= r(theta) - M @ d. One
    in-memory pass over the cached setup; no perturbations, no temp par files.
    """
    from jug.fitting.designmatrix_assembly import assemble_analytic_designmatrix

    return assemble_analytic_designmatrix(setup, fit_params, output_units="fit")


def compute_designmatrix(
    par_file: Path | str,
    tim_file: Path | str,
    fit_params: List[str],
    *,
    compatibility: str = "pint",
    fd_column_mode: str | None = None,
    verbose: bool = False,
) -> DesignMatrixResult:
    """Return the raw analytic fitter basis M (unweighted, uncentered).

    Sign contract: r(theta + delta) ~= r(theta) - matrix @ delta.
    Columns are in seconds per PINT/Vela-compatible fit unit
    (see ``jug.utils.units.fit_unit``); spin (F*) and FD columns use the same
    analytic conventions as the WLS fitter (including ``fd_column_mode``).
    ``compatibility`` selects residual/convention resolution for the setup; the
    analytic derivative blocks are shared PINT-style formulas either way
    (see ``designmatrix_assembly``). This function never differentiates a JAX
    graph; for residual Jacobians use ``FrozenResidualModel``.
    """
    from jug.utils.units import native_to_fit_value

    labels = [canonicalize_param_name(p) for p in fit_params]
    setup = _build_general_fit_setup_from_files(
        Path(par_file), Path(tim_file), labels,
        clock_dir=None, verbose=verbose,
        compatibility=compatibility, fd_column_mode=fd_column_mode,
    )
    final_labels = tuple(setup.fit_param_list)
    if final_labels != tuple(labels):
        raise ValueError(
            "compute_designmatrix does not expose a reduced fitter basis: "
            f"requested {labels}, but setup retained {list(final_labels)}. "
            "Use the fitting/session result that owns the filtered basis."
        )
    matrix = np.array(
        _compute_designmatrix_from_setup(setup, list(final_labels)),
        dtype=np.float64,
        copy=True,
    )
    matrix.setflags(write=False)
    column_units = tuple(validate_column_units(list(final_labels)))
    residuals_sec, _, _, _ = _compute_full_model_residuals(dict(setup.params), setup)
    residuals_us = np.asarray(residuals_sec, dtype=np.float64) * 1.0e6
    residuals_us.setflags(write=False)
    errors_us = np.array(setup.errors_us, dtype=np.float64, copy=True)
    errors_us.setflags(write=False)
    mjd = np.asarray(setup.toas_mjd, dtype=np.float64)
    return DesignMatrixResult(
        matrix=matrix,
        labels=final_labels,
        column_units=column_units,
        reference_fit_values=tuple(
            float(native_to_fit_value(p, v))
            for p, v in zip(final_labels, setup.param_values_start, strict=True)
        ),
        row_tokens=_interim_row_tokens(np.floor(mjd), mjd - np.floor(mjd)),
        unit_convention="pint-vela",
        compatibility=str(setup.compatibility),
        construction="analytic-fitter",
        residuals_us=residuals_us,
        errors_us=errors_us,
    )



def _build_jump_masks(
    params: Dict,
    toa_flags: List[Dict[str, str]],
    jump_params: List[str],
) -> Dict[str, np.ndarray]:
    """Build boolean masks for JUMP parameters from _jump_lines.

    Each JUMP line has the form:
        JUMP -<flag> <value> <offset> [fit_flag] [uncertainty]
        JUMP MJD <mjd1> <mjd2> <offset> [fit_flag]

    Returns a dict mapping JUMP parameter names (JUMP1, JUMP2, ...) to boolean
    masks of shape (n_toas,).
    """
    from jug.noise.white import build_backend_mask
    jump_lines = params.get('_jump_lines', [])
    n_toas = len(toa_flags)
    masks: Dict[str, np.ndarray] = {}

    for idx, raw_line in enumerate(jump_lines):
        jump_name = f'JUMP{idx + 1}'
        if jump_name not in jump_params:
            continue

        parts = raw_line.strip().split()
        # parts[0] = 'JUMP'
        if len(parts) < 3:
            continue

        if parts[1].upper() == 'MJD':
            # MJD range: JUMP MJD <start> <end> <value> ...
            if len(parts) < 5:
                continue
            mjd_start = _parse_float(parts[2])
            mjd_end = _parse_float(parts[3])
            toas_mjd = np.array([f.get('__mjd', 0.0) for f in toa_flags])
            # Need actual MJDs -- fall back to all-ones if not available
            masks[jump_name] = np.ones(n_toas, dtype=bool)
        else:
            # Flag-based: JUMP -<flag_name> <flag_value> <value> ...
            flag_name = parts[1].lstrip('-')
            flag_value = parts[2]
            masks[jump_name] = build_backend_mask(toa_flags, flag_name, flag_value)

    # Ensure all requested JUMP params have a mask (all-ones fallback)
    for jp in jump_params:
        if jp not in masks:
            masks[jp] = np.ones(n_toas, dtype=bool)

    return masks


def _drop_degenerate_jumps(
    jump_params_list: List[str],
    jump_masks: Dict[str, np.ndarray],
    weights: np.ndarray,
    verbose: bool = False,
) -> Tuple[List[str], List[str]]:
    """Detect and remove linearly dependent jump columns.

    When jump masks collectively cover all TOAs or have other linear
    dependencies (e.g. overlapping mask unions), the design matrix becomes
    rank-deficient.  This mirrors Tempo2's behaviour of designating a
    reference jump group.  We use QR decomposition with column pivoting on
    the weighted mask matrix — augmented with a leading constant column —
    to identify the minimum set of jump columns to drop.

    The constant column represents the implicit phase offset absorbed by
    the WLS mean subtraction (or the explicit offset column in GLS).  If
    every TOA is covered by at least one jump, the jump columns span the
    constant vector, creating a degeneracy that must be broken by
    designating one jump group as the reference (i.e. dropping it).

    Parameters
    ----------
    jump_params_list : list of str
        JUMP parameter names (non-empty masks only).
    jump_masks : dict
        Mapping from JUMP name to boolean mask array.
    weights : ndarray
        Per-TOA weights (1/sigma^2).
    verbose : bool

    Returns
    -------
    keep : list of str
        JUMP parameters to retain (linearly independent).
    drop : list of str
        JUMP parameters removed as degenerate.
    """
    if len(jump_params_list) <= 1:
        return jump_params_list, []

    n_toa = len(weights)
    n_jumps = len(jump_params_list)
    sqrt_w = np.sqrt(weights)

    # Build weighted matrix with a leading constant column (offset).
    # This detects both inter-jump dependencies AND the case where
    # jump masks collectively span the constant vector.
    M_aug = np.zeros((n_toa, 1 + n_jumps))
    M_aug[:, 0] = sqrt_w  # constant offset column
    for j, jp in enumerate(jump_params_list):
        mask = jump_masks.get(jp)
        if mask is not None:
            M_aug[:, j + 1] = mask.astype(np.float64) * sqrt_w

    # QR with column pivoting to detect rank deficiency
    # mode="r": Q is never used, and the default full Q is N_toa x N_toa.
    R, piv = _scipy_linalg.qr(M_aug, pivoting=True, mode="r")

    diag_R = np.abs(np.diag(R))
    max_diag = diag_R[0] if len(diag_R) > 0 else 1.0
    tol = max_diag * max(n_toa, 1 + n_jumps) * np.finfo(float).eps
    rank = int(np.sum(diag_R > tol))

    if rank == 1 + n_jumps:
        return jump_params_list, []

    # Columns beyond rank are degenerate; map back to jump names
    # (column 0 = offset, columns 1..n_jumps = jump params)
    drop_jump_indices = []
    for col in piv[rank:]:
        if col == 0:
            continue  # offset column — never drop
        drop_jump_indices.append(col - 1)

    if not drop_jump_indices:
        return jump_params_list, []

    drop_set = set(drop_jump_indices)
    keep = [jump_params_list[i] for i in range(n_jumps) if i not in drop_set]
    drop = [jump_params_list[i] for i in sorted(drop_jump_indices)]

    if verbose:
        n_total = 1 + n_jumps
        print(f"  Dropped {len(drop)} degenerate JUMPs "
              f"(rank {rank}/{n_total}, incl. offset): {drop}")

    return keep, drop


def _compute_condition_diagnostics(
    matrix: np.ndarray,
    labels: List[str],
    *,
    threshold: float = 1e12,
) -> Dict[str, Any]:
    """Summarize conditioning/correlation for a timing design matrix.

    This is diagnostics-only: it never removes or freezes parameters.
    """
    if matrix.ndim != 2:
        raise ValueError("Condition diagnostics require a 2D matrix")

    n_cols = matrix.shape[1]
    if n_cols == 0:
        return {
            "n_params": 0,
            "labels": list(labels),
            "condition_number": 0.0,
            "max_abs_correlation": 0.0,
            "threshold": float(threshold),
            "ill_conditioned": False,
        }

    gram = matrix.T @ matrix
    try:
        condition_number = float(np.linalg.cond(gram))
    except Exception:
        condition_number = float("inf")

    col_norms = np.linalg.norm(matrix, axis=0)
    valid = col_norms > 0.0
    if np.count_nonzero(valid) >= 2:
        normalized = matrix[:, valid] / col_norms[valid]
        corr = np.abs(normalized.T @ normalized)
        np.fill_diagonal(corr, 0.0)
        max_abs_correlation = float(np.max(corr))
    else:
        max_abs_correlation = 0.0

    return {
        "n_params": n_cols,
        "labels": list(labels),
        "condition_number": condition_number,
        "max_abs_correlation": max_abs_correlation,
        "threshold": float(threshold),
        "ill_conditioned": bool(condition_number > float(threshold)),
    }


def _mask_term_diagnostics_for_toas(term_diagnostics: dict, toa_mask: np.ndarray) -> dict:
    """Apply a boolean TOA mask to per-TOA arrays inside term_diagnostics."""
    mask = np.asarray(toa_mask, dtype=bool)
    n = int(mask.sum())
    out = dict(term_diagnostics)
    for key, val in term_diagnostics.items():
        if key == "tempo2_obs_state" and isinstance(val, dict):
            obs = {}
            for obs_key, obs_val in val.items():
                arr = np.asarray(obs_val)
                if arr.ndim >= 1 and arr.shape[0] == mask.shape[0]:
                    obs[obs_key] = arr[mask]
                else:
                    obs[obs_key] = obs_val
            out[key] = obs
        else:
            arr = np.asarray(val)
            if arr.ndim >= 1 and arr.shape[0] == mask.shape[0]:
                out[key] = arr[mask]
    if "metadata" in term_diagnostics and isinstance(term_diagnostics["metadata"], dict):
        meta = dict(term_diagnostics["metadata"])
        if "n_toas" in meta:
            meta["n_toas"] = n
        out["metadata"] = meta
    return out


def _build_setup_common(
    params: Dict[str, Any],
    fit_params: List[str],
    toas_mjd: np.ndarray,
    errors_us: np.ndarray,
    toa_flags: Optional[List[Dict[str, str]]],
    dt_sec_cached: np.ndarray,
    dt_sec_ld: Optional[np.ndarray],
    tdb_mjd: np.ndarray,
    freq_mhz_bary: np.ndarray,
    extras: Dict[str, Any],
    noise_config: object,
    compatibility: str = "pint",
    fd_column_mode: str | None = None,
    verbose: bool = False,
    subtract_noise_sec: Optional[np.ndarray] = None,
    fit_dmx: bool = True,
) -> GeneralFitSetup:
    """Shared setup builder for both file-based and cache-based paths.

    Parameters
    ----------
    params : dict
        Par file parameters (RAJ/DECJ already converted to radians).
    fit_params : list of str
        Already canonicalized and validated parameter names.
    toas_mjd, errors_us, toa_flags : arrays
        TOA data (already masked if applicable).
    dt_sec_cached, dt_sec_ld, tdb_mjd, freq_mhz_bary : arrays
        Precomputed timing arrays (already masked).
    extras : dict
        Data-source-specific arrays: ``prebinary_delay_sec``,
        ``roemer_shapiro_sec``, ``ssb_obs_pos_ls``, ``sw_geometry_pc``.
    noise_config : NoiseConfig
    verbose : bool
    subtract_noise_sec : ndarray of float, optional
        Per-TOA noise realization (in seconds) to subtract from dt_sec_cached
        before fitting. This implements the Tempo2-style workflow where noise
        is subtracted from the data and then refit without that noise process.
    """
    from jug.io.par_reader import normalize_model_params

    normalize_model_params(
        params,
        compatibility=compatibility,
        context="_build_setup_common",
        verbose=verbose,
    )

    # --- White noise scaling (EFAC/EQUAD) and ECORR whitener ---------------
    ecorr_whitener = None
    noise_entries = None
    noise_lines = params.get('_noise_lines')
    if noise_lines and toa_flags is not None:
        from jug.noise.white import parse_noise_lines, apply_white_noise
        
        # No more unsupported noise keywords to warn about
        noise_entries = parse_noise_lines(noise_lines)
        if noise_entries:
            active_entries = [
                e for e in noise_entries
                if (e.kind == 'EFAC' and noise_config.is_enabled("EFAC"))
                or (e.kind == 'EQUAD' and noise_config.is_enabled("EQUAD"))
                or (e.kind == 'ECORR' and noise_config.is_enabled("ECORR"))
            ]
            if active_entries:
                errors_us = apply_white_noise(errors_us, toa_flags, active_entries)
            # Build ECORR whitener if ECORR is enabled
            if noise_config.is_enabled("ECORR"):
                ecorr_entries = [e for e in noise_entries if e.kind == 'ECORR']
                if ecorr_entries:
                    from jug.noise.ecorr import build_ecorr_whitener
                    ecorr_whitener = build_ecorr_whitener(
                        toas_mjd, toa_flags, active_entries
                    )
            if verbose:
                efac_count = sum(1 for e in active_entries if e.kind == 'EFAC')
                equad_count = sum(1 for e in active_entries if e.kind == 'EQUAD')
                ecorr_count = sum(1 for e in active_entries if e.kind == 'ECORR')
                ecorr_msg = ''
                if ecorr_count and ecorr_whitener is not None:
                    n_groups = len(ecorr_whitener.epoch_groups)
                    ecorr_msg = f', {ecorr_count} ECORR ({n_groups} epoch groups)'
                print(f"  Applied white noise: {efac_count} EFAC, {equad_count} EQUAD{ecorr_msg}")

    # --- Red noise and DM noise Fourier bases ------------------------------
    red_noise_basis = None
    red_noise_prior = None
    dm_noise_basis = None
    dm_noise_prior = None
    chromatic_noise_basis = None
    chromatic_noise_prior = None
    from jug.noise.red_noise import parse_red_noise_params, parse_dm_noise_params, parse_chromatic_noise_params
    red_noise_proc = parse_red_noise_params(params)
    dm_noise_proc = parse_dm_noise_params(params)
    chromatic_noise_proc = parse_chromatic_noise_params(params)
    
    # Info message if Tempo2-native red noise format detected
    if "RNAMP" in params and "RNIDX" in params and noise_config.is_enabled("RedNoise"):
        if red_noise_proc is not None and verbose:
            _emit("[SETUP] Converting RNAMP/RNIDX to TNRedAmp/TNRedGam format", verbose)

    if red_noise_proc is not None and noise_config.is_enabled("RedNoise"):
        # PINT evaluates Fourier red-noise phases using absolute barycentric
        # TDB seconds (tdbld * day). Match that convention for GLS parity.
        red_noise_basis, red_noise_prior = red_noise_proc.build_basis_and_prior(
            tdb_mjd, reference_mjd=0.0
        )
        _emit(f"[SETUP] Building RED NOISE basis: {red_noise_basis.shape[1]} columns", verbose)
        if verbose:
            print(f"  Red noise: log10_A={red_noise_proc.log10_A:.3f}, "
                  f"gamma={red_noise_proc.gamma:.3f}, "
                  f"{red_noise_proc.n_harmonics} harmonics -> {red_noise_basis.shape[1]} columns")

    if dm_noise_proc is not None and noise_config.is_enabled("DMNoise"):
        dm_noise_basis, dm_noise_prior = dm_noise_proc.build_basis_and_prior(
            tdb_mjd, freq_mhz_bary, reference_mjd=0.0
        )
        _emit(f"[SETUP] Building DM NOISE basis: {dm_noise_basis.shape[1]} columns", verbose)
        if verbose:
            print(f"  DM noise: log10_A={dm_noise_proc.log10_A:.3f}, "
                  f"gamma={dm_noise_proc.gamma:.3f}, "
                  f"{dm_noise_proc.n_harmonics} harmonics -> {dm_noise_basis.shape[1]} columns")

    if chromatic_noise_proc is not None and noise_config.is_enabled("ChromaticNoise"):        
        chromatic_noise_basis, chromatic_noise_prior = chromatic_noise_proc.build_basis_and_prior(
            tdb_mjd, freq_mhz_bary, reference_mjd=0.0
        )
        _emit(f"[SETUP] Building CHROMATIC NOISE basis: {chromatic_noise_basis.shape[1]} columns", verbose)
        if verbose:
            print(f"  Chromatic noise: log10_A={chromatic_noise_proc.log10_A:.3f}, "
                  f"gamma={chromatic_noise_proc.gamma:.3f}, "
                  f"chrom_idx={chromatic_noise_proc.chrom_idx:.3f}, "
                  f"{chromatic_noise_proc.n_harmonics} harmonics -> {chromatic_noise_basis.shape[1]} columns")

    # --- Band noise and Group noise Fourier bases ----------------------------
    band_noise_bases = None
    band_noise_priors = None
    band_noise_labels = None
    group_noise_bases = None
    group_noise_priors = None
    group_noise_labels = None
    from jug.noise.red_noise import parse_band_noise_params, parse_group_noise_params
    if noise_config.is_enabled("BandNoise"):
        band_procs = parse_band_noise_params(params)
        if band_procs:
            band_noise_bases = []
            band_noise_priors = []
            band_noise_labels = []
            for bp in band_procs:
                F, phi = bp.build_basis_and_prior(
                    tdb_mjd, freq_mhz_bary, reference_mjd=0.0
                )
                band_noise_bases.append(F)
                band_noise_priors.append(phi)
                label = f"BandNoise_{int(bp.freq_lo)}_{int(bp.freq_hi)}"
                band_noise_labels.append(label)
                n_cols = F.shape[1]
                _emit(f"[SETUP] Building BAND NOISE basis ({label}): {n_cols} columns", verbose)

    if noise_config.is_enabled("GroupNoise"):
        group_procs = parse_group_noise_params(params)
        if group_procs:
            group_flags = None
            if toa_flags is not None:
                group_flags = np.array([f.get('group', '') for f in toa_flags])
            group_noise_bases = []
            group_noise_priors = []
            group_noise_labels = []
            for gp in group_procs:
                F, phi = gp.build_basis_and_prior(
                    tdb_mjd, group_flags=group_flags, reference_mjd=0.0
                )
                group_noise_bases.append(F)
                group_noise_priors.append(phi)
                label = f"GroupNoise_{gp.group_name}"
                group_noise_labels.append(label)
                n_cols = F.shape[1]
                _emit(f"[SETUP] Building GROUP NOISE basis ({label}): {n_cols} columns", verbose)

    # GW background noise -- achromatic red process (identical maths to
    # RedNoise) but carried separately so it produces a distinct ``GWNoise``
    # realisation matching PINT's pl_gw_noise. Routed through the generic
    # band-noise Fourier-GP list so it inherits all the augmented-solve,
    # prior, and realisation wiring without a bespoke first-class column path.
    from jug.noise.red_noise import parse_gw_noise_params
    gw_noise_proc = parse_gw_noise_params(params)
    if gw_noise_proc is not None and noise_config.is_enabled("GWNoise"):
        F_gw, phi_gw = gw_noise_proc.build_basis_and_prior(toas_mjd)
        if band_noise_bases is None:
            band_noise_bases, band_noise_priors, band_noise_labels = [], [], []
        band_noise_bases.append(F_gw)
        band_noise_priors.append(phi_gw)
        band_noise_labels.append("GWNoise")
        _emit(f"[SETUP] Building GW NOISE basis: {F_gw.shape[1]} columns", verbose)
        if verbose:
            print(f"  GW noise: log10_A={gw_noise_proc.log10_A:.3f}, "
                  f"gamma={gw_noise_proc.gamma:.3f}, "
                  f"{gw_noise_proc.n_harmonics} harmonics -> {F_gw.shape[1]} columns")

    # Stochastic solar-wind noise -- chromatic Fourier GP scaled by the SW
    # dispersion geometry (matches PINT pl_SW_noise). Also routed through the
    # band-noise list. Needs the per-TOA solar-wind geometry; skipped if absent.
    from jug.noise.red_noise import parse_sw_noise_params
    sw_noise_proc = parse_sw_noise_params(params)
    _sw_geom = extras.get('sw_geometry_pc') if extras else None
    if (sw_noise_proc is not None and noise_config.is_enabled("SWNoise")
            and _sw_geom is not None):
        F_sw, phi_sw = sw_noise_proc.build_basis_and_prior(
            toas_mjd, freq_mhz_bary, _sw_geom)
        if band_noise_bases is None:
            band_noise_bases, band_noise_priors, band_noise_labels = [], [], []
        band_noise_bases.append(F_sw)
        band_noise_priors.append(phi_sw)
        band_noise_labels.append("SWNoise")
        _emit(f"[SETUP] Building SW NOISE basis: {F_sw.shape[1]} columns", verbose)
        if verbose:
            print(f"  SW noise: log10_A={sw_noise_proc.log10_A:.3f}, "
                  f"gamma={sw_noise_proc.gamma:.3f}, "
                  f"{sw_noise_proc.n_harmonics} harmonics -> {F_sw.shape[1]} columns")

    # --- DMX design matrix -------------------------------------------------
    dmx_design_matrix = None
    dmx_labels = None
    from jug.model.dmx import parse_dmx_ranges, build_dmx_design_matrix
    dmx_ranges = parse_dmx_ranges(params)
    if dmx_ranges and noise_config.is_enabled("DMX"):
        dmx_design_matrix, dmx_labels = build_dmx_design_matrix(
            toas_mjd, freq_mhz_bary, dmx_ranges
        )
        if verbose:
            print(f"  DMX: {len(dmx_ranges)} ranges -> {dmx_design_matrix.shape[1]} columns")
        
        # Apply DMEFAC scaling to DMX design matrix
        if noise_lines and toa_flags is not None:
            from jug.noise.white import parse_noise_lines, build_backend_mask
            dmefac_lines = [l for l in noise_lines if l.split()[0].upper() == 'DMEFAC']
            if dmefac_lines:
                # Parse DMEFAC entries
                dmefac_entries = parse_noise_lines(dmefac_lines)
                dmefac_entries = [e for e in dmefac_entries if e.kind == 'DMEFAC']
                
                if dmefac_entries:
                    # Build per-TOA DMEFAC array (default 1.0)
                    dmefac_array = np.ones(len(toas_mjd), dtype=np.float64)
                    for entry in dmefac_entries:
                        mask = build_backend_mask(toa_flags, entry.flag_name, entry.flag_value)
                        dmefac_array[mask] = entry.value
                    
                    # Scale DMX design matrix rows by dividing by DMEFAC
                    # This reduces DM precision for backends with DMEFAC > 1
                    dmx_design_matrix = dmx_design_matrix / dmefac_array[:, np.newaxis]
                    
                    if verbose:
                        n_scaled = np.sum(dmefac_array != 1.0)
                        print(f"  DMEFAC: Applied scaling to {n_scaled}/{len(toas_mjd)} TOAs "
                              f"({len(dmefac_entries)} backend groups)")

    if dmx_labels and fit_dmx:
        # DMX is deterministic timing-model structure, not stochastic noise.
        # It used to ride in the GLS noise basis because its design matrix is
        # basis-like, but keeping it in fit_params makes each nonlinear
        # iteration update the DMX baseline just like PINT.
        #
        # WHICH bins to fit follows the per-bin PAR fit flag, exactly like every
        # other parameter and exactly like PINT (a bin is fit iff flagged free).
        existing = set(fit_params)
        if fit_dmx == "all":
            candidate_dmx = list(dmx_labels)
        else:
            dmx_flags = params.get("_fit_flags", {}) or {}
            candidate_dmx = [label for label in dmx_labels if dmx_flags.get(label)]
        added_dmx = [label for label in candidate_dmx if label not in existing]
        if added_dmx:
            fit_params = list(fit_params) + added_dmx
            if verbose:
                how = "all bins" if fit_dmx == "all" else "PAR-flagged free"
                print(f"  Auto-added {len(added_dmx)} DMX timing parameters ({how})")
        elif verbose:
            print(f"  Holding {len(dmx_labels)} DMX bins fixed at PAR values "
                  f"(no free DMX flags)")
    elif dmx_labels and not fit_dmx and verbose:
        print(f"  fit_dmx=False: holding {len(dmx_labels)} DMX bins fixed at PAR values")

    # --- DMJUMP design matrix ----------------------------------------------
    dmjump_design_matrix = None
    dmjump_labels = None
    if noise_lines and toa_flags is not None:
        from jug.noise.white import build_backend_mask
        
        dmjump_lines = [l for l in noise_lines if l.split()[0].upper() == 'DMJUMP']
        if dmjump_lines:
            # Parse DMJUMP lines: DMJUMP -fe <flag_value> <initial_value>
            dmjump_specs = []
            for line in dmjump_lines:
                parts = line.split()
                if len(parts) >= 4:
                    flag_name = parts[1].lstrip('-')
                    flag_value = parts[2]
                    try:
                        initial_dm_offset = float(parts[3])
                    except ValueError:
                        continue
                    dmjump_specs.append((flag_name, flag_value, initial_dm_offset))
            
            if dmjump_specs:
                # Build DMJUMP design matrix columns
                n_dmjumps = len(dmjump_specs)
                dmjump_design_matrix = np.zeros((len(toas_mjd), n_dmjumps), dtype=np.float64)
                dmjump_labels = []
                
                # DM delay derivative: K_DM / freq^2 (same as DMX columns)
                dm_deriv = K_DM_SEC / (freq_mhz_bary ** 2)
                
                for i, (flag_name, flag_value, initial_offset) in enumerate(dmjump_specs):
                    mask = build_backend_mask(toa_flags, flag_name, flag_value)
                    dmjump_design_matrix[mask, i] = dm_deriv[mask]
                    dmjump_labels.append(f"DMJUMP_{flag_name}_{flag_value}")
                
                if verbose:
                    print(f"  DMJUMP: {n_dmjumps} DM offsets -> {n_dmjumps} columns")

    # --- ECORR GLS basis (alternative to whitener) -------------------------
    ecorr_basis = None
    ecorr_prior = None
    if noise_config.is_enabled("ECORR") and noise_lines and toa_flags is not None:
        from jug.noise.ecorr import build_ecorr_basis_and_prior
        _entries = noise_entries if noise_entries is not None else parse_noise_lines(noise_lines)
        result_ecorr = build_ecorr_basis_and_prior(toas_mjd, toa_flags, _entries)
        if result_ecorr is not None:
            ecorr_basis, ecorr_prior = result_ecorr
            ecorr_whitener = None  # Avoid double-counting
            if verbose:
                print(f"  ECORR: {ecorr_basis.shape[1]} epoch groups in GLS basis")

    # --- Auto-include fit-flagged JUMPs when correlated noise is active ------
    # Without JUMP columns in the GLS design matrix, the Fourier noise basis
    # absorbs per-backend offsets, inflating the noise realization.
    has_correlated_noise = (red_noise_basis is not None or dm_noise_basis is not None
                            or chromatic_noise_basis is not None or ecorr_basis is not None)
    if has_correlated_noise and toa_flags is not None:
        from jug.model.parameter_spec import is_jump_param
        existing_jumps = {p for p in fit_params if is_jump_param(p)}
        jump_lines = params.get('_jump_lines', [])
        added_jumps = []
        for idx, jl in enumerate(jump_lines):
            jname = f'JUMP{idx + 1}'
            if jname in existing_jumps:
                continue
            jparts = jl.strip().split()
            try:
                fit_idx = 5 if jparts[1].upper() == 'MJD' else 4
                if len(jparts) > fit_idx and int(jparts[fit_idx]) == 1:
                    fit_params = list(fit_params) + [jname]
                    added_jumps.append(jname)
            except (IndexError, ValueError):
                pass
        if added_jumps:
            _emit(f"[SETUP] Auto-added {len(added_jumps)} fit-flagged JUMPs for GLS noise fit", verbose)

        # Also auto-add fit-flagged FDJUMPs
        existing_fdjumps = {p for p in fit_params if p.startswith('FDJUMP')}
        fit_flags = params.get('_fit_flags', {})
        added_fdjumps = []
        for key in sorted(params.keys()):
            if key.startswith('FDJUMP') and not key.startswith('_') and key not in existing_fdjumps:
                if fit_flags.get(key):
                    fit_params = list(fit_params) + [key]
                    added_fdjumps.append(key)
        if added_fdjumps:
            _emit(f"[SETUP] Auto-added {len(added_fdjumps)} fit-flagged FDJUMPs for GLS noise fit", verbose)

    # --- Derived weight arrays ---------------------------------------------
    errors_sec = errors_us * 1e-6
    weights = 1.0 / errors_sec**2

    # --- Extract starting parameter values ---------------------------------
    param_values_start = []
    for idx, param in enumerate(fit_params):
        if param not in params:
            # Try canonical name and aliases (e.g., A1DOT <-> XDOT)
            canonical = canonicalize_param_name(param)
            if canonical != param and canonical in params:
                params[param] = params[canonical]
            else:
                # Try all aliases
                from jug.model.parameter_spec import get_spec
                spec = get_spec(param)
                if spec and spec.aliases:
                    for alias in spec.aliases:
                        if alias in params:
                            params[param] = params[alias]
                            break
            if param not in params:
                default_value = _get_param_default_value(param)
                if default_value is None:
                    raise ValueError(f"Parameter {param} not found in .par file and no default available")
                params[param] = default_value
                if verbose:
                    print(f"Warning: {param} not in .par file, using default value: {default_value}")

        value = params[param]
        if param == 'RAJ' and isinstance(value, str):
            from jug.io.par_reader import parse_ra
            value = parse_ra(value)
        elif param == 'DECJ' and isinstance(value, str):
            from jug.io.par_reader import parse_dec
            value = parse_dec(value)
        elif param == 'ELONG':
            value = float(params.get('_ecliptic_lon_deg', params.get('ELONG', 0.0)))
        elif param == 'ELAT':
            value = float(params.get('_ecliptic_lat_deg', params.get('ELAT', 0.0)))
        elif param == 'PMELONG':
            value = float(params.get('_ecliptic_pm_lon', params.get('PMELONG', 0.0)))
        elif param == 'PMELAT':
            value = float(params.get('_ecliptic_pm_lat', params.get('PMELAT', 0.0)))
        elif param == 'SINI' and isinstance(value, str) and value.upper() == 'KIN':
            kin_deg = float(params.get('KIN', 0.0))
            value = float(jnp.sin(jnp.deg2rad(kin_deg)))
        elif param.upper() in HIGH_PRECISION_PARAMS:
            from jug.io.par_reader import get_longdouble
            value = get_longdouble(params, param)
        elif isinstance(value, str):
            value = float(value)
        param_values_start.append(value)

    # --- Classify parameters (spec-driven) ---------------------------------
    spin_params = get_spin_params_from_list(fit_params)
    dm_params = get_dm_params_from_list(fit_params)
    dmx_params_list = [p for p in fit_params if dmx_labels and p in dmx_labels]
    binary_params = get_binary_params_from_list(fit_params)
    astrometry_params = get_astrometry_params_from_list(fit_params)
    fd_params = get_fd_params_from_list(fit_params)
    sw_params = get_sw_params_from_list(fit_params)

    # --- JUMP masks --------------------------------------------------------
    from jug.model.parameter_spec import is_jump_param
    jump_params_list = [p for p in fit_params if is_jump_param(p)]
    jump_masks = _build_jump_masks(params, toa_flags, jump_params_list) if jump_params_list and toa_flags else None

    # Drop JUMPs whose mask is empty (no matching TOAs) -- matches Tempo2 behaviour
    if jump_masks:
        empty_jumps = [jp for jp in jump_params_list if not jump_masks.get(jp, np.zeros(1, dtype=bool)).any()]
        if empty_jumps:
            # Build index set of params to keep
            remove_set = set(empty_jumps)
            keep_indices = [i for i, p in enumerate(fit_params) if p not in remove_set]
            fit_params = [fit_params[i] for i in keep_indices]
            param_values_start = [param_values_start[i] for i in keep_indices]
            for jp in empty_jumps:
                jump_masks.pop(jp, None)
            jump_params_list = [p for p in jump_params_list if p not in remove_set]
            if verbose:
                print(f"  Skipped {len(empty_jumps)} JUMPs with no matching TOAs: {empty_jumps}")

    # Drop linearly dependent JUMPs (rank-deficient mask matrix)
    if jump_masks and len(jump_params_list) > 1:
        keep_jumps, drop_jumps = _drop_degenerate_jumps(
            jump_params_list, jump_masks, weights, verbose=verbose
        )
        if drop_jumps:
            remove_set = set(drop_jumps)
            keep_indices = [i for i, p in enumerate(fit_params) if p not in remove_set]
            fit_params = [fit_params[i] for i in keep_indices]
            param_values_start = [param_values_start[i] for i in keep_indices]
            for jp in drop_jumps:
                jump_masks.pop(jp, None)
            jump_params_list = keep_jumps

    # --- FDJUMP masks ------------------------------------------------------
    fdjump_params_list = [p for p in fit_params if p.startswith('FDJUMP')]
    fdjump_masks = None
    initial_fdjump_delay = None
    if fdjump_params_list and toa_flags:
        from jug.noise.white import build_backend_mask
        fdjump_masks = {}
        for fp in fdjump_params_list:
            meta = params.get(f'_fdjump_meta_{fp}')
            if meta:
                mask = build_backend_mask(toa_flags, meta['flag_name'], meta['flag_value'])
                if mask.any():
                    fdjump_masks[fp] = mask
                else:
                    if verbose:
                        print(f"  Skipped FDJUMP {fp} with no matching TOAs")
        if fdjump_masks:
            from jug.fitting.derivatives_fdjump import compute_fdjump_delay
            initial_fdjump_delay = compute_fdjump_delay(
                params, freq_mhz_bary, fdjump_params_list, fdjump_masks
            )

    # --- DM delay cache ----------------------------------------------------
    initial_dm_delay = None
    if dm_params:
        dm_epoch = params.get('DMEPOCH', params.get('PEPOCH', 55000.0))
        initial_dm_params = {p: params[p] for p in dm_params if p in params}
        initial_dm_delay = compute_dm_delay_fast(tdb_mjd, freq_mhz_bary, initial_dm_params, dm_epoch)

    # --- Observer position (needed for DDK binary and astrometry) ----------
    ssb_obs_pos_ls = extras.get('ssb_obs_pos_ls')
    # Sun position relative to observer (for Shapiro delay recomputation)
    obs_sun_pos_ls = extras.get('obs_sun_pos_ls')
    # Planet positions relative to observer (for planet Shapiro recomputation)
    obs_planet_pos_ls = extras.get('obs_planet_pos_ls')

    initial_dmx_delay = None
    if dmx_design_matrix is not None and dmx_labels:
        initial_dmx_values = np.array([float(params.get(label, 0.0)) for label in dmx_labels])
        initial_dmx_delay = np.asarray(dmx_design_matrix @ initial_dmx_values, dtype=np.float64)

    # --- Binary delay setup ------------------------------------------------
    roemer_shapiro_sec = extras.get('roemer_shapiro_sec')
    prebinary_delay_sec = extras.get('prebinary_delay_sec')
    initial_binary_delay = None
    if binary_params:
        if prebinary_delay_sec is None:
            if roemer_shapiro_sec is None:
                raise ValueError(
                    "Binary fitting requires prebinary_delay_sec or roemer_shapiro_sec. "
                    "Please update compute_residuals_simple to return 'prebinary_delay_sec'."
                )
            prebinary_delay_sec = roemer_shapiro_sec  # Fallback
        toas_prebinary = tdb_mjd - prebinary_delay_sec / SECS_PER_DAY
        initial_binary_delay = np.array(compute_binary_delay(
            toas_prebinary, params, obs_pos_ls=ssb_obs_pos_ls))
    binary_plan = None
    if binary_params:
        from jug.fitting.binary_delay_plan import resolve_binary_structure

        binary_plan = resolve_binary_structure(
            params, fit_params, obs_pos_ls=ssb_obs_pos_ls
        )

    # --- Astrometry delay setup --------------------------------------------
    initial_astrometric_delay = None
    if astrometry_params:
        if ssb_obs_pos_ls is None:
            raise ValueError("Astrometry fitting requires ssb_obs_pos_ls in compute_residuals output.")
        from jug.fitting.derivatives_astrometry import compute_astrometric_delay
        initial_astrometric_delay = np.array(compute_astrometric_delay(
            params, tdb_mjd, ssb_obs_pos_ls, obs_sun_pos_ls=obs_sun_pos_ls,
            obs_planet_pos_ls=obs_planet_pos_ls))

    # --- FD delay setup ----------------------------------------------------
    initial_fd_delay = None
    if fd_params:
        from jug.fitting.derivatives_fd import compute_fd_delay
        initial_fd_params = {p: params[p] for p in fd_params if p in params}
        initial_fd_delay = np.asarray(compute_fd_delay(freq_mhz_bary, initial_fd_params), dtype=np.float64)

    # --- Solar wind delay setup --------------------------------------------
    sw_geometry_pc = extras.get('sw_geometry_pc')
    initial_sw_delay = None
    if sw_params:
        if sw_geometry_pc is None:
            raise ValueError("NE_SW fitting requires sw_geometry_pc.")
        ne_sw_val = float(params.get('NE_SW', params.get('NE1AU', 0.0)))
        initial_sw_delay = K_DM_SEC * ne_sw_val * sw_geometry_pc / (np.array(freq_mhz_bary) ** 2)

    # --- Subtract noise realization from dt_sec (Tempo2-style workflow) ------
    jump_phase = extras.get('jump_phase')
    tzr_phase = extras.get('tzr_phase')
    if subtract_noise_sec is not None:
        dt_sec_cached = dt_sec_cached - subtract_noise_sec
        if dt_sec_ld is not None:
            dt_sec_ld = dt_sec_ld - np.asarray(subtract_noise_sec, dtype=np.longdouble)
        if verbose:
            print(f"  Applied noise subtraction to dt_sec: "
                  f"RMS correction = {np.std(subtract_noise_sec)*1e6:.3f} mus")

    # --- Assemble GeneralFitSetup ------------------------------------------
    resolved_fd_column_mode = _normalize_fd_column_mode(
        fd_column_mode, compatibility=compatibility
    )
    return GeneralFitSetup(
        params=dict(params),
        fit_param_list=fit_params,
        compatibility=str(compatibility).lower(),
        fd_column_mode=resolved_fd_column_mode,
        param_values_start=param_values_start,
        toas_mjd=np.array(toas_mjd),
        freq_mhz=np.array(freq_mhz_bary),
        errors_us=np.array(errors_us),
        errors_sec=np.array(errors_sec),
        weights=np.array(weights),
        dt_sec_cached=np.array(dt_sec_cached),
        dt_sec_ld=np.array(dt_sec_ld, dtype=np.longdouble) if dt_sec_ld is not None else None,
        tdb_mjd=np.array(tdb_mjd),
        initial_dm_delay=initial_dm_delay,
        dm_params=dm_params,
        spin_params=spin_params,
        binary_params=binary_params,
        astrometry_params=astrometry_params,
        fd_params=fd_params,
        sw_params=sw_params,
        roemer_shapiro_sec=roemer_shapiro_sec,
        prebinary_delay_sec=prebinary_delay_sec,
        initial_binary_delay=initial_binary_delay,
        ssb_obs_pos_ls=ssb_obs_pos_ls,
        obs_sun_pos_ls=obs_sun_pos_ls,
        obs_planet_pos_ls=obs_planet_pos_ls,
        initial_astrometric_delay=initial_astrometric_delay,
        initial_fd_delay=initial_fd_delay,
        initial_sw_delay=initial_sw_delay,
        sw_geometry_pc=sw_geometry_pc,
        toa_flags=toa_flags,
        ecorr_whitener=ecorr_whitener,
        red_noise_basis=red_noise_basis,
        red_noise_prior=red_noise_prior,
        dm_noise_basis=dm_noise_basis,
        dm_noise_prior=dm_noise_prior,
        chromatic_noise_basis=chromatic_noise_basis,
        chromatic_noise_prior=chromatic_noise_prior,
        ecorr_basis=ecorr_basis,
        ecorr_prior=ecorr_prior,
        band_noise_bases=band_noise_bases,
        band_noise_priors=band_noise_priors,
        band_noise_labels=band_noise_labels,
        group_noise_bases=group_noise_bases,
        group_noise_priors=group_noise_priors,
        group_noise_labels=group_noise_labels,
        dmx_design_matrix=dmx_design_matrix,
        dmx_labels=dmx_labels,
        initial_dmx_delay=initial_dmx_delay,
        dmjump_design_matrix=dmjump_design_matrix,
        dmjump_labels=dmjump_labels,
        jump_masks=jump_masks,
        fdjump_masks=fdjump_masks,
        fdjump_params=fdjump_params_list,
        initial_fdjump_delay=initial_fdjump_delay,
        jump_phase=jump_phase,
        tzr_phase=tzr_phase,
        noise_config=noise_config,
        binary_plan=binary_plan,
    )


def _build_general_fit_setup_from_files(
    par_file: Path,
    tim_file: Path,
    fit_params: List[str],
    clock_dir: str,
    verbose: bool,
    noise_config: Optional[object] = None,
    compatibility: str = "pint",
    engine_conventions: EngineConventionProfile | None = None,
    fd_column_mode: str | None = None,
    fit_dmx: bool = True,
) -> GeneralFitSetup:
    """Build fitting setup from par/tim files (expensive I/O + compute).

    Parses files, computes residuals, then delegates to the shared
    ``_build_setup_common()`` builder for noise wiring and parameter setup.
    """
    from jug.fitting.forward_delay import _assert_no_epoch_fit_params

    _assert_no_epoch_fit_params(fit_params)
    # Canonicalize and validate fit_params
    fit_params = [canonicalize_param_name(p) for p in fit_params]
    # DMX_* are handled automatically via dmx_design_matrix; strip before validation
    import re as _re
    _dmx_pat = _re.compile(r'^DMX[_\d]')
    fit_params = [p for p in fit_params if not _dmx_pat.match(p)]
    for p in fit_params:
        validate_fit_param(p)

    # Parse files
    params = parse_par_file(par_file)
    from jug.io.par_reader import normalize_model_params

    normalize_model_params(
        params,
        compatibility=compatibility,
        context="create_general_fit_setup",
        verbose=verbose,
    )
    toas_data = parse_tim_file_mjds(tim_file)

    # Tempo2's T2 model uses IAU convention for KIN/KOM.
    # JUG's DDK code (from PINT) uses DT92 convention.
    from jug.io.par_reader import convert_t2_kin_kom_to_ddk_convention
    convert_t2_kin_kom_to_ddk_convention(params)

    # Extract TOA arrays
    toas_mjd = np.array([toa.mjd_int + toa.mjd_frac for toa in toas_data])
    errors_us = np.array([toa.error_us for toa in toas_data])
    toa_flags = [toa.flags for toa in toas_data]

    # Build NoiseConfig
    from jug.engine.noise_mode import NoiseConfig
    if noise_config is None:
        noise_config = NoiseConfig.from_par(params)

    # Compute expensive residuals / delays (the I/O-heavy step)
    if verbose:
        print(f"\nCaching expensive delays...")
    result = compute_residuals_simple(
        par_file, tim_file, clock_dir=clock_dir,
        subtract_tzr=False, verbose=False,
        compatibility=compatibility,
        engine_conventions=engine_conventions,

    )
    toas = toas_data

    return _build_setup_common(
        params=params,
        fit_params=fit_params,
        toas_mjd=toas_mjd,
        errors_us=errors_us,
        toa_flags=toa_flags,
        dt_sec_cached=result['dt_sec'],
        dt_sec_ld=result.get('dt_sec_ld'),
        tdb_mjd=result['tdb_mjd'],
        freq_mhz_bary=result['freq_bary_mhz'],
        extras={
            'prebinary_delay_sec': result.get('prebinary_delay_sec'),
            'roemer_shapiro_sec': result.get('roemer_shapiro_sec'),
            'ssb_obs_pos_ls': result.get('ssb_obs_pos_ls'),
            'obs_sun_pos_ls': result.get('obs_sun_pos_ls'),
            'obs_planet_pos_ls': result.get('obs_planet_pos_ls'),
            'sw_geometry_pc': result.get('sw_geometry_pc'),
            'jump_phase': result.get('jump_phase'),
            'term_diagnostics': result.get('term_diagnostics'),
            'dt_sec': result.get('dt_sec'),
            'freq_bary_mhz': result.get('freq_bary_mhz'),
            'model_mjd': result.get('model_mjd'),
            'toas': toas,
        },
        noise_config=noise_config,
        compatibility=compatibility,
        fd_column_mode=fd_column_mode,
        verbose=verbose,
        fit_dmx=fit_dmx,
    )


def _compute_full_model_residuals(
    params: Dict,
    setup: GeneralFitSetup,
) -> tuple:
    """
    Compute TRUE residuals using the full nonlinear model.
    
    This function recomputes all delays (DM, binary, astrometric) from the
    current parameter values, ensuring the residuals reflect the actual model.
    This is analogous to PINT's ModelState.resids which recomputes the full model.
    
    Parameters
    ----------
    params : dict
        Current parameter dictionary with updated values
    setup : GeneralFitSetup
        The fitting setup with cached geometry data
        
    Returns
    -------
    residuals_sec : np.ndarray
        Time residuals in seconds
    chi2 : float
        Chi-squared statistic
    rms_us : float
        RMS of residuals in microseconds
    wrms_us : float
        Weighted RMS in microseconds
    """
    # Get cached arrays -- use longdouble dt_sec for phase precision
    from jug.residuals.phase import compute_phase_residuals
    dt_sec_base = setup.dt_sec_ld if setup.dt_sec_ld is not None else np.array(setup.dt_sec_cached, dtype=np.longdouble)
    weights = setup.weights
    errors_sec = setup.errors_sec

    # Start with longdouble dt_sec (contains initial delays)
    dt_sec_np = dt_sec_base.copy()
    from jug.fitting.forward_delay import compute_total_delay_change
    delay_change = compute_total_delay_change(
        params, setup, xp=np, binary_plan=getattr(setup, "binary_plan", None)
    )
    dt_sec_np = dt_sec_np - np.asarray(delay_change, dtype=np.longdouble)

    # Update jump_phase for fitted JUMP parameters (JUMPs are phase offsets, not delays)
    current_jump_phase = setup.jump_phase
    if setup.jump_masks:
        jump_params_list = [p for p in (setup.fit_param_list or []) if is_jump_param(p)]
        if jump_params_list:
            from jug.io.par_reader import get_longdouble
            base = setup.jump_phase if setup.jump_phase is not None else np.zeros(len(tdb_mjd), dtype=np.longdouble)
            current_jump_phase = np.array(base, dtype=np.longdouble).copy()
            F0_ld = get_longdouble(params, 'F0')
            for jp in jump_params_list:
                mask = setup.jump_masks.get(jp)
                if mask is not None:
                    initial_val = setup.param_values_start[setup.fit_param_list.index(jp)]
                    current_val = params.get(jp, 0.0)
                    current_jump_phase[mask] += F0_ld * np.longdouble(current_val - initial_val)

    # Phase computation via shared canonical function (longdouble precision)
    residuals_us, residuals_sec, _ = compute_phase_residuals(
        dt_sec_np, params, weights, subtract_mean=True,
        tzr_phase=setup.tzr_phase,
        jump_phase=current_jump_phase
    )

    # Compute statistics
    sum_weights = np.sum(weights)
    # Chi2: use block-diagonal C^{-1} when ECORR whitener is available
    ecorr_w = getattr(setup, 'ecorr_whitener', None)
    if ecorr_w is not None:
        ecorr_w.prepare(errors_sec)
        chi2 = ecorr_w.chi2(residuals_sec)
    else:
        chi2 = np.sum((residuals_sec / errors_sec) ** 2)
    rms_us = np.sqrt(np.sum(residuals_sec**2 * weights) / sum_weights) * 1e6
    wrms_us = np.sqrt(np.sum((residuals_sec * 1e6)**2 * weights) / sum_weights)
    
    return residuals_sec, chi2, rms_us, wrms_us


def _run_general_fit_iterations(
    setup: GeneralFitSetup,
    max_iter: int,
    convergence_threshold: float,
    verbose: bool,
    solver_mode: str = "exact"
) -> Dict:
    """
    Run general fitting iterations using precomputed setup.

    This is the "iterate" phase that reuses cached arrays.
    
    Uses PINT-style damping: each WLS step is validated against the full 
    nonlinear model, and step size is reduced if chi2 worsens.

    Parameters
    ----------
    setup : GeneralFitSetup
        Precomputed setup data
    max_iter : int
        Maximum iterations
    convergence_threshold : float
        Convergence threshold
    verbose : bool
        Print progress
    solver_mode : str, default "exact"
        Solver mode: "exact" (SVD, bit-for-bit reproducible) or
        "fast" (QR/lstsq, faster but may differ slightly).

    Returns
    -------
    result : dict
        Fit results
    """
    # Normalize solver_mode
    solver_mode = solver_mode.lower().strip() if solver_mode else "exact"
    if solver_mode not in ("exact", "fast"):
        solver_mode = "exact"
    
    # Unpack setup
    params = setup.params
    fit_params = setup.fit_param_list
    param_values_start = setup.param_values_start
    toas_mjd = setup.toas_mjd
    freq_mhz = setup.freq_mhz
    errors_us = setup.errors_us
    errors_sec = setup.errors_sec
    weights = setup.weights
    dt_sec_cached = setup.dt_sec_ld if setup.dt_sec_ld is not None else np.array(setup.dt_sec_cached, dtype=np.longdouble)
    tdb_mjd = setup.tdb_mjd
    initial_dm_delay = setup.initial_dm_delay
    initial_dmx_delay = setup.initial_dmx_delay
    dm_params = setup.dm_params
    spin_params = setup.spin_params
    binary_params = setup.binary_params
    initial_binary_delay = setup.initial_binary_delay
    prebinary_delay_sec = setup.prebinary_delay_sec
    astrometry_params = setup.astrometry_params
    initial_astrometric_delay = setup.initial_astrometric_delay
    ssb_obs_pos_ls = setup.ssb_obs_pos_ls
    fd_params = setup.fd_params
    fd_column_mode = setup.fd_column_mode
    fit_compatibility = setup.compatibility
    initial_fd_delay = setup.initial_fd_delay
    sw_params_iter = setup.sw_params
    initial_sw_delay = setup.initial_sw_delay
    sw_geometry_pc = setup.sw_geometry_pc
    jump_masks = setup.jump_masks
    jump_phase_arr = setup.jump_phase

    # Precompute PINT-compatible pre-binary TOAs for binary fitting (only if needed)
    toas_prebinary_for_binary = None
    if binary_params and prebinary_delay_sec is not None:
        toas_prebinary_for_binary = tdb_mjd - prebinary_delay_sec / SECS_PER_DAY
    
    # Initialize iteration
    param_values_curr = param_values_start.copy()
    iteration = 0
    converged = False

    # Pre-compute sum of weights ONCE outside iteration loop (performance optimization)
    # This is mathematically identical - weights array doesn't change during fitting
    sum_weights = np.sum(weights)

    # Pre-compute param list categorization ONCE (these never change during fitting)
    spin_params_list = get_spin_params_from_list(fit_params)
    dm_params_list = get_dm_params_from_list(fit_params)
    dmx_params_list = [p for p in fit_params if setup.dmx_labels and p in setup.dmx_labels]
    binary_params_list = get_binary_params_from_list(fit_params)
    astrometry_params_list = get_astrometry_params_from_list(fit_params)
    fd_params_list = get_fd_params_from_list(fit_params)
    sw_params_list = get_sw_params_from_list(fit_params)
    jump_params_list = [p for p in fit_params if is_jump_param(p)]

    # Pre-import derivative modules once (avoid repeated import lookups in hot loop)
    from jug.fitting.derivatives_spin import compute_spin_derivatives
    from jug.fitting.derivatives_astrometry import (
        compute_astrometric_delay, compute_astrometry_derivatives
    )
    from jug.fitting.derivatives_fd import compute_fd_delay
    from jug.fitting.derivatives_sw import compute_sw_derivatives
    from jug.residuals.phase import compute_phase_residuals
    from jug.io.par_reader import get_longdouble

    # Convergence criteria
    xtol = convergence_threshold
    min_iterations = 5
    
    # Save the exact prefit residual vector from the cached emission times
    # before any fitter update touches params.  In particular, _update_param()
    # rewrites _high_precision entries through float64, which is appropriate
    # for fitted trial values but must not contaminate the reported prefit
    # residuals.
    _, residuals_prefit_sec_start, _ = compute_phase_residuals(
        dt_sec_cached, params, weights, subtract_mean=True,
        tzr_phase=setup.tzr_phase,
        jump_phase=jump_phase_arr,
    )

    # Compute initial full-model chi2 for comparison.
    for i, param in enumerate(fit_params):
        _update_param(params, param, param_values_curr[i])
    _, current_chi2, current_rms_us, _ = _compute_full_model_residuals(params, setup)
    best_chi2 = current_chi2
    best_param_values = param_values_curr.copy()
    best_nonlinear_rms = current_rms_us
    best_noise_coeffs = None  # Fourier/DMX coefficients from augmented solve
    # Save solver data for linear postfit (needed for augmented fits)
    _saved_residuals_sec = None
    _saved_M = None
    _saved_delta_all = None
    _saved_lambda = 1.0
    condition_diagnostics_history: List[Dict[str, Any]] = []
    condition_threshold = 1e12
    _saved_M_labels = None
    _saved_M_n_timing = 0
    _last_gls_factors = None
    cov = None
    gls_step_failed = False
    
    # Track RMS history (using full-model RMS)
    rms_history = [current_rms_us]
    # Accumulated noise signal for TNsubtractPoly (Tempo2 algorithm):
    # Subtract previously estimated noise from residuals before GLS so
    # the noise model only estimates the DELTA noise each iteration.
    _accumulated_noise_sec = np.zeros(len(toas_mjd))
    # Track red and DM noise signals separately for polynomial subtraction
    _accumulated_red_noise_sec = np.zeros(len(toas_mjd))
    _accumulated_dm_noise_sec = np.zeros(len(toas_mjd))
    _accumulated_other_noise_sec = np.zeros(len(toas_mjd))
    _best_ns_rms = None  # best noise-subtracted RMS for GLS damping

    # Precompute noise column counts (constant across iterations)
    n_red_noise_cols = setup.red_noise_basis.shape[1] if getattr(setup, 'red_noise_basis', None) is not None else 0
    n_dm_noise_cols = setup.dm_noise_basis.shape[1] if getattr(setup, 'dm_noise_basis', None) is not None else 0
    n_chromatic_noise_cols = setup.chromatic_noise_basis.shape[1] if getattr(setup, 'chromatic_noise_basis', None) is not None else 0
    n_ecorr_cols = setup.ecorr_basis.shape[1] if getattr(setup, 'ecorr_basis', None) is not None else 0
    # DMX columns are deterministic timing parameters now, not stochastic
    # noise amplitudes. Keep them out of the augmented noise basis.
    n_dmx_cols = 0
    n_dmjump_cols = setup.dmjump_design_matrix.shape[1] if getattr(setup, 'dmjump_design_matrix', None) is not None else 0
    n_band_noise_cols_list = []
    n_band_noise_total = 0
    if getattr(setup, 'band_noise_bases', None):
        for F in setup.band_noise_bases:
            n = F.shape[1]
            n_band_noise_cols_list.append(n)
            n_band_noise_total += n
    n_group_noise_cols_list = []
    n_group_noise_total = 0
    if getattr(setup, 'group_noise_bases', None):
        for F in setup.group_noise_bases:
            n = F.shape[1]
            n_group_noise_cols_list.append(n)
            n_group_noise_total += n
    n_augmented = (n_red_noise_cols + n_dm_noise_cols + n_chromatic_noise_cols
                   + n_ecorr_cols + n_dmx_cols + n_dmjump_cols
                   + n_band_noise_total + n_group_noise_total)

    # Precompute GLS Woodbury products once (noise bases and errors are constant)
    _woodbury_precomputed = None
    _gls_phiinv_raw = None
    _gls_F_noise = None
    _gls_Cinv_one = None
    _gls_one_Cinv_one = None
    if n_augmented > 0:
        # Build phiinv
        _gls_phiinv_raw = np.zeros(n_augmented)
        offset_p = 0
        if n_red_noise_cols > 0:
            _gls_phiinv_raw[offset_p:offset_p + n_red_noise_cols] = 1.0 / setup.red_noise_prior
            offset_p += n_red_noise_cols
        if n_dm_noise_cols > 0:
            _gls_phiinv_raw[offset_p:offset_p + n_dm_noise_cols] = 1.0 / setup.dm_noise_prior
            offset_p += n_dm_noise_cols
        if n_chromatic_noise_cols > 0:
            _gls_phiinv_raw[offset_p:offset_p + n_chromatic_noise_cols] = 1.0 / setup.chromatic_noise_prior
            offset_p += n_chromatic_noise_cols
        if n_ecorr_cols > 0:
            _gls_phiinv_raw[offset_p:offset_p + n_ecorr_cols] = 1.0 / setup.ecorr_prior
            offset_p += n_ecorr_cols
        if n_band_noise_total > 0:
            for bi, bp in enumerate(setup.band_noise_priors):
                nc = n_band_noise_cols_list[bi]
                _gls_phiinv_raw[offset_p:offset_p + nc] = 1.0 / bp
                offset_p += nc
        if n_group_noise_total > 0:
            for gi, gp in enumerate(setup.group_noise_priors):
                nc = n_group_noise_cols_list[gi]
                _gls_phiinv_raw[offset_p:offset_p + nc] = 1.0 / gp
                offset_p += nc
        if n_dmx_cols + n_dmjump_cols > 0:
            _gls_phiinv_raw[offset_p:] = 1e-40

        # Build concatenated noise basis and block info for sparse FtNiF
        noise_parts = []
        noise_block_info = []
        col_off = 0
        n_toa = len(toas_mjd)
        for label, basis, btype in [
            ('red', setup.red_noise_basis, 'dense'),
            ('dm', setup.dm_noise_basis, 'dense'),
            ('chrom', setup.chromatic_noise_basis, 'dense'),
        ]:
            if basis is not None and basis.shape[1] > 0:
                nc = basis.shape[1]
                noise_parts.append(basis)
                noise_block_info.append({'offset': col_off, 'ncols': nc, 'type': btype})
                col_off += nc
        if setup.ecorr_basis is not None and n_ecorr_cols > 0:
            E = setup.ecorr_basis
            noise_parts.append(E)
            # Extract group indices for sparse ECORR computation
            group_indices = []
            for k in range(n_ecorr_cols):
                group_indices.append(np.nonzero(E[:, k])[0])
            noise_block_info.append({
                'offset': col_off, 'ncols': n_ecorr_cols,
                'type': 'ecorr', 'group_indices': group_indices
            })
            col_off += n_ecorr_cols
        if n_band_noise_total > 0:
            for F in setup.band_noise_bases:
                nc = F.shape[1]
                mask = np.any(F != 0, axis=1)
                noise_parts.append(F)
                noise_block_info.append({
                    'offset': col_off, 'ncols': nc,
                    'type': 'masked', 'mask': mask
                })
                col_off += nc
        if n_group_noise_total > 0:
            for F in setup.group_noise_bases:
                nc = F.shape[1]
                mask = np.any(F != 0, axis=1)
                noise_parts.append(F)
                noise_block_info.append({
                    'offset': col_off, 'ncols': nc,
                    'type': 'masked', 'mask': mask
                })
                col_off += nc
        if n_dmx_cols > 0:
            noise_parts.append(setup.dmx_design_matrix)
            noise_block_info.append({
                'offset': col_off, 'ncols': n_dmx_cols, 'type': 'dense'
            })
            col_off += n_dmx_cols
        if n_dmjump_cols > 0:
            noise_parts.append(setup.dmjump_design_matrix)
            noise_block_info.append({
                'offset': col_off, 'ncols': n_dmjump_cols, 'type': 'dense'
            })
            col_off += n_dmjump_cols

        _gls_F_noise = np.hstack(noise_parts)
        _woodbury_precomputed = _precompute_woodbury_products(
            _gls_F_noise, errors_sec, _gls_phiinv_raw,
            noise_block_info=noise_block_info
        )

    if verbose:
        print(f"\n{'Iter':<6} {'RMS (mus)':<12} {'DeltaParam':<15} {'lambda_':<8} {'Status':<20}")
        print("-" * 75)
    
    # Two-phase fitting for GLS (Tempo2-style):
    # Phase 1: WLS iterations to converge timing parameters (raw RMS damping)
    # Phase 2: Single GLS iteration with noise basis for noise-adjusted params
    # Start in GLS phase whenever a noise basis is available (PINT-equivalent):
    # WLS pre-phase with EFAC-scaled errors but no correlated noise model is
    # physically inconsistent — it mis-weights data relative to the full GLS
    # noise model, driving binary params to wrong values (e.g. KOM ~+4° vs -2.5°
    # for J1713).  Direct GLS from initial params (like PINT GLSFitter) avoids
    # this: the joint timing+noise solve self-consistently weights all data.
    _dmx_only = (n_augmented > 0 and
                 n_red_noise_cols == 0 and n_dm_noise_cols == 0 and
                 n_chromatic_noise_cols == 0 and n_ecorr_cols == 0 and
                 n_band_noise_total == 0 and n_group_noise_total == 0)
    _gls_phase = n_augmented > 0  # Always start GLS when noise basis exists
    
    # ITERATION LOOP (Tempo2-style: full step + re-baseline)
    for iteration in range(max_iter):
        # Two-phase GLS: use WLS (no noise basis) until timing params converge,
        # then switch to GLS for a single noise-aware refinement step.
        n_augmented_iter = n_augmented if _gls_phase else 0

        # Update params dict with current values
        for i, param in enumerate(fit_params):
            _update_param(params, param, param_values_curr[i])
        
        # Build design matrix using linearized residuals
        # (We compute residuals for the design matrix using cached delays for spin/DM/binary,
        # but we validate the full step against the true model)
        dt_sec_np = dt_sec_cached.copy()

        # If fitting DM parameters, update dt_sec with new DM delay
        if dm_params:
            dm_epoch = params.get('DMEPOCH', params.get('PEPOCH', 55000.0))
            current_dm_params = {p: params[p] for p in dm_params}
            new_dm_delay = compute_dm_delay_fast(tdb_mjd, freq_mhz, current_dm_params, dm_epoch)
            dm_delay_change = new_dm_delay - initial_dm_delay
            dt_sec_np = dt_sec_np - dm_delay_change

        # If fitting DMX parameters, update dt_sec with new DMX delay.
        # DMX uses the same fixed design matrix as PINT; only bin values move.
        if dmx_params_list and setup.dmx_design_matrix is not None and initial_dmx_delay is not None:
            current_dmx_values = np.array([float(params.get(label, 0.0)) for label in setup.dmx_labels])
            new_dmx_delay = np.asarray(setup.dmx_design_matrix @ current_dmx_values, dtype=np.float64)
            dmx_delay_change = new_dmx_delay - initial_dmx_delay
            dt_sec_np = dt_sec_np - dmx_delay_change

        # If fitting binary parameters, update dt_sec with new binary delay
        # Use PINT-compatible pre-binary time (roemer_shapiro + DM + SW + tropo)
        if binary_params and initial_binary_delay is not None:
            new_binary_delay = np.array(compute_binary_delay(
                toas_prebinary_for_binary, params, obs_pos_ls=ssb_obs_pos_ls))
            binary_delay_change = new_binary_delay - initial_binary_delay
            dt_sec_np = dt_sec_np - binary_delay_change

        # If fitting astrometric parameters, update dt_sec with new astrometric delay
        if astrometry_params and initial_astrometric_delay is not None:
            new_astrometric_delay = np.array(compute_astrometric_delay(
                params, tdb_mjd, ssb_obs_pos_ls,
                obs_sun_pos_ls=setup.obs_sun_pos_ls,
                obs_planet_pos_ls=setup.obs_planet_pos_ls
            ))
            astrometric_delay_change = new_astrometric_delay - initial_astrometric_delay
            dt_sec_np = dt_sec_np - astrometric_delay_change

        # If fitting FD parameters, update dt_sec with new FD delay
        if fd_params and initial_fd_delay is not None:
            current_fd_params = {p: params[p] for p in fd_params if p in params}
            new_fd_delay = np.asarray(compute_fd_delay(freq_mhz, current_fd_params), dtype=np.float64)
            fd_delay_change = new_fd_delay - initial_fd_delay
            dt_sec_np = dt_sec_np - fd_delay_change

        # If fitting FDJUMP parameters, update dt_sec with new FDJUMP delay
        fdjump_params_iter = setup.fdjump_params
        fdjump_masks_iter = setup.fdjump_masks
        if fdjump_params_iter and fdjump_masks_iter:
            from jug.fitting.derivatives_fdjump import compute_fdjump_delay
            new_fdjump_delay = compute_fdjump_delay(
                params, freq_mhz, fdjump_params_iter, fdjump_masks_iter
            )
            initial_fdj = setup.initial_fdjump_delay
            if initial_fdj is not None:
                fdjump_delay_change = new_fdjump_delay - initial_fdj
            else:
                fdjump_delay_change = new_fdjump_delay
            dt_sec_np = dt_sec_np - fdjump_delay_change

        # If fitting SW parameters, update dt_sec with new solar wind delay
        if sw_params_iter and initial_sw_delay is not None:
            ne_sw_val = float(params.get('NE_SW', params.get('NE1AU', 0.0)))
            new_sw_delay = K_DM_SEC * ne_sw_val * sw_geometry_pc / (freq_mhz ** 2)
            sw_delay_change = new_sw_delay - initial_sw_delay
            dt_sec_np = dt_sec_np - sw_delay_change

        # Update jump_phase for fitted JUMP parameters (JUMPs are phase offsets, not delays)
        current_jump_phase = jump_phase_arr
        if jump_params_list and jump_masks:
            base = jump_phase_arr if jump_phase_arr is not None else np.zeros(len(toas_mjd), dtype=np.longdouble)
            current_jump_phase = np.array(base, dtype=np.longdouble).copy()
            F0_ld = get_longdouble(params, 'F0')
            for jp in jump_params_list:
                mask = jump_masks.get(jp)
                if mask is not None:
                    initial_val = param_values_start[fit_params.index(jp)]
                    current_val = params.get(jp, 0.0)
                    current_jump_phase[mask] += F0_ld * np.longdouble(current_val - initial_val)

        # Compute phase residuals from updated dt_sec via shared function (longdouble)
        _, residuals, _ = compute_phase_residuals(
            dt_sec_np, params, weights, subtract_mean=True,
            tzr_phase=setup.tzr_phase,
            jump_phase=current_jump_phase
        )

        # TNsubtractPoly: subtract accumulated noise from previous iterations
        # so GLS only estimates the delta-noise this iteration.
        # Skip for full-noise multi-iter GLS: use full residuals (PINT-style)
        # so the joint augmented solve estimates absolute noise each iteration.
        # Accumulated noise was at old timing params → subtracting it from new
        # residuals is physically wrong and causes divergence.
        _full_noise_gls = _gls_phase and not _dmx_only
        if n_augmented > 0 and np.any(_accumulated_noise_sec != 0) and not _full_noise_gls:
            residuals = residuals - _accumulated_noise_sec

        from jug.fitting.designmatrix_assembly import assemble_analytic_designmatrix

        timing_matrix_native = assemble_analytic_designmatrix(
            setup,
            fit_params,
            params=params,
            output_units="native",
        )
        M_columns = [timing_matrix_native[:, i] for i in range(timing_matrix_native.shape[1])]

        n_timing_params = len(M_columns)
        has_offset = n_augmented_iter > 0
        total_cols = (1 if has_offset else 0) + n_timing_params + n_augmented_iter

        # Build design matrix: timing columns + precomputed noise basis
        n_timing_cols = (1 if has_offset else 0) + n_timing_params
        M = np.empty((len(toas_mjd), total_cols), dtype=np.float64)
        col = 0
        if has_offset:
            # Match PINT's implicit Offset column. The design matrix is in
            # seconds, while Offset is a phase offset in cycles, so
            # d(residual_time)/dOffset = 1/F0.
            M[:, 0] = 1.0 / float(params.get('F0', 1.0))
            col = 1
        for i, mc in enumerate(M_columns):
            M[:, col + i] = np.asarray(mc, dtype=np.float64)
        col += n_timing_params
        if n_augmented_iter > 0:
            M[:, col:] = _gls_F_noise

        # Mean subtraction for WLS (non-augmented) path
        if not has_offset:
            col_means = (weights @ M) / sum_weights
            M -= col_means[np.newaxis, :]
        
        # Solve WLS to get step direction
        # When ECORR whitener is present AND no noise augmentation, pre-whiten
        # residuals and M so the standard WLS solver recovers the GLS solution.
        # When augmented (GLS), skip pre-whitening -- the ECORR basis columns
        # in the augmented system already account for ECORR correlations.
        # When GLS will handle ECORR (n_ecorr_cols > 0), skip whitener in WLS
        # phase too: whitener + mean-subtraction uses wrong weights after whitening,
        # causing ~7° KOM error. WLS with raw errors (like PINT WLSFitter) gives
        # correct binary params as starting point for GLS.
        ecorr_w = getattr(setup, 'ecorr_whitener', None)
        if ecorr_w is not None and n_augmented_iter == 0 and n_ecorr_cols == 0:
            ecorr_w.prepare(errors_sec)
            r_solve = ecorr_w.whiten_residuals(residuals)
            M_solve = ecorr_w.whiten_matrix(M)
            sigma_solve = np.ones_like(errors_sec)  # already whitened
        else:
            r_solve = residuals
            M_solve = M
            sigma_solve = errors_sec

        t0 = 1 if has_offset else 0
        timing_matrix = np.asarray(M_solve[:, t0:t0 + n_timing_params], dtype=np.float64)
        condition_diag = _compute_condition_diagnostics(
            timing_matrix,
            fit_params,
            threshold=condition_threshold,
        )
        condition_diag["iteration"] = iteration + 1
        condition_diagnostics_history.append(condition_diag)
        if condition_diag["ill_conditioned"]:
            warnings.warn(
                "Ill-conditioned multi-parameter fit detected "
                f"(cond={condition_diag['condition_number']:.3e}, "
                f"max|corr|={condition_diag['max_abs_correlation']:.4f}). "
                "Keeping all requested fit parameters (no silent fixing).",
                RuntimeWarning,
            )

        _iter_noise_coeffs = None  # noise Fourier/DMX coefficients this iteration
        _wls_delta_all = None  # full delta including offset for WLS linearized RMS

        if n_augmented_iter > 0:
            # GLS path: augmented SVD solver (Tempo2-style)
            # Solves for timing + noise simultaneously; the SVD naturally
            # regularises degenerate timing-noise directions.
            M_t = M_solve[:, :n_timing_cols]
            F_n = M_solve[:, n_timing_cols:]
            is_final = _gls_phase or (iteration == max_iter - 1)
            # Covariance deferred: only the post-loop consumers need it, and
            # only from the last solve -- materialized once from the factors.
            delta_params, cov, delta_params_all, cov_all, _iter_noise_coeffs, \
                _last_gls_factors = \
                _solve_gls_augmented_svd(M_t, F_n, r_solve, sigma_solve,
                                         _gls_phiinv_raw, has_offset,
                                         n_timing_params,
                                         precomputed=_woodbury_precomputed,
                                         compute_noise_cov=is_final,
                                         M_full=M_solve, defer_cov=True)
        elif solver_mode == "fast":
            # WLS FAST solver: QR-based lstsq with proper conditioning
            r1 = r_solve / sigma_solve
            M1 = M_solve / sigma_solve[:, None]
            col_norms = np.asarray(jnp.sqrt(jnp.sum(jnp.array(M1)**2, axis=0)))
            col_norms = np.where(col_norms == 0, 1.0, col_norms)
            M2 = M1 / col_norms[None, :]
            delta_normalized = np.asarray(jnp.linalg.lstsq(jnp.array(M2), jnp.array(r1), rcond=None)[0])
            delta_all = delta_normalized / col_norms
            M2tM2 = M2.T @ M2
            M2tM2_j = jnp.array(M2tM2)
            try:
                cov_normalized = np.asarray(jnp.linalg.inv(M2tM2_j))
            except Exception:
                cov_normalized = np.asarray(jnp.linalg.pinv(M2tM2_j))
            cov_all = (cov_normalized / col_norms).T / col_norms
            # Strip offset column from delta_params and cov
            delta_params = delta_all[t0:]
            cov = cov_all[t0:, t0:]
            _wls_delta_all = delta_all
        else:
            # WLS EXACT solver: SVD-based (bit-for-bit reproducible)
            delta_all, cov_all, _ = wls_solve_svd(
                residuals=r_solve,
                sigma=sigma_solve,
                M=M_solve,
                threshold=1e-14,
                negate_dpars=False
            )
            delta_all = np.array(delta_all)
            cov_all = np.array(cov_all)
            # Strip offset column
            delta_params = delta_all[t0:]
            cov = cov_all[t0:, t0:]
            _wls_delta_all = delta_all
        
        # Step acceptance strategy depends on fit type:
        # - WLS (n_augmented == 0): Damping loop with raw RMS comparison.
        # - GLS (n_augmented > 0): Damping loop using noise-subtracted RMS.
        #   The raw RMS is dominated by correlated noise and barely changes
        #   between iterations, causing over-damping. By subtracting the
        #   Wiener-filter noise estimate, we expose the true timing improvement.
        lambda_ = 1.0
        step_accepted = False
        chi2_decrease = 0
        
        # NaN/Inf guard
        trial_param_values = [
            param_values_curr[i] + delta_params[i]
            for i in range(len(fit_params))
        ]
        if any(np.isnan(v) or np.isinf(v) for v in trial_param_values):
            if verbose:
                print(f"         (step rejected: NaN/Inf in parameters)")
            param_values_curr = list(best_param_values)
            # A NaN step is a failed solve, never convergence.
            gls_step_failed = True
            converged = False
            break

        if n_augmented_iter > 0:
            # GLS phase: apply timing corrections from augmented SVD.
            # The augmented SVD jointly fits timing params + noise coefficients,
            # giving the MAP estimate of both. We use these SVD noise coefficients
            # directly (Tempo2-style) — never recompute via Wiener filter on
            # nonlinear residuals, which would absorb nonlinear mismatch as noise.
            lambda_ = 1.0
            step_accepted = True

            # Compute noise-subtracted RMS at current (WLS) point for baseline
            _wls_ns_rms = None
            if _woodbury_precomputed is not None:
                _L_sigma = _woodbury_precomputed['L_sigma']
                _Ni_pre = _woodbury_precomputed['Ni']
            else:
                _Ni_pre = 1.0 / (sigma_solve ** 2)
                _Sigma_tmp = F_n.T @ (F_n * _Ni_pre[:, None])
                _Sigma_tmp[np.diag_indices(F_n.shape[1])] += _gls_phiinv_raw
                _L_sigma = _scipy_linalg.cho_factor(_Sigma_tmp, lower=True, check_finite=False)
            _a_wls = _scipy_linalg.cho_solve(
                _L_sigma, F_n.T @ (r_solve * _Ni_pre), check_finite=False)
            _wls_ns_rms = np.sqrt(np.mean((r_solve - F_n @ _a_wls) ** 2)) * 1e6

            # GLS step damping against the MARGINALIZED chi^2 (r^T C^{-1} r,
            # the actual objective the augmented solve minimizes over timing
            # params). The previous unconditional full-step acceptance let the
            # solve enter a stable 2-cycle (e.g. F0 ping-pong at |dp|~0.18
            # sigma on J1909+TNRed, NS-RMS worsening on every other step).
            # Halve lambda until the marginalized objective stops worsening;
            # at convergence the full step is accepted unchanged.
            # Precompute C^{-1} 1 once for offset-gauge profiling (constant
            # across iterations: depends only on N, F, phi).
            if _gls_Cinv_one is None:
                _ones = np.ones(len(_Ni_pre))
                _u1 = F_n.T @ (_ones * _Ni_pre)
                _gls_Cinv_one = (_ones * _Ni_pre
                                 - (F_n @ _scipy_linalg.cho_solve(
                                     _L_sigma, _u1, check_finite=False)) * _Ni_pre)
                _gls_one_Cinv_one = float(_ones @ _gls_Cinv_one)
            base_gls_obj = _gls_marginalized_chi2(
                np.asarray(r_solve, dtype=float), _Ni_pre, F_n, _L_sigma,
                _gls_Cinv_one, _gls_one_Cinv_one)
            lambda_ = 1.0
            # Profiled Woodbury objectives have an absolute numerical floor from
            # cancellation of two large quadratic forms. Treat sub-millithreshold
            # changes as equal; otherwise harmless near-converged steps get damped
            # and their conditional noise realization moves along timing/noise
            # degeneracies (J1747: ~100 ns despite picosecond full-step parity).
            gls_obj_atol = float(os.environ.get("JUG_GLS_OBJ_ATOL", "1e-3"))
            trial_param_values = None
            step_accepted = False
            for _damp in range(8):
                trial_param_values = [
                    param_values_curr[i] + lambda_ * delta_params[i]
                    for i in range(len(fit_params))
                ]
                for i, p in enumerate(fit_params):
                    _update_param(params, p, trial_param_values[i])
                nl_r_gls, trial_nl_chi2, trial_nl_rms, _ = \
                    _compute_full_model_residuals(params, setup)
                trial_gls_obj = _gls_marginalized_chi2(
                    np.asarray(nl_r_gls, dtype=float), _Ni_pre, F_n, _L_sigma,
                    _gls_Cinv_one, _gls_one_Cinv_one)
                if _damp == 0 and trial_gls_obj > base_gls_obj + max(gls_obj_atol, 0.1):
                    # Second-order correction, see _MAX_CURVATURE_CORRECTIONS.
                    _d, _d_all = np.array(delta_params, float), np.array(delta_params_all, float)
                    _r_try = nl_r_gls
                    for _ in range(_MAX_CURVATURE_CORRECTIONS):
                        _c = _solve_gls_augmented_svd(
                            M_t, F_n, np.asarray(_r_try, dtype=float), sigma_solve,
                            _gls_phiinv_raw, has_offset, n_timing_params,
                            precomputed=_woodbury_precomputed,
                            compute_noise_cov=False, M_full=M_solve, defer_cov=True)
                        _d, _d_all = _d + np.asarray(_c[0]), _d_all + np.asarray(_c[2])
                        _try = [param_values_curr[i] + _d[i] for i in range(len(fit_params))]
                        if not np.all(np.isfinite(_d)):
                            break
                        for i, p in enumerate(fit_params):
                            _update_param(params, p, _try[i])
                        _r_try, _chi2_try, _rms_try, _ = _compute_full_model_residuals(params, setup)
                        _obj_try = _gls_marginalized_chi2(
                            np.asarray(_r_try, dtype=float), _Ni_pre, F_n, _L_sigma,
                            _gls_Cinv_one, _gls_one_Cinv_one)
                        if _obj_try <= base_gls_obj:
                            delta_params, delta_params_all = _d, _d_all
                            _iter_noise_coeffs = _c[4]
                            trial_param_values, nl_r_gls = _try, _r_try
                            trial_nl_chi2, trial_nl_rms = _chi2_try, _rms_try
                            trial_gls_obj = _obj_try
                            break
                if _damp == 0:
                    _full_step_change = abs(trial_gls_obj - base_gls_obj)
                if trial_gls_obj <= base_gls_obj + gls_obj_atol:
                    step_accepted = True
                    break
                lambda_ *= 0.5

            if not step_accepted:
                # Every evaluated trial worsened the nonlinear marginalized
                # objective. Restore the exact current state and stop rather than
                # accepting a known-bad fallback step. This mirrors PINT downhill
                # best-state retention without rebuilding a full GLS state.
                for i, p in enumerate(fit_params):
                    _update_param(params, p, param_values_curr[i])
                # A rejected step is a failure only if it was significant. With
                # strong red noise (B1937+21) the objective is a small difference
                # of large numbers and rounds at the 1e-2 level, so a finished
                # fit can see every trial "worsen". It is converged if the full
                # step left the objective flat, or moved no parameter by more
                # than 1e-2 sigma.
                converged = _full_step_change <= float(
                    os.environ.get("JUG_GLS_REJECT_CHI2", "0.1"))
                if not converged and _last_gls_factors is not None:
                    _sig_rej = _gls_param_sigmas(_last_gls_factors)
                    _dp_rej = np.abs(np.asarray(delta_params, dtype=float))
                    _ratio_rej = np.where(
                        _sig_rej > 0, _dp_rej / np.where(_sig_rej > 0, _sig_rej, 1.0), 0.0)
                    converged = bool(np.max(_ratio_rej) <= float(
                        os.environ.get("JUG_GLS_REJECT_TOL", "1e-2")))
                gls_step_failed = not converged
                if _saved_M is None:
                    _saved_M = M.copy()
                    _saved_M_labels = (['OFFSET'] if has_offset else []) + list(fit_params)
                    _saved_M_n_timing = n_timing_cols
                _saved_lambda = 0.0
                if verbose and gls_step_failed:
                    print("         (GLS step failed: all damped trials worsened "
                          "the objective; retaining current state)")
                break

            # Noise coefficients consistent with the (possibly damped) step:
            # optimal a given the damped timing step, from the LINEARIZED
            # residual (Wiener with the precomputed Sigma factor). At
            # lambda=1 this equals the jointly-fit coefficients up to solver
            # precision. (Never refit noise on nonlinear residuals — that
            # absorbs timing-model nonlinear structure as noise.)
            if lambda_ < 1.0:
                _r_lin_damped = (np.asarray(r_solve, dtype=float)
                                 - M_solve[:, :n_timing_cols]
                                 @ (lambda_ * delta_params_all[:n_timing_cols]))
                _gls_noise = _scipy_linalg.cho_solve(
                    _L_sigma, F_n.T @ (_r_lin_damped * _Ni_pre),
                    check_finite=False)
            else:
                _gls_noise = _iter_noise_coeffs
            _gls_ns_rms = np.sqrt(np.mean((nl_r_gls - F_n @ _gls_noise) ** 2)) * 1e6

            if verbose:
                print(f"         GLS: NS-RMS {_wls_ns_rms:.4f} -> {_gls_ns_rms:.4f} us"
                      f" (NL-RMS {trial_nl_rms:.4f} us, lambda={lambda_:.3f}, "
                      f"obj {base_gls_obj:.6f} -> {trial_gls_obj:.6f})")

            # Accept GLS corrections: update params and save state
            param_values_curr = trial_param_values
            best_param_values = trial_param_values.copy()
            current_rms_us = trial_nl_rms
            current_chi2 = trial_nl_chi2
            best_nonlinear_rms = trial_nl_rms
            best_chi2 = trial_nl_chi2
            # Effective (damped) delta for the convergence test below.
            delta_params = [lambda_ * d for d in delta_params]

            _saved_residuals_sec = residuals.copy()
            _saved_M = M.copy()
            _saved_M_labels = (['OFFSET'] if has_offset else []) + list(fit_params)
            _saved_M_n_timing = n_timing_cols
            # Build full delta_all matching M's column layout (timing + noise)
            _saved_delta_all = np.zeros(M.shape[1])
            _saved_delta_all[:n_timing_cols] = lambda_ * delta_params_all[:n_timing_cols]
            if _iter_noise_coeffs is not None:
                _saved_delta_all[n_timing_cols:] = _gls_noise
            _saved_cov_all = cov_all
            _saved_lambda = lambda_
            if _iter_noise_coeffs is not None:
                best_noise_coeffs = _gls_noise.copy()  # SVD jointly-fit coefficients
        else:
            # Per-parameter max step limits to prevent basin-hopping in highly
            # nonlinear angular params (e.g. KIN near 42° in DDK model).
            _MAX_STEP = {'KIN': 5.0, 'KOM': 10.0}  # degrees
            for _i, _p in enumerate(fit_params):
                if _p in _MAX_STEP:
                    _lim = _MAX_STEP[_p]
                    if abs(delta_params[_i]) > _lim:
                        delta_params[_i] = np.sign(delta_params[_i]) * _lim

            # WLS path: damping loop — try full step, halve if nonlinear model worsens.
            lambda_ = 1.0
            for damping_iter in range(8):
                trial_param_values = [
                    param_values_curr[i] + lambda_ * delta_params[i]
                    for i in range(len(fit_params))
                ]
                for i, p in enumerate(fit_params):
                    _update_param(params, p, trial_param_values[i])
                _r_try, trial_nl_chi2, trial_nl_rms, _ = _compute_full_model_residuals(params, setup)
                if damping_iter == 0 and trial_nl_rms >= best_nonlinear_rms * (1.0 + 1e-6):
                    # Second-order correction, see _MAX_CURVATURE_CORRECTIONS.
                    _d, _d_all = np.array(delta_params, float), np.array(_wls_delta_all, float)
                    for _ in range(_MAX_CURVATURE_CORRECTIONS):
                        _r_try = np.asarray(_r_try, dtype=float)
                        if ecorr_w is not None:
                            _r_try = ecorr_w.whiten_residuals(_r_try)
                        _c_all = np.array(wls_solve_svd(
                            residuals=_r_try, sigma=sigma_solve, M=M_solve,
                            threshold=1e-14, negate_dpars=False)[0])
                        _d, _d_all = _d + _c_all[t0:], _d_all + _c_all
                        if not np.all(np.isfinite(_d)):
                            break
                        _try = [param_values_curr[i] + _d[i] for i in range(len(fit_params))]
                        for i, p in enumerate(fit_params):
                            _update_param(params, p, _try[i])
                        _r_try, _chi2_try, _rms_try, _ = _compute_full_model_residuals(params, setup)
                        if _rms_try < best_nonlinear_rms:
                            delta_params, _wls_delta_all = _d, _d_all
                            trial_param_values = _try
                            trial_nl_chi2, trial_nl_rms = _chi2_try, _rms_try
                            break

                if trial_nl_rms < best_nonlinear_rms * (1.0 + 1e-6):
                    step_accepted = True
                    param_values_curr = trial_param_values
                    best_param_values = trial_param_values.copy()
                    best_nonlinear_rms = min(best_nonlinear_rms, trial_nl_rms)
                    current_rms_us = trial_nl_rms
                    current_chi2 = trial_nl_chi2
                    best_chi2 = trial_nl_chi2

                    _saved_residuals_sec = residuals.copy()
                    _saved_M = M.copy()
                    _saved_M_labels = (['OFFSET'] if has_offset else []) + list(fit_params)
                    _saved_M_n_timing = n_timing_cols
                    _saved_delta_all = (lambda_ * _wls_delta_all).copy()
                    _saved_lambda = lambda_
                    break
                lambda_ *= 0.5

        if not step_accepted:
            # Restore best params
            param_values_curr = list(best_param_values)
            if _saved_M is None:
                # First step rejected: callers still need the design matrix.
                _saved_residuals_sec = residuals.copy()
                _saved_M = M.copy()
                _saved_M_labels = (['OFFSET'] if has_offset else []) + list(fit_params)
                _saved_M_n_timing = n_timing_cols
                _saved_delta_all = np.zeros(M.shape[1])
                _saved_lambda = 0.0
            for i, p in enumerate(fit_params):
                _update_param(params, p, param_values_curr[i])
            if iteration >= min_iterations:
                # Repeated rejection means either "already at the minimum" or
                # "the derivatives do not describe the model". The chi2 gain
                # that the linear step promised tells them apart.
                _promised = float(np.sum((M_solve @ _wls_delta_all / sigma_solve) ** 2))
                converged = _promised <= float(
                    os.environ.get("JUG_WLS_REJECT_CHI2", "0.1"))
                gls_step_failed = not converged
                if not converged:
                    warnings.warn(
                        "Fit stopped without converging: every step was rejected "
                        f"although the linear model promised a chi2 gain of {_promised:.3g}. "
                        "Check the starting values and the model derivatives.",
                        RuntimeWarning)
                if verbose:
                    print(f"         (step rejected: nonlinear RMS {trial_nl_rms:.3f} > best {best_nonlinear_rms:.3f}, "
                          f"{'converged' if converged else 'NOT converged'})")
                break
            else:
                if verbose:
                    print(f"         (step rejected: nonlinear RMS {trial_nl_rms:.3f} > best {best_nonlinear_rms:.3f}, continuing...)")

        # Re-baseline after accepted step: recompute all fitted delays at
        # accepted params and update dt_sec_cached + initial_*_delay so the
        # next iteration computes only SMALL delay changes.
        if step_accepted:
            if dm_params:
                dm_epoch = params.get('DMEPOCH', params.get('PEPOCH', 55000.0))
                accepted_dm = compute_dm_delay_fast(tdb_mjd, freq_mhz,
                    {p: params[p] for p in dm_params}, dm_epoch)
                dt_sec_cached = dt_sec_cached - (accepted_dm - initial_dm_delay)
                initial_dm_delay = accepted_dm
                setup.initial_dm_delay = accepted_dm

            if dmx_params_list and setup.dmx_design_matrix is not None and initial_dmx_delay is not None:
                accepted_dmx_values = np.array([float(params.get(label, 0.0)) for label in setup.dmx_labels])
                accepted_dmx = np.asarray(setup.dmx_design_matrix @ accepted_dmx_values, dtype=np.float64)
                dt_sec_cached = dt_sec_cached - (accepted_dmx - initial_dmx_delay)
                initial_dmx_delay = accepted_dmx
                setup.initial_dmx_delay = accepted_dmx

            if binary_params and initial_binary_delay is not None:
                accepted_binary = np.array(compute_binary_delay(
                    toas_prebinary_for_binary, params, obs_pos_ls=ssb_obs_pos_ls))
                dt_sec_cached = dt_sec_cached - (accepted_binary - initial_binary_delay)
                initial_binary_delay = accepted_binary
                setup.initial_binary_delay = accepted_binary

            if astrometry_params and initial_astrometric_delay is not None:
                accepted_astro = np.array(compute_astrometric_delay(
                    params, tdb_mjd, ssb_obs_pos_ls,
                    obs_sun_pos_ls=setup.obs_sun_pos_ls,
                    obs_planet_pos_ls=setup.obs_planet_pos_ls))
                dt_sec_cached = dt_sec_cached - (accepted_astro - initial_astrometric_delay)
                initial_astrometric_delay = accepted_astro
                setup.initial_astrometric_delay = accepted_astro

            if fd_params and initial_fd_delay is not None:
                accepted_fd = np.asarray(compute_fd_delay(freq_mhz,
                    {p: params[p] for p in fd_params if p in params}), dtype=np.float64)
                dt_sec_cached = dt_sec_cached - (accepted_fd - initial_fd_delay)
                initial_fd_delay = accepted_fd
                setup.initial_fd_delay = accepted_fd

            if sw_params_iter and initial_sw_delay is not None:
                ne_sw_val = float(params.get('NE_SW', params.get('NE1AU', 0.0)))
                accepted_sw = K_DM_SEC * ne_sw_val * sw_geometry_pc / (freq_mhz ** 2)
                dt_sec_cached = dt_sec_cached - (accepted_sw - initial_sw_delay)
                initial_sw_delay = accepted_sw
                setup.initial_sw_delay = accepted_sw

            # Update setup's dt_sec baseline so _compute_full_model_residuals
            # evaluates from the re-baselined state (not original params).
            if setup.dt_sec_ld is not None:
                setup.dt_sec_ld = dt_sec_cached.copy()
            setup.dt_sec_cached = np.float64(dt_sec_cached).copy()

            # Re-evaluate nonlinear RMS with fresh baselines
            nl_resid_sec, current_chi2, current_rms_us, _ = _compute_full_model_residuals(params, setup)
            best_nonlinear_rms = current_rms_us
            best_chi2 = current_chi2

            # ----- Accumulated noise tracking + TNsubtractPoly -----
            # Track the noise contribution and remove polynomial component.
            # Tempo2 applies TNsubtractPoly once after convergence, not every
            # iteration.  We track noise each iteration but only decompose
            # the polynomial at the end (see post-convergence block below).
            if n_augmented_iter > 0 and _iter_noise_coeffs is not None and not _dmx_only and not _gls_phase:
                # Split noise coefficients into red and DM components.
                # DMX-only GLS skips accumulation: DMX is solved fresh each
                # iteration (equivalent to PINT WLS with DMX as timing params).
                # Full-noise GLS also skips accumulation: joint solve gives
                # absolute noise coefficients each iteration (PINT-style).
                # Accumulating delta-noise between GLS iterations diverges
                # because accumulated noise at old params is subtracted from
                # residuals at new params → physically wrong.
                damped_coeffs = lambda_ * _iter_noise_coeffs
                coeff_offset = 0
                if n_red_noise_cols > 0:
                    red_coeffs = damped_coeffs[coeff_offset:coeff_offset + n_red_noise_cols]
                    _accumulated_red_noise_sec += setup.red_noise_basis @ red_coeffs
                    coeff_offset += n_red_noise_cols
                if n_dm_noise_cols > 0:
                    dm_coeffs = damped_coeffs[coeff_offset:coeff_offset + n_dm_noise_cols]
                    _accumulated_dm_noise_sec += setup.dm_noise_basis @ dm_coeffs
                    coeff_offset += n_dm_noise_cols

                # Rebuild combined accumulated noise for subtraction
                _accumulated_noise_sec = (
                    _accumulated_red_noise_sec.copy()
                    + _accumulated_dm_noise_sec.copy()
                    + _accumulated_other_noise_sec.copy()
                )
                # Accumulate remaining noise components (chromatic, ecorr, etc.)
                if coeff_offset < len(damped_coeffs):
                    other_delta = (
                        _gls_F_noise[:, coeff_offset:] @ damped_coeffs[coeff_offset:]
                    )
                    _accumulated_other_noise_sec += other_delta
                    _accumulated_noise_sec += other_delta
        
        # Track RMS history (full-model RMS)
        rms_history.append(current_rms_us)

        # Check convergence based on parameter changes becoming small
        param_norm = np.linalg.norm(np.asarray(param_values_curr, dtype=np.float64))
        delta_norm = np.linalg.norm(delta_params)
        param_converged = delta_norm <= xtol * (param_norm + xtol)
        
        # Also check RMS convergence (if RMS change is tiny, we've converged)
        rms_converged = False
        if len(rms_history) >= 2:
            rms_change = abs(rms_history[-1] - rms_history[-2])
            # Stop when chi2 changes by < 1e-3. The older absolute test (1e-8 us)
            # can sit below round-off, so a finished fit was never flagged.
            rms_converged = rms_change < 1e-8 or (
                current_rms_us > 0
                and 2.0 * rms_change / current_rms_us * current_chi2 < 1e-3)
        
        if n_augmented_iter == 0 and _wls_delta_all is not None:
            # chi2 of a bright pulsar with small error bars can jitter by more than
            # the test above while no parameter moves. The gain the last step
            # promised is its squared length in sigma: done below 0.1 sigma.
            _step_chi2 = float(np.sum((M_solve @ np.asarray(_wls_delta_all) / sigma_solve) ** 2))
            rms_converged = rms_converged or _step_chi2 < 1e-2

        converged = iteration >= min_iterations and (param_converged or rms_converged)

        # Two-phase: when WLS converges and noise basis exists, switch to GLS
        # for one final noise-aware refinement iteration.
        _wls_to_gls_switch = False
        if converged and n_augmented > 0 and not _gls_phase:
            _gls_phase = True
            _wls_to_gls_switch = True
            converged = False  # Continue for GLS iteration
        elif _gls_phase and n_augmented_iter > 0 and iteration >= min_iterations:
            # GLS phase (full-noise or DMX-only): iterate like PINT GLSFitter
            # does — re-evaluate model each step until timing params converge.
            # Scale-AWARE criterion: every parameter's step must be a small
            # fraction of its own posterior uncertainty, max_i |dp_i|/sigma_i
            # <= tol. The previous mixed-unit norm test (||dp|| <= 1e-6*||p||)
            # was dimensionally meaningless: ||p|| is dominated by
            # epoch-valued parameters (TASC ~5e4), giving an effective
            # absolute tolerance of ~0.05 that any step passes — full-noise
            # GLS stopped after 2 iterations with parameters still moving
            # (17.6 -> 8.3 ns JUG-PINT improvement on J1909+TNRed when
            # iterated to convergence). sigma comes from the current
            # iteration's SVD factors (cheap diagonal, no full cov).
            # GLS convergence owns the decision in this phase. Do not retain
            # the generic RMS-stability result: RMS can be stable while a weakly
            # constrained timing parameter still creates sub-ns structure.
            converged = False
            gls_dtol = float(os.environ.get('JUG_GLS_DTOL', '1e-5'))
            if _last_gls_factors is not None:
                _sig = _gls_param_sigmas(_last_gls_factors)
                _dp = np.abs(np.asarray(delta_params, dtype=float))
                _ratio = np.where(_sig > 0, _dp / np.where(_sig > 0, _sig, 1.0), 0.0)
                if np.max(_ratio) <= gls_dtol:
                    converged = True
            # PINT-style chi2-improvement early stop (mirrors DownhillFitter's
            # required_chi2_decrease=1e-2): declare converged once an accepted
            # step buys less than JUG_GLS_CHI2_STOP in the marginalized objective.
            # This refuses to chase negligible chi2 gains down degenerate
            # directions = overfitting protection (cf J1022 held-out CV). Env-
            # gated, DEFAULT 0 = OFF (original param-change convergence only,
            # bit-unchanged). NOTE: a global value is a bias-variance tradeoff
            # (helps overfit-prone pulsars, can under-fit others e.g. J1017);
            # the principled use is CV-selected per pulsar.
            _chi2_stop = float(os.environ.get('JUG_GLS_CHI2_STOP', '0'))
            if iteration >= 10 and not converged:
                # The step test above can sit below round-off for near-degenerate
                # parameters; by now a gain under 1e-3 means the fit is finished.
                _chi2_stop = max(_chi2_stop, 1e-3)
            if _chi2_stop > 0.0 and not converged:
                try:
                    if (base_gls_obj - trial_gls_obj) < _chi2_stop:
                        converged = True
                except NameError:
                    pass

        if verbose:
            status = ""
            if _wls_to_gls_switch:
                status = "→ WLS done, GLS next"
            elif converged and _gls_phase:
                status = "[x] GLS converged"
            elif converged:
                if param_converged:
                    status = "[x] Params converged"
                elif rms_converged:
                    status = "[x] RMS stable"
            max_delta = np.max(np.abs(delta_params))
            phase_label = "GLS" if n_augmented_iter > 0 else ""
            print(f"{iteration+1:<6} {current_rms_us:>11.6f}  {max_delta:>13.6e}  {_saved_lambda:<8.4f} {status:<20} {phase_label}")

        if converged:
            break

    # Use best parameters found
    for i, param in enumerate(fit_params):
        _update_param(params, param, best_param_values[i])
        param_values_curr[i] = best_param_values[i]

    # ----- TNsubtractPoly (post-convergence) -----
    # Tempo2 algorithm: fit timing-model polynomials to the accumulated
    # noise signals and transfer the polynomial component into timing
    # parameters.  This prevents the correlated-noise model from absorbing
    # low-order polynomial timing signal (F0/F1 in red noise, DM/DM1/DM2
    # in DM noise).  Applied once after convergence, matching Tempo2.
    # Controlled by par file parameter TNsubtractPoly. DEFAULT OFF: the joint
    # GLS solve already produces the PINT/enterprise gauge (low-frequency
    # noise power split between timing polynomial and Fourier coefficients by
    # the prior); transferring the realization's polynomial into F0/F1/DM is
    # the TEMPO2 gauge convention and breaks parameter parity with PINT.
    # Set TNSUBTRACTPOLY 1 in the par to opt in.
    _tn_subtract_poly = int(params.get('TNSUBTRACTPOLY', 0))
    _tn_poly_applied = False
    if n_augmented > 0 and _tn_subtract_poly and (
            np.any(_accumulated_red_noise_sec != 0)
            or np.any(_accumulated_dm_noise_sec != 0)):

        # Red noise → F0/F1 + offset
        _tn_spin_fit = [p for p in ['F0', 'F1'] if p in fit_params]
        if n_red_noise_cols > 0 and _tn_spin_fit:
            dt_for_spin = setup.dt_sec_ld if setup.dt_sec_ld is not None else setup.dt_sec_cached
            _tn_spin_derivs = compute_spin_derivatives(
                params,
                tdb_mjd,
                _tn_spin_fit,
                compatibility=fit_compatibility,
                dt_sec=np.asarray(dt_for_spin, dtype=np.float64),
            )
            _tn_cols = [_tn_spin_derivs[p] for p in _tn_spin_fit]
            _tn_cols.append(np.ones(len(toas_mjd)))  # constant offset
            M_poly = np.column_stack(_tn_cols)
            w = 1.0 / errors_sec
            Mw = M_poly * w[:, None]
            yw = _accumulated_red_noise_sec * w
            try:
                dp = np.linalg.lstsq(Mw, yw, rcond=None)[0]
                poly_signal = M_poly @ dp
                _accumulated_red_noise_sec -= poly_signal
                for ci, sp in enumerate(_tn_spin_fit):
                    pi = fit_params.index(sp)
                    param_values_curr[pi] += dp[ci]
                    _update_param(params, sp, param_values_curr[pi])
                    best_param_values[pi] = param_values_curr[pi]
                _tn_poly_applied = True
                if verbose:
                    dp_strs = [f"{sp}={dp[ci]:+.6e}" for ci, sp in enumerate(_tn_spin_fit)]
                    print(f"TNsubtractPoly (red): {', '.join(dp_strs)}")
            except Exception:
                pass

        # DM noise → DM/DM1/DM2
        _tn_dm_fit = [p for p in ['DM', 'DM1', 'DM2'] if p in fit_params]
        if n_dm_noise_cols > 0 and _tn_dm_fit:
            _tn_dm_derivs = compute_dm_derivatives(
                params, tdb_mjd, freq_mhz, _tn_dm_fit)
            _tn_dm_cols = [_tn_dm_derivs[p] for p in _tn_dm_fit]
            M_dm_poly = np.column_stack(_tn_dm_cols)
            w = 1.0 / errors_sec
            Mw = M_dm_poly * w[:, None]
            yw = _accumulated_dm_noise_sec * w
            try:
                dp = np.linalg.lstsq(Mw, yw, rcond=None)[0]
                poly_signal = M_dm_poly @ dp
                _accumulated_dm_noise_sec -= poly_signal
                for ci, dp_name in enumerate(_tn_dm_fit):
                    pi = fit_params.index(dp_name)
                    param_values_curr[pi] += dp[ci]
                    _update_param(params, dp_name, param_values_curr[pi])
                    best_param_values[pi] = param_values_curr[pi]
                _tn_poly_applied = True
                if verbose:
                    dp_strs = [f"{dp_name}={dp[ci]:+.6e}" for ci, dp_name in enumerate(_tn_dm_fit)]
                    print(f"TNsubtractPoly (DM):  {', '.join(dp_strs)}")
            except Exception:
                pass

        # Update accumulated noise after polynomial subtraction
        _accumulated_noise_sec = (
            _accumulated_red_noise_sec + _accumulated_dm_noise_sec
            + _accumulated_other_noise_sec
        )
    
    # Compute final residuals.
    # For augmented fits (noise basis columns), use LINEAR postfit residuals
    # (r_pre - M @ delta). The nonlinear recompute + separate DMX subtraction
    # introduces an offset mismatch because the solver jointly optimizes timing,
    # DMX, and an offset column, but the split approach doesn't correctly account
    # for the joint offset. The linear postfit is exact for single-iteration WLS
    # and matches PINT's behavior.
    # For WLS fits, the delta-based nonlinear evaluation accumulates cross-term
    # errors over iterations; the linearized postfit from the final iteration is
    # more accurate (matching Tempo2's approach).
    # Returned residuals must match the returned final parameters. TNsubtractPoly
    # can change F0/F1/DM after the final GLS solve; always recompute nonlinearly.
    residuals_final_sec, final_chi2, final_rms_us, final_wrms_us = (
        _compute_full_model_residuals(params, setup)
    )
    residuals_final_us = residuals_final_sec * 1e6
    
    # Compute prefit residuals.  Do not recompute them from ``setup`` here:
    # accepted fitter steps re-baseline setup.dt_sec_* and setup.initial_*_delay
    # to the current parameters.  Reusing that mutated setup with start params
    # produces a hybrid residual vector.
    for i, param in enumerate(fit_params):
        _update_param(params, param, param_values_start[i])

    residuals_prefit_sec = np.asarray(residuals_prefit_sec_start, dtype=np.float64)
    residuals_prefit_us = residuals_prefit_sec * 1e6
    prefit_rms_us = np.sqrt(np.sum(residuals_prefit_sec**2 * weights) / np.sum(weights)) * 1e6
    
    # Restore final parameter values
    for i, param in enumerate(fit_params):
        _update_param(params, param, param_values_curr[i])
    
    # Materialize deferred GLS covariance (bitwise-identical to the inline
    # computation the solver used to do every iteration; see
    # _gls_cov_from_factors). cov is non-None here only if a WLS-path solve
    # was the last to run and already produced it.
    if cov is None and _last_gls_factors is not None:
        cov, cov_all = _gls_cov_from_factors(_last_gls_factors, compute_noise_cov=True)

    # Compute uncertainties
    uncertainties = {param: np.sqrt(cov[i, i]) for i, param in enumerate(fit_params)}

    # Use noise coefficients from the joint GLS solve.
    # After damped iterations, the noise coefficients may correspond to a
    # different timing solution. Re-solve for optimal noise at the final
    # nonlinear residuals using the Woodbury identity (noise-only Wiener filter).
    # This is appropriate post-convergence because the timing model is fixed.
    noise_realizations = {}
    noise_coefficients = {}
    gls_debug = {}
    final_dmx_params = {}
    final_dmx_uncertainties = {}

    # GUI/backward-compatibility: expose deterministic DMX as the same
    # per-TOA realization keys the GUI already knows how to overlay/subtract.
    # Internally DMX is now fitted through timing columns, not F_noise.
    if setup.dmx_design_matrix is not None and setup.dmx_labels is not None:
        initial_dmx_values = np.array([float(param_values_start[fit_params.index(label)])
                                       for label in setup.dmx_labels if label in fit_params])
        final_dmx_values = np.array([float(params.get(label, 0.0))
                                     for label in setup.dmx_labels if label in fit_params])
        dmx_fit_labels = [label for label in setup.dmx_labels if label in fit_params]
        if dmx_fit_labels:
            dmx_cols = [setup.dmx_labels.index(label) for label in dmx_fit_labels]
            F_dmx = setup.dmx_design_matrix[:, dmx_cols]
            dmx_delta = final_dmx_values - initial_dmx_values
            noise_realizations['DMX'] = (F_dmx @ dmx_delta) * 1e6
            dmx_fit_indices = [fit_params.index(label) for label in dmx_fit_labels]
            if cov is not None and cov.shape[0] >= len(fit_params):
                C_dmx = cov[np.ix_(dmx_fit_indices, dmx_fit_indices)]
                noise_realizations['DMX_err'] = np.sqrt(
                    np.maximum(np.sum((F_dmx @ C_dmx) * F_dmx, axis=1), 0.0)
                ) * 1e6
            for label in dmx_fit_labels:
                final_dmx_params[label] = float(params.get(label, 0.0))
                if label in uncertainties:
                    final_dmx_uncertainties[label] = float(uncertainties[label])

    if n_augmented > 0:
        # Re-solve noise at the final nonlinear residuals
        nl_resid_sec, _, _, _ = _compute_full_model_residuals(params, setup)

        # Collect noise basis and prior
        noise_bases = []
        noise_labels = []
        noise_ncols = []
        offset = 0
        if n_red_noise_cols > 0 and setup.red_noise_basis is not None:
            noise_bases.append(setup.red_noise_basis)
            noise_labels.append(('RedNoise', n_red_noise_cols))
            noise_ncols.append(n_red_noise_cols)
        if n_dm_noise_cols > 0 and setup.dm_noise_basis is not None:
            noise_bases.append(setup.dm_noise_basis)
            noise_labels.append(('DMNoise', n_dm_noise_cols))
            noise_ncols.append(n_dm_noise_cols)
        if n_chromatic_noise_cols > 0 and setup.chromatic_noise_basis is not None:
            noise_bases.append(setup.chromatic_noise_basis)
            noise_labels.append(('ChromaticNoise', n_chromatic_noise_cols))
            noise_ncols.append(n_chromatic_noise_cols)
        if n_ecorr_cols > 0 and setup.ecorr_basis is not None:
            noise_bases.append(setup.ecorr_basis)
            noise_labels.append(('ECORR', n_ecorr_cols))
            noise_ncols.append(n_ecorr_cols)
        if n_band_noise_total > 0 and setup.band_noise_bases is not None:
            for bi, F in enumerate(setup.band_noise_bases):
                noise_bases.append(F)
                noise_labels.append((setup.band_noise_labels[bi], n_band_noise_cols_list[bi]))
                noise_ncols.append(n_band_noise_cols_list[bi])
        if n_group_noise_total > 0 and setup.group_noise_bases is not None:
            for gi, F in enumerate(setup.group_noise_bases):
                noise_bases.append(F)
                noise_labels.append((setup.group_noise_labels[gi], n_group_noise_cols_list[gi]))
                noise_ncols.append(n_group_noise_cols_list[gi])
        if n_dmx_cols > 0 and setup.dmx_design_matrix is not None:
            noise_bases.append(setup.dmx_design_matrix)
            noise_labels.append(('DMX', n_dmx_cols))
            noise_ncols.append(n_dmx_cols)
        if n_dmjump_cols > 0 and setup.dmjump_design_matrix is not None:
            noise_bases.append(setup.dmjump_design_matrix)
            noise_labels.append(('DMJUMP', n_dmjump_cols))
            noise_ncols.append(n_dmjump_cols)

        if noise_bases:
            F_all = np.hstack(noise_bases)
            Ninv = 1.0 / errors_sec**2
            FtNi = F_all.T * Ninv[np.newaxis, :]
            FtNiF = FtNi @ F_all
            FtNiF[np.diag_indices_from(FtNiF)] += _gls_phiinv_raw

            if best_noise_coeffs is not None:
                # GLS path: use SVD jointly-fit noise coefficients directly.
                # These are the MAP estimate from the joint timing+noise solve.
                # Recomputing via Wiener on nonlinear residuals would absorb
                # nonlinear timing-model mismatch as spurious oscillatory noise.
                optimal_noise_coeffs = best_noise_coeffs
                try:
                    L = _scipy_linalg.cho_factor(FtNiF)
                    C_post = _scipy_linalg.cho_solve(L, np.eye(FtNiF.shape[0]))
                except Exception:
                    C_post = None
            else:
                # WLS path: Wiener filter on residuals (standard approach)
                try:
                    L = _scipy_linalg.cho_factor(FtNiF)
                    optimal_noise_coeffs = _scipy_linalg.cho_solve(L, FtNi @ nl_resid_sec)
                    C_post = _scipy_linalg.cho_solve(L, np.eye(FtNiF.shape[0]))
                except Exception:
                    optimal_noise_coeffs = np.zeros(n_augmented)
                    C_post = None

            if _saved_residuals_sec is not None and _saved_M is not None:
                gls_debug = {
                    'saved_residuals_sec': np.asarray(_saved_residuals_sec).copy(),
                    'saved_design_matrix': np.asarray(_saved_M).copy(),
                    'saved_delta_all': np.asarray(_saved_delta_all).copy(),
                    'n_timing_cols': n_timing_cols,
                    'noise_labels': list(noise_labels),
                    'noise_phiinv': np.asarray(_gls_phiinv_raw).copy(),
                    'errors_sec': np.asarray(errors_sec).copy(),
                }

            # Build noise realizations from re-solved coefficients
            offset = 0
            for label, nc in noise_labels:
                coeffs = optimal_noise_coeffs[offset:offset + nc]
                idx = [i for i, (l, _) in enumerate(noise_labels) if l == label][0]
                F = noise_bases[idx]
                noise_coefficients[label] = coeffs.copy()
                noise_realizations[label] = (F @ coeffs) * 1e6
                if C_post is not None:
                    C_block = C_post[offset:offset + nc, offset:offset + nc]
                    noise_realizations[f'{label}_err'] = np.sqrt(np.sum((F @ C_block) * F, axis=1)) * 1e6

                # DMX/DMJUMP: subtract from residuals (timing model, not noise)
                if label == 'DMX':
                    if setup.dmx_labels is not None:
                        dmx_sigmas = None
                        if C_post is not None:
                            dmx_sigmas = np.sqrt(np.maximum(np.diag(C_block), 0.0))
                        for i_dmx, (dmx_name, dmx_delta) in enumerate(zip(setup.dmx_labels, coeffs)):
                            final_dmx_params[dmx_name] = (
                                float(params.get(dmx_name, 0.0)) + float(dmx_delta)
                            )
                            if dmx_sigmas is not None:
                                dmx_sigma = float(dmx_sigmas[i_dmx])
                                final_dmx_uncertainties[dmx_name] = dmx_sigma
                                uncertainties[dmx_name] = dmx_sigma
                    if _saved_residuals_sec is None:
                        residuals_final_sec = residuals_final_sec - F @ coeffs
                        residuals_final_us = residuals_final_sec * 1e6
                elif label == 'DMJUMP':
                    if _saved_residuals_sec is None:
                        residuals_final_sec = residuals_final_sec - F @ coeffs
                        residuals_final_us = residuals_final_sec * 1e6
                offset += nc

    # Recompute final stats with DMX-absorbed residuals
    # Re-subtract weighted mean (DMX absorption shifts the mean)
    weights = setup.weights
    sum_weights = np.sum(weights)
    wmean = np.sum(weights * residuals_final_sec) / sum_weights
    residuals_final_sec = residuals_final_sec - wmean
    residuals_final_us = residuals_final_sec * 1e6
    ecorr_w = getattr(setup, 'ecorr_whitener', None)
    if ecorr_w is not None:
        ecorr_w.prepare(errors_sec)
        final_chi2 = ecorr_w.chi2(residuals_final_sec)
    else:
        final_chi2 = np.sum((residuals_final_sec / errors_sec) ** 2)
    final_rms_us = np.sqrt(np.sum(residuals_final_sec**2 * weights) / sum_weights) * 1e6
    final_wrms_us = np.sqrt(np.sum((residuals_final_sec * 1e6)**2 * weights) / sum_weights)

    raw_final_rms_us = final_rms_us
    raw_final_chi2 = final_chi2
    noise_subtracted_rms_us = None
    noise_subtracted_chi2 = None
    if n_augmented > 0 and noise_realizations:
        noise_total_us = np.zeros(len(residuals_final_us))
        for key, vals in noise_realizations.items():
            if not key.endswith('_err') and len(vals) == len(noise_total_us):
                if key not in ('DMX', 'DMJUMP'):  # already applied in residuals_final_sec
                    noise_total_us += vals
        whitened_us = residuals_final_us - noise_total_us
        whitened_sec = whitened_us * 1e-6
        whitened_sec -= np.sum(weights * whitened_sec) / sum_weights
        if ecorr_w is not None:
            ecorr_w.prepare(errors_sec)
            noise_subtracted_chi2 = ecorr_w.chi2(whitened_sec)
        else:
            noise_subtracted_chi2 = np.sum((whitened_sec / errors_sec) ** 2)
        noise_subtracted_rms_us = (
            np.sqrt(np.sum(whitened_sec**2 * weights) / sum_weights) * 1e6
        )

    return {
        'final_params': {param: params[param] for param in fit_params},
        # Longdouble fitted values (sub-float64-ULP precision; the iteration
        # carries np.longdouble). Session uses these for the post-fit
        # _high_precision strings -- float64 'final_params' cannot represent
        # sub-ULP F0 refinements that GLS red-noise fits require.
        'final_params_ld': {param: np.longdouble(param_values_curr[i])
                            for i, param in enumerate(fit_params)},
        'uncertainties': uncertainties,
        'final_rms': raw_final_rms_us,
        'noise_subtracted_rms': noise_subtracted_rms_us,
        'prefit_rms': prefit_rms_us,
        'converged': converged,
        'iterations': iteration + 1,
        'residuals_us': residuals_final_us,
        'residuals_prefit_us': residuals_prefit_us,
        'errors_us': errors_us,
        'tdb_mjd': tdb_mjd,
        'covariance': cov,
        'final_chi2': raw_final_chi2,
        'noise_subtracted_chi2': noise_subtracted_chi2,
        'noise_realizations': noise_realizations,
        'noise_coefficients': noise_coefficients,
        'gls_debug': gls_debug,
        'final_dmx_params': final_dmx_params,
        'final_dmx_uncertainties': final_dmx_uncertainties,
        'n_noise_params': n_augmented + (1 if n_augmented > 0 else 0),
        'final_dmx_params': final_dmx_params,
        'final_dmx_uncertainties': final_dmx_uncertainties,
        'fit_diagnostics': {
            'condition_threshold': condition_threshold,
            'ill_conditioned': any(d.get('ill_conditioned', False) for d in condition_diagnostics_history),
            'condition_history': condition_diagnostics_history,
            'requested_fit_params': list(fit_params),
        },
        'design_matrix': (_saved_M[:, :_saved_M_n_timing].copy()
                          if _saved_M is not None else None),
        'step_failed': gls_step_failed,
        'design_matrix_labels': _saved_M_labels,
    }




def _build_general_fit_setup_from_cache(
    session_cached_data: Dict[str, Any],
    params_dict: Dict[str, float],
    fit_params: List[str],
    toa_mask: Optional[np.ndarray] = None,
    noise_config: Optional[object] = None,
    subtract_noise_sec: Optional[np.ndarray] = None,
    compatibility: str = "pint",
    fd_column_mode: str | None = None,
    fit_dmx: bool = True,
    verbose: bool = False,
) -> GeneralFitSetup:
    """Build fitting setup from TimingSession cached data (fast, no I/O).

    Extracts arrays from cache, applies TOA mask, then delegates to the
    shared ``_build_setup_common()`` builder for noise wiring and
    parameter setup.
    
    Parameters
    ----------
    subtract_noise_sec : ndarray of float, optional
        Per-TOA noise realization (in seconds) to subtract from dt_sec_cached.
        If provided, toa_mask is applied before passing to _build_setup_common.
    """
    from jug.fitting.forward_delay import _assert_no_epoch_fit_params

    _assert_no_epoch_fit_params(fit_params)
    # Canonicalize and validate fit_params
    fit_params = [canonicalize_param_name(p) for p in fit_params]
    import re as _re
    _dmx_pat = _re.compile(r'^DMX[_\d]')
    fit_params = [p for p in fit_params if not _dmx_pat.match(p)]
    for p in fit_params:
        validate_fit_param(p)



    # Extract cached arrays
    dt_sec_cached = session_cached_data['dt_sec']
    dt_sec_ld = session_cached_data.get('dt_sec_ld')
    tdb_mjd = session_cached_data['tdb_mjd']
    freq_mhz_bary = session_cached_data['freq_bary_mhz']
    toas_mjd = session_cached_data['toas_mjd']
    errors_us = session_cached_data['errors_us']
    toa_flags = session_cached_data.get('toa_flags')

    # Build extras dict (pre-masking)
    extras = {
        'prebinary_delay_sec': session_cached_data.get('prebinary_delay_sec'),
        'roemer_shapiro_sec': session_cached_data.get('roemer_shapiro_sec'),
        'ssb_obs_pos_ls': session_cached_data.get('ssb_obs_pos_ls'),
        'obs_sun_pos_ls': session_cached_data.get('obs_sun_pos_ls'),
        'obs_planet_pos_ls': session_cached_data.get('obs_planet_pos_ls'),
        'sw_geometry_pc': session_cached_data.get('sw_geometry_pc'),
        'jump_phase': session_cached_data.get('jump_phase'),
        'tzr_phase': session_cached_data.get('tzr_phase'),
        'term_diagnostics': session_cached_data.get('term_diagnostics'),
        'dt_sec': session_cached_data.get('dt_sec'),
        'freq_bary_mhz': session_cached_data.get('freq_bary_mhz'),
        'model_mjd': session_cached_data.get('model_mjd'),
        'toas': session_cached_data.get('toas'),
    }

    # Apply TOA mask if provided
    if toa_mask is not None:
        dt_sec_cached = dt_sec_cached[toa_mask]
        if dt_sec_ld is not None:
            dt_sec_ld = dt_sec_ld[toa_mask]
        tdb_mjd = tdb_mjd[toa_mask]
        freq_mhz_bary = freq_mhz_bary[toa_mask]
        toas_mjd = toas_mjd[toa_mask]
        errors_us = errors_us[toa_mask]
        if toa_flags is not None:
            toa_flags = [toa_flags[i] for i, m in enumerate(toa_mask) if m]
        if subtract_noise_sec is not None:
            subtract_noise_sec = subtract_noise_sec[toa_mask]
        for key in (
            'prebinary_delay_sec',
            'roemer_shapiro_sec',
            'ssb_obs_pos_ls',
            'obs_sun_pos_ls',
            'obs_planet_pos_ls',
            'sw_geometry_pc',
            'jump_phase',
            'dt_sec',
            'freq_bary_mhz',
            'model_mjd',
        ):
            if extras.get(key) is not None:
                extras[key] = extras[key][toa_mask]
        if extras.get('term_diagnostics') is not None:
            extras['term_diagnostics'] = _mask_term_diagnostics_for_toas(
                extras['term_diagnostics'], toa_mask
            )
        if extras.get('toas') is not None:
            extras['toas'] = [
                toa for toa, keep in zip(extras['toas'], toa_mask) if keep
            ]

    # Handle missing prebinary_delay_sec with informative warning
    if extras.get('prebinary_delay_sec') is None and extras.get('roemer_shapiro_sec') is not None:
        import warnings
        warnings.warn(
            "Cache missing 'prebinary_delay_sec' - falling back to roemer_shapiro_sec only.\n"
            "  FIX: Restart with fresh data or call session.compute_residuals(force_recompute=True).",
            UserWarning, stacklevel=2,
        )

    # Build NoiseConfig
    from jug.engine.noise_mode import NoiseConfig
    if noise_config is None:
        _emit("[FITTER] noise_config was None, auto-detecting from par file", verbose)
        noise_config = NoiseConfig.from_par(params_dict)
    else:
        enabled = {k: v for k, v in noise_config.enabled.items() if v}
        _emit(f"[FITTER] noise_config received, enabled: {list(enabled.keys())}", verbose)

    return _build_setup_common(
        params=params_dict,
        fit_params=fit_params,
        toas_mjd=toas_mjd,
        errors_us=errors_us,
        toa_flags=toa_flags,
        dt_sec_cached=dt_sec_cached,
        dt_sec_ld=dt_sec_ld,
        tdb_mjd=tdb_mjd,
        freq_mhz_bary=freq_mhz_bary,
        extras=extras,
        noise_config=noise_config,
        compatibility=compatibility,
        fd_column_mode=fd_column_mode,
        verbose=verbose,
        subtract_noise_sec=subtract_noise_sec,
        fit_dmx=fit_dmx,
    )


def fit_parameters_optimized_cached(
    setup: GeneralFitSetup,
    max_iter: int = 100,
    convergence_threshold: float = 1e-14,
    verbose: bool = False,
    solver_mode: str = "exact"
) -> Dict:
    """
    Fit parameters using precomputed setup (cached path).

    This is the public cached entrypoint that produces IDENTICAL results
    to fit_parameters_optimized() but reuses cached arrays.

    Parameters
    ----------
    setup : GeneralFitSetup
        Precomputed setup from _build_general_fit_setup_from_cache
    max_iter : int
        Maximum iterations
    convergence_threshold : float
        Convergence threshold
    verbose : bool
        Print progress
    solver_mode : str, default "exact"
        Solver mode: "exact" (SVD, bit-for-bit reproducible) or
        "fast" (QR/lstsq, faster but may differ slightly).

    Returns
    -------
    result : dict
        Fit results (identical format to fit_parameters_optimized)
    """
    total_start = time.time()

    # Run iterations (single pass with improved convergence criteria)
    result = _run_general_fit_iterations(
        setup, max_iter, convergence_threshold, verbose, solver_mode=solver_mode
    )
    
    total_time = time.time() - total_start
    result['total_time'] = total_time
    result['cache_time'] = 0.0  # Already cached
    result['jit_time'] = 0.0
    
    return result


def _fit_parameters_general(
    par_file: Path,
    tim_file: Path,
    fit_params: List[str],
    max_iter: int,
    convergence_threshold: float,
    clock_dir: str,
    verbose: bool,
    device: Optional[str],
    compatibility: str = "pint",
    engine_conventions: EngineConventionProfile | None = None,
    fd_column_mode: str | None = None,
    fit_dmx: bool = True,
) -> Dict:
    """General parameter fitter -- handles any parameter combination.

    Fits any mix of spin, DM, astrometric, binary, FD, solar-wind,
    JUMP, and DMX parameters.  This is the file-based path; the GUI
    uses fit_parameters_optimized_cached() instead.
    """
    
    total_start = time.time()
    
    # STEP 1: Build setup from files (expensive)
    cache_start = time.time()
    setup = _build_general_fit_setup_from_files(
        par_file, tim_file, fit_params, clock_dir, verbose,
        compatibility=compatibility,
        engine_conventions=engine_conventions,
        fd_column_mode=fd_column_mode,
        fit_dmx=fit_dmx,
    )
    cache_time = time.time() - cache_start
    
    if verbose:
        spin_params = setup.spin_params
        dm_params = setup.dm_params
        binary_params = setup.binary_params
        param_summary = []
        if spin_params:
            param_summary.append(f"{len(spin_params)} spin")
        if dm_params:
            param_summary.append(f"{len(dm_params)} DM")
        if binary_params:
            param_summary.append(f"{len(binary_params)} binary")
        print(f"\nFitting {' + '.join(param_summary)} parameters")
        for param, val in zip(setup.fit_param_list, setup.param_values_start):
            print(_format_param_value_for_print(param, val))
        print(f"  TOAs: {len(setup.toas_mjd)}")
        print(f"  Cached dt_sec in {cache_time:.3f}s")
    
    # STEP 2: Run iterations (fast, reuses setup)
    result = _run_general_fit_iterations(
        setup, max_iter, convergence_threshold, verbose
    )
    
    total_time = time.time() - total_start
    
    # Add timing info
    result['total_time'] = total_time
    result['cache_time'] = cache_time
    result['jit_time'] = 0.0
    
    # Print results
    if verbose:
        print(f"\n{'='*80}")
        print("RESULTS")
        print(f"{'='*80}")
        print(f"Converged: {result['converged']}")
        print(f"Iterations: {result['iterations']}")
        print(f"Final RMS: {result['final_rms']:.6f} mus")
        print(f"\nFitted parameters:")
        for param in setup.fit_param_list:
            val = result['final_params'].get(param)
            err = result['uncertainties'].get(param, 0)
            if val is not None:
                print(_format_param_value_for_print(param, val, err))
        print(f"\nTotal time: {total_time:.3f}s")
        print(f"Cache time: {cache_time:.3f}s")
        print(f"{'='*80}")
    
    return result
