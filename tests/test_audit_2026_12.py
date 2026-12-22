"""Regression tests for silent errors found in the Dec 2026 audit.

Each test compares the design matrix with a numerical derivative of the
residuals, or two par files that must describe the same pulsar.
"""
import math
import warnings

import numpy as np
import pytest

from jug.engine.session import TimingSession
from jug.io.par_reader import parse_par_file

BASE = """PSR J0000+0000
RAJ 10:00:00.0 1 0.0001
DECJ -10:00:00.0 1 0.001
F0 200.0 1 1e-12
F1 -1e-15 1 1e-19
PEPOCH 57000
POSEPOCH 57000
DM 10.0
PMRA 5.0 1 0.01
PMDEC -5.0 1 0.01
PX 1.0 1 0.1
EPHEM DE440
UNITS TDB
"""
KEP = "PB 5.0 1 1e-9\nA1 10.0 1 1e-6\nT0 57001.0 1 1e-4\nECC 0.1 1 1e-7\nOM 40.0 1 1e-4\n"
ELL = "PB 5.0 1 1e-9\nA1 10.0 1 1e-6\nTASC 57001.0 1 1e-7\nEPS1 1e-6 1 1e-8\nEPS2 2e-6 1 1e-8\n"


@pytest.fixture(scope="module")
def tim(tmp_path_factory):
    path = tmp_path_factory.mktemp("audit") / "t.tim"
    mjds = 56000.0 + np.sort(np.random.default_rng(1).uniform(0, 2000, 250))
    path.write_text("FORMAT 1\n" + "".join(
        f"t{i} {1000 + 4 * (i % 200)}.0 {m:.13f} 1.0 gbt\n" for i, m in enumerate(mjds)))
    return path


def _residuals(tmp_path, text, tim, name="p.par"):
    par = tmp_path / name
    par.write_text(text)
    s = TimingSession(par, tim, verbose=False)
    return np.asarray(s.compute_residuals()["residuals_us"], float) * 1e3


def _wrap(d, period_ns=5e6):
    d = d - np.median(d)
    d = d - np.round(d / period_ns) * period_ns
    return d - d.mean()


def _check_column(tmp_path, text, tim, name, step):
    par = tmp_path / "c.par"
    par.write_text(text)
    s = TimingSession(par, tim, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = s.fit_parameters(max_iter=1, verbose=False)
    labels = list(r["design_matrix_labels"])
    col = np.asarray(r["design_matrix"], float)[:, labels.index(name)]
    line = next(x for x in text.splitlines() if x.split()[0] == name)
    value = float(line.split()[1])

    def at(v):
        new = line.replace(line.split()[1], repr(v), 1)
        return _residuals(tmp_path, text.replace(line, new), tim)

    numeric = _wrap(at(value + step) - at(value - step)) / 2.0
    design = -(col - col.mean()) * step * 1e9
    assert np.std(numeric) > 0.5, "step too small to test"
    assert np.std(numeric - design) < 0.03 * np.std(numeric), name


@pytest.mark.parametrize("extra,name,step", [
    ("H3 3e-7 1 1e-8\nSTIG 0.8 1 0.01\n", "H3", 1e-8),
    ("H3 3e-7 1 1e-8\nSTIG 0.8 1 0.01\n", "STIG", 0.005),
    ("H3 3e-7 1 1e-8\nSTIG -0.2 1 0.01\n", "STIG", 0.01),
    ("H3 3e-7 1 1e-8\nSTIG 0.01 1 0.01\n", "STIG", 0.01),
    ("H3 3e-7 1 1e-8\nH4 1.5e-7 1 1e-8\n", "H3", 1e-8),
    ("H3 3e-7 1 1e-8\nH4 1.5e-7 1 1e-8\n", "H4", 1e-8),
    ("H3 -5e-8 1 1e-8\n", "H3", 1e-8),
])
def test_ell1h_shapiro_derivatives_match_delay(tmp_path, tim, extra, name, step):
    _check_column(tmp_path, BASE + "BINARY ELL1H\n" + ELL + extra, tim, name, step)


@pytest.mark.parametrize("extra,name,step", [
    ("H3 3e-7 1 1e-8\nSTIG 0.8 1 0.01\n", "H3", 1e-8),
    ("H3 3e-7 1 1e-8\nSTIG 0.8 1 0.01\n", "STIG", 0.002),
    ("H3 3e-7 1 1e-8\nH4 2e-7 1 1e-8\n", "H3", 5e-10),
    ("H3 3e-7 1 1e-8\nH4 2e-7 1 1e-8\n", "H4", 5e-10),
])
def test_ddh_shapiro_derivatives_match_delay(tmp_path, tim, extra, name, step):
    _check_column(tmp_path, BASE + "BINARY DDH\n" + KEP + extra, tim, name, step)


@pytest.mark.parametrize("binary,orbit", [("ELL1", ELL), ("DD", KEP)])
def test_negative_m2_is_linear(tmp_path, tim, binary, orbit):
    text = BASE + f"BINARY {binary}\n" + orbit + "SINI 0.9 1 0.01\nM2 -0.2 1 0.05\n"
    _check_column(tmp_path, text, tim, "M2", 0.05)


@pytest.mark.parametrize("name,step", [("PX", 0.2), ("PMRA", 0.02), ("PMDEC", 0.02)])
def test_ddk_astrometry_includes_kopeikin_terms(tmp_path, tim, name, step):
    orbit = KEP.replace("A1 10.0", "A1 32.0").replace("PB 5.0", "PB 67.0")
    text = BASE + "BINARY DDK\n" + orbit + "M2 0.3\nKIN 70.0\nKOM 90.0\n"
    _check_column(tmp_path, text, tim, name, step)


def test_dds_matches_dd(tmp_path, tim):
    dd = BASE + "BINARY DD\n" + KEP + "M2 0.3\nSINI 0.95\n"
    dds = BASE + "BINARY DDS\n" + KEP + f"M2 0.3\nSHAPMAX {-math.log(0.05)!r}\n"
    assert np.std(_residuals(tmp_path, dd, tim) - _residuals(tmp_path, dds, tim)) < 1e-3


def test_unknown_binary_model_is_an_error(tmp_path, tim):
    with pytest.raises(NotImplementedError):
        _residuals(tmp_path, BASE + "BINARY ELL9\n" + ELL, tim)


@pytest.mark.parametrize("canonical,alias", [
    ("ECC", "E"), ("OM", "OMEGA"), ("A1", "ASINI"), ("XDOT", "A1DOT")])
@pytest.mark.parametrize("binary", ["DD", "T2"])
def test_aliases_are_used(tmp_path, tim, binary, canonical, alias):
    text = BASE + f"BINARY {binary}\n" + KEP + "XDOT 1e-13 1 1e-15\n"
    other = "\n".join(
        x.replace(canonical, alias, 1) if x.split()[0] == canonical else x
        for x in text.splitlines()) + "\n"
    assert other != text
    assert np.std(_residuals(tmp_path, text, tim) - _residuals(tmp_path, other, tim)) < 1e-3


def test_stigma_alias(tmp_path):
    par = tmp_path / "s.par"
    par.write_text(BASE + "BINARY ELL1H\n" + ELL + "H3 3e-7 1 1e-8\nSTIGMA 0.8 1 0.01\n")
    p = parse_par_file(par)
    assert p["STIG"] == 0.8 and p["_fit_flags"]["STIG"]


def test_fitted_xdot_wins_over_stale_a1dot():
    """During a fit both names can be present; XDOT holds the updated value."""
    from jug.fitting.derivatives_binary import _extract_ell1_params
    p = {"PB": 5.0, "A1": 10.0, "TASC": 57001.0, "XDOT": 1e-14, "A1DOT": 5e-14,
         "_high_precision": {}}
    assert _extract_ell1_params(p)["a1dot"] == 1e-14


def test_save_par_keeps_epoch_digits(tmp_path, tim):
    text = BASE + "BINARY DD\n" + KEP.replace("T0 57001.0", "T0 57001.1234567890123456")
    par = tmp_path / "a.par"
    par.write_text(text)
    TimingSession(par, tim, verbose=False).save_par(tmp_path / "b.par")
    a = parse_par_file(par)["_high_precision"]["T0"]
    b = parse_par_file(tmp_path / "b.par")["_high_precision"]["T0"]
    assert np.longdouble(a) == np.longdouble(b)


def test_fit_follows_curved_valley(tmp_path):
    """Near-circular DD orbit with T0 hundreds of orbits before the data.

    PB and OMDOT are almost degenerate and the PB step is strongly nonlinear, so
    a full straight step raises chi2. One corrected step must reach the minimum.
    """
    rng = np.random.default_rng(3)
    mjds = np.sort(rng.uniform(56500.0, 58500.0, 400))
    tim = tmp_path / "v.tim"
    freqs = 1000 + 4 * (np.arange(400) % 200)

    def write(m):
        tim.write_text("FORMAT 1\n" + "".join(
            f"t{i} {f}.0 {np.format_float_positional(x, precision=17)} 1.0 gbt\n"
            for i, (f, x) in enumerate(zip(freqs, m))))

    fixed = (BASE.replace(" 1 0.0001", "").replace(" 1 0.001", "").replace(" 1 0.01", "")
             .replace(" 1 0.1", "").replace("PEPOCH 57000", "PEPOCH 57500")
             .replace("POSEPOCH 57000", "POSEPOCH 57500"))
    orbit = ("BINARY DD\nPB {pb!r} 1 1e-5\nA1 5.7 1 1e-7\nT0 52001.0 1 1e-2\n"
             "ECC 1e-5 1 1e-8\nOM {om!r} 1 1\nOMDOT {od!r} 1 0.1\n")
    truth = tmp_path / "truth.par"
    truth.write_text(fixed + orbit.format(pb=6.27, om=60.0, od=0.4))
    # Move the TOAs until the truth has zero residuals.
    m = mjds.astype(np.longdouble)
    write(m)
    for _ in range(3):
        r = TimingSession(truth, tim, verbose=False).compute_residuals()["residuals_us"]
        m = m - np.asarray(r, dtype=np.longdouble) * np.longdouble(1e-6) / 86400
        write(m)
    r = TimingSession(truth, tim, verbose=False).compute_residuals()["residuals_us"]
    assert np.std(r) < 0.01

    # Start on the valley floor: PB is off, OMDOT compensates it exactly, and only
    # the small eccentricity terms tell the two points apart.
    pb2 = 6.27 + 6e-5
    dn = 2 * math.pi / 6.27 - 2 * math.pi / pb2               # rad per day
    start = tmp_path / "start.par"
    start.write_text(fixed + orbit.format(
        pb=pb2, om=60.0, od=0.4 + math.degrees(dn) * 365.25))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = TimingSession(start, tim, verbose=False).fit_parameters(max_iter=1, verbose=False)
    # One corrected step lands within 0.05 us; the best straight step is 0.7 us off.
    assert fit["final_chi2"] < 400 * 0.05**2


@pytest.mark.parametrize("name,step", [("MTOT", 1e-3), ("M2", 1e-3), ("XPBDOT", 1e-12)])
def test_ddgr_fitter_model_follows_masses(name, step):
    """The fitter's delay must respond to the masses exactly as GR DD does."""
    from jug.fitting.binary_delay_plan import resolve_binary_structure
    from jug.fitting.derivatives_dd import compute_ddgr_binary_delay

    ref = dict(BINARY="DDGR", PB=24.578, A1=13.28, T0=57000.0, ECC=0.1175, OM=203.0,
               MTOT=2.075, M2=0.264, XPBDOT=-3e-11, _high_precision={})
    t = np.linspace(57100.0, 59500.0, 500)
    plan = resolve_binary_structure(ref, ["MTOT", "M2", "XPBDOT"])
    moved = {**ref, name: ref[name] + step}

    def change(delay):
        return np.asarray(delay(moved)) - np.asarray(delay(ref))

    fitter = change(lambda q: plan.evaluate(t, q, None, np))
    exact = change(lambda q: compute_ddgr_binary_delay(t, q))
    assert np.std(exact) > 1e-9
    assert np.std(fitter - exact) < 1e-3 * np.std(exact)
