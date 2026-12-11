"""Checks of the numerical building blocks (run: .venv/bin/python -m pytest tests -q)."""
import warnings

import numpy as np
import pandas as pd
import pytest

from normative import models as M
from normative.analyses import combat_ref


def test_bspline_basis_matches_patsy():
    patsy = pytest.importorskip("patsy")
    x = np.random.default_rng(1).uniform(21, 37, 100)
    for df in (3, 4, 5):
        P = np.asarray(patsy.dmatrix(f"bs(age, df={df}, lower_bound=20, upper_bound=38) - 1",
                                     {"age": x}))
        B, _ = M._basis(x, df, (20, 38))
        assert np.abs(P - B).max() < 1e-12


@pytest.mark.parametrize("family", ["NO", "SHASHo"])
@pytest.mark.parametrize("sigma_term", ["1", "age", "bs(age, df=3)"])
def test_params_reproduce_gamlss_fitted_values(family, sigma_term):
    import gamlss as gl
    from gamlss import gamlss
    from gamlss.engine import gamlss_control

    rng = np.random.default_rng(0)
    age = rng.uniform(21, 37, 120)
    y = np.exp(0.15 * age) + rng.normal(0, 0.05 * age) + rng.gamma(2, 1, 120)
    ys = (y - y.mean()) / y.std()
    r = M._fit_one(age, ys, "fetal", 4, sigma_term, family)
    m = M.NormModel(stage="fetal", family=family, mu_df=4, sigma_term=sigma_term, y_loc=0,
                    y_scale=1, age_loc=r["age_loc"], age_scale=r["age_scale"],
                    coefs=r["coefs"], n=len(y), age_min=21, age_max=37, sbc=r["sbc"],
                    converged=True, _di=r["di"])
    # refit through the formula interface and compare fitted parameters
    B, _ = M._basis(age, 4, M.AGE_BOUNDS["fetal"])
    d = pd.DataFrame(B, columns=[f"m{i}" for i in range(4)])
    d["y"] = ys
    if sigma_term == "age":
        d["a"] = (age - r["age_loc"]) / r["age_scale"]
        sf = "~ a"
    elif sigma_term == "1":
        sf = "~ 1"
    else:
        Bs, _ = M._basis(age, 3, M.AGE_BOUNDS["fetal"])
        for i in range(3):
            d[f"s{i}"] = Bs[:, i]
        sf = "~ s0 + s1 + s2"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = gamlss("y ~ m0 + m1 + m2 + m3", sigma_formula=sf, family=getattr(gl, family)(),
                   data=d, control=gamlss_control(trace=False, n_cyc=200))
    p = m.params(age)
    for k in p:
        assert np.allclose(p[k], np.asarray(getattr(g, f"{k}_fv")), atol=1e-10)


def test_z_and_quantile_roundtrip():
    rng = np.random.default_rng(2)
    age = rng.uniform(21, 37, 150)
    y = 2 * age + rng.normal(0, 1 + 0.1 * age)
    m = M.fit_model(age, y, "fetal")
    z = m.z(age, y)
    assert np.allclose(m.y_from_z(age, z), y, atol=1e-6)


def test_combat_ref_matches_neurocombat():
    np.int = int  # neuroCombat 0.2.12 uses the alias removed from numpy
    neuroCombat = pytest.importorskip("neuroCombat").neuroCombat
    rng = np.random.default_rng(0)
    nr, ne = 200, 14
    X = np.hstack([rng.normal(0, 1, (3, nr)), rng.normal(0.8, 1.7, (3, ne))])
    cov = pd.DataFrame({"batch": ["dhcp"] * nr + ["bcn"] * ne})
    o = neuroCombat(dat=X, covars=cov, batch_col="batch", eb=False, ref_batch="dhcp")["data"]
    mine = np.vstack([np.r_[X[i, :nr], combat_ref(X[i, :nr], X[i, nr:])] for i in range(3)])
    assert np.abs(o - mine).max() < 1e-10
