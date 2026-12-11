"""
Stage- and sex-specific GAMLSS normative models (Python port of R gamlss).

Each model: y ~ B-spline(age) for the location, a constant / linear / B-spline
term in age for log(sigma), and a NO or SHASHo family. The specification is
chosen per model by BIC (SBC) over config.MU_DF × SIGMA_TERMS × FAMILIES.

The gamlss port has no penalised smoothers, so the cubic B-spline bases
(equivalent to patsy/R bs()) are built here with fixed per-stage age bounds. Prediction then needs no
refit, and ages slightly outside the training range (e.g. BCNatal neonates up
to 45.4 weeks) can be scored.

    m = fit_model(age, y, stage="fetal")
    z = m.z(age_new, y_new)                       # Φ⁻¹(F(y | age))
    lo, med, hi = m.quantile(grid, [0.025, 0.5, 0.975])
"""
from __future__ import annotations

import itertools
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import BSpline

from . import config as C

AGE_BOUNDS = {"fetal": (20.0, 38.0), "neonatal": (37.0, 46.0),
              "pooled": (20.0, 46.0)}   # single model across both stages (Fig. 7)


def _gl():
    import gamlss as gl  # imported lazily: slow import, and needed in workers
    return gl


def _knots(age: np.ndarray, df: int, bounds) -> np.ndarray:
    """Cubic B-spline knot vector as in patsy bs(df, no intercept): df-3
    interior knots at age quantiles, boundary knots at the stage bounds."""
    n_inner = df - 3
    inner = np.quantile(np.asarray(age, float), np.linspace(0, 1, n_inner + 2)[1:-1]) if n_inner else []
    return np.r_[[bounds[0]] * 4, inner, [bounds[1]] * 4]


def _rebasis(age: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Basis matrix (first column dropped, like patsy) for ages inside the knot bounds."""
    x = np.clip(np.asarray(age, float), knots[0], knots[-1])
    return BSpline.design_matrix(x, knots, 3).toarray()[:, 1:]


def _basis(age: np.ndarray, df: int, bounds) -> tuple[np.ndarray, np.ndarray]:
    k = _knots(age, df, bounds)
    return _rebasis(age, k), k


@dataclass
class NormModel:
    stage: str
    family: str
    mu_df: int
    sigma_term: str
    y_loc: float
    y_scale: float
    age_loc: float
    age_scale: float
    coefs: dict
    n: int
    age_min: float
    age_max: float
    sbc: float
    converged: bool
    _di: dict = field(default_factory=dict, repr=False)

    # ── design matrices ──
    def _X(self, age):
        age = np.clip(np.asarray(age, float), *AGE_BOUNDS[self.stage])
        Xmu = np.column_stack([np.ones(len(age)), _rebasis(age, self._di["mu"])])
        if self.sigma_term == "1":
            Xs = np.ones((len(age), 1))
        elif self.sigma_term == "age":
            Xs = np.column_stack([np.ones(len(age)), (age - self.age_loc) / self.age_scale])
        else:
            Xs = np.column_stack([np.ones(len(age)), _rebasis(age, self._di["sigma"])])
        return Xmu, Xs

    def params(self, age) -> dict:
        """Distribution parameters at `age`, on the standardised y scale."""
        Xmu, Xs = self._X(age)
        p = {"mu": Xmu @ self.coefs["mu"], "sigma": np.exp(Xs @ self.coefs["sigma"])}
        if self.family == "SHASHo":
            p["nu"] = np.full(len(Xmu), self.coefs["nu"][0])
            p["tau"] = np.full(len(Xmu), np.exp(self.coefs["tau"][0]))
        return p

    def cdf(self, age, y) -> np.ndarray:
        gl = _gl()
        ys = (np.asarray(y, float) - self.y_loc) / self.y_scale
        return np.asarray(getattr(gl, f"p{self.family}")(ys, **self.params(age)), float)

    def z(self, age, y) -> np.ndarray:
        p = np.clip(self.cdf(age, y), 1e-12, 1 - 1e-12)
        out = stats.norm.ppf(p)
        out[~np.isfinite(np.asarray(y, float))] = np.nan
        return out

    def quantile(self, age, probs) -> np.ndarray:
        """Centiles in measurement units; shape (len(probs), len(age))."""
        gl = _gl()
        par = self.params(age)
        q = getattr(gl, f"q{self.family}")
        return np.vstack([np.asarray(q(np.full(len(par["mu"]), p), **par), float)
                          * self.y_scale + self.y_loc for p in np.atleast_1d(probs)])

    def median(self, age) -> np.ndarray:
        return self.quantile(age, [0.5])[0]

    def y_from_z(self, age, z) -> np.ndarray:
        """Map z-scores back to measurement units (used after harmonization)."""
        gl = _gl()
        par = self.params(age)
        p = stats.norm.cdf(np.asarray(z, float))
        return np.asarray(getattr(gl, f"q{self.family}")(p, **par), float) * self.y_scale + self.y_loc

    def spec(self) -> str:
        return f"{self.family}  mu~bs(df={self.mu_df})  log(sigma)~{self.sigma_term}"


def _fit_one(age, ys, stage, mu_df, sigma_term, family):
    gl = _gl()
    from gamlss import gamlss
    from gamlss.engine import gamlss_control

    bounds = AGE_BOUNDS[stage]
    Bmu, di_mu = _basis(age, mu_df, bounds)
    d = pd.DataFrame(Bmu, columns=[f"m{i}" for i in range(mu_df)])
    d["y"] = ys
    di = {"mu": di_mu}
    age_loc, age_scale = float(np.mean(age)), float(np.std(age) or 1.0)
    if sigma_term == "1":
        sform = "~ 1"
    elif sigma_term == "age":
        d["a"] = (age - age_loc) / age_scale
        sform = "~ a"
    else:
        Bs, di_s = _basis(age, 3, bounds)
        for i in range(Bs.shape[1]):
            d[f"s{i}"] = Bs[:, i]
        di["sigma"] = di_s
        sform = "~ " + " + ".join(f"s{i}" for i in range(Bs.shape[1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = gamlss("y ~ " + " + ".join(f"m{i}" for i in range(mu_df)), sigma_formula=sform,
                   family=getattr(gl, family)(), data=d,
                   control=gamlss_control(trace=False, n_cyc=200))
    coefs = {"mu": np.asarray(m.mu_coefficients, float),
             "sigma": np.asarray(m.sigma_coefficients, float)}
    if family == "SHASHo":
        coefs["nu"] = np.asarray(m.nu_coefficients, float)
        coefs["tau"] = np.asarray(m.tau_coefficients, float)
    return dict(coefs=coefs, sbc=float(m.sbc), converged=bool(m.converged), di=di,
                age_loc=age_loc, age_scale=age_scale)


def fit_model(age, y, stage: str, mu_dfs=C.MU_DF, sigma_terms=C.SIGMA_TERMS,
              families=C.FAMILIES) -> NormModel | None:
    """Fit all candidate specifications and return the converged one with lowest SBC."""
    age = np.asarray(age, float)
    y = np.asarray(y, float)
    ok = np.isfinite(age) & np.isfinite(y)
    age, y = age[ok], y[ok]
    if len(y) < C.MIN_N_MODEL:
        return None
    y_loc, y_scale = float(np.mean(y)), float(np.std(y) or 1.0)
    ys = (y - y_loc) / y_scale

    best = None
    for mu_df, sterm, fam in itertools.product(mu_dfs, sigma_terms, families):
        if mu_df + 1 > len(y) // 5:          # keep ≥5 scans per mu parameter
            continue
        try:
            r = _fit_one(age, ys, stage, mu_df, sterm, fam)
        except Exception:  # noqa: BLE001 — a failed candidate is simply skipped
            continue
        coef_ok = all(np.all(np.isfinite(v)) for v in r["coefs"].values())
        if not (r["converged"] and coef_ok and np.isfinite(r["sbc"])):
            continue
        if best is None or r["sbc"] < best[0]["sbc"]:
            best = (r, mu_df, sterm, fam)
    if best is None:
        return None
    r, mu_df, sterm, fam = best
    return NormModel(stage=stage, family=fam, mu_df=mu_df, sigma_term=sterm,
                     y_loc=y_loc, y_scale=y_scale, age_loc=r["age_loc"],
                     age_scale=r["age_scale"], coefs=r["coefs"], n=len(y),
                     age_min=float(age.min()), age_max=float(age.max()),
                     sbc=r["sbc"], converged=r["converged"], _di=r["di"])


# ── batch fitting ─────────────────────────────────────────────────────────────
def _task(args):
    key, stage, sex, age, y, kw = args
    return (key, stage, sex), fit_model(age, y, stage, **kw)


def fit_models(scans: pd.DataFrame, keys, by_sex: bool = True, n_jobs: int = 8,
               **kw) -> dict:
    """Fit one model per descriptor × stage (× sex). Returns {(key, stage, sex): NormModel}.

    `scans` should already be restricted to the training scans. With
    by_sex=False the sex entry of the key is 'all'.
    """
    tasks = []
    for key in keys:
        for stage in C.STAGES:
            groups = C.SEXES if by_sex else ("all",)
            for sex in groups:
                g = scans[(scans["stage"] == stage)
                          & ((scans["sex"] == sex) if by_sex else True)]
                g = g[g[key].notna()]
                tasks.append((key, stage, sex, g["age"].to_numpy(), g[key].to_numpy(), kw))
    if n_jobs <= 1:
        results = map(_task, tasks)
        return dict(results)
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        return dict(ex.map(_task, tasks, chunksize=1))


def score(scans: pd.DataFrame, models: dict, keys) -> pd.DataFrame:
    """Long table of z-scores: one row per scan × descriptor."""
    rows = []
    for key in keys:
        for (stage, sex), g in scans.groupby(["stage", "sex"]):
            m = models.get((key, stage, sex))
            g = g[g[key].notna()]
            if m is None or g.empty:
                continue
            z = m.z(g["age"].to_numpy(), g[key].to_numpy())
            rows.append(pd.DataFrame({"pid": g["pid"].to_numpy(), "cohort": g["cohort"].to_numpy(),
                                      "stage": stage, "sex": sex, "age": g["age"].to_numpy(),
                                      "metric": key, "value": g[key].to_numpy(), "z": z}))
    return pd.concat(rows, ignore_index=True)


def model_table(models: dict) -> pd.DataFrame:
    """Chosen specification for every fitted model."""
    rows = []
    for (key, stage, sex), m in sorted(models.items()):
        rows.append(dict(metric=key, stage=stage, sex=sex,
                         spec=None if m is None else m.spec(),
                         n=None if m is None else m.n,
                         sbc=None if m is None else round(m.sbc, 2)))
    return pd.DataFrame(rows)
