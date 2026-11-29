"""A toy orientation model for the tests: the IAU model with linear terms only, R = Rz(ra0 + 90 deg) Rx(90 deg - dec0) Rz(W0 + rate t).

dbep holds no models (DBE-P 0.9): orientation belongs to a back-end's environment (didi's `DidiEnvironment` has the IAU models with the Moon's
periodic terms). This was `dbep.IAUOrientation` until dbep 0.9.1; it stays here as test data for `TreeEnvironment` (`IAUOrientation.axes_fn`)
and as a check of the quaternion helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from dbep import Array, Param
from dbep.helpers import quat_conj, quat_mul, quat_rotate, quat_to_matrix, quat_x, quat_z


def iau_quaternion(ra0, dec0, W0, rate, t):
    """IAU rotation model with linear terms: R = Rz(ra0 + 90 deg) Rx(90 deg - dec0) Rz(W), W = W0 + rate * t,
    as a unit quaternion taking body-fixed components to ICRF components. Angles in rad, rate in rad/s, t in TDB s past J2000."""
    return quat_mul(quat_mul(quat_z(ra0 + jnp.pi / 2), quat_x(jnp.pi / 2 - dec0)), quat_z(W0 + rate * t))


@dataclass
class OrientationResult:
    """q: (4,) unit quaternion, scalar-first, rotating body-fixed components to ICRF components. J mirrors the inputs
    like the step's J: J["t"] is dq/dt (4,), J["p"][name] is dq/dparameter, shape (4,) + s, for every differentiated
    orientation parameter. The sign of q is not canonical but q is continuous in t and in the parameters."""
    q: Array
    J: dict
    body: str = ""


class IAUOrientation:
    """Reference orientation service: the IAU model with linear terms (periodic terms later). Pure JAX. It is the shared
    implementation a back-end and a consumer can both use, so that they agree."""
    SUBS = ("ra0", "dec0", "W0", "rate")
    UNITS = {"ra0": "rad", "dec0": "rad", "W0": "rad", "rate": "rad/s"}

    def __init__(self, bodies: dict, differentiated=SUBS, id: str = "iau-linear"):
        self.bodies = {b: {k: float(v) for k, v in d.items()} for b, d in bodies.items()}
        self._diff = tuple(differentiated)
        self.id = id

    def params(self) -> tuple:
        return tuple(Param(f"orient:{b}:{s}", (), self.bodies[b][s], self.UNITS[s], s in self._diff)
                     for b in self.bodies for s in self.SUBS)

    def orientation(self, body: str, t, p: Optional[dict] = None) -> OrientationResult:
        p = p or {}
        vals = {s: jnp.asarray(p.get(f"orient:{body}:{s}", self.bodies[body][s]), dtype=jnp.float64) for s in self.SUBS}
        t = jnp.asarray(t, dtype=jnp.float64)

        def q_of(tt, v):
            return iau_quaternion(v["ra0"], v["dec0"], v["W0"], v["rate"], tt)

        Jt = jax.jacfwd(q_of, 0)(t, vals)
        Jv = jax.jacfwd(q_of, 1)(t, vals)
        Jp = {f"orient:{body}:{s}": Jv[s] for s in self.SUBS if s in self._diff}
        return OrientationResult(q=q_of(t, vals), J={"t": Jt, "p": Jp}, body=body)

    def axes_fn(self, body: str):
        """fn(t, p) -> quaternion of BODY:<body> relative to ICRF, for `TreeEnvironment(orientations={body: ...})`."""
        return lambda t, p: self.orientation(body, t, p).q


def check_orientation(service, body, t, p=None, h=1e-6, tol=1e-6) -> dict:
    """Orientation conformance: unit quaternion, proper rotation matrix, and every Jacobian leaf against central differences
    (steps scaled so that q moves by about h; errors relative to max(1, |dq/dx|))."""
    res = service.orientation(body, t, p)
    q = np.asarray(res.q, float)
    assert abs(np.linalg.norm(q) - 1.0) < 1e-12, "quaternion is not unit"
    R = np.asarray(quat_to_matrix(res.q))
    assert np.max(np.abs(R @ R.T - np.eye(3))) < 1e-12 and abs(np.linalg.det(R) - 1.0) < 1e-12, "not a proper rotation"
    v = np.array([0.3, -0.5, 0.8])
    assert np.max(np.abs(np.asarray(quat_rotate(res.q, v)) - R @ v)) < 1e-12, "quat_rotate and matrix disagree"
    errs = {}
    Jt = np.asarray(res.J["t"])
    ht = h / max(1.0, float(np.linalg.norm(Jt)))
    fd = (np.asarray(service.orientation(body, t + ht, p).q) - np.asarray(service.orientation(body, t - ht, p).q)) / (2 * ht)
    errs["t"] = float(np.max(np.abs(fd - Jt))) / max(1.0, float(np.linalg.norm(Jt)))
    defaults = {q_.name: q_.default for q_ in service.params()}
    base = dict(p or {})
    for name, Jb in res.J["p"].items():
        Jb = np.asarray(Jb)
        x0 = float(base.get(name, defaults[name]))
        scale = max(1.0, float(np.linalg.norm(Jb)))
        hp = h / scale                                    # a step that moves q by about h
        qp = np.asarray(service.orientation(body, t, {**base, name: x0 + hp}).q)
        qm = np.asarray(service.orientation(body, t, {**base, name: x0 - hp}).q)
        errs["p." + name] = float(np.max(np.abs((qp - qm) / (2 * hp) - Jb))) / scale      # relative to the derivative's size
    for k, e in errs.items():
        assert e < tol, f"orientation Jacobian {k}: relative error {e:.2e} > {tol:.0e}"
    return errs

