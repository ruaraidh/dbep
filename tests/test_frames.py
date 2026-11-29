"""DBE-P 0.9: frames, the environment, transformations, and Converted in any frame (spec sections 8.2, 8.6, 8.7, 13).

The toy environment is a tree with a barycentre and a rotating body:
    SSB -> BARY:PLANET (a circle of 1e6 km) -> PLANET (100 km from the barycentre) and MOONLET (2e4 km, opposite side)
    SSB -> ORIGIN (the oscillator's moving centre, as in examples/example_oscillator.py)
    BODY:PLANET: IAU-type rotation with estimated parameters orient:PLANET:ra0, dec0, W0, rate (1e-3 rad/s)
The precision test puts the barycentre 1e9 km out; the conversion tests use a planet near the oscillator that turns at 0.05 rad/s, so the rotation
matters within a 10 s step. Every check is also run against a deliberately wrong implementation, to show that it fails.
"""
import jax.numpy as jnp
import numpy as np
import pytest

import dbep
from dbep import (Converted, DBEPUnsupported, Frame, Pose, SliceRequest, StateRequest, TreeEnvironment)
from toy_orientation import IAUOrientation
from dbep.helpers import apply_pose, compose_pose, quat_to_matrix
import example_oscillator as eo

A_BARY, W_BARY = 1.0e6, 2.0e-6          # km, rad/s
R_PL, R_ML, W_ML = 100.0, 2.0e4, 1.0e-4
T0 = 8.5e8


def circle(a, w, phase=0.0, tilt=0.0):
    def f(t):
        c, s = jnp.cos(w * t + phase), jnp.sin(w * t + phase)
        return a * jnp.array([c, s * jnp.cos(tilt), s * jnp.sin(tilt), -w * s, w * c * jnp.cos(tilt), w * c * jnp.sin(tilt)])
    return f


IAU = IAUOrientation({"PLANET": dict(ra0=0.7, dec0=1.1, W0=0.3, rate=1e-3)})
IAU_FAST = IAUOrientation({"PLANET": dict(ra0=0.7, dec0=1.1, W0=0.3, rate=0.05)})


def make_env(id="toy-circle", velocity_sign=1.0, coverage=None, a_bary=A_BARY):
    pl = circle(R_PL, W_ML, np.pi)
    segments = {"BARY:PLANET": ("SSB", circle(a_bary, W_BARY, 0.0, 0.4)),
                "PLANET": ("BARY:PLANET", (lambda t: pl(t) * jnp.array([1, 1, 1, velocity_sign, velocity_sign, velocity_sign]))),
                "MOONLET": ("BARY:PLANET", circle(R_ML, W_ML, 0.0)),
                "ORIGIN": ("SSB", eo._origin_state)}
    return TreeEnvironment(id, segments, {"PLANET": IAU.axes_fn("PLANET")}, IAU.params(), coverage)


ENV = make_env()
FRAMES = [Frame("SSB", "ICRF"), Frame("PLANET", "BODY:PLANET"), Frame("MOONLET", "ECLIPJ2000"), Frame("BARY:PLANET", "ICRF"),
          Frame("ORIGIN", "BODY:PLANET")]


def test_environment_conformance():
    errs = dbep.check_environment(ENV, FRAMES, T0)
    assert set(errs) == {"compose", "inverse", "unit", "velocity", "omega", "J_t", "J_p"}


def test_environment_check_fails_for_a_wrong_velocity():
    with pytest.raises(AssertionError, match="velocity"):
        dbep.check_environment(make_env(velocity_sign=-1.0), [Frame("PLANET"), Frame("MOONLET"), Frame("SSB")], T0)


def test_environment_check_fails_for_a_wrong_angular_velocity():
    class Wrong(TreeEnvironment):
        def pose(self, frame, relative_to, t, p=None, partials=False):
            x = super().pose(frame, relative_to, t, p, partials)
            return Pose(x.offset, x.q, -x.omega, x.J)
    w = Wrong("w", {"PLANET": ("SSB", circle(R_PL, W_ML))}, {"PLANET": IAU.axes_fn("PLANET")}, IAU.params())
    with pytest.raises(AssertionError, match="omega"):
        dbep.check_environment(w, [Frame("SSB"), Frame("PLANET", "BODY:PLANET"), Frame("SSB", "ECLIPJ2000")], T0)


def test_planet_and_barycentre_are_distinct_and_unknown_names_are_refused():
    d = np.asarray(ENV.pose(Frame("PLANET"), Frame("BARY:PLANET"), T0).offset)
    assert abs(np.linalg.norm(d[:3]) - R_PL) < 1e-9
    for bad in (Frame("MARS"), Frame("BARY:MOONLET"), Frame("SSB", "BODY:MOONLET")):
        with pytest.raises(KeyError):
            ENV.pose(bad, Frame("SSB"), T0)


def test_relative_states_are_summed_below_the_common_ancestor():
    """MOONLET relative to PLANET, both 1e9 km from the SSB: the tree gives it to rounding of a 2e4 km vector. Differencing the two SSB states
    (what an SSB-only provider does) would lose a float64 spacing of 1e9 km, about 1e-7 km."""
    far = make_env(a_bary=1.0e9)
    worst = 0.0
    for t in T0 + np.array([0.0, 123.4, 5.0e4, 7.7e5]):
        got = np.asarray(far.pose(Frame("MOONLET"), Frame("PLANET"), t).offset)
        exact = np.asarray(circle(R_ML, W_ML)(t) - circle(R_PL, W_ML, np.pi)(t))
        worst = max(worst, float(np.max(np.abs(got - exact))))
    assert worst < 1e-10


def test_eclipj2000_is_the_fixed_obliquity():
    pole = np.asarray(apply_pose(ENV.pose(Frame("SSB", "ECLIPJ2000"), Frame("SSB", "ICRF"), T0), jnp.array([0, 0, 1.0, 0, 0, 0])))[:3]
    eps = np.radians(84381.448 / 3600.0)
    assert np.max(np.abs(pole - np.array([0.0, -np.sin(eps), np.cos(eps)]))) < 1e-15
    assert np.max(np.abs(np.asarray(ENV.pose(Frame("SSB", "ECLIPJ2000"), Frame("SSB"), T0).omega))) == 0.0


X = np.array([1.2e4, -3.0e3, 2.5e3, 0.3, 1.1, -0.2])


@pytest.mark.parametrize("src,dst", [(Frame("PLANET", "ICRF"), Frame("PLANET", "BODY:PLANET")),
                                     (Frame("MOONLET", "ECLIPJ2000"), Frame("PLANET", "BODY:PLANET")),
                                     (Frame("SSB", "ICRF"), Frame("MOONLET", "ECLIPJ2000"))])
def test_transform_conformance(src, dst):
    errs = dbep.check_transform(ENV, src, dst, X, T0)
    assert set(errs) == {"round_trip", "velocity", "J_x", "J_t", "J_p"}


def test_transform_check_fails_without_the_rotation_term():
    def no_omega(x, src, dst, t, env, p=None):
        P = env.pose(src, dst, t, p)
        R = quat_to_matrix(P.q)
        return jnp.concatenate([R @ x[:3] + P.offset[:3], R @ x[3:] + P.offset[3:]])
    with pytest.raises(AssertionError, match="velocity"):
        dbep.check_transform(ENV, Frame("PLANET"), Frame("PLANET", "BODY:PLANET"), X, T0, transform=no_omega)


# ----------------------------------------------------------------------------- Converted in any frame
BODY = StateRequest((SliceRequest("r", centre="PLANET", axes="BODY:PLANET", unit="km"),
                     SliceRequest("v", centre="PLANET", axes="BODY:PLANET", unit="km/s")))
Z0 = np.array([1.0, 0.0, 0.2, 0.0, 0.5, 0.0])
U0 = {"dv": np.array([0.0, 0.1, 0.0])}
P0 = {"k": 0.8, "g": 0.05}
T1 = 3.0


CONV_ENV = TreeEnvironment("toy-circle", {"ORIGIN": ("SSB", eo._origin_state), "PLANET": ("SSB", circle(7.0, 0.11, 0.0, 0.2))},
                           {"PLANET": IAU_FAST.axes_fn("PLANET")}, IAU_FAST.params())


def body_backend():
    return Converted(eo.OscillatorBackend(differentiate=("k",)), BODY, CONV_ENV)


def test_converted_to_body_fixed_axes():
    b = body_backend()
    d = b.describe()
    assert [(s.centre, s.axes) for s in d.state] == [("PLANET", "BODY:PLANET")] * 2
    assert {q.name for q in d.params} >= {"orient:PLANET:ra0", "orient:PLANET:W0", "k", "g"} and d.ephemeris == "toy-circle"
    dbep.check(dbep.Requires("orbital/1", level=2, dense=True, state=BODY, environment="toy-circle",
                             estimated=("orient:PLANET:W0", "orient:PLANET:rate")), d)
    nat = eo.OscillatorBackend(differentiate=("k",))
    src, dst = Frame("ORIGIN"), Frame("PLANET", "BODY:PLANET")
    z = np.asarray(dbep.transform(Z0, src, dst, T1, CONV_ENV))
    res, rn = b.step(z, U0, T1, 10.0, P0), nat.step(Z0, U0, T1, 10.0, P0)
    expect = np.asarray(dbep.transform(np.asarray(rn.z), src, dst, T1 + 10.0, CONV_ENV))
    assert np.max(np.abs(np.asarray(res.z) - expect)) < 1e-9


def test_converted_body_fixed_passes_conformance():
    """Every block, including J['t'] and J['dt'] with the rotation terms and the orientation parameters, against finite differences."""
    b = body_backend()
    z = np.asarray(dbep.transform(Z0, Frame("ORIGIN"), Frame("PLANET", "BODY:PLANET"), T1, CONV_ENV))
    dbep.check_meta(b, z, U0, T1, 10.0, P0)
    errs = dbep.check_step_jacobians(b, z, U0, T1, 10.0, P0, h_time=1e-4)
    assert {"p.orient:PLANET:ra0", "p.orient:PLANET:rate", "p.k", "t", "dt"} <= set(errs)
    dbep.check_dense(b, z, U0, T1, 10.0, P0)
    dbep.check_chaining(b, z, U0, T1, 10.0, 20.0, P0)


def test_converted_refuses_unknown_axes_and_another_environment():
    nat = eo.OscillatorBackend(differentiate=("k",))
    for axes in ("BODY:NOPE", "EME2000"):
        with pytest.raises(DBEPUnsupported):
            Converted(nat, StateRequest((SliceRequest("r", centre="PLANET", axes=axes), SliceRequest("v", centre="PLANET", axes=axes))), CONV_ENV)
    with pytest.raises(DBEPUnsupported, match="one environment"):
        Converted(nat, BODY, make_env(id="de440"))                     # the oscillator declares "toy-circle"


def test_converted_sets_the_coverage_bit_for_orientation():
    env = TreeEnvironment("toy-circle", {"ORIGIN": ("SSB", eo._origin_state), "PLANET": ("SSB", circle(7.0, 0.11, 0.0, 0.2))},
                          {"PLANET": IAU_FAST.axes_fn("PLANET")}, IAU_FAST.params(), coverage={"BODY:PLANET": (0.0, 50.0)})
    b = Converted(eo.OscillatorBackend(differentiate=("k",)), BODY, env)
    z = np.asarray(dbep.transform(Z0, Frame("ORIGIN"), Frame("PLANET", "BODY:PLANET"), T1, env))
    assert int(b.step(z, U0, T1, 10.0, P0).status) == 0
    assert int(b.step(z, U0, 45.0, 10.0, P0).status) & (1 << 3)


def test_environment_check_fails_for_a_wrong_parameter_derivative():
    """A pose whose J['p'] is 1 % off is caught (the check compares every parameter block with finite differences)."""
    class Wrong(TreeEnvironment):
        def pose(self, frame, relative_to, t, p=None, partials=False):
            x = super().pose(frame, relative_to, t, p, partials)
            if x.J is not None:
                x.J["p"] = {n: Pose(1.01 * v.offset, 1.01 * v.q, 1.01 * v.omega) for n, v in x.J["p"].items()}
            return x
    w = Wrong("w", {"PLANET": ("SSB", circle(R_PL, W_ML))}, {"PLANET": IAU.axes_fn("PLANET")}, IAU.params())
    with pytest.raises(AssertionError, match="J_p"):
        dbep.check_environment(w, [Frame("SSB"), Frame("PLANET", "BODY:PLANET"), Frame("SSB", "ECLIPJ2000")], T0)
