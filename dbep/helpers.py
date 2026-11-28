"""DBE-P helpers (optional): frame transformations, environments built from model callbacks, and the conversion wrapper.

Model-free: these functions compose the models an environment provides; they hold no ephemeris data and no orientation series.

    pose = env.pose(Frame("EROS", "BODY:EROS"), Frame("EARTH", "ICRF"), t, p)   # the environment's primitive (section 8.7)
    x_g = transform(x_f, Frame("EROS", "ICRF"), Frame("EROS", "BODY:EROS"), t, env, p)
    x_g, J = transform_with_partials(x_f, src, dst, t, env, p)            # J["x"] (6, 6), J["t"] (6,), J["p"][name] (6,) + shape
    env = TreeEnvironment("toy", segments={...}, orientations={...})       # a tree of relative states plus orientation callbacks
    env = SSBEnvironment(provider)                                          # an older provider of SSB-relative states (state(body, t))
    backend = Converted(native, state_request, env)                         # section 8.2: honour any StateRequest the environment allows
"""
from __future__ import annotations

import builtins
import dataclasses
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from . import (OBLIQUITY_J2000, Array, DBEPUnsupported, DenseResult, Frame, Known, Pose, StateRequest, StepResult, valid_axes)


# ----------------------------------------------------------------------------- quaternions (scalar-first, Hamilton)
def quat_mul(a, b):
    """Hamilton product, quaternions scalar-first (w, x, y, z)."""
    aw, ax, ay, az = a[0], a[1], a[2], a[3]
    bw, bx, by, bz = b[0], b[1], b[2], b[3]
    return jnp.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def quat_conj(q):
    return jnp.stack([q[0], -q[1], -q[2], -q[3]])


def quat_rotate(q, v):
    """v' = q v q*: for the quaternion of frame F relative to G, F components to G components."""
    return quat_mul(quat_mul(q, jnp.concatenate([jnp.zeros(1), v])), quat_conj(q))[1:]


def quat_to_matrix(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jnp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_z(a):
    return jnp.stack([jnp.cos(a / 2), 0.0 * a, 0.0 * a, jnp.sin(a / 2)])


def quat_x(a):
    return jnp.stack([jnp.cos(a / 2), jnp.sin(a / 2), 0.0 * a, 0.0 * a])


Q_ECLIPJ2000 = np.asarray(quat_x(OBLIQUITY_J2000))           # ECLIPJ2000 axes -> ICRF axes (a constant, section 8.6)


# ----------------------------------------------------------------------------- poses
def _omega_of(q_fn, t):
    """Angular velocity, in the target axes, of the rotation q(t) (v_target = q v q*): omega = 2 (dq/dt q*)_vec."""
    q, dq = jax.jvp(q_fn, (t,), (jnp.ones_like(t),))
    return q, 2.0 * quat_mul(dq, quat_conj(q))[1:]


def compose_pose(state_fn: Callable, axes_fn: Callable, frame: Frame, relative_to: Frame, t, p=None) -> Pose:
    """The pose of `frame` relative to `relative_to` from two model callbacks: `state_fn(target, centre, t)` the (6,) state of a centre relative
    to another in ICRF axes, and `axes_fn(axes, t, p)` the quaternion of a set of axes relative to ICRF. Model-free composition (section 8.7)."""
    t = jnp.asarray(t, dtype=jnp.float64)
    qF, wF = _omega_of(lambda tt: axes_fn(frame.axes, tt, p), t)
    qG, wG = _omega_of(lambda tt: axes_fn(relative_to.axes, tt, p), t)
    d = jnp.asarray(state_fn(frame.centre, relative_to.centre, t), dtype=jnp.float64)
    RGt = quat_to_matrix(qG).T
    offset = jnp.concatenate([RGt @ d[:3], RGt @ (d[3:] - jnp.cross(wG, d[:3]))])
    return Pose(offset=offset, q=quat_mul(quat_conj(qG), qF), omega=RGt @ (wF - wG))


def pose_partials(pose_fn: Callable, t, p, names) -> dict:
    """J of a pose by automatic differentiation: {"t": Pose of d/dt, "p": {name: Pose of d/dname}} for the parameters `names` (defaults taken
    from `p`, which must hold them)."""
    t = jnp.asarray(t, dtype=jnp.float64)
    f = lambda tt, pp: (lambda x: (x.offset, x.q, x.omega))(pose_fn(tt, pp))
    dt_ = jax.jacfwd(f, 0)(t, p)
    Jt = Pose(*dt_)
    Jp = {}
    if names:
        sub = {n: jnp.asarray(p[n], dtype=jnp.float64) for n in names}
        g = jax.jacfwd(lambda s: f(t, {**p, **s}))(sub)
        Jp = {n: Pose(g[0][n], g[1][n], g[2][n]) for n in names}
    return {"t": Jt, "p": Jp}


def apply_pose(pose: Pose, x):
    """The state x (6,) of a point in frame F as a state in frame G, for the pose of F relative to G (kinematic velocity, section 8.2):
    r_G = R r_F + offset_r, v_G = R v_F + omega x (R r_F) + offset_v."""
    R = quat_to_matrix(pose.q)
    Rr = R @ x[:3]
    return jnp.concatenate([Rr + pose.offset[:3], R @ x[3:] + jnp.cross(pose.omega, Rr) + pose.offset[3:]])


def compose(ab: Pose, bc: Pose) -> Pose:
    """Pose of A relative to C from the pose of A relative to B and of B relative to C."""
    Rbc = quat_to_matrix(bc.q)
    return Pose(offset=apply_pose(bc, ab.offset), q=quat_mul(bc.q, ab.q), omega=Rbc @ ab.omega + bc.omega)


def inverse(ab: Pose) -> Pose:
    """Pose of B relative to A from the pose of A relative to B."""
    Rt = quat_to_matrix(ab.q).T
    r = -Rt @ ab.offset[:3]
    v = Rt @ (-ab.offset[3:] + jnp.cross(ab.omega, ab.offset[:3]))
    return Pose(offset=jnp.concatenate([r, v]), q=quat_conj(ab.q), omega=-Rt @ ab.omega)


def _default_p(env, p):
    out = {q.name: jnp.asarray(q.default, dtype=jnp.float64) for q in env.params()}
    out.update({k: jnp.asarray(v, dtype=jnp.float64) for k, v in (p or {}).items() if k in out})
    return out


def transform(x, src: Frame, dst: Frame, t, env, p=None):
    """The state x (6,) [km, km/s] given in frame `src` as a state in frame `dst`, at TDB epoch t, with the environment's models."""
    return apply_pose(env.pose(src, dst, t, p), jnp.asarray(x, dtype=jnp.float64))


def transform_with_partials(x, src: Frame, dst: Frame, t, env, p=None):
    """`transform` and its Jacobians: J["x"] (6, 6), J["t"] (6,), J["p"][name] (6,) + shape for every differentiated environment parameter."""
    names = tuple(q.name for q in env.params() if q.differentiated)
    pp = _default_p(env, p)
    x = jnp.asarray(x, dtype=jnp.float64)
    t = jnp.asarray(t, dtype=jnp.float64)
    f = lambda xx, tt, sub: transform(xx, src, dst, tt, env, {**pp, **sub})
    sub = {n: pp[n] for n in names}
    y = f(x, t, sub)
    Jx, Jt, Jp = jax.jacfwd(f, (0, 1, 2))(x, t, sub)
    return y, {"x": Jx, "t": Jt, "p": Jp}


# ----------------------------------------------------------------------------- environments from model callbacks
class TreeEnvironment:
    """An environment from a tree of relative states and a set of orientation callbacks (the callbacks hold the models).

    segments:     {name: (parent, fn(t) -> (6,) state of `name` relative to `parent`, ICRF [km, km/s])}; the root is "SSB".
    orientations: {body: fn(t, p) -> (4,) quaternion of BODY:<body> relative to ICRF}, reading parameters from p.
    params:       tuple[Param] of the orientation parameters (orient:<body>:<sub>), with their defaults.
    coverage:     {name: (first, last)} for bodies ("MARS") and axes ("BODY:MARS"); a name not listed is unlimited.

    A relative state is summed along the tree from the common ancestor, so no large SSB states are differenced (section 8.7, rule 1).
    Planets and barycentres are distinct names ("MARS", "BARY:MARS"); an unknown name raises KeyError."""

    def __init__(self, id: str, segments: dict, orientations: Optional[dict] = None, params: tuple = (), coverage: Optional[dict] = None):
        self.id = id
        self._seg = dict(segments)
        self._ori = dict(orientations or {})
        self._params = tuple(params)
        self._cov = dict(coverage or {})
        for name, (parent, _) in self._seg.items():
            if parent != "SSB" and parent not in self._seg:
                raise ValueError(f"segment {name!r}: parent {parent!r} is not in the tree")
        for name in self._seg:
            self._path(name)                                  # no cycles

    def frames(self) -> Known:
        return Known(centres=("SSB",) + tuple(self._seg), axes=("ICRF", "ECLIPJ2000") + tuple(f"BODY:{b}" for b in self._ori))

    def params(self) -> tuple:
        return self._params

    def coverage(self, name: str) -> tuple:
        return self._cov.get(name, (-float("inf"), float("inf")))

    def _path(self, name):
        """[name, parent, ..., "SSB"]."""
        if name != "SSB" and name not in self._seg:
            raise KeyError(name)
        out = [name]
        while out[-1] != "SSB":
            out.append(self._seg[out[-1]][0])
            if len(out) > len(self._seg) + 2:
                raise ValueError(f"cycle in the tree at {name!r}")
        return out

    def state(self, target: str, centre: str, t):
        """(6,) state of `target` relative to `centre`, ICRF, summed below their common ancestor."""
        a, b = self._path(target), self._path(centre)
        common = next(x for x in a if x in b)
        up = lambda path: sum((jnp.asarray(self._seg[x][1](t), dtype=jnp.float64) for x in path[:path.index(common)]), jnp.zeros(6))
        return up(a) - up(b)

    def axes(self, axes: str, t, p=None):
        """Quaternion of `axes` relative to ICRF."""
        if axes == "ICRF":
            return jnp.array([1.0, 0.0, 0.0, 0.0]) + 0.0 * t
        if axes == "ECLIPJ2000":
            return jnp.asarray(Q_ECLIPJ2000) + 0.0 * t
        kind, _, body = axes.partition(":")
        if kind != "BODY" or body not in self._ori:
            raise KeyError(axes)
        return jnp.asarray(self._ori[body](t, _default_p(self, p)), dtype=jnp.float64)

    def pose(self, frame: Frame, relative_to: Frame, t, p=None, partials: bool = False) -> Pose:
        out = compose_pose(self.state, self.axes, frame, relative_to, t, p)
        if partials:
            pp = _default_p(self, p)
            out.J = pose_partials(lambda tt, q: compose_pose(self.state, self.axes, frame, relative_to, tt, q), t, pp,
                                  tuple(q.name for q in self._params if q.differentiated))
        return out


class SSBEnvironment(TreeEnvironment):
    """An environment from a provider of SSB-relative states, `provider.state(body, t)` (6,) ICRF, and its `id` (the interface of DBE-P 0.8).
    Every body hangs from the SSB, so relative states are differences of SSB states: right, but it loses one float64 spacing of the larger SSB
    distance (section 8.7, rule 1). Orientation callbacks may be given as for TreeEnvironment. Coverage comes from `provider.coverage` if it
    has one."""

    def __init__(self, provider, orientations: Optional[dict] = None, params: tuple = ()):
        super().__init__(provider.id, {}, orientations, params)
        self._prov = provider

    def frames(self) -> Known:
        return Known(centres=("SSB", "*"), axes=("ICRF", "ECLIPJ2000") + tuple(f"BODY:{b}" for b in self._ori))

    def coverage(self, name: str) -> tuple:
        f = getattr(self._prov, "coverage", None)
        if f is None or name.startswith("BODY:"):
            return (-float("inf"), float("inf"))
        return tuple(float(x) for x in f(name))

    def state(self, target: str, centre: str, t):
        s = lambda b: jnp.zeros(6) if b == "SSB" else jnp.asarray(self._prov.state(b, t), dtype=jnp.float64)
        return s(target) - s(centre)


def as_environment(obj):
    """An Environment as is; an older SSB-state provider (`state(body, t)`, no `pose`) wrapped in SSBEnvironment."""
    if hasattr(obj, "pose"):
        return obj
    if hasattr(obj, "state"):
        return SSBEnvironment(obj)
    raise TypeError(f"{type(obj).__name__} is neither an Environment (pose) nor an SSB-state provider (state)")


# ----------------------------------------------------------------------------- the conversion wrapper (section 8.2)
def _orient_params(env, axes_used):
    """The environment parameters the requested axes read: orient:<B>:<sub> for every BODY:<B> in use."""
    bodies = {a.partition(":")[2] for a in axes_used if a.startswith("BODY:")}
    return tuple(q for q in env.params() if q.name.startswith("orient:") and q.name.split(":")[1] in bodies)


class Converted:
    """A back-end honouring a StateRequest, built from a native back-end and an environment (DBE-P section 8.2).

    Position/velocity pairs (`r`/`v`, `r:X`/`v:X`) whose native frame (centre, axes) differs from the requested one are transformed:
    F_req(z, t, dt) = T(t+dt)(F(T(t)^-1(z), t, dt)). T rotates the native axes to ICRF, translates from the native centre to the requested one,
    and rotates to the requested axes; velocities are kinematic. A centre may be the SSB, a body of the environment, or an entity in z (slices
    `r:X`, `v:X` not themselves converted). Every Jacobian block is that of the requested state, including the time terms of moving centres
    and rotating axes, and the blocks of the orientation parameters the requested axes read (added to the descriptor when the native model does
    not declare them). Units are not converted. The native model's environment id must be empty or that of `env` (one environment per scenario,
    section 8.7). `env` may also be an SSB-state provider of DBE-P 0.8 (wrapped in SSBEnvironment)."""

    def __init__(self, native, request: Optional[StateRequest], env):
        self._native, self._env = native, as_environment(env)
        nd = native.describe()
        off, idx = 0, {}
        for s in nd.state:
            idx[s.name] = (builtins.slice(off, off + s.size), s)
            off += s.size
        self._n = off
        for sr in (request.slices if request else ()):
            if sr.name not in idx:
                raise DBEPUnsupported(f"requested slice {sr.name!r} is not in the native state")
            have = idx[sr.name][1]
            if sr.axes and not valid_axes(sr.axes):
                raise DBEPUnsupported(f"slice {sr.name!r}: axes {sr.axes!r} are not 'ICRF', 'ECLIPJ2000' or 'BODY:<B>'")
            if sr.unit and sr.unit != have.unit:
                raise DBEPUnsupported(f"slice {sr.name!r}: unit {sr.unit!r} requested, native is {have.unit!r}")
            if (sr.centre or (sr.axes and sr.axes != have.axes)) and have.role not in ("position", "velocity"):
                raise DBEPUnsupported(f"slice {sr.name!r} has role {have.role!r}: a frame can only be requested for a position or velocity")
        self._entities = {}                                   # body -> (r slice, v slice, native centre, native axes)
        for name, (sl, s) in idx.items():
            if s.role == "position" and name.startswith("r:") and "v:" + name[2:] in idx:
                self._entities[name[2:]] = (sl, idx["v:" + name[2:]][0], s.centre, s.axes or "ICRF")
        conv, new = [], {name: s for name, (sl, s) in idx.items()}
        for name, (sl, s) in idx.items():
            if s.role != "position" or not (name == "r" or name.startswith("r:")):
                continue
            vname = "v" + name[1:]
            if vname not in idx:
                continue
            rq, vq = (request.for_slice(name), request.for_slice(vname)) if request else (None, None)
            cs = {x.centre for x in (rq, vq) if x is not None and x.centre}
            ax = {x.axes for x in (rq, vq) if x is not None and x.axes}
            if len(cs) > 1 or len(ax) > 1:
                raise DBEPUnsupported(f"{name!r} and {vname!r} must be requested in one frame (one centre, one set of axes)")
            an = s.axes or "ICRF"
            cr, ar = (cs.pop() if cs else s.centre), (ax.pop() if ax else an)
            if cr != s.centre or ar != an:
                conv.append((sl, idx[vname][0], s.centre, an, cr, ar, name))
                new[name] = dataclasses.replace(s, centre=cr, axes=ar)
                new[vname] = dataclasses.replace(idx[vname][1], centre=cr, axes=ar)
        for c in conv:
            e = c[4] if c[4] in self._entities else None
            if e is not None and ("r:" + e) in [x[6] for x in conv]:
                raise DBEPUnsupported(f"centre {c[4]!r} is an entity in z that is itself converted in this request")
        self._conv = conv
        self._axes_used = sorted({a for c in conv for a in (c[3], c[5])} | {e[3] for e in self._entities.values()})
        # No entity centre and no rotation: T(t)(z) = z + b(t), with an identity state Jacobian (the cheap path).
        self._translation = (not any(x in self._entities for c in conv for x in (c[2], c[4]))
                             and all(a == "ICRF" for a in self._axes_used if any(a in (c[3], c[5]) for c in conv)))
        if conv and nd.ephemeris and nd.ephemeris != self._env.id:
            raise DBEPUnsupported(f"the native model uses environment {nd.ephemeris!r}, the conversion {self._env.id!r}: one environment per scenario")
        native_names = {q.name for q in nd.params}
        self._extra = tuple(q for q in _orient_params(self._env, [c[3] for c in conv] + [c[5] for c in conv]) if q.name not in native_names)
        self._p_default = {q.name: jnp.asarray(q.default, dtype=jnp.float64) for q in (*nd.params, *self._extra)}
        self._env_names = tuple(q.name for q in _orient_params(self._env, self._axes_used) if q.differentiated)
        self._native_names = native_names
        for c in conv:                                        # every centre and axes must be known to the environment (or be an entity)
            try:
                self._T(jnp.zeros(self._n), 0.0, {})
            except KeyError as err:
                raise DBEPUnsupported(f"no ephemeris or orientation for {err.args[0]!r} in environment {self._env.id!r}") from None
        eph = self._env.id if conv else nd.ephemeris
        self._d = dataclasses.replace(nd, state=tuple(new[s.name] for s in nd.state), ephemeris=eph, params=tuple(nd.params) + self._extra)
        self._meta = self._d.state_meta()
        self._window = self._coverage_window()

    def environment(self):
        return self._env

    def _names_read(self):
        """The environment names the conversions read: centres (following entity centres to their own centre) and BODY axes."""
        out = set()
        for c in self._conv:
            for x in (c[2], c[4]):
                for _ in range(10):
                    if x == "SSB":
                        break
                    if x in self._entities:
                        x = self._entities[x][2]
                        continue
                    out.add(x)
                    break
        out |= {a for a in self._axes_used if a.startswith("BODY:")}
        return out

    def _ephemeris_bodies(self):
        return {x for x in self._names_read() if not x.startswith("BODY:")}

    def _coverage_window(self):
        f = getattr(self._env, "coverage", None)
        names = sorted(self._names_read())
        if f is None or not names:
            return None
        spans = [tuple(float(x) for x in f(n)) for n in names]
        lo, hi = max(s[0] for s in spans), min(s[1] for s in spans)
        return None if (lo == -float("inf") and hi == float("inf")) else (lo, hi)

    # -- conversion pieces
    def _rot(self, x, axes_from, axes_to, t, p):
        """A state (6,) at one centre from `axes_from` to `axes_to` (kinematic velocity)."""
        if axes_from == axes_to:
            return x
        return apply_pose(self._env.pose(Frame("SSB", axes_from), Frame("SSB", axes_to), t, p), x)

    def _rel(self, a, b, z, t, p, depth=0):
        """(6,) state of centre a relative to centre b, ICRF axes; entities read from z, other centres from the environment."""
        if depth > 8:
            raise DBEPUnsupported("cycle in the centres of integrated bodies")
        if a == b:
            return jnp.zeros(6)
        if a in self._entities:
            ri, vi, ca, aa = self._entities[a]
            return self._rot(jnp.concatenate([z[ri], z[vi]]), aa, "ICRF", t, p) + self._rel(ca, b, z, t, p, depth + 1)
        if b in self._entities:
            return -self._rel(b, a, z, t, p, depth + 1)
        return self._env.pose(Frame(a, "ICRF"), Frame(b, "ICRF"), t, p).offset

    def _T(self, z, t, p):
        out = z
        for ri, vi, cn, an, cr, ar, _ in self._conv:
            x = jnp.concatenate([z[ri], z[vi]])
            x = self._rot(x, an, "ICRF", t, p) + self._rel(cn, cr, z, t, p)
            x = self._rot(x, "ICRF", ar, t, p)
            out = out.at[ri].set(x[:3]).at[vi].set(x[3:])
        return out

    def _envp(self, p):
        return {n: jnp.asarray(p.get(n, self._p_default[n]), dtype=jnp.float64) for n in self._env_names}

    def _blocks(self, zn, t, ep):
        """dT/dz, dT/dt, dT/dp at (zn, t)."""
        M = jnp.eye(self._n) if self._translation else jax.jacfwd(self._T, 0)(zn, t, ep)
        dTt = jax.jacfwd(self._T, 1)(zn, t, ep)
        dTp = jax.jacfwd(self._T, 2)(zn, t, ep) if self._env_names else {}
        return M, dTt, dTp

    def _start(self, z, t, ep):
        z0 = jnp.zeros(self._n)
        b = self._T(z0, t, ep)
        if self._translation:
            zn = z - b
        else:
            M = jax.jacfwd(self._T, 0)(z0, t, ep)             # T is affine in z
            zn = jnp.linalg.solve(M, z - b)
        M, dTt, dTp = self._blocks(zn, t, ep)
        return zn, jnp.linalg.inv(M) if not self._translation else M, dTt, dTp

    def _end(self, zn, te, ep):
        M, dTt, dTp = self._blocks(zn, te, ep)
        return self._T(zn, te, ep), M, dTt, dTp

    def _jtree(self, Jn, Me, dTe, dTep, M0inv, dT0, dT0p):
        out = {}
        for k, v in Jn.items():
            if k == "z":
                out["z"] = Me @ v @ M0inv
            elif k == "t":
                out["t"] = Me @ (v - Jn["z"] @ M0inv @ dT0) + dTe
            elif k == "dt":
                out["dt"] = Me @ v + dTe
            elif k == "u":
                out["u"] = {n: jnp.tensordot(Me, a, axes=1) for n, a in v.items()}
            elif k == "p":
                out["p"] = {n: jnp.tensordot(Me, a, axes=1) for n, a in v.items()}
        if self._env_names:                                   # parameters of the requested axes: through T at both ends
            P = dict(out.get("p", {}))
            for n in self._env_names:
                g = jnp.tensordot(Me, jnp.tensordot(Jn["z"] @ M0inv, dT0p[n], axes=1), axes=1)
                P[n] = P.get(n, 0.0) + dTep[n] - g
            out["p"] = P
        return out

    # -- protocol
    def describe(self):
        return self._d

    def step(self, z, u, t, dt, p):
        z = jnp.asarray(z, dtype=jnp.float64); t = jnp.asarray(t, dtype=jnp.float64); dt = jnp.asarray(dt, dtype=jnp.float64)
        ep = self._envp(p)
        pn = {k: v for k, v in p.items() if k in self._native_names}
        zn, M0inv, dT0, dT0p = self._start(z, t, ep)
        res = self._native.step(zn, u, t, dt, pn)
        zend, Me, dTe, dTep = self._end(jnp.asarray(res.z), t + dt, ep)
        J = self._jtree(res.J, Me, dTe, dTep, M0inv, dT0, dT0p)

        def dense(t_vec, partials=False):
            dn = res.dense(t_vec, partials=partials)
            tv = jnp.asarray(t_vec, dtype=jnp.float64)
            zi, Mi, dTi, dTip = jax.vmap(self._end, in_axes=(0, 0, None))(jnp.asarray(dn.z), tv, ep)
            if not partials:
                return DenseResult(z=zi, meta=self._meta, J=None)
            Ji = jax.vmap(self._jtree, in_axes=(0, 0, 0, 0, None, None, None))(dn.J, Mi, dTi, dTip, M0inv, dT0, dT0p)
            return DenseResult(z=zi, meta=self._meta, J=Ji)

        status = jnp.asarray(res.status, jnp.int32)
        if self._window is not None:                          # a conversion read the environment outside its coverage (section 10, bit 3)
            lo, hi = self._window
            t_a, t_b = jnp.minimum(t, t + dt), jnp.maximum(t, t + dt)
            status = status | jnp.where((t_a < lo) | (t_b > hi), 1 << 3, 0).astype(jnp.int32)
        return StepResult(z=zend, J=J, status=status, meta=self._meta, _dense=dense)
