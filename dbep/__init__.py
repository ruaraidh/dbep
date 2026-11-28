"""DBE-P: dynamics back-end protocol, draft 0.9.

The interface: types (descriptor, results, frames, poses, the environment), a requirement check and a conformance suite.
No dynamics and no models live here. Optional helpers that compose an environment's models (frame transformations, the
conversion wrapper `Converted`, `TreeEnvironment`) are in `dbep.helpers` and re-exported here.
A *back-end* implements `Backend`; a *consumer* states what it needs with
`Requires`, and `check()` compares that with the back-end's `Descriptor`.

Conventions (core):
  * `step` maps (z, u, t, dt, p) -> z' at t + dt.
  * Inputs are a tree {"z": array, "u": {name: array}, "t": scalar, "dt": scalar, "p": {name: array}}.
  * There is no per-call selection of derivatives. A back-end returns ALL of them:
    "z", every control in "u", every parameter in "p" whose descriptor entry has `differentiated=True`,
    "t" and "dt". What is differentiated is fixed when the model is built.
  * The Jacobian tree `J` mirrors the inputs: a leaf of shape s gives J[...] of shape (n_z,) + s.
  * The consumer states what z must be (`StateRequest`: centre, axes, unit per slice) when the model is built. Any frame
    (centre + axes) the back-end's environment knows may be requested; in rotating axes velocity is kinematic (section 8.2).
    The back-end MUST return exactly that, converting internally if its native coordinates differ, with
    Jacobians of the requested state, or refuse at construction (`DBEPUnsupported`). There is no outputs service.
  * Every result carries `meta` (StateMeta): what z IS (layout, centre, axes, units, time, ephemeris id)
    and what the Jacobian tree contains, so results are self-describing.
  * `dense(t_vec, partials=False)` returns states at epochs inside [t, t + dt]; with `partials=True` it also
    returns the Jacobian tree at those epochs, relative to the START of the step. Its "dt" block is the
    sensitivity to the evaluation offset (the observation time tag).
  * Inside jit all leaves are JAX arrays and dict keys are static strings; `meta` is static.
"""
from __future__ import annotations

import builtins
import dataclasses
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)          # the protocol is float64

Array = Any
PROTOCOL = "DBE-P/0.9"


# ----------------------------------------------------------------------------- descriptor pieces
@dataclass(frozen=True)
class TimeConvention:
    scale: str = "TDB"
    epoch: str = "J2000"
    unit: str = "s"


@dataclass(frozen=True)
class Slice:
    name: str            # "r", "v", "gm:EROS", "r:EROS", ...
    size: int
    role: str            # "position", "velocity", "gm", "mass", ...
    unit: str = ""
    axes: str = ""       # orientation of the axes the components refer to, e.g. "ICRF"
    centre: str = ""     # origin the quantity is measured from, e.g. "EROS"; the profile defines the id space


@dataclass(frozen=True)
class SliceRequest:
    """What the consumer wants one slice of z to be. Empty fields mean "back-end's choice"."""
    name: str
    centre: str = ""
    axes: str = ""
    unit: str = ""


@dataclass(frozen=True)
class StateRequest:
    """Part of the model specification: the coordinates the consumer expects in z. The back-end MUST honour
    it (converting if needed) or refuse at construction."""
    slices: tuple = ()               # tuple[SliceRequest]

    def for_slice(self, name: str):
        for r in self.slices:
            if r.name == name:
                return r
        return None


class DBEPUnsupported(Exception):
    """The back-end cannot provide the requested coordinates."""


@dataclass(frozen=True)
class Control:
    name: str            # "dv", "acc", ...
    shape: tuple
    role: str            # "delta_v", "acceleration", "thrust", ...
    unit: str = ""
    frame: str = "ICRF"  # axes of the control's vector components (section 9): "ICRF", "RTN:<CENTRE>" (radial, transverse, normal) or
                         # "VNC:<CENTRE>" (velocity, normal, co-normal), both of the state relative to CENTRE before the control acts.
                         # Named with its centre, so it stays defined after a conversion.

    def __post_init__(self):
        if not valid_frame(self.frame):
            raise ValueError(f"control {self.name!r}: frame {self.frame!r} is not 'ICRF', 'RTN:<CENTRE>' or 'VNC:<CENTRE>'")


def valid_frame(frame: str) -> bool:
    """'ICRF', or 'RTN:<CENTRE>' / 'VNC:<CENTRE>' with a centre name that follows the naming rule (no '.', ',' or ':')."""
    if frame == "ICRF":
        return True
    kind, _, centre = frame.partition(":")
    return kind in ("RTN", "VNC") and bool(centre) and not any(ch in centre for ch in ".,:")


@dataclass(frozen=True)
class Param:
    name: str            # "k", "cr_a_m", "gm:EROS", ...
    shape: tuple = ()
    default: Any = 0.0
    unit: str = ""
    differentiated: bool = True      # True: appears in J["p"]; False: held fixed at the value passed in p


@dataclass(frozen=True)
class Capabilities:
    level: int                       # 0: step, J["z"]  1: +dense  2: +u/p/t/dt blocks
    dense: bool = False
    batch: bool = False
    jit: bool = True
    reverse: bool = False            # reverse-mode differentiable?


@dataclass(frozen=True)
class StateMeta:
    """What the state vector z is, and what the Jacobian tree holds. Static; attached to every result."""
    protocol: str
    profile: str
    time: TimeConvention
    slices: tuple                    # tuple[Slice], in the order they appear in z
    ephemeris: str                   # id of the environment (ephemeris, orientation and constants) the model uses ("" if none)
    jacobian: tuple                  # tuple[(dotted path, shape)] of every leaf of the Jacobian tree

    @property
    def n_z(self) -> int:
        return sum(s.size for s in self.slices)

    def index(self, name: str) -> builtins.slice:
        i = 0
        for s in self.slices:
            if s.name == name:
                return builtins.slice(i, i + s.size)
            i += s.size
        raise KeyError(name)

    def slices_with_role(self, role: str) -> list:
        return [s for s in self.slices if s.role == role]


@dataclass(frozen=True)
class Descriptor:
    profile: str                     # e.g. "orbital/1"
    time: TimeConvention
    state: tuple                     # tuple[Slice]
    controls: tuple                  # tuple[Control]
    params: tuple                    # tuple[Param]
    capabilities: Capabilities
    ephemeris: str = ""
    status_bits: dict = field(default_factory=lambda: {1: "max_steps", 2: "underflow", 3: "out_of_coverage",
                                                        4: "impact", 5: "non_finite"},
                              hash=False)    # compared, but left out of the hash so a Descriptor can be a static jit argument
    protocol: str = PROTOCOL

    @property
    def n_z(self) -> int:
        return sum(s.size for s in self.state)

    def roles(self) -> set:
        return {s.role for s in self.state}

    def differentiated_params(self) -> tuple:
        return tuple(q.name for q in self.params if q.differentiated)

    def state_meta(self) -> StateMeta:
        leaves_ = [("z", (self.n_z,)), ("t", ()), ("dt", ())]
        leaves_ += [(f"u.{c.name}", tuple(c.shape)) for c in self.controls]
        leaves_ += [(f"p.{q.name}", tuple(q.shape)) for q in self.params if q.differentiated]
        return StateMeta(self.protocol, self.profile, self.time, tuple(self.state), self.ephemeris,
                         tuple(leaves_))


# ----------------------------------------------------------------------------- results
@dataclass
class StepResult:
    z: Array                                         # (n_z,) at t + dt
    J: dict                                          # mirrors the inputs, see module docstring
    status: Array                                    # int bitmask
    meta: StateMeta                                  # what z is
    _dense: Optional[Callable] = None

    def dense(self, t_vec: Array, partials: bool = False) -> "DenseResult":
        """States at epochs t_vec inside [t, t+dt]; with partials=True also the Jacobian tree.
        `partials` is a static Python bool (changing it may recompile). Without it a back-end
        SHOULD skip the variational work for the interpolation, which is the cheap path."""
        if self._dense is None:
            raise NotImplementedError("back-end does not provide dense output (level < 1)")
        return self._dense(t_vec, partials)


@dataclass
class DenseResult:
    z: Array                                         # (n_t, n_z)
    meta: StateMeta
    J: Optional[dict] = None                         # same tree as StepResult.J with a leading n_t axis; None if partials=False


def _dense_not_carried(t_vec, partials=False):
    raise RuntimeError("this StepResult was rebuilt from its leaves (for example returned from jax.jit), which does not carry "
                       "dense output: call res.dense(...) inside the function that called step")


# Results are pytrees, so they can be returned from jax.jit, vmapped and tree-mapped. The arrays are the leaves; `meta` is static
# (aux data). The dense closure is not an array and may hold tracers, so it is not carried across a rebuild.
jax.tree_util.register_pytree_node(
    StepResult,
    lambda r: ((r.z, r.J, r.status), r.meta),
    lambda meta, ch: StepResult(z=ch[0], J=ch[1], status=ch[2], meta=meta, _dense=_dense_not_carried))
jax.tree_util.register_pytree_node(
    DenseResult,
    lambda r: ((r.z, r.J), r.meta),
    lambda meta, ch: DenseResult(z=ch[0], meta=meta, J=ch[1]))


class Backend(Protocol):
    def describe(self) -> Descriptor: ...

    def step(self, z: Array, u: dict, t: Array, dt: Array, p: dict) -> StepResult: ...


# ----------------------------------------------------------------------------- consumer side
@dataclass(frozen=True)
class Requires:
    profile: str
    level: int = 0
    roles: tuple = ()                                # state-slice roles the consumer needs
    state: Optional[StateRequest] = None             # coordinates the consumer expects in z
    dense: bool = False
    controls: tuple = ()                             # control names the model must declare
    params: tuple = ()                               # parameter names the model must declare
    estimated: tuple = ()                            # parameter names that must be differentiated (appear in J["p"])
    environment: str = ""                            # id of the scenario's environment; the back-end's meta.ephemeris must equal it (section 8.7)
    control_frames: tuple = ()                       # ((control name, frame), ...): the frame each named control must be given in


class DBEPMismatch(Exception):
    pass


def _version(protocol: str):
    """'DBE-P/0.6' -> ('DBE-P', 0, 6); None if the string is not of that form."""
    name, _, ver = protocol.partition("/")
    major, _, minor = ver.partition(".")
    try:
        return name, int(major), int(minor)
    except ValueError:
        return None


def compatible_protocol(protocol: str) -> bool:
    """Section 16: the name and the major version must match. While the protocol is a draft (major 0) any change may break,
    so the minor version must match as well."""
    have, want = _version(protocol), _version(PROTOCOL)
    if have is None or have[:2] != want[:2]:
        return False
    return want[1] != 0 or have[2] == want[2]


def check(req: Requires, desc: Descriptor) -> None:
    """Raise with every unmet requirement named, or return None."""
    problems = []
    if not compatible_protocol(desc.protocol):
        problems.append(f"protocol {desc.protocol!r} is not compatible with {PROTOCOL!r} (section 16)")
    if desc.profile != req.profile:
        problems.append(f"profile {desc.profile!r} != required {req.profile!r}")
    if desc.capabilities.level < req.level:
        problems.append(f"capability level {desc.capabilities.level} < required {req.level}")
    if req.dense and not desc.capabilities.dense:
        problems.append("dense output required but not provided")
    for r in req.roles:
        if r not in desc.roles():
            problems.append(f"no state slice with role {r!r}")
    if req.environment and desc.ephemeris != req.environment:
        problems.append(f"environment {desc.ephemeris!r} differs from the scenario's {req.environment!r} (section 8.7: one environment per scenario)")
    have_c = {c.name: c for c in desc.controls}
    for c in req.controls:
        if c not in have_c:
            problems.append(f"no control {c!r}")
    for c, frame in req.control_frames:
        if c not in have_c:
            problems.append(f"no control {c!r} (frame {frame!r} required)")
        elif have_c[c].frame != frame:
            problems.append(f"control {c!r}: frame is {have_c[c].frame!r}, required {frame!r}")
    have_p = {q.name: q for q in desc.params}
    for q in req.params:
        if q not in have_p:
            problems.append(f"no parameter {q!r}")
    for q in req.estimated:
        if q not in have_p:
            problems.append(f"no parameter {q!r} to estimate")
        elif not have_p[q].differentiated:
            problems.append(f"parameter {q!r} is not differentiated")
    if req.state is not None:
        for sr in req.state.slices:
            have = next((s for s in desc.state if s.name == sr.name), None)
            if have is None:
                problems.append(f"requested slice {sr.name!r} is not in the state")
                continue
            for attr in ("centre", "axes", "unit"):
                want = getattr(sr, attr)
                if want and getattr(have, attr) != want:
                    problems.append(f"slice {sr.name!r}: {attr} is {getattr(have, attr)!r}, requested {want!r}")
    if problems:
        raise DBEPMismatch("; ".join(problems))


# ----------------------------------------------------------------------------- frames and the environment (sections 8.6, 8.7)
AXES_FIXED = ("ICRF", "ECLIPJ2000")
OBLIQUITY_J2000 = float(np.radians(84381.448 / 3600.0))        # rad: the J2000 mean obliquity that defines ECLIPJ2000 (section 8.6)


def _valid_name(name: str) -> bool:
    return bool(name) and not any(ch in name for ch in ".,")


@dataclass(frozen=True)
class Frame:
    """A centre and a set of axes (section 8.6). `centre`: a body or barycentre the environment knows ("EARTH", "BARY:MARS"), "SSB", or an
    entity of z. `axes`: "ICRF", "ECLIPJ2000" or "BODY:<B>" (body-fixed, rotating)."""
    centre: str
    axes: str = "ICRF"

    def __post_init__(self):
        if not _valid_name(self.centre):
            raise ValueError(f"frame centre {self.centre!r}: a name without '.' or ','")
        if not valid_axes(self.axes):
            raise ValueError(f"frame axes {self.axes!r}: 'ICRF', 'ECLIPJ2000' or 'BODY:<B>'")


def valid_axes(axes: str) -> bool:
    if axes in AXES_FIXED:
        return True
    kind, _, body = axes.partition(":")
    return kind == "BODY" and _valid_name(body)


@dataclass
class Pose:
    """Frame F relative to frame G at one epoch (section 8.7). `offset` (6,): position of F's centre relative to G's centre in G's axes [km]
    and its time derivative in G's axes [km/s] (kinematic). `q` (4,): unit quaternion, scalar-first, Hamilton, F axes -> G axes
    (v_G = q v_F q*). `omega` (3,): angular velocity of F's axes relative to G's axes, in G's axes [rad/s]. `J` (with partials=True): {"t": Pose
    of the time derivatives, "p": {name: Pose of the derivatives}} with the fields' shapes plus the parameter's shape; None otherwise."""
    offset: Array
    q: Array
    omega: Array
    J: Optional[dict] = None


jax.tree_util.register_pytree_node(Pose, lambda x: ((x.offset, x.q, x.omega, x.J), None), lambda _, c: Pose(*c))


@dataclass(frozen=True)
class Known:
    """What an environment knows: the centres (bodies, barycentres, "SSB") and the axes ("ICRF", "ECLIPJ2000", "BODY:<B>")."""
    centres: tuple
    axes: tuple


class Environment(Protocol):
    """The models a back-end's dynamics use: ephemeris, orientation, time scale TDB (section 8.7). A back-end with models gives access to its
    environment with `environment()`; a consumer uses it for all of its own geometry, so the scenario has one instance of each model."""
    id: str                                         # goes into meta.ephemeris

    def frames(self) -> Known: ...

    def params(self) -> tuple:
        """tuple[Param]: the environment's parameters (orientation parameters orient:<B>:<sub>)."""

    def pose(self, frame: Frame, relative_to: Frame, t: Array, p: Optional[dict] = None, partials: bool = False) -> Pose:
        """Frame `frame` relative to `relative_to` at TDB epoch t [s]. Pure and jittable; never raises inside jit. A name it does not know
        raises KeyError (outside jit, when a model is built). MUST NOT form a relative state as the difference of two large SSB states when
        its tree gives the pair directly."""

    # Optional: def coverage(self, name: str) -> tuple[float, float]: (first, last) TDB epochs [s] of a body or of BODY:<B> axes.


# ----------------------------------------------------------------------------- tree helpers
def leaves(tree, path=()):
    if isinstance(tree, dict):
        for k, v in tree.items():
            yield from leaves(v, path + (k,))
    else:
        yield path, tree


def get(tree, path):
    for k in path:
        tree = tree[k]
    return tree


def put(tree, path, value):
    if not path:
        return value
    out = dict(tree)
    out[path[0]] = put(tree[path[0]], path[1:], value)
    return out


# ----------------------------------------------------------------------------- conformance suite
def zero_controls(desc: Descriptor) -> dict:
    return {c.name: np.zeros(c.shape) for c in desc.controls}


def complete(desc: Descriptor, u: dict, p: dict) -> tuple:
    """Fill missing controls with zeros and missing parameters with their defaults."""
    uu = {**zero_controls(desc), **u}
    pp = {q.name: np.asarray(q.default, float) * np.ones(q.shape) for q in desc.params}
    pp.update({k: np.asarray(v, float) for k, v in p.items()})
    return uu, pp


def check_meta(backend: Backend, z, u, t, dt, p) -> None:
    """Result metadata matches the descriptor and the actual arrays."""
    d = backend.describe()
    res = backend.step(z, u, t, dt, p)
    assert res.meta == d.state_meta(), "result meta differs from the descriptor's"
    n_z = res.meta.n_z
    assert np.asarray(res.z).shape == (n_z,), "z does not have the length the meta declares"
    got = {(".".join(path), tuple(np.asarray(leaf).shape[1:])) for path, leaf in leaves(res.J)}
    assert got == set(res.meta.jacobian), f"Jacobian tree differs from meta: {got ^ set(res.meta.jacobian)}"
    for path, leaf in leaves(res.J):
        assert np.asarray(leaf).shape[:1] == (n_z,), f"Jacobian block {'.'.join(path)} has {np.asarray(leaf).shape[:1]} rows, not n_z = {n_z}"
    if d.capabilities.dense:
        dn = res.dense(np.array([t + dt]), partials=True)
        assert dn.meta == res.meta, "dense meta differs from step meta"


def _per_leaf(value, path: str):
    """A setting given either as one number or as a dict {dotted path: number} (paths not in the dict take its "default", if any)."""
    if isinstance(value, dict):
        return value.get(path, value.get("default"))
    return value


TIME_LEAVES = ("t", "dt")


def _input_size(x, meta=None):
    """The size each component's step is scaled by: max(1, max |x|) over the quantity the component belongs to (one state slice of z,
    or the whole input array), not the component alone, so that a near-zero component of a large vector is not given a tiny step."""
    x = np.abs(np.asarray(x, float))
    if meta is None:
        return np.full(x.shape, max(1.0, float(np.max(x))) if x.size else 1.0)
    out = np.empty(x.shape)
    for s in meta.slices:
        sl = meta.index(s.name)
        out[sl] = max(1.0, float(np.max(x[sl])))
    return out


def check_step_jacobians(backend: Backend, z, u, t, dt, p, h=1e-6, tol=1e-6, h_time=1e-3) -> dict:
    """Every leaf of the returned Jacobian tree against central differences of `step`.

    Steps: a component of an input is perturbed by h * max(1, max |x|), the maximum taken over its state slice (for z) or over the
    whole input array (for a control or parameter), except the epoch inputs `t` and `dt`, which are perturbed by the absolute
    step `h_time` [s]: an epoch is an offset from J2000, so its size says nothing about the time scale of the dynamics (at a 2026
    epoch a relative step would be about 850 s). The difference quotient divides by the step actually taken, (x+h) - (x-h) in
    float64, which matters for epochs near 1e9 s where float64 resolves only about 1e-7 s.

    Errors are scale-free: each column is multiplied by the size s of its input (the max(1, max |x|) of the steps; 1 s for `t` and `dt`),
    so that J s is the state change for a change of the input of its own size, and the error of the block is max |FD - J| s divided by
    max(1, max |J s|). A parameter with a large value and a small derivative (the GM of the Sun: J of order 1e-11 km per km^3/s^2, GM
    1.3e11) is then checked relative to its effect, not absolutely; dividing by max(1, max |J|) alone let a block that was wrong by a
    factor of two pass.

    `h` and `tol` may be dicts {dotted path: value}, with an optional "default", so a back-end can state its tolerance per block.
    Returns the error of every leaf."""
    d = backend.describe()
    u, p = complete(d, u, p)
    inp = {"z": z, "u": u, "t": t, "dt": dt, "p": p}
    res = backend.step(z, u, t, dt, p)

    def run(i):
        return np.asarray(backend.step(i["z"], i["u"], i["t"], i["dt"], i["p"]).z, float)

    errs = {}
    for path, Jb in leaves(res.J):
        name = ".".join(path)
        x = np.asarray(get(inp, path), float)
        Jb = np.asarray(Jb, float)
        h_leaf = _per_leaf(h, name)
        size = np.ones(x.shape) if name in TIME_LEAVES else _input_size(x, res.meta if name == "z" else None)
        worst = scale = 0.0
        for idx in np.ndindex(x.shape):
            if isinstance(h, dict) and name in h:
                step_h = h[name]
            elif name in TIME_LEAVES:
                step_h = h_time
            else:
                step_h = h_leaf * size[idx]
            xp, xm = x.copy(), x.copy()
            xp[idx] += step_h
            xm[idx] -= step_h
            col = (run(put(inp, path, xp)) - run(put(inp, path, xm))) / (xp[idx] - xm[idx])
            Jc = Jb[(slice(None),) + idx]
            worst = max(worst, float(np.max(np.abs(Jc - col))) * size[idx])          # in units of the state change per input of its own size
            scale = max(scale, float(np.max(np.abs(Jc))) * size[idx])
        err = worst / max(1.0, scale)
        errs[name] = err
        tl = _per_leaf(tol, name)
        assert err < tl, f"Jacobian block {name}: relative error {err:.2e} > {tl:.0e}"
    return errs


def _rel(ref, got):
    """max |ref - got| relative to the larger of the two blocks (0 when both are zero)."""
    ref, got = np.asarray(ref, float), np.asarray(got, float)
    scale = max(float(np.max(np.abs(ref))) if ref.size else 0.0, float(np.max(np.abs(got))) if got.size else 0.0)
    return float(np.max(np.abs(ref - got))) / scale if scale > 0 else 0.0


def check_dense(backend: Backend, z, u, t, dt, p, tol=1e-9) -> dict:
    """dense at t+dt equals the step result (every block); dense at t+dt/2 equals a step of half the duration. Errors are relative to the size
    of each block (a block of 1e7 and one of 1e-10 are both checked to `tol`).

    At the half step only impulses (role "delta_v") are compared among the controls, and other controls must be zero: a control spread over
    the step (a piecewise acceleration on sub-intervals of dt) is defined relative to the step, so the half-length step has a different
    control, and its Jacobian block differs by definition.

    `tol` follows the back-end's stated accuracy, not a fixed number: J["dt"] of dense output is the derivative with respect to the offset of
    the epoch on the step's grid, J["dt"] of a half-length step the derivative with respect to its duration, and for a fixed-step integrator
    the two differ by its truncation error."""
    d = backend.describe()
    for c in d.controls:
        if c.role != "delta_v" and c.name in u and np.any(np.asarray(u[c.name]) != 0):
            raise ValueError(f"check_dense: control {c.name!r} (role {c.role!r}) must be zero; the half-step comparison holds for impulses only")
    spread = {c.name for c in d.controls if c.role != "delta_v"}
    res = backend.step(z, u, t, dt, p)
    dn = res.dense(np.array([t + dt / 2, t + dt]), partials=True)
    zt, Jt = dn.z, dn.J
    assert res.dense(np.array([t + dt / 2, t + dt])).J is None, "partials=False must not return a Jacobian tree"
    half = backend.step(z, u, t, dt / 2, p)
    e_end = _rel(res.z, np.asarray(zt)[1])
    e_half = _rel(half.z, np.asarray(zt)[0])
    e_J_half = e_J_end = 0.0
    for path, leaf in leaves(Jt):
        e_J_end = max(e_J_end, _rel(get(res.J, path), np.asarray(leaf)[1]))
        if path[0] == "u" and path[1] in spread:
            continue
        e_J_half = max(e_J_half, _rel(get(half.J, path), np.asarray(leaf)[0]))
    assert max(e_end, e_half, e_J_half, e_J_end) < tol, (e_end, e_half, e_J_half, e_J_end)
    return {"end_state": e_end, "half_state": e_half, "half_J": e_J_half, "end_J": e_J_end}


def check_chaining(backend: Backend, z, u, t, dt1, dt2, p, tol=1e-5) -> dict:
    """step(t, dt1+dt2) equals step(t, dt1) followed by step(t+dt1, dt2) with zero controls, and the blocks compose by
    section 12: J["z"] = Jb_z Ja_z, J["p"] = Jb_z Ja_p + Jb_p, J["t"] = Jb_z Ja_t + Jb_t, J["dt"] = Jb_dt.

    Only impulses (role "delta_v", applied at the start of the step) may be non-zero in `u`: a control spread over the step, such as
    a piecewise acceleration on sub-intervals of dt, is not the same control on the longer step, so the identity does not hold.
    Errors are relative to max(1, max |reference|) of each quantity."""
    d = backend.describe()
    for c in d.controls:
        if c.role != "delta_v" and c.name in u and np.any(np.asarray(u[c.name]) != 0):
            raise ValueError(f"check_chaining: control {c.name!r} (role {c.role!r}) must be zero; only impulses are chained")
    whole = backend.step(z, u, t, dt1 + dt2, p)
    a = backend.step(z, u, t, dt1, p)
    b = backend.step(a.z, zero_controls(d), t + dt1, dt2, p)
    A = {k: np.asarray(v) for k, v in a.J.items() if k not in ("u", "p")}
    B = {k: np.asarray(v) for k, v in b.J.items() if k not in ("u", "p")}

    def rel(ref, got):
        ref, got = np.asarray(ref, float), np.asarray(got, float)
        return float(np.max(np.abs(ref - got))) / max(1.0, float(np.max(np.abs(ref))))

    errs = {"state": rel(whole.z, b.z),
            "stm": rel(whole.J["z"], B["z"] @ A["z"]),
            "t": rel(whole.J["t"], B["z"] @ A["t"] + B["t"]),
            "dt": rel(whole.J["dt"], B["dt"])}
    for name, Jw in whole.J.get("p", {}).items():
        errs["p." + name] = rel(Jw, np.tensordot(B["z"], np.asarray(a.J["p"][name]), axes=1) + np.asarray(b.J["p"][name]))
    bad = {k: v for k, v in errs.items() if v >= tol}
    assert not bad, f"chaining: errors above {tol:.0e}: " + ", ".join(f"{k} {v:.2e}" for k, v in bad.items())
    return errs


# ----------------------------------------------------------------------------- conformance: environments and transformations (section 13)
OMEGA_FLOOR = 1e-9          # rad/s: angular velocities are compared relative to max(|omega|, this), so a zero rate is compared absolutely
VELOCITY_FLOOR = 1e-6       # km/s: likewise for velocities
STEP_FACTORS = (0.1, 1.0, 10.0)


def _pose_arrays(x):
    return np.asarray(x.offset, float), np.asarray(quat_to_matrix(x.q), float), np.asarray(x.omega, float)


def _pose_err(a, b):
    """Largest difference of two poses: offset relative to max(1, |offset|), rotation matrices, angular velocities relative to
    max(|omega|, OMEGA_FLOOR)."""
    oa, Ra, wa = _pose_arrays(a)
    ob, Rb, wb = _pose_arrays(b)
    return max(float(np.max(np.abs(oa - ob))) / max(1.0, float(np.max(np.abs(oa)))), float(np.max(np.abs(Ra - Rb))),
               float(np.max(np.abs(wa - wb))) / max(OMEGA_FLOOR, float(np.max(np.abs(wa))), float(np.max(np.abs(wb)))))


def _flat(pose):
    return [np.asarray(pose.offset, float), np.asarray(pose.q, float), np.asarray(pose.omega, float)]


FIELD_FLOORS = (VELOCITY_FLOOR, 1e-12, OMEGA_FLOOR)   # offset, q, omega: a derivative smaller than its floor (an angular acceleration of
                                                       # zero, say) is compared absolutely, not relative to its own rounding noise


def _pose_J_err(got, refs, omega_scale=OMEGA_FLOOR):
    """Error of a pose derivative against finite differences at several steps: each field (offset, q, omega) takes its best step. The omega
    field is compared relative to at least the pose's own angular velocity (`omega_scale`): the derivative of a constant rate with respect to
    an angle is zero, and its finite difference is rounding noise of that rate."""
    floors = (FIELD_FLOORS[0], FIELD_FLOORS[1], max(FIELD_FLOORS[2], omega_scale))
    return max(min(_rel_err(g, ref[i], f) for ref in refs) for i, (g, f) in enumerate(zip(got, floors)))


def _rel_err(got, ref, floor=1e-12):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    return float(np.max(np.abs(got - ref))) / max(floor, float(np.max(np.abs(ref))), float(np.max(np.abs(got))))


def _central(f, x, h):
    """Central difference of f at x with step h, divided by the step actually taken ((x + h) - (x - h) in float64: at 1e9 s float64
    resolves about 1e-7 s)."""
    xp, xm = np.float64(x) + h, np.float64(x) - h
    return [(a - b) / float(xp - xm) for a, b in zip(f(xp), f(xm))]


def check_environment(env, frames, t, p=None, h_time=1.0, tol=1e-6) -> dict:
    """Environment conformance (section 13) over the frames given (at least three):
    * composition: pose(A, C) equals pose(A, B) composed with pose(B, C), for consecutive triples;
    * inverse: pose(B, A) equals the inverse of pose(A, B);
    * unit quaternion;
    * the offset's velocity equals the derivative of its position, and omega the rotation rate (finite differences in t);
    * with partials, J["t"] and J["p"] against finite differences.
    Finite differences are taken at the steps h_time x (0.1, 1, 10) [s] and, for a parameter, at steps that move the quaternion by 1e-8, 1e-6
    and 1e-4; the smallest error of each field (offset, q, omega) counts. At real epochs the time and the rotation angle (W = W0 + rate t, about 1e6 rad in 2026 for a fast
    rotator) are large, so rounding noise grows as the step shrinks while truncation grows as it widens; no single step suits every model. A
    wrong derivative is wrong at every step. Returns the largest error of each kind."""
    from .helpers import compose, inverse
    frames = list(frames)
    if len(frames) < 3:
        raise ValueError("check_environment needs at least three frames")
    errs = {"compose": 0.0, "inverse": 0.0, "unit": 0.0, "velocity": 0.0, "omega": 0.0, "J_t": 0.0, "J_p": 0.0}
    for A, B, C in zip(frames, frames[1:], frames[2:]):
        errs["compose"] = max(errs["compose"], _pose_err(env.pose(A, C, t, p), compose(env.pose(A, B, t, p), env.pose(B, C, t, p))))
    defaults = {q.name: float(q.default) for q in env.params()}
    base = dict(p or {})
    for A, B in zip(frames, frames[1:]):
        errs["inverse"] = max(errs["inverse"], _pose_err(env.pose(B, A, t, p), inverse(env.pose(A, B, t, p))))
        P = env.pose(A, B, t, p, partials=True)
        errs["unit"] = max(errs["unit"], abs(float(np.linalg.norm(np.asarray(P.q))) - 1.0))
        o, w = np.asarray(P.offset), np.asarray(P.omega)
        R = np.asarray(quat_to_matrix(P.q))
        e_v = e_w = np.inf
        refs_t = []
        for k in STEP_FACTORS:
            d_off, d_R, *d_J = _central(lambda tt: [np.asarray(env.pose(A, B, tt, p).offset), np.asarray(quat_to_matrix(env.pose(A, B, tt, p).q))]
                                        + _flat(env.pose(A, B, tt, p)), t, h_time * k)
            e_v = min(e_v, _rel_err(o[3:], d_off[:3], VELOCITY_FLOOR))
            W = d_R @ R.T                                     # dR/dt R^T = [omega]x
            e_w = min(e_w, _rel_err(w, np.array([W[2, 1], W[0, 2], W[1, 0]]), OMEGA_FLOOR))
            refs_t.append(d_J)
        errs["velocity"], errs["omega"] = max(errs["velocity"], e_v), max(errs["omega"], e_w)
        if P.J is not None:
            errs["J_t"] = max(errs["J_t"], _pose_J_err(_flat(P.J["t"]), refs_t))
            for name, Jn in P.J["p"].items():
                x0 = float(base.get(name, defaults[name]))
                jq = max(1e-300, float(np.max(np.abs(np.asarray(Jn.q)))))
                refs = [_central(lambda v: _flat(env.pose(A, B, t, {**base, name: float(v)})), x0, move / jq) for move in (1e-8, 1e-6, 1e-4)]
                errs["J_p"] = max(errs["J_p"], _pose_J_err(_flat(Jn), refs, float(np.max(np.abs(w)))))
    bad = {k: v for k, v in errs.items() if v >= tol}
    assert not bad, "environment: errors above {:.0e}: ".format(tol) + ", ".join(f"{k} {v:.2e}" for k, v in bad.items())
    return errs


def check_transform(env, src, dst, x, t, p=None, h_time=1.0, tol=1e-6, transform=None) -> dict:
    """Transformation conformance (section 13): the round trip src -> dst -> src returns x; the transformed velocity equals the finite difference of
    the transformed positions of the point moving uniformly in `src` (this catches a missing omega x r term); and the Jacobians of
    `transform_with_partials` against finite differences. Steps as in `check_environment` (the smallest error over a few steps counts).
    `transform` may replace the helper, to test another implementation."""
    from . import helpers as H
    tf = transform or H.transform
    x = np.asarray(x, float)
    t0 = np.float64(t)
    back = np.asarray(tf(tf(x, src, dst, t, env, p), dst, src, t, env, p))
    errs = {"round_trip": float(np.max(np.abs(back - x))) / max(1.0, float(np.max(np.abs(x))))}
    y = np.asarray(tf(x, src, dst, t, env, p))
    move = lambda tt: np.concatenate([x[:3] + float(tt - t0) * x[3:], x[3:]])
    errs["velocity"] = min(_rel_err(y[3:], _central(lambda tt: [np.asarray(tf(move(tt), src, dst, tt, env, p))[:3]], t0, h_time * k)[0],
                                    VELOCITY_FLOOR) for k in STEP_FACTORS)
    if transform is None:
        _, J = H.transform_with_partials(x, src, dst, t, env, p)
        h = 1e-6 * max(1.0, float(np.max(np.abs(x))))
        fdx = np.stack([(np.asarray(tf(x + h * e, src, dst, t, env, p)) - np.asarray(tf(x - h * e, src, dst, t, env, p))) / (2 * h)
                        for e in np.eye(6)], axis=1)
        errs["J_x"] = float(np.max(np.abs(fdx - np.asarray(J["x"])))) / max(1.0, float(np.max(np.abs(fdx))))
        errs["J_t"] = min(_rel_err(J["t"], _central(lambda tt: [np.asarray(tf(x, src, dst, tt, env, p))], t0, h_time * k)[0])
                          for k in STEP_FACTORS)
        defaults = {q.name: float(q.default) for q in env.params()}
        base = dict(p or {})
        e_p = 0.0
        for name, Jn in J["p"].items():
            x0 = float(base.get(name, defaults[name]))
            jn = max(1e-300, float(np.max(np.abs(np.asarray(Jn)))))
            scale = max(1.0, float(np.max(np.abs(x))))
            e_p = max(e_p, min(_rel_err(Jn, _central(lambda v: [np.asarray(tf(x, src, dst, t, env, {**base, name: float(v)}))], x0,
                                                       move_ * scale / jn)[0]) for move_ in (1e-8, 1e-6, 1e-4)))
        errs["J_p"] = e_p
    bad = {k: v for k, v in errs.items() if v >= tol}
    assert not bad, "transform: errors above {:.0e}: ".format(tol) + ", ".join(f"{k} {v:.2e}" for k, v in bad.items())
    return errs


# ----------------------------------------------------------------------------- helpers (optional; re-exported)
from .helpers import (Converted, SSBEnvironment, TreeEnvironment, apply_pose, as_environment, compose, compose_pose, inverse,   # noqa: E402
                      pose_partials, quat_conj, quat_mul, quat_rotate, quat_to_matrix, quat_x, quat_z, transform,
                      transform_with_partials)
from .orientation import IAUOrientation, OrientationResult, check_orientation, iau_quaternion                                # noqa: E402
