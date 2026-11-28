# Design: frames, the environment, and the centre of integration

Status: design for DBE-P 0.9, 2026-11-28; implemented in DBE-P 0.9 (dbep 0.9.0), where the spec is now the reference. Once it is accepted, it is written into `DBE-P.md` (sections 8, 10, 11,
13 and 17) and implemented in the order given at the end.

Decided by the user on 2026-11-28:
- **D1:** one frame concept, with the environment's `pose` as its only geometric primitive;
- **D2:** non-inertial axes are allowed in a `StateRequest`, with velocity defined kinematically;
- **D3:** gogo's core keeps its chain state in an inertial frame.

Merging this document also adopts the rest of it:
- one environment per scenario;
- the centre of integration is invisible;
- `ECLIPJ2000` is fixed at the J2000 obliquity;
- the interface is separated from the helpers;
- `IAUOrientation` moves out of dbep.

## 1. The problem

Frames are handled in too many places, and models are duplicated:
- DBE-P states are ICRF only, so a back-end with ecliptic axes rotates internally.
- gogo rotates its inputs, rotates its parameters inside the chain, rotates its results back, and computes its station, planet and B-plane geometry with its own Earth
  and planet models (Standish elements).
- didi integrates with DE440.

A scenario that mixes these is inconsistent by the difference between the two ephemerides, up to thousands of km. Spec section 8.2 rule 7 only says
a consumer "SHOULD compare the ids".

Separately, 0.8 rule 10 made a change of central body a step boundary. A numerical choice inside the back-end, the centre it integrates about, leaks into
the consumer, which has to know the switch epochs and hold one back-end per arc.

## 2. The principle

**A scenario has one instance of every model the dynamics uses** (ephemeris, body orientation, time scale), and every transformation that needs one of these models
uses that instance. The consumer holds no model of its own. It composes transformations and does geometry, and the models come from the environment (section 4).

## 3. Frames

A frame is a centre and a set of axes:

```python
Frame(centre="EROS", axes="BODY:EROS")
```

**Centres.** A centre is any body or barycentre the environment knows, `SSB`, or an entity of `z` (an integrated body).
- **Planets and barycentres have different names.** `MARS` is the planet's centre and `BARY:MARS` the Mars system barycentre; likewise `EARTH`, `MOON` and `BARY:EARTH`
  (the Earth–Moon barycentre).
- **An environment refuses a name it does not have.** It never substitutes a barycentre for a planet. The difference is small for Mars and, for
  Jupiter, hundreds of km.

**Axes.** The axes are one of:

| Axes | Definition |
|---|---|
| `ICRF` | the International Celestial Reference Frame. gogo's "J2000 mean equator" is taken as ICRF; the frame bias of about 0.1 µrad is ignored. |
| `ECLIPJ2000` | ICRF rotated about its x axis by the J2000 mean obliquity, 84381.448″ (23.4392911°), a constant. The frame bias is again ignored, so `ECLIPJ2000` is fixed and needs no model. |
| `BODY:<B>` | the body-fixed axes of body `<B>`, as the environment's orientation model defines them (IAU 2015 for most bodies, the DE440 principal axes for the Moon). These rotate. |

All names follow the DBE-P name rules: no `.` or `,`, and `:` separates qualifiers.

## 4. The environment

The environment is the set of models the back-end's dynamics use: its ephemeris, its orientation models and its time scale (TDB). A back-end gives access to it:

```python
env = backend.environment()
env.id                                   # e.g. "de440+iau2015"; goes into meta.ephemeris
env.frames()                             # the centres and axes it knows
env.coverage(name)                       # (first, last) TDB epochs [s] of a body or of an orientation model
env.pose(frame, relative_to, t, p, partials=False)  # -> Pose
```

### 4.1 Pose: the only geometric primitive

`env.pose(F, G, t, p)` describes frame `F` relative to frame `G` at TDB epoch `t`:

| Field | Shape | Meaning |
|---|---|---|
| `offset` | (6,) | position [km] of F's centre relative to G's centre, in G's axes, and its time derivative in G's axes [km/s] |
| `q` | (4,) | unit quaternion, scalar-first and Hamilton (the existing convention), from F's axes to G's axes: `v_G = q v_F q*` |
| `omega` | (3,) | angular velocity of F's axes relative to G's axes, in G's axes [rad/s] |
| `J` | with `partials=True` | `J["t"]`: the time derivatives of `offset` (velocity and acceleration), `q` and `omega`. `J["p"][name]`: the same for every differentiated parameter (for example `orient:EROS:ra0`) |

**Rules**
1. **The environment computes a pose its own way.** It may walk its ephemeris tree from the common ancestor, use IAU series, or use libration angles.
   It MUST NOT form a relative state as the difference of two large SSB states when its tree gives the pair directly. The difference of two SSB states
   loses about one float64 spacing of the larger number:

   | Pair | SSB distance | Loss |
   |---|---|---|
   | Phobos relative to Mars | 2.3e8 km | about 5 cm |
   | Titan relative to Saturn | 1.4e9 km | about 0.3 m |
   | Triton relative to Neptune | 4.5e9 km | about 1 m |

2. **Consistency.** For any frames A, B and C the environment knows, `pose(A, C)` is `pose(A, B)` composed with `pose(B, C)`, to rounding, and `pose(B, A)` is the inverse of
   `pose(A, B)`.
3. **The pose is a pure function of `t` and `p`.** It is jittable and never raises inside jit. An unknown name is refused when the model is built, because frames are static. An
   epoch outside `coverage` returns finite values; the caller sets status bit 3.
4. **Partials.** A JAX environment may return `J` by automatic differentiation (the dbep helper `pose_partials` does this). A non-JAX environment, such as an external
   tool with its own kernels, returns `J` itself.

### 4.2 Transforming a state

The kinematic convention is decided (D2): **in any axes, velocity is the time derivative of the position expressed in those axes.** For a
state `(r_F, v_F)` in frame F, with `R` the rotation matrix of `q`, its state in G is

```
r_G = R r_F + offset[:3]
v_G = R v_F + omega × (R r_F) + offset[3:]
```

`dbep.transform(x, src, dst, t, env, p)` applies this and returns the transformed state with its Jacobians with respect to `x`, `t` and `p`. It is
the single implementation of frame transformations in DBE-P: `Converted` (section 6) and every consumer use it.

### 4.3 One environment per scenario

- **A single back-end:** the consumer uses `backend.environment()` for all of its geometry.
- **Several back-ends in one scenario:** the consumer chooses the scenario's environment. A back-end that accepts an environment at construction is given that one.
  A back-end that cannot accept one MUST report an equal `env.id`. Its `meta.ephemeris` is compared by `check`, through a new field `Requires.environment`, and a mismatch is refused.
- **Time scale:** the interface is TDB seconds past J2000. Conversion from UTC is the consumer's, done once at its boundary.

## 5. Step states in any frame

- **Every frame the environment knows can be requested.** A `StateRequest` slice may ask for any centre and any axes the environment knows (D2). The back-end delivers the
  input state, `res.z`, the dense states and every Jacobian in that frame. This extends rule 6 of spec section 8.2, which allowed only `ICRF`.
- **The time blocks include the frame's motion.** `J["t"]` and `J["dt"]` include the terms of the frame's motion: the translation terms of section 8.2 rule 2, plus, for rotating
  axes, the rotation terms. They are the derivatives of `F_req(z_req, t, dt) = T(t + dt)(F(T(t)⁻¹(z_req), t, dt))` with `T` from section 4.2.
- **Controls keep their declared frames.** A control has its own declared frame (`Control.frame`, DBE-P 0.7), independent of the state frame.
- **The consumer's own state stays inertial (D3).** A consumer chains in whatever frame it requested; the composition rules of section 12 hold in any frame. gogo keeps its chain
  state in an inertial frame and uses rotating frames for observations and outputs.

## 6. The centre of integration is invisible

There are three centres, and only two belong to the interface:
1. **The requested centre** (`StateRequest`): interface.
2. **The realised centre** (`meta`, checked equal to the request): interface.
3. **The centre of integration:** a numerical choice of the back-end. **Not visible in the interface.**

This replaces 0.8 rule 10:
- **Switching inside a step is allowed.** A back-end may change its centre of integration anywhere, including inside a step. Its results are those of the physical flow in the requested frame,
  to its stated integration accuracy.
- **Switch epochs are fixed.** They are set when the model is built and are not differentiated. They have no physical meaning: moving one changes the result only
  at the level of the integration error.
- **The pieces are the back-end's job.** Within a step they follow the epoch rule (section 12, rule 7), and dense output across a switch is the back-end's.
- **The conformance suite tests switches.** Its checks (Jacobians, dense output, chaining) are run with a switch inside the step tested. The option-B prototype of
  2026-11-28 passed all three that way.
- **The consumer never chains back-ends to change the centre of integration.** It still chains back-ends where its own model changes (a different force model, a manoeuvre).

`Converted` stays a helper. It turns a back-end with native coordinates into one that honours any `StateRequest`, using `dbep.transform` and the
back-end's environment. A centre that is an entity of `z` takes its state from `z`, as today.

## 7. What a consumer does with this

**Body-fixed state at observation epochs** (landmarks, lidar, impact point, ground track): take the dense state in the inertial frame and apply
`dbep.transform(x, Frame("EROS", "ICRF"), Frame("EROS", "BODY:EROS"), t, env, p)`. The Jacobians are:
- with respect to `x`: the rotation;
- with respect to `t`: the frame's rotation;
- with respect to `p`: the estimated orientation parameters, which enter the observation partials together with the state sensitivities (section 12, rule 3).

For a whole arc in body-fixed coordinates, request the frame in the `StateRequest` instead.

**B-plane:**
1. Take the spacecraft relative to the planet in `ICRF` at approach, by requested centre or by `transform` on dense output.
2. Compute the asymptote S and the axes T and R with the usual formulas.
3. The reference direction for T is either:
   - the ecliptic pole, the third axis of `ECLIPJ2000`, constant in ICRF;
   - or the planet's pole, the third axis of `BODY:<planet>` from `env.pose`, which then carries its orientation-parameter partials.
4. B·T and B·R and their Jacobians follow by chaining.

**Stations and light time:**
- A station is a point in `BODY:EARTH`; `transform` gives it in any frame.
- Light time is the consumer's iteration on `env.pose` and dense states at the retarded epoch.
- Earth orientation (precession, nutation and EOP) is part of the environment, so it is the same Earth rotation the dynamics use.

## 8. Where things live

| Package | Holds |
|---|---|
| **dbep: interface** | `Frame`, the `Environment` protocol and `Pose`, `StateRequest` with any axes, `Requires.environment`, `check` |
| **dbep: helpers** (a separate module, optional) | `transform`, `Converted`, `TreeEnvironment`, `pose_partials` |
| **dbep: conformance** | the existing checks, plus the environment and transform checks of section 9 |
| **didi** | `DidiEnvironment`: DE440 as a tree, with barycentres named apart; IAU orientation with the Moon's periodic terms, moved from dbep; the DE440 lunar principal axes; Earth orientation later, for stations. Also the hidden central-body switch. |
| **gogo** | `GogoEnvironment`: the Standish elements and a simple Earth rotation, for the analytic scenarios and golden parity. Its geometry (stations, the flyby target, the B-plane, landmarks) calls `transform`. `frames.py` keeps only the user's vocabulary (origin, axes, elements) and UTC to TDB. |

dbep stays free of models: `transform`, `Converted` and the conformance checks compose and check models, but contain no ephemeris data or orientation series.
`IAUOrientation` and the `quat_*` helpers leave the interface. The quaternion helpers move to the helper module; `IAUOrientation` moves to didi.

## 9. Conformance: new checks that fail for a wrong implementation

**Environment:**
- composition: `pose(A, C) = pose(A, B) ∘ pose(B, C)`;
- inverse: `pose(B, A) = pose(A, B)⁻¹`;
- `offset` velocity = d(position)/dt and `omega` agrees with dq/dt, by finite differences;
- `|q| = 1`;
- `J["t"]` and `J["p"]` against finite differences;
- an unknown name is refused, and `BARY:X` and `X` are distinct.

**Transform:**
- round trip `transform(transform(x, F, G), G, F) = x`;
- the Jacobians against finite differences, including a rotating frame, where the `omega ×` term is easy to get wrong;
- the kinematic velocity against a finite difference of the transformed positions.

**Converted and requested frames:**
- a back-end that converts internally agrees with `Converted` over its native back-end;
- the step Jacobians against finite differences for a `BODY:<B>` request.

**Hidden switch:**
- `check_step_jacobians`, `check_dense` and `check_chaining` with a switch epoch inside the step tested.

## 10. Spec changes for 0.9

**Section 8:**
- 8.1: any axes the environment knows.
- 8.2: rule 2 is generalised to rotating frames; rule 6 is closed (kinematic velocity); rule 7 becomes section 4.3 of this document (one environment, checked);
  rule 9 becomes `Converted` over `transform`; rule 10 is replaced by section 6.
- 8.6: becomes part of the environment, through the `pose` of `BODY:<B>` relative to `ICRF`.
- New subsections: frames (section 3) and the environment (section 4).

**Sections 10, 11 and 13:**
- 10: bit 3 also covers orientation coverage.
- 11: `Requires.environment`.
- 13: the new checks.

**Section 17:**
- question 4 is closed (the environment id is checked);
- question 9 is closed (kinematic velocity).

**Changes from 0.8:** in the spec's change list.

The change to step states is an extension (more axes values). The `EphemerisProvider` with `state(body, t)` is replaced by the environment. That replacement is breaking, which a 0.x minor
version allows. didi's `DidiEphemeris` and gogo's `GogoEphemeris` are its only implementations.

## 11. Order of work

Each step is one PR with its tests.

1. **dbep 0.9.**
   - The spec text, `Frame`, `Environment` and `Pose`, `transform`, `Converted` on `transform`, `Requires.environment`, and the new conformance checks.
   - Toy environments in `tests/` that make the checks fail when they are wrong: a rotating body, and a tree with a barycentre.
   - `IAUOrientation` stays in dbep until didi's copy is merged, then is removed.
2. **didi.**
   - `DidiEnvironment` (DE440 tree, barycentres named apart, which also fixes today's `MARS` that returns the barycentre; IAU orientation with the Moon's terms).
   - The adapter's `environment()`.
   - The hidden central-body switch, replacing `arc_backends`.
3. **gogo.**
   - `GogoEnvironment`.
   - The core in ICRF, with the ecliptic only at the boundaries. This replaces the frames page proposed in ruaraidh/gogo#11.
   - Geometry through `transform`.
   - The golden cases at their existing tolerances.

## 12. Open items, for later

- **Earth orientation for stations.** Precession and nutation models and EOP data: which environment carries them, and from when (gogo's simple rotation in
  `GogoEnvironment` until then).
- **Orientation integrated with the dynamics** (a tumbling body in `z`) remains outside the scope, as in spec section 8.5.
- **Inertial velocity expressed in rotating axes** is a different quantity from the kinematic velocity. It is not provided. If needed, it would be a separate
  slice role.
