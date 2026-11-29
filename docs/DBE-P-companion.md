# DBE-P companion: one back-end and one consumer

Companion to `DBE-P.md` (draft v0.9). It describes how a specific numerical propagator (didi) provides DBE-P back-ends and how a specific consumer
(gogo) uses them, as the code stands. It is not part of the protocol. Section numbers of DBE-P.md are written "DBE-P section N". Each project's own
notes are the detail: didi's `PLAN.md` and `MIGRATION.md`, gogo's `design/dbep-migration.md`.

## 1. didi as back-end

| Piece | Where | What |
|---|---|---|
| `Adapter(model, step_s, state=, differentiate=, dv_frame=, acc_intervals=, n_steps=)` | `didi/dbep_adapter.py` | One didi `ForceModel` (central body, third bodies, harmonics, SRP) as a back-end at capability level 2: fixed-step RK8 (DOP853 tableau) over `[t, t + dt]` in `round(dt / step_s)` steps, the ephemeris evaluated at the stage epochs, every Jacobian block by forward-mode AD. Native state `r`, `v` relative to the central body, ICRF. |
| dense output | `Adapter.step(...).dense` | The step's RK8 nodes recomputed; each epoch one partial RK8 step from the node before it (as accurate as the nodes, no interpolation formula). `partials=False` propagates no tangent. |
| `DidiEnvironment` | `didi/dbep_environment.py` | DE440 as a `dbep.TreeEnvironment` (planets and barycentres named apart: the shipped kernel has `BARY:MARS`, so `MARS` is refused), and the IAU orientation of the Earth, the Moon (with its periodic terms) and Mars as `BODY:<B>` axes with `orient:<B>:<sub>` parameters (DBE-P sections 8.6, 8.7). Every adapter's `environment()`; its id is `meta.ephemeris`. |
| `make_backend(model, step_s, state=)` | `didi/dbep_adapter.py` | Any requested frame: the `Adapter` for the native one, else `dbep.Converted` over it with its environment. |
| `SwitchingBackend`, `layout_backend(arcs, state)` | `didi/dbep_switching.py` | The centre of integration changes at fixed epochs, inside a step if need be (DBE-P section 8.2, rule 10). `t` and `dt` concrete. |
| `BodyAdapter(IntegratedBody(...), step_s, third_bodies=, srp=)` | `didi/dbep_bodies.py` | A body integrated with the spacecraft: `r`, `v` relative to it, `r:<B>`, `v:<B>` relative to its central body, `gm:<B>` as a parameter or a state slice (DBE-P section 12, rule 5). No back-reaction: the native `J["z"]` is block lower triangular. `make_body_backend` for other frames (the body is an entity of `z`). |

Parameters: `gm:<BODY>` (barycentres as `gm:BARY:MARS` etc.), `cr_a_m` [km²/kg], `orient:<B>:<sub>` through the environment. Controls: `dv` (impulse
at the start, `"ICRF"` or `"RTN:<CENTRE>"`), `acc` (piecewise constant on equal sub-intervals). Status bits 3 (outside the ephemeris window) and 5
(non-finite). What is differentiated is fixed when the adapter is built.

Tests: `tests/test_dbep_conformance.py`, `test_dbep_conversion.py`, `test_dbep_environment.py`, `test_dbep_switching.py`, `test_dbep_bodies.py`
(the dbep conformance suite on each, with the finite-difference steps measured and stated).

Not yet: mass and finite burns (`m`, `PiecewiseThrust`), several integrated bodies, a gravity field or occultation by an integrated body, Earth
orientation beyond the IAU polynomial (precession, nutation, EOP).

## 2. gogo as consumer

- **Back-ends.** gogo's analytic segments (cruise, Kepler, J2, the planetocentric flyby arc) are back-ends in `gogo/backends/analytic.py`
  (`SegmentBackend`); the chain of `gogo/core` takes the motion of its arcs from back-ends made by a factory that `gogo/__init__.py` registers,
  so the core imports `dbep` only. A planetocentric arc is requested heliocentric through `dbep.Converted`, so every arc of a chain shares one
  state and the chain does no frame arithmetic at patches.
- **The environment.** `GogoEnvironment` is gogo's own planet and Earth model (Kepler elements, the Sun at the SSB, gogo's simple Earth rotation
  as `BODY:EARTH`). The core's geometry (stations as points in `BODY:EARTH`, the Earth's centre, the flyby planet), the planet offsets of the
  chain and the scheduling geometry take their models from it, through a second registered factory: the core holds none of its own (DBE-P section
  8.7). With a didi back-end the same code is to take `DidiEnvironment` (gogo step G3).
- **Frames.** The engine works in ICRF for every family; what the user gives in ecliptic axes is rotated once when the scenario is compiled, and
  results are rotated back once when reported (`gogo/frames.py`). The obliquity is DBE-P's (`ECLIPJ2000`), fixed.
- **Composition** is gogo's (DBE-P section 12): chaining `J["z"]`, impulse and parameter sensitivities, observation Jacobians from the chain,
  process noise at step boundaries. Gradients through the information accumulator treat the returned Jacobians as constants.
- gogo never integrates a numeric segment through didi's internals and never differentiates through a back-end's integrator. Latency, passes,
  weights and the registry of estimated parameters (names, priors, scaling) stay in gogo.

Next (gogo `design/dbep-migration.md`): proximity operations on didi's `BodyAdapter` (G2), UTC to TDB and DE440 through `DidiEnvironment` (G3),
manoeuvre and boundary epochs as parameters (G4), landmarks and lidar through `BODY:<B>` poses (G5).
