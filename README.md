# dbep

The dynamics back-end protocol (DBE-P) and its reference toolkit.

- `docs/DBE-P.md`: the protocol (draft v0.9). This is the source of truth.
- `docs/design-frames-and-environment.md`: the design record of frames, the environment and the centre of integration (0.9).
- `docs/DBE-P-companion.md`: how didi becomes a back-end and how gogo consumes back-ends.
- `dbep/__init__.py`: the interface: types, `Frame`, `Pose`, the `Environment` protocol, `check`, the conformance suite.
- `dbep/helpers.py` (optional, re-exported by `dbep`): `transform`, `TreeEnvironment`, `SSBEnvironment`, `Converted` (the conversion wrapper), quaternions. They compose an environment's models and hold none.
- `dbep/orientation.py`: the IAU model of 0.8, kept until it moves to didi.
- `examples/example_oscillator.py`: a toy back-end and a consumer (run it: `python examples/example_oscillator.py`).
- `tests/`: tests of the toolkit itself (`test_frames.py`: environments, transformations, `Converted` in any frame).

```bash
pip install -e ".[test]"
python -m pytest -q          # about 4 minutes (JAX compilation)
```

didi implements the protocol; gogo uses it. Neither imports the other's internals. Both depend on this package.
