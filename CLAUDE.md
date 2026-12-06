# CLAUDE.md — how code is written here

Read `AGENTS.md` for mission, safety and GitHub workflow. This file is the single source of
truth for **code style and practice**. It applies to humans and coding agents alike.

## Principles (Karpathy-style)

1. **Smallest end-to-end loop first.** A crude pipeline that runs command → sim → measured
   result beats a polished component that is not wired in. Grow it one verified step at a time.
2. **Read the data, measure, then change.** Print shapes, render the frame, log the contact
   force. Never tune a constant you have not observed. Every fix states the measurement that
   proved it.
3. **Boring and explicit.** Plain functions, dataclasses and numpy. No frameworks, registries,
   metaclasses, plugin systems or dependency injection. A reader should follow the data flow
   top to bottom in one file.
4. **Abstractions must pay rent.** Introduce a helper only when it removes real duplication
   (two or more call sites) or names a concept the domain already has. Inline it otherwise.
5. **One source of truth.** A constant, a geometry fact, a frame convention lives in exactly
   one place; everything else imports it.
6. **Deterministic and testable.** Seeded randomness, no wall-clock dependence in logic,
   headless by default. If MuJoCo cannot test it, it is not ready for hardware.
7. **Delete freely.** Dead code, unused parameters, stale docs and "for later" branches are
   removed, not commented out. Git remembers.

## Layout

| Path | Contents |
| --- | --- |
| `src/desktop_arm/` | Reusable Python package: sim, IK, chess, grippers, and the pipeline stages (language, perception, localize, frames, grounding, planning; see `docs/ARCHITECTURE.md`) |
| `sim/` | Hand-written MuJoCo assets (`scene.xml`) |
| `resources/` | Fetched upstream models (`make fetch-resources`), git-ignored |
| `ros2_ws/src/` | ROS 2 Jazzy packages (interfaces + nodes); thin wrappers over `desktop_arm` |
| `tests/` | `unittest` tests, one file per module |
| `docs/` | Decisions, measurements, run commands |
| `scripts/` | Shell helpers |

ROS nodes contain transport only (topics, actions, parameters). Robotics logic lives in
`desktop_arm` so it runs and tests without ROS.

## Python rules

- Python 3.11, `from __future__` not needed. Type hints on every public function signature.
- Line length 100. `ruff check .` must be clean; no new `noqa` without a reason comment.
- Imports: stdlib, third-party, local, each block sorted (ruff `I`). No wildcard imports.
- Names say what the value is, with units where ambiguous: `lift_m`, `error_mm`, `tilt`
  (radians unless suffixed `_deg`). SI units everywhere internally.
- Module-level constants in `UPPER_CASE` at the top of the module, each with a short comment
  when the value comes from a measurement or datasheet (say which).
- Prefer frozen dataclasses for results and configs; return them instead of tuples with more
  than two fields.
- No hidden global mutable state. Pass `model`, `data` explicitly.
- Fail loudly: raise `ValueError` / `FileNotFoundError` with the offending value in the message.
  Never swallow an exception without converting it into a reported result.
- Randomness: `np.random.default_rng(seed)` with the seed passed in or fixed.
- CLIs: `argparse` in a `main()` guarded by `if __name__ == "__main__":`, runnable as
  `python -m desktop_arm.<module>`. `main()` returns the process exit code.

## Docstrings

Every module, class and public function has one. Keep them short and factual:

```python
def solve_ik(model, data, position, closing_axis, tilt=0.0) -> np.ndarray:
    """Return arm joint angles putting the fin-tip midpoint at `position` (world, m).

    Starts from `data.qpos`. Raises ValueError when the residual stays above tolerance.
    """
```

- First line: imperative summary that fits on one line.
- Then only what a caller cannot see from the signature: units, frames, side effects,
  failure behavior, the source of a magic number.
- Module docstrings say what the module does, its main entry point and how it fails.
- Private helpers (`_name`) get a one-line docstring when their purpose is not obvious.
- Do not restate types already in the signature. Do not narrate the implementation.

## Comments

- Explain **why**, never **what**. `# URDF effort becomes a joint force clamp; actuators limit`
  is good; `# loop over joints` is noise.
- Cite the measurement or source for physical constants: `# 30 mm cup at -50 kPa ≈ 35 N`.
- No commented-out code, no `TODO` without a GitHub issue number.

## Simulation and robotics practice

- Frames: world z up, arm base on the riser facing +x. Gripper site: z = approach,
  y = jaw travel. Document any other frame where it is defined.
- Pass criteria are measured in MuJoCo (contacts, positions), never assumed from commands.
- IK solutions are chosen nearest the previous pose so joints never jump between waypoints.
- Every motion helper exposes a per-step hook so ROS (or logging) can observe the state
  without the sim knowing about ROS.

## Testing and checks

```sh
make lint        # ruff
make test        # all unit + headless MuJoCo tests
python -m unittest tests.test_language -v   # focused
```

- New behavior gets a test in the same change. Sim tests assert measured outcomes.
- Tests needing fetched models use `@unittest.skipUnless(HAVE_MODELS, ...)`.
- Keep the full suite under ~2 minutes on an M2.

## Change hygiene

- Leave the area you touched cleaner: remove what your change made obsolete.
- Update the doc with the exact run command when behavior or CLI changes.
- Commit only when asked; never push without the user saying so.
