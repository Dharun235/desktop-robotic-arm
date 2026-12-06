# How code is written here

For people and coding agents alike. What the project does: [README.md](README.md),
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Principles

1. **Smallest end-to-end loop first.** A crude command → sim → measured result beats a
   polished part that is not wired in.
2. **Measure, then change.** Never tune a constant you have not observed; every fix states
   the measurement that proved it.
3. **Boring and explicit.** Plain functions, dataclasses, numpy. No frameworks, registries
   or plugin systems. Helpers only when they remove real duplication.
4. **One source of truth.** Each constant, geometry fact or convention lives in one place.
5. **Setup is data.** What stands on the table is `scenes/*.toml`; code never branches on
   an object or scene name. A new scene runs without code changes.
6. **Sense, don't peek.** Decisions use only the wrist camera and grip load; MuJoCo ground
   truth only scores.
7. **Delete freely.** Dead code, stale docs and plans for later are removed, not kept.

## Layout

| Path | Contents |
| --- | --- |
| `src/desktop_arm/` | the package: one module per pipeline stage; `tabletop.py` runs them, `web.py` serves the page |
| `src/desktop_arm/dataflow/` | dora-rs nodes, transport only; `dataflow/tabletop.yml` wires them |
| `scenes/` | tabletop scenes |
| `sim/` | the block-demo arm |
| `tests/` | `unittest`, one file per module |
| `docs/` | how it works, demo media |
| `resources/`, `logs/`, `captures/` | downloads, run logs, videos (git-ignored) |

## Python

- Python 3.11. Type hints on public signatures. Line length 100; `ruff check .` clean.
- Names carry units where ambiguous (`lift_m`, `error_mm`); SI internally, radians unless `_deg`.
- Constants `UPPER_CASE` at the top of the module; measured ones say where from.
- Frozen dataclasses for results; no tuples of more than two fields.
- No hidden global state: pass `model`, `data` explicitly. Seeded randomness only.
- Fail loudly: `ValueError` / `FileNotFoundError` naming the bad value.
- CLIs: `argparse` in `main() -> int`, run as `python -m desktop_arm.<module>`. Entry points
  share options: `--scene` on CLIs, env `SCENE` on dataflow nodes.
- Motion helpers expose a per-step hook so nodes, the web page or a recorder can watch.

## Docstrings and comments

- Every module, class and public function has a docstring: one-line summary, then only what
  the signature does not say (units, frames, side effects, failures).
- Comments say why, not what, and cite the measurement: `# saucers measured 14-15 mm tall`.
- No commented-out code; no `TODO` without an issue number.

## Tests and checks

```sh
make lint
make test                                   # whole suite
python -m unittest tests.test_tabletop -v   # one module
```

- New behaviour gets a test in the same change; sim tests assert measured outcomes.
- Tests needing downloads use `@unittest.skipUnless(HAVE_MODELS, ...)`.

## Changes and PRs

- Branch from `main` (`feature/<name>`, `fix/<name>`); `main` takes PRs only, CI must pass.
- One focused change; remove what it made obsolete; update the README or
  `docs/HOW_IT_WORKS.md` when a command or behaviour changes.
- No secrets, captures, logs or large generated files in git (`docs/media/` demos are small).
- New dependency only when the standard library or an existing one cannot do it; upper-bound it.
- Commit only when asked; never push without the user saying so.
