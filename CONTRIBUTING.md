# Contributing

## Development loop

1. Open or choose a focused GitHub issue.
2. Create branch from `main`: `feature/<short-name>` or `fix/<short-name>`.
3. Make smallest end-to-end change. Remove redundant/dead code in touched area.
4. Add/update tests and docstrings. Update docs for behavior or interface changes.
5. Follow [CLAUDE.md](CLAUDE.md). Run `make lint` and `make test`; run `make sim` when MuJoCo/rendering is available.
6. Open PR using template. Link issue. Wait for CI.

## Quality bar

- Public Python APIs: type hints and docstrings.
- No unused imports, variables, functions, classes, or commented-out implementation.
- No duplicate constants or copy/paste logic where a small shared function is clearer.
- Tests cover normal path and important failure path.
- Hardware code has dry-run/simulation mode and explicit safety checks.
- Commit messages use imperative, focused subjects, for example `Add board frame calibration`.

## Before merge

```sh
make test
git diff --check
```

For hardware or ROS changes, include exact environment, commands, and whether motion was simulated or physical.

## Main protection

Configure GitHub repository settings after remote creation:

- Require pull request before merge.
- Require `CI / test` status check.
- Require branch to be current before merge.
- Disable force pushes and branch deletion.
- Restrict direct pushes to `main`.
- Require review for hardware-affecting changes.
