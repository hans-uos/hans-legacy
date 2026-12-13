---
name: hans-legacy-testing
description: Rules for writing tests in hans-legacy and finishing a test ticket. Use when writing or changing anything in tests/, or when working on a ticket from the HANS unit-tests board.
---

# Testing hans-legacy

Run the tests as shown in `tests/README.md`.

## Rules

- **Characterization tests only.** Assert what the code does today. A test ticket never changes `aibox/`.
- **Quirks.** If today's behaviour looks wrong, assert it anyway, mark the line `# QUIRK: <why>`, and open a bug issue on the modularization board. No fix, no `xfail`.
- **Refactors** only where the code can't be tested as written. Each is its own ticket on the unit-tests board and keeps behaviour the same. Any other refactor you notice goes on the modularization board for later.
- **Fakes.** Keep a fake in the test file that uses it. When a second ticket needs it, move it to `tests/helpers/` (create the folder then). Heavy imports go in `FAKE_MODULES` in `tests/conftest.py`.
- **Layout.** One file per component: `tests/test_<module>_<component>.py`. Plain test functions, one behaviour each. Use `@pytest.mark.parametrize` for tables.

## Finishing a ticket

1. Branch `test/<n>-<slug>`.
2. `pytest --cov` passes.
3. The PR body says `Closes hans-uos/hans-study-project#<n>`.
4. One bug issue per `# QUIRK:`, on the modularization board.
