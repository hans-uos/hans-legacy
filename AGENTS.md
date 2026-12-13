# AGENTS.md

Work on `aibox/` is test-first: cover it with characterization tests before any refactor.
Tickets live in hans-uos/hans-study-project, on the "HANS: unit tests" board.

## Test rules

- **Characterization tests only.** Assert what the code does today. A test ticket never changes `aibox/`.
- **Quirks.** If today's behaviour looks wrong, assert it anyway, mark the line `# QUIRK: <why>`, and open a bug issue. No fix, no `xfail`.
- **Refactors** only where code can't be tested as written. Keep behaviour the same.
- **Fakes.** Keep a fake in the test file that uses it. Move it to `tests/helpers/` once a second ticket needs it. Heavy imports go in `FAKE_MODULES` in `tests/conftest.py`.
- **Snapshots.** For outputs too big to write by hand (CSV rows, a list of belt commands), assert with the `snapshot` fixture (syrupy). Create or update snapshots with `pytest --snapshot-update`, and review the diff before you commit it.
- **Layout.** One file per component: `tests/test_<module>_<component>.py`. Plain test functions, one behaviour each. Use `@pytest.mark.parametrize` for tables.

## Finding code

Use the `hans-legacy-components` skill: it maps components C1–C20 to files, lines and pure-vs-I/O.

## Finishing a ticket

1. Branch `test/<n>-<slug>`.
2. `pytest --cov` is green (setup in `tests/README.md`).
3. PR body says `Closes hans-uos/hans-study-project#<n>`.
4. One bug issue per `# QUIRK:`.
