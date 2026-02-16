# TODO List

## Immediate

- [ ] **Fix Python Imports:** Create `requirements.txt` based on `autoemulate_glue_ultimate_janus_mace.py` dependencies.
- [ ] **Verify Rust Build:** Ensure `cargo build --release` works correctly after renaming `Cargo.toml`.

## Short Term

- [ ] **Add Rust Tests:** Expand unit tests in `src/lib.rs` and `src/cli.rs`.
- [ ] **Add Python Tests:** Create a `tests/` directory with basic integration tests for the Python script using `pytest`.
- [ ] **CI/CD:** Set up GitHub Actions for:
    -   Rust linting (`clippy`) and testing.
    -   Python linting (`ruff`/`black`) and testing.

## Long Term

- [ ] **Refactor Python Code:** Split `autoemulate_glue_ultimate_janus_mace.py` into a proper Python package structure (e.g., `src/emulate/`).
- [ ] **Documentation:** Add docstrings to all Python functions and Rust structs.
- [ ] **Performance:** Profile the `fingerprint_tool` for large cluster sizes and optimize parallel execution.
- [ ] **Feature:** Add support for more MLIP architectures in the Python pipeline.
