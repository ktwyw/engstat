# Contributing

Contributions are welcome - bug reports, new validation cases, notebooks, exercises and methods.

```bash
git clone https://github.com/ktwyw/engstat && cd engstat
pip install -e ".[dev]"
pre-commit install          # optional: ruff on every commit
pytest                      # unit tests + doctests
python docs/validate.py     # accuracy checks against reference values
```

Guidelines

- **Every new method needs a validation check** in `docs/validate.py` against an authoritative
  reference (certified data, a published table or worked example, an independent implementation,
  or an exact/simulated result) - not only a unit test.
- Return plain Python floats and small dataclasses with a readable `__str__`.
- Docstrings state the method and its reference; keep dependencies to NumPy and SciPy.
- Run `ruff check .` and `ruff format .` before opening a pull request.
