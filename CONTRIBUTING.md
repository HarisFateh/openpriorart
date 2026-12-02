# Contributing to OpenPriorArt

Thank you for your interest in improving OpenPriorArt.

## Reporting problems and asking questions

Open an issue at <https://github.com/HarisFateh/openpriorart/issues>. For a parsing
problem, include the publication number (e.g. `EP4659212A1`) and the weekly file it
came from, so it can be reproduced.

## Development setup

```bash
git clone https://github.com/HarisFateh/openpriorart.git
cd openpriorart
python -m venv venv
# Windows: venv\Scripts\activate    Linux/macOS: source venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src tests
```

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Add or update tests for any change in behaviour.
3. Make sure `pytest` and `ruff check src tests` pass.
4. Describe what the change does and why in the pull request.

Never commit API keys, `.env` files or downloaded EPO data; `data/` is ignored by Git.

## Support

This is a research project maintained on a best-effort basis. Issues are usually
answered within one to two weeks.

## Code of conduct

Participation in this project is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
