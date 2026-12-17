# Installation

AtoMosaic needs Python 3.10 or newer. It does not need a GPU, a DFT code or a machine-learning potential.
It is not on PyPI yet, so install it from the repository.

```bash
git clone https://github.com/ishikawa-group/atomosaic.git
cd atomosaic
python -m venv .venv
source .venv/bin/activate
pip install .
```

ASE, NumPy, SciPy, spglib and OR-Tools are installed with it.

Check the installation:

```bash
atomosaic view --help
python -c "import atomosaic; print('ok')"
```

## Run the tests

```bash
pip install ".[test]"
pytest    # takes 5 to 20 minutes
```

## Build this manual

```bash
pip install ".[docs]"
sphinx-build docs/manual docs/_build/html
```

Then open `docs/_build/html/index.html`.

## If spglib fails to build

On some systems, such as Intel Python on a Mac, the newest spglib has no ready-made file and pip tries to compile
it. Ask for the newest version that has one:

```bash
pip install --only-binary=:all: spglib
pip install .
```
