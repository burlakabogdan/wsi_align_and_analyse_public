# WSI Align and Analyse

A toolkit for accurate alignment and analysis of Whole Slide Images (WSI) with support for registration and quantitative metrics.

## Features

* **Plugin-based alignment system** - Extensible architecture for adding new alignment methods
* Align WSIs using phase correlation + SIFT feature matching
* Lightweight SQLite project database for tracking processing metadata
* Cross-platform (Windows / Linux) 
* Modular architecture for easy extension

## Project Structure

```text
src/                        # Application source code
  wsi_align_and_analyse/    # Python package
config/                     # Configuration files and templates
docs/                       # Documentation (architecture, usage, API)
scripts/                    # Utility & helper scripts
tests/                      # Unit and integration tests
```

## Quick Start (Developer)

### Windows (PowerShell / CMD)

```powershell
:: 1) Create venv (named .venv)
python -m venv .venv

:: 2) Activate it
.\.venv\Scripts\activate

:: 3) Upgrade pip (recommended)
python -m pip install --upgrade pip

:: 4) Install runtime requirements
pip install -r requirements.txt

:: 5) (Optional) install dev / test tools
pip install -r requirements-dev.txt

:: 6) (Optional) install the package in editable mode
pip install -e .
```

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt  # optional
pip install -e .  # optional
```

## Running Tests

Run tests from the repository root so `pytest` picks up the shared `pytest.ini`
and `.coveragerc` configuration:

```bash
python -m pytest
python -m pytest -m gui
python -m pytest tests/test_visual_qa.py
```

The test bootstrap in `tests/conftest.py` adds `src/` to `sys.path`, so the
test suite no longer depends on `pyproject.toml` for pytest or coverage
configuration.

Project packaging metadata now lives in `setup.cfg` / `setup.py`, and static
type-checking settings live in `mypy.ini`.

## Database Setup & Migrations

The project uses **SQLAlchemy** for the ORM layer and **Alembic** for schema migrations.

### First-time setup (dev)

```bash
# create SQLite file and tables directly
python - <<EOF
from wsi_align_and_analyse.db import init_db
init_db()
EOF
```

### Migrations workflow

1. Make or modify models in `src/wsi_align_and_analyse/db/models.py`.
2. Autogenerate a migration:

   ```bash
   alembic revision --autogenerate -m "describe change"
   ```
3. Apply it:

   ```bash
   alembic upgrade head
   ```

Alembic reads the database URL from `alembic.ini` (`sqlite:///wsi_align.db` by default). Adjust the path if you need a different location.

## Alignment Plugin System

The application features an extensible plugin system for alignment methods. All alignment algorithms are auto-discovered and loaded dynamically.

### Available Alignment Methods

* **SIFT Affine (Phase-Corr)** - Two-step alignment:
  1. Rough translation via phase correlation on tissue mask borders
  2. Fine affine transform using SIFT feature matching with RANSAC

### Creating Custom Alignment Plugins

To add a new alignment method:

1. Create a new file in `src/wsi_align_and_analyse/logic/aligners/`
2. Inherit from `BaseAligner` and implement required methods
3. Restart the application - plugin will be auto-discovered

See [`src/wsi_align_and_analyse/logic/aligners/README.md`](src/wsi_align_and_analyse/logic/aligners/README.md) for detailed documentation and examples.

### Testing Plugins

```bash
# Run plugin discovery test
.\test_plugins.bat
```


