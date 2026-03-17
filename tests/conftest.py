import os
import sys
import tempfile
import types
from pathlib import Path

import pytest
from PyQt6 import QtCore
from PyQt6.QtWidgets import QApplication
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
import sqlalchemy  # needed for event listening in fixtures

# Use the off-screen platform for Qt during tests to avoid Windows COM/threading crashes
# os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Ensure `src` is on sys.path so that `import wsi_align_and_analyse` works when
# the package has not been installed in editable mode.  This lets `pytest`
# run directly via `python -m pytest` without prior `pip install -e .`.
ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

# -----------------------------------------------------------------------------
# Some optional back-ends like `slideio` require native DLLs. On CI / test
# machines those DLLs may be unavailable, causing ImportError *before* tests
# even start.  We provide a lightweight stub so the import succeeds without
# pulling any functionality that tests don't rely on.
# -----------------------------------------------------------------------------
if "slideio" not in sys.modules:
    stub = types.ModuleType("slideio")
    stub.__dict__["__all__"] = []
    stub.core = types.ModuleType("slideio.core")
    stub.core.libs = types.ModuleType("slideio.core.libs")
    sys.modules.update({
        "slideio": stub,
        "slideio.core": stub.core,
        "slideio.core.libs": stub.core.libs,
    })

_REAL_QSETTINGS = QtCore.QSettings
_QSETTINGS_TEST_ROOT = Path(tempfile.mkdtemp(prefix="pytest-qsettings-"))


def _test_qsettings(*args, **kwargs):
    if not kwargs and len(args) == 2 and all(isinstance(arg, str) for arg in args):
        return _REAL_QSETTINGS(
            _REAL_QSETTINGS.Format.IniFormat,
            _REAL_QSETTINGS.Scope.UserScope,
            args[0],
            args[1],
        )
    if not kwargs and len(args) == 0:
        app = QtCore.QCoreApplication.instance()
        if app is not None:
            org = app.organizationName()
            application = app.applicationName()
            if org and application:
                return _REAL_QSETTINGS(
                    _REAL_QSETTINGS.Format.IniFormat,
                    _REAL_QSETTINGS.Scope.UserScope,
                    org,
                    application,
                )
    return _REAL_QSETTINGS(*args, **kwargs)


def _test_default_format():
    return _REAL_QSETTINGS.Format.IniFormat


def _test_set_default_format(_format):
    # QSettings(org, app) is forced to IniFormat in tests regardless.
    return None


def _test_set_path(format_value, scope, path):
    global _QSETTINGS_TEST_ROOT
    if (
        format_value == _REAL_QSETTINGS.Format.IniFormat
        and scope == _REAL_QSETTINGS.Scope.UserScope
    ):
        _QSETTINGS_TEST_ROOT = Path(path)
    _REAL_QSETTINGS.setPath(format_value, scope, str(path))


_test_qsettings.Format = _REAL_QSETTINGS.Format
_test_qsettings.Scope = _REAL_QSETTINGS.Scope
_test_qsettings.defaultFormat = staticmethod(_test_default_format)
_test_qsettings.setDefaultFormat = staticmethod(_test_set_default_format)
_test_qsettings.setPath = staticmethod(_test_set_path)
QtCore.QSettings = _test_qsettings
QSettings = QtCore.QSettings

from wsi_align_and_analyse.db.alembic_utils import upgrade_database
from wsi_align_and_analyse.logic.config_loader import clear_config_cache
from wsi_align_and_analyse.logic.project_manager import ProjectManager


def _ini_user_root() -> Path:
    return _QSETTINGS_TEST_ROOT


def _capture_qsettings_state() -> tuple[Path]:
    return (_QSETTINGS_TEST_ROOT,)


def _restore_qsettings_state(state: tuple[Path]) -> None:
    global _QSETTINGS_TEST_ROOT
    (_QSETTINGS_TEST_ROOT,) = state
    clear_config_cache()


def _activate_isolated_qsettings(root: Path) -> None:
    global _QSETTINGS_TEST_ROOT
    _QSETTINGS_TEST_ROOT = Path(root)
    _QSETTINGS_TEST_ROOT.mkdir(parents=True, exist_ok=True)
    _REAL_QSETTINGS.setPath(
        _REAL_QSETTINGS.Format.IniFormat,
        _REAL_QSETTINGS.Scope.UserScope,
        str(_QSETTINGS_TEST_ROOT),
    )
    clear_config_cache()


@pytest.fixture(scope="session", autouse=True)
def isolate_qsettings_for_test_session(tmp_path_factory):
    state = _capture_qsettings_state()
    settings_root = tmp_path_factory.mktemp("qsettings_session")
    _activate_isolated_qsettings(settings_root)
    try:
        yield settings_root
    finally:
        _restore_qsettings_state(state)


@pytest.fixture(scope="session", autouse=True)
def _qt_app_shutdown():
    yield  # run all tests
    app = QApplication.instance()
    if app is not None:
        for widget in app.topLevelWidgets():
            widget.close()
        app.quit()


@pytest.fixture()
def qsettings_state_guard():
    state = _capture_qsettings_state()
    try:
        yield _activate_isolated_qsettings
    finally:
        _restore_qsettings_state(state)


@pytest.fixture(scope="module")
def module_qsettings_state_guard():
    state = _capture_qsettings_state()
    try:
        yield _activate_isolated_qsettings
    finally:
        _restore_qsettings_state(state)


@pytest.fixture(scope="session", autouse=True)
def engine():
    eng = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    upgrade_database("sqlite://", connectable=eng)
    return eng


@pytest.fixture()
def db_session(engine):
    """New Session in a SAVEPOINT; rolls back completely after test."""
    connection = engine.connect()
    outer_tx = connection.begin()

    Session = sessionmaker(bind=connection, expire_on_commit=False)
    session = Session()

    nested = connection.begin_nested()

    @sqlalchemy.event.listens_for(session, "after_transaction_end")
    def restart_savepoint(sess, trans):
        nonlocal nested
        if nested.is_active is False:
            nested = connection.begin_nested()

    try:
        yield session
    finally:
        session.close()
        outer_tx.rollback()
        connection.close()


@pytest.fixture()
def project_manager(db_session):
    """ProjectManager instance bound to the test DB session."""
    return ProjectManager(db_session)
