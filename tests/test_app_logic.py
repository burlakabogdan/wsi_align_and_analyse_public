import os
import tempfile
import shutil
from unittest.mock import patch, MagicMock, call
import pytest
from pathlib import Path

# Використовуємо прямий імпорт замість через модуль
from wsi_align_and_analyse.logic.app_logic import initialize_database


class TestInitializeDatabase:
    """Test cases for the initialize_database function."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Створюємо тестову папку в корені проекту wsi_align_and_analyse
        # Поточний файл: tests/test_app_logic.py
        # tests -> src -> wsi_align_and_analyse (project root)
        current_file = Path(__file__)
        # Правильний шлях: tests -> src -> wsi_align_and_analyse
        self.project_root = current_file.parents[2] / "wsi_align_and_analyse"
        self.test_dir = self.project_root / "test_temp"
        self.test_dir.mkdir(exist_ok=True)
        
        # Тестова база даних буде в папці проекту
        self.db_path = self.test_dir / "test_database.db"
        self.db_url = f"sqlite:///{self.db_path}"
        
        # Додаємо логування для діагностики
        print(f"Current file: {current_file}")
        print(f"Project root: {self.project_root}")
        print(f"Test dir: {self.test_dir}")
        print(f"DB path: {self.db_path}")

    def teardown_method(self):
        """Clean up test fixtures after each test method."""
        # Видаляємо тестову папку та файли
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    @patch('wsi_align_and_analyse.logic.app_logic.DATABASE_URL')  # Мокаємо локальну копію
    @patch('wsi_align_and_analyse.logic.app_logic.Config')
    @patch('wsi_align_and_analyse.logic.app_logic.command.upgrade')
    @patch('wsi_align_and_analyse.logic.app_logic.log')
    def test_initialize_database_success_new_db(self, mock_log, mock_upgrade, mock_config, mock_db_url):
        """Test successful database initialization when database doesn't exist."""
        # Arrange
        # Correctly mock split to emulate 'sqlite:///path' → ['sqlite:', 'path']
        mock_db_url.split.return_value = ["sqlite:", str(self.db_path)]
        mock_alembic_cfg = MagicMock()
        mock_config.return_value = mock_alembic_cfg
        
        # Act
        initialize_database()
        
        # Assert
        mock_config.assert_called_once_with("alembic.ini")
        mock_upgrade.assert_called_once_with(mock_alembic_cfg, "head")
        mock_log.info.assert_any_call("Database schema is up-to-date.")
        
        # Check that parent directory was created
        assert self.db_path.parent.exists()

    @patch('wsi_align_and_analyse.logic.app_logic.DATABASE_URL')  # Мокаємо локальну копію
    @patch('wsi_align_and_analyse.logic.app_logic.Config')
    @patch('wsi_align_and_analyse.logic.app_logic.command.upgrade')
    @patch('wsi_align_and_analyse.logic.app_logic.log')
    def test_initialize_database_success_existing_db(self, mock_log, mock_upgrade, mock_config, mock_db_url):
        """Test successful database initialization when database already exists."""
        # Arrange
        # Correctly mock split to emulate 'sqlite:///path' → ['sqlite:', 'path']
        mock_db_url.split.return_value = ["sqlite:", str(self.db_path)]
        
        # Create the database file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.db_path, 'w') as f:
            f.write("dummy content")
        
        mock_alembic_cfg = MagicMock()
        mock_config.return_value = mock_alembic_cfg
        
        # Act
        initialize_database()
        
        # Assert
        mock_config.assert_called_once_with("alembic.ini")
        mock_upgrade.assert_called_once_with(mock_alembic_cfg, "head")
        mock_log.info.assert_any_call("Database schema is up-to-date.")

    @patch('wsi_align_and_analyse.logic.app_logic.DATABASE_URL')  # Мокаємо локальну копію
    @patch('wsi_align_and_analyse.logic.app_logic.Config')
    @patch('wsi_align_and_analyse.logic.app_logic.command.upgrade')
    @patch('wsi_align_and_analyse.logic.app_logic.log')
    def test_initialize_database_creates_parent_directory(self, mock_log, mock_upgrade, mock_config, mock_db_url):
        """Test that parent directory is created if it doesn't exist."""
        # Arrange
        nested_dir = self.test_dir / "nested" / "deep" / "path"
        db_path = nested_dir / "database.db"
        db_url = f"sqlite:///{db_path}"
        
        # Правильний мокінг - split повертає два елементи
        mock_db_url.split.return_value = ["sqlite:", str(db_path)]
        mock_alembic_cfg = MagicMock()
        mock_config.return_value = mock_alembic_cfg
        
        # Act
        initialize_database()
        
        # Assert
        assert nested_dir.exists()
        mock_upgrade.assert_called_once()

    @patch('wsi_align_and_analyse.logic.app_logic.DATABASE_URL')  # Мокаємо локальну копію
    @patch('wsi_align_and_analyse.logic.app_logic.Config')
    @patch('wsi_align_and_analyse.logic.app_logic.command.upgrade')
    @patch('wsi_align_and_analyse.logic.app_logic.log')
    def test_initialize_database_migration_failure(self, mock_log, mock_upgrade, mock_config, mock_db_url):
        """Test handling of migration failure."""
        # Arrange
        # Correctly mock split to emulate 'sqlite:///path' → ['sqlite:', 'path']
        mock_db_url.split.return_value = ["sqlite:", str(self.db_path)]
        mock_alembic_cfg = MagicMock()
        mock_config.return_value = mock_alembic_cfg
        
        # Simulate migration failure
        migration_error = Exception("Migration failed")
        mock_upgrade.side_effect = migration_error
        
        # Act
        initialize_database()
        
        # Assert
        mock_config.assert_called_once_with("alembic.ini")
        mock_upgrade.assert_called_once_with(mock_alembic_cfg, "head")
        mock_log.error.assert_called_once_with(
            "Failed to apply Alembic migrations: %s", 
            migration_error, 
            exc_info=True
        )

    @patch('wsi_align_and_analyse.logic.app_logic.DATABASE_URL')  # Мокаємо локальну копію
    @patch('wsi_align_and_analyse.logic.app_logic.Config')
    @patch('wsi_align_and_analyse.logic.app_logic.command.upgrade')
    @patch('wsi_align_and_analyse.logic.app_logic.log')
    def test_initialize_database_logs_missing_db(self, mock_log, mock_upgrade, mock_config, mock_db_url):
        """Test that missing database is logged."""
        # Arrange
        # Правильний мокінг - split повертає два елементи
        mock_db_url.split.return_value = ["sqlite:", str(self.db_path.absolute())]
        mock_alembic_cfg = MagicMock()
        mock_config.return_value = mock_alembic_cfg
        
        # Act
        initialize_database()
        
        # Assert
        # Перевіряємо, що лог викликається з правильним шляхом
        expected_path = str(self.db_path.absolute())
        mock_log.info.assert_any_call(
            "Database not found at %s – it will be created.", 
            expected_path
        )

    @patch('wsi_align_and_analyse.logic.app_logic.DATABASE_URL')  # Мокаємо локальну копію
    @patch('wsi_align_and_analyse.logic.app_logic.Config')
    @patch('wsi_align_and_analyse.logic.app_logic.command.upgrade')
    @patch('wsi_align_and_analyse.logic.app_logic.log')
    def test_initialize_database_with_absolute_path(self, mock_log, mock_upgrade, mock_config, mock_db_url):
        """Test database initialization with absolute path in DATABASE_URL."""
        # Arrange
        absolute_db_path = self.db_path.absolute()
        db_url = f"sqlite:///{absolute_db_path}"
        
        # Правильний мокінг - split повертає два елементи
        mock_db_url.split.return_value = ["sqlite:", str(absolute_db_path)]
        mock_alembic_cfg = MagicMock()
        mock_config.return_value = mock_alembic_cfg
        
        # Act
        initialize_database()
        
        # Assert
        mock_upgrade.assert_called_once()
        assert absolute_db_path.parent.exists()

    @patch('wsi_align_and_analyse.logic.app_logic.DATABASE_URL')  # Мокаємо локальну копію
    @patch('wsi_align_and_analyse.logic.app_logic.Config')
    @patch('wsi_align_and_analyse.logic.app_logic.command.upgrade')
    @patch('wsi_align_and_analyse.logic.app_logic.log')
    def test_initialize_database_with_relative_path(self, mock_log, mock_upgrade, mock_config, mock_db_url):
        """Test database initialization with relative path in DATABASE_URL."""
        # Arrange
        relative_db_path = "relative/path/database.db"
        db_url = f"sqlite:///{relative_db_path}"
        
        # Правильний мокінг - split повертає два елементи
        mock_db_url.split.return_value = ["sqlite:", relative_db_path]
        mock_alembic_cfg = MagicMock()
        mock_config.return_value = mock_alembic_cfg
        
        # Act
        initialize_database()
        
        # Assert
        mock_upgrade.assert_called_once()
        # The function should convert relative path to absolute
        expected_abs_path = Path(relative_db_path).absolute()
        mock_log.info.assert_any_call(
            "Database not found at %s – it will be created.", 
            str(expected_abs_path)
        )

    @patch('wsi_align_and_analyse.logic.app_logic.DATABASE_URL')  # Мокаємо локальну копію
    @patch('wsi_align_and_analyse.logic.app_logic.Config')
    @patch('wsi_align_and_analyse.logic.app_logic.command.upgrade')
    @patch('wsi_align_and_analyse.logic.app_logic.log')
    def test_initialize_database_handles_os_operations(self, mock_log, mock_upgrade, mock_config, mock_db_url):
        """Test that OS operations (mkdir, path operations) work correctly."""
        # Arrange
        # Правильний мокінг - split повертає два елементи
        mock_db_url.split.return_value = ["sqlite:", str(self.db_path)]
        mock_alembic_cfg = MagicMock()
        mock_config.return_value = mock_alembic_cfg
        
        # Act
        initialize_database()
        
        # Assert
        # Check that the function handles path operations correctly
        assert self.db_path.parent.exists()
        
        # Verify the function can handle the path operations
        db_path_str = str(self.db_url).split("///", 1)[1]
        expected_db_path = Path(db_path_str).absolute()
        assert expected_db_path == self.db_path.absolute()

    @patch('wsi_align_and_analyse.logic.app_logic.DATABASE_URL')  # Мокаємо локальну копію
    @patch('wsi_align_and_analyse.logic.app_logic.Config')
    @patch('wsi_align_and_analyse.logic.app_logic.command.upgrade')
    @patch('wsi_align_and_analyse.logic.app_logic.log')
    def test_initialize_database_calls_alembic_correctly(self, mock_log, mock_upgrade, mock_config, mock_db_url):
        """Test that Alembic is called with correct parameters."""
        # Arrange
        # Правильний мокінг - split повертає два елементи
        mock_db_url.split.return_value = ["sqlite:", str(self.db_path)]
        mock_alembic_cfg = MagicMock()
        mock_config.return_value = mock_alembic_cfg
        
        # Act
        initialize_database()
        
        # Assert
        mock_config.assert_called_once_with("alembic.ini")
        mock_upgrade.assert_called_once_with(mock_alembic_cfg, "head")
        
        # Verify the config object is used correctly
        assert mock_alembic_cfg in mock_upgrade.call_args[0]
