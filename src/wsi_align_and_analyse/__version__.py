"""Version information for WSI Align and Analyse."""

__version__ = "0.2.10-alpha"
__author__ = "Pavlov S., Burlaka B."
__license__ = "AGPL"
__year__ = "2025"
__description__ = (
    "WSI Align and Analyse - A tool for aligning and analyzing whole slide images (WSI) "
    "with QuPath integration for importing WSI images and exporting features."
)


def get_display_version():
    """Get version string for display, showing 'master (dev)' in dev mode."""
    try:
        from PyQt6.QtCore import QSettings
        settings = QSettings()
        settings.setOrganizationName("WSIAlignAndAnalyse")
        settings.setApplicationName("AppSettings")
        
        dev_mode = settings.value("dev_mode", False, type=bool)
        
        if dev_mode:
            return "master (dev)"
        else:
            return __version__
    except Exception:
        # If settings can't be read, return regular version
        return __version__
