"""PySide6 desktop GUI components for OpenCrystal."""

from .theme import (
    ThemePalette,
    apply_theme,
    configure_fonts,
    ensure_qt_plugins_visible,
    ensure_writable_mplconfig,
    get_palette,
)

# Automatically ensure Matplotlib cache & macOS Qt plugins are accessible before QApplication starts
ensure_writable_mplconfig()
ensure_qt_plugins_visible()

__all__ = [
    "ThemePalette",
    "apply_theme",
    "configure_fonts",
    "ensure_qt_plugins_visible",
    "ensure_writable_mplconfig",
    "get_palette",
]
