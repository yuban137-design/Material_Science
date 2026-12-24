"""Entry point for the OpenCrystal desktop EBSD analysis application."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import traceback

# Ensure writable Matplotlib config cache and discoverable macOS Qt plugins before QApplication
from opencrystal.gui.theme import ensure_qt_plugins_visible, ensure_writable_mplconfig

ensure_writable_mplconfig()
ensure_qt_plugins_visible()

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFileOpenEvent, QIcon
from PySide6.QtWidgets import QApplication

from opencrystal import __app_name__, __version__
from opencrystal.gui.main_window import MainWindow
from opencrystal.gui.theme import configure_fonts


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DEMO_PATH = PROJECT_ROOT / "sample_data" / "demo_fcc_hea_twins.ctf"


def resolve_app_icon() -> QIcon | None:
    """Locate the bundled OpenCrystal PNG/ICNS icon for Dock and window titlebar."""
    candidates = [
        PROJECT_ROOT / "OpenCrystal.app" / "Contents" / "Resources" / "AppIcon.png",
        PROJECT_ROOT / "opencrystal" / "gui" / "app_icon.png",
        PROJECT_ROOT / "OpenCrystal.app" / "Contents" / "Resources" / "AppIcon.icns",
    ]
    for path in candidates:
        if path.is_file():
            icon = QIcon(str(path))
            if not icon.isNull():
                return icon
    return None


class OpenCrystalApplication(QApplication):
    """QApplication subclass handling macOS Finder QEvent.Type.FileOpen (.ctf drag/open)."""

    def __init__(self, argv: list[str], *, sync_file_open: bool = False) -> None:
        super().__init__(argv)
        self._main_window: MainWindow | None = None
        self._pending_files: list[Path] = []
        self._sync_file_open: bool = sync_file_open

    def attach_window(self, window: MainWindow) -> bool:
        """Attach MainWindow and immediately load any .ctf queued before window creation."""
        self._main_window = window
        loaded_any = False
        while self._pending_files:
            target = self._pending_files.pop(0)
            if target.exists():
                window.load_ctf(target, sync=self._sync_file_open)
                loaded_any = True
        return loaded_any

    def event(self, ev: QEvent) -> bool:
        if ev.type() == QEvent.Type.FileOpen and isinstance(ev, QFileOpenEvent):
            file_str = ev.file()
            if file_str:
                target = Path(file_str).expanduser()
                if target.is_file():
                    if self._main_window is not None:
                        self._main_window.load_ctf(target, sync=self._sync_file_open)
                        self._main_window.raise_()
                        self._main_window.activateWindow()
                    else:
                        self._pending_files.append(target)
                    return True
        return super().event(ev)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw = sys.argv[1:] if argv is None else list(argv)
    # Ignore macOS LaunchServices process serial number flags (e.g. -psn_0_12345)
    filtered = [arg for arg in raw if not arg.startswith("-psn_")]

    parser = argparse.ArgumentParser(
        prog="opencrystal",
        description="OpenCrystal — Desktop EBSD (.ctf) Microstructure Analysis Platform",
    )
    parser.add_argument(
        "ctf_file",
        nargs="?",
        default=None,
        help="Optional path to an AZtec .ctf file to open immediately on startup.",
    )
    parser.add_argument(
        "--no-demo",
        action="store_true",
        help="Start with an empty workspace instead of auto-loading the bundled demo .ctf.",
    )
    parser.add_argument(
        "--theme",
        choices=("dark", "light"),
        default="dark",
        help="Initial UI theme (default: dark).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{__app_name__} {__version__}",
    )
    return parser.parse_args(filtered)


def _report_fatal_startup_error(exc: BaseException) -> None:
    """Log crash traceback and show a native macOS alert when launched via OpenCrystal.app."""
    log_path = Path(os.environ.get("OPENCRYSTAL_LAUNCH_LOG", str(PROJECT_ROOT / ".opencrystal_launch.log")))
    tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(tb_text + "\n")
    except Exception:
        pass
    sys.stderr.write(tb_text)

    if (
        sys.platform == "darwin"
        and os.environ.get("OPENCRYSTAL_APP_BUNDLE")
        and not os.environ.get("QT_QPA_PLATFORM")
    ):
        summary = f"{type(exc).__name__}: {exc}\n\n详细日志已写入：\n{log_path}"
        escaped = summary.replace("\\", "\\\\").replace('"', '\\"')
        try:
            subprocess.run(
                [
                    "/usr/bin/osascript",
                    "-e",
                    f'display alert "OpenCrystal 启动失败" message "{escaped}" as critical',
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)

        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        qt_argv = [sys.argv[0]] + ([arg for arg in argv] if argv is not None else sys.argv[1:])
        app = OpenCrystalApplication(qt_argv)
        app.setApplicationName(__app_name__)
        app.setApplicationDisplayName(__app_name__)
        app.setApplicationVersion(__version__)
        configure_fonts(app)

        icon = resolve_app_icon()
        if icon is not None:
            app.setWindowIcon(icon)

        win = MainWindow(theme_mode=args.theme)
        if icon is not None:
            win.setWindowIcon(icon)
        win.show()

        opened_via_event = app.attach_window(win)

        if not opened_via_event:
            if args.ctf_file:
                target = Path(args.ctf_file).expanduser()
                if target.exists():
                    win.load_ctf(target, sync=False)
            elif not args.no_demo and DEFAULT_DEMO_PATH.exists():
                win.load_ctf(DEFAULT_DEMO_PATH, sync=False)

        return app.exec()
    except SystemExit:
        raise
    except BaseException as exc:
        _report_fatal_startup_error(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
