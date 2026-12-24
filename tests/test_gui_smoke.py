"""Headless PySide6 GUI smoke tests and full-window visual capture for OpenCrystal."""

from __future__ import annotations

import os
from pathlib import Path
import plistlib
import shutil
import stat
import subprocess
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

# Must import opencrystal.gui BEFORE creating QApplication (handles macOS UF_HIDDEN plugins & mplconfig)
import opencrystal.gui  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QFileOpenEvent, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import main as app_main  # noqa: E402
from opencrystal.gui.dialogs import (  # noqa: E402
    CleanUpDialog,
    ExportFigureDialog,
    OrientationRotateDialog,
    SampleGeneratorDialog,
)
from opencrystal.gui.main_window import MainWindow  # noqa: E402
from opencrystal.gui.map_canvas import MAP_MODES  # noqa: E402
from opencrystal.gui.theme import configure_fonts  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_CTF = REPO_ROOT / "sample_data" / "demo_fcc_hea_twins.ctf"
APP_BUNDLE = REPO_ROOT / "OpenCrystal.app"


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = app_main.OpenCrystalApplication([], sync_file_open=True)
    configure_fonts(app)
    yield app


def _pump(n: int = 8) -> None:
    for _ in range(n):
        QCoreApplication.processEvents()


def _grab_window(win: MainWindow, out_path: Path) -> Path:
    _pump(12)
    win.repaint()
    _pump(6)
    pix = win.grab()
    assert not pix.isNull(), f"Failed to grab pixmap for {out_path.name}"
    assert pix.width() >= 1400 and pix.height() >= 880
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = pix.save(str(out_path), "PNG")
    assert ok and out_path.exists() and out_path.stat().st_size > 20_000
    return out_path


def test_main_window_full_workflow_and_screenshots(qapp, tmp_path: Path):
    assert DEMO_CTF.exists(), f"Demo dataset not found at {DEMO_CTF}"

    shot_env = os.environ.get("OPENCRYSTAL_SCREENSHOT_DIR", "").strip()
    shot_dir = Path(shot_env) if shot_env else tmp_path

    win = MainWindow(theme_mode="dark")
    try:
        win.resize(1520, 920)
        win.show()
        _pump(10)

        # Load demo_fcc_hea_twins.ctf synchronously
        win.load_ctf_sync(DEMO_CTF)
        _pump(10)

        assert win._dataset is not None
        assert win._grain_result is not None and win._grain_result.n_grains >= 20
        assert win._boundary_result is not None
        assert win._kam_map is not None
        assert win._gnd_map is not None
        assert win._rex_result is not None
        assert win._schmid_result is not None

        # View 1: IPF-Z + BC blend (35%) + HAGB/LAGB + CSL Sigma-3 + 3D Unit Cell + Statistics tab
        win.set_map_mode("IPF-Z")
        win.set_bc_blend(0.35)
        win.set_overlay_enabled("HAGB", True)
        win.set_overlay_enabled("LAGB", True)
        win.set_overlay_enabled("CSL3", True)
        win.plots_panel.tabs.setCurrentIndex(0)  # Statistics tab
        _grab_window(win, shot_dir / "gui_view1_ipfz_stats.png")

        # Exercise all 14 map modes cleanly without errors
        for mode_key, _label in MAP_MODES:
            win.set_map_mode(mode_key)
            _pump(3)

        # View 2: KAM map + Texture tab (PF {100}/{110}/{111})
        win.set_map_mode("KAM")
        win.set_bc_blend(0.20)
        win.set_overlay_enabled("HAGB", True)
        win.set_overlay_enabled("LAGB", False)
        win.set_overlay_enabled("CSL3", True)
        tex_bundle = win.compute_texture_sync(submode="pf")
        assert tex_bundle is not None
        assert len(tex_bundle["pf"]) == 3
        assert len(tex_bundle["ipf"]) == 3
        assert len(tex_bundle["odf"]["sections"]) == 3
        _grab_window(win, shot_dir / "gui_view2_kam_pf_texture.png")

        # View 3: Recrystallization map + Texture tab (ODF sections)
        win.set_map_mode("Rex")
        win.set_bc_blend(0.20)
        win.plots_panel.set_texture_submode("odf")
        win.plots_panel.tabs.setCurrentIndex(1)
        _grab_window(win, shot_dir / "gui_view3_rex_odf.png")

        # Also exercise IPF texture submode
        win.plots_panel.set_texture_submode("ipf")
        _pump(4)

        # View 4: Schmid factor map + Line Profile crossing Sigma-3 twin & grain boundaries
        win.set_map_mode("Schmid")
        win.set_bc_blend(0.20)
        win.set_overlay_enabled("HAGB", True)
        win.set_overlay_enabled("CSL3", True)

        # Pick a horizontal line across the row with the most Sigma-3 twin crossings
        br = win._boundary_result
        s3_per_row = np.sum(br.v_csl == 3, axis=1)
        best_row = int(np.argmax(s3_per_row))
        if s3_per_row[best_row] > 0:
            y_line = float(best_row)
            prof = win.draw_line_profile(15.0, y_line, float(win._dataset.nx - 16), y_line)
        else:
            prof = win.draw_line_profile(20.0, 35.0, 195.0, 125.0)
        assert prof is not None
        assert float(np.nanmax(prof["p2p_deg"])) > 55.0, "Line profile should cross a Sigma-3 twin (~60 deg)"
        _grab_window(win, shot_dir / "gui_view4_schmid_lineprofile.png")

        # View 5: Light theme + GND map + Grain Table tab (select largest grain, clear line overlay)
        win.map_canvas.clear_annotations() if hasattr(win.map_canvas, "clear_annotations") else None
        if hasattr(win.map_canvas, "clear_markers"):
            win.map_canvas.clear_markers()
        win.set_theme("light")
        win.set_map_mode("GND")
        win.set_bc_blend(0.15)
        win.plots_panel.tabs.setCurrentIndex(3)  # Grain Table
        largest_gid = int(win._grain_result.grain_ids[int(np.argmax(win._grain_result.grain_area_px))])
        win._on_grain_selected(largest_gid)
        _grab_window(win, shot_dir / "gui_view5_light_gnd_grains.png")

        # Restore dark theme & test publication export_figure()
        win.set_theme("dark")
        win.set_map_mode("IPF-Z")
        export_png = tmp_path / "pub_export.png"
        win.map_canvas.export_figure(export_png, dpi=150)
        assert export_png.exists() and export_png.stat().st_size > 10_000

        # Test Undo / Redo with orientation rotation
        orig_e1 = win._dataset.euler1.copy()
        from opencrystal.core.cleanup import rotate_orientations

        rotated = rotate_orientations(win._dataset, axis="Z", angle_deg=90.0)
        win.load_dataset_sync(rotated, push_undo=True)
        assert win.act_undo.isEnabled()
        assert not np.allclose(win._dataset.euler1[win._dataset.indexed_mask], orig_e1[win._dataset.indexed_mask])
        win.undo()
        assert win.wait_for_workers(15000)
        np.testing.assert_allclose(win._dataset.euler1, orig_e1, atol=1e-4)
        assert win.act_redo.isEnabled()
        win.redo()
        assert win.wait_for_workers(15000)
    finally:
        win.close()
        _pump(4)


def test_dialogs_instantiation_and_cleanup_preview(qapp):
    from opencrystal.core.ctf_io import read_ctf

    ds = read_ctf(DEMO_CTF)

    dlg_clean = CleanUpDialog(ds)
    dlg_clean._run_preview()
    assert dlg_clean.cleaned_dataset is not None
    assert dlg_clean.cleaned_dataset.indexing_rate > ds.indexing_rate
    dlg_clean.close()

    dlg_exp = ExportFigureDialog(default_dir=str(REPO_ROOT), default_name="test.png", default_title="Test")
    opts = dlg_exp.get_options()
    assert opts["dpi"] in (150, 300, 600)
    dlg_exp.close()

    dlg_gen = SampleGeneratorDialog()
    params = dlg_gen.get_params()
    assert params["kind"] in ("fcc_hea_twins", "dual_phase_steel", "textured_bcc_rolled")
    dlg_gen.close()

    dlg_rot = OrientationRotateDialog()
    axis, angle = dlg_rot.get_params()
    assert axis in ("X", "Y", "Z")
    assert isinstance(angle, float)
    dlg_rot.close()


def test_macos_app_bundle_plist_icon_and_launcher(tmp_path: Path):
    """Validate OpenCrystal.app bundle structure, Info.plist, icon integrity, and launcher."""
    if sys.platform != "darwin":
        pytest.skip("macOS .app bundle test only applies on Darwin")

    plist_path = APP_BUNDLE / "Contents" / "Info.plist"
    launcher_path = APP_BUNDLE / "Contents" / "MacOS" / "OpenCrystal"
    icns_path = APP_BUNDLE / "Contents" / "Resources" / "AppIcon.icns"
    icon_png = APP_BUNDLE / "Contents" / "Resources" / "AppIcon.png"
    gui_icon_png = REPO_ROOT / "opencrystal" / "gui" / "app_icon.png"

    assert APP_BUNDLE.is_dir()
    assert plist_path.is_file()
    assert launcher_path.is_file()
    assert icns_path.is_file()
    assert icon_png.is_file()
    assert gui_icon_png.is_file()

    # Executable permission on launcher
    mode = launcher_path.stat().st_mode
    assert bool(mode & stat.S_IXUSR), "OpenCrystal launcher must be executable"

    # Validate XML plist with Apple plutil -lint
    lint = subprocess.run(
        ["plutil", "-lint", str(plist_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert lint.returncode == 0, f"plutil -lint failed: {lint.stdout} {lint.stderr}"

    # Verify required Info.plist keys and .ctf document association
    info = plistlib.loads(plist_path.read_bytes())
    assert info["CFBundleName"] == "OpenCrystal"
    assert info["CFBundleDisplayName"] == "OpenCrystal"
    assert info["CFBundleIdentifier"] == "org.opencrystal.ebsd"
    assert info["CFBundleVersion"] == "1.0.0"
    assert info["CFBundleShortVersionString"] == "1.0.0"
    assert info["CFBundlePackageType"] == "APPL"
    assert info["CFBundleExecutable"] == "OpenCrystal"
    assert info["CFBundleIconFile"] == "AppIcon"
    assert info["NSHighResolutionCapable"] is True
    assert info["LSMinimumSystemVersion"] == "12.0"

    doc_types = info.get("CFBundleDocumentTypes", [])
    assert len(doc_types) >= 1
    ctf_entry = next((d for d in doc_types if "ctf" in [e.lower() for e in d.get("CFBundleTypeExtensions", [])]), None)
    assert ctf_entry is not None
    assert ctf_entry["CFBundleTypeRole"] == "Editor"

    # Icon integrity: magic header + sips 1024x1024 icns + PNG loadability
    raw_icns = icns_path.read_bytes()
    assert raw_icns[:4] == b"icns"
    assert len(raw_icns) > 100_000
    sips = subprocess.run(
        ["sips", "-g", "format", "-g", "pixelWidth", "-g", "pixelHeight", str(icns_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sips.returncode == 0
    assert "format: icns" in sips.stdout
    assert "pixelWidth: 1024" in sips.stdout
    assert "pixelHeight: 1024" in sips.stdout

    # Launch --version directly via bundle executable
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    ver = subprocess.run(
        [str(launcher_path), "--version"],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert ver.returncode == 0, f"Bundle launcher --version failed: {ver.stderr}"
    assert "OpenCrystal" in ver.stdout
    assert ver.stderr.strip() == ""

    # Launch --version from a relocated copy (simulating /Applications or ~/Desktop move)
    relocated = tmp_path / "Relocated" / "OpenCrystal.app"
    shutil.copytree(APP_BUNDLE, relocated)
    reloc_launcher = relocated / "Contents" / "MacOS" / "OpenCrystal"
    ver_reloc = subprocess.run(
        [str(reloc_launcher), "--version"],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert ver_reloc.returncode == 0, f"Relocated launcher failed: {ver_reloc.stderr}"
    assert "OpenCrystal" in ver_reloc.stdout

    # Full headless GUI launch through OpenCrystal.app/Contents/MacOS/OpenCrystal
    proc = subprocess.Popen(
        [str(launcher_path), "--no-demo", "-psn_0_987654"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        time.sleep(2.5)
        assert proc.poll() is None, f"App exited prematurely ({proc.returncode}): {proc.stderr.read()}"
    finally:
        proc.terminate()
        try:
            _out, err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            _out, err = proc.communicate(timeout=5)
    assert err.strip() == "", f"Unexpected stderr during headless bundle launch: {err}"


def test_file_open_event_psn_args_and_app_icon(qapp, tmp_path: Path):
    """Verify QEvent.FileOpen pre/post-attach handling, -psn_* filtering, and app icon resolution."""
    # CLI arg parsing ignores macOS LaunchServices -psn_* flags
    ns = app_main.parse_args(["-psn_0_123456", "--no-demo", "--theme", "light"])
    assert ns.ctf_file is None
    assert ns.no_demo is True
    assert ns.theme == "light"

    # App icon loads cleanly
    icon = app_main.resolve_app_icon()
    assert icon is not None and not icon.isNull()
    pix = QPixmap(str(APP_BUNDLE / "Contents" / "Resources" / "AppIcon.png"))
    assert not pix.isNull() and pix.width() == 512 and pix.height() == 512

    # QFileOpenEvent pre-attach and post-attach handling
    assert isinstance(qapp, app_main.OpenCrystalApplication)
    qapp._main_window = None
    qapp._pending_files.clear()

    # 1) Pre-attach FileOpen event queues file and loads on attach_window
    ev_pre = QFileOpenEvent(str(DEMO_CTF))
    assert QCoreApplication.sendEvent(qapp, ev_pre) is True
    assert DEMO_CTF in qapp._pending_files

    win = MainWindow(theme_mode="dark")
    try:
        loaded = qapp.attach_window(win)
        assert loaded is True
        assert win._dataset is not None
        assert Path(win._dataset.file_path).resolve() == DEMO_CTF.resolve()

        # 2) Post-attach FileOpen event immediately loads dropped .ctf into active MainWindow
        from opencrystal.core.ctf_io import write_ctf
        from opencrystal.core.synthetic import generate_synthetic_ctf

        dropped_path = tmp_path / "dropped_scan.ctf"
        write_ctf(generate_synthetic_ctf("fcc_hea_twins", nx=30, ny=24, step_um=0.5, seed=7), dropped_path)

        ev_post = QFileOpenEvent(str(dropped_path))
        assert QCoreApplication.sendEvent(qapp, ev_post) is True
        assert win._dataset is not None
        assert Path(win._dataset.file_path).resolve() == dropped_path.resolve()
        assert win._dataset.nx == 30 and win._dataset.ny == 24
    finally:
        qapp._main_window = None
        qapp._pending_files.clear()
        win.close()
        _pump(4)


def test_overlay_and_hud_zorder_hierarchy(qapp, tmp_path: Path):
    """Regression test: boundaries/markers stay clipped below HUD pills, IPF key inset, and scalar colorbar."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import FancyBboxPatch

    shot_env = os.environ.get("OPENCRYSTAL_SCREENSHOT_DIR", "").strip()
    shot_dir = Path(shot_env) if shot_env else tmp_path

    win = MainWindow(theme_mode="dark")
    try:
        win.resize(1520, 920)
        win.show()
        win.load_ctf_sync(DEMO_CTF)
        _pump(8)

        # Enable ALL 9 boundary & CSL overlays simultaneously
        all_overlays = ("LAGB", "HAGB", "Phase", "CSL3", "CSL5", "CSL7", "CSL9", "CSL11", "CSL27")
        for key in all_overlays:
            win.set_overlay_enabled(key, True)

        # Select a grain near the top-right + crosshair + Line Profile crossing directly behind the IPF-Z card
        win.set_map_mode("IPF-Z")
        win.set_bc_blend(0.35)
        gr = win._grain_result
        assert gr is not None and gr.n_grains > 0
        # Pick grain whose centroid is closest to top-right corner (row ~ 20, col ~ 190)
        dists = np.hypot(gr.grain_centroid_yx[:, 0] - 20.0, gr.grain_centroid_yx[:, 1] - 190.0)
        tr_gid = int(gr.grain_ids[int(np.argmin(dists))])
        win._on_grain_selected(tr_gid)
        win.draw_line_profile(35.0, 125.0, 205.0, 18.0)
        win.plots_panel.tabs.setCurrentIndex(0)
        _pump(10)

        ax = win.map_canvas._ax
        key_ax = win.map_canvas._key_ax
        assert ax is not None
        assert key_ax is not None, "IPF-Z must render floating IPF key inset"
        assert key_ax.get_zorder() > ax.get_zorder()
        assert key_ax.get_zorder() >= 30

        # Every collection (boundaries, grain outline, scatter endpoints) must be clipped & below IPF key + HUD
        line_colls = [c for c in ax.collections if isinstance(c, LineCollection)]
        assert len(line_colls) >= 3, "Expected active LAGB/HAGB/CSL/grain LineCollections"
        data_zorders: list[float] = []
        for coll in ax.collections:
            assert coll.get_clip_on() is True
            assert coll.get_zorder() < key_ax.get_zorder()
            data_zorders.append(float(coll.get_zorder()))

        # Separate data-space lines (crosshair, line profile) from axes-space HUD lines (scalebar, triad)
        hud_zorders: list[float] = []
        for ln in ax.lines:
            if ln.get_transform() == ax.transAxes:
                hud_zorders.append(float(ln.get_zorder()))
            else:
                assert ln.get_clip_on() is True
                assert ln.get_zorder() < key_ax.get_zorder()
                data_zorders.append(float(ln.get_zorder()))

        for patch in ax.patches:
            if isinstance(patch, FancyBboxPatch) or patch.get_transform() == ax.transAxes:
                hud_zorders.append(float(patch.get_zorder()))
            else:
                assert patch.get_clip_on() is True
                assert patch.get_zorder() < key_ax.get_zorder()
                data_zorders.append(float(patch.get_zorder()))

        for txt in ax.texts:
            if txt.get_transform() == ax.transAxes:
                hud_zorders.append(float(txt.get_zorder()))
            else:
                assert txt.get_clip_on() is True
                assert txt.get_zorder() < key_ax.get_zorder()
                data_zorders.append(float(txt.get_zorder()))

        assert len(hud_zorders) >= 4, "Expected HUD pills (scalebar & triad)"
        assert min(hud_zorders) > max(data_zorders), (
            f"HUD zorders ({min(hud_zorders)}) must strictly exceed data overlay zorders ({max(data_zorders)})"
        )
        assert key_ax.get_zorder() > max(hud_zorders)

        # Capture visual stress-test screenshot (saved to artifact dir when OPENCRYSTAL_SCREENSHOT_DIR is set)
        _grab_window(win, shot_dir / "gui_zorder_stress_ipfz.png")

        # export_figure() must not clobber live _key_ax reference
        exp_path = tmp_path / "zorder_export.png"
        win.map_canvas.export_figure(exp_path, dpi=150)
        assert exp_path.exists()
        assert win.map_canvas._key_ax is key_ax

        # Discrete legend (Rex) HUD pill must also sit strictly above all boundary/marker overlays
        win.set_map_mode("Rex")
        _pump(6)
        rex_ax = win.map_canvas._ax
        assert rex_ax is not None
        rex_pills = [p for p in rex_ax.patches if isinstance(p, FancyBboxPatch)]
        assert len(rex_pills) >= 3, "Expected scalebar, triad, and Rex discrete legend pills"
        rex_data_max = max(float(c.get_zorder()) for c in rex_ax.collections)
        assert min(float(p.get_zorder()) for p in rex_pills) > rex_data_max

        # Scalar maps (KAM, GND, Schmid): colorbar cax strictly above ax & all LineCollections clipped
        for scalar_mode in ("KAM", "GND", "Schmid"):
            win.set_map_mode(scalar_mode)
            _pump(6)
            s_ax = win.map_canvas._ax
            cax = win.map_canvas._cax
            assert s_ax is not None and cax is not None, f"Missing ax/cax for {scalar_mode}"
            assert cax.get_zorder() > s_ax.get_zorder(), f"{scalar_mode} cax zorder must exceed ax zorder"
            s_lcs = [c for c in s_ax.collections if isinstance(c, LineCollection)]
            assert len(s_lcs) >= 2
            for lc in s_lcs:
                assert lc.get_clip_on() is True
                assert lc.get_zorder() < 20
    finally:
        win.close()
        _pump(4)
