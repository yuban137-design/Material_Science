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

        # Exercise all map modes (including white-background GB / TB mode) cleanly without errors
        for mode_key, _label in MAP_MODES:
            win.set_map_mode(mode_key)
            _pump(3)

        # Verify pure white-background GB / TB mode with HAGB + CSL Σ3 overlays
        win.set_map_mode("GB")
        win.set_overlay_enabled("LAGB", False)
        win.set_overlay_enabled("HAGB", True)
        win.set_overlay_enabled("CSL3", True)
        _pump(4)
        gb_rgb, gb_meta = win.map_canvas._build_display_layer()
        assert int(gb_rgb.min()) == 255 and int(gb_rgb.max()) == 255
        assert gb_meta["dark_bg"] is False
        assert gb_meta["legend_items"] and any("Σ3" in lbl for _c, lbl in gb_meta["legend_items"])
        gb_out = tmp_path / "export_gb_tb.png"
        win.map_canvas.export_figure(str(gb_out), dpi=180)
        assert gb_out.exists() and gb_out.stat().st_size > 5_000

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


def test_plots_panel_series_toggles_and_clipboard(qapp, tmp_path: Path):
    """Verify individual curve/series visibility toggles (incl. all-hidden) and PNG/TSV clipboard copy."""
    shot_env = os.environ.get("OPENCRYSTAL_SCREENSHOT_DIR", "").strip()
    shot_dir = Path(shot_env) if shot_env else tmp_path
    clipboard = QApplication.clipboard()

    win = MainWindow(theme_mode="dark")
    try:
        win.resize(1520, 920)
        win.show()
        win.load_ctf_sync(DEMO_CTF)
        _pump(8)

        panel = win.plots_panel

        # --- 1. Statistics Tab: overview toggles + auto-scale + screenshot + clipboard ---
        panel.tabs.setCurrentIndex(0)
        panel.set_stats_submode("overview")
        _pump(6)
        assert len(panel.stats_fig.axes) == 2
        ymax_with_corr = panel.stats_fig.axes[1].get_ylim()[1]

        # Hide Correlated (相邻点): Uncorrelated + Mackenzie should auto-scale cleanly
        panel.set_series_visible("misori_corr", False)
        assert panel.is_series_visible("misori_corr") is False
        _pump(6)
        ymax_no_corr = panel.stats_fig.axes[1].get_ylim()[1]
        assert ymax_no_corr < ymax_with_corr * 0.6, (
            f"Expected misorientation y-axis to auto-scale down without Σ3 spike: {ymax_no_corr} vs {ymax_with_corr}"
        )

        # Capture full-window screenshot of Statistics tab with 相邻点 unchecked + toggle bar + copy button
        win.set_map_mode("IPF-Z")
        win.set_bc_blend(0.35)
        _grab_window(win, shot_dir / "gui_stats_toggles_copy.png")

        # Clipboard PNG copy of Statistics chart
        assert panel.copy_stats_image(dpi=240) is True
        img_stats = clipboard.image()
        assert not img_stats.isNull()
        assert img_stats.width() > 400 and img_stats.height() > 400

        # Clipboard TSV copy of Statistics (overview)
        assert panel.copy_stats_data_tsv() is True
        tsv_overview = clipboard.text()
        assert "\t" in tsv_overview
        assert len(tsv_overview.strip().splitlines()) >= 10

        # Edge case: uncheck ALL overview series -> zero crash
        for k in ("misori_corr", "misori_uncorr", "misori_mackenzie", "ecd_mean", "ecd_aw"):
            panel.set_series_visible(k, False)
            assert panel.is_series_visible(k) is False
        _pump(4)
        for k in ("misori_corr", "misori_uncorr", "misori_mackenzie", "ecd_mean", "ecd_aw"):
            panel.set_series_visible(k, True)

        # --- 2. Statistics Tab: boundaries toggles (incl. all hidden) + TSV ---
        panel.set_stats_submode("boundaries")
        _pump(4)
        assert panel.copy_stats_data_tsv() is True
        tsv_bdy = clipboard.text()
        assert "\t" in tsv_bdy and "HAGB" in tsv_bdy

        bdy_keys = ("gb_lagb", "gb_hagb", "gb_phase", "csl_3", "csl_5", "csl_7", "csl_9", "csl_11", "csl_27")
        for k in bdy_keys:
            panel.set_series_visible(k, False)
            assert panel.is_series_visible(k) is False
        _pump(4)
        for k in bdy_keys:
            panel.set_series_visible(k, True)

        # --- 3. Statistics Tab: scalar toggles (incl. all hidden) + TSV ---
        panel.set_stats_submode("scalar")
        _pump(4)
        assert panel.copy_stats_data_tsv() is True
        tsv_scalar = clipboard.text()
        assert "\t" in tsv_scalar and len(tsv_scalar.strip().splitlines()) >= 5

        for k in ("scalar_mean", "scalar_median", "scalar_p90"):
            panel.set_series_visible(k, False)
            assert panel.is_series_visible(k) is False
        _pump(4)
        for k in ("scalar_mean", "scalar_median", "scalar_p90"):
            panel.set_series_visible(k, True)

        # --- 4. Texture Tab: toggles across PF/IPF/ODF + compact PNG clipboard & file export ---
        for sub in ("pf", "ipf", "odf"):
            win.compute_texture_sync(submode=sub)
            _pump(6)
            assert panel.copy_texture_image(dpi=240) is True
            img_tex = clipboard.image()
            assert not img_tex.isNull()
            assert img_tex.width() > 400 and img_tex.height() > 400
            # Compact default layout: landscape aspect ratio without excessive vertical whitespace
            assert img_tex.width() / img_tex.height() >= 1.30, (
                f"{sub} export should be compact landscape, got {img_tex.width()}x{img_tex.height()}"
            )

            out_tex = tmp_path / f"texture_{sub}_compact.png"
            assert panel.export_texture_image(str(out_tex), dpi=240) is True
            assert out_tex.exists() and out_tex.stat().st_size > 5_000

            panel.set_series_visible("tex_contour_lines", False)
            panel.set_series_visible("tex_guides", False)
            _pump(3)
            panel.set_series_visible("tex_contour_lines", True)
            panel.set_series_visible("tex_guides", True)
            _pump(3)

        # --- 5. Line Profile Tab: toggles (incl. BC off & all hidden) + screenshot + PNG/TSV clipboard ---
        win.set_map_mode("Schmid")
        win.set_bc_blend(0.25)
        win.draw_line_profile(25.0, 35.0, 195.0, 125.0)
        _pump(6)
        assert len(panel.line_fig.axes) == 2  # primary + twinx BC

        # Uncheck 带衬度 BC -> twinx BC axis removed cleanly
        panel.set_series_visible("line_bc", False)
        assert panel.is_series_visible("line_bc") is False
        _pump(6)
        assert len(panel.line_fig.axes) == 1, "Unchecking line_bc must hide secondary BC axes"

        # Capture full-window screenshot of Line Profile with 带衬度 BC unchecked
        _grab_window(win, shot_dir / "gui_line_toggles_copy.png")

        # Clipboard PNG copy of Line Profile
        assert panel.copy_line_image(dpi=240) is True
        img_line = clipboard.image()
        assert not img_line.isNull()
        assert img_line.width() > 400 and img_line.height() > 400

        # Clipboard TSV copy of Line Profile
        assert panel.copy_line_data_tsv() is True
        tsv_line = clipboard.text()
        line_rows = tsv_line.strip().splitlines()
        assert len(line_rows) >= 50
        assert "\t" in line_rows[0] and "\t" in line_rows[1]

        # Edge cases: BC-only and ALL unchecked -> zero crash
        panel.set_series_visible("line_p2p", False)
        panel.set_series_visible("line_p2o", False)
        panel.set_series_visible("line_sigma3", False)
        panel.set_series_visible("line_bc", True)
        _pump(4)
        panel.set_series_visible("line_bc", False)
        _pump(4)
        for k in ("line_p2p", "line_p2o", "line_bc", "line_sigma3"):
            panel.set_series_visible(k, True)

        # --- 6. Grain Table Tab: TSV clipboard copy respecting sort order ---
        panel.tabs.setCurrentIndex(3)
        _pump(4)
        assert panel.copy_grain_table_tsv() is True
        tsv_grains = clipboard.text()
        grain_rows = tsv_grains.strip().splitlines()
        assert len(grain_rows) == win._grain_result.n_grains + 1
        assert "\t" in grain_rows[0] and "\t" in grain_rows[1]
    finally:
        win.close()
        _pump(4)


def test_movable_hud_elements_drag_export_and_reset(qapp, tmp_path: Path):
    """Verify dragging, hit-testing, clamping, z-order, export, and reset for all 5 movable HUDs."""
    from types import SimpleNamespace
    from matplotlib.collections import LineCollection
    from matplotlib.patches import FancyBboxPatch

    shot_env = os.environ.get("OPENCRYSTAL_SCREENSHOT_DIR", "").strip()
    shot_dir = Path(shot_env) if shot_env else tmp_path

    def _hud_center_display(mc, name: str) -> tuple[float, float]:
        assert name in mc._hud_rects, f"HUD '{name}' not in _hud_rects: {list(mc._hud_rects.keys())}"
        rx, ry, rw, rh = mc._hud_rects[name]
        if name == "colorbar":
            tr = mc.figure.transFigure
        else:
            tr = mc._ax.transAxes
        p0 = tr.transform((rx, ry))
        p1 = tr.transform((rx + rw, ry + rh))
        return float(0.5 * (p0[0] + p1[0])), float(0.5 * (p0[1] + p1[1]))

    def _drag_hud(mc, name: str, dx_px: float, dy_px: float) -> None:
        # Force draw so Matplotlib window_extent / transforms are up to date
        mc.canvas.draw()
        _pump(4)
        cx, cy = _hud_center_display(mc, name)
        assert mc.hud_hit_test(cx, cy) == name, f"Expected hud_hit_test({cx:.1f}, {cy:.1f}) == {name}"
        ev_down = SimpleNamespace(button=1, x=cx, y=cy, inaxes=mc._ax, xdata=50.0, ydata=50.0)
        ev_move = SimpleNamespace(button=1, x=cx + dx_px, y=cy + dy_px, inaxes=mc._ax, xdata=60.0, ydata=60.0)
        ev_up = SimpleNamespace(button=1, x=cx + dx_px, y=cy + dy_px, inaxes=mc._ax, xdata=60.0, ydata=60.0)
        mc._on_press(ev_down)
        assert mc._dragging_hud == name
        mc._on_motion(ev_move)
        mc._on_release(ev_up)
        assert mc._dragging_hud is None
        _pump(6)

    win = MainWindow(theme_mode="dark")
    try:
        win.resize(1520, 920)
        win.show()
        win.load_ctf_sync(DEMO_CTF)
        _pump(10)

        mc = win.map_canvas

        # --- 1. IPF-Z: drag scalebar, triad, and ipf_key via simulated mouse events ---
        win.set_map_mode("IPF-Z")
        win.set_bc_blend(0.35)
        win.set_overlay_enabled("HAGB", True)
        win.set_overlay_enabled("CSL3", True)
        mc.canvas.draw()
        _pump(6)

        orig_crosshair = mc._crosshair_rc
        _drag_hud(mc, "scalebar", -140.0, 90.0)
        _drag_hud(mc, "triad", 80.0, 120.0)
        _drag_hud(mc, "ipf_key", -160.0, -90.0)
        # Dragging HUDs must NOT trigger point inspect / alter crosshair
        assert mc._crosshair_rc == orig_crosshair

        for hud in ("scalebar", "triad", "ipf_key"):
            pos = mc.get_hud_position(hud)
            assert pos is not None
            assert 0.0 <= pos[0] <= 1.0 and 0.0 <= pos[1] <= 1.0

        # Verify z-order still strictly holds after dragging ipf_key/scalebar/triad over CSL Σ3 lines!
        assert mc._key_ax is not None and mc._key_ax.get_zorder() >= 30
        max_lc_z = max(float(c.get_zorder()) for c in mc._ax.collections if isinstance(c, LineCollection))
        hud_pills = [p for p in mc._ax.patches if isinstance(p, FancyBboxPatch)]
        assert len(hud_pills) >= 2
        assert min(float(p.get_zorder()) for p in hud_pills) > max_lc_z
        assert mc._key_ax.get_zorder() > max(float(p.get_zorder()) for p in hud_pills)

        # Capture screenshot 1: IPF-Z with moved scalebar/triad/ipf_key + Statistics toggles & copy button
        win.plots_panel.tabs.setCurrentIndex(0)
        _grab_window(win, shot_dir / "gui_moved_hud_ipfz.png")

        # Export preserves moved HUD positions & does not corrupt live hitboxes
        saved_rects = dict(mc._hud_rects)
        exp_ipf = tmp_path / "export_moved_ipf.png"
        mc.export_figure(str(exp_ipf), dpi=150)
        assert exp_ipf.exists() and exp_ipf.stat().st_size > 15_000
        assert mc._hud_rects == saved_rects

        # --- 2. Rex: drag discrete legend pill via mouse ---
        win.set_map_mode("Rex")
        mc.canvas.draw()
        _pump(6)
        _drag_hud(mc, "legend", -150.0, -100.0)
        leg_pos = mc.get_hud_position("legend")
        assert leg_pos is not None and 0.0 <= leg_pos[0] <= 1.0 and 0.0 <= leg_pos[1] <= 1.0
        rex_pills = [p for p in mc._ax.patches if isinstance(p, FancyBboxPatch)]
        assert len(rex_pills) >= 3
        rex_lc_max = max(float(c.get_zorder()) for c in mc._ax.collections if isinstance(c, LineCollection))
        assert min(float(p.get_zorder()) for p in rex_pills) > rex_lc_max

        # --- 3. KAM: drag horizontal colorbar onto the map (and drag a second time!) ---
        win.set_map_mode("KAM")
        win.set_bc_blend(0.20)
        mc.canvas.draw()
        _pump(6)
        _drag_hud(mc, "colorbar", 0.0, 260.0)
        cb_pos1 = mc.get_hud_position("colorbar")
        assert cb_pos1 is not None and cb_pos1[1] > 0.13, f"Expected colorbar over map, got {cb_pos1}"
        # Drag the over-map colorbar a second time cleanly
        _drag_hud(mc, "colorbar", 25.0, -40.0)
        cb_pos2 = mc.get_hud_position("colorbar")
        assert cb_pos2 is not None and cb_pos2 != cb_pos1
        assert mc._cax is not None and mc._cax.get_zorder() > mc._ax.get_zorder()

        # Capture screenshot 2: KAM with floating over-map colorbar + moved scalebar/triad
        _grab_window(win, shot_dir / "gui_moved_hud_kam_colorbar.png")

        # Export scalar map with moved over-map colorbar
        exp_kam = tmp_path / "export_moved_kam.png"
        mc.export_figure(str(exp_kam), dpi=150)
        assert exp_kam.exists() and exp_kam.stat().st_size > 15_000

        # --- 4. Out-of-bounds clamping via set_hud_position ---
        for name in ("scalebar", "triad", "ipf_key", "legend", "colorbar"):
            mc.set_hud_position(name, -5.0, -5.0)
            p_lo = mc.get_hud_position(name)
            assert p_lo is not None and 0.0 <= p_lo[0] <= 1.0 and 0.0 <= p_lo[1] <= 1.0
            mc.set_hud_position(name, 5.0, 5.0)
            p_hi = mc.get_hud_position(name)
            assert p_hi is not None and 0.0 <= p_hi[0] <= 1.0 and 0.0 <= p_hi[1] <= 1.0

        # --- 5. reset_hud_positions restores all 5 HUD elements to None ---
        mc.reset_hud_positions()
        _pump(4)
        for name in ("scalebar", "triad", "ipf_key", "legend", "colorbar"):
            assert mc.get_hud_position(name) is None
    finally:
        win.close()
        _pump(4)


def test_hud_smooth_drag_scale_alpha_and_popover(qapp, tmp_path: Path):
    """Verify zero-redraw native Qt HUD dragging, scaling, bg_alpha, Shift+scroll, popover, export & reset."""
    from types import SimpleNamespace

    shot_env = os.environ.get("OPENCRYSTAL_SCREENSHOT_DIR", "").strip()
    shot_dir = Path(shot_env) if shot_env else tmp_path

    def _hud_center_display(mc, name: str) -> tuple[float, float]:
        rx, ry, rw, rh = mc._hud_rects[name]
        tr = mc.figure.transFigure if name == "colorbar" else mc._ax.transAxes
        p0 = tr.transform((rx, ry))
        p1 = tr.transform((rx + rw, ry + rh))
        return float(0.5 * (p0[0] + p1[0])), float(0.5 * (p0[1] + p1[1]))

    win = MainWindow(theme_mode="dark")
    try:
        win.resize(1520, 920)
        win.show()
        win.load_ctf_sync(DEMO_CTF)
        _pump(10)

        mc = win.map_canvas

        # --- 1. Zero-redraw spy test during multi-step drag across ipf_key, scalebar, triad, colorbar ---
        render_calls = 0
        draw_idle_calls = 0
        orig_render_into = mc._render_into_figure
        orig_draw_idle = mc.canvas.draw_idle

        def _spy_render(*args, **kwargs):
            nonlocal render_calls
            render_calls += 1
            return orig_render_into(*args, **kwargs)

        def _spy_draw_idle(*args, **kwargs):
            nonlocal draw_idle_calls
            draw_idle_calls += 1
            return orig_draw_idle(*args, **kwargs)

        mc._render_into_figure = _spy_render
        mc.canvas.draw_idle = _spy_draw_idle

        def _assert_zero_redraw_drag(name: str, dx_total: float, dy_total: float) -> None:
            nonlocal render_calls, draw_idle_calls
            mc.canvas.draw()
            _pump(4)
            cx, cy = _hud_center_display(mc, name)
            assert mc.hud_hit_test(cx, cy) == name

            render_calls = 0
            draw_idle_calls = 0
            mc._on_press(SimpleNamespace(button=1, x=cx, y=cy, inaxes=mc._ax, xdata=50.0, ydata=50.0))
            assert mc._dragging_hud == name
            assert mc._drag_overlay.isVisible() is True
            overlay_rects = [mc._drag_overlay._rect]

            for step in range(1, 6):
                frac = step / 5.0
                mc._on_motion(
                    SimpleNamespace(
                        button=1,
                        x=cx + dx_total * frac,
                        y=cy + dy_total * frac,
                        inaxes=mc._ax,
                        xdata=50.0,
                        ydata=50.0,
                    )
                )
                overlay_rects.append(mc._drag_overlay._rect)

            # ZERO full figure redraws or draw_idle calls during motion!
            assert render_calls == 0, f"Expected 0 _render_into_figure calls during {name} motion, got {render_calls}"
            assert draw_idle_calls == 0, f"Expected 0 draw_idle calls during {name} motion, got {draw_idle_calls}"
            assert overlay_rects[-1] != overlay_rects[0], f"Overlay rect did not move during {name} drag"

            # Exactly 1 render commit on release, and overlay hides
            mc._on_release(
                SimpleNamespace(button=1, x=cx + dx_total, y=cy + dy_total, inaxes=mc._ax, xdata=50.0, ydata=50.0)
            )
            assert mc._dragging_hud is None
            assert mc._drag_overlay.isVisible() is False
            assert render_calls == 1, f"Expected exactly 1 render commit on {name} release, got {render_calls}"
            _pump(4)

        win.set_map_mode("IPF-Z")
        _pump(6)
        _assert_zero_redraw_drag("ipf_key", -120.0, -70.0)
        _assert_zero_redraw_drag("scalebar", -100.0, 60.0)
        _assert_zero_redraw_drag("triad", 70.0, 80.0)

        win.set_map_mode("KAM")
        _pump(6)
        _assert_zero_redraw_drag("colorbar", 30.0, 200.0)

        # Restore spied methods cleanly
        mc._render_into_figure = orig_render_into
        mc.canvas.draw_idle = orig_draw_idle

        # --- 2. Scale [0.5, 2.0] and bg_alpha [0.0, 1.0] clamping across all 5 HUDs ---
        for hud in ("scalebar", "triad", "ipf_key", "legend", "colorbar"):
            mc.set_hud_scale(hud, 0.1)
            assert mc.get_hud_scale(hud) == pytest.approx(0.5)
            mc.set_hud_scale(hud, 5.0)
            assert mc.get_hud_scale(hud) == pytest.approx(2.0)
            mc.set_hud_scale(hud, 1.0)

            mc.set_hud_bg_alpha(hud, -0.5)
            assert mc.get_hud_bg_alpha(hud) == pytest.approx(0.0)
            mc.set_hud_bg_alpha(hud, 1.8)
            assert mc.get_hud_bg_alpha(hud) == pytest.approx(1.0)

        # --- 3. Transparent bg_alpha=0.0 on colorbar (no backing pill) and ipf_key (spines hidden) ---
        win.set_map_mode("KAM")
        mc.set_hud_position("colorbar", 0.22, 0.45)
        mc.set_hud_bg_alpha("colorbar", 0.0)
        _pump(6)
        assert getattr(mc, "_cbar_bg_patch", None) is None

        win.set_map_mode("IPF-Z")
        mc.set_hud_bg_alpha("ipf_key", 0.0)
        _pump(6)
        assert mc._key_ax is not None
        assert all(not sp.get_visible() for sp in mc._key_ax.spines.values())
        assert mc._key_ax.get_facecolor()[3] == pytest.approx(0.0, abs=1e-3)

        # --- 4. Shift + Mouse Wheel quick hover resize (without zooming map) ---
        mc.canvas.draw()
        _pump(4)
        xlim_before = mc._ax.get_xlim()
        scale_before = mc.get_hud_scale("ipf_key")
        ix, iy = _hud_center_display(mc, "ipf_key")
        mc._on_scroll(
            SimpleNamespace(button="up", key="shift", x=ix, y=iy, inaxes=mc._ax, xdata=50.0, ydata=50.0)
        )
        _pump(4)
        assert mc.get_hud_scale("ipf_key") > scale_before * 1.05
        assert mc._ax.get_xlim() == xlim_before, "Shift+scroll over HUD must not zoom map"

        # --- 5. Popover controls (`标注样式`) ---
        idx_cb = mc.combo_hud_target.findData("colorbar")
        assert idx_cb >= 0
        mc.combo_hud_target.setCurrentIndex(idx_cb)
        mc.slider_hud_scale.setValue(75)
        mc.slider_hud_alpha.setValue(60)
        time.sleep(0.06)
        _pump(8)
        assert mc.get_hud_scale("colorbar") == pytest.approx(0.75, abs=0.02)
        assert mc.get_hud_bg_alpha("colorbar") == pytest.approx(0.60, abs=0.02)

        # --- 6. Capture Screenshot 1: Light theme IPF-Z with enlarged transparent IPF key + semi-transparent scalebar/triad ---
        mc.reset_hud_all()
        win.set_theme("light")
        win.set_map_mode("IPF-Z")
        win.set_bc_blend(0.35)
        win.set_overlay_enabled("HAGB", True)
        win.set_overlay_enabled("CSL3", True)
        mc.set_hud_scale("ipf_key", 1.25)
        mc.set_hud_bg_alpha("ipf_key", 0.0)
        mc.set_hud_position("ipf_key", 0.65, 0.62)
        mc.set_hud_scale("scalebar", 1.30)
        mc.set_hud_bg_alpha("scalebar", 0.45)
        mc.set_hud_position("scalebar", 0.56, 0.06)
        mc.set_hud_scale("triad", 1.30)
        mc.set_hud_bg_alpha("triad", 0.45)
        mc.set_hud_position("triad", 0.04, 0.06)
        win.plots_panel.tabs.setCurrentIndex(0)
        win.plots_panel.set_stats_submode("overview")
        _grab_window(win, shot_dir / "gui_hud_style_light_ipfz.png")

        # Export preserves custom HUD scale/alpha/position
        exp_light = tmp_path / "export_hud_style_light.png"
        mc.export_figure(str(exp_light), dpi=150)
        assert exp_light.exists() and exp_light.stat().st_size > 15_000

        # --- 7. Capture Screenshot 2: Dark theme KAM with shrunk floating colorbar (0.65, alpha=0.60) ---
        mc.reset_hud_all()
        win.set_theme("dark")
        win.set_map_mode("KAM")
        win.set_bc_blend(0.20)
        mc.set_hud_scale("colorbar", 0.65)
        mc.set_hud_bg_alpha("colorbar", 0.60)
        mc.set_hud_position("colorbar", 0.54, 0.80)
        mc.set_hud_scale("scalebar", 1.15)
        mc.set_hud_bg_alpha("scalebar", 0.65)
        mc.set_hud_scale("triad", 1.15)
        mc.set_hud_bg_alpha("triad", 0.65)
        _grab_window(win, shot_dir / "gui_hud_style_dark_kam.png")

        # --- 8. reset_hud_all restores positions, scales, and bg_alphas to defaults ---
        mc.reset_hud_all()
        _pump(4)
        for hud in ("scalebar", "triad", "ipf_key", "legend", "colorbar"):
            assert mc.get_hud_position(hud) is None
            assert mc.get_hud_scale(hud) == pytest.approx(1.0)
            assert mc.get_hud_bg_alpha(hud) > 0.70
    finally:
        win.close()
        _pump(4)
