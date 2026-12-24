#!/usr/bin/env python3
"""Build the native macOS OpenCrystal.app bundle and generate its high-DPI AppIcon.icns."""

from __future__ import annotations

import math
import os
from pathlib import Path
import plistlib
import shutil
import stat
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from opencrystal import __app_name__, __version__
from opencrystal.core.crystallography import render_ipf_key


APP_BUNDLE_PATH = PROJECT_ROOT / "OpenCrystal.app"
GUI_ICON_PNG = PROJECT_ROOT / "opencrystal" / "gui" / "app_icon.png"


def _rounded_rect_mask(size: int, margin: int, radius: int) -> Image.Image:
    """Create a smooth supersampled macOS squircle-like rounded-rectangle alpha mask."""
    ss = 2
    s = size * ss
    m = margin * ss
    r = radius * ss
    mask = Image.new("L", (s, s), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([m, m, s - m - 1, s - m - 1], radius=r, fill=255)
    return mask.resize((size, size), Image.Resampling.LANCZOS)


def render_app_icon(size: int = 1024) -> Image.Image:
    """Render a crisp, publication-grade macOS scientific app icon for OpenCrystal.

    Design elements:
    - macOS rounded-square container with subtle drop shadow & metallic top rim
    - Deep slate-navy scientific gradient background with faint Voronoi grain mesh
    - Luminous cubic IPF color triangle centerpiece (rendered via crystallography.render_ipf_key)
    - Translucent 3D isometric cubic unit-cell wireframe with glowing lattice vertices
    """
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    margin = int(round(size * 0.098))   # ~100px Apple HIG icon margin on 1024 canvas
    radius = int(round(size * 0.185))   # ~190px Apple HIG corner radius

    # 1. Soft macOS drop shadow behind rounded square
    shadow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow_layer)
    sh_off = int(round(size * 0.016))
    s_draw.rounded_rectangle(
        [margin, margin + sh_off, size - margin - 1, size - margin - 1 + sh_off],
        radius=radius,
        fill=(4, 8, 18, 125),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=size * 0.022))
    canvas.alpha_composite(shadow_layer)

    # 2. Deep slate-navy radial + vertical scientific gradient fill
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    dist = np.hypot((xx - 0.48) * 1.15, (yy - 0.36) * 1.15)
    t_rad = np.clip(dist / 0.85, 0.0, 1.0)
    t_vert = np.clip(yy, 0.0, 1.0)

    r_ch = (32.0 * (1.0 - t_rad) + 12.0 * t_rad) * (1.0 - 0.18 * t_vert)
    g_ch = (45.0 * (1.0 - t_rad) + 17.0 * t_rad) * (1.0 - 0.16 * t_vert)
    b_ch = (76.0 * (1.0 - t_rad) + 28.0 * t_rad) * (1.0 - 0.12 * t_vert)

    # Subtle cyan radial glow behind centerpiece
    glow = np.exp(-((xx - 0.50) ** 2 + (yy - 0.52) ** 2) / (2.0 * 0.22 ** 2))
    r_ch = np.clip(r_ch + 16.0 * glow, 0, 255)
    g_ch = np.clip(g_ch + 58.0 * glow, 0, 255)
    b_ch = np.clip(b_ch + 86.0 * glow, 0, 255)

    bg_arr = np.stack([r_ch, g_ch, b_ch, np.full_like(r_ch, 255.0)], axis=-1).astype(np.uint8)
    bg_img = Image.fromarray(bg_arr, mode="RGBA")

    # 3. Subtle crystallographic Voronoi grain-boundary network in background
    grid_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    rng = np.random.default_rng(2026)
    n_seeds = 16
    seeds_x = rng.uniform(0.10, 0.90, n_seeds) * size
    seeds_y = rng.uniform(0.10, 0.90, n_seeds) * size
    # Evaluate coarse Voronoi boundary mask on 256 grid then upscale smoothly
    g_n = 256
    gy, gx = np.mgrid[0:g_n, 0:g_n].astype(np.float32) * (size / float(g_n))
    d2 = (gx[..., None] - seeds_x[None, None, :]) ** 2 + (gy[..., None] - seeds_y[None, None, :]) ** 2
    labels = np.argmin(d2, axis=-1)
    edges = np.zeros_like(labels, dtype=bool)
    edges[:-1, :] |= labels[:-1, :] != labels[1:, :]
    edges[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    edge_img = Image.fromarray((edges.astype(np.uint8) * 34), mode="L").resize(
        (size, size), Image.Resampling.BILINEAR
    )
    cyan_tint = Image.new("RGBA", (size, size), (125, 211, 252, 255))
    grid_layer.paste(cyan_tint, (0, 0), mask=edge_img)
    bg_img.alpha_composite(grid_layer)

    # Clip background to macOS rounded-square mask
    sq_mask = _rounded_rect_mask(size, margin, radius)
    bg_clipped = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    bg_clipped.paste(bg_img, (0, 0), mask=sq_mask)
    canvas.alpha_composite(bg_clipped)

    # Crisp glass border around squircle
    rim = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    r_draw = ImageDraw.Draw(rim)
    r_draw.rounded_rectangle(
        [margin + 2, margin + 2, size - margin - 3, size - margin - 3],
        radius=radius - 2,
        outline=(148, 198, 240, 88),
        width=max(2, int(round(size * 0.0055))),
    )
    canvas.alpha_composite(rim)

    # 4. Vivid Cubic IPF Stereographic Triangle centerpiece
    ipf_rgba, ipf_meta = render_ipf_key("cubic", size=640)
    ipf_img = Image.fromarray(ipf_rgba, mode="RGBA")
    # Crop tight around non-transparent pixels
    bbox = ipf_img.getbbox()
    if bbox is not None:
        ipf_img = ipf_img.crop(bbox)

    target_w = int(round(size * 0.58))
    aspect = ipf_img.height / max(1, ipf_img.width)
    target_h = int(round(target_w * aspect))
    ipf_img = ipf_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    # Soft colored aura behind IPF triangle
    aura = ipf_img.filter(ImageFilter.GaussianBlur(radius=size * 0.026))
    ipf_x = int(round((size - target_w) * 0.50))
    ipf_y = int(round(size * 0.53 - target_h * 0.50))

    aura_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    aura_layer.paste(aura, (ipf_x, ipf_y), mask=aura)
    # Slightly reduce aura opacity
    a_arr = np.array(aura_layer, dtype=np.float32)
    a_arr[..., 3] *= 0.55
    canvas.alpha_composite(Image.fromarray(a_arr.astype(np.uint8), mode="RGBA"))

    # Composite crisp IPF triangle
    ipf_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ipf_layer.paste(ipf_img, (ipf_x, ipf_y), mask=ipf_img)
    canvas.alpha_composite(ipf_layer)

    # Crisp luminous outline around IPF triangle alpha edge
    ipf_alpha = ipf_layer.split()[3]
    dilated = ipf_alpha.filter(ImageFilter.MaxFilter(9))
    eroded = ipf_alpha.filter(ImageFilter.MinFilter(3))
    outline_mask = np.clip(
        np.array(dilated, dtype=np.int16) - np.array(eroded, dtype=np.int16), 0, 255
    ).astype(np.uint8)
    outline_img = Image.new("RGBA", (size, size), (248, 250, 252, 225))
    outline_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    outline_layer.paste(outline_img, (0, 0), mask=Image.fromarray(outline_mask, mode="L"))
    canvas.alpha_composite(outline_layer)

    # 5. Crisp 3D Isometric Crystal Unit Cell Wireframe overlay
    # Positioned slightly top-left overlapping the IPF triangle for unmistakable crystal identity
    wire_ss = 2
    ws = size * wire_ss
    wire = Image.new("RGBA", (ws, ws), (0, 0, 0, 0))
    w_draw = ImageDraw.Draw(wire)

    # Rotate unit cube cleanly into isometric orientation
    ang_x = math.radians(28.0)
    ang_y = math.radians(-34.0)
    ang_z = math.radians(12.0)
    Rx = np.array([[1, 0, 0], [0, math.cos(ang_x), -math.sin(ang_x)], [0, math.sin(ang_x), math.cos(ang_x)]])
    Ry = np.array([[math.cos(ang_y), 0, math.sin(ang_y)], [0, 1, 0], [-math.sin(ang_y), 0, math.cos(ang_y)]])
    Rz = np.array([[math.cos(ang_z), -math.sin(ang_z), 0], [math.sin(ang_z), math.cos(ang_z), 0], [0, 0, 1]])
    R = Rz @ Rx @ Ry

    verts = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
        ],
        dtype=np.float64,
    ) * 0.5
    v_rot = (R @ verts.T).T

    cube_cx = ws * 0.46
    cube_cy = ws * 0.43
    cube_scale = ws * 0.30
    persp = 4.6
    proj = []
    depths = []
    for vx, vy, vz in v_rot:
        f = persp / (persp - vz)
        proj.append((cube_cx + vx * cube_scale * f, cube_cy - vy * cube_scale * f))
        depths.append(vz)

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    edge_order = sorted(edges, key=lambda e: 0.5 * (depths[e[0]] + depths[e[1]]))

    for i, j in edge_order:
        d_avg = 0.5 * (depths[i] + depths[j])
        is_front = d_avg >= -0.04
        lw = int(round(ws * (0.0115 if is_front else 0.0075)))
        # Subtle dark halo behind bright edge for crisp contrast over IPF colors
        w_draw.line([proj[i], proj[j]], fill=(10, 16, 28, 150 if is_front else 70), width=lw + int(ws * 0.006))
        col = (240, 249, 255, 240) if is_front else (186, 230, 253, 130)
        w_draw.line([proj[i], proj[j]], fill=col, width=lw)

    # Glowing lattice corner nodes
    node_r = ws * 0.017
    for idx, (px, py) in enumerate(proj):
        is_front = depths[idx] >= -0.04
        r_n = node_r * (1.05 if is_front else 0.80)
        fill_col = (56, 189, 248, 255) if is_front else (125, 211, 252, 165)
        w_draw.ellipse([px - r_n - 3, py - r_n - 3, px + r_n + 3, py + r_n + 3], fill=(10, 16, 28, 175))
        w_draw.ellipse([px - r_n, py - r_n, px + r_n, py + r_n], fill=fill_col)
        r_core = r_n * 0.45
        w_draw.ellipse([px - r_core, py - r_core, px + r_core, py + r_core], fill=(255, 255, 255, 240))

    wire_down = wire.resize((size, size), Image.Resampling.LANCZOS)
    canvas.alpha_composite(wire_down)

    return canvas


def build_icns(master_icon: Image.Image, icns_path: Path) -> None:
    """Create a multi-resolution macOS .icns file (iconutil with automatic Pillow ICNS fallback)."""
    icns_path.parent.mkdir(parents=True, exist_ok=True)
    iconutil = shutil.which("iconutil")

    if iconutil:
        try:
            with tempfile.TemporaryDirectory(prefix="opencrystal_icon_") as tmp_dir:
                iconset = Path(tmp_dir) / "AppIcon.iconset"
                iconset.mkdir()
                specs = [
                    ("icon_16x16.png", 16, 72),
                    ("icon_16x16@2x.png", 32, 144),
                    ("icon_32x32.png", 32, 72),
                    ("icon_32x32@2x.png", 64, 144),
                    ("icon_128x128.png", 128, 72),
                    ("icon_128x128@2x.png", 256, 144),
                    ("icon_256x256.png", 256, 72),
                    ("icon_256x256@2x.png", 512, 144),
                    ("icon_512x512.png", 512, 72),
                    ("icon_512x512@2x.png", 1024, 144),
                ]
                for fname, px, dpi in specs:
                    img = master_icon if px == master_icon.width else master_icon.resize(
                        (px, px), Image.Resampling.LANCZOS
                    )
                    img.save(iconset / fname, format="PNG", dpi=(dpi, dpi))
                subprocess.run(
                    [iconutil, "-c", "icns", str(iconset), "-o", str(icns_path)],
                    check=True,
                    capture_output=True,
                )
                return
        except Exception:
            pass

    # Pillow writes a standards-compliant multi-resolution Apple ICNS (TOC + 16..1024px)
    master_icon.save(
        icns_path,
        format="ICNS",
        sizes=[(16, 16), (32, 32), (64, 64), (128, 128), (256, 256), (512, 512), (1024, 1024)],
    )


def build_info_plist() -> dict:
    """Build the Info.plist dictionary for OpenCrystal.app."""
    return {
        "CFBundleDevelopmentRegion": "zh_CN",
        "CFBundleName": __app_name__,
        "CFBundleDisplayName": __app_name__,
        "CFBundleIdentifier": "org.opencrystal.ebsd",
        "CFBundleVersion": __version__,
        "CFBundleShortVersionString": __version__,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundlePackageType": "APPL",
        "CFBundleSignature": "OCRY",
        "CFBundleExecutable": __app_name__,
        "CFBundleIconFile": "AppIcon",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "12.0",
        "NSPrincipalClass": "NSApplication",
        "CFBundleDocumentTypes": [
            {
                "CFBundleTypeName": "AZtec EBSD Channel Text File",
                "CFBundleTypeExtensions": ["ctf", "CTF"],
                "CFBundleTypeRole": "Editor",
                "LSHandlerRank": "Alternate",
                "CFBundleTypeIconFile": "AppIcon",
            }
        ],
    }


def build_launcher_script(fallback_project_dir: Path) -> str:
    """Generate the Contents/MacOS/OpenCrystal zsh launcher script."""
    fallback_str = str(fallback_project_dir)
    return f"""#!/bin/zsh
set -u

export LC_ALL="en_US.UTF-8"
export LANG="en_US.UTF-8"

# Resolve OpenCrystal.app bundle path and locate project root
SCRIPT_PATH="${{0:A}}"
MACOS_DIR="$(dirname "$SCRIPT_PATH")"
CONTENTS_DIR="$(dirname "$MACOS_DIR")"
APP_BUNDLE="$(dirname "$CONTENTS_DIR")"
BUNDLE_PARENT="$(dirname "$APP_BUNDLE")"
FALLBACK_PROJECT="{fallback_str}"

if [[ -f "$BUNDLE_PARENT/main.py" ]]; then
  PROJECT_DIR="$BUNDLE_PARENT"
elif [[ -f "$FALLBACK_PROJECT/main.py" ]]; then
  PROJECT_DIR="$FALLBACK_PROJECT"
else
  PROJECT_DIR="$FALLBACK_PROJECT"
fi

LOG_FILE="$PROJECT_DIR/.opencrystal_launch.log"
if [[ ! -w "$PROJECT_DIR" ]]; then
  LOG_FILE="/tmp/opencrystal_launch.log"
fi

show_alert() {{
  local msg="$1"
  if [[ -z "${{QT_QPA_PLATFORM:-}}" && -x "/usr/bin/osascript" ]]; then
    /usr/bin/osascript -e "display alert \\"OpenCrystal 启动失败\\" message \\"$msg\\" as critical" >/dev/null 2>&1 || true
  fi
}}

VENV_PY="$PROJECT_DIR/.venv/bin/python"
MAIN_PY="$PROJECT_DIR/main.py"

if [[ ! -x "$VENV_PY" ]]; then
  ERR="未找到 Python 虚拟环境：$VENV_PY\\n请在项目目录创建 .venv 并安装依赖。"
  printf '[%s] %s\\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$ERR" >> "$LOG_FILE"
  show_alert "$ERR"
  exit 1
fi

if [[ ! -f "$MAIN_PY" ]]; then
  ERR="未找到主程序入口：$MAIN_PY"
  printf '[%s] %s\\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$ERR" >> "$LOG_FILE"
  show_alert "$ERR"
  exit 1
fi

if [[ -z "${{MPLCONFIGDIR:-}}" ]] && [[ ! -w "${{HOME}}/.matplotlib" ]]; then
  export MPLCONFIGDIR="/tmp/opencrystal_mpl_cache"
  mkdir -p "$MPLCONFIGDIR"
fi

export OPENCRYSTAL_APP_BUNDLE="$APP_BUNDLE"
export OPENCRYSTAL_LAUNCH_LOG="$LOG_FILE"

# When launched from Finder (non-TTY, non-headless), capture stderr/tracebacks to log file
if [[ -z "${{QT_QPA_PLATFORM:-}}" && -z "${{PYTEST_CURRENT_TEST:-}}" && ! -t 2 ]]; then
  printf '\\n=== OpenCrystal launch %s ===\\n' "$(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG_FILE"
  exec 2>>"$LOG_FILE"
fi

cd "$PROJECT_DIR" || exit 1
exec "$VENV_PY" "$MAIN_PY" "$@"
"""


def build_app_bundle(bundle_path: Path = APP_BUNDLE_PATH) -> Path:
    """Create or rebuild the complete OpenCrystal.app bundle."""
    contents = bundle_path / "Contents"
    macos_dir = contents / "MacOS"
    res_dir = contents / "Resources"

    macos_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Info.plist
    plist_path = contents / "Info.plist"
    with plist_path.open("wb") as fh:
        plistlib.dump(build_info_plist(), fh, fmt=plistlib.FMT_XML, sort_keys=False)

    # 2. PkgInfo
    (contents / "PkgInfo").write_text("APPLOCRY", encoding="ascii")

    # 3. High-DPI App Icon (.png + .icns)
    master_icon = render_app_icon(1024)
    res_png = res_dir / "AppIcon.png"
    master_icon.resize((512, 512), Image.Resampling.LANCZOS).save(res_png, format="PNG")
    GUI_ICON_PNG.parent.mkdir(parents=True, exist_ok=True)
    master_icon.resize((256, 256), Image.Resampling.LANCZOS).save(GUI_ICON_PNG, format="PNG")
    build_icns(master_icon, res_dir / "AppIcon.icns")

    # 4. Executable launcher script
    launcher_path = macos_dir / __app_name__
    launcher_path.write_text(build_launcher_script(PROJECT_ROOT), encoding="utf-8")
    current_mode = launcher_path.stat().st_mode
    launcher_path.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # Touch bundle root so macOS Finder refreshes the icon cache
    os.utime(bundle_path, None)
    return bundle_path


def main() -> int:
    bundle = build_app_bundle()
    print(f"Built macOS app bundle: {bundle}")
    print(f"  Info.plist: {bundle / 'Contents' / 'Info.plist'}")
    print(f"  Executable: {bundle / 'Contents' / 'MacOS' / __app_name__}")
    print(f"  AppIcon:    {bundle / 'Contents' / 'Resources' / 'AppIcon.icns'}")
    print(f"  GUI PNG:    {GUI_ICON_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
