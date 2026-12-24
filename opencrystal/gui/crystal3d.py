"""Fast, antialiased QPainter 3D crystal unit cell viewer widget."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from .theme import DARK_PALETTE, ThemePalette, get_active_font_family


def _fallback_euler_to_rotmat(euler_deg: tuple[float, float, float]) -> np.ndarray:
    """Bunge ZXZ passive rotation matrix g = Rz(phi2) Rx(Phi) Rz(phi1)."""
    p1, P, p2 = np.deg2rad(euler_deg)
    c1, s1 = math.cos(p1), math.sin(p1)
    cP, sP = math.cos(P), math.sin(P)
    c2, s2 = math.cos(p2), math.sin(p2)
    return np.array(
        [
            [c1 * c2 - s1 * s2 * cP, s1 * c2 + c1 * s2 * cP, s2 * sP],
            [-c1 * s2 - s1 * c2 * cP, -s1 * s2 + c1 * c2 * cP, c2 * sP],
            [s1 * sP, -c1 * sP, cP],
        ],
        dtype=np.float64,
    )


def _fallback_unit_cell(
    euler_deg: tuple[float, float, float],
    crystal_system: str = "cubic",
    lattice_abc: tuple[float, float, float] = (3.6, 3.6, 3.6),
) -> dict[str, Any]:
    """Compute 3D crystal unit cell geometry in sample coordinates (fallback)."""
    g = _fallback_euler_to_rotmat(euler_deg)
    R = g.T  # crystal -> sample
    a, b, c = lattice_abc
    scale = max(a, b, c, 1e-6)
    ax, ay, az = a / scale, b / scale, c / scale

    if crystal_system.lower() in ("hexagonal", "trigonal"):
        r = 0.56 * ax
        hz = 0.5 * az
        angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        bot = np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full(6, -hz)])
        top = np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full(6, hz)])
        verts_c = np.vstack([bot, top])
        edges: list[tuple[int, int]] = []
        faces: list[tuple[int, ...]] = [tuple(range(6)), tuple(range(6, 12))]
        for i in range(6):
            nxt = (i + 1) % 6
            edges.append((i, nxt))
            edges.append((i + 6, nxt + 6))
            edges.append((i, i + 6))
            faces.append((i, nxt, nxt + 6, i + 6))
        axes_c = np.array([[1.0, 0.0, 0.0], [-0.5, math.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, 1.0]])
    else:
        hx, hy, hz = 0.5 * ax, 0.5 * ay, 0.5 * az
        verts_c = np.array(
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, hy, -hz],
                [-hx, hy, -hz],
                [-hx, -hy, hz],
                [hx, -hy, hz],
                [hx, hy, hz],
                [-hx, hy, hz],
            ],
            dtype=np.float64,
        )
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        faces = [
            (0, 1, 2, 3),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (2, 3, 7, 6),
            (1, 2, 6, 5),
            (0, 3, 7, 4),
        ]
        axes_c = np.eye(3, dtype=np.float64)

    verts_s = (R @ verts_c.T).T
    axes_s = (R @ axes_c.T).T
    return {
        "vertices": verts_s,
        "edges": edges,
        "faces": faces,
        "axes_vectors": axes_s,
        "crystal_system": crystal_system,
    }


def _compute_unit_cell(
    euler_deg: tuple[float, float, float],
    crystal_system: str,
    lattice_abc: tuple[float, float, float],
) -> dict[str, Any]:
    """Use opencrystal.core.texture.get_unit_cell_geometry if available, else fallback."""
    try:
        from opencrystal.core.texture import get_unit_cell_geometry

        return get_unit_cell_geometry(
            euler_deg=euler_deg,
            crystal_system=crystal_system,
            lattice_abc=lattice_abc,
        )
    except Exception:
        return _fallback_unit_cell(euler_deg, crystal_system, lattice_abc)


class Crystal3DWidget(QWidget):
    """Interactive 3D Crystal Unit Cell viewer rendered via antialiased QPainter.

    Shows the rotated crystal unit cell in sample coordinates (RD/TD/ND),
    shaded translucent faces, crystal axes [100]/[010]/[001] (or HCP equivalents),
    and a synchronized sample coordinate triad. Drag with mouse to orbit,
    scroll to zoom, double-click to reset view.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(170, 155)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip("拖动旋转3D晶胞视角，滚轮缩放，双击重置视角")

        self._palette: ThemePalette = DARK_PALETTE
        self._euler_deg: tuple[float, float, float] | None = None
        self._crystal_system: str = "cubic"
        self._lattice_abc: tuple[float, float, float] = (3.6, 3.6, 3.6)
        self._phase_name: str = ""
        self._miller_text: str = ""
        self._face_tint: QColor = QColor(56, 189, 248)
        self._geom: dict[str, Any] | None = None

        # Camera view angles (degrees)
        self._elev: float = 24.0
        self._azim: float = -42.0
        self._zoom: float = 1.0
        self._last_pos: QPointF | None = None

        # Initialize with a default orientation so the widget looks alive even before clicking
        self.set_orientation((35.0, 45.0, 20.0), "cubic", (3.59, 3.59, 3.59), "待选像素", "")

    def set_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.update()

    def reset_view(self) -> None:
        self._elev = 24.0
        self._azim = -42.0
        self._zoom = 1.0
        self.update()

    def clear_orientation(self) -> None:
        self._euler_deg = None
        self._geom = None
        self._phase_name = "未标定 (零解)"
        self._miller_text = ""
        self.update()

    def set_orientation(
        self,
        euler_deg: tuple[float, float, float],
        crystal_system: str = "cubic",
        lattice_abc: tuple[float, float, float] = (3.6, 3.6, 3.6),
        phase_name: str = "",
        miller_text: str = "",
        accent_rgb: tuple[int, int, int] | None = None,
    ) -> None:
        self._euler_deg = (float(euler_deg[0]), float(euler_deg[1]), float(euler_deg[2]))
        self._crystal_system = crystal_system
        self._lattice_abc = lattice_abc
        self._phase_name = phase_name
        self._miller_text = miller_text
        if accent_rgb is not None:
            self._face_tint = QColor(int(accent_rgb[0]), int(accent_rgb[1]), int(accent_rgb[2]))
        else:
            self._face_tint = QColor(56, 189, 248)
        self._geom = _compute_unit_cell(self._euler_deg, crystal_system, lattice_abc)
        self.update()

    # ------------------------------------------------------------------
    # Camera projection helpers
    # ------------------------------------------------------------------
    def _camera_matrix(self) -> np.ndarray:
        """3x3 matrix mapping sample (X=RD, Y=TD, Z=ND) to camera (right, up, depth)."""
        az = math.radians(self._azim)
        el = math.radians(self._elev)
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        # Rotate around Z by azim, then tilt by elev so +Z points up-screen
        right = np.array([-sa, ca, 0.0], dtype=np.float64)
        up = np.array([-ca * se, -sa * se, ce], dtype=np.float64)
        forward = np.array([ca * ce, sa * ce, se], dtype=np.float64)  # toward viewer
        return np.vstack([right, up, forward])

    def _project_points(
        self, pts3d: np.ndarray, cx: float, cy: float, scale: float, persp: float = 4.2
    ) -> tuple[np.ndarray, np.ndarray]:
        cam = self._camera_matrix()
        p_cam = pts3d @ cam.T  # (N, 3): x=right, y=up, z=depth toward viewer
        depth = p_cam[:, 2]
        factor = persp / np.maximum(persp - depth, 0.6)
        sx = cx + p_cam[:, 0] * scale * factor
        sy = cy - p_cam[:, 1] * scale * factor
        return np.column_stack([sx, sy]), depth

    # ------------------------------------------------------------------
    # Mouse interaction
    # ------------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_pos = event.position()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_pos is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            delta = event.position() - self._last_pos
            self._last_pos = event.position()
            self._azim = (self._azim - delta.x() * 0.65) % 360.0
            self._elev = max(-85.0, min(85.0, self._elev + delta.y() * 0.65))
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._last_pos = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.reset_view()
        event.accept()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            factor = 1.08 if delta > 0 else 1.0 / 1.08
            self._zoom = max(0.6, min(1.8, self._zoom * factor))
            self.update()
            event.accept()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w = float(self.width())
        h = float(self.height())
        pal = self._palette

        # Background card
        bg_path = QPainterPath()
        bg_path.addRoundedRect(1.0, 1.0, w - 2.0, h - 2.0, 7.0, 7.0)
        painter.fillPath(bg_path, QColor(pal.bg_input))
        painter.setPen(QPen(QColor(pal.border), 1.0))
        painter.drawPath(bg_path)

        font_family = get_active_font_family()
        cx = w * 0.54
        cy = h * 0.54
        scale = min(w, h) * 0.36 * self._zoom

        if self._geom is not None:
            verts = np.asarray(self._geom["vertices"], dtype=np.float64)
            faces = self._geom["faces"]
            edges = self._geom["edges"]
            axes_vecs = np.asarray(self._geom["axes_vectors"], dtype=np.float64)

            pts2d, depths = self._project_points(verts, cx, cy, scale)
            cam = self._camera_matrix()
            light_dir = np.array([0.35, 0.55, 0.76], dtype=np.float64)
            light_dir /= np.linalg.norm(light_dir)

            # Sort faces back-to-front (Painter's algorithm)
            face_items = []
            for face in faces:
                idx = list(face)
                mean_d = float(np.mean(depths[idx]))
                face_items.append((mean_d, idx))
            face_items.sort(key=lambda item: item[0])

            base_r = self._face_tint.red()
            base_g = self._face_tint.green()
            base_b = self._face_tint.blue()

            for _d, idx in face_items:
                v0, v1, v2 = verts[idx[0]], verts[idx[1]], verts[idx[2]]
                normal = np.cross(v1 - v0, v2 - v0)
                n_norm = float(np.linalg.norm(normal))
                if n_norm > 1e-9:
                    n_cam = cam @ (normal / n_norm)
                    shade = 0.45 + 0.55 * abs(float(np.dot(n_cam, light_dir)))
                else:
                    shade = 0.65

                fill = QColor(
                    min(255, int(base_r * shade)),
                    min(255, int(base_g * shade)),
                    min(255, int(base_b * shade)),
                    78 if pal.is_dark else 70,
                )
                poly = QPolygonF([QPointF(float(pts2d[i, 0]), float(pts2d[i, 1])) for i in idx])
                painter.setBrush(QBrush(fill))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawPolygon(poly)

            # Draw unit cell edges (depth-shaded)
            edge_items = []
            for i, j in edges:
                edge_items.append((0.5 * (depths[i] + depths[j]), i, j))
            edge_items.sort(key=lambda item: item[0])

            for edepth, i, j in edge_items:
                is_front = edepth >= -0.05
                if pal.is_dark:
                    col = QColor(226, 238, 255, 230 if is_front else 105)
                else:
                    col = QColor(15, 23, 42, 220 if is_front else 95)
                pen = QPen(col, 1.45 if is_front else 0.95)
                if not is_front:
                    pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawLine(
                    QPointF(float(pts2d[i, 0]), float(pts2d[i, 1])),
                    QPointF(float(pts2d[j, 0]), float(pts2d[j, 1])),
                )

            # Draw crystal axes [100], [010], [001] (or HCP [2-1-10], [0001])
            origin_and_tips = np.vstack([np.zeros((1, 3)), axes_vecs * 0.78])
            ax2d, _ = self._project_points(origin_and_tips, cx, cy, scale)
            ax_colors = [QColor("#F87171"), QColor("#34D399"), QColor("#38BDF8")]
            ax_labels = (
                ["a₁", "a₂", "c"]
                if self._crystal_system.lower() in ("hexagonal", "trigonal")
                else ["a", "b", "c"]
            )
            lbl_font = QFont(font_family)
            lbl_font.setPixelSize(10)
            lbl_font.setBold(True)
            painter.setFont(lbl_font)

            o_pt = QPointF(float(ax2d[0, 0]), float(ax2d[0, 1]))
            for k in range(3):
                t_pt = QPointF(float(ax2d[k + 1, 0]), float(ax2d[k + 1, 1]))
                painter.setPen(QPen(ax_colors[k], 1.8))
                painter.drawLine(o_pt, t_pt)
                painter.drawText(t_pt + QPointF(3.0, 3.0), ax_labels[k])
        else:
            # Empty / zero solution state
            msg_font = QFont(font_family)
            msg_font.setPixelSize(11)
            painter.setFont(msg_font)
            painter.setPen(QColor(pal.text_muted))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "未标定像素 (零解)\n点击地图有效像素查看3D晶胞",
            )

        # Draw mini Sample Coordinate Triad (RD/TD/ND) in bottom-left
        triad_cx = 30.0
        triad_cy = h - 26.0
        triad_pts = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        t2d, _ = self._project_points(triad_pts, triad_cx, triad_cy, 19.0, persp=10.0)
        triad_colors = [QColor("#EF4444"), QColor("#22C55E"), QColor("#3B82F6")]
        triad_labels = ["RD", "TD", "ND"]
        t_font = QFont(font_family)
        t_font.setPixelSize(9)
        t_font.setBold(True)
        painter.setFont(t_font)
        t0 = QPointF(float(t2d[0, 0]), float(t2d[0, 1]))
        for k in range(3):
            tk = QPointF(float(t2d[k + 1, 0]), float(t2d[k + 1, 1]))
            painter.setPen(QPen(triad_colors[k], 1.5))
            painter.drawLine(t0, tk)
            painter.drawText(tk + QPointF(2.0, 3.0), triad_labels[k])

        # Header caption (Phase + Miller indices)
        cap_font = QFont(font_family)
        cap_font.setPixelSize(10)
        cap_font.setBold(True)
        painter.setFont(cap_font)
        painter.setPen(QColor(pal.accent))
        header = self._phase_name or "3D 晶胞取向"
        painter.drawText(QPointF(10.0, 17.0), header)

        if self._miller_text:
            sub_font = QFont(font_family)
            sub_font.setPixelSize(10)
            painter.setFont(sub_font)
            painter.setPen(QColor(pal.text_secondary))
            painter.drawText(QPointF(10.0, 31.0), self._miller_text)

        if self._euler_deg is not None:
            e_font = QFont(font_family)
            e_font.setPixelSize(9)
            painter.setFont(e_font)
            painter.setPen(QColor(pal.text_muted))
            e1, e2, e3 = self._euler_deg
            txt = f"φ₁={e1:.1f}° Φ={e2:.1f}° φ₂={e3:.1f}°"
            painter.drawText(QPointF(w - 138.0, h - 8.0), txt)

        painter.end()
