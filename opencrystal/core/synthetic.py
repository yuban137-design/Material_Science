"""Realistic synthetic EBSD dataset generator for demo, benchmarking, and validation.

Supports three physically realistic presets:
1. "fcc_hea_twins": CoCrFeMnNi FCC HEA with ~38 Voronoi grains, sharp Sigma-3 annealing
   twins (exact 60 deg <111>, plus Sigma-9 twin intersections), mixed Recrystallized /
   Substructured (LAGB subgrains) / Deformed grains, realistic Band Contrast & MAD,
   boundary-concentrated zero solutions (~3%), and isolated wild spikes (~0.4%).
2. "dual_phase_steel": Dual-phase Fe-BCC (~55%, high local misorientation/subgrains) +
   Fe-FCC (~45%, annealing twins) microstructure.
3. "textured_bcc_rolled": Cold-rolled BCC steel with elongated grains, clear gamma-fiber
   ({111}//ND) + alpha-fiber (<110>//RD) texture, and deformed subgrains.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .crystallography import (
    disorientation_angle,
    euler_to_quat,
    quat_mul,
    quat_to_euler,
)
from .dataset import DEFAULT_PHASE_COLORS, EBSDDataset, PhaseInfo


# ---------------------------------------------------------------------------
# Rotation & tessellation helpers
# ---------------------------------------------------------------------------

def _random_unit_quats(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample n Haar-uniform unit quaternions on SO(3)."""
    q = rng.normal(size=(n, 4))
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    q = q / norms
    neg = q[:, 0] < 0.0
    q[neg] *= -1.0
    return q


def _axis_angle_to_quat(axis: np.ndarray, angle_deg: np.ndarray | float) -> np.ndarray:
    """Construct unit quaternion(s) (w, x, y, z) from axis (..., 3) and angle in degrees."""
    ax = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(ax, axis=-1, keepdims=True)
    ax = np.where(norm > 1e-12, ax / np.where(norm > 1e-12, norm, 1.0), np.array([0.0, 0.0, 1.0]))
    half = np.deg2rad(np.asarray(angle_deg, dtype=np.float64)) * 0.5
    w = np.cos(half)
    s = np.sin(half)
    if ax.ndim == 1 and np.ndim(half) == 0:
        return np.array([w, ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float64)
    w_b, s_b = np.broadcast_arrays(w, s)
    ax_b = np.broadcast_to(ax, w_b.shape + (3,))
    return np.concatenate([w_b[..., np.newaxis], ax_b * s_b[..., np.newaxis]], axis=-1)


def _perturb_quats_by_axis_angle(
    quats: np.ndarray,
    axis: np.ndarray,
    angle_deg: np.ndarray | float,
) -> np.ndarray:
    """Left-multiply orientations by a crystal-frame rotation dq(axis, angle_deg)."""
    dq = _axis_angle_to_quat(axis, angle_deg)
    return quat_mul(dq, quats)


def _add_isotropic_noise(
    rng: np.random.Generator,
    quats: np.ndarray,
    sigma_deg: float | np.ndarray,
) -> np.ndarray:
    """Apply small random isotropic orientation jitter of standard deviation sigma_deg."""
    shape = quats.shape[:-1]
    axes = rng.normal(size=shape + (3,))
    angles = rng.normal(loc=0.0, scale=sigma_deg, size=shape)
    return _perturb_quats_by_axis_angle(quats, axes, angles)


def _build_voronoi_grains(
    rng: np.random.Generator,
    ny: int,
    nx: int,
    n_grains: int,
    x_scale: float = 1.0,
    warp_amp: float = 2.0,
    lloyd_iters: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a realistic 2D grain map (int32 in 0..n_grains-1) and seed coords (n_grains, 2).

    Uses stratified jittered initialization + Lloyd relaxation for balanced grain sizes,
    followed by mild smooth coordinate warping for natural curved grain boundaries.
    """
    n_grains = max(2, int(n_grains))

    # Stratified grid initialization for balanced coverage
    aspect = (nx * x_scale) / max(1.0, float(ny))
    n_cols = max(1, int(round(math.sqrt(n_grains * aspect))))
    n_rows = max(1, int(math.ceil(n_grains / n_cols)))
    pts = []
    for r in range(n_rows):
        for c in range(n_cols):
            if len(pts) >= n_grains:
                break
            py = (r + 0.15 + 0.70 * rng.random()) * (ny / n_rows)
            px = (c + 0.15 + 0.70 * rng.random()) * (nx / n_cols)
            pts.append((py, px))
    seeds = np.asarray(pts[:n_grains], dtype=np.float64)

    yy, xx = np.indices((ny, nx), dtype=np.float64)

    # Lloyd relaxation to remove extreme slivers while retaining natural size variation
    for _ in range(lloyd_iters):
        scaled_seeds = np.column_stack([seeds[:, 0], seeds[:, 1] * x_scale])
        tree = cKDTree(scaled_seeds)
        query = np.column_stack([yy.ravel(), (xx * x_scale).ravel()])
        _, labels = tree.query(query)
        labels_2d = labels.reshape(ny, nx)
        for gid in range(n_grains):
            mask = labels_2d == gid
            if np.any(mask):
                cy = float(np.mean(yy[mask]))
                cx = float(np.mean(xx[mask]))
                # Partial relaxation (0.65) preserves realistic grain size dispersion
                seeds[gid, 0] = 0.35 * seeds[gid, 0] + 0.65 * cy
                seeds[gid, 1] = 0.35 * seeds[gid, 1] + 0.65 * cx

    # Subtle smooth domain warp so boundaries look organic (like real polished microstructures)
    if warp_amp > 0.0 and min(ny, nx) >= 24:
        sigma_w = max(6.0, min(ny, nx) / 10.0)
        dy = gaussian_filter(rng.normal(size=(ny, nx)), sigma=sigma_w)
        dx = gaussian_filter(rng.normal(size=(ny, nx)), sigma=sigma_w)
        dy *= warp_amp / max(float(np.std(dy)), 1e-6)
        dx *= warp_amp / max(float(np.std(dx)), 1e-6)
        wy = yy + dy
        wx = xx + dx
    else:
        wy, wx = yy, xx

    scaled_seeds = np.column_stack([seeds[:, 0], seeds[:, 1] * x_scale])
    tree = cKDTree(scaled_seeds)
    query = np.column_stack([wy.ravel(), (wx * x_scale).ravel()])
    _, labels = tree.query(query)
    grain_map = labels.reshape(ny, nx).astype(np.int32)
    return grain_map, seeds


def _apply_deformation_to_grain(
    rng: np.random.Generator,
    q_map: np.ndarray,
    grain_mask: np.ndarray,
    q_base: np.ndarray,
    state: str,
    yy: np.ndarray,
    xx: np.ndarray,
) -> None:
    """Populate orientations inside a single grain according to its deformation state.

    States:
    - 'rex': recrystallized (GOS < 0.5 deg)
    - 'sub': substructured with 2-4 LAGB subgrains (2-7 deg jumps) + gentle gradient (GOS ~ 1.8-4.0 deg)
    - 'def': heavily deformed with strong continuous gradient + subcells (GOS ~ 5.5-8.5 deg,
             pixel-to-pixel jumps < 9 deg so the grain stays unified under 10 deg segmentation)
    """
    rows, cols = np.nonzero(grain_mask)
    n_px = rows.size
    if n_px == 0:
        return

    q_px = np.broadcast_to(q_base, (n_px, 4)).copy()

    if state == "rex":
        q_px = _add_isotropic_noise(rng, q_px, sigma_deg=0.14)
        q_map[rows, cols] = q_px
        return

    # Normalized local coordinates centered on the grain
    cy = float(np.mean(rows))
    cx = float(np.mean(cols))
    dy = rows.astype(np.float64) - cy
    dx = cols.astype(np.float64) - cx
    span = max(float(np.hypot(dy, dx).max()), 1.0)
    ny_loc = dy / span
    nx_loc = dx / span

    if state == "sub":
        # Smooth intra-granular orientation gradient (~2.2 - 3.6 deg across grain)
        grad_dir = rng.uniform(0.0, 2.0 * math.pi)
        grad_coord = nx_loc * math.cos(grad_dir) + ny_loc * math.sin(grad_dir)
        grad_axis = rng.normal(size=3)
        grad_amp = rng.uniform(2.2, 3.6)
        q_px = _perturb_quats_by_axis_angle(q_px, grad_axis, grad_coord * grad_amp)

        # Discrete LAGB subgrains (2-4 cells separated by 3.0 - 7.5 deg walls)
        n_sub = int(rng.integers(2, 5)) if n_px >= 60 else 2
        if n_sub >= 2 and n_px >= 25:
            pick = rng.choice(n_px, size=n_sub, replace=False)
            sub_pts = np.column_stack([rows[pick], cols[pick]]).astype(np.float64)
            d2 = (rows[:, None] - sub_pts[None, :, 0]) ** 2 + (cols[:, None] - sub_pts[None, :, 1]) ** 2
            sub_ids = np.argmin(d2, axis=1)

            sub_axes = rng.normal(size=(n_sub, 3))
            sub_angles = rng.uniform(2.4, 4.4, size=n_sub) * rng.choice([-1.0, 1.0], size=n_sub)
            sub_angles[0] = abs(sub_angles[0])
            sub_angles[1] = -abs(sub_angles[1])
            q_px = _perturb_quats_by_axis_angle(q_px, sub_axes[sub_ids], sub_angles[sub_ids])

        q_px = _add_isotropic_noise(rng, q_px, sigma_deg=0.25)
        q_map[rows, cols] = q_px
        return

    # state == "def": heavily deformed grain (GOS > 5.0 deg, high KAM/GND, no >10 deg cliff)
    # Two orthogonal smooth curvature modes spanning ~11-16 deg end-to-end
    theta1 = rng.uniform(0.0, 2.0 * math.pi)
    u = nx_loc * math.cos(theta1) + ny_loc * math.sin(theta1)
    v = -nx_loc * math.sin(theta1) + ny_loc * math.cos(theta1)

    ax1 = rng.normal(size=3)
    ax2 = rng.normal(size=3)
    amp1 = rng.uniform(9.5, 13.0)
    amp2 = rng.uniform(4.5, 7.5)
    # Smooth quadratic + linear curvature keeps neighbor step small (<1.5 deg/px) while GOS ~ 6-8 deg
    ang1 = amp1 * (u + 0.25 * np.sin(2.5 * u))
    ang2 = amp2 * (v + 0.30 * (u * v))
    q_px = _perturb_quats_by_axis_angle(q_px, ax1, ang1)
    q_px = _perturb_quats_by_axis_angle(q_px, ax2, ang2)

    # Add moderate LAGB dislocation cells (3.0 - 5.5 deg) inside the deformed grain
    n_sub = int(rng.integers(3, 6)) if n_px >= 80 else 2
    if n_sub >= 2 and n_px >= 30:
        pick = rng.choice(n_px, size=n_sub, replace=False)
        sub_pts = np.column_stack([rows[pick], cols[pick]]).astype(np.float64)
        d2 = (rows[:, None] - sub_pts[None, :, 0]) ** 2 + (cols[:, None] - sub_pts[None, :, 1]) ** 2
        sub_ids = np.argmin(d2, axis=1)
        sub_axes = rng.normal(size=(n_sub, 3))
        sub_angles = rng.uniform(-2.6, 2.6, size=n_sub)
        q_px = _perturb_quats_by_axis_angle(q_px, sub_axes[sub_ids], sub_angles[sub_ids])

    q_px = _add_isotropic_noise(rng, q_px, sigma_deg=0.45)
    q_map[rows, cols] = q_px


def _inject_sigma3_twins(
    rng: np.random.Generator,
    q_map: np.ndarray,
    grain_map: np.ndarray,
    candidate_gids: list[int],
    n_twinned_grains: int,
    add_sigma9_intersections: int = 2,
) -> np.ndarray:
    """Inject sharp annealing Sigma-3 (60 deg <111>) twin lamellae into selected FCC grains.

    Returns a boolean mask of pixels modified as twin bands.
    """
    ny, nx = grain_map.shape
    yy, xx = np.indices((ny, nx), dtype=np.float64)
    twin_mask_all = np.zeros((ny, nx), dtype=bool)

    twin_axes = np.array([
        [1.0,  1.0,  1.0],
        [-1.0, 1.0,  1.0],
        [1.0, -1.0,  1.0],
        [1.0,  1.0, -1.0],
    ], dtype=np.float64)

    # Sort candidates by grain pixel area descending so twins land in roomy grains
    areas = [(int(np.sum(grain_map == gid)), gid) for gid in candidate_gids]
    areas.sort(reverse=True)
    selected = [gid for area, gid in areas if area >= 120][:n_twinned_grains]

    sigma9_done = 0
    for idx, gid in enumerate(selected):
        gmask = grain_map == gid
        rows, cols = np.nonzero(gmask)
        cy = float(np.mean(rows))
        cx = float(np.mean(cols))

        theta = rng.uniform(0.0, math.pi)
        s = (xx - cx) * math.cos(theta) + (yy - cy) * math.sin(theta)
        s_in = s[gmask]
        s_min, s_max = float(s_in.min()), float(s_in.max())
        s_span = s_max - s_min
        if s_span < 12.0:
            continue

        # Variant 1: 1 or 2 parallel twin lamellae
        ax_idx1 = int(rng.integers(0, 4))
        q_s3_1 = _axis_angle_to_quat(twin_axes[ax_idx1], 60.0)

        n_bands = 2 if (s_span >= 24.0 and rng.random() < 0.55) else 1
        band_mask1 = np.zeros((ny, nx), dtype=bool)
        if n_bands == 1:
            width = rng.uniform(4.2, min(8.5, s_span * 0.30))
            center = rng.uniform(-0.18 * s_span, 0.18 * s_span)
            band_mask1 = gmask & (np.abs(s - center) <= 0.5 * width)
        else:
            w1 = rng.uniform(3.6, min(6.2, s_span * 0.20))
            w2 = rng.uniform(3.4, min(5.8, s_span * 0.18))
            c1 = rng.uniform(-0.26 * s_span, -0.10 * s_span)
            c2 = rng.uniform(0.10 * s_span, 0.26 * s_span)
            band_mask1 = gmask & ((np.abs(s - c1) <= 0.5 * w1) | (np.abs(s - c2) <= 0.5 * w2))

        if int(np.sum(band_mask1)) >= 18:
            # Exact Sigma-3 misorientation relative to local parent grain orientation + realistic 0.12 deg noise
            q_twin1 = quat_mul(q_s3_1, q_map[band_mask1])
            q_twin1 = _add_isotropic_noise(rng, q_twin1, sigma_deg=0.12)
            q_map[band_mask1] = q_twin1
            twin_mask_all |= band_mask1

            # Optionally add a second intersecting twin variant on another {111} plane -> creates Sigma-9!
            if sigma9_done < add_sigma9_intersections and s_span >= 20.0:
                theta2 = theta + rng.uniform(0.75, 1.45)
                s2 = (xx - cx) * math.cos(theta2) + (yy - cy) * math.sin(theta2)
                w_cross = rng.uniform(3.8, min(6.0, s_span * 0.22))
                c_cross = rng.uniform(-0.12 * s_span, 0.12 * s_span)
                band_mask2 = gmask & (~band_mask1) & (np.abs(s2 - c_cross) <= 0.5 * w_cross)
                if int(np.sum(band_mask2)) >= 18:
                    ax_idx2 = (ax_idx1 + 1) % 4
                    q_s3_2 = _axis_angle_to_quat(twin_axes[ax_idx2], 60.0)
                    q_twin2 = quat_mul(q_s3_2, q_map[band_mask2])
                    q_twin2 = _add_isotropic_noise(rng, q_twin2, sigma_deg=0.12)
                    q_map[band_mask2] = q_twin2
                    twin_mask_all |= band_mask2
                    sigma9_done += 1

    return twin_mask_all


def _synthesize_quality_and_artifacts(
    rng: np.random.Generator,
    q_map: np.ndarray,
    phase: np.ndarray,
    phases: dict[int, PhaseInfo],
    state_map: np.ndarray,
    twin_mask: np.ndarray,
    zero_frac: float = 0.03,
    wild_spike_frac: float = 0.004,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize realistic BC, BS, MAD, Bands, Error plus boundary zero solutions and wild spikes.

    state_map: int8 array (0=rex, 1=sub, 2=def)
    Returns (phase, q_map, bc, bs, mad, bands, error).
    """
    ny, nx = phase.shape

    # Compute neighbor misorientations (horizontal and vertical edges) for boundary detection
    laue = phases[next(iter(phases))].laue_group if len(phases) == 1 else 11
    h_ang = disorientation_angle(q_map[:-1, :], q_map[1:, :], laue_group=laue)
    v_ang = disorientation_angle(q_map[:, :-1], q_map[:, 1:], laue_group=laue)

    h_pb = phase[:-1, :] != phase[1:, :]
    v_pb = phase[:, :-1] != phase[:, 1:]

    # Classify boundary pixel indicators
    hagb_px = np.zeros((ny, nx), dtype=np.float64)
    twin_px = np.zeros((ny, nx), dtype=np.float64)
    lagb_px = np.zeros((ny, nx), dtype=np.float64)
    pb_px = np.zeros((ny, nx), dtype=np.float64)

    h_twin = (~h_pb) & (h_ang >= 55.0) & (twin_mask[:-1, :] ^ twin_mask[1:, :])
    v_twin = (~v_pb) & (v_ang >= 55.0) & (twin_mask[:, :-1] ^ twin_mask[:, 1:])

    h_hagb = (~h_pb) & (h_ang >= 15.0) & (~h_twin)
    v_hagb = (~v_pb) & (v_ang >= 15.0) & (~v_twin)

    h_lagb = (~h_pb) & (h_ang >= 2.0) & (h_ang < 15.0)
    v_lagb = (~v_pb) & (v_ang >= 2.0) & (v_ang < 15.0)

    for mask_h, mask_v, target in [
        (h_hagb, v_hagb, hagb_px),
        (h_twin, v_twin, twin_px),
        (h_lagb, v_lagb, lagb_px),
        (h_pb, v_pb, pb_px),
    ]:
        target[:-1, :] = np.maximum(target[:-1, :], mask_h.astype(np.float64))
        target[1:, :] = np.maximum(target[1:, :], mask_h.astype(np.float64))
        target[:, :-1] = np.maximum(target[:, :-1], mask_v.astype(np.float64))
        target[:, 1:] = np.maximum(target[:, 1:], mask_v.astype(np.float64))

    # Smooth boundary profiles so Band Contrast dips softly like real Kikuchi patterns
    hagb_smooth = gaussian_filter(hagb_px, sigma=0.75)
    twin_smooth = gaussian_filter(twin_px, sigma=0.65)
    lagb_smooth = gaussian_filter(lagb_px, sigma=0.75)
    pb_smooth = gaussian_filter(pb_px, sigma=0.80)

    # Base BC depends on deformation state (recrystallized brightest, deformed darker)
    bc = np.where(state_map == 0, 198.0, np.where(state_map == 1, 174.0, 146.0))
    # Add subtle orientation-dependent grain contrast + pixel noise
    bc += 14.0 * (q_map[..., 0] - 0.5)
    bc += rng.normal(0.0, 4.5, size=(ny, nx))
    bc -= 78.0 * np.clip(hagb_smooth * 1.45, 0.0, 1.0)
    bc -= 86.0 * np.clip(pb_smooth * 1.45, 0.0, 1.0)
    bc -= 46.0 * np.clip(twin_smooth * 1.40, 0.0, 1.0)
    bc -= 22.0 * np.clip(lagb_smooth * 1.35, 0.0, 1.0)
    bc = np.clip(bc, 18.0, 248.0).astype(np.float32)

    # Band Slope correlated with BC
    bs = np.clip(0.46 * bc + rng.normal(0.0, 4.0, size=(ny, nx)), 8.0, 190.0).astype(np.float32)

    # MAD in realistic range 0.20 - 1.20 deg
    mad = np.where(state_map == 0, 0.34, np.where(state_map == 1, 0.54, 0.78))
    mad += 0.32 * np.clip(hagb_smooth + pb_smooth, 0.0, 1.0)
    mad += 0.14 * np.clip(twin_smooth + lagb_smooth, 0.0, 1.0)
    mad += rng.normal(0.0, 0.07, size=(ny, nx))
    mad = np.clip(mad, 0.18, 1.22).astype(np.float32)

    # Bands (8..11 in clean interiors, 6..8 near boundaries)
    bands_f = 10.2 - 2.2 * np.clip(hagb_smooth + pb_smooth, 0.0, 1.0) - 0.8 * (state_map == 2)
    bands_f += rng.normal(0.0, 0.45, size=(ny, nx))
    bands = np.clip(np.rint(bands_f), 5, 12).astype(np.int16)
    error = np.zeros((ny, nx), dtype=np.int16)

    # --- Inject zero solutions (~3%), concentrated along grain/phase boundaries ---
    n_total = ny * nx
    n_zero = int(round(zero_frac * n_total))
    if n_zero > 0:
        # Higher sampling weight on HAGB / phase boundaries & deformed areas; protect twin cores
        weights = (
            0.04
            + 5.5 * (hagb_px > 0.5)
            + 7.5 * (pb_px > 0.5)
            + 0.9 * (twin_px > 0.5)
            + 0.45 * (state_map == 2)
        )
        # Triple junctions (high local boundary density) get extra weight
        gb_density = gaussian_filter(((hagb_px + pb_px) > 0.5).astype(np.float64), sigma=1.2)
        weights += 6.0 * (gb_density > 0.45)
        weights = np.maximum(weights, 1e-4)
        prob = weights.ravel() / float(np.sum(weights))
        zero_flat = rng.choice(n_total, size=min(n_zero, n_total), replace=False, p=prob)
        zr, zc = np.unravel_index(zero_flat, (ny, nx))
        phase[zr, zc] = 0
        q_map[zr, zc] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        mad[zr, zc] = 0.0
        bands[zr, zc] = 0
        error[zr, zc] = 3
        bc[zr, zc] = rng.uniform(22.0, 62.0, size=zr.size).astype(np.float32)
        bs[zr, zc] = 0.0

    # --- Inject isolated single-pixel wild spikes (~0.4%) ---
    n_spikes = int(round(wild_spike_frac * n_total))
    if n_spikes > 0 and ny >= 5 and nx >= 5:
        # Eligible: interior pixel (not on map border, not boundary, all 8 neighbors indexed)
        indexed = phase > 0
        all_nbr_idx = (
            indexed[1:-1, 1:-1]
            & indexed[:-2, :-2] & indexed[:-2, 1:-1] & indexed[:-2, 2:]
            & indexed[1:-1, :-2] & indexed[1:-1, 2:]
            & indexed[2:, :-2] & indexed[2:, 1:-1] & indexed[2:, 2:]
        )
        interior_ok = np.zeros((ny, nx), dtype=bool)
        interior_ok[1:-1, 1:-1] = all_nbr_idx & (hagb_px[1:-1, 1:-1] < 0.5) & (pb_px[1:-1, 1:-1] < 0.5)
        cand_r, cand_c = np.nonzero(interior_ok)
        if cand_r.size > 0:
            order = rng.permutation(cand_r.size)
            used = np.zeros((ny, nx), dtype=bool)
            placed = 0
            for k in order:
                if placed >= n_spikes:
                    break
                r, c = int(cand_r[k]), int(cand_c[k])
                # Enforce non-adjacency so every wild spike is strictly isolated
                if np.any(used[r - 1 : r + 2, c - 1 : c + 2]):
                    continue
                q_orig = q_map[r, c]
                # Draw a random orientation at least 25 deg away from neighbors
                for _ in range(12):
                    q_rand = _random_unit_quats(rng, 1)[0]
                    if float(disorientation_angle(q_orig, q_rand, laue_group=laue)) >= 25.0:
                        q_map[r, c] = q_rand
                        break
                mad[r, c] = float(rng.uniform(1.05, 1.38))
                bc[r, c] = float(rng.uniform(105.0, 145.0))
                bands[r, c] = int(rng.integers(5, 8))
                used[r, c] = True
                placed += 1

    return phase, q_map, bc, bs, mad, bands, error


# ---------------------------------------------------------------------------
# Preset generators
# ---------------------------------------------------------------------------

def _gen_fcc_hea_twins(nx: int, ny: int, step_um: float, seed: int) -> EBSDDataset:
    rng = np.random.default_rng(seed)

    phases = {
        1: PhaseInfo(
            phase_id=1,
            name="CoCrFeMnNi-FCC",
            a=3.590,
            b=3.590,
            c=3.590,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            laue_group=11,
            space_group=225,
            comment="FCC Cantor HEA with Sigma-3 annealing twins",
            color=DEFAULT_PHASE_COLORS[0],
        )
    }

    scale = (nx * ny) / float(220 * 160)
    n_grains = max(8, int(round(38 * scale)))
    grain_map, _ = _build_voronoi_grains(rng, ny, nx, n_grains, x_scale=1.0, warp_amp=2.2)

    q_grains = _random_unit_quats(rng, n_grains)
    q_map = np.empty((ny, nx, 4), dtype=np.float64)
    state_map = np.zeros((ny, nx), dtype=np.int8)
    yy, xx = np.indices((ny, nx), dtype=np.float64)

    # Assign states: ~40% recrystallized, ~45% substructured (LAGB subgrains), ~15% deformed
    perm = rng.permutation(n_grains)
    n_rex = max(1, int(round(0.40 * n_grains)))
    n_def = max(1, int(round(0.15 * n_grains)))
    n_sub = max(0, n_grains - n_rex - n_def)

    grain_states: dict[int, str] = {}
    for gid in perm[:n_rex]:
        grain_states[int(gid)] = "rex"
    for gid in perm[n_rex : n_rex + n_sub]:
        grain_states[int(gid)] = "sub"
    for gid in perm[n_rex + n_sub :]:
        grain_states[int(gid)] = "def"

    state_code = {"rex": 0, "sub": 1, "def": 2}
    for gid in range(n_grains):
        gmask = grain_map == gid
        st = grain_states[gid]
        state_map[gmask] = state_code[st]
        _apply_deformation_to_grain(rng, q_map, gmask, q_grains[gid], st, yy, xx)

    # Inject sharp Sigma-3 annealing twin lamellae inside ~10 grains (prefer rex grains first)
    n_twinned = max(2, int(round(10 * scale)))
    rex_gids = [g for g, st in grain_states.items() if st == "rex"]
    sub_gids = [g for g, st in grain_states.items() if st == "sub"]
    twin_candidates = rex_gids if len(rex_gids) >= n_twinned else (rex_gids + sub_gids)
    if len(twin_candidates) < n_twinned:
        twin_candidates = list(range(n_grains))
    twin_mask = _inject_sigma3_twins(
        rng, q_map, grain_map, twin_candidates, n_twinned_grains=n_twinned, add_sigma9_intersections=2
    )
    # Twins are recrystallized annealing twins (clean interior)
    state_map[twin_mask] = 0

    phase = np.ones((ny, nx), dtype=np.int16)
    phase, q_map, bc, bs, mad, bands, error = _synthesize_quality_and_artifacts(
        rng, q_map, phase, phases, state_map, twin_mask, zero_frac=0.03, wild_spike_frac=0.004
    )

    euler = quat_to_euler(q_map).astype(np.float32)
    zero_mask = phase == 0
    euler[zero_mask] = 0.0

    return EBSDDataset(
        nx=nx,
        ny=ny,
        x_step=float(step_um),
        y_step=float(step_um),
        phases=phases,
        phase=phase,
        euler1=euler[..., 0].copy(),
        euler2=euler[..., 1].copy(),
        euler3=euler[..., 2].copy(),
        bc=bc,
        bs=bs,
        mad=mad,
        bands=bands,
        error=error,
        file_path="",
        project="CoCrFeMnNi_HEA_Twins",
        author="OpenCrystal Synthetic",
        job_mode="Grid",
        history=[f"Generated synthetic preset 'fcc_hea_twins' ({nx}×{ny}, step={step_um:g} µm, seed={seed})"],
    )


def _gen_dual_phase_steel(nx: int, ny: int, step_um: float, seed: int) -> EBSDDataset:
    rng = np.random.default_rng(seed)

    phases = {
        1: PhaseInfo(
            phase_id=1,
            name="Fe-BCC",
            a=2.870,
            b=2.870,
            c=2.870,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            laue_group=11,
            space_group=229,
            comment="Ferrite / Martensite BCC",
            color=DEFAULT_PHASE_COLORS[0],
        ),
        2: PhaseInfo(
            phase_id=2,
            name="Fe-FCC",
            a=3.590,
            b=3.590,
            c=3.590,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            laue_group=11,
            space_group=225,
            comment="Austenite FCC",
            color=DEFAULT_PHASE_COLORS[1],
        ),
    }

    scale = (nx * ny) / float(220 * 160)
    n_grains = max(10, int(round(44 * scale)))
    grain_map, _ = _build_voronoi_grains(rng, ny, nx, n_grains, x_scale=1.0, warp_amp=2.4)

    q_grains = _random_unit_quats(rng, n_grains)
    q_map = np.empty((ny, nx, 4), dtype=np.float64)
    phase = np.ones((ny, nx), dtype=np.int16)
    state_map = np.zeros((ny, nx), dtype=np.int8)
    yy, xx = np.indices((ny, nx), dtype=np.float64)

    # Greedily assign grains to BCC (~55% area) vs FCC (~45% area)
    order = rng.permutation(n_grains)
    target_bcc = int(round(0.55 * nx * ny))
    bcc_area = 0
    fcc_gids: list[int] = []
    bcc_gids: list[int] = []
    for gid in order:
        g_area = int(np.sum(grain_map == gid))
        if bcc_area < target_bcc:
            bcc_gids.append(int(gid))
            bcc_area += g_area
        else:
            fcc_gids.append(int(gid))

    # BCC grains: high local misorientation (mostly substructured & deformed martensite/ferrite)
    for idx, gid in enumerate(bcc_gids):
        gmask = grain_map == gid
        phase[gmask] = 1
        st = "def" if (idx % 3 == 0) else "sub"
        state_map[gmask] = 2 if st == "def" else 1
        _apply_deformation_to_grain(rng, q_map, gmask, q_grains[gid], st, yy, xx)

    # FCC grains: predominantly recrystallized / lightly substructured austenite with twins
    for idx, gid in enumerate(fcc_gids):
        gmask = grain_map == gid
        phase[gmask] = 2
        st = "rex" if (idx % 3 != 0) else "sub"
        state_map[gmask] = 0 if st == "rex" else 1
        _apply_deformation_to_grain(rng, q_map, gmask, q_grains[gid], st, yy, xx)

    # Inject Sigma-3 annealing twins inside ~40% of FCC austenite grains
    n_fcc_twins = max(2, int(round(0.45 * len(fcc_gids))))
    twin_mask = _inject_sigma3_twins(
        rng, q_map, grain_map, fcc_gids, n_twinned_grains=n_fcc_twins, add_sigma9_intersections=1
    )
    state_map[twin_mask] = 0

    phase, q_map, bc, bs, mad, bands, error = _synthesize_quality_and_artifacts(
        rng, q_map, phase, phases, state_map, twin_mask, zero_frac=0.03, wild_spike_frac=0.0035
    )

    euler = quat_to_euler(q_map).astype(np.float32)
    euler[phase == 0] = 0.0

    return EBSDDataset(
        nx=nx,
        ny=ny,
        x_step=float(step_um),
        y_step=float(step_um),
        phases=phases,
        phase=phase,
        euler1=euler[..., 0].copy(),
        euler2=euler[..., 1].copy(),
        euler3=euler[..., 2].copy(),
        bc=bc,
        bs=bs,
        mad=mad,
        bands=bands,
        error=error,
        file_path="",
        project="DualPhase_Steel_BCC_FCC",
        author="OpenCrystal Synthetic",
        job_mode="Grid",
        history=[f"Generated synthetic preset 'dual_phase_steel' ({nx}×{ny}, step={step_um:g} µm, seed={seed})"],
    )


def _gen_textured_bcc_rolled(nx: int, ny: int, step_um: float, seed: int) -> EBSDDataset:
    rng = np.random.default_rng(seed)

    phases = {
        1: PhaseInfo(
            phase_id=1,
            name="Fe-BCC",
            a=2.870,
            b=2.870,
            c=2.870,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            laue_group=11,
            space_group=229,
            comment="Cold-rolled BCC steel (gamma + alpha fiber)",
            color=DEFAULT_PHASE_COLORS[0],
        )
    }

    scale = (nx * ny) / float(220 * 160)
    n_grains = max(10, int(round(42 * scale)))
    # Elongated pancake grains along RD (X-axis)
    grain_map, _ = _build_voronoi_grains(rng, ny, nx, n_grains, x_scale=0.48, warp_amp=1.8)

    # Sample rolling texture orientations:
    # - ~50% gamma-fiber: {111}//ND -> Bunge (phi1 in [0, 360), Phi = 54.7356 deg, phi2 = 45 deg)
    # - ~40% alpha-fiber: <110>//RD -> Bunge (phi1 = 0 or 180 deg, Phi in [0, 55 deg], phi2 = 45 deg)
    # - ~10% random background
    q_grains = np.empty((n_grains, 4), dtype=np.float64)
    gamma_Phi = math.degrees(math.acos(1.0 / math.sqrt(3.0)))  # 54.73561 deg

    for gid in range(n_grains):
        u = rng.random()
        if u < 0.50:
            # Gamma-fiber {111}//ND
            e = np.array([
                rng.uniform(0.0, 360.0),
                gamma_Phi + rng.normal(0.0, 4.0),
                45.0 + rng.normal(0.0, 4.0),
            ], dtype=np.float64)
            e[1] = float(np.clip(e[1], 1.0, 179.0))
            q0 = euler_to_quat(e)
            q_grains[gid] = _add_isotropic_noise(rng, q0, sigma_deg=3.5)
        elif u < 0.90:
            # Alpha-fiber <110>//RD (concentrated near {001}<110> to {112}<110> and {111}<110>)
            phi1_base = 0.0 if rng.random() < 0.5 else 180.0
            e = np.array([
                phi1_base + rng.normal(0.0, 4.0),
                rng.uniform(4.0, 56.0),
                45.0 + rng.normal(0.0, 4.0),
            ], dtype=np.float64)
            q0 = euler_to_quat(e)
            q_grains[gid] = _add_isotropic_noise(rng, q0, sigma_deg=3.5)
        else:
            q_grains[gid] = _random_unit_quats(rng, 1)[0]

    q_map = np.empty((ny, nx, 4), dtype=np.float64)
    state_map = np.zeros((ny, nx), dtype=np.int8)
    yy, xx = np.indices((ny, nx), dtype=np.float64)

    # Cold-rolled steel: predominantly substructured (~55%) and deformed (~35%), minor rex (~10%)
    perm = rng.permutation(n_grains)
    n_def = max(1, int(round(0.35 * n_grains)))
    n_rex = max(1, int(round(0.10 * n_grains)))
    n_sub = max(0, n_grains - n_def - n_rex)

    for gid in perm[:n_def]:
        gmask = grain_map == gid
        state_map[gmask] = 2
        _apply_deformation_to_grain(rng, q_map, gmask, q_grains[gid], "def", yy, xx)
    for gid in perm[n_def : n_def + n_sub]:
        gmask = grain_map == gid
        state_map[gmask] = 1
        _apply_deformation_to_grain(rng, q_map, gmask, q_grains[gid], "sub", yy, xx)
    for gid in perm[n_def + n_sub :]:
        gmask = grain_map == gid
        state_map[gmask] = 0
        _apply_deformation_to_grain(rng, q_map, gmask, q_grains[gid], "rex", yy, xx)

    phase = np.ones((ny, nx), dtype=np.int16)
    twin_mask = np.zeros((ny, nx), dtype=bool)
    phase, q_map, bc, bs, mad, bands, error = _synthesize_quality_and_artifacts(
        rng, q_map, phase, phases, state_map, twin_mask, zero_frac=0.03, wild_spike_frac=0.0035
    )

    euler = quat_to_euler(q_map).astype(np.float32)
    euler[phase == 0] = 0.0

    return EBSDDataset(
        nx=nx,
        ny=ny,
        x_step=float(step_um),
        y_step=float(step_um),
        phases=phases,
        phase=phase,
        euler1=euler[..., 0].copy(),
        euler2=euler[..., 1].copy(),
        euler3=euler[..., 2].copy(),
        bc=bc,
        bs=bs,
        mad=mad,
        bands=bands,
        error=error,
        file_path="",
        project="Rolled_BCC_Steel_Texture",
        author="OpenCrystal Synthetic",
        job_mode="Grid",
        history=[f"Generated synthetic preset 'textured_bcc_rolled' ({nx}×{ny}, step={step_um:g} µm, seed={seed})"],
    )


def generate_synthetic_ctf(
    kind: str = "fcc_hea_twins",
    nx: int = 220,
    ny: int = 160,
    step_um: float = 0.5,
    seed: int = 42,
) -> EBSDDataset:
    """Generate a realistic synthetic EBSDDataset for demonstration and testing.

    Parameters
    ----------
    kind : str
        Preset name: 'fcc_hea_twins', 'dual_phase_steel', or 'textured_bcc_rolled'.
    nx, ny : int
        Scan grid dimensions in pixels.
    step_um : float
        Pixel step size in micrometers.
    seed : int
        Random number generator seed for deterministic output.

    Returns
    -------
    EBSDDataset
        Fully populated gridded EBSD dataset ready for analysis or write_ctf export.
    """
    nx = int(nx)
    ny = int(ny)
    if nx < 8 or ny < 8:
        raise ValueError(f"Scan dimensions must be at least 8x8, got {nx}x{ny}")
    if step_um <= 0.0:
        raise ValueError(f"step_um must be positive, got {step_um}")

    preset = kind.strip().lower()
    if preset == "fcc_hea_twins":
        return _gen_fcc_hea_twins(nx=nx, ny=ny, step_um=step_um, seed=seed)
    if preset == "dual_phase_steel":
        return _gen_dual_phase_steel(nx=nx, ny=ny, step_um=step_um, seed=seed)
    if preset == "textured_bcc_rolled":
        return _gen_textured_bcc_rolled(nx=nx, ny=ny, step_um=step_um, seed=seed)

    raise ValueError(
        f"Unknown synthetic preset '{kind}'. "
        "Expected one of: 'fcc_hea_twins', 'dual_phase_steel', 'textured_bcc_rolled'."
    )
