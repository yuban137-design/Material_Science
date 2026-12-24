"""Vectorized grain reconstruction, GROD/GOS analysis, and exact cubic CSL boundary detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .crystallography import (
    disorientation_angle,
    euler_to_quat,
    get_symmetry_quats,
    quat_conj,
    quat_mul,
    quat_to_euler,
)
from .dataset import EBSDDataset


# Exact cubic Coincidence Site Lattice (CSL) disorientation definitions (Sigma 3..29).
# Each entry maps Sigma (int) to a list of distinct crystallographic variants (e.g. a/b),
# each having its ideal disorientation angle (degrees) and rotation axis in the cubic FZ.
CSL_DEFINITIONS: dict[int, list[dict[str, Any]]] = {
    3: [
        {"label": "Σ3", "angle_deg": 60.0, "axis": (1, 1, 1)},
    ],
    5: [
        {"label": "Σ5", "angle_deg": float(2.0 * np.degrees(np.arctan(1.0 / 3.0))), "axis": (1, 0, 0)},
    ],
    7: [
        {"label": "Σ7", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(3.0) / 5.0))), "axis": (1, 1, 1)},
    ],
    9: [
        {"label": "Σ9", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(2.0) / 4.0))), "axis": (1, 1, 0)},
    ],
    11: [
        {"label": "Σ11", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(2.0) / 3.0))), "axis": (1, 1, 0)},
    ],
    13: [
        {"label": "Σ13a", "angle_deg": float(2.0 * np.degrees(np.arctan(1.0 / 5.0))), "axis": (1, 0, 0)},
        {"label": "Σ13b", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(3.0) / 7.0))), "axis": (1, 1, 1)},
    ],
    15: [
        {"label": "Σ15", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(5.0) / 5.0))), "axis": (2, 1, 0)},
    ],
    17: [
        {"label": "Σ17a", "angle_deg": float(2.0 * np.degrees(np.arctan(1.0 / 4.0))), "axis": (1, 0, 0)},
        {"label": "Σ17b", "angle_deg": float(2.0 * np.degrees(np.arctan(3.0 / 5.0))), "axis": (2, 2, 1)},
    ],
    19: [
        {"label": "Σ19a", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(2.0) / 6.0))), "axis": (1, 1, 0)},
        {"label": "Σ19b", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(3.0) / 4.0))), "axis": (1, 1, 1)},
    ],
    21: [
        {"label": "Σ21a", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(3.0) / 9.0))), "axis": (1, 1, 1)},
        {"label": "Σ21b", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(6.0) / 6.0))), "axis": (2, 1, 1)},
    ],
    25: [
        {"label": "Σ25a", "angle_deg": float(2.0 * np.degrees(np.arctan(1.0 / 7.0))), "axis": (1, 0, 0)},
        {"label": "Σ25b", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(19.0) / 9.0))), "axis": (3, 3, 1)},
    ],
    27: [
        {"label": "Σ27a", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(2.0) / 5.0))), "axis": (1, 1, 0)},
        {"label": "Σ27b", "angle_deg": float(2.0 * np.degrees(np.arctan(np.sqrt(5.0) / 7.0))), "axis": (2, 1, 0)},
    ],
    29: [
        {"label": "Σ29a", "angle_deg": float(2.0 * np.degrees(np.arctan(2.0 / 5.0))), "axis": (1, 0, 0)},
        {"label": "Σ29b", "angle_deg": float(2.0 * np.degrees(np.arctan(3.0 / 7.0))), "axis": (2, 2, 1)},
    ],
}

# Lazy cache of deduplicated cubic double-coset quaternions:
# sigma -> (coset_quats (K, 4) float64, ideal_angles_deg tuple[float, ...])
_CSL_COSET_CACHE: dict[int, tuple[np.ndarray, tuple[float, ...]]] = {}


def _canonicalize_quats(q: np.ndarray) -> np.ndarray:
    """Normalize quaternions and fix antipodal sign so the first nonzero component is positive."""
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    out = q / norms
    nz = np.abs(out) > 1e-7
    first_nz = np.argmax(nz, axis=-1)
    flat_out = out.reshape(-1, 4)
    flat_idx = first_nz.reshape(-1)
    signs = np.where(flat_out[np.arange(flat_out.shape[0]), flat_idx] < 0.0, -1.0, 1.0)
    return (flat_out * signs[:, None]).reshape(out.shape)


def _get_cubic_csl_coset(sigma: int) -> tuple[np.ndarray, tuple[float, ...]]:
    """Return cached deduplicated S * q_csl * S U S * q_csl^* * S quaternions for a cubic Sigma."""
    if sigma in _CSL_COSET_CACHE:
        return _CSL_COSET_CACHE[sigma]
    if sigma not in CSL_DEFINITIONS:
        raise ValueError(
            f"Unsupported cubic CSL Sigma={sigma}. Supported: {sorted(CSL_DEFINITIONS.keys())}"
        )

    sym = np.asarray(get_symmetry_quats(11), dtype=np.float64)  # (24, 4)
    chunks: list[np.ndarray] = []
    ideal_angles: list[float] = []

    for entry in CSL_DEFINITIONS[sigma]:
        angle_deg = float(entry["angle_deg"])
        ideal_angles.append(angle_deg)
        axis = np.asarray(entry["axis"], dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        half = 0.5 * np.deg2rad(angle_deg)
        q_csl = np.array(
            [np.cos(half), axis[0] * np.sin(half), axis[1] * np.sin(half), axis[2] * np.sin(half)],
            dtype=np.float64,
        )
        for q_base in (q_csl, quat_conj(q_csl)):
            sq = quat_mul(sym, np.broadcast_to(q_base, sym.shape))  # (24, 4)
            sqs = quat_mul(sq[:, None, :], sym[None, :, :]).reshape(-1, 4)  # (576, 4)
            chunks.append(sqs)

    all_q = _canonicalize_quats(np.vstack(chunks))
    key = np.round(all_q, 6) + 0.0  # avoid -0.0 vs +0.0 mismatches
    _, uniq_idx = np.unique(key, axis=0, return_index=True)
    coset = np.ascontiguousarray(all_q[np.sort(uniq_idx)], dtype=np.float64)
    result = (coset, tuple(ideal_angles))
    _CSL_COSET_CACHE[sigma] = result
    return result


def _hsv_to_rgb_array(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized HSV [0, 1] -> RGB uint8 [0, 255]."""
    h6 = (h % 1.0) * 6.0
    i = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


@dataclass
class GrainResult:
    """Results of EBSD grain reconstruction, GROD, and GOS calculations."""

    grain_id_map: np.ndarray        # int32, shape (ny, nx), 0=unindexed/below min_pixels, 1..N=grain ids
    grain_ids: np.ndarray           # int32, 1..N
    grain_phase: np.ndarray         # int16, length N
    grain_area_px: np.ndarray       # int32, length N
    grain_area_um2: np.ndarray      # float64, length N
    grain_ecd_um: np.ndarray        # float64, length N; 2 * sqrt(Area / pi)
    grain_aspect_ratio: np.ndarray  # float64, length N; PCA major/minor axis ratio >= 1.0
    grain_centroid_yx: np.ndarray   # float64, shape (N, 2) in pixel (row, col) coordinates
    grain_mean_quat: np.ndarray     # float64, shape (N, 4)
    grain_mean_euler: np.ndarray    # float32, shape (N, 3) degrees
    grain_gos: np.ndarray           # float32, length N, degrees
    grod_map: np.ndarray            # float32, shape (ny, nx), NaN where grain_id == 0
    gos_map: np.ndarray             # float32, shape (ny, nx), NaN where grain_id == 0
    n_grains: int
    threshold_deg: float
    min_pixels: int

    def unique_grain_rgb(self, seed: int = 42) -> np.ndarray:
        """Return (ny, nx, 3) uint8 unique-grain color map with black (0, 0, 0) where grain_id == 0."""
        ny, nx = self.grain_id_map.shape
        lut = np.zeros((self.n_grains + 1, 3), dtype=np.uint8)
        if self.n_grains > 0:
            rng = np.random.default_rng(seed)
            # Golden-ratio spaced hues shuffled by seed for vivid, distinct grain colors
            golden = 0.6180339887498949
            hues = (rng.random() + np.arange(self.n_grains, dtype=np.float64) * golden) % 1.0
            rng.shuffle(hues)
            sats = rng.uniform(0.55, 0.90, size=self.n_grains)
            vals = rng.uniform(0.62, 0.95, size=self.n_grains)
            lut[1:] = _hsv_to_rgb_array(hues, sats, vals)
        rgb = lut[self.grain_id_map]
        return np.ascontiguousarray(rgb.reshape(ny, nx, 3), dtype=np.uint8)

    def summary_stats(self) -> dict[str, float | int]:
        """Compute summary grain size and orientation spread statistics (including ASTM E112 G)."""
        if self.n_grains == 0 or self.grain_area_um2.size == 0:
            return {
                "n_grains": 0,
                "mean_ecd_um": 0.0,
                "area_weighted_ecd_um": 0.0,
                "median_ecd_um": 0.0,
                "astm_g": 0.0,
                "mean_aspect_ratio": 0.0,
                "mean_gos_deg": 0.0,
            }

        total_area = float(np.sum(self.grain_area_um2))
        mean_area_um2 = total_area / float(self.n_grains)
        mean_ecd = float(np.mean(self.grain_ecd_um))
        area_weighted_ecd = (
            float(np.sum(self.grain_area_um2 * self.grain_ecd_um) / total_area)
            if total_area > 0.0
            else 0.0
        )
        median_ecd = float(np.median(self.grain_ecd_um))
        # ASTM E112: n = 2^(G - 1) grains per sq in at 100x (= 0.064516 mm^2 = 64516 um^2)
        astm_g = float(1.0 + np.log2(64516.0 / mean_area_um2)) if mean_area_um2 > 0.0 else 0.0
        mean_aspect = float(np.mean(self.grain_aspect_ratio))
        mean_gos = float(np.mean(self.grain_gos))

        return {
            "n_grains": int(self.n_grains),
            "mean_ecd_um": mean_ecd,
            "area_weighted_ecd_um": area_weighted_ecd,
            "median_ecd_um": median_ecd,
            "astm_g": astm_g,
            "mean_aspect_ratio": mean_aspect,
            "mean_gos_deg": mean_gos,
        }


def _dataset_quaternions(dataset: EBSDDataset) -> np.ndarray:
    """Compute (ny, nx, 4) float64 unit quaternions for indexed pixels (identity where unindexed)."""
    ny, nx = dataset.shape
    quats = np.zeros((ny, nx, 4), dtype=np.float64)
    quats[..., 0] = 1.0
    indexed = dataset.phase > 0
    if np.any(indexed):
        eulers = np.stack(
            [dataset.euler1[indexed], dataset.euler2[indexed], dataset.euler3[indexed]],
            axis=-1,
        )
        quats[indexed] = euler_to_quat(eulers)
    return quats


def _phase_laue_group(dataset: EBSDDataset, phase_id: int) -> int:
    info = dataset.phases.get(int(phase_id))
    return int(info.laue_group) if info is not None else 11


def _pair_disorientations(
    phase_a: np.ndarray,
    phase_b: np.ndarray,
    q_a: np.ndarray,
    q_b: np.ndarray,
    dataset: EBSDDataset,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute disorientation angles (deg) for all same-phase indexed pixel pairs.

    Returns
    -------
    angles : float32 array with same shape as phase_a, NaN where unindexed or different phase
    same_phase : bool array where both pixels are indexed and have identical phase_id
    """
    same_phase = (phase_a > 0) & (phase_a == phase_b)
    angles = np.full(phase_a.shape, np.nan, dtype=np.float32)
    if not np.any(same_phase):
        return angles, same_phase

    unique_pids = np.unique(phase_a[same_phase])
    for pid in unique_pids:
        pid_int = int(pid)
        lg = _phase_laue_group(dataset, pid_int)
        mask = same_phase & (phase_a == pid_int)
        ang = disorientation_angle(q_a[mask], q_b[mask], laue_group=lg)
        angles[mask] = np.asarray(ang, dtype=np.float32)

    return angles, same_phase


def _batched_markley_mean(
    q_sorted: np.ndarray,
    gid_0: np.ndarray,
    offsets: np.ndarray,
    counts: np.ndarray,
    grain_laue: np.ndarray,
) -> np.ndarray:
    """Compute exact symmetry-aligned Markley mean quaternions for all grains simultaneously."""
    n_grains = counts.size
    m_pix = q_sorted.shape[0]
    pix_laue = grain_laue[gid_0]
    unique_laue = np.unique(grain_laue)

    # Initial reference orientation per grain: median-index pixel inside each grain
    mid_idx = offsets[:-1] + (counts // 2)
    q_mean = q_sorted[mid_idx].copy()

    def _align_and_average(q_ref_grains: np.ndarray) -> np.ndarray:
        q_aligned = np.empty_like(q_sorted)
        for lg in unique_laue:
            lg_int = int(lg)
            sym = np.asarray(get_symmetry_quats(lg_int), dtype=np.float64)  # (N_sym, 4)
            pmask = pix_laue == lg_int
            idx = np.flatnonzero(pmask)
            # Chunk dot-product alignment to bound peak memory on large scans
            chunk_size = 100_000
            for start in range(0, idx.size, chunk_size):
                sl = idx[start : start + chunk_size]
                q_p = q_sorted[sl]
                q_r = q_ref_grains[gid_0[sl]]
                # dot(s * q_p, q_r) == dot(s, q_r * q_p^*)
                p = quat_mul(q_r, quat_conj(q_p))
                dots = p @ sym.T  # (C, N_sym)
                best_k = np.argmax(np.abs(dots), axis=1)
                q_aligned[sl] = quat_mul(sym[best_k], q_p)

        # Accumulate 4x4 symmetric outer-product matrices per grain via reduceat
        q0 = q_aligned[:, 0]
        q1 = q_aligned[:, 1]
        q2 = q_aligned[:, 2]
        q3 = q_aligned[:, 3]
        upper = np.column_stack(
            [
                q0 * q0,
                q0 * q1,
                q0 * q2,
                q0 * q3,
                q1 * q1,
                q1 * q2,
                q1 * q3,
                q2 * q2,
                q2 * q3,
                q3 * q3,
            ]
        )
        sums = np.add.reduceat(upper, offsets[:-1], axis=0)  # (N, 10)

        mats = np.empty((n_grains, 4, 4), dtype=np.float64)
        mats[:, 0, 0] = sums[:, 0]
        mats[:, 0, 1] = mats[:, 1, 0] = sums[:, 1]
        mats[:, 0, 2] = mats[:, 2, 0] = sums[:, 2]
        mats[:, 0, 3] = mats[:, 3, 0] = sums[:, 3]
        mats[:, 1, 1] = sums[:, 4]
        mats[:, 1, 2] = mats[:, 2, 1] = sums[:, 5]
        mats[:, 1, 3] = mats[:, 3, 1] = sums[:, 6]
        mats[:, 2, 2] = sums[:, 7]
        mats[:, 2, 3] = mats[:, 3, 2] = sums[:, 8]
        mats[:, 3, 3] = sums[:, 9]

        _, eigvecs = np.linalg.eigh(mats)
        avg = eigvecs[:, :, -1]
        # Single-pixel grains keep exact quaternion without eigen numerical drift
        single = counts == 1
        if np.any(single):
            avg[single] = q_sorted[offsets[:-1][single]]
        return _canonicalize_quats(avg)

    # Two passes ensure symmetry alignment converges even in strongly curved deformed grains
    q_mean = _align_and_average(q_mean)
    if m_pix > n_grains:
        q_mean = _align_and_average(q_mean)
    return q_mean


def reconstruct_grains(
    dataset: EBSDDataset,
    threshold_deg: float = 10.0,
    min_pixels: int = 5,
    connectivity: int = 4,
) -> GrainResult:
    """Segment EBSD map into grains via vectorized neighbor disorientation + connected components.

    Parameters
    ----------
    dataset : EBSDDataset
        Input EBSD map.
    threshold_deg : float
        Grain boundary disorientation threshold in degrees. Neighboring same-phase pixels
        with disorientation < threshold_deg are linked into the same grain.
    min_pixels : int
        Minimum pixel count for a component to be retained as a valid grain.
    connectivity : int
        Pixel neighborhood connectivity: 4 (orthogonal) or 8 (orthogonal + diagonal).

    Returns
    -------
    GrainResult
    """
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    if min_pixels < 1:
        raise ValueError(f"min_pixels must be >= 1, got {min_pixels}")

    ny, nx = dataset.shape
    n_pix = ny * nx
    phase = dataset.phase
    quats = _dataset_quaternions(dataset)

    # Build sparse undirected pixel-connectivity graph
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []

    def _add_edges(
        dr: int,
        dc: int,
    ) -> None:
        r0_start = max(0, -dr)
        r0_end = ny - max(0, dr)
        c0_start = max(0, -dc)
        c0_end = nx - max(0, dc)
        if r0_end <= r0_start or c0_end <= c0_start:
            return

        sl_a = (slice(r0_start, r0_end), slice(c0_start, c0_end))
        sl_b = (slice(r0_start + dr, r0_end + dr), slice(c0_start + dc, c0_end + dc))
        ang, same = _pair_disorientations(phase[sl_a], phase[sl_b], quats[sl_a], quats[sl_b], dataset)
        linked = same & (ang < threshold_deg)
        if not np.any(linked):
            return

        rr, cc = np.nonzero(linked)
        rr_a = rr + r0_start
        cc_a = cc + c0_start
        u = rr_a * nx + cc_a
        v = (rr_a + dr) * nx + (cc_a + dc)
        rows_list.append(u)
        cols_list.append(v)

    _add_edges(0, 1)   # horizontal neighbor
    _add_edges(1, 0)   # vertical neighbor
    if connectivity == 8:
        _add_edges(1, 1)
        _add_edges(1, -1)

    if rows_list:
        u_all = np.concatenate(rows_list)
        v_all = np.concatenate(cols_list)
        data = np.ones(u_all.size, dtype=np.int8)
        graph = coo_matrix((data, (u_all, v_all)), shape=(n_pix, n_pix))
        n_comp, labels = connected_components(graph, directed=False, return_labels=True)
    else:
        n_comp = n_pix
        labels = np.arange(n_pix, dtype=np.int32)

    indexed_flat = (phase > 0).ravel()
    comp_counts = np.bincount(labels, minlength=n_comp)
    comp_indexed = np.zeros(n_comp, dtype=bool)
    if np.any(indexed_flat):
        comp_indexed[labels[indexed_flat]] = True

    valid_comps = np.flatnonzero(comp_indexed & (comp_counts >= min_pixels))
    n_grains = int(valid_comps.size)

    grod_map = np.full((ny, nx), np.nan, dtype=np.float32)
    gos_map = np.full((ny, nx), np.nan, dtype=np.float32)

    if n_grains == 0:
        return GrainResult(
            grain_id_map=np.zeros((ny, nx), dtype=np.int32),
            grain_ids=np.empty(0, dtype=np.int32),
            grain_phase=np.empty(0, dtype=np.int16),
            grain_area_px=np.empty(0, dtype=np.int32),
            grain_area_um2=np.empty(0, dtype=np.float64),
            grain_ecd_um=np.empty(0, dtype=np.float64),
            grain_aspect_ratio=np.empty(0, dtype=np.float64),
            grain_centroid_yx=np.empty((0, 2), dtype=np.float64),
            grain_mean_quat=np.empty((0, 4), dtype=np.float64),
            grain_mean_euler=np.empty((0, 3), dtype=np.float32),
            grain_gos=np.empty(0, dtype=np.float32),
            grod_map=grod_map,
            gos_map=gos_map,
            n_grains=0,
            threshold_deg=float(threshold_deg),
            min_pixels=int(min_pixels),
        )

    # Order grain IDs 1..N deterministically by descending area
    sort_order = np.argsort(-comp_counts[valid_comps], kind="mergesort")
    valid_comps = valid_comps[sort_order]

    comp_to_gid = np.zeros(n_comp, dtype=np.int32)
    comp_to_gid[valid_comps] = np.arange(1, n_grains + 1, dtype=np.int32)
    grain_id_flat = comp_to_gid[labels]
    grain_id_map = grain_id_flat.reshape(ny, nx)

    # Group all valid pixels by grain ID once for O(N_pix) vectorized per-grain reductions
    valid_pix = np.flatnonzero(grain_id_flat > 0)
    valid_gids = grain_id_flat[valid_pix]
    pix_order = np.argsort(valid_gids, kind="mergesort")
    sorted_pix = valid_pix[pix_order]
    sorted_gids = valid_gids[pix_order]
    gid_0 = sorted_gids - 1  # 0..N-1

    counts = np.bincount(sorted_gids, minlength=n_grains + 1)[1:].astype(np.int32)
    offsets = np.empty(n_grains + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    grain_ids = np.arange(1, n_grains + 1, dtype=np.int32)
    phase_flat = phase.ravel()
    grain_phase = phase_flat[sorted_pix[offsets[:-1]]].astype(np.int16)

    pixel_area_um2 = float(dataset.x_step * dataset.y_step)
    counts_f64 = counts.astype(np.float64)
    grain_area_um2 = counts_f64 * pixel_area_um2
    grain_ecd_um = 2.0 * np.sqrt(grain_area_um2 / np.pi)

    # Centroid in pixel (row, col) coordinates and exact continuous-region PCA aspect ratio
    rr = (sorted_pix // nx).astype(np.float64)
    cc = (sorted_pix % nx).astype(np.float64)
    mean_y = np.add.reduceat(rr, offsets[:-1]) / counts_f64
    mean_x = np.add.reduceat(cc, offsets[:-1]) / counts_f64
    grain_centroid_yx = np.column_stack([mean_y, mean_x])

    dy_um = (rr - mean_y[gid_0]) * float(dataset.y_step)
    dx_um = (cc - mean_x[gid_0]) * float(dataset.x_step)
    # Parallel-axis pixel-extent variance (step^2 / 12) gives exact aspect ratio for rectangles/lines
    cov_xx = np.add.reduceat(dx_um * dx_um, offsets[:-1]) / counts_f64 + (float(dataset.x_step) ** 2) / 12.0
    cov_yy = np.add.reduceat(dy_um * dy_um, offsets[:-1]) / counts_f64 + (float(dataset.y_step) ** 2) / 12.0
    cov_xy = np.add.reduceat(dx_um * dy_um, offsets[:-1]) / counts_f64

    tr = cov_xx + cov_yy
    diff = cov_xx - cov_yy
    disc = np.sqrt(diff * diff + 4.0 * cov_xy * cov_xy)
    lam_max = 0.5 * (tr + disc)
    lam_min = np.maximum(0.5 * (tr - disc), 1e-18)
    grain_aspect_ratio = np.maximum(1.0, np.sqrt(lam_max / lam_min))

    # Symmetry-aligned Markley mean quaternion per grain
    grain_laue = np.array(
        [_phase_laue_group(dataset, int(pid)) for pid in grain_phase],
        dtype=np.int32,
    )
    quats_flat = quats.reshape(n_pix, 4)
    q_sorted = quats_flat[sorted_pix]
    grain_mean_quat = _batched_markley_mean(q_sorted, gid_0, offsets, counts, grain_laue)
    grain_mean_euler = np.asarray(quat_to_euler(grain_mean_quat), dtype=np.float32)

    # GROD (disorientation of each pixel to its grain mean quaternion) & GOS (grain mean GROD)
    grod_sorted = np.empty(sorted_pix.size, dtype=np.float32)
    pix_laue = grain_laue[gid_0]
    for lg in np.unique(grain_laue):
        lg_int = int(lg)
        pmask = pix_laue == lg_int
        ang = disorientation_angle(
            q_sorted[pmask],
            grain_mean_quat[gid_0[pmask]],
            laue_group=lg_int,
        )
        grod_sorted[pmask] = np.asarray(ang, dtype=np.float32)

    grod_flat = grod_map.ravel()
    grod_flat[sorted_pix] = grod_sorted

    grain_gos = (
        np.add.reduceat(grod_sorted.astype(np.float64), offsets[:-1]) / counts_f64
    ).astype(np.float32)

    gos_flat = gos_map.ravel()
    gos_flat[sorted_pix] = grain_gos[gid_0]

    return GrainResult(
        grain_id_map=grain_id_map,
        grain_ids=grain_ids,
        grain_phase=grain_phase,
        grain_area_px=counts,
        grain_area_um2=grain_area_um2,
        grain_ecd_um=grain_ecd_um,
        grain_aspect_ratio=grain_aspect_ratio,
        grain_centroid_yx=grain_centroid_yx,
        grain_mean_quat=grain_mean_quat,
        grain_mean_euler=grain_mean_euler,
        grain_gos=grain_gos,
        grod_map=grod_map,
        gos_map=gos_map,
        n_grains=n_grains,
        threshold_deg=float(threshold_deg),
        min_pixels=int(min_pixels),
    )


@dataclass
class BoundaryResult:
    """Pixel-edge grain boundary, phase boundary, and cubic CSL analysis result.

    - ``h_*`` arrays have shape ``(ny - 1, nx)`` and represent horizontal edges between
      pixel ``(r, c)`` and pixel ``(r + 1, c)`` with physical length ``x_step``.
    - ``v_*`` arrays have shape ``(ny, nx - 1)`` and represent vertical edges between
      pixel ``(r, c)`` and pixel ``(r, c + 1)`` with physical length ``y_step``.
    """

    h_angle: np.ndarray           # float32, shape (ny-1, nx), NaN if unindexed/diff phase
    v_angle: np.ndarray           # float32, shape (ny, nx-1), NaN if unindexed/diff phase
    h_phase_boundary: np.ndarray  # bool, shape (ny-1, nx)
    v_phase_boundary: np.ndarray  # bool, shape (ny, nx-1)
    h_csl: np.ndarray             # int16, shape (ny-1, nx), 0 or Sigma int
    v_csl: np.ndarray             # int16, shape (ny, nx-1), 0 or Sigma int
    x_step: float
    y_step: float
    csl_sigmas: tuple[int, ...]

    def get_segments(
        self,
        min_angle: float | None = None,
        max_angle: float | None = None,
        csl_sigma: int | None = None,
        phase_boundary: bool = False,
    ) -> np.ndarray:
        """Return (M, 2, 2) float32 line segments ((x0, y0), (x1, y1)) aligned with imshow pixel edges."""
        if phase_boundary:
            h_mask = self.h_phase_boundary
            v_mask = self.v_phase_boundary
        elif csl_sigma is not None:
            h_mask = self.h_csl == csl_sigma
            v_mask = self.v_csl == csl_sigma
            if min_angle is not None:
                h_mask = h_mask & np.isfinite(self.h_angle) & (self.h_angle >= min_angle)
                v_mask = v_mask & np.isfinite(self.v_angle) & (self.v_angle >= min_angle)
            if max_angle is not None:
                h_mask = h_mask & np.isfinite(self.h_angle) & (self.h_angle < max_angle)
                v_mask = v_mask & np.isfinite(self.v_angle) & (self.v_angle < max_angle)
        else:
            h_mask = np.isfinite(self.h_angle)
            v_mask = np.isfinite(self.v_angle)
            if min_angle is not None:
                h_mask = h_mask & (self.h_angle >= min_angle)
                v_mask = v_mask & (self.v_angle >= min_angle)
            if max_angle is not None:
                h_mask = h_mask & (self.h_angle < max_angle)
                v_mask = v_mask & (self.v_angle < max_angle)

        hr, hc = np.nonzero(h_mask)
        vr, vc = np.nonzero(v_mask)
        n_h = int(hr.size)
        n_v = int(vr.size)
        if n_h + n_v == 0:
            return np.empty((0, 2, 2), dtype=np.float32)

        segs = np.empty((n_h + n_v, 2, 2), dtype=np.float32)
        if n_h > 0:
            # Horizontal edge between (r, c) and (r + 1, c): y = r + 0.5, x in [c - 0.5, c + 0.5]
            segs[:n_h, 0, 0] = hc - 0.5
            segs[:n_h, 0, 1] = hr + 0.5
            segs[:n_h, 1, 0] = hc + 0.5
            segs[:n_h, 1, 1] = hr + 0.5
        if n_v > 0:
            # Vertical edge between (r, c) and (r, c + 1): x = c + 0.5, y in [r - 0.5, r + 0.5]
            segs[n_h:, 0, 0] = vc + 0.5
            segs[n_h:, 0, 1] = vr - 0.5
            segs[n_h:, 1, 0] = vc + 0.5
            segs[n_h:, 1, 1] = vr + 0.5
        return segs

    def summary_stats(self, lagb_min: float = 2.0, hagb_min: float = 15.0) -> dict[str, Any]:
        """Compute grain boundary, phase boundary, and per-Sigma CSL lengths (µm) and fractions (%)."""
        h_fin = np.isfinite(self.h_angle)
        v_fin = np.isfinite(self.v_angle)

        h_lagb = h_fin & (self.h_angle >= lagb_min) & (self.h_angle < hagb_min)
        v_lagb = v_fin & (self.v_angle >= lagb_min) & (self.v_angle < hagb_min)
        h_hagb = h_fin & (self.h_angle >= hagb_min)
        v_hagb = v_fin & (self.v_angle >= hagb_min)

        lagb_len = float(np.sum(h_lagb)) * self.x_step + float(np.sum(v_lagb)) * self.y_step
        hagb_len = float(np.sum(h_hagb)) * self.x_step + float(np.sum(v_hagb)) * self.y_step
        phase_len = (
            float(np.sum(self.h_phase_boundary)) * self.x_step
            + float(np.sum(self.v_phase_boundary)) * self.y_step
        )

        total_gb_len = lagb_len + hagb_len
        total_len = total_gb_len + phase_len

        lagb_pct = (100.0 * lagb_len / total_len) if total_len > 0.0 else 0.0
        hagb_pct = (100.0 * hagb_len / total_len) if total_len > 0.0 else 0.0
        phase_pct = (100.0 * phase_len / total_len) if total_len > 0.0 else 0.0

        csl_stats: dict[int, dict[str, float]] = {}
        for sigma in self.csl_sigmas:
            sig_int = int(sigma)
            csl_len = (
                float(np.sum(self.h_csl == sig_int)) * self.x_step
                + float(np.sum(self.v_csl == sig_int)) * self.y_step
            )
            csl_stats[sig_int] = {
                "length_um": csl_len,
                "pct_of_hagb": (100.0 * csl_len / hagb_len) if hagb_len > 0.0 else 0.0,
                "pct_of_total_gb": (100.0 * csl_len / total_gb_len) if total_gb_len > 0.0 else 0.0,
            }

        return {
            "lagb_min_deg": float(lagb_min),
            "hagb_min_deg": float(hagb_min),
            "total_length_um": total_len,
            "total_gb_length_um": total_gb_len,
            "lagb_length_um": lagb_len,
            "lagb_pct": lagb_pct,
            "hagb_length_um": hagb_len,
            "hagb_pct": hagb_pct,
            "phase_boundary_length_um": phase_len,
            "phase_boundary_pct": phase_pct,
            "csl": csl_stats,
        }


def _match_cubic_csl_edges(
    angles: np.ndarray,
    phase_a: np.ndarray,
    phase_b: np.ndarray,
    q_a: np.ndarray,
    q_b: np.ndarray,
    cubic_pids: set[int],
    sigmas_sorted: tuple[int, ...],
    brandon_factor: float,
    min_angle_deg: float,
) -> np.ndarray:
    """Exact vectorized cubic double-coset CSL matching with Brandon criterion on a 2D edge array."""
    csl_map = np.zeros(angles.shape, dtype=np.int16)
    if not sigmas_sorted or not cubic_pids or angles.size == 0:
        return csl_map

    same_cubic = (phase_a == phase_b) & np.isin(phase_a, list(cubic_pids))
    cand_base = same_cubic & np.isfinite(angles) & (angles >= min_angle_deg)
    if not np.any(cand_base):
        return csl_map

    # Pre-filter by union of angle windows across all requested Sigmas so dq is computed only once
    union_mask = np.zeros(angles.shape, dtype=bool)
    sigma_specs: list[tuple[int, float, np.ndarray, tuple[float, ...]]] = []
    for sig in sigmas_sorted:
        coset, ideal_angles = _get_cubic_csl_coset(sig)
        tol_deg = max(0.0, (15.0 / np.sqrt(float(sig))) * float(brandon_factor))
        sigma_specs.append((sig, tol_deg, coset, ideal_angles))
        for ideal_ang in ideal_angles:
            union_mask |= cand_base & (np.abs(angles - ideal_ang) <= tol_deg + 1e-3)

    if not np.any(union_mask):
        return csl_map

    cand_rr, cand_cc = np.nonzero(union_mask)
    cand_ang = angles[cand_rr, cand_cc]
    dq_cand = quat_mul(q_b[cand_rr, cand_cc], quat_conj(q_a[cand_rr, cand_cc]))
    dq_cand = _canonicalize_quats(dq_cand)

    assigned = np.zeros(cand_rr.size, dtype=np.int16)

    for sig, tol_deg, coset, ideal_angles in sigma_specs:
        unassigned = assigned == 0
        if not np.any(unassigned):
            break

        # Exact SO(3) triangle-inequality prefilter: |theta(dq) - theta_csl| <= Delta_theta <= tol_deg
        in_window = np.zeros(cand_rr.size, dtype=bool)
        for ideal_ang in ideal_angles:
            in_window |= np.abs(cand_ang - ideal_ang) <= tol_deg + 1e-3
        sub_idx = np.flatnonzero(unassigned & in_window)
        if sub_idx.size == 0:
            continue

        # Chunk matrix multiply for bounded memory
        chunk_size = 20_000
        for start in range(0, sub_idx.size, chunk_size):
            sl = sub_idx[start : start + chunk_size]
            dots = np.abs(dq_cand[sl] @ coset.T)
            max_dot = np.max(dots, axis=1)
            dev_deg = 2.0 * np.degrees(np.arccos(np.clip(max_dot, 0.0, 1.0)))
            matched = dev_deg <= tol_deg + 1e-9
            if np.any(matched):
                assigned[sl[matched]] = sig

    csl_map[cand_rr, cand_cc] = assigned
    return csl_map


def analyze_boundaries(
    dataset: EBSDDataset,
    csl_sigmas: tuple[int, ...] = (3, 5, 7, 9, 11, 27),
    brandon_factor: float = 1.0,
    min_angle_deg: float = 2.0,
) -> BoundaryResult:
    """Analyze pixel-edge misorientations, phase boundaries, and cubic CSL boundaries.

    Parameters
    ----------
    dataset : EBSDDataset
        Input EBSD map.
    csl_sigmas : tuple[int, ...]
        Cubic CSL Sigma values to detect (each must exist in ``CSL_DEFINITIONS``).
    brandon_factor : float
        Multiplier for Brandon tolerance ``15.0 / sqrt(Sigma) * brandon_factor``.
    min_angle_deg : float
        Minimum edge disorientation angle (degrees) considered for CSL classification.

    Returns
    -------
    BoundaryResult
    """
    sigmas_clean = tuple(sorted({int(s) for s in csl_sigmas}))
    for sig in sigmas_clean:
        if sig not in CSL_DEFINITIONS:
            raise ValueError(
                f"Unsupported cubic CSL Sigma={sig}. Supported: {sorted(CSL_DEFINITIONS.keys())}"
            )

    phase = dataset.phase
    quats = _dataset_quaternions(dataset)

    # Identify cubic-high (Laue group 11) phase IDs present in dataset
    cubic_pids: set[int] = set()
    for pid in np.unique(phase):
        pid_int = int(pid)
        if pid_int > 0 and _phase_laue_group(dataset, pid_int) == 11:
            cubic_pids.add(pid_int)

    # Horizontal edges: between (r, c) and (r + 1, c), shape (ny - 1, nx)
    h_pa = phase[:-1, :]
    h_pb = phase[1:, :]
    h_qa = quats[:-1, :, :]
    h_qb = quats[1:, :, :]
    h_angle, _ = _pair_disorientations(h_pa, h_pb, h_qa, h_qb, dataset)
    h_phase_boundary = (h_pa > 0) & (h_pb > 0) & (h_pa != h_pb)
    h_csl = _match_cubic_csl_edges(
        h_angle,
        h_pa,
        h_pb,
        h_qa,
        h_qb,
        cubic_pids,
        sigmas_clean,
        brandon_factor,
        min_angle_deg,
    )

    # Vertical edges: between (r, c) and (r, c + 1), shape (ny, nx - 1)
    v_pa = phase[:, :-1]
    v_pb = phase[:, 1:]
    v_qa = quats[:, :-1, :]
    v_qb = quats[:, 1:, :]
    v_angle, _ = _pair_disorientations(v_pa, v_pb, v_qa, v_qb, dataset)
    v_phase_boundary = (v_pa > 0) & (v_pb > 0) & (v_pa != v_pb)
    v_csl = _match_cubic_csl_edges(
        v_angle,
        v_pa,
        v_pb,
        v_qa,
        v_qb,
        cubic_pids,
        sigmas_clean,
        brandon_factor,
        min_angle_deg,
    )

    return BoundaryResult(
        h_angle=h_angle,
        v_angle=v_angle,
        h_phase_boundary=h_phase_boundary,
        v_phase_boundary=v_phase_boundary,
        h_csl=h_csl,
        v_csl=v_csl,
        x_step=float(dataset.x_step),
        y_step=float(dataset.y_step),
        csl_sigmas=tuple(int(s) for s in csl_sigmas),
    )
