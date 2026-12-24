"""AZtecCrystal-style EBSD data cleanup, ROI cropping, and reference-frame rotation."""

from __future__ import annotations

import copy
import numpy as np

from .crystallography import (
    disorientation_angle,
    euler_to_quat,
    euler_to_rotmat,
    rotmat_to_euler,
)
from .dataset import EBSDDataset


# 8-connected neighbor offsets (dr, dc)
_NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)
_DR = np.array([o[0] for o in _NEIGHBOR_OFFSETS], dtype=np.int64)
_DC = np.array([o[1] for o in _NEIGHBOR_OFFSETS], dtype=np.int64)


def _select_best_neighbors(
    phase: np.ndarray,
    bc: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    donor_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each target pixel (rows[k], cols[k]), choose the best 8-neighbor donor.

    Selection rule (AZtecCrystal):
      1. Majority phase among valid indexed neighbors (donor_mask == True).
      2. Tie-break between phases by highest max Band Contrast (BC) among that phase's neighbors.
      3. Within the winning phase, select the individual neighbor with the highest BC.

    Returns (has_donor, donor_rows, donor_cols) each of shape (K,).
    """
    ny, nx = phase.shape
    k_count = rows.size
    if k_count == 0:
        empty_b = np.empty(0, dtype=bool)
        empty_i = np.empty(0, dtype=np.int64)
        return empty_b, empty_i, empty_i

    nr = rows[:, None] + _DR[None, :]  # (K, 8)
    nc = cols[:, None] + _DC[None, :]  # (K, 8)
    in_bounds = (nr >= 0) & (nr < ny) & (nc >= 0) & (nc < nx)

    nr_clip = np.clip(nr, 0, ny - 1)
    nc_clip = np.clip(nc, 0, nx - 1)

    nb_phase = np.where(in_bounds, phase[nr_clip, nc_clip], 0)
    nb_bc = np.where(in_bounds, bc[nr_clip, nc_clip], -np.inf)
    valid = in_bounds & donor_mask[nr_clip, nc_clip] & (nb_phase > 0)

    has_donor = np.any(valid, axis=1)
    best_pid = np.zeros(k_count, dtype=np.int16)
    best_cnt = np.zeros(k_count, dtype=np.int16)
    best_phase_bc = np.full(k_count, -np.inf, dtype=np.float64)

    unique_pids = np.unique(nb_phase[valid])
    for pid in unique_pids:
        m_p = valid & (nb_phase == pid)
        cnt_p = np.sum(m_p, axis=1, dtype=np.int16)
        max_bc_p = np.where(m_p, nb_bc, -np.inf).max(axis=1)
        better = (cnt_p > best_cnt) | ((cnt_p == best_cnt) & (cnt_p > 0) & (max_bc_p > best_phase_bc))
        best_pid = np.where(better, pid, best_pid)
        best_cnt = np.where(better, cnt_p, best_cnt)
        best_phase_bc = np.where(better, max_bc_p, best_phase_bc)

    # Pick highest-BC neighbor belonging to winning phase
    cand = valid & (nb_phase == best_pid[:, None])
    cand_bc = np.where(cand, nb_bc, -np.inf)
    best_dir = np.argmax(cand_bc, axis=1)

    idx_k = np.arange(k_count)
    donor_r = nr_clip[idx_k, best_dir]
    donor_c = nc_clip[idx_k, best_dir]
    return has_donor, donor_r, donor_c


def remove_wild_spikes(
    dataset: EBSDDataset,
    angle_tol_deg: float = 10.0,
    min_matching_neighbors: int = 1,
    replace_with_neighbor: bool = True,
) -> tuple[EBSDDataset, int]:
    """AZtecCrystal Wild Spike removal.

    Identifies indexed pixels having fewer than `min_matching_neighbors` out of 8 neighbors
    of the same phase within `angle_tol_deg` disorientation. If `replace_with_neighbor` is
    True and at least 4 indexed neighbors exist, replaces the pixel's indexing solution with
    its highest-BC majority-phase neighbor; otherwise sets it to zero solution (phase=0).

    Returns (new_dataset, n_modified).
    """
    out = dataset.copy()
    ny, nx = out.ny, out.nx
    if ny == 0 or nx == 0:
        return out, 0

    phase = dataset.phase
    indexed = phase > 0
    if not np.any(indexed):
        out.history.append(
            f"Wild Spike Removal (tol={angle_tol_deg:.1f}°, min_match={min_matching_neighbors}): 0 px modified"
        )
        return out, 0

    q_grid = euler_to_quat(dataset.euler_array)  # (ny, nx, 4)

    # Pad arrays by 1 pixel for clean vectorized 8-neighbor comparison
    phase_pad = np.pad(phase, 1, mode="constant", constant_values=0)
    q_pad = np.pad(q_grid, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
    q_pad[..., 0] = np.where(phase_pad > 0, q_pad[..., 0], 1.0)

    match_count = np.zeros((ny, nx), dtype=np.int16)
    indexed_nb_count = np.zeros((ny, nx), dtype=np.int16)

    unique_pids = [int(p) for p in np.unique(phase[indexed])]
    laue_by_pid = {
        pid: (dataset.phases[pid].laue_group if pid in dataset.phases else 11)
        for pid in unique_pids
    }

    for dr, dc in _NEIGHBOR_OFFSETS:
        r0 = 1 + dr
        c0 = 1 + dc
        nb_phase = phase_pad[r0 : r0 + ny, c0 : c0 + nx]
        nb_q = q_pad[r0 : r0 + ny, c0 : c0 + nx]

        indexed_nb_count += (nb_phase > 0).astype(np.int16)

        same_phase = indexed & (nb_phase == phase)
        if not np.any(same_phase):
            continue

        for pid in unique_pids:
            m = same_phase & (phase == pid)
            if not np.any(m):
                continue
            ang = disorientation_angle(q_grid[m], nb_q[m], laue_group=laue_by_pid[pid])
            within = ang <= angle_tol_deg
            if np.any(within):
                rr, cc = np.nonzero(m)
                match_count[rr[within], cc[within]] += 1

    spike_mask = indexed & (match_count < int(min_matching_neighbors))
    n_modified = int(np.sum(spike_mask))

    if n_modified > 0:
        if replace_with_neighbor:
            replace_mask = spike_mask & (indexed_nb_count >= 4)
            zero_mask = spike_mask & (~replace_mask)
        else:
            replace_mask = np.zeros_like(spike_mask)
            zero_mask = spike_mask

        # Replace qualifying spikes using valid (non-spike) indexed neighbors first,
        # falling back to any indexed neighbor if needed.
        if np.any(replace_mask):
            rr, cc = np.nonzero(replace_mask)
            good_donors = indexed & (~spike_mask)
            has_d, dr_idx, dc_idx = _select_best_neighbors(phase, dataset.bc, rr, cc, good_donors)

            if not np.all(has_d):
                miss = ~has_d
                has_fb, dr_fb, dc_fb = _select_best_neighbors(
                    phase, dataset.bc, rr[miss], cc[miss], indexed
                )
                dr_idx[miss] = dr_fb
                dc_idx[miss] = dc_fb
                has_d[miss] = has_fb

            ok = has_d
            if np.any(ok):
                tr, tc = rr[ok], cc[ok]
                sr, sc = dr_idx[ok], dc_idx[ok]
                out.phase[tr, tc] = dataset.phase[sr, sc]
                out.euler1[tr, tc] = dataset.euler1[sr, sc]
                out.euler2[tr, tc] = dataset.euler2[sr, sc]
                out.euler3[tr, tc] = dataset.euler3[sr, sc]
                out.mad[tr, tc] = dataset.mad[sr, sc]
                out.bands[tr, tc] = dataset.bands[sr, sc]
                out.error[tr, tc] = dataset.error[sr, sc]
            if np.any(~ok):
                zero_mask[rr[~ok], cc[~ok]] = True

        if np.any(zero_mask):
            out.phase[zero_mask] = 0
            out.euler1[zero_mask] = 0.0
            out.euler2[zero_mask] = 0.0
            out.euler3[zero_mask] = 0.0
            out.mad[zero_mask] = 0.0
            out.bands[zero_mask] = 0
            out.error[zero_mask] = 3

    out.history.append(
        f"Wild Spike Removal (tol={angle_tol_deg:.1f}°, min_match={min_matching_neighbors}): {n_modified} px modified"
    )
    return out, n_modified


def extrapolate_zero_solutions(
    dataset: EBSDDataset,
    levels: tuple[int, ...] = (8, 7, 6, 5),
    max_iter_per_level: int = 10,
) -> tuple[EBSDDataset, int]:
    """AZtecCrystal iterative Zero-Solution extrapolation.

    Sweeps neighbor-count levels (e.g. 8 -> 7 -> 6 -> 5). At each iteration, zero-solution
    pixels having at least `level` indexed 8-neighbors are assigned the orientation and phase
    of the majority phase (tie-broken by highest BC) among their indexed neighbors.
    Repeats up to `max_iter_per_level` iterations per level until convergence.

    Returns (new_dataset, n_filled).
    """
    out = dataset.copy()
    ny, nx = out.ny, out.nx
    total_filled = 0

    if ny == 0 or nx == 0 or not np.any(out.phase == 0) or not np.any(out.phase > 0):
        out.history.append(f"Zero-Solution Extrapolation (levels={list(levels)}): 0 px filled")
        return out, 0

    for level in levels:
        lvl = int(level)
        if lvl < 1 or lvl > 8:
            continue
        for _ in range(int(max_iter_per_level)):
            zero_mask = out.phase == 0
            if not np.any(zero_mask):
                break

            idx_pad = np.pad((out.phase > 0).astype(np.int16), 1, mode="constant", constant_values=0)
            nb_count = np.zeros((ny, nx), dtype=np.int16)
            for dr, dc in _NEIGHBOR_OFFSETS:
                r0 = 1 + dr
                c0 = 1 + dc
                nb_count += idx_pad[r0 : r0 + ny, c0 : c0 + nx]

            qual = zero_mask & (nb_count >= lvl)
            n_qual = int(np.sum(qual))
            if n_qual == 0:
                break

            rr, cc = np.nonzero(qual)
            # Snapshot current state so all qualifying pixels update synchronously
            cur_phase = out.phase.copy()
            cur_bc = out.bc.copy()
            cur_e1 = out.euler1.copy()
            cur_e2 = out.euler2.copy()
            cur_e3 = out.euler3.copy()
            cur_mad = out.mad.copy()
            cur_bands = out.bands.copy()
            cur_err = out.error.copy()

            has_d, sr, sc = _select_best_neighbors(cur_phase, cur_bc, rr, cc, cur_phase > 0)
            if not np.any(has_d):
                break

            tr, tc = rr[has_d], cc[has_d]
            sr, sc = sr[has_d], sc[has_d]
            out.phase[tr, tc] = cur_phase[sr, sc]
            out.euler1[tr, tc] = cur_e1[sr, sc]
            out.euler2[tr, tc] = cur_e2[sr, sc]
            out.euler3[tr, tc] = cur_e3[sr, sc]
            out.mad[tr, tc] = cur_mad[sr, sc]
            out.bands[tr, tc] = cur_bands[sr, sc]
            out.error[tr, tc] = cur_err[sr, sc]

            total_filled += int(tr.size)

    out.history.append(
        f"Zero-Solution Extrapolation (levels={list(levels)}): {total_filled} px filled"
    )
    return out, total_filled


def filter_by_mad(dataset: EBSDDataset, max_mad: float = 1.5) -> tuple[EBSDDataset, int]:
    """Set indexed pixels with MAD > `max_mad` degrees to zero solutions (phase=0).

    Returns (new_dataset, n_removed).
    """
    out = dataset.copy()
    bad = (out.phase > 0) & (out.mad > float(max_mad))
    n_removed = int(np.sum(bad))
    if n_removed > 0:
        out.phase[bad] = 0
        out.euler1[bad] = 0.0
        out.euler2[bad] = 0.0
        out.euler3[bad] = 0.0
        out.bands[bad] = 0
        out.error[bad] = 3

    out.history.append(f"MAD Filter (max={float(max_mad):.2f}°): {n_removed} px removed")
    return out, n_removed


def crop_roi(dataset: EBSDDataset, x0: int, y0: int, x1: int, y1: int) -> EBSDDataset:
    """Crop rectangular ROI [y0:y1, x0:x1] with automatic ordering and bounds clamping."""
    xa, xb = sorted((int(x0), int(x1)))
    ya, yb = sorted((int(y0), int(y1)))

    xa = max(0, min(xa, dataset.nx - 1))
    ya = max(0, min(ya, dataset.ny - 1))
    xb = max(xa + 1, min(xb, dataset.nx))
    yb = max(ya + 1, min(yb, dataset.ny))

    new_nx = xb - xa
    new_ny = yb - ya

    history = list(dataset.history)
    history.append(f"Cropped ROI x=[{xa}:{xb}], y=[{ya}:{yb}] ({new_nx}×{new_ny})")

    return EBSDDataset(
        nx=new_nx,
        ny=new_ny,
        x_step=dataset.x_step,
        y_step=dataset.y_step,
        phases=copy.deepcopy(dataset.phases),
        phase=dataset.phase[ya:yb, xa:xb].copy(),
        euler1=dataset.euler1[ya:yb, xa:xb].copy(),
        euler2=dataset.euler2[ya:yb, xa:xb].copy(),
        euler3=dataset.euler3[ya:yb, xa:xb].copy(),
        bc=dataset.bc[ya:yb, xa:xb].copy(),
        bs=dataset.bs[ya:yb, xa:xb].copy(),
        mad=dataset.mad[ya:yb, xa:xb].copy(),
        bands=dataset.bands[ya:yb, xa:xb].copy(),
        error=dataset.error[ya:yb, xa:xb].copy(),
        file_path=dataset.file_path,
        project=dataset.project,
        author=dataset.author,
        job_mode=dataset.job_mode,
        acq_euler=dataset.acq_euler,
        extra_header=copy.deepcopy(dataset.extra_header),
        raw_header_lines=list(dataset.raw_header_lines),
        history=history,
    )


def rotate_orientations(
    dataset: EBSDDataset,
    axis: str = "Z",
    angle_deg: float = 90.0,
) -> EBSDDataset:
    """Apply specimen-frame rotation R_rot about `axis` ('X', 'Y', or 'Z') to all indexed pixels.

    Updates passive orientation matrices via g_new = g @ R_rot^T, converts back to Bunge
    Euler angles, and records the operation in dataset.history.
    """
    ax_key = axis.strip().upper()
    alias = {"RD": "X", "TD": "Y", "ND": "Z"}
    ax_key = alias.get(ax_key, ax_key)
    if ax_key not in ("X", "Y", "Z"):
        raise ValueError(f"Unsupported rotation axis '{axis}'; expected 'X', 'Y', or 'Z'.")

    theta = np.deg2rad(float(angle_deg))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    if ax_key == "X":
        R_rot = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    elif ax_key == "Y":
        R_rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    else:
        R_rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    out = dataset.copy()
    mask = out.phase > 0
    if np.any(mask):
        eulers = np.column_stack(
            [out.euler1[mask], out.euler2[mask], out.euler3[mask]]
        ).astype(np.float64)
        g = euler_to_rotmat(eulers)  # (N, 3, 3)
        g_new = g @ R_rot.T          # (N, 3, 3)
        e_new = rotmat_to_euler(g_new)
        out.euler1[mask] = e_new[:, 0].astype(np.float32)
        out.euler2[mask] = e_new[:, 1].astype(np.float32)
        out.euler3[mask] = e_new[:, 2].astype(np.float32)

    out.history.append(f"Rotated Orientations ({ax_key}, {float(angle_deg):+.1f}°)")
    return out
