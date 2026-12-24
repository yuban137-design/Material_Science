"""Texture analysis, pole figures, inverse pole figures, ODF, line profiles, and 3D unit cell geometry."""

from __future__ import annotations

import numpy as np
from scipy.special import i0e, i1e

from .crystallography import (
    disorientation_angle,
    euler_to_quat,
    euler_to_rotmat,
    get_symmetry_quats,
    quat_mul,
    quat_to_rotmat,
)
from .dataset import EBSDDataset, PhaseInfo


# Exact theoretical maximum disorientation angles (degrees) per Laue group (1..11)
_MAX_DISORIENTATION_DEG: dict[int, float] = {
    1: 180.0,    # Triclinic (-1)
    2: 180.0,    # Monoclinic (2/m)
    3: 120.0,    # Orthorhombic (mmm)
    4: 180.0,    # Tetragonal Low (4/m)
    5: 98.43,    # Tetragonal High (4/mmm), exact 98.421 deg
    6: 180.0,    # Trigonal Low (-3)
    7: 104.48,   # Trigonal High (-3m), exact 104.478 deg
    8: 180.0,    # Hexagonal Low (6/m)
    9: 93.85,    # Hexagonal High (6/mmm), exact 93.839 deg
    10: 90.0,    # Cubic Low (m-3)
    11: 62.8,    # Cubic High (m-3m), exact 62.79942 deg
}

# Orthorhombic sample symmetry quaternions (D2: I, Rx(180), Ry(180), Rz(180))
_ORTHORHOMBIC_SAMPLE_QUATS = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def mackenzie_cubic_pdf(angles_deg: np.ndarray) -> np.ndarray:
    """Exact Mackenzie (1958) theoretical misorientation PDF for random cubic crystals.

    Evaluates the exact piecewise analytical distribution over [0, 62.79942] degrees,
    normalized such that the integral with respect to degrees equals 1.0:
        integral_0^62.8 mackenzie_cubic_pdf(theta) d(theta) = 1.0
    Peak occurs at 45.0 deg (~0.03905 / deg), mean is 40.7358 deg, and PDF is 0 above 62.79942 deg.
    """
    ang_arr = np.asarray(angles_deg, dtype=np.float64)
    scalar_in = ang_arr.ndim == 0
    w_deg = np.atleast_1d(ang_arr)

    out_frac = np.zeros_like(w_deg, dtype=np.float64)

    d1 = np.sqrt(2.0) - 1.0            # cube face distance: tan(22.5 deg) -> 45.0 deg
    d2 = 1.0 / np.sqrt(3.0)            # octahedron face distance: tan(30 deg) -> 60.0 deg
    r3 = 2.0 - np.sqrt(2.0)            # edge overlap start -> 60.7224 deg
    rmax = np.sqrt(23.0 - 16.0 * np.sqrt(2.0))  # corner -> 62.799421 deg
    w_max_deg = np.rad2deg(2.0 * np.arctan(rmax))

    valid = (w_deg > 0.0) & (w_deg < w_max_deg)
    if np.any(valid):
        w_rad = np.deg2rad(w_deg[valid])
        r = np.tan(0.5 * w_rad)
        frac = np.zeros_like(r)

        # Region 1: 0 < w <= 45 deg (full sphere inside truncated cube)
        m1 = r <= d1
        frac[m1] = 1.0

        # Region 2: 45 < w <= 60 deg (6 disjoint cube face caps)
        m2 = (r > d1) & (r <= d2)
        if np.any(m2):
            c1 = d1 / r[m2]
            frac[m2] = 1.0 - 3.0 * (1.0 - c1)

        # Region 3: 60 < w <= 60.7224 deg (6 cube + 8 octahedron disjoint caps)
        m3 = (r > d2) & (r <= r3)
        if np.any(m3):
            c1 = d1 / r[m3]
            c2 = d2 / r[m3]
            frac[m3] = 1.0 - 3.0 * (1.0 - c1) - 4.0 * (1.0 - c2)

        # Region 4: 60.7224 < w < 62.79942 deg (pairwise lens inclusion-exclusion:
        # 12 cube-cube overlaps + 24 cube-octahedron overlaps)
        m4 = (r > r3) & (r < rmax)
        if np.any(m4):
            rm = r[m4]
            c1 = d1 / rm
            c2 = d2 / rm
            s1 = np.sqrt(np.maximum(0.0, 1.0 - c1 * c1))
            s2 = np.sqrt(np.maximum(0.0, 1.0 - c2 * c2))

            # 12 cube-cube spherical lenses (cos(gamma) = 0, sin(gamma) = 1)
            a_cc = np.arccos(np.clip(c1 / np.maximum(s1, 1e-15), -1.0, 1.0))
            c_cc = np.arccos(np.clip((-c1 * c1) / np.maximum(s1 * s1, 1e-15), -1.0, 1.0))
            lens_cc = 2.0 * (np.pi - c_cc - 2.0 * a_cc * c1)

            # 24 cube-octahedron spherical lenses (cos(gamma) = 1/sqrt(3), sin(gamma) = sqrt(2/3))
            cg = 1.0 / np.sqrt(3.0)
            sg = np.sqrt(2.0 / 3.0)
            a1_co = np.arccos(np.clip((c2 - c1 * cg) / np.maximum(s1 * sg, 1e-15), -1.0, 1.0))
            a2_co = np.arccos(np.clip((c1 - c2 * cg) / np.maximum(s2 * sg, 1e-15), -1.0, 1.0))
            c_co = np.arccos(np.clip((cg - c1 * c2) / np.maximum(s1 * s2, 1e-15), -1.0, 1.0))
            lens_co = 2.0 * (np.pi - c_co - a1_co * c1 - a2_co * c2)

            f4 = (
                1.0
                - 3.0 * (1.0 - c1)
                - 4.0 * (1.0 - c2)
                + (12.0 * lens_cc + 24.0 * lens_co) / (4.0 * np.pi)
            )
            frac[m4] = np.maximum(0.0, f4)

        # (24 / pi) * (1 - cos(w)) * (pi / 180) = (2 / 15) * (1 - cos(w)) per degree
        out_frac[valid] = (2.0 / 15.0) * (1.0 - np.cos(w_rad)) * frac

    if scalar_in:
        return np.asarray(out_frac[0], dtype=np.float64)
    return out_frac


def _resolve_phase(dataset: EBSDDataset, phase_id: int | None) -> tuple[int, PhaseInfo]:
    """Resolve target phase_id and PhaseInfo (defaulting to dominant phase)."""
    pid = int(phase_id) if phase_id is not None else dataset.dominant_phase_id()
    info = dataset.phases.get(pid)
    if info is None:
        info = PhaseInfo(phase_id=pid, name=f"Phase {pid}", laue_group=11)
    return pid, info


def _sample_phase_eulers(
    dataset: EBSDDataset,
    pid: int,
    max_points: int,
    seed: int,
) -> np.ndarray:
    """Return (N, 3) float64 Bunge Euler angles for phase pid, randomly subsampled if > max_points."""
    mask = dataset.phase == pid
    n_total = int(np.sum(mask))
    if n_total == 0:
        return np.empty((0, 3), dtype=np.float64)

    e1 = dataset.euler1[mask]
    e2 = dataset.euler2[mask]
    e3 = dataset.euler3[mask]
    if n_total > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_total, size=max_points, replace=False)
        e1, e2, e3 = e1[idx], e2[idx], e3[idx]
    return np.column_stack([e1, e2, e3]).astype(np.float64)


def _hkl_to_crystal_unit_normal(hkl: tuple[int, int, int], phase_info: PhaseInfo) -> np.ndarray:
    """Convert Miller indices (h, k, l) to a Cartesian unit plane normal in the crystal frame.

    Uses the standard crystallographic structure matrix with x // a, y in (a, b) plane,
    and reciprocal lattice B = (A^-1)^T so n_c = B @ [h, k, l].
    """
    hkl_vec = np.asarray(hkl, dtype=np.float64)
    if np.linalg.norm(hkl_vec) < 1e-12:
        raise ValueError("Miller indices (h, k, l) cannot be (0, 0, 0).")

    a = phase_info.a if phase_info.a > 0 else 1.0
    b = phase_info.b if phase_info.b > 0 else a
    c = phase_info.c if phase_info.c > 0 else a
    alpha = np.deg2rad(phase_info.alpha)
    beta = np.deg2rad(phase_info.beta)
    gamma = np.deg2rad(phase_info.gamma)

    ca, cb, cg = np.cos(alpha), np.cos(beta), np.cos(gamma)
    sg = np.sin(gamma)
    if abs(sg) < 1e-9:
        sg = 1.0

    # Direct lattice vectors as columns of A
    ax, ay, az = a, 0.0, 0.0
    bx, by, bz = b * cg, b * sg, 0.0
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz = np.sqrt(max(1e-12, c * c - cx * cx - cy * cy))
    A = np.array([[ax, bx, cx], [ay, by, cy], [az, bz, cz]], dtype=np.float64)
    B = np.linalg.inv(A).T
    n_c = B @ hkl_vec
    return n_c / np.linalg.norm(n_c)


def _equivalent_poles(hkl: tuple[int, int, int], phase_info: PhaseInfo) -> np.ndarray:
    """Return deduplicated symmetrically equivalent crystal unit normals (modulo +-1)."""
    n_c = _hkl_to_crystal_unit_normal(hkl, phase_info)
    sym_q = get_symmetry_quats(phase_info.laue_group)
    sym_R = quat_to_rotmat(sym_q)  # (N_sym, 3, 3)
    all_poles = sym_R @ n_c        # (N_sym, 3)

    unique: list[np.ndarray] = []
    for vec in all_poles:
        v = vec / np.linalg.norm(vec)
        is_dup = False
        for u in unique:
            if abs(float(np.dot(v, u))) > 1.0 - 1e-6:
                is_dup = True
                break
        if not is_dup:
            unique.append(v)
    return np.asarray(unique, dtype=np.float64)


def _format_hkl_label(hkl: tuple[int, int, int]) -> str:
    h, k, l = int(hkl[0]), int(hkl[1]), int(hkl[2])
    if all(-9 <= v <= 9 for v in (h, k, l)):
        return f"{{{h}{k}{l}}}"
    return f"{{{h} {k} {l}}}"


def _half_width_to_kappa(half_width_deg: float) -> float:
    """Convert angular HWHM (degrees) to von Mises-Fisher concentration parameter kappa."""
    hw = float(np.clip(half_width_deg, 0.5, 90.0))
    denom = max(1e-8, 1.0 - np.cos(np.deg2rad(hw)))
    return float(np.log(2.0) / denom)


def _antipodal_vmf_kde(
    grid_vecs: np.ndarray,
    sample_vecs: np.ndarray,
    kappa: float,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Evaluate exact antipodally symmetric spherical vMF KDE in MUD units.

    Kernel: K_kappa(u, q) = (kappa / (1 - exp(-2*kappa))) * [exp(kappa*(u.q - 1)) + exp(kappa*(-u.q - 1))]
    Satisfies E_{u ~ Unif(S^2)}[K_kappa(u, q)] = 1.0 identically for all q on S^2 (zero rim bias).
    """
    n_grid = grid_vecs.shape[0]
    n_samp = sample_vecs.shape[0]
    if n_grid == 0 or n_samp == 0:
        return np.zeros(n_grid, dtype=np.float64)

    norm_factor = float(kappa / (-np.expm1(-2.0 * kappa)))
    g32 = np.ascontiguousarray(grid_vecs, dtype=np.float32)
    s32 = np.ascontiguousarray(sample_vecs, dtype=np.float32)
    k32 = np.float32(kappa)
    one32 = np.float32(1.0)
    use_sparse = kappa >= 20.0
    thr = np.float32(1.0 - 16.0 / kappa) if use_sparse else np.float32(0.0)

    acc = np.zeros(n_grid, dtype=np.float64)
    for start in range(0, n_samp, chunk_size):
        chunk = s32[start : start + chunk_size]  # (C, 3)
        c_len = chunk.shape[0]
        if use_sparse:
            dots = np.abs(g32 @ chunk.T)         # (M, C)
            flat_idx = np.flatnonzero(dots > thr)
            if flat_idx.size > 0:
                d_sel = dots.ravel()[flat_idx]
                vals = np.exp(k32 * (d_sel - one32))
                rows = flat_idx // c_len
                acc += np.bincount(rows, weights=vals, minlength=n_grid)
        else:
            dots = g32 @ chunk.T                 # (M, C)
            a_pos = np.exp(k32 * (dots - one32))
            a_neg = np.exp(k32 * (-dots - one32))
            acc += (a_pos + a_neg).sum(axis=1, dtype=np.float64)

    return (norm_factor / float(n_samp)) * acc


def compute_misorientation_distribution(
    dataset: EBSDDataset,
    phase_id: int | None = None,
    bins: int = 32,
    n_uncorrelated: int = 20000,
    seed: int = 42,
    min_correlated_angle: float = 2.0,
) -> dict:
    """Compute correlated, uncorrelated, and Mackenzie misorientation angle distributions.

    Parameters
    ----------
    dataset : EBSDDataset
        Input EBSD scan.
    phase_id : int | None
        Target phase ID (defaults to dominant indexed phase).
    bins : int
        Number of histogram bins across [0, max_angle].
    n_uncorrelated : int
        Number of random pixel pairs sampled for the uncorrelated distribution.
    seed : int
        Random seed for reproducible uncorrelated sampling.
    min_correlated_angle : float
        Minimum misorientation threshold (deg) for correlated boundary pairs. If no
        neighbor pairs exceed this threshold (e.g. single crystal), falls back to all pairs.

    Returns
    -------
    dict
        Keys: 'bin_edges', 'bin_centers', 'correlated_density', 'uncorrelated_density',
        'mackenzie_pdf', 'correlated_mean', 'uncorrelated_mean', 'n_pairs', 'max_angle', 'laue_group'.
    """
    pid, phase_info = _resolve_phase(dataset, phase_id)
    laue_group = int(phase_info.laue_group)
    max_angle = float(_MAX_DISORIENTATION_DEG.get(laue_group, 180.0))

    bin_edges = np.linspace(0.0, max_angle, int(bins) + 1, dtype=np.float64)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    if laue_group == 11:
        mack = mackenzie_cubic_pdf(bin_centers)
    else:
        mack = np.full_like(bin_centers, np.nan, dtype=np.float64)

    mask = dataset.phase == pid
    n_indexed = int(np.sum(mask))
    if n_indexed < 2:
        zeros = np.zeros(int(bins), dtype=np.float64)
        return {
            "bin_edges": bin_edges,
            "bin_centers": bin_centers,
            "correlated_density": zeros.copy(),
            "uncorrelated_density": zeros.copy(),
            "mackenzie_pdf": mack,
            "correlated_mean": 0.0,
            "uncorrelated_mean": 0.0,
            "n_pairs": 0,
            "max_angle": max_angle,
            "laue_group": laue_group,
        }

    # Compute quaternions once for the whole grid
    q_grid = euler_to_quat(dataset.euler_array)  # (ny, nx, 4)

    # Correlated adjacent pairs (horizontal + vertical) within target phase
    corr_parts: list[np.ndarray] = []
    if dataset.nx > 1:
        h_mask = mask[:, :-1] & mask[:, 1:]
        if np.any(h_mask):
            q1 = q_grid[:, :-1][h_mask]
            q2 = q_grid[:, 1:][h_mask]
            corr_parts.append(disorientation_angle(q1, q2, laue_group=laue_group))
    if dataset.ny > 1:
        v_mask = mask[:-1, :] & mask[1:, :]
        if np.any(v_mask):
            q1 = q_grid[:-1, :][v_mask]
            q2 = q_grid[1:, :][v_mask]
            corr_parts.append(disorientation_angle(q1, q2, laue_group=laue_group))

    if corr_parts:
        corr_all = np.concatenate(corr_parts)
        above = corr_all >= float(min_correlated_angle)
        corr_angles = corr_all[above] if np.any(above) else corr_all
    else:
        corr_angles = np.empty(0, dtype=np.float64)

    if corr_angles.size > 0:
        corr_clipped = np.clip(corr_angles, 0.0, max_angle)
        corr_density, _ = np.histogram(corr_clipped, bins=bin_edges, density=True)
        corr_mean = float(np.mean(corr_angles))
    else:
        corr_density = np.zeros(int(bins), dtype=np.float64)
        corr_mean = 0.0

    # Uncorrelated random pairs across the target phase
    q_flat = q_grid[mask]
    rng = np.random.default_rng(seed)
    n_unc = int(max(1, n_uncorrelated))
    idx1 = rng.integers(0, n_indexed, size=n_unc)
    idx2 = rng.integers(0, n_indexed - 1, size=n_unc)
    idx2 = np.where(idx2 >= idx1, idx2 + 1, idx2)
    unc_angles = disorientation_angle(q_flat[idx1], q_flat[idx2], laue_group=laue_group)

    unc_clipped = np.clip(unc_angles, 0.0, max_angle)
    unc_density, _ = np.histogram(unc_clipped, bins=bin_edges, density=True)
    unc_mean = float(np.mean(unc_angles))

    return {
        "bin_edges": bin_edges,
        "bin_centers": bin_centers,
        "correlated_density": corr_density.astype(np.float64),
        "uncorrelated_density": unc_density.astype(np.float64),
        "mackenzie_pdf": mack.astype(np.float64),
        "correlated_mean": corr_mean,
        "uncorrelated_mean": unc_mean,
        "n_pairs": int(corr_angles.size),
        "max_angle": max_angle,
        "laue_group": laue_group,
    }


def compute_pole_figure(
    dataset: EBSDDataset,
    hkl: tuple[int, int, int] = (1, 0, 0),
    phase_id: int | None = None,
    projection: str = "equal_area",
    grid_res: int = 84,
    half_width_deg: float = 8.0,
    max_points: int = 6000,
    seed: int = 42,
) -> dict:
    """Compute a crystallographic pole figure {hkl} with exact MUD spherical KDE.

    Supports Lambert equal-area ('equal_area') and Wulff stereographic ('stereographic')
    upper-hemisphere projections onto the unit disk (r <= 1). Uniform random orientations
    yield MUD ≈ 1.0 across the entire disk including the equator.
    """
    pid, phase_info = _resolve_phase(dataset, phase_id)
    proj_norm = projection.strip().lower().replace("-", "_")
    if proj_norm in ("equal_area", "lambert", "schmidt"):
        proj_key = "equal_area"
    elif proj_norm in ("stereographic", "equal_angle", "wulff"):
        proj_key = "stereographic"
    else:
        raise ValueError(f"Unsupported projection '{projection}'; expected 'equal_area' or 'stereographic'.")

    hkl_tuple = (int(hkl[0]), int(hkl[1]), int(hkl[2]))
    hkl_label = _format_hkl_label(hkl_tuple)
    poles_c = _equivalent_poles(hkl_tuple, phase_info)  # (P, 3)

    # 2D evaluation grid over [-1, 1] x [-1, 1]
    lin = np.linspace(-1.0, 1.0, int(grid_res), dtype=np.float64)
    grid_x, grid_y = np.meshgrid(lin, lin, indexing="xy")
    r2 = grid_x * grid_x + grid_y * grid_y
    inside = r2 <= 1.0 + 1e-12
    mud_grid = np.full(grid_x.shape, np.nan, dtype=np.float64)

    eulers = _sample_phase_eulers(dataset, pid, max_points=max_points, seed=seed)
    if eulers.shape[0] == 0:
        mud_grid[inside] = 0.0
        return {
            "scatter_x": np.empty(0, dtype=np.float64),
            "scatter_y": np.empty(0, dtype=np.float64),
            "grid_x": grid_x,
            "grid_y": grid_y,
            "mud_grid": mud_grid,
            "max_mud": 0.0,
            "min_mud": 0.0,
            "hkl": hkl_tuple,
            "hkl_label": hkl_label,
            "projection": proj_key,
            "phase_name": phase_info.name,
        }

    # Sample-frame poles: v_s = g^T @ v_c
    R = euler_to_rotmat(eulers)  # (N, 3, 3)
    poles_s = np.einsum("nji,pj->npi", R, poles_c).reshape(-1, 3)

    # Flip to upper hemisphere (pz >= 0) for projection
    flip = poles_s[:, 2] < 0.0
    poles_upper = np.where(flip[:, None], -poles_s, poles_s)
    pz = np.clip(poles_upper[:, 2], 0.0, 1.0)

    if proj_key == "equal_area":
        denom = np.sqrt(1.0 + pz)
        scatter_x = poles_upper[:, 0] / denom
        scatter_y = poles_upper[:, 1] / denom

        # Inverse Lambert map on grid inside unit circle
        gx_in = grid_x[inside]
        gy_in = grid_y[inside]
        r2_in = np.minimum(1.0, r2[inside])
        scale = np.sqrt(np.maximum(0.0, 2.0 - r2_in))
        grid_vecs = np.column_stack([gx_in * scale, gy_in * scale, 1.0 - r2_in])
    else:
        denom = 1.0 + pz
        scatter_x = poles_upper[:, 0] / denom
        scatter_y = poles_upper[:, 1] / denom

        # Inverse stereographic map on grid inside unit circle
        gx_in = grid_x[inside]
        gy_in = grid_y[inside]
        r2_in = np.minimum(1.0, r2[inside])
        inv_d = 1.0 / (1.0 + r2_in)
        grid_vecs = np.column_stack([2.0 * gx_in * inv_d, 2.0 * gy_in * inv_d, (1.0 - r2_in) * inv_d])

    kappa = _half_width_to_kappa(half_width_deg)
    mud_vals = _antipodal_vmf_kde(grid_vecs, poles_upper, kappa=kappa)
    mud_grid[inside] = mud_vals

    return {
        "scatter_x": scatter_x,
        "scatter_y": scatter_y,
        "grid_x": grid_x,
        "grid_y": grid_y,
        "mud_grid": mud_grid,
        "max_mud": float(np.nanmax(mud_vals)) if mud_vals.size else 0.0,
        "min_mud": float(np.nanmin(mud_vals)) if mud_vals.size else 0.0,
        "hkl": hkl_tuple,
        "hkl_label": hkl_label,
        "projection": proj_key,
        "phase_name": phase_info.name,
    }


def _parse_ref_dir(ref_dir: str) -> tuple[str, np.ndarray]:
    key = ref_dir.strip().upper()
    if key in ("X", "X0", "RD"):
        return ("X", np.array([1.0, 0.0, 0.0], dtype=np.float64))
    if key in ("Y", "Y0", "TD"):
        return ("Y", np.array([0.0, 1.0, 0.0], dtype=np.float64))
    if key in ("Z", "Z0", "ND"):
        return ("Z", np.array([0.0, 0.0, 1.0], dtype=np.float64))
    raise ValueError(f"Unsupported ref_dir '{ref_dir}'; expected 'X', 'Y', or 'Z'.")


def _ipf_sector_geometry(crystal_system: str) -> dict:
    """Return stereographic fundamental triangle definition, folding fn, inside mask, and holohedral Laue group."""
    cs = crystal_system.lower()

    if cs == "cubic":
        x1 = np.sqrt(2.0) - 1.0
        x2 = (np.sqrt(3.0) - 1.0) / 2.0
        # Arc (X + 1)^2 + Y^2 = 2 from (x1, 0) to (x2, x2)
        t_max = np.arctan2(x2, x2 + 1.0)  # pi/12 = 15 deg? exact atan((sqrt(3)-1)/(sqrt(3)+1)) = 15 deg
        t_arc = np.linspace(0.0, t_max, 48)
        arc_x = -1.0 + np.sqrt(2.0) * np.cos(t_arc)
        arc_y = np.sqrt(2.0) * np.sin(t_arc)
        bx = np.concatenate([[0.0], arc_x, [0.0]])
        by = np.concatenate([[0.0], arc_y, [0.0]])
        vertices = [(0.0, 0.0, "[001]"), (float(x1), 0.0, "[011]"), (float(x2), float(x2), "[111]")]

        def fold(v: np.ndarray) -> np.ndarray:
            a = np.sort(np.abs(v), axis=-1)  # a0 <= a1 <= a2
            return np.stack([a[..., 1], a[..., 0], a[..., 2]], axis=-1)

        def inside_fn(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
            eps = 1e-9
            return (gy >= -eps) & (gx >= gy - eps) & ((gx + 1.0) ** 2 + gy ** 2 <= 2.0 + 1e-7)

        return {
            "holo_laue": 11,
            "xlim": (0.0, float(x1)),
            "ylim": (0.0, float(x2)),
            "boundary_x": bx,
            "boundary_y": by,
            "vertices": vertices,
            "fold": fold,
            "inside": inside_fn,
        }

    if cs == "hexagonal":
        t_arc = np.linspace(0.0, np.pi / 6.0, 48)
        bx = np.concatenate([[0.0], np.cos(t_arc), [0.0]])
        by = np.concatenate([[0.0], np.sin(t_arc), [0.0]])
        vertices = [
            (0.0, 0.0, "[0001]"),
            (1.0, 0.0, "[2-1-10]"),
            (float(np.sqrt(3.0) / 2.0), 0.5, "[10-10]"),
        ]

        def fold(v: np.ndarray) -> np.ndarray:
            z = np.abs(v[..., 2])
            rho = np.sqrt(np.maximum(0.0, 1.0 - z * z))
            phi = np.mod(np.arctan2(v[..., 1], v[..., 0]), np.pi / 3.0)
            phi = np.where(phi > np.pi / 6.0, np.pi / 3.0 - phi, phi)
            return np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=-1)

        def inside_fn(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
            eps = 1e-9
            return (gy >= -eps) & (gy <= gx / np.sqrt(3.0) + eps) & (gx * gx + gy * gy <= 1.0 + 1e-7)

        return {
            "holo_laue": 9,
            "xlim": (0.0, 1.0),
            "ylim": (0.0, 0.5),
            "boundary_x": bx,
            "boundary_y": by,
            "vertices": vertices,
            "fold": fold,
            "inside": inside_fn,
        }

    if cs == "trigonal":
        # Exact fundamental sector of Laue 7 (-3m, 321 setting): z >= 0, phi in [30 deg, 90 deg]
        t_arc = np.linspace(np.pi / 6.0, np.pi / 2.0, 48)
        bx = np.concatenate([[0.0], np.cos(t_arc), [0.0]])
        by = np.concatenate([[0.0], np.sin(t_arc), [0.0]])
        vertices = [
            (0.0, 0.0, "[0001]"),
            (float(np.sqrt(3.0) / 2.0), 0.5, "[10-10]"),
            (0.0, 1.0, "[01-10]"),
        ]

        def fold(v: np.ndarray) -> np.ndarray:
            # Flip through inversion (-I) to upper hemisphere z >= 0
            sign = np.where(v[..., 2] < 0.0, -1.0, 1.0)
            vu = v * sign[..., None]
            z = vu[..., 2]
            rho = np.sqrt(np.maximum(0.0, 1.0 - z * z))
            # Shift by -30 deg, fold modulo 120 deg with mirror at 60 deg, shift back +30 deg
            phi = np.mod(np.arctan2(vu[..., 1], vu[..., 0]) - np.pi / 6.0, 2.0 * np.pi / 3.0)
            phi = np.where(phi > np.pi / 3.0, 2.0 * np.pi / 3.0 - phi, phi) + np.pi / 6.0
            return np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=-1)

        def inside_fn(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
            eps = 1e-9
            return (gx >= -eps) & (gy >= gx / np.sqrt(3.0) - eps) & (gx * gx + gy * gy <= 1.0 + 1e-7)

        return {
            "holo_laue": 7,
            "xlim": (0.0, float(np.sqrt(3.0) / 2.0)),
            "ylim": (0.0, 1.0),
            "boundary_x": bx,
            "boundary_y": by,
            "vertices": vertices,
            "fold": fold,
            "inside": inside_fn,
        }

    if cs == "tetragonal":
        s2 = 1.0 / np.sqrt(2.0)
        t_arc = np.linspace(0.0, np.pi / 4.0, 48)
        bx = np.concatenate([[0.0], np.cos(t_arc), [0.0]])
        by = np.concatenate([[0.0], np.sin(t_arc), [0.0]])
        vertices = [(0.0, 0.0, "[001]"), (1.0, 0.0, "[100]"), (float(s2), float(s2), "[110]")]

        def fold(v: np.ndarray) -> np.ndarray:
            z = np.abs(v[..., 2])
            rho = np.sqrt(np.maximum(0.0, 1.0 - z * z))
            phi = np.mod(np.arctan2(v[..., 1], v[..., 0]), np.pi / 2.0)
            phi = np.where(phi > np.pi / 4.0, np.pi / 2.0 - phi, phi)
            return np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=-1)

        def inside_fn(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
            eps = 1e-9
            return (gy >= -eps) & (gy <= gx + eps) & (gx * gx + gy * gy <= 1.0 + 1e-7)

        return {
            "holo_laue": 5,
            "xlim": (0.0, 1.0),
            "ylim": (0.0, float(s2)),
            "boundary_x": bx,
            "boundary_y": by,
            "vertices": vertices,
            "fold": fold,
            "inside": inside_fn,
        }

    if cs == "orthorhombic":
        t_arc = np.linspace(0.0, np.pi / 2.0, 48)
        bx = np.concatenate([[0.0], np.cos(t_arc), [0.0]])
        by = np.concatenate([[0.0], np.sin(t_arc), [0.0]])
        vertices = [(0.0, 0.0, "[001]"), (1.0, 0.0, "[100]"), (0.0, 1.0, "[010]")]

        def fold(v: np.ndarray) -> np.ndarray:
            return np.abs(v)

        def inside_fn(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
            eps = 1e-9
            return (gx >= -eps) & (gy >= -eps) & (gx * gx + gy * gy <= 1.0 + 1e-7)

        return {
            "holo_laue": 3,
            "xlim": (0.0, 1.0),
            "ylim": (0.0, 1.0),
            "boundary_x": bx,
            "boundary_y": by,
            "vertices": vertices,
            "fold": fold,
            "inside": inside_fn,
        }

    if cs == "monoclinic":
        t_arc = np.linspace(0.0, np.pi, 72)
        bx = np.concatenate([[-1.0], np.cos(t_arc), [-1.0]])
        by = np.concatenate([[0.0], np.sin(t_arc), [0.0]])
        vertices = [(0.0, 0.0, "[001]"), (1.0, 0.0, "[100]"), (0.0, 1.0, "[010]")]

        def fold(v: np.ndarray) -> np.ndarray:
            # Laue 2 (2/m, unique axis b // y): -Ry(180) maps y -> -y leaving (x, z) fixed;
            # Ry(180) maps (x, y, z) -> (-x, y, -z) to bring z >= 0.
            sign_z = np.where(v[..., 2] < 0.0, -1.0, 1.0)
            return np.stack([v[..., 0] * sign_z, np.abs(v[..., 1]), np.abs(v[..., 2])], axis=-1)

        def inside_fn(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
            eps = 1e-9
            return (gy >= -eps) & (gx * gx + gy * gy <= 1.0 + 1e-7)

        return {
            "holo_laue": 2,
            "xlim": (-1.0, 1.0),
            "ylim": (0.0, 1.0),
            "boundary_x": bx,
            "boundary_y": by,
            "vertices": vertices,
            "fold": fold,
            "inside": inside_fn,
        }

    # Triclinic fallback: full upper hemisphere disk
    t_arc = np.linspace(0.0, 2.0 * np.pi, 96)
    bx = np.cos(t_arc)
    by = np.sin(t_arc)
    vertices = [(0.0, 0.0, "[001]"), (1.0, 0.0, "[100]"), (0.0, 1.0, "[010]")]

    def fold(v: np.ndarray) -> np.ndarray:
        sign = np.where(v[..., 2] < 0.0, -1.0, 1.0)
        return v * sign[..., None]

    def inside_fn(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        return gx * gx + gy * gy <= 1.0 + 1e-7

    return {
        "holo_laue": 1,
        "xlim": (-1.0, 1.0),
        "ylim": (-1.0, 1.0),
        "boundary_x": bx,
        "boundary_y": by,
        "vertices": vertices,
        "fold": fold,
        "inside": inside_fn,
    }


def compute_inverse_pole_figure(
    dataset: EBSDDataset,
    ref_dir: str = "Z",
    phase_id: int | None = None,
    grid_res: int = 72,
    half_width_deg: float = 8.0,
    max_points: int = 6000,
    seed: int = 42,
) -> dict:
    """Compute an Inverse Pole Figure (IPF) with exact symmetry-folded spherical KDE in MUD.

    Projects sample reference direction ('X', 'Y', or 'Z') into the crystal fundamental
    stereographic triangle (Cubic [001]-[011]-[111], HCP [0001]-[2-1-10]-[10-10],
    Tetragonal, Orthorhombic, etc.). Uses full Laue symmetry orbit averaging so uniform
    random orientations yield MUD ≈ 1.0 everywhere including triangle edges and vertices.
    """
    pid, phase_info = _resolve_phase(dataset, phase_id)
    ref_key, d_sample = _parse_ref_dir(ref_dir)
    cs = phase_info.crystal_system
    geom = _ipf_sector_geometry(cs)

    x0, x1 = geom["xlim"]
    y0, y1 = geom["ylim"]
    pad_x = 0.015 * (x1 - x0)
    pad_y = 0.015 * (y1 - y0)
    gx_1d = np.linspace(x0 - pad_x, x1 + pad_x, int(grid_res), dtype=np.float64)
    gy_1d = np.linspace(y0 - pad_y, y1 + pad_y, int(grid_res), dtype=np.float64)
    grid_x, grid_y = np.meshgrid(gx_1d, gy_1d, indexing="xy")

    inside = geom["inside"](grid_x, grid_y)
    mud_grid = np.full(grid_x.shape, np.nan, dtype=np.float64)

    eulers = _sample_phase_eulers(dataset, pid, max_points=max_points, seed=seed)
    if eulers.shape[0] == 0:
        mud_grid[inside] = 0.0
        return {
            "scatter_x": np.empty(0, dtype=np.float64),
            "scatter_y": np.empty(0, dtype=np.float64),
            "grid_x": grid_x,
            "grid_y": grid_y,
            "mud_grid": mud_grid,
            "boundary_x": geom["boundary_x"],
            "boundary_y": geom["boundary_y"],
            "vertices": geom["vertices"],
            "max_mud": 0.0,
            "min_mud": 0.0,
            "ref_dir": ref_key,
            "crystal_system": cs,
            "phase_name": phase_info.name,
        }

    # Crystal direction parallel to sample ref_dir: v_c = g @ d_sample
    R = euler_to_rotmat(eulers)  # (N, 3, 3)
    v_c = R @ d_sample           # (N, 3)
    v_c /= np.linalg.norm(v_c, axis=1, keepdims=True)

    # Fold scatter points into fundamental triangle and stereographically project
    v_fold = geom["fold"](v_c)
    denom = 1.0 + np.clip(v_fold[:, 2], 0.0, 1.0)
    scatter_x = v_fold[:, 0] / denom
    scatter_y = v_fold[:, 1] / denom

    # Inverse stereographic map for grid points inside the fundamental sector
    gx_in = grid_x[inside]
    gy_in = grid_y[inside]
    r2_in = gx_in * gx_in + gy_in * gy_in
    inv_d = 1.0 / (1.0 + r2_in)
    grid_vecs = np.column_stack([2.0 * gx_in * inv_d, 2.0 * gy_in * inv_d, (1.0 - r2_in) * inv_d])

    # Evaluate exact Laue-symmetrized antipodal vMF KDE:
    # Average K_kappa(v_c, S_k^T q) over all proper symmetry ops S_k of the holohedral group.
    sym_R = quat_to_rotmat(get_symmetry_quats(geom["holo_laue"]))  # (N_sym, 3, 3)
    kappa = _half_width_to_kappa(half_width_deg)
    n_sym = sym_R.shape[0]
    n_grid_in = grid_vecs.shape[0]

    # Transform grid_vecs by S_k^T: (n_sym, M, 3) -> evaluate against v_c in chunks
    mud_acc = np.zeros(n_grid_in, dtype=np.float64)
    for k in range(n_sym):
        # S_k^T @ q for row vectors q is q @ S_k
        rot_grid = grid_vecs @ sym_R[k]
        mud_acc += _antipodal_vmf_kde(rot_grid, v_c, kappa=kappa)
    mud_vals = mud_acc / float(n_sym)
    mud_grid[inside] = mud_vals

    return {
        "scatter_x": scatter_x,
        "scatter_y": scatter_y,
        "grid_x": grid_x,
        "grid_y": grid_y,
        "mud_grid": mud_grid,
        "boundary_x": geom["boundary_x"],
        "boundary_y": geom["boundary_y"],
        "vertices": geom["vertices"],
        "max_mud": float(np.nanmax(mud_vals)) if mud_vals.size else 0.0,
        "min_mud": float(np.nanmin(mud_vals)) if mud_vals.size else 0.0,
        "ref_dir": ref_key,
        "crystal_system": cs,
        "phase_name": phase_info.name,
    }


def compute_odf_sections(
    dataset: EBSDDataset,
    phi2_sections: tuple[float, ...] = (0.0, 45.0, 65.0),
    phase_id: int | None = None,
    step_deg: float = 5.0,
    half_width_deg: float = 8.0,
    max_points: int = 4000,
    seed: int = 42,
    sample_symmetry: str = "orthorhombic",
) -> dict:
    """Compute Bunge ODF sections f(phi1, Phi, phi2) on [0, 90] x [0, 90] in MUD units.

    Uses the exact SO(3) von Mises-Fisher kernel:
        psi_kappa(w) = exp(kappa * (cos(w) - 1)) / (i0e(kappa) - i1e(kappa))
    averaged over crystal proper point-group symmetry and sample symmetry (orthorhombic D2
    by default for standard [0, 90]^3 cubic Euler space), ensuring uniform random orientations
    yield MUD ≈ 1.0 everywhere.
    """
    pid, phase_info = _resolve_phase(dataset, phase_id)
    laue_group = int(phase_info.laue_group)

    step = float(max(1.0, step_deg))
    phi1_deg = np.arange(0.0, 90.0 + 1e-9, step, dtype=np.float64)
    Phi_deg = np.arange(0.0, 90.0 + 1e-9, step, dtype=np.float64)
    if phi1_deg[-1] < 90.0 - 1e-6:
        phi1_deg = np.append(phi1_deg, 90.0)
    if Phi_deg[-1] < 90.0 - 1e-6:
        Phi_deg = np.append(Phi_deg, 90.0)

    n_phi1 = phi1_deg.size
    n_Phi = Phi_deg.size
    sec_list = [float(p2) for p2 in phi2_sections]

    eulers = _sample_phase_eulers(dataset, pid, max_points=max_points, seed=seed)
    if eulers.shape[0] == 0 or not sec_list:
        empty_sections = {p2: np.zeros((n_Phi, n_phi1), dtype=np.float64) for p2 in sec_list}
        return {
            "phi1_deg": phi1_deg,
            "Phi_deg": Phi_deg,
            "sections": empty_sections,
            "max_mud": 0.0,
            "phase_name": phase_info.name,
        }

    q_samples = euler_to_quat(eulers)  # (N, 4)
    n_samp = q_samples.shape[0]
    q_T = np.ascontiguousarray(q_samples.T, dtype=np.float32)  # (4, N)

    # Build grid quaternions for all requested phi2 sections together
    P1, PP = np.meshgrid(phi1_deg, Phi_deg, indexing="xy")  # (n_Phi, n_phi1)
    m_per_sec = P1.size
    grid_euler_list = [
        np.column_stack([P1.ravel(), PP.ravel(), np.full(m_per_sec, p2, dtype=np.float64)])
        for p2 in sec_list
    ]
    all_grid_eulers = np.vstack(grid_euler_list)
    gq = euler_to_quat(all_grid_eulers)  # (M_total, 4)
    m_total = gq.shape[0]

    sym_q = get_symmetry_quats(laue_group)  # (N_crys, 4)
    if sample_symmetry.strip().lower().startswith("ortho"):
        samp_q = _ORTHORHOMBIC_SAMPLE_QUATS
    else:
        samp_q = _ORTHORHOMBIC_SAMPLE_QUATS[:1]

    kappa = _half_width_to_kappa(half_width_deg)
    bessel_denom = float(i0e(kappa) - i1e(kappa))
    if bessel_denom <= 0.0:
        bessel_denom = 1e-15
    norm_const = 1.0 / bessel_denom

    # Use sparse threshold optimization when kernel is sufficiently localized (exp(-20) = 2e-9)
    cutoff_sq = 1.0 - 10.0 / kappa
    use_sparse = cutoff_sq > 0.35
    dot_thr = np.float32(np.sqrt(max(0.0, cutoff_sq)))
    two_k32 = np.float32(2.0 * kappa)
    one32 = np.float32(1.0)

    acc = np.zeros(m_total, dtype=np.float64)
    n_total_ops = sym_q.shape[0] * samp_q.shape[0]

    for sq in sym_q:
        sg = quat_mul(sq[None, :], gq)
        for rq in samp_q:
            sgr = quat_mul(sg, rq[None, :]).astype(np.float32)
            dots = sgr @ q_T  # (M_total, N) float32 BLAS
            if use_sparse:
                mask = (dots > dot_thr) | (dots < -dot_thr)
                flat_idx = np.flatnonzero(mask)
                if flat_idx.size > 0:
                    d_sel = dots.ravel()[flat_idx]
                    vals = np.exp(two_k32 * (d_sel * d_sel - one32))
                    rows = flat_idx // n_samp
                    acc += np.bincount(rows, weights=vals, minlength=m_total)
            else:
                np.square(dots, out=dots)
                dots -= one32
                dots *= two_k32
                np.exp(dots, out=dots)
                acc += dots.sum(axis=1, dtype=np.float64)

    mud_flat = (norm_const / float(n_total_ops * n_samp)) * acc

    sections: dict[float, np.ndarray] = {}
    max_mud = 0.0
    for idx_s, p2 in enumerate(sec_list):
        sl = mud_flat[idx_s * m_per_sec : (idx_s + 1) * m_per_sec].reshape(n_Phi, n_phi1)
        sections[p2] = sl
        sec_max = float(np.max(sl)) if sl.size else 0.0
        if sec_max > max_mud:
            max_mud = sec_max

    return {
        "phi1_deg": phi1_deg,
        "Phi_deg": Phi_deg,
        "sections": sections,
        "max_mud": max_mud,
        "phase_name": phase_info.name,
    }


def compute_line_profile(
    dataset: EBSDDataset,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    n_samples: int | None = None,
) -> dict:
    """Sample orientation and misorientation profile along pixel segment (x0, y0) -> (x1, y1).

    Returns
    -------
    dict
        Keys: 'distance_um', 'p2p_deg' (point-to-point disorientation),
        'p2o_deg' (point-to-origin disorientation from first indexed pixel),
        'bc', 'phase', 'euler', 'coords_xy'.
    """
    x0, y0 = float(start_xy[0]), float(start_xy[1])
    x1, y1 = float(end_xy[0]), float(end_xy[1])

    if n_samples is None:
        dist_px = float(np.hypot(x1 - x0, y1 - y0))
        n_pts = max(2, int(np.ceil(dist_px)) + 1)
    else:
        n_pts = max(2, int(n_samples))

    xs = np.linspace(x0, x1, n_pts, dtype=np.float64)
    ys = np.linspace(y0, y1, n_pts, dtype=np.float64)
    coords_xy = np.column_stack([xs, ys])

    cols = np.clip(np.rint(xs).astype(int), 0, dataset.nx - 1)
    rows = np.clip(np.rint(ys).astype(int), 0, dataset.ny - 1)

    distance_um = np.hypot((xs - xs[0]) * dataset.x_step, (ys - ys[0]) * dataset.y_step)
    phase = dataset.phase[rows, cols].astype(np.int16)
    bc = dataset.bc[rows, cols].astype(np.float32)
    euler = np.column_stack(
        [dataset.euler1[rows, cols], dataset.euler2[rows, cols], dataset.euler3[rows, cols]]
    ).astype(np.float32)

    p2p_deg = np.full(n_pts, np.nan, dtype=np.float32)
    p2o_deg = np.full(n_pts, np.nan, dtype=np.float32)

    indexed = phase > 0
    if np.any(indexed):
        quats = euler_to_quat(euler.astype(np.float64))  # (n_pts, 4)

        # Point-to-point disorientation
        if indexed[0]:
            p2p_deg[0] = 0.0
        same_prev = indexed[1:] & (phase[1:] == phase[:-1])
        if np.any(same_prev):
            for pid in np.unique(phase[1:][same_prev]):
                pid_int = int(pid)
                pinfo = dataset.phases.get(pid_int)
                laue = pinfo.laue_group if pinfo is not None else 11
                m = same_prev & (phase[1:] == pid_int)
                idx_m = np.nonzero(m)[0] + 1
                ang = disorientation_angle(quats[idx_m - 1], quats[idx_m], laue_group=laue)
                p2p_deg[idx_m] = ang.astype(np.float32)

        # Point-to-origin disorientation from first indexed pixel
        orig_idx = int(np.nonzero(indexed)[0][0])
        orig_pid = int(phase[orig_idx])
        orig_info = dataset.phases.get(orig_pid)
        orig_laue = orig_info.laue_group if orig_info is not None else 11
        same_orig = phase == orig_pid
        idx_o = np.nonzero(same_orig)[0]
        q_orig = np.broadcast_to(quats[orig_idx], (idx_o.size, 4))
        p2o_deg[idx_o] = disorientation_angle(q_orig, quats[idx_o], laue_group=orig_laue).astype(np.float32)
        p2o_deg[orig_idx] = 0.0

    return {
        "distance_um": distance_um,
        "p2p_deg": p2p_deg,
        "p2o_deg": p2o_deg,
        "bc": bc,
        "phase": phase,
        "euler": euler,
        "coords_xy": coords_xy,
    }


def get_unit_cell_geometry(
    euler_deg: tuple[float, float, float],
    crystal_system: str = "cubic",
    lattice_abc: tuple[float, float, float] = (3.6, 3.6, 3.6),
) -> dict:
    """Return 3D rotated crystal unit cell wireframe in sample coordinates (v_s = g^T @ v_c).

    Supports 'cubic', 'tetragonal', 'orthorhombic' cuboids as well as 'hexagonal'/'trigonal'
    hexagonal prisms, centered at the origin and normalized to unit scale.

    Returns
    -------
    dict
        Keys: 'vertices' (N, 3), 'edges' (list[(i, j)]), 'faces' (list[tuple[int, ...]]),
        'axes_vectors' ((3, 3) rotated a, b, c unit vectors), 'crystal_system'.
    """
    cs = crystal_system.strip().lower()
    a, b, c = (float(lattice_abc[0]), float(lattice_abc[1]), float(lattice_abc[2]))
    a = a if a > 0 else 1.0
    b = b if b > 0 else a
    c = c if c > 0 else a

    g = euler_to_rotmat(np.asarray(euler_deg, dtype=np.float64))  # (3, 3)

    if cs in ("hexagonal", "trigonal", "hcp"):
        scale = max(2.0 * a, c)
        r = a / scale
        hz = 0.5 * c / scale
        angles = np.deg2rad(np.arange(6, dtype=np.float64) * 60.0)
        cx = r * np.cos(angles)
        cy = r * np.sin(angles)
        bot = np.column_stack([cx, cy, np.full(6, -hz)])
        top = np.column_stack([cx, cy, np.full(6, +hz)])
        verts_c = np.vstack([bot, top])  # (12, 3)

        edges: list[tuple[int, int]] = []
        for k in range(6):
            edges.append((k, (k + 1) % 6))
            edges.append((6 + k, 6 + (k + 1) % 6))
            edges.append((k, 6 + k))

        faces: list[tuple[int, ...]] = [
            (0, 5, 4, 3, 2, 1),          # bottom (-c)
            (6, 7, 8, 9, 10, 11),        # top (+c)
        ]
        for k in range(6):
            kn = (k + 1) % 6
            faces.append((k, kn, 6 + kn, 6 + k))

        axes_c = np.array(
            [
                [1.0, 0.0, 0.0],
                [-0.5, np.sqrt(3.0) / 2.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        cs_out = "hexagonal" if cs == "hcp" else cs
    else:
        scale = max(a, b, c)
        hx = 0.5 * a / scale
        hy = 0.5 * b / scale
        hz = 0.5 * c / scale
        verts_c = np.array(
            [
                [-hx, -hy, -hz],
                [+hx, -hy, -hz],
                [+hx, +hy, -hz],
                [-hx, +hy, -hz],
                [-hx, -hy, +hz],
                [+hx, -hy, +hz],
                [+hx, +hy, +hz],
                [-hx, +hy, +hz],
            ],
            dtype=np.float64,
        )
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        faces = [
            (0, 3, 2, 1),  # -z
            (4, 5, 6, 7),  # +z
            (0, 1, 5, 4),  # -y
            (2, 3, 7, 6),  # +y
            (0, 4, 7, 3),  # -x
            (1, 2, 6, 5),  # +x
        ]
        axes_c = np.eye(3, dtype=np.float64)
        cs_out = cs

    # Passive Bunge convention: v_c = g @ v_s  =>  v_s = g^T @ v_c = v_c @ g (row vectors)
    verts_s = verts_c @ g
    axes_s = axes_c @ g

    return {
        "vertices": verts_s,
        "edges": edges,
        "faces": faces,
        "axes_vectors": axes_s,
        "crystal_system": cs_out,
    }
