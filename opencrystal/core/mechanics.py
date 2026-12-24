"""Crystallographic slip systems, Schmid factor analysis, and slip trace geometry."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .crystallography import euler_to_rotmat
from .dataset import EBSDDataset


def _unit_vec(v: tuple[float, float, float]) -> tuple[float, float, float]:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n <= 0.0:
        raise ValueError("Zero-length vector in slip system definition")
    arr = arr / n
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _build_fcc_111_110() -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    planes = [(1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)]
    dirs = [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]
    out: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for p in planes:
        for d in dirs:
            if p[0] * d[0] + p[1] * d[1] + p[2] * d[2] == 0:
                out.append((_unit_vec(p), _unit_vec(d)))
    return out


def _build_bcc_110_111() -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    planes = [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]
    dirs = [(1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)]
    out: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for p in planes:
        for d in dirs:
            if p[0] * d[0] + p[1] * d[1] + p[2] * d[2] == 0:
                out.append((_unit_vec(p), _unit_vec(d)))
    return out


def _build_bcc_112_111() -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    planes: list[tuple[int, int, int]] = []
    for pos2 in range(3):
        for s1 in (1, -1):
            for s2 in (1, -1):
                vec = [0, 0, 0]
                vec[pos2] = 2
                others = [i for i in range(3) if i != pos2]
                vec[others[0]] = s1
                vec[others[1]] = s2
                planes.append((vec[0], vec[1], vec[2]))
    dirs = [(1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)]
    out: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for p in planes:
        for d in dirs:
            if p[0] * d[0] + p[1] * d[1] + p[2] * d[2] == 0:
                out.append((_unit_vec(p), _unit_vec(d)))
    return out


def _build_hcp_systems() -> dict[str, list[tuple[tuple[float, float, float], tuple[float, float, float]]]]:
    """Build HCP slip systems in standard EBSD Cartesian crystal frame (a1=[2-1-10]//X_c, c=[0001]//Z_c)."""
    s3 = float(np.sqrt(3.0))
    # Ideal close-packed c/a ratio sqrt(8/3)
    c_over_a = float(np.sqrt(8.0 / 3.0))

    # Three <11-20> close-packed Burgers directions (a1, a2, a3)
    b1 = _unit_vec((1.0, 0.0, 0.0))             # [ 2 -1 -1 0]
    b2 = _unit_vec((-0.5, 0.5 * s3, 0.0))       # [-1  2 -1 0]
    b3 = _unit_vec((-0.5, -0.5 * s3, 0.0))      # [-1 -1  2 0]

    # Basal {0001}<11-20> (3 systems)
    basal_n = (0.0, 0.0, 1.0)
    basal = [(basal_n, b1), (basal_n, b2), (basal_n, b3)]

    # Prismatic {10-10}<11-20> (3 systems)
    # Plane normal for (h, k, i, l) is proportional to (h, (h + 2k)/sqrt(3), l / (c/a))
    # (0, 1, -1, 0) -> (0, 1, 0) perp b1
    # (1, 0, -1, 0) -> (sqrt(3)/2, 1/2, 0) perp b2
    # (-1, 1, 0, 0) -> (-sqrt(3)/2, 1/2, 0) perp b3
    p_n1 = _unit_vec((0.0, 1.0, 0.0))
    p_n2 = _unit_vec((0.5 * s3, 0.5, 0.0))
    p_n3 = _unit_vec((-0.5 * s3, 0.5, 0.0))
    prismatic = [(p_n1, b1), (p_n2, b2), (p_n3, b3)]

    # Pyramidal <a> {10-11}<11-20> (6 systems)
    # Horizontal norm of (h, (h+2k)/sqrt(3)) for {10-10} is 2/sqrt(3)
    nz_mag = (0.5 * s3) / c_over_a
    pyramidal: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for (nx_h, ny_h, _), b_vec in prismatic:
        pyramidal.append((_unit_vec((nx_h, ny_h, nz_mag)), b_vec))
        pyramidal.append((_unit_vec((nx_h, ny_h, -nz_mag)), b_vec))

    return {
        "HCP Basal {0001}<11-20>": basal,
        "HCP Prismatic {10-10}<11-20>": prismatic,
        "HCP Pyramidal <a> {10-11}<11-20>": pyramidal,
    }


_FCC_111_110 = _build_fcc_111_110()
_BCC_110_111 = _build_bcc_110_111()
_BCC_112_111 = _build_bcc_112_111()
_HCP_SYSTEMS = _build_hcp_systems()

SLIP_SYSTEMS: dict[str, list[tuple[tuple[float, float, float], tuple[float, float, float]]]] = {
    "FCC {111}<110>": _FCC_111_110,
    "BCC {110}<111>": _BCC_110_111,
    "BCC {112}<111>": _BCC_112_111,
    "BCC {110}+{112}<111>": _BCC_110_111 + _BCC_112_111,
    **_HCP_SYSTEMS,
}


@dataclass
class SchmidResult:
    """Maximum Schmid factor, active slip system index, and sample-surface slip trace angle."""

    schmid_map: np.ndarray            # float32, shape (ny, nx), in [0, 0.5], NaN unindexed
    active_system_map: np.ndarray     # int16, shape (ny, nx), 0..M-1 or -1 unindexed
    slip_trace_angle_map: np.ndarray  # float32, shape (ny, nx), degrees [0, 180) on sample XY, NaN unindexed
    system_name: str
    loading_dir: tuple[float, float, float]
    mean_schmid: float


def compute_schmid_factor(
    dataset: EBSDDataset,
    loading_dir: tuple[float, float, float] = (1.0, 0.0, 0.0),
    slip_family: str = "FCC {111}<110>",
    phase_id: int | None = None,
) -> SchmidResult:
    """Compute maximum Schmid factor and active slip trace angle across an EBSD map.

    Uses passive Bunge orientation matrices ``g = euler_to_rotmat(euler)`` such that
    ``v_crystal = g @ v_sample`` and ``v_sample = g^T @ v_crystal``.

    Parameters
    ----------
    dataset : EBSDDataset
        Input EBSD map.
    loading_dir : tuple[float, float, float]
        Uniaxial loading axis in sample coordinates (RD, TD, ND). Normalized internally.
    slip_family : str
        Key in ``SLIP_SYSTEMS`` (e.g., ``"FCC {111}<110>"``, ``"BCC {110}<111>"``).
    phase_id : int | None
        If provided, compute only for pixels belonging to ``phase_id``; otherwise all indexed pixels.

    Returns
    -------
    SchmidResult
    """
    if slip_family not in SLIP_SYSTEMS:
        raise ValueError(
            f"Unknown slip_family '{slip_family}'. Available: {list(SLIP_SYSTEMS.keys())}"
        )

    load_raw = np.asarray(loading_dir, dtype=np.float64)
    if load_raw.shape != (3,):
        raise ValueError(f"loading_dir must have 3 components, got shape {load_raw.shape}")
    load_norm = float(np.linalg.norm(load_raw))
    if load_norm <= 0.0:
        raise ValueError("loading_dir cannot be the zero vector")
    load_unit = load_raw / load_norm
    load_tuple = (float(loading_dir[0]), float(loading_dir[1]), float(loading_dir[2]))

    ny, nx = dataset.shape
    schmid_map = np.full((ny, nx), np.nan, dtype=np.float32)
    active_system_map = np.full((ny, nx), -1, dtype=np.int16)
    slip_trace_angle_map = np.full((ny, nx), np.nan, dtype=np.float32)

    valid = (dataset.phase == int(phase_id)) if phase_id is not None else (dataset.phase > 0)
    if not np.any(valid):
        return SchmidResult(
            schmid_map=schmid_map,
            active_system_map=active_system_map,
            slip_trace_angle_map=slip_trace_angle_map,
            system_name=slip_family,
            loading_dir=load_tuple,
            mean_schmid=0.0,
        )

    systems = SLIP_SYSTEMS[slip_family]
    normals = np.array([pair[0] for pair in systems], dtype=np.float64)   # (K, 3)
    burgers = np.array([pair[1] for pair in systems], dtype=np.float64)   # (K, 3)

    eulers = np.stack(
        [dataset.euler1[valid], dataset.euler2[valid], dataset.euler3[valid]],
        axis=-1,
    )
    rotmats = np.asarray(euler_to_rotmat(eulers), dtype=np.float64)  # (N_val, 3, 3)

    # Transform sample loading vector to crystal frame: L_c = g @ L_s
    load_c = np.einsum("nij,j->ni", rotmats, load_unit)  # (N_val, 3)

    # Schmid factor m_k = |cos(phi_k) * cos(lambda_k)| for all K systems simultaneously
    cos_phi = load_c @ normals.T   # (N_val, K)
    cos_lam = load_c @ burgers.T   # (N_val, K)
    sf_all = np.clip(np.abs(cos_phi * cos_lam), 0.0, 0.5)

    active_idx = np.argmax(sf_all, axis=1)
    max_sf = sf_all[np.arange(sf_all.shape[0]), active_idx]

    # Active slip plane normal in sample coordinates: n_s = g^T @ n_c
    n_c_active = normals[active_idx]  # (N_val, 3)
    n_s = np.einsum("nji,nj->ni", rotmats, n_c_active)  # (N_val, 3)

    # Slip trace on sample XY plane (z = 0) is t = n_s x z_hat = (n_sy, -n_sx, 0)
    in_plane_norm = np.hypot(n_s[:, 0], n_s[:, 1])
    trace_deg = np.full(n_s.shape[0], np.nan, dtype=np.float32)
    has_trace = in_plane_norm > 1e-8
    if np.any(has_trace):
        ang = (np.degrees(np.arctan2(-n_s[has_trace, 0], n_s[has_trace, 1])) % 180.0).astype(np.float32)
        ang = np.where(ang >= np.float32(180.0), np.float32(0.0), ang)
        ang = np.where(ang < np.float32(0.0), np.float32(0.0), ang)
        trace_deg[has_trace] = ang

    schmid_map[valid] = np.clip(max_sf.astype(np.float32), np.float32(0.0), np.float32(0.5))
    active_system_map[valid] = active_idx.astype(np.int16)
    slip_trace_angle_map[valid] = trace_deg

    mean_schmid = float(np.mean(max_sf))
    return SchmidResult(
        schmid_map=schmid_map,
        active_system_map=active_system_map,
        slip_trace_angle_map=slip_trace_angle_map,
        system_name=slip_family,
        loading_dir=load_tuple,
        mean_schmid=mean_schmid,
    )
