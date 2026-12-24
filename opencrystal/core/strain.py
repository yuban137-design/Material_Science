"""Local misorientation (KAM), geometrically necessary dislocation (GND) density, and recrystallization analysis."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .crystallography import disorientation_angle, euler_to_quat
from .dataset import EBSDDataset
from .grains import GrainResult


# AZtecCrystal-inspired RGB palette for recrystallization classification
_REX_RGB_LUT = np.array(
    [
        [0, 0, 0],        # 0: Unindexed / excluded
        [46, 125, 246],   # 1: Recrystallized (Blue)
        [250, 204, 21],   # 2: Substructured (Yellow)
        [239, 68, 68],    # 3: Deformed (Red)
    ],
    dtype=np.uint8,
)


def compute_kam(
    dataset: EBSDDataset,
    kernel_size: int = 3,
    max_angle_deg: float = 5.0,
    perimeter_only: bool = False,
) -> np.ndarray:
    """Compute Kernel Average Misorientation (KAM) in degrees via vectorized neighbor shifts.

    Parameters
    ----------
    dataset : EBSDDataset
        Input EBSD map.
    kernel_size : int
        Odd kernel width (3, 5, 7 corresponding to 1st, 2nd, 3rd neighbor shells).
    max_angle_deg : float
        Upper cut-off misorientation (degrees) to exclude grain boundaries from the kernel average.
    perimeter_only : bool
        If True, average only over the outer shell (Chebyshev distance == radius);
        if False, average over all neighbors inside the kernel.

    Returns
    -------
    np.ndarray
        float32 array of shape (ny, nx) in degrees; NaN for unindexed pixels or pixels
        without any valid same-phase neighbor below max_angle_deg.
    """
    if kernel_size < 3 or kernel_size % 2 != 1:
        raise ValueError(f"kernel_size must be an odd integer >= 3 (e.g. 3, 5, 7), got {kernel_size}")

    ny, nx = dataset.shape
    radius = (kernel_size - 1) // 2
    phase = dataset.phase
    indexed = phase > 0

    kam = np.full((ny, nx), np.nan, dtype=np.float32)
    if not np.any(indexed):
        return kam

    quats = np.zeros((ny, nx, 4), dtype=np.float64)
    quats[..., 0] = 1.0
    eulers = np.stack(
        [dataset.euler1[indexed], dataset.euler2[indexed], dataset.euler3[indexed]],
        axis=-1,
    )
    quats[indexed] = euler_to_quat(eulers)

    # Enumerate half-space neighbor offsets (dr, dc) exploiting pair symmetry
    offsets: list[tuple[int, int]] = []
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            if perimeter_only and max(abs(dr), abs(dc)) != radius:
                continue
            if dr > 0 or (dr == 0 and dc > 0):
                offsets.append((dr, dc))

    unique_pids = [int(p) for p in np.unique(phase[indexed])]
    laue_by_pid = {
        pid: (int(dataset.phases[pid].laue_group) if pid in dataset.phases else 11)
        for pid in unique_pids
    }

    sum_ang = np.zeros((ny, nx), dtype=np.float64)
    cnt = np.zeros((ny, nx), dtype=np.int32)

    for dr, dc in offsets:
        r_a0 = max(0, -dr)
        r_a1 = ny - max(0, dr)
        c_a0 = max(0, -dc)
        c_a1 = nx - max(0, dc)
        if r_a1 <= r_a0 or c_a1 <= c_a0:
            continue

        sl_a = (slice(r_a0, r_a1), slice(c_a0, c_a1))
        sl_b = (slice(r_a0 + dr, r_a1 + dr), slice(c_a0 + dc, c_a1 + dc))

        pa = phase[sl_a]
        pb = phase[sl_b]
        same = (pa > 0) & (pa == pb)
        if not np.any(same):
            continue

        qa = quats[sl_a]
        qb = quats[sl_b]

        ang_buf = np.full(pa.shape, np.nan, dtype=np.float64)
        for pid in unique_pids:
            mask = same & (pa == pid)
            if not np.any(mask):
                continue
            ang_buf[mask] = disorientation_angle(qa[mask], qb[mask], laue_group=laue_by_pid[pid])

        ok = same & (ang_buf <= max_angle_deg)
        if not np.any(ok):
            continue

        vals = np.where(ok, ang_buf, 0.0)
        ok_i32 = ok.astype(np.int32)
        sum_ang[sl_a] += vals
        cnt[sl_a] += ok_i32
        sum_ang[sl_b] += vals
        cnt[sl_b] += ok_i32

    valid = indexed & (cnt > 0)
    kam[valid] = (sum_ang[valid] / cnt[valid]).astype(np.float32)
    return kam


def compute_gnd(
    dataset: EBSDDataset,
    kam_deg: np.ndarray | None = None,
    kernel_size: int = 3,
    max_angle_deg: float = 5.0,
    alpha: float = 2.0,
    burgers_m: float | None = None,
) -> np.ndarray:
    """Estimate Geometrically Necessary Dislocation (GND) density (m^-2) via Kubin-Mortensen.

    Uses ``rho_GND = alpha * theta_rad / (u * b)`` where ``u = radius * mean(x_step, y_step) * 1e-6``
    and ``b`` defaults to each phase's ``default_burgers_m``.

    Returns
    -------
    np.ndarray
        float64 array of shape (ny, nx) in m^-2; NaN where unindexed or KAM is NaN.
    """
    if kernel_size < 3 or kernel_size % 2 != 1:
        raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}")

    if kam_deg is None:
        kam_arr = compute_kam(dataset, kernel_size=kernel_size, max_angle_deg=max_angle_deg)
    else:
        kam_arr = np.asarray(kam_deg, dtype=np.float64)
        if kam_arr.shape != dataset.shape:
            raise ValueError(
                f"kam_deg shape {kam_arr.shape} does not match dataset shape {dataset.shape}"
            )

    ny, nx = dataset.shape
    radius = (kernel_size - 1) // 2
    step_um = 0.5 * (float(dataset.x_step) + float(dataset.y_step))
    if step_um <= 0.0:
        raise ValueError(f"Invalid dataset step size: x_step={dataset.x_step}, y_step={dataset.y_step}")
    u_m = float(radius) * step_um * 1e-6

    b_map = np.full((ny, nx), np.nan, dtype=np.float64)
    indexed = dataset.phase > 0
    if burgers_m is not None:
        if burgers_m <= 0.0:
            raise ValueError(f"burgers_m must be > 0, got {burgers_m}")
        b_map[indexed] = float(burgers_m)
    else:
        # Default fallback Burgers vector magnitude for phases absent from dataset.phases
        b_map[indexed] = 3.60e-10 / np.sqrt(2.0)
        for pid, pinfo in dataset.phases.items():
            b_map[dataset.phase == int(pid)] = float(pinfo.default_burgers_m)

    gnd = np.full((ny, nx), np.nan, dtype=np.float64)
    valid = indexed & np.isfinite(kam_arr) & np.isfinite(b_map) & (b_map > 0.0)
    if np.any(valid):
        theta_rad = np.deg2rad(kam_arr[valid].astype(np.float64))
        gnd[valid] = (float(alpha) * theta_rad) / (u_m * b_map[valid])
    return gnd


@dataclass
class RexResult:
    """Recrystallization classification result (GOS-based Recrystallized / Substructured / Deformed)."""

    class_map: np.ndarray        # int8: 0=unindexed, 1=Recrystallized, 2=Substructured, 3=Deformed
    rgb_map: np.ndarray          # uint8 (ny, nx, 3): Blue=Rex, Yellow=Sub, Red=Def, Black=Unindexed
    fractions: dict[str, float]  # 'Recrystallized', 'Substructured', 'Deformed' summing to 1.0
    rex_threshold: float
    def_threshold: float


def compute_recrystallization(
    dataset: EBSDDataset,
    grain_result: GrainResult,
    rex_threshold: float = 1.5,
    def_threshold: float = 5.0,
) -> RexResult:
    """Classify valid grain pixels into Recrystallized, Substructured, and Deformed states by GOS.

    - Recrystallized (1): GOS < rex_threshold
    - Substructured (2):  rex_threshold <= GOS < def_threshold
    - Deformed (3):       GOS >= def_threshold
    """
    if rex_threshold > def_threshold:
        raise ValueError(
            f"rex_threshold ({rex_threshold}) must be <= def_threshold ({def_threshold})"
        )

    ny, nx = dataset.shape
    class_map = np.zeros((ny, nx), dtype=np.int8)

    gos = grain_result.gos_map
    valid = (grain_result.grain_id_map > 0) & (dataset.phase > 0) & np.isfinite(gos)

    if np.any(valid):
        gos_v = gos[valid]
        cls = np.empty(gos_v.size, dtype=np.int8)
        cls[gos_v < rex_threshold] = 1
        cls[(gos_v >= rex_threshold) & (gos_v < def_threshold)] = 2
        cls[gos_v >= def_threshold] = 3
        class_map[valid] = cls

        n_valid = float(gos_v.size)
        fractions = {
            "Recrystallized": float(np.sum(cls == 1)) / n_valid,
            "Substructured": float(np.sum(cls == 2)) / n_valid,
            "Deformed": float(np.sum(cls == 3)) / n_valid,
        }
    else:
        fractions = {
            "Recrystallized": 0.0,
            "Substructured": 0.0,
            "Deformed": 0.0,
        }

    rgb_map = np.ascontiguousarray(_REX_RGB_LUT[class_map], dtype=np.uint8)

    return RexResult(
        class_map=class_map,
        rgb_map=rgb_map,
        fractions=fractions,
        rex_threshold=float(rex_threshold),
        def_threshold=float(def_threshold),
    )
