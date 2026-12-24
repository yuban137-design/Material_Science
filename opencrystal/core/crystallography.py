"""Vectorized EBSD crystallography: rotations, symmetries, disorientations, and IPF coloring.

Conventions
-----------
- Euler angles follow the Bunge ZXZ passive convention (phi1, Phi, phi2) in degrees:
      g = Rz(phi2) @ Rx(Phi) @ Rz(phi1)
  such that crystal-frame components are obtained from sample-frame components by
      v_crystal = g @ v_sample
  and inversely v_sample = g.T @ v_crystal.
- Unit quaternions are stored in scalar-first order (w, x, y, z) and correspond to
  the passive rotation matrix g via the standard SO(3) homomorphism:
      quat_to_rotmat(quat_mul(q1, q2)) == quat_to_rotmat(q1) @ quat_to_rotmat(q2)
      quat_to_rotmat(euler_to_quat(e)) == euler_to_rotmat(e)
      quat_to_rotmat(quat_conj(q)) == quat_to_rotmat(q).T
"""

from __future__ import annotations

from functools import lru_cache
import math
import numpy as np

from .dataset import PhaseInfo


_SQRT2 = math.sqrt(2.0)
_SQRT3 = math.sqrt(3.0)
_INV_SQRT2 = 1.0 / _SQRT2
_INV_SQRT3 = 1.0 / _SQRT3
_HALF_SQRT3 = 0.5 * _SQRT3


# ---------------------------------------------------------------------------
# Internal quaternion helpers
# ---------------------------------------------------------------------------

def _canonicalize_quat(q: np.ndarray) -> np.ndarray:
    """Normalize quaternions to unit length and enforce canonical hemisphere (w >= 0)."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 0.0, norm, 1.0)
    out = np.where(norm > 0.0, q / safe_norm, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))

    # Canonical sign: w > 0, or if |w| <= eps, first non-negligible component > 0
    eps = 1e-12
    w = out[..., 0]
    x = out[..., 1]
    y = out[..., 2]
    z = out[..., 3]
    neg = (
        (w < -eps)
        | ((np.abs(w) <= eps) & (x < -eps))
        | ((np.abs(w) <= eps) & (np.abs(x) <= eps) & (y < -eps))
        | ((np.abs(w) <= eps) & (np.abs(x) <= eps) & (np.abs(y) <= eps) & (z < -eps))
    )
    out = np.where(neg[..., np.newaxis], -out, out)
    # Clean -0.0
    out = np.where(out == 0.0, 0.0, out)
    return out


# ---------------------------------------------------------------------------
# Euler <-> Rotation Matrix <-> Quaternion conversions
# ---------------------------------------------------------------------------

def euler_to_rotmat(euler_deg: np.ndarray) -> np.ndarray:
    """Convert Bunge ZXZ Euler angles (..., 3) in degrees to passive rotation matrices (..., 3, 3).

    g = Rz(phi2) @ Rx(Phi) @ Rz(phi1), with v_crystal = g @ v_sample.
    """
    e = np.asarray(euler_deg, dtype=np.float64)
    if e.shape[-1] != 3:
        raise ValueError(f"euler_deg must have last dimension 3, got shape {e.shape}")

    rad = np.deg2rad(e)
    phi1 = rad[..., 0]
    Phi = rad[..., 1]
    phi2 = rad[..., 2]

    c1, s1 = np.cos(phi1), np.sin(phi1)
    c, s = np.cos(Phi), np.sin(Phi)
    c2, s2 = np.cos(phi2), np.sin(phi2)

    R = np.empty(e.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = c1 * c2 - s1 * s2 * c
    R[..., 0, 1] = s1 * c2 + c1 * s2 * c
    R[..., 0, 2] = s2 * s

    R[..., 1, 0] = -c1 * s2 - s1 * c2 * c
    R[..., 1, 1] = -s1 * s2 + c1 * c2 * c
    R[..., 1, 2] = c2 * s

    R[..., 2, 0] = s1 * s
    R[..., 2, 1] = -c1 * s
    R[..., 2, 2] = c
    return R


def rotmat_to_euler(R: np.ndarray) -> np.ndarray:
    """Convert passive rotation matrices (..., 3, 3) to Bunge ZXZ Euler angles (..., 3) in degrees.

    Returns angles in ranges: phi1 in [0, 360), Phi in [0, 180], phi2 in [0, 360).
    Handles gimbal lock at Phi == 0 and Phi == 180 smoothly by setting phi2 = 0.
    """
    Rm = np.asarray(R, dtype=np.float64)
    if Rm.ndim < 2 or Rm.shape[-2:] != (3, 3):
        raise ValueError(f"R must have trailing shape (3, 3), got {Rm.shape}")

    r22 = np.clip(Rm[..., 2, 2], -1.0, 1.0)
    # Use atan2(sin(Phi), cos(Phi)) for full float64 precision near Phi = 0 and 180 deg
    sin_Phi = 0.5 * (
        np.hypot(Rm[..., 0, 2], Rm[..., 1, 2])
        + np.hypot(Rm[..., 2, 0], Rm[..., 2, 1])
    )
    Phi = np.arctan2(sin_Phi, r22)

    # Regular branch: sin(Phi) > 1e-10
    regular = sin_Phi > 1e-10

    phi1 = np.empty_like(Phi)
    phi2 = np.empty_like(Phi)

    # Normal case
    phi1_reg = np.arctan2(Rm[..., 2, 0], -Rm[..., 2, 1])
    phi2_reg = np.arctan2(Rm[..., 0, 2], Rm[..., 1, 2])

    # Gimbal lock Phi ~ 0: R00 = cos(phi1+phi2), R01 = sin(phi1+phi2), R10 = -sin, R11 = cos
    phi1_zero = np.arctan2(
        0.5 * (Rm[..., 0, 1] - Rm[..., 1, 0]),
        0.5 * (Rm[..., 0, 0] + Rm[..., 1, 1]),
    )
    # Gimbal lock Phi ~ pi: R00 = cos(phi1-phi2), R01 = sin(phi1-phi2), R10 = sin, R11 = -cos
    phi1_pi = np.arctan2(
        0.5 * (Rm[..., 0, 1] + Rm[..., 1, 0]),
        0.5 * (Rm[..., 0, 0] - Rm[..., 1, 1]),
    )
    phi1_lock = np.where(r22 >= 0.0, phi1_zero, phi1_pi)

    phi1 = np.where(regular, phi1_reg, phi1_lock)
    phi2 = np.where(regular, phi2_reg, 0.0)

    phi1_deg = np.mod(np.rad2deg(phi1), 360.0)
    Phi_deg = np.clip(np.rad2deg(Phi), 0.0, 180.0)
    phi2_deg = np.mod(np.rad2deg(phi2), 360.0)

    # Prevent 360.0 due to floating-point wrap of tiny negative values
    phi1_deg = np.where(phi1_deg >= 360.0, 0.0, phi1_deg)
    phi2_deg = np.where(phi2_deg >= 360.0, 0.0, phi2_deg)

    out = np.stack([phi1_deg, Phi_deg, phi2_deg], axis=-1)
    out = np.where(out == 0.0, 0.0, out)
    return out


def euler_to_quat(euler_deg: np.ndarray) -> np.ndarray:
    """Convert Bunge ZXZ Euler angles (..., 3) in degrees to passive unit quaternions (..., 4) (w,x,y,z).

    Satisfies quat_to_rotmat(euler_to_quat(e)) == euler_to_rotmat(e) exactly.
    """
    e = np.asarray(euler_deg, dtype=np.float64)
    if e.shape[-1] != 3:
        raise ValueError(f"euler_deg must have last dimension 3, got shape {e.shape}")

    rad = np.deg2rad(e)
    half_phi1 = 0.5 * rad[..., 0]
    half_Phi = 0.5 * rad[..., 1]
    half_phi2 = 0.5 * rad[..., 2]

    half_sum = half_phi1 + half_phi2
    half_diff = half_phi1 - half_phi2

    cP = np.cos(half_Phi)
    sP = np.sin(half_Phi)

    w = cP * np.cos(half_sum)
    x = -sP * np.cos(half_diff)
    y = -sP * np.sin(half_diff)
    z = -cP * np.sin(half_sum)

    q = np.stack([w, x, y, z], axis=-1)
    return _canonicalize_quat(q)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternions (..., 4) (w, x, y, z) to rotation matrices (..., 3, 3)."""
    qa = np.asarray(q, dtype=np.float64)
    if qa.shape[-1] != 4:
        raise ValueError(f"q must have last dimension 4, got shape {qa.shape}")

    norm = np.linalg.norm(qa, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 0.0, norm, 1.0)
    qn = np.where(norm > 0.0, qa / safe_norm, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))

    w = qn[..., 0]
    x = qn[..., 1]
    y = qn[..., 2]
    z = qn[..., 3]

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    R = np.empty(qn.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[..., 0, 1] = 2.0 * (xy - wz)
    R[..., 0, 2] = 2.0 * (xz + wy)

    R[..., 1, 0] = 2.0 * (xy + wz)
    R[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[..., 1, 2] = 2.0 * (yz - wx)

    R[..., 2, 0] = 2.0 * (xz - wy)
    R[..., 2, 1] = 2.0 * (yz + wx)
    R[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrices (..., 3, 3) to canonical unit quaternions (..., 4) (w,x,y,z).

    Uses Shepperd's numerically stable four-branch algorithm, fully vectorized.
    """
    Rm = np.asarray(R, dtype=np.float64)
    if Rm.ndim < 2 or Rm.shape[-2:] != (3, 3):
        raise ValueError(f"R must have trailing shape (3, 3), got {Rm.shape}")

    r00 = Rm[..., 0, 0]
    r01 = Rm[..., 0, 1]
    r02 = Rm[..., 0, 2]
    r10 = Rm[..., 1, 0]
    r11 = Rm[..., 1, 1]
    r12 = Rm[..., 1, 2]
    r20 = Rm[..., 2, 0]
    r21 = Rm[..., 2, 1]
    r22 = Rm[..., 2, 2]

    tr = r00 + r11 + r22

    # Choose the branch with the largest denominator to prevent loss of precision
    cond0 = (tr >= r00) & (tr >= r11) & (tr >= r22)
    cond1 = (~cond0) & (r00 >= r11) & (r00 >= r22)
    cond2 = (~cond0) & (~cond1) & (r11 >= r22)
    cond3 = (~cond0) & (~cond1) & (~cond2)

    q = np.empty(Rm.shape[:-2] + (4,), dtype=np.float64)

    # Branch 0: w largest
    s0 = 2.0 * np.sqrt(np.maximum(1.0 + tr, 1e-16))
    q0_w = 0.25 * s0
    q0_x = (r21 - r12) / s0
    q0_y = (r02 - r20) / s0
    q0_z = (r10 - r01) / s0

    # Branch 1: x largest
    s1 = 2.0 * np.sqrt(np.maximum(1.0 + r00 - r11 - r22, 1e-16))
    q1_w = (r21 - r12) / s1
    q1_x = 0.25 * s1
    q1_y = (r01 + r10) / s1
    q1_z = (r02 + r20) / s1

    # Branch 2: y largest
    s2 = 2.0 * np.sqrt(np.maximum(1.0 + r11 - r00 - r22, 1e-16))
    q2_w = (r02 - r20) / s2
    q2_x = (r01 + r10) / s2
    q2_y = 0.25 * s2
    q2_z = (r12 + r21) / s2

    # Branch 3: z largest
    s3 = 2.0 * np.sqrt(np.maximum(1.0 + r22 - r00 - r11, 1e-16))
    q3_w = (r10 - r01) / s3
    q3_x = (r02 + r20) / s3
    q3_y = (r12 + r21) / s3
    q3_z = 0.25 * s3

    q[..., 0] = np.select([cond0, cond1, cond2, cond3], [q0_w, q1_w, q2_w, q3_w])
    q[..., 1] = np.select([cond0, cond1, cond2, cond3], [q0_x, q1_x, q2_x, q3_x])
    q[..., 2] = np.select([cond0, cond1, cond2, cond3], [q0_y, q1_y, q2_y, q3_y])
    q[..., 3] = np.select([cond0, cond1, cond2, cond3], [q0_z, q1_z, q2_z, q3_z])

    return _canonicalize_quat(q)


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternions (..., 4) (w, x, y, z) to Bunge ZXZ Euler angles (..., 3) in degrees."""
    return rotmat_to_euler(quat_to_rotmat(q))


# ---------------------------------------------------------------------------
# Quaternion algebra
# ---------------------------------------------------------------------------

def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternions q1 * q2 with NumPy broadcasting on leading axes."""
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    if a.shape[-1] != 4 or b.shape[-1] != 4:
        raise ValueError(f"Expected trailing dimension 4, got {a.shape} and {b.shape}")

    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.stack([w, x, y, z], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate (w, -x, -y, -z), equal to inverse for unit quaternions."""
    qa = np.asarray(q, dtype=np.float64)
    if qa.shape[-1] != 4:
        raise ValueError(f"Expected trailing dimension 4, got {qa.shape}")
    out = qa.copy()
    out[..., 1:] = -out[..., 1:]
    return out


# ---------------------------------------------------------------------------
# Crystallographic point-group symmetry quaternions (Laue groups 1..11)
# ---------------------------------------------------------------------------

def _build_symmetry_table() -> dict[int, np.ndarray]:
    s2 = _INV_SQRT2
    h3 = _HALF_SQRT3

    # 1: Triclinic (-1) -> proper group 1 (1 op)
    g1 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    # 2: Monoclinic (2/m) -> proper group 2, unique axis b (y) (2 ops)
    g2 = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=np.float64)

    # 3: Orthorhombic (mmm) -> proper group 222 (4 ops)
    g3 = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # 4: Tetragonal Low (4/m) -> proper group 4 (4 ops)
    g4 = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [s2,  0.0, 0.0, s2],
        [0.0, 0.0, 0.0, 1.0],
        [s2,  0.0, 0.0, -s2],
    ], dtype=np.float64)

    # 5: Tetragonal High (4/mmm) -> proper group 422 (8 ops)
    g5 = np.vstack([
        g4,
        np.array([
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, s2,  s2,  0.0],
            [0.0, s2, -s2,  0.0],
        ], dtype=np.float64),
    ])

    # 6: Trigonal Low (-3) -> proper group 3 (3 ops)
    g6 = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0, h3],
        [0.5, 0.0, 0.0, -h3],
    ], dtype=np.float64)

    # 7: Trigonal High (-3m) -> proper group 32 (321 setting, 2-fold along a1 // x) (6 ops)
    g7 = np.vstack([
        g6,
        np.array([
            [0.0, 1.0,  0.0, 0.0],
            [0.0, 0.5,  h3,  0.0],
            [0.0, 0.5, -h3,  0.0],
        ], dtype=np.float64),
    ])

    # 8: Hexagonal Low (6/m) -> proper group 6 (6 ops)
    g8 = np.array([
        [1.0, 0.0, 0.0,  0.0],
        [h3,  0.0, 0.0,  0.5],
        [0.5, 0.0, 0.0,  h3],
        [0.0, 0.0, 0.0,  1.0],
        [0.5, 0.0, 0.0, -h3],
        [h3,  0.0, 0.0, -0.5],
    ], dtype=np.float64)

    # 9: Hexagonal High (6/mmm) -> proper group 622 (12 ops)
    g9 = np.vstack([
        g8,
        np.array([
            [0.0,  1.0, 0.0, 0.0],
            [0.0,  h3,  0.5, 0.0],
            [0.0,  0.5, h3,  0.0],
            [0.0,  0.0, 1.0, 0.0],
            [0.0, -0.5, h3,  0.0],
            [0.0, -h3,  0.5, 0.0],
        ], dtype=np.float64),
    ])

    # 10: Cubic Low (m-3) -> proper group 23 (T, 12 ops)
    g10 = np.array([
        [1.0,  0.0,  0.0,  0.0],
        [0.0,  1.0,  0.0,  0.0],
        [0.0,  0.0,  1.0,  0.0],
        [0.0,  0.0,  0.0,  1.0],
        [0.5,  0.5,  0.5,  0.5],
        [0.5,  0.5,  0.5, -0.5],
        [0.5,  0.5, -0.5,  0.5],
        [0.5,  0.5, -0.5, -0.5],
        [0.5, -0.5,  0.5,  0.5],
        [0.5, -0.5,  0.5, -0.5],
        [0.5, -0.5, -0.5,  0.5],
        [0.5, -0.5, -0.5, -0.5],
    ], dtype=np.float64)

    # 11: Cubic High (m-3m) -> proper group 432 (O, 24 ops)
    g11 = np.vstack([
        g10,
        np.array([
            [s2,   s2,  0.0,  0.0],
            [s2,  -s2,  0.0,  0.0],
            [s2,  0.0,   s2,  0.0],
            [s2,  0.0,  -s2,  0.0],
            [s2,  0.0,  0.0,   s2],
            [s2,  0.0,  0.0,  -s2],
            [0.0,  s2,   s2,  0.0],
            [0.0,  s2,  -s2,  0.0],
            [0.0,  s2,  0.0,   s2],
            [0.0,  s2,  0.0,  -s2],
            [0.0, 0.0,   s2,   s2],
            [0.0, 0.0,   s2,  -s2],
        ], dtype=np.float64),
    ])

    return {
        1: g1, 2: g2, 3: g3, 4: g4, 5: g5,
        6: g6, 7: g7, 8: g8, 9: g9, 10: g10, 11: g11,
    }


_SYMMETRY_QUATS: dict[int, np.ndarray] = _build_symmetry_table()


def get_symmetry_quats(laue_group: int) -> np.ndarray:
    """Return (N_sym, 4) proper point-group symmetry unit quaternions for Laue groups 1..11."""
    lg = int(laue_group)
    if lg not in _SYMMETRY_QUATS:
        raise ValueError(f"Unsupported Laue group {laue_group}; expected integer in 1..11")
    return _SYMMETRY_QUATS[lg].copy()


# ---------------------------------------------------------------------------
# Disorientation angle, axis-angle, and symmetry-aligned mean quaternion
# ---------------------------------------------------------------------------

def disorientation_angle(q1: np.ndarray, q2: np.ndarray, laue_group: int = 11) -> np.ndarray:
    """Compute exact minimum misorientation (disorientation) angle in degrees.

    Supports arbitrary leading shapes with NumPy broadcasting.
    Uses the fast exact Grimmer analytical formula for cubic symmetry (laue_group == 11)
    and exact vectorized symmetry maximization for all other Laue groups 1..10.
    """
    dq = quat_mul(q2, quat_conj(q1))
    norm = np.linalg.norm(dq, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 0.0, norm, 1.0)
    dq = np.where(norm > 0.0, dq / safe_norm, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))

    lg = int(laue_group)
    if lg == 11:
        # Exact Grimmer (1974) formula for cubic m-3m (24 proper ops)
        a = np.sort(np.abs(dq), axis=-1)
        w1 = a[..., 3]
        w2 = (a[..., 3] + a[..., 2]) * _INV_SQRT2
        w3 = 0.5 * (a[..., 0] + a[..., 1] + a[..., 2] + a[..., 3])
        w_max = np.maximum(w1, np.maximum(w2, w3))
    else:
        if lg not in _SYMMETRY_QUATS:
            raise ValueError(f"Unsupported Laue group {laue_group}; expected integer in 1..11")
        S = _SYMMETRY_QUATS[lg]
        # Since S is closed under conjugation, max_{s in S} |w(s * dq)| == max_{s in S} |s . dq|
        w_max = np.max(np.abs(np.matmul(dq, S.T)), axis=-1)

    angle_rad = 2.0 * np.arccos(np.clip(w_max, 0.0, 1.0))
    return np.asarray(np.rad2deg(angle_rad), dtype=np.float64)


def _fold_axis_to_fz(axis: np.ndarray, laue_group: int) -> np.ndarray:
    """Fold unit rotation axes (..., 3) into the Laue-group fundamental zone (with inversion)."""
    ax = np.asarray(axis, dtype=np.float64)
    lg = int(laue_group)

    if lg == 11:
        # Cubic High m-3m: x >= y >= z >= 0
        out = np.sort(np.abs(ax), axis=-1)[..., ::-1]
        return out

    if lg == 10:
        # Cubic Low m-3: cyclic permutations + all sign flips -> x >= max(y, z) >= 0
        a = np.abs(ax)
        x, y, z = a[..., 0], a[..., 1], a[..., 2]
        c_y = (y > x) & (y >= z)
        c_z = (z > x) & (z > y)
        ox = np.where(c_y, y, np.where(c_z, z, x))
        oy = np.where(c_y, z, np.where(c_z, x, y))
        oz = np.where(c_y, x, np.where(c_z, y, z))
        return np.stack([ox, oy, oz], axis=-1)

    if lg == 9:
        # Hexagonal High 6/mmm: z >= 0, phi in [0, 30 deg]
        z = np.abs(ax[..., 2])
        r = np.hypot(ax[..., 0], ax[..., 1])
        phi = np.mod(np.arctan2(ax[..., 1], ax[..., 0]), math.pi / 3.0)
        phi = np.minimum(phi, math.pi / 3.0 - phi)
        return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)

    if lg == 8:
        # Hexagonal Low 6/m: z >= 0, phi in [0, 60 deg)
        flip = ax[..., 2] < 0.0
        a = np.where(flip[..., np.newaxis], -ax, ax)
        z = a[..., 2]
        r = np.hypot(a[..., 0], a[..., 1])
        phi = np.mod(np.arctan2(a[..., 1], a[..., 0]), math.pi / 3.0)
        return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)

    if lg == 7:
        # Trigonal High -3m: z >= 0, phi in [0, 60 deg]
        z = np.abs(ax[..., 2])
        r = np.hypot(ax[..., 0], ax[..., 1])
        phi = np.mod(np.arctan2(ax[..., 1], ax[..., 0]), 2.0 * math.pi / 3.0)
        phi = np.minimum(phi, 2.0 * math.pi / 3.0 - phi)
        return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)

    if lg == 6:
        # Trigonal Low -3: z >= 0, phi in [0, 120 deg)
        flip = ax[..., 2] < 0.0
        a = np.where(flip[..., np.newaxis], -ax, ax)
        z = a[..., 2]
        r = np.hypot(a[..., 0], a[..., 1])
        phi = np.mod(np.arctan2(a[..., 1], a[..., 0]), 2.0 * math.pi / 3.0)
        return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)

    if lg == 5:
        # Tetragonal High 4/mmm: z >= 0, x >= y >= 0
        a = np.abs(ax)
        x = np.maximum(a[..., 0], a[..., 1])
        y = np.minimum(a[..., 0], a[..., 1])
        return np.stack([x, y, a[..., 2]], axis=-1)

    if lg == 4:
        # Tetragonal Low 4/m: z >= 0, x >= 0, y >= 0
        flip = ax[..., 2] < 0.0
        a = np.where(flip[..., np.newaxis], -ax, ax)
        z = a[..., 2]
        r = np.hypot(a[..., 0], a[..., 1])
        phi = np.mod(np.arctan2(a[..., 1], a[..., 0]), 0.5 * math.pi)
        return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)

    if lg == 3:
        # Orthorhombic mmm: x >= 0, y >= 0, z >= 0
        return np.abs(ax)

    if lg == 2:
        # Monoclinic 2/m (unique axis y): y >= 0 and z >= 0
        # 2-fold around y flips (x, y, z) -> (-x, y, -z); inversion flips all three
        a = ax.copy()
        flip_inv = a[..., 1] < 0.0
        a = np.where(flip_inv[..., np.newaxis], -a, a)
        flip_c2 = a[..., 2] < 0.0
        a[..., 0] = np.where(flip_c2, -a[..., 0], a[..., 0])
        a[..., 2] = np.where(flip_c2, -a[..., 2], a[..., 2])
        return a

    # Laue 1: Triclinic (-1): z >= 0 (or first non-zero > 0)
    eps = 1e-12
    z = ax[..., 2]
    x = ax[..., 0]
    y = ax[..., 1]
    flip = (
        (z < -eps)
        | ((np.abs(z) <= eps) & (x < -eps))
        | ((np.abs(z) <= eps) & (np.abs(x) <= eps) & (y < -eps))
    )
    return np.where(flip[..., np.newaxis], -ax, ax)


def disorientation_axis_angle(
    q1: np.ndarray,
    q2: np.ndarray,
    laue_group: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute disorientation angle (degrees) and crystal-frame axis folded into the FZ.

    Parameters
    ----------
    q1, q2 : np.ndarray
        Unit quaternions of shape (..., 4), broadcastable on leading dimensions.
    laue_group : int
        Laue group number in 1..11 (default 11 = Cubic m-3m).

    Returns
    -------
    angle_deg : np.ndarray
        Disorientation angle in degrees, shape (...).
    axis_fz : np.ndarray
        Unit rotation axis in the crystal fundamental zone, shape (..., 3).
        For Cubic High (11), components satisfy x >= y >= z >= 0.
        For zero misorientation, axis defaults to [1, 0, 0].
    """
    lg = int(laue_group)
    if lg not in _SYMMETRY_QUATS:
        raise ValueError(f"Unsupported Laue group {laue_group}; expected integer in 1..11")

    dq = quat_mul(q2, quat_conj(q1))
    norm = np.linalg.norm(dq, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 0.0, norm, 1.0)
    dq = np.where(norm > 0.0, dq / safe_norm, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))

    S = _SYMMETRY_QUATS[lg]
    # Note: w(s_k * dq) = s_k^* . dq. Find symmetry op maximizing |w(s_k * dq)|.
    S_conj = quat_conj(S)
    dots = np.matmul(dq, S_conj.T)  # (..., N_sym)
    best_idx = np.argmax(np.abs(dots), axis=-1)
    best_s = S[best_idx]

    q_min = quat_mul(best_s, dq)
    # Flip sign so w >= 0
    neg = q_min[..., 0] < 0.0
    q_min = np.where(neg[..., np.newaxis], -q_min, q_min)

    w_max = np.clip(q_min[..., 0], 0.0, 1.0)
    angle_deg = np.asarray(np.rad2deg(2.0 * np.arccos(w_max)), dtype=np.float64)

    vec = q_min[..., 1:]
    vnorm = np.linalg.norm(vec, axis=-1, keepdims=True)
    default_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    axis = np.where(vnorm > 1e-12, vec / np.where(vnorm > 1e-12, vnorm, 1.0), default_ax)
    axis_fz = _fold_axis_to_fz(axis, lg)

    # Ensure unit length and clean -0.0
    anorm = np.linalg.norm(axis_fz, axis=-1, keepdims=True)
    axis_fz = np.where(anorm > 0.0, axis_fz / np.where(anorm > 0.0, anorm, 1.0), default_ax)
    axis_fz = np.where(axis_fz == 0.0, 0.0, axis_fz)
    return angle_deg, axis_fz


def mean_quaternion(quats: np.ndarray, laue_group: int = 11) -> np.ndarray:
    """Compute symmetry-aligned Markley (2007) eigenvector mean unit quaternion.

    Parameters
    ----------
    quats : np.ndarray
        Unit quaternions of shape (N, 4) (or (4,) for a single quaternion).
    laue_group : int
        Laue group 1..11 used to resolve crystallographic symmetry equivalents.

    Returns
    -------
    np.ndarray
        Canonical unit mean quaternion of shape (4,) (w, x, y, z).
    """
    lg = int(laue_group)
    if lg not in _SYMMETRY_QUATS:
        raise ValueError(f"Unsupported Laue group {laue_group}; expected integer in 1..11")

    q = np.asarray(quats, dtype=np.float64)
    if q.ndim == 1:
        if q.shape[0] != 4:
            raise ValueError(f"Expected shape (4,) or (N, 4), got {q.shape}")
        return _canonicalize_quat(q)

    q = q.reshape(-1, 4)
    n = q.shape[0]
    if n == 0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    q = _canonicalize_quat(q)
    if n == 1:
        return q[0]

    S = _SYMMETRY_QUATS[lg]
    q_ref = q[0].copy()

    # Iterative symmetry alignment + Markley scatter-matrix top eigenvector
    for _ in range(5):
        if lg == 1:
            aligned = q
        else:
            # Maximize |(s * q_i) . q_ref| == |s . (q_ref * q_i^*)|
            dq = quat_mul(q_ref, quat_conj(q))
            dots = dq @ S.T  # (N, N_sym)
            best_idx = np.argmax(np.abs(dots), axis=1)
            aligned = quat_mul(S[best_idx], q)

        # Hemisphere align with q_ref (Markley outer product is sign-invariant,
        # but keeping signs aligned makes convergence check clean)
        M = (aligned.T @ aligned) / float(n)
        _, eigvecs = np.linalg.eigh(M)
        q_new = _canonicalize_quat(eigvecs[:, -1])

        if 1.0 - abs(float(np.dot(q_new, q_ref))) < 1e-12:
            q_ref = q_new
            break
        q_ref = q_new

    return _canonicalize_quat(q_ref)


# ---------------------------------------------------------------------------
# Inverse Pole Figure (IPF) color mapping and color key rendering
# ---------------------------------------------------------------------------

def _parse_ref_dir(ref_dir: str | np.ndarray) -> np.ndarray:
    """Resolve sample reference direction ('X'/'Y'/'Z'/'RD'/'TD'/'ND' or 3-vector) to unit vector."""
    if isinstance(ref_dir, str):
        key = ref_dir.strip().upper()
        mapping = {
            "X": (1.0, 0.0, 0.0),
            "X0": (1.0, 0.0, 0.0),
            "RD": (1.0, 0.0, 0.0),
            "Y": (0.0, 1.0, 0.0),
            "Y0": (0.0, 1.0, 0.0),
            "TD": (0.0, 1.0, 0.0),
            "Z": (0.0, 0.0, 1.0),
            "Z0": (0.0, 0.0, 1.0),
            "ND": (0.0, 0.0, 1.0),
        }
        if key not in mapping:
            raise ValueError(f"Unknown ref_dir string '{ref_dir}'; use 'X', 'Y', 'Z', 'RD', 'TD', 'ND', or a 3-vector")
        return np.array(mapping[key], dtype=np.float64)

    vec = np.asarray(ref_dir, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        raise ValueError("ref_dir vector cannot be zero")
    return vec / norm


def _normalize_crystal_system(crystal_system: str) -> str:
    cs = crystal_system.strip().lower()
    aliases = {
        "cubic": "cubic",
        "fcc": "cubic",
        "bcc": "cubic",
        "hexagonal": "hexagonal",
        "hex": "hexagonal",
        "hcp": "hexagonal",
        "trigonal": "trigonal",
        "trig": "trigonal",
        "tetragonal": "tetragonal",
        "tet": "tetragonal",
        "orthorhombic": "orthorhombic",
        "ortho": "orthorhombic",
        "monoclinic": "monoclinic",
        "mono": "monoclinic",
        "triclinic": "triclinic",
        "tric": "triclinic",
    }
    return aliases.get(cs, "cubic")


def _crystal_vecs_to_ipf_rgb(vecs: np.ndarray, crystal_system: str) -> np.ndarray:
    """Map crystal-frame unit direction vectors (..., 3) to vivid AZtecCrystal/TSL RGB uint8.

    Color assignments:
    - Cubic:        [001]=Red, [011]=Green, [111]=Blue
    - Hexagonal:    [0001]=Red, [2-1-10]=Green, [10-10]=Blue
    - Trigonal:     [0001]=Red, [2-1-10]=Green, [11-20]=Blue
    - Tetragonal:   [001]=Red, [100]=Green, [110]=Blue
    - Orthorhombic/Monoclinic/Triclinic: [001]=Red, [100]=Green, [010]=Blue
    """
    v = np.asarray(vecs, dtype=np.float64)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    v = np.where(norm > 1e-12, v / np.where(norm > 1e-12, norm, 1.0), np.array([0.0, 0.0, 1.0]))

    cs = _normalize_crystal_system(crystal_system)

    if cs == "cubic":
        # Fold into SST: 0 <= y' <= x' <= z'
        a = np.sort(np.abs(v), axis=-1)
        yp = a[..., 0]
        xp = a[..., 1]
        zp = a[..., 2]
        # Spherical unit-vector barycentric weights for [001], [101]/sqrt(2), [111]/sqrt(3)
        r = zp - xp
        g = _SQRT2 * (xp - yp)
        b = _SQRT3 * yp
    elif cs == "hexagonal":
        # Fold into 0..30 deg sector: z >= 0, phi in [0, 30 deg]
        zp = np.abs(v[..., 2])
        rad = np.hypot(v[..., 0], v[..., 1])
        phi = np.mod(np.arctan2(v[..., 1], v[..., 0]), math.pi / 3.0)
        phi = np.minimum(phi, math.pi / 3.0 - phi)
        xp = rad * np.cos(phi)
        yp = rad * np.sin(phi)
        # Vertices: [0001]=(0,0,1), [2-1-10]=(1,0,0), [10-10]=(sqrt(3)/2, 1/2, 0)
        r = zp
        g = xp - _SQRT3 * yp
        b = 2.0 * yp
    elif cs == "trigonal":
        # Fold into 0..60 deg sector: z >= 0, phi in [0, 60 deg]
        zp = np.abs(v[..., 2])
        rad = np.hypot(v[..., 0], v[..., 1])
        phi = np.mod(np.arctan2(v[..., 1], v[..., 0]), 2.0 * math.pi / 3.0)
        phi = np.minimum(phi, 2.0 * math.pi / 3.0 - phi)
        xp = rad * np.cos(phi)
        yp = rad * np.sin(phi)
        # Vertices: [0001]=(0,0,1), [2-1-10]=(1,0,0), [11-20]=(1/2, sqrt(3)/2, 0)
        r = zp
        g = xp - _INV_SQRT3 * yp
        b = (2.0 * _INV_SQRT3) * yp
    elif cs == "tetragonal":
        # Fold into 0..45 deg sector: z >= 0, x >= y >= 0
        zp = np.abs(v[..., 2])
        av = np.abs(v)
        xp = np.maximum(av[..., 0], av[..., 1])
        yp = np.minimum(av[..., 0], av[..., 1])
        # Vertices: [001]=(0,0,1), [100]=(1,0,0), [110]=(1/sqrt(2), 1/sqrt(2), 0)
        r = zp
        g = xp - yp
        b = _SQRT2 * yp
    else:
        # Orthorhombic / Monoclinic / Triclinic: [001]=R, [100]=G, [010]=B
        av = np.abs(v)
        r = av[..., 2]
        g = av[..., 0]
        b = av[..., 1]

    r = np.maximum(r, 0.0)
    g = np.maximum(g, 0.0)
    b = np.maximum(b, 0.0)

    max_c = np.maximum(r, np.maximum(g, b))
    safe_max = np.where(max_c > 1e-12, max_c, 1.0)

    # Vivid AZtecCrystal / TSL gamma-boosted max-normalization (preserves exact pure RGB vertices)
    gamma = 0.72
    rgb = np.stack([r / safe_max, g / safe_max, b / safe_max], axis=-1)
    rgb = np.power(np.clip(rgb, 0.0, 1.0), gamma)
    return np.rint(rgb * 255.0).astype(np.uint8)


def ipf_color_map(
    euler_deg: np.ndarray,
    phase: np.ndarray,
    phases: dict[int, PhaseInfo],
    ref_dir: str | np.ndarray = "Z",
) -> np.ndarray:
    """Compute Inverse Pole Figure (IPF) RGB color map.

    Parameters
    ----------
    euler_deg : np.ndarray
        Bunge Euler angles in degrees, shape (ny, nx, 3) (or arbitrary (..., 3)).
    phase : np.ndarray
        Phase ID map of shape (ny, nx) (or (...)); 0 denotes zero solution -> black (0, 0, 0).
    phases : dict[int, PhaseInfo]
        Mapping from phase_id (>=1) to PhaseInfo (used for crystal system).
    ref_dir : str | np.ndarray
        Sample reference direction ('X', 'Y', 'Z', 'RD', 'TD', 'ND', or 3-element vector).

    Returns
    -------
    np.ndarray
        uint8 RGB image of shape (..., 3), black (0, 0, 0) where phase == 0.
    """
    e = np.asarray(euler_deg, dtype=np.float64)
    ph = np.asarray(phase)
    if e.shape[-1] != 3:
        raise ValueError(f"euler_deg must have last dimension 3, got {e.shape}")
    if e.shape[:-1] != ph.shape:
        raise ValueError(f"euler_deg spatial shape {e.shape[:-1]} does not match phase shape {ph.shape}")

    v_sample = _parse_ref_dir(ref_dir)
    out = np.zeros(ph.shape + (3,), dtype=np.uint8)

    indexed = ph > 0
    if not np.any(indexed):
        return out

    # Process per crystal system to minimize rotation matrix allocations
    unique_pids = np.unique(ph[indexed])
    for pid in unique_pids:
        pid_int = int(pid)
        mask = ph == pid_int
        pinfo = phases.get(pid_int)
        cs = pinfo.crystal_system if pinfo is not None else "cubic"

        R = euler_to_rotmat(e[mask])  # (M, 3, 3)
        v_crystal = np.einsum("mij,j->mi", R, v_sample)
        out[mask] = _crystal_vecs_to_ipf_rgb(v_crystal, cs)

    return out


def render_ipf_key(crystal_system: str = "cubic", size: int = 256) -> tuple[np.ndarray, dict]:
    """Render an Inverse Pole Figure stereographic color key as an RGBA uint8 image.

    Parameters
    ----------
    crystal_system : str
        One of 'cubic', 'hexagonal' ('hcp'), 'trigonal', 'tetragonal', 'orthorhombic'.
    size : int
        Target image width in pixels (height preserves true 1:1 stereographic geometry).

    Returns
    -------
    rgba : np.ndarray
        (H, W, 4) uint8 RGBA image with transparent background outside the sector.
    metadata : dict
        Contains 'vertices': list of (x, y, label) in pixel coordinates of rgba,
        plus 'crystal_system', 'width', 'height'.
    """
    cs = _normalize_crystal_system(crystal_system)
    size = max(32, int(size))

    # Stereographic bounding box and vertex definitions (X, Y, label)
    if cs == "cubic":
        x_max = _SQRT2 - 1.0
        y_max = 0.5 * (_SQRT3 - 1.0)
        stereo_verts = [
            (0.0, 0.0, "[001]"),
            (x_max, 0.0, "[011]"),
            (y_max, y_max, "[111]"),
        ]
    elif cs == "hexagonal":
        x_max = 1.0
        y_max = 0.5
        stereo_verts = [
            (0.0, 0.0, "[0001]"),
            (1.0, 0.0, "[2-1-10]"),
            (_HALF_SQRT3, 0.5, "[10-10]"),
        ]
    elif cs == "trigonal":
        x_max = 1.0
        y_max = _HALF_SQRT3
        stereo_verts = [
            (0.0, 0.0, "[0001]"),
            (1.0, 0.0, "[2-1-10]"),
            (0.5, _HALF_SQRT3, "[11-20]"),
        ]
    elif cs == "tetragonal":
        x_max = 1.0
        y_max = _INV_SQRT2
        stereo_verts = [
            (0.0, 0.0, "[001]"),
            (1.0, 0.0, "[100]"),
            (_INV_SQRT2, _INV_SQRT2, "[110]"),
        ]
    else:
        # Orthorhombic / Monoclinic / Triclinic
        x_max = 1.0
        y_max = 1.0
        stereo_verts = [
            (0.0, 0.0, "[001]"),
            (1.0, 0.0, "[100]"),
            (0.0, 1.0, "[010]"),
        ]

    pad = max(6, int(round(size * 0.06)))
    w_img = size
    scale = (w_img - 2 * pad) / x_max
    h_img = max(32, int(round(y_max * scale + 2 * pad)))

    # Pixel center coordinates -> stereographic (X, Y) with Y upward (row 0 at top)
    cols = np.arange(w_img, dtype=np.float64)
    rows = np.arange(h_img, dtype=np.float64)
    XX, YY = np.meshgrid(cols, rows)

    X = (XX - pad) / scale
    Y = (h_img - 1 - pad - YY) / scale

    R2 = X * X + Y * Y
    denom = 1.0 + R2
    vx = 2.0 * X / denom
    vy = 2.0 * Y / denom
    vz = (1.0 - R2) / denom

    # Small pixel-scaled tolerance ensures acute vertex pixels at round(vx, vy)
    # sit cleanly inside the sector and hold exact pure primary RGB colors.
    tol = 2.0 / scale
    if cs == "cubic":
        inside = (vz >= vx - tol) & (vx >= vy - tol) & (vy >= -tol) & (vz >= -tol)
    elif cs == "hexagonal":
        inside = (vz >= -tol) & (vy >= -tol) & (vx >= _SQRT3 * vy - tol)
    elif cs == "trigonal":
        inside = (vz >= -tol) & (vy >= -tol) & (_SQRT3 * vx >= vy - tol)
    elif cs == "tetragonal":
        inside = (vz >= -tol) & (vx >= vy - tol) & (vy >= -tol)
    else:
        inside = (vz >= -tol) & (vx >= -tol) & (vy >= -tol)

    rgba = np.zeros((h_img, w_img, 4), dtype=np.uint8)
    vecs = np.stack([vx[inside], vy[inside], vz[inside]], axis=-1)
    rgb_inside = _crystal_vecs_to_ipf_rgb(vecs, cs)
    rgba[inside, :3] = rgb_inside
    rgba[inside, 3] = 255

    # Crisp 1-pixel exterior outline so interior vertex pixels keep exact pure RGB
    padded = np.pad(inside, 1, mode="constant", constant_values=False)
    dilated = (
        padded[:-2, 1:-1]
        | padded[2:, 1:-1]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
        | padded[:-2, :-2]
        | padded[:-2, 2:]
        | padded[2:, :-2]
        | padded[2:, 2:]
    )
    border = dilated & (~inside)
    rgba[border, :3] = 36
    rgba[border, 3] = 230

    vertices = [
        (float(pad + sx * scale), float(h_img - 1 - pad - sy * scale), label)
        for sx, sy, label in stereo_verts
    ]

    metadata = {
        "crystal_system": cs,
        "width": w_img,
        "height": h_img,
        "vertices": vertices,
    }
    return rgba, metadata


# ---------------------------------------------------------------------------
# Miller index approximation
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _positive_primitive_triples(max_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Return all primitive nonnegative integer triples in [0..max_index]^3 and their unit vectors."""
    triples: list[tuple[int, int, int]] = []
    for h in range(max_index + 1):
        for k in range(max_index + 1):
            for l in range(max_index + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                if math.gcd(math.gcd(h, k), l) == 1:
                    triples.append((h, k, l))
    # Sort by ascending squared norm so ties favor simpler indices
    triples.sort(key=lambda t: (t[0] * t[0] + t[1] * t[1] + t[2] * t[2], t))
    arr = np.asarray(triples, dtype=np.int32)
    norms = np.linalg.norm(arr.astype(np.float64), axis=1, keepdims=True)
    unit = arr.astype(np.float64) / norms
    return arr, unit


def crystal_direction_to_miller(vec: np.ndarray, max_index: int = 6) -> tuple[int, int, int]:
    """Approximate a 3D crystal direction vector by the closest low-index Miller triple (h, k, l).

    Parameters
    ----------
    vec : np.ndarray
        3-element direction vector in crystal coordinates.
    max_index : int
        Maximum allowed absolute Miller index (default 6).

    Returns
    -------
    tuple[int, int, int]
        Primitive integer triple (h, k, l) with gcd(|h|,|k|,|l|) == 1.
    """
    v = np.asarray(vec, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return (0, 0, 1)
    v = v / norm

    m = max(1, int(max_index))
    signs = np.where(v < 0.0, -1, 1)
    av = np.abs(v)

    if m <= 12:
        triples, unit = _positive_primitive_triples(m)
        dots = unit @ av
        best_dot = float(np.max(dots))
        # Among triples within 1e-9 of the best dot product, pick the lowest-norm one
        candidates = np.flatnonzero(dots >= best_dot - 1e-9)
        idx = int(candidates[0])
        h, k, l = triples[idx]
    else:
        max_comp = float(np.max(av))
        scaled_base = av / max_comp
        best_dot = -1.0
        h, k, l = 0, 0, 1
        for s in range(1, m + 1):
            cand = np.rint(scaled_base * s).astype(int)
            if cand[0] == 0 and cand[1] == 0 and cand[2] == 0:
                continue
            g = math.gcd(math.gcd(int(cand[0]), int(cand[1])), int(cand[2]))
            cand //= g
            cnorm = math.sqrt(int(cand[0]) ** 2 + int(cand[1]) ** 2 + int(cand[2]) ** 2)
            dot = float(np.dot(cand, av)) / cnorm
            if dot > best_dot + 1e-9:
                best_dot = dot
                h, k, l = int(cand[0]), int(cand[1]), int(cand[2])

    return (int(h * signs[0]), int(k * signs[1]), int(l * signs[2]))


def euler_to_hkl_uvw(
    euler_deg: tuple[float, float, float],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return low-index ((h, k, l) // ND, (u, v, w) // RD) for Bunge Euler angles in degrees."""
    R = euler_to_rotmat(np.asarray(euler_deg, dtype=np.float64))
    nd_crystal = R[:, 2]  # g @ [0, 0, 1]
    rd_crystal = R[:, 0]  # g @ [1, 0, 0]
    hkl = crystal_direction_to_miller(nd_crystal, max_index=6)
    uvw = crystal_direction_to_miller(rd_crystal, max_index=6)
    return hkl, uvw
