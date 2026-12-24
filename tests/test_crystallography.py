"""Scientific unit tests for opencrystal.core.crystallography and synthetic data."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from opencrystal.core.dataset import PhaseInfo
from opencrystal.core.ctf_io import read_ctf, write_ctf
from opencrystal.core.crystallography import (
    crystal_direction_to_miller,
    disorientation_angle,
    disorientation_axis_angle,
    euler_to_hkl_uvw,
    euler_to_quat,
    euler_to_rotmat,
    get_symmetry_quats,
    ipf_color_map,
    mean_quaternion,
    quat_conj,
    quat_mul,
    quat_to_euler,
    quat_to_rotmat,
    render_ipf_key,
    rotmat_to_euler,
    rotmat_to_quat,
)
from opencrystal.core.synthetic import generate_synthetic_ctf


def _independent_bunge_rotmat(phi1_deg: float, Phi_deg: float, phi2_deg: float) -> np.ndarray:
    """Reference passive Bunge ZXZ matrix g = Rz(phi2) @ Rx(Phi) @ Rz(phi1)."""
    p1, P, p2 = np.deg2rad([phi1_deg, Phi_deg, phi2_deg])
    c1, s1 = np.cos(p1), np.sin(p1)
    cP, sP = np.cos(P), np.sin(P)
    c2, s2 = np.cos(p2), np.sin(p2)
    rz1 = np.array([[c1, s1, 0.0], [-s1, c1, 0.0], [0.0, 0.0, 1.0]])
    rxP = np.array([[1.0, 0.0, 0.0], [0.0, cP, sP], [0.0, -sP, cP]])
    rz2 = np.array([[c2, s2, 0.0], [-s2, c2, 0.0], [0.0, 0.0, 1.0]])
    return rz2 @ rxP @ rz1


def _rotmat_angle_deg(R1: np.ndarray, R2: np.ndarray) -> np.ndarray:
    """Rotation angle (deg) between rotation matrices R1 and R2 (without symmetry)."""
    dR = np.einsum("...ij,...kj->...ik", R1, R2)
    tr = dR[..., 0, 0] + dR[..., 1, 1] + dR[..., 2, 2]
    cos_a = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    return np.rad2deg(np.arccos(cos_a))


def _uniform_random_quats(n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return q


def test_euler_rotmat_quat_roundtrip_1000():
    rng = np.random.default_rng(2026)
    n = 1000
    # Include general orientations + gimbal lock edge cases
    phi1 = rng.uniform(0.0, 360.0, size=n)
    Phi = np.rad2deg(np.arccos(rng.uniform(-1.0, 1.0, size=n)))
    phi2 = rng.uniform(0.0, 360.0, size=n)
    eulers = np.stack([phi1, Phi, phi2], axis=-1)

    # Inject edge cases: Phi=0, Phi=180, boundaries
    edge_cases = np.array(
        [
            [0.0, 0.0, 0.0],
            [37.5, 0.0, 112.3],
            [45.0, 180.0, 90.0],
            [0.0, 90.0, 0.0],
            [359.999, 0.001, 359.999],
            [180.0, 90.0, 270.0],
        ],
        dtype=np.float64,
    )
    eulers = np.vstack([eulers, edge_cases])

    R = euler_to_rotmat(eulers)
    assert R.shape == (len(eulers), 3, 3)

    # Check orthogonality and det=+1
    eye = np.broadcast_to(np.eye(3), R.shape)
    np.testing.assert_allclose(np.einsum("nij,nkj->nik", R, R), eye, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)

    # Check exact Bunge passive convention against independent formula
    for idx in range(50):
        R_ref = _independent_bunge_rotmat(*eulers[idx])
        np.testing.assert_allclose(R[idx], R_ref, atol=1e-12)

    # Euler -> Quat -> RotMat exact match
    q = euler_to_quat(eulers)
    assert q.shape == (len(eulers), 4)
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1.0, atol=1e-12)
    R_from_q = quat_to_rotmat(q)
    np.testing.assert_allclose(R_from_q, R, atol=1e-10)

    # RotMat -> Quat -> RotMat round-trip
    q_from_R = rotmat_to_quat(R)
    np.testing.assert_allclose(np.linalg.norm(q_from_R, axis=-1), 1.0, atol=1e-12)
    R_roundtrip_q = quat_to_rotmat(q_from_R)
    np.testing.assert_allclose(R_roundtrip_q, R, atol=1e-10)
    # Quaternions agree up to sign
    dots = np.abs(np.sum(q * q_from_R, axis=-1))
    np.testing.assert_allclose(dots, 1.0, atol=1e-10)

    # RotMat -> Euler -> RotMat round-trip (< 1e-5 deg error!)
    e_from_R = rotmat_to_euler(R)
    assert np.all((e_from_R[:, 0] >= 0.0) & (e_from_R[:, 0] < 360.0 + 1e-9))
    assert np.all((e_from_R[:, 1] >= 0.0) & (e_from_R[:, 1] <= 180.0 + 1e-9))
    assert np.all((e_from_R[:, 2] >= 0.0) & (e_from_R[:, 2] < 360.0 + 1e-9))
    R_from_e = euler_to_rotmat(e_from_R)
    ang_err_R = _rotmat_angle_deg(R, R_from_e)
    assert np.max(ang_err_R) < 1e-5

    # Quat -> Euler -> Quat -> RotMat round-trip (< 1e-5 deg error!)
    e_from_q = quat_to_euler(q)
    R_from_eq = euler_to_rotmat(e_from_q)
    ang_err_q = _rotmat_angle_deg(R, R_from_eq)
    assert np.max(ang_err_q) < 1e-5

    # Quaternion multiplication, homomorphism, and conjugate
    q_inv = quat_conj(q)
    q_id = quat_mul(q, q_inv)
    R_id = quat_to_rotmat(q_id)
    np.testing.assert_allclose(R_id, eye, atol=1e-11)

    q_a, q_b = q[:200], q[200:400]
    R_mul_q = quat_to_rotmat(quat_mul(q_a, q_b))
    R_mul_m = np.einsum("nij,njk->nik", quat_to_rotmat(q_a), quat_to_rotmat(q_b))
    np.testing.assert_allclose(R_mul_q, R_mul_m, atol=1e-11)


def _dirs_parallel(v1: np.ndarray, v2: np.ndarray, tol: float = 1e-3) -> bool:
    u1 = np.asarray(v1, dtype=np.float64)
    u2 = np.asarray(v2, dtype=np.float64)
    u1 /= np.linalg.norm(u1)
    u2 /= np.linalg.norm(u2)
    return abs(abs(np.dot(u1, u2)) - 1.0) < tol


def _same_cubic_family(idx_a: tuple[int, int, int], idx_b: tuple[int, int, int]) -> bool:
    a = sorted(abs(int(x)) for x in idx_a)
    b = sorted(abs(int(x)) for x in idx_b)
    return a == b


def test_known_textures():
    """Verify Cube {001}<100>, Goss {110}<001>, Copper {112}<111>, Brass {011}<211>."""
    # Cube: (0, 0, 0) -> ND // [001], RD // [100]
    R_cube = euler_to_rotmat(np.array([0.0, 0.0, 0.0]))
    assert _dirs_parallel(R_cube @ np.array([0, 0, 1]), [0, 0, 1])
    assert _dirs_parallel(R_cube @ np.array([1, 0, 0]), [1, 0, 0])
    hkl, uvw = euler_to_hkl_uvw((0.0, 0.0, 0.0))
    assert _same_cubic_family(hkl, (0, 0, 1))
    assert _same_cubic_family(uvw, (1, 0, 0))

    # Goss: (0, 45, 0) -> ND // [011], RD // [100]
    R_goss = euler_to_rotmat(np.array([0.0, 45.0, 0.0]))
    assert _dirs_parallel(R_goss @ np.array([0, 0, 1]), [0, 1, 1])
    assert _dirs_parallel(R_goss @ np.array([1, 0, 0]), [1, 0, 0])
    hkl, uvw = euler_to_hkl_uvw((0.0, 45.0, 0.0))
    assert _same_cubic_family(hkl, (1, 1, 0))
    assert _same_cubic_family(uvw, (0, 0, 1))

    # Goss variant 2: (90, 90, 45) -> ND // [110], RD // [001]
    hkl2, uvw2 = euler_to_hkl_uvw((90.0, 90.0, 45.0))
    assert _same_cubic_family(hkl2, (1, 1, 0))
    assert _same_cubic_family(uvw2, (0, 0, 1))

    # Copper: (90, 35.2643897, 45) -> {112}<111>
    phi_copper = np.rad2deg(np.arccos(np.sqrt(2.0 / 3.0)))
    R_copper = euler_to_rotmat(np.array([90.0, phi_copper, 45.0]))
    assert _dirs_parallel(R_copper @ np.array([0, 0, 1]), [1, 1, 2])
    assert _dirs_parallel(R_copper @ np.array([1, 0, 0]), [-1, -1, 1])
    hkl_c, uvw_c = euler_to_hkl_uvw((90.0, phi_copper, 45.0))
    assert _same_cubic_family(hkl_c, (1, 1, 2))
    assert _same_cubic_family(uvw_c, (1, 1, 1))

    # Brass: (35.2643897, 45, 0) -> {011}<211>
    hkl_b, uvw_b = euler_to_hkl_uvw((phi_copper, 45.0, 0.0))
    assert _same_cubic_family(hkl_b, (0, 1, 1))
    assert _same_cubic_family(uvw_b, (2, 1, 1))

    # Direct Miller conversion checks
    assert _same_cubic_family(crystal_direction_to_miller(np.array([0.0, 0.0, 1.0])), (0, 0, 1))
    assert _same_cubic_family(crystal_direction_to_miller(np.array([1.0, 1.0, 2.0]) / np.sqrt(6)), (1, 1, 2))
    assert _same_cubic_family(crystal_direction_to_miller(np.array([1.0, 1.0, 1.0]) / np.sqrt(3)), (1, 1, 1))


def test_symmetry_groups_all_laue_groups():
    expected_counts = {
        11: 24,
        10: 12,
        9: 12,
        8: 6,
        7: 6,
        6: 3,
        5: 8,
        4: 4,
        3: 4,
        2: 2,
        1: 1,
    }
    for lg, count in expected_counts.items():
        sq = get_symmetry_quats(lg)
        assert sq.shape == (count, 4), f"Laue {lg} count mismatch"
        np.testing.assert_allclose(np.linalg.norm(sq, axis=-1), 1.0, atol=1e-12)
        # All operators distinct modulo sign
        dots = np.abs(sq @ sq.T)
        np.fill_diagonal(dots, 0.0)
        assert np.max(dots) < 0.9999, f"Duplicate symmetry op in Laue {lg}"
        # Contains identity
        assert np.max(np.abs(sq[:, 0])) == pytest.approx(1.0, abs=1e-12)
        # Group closure
        for i in range(count):
            for j in range(count):
                prod = quat_mul(sq[i], sq[j])
                assert np.max(np.abs(sq @ prod)) == pytest.approx(1.0, abs=1e-10)


def _bruteforce_disorientation_deg(q1: np.ndarray, q2: np.ndarray, sym_quats: np.ndarray) -> np.ndarray:
    """Brute-force minimum misorientation angle over all symmetry operations via rotation matrices."""
    R1 = quat_to_rotmat(q1)
    R2 = quat_to_rotmat(q2)
    Rs = quat_to_rotmat(sym_quats)
    # Relative orientation dR = R2 @ R1^T; equivalent ops are S_a @ dR @ S_b,
    # trace(S_a @ dR @ S_b) = trace((S_b @ S_a) @ dR) -> sweep all S_k in group.
    dR = np.einsum("nij,nkj->nik", R2, R1)
    # (N, M, 3, 3) traces: tr(S_k @ dR_n) = sum_{i,j} S_{k,ij} dR_{n,ji}
    traces = np.einsum("kij,nji->nk", Rs, dR)
    max_trace = np.max(traces, axis=1)
    cos_a = np.clip((max_trace - 1.0) * 0.5, -1.0, 1.0)
    return np.rad2deg(np.arccos(cos_a))


def test_grimmer_cubic_disorientation_matches_bruteforce():
    q1 = _uniform_random_quats(500, seed=101)
    q2 = _uniform_random_quats(500, seed=202)
    sym24 = get_symmetry_quats(11)

    ang_fast = disorientation_angle(q1, q2, laue_group=11)
    ang_bf = _bruteforce_disorientation_deg(q1, q2, sym24)

    np.testing.assert_allclose(ang_fast, ang_bf, atol=1e-5)
    assert np.all(ang_fast >= 0.0)
    assert np.all(ang_fast <= 62.7995)

    # Symmetry of distance d(q1, q2) == d(q2, q1)
    ang_rev = disorientation_angle(q2, q1, laue_group=11)
    np.testing.assert_allclose(ang_fast, ang_rev, atol=1e-6)

    # Invariance under cubic symmetry transforms
    rng = np.random.default_rng(7)
    s_a = sym24[rng.integers(0, 24, size=len(q1))]
    s_b = sym24[rng.integers(0, 24, size=len(q2))]
    # Apply crystal symmetry (left-multiply passive g -> S @ g)
    R1_sym = np.einsum("nij,njk->nik", quat_to_rotmat(s_a), quat_to_rotmat(q1))
    R2_sym = np.einsum("nij,njk->nik", quat_to_rotmat(s_b), quat_to_rotmat(q2))
    ang_sym = disorientation_angle(rotmat_to_quat(R1_sym), rotmat_to_quat(R2_sym), laue_group=11)
    np.testing.assert_allclose(ang_sym, ang_fast, atol=1e-5)

    # Exact Sigma-3: 60 deg around [111]
    axis_111 = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    q_s3 = np.array([np.cos(np.deg2rad(30.0)), *(np.sin(np.deg2rad(30.0)) * axis_111)])
    q_id = np.array([1.0, 0.0, 0.0, 0.0])
    ang_s3, ax_s3 = disorientation_axis_angle(q_id, q_s3, laue_group=11)
    assert float(ang_s3) == pytest.approx(60.0, abs=1e-5)
    assert _dirs_parallel(ax_s3, [1.0, 1.0, 1.0], tol=1e-5)


def test_hcp_disorientation_and_symmetry():
    q1 = _uniform_random_quats(200, seed=303)
    q2 = _uniform_random_quats(200, seed=404)
    sym12 = get_symmetry_quats(9)

    ang_hcp = disorientation_angle(q1, q2, laue_group=9)
    ang_bf = _bruteforce_disorientation_deg(q1, q2, sym12)
    np.testing.assert_allclose(ang_hcp, ang_bf, atol=1e-5)
    assert np.all(ang_hcp <= 93.84 + 1e-3)

    # 60 deg rotation around [0001] (z-axis) is an HCP symmetry op -> 0 deg disorientation
    q_id = np.array([1.0, 0.0, 0.0, 0.0])
    q_c60 = np.array([np.cos(np.deg2rad(30.0)), 0.0, 0.0, np.sin(np.deg2rad(30.0))])
    assert float(disorientation_angle(q_id, q_c60, laue_group=9)) == pytest.approx(0.0, abs=1e-5)


def test_mean_quaternion_symmetry_aligned():
    rng = np.random.default_rng(99)
    true_euler = np.array([35.0, 52.0, 118.0])
    q_true = euler_to_quat(true_euler)
    R_true = euler_to_rotmat(true_euler)
    sym24 = get_symmetry_quats(11)
    Rs = quat_to_rotmat(sym24)

    # Create 60 noisy orientations randomly transformed by cubic symmetry ops
    quats = []
    for _ in range(60):
        # Small axis-angle perturbation (<= 1 deg)
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        ang = np.deg2rad(rng.uniform(0.0, 1.0))
        q_pert = np.array([np.cos(ang / 2), *(np.sin(ang / 2) * ax)])
        R_sample = quat_to_rotmat(q_pert) @ R_true
        s_idx = rng.integers(0, 24)
        R_sym = Rs[s_idx] @ R_sample
        quats.append(rotmat_to_quat(R_sym))
    quats_arr = np.asarray(quats)

    q_mean = mean_quaternion(quats_arr, laue_group=11)
    assert q_mean.shape == (4,)
    assert np.linalg.norm(q_mean) == pytest.approx(1.0, abs=1e-9)
    err_deg = float(disorientation_angle(q_mean, q_true, laue_group=11))
    assert err_deg < 0.4


def test_ipf_colors_cubic_and_hcp_and_keys():
    # Cubic vertices: find Eulers that put [001], [011], [111] parallel to sample Z (ND)
    # 1) (0, 0, 0): ND -> [001] -> Red
    # 2) (0, 45, 0): ND -> [011] -> Green
    # 3) (0, arccos(1/sqrt(3))=54.7356, 45): ND -> [111] -> Blue
    phi_111 = np.rad2deg(np.arccos(1.0 / np.sqrt(3.0)))
    eulers = np.array(
        [
            [
                [0.0, 0.0, 0.0],          # [001] -> Red
                [0.0, 45.0, 0.0],         # [011] -> Green
                [0.0, phi_111, 45.0],     # [111] -> Blue
                [0.0, 0.0, 0.0],          # unindexed -> Black
            ]
        ],
        dtype=np.float32,
    )
    phase = np.array([[1, 1, 1, 0]], dtype=np.int16)
    phases_cubic = {1: PhaseInfo(phase_id=1, name="FCC", laue_group=11, space_group=225)}

    rgb = ipf_color_map(eulers, phase, phases_cubic, ref_dir="Z")
    assert rgb.shape == (1, 4, 3)
    assert rgb.dtype == np.uint8

    # [001] = Red
    assert rgb[0, 0, 0] >= 245 and rgb[0, 0, 1] <= 10 and rgb[0, 0, 2] <= 10
    # [011] = Green
    assert rgb[0, 1, 1] >= 245 and rgb[0, 1, 0] <= 10 and rgb[0, 1, 2] <= 10
    # [111] = Blue
    assert rgb[0, 2, 2] >= 245 and rgb[0, 2, 0] <= 10 and rgb[0, 2, 1] <= 10
    # Unindexed = Black
    np.testing.assert_array_equal(rgb[0, 3], [0, 0, 0])

    # Cubic symmetry invariance of IPF color
    e_base = np.array([27.0, 41.0, 63.0])
    R_base = euler_to_rotmat(e_base)
    Rs = quat_to_rotmat(get_symmetry_quats(11))
    sym_eulers = rotmat_to_euler(np.einsum("nij,jk->nik", Rs, R_base)).reshape(1, 24, 3)
    sym_rgb = ipf_color_map(sym_eulers, np.ones((1, 24), dtype=np.int16), phases_cubic, ref_dir="Z")
    # All 24 symmetric equivalents must produce essentially identical color (<= 2/255 rounding)
    assert np.max(np.abs(sym_rgb.astype(int) - sym_rgb[0, 0].astype(int))) <= 2

    # HCP vertices:
    # With standard Cartesian setting (a1 along X, c along Z):
    # [0001] = (0,0,1) -> Euler (0, 0, 0) -> Red
    # [2-1-10] = (1,0,0) -> ND=(0,0,1) maps to (1,0,0) via (0, 90, 90):
    #   Rz(90) Rx(90) (0,0,1) = Rz(90) (0,1,0) = (1,0,0) -> Green
    # [10-10] = (cos 30, sin 30, 0) = (sqrt(3)/2, 0.5, 0) -> via (0, 90, 60):
    #   Rz(60) (0,1,0) = (sin 60, cos 60, 0) = (sqrt(3)/2, 0.5, 0) -> Blue
    # Check both conventions (30 deg vs 60 deg on basal plane cover both [2-1-10] and [10-10])
    eulers_hcp = np.array(
        [
            [
                [0.0, 0.0, 0.0],    # [0001] -> Red
                [0.0, 90.0, 90.0],  # (1, 0, 0) -> [2-1-10] -> Green
                [0.0, 90.0, 60.0],  # (sqrt(3)/2, 0.5, 0) -> [10-10] -> Blue
            ]
        ],
        dtype=np.float32,
    )
    phases_hcp = {1: PhaseInfo(phase_id=1, name="Ti-HCP", a=2.95, b=2.95, c=4.68, gamma=120.0, laue_group=9)}
    rgb_hcp = ipf_color_map(eulers_hcp, np.ones((1, 3), dtype=np.int16), phases_hcp, ref_dir="Z")
    # [0001] must be Red
    assert rgb_hcp[0, 0, 0] >= 245 and rgb_hcp[0, 0, 1] <= 10 and rgb_hcp[0, 0, 2] <= 10
    # The two basal corners (0 deg and 30 deg in basal plane) must map to pure Green and pure Blue
    c1, c2 = rgb_hcp[0, 1], rgb_hcp[0, 2]
    is_gb = (c1[1] >= 240 and c1[0] <= 15 and c1[2] <= 15 and c2[2] >= 240 and c2[0] <= 15 and c2[1] <= 15)
    is_bg = (c2[1] >= 240 and c2[0] <= 15 and c2[2] <= 15 and c1[2] >= 240 and c1[0] <= 15 and c1[1] <= 15)
    assert is_gb or is_bg, f"Unexpected HCP basal corner colors: {c1}, {c2}"

    # IPF Keys for cubic and hexagonal (including vertex pixel color check)
    for sys_name in ("cubic", "hexagonal"):
        img, meta = render_ipf_key(sys_name, size=128)
        assert img.ndim == 3 and img.shape[2] == 4
        assert img.shape == (meta["height"], meta["width"], 4)
        assert meta["width"] == 128
        assert img.dtype == np.uint8
        opaque = img[..., 3] > 200
        transparent = img[..., 3] == 0
        assert np.sum(opaque) > 500
        assert np.sum(transparent) > 500
        assert "vertices" in meta
        assert len(meta["vertices"]) == 3
        # Verify the 3 vertices carry Red, Green, Blue respectively
        for ch_idx, (vx, vy, _lbl) in enumerate(meta["vertices"]):
            px_val = img[int(round(vy)), int(round(vx))]
            assert px_val[3] == 255, f"{sys_name} vertex {_lbl} not opaque"
            assert px_val[ch_idx] >= 240, f"{sys_name} vertex {_lbl} expected primary channel {ch_idx}, got {px_val}"


def test_synthetic_presets_and_demo_file(tmp_path: Path):
    for kind in ("fcc_hea_twins", "dual_phase_steel", "textured_bcc_rolled"):
        ds = generate_synthetic_ctf(kind=kind, nx=60, ny=48, step_um=0.5, seed=42)
        assert ds.nx == 60 and ds.ny == 48
        assert ds.indexing_rate > 0.85
        # Roundtrip check
        out = tmp_path / f"{kind}.ctf"
        write_ctf(ds, out)
        ds2 = read_ctf(out)
        assert ds2.shape == ds.shape
        np.testing.assert_array_equal(ds2.phase, ds.phase)

    demo_path = Path(__file__).resolve().parent.parent / "sample_data" / "demo_fcc_hea_twins.ctf"
    assert demo_path.exists(), "sample_data/demo_fcc_hea_twins.ctf must be generated"
    demo = read_ctf(demo_path)
    assert demo.nx >= 100 and demo.ny >= 100
    assert demo.indexing_rate > 0.90
    assert demo.zero_solution_fraction > 0.005
