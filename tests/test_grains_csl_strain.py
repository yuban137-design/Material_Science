"""Scientific unit tests for grains, CSL boundaries, KAM, GND, recrystallization, and Schmid factor."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from opencrystal.core.ctf_io import read_ctf
from opencrystal.core.crystallography import (
    disorientation_angle,
    euler_to_quat,
    euler_to_rotmat,
    quat_to_euler,
    quat_to_rotmat,
    rotmat_to_euler,
)
from opencrystal.core.dataset import EBSDDataset, PhaseInfo
from opencrystal.core.grains import CSL_DEFINITIONS, analyze_boundaries, reconstruct_grains
from opencrystal.core.mechanics import SLIP_SYSTEMS, compute_schmid_factor
from opencrystal.core.strain import compute_gnd, compute_kam, compute_recrystallization


def _axis_angle_rotmat(axis: tuple[float, float, float], angle_deg: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u /= np.linalg.norm(u)
    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)
    ux, uy, uz = u
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]])
    return c * np.eye(3) + s * K + (1.0 - c) * np.outer(u, u)


def _make_dataset_from_eulers(
    eulers: np.ndarray,
    phase: np.ndarray | None = None,
    x_step: float = 1.0,
    y_step: float = 1.0,
    phases: dict[int, PhaseInfo] | None = None,
) -> EBSDDataset:
    ny, nx, _ = eulers.shape
    if phase is None:
        phase = np.ones((ny, nx), dtype=np.int16)
    if phases is None:
        phases = {
            1: PhaseInfo(phase_id=1, name="Fe-FCC", a=3.59, b=3.59, c=3.59, laue_group=11, space_group=225)
        }
    return EBSDDataset(
        nx=nx,
        ny=ny,
        x_step=x_step,
        y_step=y_step,
        phases=phases,
        phase=phase.astype(np.int16),
        euler1=eulers[..., 0].astype(np.float32),
        euler2=eulers[..., 1].astype(np.float32),
        euler3=eulers[..., 2].astype(np.float32),
        bc=np.full((ny, nx), 200.0, dtype=np.float32),
        bs=np.full((ny, nx), 120.0, dtype=np.float32),
        mad=np.full((ny, nx), 0.35, dtype=np.float32),
        bands=np.full((ny, nx), 10, dtype=np.int16),
        error=np.zeros((ny, nx), dtype=np.int16),
    )


def test_grain_segmentation_synthetic_blocks_and_ecd():
    ny, nx = 40, 40
    eulers = np.zeros((ny, nx, 3), dtype=np.float64)
    # 4 well-separated orientations in 4 20x20 quadrants
    quad_eulers = [
        (10.0, 20.0, 30.0),
        (85.0, 55.0, 15.0),
        (170.0, 35.0, 95.0),
        (250.0, 70.0, 40.0),
    ]
    eulers[:20, :20] = quad_eulers[0]
    eulers[:20, 20:] = quad_eulers[1]
    eulers[20:, :20] = quad_eulers[2]
    eulers[20:, 20:] = quad_eulers[3]

    # Check pairwise disorientations are well above 10 deg
    qs = euler_to_quat(np.array(quad_eulers))
    for i in range(4):
        for j in range(i + 1, 4):
            assert float(disorientation_angle(qs[i], qs[j], 11)) > 20.0

    step = 0.5
    ds = _make_dataset_from_eulers(eulers, x_step=step, y_step=step)
    res = reconstruct_grains(ds, threshold_deg=10.0, min_pixels=5, connectivity=4)

    assert res.n_grains == 4
    assert len(res.grain_ids) == 4
    np.testing.assert_array_equal(res.grain_area_px, [400, 400, 400, 400])
    expected_area_um2 = 400.0 * step * step
    expected_ecd_um = 2.0 * np.sqrt(expected_area_um2 / np.pi)
    np.testing.assert_allclose(res.grain_area_um2, expected_area_um2, rtol=1e-6)
    np.testing.assert_allclose(res.grain_ecd_um, expected_ecd_um, rtol=1e-6)
    np.testing.assert_allclose(res.grain_aspect_ratio, 1.0, atol=0.05)
    np.testing.assert_allclose(res.grain_gos, 0.0, atol=1e-4)
    np.testing.assert_allclose(res.grod_map, 0.0, atol=1e-4)

    stats = res.summary_stats()
    assert stats["n_grains"] == 4
    assert stats["mean_ecd_um"] == pytest.approx(expected_ecd_um, rel=1e-5)
    assert stats["area_weighted_ecd_um"] == pytest.approx(expected_ecd_um, rel=1e-5)
    assert stats["median_ecd_um"] == pytest.approx(expected_ecd_um, rel=1e-5)
    assert stats["mean_gos_deg"] == pytest.approx(0.0, abs=1e-4)

    rgb = res.unique_grain_rgb(seed=42)
    assert rgb.shape == (ny, nx, 3) and rgb.dtype == np.uint8

    # Inject a 3-pixel island -> should be filtered out by min_pixels=5
    eulers2 = eulers.copy()
    eulers2[10, 10:13] = (320.0, 45.0, 12.0)
    ds2 = _make_dataset_from_eulers(eulers2, x_step=step, y_step=step)
    res2 = reconstruct_grains(ds2, threshold_deg=10.0, min_pixels=5)
    assert res2.n_grains == 4
    assert np.all(res2.grain_id_map[10, 10:13] == 0)
    assert np.all(np.isnan(res2.grod_map[10, 10:13]))
    rgb2 = res2.unique_grain_rgb()
    np.testing.assert_array_equal(rgb2[10, 10], [0, 0, 0])


def test_csl_sigma3_sigma9_and_brandon_tolerance():
    """Verify exact Sigma-3, Sigma-9, Sigma-5 detection and Brandon tolerance boundary."""
    assert 3 in CSL_DEFINITIONS and 9 in CSL_DEFINITIONS

    R_base = euler_to_rotmat(np.array([25.0, 40.0, 60.0]))
    e_base = rotmat_to_euler(R_base)

    def make_pair_dataset(axis: tuple[float, float, float], angle_deg: float) -> EBSDDataset:
        R_rot = _axis_angle_rotmat(axis, angle_deg)
        R_twin = R_rot @ R_base
        e_twin = rotmat_to_euler(R_twin)
        eulers = np.zeros((10, 10, 3), dtype=np.float64)
        eulers[:, :5] = e_base
        eulers[:, 5:] = e_twin
        return _make_dataset_from_eulers(eulers, x_step=1.0, y_step=1.0)

    # Exact Sigma-3: 60 deg around <111>
    ds_s3 = make_pair_dataset((1.0, 1.0, 1.0), 60.0)
    b_s3 = analyze_boundaries(ds_s3, csl_sigmas=(3, 5, 7, 9, 11, 27), brandon_factor=1.0)
    assert np.all(b_s3.v_csl[:, 4] == 3)
    np.testing.assert_allclose(b_s3.v_angle[:, 4], 60.0, atol=1e-3)
    segs = b_s3.get_segments(csl_sigma=3)
    assert segs.shape == (10, 2, 2)
    # Segments sit on x = 4.5 between column 4 and column 5
    np.testing.assert_allclose(segs[:, :, 0], 4.5, atol=1e-5)

    # Exact Sigma-9: 38.94244 deg around <110>
    ang_s9 = np.rad2deg(np.arccos(7.0 / 9.0))
    ds_s9 = make_pair_dataset((1.0, 1.0, 0.0), ang_s9)
    b_s9 = analyze_boundaries(ds_s9, csl_sigmas=(3, 5, 7, 9, 11, 27), brandon_factor=1.0)
    assert np.all(b_s9.v_csl[:, 4] == 9)
    np.testing.assert_allclose(b_s9.v_angle[:, 4], ang_s9, atol=1e-2)

    # Exact Sigma-5: 36.8699 deg around <100>
    ang_s5 = np.rad2deg(np.arccos(4.0 / 5.0))
    ds_s5 = make_pair_dataset((1.0, 0.0, 0.0), ang_s5)
    b_s5 = analyze_boundaries(ds_s5, csl_sigmas=(3, 5, 7, 9, 11, 27), brandon_factor=1.0)
    assert np.all(b_s5.v_csl[:, 4] == 5)

    # Brandon tolerance edge cases for Sigma-3: 15 / sqrt(3) = 8.66025 deg
    # Perturb by 7.8 deg around an axis -> inside Brandon limit
    R_s3 = _axis_angle_rotmat((1.0, 1.0, 1.0), 60.0)
    R_dev_in = _axis_angle_rotmat((1.0, -1.0, 0.0), 7.8) @ R_s3 @ R_base
    eulers_in = np.zeros((6, 10, 3), dtype=np.float64)
    eulers_in[:, :5] = e_base
    eulers_in[:, 5:] = rotmat_to_euler(R_dev_in)
    b_in = analyze_boundaries(_make_dataset_from_eulers(eulers_in), csl_sigmas=(3,), brandon_factor=1.0)
    assert np.all(b_in.v_csl[:, 4] == 3)

    # Same 7.8 deg deviation rejected when brandon_factor=0.5 (limit 4.33 deg)
    b_in_tight = analyze_boundaries(_make_dataset_from_eulers(eulers_in), csl_sigmas=(3,), brandon_factor=0.5)
    assert np.all(b_in_tight.v_csl[:, 4] == 0)

    # Perturb by 9.4 deg -> outside Brandon limit (8.66 deg)
    R_dev_out = _axis_angle_rotmat((1.0, -1.0, 0.0), 9.4) @ R_s3 @ R_base
    eulers_out = np.zeros((6, 10, 3), dtype=np.float64)
    eulers_out[:, :5] = e_base
    eulers_out[:, 5:] = rotmat_to_euler(R_dev_out)
    b_out = analyze_boundaries(_make_dataset_from_eulers(eulers_out), csl_sigmas=(3,), brandon_factor=1.0)
    assert np.all(b_out.v_csl[:, 4] == 0)

    # Two-phase boundary detection
    phase2 = np.ones((6, 10), dtype=np.int16)
    phase2[:, 5:] = 2
    phases2 = {
        1: PhaseInfo(phase_id=1, name="FCC", laue_group=11, space_group=225),
        2: PhaseInfo(phase_id=2, name="BCC", laue_group=11, space_group=229),
    }
    ds_2p = _make_dataset_from_eulers(eulers_in, phase=phase2, phases=phases2)
    b_2p = analyze_boundaries(ds_2p)
    assert np.all(b_2p.v_phase_boundary[:, 4])
    assert np.all(np.isnan(b_2p.v_angle[:, 4]))
    pb_segs = b_2p.get_segments(phase_boundary=True)
    assert pb_segs.shape == (6, 2, 2)


def test_kam_and_gnd_physics_and_scaling():
    # Uniform grain -> KAM == 0
    ny, nx = 20, 20
    e_uniform = np.broadcast_to(np.array([30.0, 45.0, 60.0]), (ny, nx, 3)).copy()
    phase = np.ones((ny, nx), dtype=np.int16)
    phase[0, 0] = 0  # unindexed corner
    ds_u = _make_dataset_from_eulers(e_uniform, phase=phase, x_step=0.5, y_step=0.5)
    kam_u = compute_kam(ds_u, kernel_size=3, max_angle_deg=5.0)
    assert np.isnan(kam_u[0, 0])
    np.testing.assert_allclose(kam_u[2:-2, 2:-2], 0.0, atol=1e-4)

    # Strained grain: smooth linear rotation of 0.4 deg/pixel around Z along X
    e_strained = np.zeros((ny, nx, 3), dtype=np.float64)
    for col in range(nx):
        e_strained[:, col, 0] = 20.0 + 0.4 * col
        e_strained[:, col, 1] = 35.0
        e_strained[:, col, 2] = 50.0
    ds_s = _make_dataset_from_eulers(e_strained, x_step=0.5, y_step=0.5)
    kam_s = compute_kam(ds_s, kernel_size=3, max_angle_deg=5.0)
    # Interior pixel in 3x3 has 2 vertical neighbors (0 deg) and 6 horizontal/diagonal neighbors (0.4 deg) -> mean 0.3 deg
    assert np.all(kam_s[2:-2, 2:-2] > 0.25)
    np.testing.assert_allclose(kam_s[2:-2, 2:-2], 0.3, atol=1e-2)

    # Larger kernel_size=5 sees larger angular gradient
    kam_5 = compute_kam(ds_s, kernel_size=5, max_angle_deg=5.0, perimeter_only=True)
    assert np.nanmean(kam_5[3:-3, 3:-3]) > np.nanmean(kam_s[3:-3, 3:-3])

    # GND scaling: linear in KAM & alpha, inverse in step & b
    b1 = 2.5e-10
    gnd_base = compute_gnd(ds_s, kam_deg=kam_s, kernel_size=3, alpha=2.0, burgers_m=b1)
    gnd_2kam = compute_gnd(ds_s, kam_deg=2.0 * kam_s, kernel_size=3, alpha=2.0, burgers_m=b1)
    gnd_2alpha = compute_gnd(ds_s, kam_deg=kam_s, kernel_size=3, alpha=4.0, burgers_m=b1)
    gnd_2b = compute_gnd(ds_s, kam_deg=kam_s, kernel_size=3, alpha=2.0, burgers_m=2.0 * b1)

    ds_s_2step = _make_dataset_from_eulers(e_strained, x_step=1.0, y_step=1.0)
    gnd_2step = compute_gnd(ds_s_2step, kam_deg=kam_s, kernel_size=3, alpha=2.0, burgers_m=b1)

    interior = (slice(2, -2), slice(2, -2))
    np.testing.assert_allclose(gnd_2kam[interior], 2.0 * gnd_base[interior], rtol=1e-6)
    np.testing.assert_allclose(gnd_2alpha[interior], 2.0 * gnd_base[interior], rtol=1e-6)
    np.testing.assert_allclose(gnd_2b[interior], 0.5 * gnd_base[interior], rtol=1e-6)
    np.testing.assert_allclose(gnd_2step[interior], 0.5 * gnd_base[interior], rtol=1e-6)

    # Exact formula check: rho = alpha * theta_rad / (u * b) with u = 1 * 0.5e-6 m for kernel_size=3
    expected_rho = 2.0 * np.deg2rad(kam_s[10, 10]) / (0.5e-6 * b1)
    assert gnd_base[10, 10] == pytest.approx(expected_rho, rel=1e-5)


def test_recrystallization_classification_and_fractions():
    # Build 3 distinct 15x15 grains: Rex (GOS=0), Sub (GOS~3 deg), Def (GOS~7 deg)
    ny, nx = 15, 45
    eulers = np.zeros((ny, nx, 3), dtype=np.float64)
    # Grain 1: Uniform -> GOS = 0 -> Recrystallized
    eulers[:, 0:15] = (10.0, 20.0, 30.0)
    # Grain 2: Smooth linear gradient 0.7 deg/col across 15 cols -> mean deviation from center ~ 2.6 deg -> Substructured
    for i in range(15):
        eulers[:, 15 + i] = (100.0 + 0.75 * i, 55.0, 15.0)
    # Grain 3: Strong linear gradient 1.8 deg/col across 15 cols -> GOS ~ 6.7 deg -> Deformed
    for i in range(15):
        eulers[:, 30 + i] = (220.0 + 1.8 * i, 70.0, 40.0)

    phase = np.ones((ny, nx), dtype=np.int16)
    phase[0, 0] = 0  # one unindexed pixel
    ds = _make_dataset_from_eulers(eulers, phase=phase)
    gr = reconstruct_grains(ds, threshold_deg=10.0, min_pixels=5)
    assert gr.n_grains == 3

    rex = compute_recrystallization(ds, gr, rex_threshold=1.5, def_threshold=5.0)
    assert rex.class_map[0, 0] == 0
    np.testing.assert_array_equal(rex.rgb_map[0, 0], [0, 0, 0])
    assert rex.class_map[7, 7] == 1    # Recrystallized
    assert rex.class_map[7, 22] == 2   # Substructured
    assert rex.class_map[7, 37] == 3   # Deformed

    assert set(rex.fractions.keys()) == {"Recrystallized", "Substructured", "Deformed"}
    assert sum(rex.fractions.values()) == pytest.approx(1.0, abs=1e-9)
    assert rex.fractions["Recrystallized"] == pytest.approx((225 - 1) / (675 - 1), abs=1e-4)
    assert rex.fractions["Substructured"] == pytest.approx(225 / (675 - 1), abs=1e-4)
    assert rex.fractions["Deformed"] == pytest.approx(225 / (675 - 1), abs=1e-4)


def test_schmid_factor_analytical_and_bounds():
    # Validate slip system geometry: unit norms and orthogonality n . s == 0
    expected_counts = {
        "FCC {111}<110>": 12,
        "BCC {110}<111>": 12,
        "BCC {112}<111>": 12,
        "BCC {110}+{112}<111>": 24,
        "HCP Basal {0001}<11-20>": 3,
        "HCP Prismatic {10-10}<11-20>": 3,
        "HCP Pyramidal <a> {10-11}<11-20>": 6,
    }
    for name, count in expected_counts.items():
        assert name in SLIP_SYSTEMS, f"Missing slip family: {name}"
        systems = SLIP_SYSTEMS[name]
        assert len(systems) == count
        for n_vec, s_vec in systems:
            n_arr = np.asarray(n_vec, dtype=np.float64)
            s_arr = np.asarray(s_vec, dtype=np.float64)
            assert np.linalg.norm(n_arr) == pytest.approx(1.0, abs=1e-6)
            assert np.linalg.norm(s_arr) == pytest.approx(1.0, abs=1e-6)
            assert abs(np.dot(n_arr, s_arr)) < 1e-6, f"Non-orthogonal slip system in {name}"

    # Analytical check: Identity orientation (0,0,0), FCC {111}<110>
    e_id = np.zeros((4, 4, 3), dtype=np.float64)
    phase = np.ones((4, 4), dtype=np.int16)
    phase[0, 0] = 0
    ds_id = _make_dataset_from_eulers(e_id, phase=phase)

    # Loading [1, 0, 0] -> exact 1/sqrt(6) = 0.40824829...
    res_100 = compute_schmid_factor(ds_id, loading_dir=(1.0, 0.0, 0.0), slip_family="FCC {111}<110>")
    assert np.isnan(res_100.schmid_map[0, 0])
    assert res_100.active_system_map[0, 0] == -1
    np.testing.assert_allclose(res_100.schmid_map[1:, 1:], 1.0 / np.sqrt(6.0), atol=1e-6)

    # Loading [1, 1, 1] -> exact sqrt(6)/9 = 0.27216553...
    res_111 = compute_schmid_factor(ds_id, loading_dir=(1.0, 1.0, 1.0), slip_family="FCC {111}<110>")
    np.testing.assert_allclose(res_111.schmid_map[1:, 1:], np.sqrt(6.0) / 9.0, atol=1e-6)

    # Loading [1, 1, 0] -> exact 1/sqrt(6) = 0.40824829...
    res_110 = compute_schmid_factor(ds_id, loading_dir=(1.0, 1.0, 0.0), slip_family="FCC {111}<110>")
    np.testing.assert_allclose(res_110.schmid_map[1:, 1:], 1.0 / np.sqrt(6.0), atol=1e-6)

    # Bounds check over 1000 random orientations
    rng = np.random.default_rng(77)
    q_rand = rng.normal(size=(25, 40, 4))
    q_rand /= np.linalg.norm(q_rand, axis=-1, keepdims=True)
    e_rand = quat_to_euler(q_rand)
    ds_rand = _make_dataset_from_eulers(e_rand)
    res_rand = compute_schmid_factor(ds_rand, loading_dir=(1.0, 0.0, 0.0), slip_family="FCC {111}<110>")
    assert np.all(res_rand.schmid_map >= 0.0)
    assert np.all(res_rand.schmid_map <= 0.5 + 1e-6)
    assert np.all((res_rand.slip_trace_angle_map >= 0.0) & (res_rand.slip_trace_angle_map < 180.0 + 1e-5))
    assert 0.35 < res_rand.mean_schmid < 0.50


def test_demo_fcc_hea_twins_microstructure():
    demo_path = Path(__file__).resolve().parent.parent / "sample_data" / "demo_fcc_hea_twins.ctf"
    ds = read_ctf(demo_path)

    gr = reconstruct_grains(ds, threshold_deg=10.0, min_pixels=10)
    assert gr.n_grains >= 20
    stats = gr.summary_stats()
    assert stats["mean_ecd_um"] > 0.0
    assert np.isfinite(stats["astm_g"])

    br = analyze_boundaries(ds, csl_sigmas=(3, 5, 7, 9, 11, 27))
    bstats = br.summary_stats()
    assert np.sum(br.h_csl == 3) + np.sum(br.v_csl == 3) > 50, "Demo HEA dataset should contain Sigma-3 twins"
    assert bstats is not None

    kam = compute_kam(ds, kernel_size=3, max_angle_deg=5.0)
    gnd = compute_gnd(ds, kam_deg=kam)
    assert np.nanmean(kam) > 0.0
    assert np.nanmean(gnd) > 1e12

    rex = compute_recrystallization(ds, gr)
    assert sum(rex.fractions.values()) == pytest.approx(1.0, abs=1e-6)

    sch = compute_schmid_factor(ds, loading_dir=(1.0, 0.0, 0.0), slip_family="FCC {111}<110>")
    valid = sch.schmid_map[ds.indexed_mask]
    assert np.all((valid >= 0.0) & (valid <= 0.5 + 1e-6))
