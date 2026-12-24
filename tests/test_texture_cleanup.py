"""Scientific unit tests for texture analysis (Mackenzie, PF, IPF, ODF, Line Profile, 3D Unit Cell) and cleanup."""

from __future__ import annotations

import numpy as np
import pytest

from opencrystal.core.cleanup import (
    crop_roi,
    extrapolate_zero_solutions,
    filter_by_mad,
    remove_wild_spikes,
    rotate_orientations,
)
from opencrystal.core.crystallography import (
    disorientation_angle,
    euler_to_quat,
    euler_to_rotmat,
    quat_to_euler,
    rotmat_to_euler,
)
from opencrystal.core.dataset import EBSDDataset, PhaseInfo
from opencrystal.core.texture import (
    compute_inverse_pole_figure,
    compute_line_profile,
    compute_misorientation_distribution,
    compute_odf_sections,
    compute_pole_figure,
    get_unit_cell_geometry,
    mackenzie_cubic_pdf,
)


def _axis_angle_rotmat(axis: tuple[float, float, float], angle_deg: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u /= np.linalg.norm(u)
    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)
    ux, uy, uz = u
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]])
    return c * np.eye(3) + s * K + (1.0 - c) * np.outer(u, u)


def _make_dataset(
    eulers: np.ndarray,
    phase: np.ndarray | None = None,
    bc: np.ndarray | None = None,
    mad: np.ndarray | None = None,
    x_step: float = 0.5,
    y_step: float = 0.5,
    laue_group: int = 11,
) -> EBSDDataset:
    ny, nx, _ = eulers.shape
    if phase is None:
        phase = np.ones((ny, nx), dtype=np.int16)
    if bc is None:
        bc = np.full((ny, nx), 200.0, dtype=np.float32)
    if mad is None:
        mad = np.full((ny, nx), 0.4, dtype=np.float32)
    return EBSDDataset(
        nx=nx,
        ny=ny,
        x_step=x_step,
        y_step=y_step,
        phases={1: PhaseInfo(phase_id=1, name="Fe-FCC", a=3.59, b=3.59, c=3.59, laue_group=laue_group, space_group=225)},
        phase=phase.astype(np.int16),
        euler1=eulers[..., 0].astype(np.float32),
        euler2=eulers[..., 1].astype(np.float32),
        euler3=eulers[..., 2].astype(np.float32),
        bc=bc.astype(np.float32),
        bs=np.full((ny, nx), 120.0, dtype=np.float32),
        mad=mad.astype(np.float32),
        bands=np.full((ny, nx), 10, dtype=np.int16),
        error=np.zeros((ny, nx), dtype=np.int16),
    )


def _make_uniform_random_dataset(nx: int = 60, ny: int = 60, seed: int = 123) -> EBSDDataset:
    """Create a dataset with truly Haar-uniform random SO(3) orientations."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(ny, nx, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    eulers = quat_to_euler(q)
    return _make_dataset(eulers)


def test_mackenzie_cubic_pdf_integral_and_peak():
    angles = np.linspace(0.0, 62.8, 6281)
    pdf = mackenzie_cubic_pdf(angles)

    assert np.all(pdf >= 0.0)
    assert pdf[0] == pytest.approx(0.0, abs=1e-6)
    assert float(mackenzie_cubic_pdf(np.array([65.0]))[0]) == pytest.approx(0.0, abs=1e-8)

    integral = np.trapezoid(pdf, angles)
    assert integral == pytest.approx(1.0, abs=2e-3)

    # Exact analytical Mackenzie (1958) peak at 45 deg: (2/15)*(1 - cos(45 deg)) = 0.03905243 / deg
    peak_angle = angles[int(np.argmax(pdf))]
    peak_val = float(np.max(pdf))
    assert peak_angle == pytest.approx(45.0, abs=0.1)
    assert peak_val == pytest.approx((2.0 / 15.0) * (1.0 - np.cos(np.deg2rad(45.0))), abs=1e-6)

    # Theoretical mean angle of Mackenzie distribution is ~40.74 deg
    mean_angle = np.trapezoid(angles * pdf, angles)
    assert 40.0 <= mean_angle <= 41.5


def test_misorientation_distribution_random_texture():
    ds = _make_uniform_random_dataset(nx=50, ny=50, seed=42)
    md = compute_misorientation_distribution(ds, bins=32, n_uncorrelated=10000, seed=42)
    for k in (
        "bin_edges",
        "bin_centers",
        "correlated_density",
        "uncorrelated_density",
        "mackenzie_pdf",
        "correlated_mean",
        "uncorrelated_mean",
        "n_pairs",
        "max_angle",
        "laue_group",
    ):
        assert k in md

    assert 38.5 <= md["correlated_mean"] <= 43.0
    assert 39.0 <= md["uncorrelated_mean"] <= 42.5
    bin_w = np.diff(md["bin_edges"])
    assert np.sum(md["correlated_density"] * bin_w) == pytest.approx(1.0, abs=0.05)
    assert np.sum(md["uncorrelated_density"] * bin_w) == pytest.approx(1.0, abs=0.05)


def test_uniform_random_pf_ipf_odf_mud_near_unity():
    ds = _make_uniform_random_dataset(nx=64, ny=64, seed=777)

    # Pole figure {100} and {111} in both equal_area and stereographic projections
    for proj in ("equal_area", "stereographic"):
        pf = compute_pole_figure(
            ds, hkl=(1, 0, 0), projection=proj, grid_res=60, half_width_deg=10.0, max_points=4096, seed=7
        )
        mud = pf["mud_grid"]
        valid = mud[np.isfinite(mud)]
        assert valid.size > 500
        assert np.any(np.isnan(mud))  # outside unit circle must be NaN
        # For equal_area, unweighted mean over valid disk pixels equals hemisphere area-weighted mean ~ 1.0
        if proj == "equal_area":
            assert 0.88 <= float(np.mean(valid)) <= 1.12
        else:
            assert 0.80 <= float(np.mean(valid)) <= 1.20
        assert pf["max_mud"] < 1.65
        assert pf["min_mud"] > 0.50

    # Inverse pole figure Z
    ipf = compute_inverse_pole_figure(ds, ref_dir="Z", grid_res=60, half_width_deg=10.0, max_points=4096, seed=7)
    imud = ipf["mud_grid"]
    ivalid = imud[np.isfinite(imud)]
    assert ivalid.size > 100
    assert np.any(np.isnan(imud))
    assert 0.80 <= float(np.mean(ivalid)) <= 1.20
    assert ipf["max_mud"] < 1.85
    assert len(ipf["vertices"]) == 3

    # ODF sections
    odf = compute_odf_sections(
        ds, phi2_sections=(0.0, 45.0, 65.0), step_deg=5.0, half_width_deg=10.0, max_points=3000, seed=7
    )
    assert set(odf["sections"].keys()) == {0.0, 45.0, 65.0}
    phi_rad = np.deg2rad(odf["Phi_deg"])
    # Weight by sin(Phi) for proper Haar measure average on Euler space
    w = np.sin(phi_rad)[:, None]
    w_means = []
    for sec in odf["sections"].values():
        assert np.all(np.isfinite(sec))
        assert np.all(sec >= 0.0)
        w_means.append(float(np.sum(sec * w) / (np.sum(w) * sec.shape[1])))
    assert 0.80 <= float(np.mean(w_means)) <= 1.25
    assert odf["max_mud"] < 2.2


def test_strong_cube_texture_peaks():
    rng = np.random.default_rng(5)
    ny, nx = 25, 25
    # Cube (0, 0, 0) + tiny jitter
    eulers = np.zeros((ny, nx, 3), dtype=np.float64)
    eulers[..., 0] = rng.normal(0.0, 2.0, size=(ny, nx)) % 360.0
    eulers[..., 1] = np.abs(rng.normal(0.0, 2.0, size=(ny, nx)))
    eulers[..., 2] = rng.normal(0.0, 2.0, size=(ny, nx)) % 360.0
    ds = _make_dataset(eulers)

    pf = compute_pole_figure(ds, hkl=(1, 0, 0), grid_res=50, half_width_deg=8.0)
    assert pf["max_mud"] > 6.0

    ipf = compute_inverse_pole_figure(ds, ref_dir="Z", grid_res=50, half_width_deg=8.0)
    assert ipf["max_mud"] > 6.0

    odf = compute_odf_sections(ds, phi2_sections=(0.0, 45.0), step_deg=5.0, half_width_deg=8.0)
    assert odf["max_mud"] > 5.0


def test_line_profile_spikes_at_twin_boundary():
    ny, nx = 10, 30
    R_base = euler_to_rotmat(np.array([15.0, 35.0, 55.0]))
    R_twin = _axis_angle_rotmat((1.0, 1.0, 1.0), 60.0) @ R_base
    eulers = np.zeros((ny, nx, 3), dtype=np.float64)
    eulers[:, :15] = rotmat_to_euler(R_base)
    eulers[:, 15:] = rotmat_to_euler(R_twin)
    bc = np.full((ny, nx), 210.0, dtype=np.float32)
    bc[:, 14:16] = 95.0

    ds = _make_dataset(eulers, bc=bc, x_step=0.5, y_step=0.5)
    prof = compute_line_profile(ds, start_xy=(2.0, 5.0), end_xy=(27.0, 5.0))

    dist = prof["distance_um"]
    p2p = prof["p2p_deg"]
    p2o = prof["p2o_deg"]

    assert dist[0] == pytest.approx(0.0, abs=1e-6)
    assert dist[-1] == pytest.approx(25.0 * 0.5, abs=0.5)
    assert np.all(np.diff(dist) >= 0.0)

    # Peak P2P must spike to ~60 deg at the twin boundary
    assert float(np.nanmax(p2p)) == pytest.approx(60.0, abs=1.0)
    # Interior regions away from boundary must have P2P ~ 0
    assert float(np.nanmedian(p2p)) < 0.5
    # P2O starts near 0 and reaches ~60 deg across the boundary
    assert float(p2o[0]) == pytest.approx(0.0, abs=1e-3)
    assert float(p2o[-1]) == pytest.approx(60.0, abs=1.0)


def test_unit_cell_geometry_cubic_and_hcp():
    g_cub = get_unit_cell_geometry((0.0, 0.0, 0.0), crystal_system="cubic")
    assert g_cub["vertices"].shape == (8, 3)
    assert len(g_cub["edges"]) == 12
    assert len(g_cub["faces"]) == 6
    np.testing.assert_allclose(g_cub["axes_vectors"], np.eye(3), atol=1e-6)

    # Rotated cubic preserves orthonormality of axes_vectors
    g_rot = get_unit_cell_geometry((37.0, 62.0, 141.0), crystal_system="cubic")
    axes = g_rot["axes_vectors"]
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-6)

    # Hexagonal prism has 12 vertices
    g_hex = get_unit_cell_geometry((20.0, 45.0, 10.0), crystal_system="hexagonal", lattice_abc=(2.95, 2.95, 4.68))
    assert g_hex["vertices"].shape == (12, 3)
    assert len(g_hex["edges"]) >= 18
    assert len(g_hex["faces"]) == 8


def test_cleanup_wild_spikes_zero_solutions_and_mad():
    ny, nx = 20, 20
    e_g1 = np.array([20.0, 30.0, 40.0])
    e_g2 = np.array([150.0, 65.0, 10.0])
    eulers = np.zeros((ny, nx, 3), dtype=np.float64)
    eulers[:, :10] = e_g1
    eulers[:, 10:] = e_g2
    bc = np.full((ny, nx), 200.0, dtype=np.float32)
    mad = np.full((ny, nx), 0.4, dtype=np.float32)
    phase = np.ones((ny, nx), dtype=np.int16)

    # Inject 6 isolated wild spikes inside grain interiors
    spike_coords = [(3, 3), (7, 5), (14, 4), (4, 15), (10, 14), (16, 16)]
    for r, c in spike_coords:
        eulers[r, c] = (300.0, 80.0, 110.0)
        bc[r, c] = 80.0

    # Inject isolated zero solutions inside grain interiors
    zero_coords = [(5, 5), (12, 6), (6, 14), (13, 15), (13, 16)]
    for r, c in zero_coords:
        phase[r, c] = 0
        eulers[r, c] = (0.0, 0.0, 0.0)
        bc[r, c] = 50.0

    ds = _make_dataset(eulers, phase=phase, bc=bc, mad=mad)
    orig_indexing = ds.indexing_rate

    # 1) Remove wild spikes (replace_with_neighbor=True)
    ds_ws, n_ws = remove_wild_spikes(ds, angle_tol_deg=10.0, min_matching_neighbors=1, replace_with_neighbor=True)
    assert n_ws == len(spike_coords)
    # Spikes replaced by surrounding grain orientations
    for r, c in spike_coords:
        expected = e_g1 if c < 10 else e_g2
        d = float(disorientation_angle(euler_to_quat(ds_ws.euler_array[r, c]), euler_to_quat(expected), 11))
        assert d < 1e-3
    # Non-spike interior pixels uncorrupted
    np.testing.assert_allclose(ds_ws.euler_array[2, 2], e_g1, atol=1e-4)
    np.testing.assert_allclose(ds_ws.euler_array[2, 17], e_g2, atol=1e-4)
    assert len(ds_ws.history) == len(ds.history) + 1

    # Also test replace_with_neighbor=False sets spikes to zero
    ds_ws_zero, n_ws0 = remove_wild_spikes(ds, replace_with_neighbor=False)
    assert n_ws0 == len(spike_coords)
    for r, c in spike_coords:
        assert ds_ws_zero.phase[r, c] == 0

    # 2) Extrapolate zero solutions raises indexing rate and recovers exact grain orientations
    ds_clean, n_filled = extrapolate_zero_solutions(ds_ws, levels=(8, 7, 6, 5))
    assert n_filled == len(zero_coords)
    assert ds_clean.indexing_rate > orig_indexing
    assert ds_clean.indexing_rate == pytest.approx(1.0)
    for r, c in zero_coords:
        expected = e_g1 if c < 10 else e_g2
        d = float(disorientation_angle(euler_to_quat(ds_clean.euler_array[r, c]), euler_to_quat(expected), 11))
        assert d < 1e-3

    # 3) MAD filter
    ds_mad_in = ds_clean.copy()
    ds_mad_in.mad[1, 1] = 2.5
    ds_mad_in.mad[2, 2] = 1.8
    ds_mad_in.mad[3, 3] = 1.2
    ds_mad_out, n_rem = filter_by_mad(ds_mad_in, max_mad=1.5)
    assert n_rem == 2
    assert ds_mad_out.phase[1, 1] == 0
    assert ds_mad_out.phase[2, 2] == 0
    assert ds_mad_out.phase[3, 3] == 1


def test_crop_roi_and_rotate_orientations():
    ny, nx = 16, 20
    rng = np.random.default_rng(11)
    q = rng.normal(size=(ny, nx, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    eulers = quat_to_euler(q)
    phase = np.ones((ny, nx), dtype=np.int16)
    phase[5, 6] = 0
    ds = _make_dataset(eulers, phase=phase, x_step=0.5, y_step=0.5)

    # ROI crop
    cropped = crop_roi(ds, x0=4, y0=3, x1=14, y1=11)
    assert cropped.nx == 10 and cropped.ny == 8
    np.testing.assert_array_equal(cropped.phase, ds.phase[3:11, 4:14])
    np.testing.assert_allclose(cropped.euler1, ds.euler1[3:11, 4:14])
    assert cropped.phase[2, 2] == 0  # (5-3, 6-4)
    assert len(cropped.history) == len(ds.history) + 1

    # Rotate orientations 4 x 90 deg around Z -> returns to original
    ds_r = ds
    for _ in range(4):
        ds_r = rotate_orientations(ds_r, axis="Z", angle_deg=90.0)
    assert ds_r.phase[5, 6] == 0
    mask = ds.indexed_mask
    d_ang = disorientation_angle(
        euler_to_quat(ds_r.euler_array[mask]), euler_to_quat(ds.euler_array[mask]), laue_group=11
    )
    assert np.max(d_ang) < 1e-3

    # Physical consistency check: g_new = g @ R_rot^T -> g_new @ (R_rot @ v_s) == g @ v_s
    angle = 35.0
    ds_rot_x = rotate_orientations(ds, axis="X", angle_deg=angle)
    g_old = euler_to_rotmat(ds.euler_array[0, 0])
    g_new = euler_to_rotmat(ds_rot_x.euler_array[0, 0])
    R_rot = _axis_angle_rotmat((1.0, 0.0, 0.0), angle)
    # Check both passive/active sign: either g_new = g_old @ R_rot^T or g_old @ R_rot
    err_t = np.max(np.abs(g_new - (g_old @ R_rot.T)))
    err_p = np.max(np.abs(g_new - (g_old @ R_rot)))
    assert min(err_t, err_p) < 1e-4, f"Rotation mismatch: err_t={err_t}, err_p={err_p}"
