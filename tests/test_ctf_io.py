"""Unit tests for OpenCrystal CTF I/O and EBSDDataset."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from opencrystal.core.dataset import EBSDDataset, PhaseInfo
from opencrystal.core.ctf_io import read_ctf, write_ctf


def _make_sample_dataset(nx: int = 8, ny: int = 6) -> EBSDDataset:
    rng = np.random.default_rng(12345)
    phases = {
        1: PhaseInfo(
            phase_id=1,
            name="Fe-FCC",
            a=3.59,
            b=3.59,
            c=3.59,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            laue_group=11,
            space_group=225,
            comment="Austenite",
        ),
        2: PhaseInfo(
            phase_id=2,
            name="Fe-BCC",
            a=2.87,
            b=2.87,
            c=2.87,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            laue_group=11,
            space_group=229,
            comment="Ferrite",
        ),
        3: PhaseInfo(
            phase_id=3,
            name="Ti-HCP",
            a=2.95,
            b=2.95,
            c=4.68,
            alpha=90.0,
            beta=90.0,
            gamma=120.0,
            laue_group=9,
            space_group=194,
            comment="Alpha-Ti",
        ),
    }

    phase = rng.choice([0, 1, 2, 3], size=(ny, nx), p=[0.15, 0.40, 0.30, 0.15]).astype(np.int16)
    # Guarantee all phases and zero solutions appear
    phase[0, 0] = 0
    phase[0, 1] = 1
    phase[0, 2] = 2
    phase[0, 3] = 3

    euler1 = np.round(rng.uniform(0.0, 360.0, size=(ny, nx)), 3).astype(np.float32)
    euler2 = np.round(rng.uniform(0.0, 180.0, size=(ny, nx)), 3).astype(np.float32)
    euler3 = np.round(rng.uniform(0.0, 360.0, size=(ny, nx)), 3).astype(np.float32)
    bc = np.round(rng.uniform(40.0, 240.0, size=(ny, nx)), 1).astype(np.float32)
    bs = np.round(rng.uniform(20.0, 200.0, size=(ny, nx)), 1).astype(np.float32)
    mad = np.round(rng.uniform(0.15, 1.45, size=(ny, nx)), 3).astype(np.float32)
    bands = rng.integers(6, 13, size=(ny, nx), dtype=np.int16)
    error = np.where(phase == 0, 3, 0).astype(np.int16)

    # Zero out orientation on unindexed pixels
    unindexed = phase == 0
    euler1[unindexed] = 0.0
    euler2[unindexed] = 0.0
    euler3[unindexed] = 0.0
    mad[unindexed] = 0.0
    bands[unindexed] = 0

    return EBSDDataset(
        nx=nx,
        ny=ny,
        x_step=0.45,
        y_step=0.55,
        phases=phases,
        phase=phase,
        euler1=euler1,
        euler2=euler2,
        euler3=euler3,
        bc=bc,
        bs=bs,
        mad=mad,
        bands=bands,
        error=error,
        project="MultiPhaseTest",
        author="Verifier",
        job_mode="Grid",
        acq_euler=(1.25, 2.5, 3.75),
    )


def test_roundtrip_multiphase_and_zero_solutions(tmp_path: Path):
    ds = _make_sample_dataset(nx=10, ny=7)
    out = tmp_path / "roundtrip.ctf"
    written = write_ctf(ds, out)
    assert written == out
    assert out.exists()

    loaded = read_ctf(out)

    assert loaded.nx == ds.nx
    assert loaded.ny == ds.ny
    assert loaded.shape == (ds.ny, ds.nx)
    assert loaded.n_pixels == ds.nx * ds.ny
    assert loaded.x_step == pytest.approx(ds.x_step, abs=1e-4)
    assert loaded.y_step == pytest.approx(ds.y_step, abs=1e-4)
    assert loaded.project == "MultiPhaseTest"
    assert loaded.author == "Verifier"
    assert loaded.job_mode == "Grid"
    assert loaded.acq_euler == pytest.approx(ds.acq_euler, abs=1e-4)

    # Phases check
    assert sorted(loaded.phases.keys()) == [1, 2, 3]
    for pid, orig_p in ds.phases.items():
        lp = loaded.phases[pid]
        assert lp.name == orig_p.name
        assert lp.a == pytest.approx(orig_p.a, abs=1e-4)
        assert lp.b == pytest.approx(orig_p.b, abs=1e-4)
        assert lp.c == pytest.approx(orig_p.c, abs=1e-4)
        assert lp.alpha == pytest.approx(orig_p.alpha, abs=1e-3)
        assert lp.beta == pytest.approx(orig_p.beta, abs=1e-3)
        assert lp.gamma == pytest.approx(orig_p.gamma, abs=1e-3)
        assert lp.laue_group == orig_p.laue_group
        assert lp.space_group == orig_p.space_group
        assert lp.comment == orig_p.comment

    # Array fidelity
    np.testing.assert_array_equal(loaded.phase, ds.phase)
    np.testing.assert_array_equal(loaded.bands, ds.bands)
    np.testing.assert_array_equal(loaded.error, ds.error)
    np.testing.assert_allclose(loaded.euler1, ds.euler1, atol=1e-4)
    np.testing.assert_allclose(loaded.euler2, ds.euler2, atol=1e-4)
    np.testing.assert_allclose(loaded.euler3, ds.euler3, atol=1e-4)
    np.testing.assert_allclose(loaded.bc, ds.bc, atol=1e-1)
    np.testing.assert_allclose(loaded.bs, ds.bs, atol=1e-1)
    np.testing.assert_allclose(loaded.mad, ds.mad, atol=1e-4)

    # Zero-solution and phase fraction metrics
    assert loaded.indexing_rate + loaded.zero_solution_fraction == pytest.approx(1.0)
    frac_all = loaded.phase_fractions(of_indexed=False)
    assert sum(frac_all.values()) == pytest.approx(1.0)
    assert frac_all[0] == pytest.approx(loaded.zero_solution_fraction)
    frac_idx = loaded.phase_fractions(of_indexed=True)
    assert 0 not in frac_idx
    assert sum(frac_idx.values()) == pytest.approx(1.0)


def test_dataset_properties_and_deep_copy():
    ds = _make_sample_dataset(nx=5, ny=4)
    assert ds.phases[1].crystal_system == "cubic"
    assert ds.phases[1].lattice_type_hint == "FCC"
    assert ds.phases[1].default_burgers_m == pytest.approx(3.59e-10 / np.sqrt(2.0))
    assert ds.phases[2].lattice_type_hint == "BCC"
    assert ds.phases[2].default_burgers_m == pytest.approx(2.87e-10 * np.sqrt(3.0) / 2.0)
    assert ds.phases[3].crystal_system == "hexagonal"
    assert ds.phases[3].lattice_type_hint == "HCP"
    assert ds.phases[3].default_burgers_m == pytest.approx(2.95e-10)

    # Regression check (#13/#15): CoCrFeMnNi-FCC (SG 225) must resolve to FCC, not BCC due to "CR"
    hea_phase = PhaseInfo(phase_id=1, name="CoCrFeMnNi-FCC", a=3.59, b=3.59, c=3.59, laue_group=11, space_group=225)
    assert hea_phase.lattice_type_hint == "FCC"
    assert hea_phase.default_burgers_m == pytest.approx(3.59e-10 / np.sqrt(2.0))
    crni_aus = PhaseInfo(phase_id=2, name="CrNi-Austenite", a=3.60, b=3.60, c=3.60, laue_group=11, space_group=0)
    assert crni_aus.lattice_type_hint == "FCC"
    bcc_w = PhaseInfo(phase_id=3, name="W", a=3.16, b=3.16, c=3.16, laue_group=11, space_group=0)
    assert bcc_w.lattice_type_hint == "BCC"

    cp = ds.copy()
    cp.phase[0, 1] = 0
    cp.euler1[0, 1] = 999.0
    cp.phases[1].name = "Mutated"
    assert ds.phase[0, 1] == 1
    assert ds.euler1[0, 1] != 999.0
    assert ds.phases[1].name == "Fe-FCC"


def test_comma_decimals_body_and_header(tmp_path: Path):
    ctf_text = (
        "Channel Text File\r\n"
        "Prj\tEuroScan\r\n"
        "Author\tHans\r\n"
        "JobMode\tGrid\r\n"
        "XCells\t2\r\n"
        "YCells\t2\r\n"
        "XStep\t0,5000\r\n"
        "YStep\t0,7500\r\n"
        "AcqE1\t1,5000\r\n"
        "AcqE2\t0,0000\r\n"
        "AcqE3\t2,2500\r\n"
        "Euler angles refer to Sample Coordinate system (CS0)!\tMag\t500\tKV\t20,0\r\n"
        "Phases\t1\r\n"
        "3.5900;3.5900;3.5900\t90.000;90.000;90.000\tFe-FCC\t11\t225\r\n"
        "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS\r\n"
        "1\t0,0000\t0,0000\t10\t0\t12,3456\t45,6789\t89,0123\t0,4321\t180,5\t110,2\r\n"
        "0\t0,5000\t0,0000\t0\t3\t0,0000\t0,0000\t0,0000\t0,0000\t42,0\t15,5\r\n"
        "1\t0,0000\t0,7500\t9\t0\t120,5000\t30,2500\t240,7500\t0,5500\t175,0\t98,0\r\n"
        "1\t0,5000\t0,7500\t11\t0\t359,9000\t179,5000\t0,1000\t0,3100\t192,3\t121,4\r\n"
    )
    p = tmp_path / "euro.ctf"
    p.write_bytes(ctf_text.encode("utf-8-sig"))

    ds = read_ctf(p)
    assert ds.nx == 2 and ds.ny == 2
    assert ds.x_step == pytest.approx(0.5)
    assert ds.y_step == pytest.approx(0.75)
    assert ds.acq_euler == pytest.approx((1.5, 0.0, 2.25))
    assert ds.phase.tolist() == [[1, 0], [1, 1]]
    assert ds.euler1[0, 0] == pytest.approx(12.3456, abs=1e-4)
    assert ds.euler2[0, 0] == pytest.approx(45.6789, abs=1e-4)
    assert ds.euler3[0, 0] == pytest.approx(89.0123, abs=1e-4)
    assert ds.mad[0, 0] == pytest.approx(0.4321, abs=1e-4)
    assert ds.bc[0, 1] == pytest.approx(42.0, abs=1e-3)
    assert ds.euler1[1, 1] == pytest.approx(359.9, abs=1e-3)


def test_comma_decimals_in_phase_line(tmp_path: Path):
    """European AZtec exports may also use comma decimals in phase lattice lines."""
    ctf_text = (
        "Channel Text File\n"
        "XCells\t2\n"
        "YCells\t1\n"
        "XStep\t0,5\n"
        "YStep\t0,5\n"
        "Phases\t1\n"
        "3,5900;3,5900;3,5900\t90,000;90,000;90,000\tNi-FCC\t11\t225\n"
        "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS\n"
        "1\t0,0\t0,0\t10\t0\t10,5\t20,5\t30,5\t0,4\t150,0\t100,0\n"
        "1\t0,5\t0,0\t10\t0\t11,5\t21,5\t31,5\t0,5\t155,0\t105,0\n"
    )
    p = tmp_path / "euro_phase.ctf"
    p.write_text(ctf_text, encoding="utf-8")

    ds = read_ctf(p)
    assert ds.phases[1].a == pytest.approx(3.59, abs=1e-4)
    assert ds.phases[1].b == pytest.approx(3.59, abs=1e-4)
    assert ds.phases[1].c == pytest.approx(3.59, abs=1e-4)
    assert ds.phases[1].alpha == pytest.approx(90.0, abs=1e-3)
    assert ds.phases[1].beta == pytest.approx(90.0, abs=1e-3)
    assert ds.phases[1].gamma == pytest.approx(90.0, abs=1e-3)


def test_irregular_spacing_extra_cols_and_latin1(tmp_path: Path):
    ctf_text = (
        "Channel Text File\n"
        "Prj   Irregular_µm\n"
        "Author   Müller\n"
        "JobMode  Grid\n"
        "XCells   3\n"
        "YCells   2\n"
        "XStep    1.0\n"
        "YStep    1.0\n"
        "Phases   2\n"
        "3.59;3.59;3.59  90;90;90  FCC  11  225\n"
        "2.87;2.87;2.87  90;90;90  BCC  11  229\n"
        "Phase   X    Y   Bands  Error  Euler1   Euler2   Euler3   MAD   BC   BS   ExtraCol\n"
        "1   0.0   0.0   10   0   10.0   20.0   30.0   0.3   200   120   999\n"
        "2   1.0   0.0   9    0   40.0   50.0   60.0   0.4   190   110   888\n"
        "0   2.0   0.0   0    3    0.0    0.0    0.0   0.0    50    10   777\n"
        "  1\t0.0   1.0   11   0   70.0   80.0   90.0   0.2   210   130   666\n"
        "  2   1.0\t1.0   8    0  100.0  110.0  120.0   0.6   185   105   555\n"
        "  1   2.0   1.0  10    0  130.0  140.0  150.0   0.5   195   115   444\n"
    )
    p = tmp_path / "irregular_latin1.ctf"
    p.write_bytes(ctf_text.encode("latin-1"))

    ds = read_ctf(p)
    assert ds.nx == 3 and ds.ny == 2
    assert ds.author == "Müller"
    assert ds.phase.tolist() == [[1, 2, 0], [1, 2, 1]]
    assert ds.euler1[1, 2] == pytest.approx(130.0)
    assert ds.bc[0, 2] == pytest.approx(50.0)
    assert ds.phases[1].name == "FCC"
    assert ds.phases[2].name == "BCC"


def test_column_major_and_missing_optional_cols(tmp_path: Path):
    """Verify column-major ordering and missing BS/MAD columns still load properly."""
    ctf_text = (
        "Channel Text File\n"
        "XCells\t2\n"
        "YCells\t3\n"
        "XStep\t2.0\n"
        "YStep\t2.0\n"
        "Phases\t1\n"
        "3.6;3.6;3.6\t90;90;90\tCu\t11\t225\n"
        "Phase\tX\tY\tEuler1\tEuler2\tEuler3\tBC\n"
        "1\t0.0\t0.0\t10\t20\t30\t100\n"
        "1\t0.0\t2.0\t11\t21\t31\t110\n"
        "1\t0.0\t4.0\t12\t22\t32\t120\n"
        "1\t2.0\t0.0\t20\t30\t40\t200\n"
        "1\t2.0\t2.0\t21\t31\t41\t210\n"
        "0\t2.0\t4.0\t0\t0\t0\t50\n"
    )
    p = tmp_path / "col_major.ctf"
    p.write_text(ctf_text, encoding="utf-8")

    ds = read_ctf(p)
    assert ds.shape == (3, 2)
    assert ds.euler1.tolist() == [[10.0, 20.0], [11.0, 21.0], [12.0, 0.0]]
    assert ds.phase.tolist() == [[1, 1], [1, 1], [1, 0]]
    assert np.all(ds.bs == 0.0)
    assert np.all(ds.mad == 0.0)


def test_error_handling(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        read_ctf(tmp_path / "does_not_exist.ctf")

    empty = tmp_path / "empty.ctf"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        read_ctf(empty)

    no_hdr = tmp_path / "no_hdr.ctf"
    no_hdr.write_text("Channel Text File\nXCells\t2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_ctf(no_hdr)

    no_rows = tmp_path / "no_rows.ctf"
    no_rows.write_text(
        "Channel Text File\nPhase\tX\tY\tEuler1\tEuler2\tEuler3\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        read_ctf(no_rows)
