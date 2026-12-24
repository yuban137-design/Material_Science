"""High-performance parser and writer for Oxford Instruments / AZtec .ctf EBSD files."""

from __future__ import annotations

from pathlib import Path
import re
import numpy as np

from .dataset import DEFAULT_PHASE_COLORS, EBSDDataset, PhaseInfo


def _parse_float(val: str, default: float = 0.0) -> float:
    s = val.strip().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return default


def _parse_int(val: str, default: int = 0) -> int:
    s = val.strip()
    try:
        return int(float(s.replace(",", ".")))
    except ValueError:
        return default


def _split_triple_field(field: str) -> list[str]:
    """Split a 3-value lattice/angle header field without breaking European comma decimals.

    Examples:
        '3.590;3.590;3.590' -> ['3.590', '3.590', '3.590']
        '3,590;3,590;3,590' -> ['3,590', '3,590', '3,590']
        '3.590,3.590,3.590' -> ['3.590', '3.590', '3.590']
    """
    s = field.strip()
    if not s:
        return []
    if ";" in s:
        return [p.strip() for p in s.split(";") if p.strip()]
    if "," in s:
        return [p.strip() for p in s.split(",") if p.strip()]
    return s.split()


def _parse_phase_line(line: str, phase_id: int) -> PhaseInfo:
    """Parse a single phase definition line in a .ctf header.

    Typical format:
        3.590;3.590;3.590\t90.000;90.000;90.000\tFe-FCC\t11\t225\t\t\tComment
    """
    parts = [p.strip() for p in line.split("\t")]
    if len(parts) < 3:
        parts = re.split(r"\s{2,}|\t", line.strip())

    # Lattice lengths a;b;c
    abc = _split_triple_field(parts[0]) if len(parts) > 0 else []
    a = _parse_float(abc[0], 3.60) if len(abc) > 0 else 3.60
    b = _parse_float(abc[1], a) if len(abc) > 1 else a
    c = _parse_float(abc[2], a) if len(abc) > 2 else a

    # Lattice angles alpha;beta;gamma
    ang = _split_triple_field(parts[1]) if len(parts) > 1 else []
    alpha = _parse_float(ang[0], 90.0) if len(ang) > 0 else 90.0
    beta = _parse_float(ang[1], 90.0) if len(ang) > 1 else 90.0
    gamma = _parse_float(ang[2], 90.0) if len(ang) > 2 else 90.0

    name = parts[2] if len(parts) > 2 and parts[2] else f"Phase {phase_id}"
    laue = _parse_int(parts[3], 11) if len(parts) > 3 else 11
    if laue < 1 or laue > 11:
        laue = 11
    space_group = _parse_int(parts[4], 0) if len(parts) > 4 else 0
    comment = " ".join(p for p in parts[5:] if p).strip() if len(parts) > 5 else ""

    color = DEFAULT_PHASE_COLORS[(phase_id - 1) % len(DEFAULT_PHASE_COLORS)]
    return PhaseInfo(
        phase_id=phase_id,
        name=name,
        a=a,
        b=b,
        c=c,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        laue_group=laue,
        space_group=space_group,
        comment=comment,
        color=color,
    )


def read_ctf(file_path: str | Path) -> EBSDDataset:
    """Read an AZtec / HKL Channel 5 .ctf file into an EBSDDataset.

    Handles:
    - Tab-separated or whitespace-separated data columns
    - European comma decimal separators (auto-detected)
    - Multi-phase headers (Laue groups 1..11)
    - Standard 11 columns (Phase, X, Y, Bands, Error, Euler1, Euler2, Euler3, MAD, BC, BS)
      as well as files with extra trailing columns or missing optional columns.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CTF file not found: {path}")

    # Decode with utf-8-sig first, fallback to latin-1 (common in Windows AZtec exports)
    raw_bytes = path.read_bytes()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")

    lines = text.splitlines()
    if not lines:
        raise ValueError("Empty .ctf file")

    header_lines: list[str] = []
    project = path.stem
    author = ""
    job_mode = "Grid"
    nx = 0
    ny = 0
    x_step = 1.0
    y_step = 1.0
    acq_e = [0.0, 0.0, 0.0]
    extra_header: dict[str, object] = {}
    phases: dict[int, PhaseInfo] = {}

    data_start_idx = -1
    col_names: list[str] = []
    i = 0
    n_lines = len(lines)

    while i < n_lines:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # Detect column header line
        tokens = stripped.split()
        if tokens and tokens[0].lower() == "phase" and any("euler" in t.lower() for t in tokens):
            col_names = tokens
            data_start_idx = i + 1
            break

        header_lines.append(line)
        key = tokens[0].lower()
        rest = stripped[len(tokens[0]):].strip()

        if key == "prj":
            project = rest or project
        elif key == "author":
            author = rest
        elif key == "jobmode":
            job_mode = rest or "Grid"
        elif key == "xcells":
            nx = _parse_int(rest, 0)
        elif key == "ycells":
            ny = _parse_int(rest, 0)
        elif key == "xstep":
            x_step = _parse_float(rest, 1.0)
        elif key == "ystep":
            y_step = _parse_float(rest, 1.0)
        elif key == "acqe1":
            acq_e[0] = _parse_float(rest, 0.0)
        elif key == "acqe2":
            acq_e[1] = _parse_float(rest, 0.0)
        elif key == "acqe3":
            acq_e[2] = _parse_float(rest, 0.0)
        elif key == "phases":
            n_phases = _parse_int(rest, 0)
            for p_idx in range(1, n_phases + 1):
                i += 1
                if i < n_lines:
                    header_lines.append(lines[i])
                    phases[p_idx] = _parse_phase_line(lines[i], p_idx)
        elif "euler angles refer to" in stripped.lower():
            # Parse optional key-value pairs like Mag 500 Coverage 100 KV 20 TiltAngle 70
            tab_parts = [p.strip() for p in line.split("\t") if p.strip()]
            extra_header["coordinate_note"] = tab_parts[0]
            for k_idx in range(1, len(tab_parts) - 1, 2):
                extra_header[tab_parts[k_idx]] = tab_parts[k_idx + 1]
        i += 1

    if data_start_idx < 0:
        raise ValueError("Invalid .ctf file: missing data column header line ('Phase X Y ... Euler1 ...')")

    # Build column index map
    col_map = {name.lower(): idx for idx, name in enumerate(col_names)}
    n_cols = len(col_names)

    # Fast vectorized numeric parsing of the body
    body_text = "\n".join(lines[data_start_idx:])
    if not body_text.strip():
        raise ValueError("CTF file contains no measurement rows")

    # Handle European decimal commas if present in numeric body
    # Check a sample of the first 2000 chars for comma decimals like "1,234"
    sample = body_text[:4000]
    if "," in sample and re.search(r"\d,\d", sample):
        body_text = body_text.replace(",", ".")

    # Parse flat float array with numpy.fromstring (very fast even for 1M+ rows)
    flat = np.fromstring(body_text, dtype=np.float64, sep=" ")
    n_rows = flat.size // n_cols
    if n_rows == 0:
        raise ValueError("Could not parse numeric data rows from .ctf file")

    if flat.size != n_rows * n_cols:
        # Fallback line-by-line parser if some lines had trailing comments or irregular cols
        rows_list = []
        for raw_line in lines[data_start_idx:]:
            s = raw_line.strip()
            if not s:
                continue
            parts = s.replace(",", ".").split()
            if len(parts) >= n_cols:
                try:
                    rows_list.append([float(parts[j]) for j in range(n_cols)])
                except ValueError:
                    continue
        if not rows_list:
            raise ValueError("Failed to parse rows from .ctf file")
        data = np.asarray(rows_list, dtype=np.float64)
        n_rows = data.shape[0]
    else:
        data = flat.reshape(n_rows, n_cols)

    def get_col(name: str, default_val: float = 0.0) -> np.ndarray:
        idx = col_map.get(name.lower())
        if idx is None:
            return np.full(n_rows, default_val, dtype=np.float64)
        return data[:, idx]

    phase_1d = np.rint(get_col("phase", 0.0)).astype(np.int16)
    x_1d = get_col("x", 0.0)
    y_1d = get_col("y", 0.0)
    bands_1d = np.rint(get_col("bands", 0.0)).astype(np.int16)
    error_1d = np.rint(get_col("error", 0.0)).astype(np.int16)
    e1_1d = get_col("euler1", 0.0).astype(np.float32)
    e2_1d = get_col("euler2", 0.0).astype(np.float32)
    e3_1d = get_col("euler3", 0.0).astype(np.float32)
    mad_1d = get_col("mad", 0.0).astype(np.float32)
    bc_1d = get_col("bc", 0.0).astype(np.float32)
    bs_1d = get_col("bs", 0.0).astype(np.float32)

    # Infer grid dimensions if missing from header
    if nx <= 0 or ny <= 0:
        ux = np.unique(np.round(x_1d, 4))
        uy = np.unique(np.round(y_1d, 4))
        nx = max(1, len(ux))
        ny = max(1, len(uy))
        if len(ux) > 1 and x_step <= 0:
            x_step = float(np.median(np.diff(ux)))
        if len(uy) > 1 and y_step <= 0:
            y_step = float(np.median(np.diff(uy)))

    if x_step <= 0:
        x_step = 1.0
    if y_step <= 0:
        y_step = x_step

    # Ensure every observed phase id > 0 has a PhaseInfo entry
    for pid in np.unique(phase_1d):
        pid_int = int(pid)
        if pid_int > 0 and pid_int not in phases:
            phases[pid_int] = PhaseInfo(
                phase_id=pid_int,
                name=f"Phase {pid_int}",
                color=DEFAULT_PHASE_COLORS[(pid_int - 1) % len(DEFAULT_PHASE_COLORS)],
            )

    # Reshape into (ny, nx)
    if n_rows == nx * ny:
        # Check if standard row-major order (Y constant across first nx pixels)
        is_row_major = (nx == 1) or (np.allclose(y_1d[:nx], y_1d[0], atol=max(1e-3, y_step * 0.25)))
        if is_row_major:
            shape = (ny, nx)
            phase_2d = phase_1d.reshape(shape)
            e1_2d = e1_1d.reshape(shape)
            e2_2d = e2_1d.reshape(shape)
            e3_2d = e3_1d.reshape(shape)
            bc_2d = bc_1d.reshape(shape)
            bs_2d = bs_1d.reshape(shape)
            mad_2d = mad_1d.reshape(shape)
            bands_2d = bands_1d.reshape(shape)
            error_2d = error_1d.reshape(shape)
        else:
            # Column-major or arbitrary coordinate order: scatter into grid
            ix = np.clip(np.rint((x_1d - x_1d.min()) / x_step).astype(int), 0, nx - 1)
            iy = np.clip(np.rint((y_1d - y_1d.min()) / y_step).astype(int), 0, ny - 1)
            shape = (ny, nx)
            phase_2d = np.zeros(shape, dtype=np.int16)
            e1_2d = np.zeros(shape, dtype=np.float32)
            e2_2d = np.zeros(shape, dtype=np.float32)
            e3_2d = np.zeros(shape, dtype=np.float32)
            bc_2d = np.zeros(shape, dtype=np.float32)
            bs_2d = np.zeros(shape, dtype=np.float32)
            mad_2d = np.zeros(shape, dtype=np.float32)
            bands_2d = np.zeros(shape, dtype=np.int16)
            error_2d = np.zeros(shape, dtype=np.int16)

            phase_2d[iy, ix] = phase_1d
            e1_2d[iy, ix] = e1_1d
            e2_2d[iy, ix] = e2_1d
            e3_2d[iy, ix] = e3_1d
            bc_2d[iy, ix] = bc_1d
            bs_2d[iy, ix] = bs_1d
            mad_2d[iy, ix] = mad_1d
            bands_2d[iy, ix] = bands_1d
            error_2d[iy, ix] = error_1d
    else:
        # Partial or slightly mismatched scan: scatter onto (ny, nx) grid
        ix = np.clip(np.rint((x_1d - x_1d.min()) / x_step).astype(int), 0, nx - 1)
        iy = np.clip(np.rint((y_1d - y_1d.min()) / y_step).astype(int), 0, ny - 1)
        shape = (ny, nx)
        phase_2d = np.zeros(shape, dtype=np.int16)
        e1_2d = np.zeros(shape, dtype=np.float32)
        e2_2d = np.zeros(shape, dtype=np.float32)
        e3_2d = np.zeros(shape, dtype=np.float32)
        bc_2d = np.zeros(shape, dtype=np.float32)
        bs_2d = np.zeros(shape, dtype=np.float32)
        mad_2d = np.zeros(shape, dtype=np.float32)
        bands_2d = np.zeros(shape, dtype=np.int16)
        error_2d = np.zeros(shape, dtype=np.int16)

        phase_2d[iy, ix] = phase_1d
        e1_2d[iy, ix] = e1_1d
        e2_2d[iy, ix] = e2_1d
        e3_2d[iy, ix] = e3_1d
        bc_2d[iy, ix] = bc_1d
        bs_2d[iy, ix] = bs_1d
        mad_2d[iy, ix] = mad_1d
        bands_2d[iy, ix] = bands_1d
        error_2d[iy, ix] = error_1d

    return EBSDDataset(
        nx=nx,
        ny=ny,
        x_step=x_step,
        y_step=y_step,
        phases=phases,
        phase=phase_2d,
        euler1=e1_2d,
        euler2=e2_2d,
        euler3=e3_2d,
        bc=bc_2d,
        bs=bs_2d,
        mad=mad_2d,
        bands=bands_2d,
        error=error_2d,
        file_path=str(path),
        project=project,
        author=author,
        job_mode=job_mode,
        acq_euler=(acq_e[0], acq_e[1], acq_e[2]),
        extra_header=extra_header,
        raw_header_lines=header_lines,
        history=[f"Loaded {path.name} ({nx}×{ny}, step={x_step:.3g} µm)"],
    )


def write_ctf(dataset: EBSDDataset, file_path: str | Path) -> Path:
    """Export an EBSDDataset to standard Oxford Instruments / AZtec .ctf format."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    sorted_pids = sorted(dataset.phases.keys())
    header = [
        "Channel Text File",
        f"Prj\t{dataset.project}",
        f"Author\t{dataset.author or 'OpenCrystal'}",
        f"JobMode\t{dataset.job_mode}",
        f"XCells\t{dataset.nx}",
        f"YCells\t{dataset.ny}",
        f"XStep\t{dataset.x_step:.4f}",
        f"YStep\t{dataset.y_step:.4f}",
        f"AcqE1\t{dataset.acq_euler[0]:.4f}",
        f"AcqE2\t{dataset.acq_euler[1]:.4f}",
        f"AcqE3\t{dataset.acq_euler[2]:.4f}",
        "Euler angles refer to Sample Coordinate system (CS0)!\tMag\t1000\tCoverage\t100\tDevice\t0\tKV\t20.0\tTiltAngle\t70.0\tTiltAxis\t0",
        f"Phases\t{len(sorted_pids)}",
    ]

    for pid in sorted_pids:
        p = dataset.phases[pid]
        header.append(
            f"{p.a:.4f};{p.b:.4f};{p.c:.4f}\t"
            f"{p.alpha:.3f};{p.beta:.3f};{p.gamma:.3f}\t"
            f"{p.name}\t{p.laue_group}\t{p.space_group}\t\t\t{p.comment}"
        )

    header.append("Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS")

    # Build grid coordinate arrays
    yy, xx = np.indices((dataset.ny, dataset.nx), dtype=np.float64)
    x_coord = (xx * dataset.x_step).ravel()
    y_coord = (yy * dataset.y_step).ravel()

    phase_f = dataset.phase.ravel()
    bands_f = dataset.bands.ravel()
    error_f = dataset.error.ravel()
    e1_f = dataset.euler1.ravel()
    e2_f = dataset.euler2.ravel()
    e3_f = dataset.euler3.ravel()
    mad_f = dataset.mad.ravel()
    bc_f = dataset.bc.ravel()
    bs_f = dataset.bs.ravel()

    # Format body fast via numpy.savetxt to a buffer
    table = np.column_stack(
        [phase_f, x_coord, y_coord, bands_f, error_f, e1_f, e2_f, e3_f, mad_f, bc_f, bs_f]
    )
    fmt = "%d\t%.4f\t%.4f\t%d\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.1f\t%.1f"

    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(header) + "\n")
        np.savetxt(fh, table, fmt=fmt)

    return path
