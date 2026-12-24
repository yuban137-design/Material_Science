"""Core EBSD dataset structures and metadata containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import copy
import re
import numpy as np


LAUE_GROUP_NAMES: dict[int, str] = {
    1: "Triclinic (-1)",
    2: "Monoclinic (2/m)",
    3: "Orthorhombic (mmm)",
    4: "Tetragonal Low (4/m)",
    5: "Tetragonal High (4/mmm)",
    6: "Trigonal Low (-3)",
    7: "Trigonal High (-3m)",
    8: "Hexagonal Low (6/m)",
    9: "Hexagonal High (6/mmm)",
    10: "Cubic Low (m-3)",
    11: "Cubic High (m-3m)",
}

DEFAULT_PHASE_COLORS: list[tuple[int, int, int]] = [
    (66, 133, 244),   # Blue
    (234, 67, 53),    # Red
    (52, 168, 83),    # Green
    (251, 188, 5),    # Amber
    (171, 71, 188),   # Purple
    (0, 172, 193),    # Teal
    (255, 112, 67),   # Deep Orange
    (141, 110, 99),   # Brown
]


@dataclass
class PhaseInfo:
    """Metadata for a single crystallographic phase from a .ctf header."""

    phase_id: int  # 1-indexed (0 is reserved for zero solutions)
    name: str
    a: float = 3.60
    b: float = 3.60
    c: float = 3.60
    alpha: float = 90.0
    beta: float = 90.0
    gamma: float = 90.0
    laue_group: int = 11  # 11 = Cubic m-3m
    space_group: int = 225  # 225 = Fm-3m (FCC), 229 = Im-3m (BCC)
    comment: str = ""
    color: tuple[int, int, int] = (66, 133, 244)

    @property
    def crystal_system(self) -> str:
        if self.laue_group in (10, 11):
            return "cubic"
        if self.laue_group in (8, 9):
            return "hexagonal"
        if self.laue_group in (6, 7):
            return "trigonal"
        if self.laue_group in (4, 5):
            return "tetragonal"
        if self.laue_group == 3:
            return "orthorhombic"
        if self.laue_group == 2:
            return "monoclinic"
        return "triclinic"

    @property
    def lattice_type_hint(self) -> str:
        """Heuristic hint for FCC vs BCC vs HCP based on space group and name."""
        if self.crystal_system == "cubic":
            # 1. Authoritative crystallographic space group check first
            if self.space_group in (225, 227):
                return "FCC"
            if self.space_group in (229, 221, 217, 204):
                return "BCC"

            name_upper = self.name.upper()
            # 2. Explicit phase/structure keywords
            if any(k in name_upper for k in ("FE-FCC", "FCC", "AUSTENITE", "GAMMA-FE", "GAMMA", "HEA", "CONICR")):
                return "FCC"
            if any(k in name_upper for k in ("FE-BCC", "BCC", "FERRITE", "ALPHA-FE", "MARTENSITE")):
                return "BCC"

            # 3. Standalone element symbols with word-boundary checks (prevents 'CR' in 'CoCrFeMnNi')
            if re.search(r"(?<![A-Z])(W|MO|CR|V|NB|TA)(?![A-Z])", name_upper):
                return "BCC"
            if re.search(r"(?<![A-Z])(NI|CU|AL|AG|AU|PT|PD)(?![A-Z])", name_upper):
                return "FCC"
            return "FCC"
        if self.crystal_system == "hexagonal":
            return "HCP"
        return self.crystal_system.upper()

    @property
    def default_burgers_m(self) -> float:
        """Estimate Burgers vector magnitude (meters) from lattice parameter a (Angstrom)."""
        a_m = self.a * 1e-10
        hint = self.lattice_type_hint
        if hint == "FCC":
            return a_m / np.sqrt(2.0)
        if hint == "BCC":
            return a_m * np.sqrt(3.0) / 2.0
        if hint == "HCP":
            return a_m
        return a_m / np.sqrt(2.0)

    @property
    def laue_name(self) -> str:
        return LAUE_GROUP_NAMES.get(self.laue_group, f"Laue {self.laue_group}")


@dataclass
class EBSDDataset:
    """2D gridded EBSD scan dataset parsed from an AZtec .ctf file.

    All 2D map arrays have shape (ny, nx) where axis 0 is Y (rows, top-to-bottom)
    and axis 1 is X (columns, left-to-right).
    Euler angles are stored in degrees using the Bunge ZXZ convention (phi1, Phi, phi2).
    """

    nx: int
    ny: int
    x_step: float  # micrometers
    y_step: float  # micrometers
    phases: dict[int, PhaseInfo]

    # 2D gridded arrays of shape (ny, nx)
    phase: np.ndarray       # int16 (0 = zero solution, >=1 = phase id)
    euler1: np.ndarray      # float32 (degrees)
    euler2: np.ndarray      # float32 (degrees)
    euler3: np.ndarray      # float32 (degrees)
    bc: np.ndarray          # float32 (Band Contrast, 0..255)
    bs: np.ndarray          # float32 (Band Slope)
    mad: np.ndarray         # float32 (Mean Angular Deviation, degrees)
    bands: np.ndarray       # int16
    error: np.ndarray       # int16

    # File / acquisition metadata
    file_path: str = ""
    project: str = "OpenCrystal"
    author: str = ""
    job_mode: str = "Grid"
    acq_euler: tuple[float, float, float] = (0.0, 0.0, 0.0)
    extra_header: dict[str, Any] = field(default_factory=dict)
    raw_header_lines: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def n_pixels(self) -> int:
        return int(self.nx * self.ny)

    @property
    def width_um(self) -> float:
        return float(self.nx * self.x_step)

    @property
    def height_um(self) -> float:
        return float(self.ny * self.y_step)

    @property
    def indexed_mask(self) -> np.ndarray:
        return self.phase > 0

    @property
    def zero_solution_fraction(self) -> float:
        return float(np.mean(self.phase == 0))

    @property
    def indexing_rate(self) -> float:
        return float(np.mean(self.phase > 0))

    @property
    def euler_array(self) -> np.ndarray:
        """Return (ny, nx, 3) float32 array of Bunge Euler angles in degrees."""
        return np.stack([self.euler1, self.euler2, self.euler3], axis=-1)

    def phase_fractions(self, of_indexed: bool = False) -> dict[int, float]:
        """Return area fraction per phase_id (including 0 if of_indexed=False)."""
        total = int(np.sum(self.phase > 0)) if of_indexed else self.n_pixels
        if total == 0:
            return {pid: 0.0 for pid in self.phases}
        out: dict[int, float] = {}
        if not of_indexed:
            out[0] = float(np.sum(self.phase == 0)) / total
        for pid in sorted(self.phases.keys()):
            out[pid] = float(np.sum(self.phase == pid)) / total
        return out

    def dominant_phase_id(self) -> int:
        """Return the phase_id (>=1) with the most indexed pixels."""
        best_pid = 1
        best_count = -1
        for pid in sorted(self.phases.keys()):
            cnt = int(np.sum(self.phase == pid))
            if cnt > best_count:
                best_count = cnt
                best_pid = pid
        return best_pid

    def copy(self) -> "EBSDDataset":
        """Deep copy of dataset for undo stack or non-destructive transforms."""
        return EBSDDataset(
            nx=self.nx,
            ny=self.ny,
            x_step=self.x_step,
            y_step=self.y_step,
            phases=copy.deepcopy(self.phases),
            phase=self.phase.copy(),
            euler1=self.euler1.copy(),
            euler2=self.euler2.copy(),
            euler3=self.euler3.copy(),
            bc=self.bc.copy(),
            bs=self.bs.copy(),
            mad=self.mad.copy(),
            bands=self.bands.copy(),
            error=self.error.copy(),
            file_path=self.file_path,
            project=self.project,
            author=self.author,
            job_mode=self.job_mode,
            acq_euler=self.acq_euler,
            extra_header=copy.deepcopy(self.extra_header),
            raw_header_lines=list(self.raw_header_lines),
            history=list(self.history),
        )
