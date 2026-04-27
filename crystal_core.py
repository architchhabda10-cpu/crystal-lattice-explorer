from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
import math


AVOGADRO_NUMBER = 6.022e23
ANGSTROM_TO_CM = 1e-8
STRUCTURES = {
    "SC": {"atoms": 1, "coordination": 6, "packing": 52, "body": False, "faces": False},
    "BCC": {"atoms": 2, "coordination": 8, "packing": 68, "body": True, "faces": False},
    "FCC": {"atoms": 4, "coordination": 12, "packing": 74, "body": False, "faces": True},
}
PREDICTIONS = {
    "metallic": "FCC or BCC",
    "ionic": "FCC (NaCl-type)",
    "covalent": "Network structure (Diamond-like)",
}
WAVELENGTH_PRESETS = {
    "Cu K-alpha": 1.5406,
    "Mo K-alpha": 0.7093,
    "Co K-alpha": 1.7890,
    "Fe K-alpha": 1.9360,
    "Cr K-alpha": 2.2897,
}
CORNERS = [
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (1.0, 1.0, 0.0),
    (1.0, 0.0, 1.0),
    (0.0, 1.0, 1.0),
    (1.0, 1.0, 1.0),
]
FACE_CENTERS = [
    (0.5, 0.5, 0.0),
    (0.5, 0.5, 1.0),
    (0.5, 0.0, 0.5),
    (0.5, 1.0, 0.5),
    (0.0, 0.5, 0.5),
    (1.0, 0.5, 0.5),
]


@dataclass(frozen=True)
class AtomPoint:
    x: float
    y: float
    z: float
    category: str


@dataclass(frozen=True)
class PropertyResult:
    structure_type: str
    atoms_per_unit_cell: int
    coordination_number: int
    packing_efficiency_percent: int
    density_g_cm3: float


@dataclass(frozen=True)
class BraggResult:
    d_spacing_angstrom: float
    theta_deg: float | None
    two_theta_deg: float | None
    is_allowed_reflection: bool
    note: str


@dataclass(frozen=True)
class ReflectionPeak:
    label: str
    two_theta_deg: float
    relative_intensity: float
    d_spacing_angstrom: float


class CrystalLattice:
    @staticmethod
    def validate_structure(structure_type: str) -> str:
        structure = structure_type.strip().upper()
        if structure not in STRUCTURES:
            raise ValueError("Structure type must be SC, BCC, or FCC.")
        return structure

    @classmethod
    def generate_points(cls, structure_type: str, edge_length: float) -> list[AtomPoint]:
        structure = cls.validate_structure(structure_type)
        if edge_length <= 0:
            raise ValueError("Edge length must be a positive number.")
        data = STRUCTURES[structure]
        points = [AtomPoint(x * edge_length, y * edge_length, z * edge_length, "corner") for x, y, z in CORNERS]
        if data["body"]:
            points.append(AtomPoint(0.5 * edge_length, 0.5 * edge_length, 0.5 * edge_length, "body"))
        if data["faces"]:
            points.extend(AtomPoint(x * edge_length, y * edge_length, z * edge_length, "face") for x, y, z in FACE_CENTERS)
        return points

    @staticmethod
    def cube_edges(edge_length: float) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
        a = edge_length
        vertices = [
            (0.0, 0.0, 0.0),
            (a, 0.0, 0.0),
            (a, a, 0.0),
            (0.0, a, 0.0),
            (0.0, 0.0, a),
            (a, 0.0, a),
            (a, a, a),
            (0.0, a, a),
        ]
        return [(vertices[i], vertices[j]) for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))]


class PropertyCalculator:
    @staticmethod
    def calculate(structure_type: str, edge_length_angstrom: float, atomic_mass: float) -> PropertyResult:
        structure = CrystalLattice.validate_structure(structure_type)
        if edge_length_angstrom <= 0 or atomic_mass <= 0:
            raise ValueError("Edge length and atomic mass must be positive.")
        data = STRUCTURES[structure]
        density = (data["atoms"] * atomic_mass) / (AVOGADRO_NUMBER * (edge_length_angstrom * ANGSTROM_TO_CM) ** 3)
        return PropertyResult(structure, data["atoms"], data["coordination"], data["packing"], density)


class StructurePredictor:
    @staticmethod
    def predict(bonding_type: str) -> str:
        bonding = bonding_type.strip().lower()
        if bonding not in PREDICTIONS:
            raise ValueError("Bonding type must be metallic, ionic, or covalent.")
        return PREDICTIONS[bonding]

    @classmethod
    def compatibility_note(cls, bonding_type: str, structure_type: str) -> str:
        bonding = bonding_type.strip().lower()
        structure = CrystalLattice.validate_structure(structure_type)
        predicted = cls.predict(bonding)
        if bonding == "metallic" and structure in {"FCC", "BCC"}:
            return f"{structure} is consistent with metallic bonding."
        if bonding == "ionic" and structure == "FCC":
            return "FCC is consistent with common NaCl-type ionic packing."
        if bonding == "covalent":
            return "Covalent solids often prefer network structures, so the cubic model is only a comparison."
        return f"The selected {structure} structure is a comparison case; the bonding rule suggests {predicted}."


class DiffractionAnalyzer:
    @staticmethod
    def validate_hkl(h: int, k: int, l: int) -> tuple[int, int, int]:
        if min(h, k, l) < 0:
            raise ValueError("Miller indices must be non-negative integers.")
        if (h, k, l) == (0, 0, 0):
            raise ValueError("Miller indices cannot all be zero.")
        return h, k, l

    @staticmethod
    def format_hkl(h: int, k: int, l: int) -> str:
        return f"({h}{k}{l})"

    @classmethod
    def plane_spacing_cubic(cls, edge_length_angstrom: float, h: int, k: int, l: int) -> float:
        cls.validate_hkl(h, k, l)
        if edge_length_angstrom <= 0:
            raise ValueError("Edge length must be positive.")
        return edge_length_angstrom / math.sqrt(h * h + k * k + l * l)

    @staticmethod
    def selection_rule_text(structure_type: str) -> str:
        return {
            "SC": "All non-zero reflections are allowed.",
            "BCC": "Allowed only when h + k + l is even.",
            "FCC": "Allowed only when h, k, l are all odd or all even.",
        }[CrystalLattice.validate_structure(structure_type)]

    @classmethod
    def is_allowed_reflection(cls, structure_type: str, h: int, k: int, l: int) -> bool:
        structure = CrystalLattice.validate_structure(structure_type)
        cls.validate_hkl(h, k, l)
        if structure == "SC":
            return True
        if structure == "BCC":
            return (h + k + l) % 2 == 0
        return h % 2 == k % 2 == l % 2

    @classmethod
    def bragg_from_plane(cls, structure_type: str, edge_length_angstrom: float, h: int, k: int, l: int, wavelength_angstrom: float, order: int = 1) -> BraggResult:
        if wavelength_angstrom <= 0 or order <= 0:
            raise ValueError("Wavelength and Bragg order must be positive.")
        d_spacing = cls.plane_spacing_cubic(edge_length_angstrom, h, k, l)
        allowed = cls.is_allowed_reflection(structure_type, h, k, l)
        if not allowed:
            return BraggResult(d_spacing, None, None, False, "Forbidden reflection by the lattice selection rule.")
        ratio = order * wavelength_angstrom / (2 * d_spacing)
        if ratio > 1:
            return BraggResult(d_spacing, None, None, True, "Allowed plane, but Bragg condition is not satisfied for the selected wavelength/order.")
        theta = math.degrees(math.asin(ratio))
        return BraggResult(d_spacing, theta, 2 * theta, True, "Bragg condition satisfied.")

    @staticmethod
    def canonical_family(h: int, k: int, l: int) -> tuple[int, int, int]:
        return tuple(sorted((h, k, l), reverse=True))

    @classmethod
    def multiplicity_cubic(cls, h: int, k: int, l: int) -> int:
        family = cls.canonical_family(h, k, l)
        reflections = set()
        for perm in set(permutations(family)):
            sign_ranges = [(-1, 1) if value else (1,) for value in perm]
            for signs in product(*sign_ranges):
                reflections.add(tuple(sign * value for sign, value in zip(signs, perm)))
        return len(reflections)

    @classmethod
    def generate_xrd_pattern(cls, structure_type: str, edge_length_angstrom: float, wavelength_angstrom: float, max_index: int = 4, max_two_theta: float = 160.0, order: int = 1) -> list[ReflectionPeak]:
        if max_index <= 0 or max_two_theta <= 0 or order <= 0:
            raise ValueError("XRD max index, 2-theta, and order must be positive.")
        families = {
            cls.canonical_family(h, k, l)
            for h in range(max_index + 1)
            for k in range(max_index + 1)
            for l in range(max_index + 1)
            if (h, k, l) != (0, 0, 0)
        }
        grouped: dict[float, dict[str, object]] = {}
        for h, k, l in sorted(families):
            bragg = cls.bragg_from_plane(structure_type, edge_length_angstrom, h, k, l, wavelength_angstrom, order)
            if bragg.two_theta_deg is None or bragg.two_theta_deg > max_two_theta:
                continue
            key = round(bragg.two_theta_deg, 6)
            peak = grouped.setdefault(key, {"labels": [], "two_theta": bragg.two_theta_deg, "d_spacing": bragg.d_spacing_angstrom, "intensity": 0.0})
            peak["labels"].append(cls.format_hkl(h, k, l))
            peak["intensity"] = float(peak["intensity"]) + cls.multiplicity_cubic(h, k, l) / float(h * h + k * k + l * l)
        if not grouped:
            return []
        max_intensity = max(float(peak["intensity"]) for peak in grouped.values())
        peaks = [
            ReflectionPeak(", ".join(peak["labels"]), float(peak["two_theta"]), float(peak["intensity"]) * 100 / max_intensity, float(peak["d_spacing"]))
            for peak in grouped.values()
        ]
        return sorted(peaks, key=lambda peak: peak.two_theta_deg)
