from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from crystal_core import (
    CrystalLattice,
    DiffractionAnalyzer,
    PropertyCalculator,
    StructurePredictor,
    WAVELENGTH_PRESETS,
)


st.set_page_config(page_title="Crystal Lattice Explorer", layout="wide")


def make_structure_figure(structure: str, edge_length: float) -> go.Figure:
    styles = {
        "corner": {"color": "#2563eb", "label": "Corner atoms", "size": 7},
        "face": {"color": "#16a34a", "label": "Face-center atoms", "size": 8},
        "body": {"color": "#dc2626", "label": "Body-center atom", "size": 9},
    }
    points = CrystalLattice.generate_points(structure, edge_length)
    fig = go.Figure()
    for category, style in styles.items():
        group = [point for point in points if point.category == category]
        if group:
            fig.add_trace(
                go.Scatter3d(
                    x=[point.x for point in group],
                    y=[point.y for point in group],
                    z=[point.z for point in group],
                    mode="markers",
                    marker={"size": style["size"], "color": style["color"]},
                    name=style["label"],
                )
            )
    for start, end in CrystalLattice.cube_edges(edge_length):
        fig.add_trace(
            go.Scatter3d(
                x=[start[0], end[0]],
                y=[start[1], end[1]],
                z=[start[2], end[2]],
                mode="lines",
                line={"color": "#64748b", "width": 4},
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.update_layout(
        title=f"{structure} Unit Cell",
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        scene={
            "xaxis_title": "X",
            "yaxis_title": "Y",
            "zaxis_title": "Z",
            "aspectmode": "cube",
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    return fig


def make_xrd_figure(peaks, max_two_theta: float) -> go.Figure:
    fig = go.Figure()
    for peak in peaks:
        fig.add_trace(
            go.Scatter(
                x=[peak.two_theta_deg, peak.two_theta_deg],
                y=[0, peak.relative_intensity],
                mode="lines+text",
                line={"color": "#0f766e", "width": 3},
                text=["", peak.label],
                textposition="top center",
                showlegend=False,
                hovertemplate=f"{peak.label}<br>2-theta: {peak.two_theta_deg:.3f}<br>Intensity: {peak.relative_intensity:.1f}<br>d: {peak.d_spacing_angstrom:.4f} A<extra></extra>",
            )
        )
    fig.update_layout(
        title="Basic XRD Pattern",
        xaxis_title="2-theta (degrees)",
        yaxis_title="Relative intensity",
        xaxis={"range": [0, max_two_theta]},
        yaxis={"range": [0, 105]},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
    )
    return fig


def build_report(structure: str, bonding: str, wavelength_name: str, wavelength: float, prop, bragg, peaks, compatibility: str, h: int, k: int, l: int) -> str:
    strongest = max(peaks, key=lambda peak: peak.relative_intensity) if peaks else None
    lines = [
        "Crystal Analysis Summary",
        f"Structure: {structure}",
        f"Bonding type: {bonding}",
        f"Predictor suggestion: {StructurePredictor.predict(bonding)}",
        f"Interpretation: {compatibility}",
        "",
        "Unit-cell properties",
        f"Atoms per unit cell: {prop.atoms_per_unit_cell}",
        f"Coordination number: {prop.coordination_number}",
        f"Packing efficiency: {prop.packing_efficiency_percent}%",
        f"Density: {prop.density_g_cm3:.4f} g/cm^3",
        "",
        f"X-ray source preset: {wavelength_name}",
        f"Wavelength lambda: {wavelength:.4f} A",
        "",
        f"Selected plane analysis for {DiffractionAnalyzer.format_hkl(h, k, l)}",
        f"d-spacing: {bragg.d_spacing_angstrom:.4f} A",
        f"Selection rule: {DiffractionAnalyzer.selection_rule_text(structure)}",
        f"Reflection allowed: {'Yes' if bragg.is_allowed_reflection else 'No'}",
        f"Bragg angle theta: {f'{bragg.theta_deg:.3f} degrees' if bragg.theta_deg is not None else 'not available'}",
        f"Peak position 2-theta: {f'{bragg.two_theta_deg:.3f} degrees' if bragg.two_theta_deg is not None else 'not available'}",
        f"Bragg note: {bragg.note}",
        "",
        "Basic XRD pattern",
        f"Generated peaks: {len(peaks)}",
    ]
    if strongest:
        lines.append(f"Strongest peak: {strongest.label} at {strongest.two_theta_deg:.3f} degrees (relative intensity {strongest.relative_intensity:.1f})")
        lines.append("First few peaks:")
        lines.extend(
            f"- {peak.label}: 2-theta = {peak.two_theta_deg:.3f} degrees, I/Imax = {peak.relative_intensity:.1f}, d = {peak.d_spacing_angstrom:.4f} A"
            for peak in peaks[:6]
        )
    else:
        lines.append("No allowed XRD peaks were found for the selected wavelength and scan range.")
    return "\n".join(lines)


st.title("Crystal Lattice Explorer")
st.caption("Web version for structure visualization, property calculation, predictor logic, Bragg analysis, and basic XRD pattern generation.")

with st.sidebar:
    st.header("Inputs")
    structure = st.selectbox("Structure type", ["SC", "BCC", "FCC"])
    edge_length = st.number_input("Edge length a (A)", min_value=0.001, value=4.05, step=0.01, format="%.4f")
    atomic_mass = st.number_input("Atomic mass M", min_value=0.001, value=63.546, step=0.01, format="%.4f")
    bonding = st.selectbox("Bonding type", ["metallic", "ionic", "covalent"])

    st.subheader("Bragg / XRD")
    if "wavelength" not in st.session_state:
        st.session_state.wavelength = WAVELENGTH_PRESETS["Cu K-alpha"]
    wavelength_name = st.selectbox("Source preset", list(WAVELENGTH_PRESETS) + ["Custom"])
    if wavelength_name != "Custom":
        st.session_state.wavelength = WAVELENGTH_PRESETS[wavelength_name]
    wavelength = st.number_input("Wavelength lambda (A)", min_value=0.0001, step=0.0001, format="%.4f", key="wavelength")
    order = st.number_input("Bragg order n", min_value=1, value=1, step=1)
    max_index = st.number_input("XRD max index", min_value=1, value=4, step=1)
    max_two_theta = st.number_input("XRD max 2-theta", min_value=1.0, value=160.0, step=1.0, format="%.1f")
    h = st.number_input("h", min_value=0, value=1, step=1)
    k = st.number_input("k", min_value=0, value=1, step=1)
    l = st.number_input("l", min_value=0, value=1, step=1)

try:
    DiffractionAnalyzer.validate_hkl(int(h), int(k), int(l))
    prop = PropertyCalculator.calculate(structure, edge_length, atomic_mass)
    compatibility = StructurePredictor.compatibility_note(bonding, structure)
    bragg = DiffractionAnalyzer.bragg_from_plane(structure, edge_length, int(h), int(k), int(l), wavelength, int(order))
    peaks = DiffractionAnalyzer.generate_xrd_pattern(structure, edge_length, wavelength, int(max_index), max_two_theta, int(order))
except ValueError as error:
    st.error(str(error))
    st.stop()

report_col, ref_col = st.columns([3, 2])
with report_col:
    st.subheader("Combined Report")
    st.text(
        build_report(
            structure,
            bonding,
            wavelength_name,
            wavelength,
            prop,
            bragg,
            peaks,
            compatibility,
            int(h),
            int(k),
            int(l),
        )
    )
with ref_col:
    st.subheader("Reference")
    st.code(
        "\n".join(
            [
                "Cubic plane spacing:",
                "d(hkl) = a / sqrt(h^2 + k^2 + l^2)",
                "",
                "Bragg's law:",
                "n lambda = 2 d sin(theta)",
                "",
                "Selection rules:",
                "SC: all non-zero reflections",
                "BCC: h + k + l even",
                "FCC: h, k, l all odd or all even",
            ]
        ),
        language="text",
    )

plot_col, peak_col = st.columns([2, 1])
with plot_col:
    st.subheader("3D Crystal Structure")
    st.plotly_chart(make_structure_figure(structure, edge_length), use_container_width=True)
    st.subheader("XRD Pattern")
    st.plotly_chart(make_xrd_figure(peaks, max_two_theta), use_container_width=True)
with peak_col:
    st.subheader("Peak Table")
    if peaks:
        st.dataframe(
            {
                "Plane": [peak.label for peak in peaks],
                "2-theta": [round(peak.two_theta_deg, 3) for peak in peaks],
                "I/Imax": [round(peak.relative_intensity, 1) for peak in peaks],
                "d (A)": [round(peak.d_spacing_angstrom, 4) for peak in peaks],
            },
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No peaks in the selected scan range.")
