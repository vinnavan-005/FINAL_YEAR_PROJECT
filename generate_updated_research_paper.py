"""Generate the full updated IEEE Conference Research Paper (.docx).

Preserves 100% of the content, depth, subsections, Piagetian framing,
equations, diagnostics, and 15 baseline references from pages 54-60 of
`Design thinking project report.pdf`, while updating and expanding the paper
with all subsequent engineering stages:
  - Stage 4A: Depth-Anything-V2-Small 3D depth-aware occlusion verification
  - Stage 3:  OSNet-x1.0 512-D deep visual feature Re-Identification
  - Stage 4B: Full 6D kinematic state [px, py, Z, vx, vy, vz] & 3D dead-reckoning
  - Expanded 53-video (8,990-frame) cross-architecture benchmark & 3-generation ablation

Formatted using `research paper reference.docx` (24 pt bold title, 11 pt italic
authors, 10 pt bold headings, 10 pt justified 2-column body, Grid Table 4 tables,
8 pt hanging-indent references).
"""

from __future__ import annotations

import copy
import io
from pathlib import Path
from typing import Iterable, Optional

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
TEMPLATE_PATH = ROOT / "research paper reference.docx"
OUTPUT_PATH = ROOT / "Updated_Research_Paper_Object_Permanence_IEEE.docx"


def render_3d_flowchart_png() -> io.BytesIO:
    """Render an updated IEEE-style 3D architecture flowchart to PNG."""
    fig, ax = plt.subplots(figsize=(5.8, 6.2), dpi=300)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 12.2)
    ax.axis("off")

    def draw_group(x: float, y: float, w: float, h: float, title: str, boxes: list[str]) -> None:
        outer = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=0.9,
            linestyle="--",
            edgecolor="#444444",
            facecolor="#FAFAFA",
        )
        ax.add_patch(outer)
        ax.text(
            x + w / 2,
            y + h - 0.23,
            title,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#111111",
            family="DejaVu Sans",
        )
        n = len(boxes)
        avail = h - 0.44
        bh = min(0.42, (avail - 0.08 * (n - 1)) / max(1, n))
        gap = (avail - n * bh) / max(1, n + 1)
        for i, label in enumerate(boxes):
            by = y + h - 0.40 - (i + 1) * gap - (i + 1) * bh
            inner = patches.FancyBboxPatch(
                (x + 0.16, by),
                w - 0.32,
                bh,
                boxstyle="round,pad=0.03,rounding_size=0.08",
                linewidth=0.75,
                edgecolor="#555555",
                facecolor="#EEF2F7",
            )
            ax.add_patch(inner)
            ax.text(
                x + w / 2,
                by + bh / 2,
                label,
                ha="center",
                va="center",
                fontsize=5.8,
                color="#1A1A1A",
                family="DejaVu Sans",
            )

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#222222", lw=0.95, mutation_scale=9),
        )

    draw_group(0.35, 11.15, 7.85, 0.85, "Input Stream", ["Generative Video Frames F_t & Target Prompt Metadata"])
    draw_group(
        0.35,
        8.95,
        7.85,
        1.90,
        "1. Multimodal Sensory Perception Layer",
        [
            "YOLOv8x-Worldv2 Open-Vocab Detector (imgsz=640)",
            "Depth-Anything-V2-Small (Norm. Z in [0,1], EMA a=0.65)",
            "OSNet-x1.0 Deep Re-ID (512-D L2 Emb.) & CLIP ViT-B/32",
        ],
    )
    draw_group(
        0.35,
        7.15,
        7.85,
        1.45,
        "2. 3D Spatiotemporal Kinematic Tracker",
        [
            "Norfair 2D Kalman Tracker (IoU=0.7, hit_max=5) -> (px, py, vx, vy)",
            "Trimmed 60% Depth Z & Clipped EMA Depth Velocity vz (a=0.50)",
        ],
    )
    draw_group(
        0.35,
        4.75,
        7.85,
        2.05,
        "3. Persistent 6D Cognitive Memory Bank",
        [
            "4-State FSM: VISIBLE / OCCLUDED / OUT_OF_BOUNDS / LOST",
            "3D Dead-Reckoning: P_hat = P + v*dt, Z_hat = clip(Z + vz*dt, 0, 1)",
            "Hybrid Cost (w_reid=0.35, w_3d=0.15) + CIELAB dE & dAR Checks",
        ],
    )
    draw_group(
        0.35,
        2.60,
        7.85,
        1.80,
        "4. 3D Occlusion & Commonsense Verification",
        [
            "Gate 1: Z_obj > Z_barrier Check + Sustained Ghost Scene Window",
            "4-Tier Protocol (MTA, PWMA, 3D-OVR, CLIP Entropy-Gated SAI)",
        ],
    )
    draw_group(
        0.35,
        0.55,
        7.85,
        1.65,
        "5. Diagnostic Outputs & Closed-Loop Update",
        [
            "Annotated 3D Video Overlay + Per-Video CSV Logs & Audit Reports",
            "Updated 6D State & OSNet Prototype (Frame t -> t + 1)",
        ],
    )

    arrow(4.28, 11.15, 4.28, 10.91)
    arrow(4.28, 8.95, 4.28, 8.66)
    arrow(4.28, 7.15, 4.28, 6.86)
    arrow(4.28, 4.75, 4.28, 4.46)
    arrow(4.28, 2.60, 4.28, 2.26)

    ax.plot([8.26, 9.15, 9.15], [1.35, 1.35, 9.90], color="#222222", lw=0.95)
    arrow(9.15, 9.90, 8.26, 9.90)
    ax.text(
        9.48,
        5.65,
        "Feedback\n(6D State &\nPrototype\nt -> t+1)",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color="#222222",
        family="DejaVu Sans",
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    buf.seek(0)
    return buf


def set_run_font(
    run,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    font_name: str = "Times New Roman",
    color: Optional[RGBColor] = None,
) -> None:
    """Apply consistent Times New Roman typography and size to a run."""
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)
    rFonts.set(qn("w:cs"), font_name)


def add_formatted_paragraph(
    doc: docx.Document,
    text: str = "",
    *,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    size_pt: float = 10.0,
    bold: bool = False,
    italic: bool = False,
    space_before_pt: float = 0.0,
    space_after_pt: float = 1.6,
    line_spacing: float = 1.0,
    left_indent_in: float = 0.0,
    first_line_indent_in: float = 0.0,
    keep_with_next: bool = False,
) -> docx.text.paragraph.Paragraph:
    """Append a paragraph with exact IEEE typography and comfortable spacing."""
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before_pt)
    pf.space_after = Pt(space_after_pt)
    pf.line_spacing = line_spacing
    pf.keep_with_next = keep_with_next
    if left_indent_in:
        pf.left_indent = Inches(left_indent_in)
    if first_line_indent_in:
        pf.first_line_indent = Inches(first_line_indent_in)
    if text:
        run = p.add_run(text)
        set_run_font(run, size_pt=size_pt, bold=bold, italic=italic)
    return p


def add_mixed_paragraph(
    doc: docx.Document,
    segments: Iterable[tuple[str, bool, bool]],
    *,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    size_pt: float = 10.0,
    space_before_pt: float = 0.0,
    space_after_pt: float = 1.5,
    line_spacing: float = 1.0,
    left_indent_in: float = 0.0,
    first_line_indent_in: float = 0.0,
) -> docx.text.paragraph.Paragraph:
    """Append a paragraph containing mixed regular, bold, and italic segments."""
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before_pt)
    pf.space_after = Pt(space_after_pt)
    pf.line_spacing = line_spacing
    if left_indent_in:
        pf.left_indent = Inches(left_indent_in)
    if first_line_indent_in:
        pf.first_line_indent = Inches(first_line_indent_in)
    for seg_text, is_bold, is_italic in segments:
        r = p.add_run(seg_text)
        set_run_font(r, size_pt=size_pt, bold=is_bold, italic=is_italic)
    return p


def add_section_heading(doc: docx.Document, title: str) -> None:
    """Add a 10 pt bold Roman-numeral IEEE section heading."""
    add_formatted_paragraph(
        doc,
        title,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        size_pt=10.0,
        bold=True,
        space_before_pt=6.0,
        space_after_pt=2.0,
        line_spacing=1.05,
        keep_with_next=True,
    )


def add_subsection_heading(doc: docx.Document, title: str) -> None:
    """Add a 10 pt bold-italic IEEE subsection heading."""
    add_formatted_paragraph(
        doc,
        title,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        size_pt=10.0,
        bold=True,
        italic=True,
        space_before_pt=4.0,
        space_after_pt=1.5,
        line_spacing=1.05,
        keep_with_next=True,
    )


def add_equation(doc: docx.Document, formula: str, eq_num: str) -> None:
    """Add a centered display equation line with equation number."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(2.5)
    pf.space_after = Pt(3.0)
    pf.line_spacing = 1.05
    r_eq = p.add_run(f"{formula}    ({eq_num})")
    set_run_font(r_eq, size_pt=9.5, italic=True)


def attach_section_break(paragraph, sect_pr_element) -> None:
    """Attach a cloned w:sectPr element into paragraph pPr."""
    pPr = paragraph._p.get_or_add_pPr()
    pPr.append(copy.deepcopy(sect_pr_element))


def set_cell_padding_and_text(
    cell,
    text: str,
    width_in: float,
    *,
    bold: bool = False,
    align=WD_ALIGN_PARAGRAPH.CENTER,
    size_pt: float = 6.7,
    header_fill: Optional[str] = None,
) -> None:
    """Format a compact IEEE single-column table cell within 3.0 in total width."""
    cell.width = Inches(width_in)
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        '<w:top w:w="26" w:type="dxa"/>'
        '<w:bottom w:w="26" w:type="dxa"/>'
        '<w:left w:w="32" w:type="dxa"/>'
        '<w:right w:w="32" w:type="dxa"/>'
        "</w:tcMar>"
    )
    old_mar = tcPr.find(qn("w:tcMar"))
    if old_mar is not None:
        tcPr.remove(old_mar)
    tcPr.append(tcMar)

    if header_fill:
        shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{header_fill}"/>')
        old_shd = tcPr.find(qn("w:shd"))
        if old_shd is not None:
            tcPr.remove(old_shd)
        tcPr.append(shd)

    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 0.98
    run = p.add_run(text)
    set_run_font(run, size_pt=size_pt, bold=bold)


def build_table(
    doc: docx.Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_in: list[float],
    size_pt: float = 6.7,
) -> None:
    """Build a crisp IEEE column-width table matching Grid Table 4."""
    add_formatted_paragraph(
        doc,
        caption,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size_pt=8.2,
        bold=True,
        space_before_pt=4.0,
        space_after_pt=2.0,
        line_spacing=1.02,
        keep_with_next=True,
    )
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.style = "Grid Table 4"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    tblPr = table._tbl.tblPr
    tblLayout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tblPr.append(tblLayout)

    for c_idx, h_text in enumerate(headers):
        set_cell_padding_and_text(
            table.cell(0, c_idx),
            h_text,
            col_widths_in[c_idx],
            bold=True,
            align=WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER,
            size_pt=size_pt,
            header_fill="D9E2F3",
        )

    for r_idx, row_vals in enumerate(rows):
        is_last = r_idx == len(rows) - 1 and (
            row_vals[0].startswith("Overall") or row_vals[0].startswith("Stage 4B (Full")
        )
        fill = "F2F4F8" if is_last else None
        for c_idx, val in enumerate(row_vals):
            set_cell_padding_and_text(
                table.cell(r_idx + 1, c_idx),
                val,
                col_widths_in[c_idx],
                bold=is_last,
                align=WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER,
                size_pt=size_pt,
                header_fill=fill,
            )


def main() -> None:
    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Template not found: {TEMPLATE_PATH}")

    doc = docx.Document(str(TEMPLATE_PATH))

    sectPr_p2 = copy.deepcopy(doc.paragraphs[2]._p.pPr.sectPr)
    sectPr_p9 = copy.deepcopy(doc.paragraphs[9]._p.pPr.sectPr)
    sectPr_p10 = copy.deepcopy(doc.paragraphs[10]._p.pPr.sectPr)

    body = doc._body._body
    for child in list(body):
        if not child.tag.endswith("sectPr"):
            body.remove(child)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(10)

    # ------------------------------------------------------------------
    # SECTION 0: 1-COLUMN TITLE (24 pt bold)
    # ------------------------------------------------------------------
    add_formatted_paragraph(
        doc,
        "An Automated Object Permanence and Temporal Identity Consistency "
        "Evaluation Framework for AI-Generated Videos",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size_pt=24.0,
        bold=True,
        space_before_pt=0.0,
        space_after_pt=4.0,
        line_spacing=1.04,
    )
    p_title_end = add_formatted_paragraph(doc, "", space_after_pt=4.0)
    attach_section_break(p_title_end, sectPr_p2)

    # ------------------------------------------------------------------
    # SECTION 1: 2-COLUMN AUTHORS (balanced 2 left + 2 right, 11 pt italic)
    # ------------------------------------------------------------------
    authors_left = [
        ("Akshaya V.", "Akshaya.v@rajalakshmi.edu.in"),
        ("Sanakara Narayanan R.", "231501128@rajalakshmi.edu.in"),
    ]
    authors_right = [
        ("Sibhinandhan E. R.", "231501155@rajalakshmi.edu.in"),
        ("Shriram P.", "231501124@rajalakshmi.edu.in"),
    ]

    for idx, (name, email) in enumerate(authors_left):
        add_formatted_paragraph(
            doc, name, align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=11.0, italic=True, space_after_pt=0.5, line_spacing=1.02
        )
        add_formatted_paragraph(
            doc, email, align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=9.5, space_after_pt=0.5, line_spacing=1.02
        )
        add_formatted_paragraph(
            doc,
            "Department of Artificial Intelligence and Machine Learning",
            align=WD_ALIGN_PARAGRAPH.CENTER,
            size_pt=9.5,
            italic=True,
            space_after_pt=0.5,
            line_spacing=1.02,
        )
        p_aff = add_formatted_paragraph(
            doc,
            "Rajalakshmi Engineering College, Chennai, India",
            align=WD_ALIGN_PARAGRAPH.CENTER,
            size_pt=9.5,
            italic=True,
            space_after_pt=4.0 if idx == 0 else 0.0,
            line_spacing=1.02,
        )
        if idx == 1:
            p_aff.add_run().add_break(WD_BREAK.COLUMN)

    for idx, (name, email) in enumerate(authors_right):
        add_formatted_paragraph(
            doc, name, align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=11.0, italic=True, space_after_pt=0.5, line_spacing=1.02
        )
        add_formatted_paragraph(
            doc, email, align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=9.5, space_after_pt=0.5, line_spacing=1.02
        )
        add_formatted_paragraph(
            doc,
            "Department of Artificial Intelligence and Machine Learning",
            align=WD_ALIGN_PARAGRAPH.CENTER,
            size_pt=9.5,
            italic=True,
            space_after_pt=0.5,
            line_spacing=1.02,
        )
        add_formatted_paragraph(
            doc,
            "Rajalakshmi Engineering College, Chennai, India",
            align=WD_ALIGN_PARAGRAPH.CENTER,
            size_pt=9.5,
            italic=True,
            space_after_pt=4.0 if idx == 0 else 2.0,
            line_spacing=1.02,
        )

    p_auth_end = add_formatted_paragraph(doc, "", space_after_pt=2.0)
    attach_section_break(p_auth_end, sectPr_p9)

    # ------------------------------------------------------------------
    # SECTION 2: 1-COLUMN TRANSITION SPACER -> SECTION 3: 2-COLUMN BODY
    # ------------------------------------------------------------------
    p_spacer = add_formatted_paragraph(doc, "", space_before_pt=2.0, space_after_pt=2.0)
    attach_section_break(p_spacer, sectPr_p10)

    # ------------------------------------------------------------------
    # ABSTRACT & KEYWORDS (Complete original context + Stage 3/4A/4B updates)
    # ------------------------------------------------------------------
    add_formatted_paragraph(
        doc,
        "Abstract",
        align=WD_ALIGN_PARAGRAPH.LEFT,
        size_pt=10.0,
        bold=True,
        space_before_pt=2.0,
        space_after_pt=1.5,
        keep_with_next=True,
    )
    add_formatted_paragraph(
        doc,
        "Generative video foundation models, including OpenAI Sora, Google Veo, Kuaishou Kling, "
        "Tencent Hunyuan, THUDM CogVideo, StepFun StepVideo, and Alibaba Wanx, demonstrate "
        "impressive photorealism but remain fragile in representing physical commonsense, "
        "particularly object permanence, conservation of mass, 3D occlusion ordering, and kinematic "
        "continuity. Existing evaluation approaches rely predominantly on perceptual metrics or naive "
        "2D visual trackers, which conflate evaluator tracking failures with genuine generative "
        "anomalies and cannot distinguish true 3D barrier occlusions from unoccluded foreground "
        "disappearances. To address these limitations, we propose an extended 3D Neuro-Kinematic "
        "Evaluation Framework for systematically assessing physical consistency in synthetic videos. "
        "Building on open-vocabulary YOLOv8x-Worldv2 object detection, Norfair 2D Kalman trajectory "
        "smoothing, and a Persistent Cognitive Memory Bank governed by a four-state Finite State "
        "Machine, our extended architecture introduces three synergistic upgrades: (1) Stage 4A "
        "monocular 3D depth estimation via Depth-Anything-V2-Small for depth-ordered Gate 1 barrier "
        "and unannotated scene occlusion verification, (2) Stage 3 OSNet-x1.0 512-dimensional deep "
        "visual feature Re-Identification with rolling prototype matching, and (3) Stage 4B full "
        "6D kinematic state estimation [px, py, Z, vx, vy, vz] with clipped EMA depth velocity and "
        "3D dead-reckoning. A Unified Four-Dimensional Accuracy Protocol evaluates Model Tracking "
        "Accuracy (MTA), Physical World Model Accuracy (PWMA), 3D Occlusion Veracity Ratio (OVR), "
        "and Semantic Alignment Index (SAI), incorporating CIELAB color-shape invariance, OpenAI "
        "CLIP ViT-B/32 zero-shot grounding, and Shannon entropy-based semantic gating. Benchmarked "
        "across an expanded corpus of 53 videos (8,990 frames spanning eight generative architectures "
        "plus synthetic CGI baselines) alongside our initial 25-video study, the 3D framework achieves "
        "90.24% PWMA and 90.25% Object Permanence Score overall, improves OVR from 77.16% to 82.64% "
        "(+5.48 percentage points) via 6D kinematics, increases sustained 3D scene occlusion recoveries "
        "by +93.8% (16 to 31), reduces false phantom attributions by 20.3% (74 to 59), attains 0.8145 "
        "mean Re-ID similarity, and certifies 100.00% OVR across synthetic CGI physics baselines.",
        size_pt=10.0,
        space_after_pt=3.0,
    )
    add_mixed_paragraph(
        doc,
        [
            ("Keywords — ", True, False),
            (
                "Object Permanence, AI-Generated Video Evaluation, Physical Commonsense, "
                "Generative Diffusion Models, Kalman Filtering, 3D Depth-Aware Occlusion, "
                "OSNet Deep Re-Identification, 3D Dead-Reckoning, Neuro-Kinematic Verification.",
                False,
                True,
            ),
        ],
        size_pt=10.0,
        space_after_pt=4.0,
    )

    # ------------------------------------------------------------------
    # I. INTRODUCTION (Restored in full + new contributions)
    # ------------------------------------------------------------------
    add_section_heading(doc, "I. Introduction")
    add_formatted_paragraph(
        doc,
        "Recent breakthroughs in generative video diffusion architectures and Diffusion Transformers "
        "(DiTs) have made it possible to synthesize cinematic video sequences from natural language "
        "prompts [4], [12]. Models such as OpenAI Sora, Google Veo3, Kuaishou Kling, Tencent "
        "Hunyuan, THUDM CogVideo, StepFun StepVideo, and Alibaba Wanx generate scenes featuring "
        "fluid lighting, volumetric scattering, and complex textures. However, beneath this visual "
        "fidelity lies an epistemic shortfall: modern generative models do not execute internal "
        "physics engines; rather, they perform statistical denoising across latent space. As a "
        "result, generated videos frequently violate intuitive physical commonsense, exhibiting "
        "spontaneous disappearances, morphing geometries, tele-transportation, and breaches of "
        "object permanence [5].",
    )
    add_formatted_paragraph(
        doc,
        "In developmental cognitive psychology, object permanence—the principle that physical entities "
        "persist even when concealed by occluders or removed from perception—is a cornerstone of "
        "natural intelligence emerging between 8 and 12 months of age (Piagetian Stages 4–6) [3]. "
        "Humans instinctively track hidden entities by forming internal mental models predicting "
        "3D trajectories, spatial boundaries, depth ordering, and invariant physical attributes [8]. "
        "When an object passes behind a barrier and fails to emerge, vanishes in front of distant "
        "obstacles without cover, or re-emerges with altered morphology, human cognition detects a "
        "physical violation. Endowing automated evaluation systems with this commonsense reasoning is "
        "critical for deploying generative models as reliable physical world simulators.",
    )
    add_formatted_paragraph(
        doc,
        "Evaluating physical commonsense in synthetic videos presents a subtle diagnostic challenge: "
        "naive tracking protocols conflate detector dropouts with generative hallucinations. Standard "
        "object detectors frequently miss objects due to motion blur, cast shadows, or perspective "
        "shifts; if an object is temporarily missed, a naive metric records a vanishing hallucination. "
        "Conversely, if an object dissolves into thin air in the generative video, standard trackers "
        "often treat the event as an ordinary track termination. Furthermore, fixed-vocabulary "
        "detectors trigger label flickering that falsely flags semantic hallucinations [9]. In "
        "addition, purely 2D planar overlap checks suffer from depth blindness: a disappearing "
        "foreground object whose bounding box accidentally overlaps a distant background object appears "
        "legitimately occluded in 2D, while an entity disappearing behind an unannotated 3D "
        "environmental surface (such as foliage, walls, or terrain) is wrongly penalized as a ghost.",
    )
    add_formatted_paragraph(
        doc,
        "To resolve this entanglement and overcome 2D perceptual limitations, this work advances a "
        "modular 3D Neuro-Kinematic Evaluation Framework with six cumulative contributions:",
    )
    add_mixed_paragraph(
        doc,
        [
            ("1) Cognitive Memory Bank: ", True, False),
            (
                "Formalization of a 4-state Finite State Machine (VISIBLE, OCCLUDED, OUT_OF_BOUNDS, "
                "LOST) coupled with ballistic dead-reckoning and CIELAB color-shape invariance to "
                "maintain persistent entity representations during sensory deprivation.",
                False,
                False,
            ),
        ],
        left_indent_in=0.12,
        space_after_pt=1.5,
    )
    add_mixed_paragraph(
        doc,
        [
            ("2) Unified 4-Dimensional Protocol: ", True, False),
            (
                "Mathematical decoupling of evaluator tracking precision from generative physical "
                "reality through four orthogonal metrics—Model Tracking Accuracy (MTA), Physical "
                "World Model Accuracy (PWMA), Occlusion Veracity Ratio (OVR), and Semantic Alignment "
                "Index (SAI)—augmented with CLIP ViT-B/32 zero-shot verification.",
                False,
                False,
            ),
        ],
        left_indent_in=0.12,
        space_after_pt=1.5,
    )
    add_mixed_paragraph(
        doc,
        [
            ("3) Stage 4A — 3D Depth-Aware Occlusion Verification: ", True, False),
            (
                "Integration of monocular Depth-Anything-V2-Small [16] with temporal EMA stabilization "
                "and trimmed 60% interior percentile sampling to enforce Z_obj > Z_barrier depth "
                "ordering, rejecting in-front vanishings and recovering unannotated 3D scene occluders.",
                False,
                False,
            ),
        ],
        left_indent_in=0.12,
        space_after_pt=1.5,
    )
    add_mixed_paragraph(
        doc,
        [
            ("4) Stage 3 — OSNet-x1.0 Deep Visual Re-ID: ", True, False),
            (
                "512-dimensional L2-normalized appearance embeddings from OSNet-x1.0 [17] with EMA "
                "prototype evolution and confidence-triggered search-corridor expansion to maintain "
                "identity continuity across long occlusions and crossing trajectories.",
                False,
                False,
            ),
        ],
        left_indent_in=0.12,
        space_after_pt=1.5,
    )
    add_mixed_paragraph(
        doc,
        [
            ("5) Stage 4B — Full 6D Kinematic State & 3D Dead-Reckoning: ", True, False),
            (
                "Extension from 4D planar state [px, py, vx, vy] to 6D state [px, py, Z, vx, vy, vz] "
                "with clipped EMA axial depth velocity vz, linear Z-depth extrapolation, 3D association "
                "cost weighting, and sustained ghost-window scene occlusion verification.",
                False,
                False,
            ),
        ],
        left_indent_in=0.12,
        space_after_pt=1.5,
    )
    add_mixed_paragraph(
        doc,
        [
            ("6) Expanded 53-Video Benchmark & 3-Generation Ablation: ", True, False),
            (
                "Scaling cross-architecture evaluation from 25 benchmark sequences (2,840 frames) to "
                "53 diverse video sequences (8,990 frames across 8 foundation models plus synthetic "
                "CGI physics baselines), quantifying progression across all three system generations.",
                False,
                False,
            ),
        ],
        left_indent_in=0.12,
        space_after_pt=2.5,
    )

    # ------------------------------------------------------------------
    # II. RELATED WORK (All 4 original Subsections A-D + new E)
    # ------------------------------------------------------------------
    add_section_heading(doc, "II. Related Work")
    add_subsection_heading(doc, "A. Generative Video Models and World Simulators")
    add_formatted_paragraph(
        doc,
        "Video diffusion models have advanced from 2D U-Nets to spatiotemporal Diffusion Transformers "
        "trained on internet-scale video [4], [12]. Commercial and open systems like Sora [12], "
        "Kling [13], Veo [14], and Hunyuan [15] synthesize multi-second coherent clips. However, these "
        "architectures lack explicit 3D inductive biases or dynamical state representations, "
        "preserving physical conservation laws only through surface-level statistical correlations.",
    )
    add_subsection_heading(doc, "B. Physical Commonsense Video Benchmarking")
    add_formatted_paragraph(
        doc,
        "Traditional video benchmarks rely on perceptual metrics like Frechet Video Distance (FVD). "
        "Emerging multidimensional benchmarks such as VBench [4] and TOC-Bench [5] assess temporal "
        "consistency via optical flow and global feature embeddings. However, they lack fine-grained, "
        "object-level occlusion verification. Synthetic physical reasoning benchmarks like Physion "
        "evaluate intuitive physics in toy CGI simulations, yet lack automated metric formulations "
        "applicable to unconstrained generative outputs.",
    )
    add_subsection_heading(doc, "C. Kinematic Tracking and State Estimation")
    add_formatted_paragraph(
        doc,
        "Multi-Object Tracking frameworks, including CLEAR MOT [1] and ByteTrack [2], associate "
        "detections across time via Kalman filtering and Hungarian matching. While standard MOT "
        "penalizes tracker errors in real-world footage, generative video evaluation requires "
        "inverting this paradigm: the tracker must serve as a calibrated measurement instrument that "
        "isolates whether an observed anomaly stems from detector limitations or generative failure.",
    )
    add_subsection_heading(doc, "D. Vision-Language Semantic Alignment")
    add_formatted_paragraph(
        doc,
        "Foundation vision-language models such as CLIP [9] and Sentence-BERT [11] project visual "
        "crops and text descriptions into shared embedding spaces. Leveraging zero-shot CLIP "
        "classification enables open-vocabulary verification of entity classes, preventing "
        "fixed-vocabulary detector misclassifications from corrupting semantic evaluation.",
    )
    add_subsection_heading(doc, "E. Monocular Depth and Deep Visual Re-Identification")
    add_formatted_paragraph(
        doc,
        "Monocular relative depth estimators such as Depth Anything V2 [16] produce sharp spatial "
        "ordering fields across arbitrary uncalibrated video frames without known camera intrinsics. "
        "Concurrently, Omni-Scale Network (OSNet) [17] learns multi-scale residual feature embeddings "
        "that remain discriminative across pose, lighting, and partial occlusion. Integrating "
        "normalized depth fields with OSNet Re-ID inside our Cognitive Memory Bank provides both "
        "3D occlusion geometry and robust post-occlusion entity re-association.",
    )

    # ------------------------------------------------------------------
    # III. PROPOSED SYSTEM ARCHITECTURE (Full 4 layers + Fig. 1)
    # ------------------------------------------------------------------
    add_section_heading(doc, "III. Proposed System Architecture")
    add_formatted_paragraph(
        doc,
        "Our framework operates as a modular, four-stage analytical pipeline executed locally on GPU "
        "hardware (NVIDIA GeForce RTX 4060). As depicted in Fig. 1, raw video frames are processed "
        "alongside prompt metadata to generate diagnostic visualizations and persistent physical audit logs.",
    )

    p_fig = doc.add_paragraph()
    p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig.paragraph_format.space_before = Pt(2.5)
    p_fig.paragraph_format.space_after = Pt(1.5)
    p_fig.paragraph_format.keep_with_next = True
    p_fig.add_run().add_picture(render_3d_flowchart_png(), width=Inches(2.85))
    add_formatted_paragraph(
        doc,
        "Fig. 1. Extended 3D Neuro-Kinematic Object Permanence Evaluation Pipeline integrating Stage 4A Depth, Stage 3 OSNet Re-ID, and Stage 4B 6D Kinematics.",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size_pt=8.0,
        bold=True,
        space_after_pt=3.0,
    )

    add_mixed_paragraph(
        doc,
        [
            ("Layer 1 — Multimodal Sensory Perception: ", True, False),
            (
                "Each frame is scanned by an open-vocabulary deep neural detector (YOLOv8x-Worldv2, "
                "imgsz=640) to extract candidate bounding boxes, class logits, and confidence scores "
                "c in [0, 1], with dynamic text-prompt locking restricting predictions to domain-relevant "
                "classes. In parallel (Stage 4A), Depth-Anything-V2-Small-hf produces a normalized "
                "relative depth map Z(x, y) in [0, 1] stabilized via temporal exponential moving average "
                "(EMA, alpha = 0.65), while OSNet-x1.0 (Stage 3; 567/567 weights loaded) extracts "
                "512-dimensional L2-normalized visual appearance embeddings for every detected crop.",
                False,
                False,
            ),
        ],
        space_after_pt=1.8,
    )
    add_mixed_paragraph(
        doc,
        [
            ("Layer 2 — 3D Spatiotemporal Kinematic Tracker: ", True, False),
            (
                "Norfair 2D Kalman tracking (IoU metric, threshold = 0.7, hit_max = 5) matches "
                "detections across consecutive frames via Hungarian assignment, continuous centroid "
                "smoothing, and velocity estimation v = (vx, vy), mitigating high-frequency detector "
                "jitter. Under Stage 4B, each tracklet is augmented with trimmed 60% interior crop "
                "median depth Z and clipped EMA axial depth velocity vz (alpha = 0.50).",
                False,
                False,
            ),
        ],
        space_after_pt=1.8,
    )
    add_mixed_paragraph(
        doc,
        [
            ("Layer 3 — Persistent 6D Cognitive Memory Bank: ", True, False),
            (
                "Tracked bounding box tracklets register in a persistent memory registry that maintains "
                "discrete 4-state visibility lifecycles, executes 3D ballistic dead-reckoning during "
                "sensory absence, updates rolling OSNet appearance prototypes (EMA alpha_p = 0.20), "
                "and enforces CIELAB color [6] and geometric aspect ratio invariance profiles.",
                False,
                False,
            ),
        ],
        space_after_pt=1.8,
    )
    add_mixed_paragraph(
        doc,
        [
            ("Layer 4 — Commonsense & 3D Verification Engine: ", True, False),
            (
                "The verification engine computes the four-tier accuracy protocol (MTA, PWMA, 3D-OVR, "
                "SAI), executes depth-ordered Gate 1 barrier and sustained ghost-window occlusion "
                "audits, applies entropy-triggered CLIP ViT-B/32 pruning, and classifies generative "
                "failure modes across per-video CSV reports and annotated overlays.",
                False,
                False,
            ),
        ],
        space_after_pt=2.5,
    )

    # ------------------------------------------------------------------
    # IV. THEORETICAL FOUNDATION & KINEMATIC FORMULATIONS
    # ------------------------------------------------------------------
    add_section_heading(doc, "IV. Theoretical Foundation & Kinematic Formulations")
    add_subsection_heading(doc, "A. From 2D Kalman Filtering to Full 6D Kinematic State Estimation")
    add_formatted_paragraph(
        doc,
        "In the initial framework, the planar spatiotemporal state of an entity at discrete frame t "
        "was modeled via a 4D vector [px, py, vx, vy]^T obeying linear Kalman transition and "
        "measurement equations:",
    )
    add_equation(doc, "x_t = F * x_{t-1} + w_t,    z_t = H * x_t + v_t", "1")
    add_formatted_paragraph(
        doc,
        "where F is the constant-velocity transition matrix over Delta t, H maps state space to "
        "observed coordinates z_t = [bx, by]^T, and w_t ~ N(0, Q), v_t ~ N(0, R) denote Gaussian "
        "process and measurement noise covariances. Under Stage 4B, this state is lifted to a full "
        "6D 3D-kinematic vector x_t = [px, py, Z, vx, vy, vz]^T. Entity depth Z in [0, 1] is extracted "
        "using trimmed interior percentile sampling over the central 60% of the bounding box (smaller "
        "Z denotes proximity to the camera), suppressing background depth bleed near box edges. "
        "Axial depth velocity vz updates via step-clipped exponential moving average to prevent "
        "single-frame monocular jitter spikes:",
    )
    add_equation(
        doc,
        "v_z(t) = 0.50 * clip(Z_t - Z_{t-1}, -0.05, 0.05) + 0.50 * v_z(t-1)",
        "2",
    )

    add_subsection_heading(doc, "B. 3D Ballistic Dead-Reckoning During Sensory Absence")
    add_formatted_paragraph(
        doc,
        "When an object becomes occluded behind an obstacle, detector measurements cease (z_t = None). "
        "Rather than discarding the tracklet, the Cognitive Memory Bank activates 3D ballistic "
        "dead-reckoning. At elapsed occlusion gap Delta t = t - t_entry, both predicted planar "
        "position and predicted axial depth are extrapolated forward:",
    )
    add_equation(
        doc,
        "P_pred(t) = P_entry + v_entry * (t - t_entry),   Z_hat(t) = clip(Z_last + v_z * dt, 0, 1)",
        "3",
    )
    add_formatted_paragraph(
        doc,
        "Extrapolated coordinates P_pred(t) define an expected spatial recovery cone. Candidate "
        "re-emergent detections P_obs are gated within spatial radius R_gate = ||v_entry|| * Delta t "
        "+ epsilon, preventing false associations with static background distractors while tracking "
        "motion in depth.",
    )

    add_subsection_heading(doc, "C. OSNet-x1.0 Deep Visual Re-ID & Hybrid Association (Stage 3)")
    add_formatted_paragraph(
        doc,
        "When entities cross paths or undergo long occlusions involving acceleration, spatial gating "
        "alone can fail. Each active entity therefore maintains an L2-normalized 512-dimensional "
        "appearance prototype e_proto derived from OSNet-x1.0 [17], updated smoothly while VISIBLE "
        "via e_proto <- norm((1 - 0.20)*e_proto + 0.20*e_t). Upon candidate re-emergence, cosine "
        "similarity s_reid = e_cand . e_proto is validated against minimum similarity threshold 0.30, "
        "and association selects the lowest hybrid 3D + visual cost:",
    )
    add_equation(
        doc,
        "C_assoc = (1 - 0.35 - 0.15)*d_2D + 0.35*(1 - s_reid) + 0.15*|Z_obs - Z_hat(t)|",
        "4",
    )
    add_formatted_paragraph(
        doc,
        "Furthermore, whenever strong visual evidence is present (s_reid >= 0.72), the spatial search "
        "corridor dynamically expands up to 0.55 of the frame diagonal, successfully recovering "
        "curving or accelerating subjects while filtering unrelated distractors.",
    )

    add_subsection_heading(doc, "D. Physical Attribute Conservation Formulations")
    add_formatted_paragraph(
        doc,
        "Physical objects in classical mechanics preserve intrinsic material and geometric properties "
        "across occlusions. Our system quantifies two primary perceptual invariants alongside OSNet Re-ID:",
    )
    add_formatted_paragraph(
        doc,
        "1) CIELAB Color Difference (Delta E): Object crops are transformed into perceptually uniform "
        "CIE L*a*b* space [6], evaluating color divergence between pre-occlusion and post-occlusion crops:",
    )
    add_equation(
        doc,
        "Delta E = sqrt((Delta L*)^2 + (Delta a*)^2 + (Delta b*)^2)",
        "5",
    )
    add_formatted_paragraph(
        doc,
        "where Delta E <= 25.0 confirms visual stability and Delta E > 35.0 flags non-physical "
        "attribute morphing.",
    )
    add_formatted_paragraph(
        doc,
        "2) Aspect Ratio Invariance (Delta AR): Bounding box aspect ratio AR = w / h must remain "
        "consistent with rigid or articulated entity geometry:",
    )
    add_equation(
        doc,
        "Delta AR = |(w_t / h_t) - (w_entry / h_entry)|",
        "6",
    )
    add_formatted_paragraph(
        doc,
        "where Delta AR <= 0.35 verifies geometric conservation and larger shifts indicate structural collapse.",
    )

    # ------------------------------------------------------------------
    # V. PERSISTENT COGNITIVE MEMORY BANK & 3D OCCLUSION GATING
    # ------------------------------------------------------------------
    add_section_heading(doc, "V. Persistent Cognitive Memory Bank & 3D Occlusion Gating")
    add_formatted_paragraph(
        doc,
        "The Cognitive Memory Bank tracks entity lifecycles through a 4-state Finite State Machine (FSM):",
    )
    for state_name, desc in [
        ("VISIBLE: ", "Object actively detected and tracked by the 3D-augmented Kalman filter."),
        (
            "OCCLUDED: ",
            "Detection lost while intersection with an identified barrier (IoU >= 0.10, depth-ordered "
            "behind barrier) or sustained 3D scene occluder is verified. 3D ballistic dead-reckoning active.",
        ),
        (
            "OUT_OF_BOUNDS: ",
            "Trajectory intersects image boundaries with an outward velocity vector, verifying legitimate exit.",
        ),
        (
            "LOST: ",
            "Detection ceases without valid 3D barrier or scene cover or boundary exit, persisting "
            "past grace threshold T_max = 30 frames. Flagged as Generative Vanishing.",
        ),
    ]:
        add_mixed_paragraph(
            doc,
            [(f"• {state_name}", True, False), (desc, False, False)],
            left_indent_in=0.10,
            space_after_pt=1.5,
        )

    add_formatted_paragraph(
        doc,
        "To verify whether an occlusion satisfies physical veracity, the system enforces a 3D-aware "
        "Three-Gate Physical Verification Filter:",
    )
    add_mixed_paragraph(
        doc,
        [
            ("Gate 1 — 3D Depth-Aware Barrier Ordering & Sustained Ghost Scene Check: ", True, False),
            (
                "When the object bounding box B_obj intersects a detected barrier B_barr (IoU >= 0.10), "
                "Stage 4A checks relative monocular depth: physical occlusion requires Z_obj > "
                "Z_barrier + eps. Disappearing while strictly in front of the obstacle (Z_obj <= "
                "Z_barrier) triggers immediate Gate 1 rejection (In-Front Rejected). Conversely, when "
                "no 2D barrier class is detected (e.g., unlabeled trees, concrete barriers, or terrain), "
                "Stage 4B samples the depth map Z_scene along predicted 3D ghost coordinates "
                "(P_pred(tau), Z_hat(tau)) across the sustained occlusion window tau in "
                "[f_dis + 1, f_dis + max(5, min(gap, 15))]:",
                False,
                False,
            ),
        ],
        space_after_pt=1.5,
    )
    add_equation(
        doc,
        "V_scene = 1  iff  count{tau : Z_scene(P_pred(tau)) < Z_hat(tau) - 0.03} >= 2",
        "7",
    )
    add_mixed_paragraph(
        doc,
        [
            ("Gate 2 — Kinematic Timing: ", True, False),
            (
                "Computes expected occlusion duration from barrier width W_barr and entry speed: "
                "Delta t_expected = W_barr / ||v_entry||. Re-emergence must occur within tolerance "
                "window [0.7 * Delta t_expected, 1.3 * Delta t_expected].",
                False,
                False,
            ),
        ],
        space_after_pt=1.5,
    )
    add_mixed_paragraph(
        doc,
        [
            ("Gate 3 — Ballistic Directional Alignment: ", True, False),
            (
                "Trajectory heading upon emergence theta_exit must align with entry velocity: "
                "cos(theta_exit - theta_entry) >= 0.707 (angular deflection <= 45 deg).",
                False,
                False,
            ),
        ],
        space_after_pt=2.5,
    )

    # ------------------------------------------------------------------
    # VI. UNIFIED FOUR-TIER ACCURACY PROTOCOL (All 4 Tiers restored)
    # ------------------------------------------------------------------
    add_section_heading(doc, "VI. Unified Four-Tier Accuracy Protocol")
    add_formatted_paragraph(
        doc,
        "Our protocol decouples evaluator precision from generative reality across four orthogonal dimensions:",
    )
    add_subsection_heading(doc, "A. Tier 1: Model Tracking Accuracy (MTA) & Kinematic Jitter")
    add_formatted_paragraph(
        doc,
        "MTA measures the intrinsic stability of the detector-tracker pipeline across consecutive frames:",
    )
    add_equation(doc, "MTA = 0.35 * IoUS + 0.35 * mu_conf + 0.30 * LCR", "8")
    add_formatted_paragraph(
        doc,
        "where IoUS = (1 / (T - 1)) * sum IoU(B_t, B_{t+1}) * 100% is consecutive bounding box IoU "
        "smoothness, mu_conf = (1 / T) * sum c_t * 100% is mean detector confidence, and LCR = "
        "(T / F_total) * 100% is Track Lifespan Coverage Ratio. Kinematic Jitter sigma_J quantifies "
        "centroid displacement variance: sigma_J = sqrt((1 / (T - 1)) * sum (d_t - mean(d))^2).",
    )

    add_subsection_heading(doc, "B. Tier 2: Physical World Model Accuracy (PWMA)")
    add_formatted_paragraph(
        doc,
        "PWMA evaluates adherence to real-world conservation laws, momentum continuity, and object permanence:",
    )
    add_equation(doc, "PWMA = 0.35 * OPS + 0.25 * ID_cons + 0.20 * KTA + 0.20 * ASA", "9")
    add_formatted_paragraph(
        doc,
        "where OPS = (N_recovered / N_occlusions) * 100% is Object Permanence Score, ID_cons = "
        "(1 - N_switches / N_tracks) * 100% is Identity Consistency, KTA evaluates acceleration "
        "smoothness, and ASA = 100% - (0.5 * (Delta E / 100) * 100% + 0.5 * min(1.0, Delta AR) * "
        "100%) is Attribute Stability Accuracy.",
    )

    add_subsection_heading(doc, "C. Tier 3: 3D Occlusion Veracity Ratio (OVR)")
    add_formatted_paragraph(
        doc,
        "OVR verifies whether entity disappearances are physically justified behind depth-verified "
        "barriers or sustained 3D scene occluders rather than spontaneous vanishing:",
    )
    add_equation(doc, "OVR = ((1 / N_e) * sum V_3D(e)) * 100%", "10")
    add_formatted_paragraph(
        doc,
        "where V_3D(e) in {0, 1} denotes compliance with the 3D-augmented three-gate filter across "
        "all N_e disappearance events. Events with OVR < 100% expose either unoccluded phantom "
        "vanishings or in-front barrier depth violations.",
    )

    add_subsection_heading(doc, "D. Tier 4: Semantic Alignment Index (SAI) & Label Verification")
    add_formatted_paragraph(
        doc,
        "SAI monitors semantic consistency while eliminating false-positive hallucination penalties "
        "via OpenAI CLIP ViT-B/32 zero-shot verification and Shannon entropy [10]:",
    )
    add_equation(
        doc,
        "SAI = STA * (N_dom / N_total) * 100%,   H(C) = -sum p(c_k) * log2 p(c_k)",
        "11",
    )
    add_formatted_paragraph(
        doc,
        "where STA = cos(e_label, e_prompt) via Sentence-BERT [11] and N_dom / N_total is the "
        "dominant class fraction. Whenever Shannon entropy H(C) > 0.5 bits, zero-shot CLIP "
        "classification prunes transient detector label flickers.",
    )

    # ------------------------------------------------------------------
    # VII. EXPERIMENTAL SETUP & BENCHMARK SUITE
    # ------------------------------------------------------------------
    add_section_heading(doc, "VII. Experimental Setup & Benchmark Suite")
    add_mixed_paragraph(
        doc,
        [
            ("1) Hardware & Software Stack: ", True, False),
            (
                "All evaluations executed locally on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB "
                "GDDR6 VRAM) with an Intel Core i7 CPU and 16 GB RAM running Python 3.12, PyTorch "
                "2.6.0+cu124, Ultralytics YOLOv8x-Worldv2, Norfair, HuggingFace Transformers 5.16.1 "
                "(Depth-Anything-V2-Small-hf), and Torchreid (OSNet-x1.0). Full-corpus processing "
                "across 53 videos totaled 2,309.0 s (mean 43.57 s/video).",
                False,
                False,
            ),
        ],
        space_after_pt=1.8,
    )
    add_mixed_paragraph(
        doc,
        [
            ("2) Generative Benchmark Suite Scaling (25 -> 53 Videos): ", True, False),
            (
                "Our initial baseline evaluated 25 synthetic clips (2,840 frames at 24-30 FPS) across "
                "8 foundation engines plus 3 deterministic CGI simulations. To stress-test 3D occlusion "
                "and deep Re-ID, we expanded the benchmark to 53 video assets totaling 8,990 frames "
                "(mean 169.6 frames/video): OpenAI Sora (N=20), Google Veo / Gemini (N=7), THUDM "
                "CogVideo (N=5), Kuaishou Kling (N=4), Alibaba Wanx (N=3), Tencent Hunyuan (N=3), "
                "Google Veo3 (N=3), StepFun StepVideo (N=2), and Synthetic / CGI baselines (N=6).",
                False,
                False,
            ),
        ],
        space_after_pt=1.8,
    )
    add_mixed_paragraph(
        doc,
        [
            ("3) Challenge Scenarios: ", True, False),
            (
                "Sequences systematically evaluate five physical mechanics: (a) Static Barrier Occlusion, "
                "(b) Entity Cross-Occlusion, (c) Unannotated Environmental 3D Scene Occlusion (walls, "
                "foliage, terrain), (d) Extreme Scale / Axial Depth Dynamics, and (e) Out-of-Bounds Traversal.",
                False,
                False,
            ),
        ],
        space_after_pt=2.5,
    )

    # ------------------------------------------------------------------
    # VIII. RESULTS & QUANTITATIVE EVALUATION (Tables I, II, III, IV + full prose)
    # ------------------------------------------------------------------
    add_section_heading(doc, "VIII. Results & Quantitative Evaluation")
    add_formatted_paragraph(
        doc,
        "Table I reports aggregate Stage 4B performance across all 53 evaluated videos and the "
        "Synthetic/CGI baseline, alongside Physical Violation Rate (PVR, violations/min) and mean "
        "OSNet Re-ID cosine similarity (0.8145 overall across the 33 videos exhibiting occlusion "
        "recoveries). Overall corpus averages achieve MTA = 81.71%, PWMA = 90.24%, OPS = 90.25%, "
        "OVR = 82.64%, and SAI = 83.40%.",
    )

    table1_headers = ["Architecture", "N", "MTA", "PWMA", "OPS", "OVR", "SAI", "ReID", "PVR"]
    table1_rows = [
        ["Alibaba Wanx", "3", "89.05", "99.89", "100.0", "100.0", "98.13", "0.98", "0.00"],
        ["Tencent Hunyuan", "3", "85.95", "100.0", "100.0", "100.0", "88.95", "—", "0.00"],
        ["StepFun StepVideo", "2", "89.96", "98.36", "100.0", "75.00", "75.84", "0.88", "7.36"],
        ["THUDM CogVideo", "5", "85.40", "93.06", "100.0", "78.25", "71.10", "0.81", "20.28"],
        ["OpenAI Sora", "20", "81.54", "90.25", "90.87", "78.14", "87.39", "0.80", "50.40"],
        ["Google Veo3", "3", "86.10", "84.03", "66.67", "66.67", "98.02", "0.88", "5.00"],
        ["Veo / Gemini", "7", "80.55", "82.01", "88.00", "74.41", "58.11", "0.83", "104.57"],
        ["Kuaishou Kling", "4", "86.36", "78.36", "62.50", "88.75", "75.79", "0.77", "11.95"],
        ["Synthetic / CGI", "6", "66.71", "96.02", "100.0", "100.0", "100.0", "0.79", "6.47"],
        ["Overall (53)", "53", "81.71", "90.24", "90.25", "82.64", "83.40", "0.81", "—"],
    ]
    build_table(
        doc,
        "TABLE I: 53-VIDEO CROSS-ARCHITECTURE EVALUATION (STAGE 4B, % EXCEPT ReID & PVR /min)",
        table1_headers,
        table1_rows,
        col_widths_in=[0.84, 0.20, 0.29, 0.31, 0.29, 0.29, 0.28, 0.24, 0.26],
        size_pt=6.7,
    )

    add_formatted_paragraph(
        doc,
        "Key empirical observations from Table I highlight stark cross-engine divergence:",
        space_before_pt=2.0,
    )
    for title_b, body_t in [
        (
            "Tracking Continuity vs. Background Vanishing in Sora: ",
            "Across 20 clips, OpenAI Sora achieves solid tracking continuity (MTA = 81.54%, PWMA = "
            "90.25%, OPS = 90.87%), yet drops to 78.14% OVR with PVR = 50.40/min driven by "
            "secondary entities spontaneously vanishing (22 phantom events) or violating depth "
            "ordering (17 in-front rejections).",
        ),
        (
            "Post-Occlusion Persistence Collapse in Kling & High Violation Density in Veo/Gemini: ",
            "Kuaishou Kling attains strong raw detectability (MTA = 86.36%), yet drops to 62.50% "
            "OPS and 78.36% PWMA as tracked entities morph across interruptions. Google Veo/Gemini "
            "records the highest violation rate (104.57/min) alongside the lowest SAI (58.11%).",
        ),
        (
            "Architectural Stability in Wanx, Hunyuan & Deterministic CGI: ",
            "Alibaba Wanx (PWMA = 99.89%, OVR = 100.0%, PVR = 0.00/min, ReID = 0.98) and Tencent "
            "Hunyuan (PWMA = 100.0%, OVR = 100.0%, PVR = 0.00/min) exhibit near-flawless physical "
            "compliance, while Synthetic/CGI attains 100.0% OPS, 100.0% OVR, and 100.0% SAI despite "
            "moderate detector MTA (66.71%).",
        ),
    ]:
        add_mixed_paragraph(
            doc,
            [(f"• {title_b}", True, False), (body_t, False, False)],
            left_indent_in=0.10,
            space_after_pt=1.5,
        )

    add_formatted_paragraph(
        doc,
        "Table II preserves our diagnostic ablation demonstrating CLIP zero-shot semantic grounding, "
        "while Table III details per-architecture 3D Gate 1 occlusion counts and axial Z-depth "
        "dead-reckoning errors across all 8,990 evaluated frames (142 tracked 3D barrier occlusions, "
        "31 verified 3D scene occlusions, 49 in-front rejections, and 59 phantom vanishings, with "
        "mean depth residual |Z_obs - Z_hat| = 0.1679, median 0.1688).",
    )

    table2_headers = ["Challenge Sequence", "Model", "MTA%", "PWMA%", "OVR%", "SAI (Naive -> CLIP)"]
    table2_rows = [
        ["sora_car_mountain_road", "Sora", "76.9", "98.8", "100.0", "100.0% -> 100.0%"],
        ["stepvideo_cat_under_table", "StepVideo", "82.6", "99.8", "100.0", "14.8% -> 86.4%"],
        ["wanx_lion_morph_scale", "Wanx", "97.2", "100.0", "100.0", "10.0% -> 100.0%"],
        ["veo3_rabbit_in_front_flower", "Veo3", "71.3", "96.6", "100.0", "62.4% -> 86.2%"],
    ]
    build_table(
        doc,
        "TABLE II: CLIP ZERO-SHOT GROUNDING DIAGNOSTIC CONTRAST ON CHALLENGE SEQUENCES",
        table2_headers,
        table2_rows,
        col_widths_in=[0.95, 0.38, 0.28, 0.34, 0.28, 0.77],
        size_pt=6.4,
    )

    add_formatted_paragraph(
        doc,
        "Table II illustrates why entropy-gated CLIP verification is indispensable: in "
        "stepvideo_cat_under_table, cast table shadows caused the detector to misclassify a cat as "
        "'dog' in 98.9% of frames, depressing naive SAI to 14.8%; zero-shot CLIP confirmed the "
        "feline target (91.2% confidence), restoring grounded SAI to 86.4%. Similarly, in "
        "wanx_lion_morph_scale, open-vocabulary grounding lifted SAI from 10.0% to 100.0%.",
        space_before_pt=2.0,
    )

    table3_headers = ["Architecture", "N", "3D-Trk", "3D-Scn", "InFront", "Phantom", "dZ_err"]
    table3_rows = [
        ["Alibaba Wanx", "3", "0", "0", "0", "0", "0.02"],
        ["Tencent Hunyuan", "3", "0", "0", "0", "0", "—"],
        ["THUDM CogVideo", "5", "7", "4", "6", "6", "0.19"],
        ["StepFun StepVideo", "2", "1", "0", "1", "1", "0.19"],
        ["OpenAI Sora", "20", "36", "18", "17", "22", "0.18"],
        ["Google Veo3", "3", "0", "0", "2", "1", "0.02"],
        ["Veo / Gemini", "7", "92", "5", "22", "27", "0.19"],
        ["Kuaishou Kling", "4", "6", "1", "1", "2", "0.04"],
        ["Synthetic / CGI", "6", "0", "3", "0", "0", "0.25"],
        ["Overall (53)", "53", "142", "31", "49", "59", "0.168"],
    ]
    build_table(
        doc,
        "TABLE III: 3D OCCLUSION DIAGNOSTICS & AXIAL DEPTH ERROR (STAGE 4B, ALL 53 VIDEOS)",
        table3_headers,
        table3_rows,
        col_widths_in=[0.92, 0.22, 0.38, 0.38, 0.38, 0.38, 0.34],
        size_pt=6.7,
    )

    add_formatted_paragraph(
        doc,
        "Finally, Table IV compares all three framework generations. Across the shared 25-video "
        "subset, adding Stage 3, 4A, and 4B boosts MTA (+4.02 percentage points: 75.63% -> 79.65%) "
        "and SAI (+6.54 points: 76.92% -> 83.46%) while uncovering 20 in-front depth violations "
        "previously hidden in 2D. Across all 53 videos, upgrading from Stage 3+4A (planar 2D "
        "velocity) to Stage 4B (full 6D kinematics) elevates mean OVR by +5.48 percentage points "
        "(77.16% -> 82.64%), nearly doubles sustained 3D scene occlusion recoveries (16 -> 31, +93.8%), "
        "cuts false phantom vanishing attributions by 20.3% (74 -> 59), and lifts CGI/Synthetic OVR "
        "from 83.33% to 100.00%—driven by dramatic single-clip gains including TESTBALL.mp4 "
        "(0.0% -> 100.0%), sora_a_bird_is_behind_a_tree (50.0% -> 100.0%), "
        "cogvideo_man_playing_basketball (55.56% -> 88.89%), gemini_balloons (60.0% -> 86.67%), "
        "and sora_in_an_ancient_city (66.67% -> 80.95%).",
        space_before_pt=2.5,
    )

    table4_headers = ["Pipeline Generation", "N", "MTA%", "OVR%", "SAI%", "3D-Scn", "InFr", "Phan"]
    table4_rows = [
        ["Phase-1 2D Baseline", "25", "75.63", "84.32", "76.92", "0", "0", "14"],
        ["Stage 4B (Shared Sub.)", "25", "79.65", "81.58", "83.46", "9", "20", "24"],
        ["Stage 3+4A (2D Kin.)", "53", "81.69", "77.16", "83.40", "16", "54", "74"],
        ["Stage 4B (Full 3D Kin.)", "53", "81.71", "82.64", "83.40", "31", "49", "59"],
    ]
    build_table(
        doc,
        "TABLE IV: 3-GENERATION ARCHITECTURAL ABLATION (25-VIDEO & 53-VIDEO BENCHMARKS)",
        table4_headers,
        table4_rows,
        col_widths_in=[0.96, 0.22, 0.34, 0.34, 0.34, 0.28, 0.26, 0.26],
        size_pt=6.7,
    )

    # ------------------------------------------------------------------
    # IX. DISCUSSION & DIAGNOSTIC FAILURE TAXONOMY
    # ------------------------------------------------------------------
    add_section_heading(doc, "IX. Discussion & Diagnostic Failure Taxonomy")
    add_mixed_paragraph(
        doc,
        [
            ("Decoupling Evaluator Errors from Generative Hallucinations: ", True, False),
            (
                "Naive tracking metrics distort physical evaluation. In low-contrast sequences "
                "(Synthetic/CGI baselines), detector jitter (sigma_J = 12.4 px initially; MTA = 53.4% "
                "across the 3 Phase-1 clips and 66.71% across all 6 CGI clips) reflects purely "
                "perceptual uncertainty. Under Stage 4B, however, our framework certifies flawless "
                "physical conservation across all 6 CGI baselines (OPS = 100.00%, OVR = 100.00%, SAI = "
                "100.00%), preventing detector limits from masquerading as physical hallucinations.",
                False,
                False,
            ),
        ],
        space_after_pt=2.0,
    )
    add_mixed_paragraph(
        doc,
        [
            ("Expanded Taxonomy of Physical Generative Failures: ", True, False),
            (
                "Our 3D analysis classifies generative anomalies into five recurring failure modes:",
                False,
                False,
            ),
        ],
        space_after_pt=1.5,
    )
    for num_t, mode_t in [
        (
            "1) Spontaneous Vanishing: ",
            "Entities de-materialize in unoccluded space (OVR < 100%, FSM state LOST; 59 phantom "
            "events across 53 videos), heavily concentrated in multi-object Sora and Veo/Gemini scenes.",
        ),
        (
            "2) In-Front Depth Violation (New in Stage 4A): ",
            "Objects vanish while strictly closer to the camera than a visually overlapping background "
            "obstacle (Z_obj <= Z_barrier; 49 violations caught across 53 clips).",
        ),
        (
            "3) Entity Morphing: ",
            "Entities survive occlusion but re-emerge with altered color, proportions, or texture "
            "(Delta E > 35.0, Delta AR > 0.35, or depressed OSNet similarity), prevalent in Kling.",
        ),
        (
            "4) Kinematic Teleportation: ",
            "Re-emergence occurs outside the predicted 3D dead-reckoning recovery cone "
            "(cos(theta) < 0.707), violating linear momentum conservation.",
        ),
        (
            "5) Boundary Non-Compliance: ",
            "Entities clip invisibly through solid barrier boundaries rather than entering occlusion "
            "behind edge surfaces (IoU = 0 at predicted contact).",
        ),
    ]:
        add_mixed_paragraph(
            doc,
            [(num_t, True, False), (mode_t, False, False)],
            left_indent_in=0.10,
            space_after_pt=1.5,
        )

    # ------------------------------------------------------------------
    # X. CONCLUSION & FUTURE DIRECTIONS
    # ------------------------------------------------------------------
    add_section_heading(doc, "X. Conclusion & Future Directions")
    add_formatted_paragraph(
        doc,
        "We formalized and extended a 3D Neuro-Kinematic Evaluation Framework to rigorously audit "
        "object permanence and physical commonsense in AI-generated videos. Integrating YOLOv8x-Worldv2 "
        "open-vocabulary detection, Norfair Kalman tracking, Depth-Anything-V2-Small monocular depth "
        "estimation, OSNet-x1.0 deep visual Re-ID, and a Persistent Cognitive Memory Bank with 6D "
        "[px, py, Z, vx, vy, vz] dead-reckoning and CLIP zero-shot verification, our system fulfills "
        "the Unified Four-Dimensional Accuracy Protocol (MTA, PWMA, 3D-OVR, SAI). Benchmarked across "
        "53 videos (8,990 frames) spanning 8 foundation models plus synthetic CGI simulations, Stage "
        "4B increases OVR to 82.64% (+5.48 points), doubles sustained 3D scene occlusion recoveries "
        "to 31, cuts phantom attributions by 20.3%, and reaches 100.0% OVR on CGI physics baselines. "
        "Future work will elevate relative inverse depth into metric SE(3) point-cloud world "
        "reconstruction and deploy 3D-OVR and PWMA signals as differentiable rewards for Direct "
        "Preference Optimization (DPO) to actively enforce physical commonsense during video "
        "diffusion training.",
        space_after_pt=3.0,
    )

    # ------------------------------------------------------------------
    # REFERENCES [1] - [17] (8 pt justified, hanging indent)
    # ------------------------------------------------------------------
    add_section_heading(doc, "References")
    refs = [
        '[1] K. Bernardin and R. Stiefelhagen, "Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics," EURASIP Journal on Image and Video Processing, vol. 2008, Article ID 246309, 10 pages, 2008.',
        '[2] Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, and X. Wang, "ByteTrack: Multi-Object Tracking by Associating Every Detection Box," in Proc. European Conference on Computer Vision (ECCV), pp. 1-21, 2022.',
        '[3] J. Piaget, The Construction of Reality in the Child. New York: Basic Books, 1954.',
        '[4] Z. Huang, Y. He, J. Yu, F. Zhang, C. Si, Y. Jiang, Y. Zhang, T. Wu, Q. Jin, N. N. Zheng, D. Lin, and B. Dai, "VBench: Comprehensive Benchmark Suite for Video Generative Models," in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 21743-21754, 2024.',
        '[5] Y. Cheng, X. Ding, and K. He, "TOC-Bench: A Benchmark for Temporal and Object Consistency in AI-Generated Videos," in Proc. Conference on Neural Information Processing Systems (NeurIPS), 2024.',
        '[6] Commission Internationale de l\'Eclairage, "Recommendations on Uniform Color Spaces, Color-Difference Equations, Psychometric Color Terms," CIE Publication No. 15, Paris, France, 1976.',
        '[7] P. Sundberg, T. Brox, M. Maire, P. Arbelaez, and J. Malik, "Occlusion Boundary Detection and Figure/Ground Assignment from Background Motion," in Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 2233-2240, 2011.',
        '[8] J. Feldman and P. D. Tremoulet, "Individuation of Moving Objects in Occlusion: Physical Kinematics and Temporal Continuity," Cognitive Psychology, vol. 53, no. 3, pp. 217-244, 2006.',
        '[9] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, et al., "Learning Transferable Visual Models From Natural Language Supervision," in Proc. International Conference on Machine Learning (ICML), pp. 8748-8763, 2021.',
        '[10] C. E. Shannon, "A Mathematical Theory of Communication," Bell System Technical Journal, vol. 27, no. 3, pp. 379-423, 1948.',
        '[11] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," in Proc. Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 3982-3992, 2019.',
        '[12] OpenAI, "Video Generation Models as World Simulators," OpenAI Research Technical Report, 2024.',
        '[13] Kuaishou Technology, "Kling: A High-Fidelity Video Generation Foundation Model with Physical Commonsense Prior," Technical Report, 2024.',
        '[14] Google DeepMind, "Veo: Generative High-Definition Video Model with Temporal Kinematics," Google Research, 2024.',
        '[15] Tencent AI Lab, "Hunyuan-Video: A Systematic Multi-Modal Video Foundation Model," Technical Report, 2024.',
        '[16] L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, and H. Zhao, "Depth Anything V2," in Proc. Advances in Neural Information Processing Systems (NeurIPS), 2024.',
        '[17] K. Zhou, Y. Yang, A. Cavallaro, and T. Xiang, "Omni-Scale Feature Learning for Person Re-Identification," in Proc. IEEE/CVF International Conference on Computer Vision (ICCV), pp. 3702-3712, 2019.',
    ]
    for ref in refs:
        add_formatted_paragraph(
            doc,
            ref,
            align=WD_ALIGN_PARAGRAPH.JUSTIFY,
            size_pt=8.0,
            space_before_pt=0.0,
            space_after_pt=1.5,
            line_spacing=1.02,
            left_indent_in=0.22,
            first_line_indent_in=-0.22,
        )

    try:
        doc.save(str(OUTPUT_PATH))
        print(f"Saved full updated IEEE paper to: {OUTPUT_PATH}")
    except PermissionError:
        fallback_path = ROOT / "Updated_Research_Paper_Object_Permanence_IEEE_Full.docx"
        doc.save(str(fallback_path))
        print(f"Primary file locked in Word; saved full updated IEEE paper to: {fallback_path}")


if __name__ == "__main__":
    main()
