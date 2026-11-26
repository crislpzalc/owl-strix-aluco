"""The patient report (pathology-report.pdf, at most 5 pages, text extractable), built from the prediction.

Layout designed by Hanae (Nov 15) on the clinical model: page 1 is a condensed summary, pages 2-5 hold the
explanations, and the pathologist keeps the final decision (a review checklist and a validation box that stays
unticked until a pathologist fills it in).
1. summary: case, result, clinical context, what the model relies on, conclusion, how to read the report
2. the slide with the contribution map, the strongest regions marked, and the analysis quality
3. tissue composition: each tissue type's share here, usual share, push on the risk, cohort association
4. the regions that push the risk up and down most, in context, with their tissue type
5. method, validation, transferability, limits, review checklist and validation box

Every sentence is a fixed template filled with numbers computed for this slide or taken from the training cohort
(report_reference.json, written by scripts/prepare_model_dir.py), so nothing is stated that the model or the data
did not produce. The report never says whether tissue is tumour: that is the pathologist's judgement, in context.
It only asks to read with care the types flagged as artefacts. Without tissue types (no tissue_types.npz) page 3
and the type sentences are left out. No grading or staging terms anywhere (concepts/README.md).
"""

import datetime
import io
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (HRFlowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

TOP = 6                  # regions shown on page 4 in each direction
TOP_SHARE = 0.1          # "strongest" patches: the 10% furthest from the median
WIDTH = 17.8 * cm        # text width
RED, BLUE = "#c0392b", "#2c5d9e"
GREY = colors.HexColor("#555555")
LIGHT = colors.HexColor("#f5f5f5")
GROUP_COLOURS = {"low": colors.HexColor("#d5ecd4"), "medium": colors.HexColor("#fbe7c6"),
                 "high": colors.HexColor("#f6d0cc")}

BASE = ParagraphStyle("base", fontName="Helvetica", fontSize=9.5, leading=12.5, alignment=TA_LEFT)
SMALL = ParagraphStyle("small", parent=BASE, fontSize=8, leading=10, textColor=GREY)
CASE = ParagraphStyle("case", parent=BASE, fontName="Helvetica-Bold", fontSize=20, leading=24, spaceAfter=2)
H1 = ParagraphStyle("h1", parent=BASE, fontName="Helvetica-Bold", fontSize=11.5, leading=14, textColor=GREY,
                    spaceBefore=8, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=BASE, fontName="Helvetica-Bold", fontSize=11.5, leading=14, spaceBefore=8,
                    spaceAfter=4)
H3 = ParagraphStyle("h3", parent=BASE, fontName="Helvetica-Bold", fontSize=10, leading=12.5, spaceBefore=5,
                    spaceAfter=2)
BIG = ParagraphStyle("big", parent=BASE, fontName="Helvetica-Bold", fontSize=15, leading=18)
CELL = ParagraphStyle("cell", parent=BASE, fontSize=7.8, leading=9.4)
BOX = ParagraphStyle("box", parent=BASE, fontSize=8.8, leading=11.5)
BULLET = ParagraphStyle("bullet", parent=BASE, leftIndent=10, bulletIndent=0, spaceAfter=2)


def pct_text(x):
    return f"{100 * x:.0f}%" if x >= 0.01 or x == 0 else "<1%"


def type_name(t, ref_types, in_sentence=False):
    """The reviewers' name of a type ('type 12 (not yet named)' without one), lower-cased inside a sentence."""
    name = ref_types[t]["name"] if ref_types and t in ref_types else ""
    if not name:
        return f"type {t} (not yet named)"
    return name[0].lower() + name[1:] if in_sentence and not name[:2].isupper() else name


def type_label(t, ref_types, in_sentence=False):
    """'Smooth muscle tissue (type 13)', or 'type 13 (not yet named)'."""
    name = type_name(t, ref_types, in_sentence)
    return name if name.startswith("type ") else f"{name} (type {t})"


def bold_type(t, ref_types):
    """'<b>smooth muscle tissue</b> (type 13)' for sentences."""
    name = type_name(t, ref_types, in_sentence=True)
    return f"<b>{escape(name)}</b>" if name.startswith("type ") else f"<b>{escape(name)}</b> (type {t})"


def min_gap(p):
    """Distance (level-0 pixels) between marked regions: 8 patches, or 4% of the slide's longer side if larger,
    so that their labels on the page-2 map do not overlap."""
    return max(8 * p.size0, 0.04 * max(p.level0))


def spread_out(order, coords, gap, n):
    """The first n patches of `order` that lie at least `gap` level-0 pixels from each other, so the marked
    regions show different places of the slide; closer ones are added only if there are not enough."""
    chosen = []
    for i in order:
        if all(np.abs(coords[i] - coords[j]).max() >= gap for j in chosen):
            chosen.append(i)
            if len(chosen) == n:
                return np.array(chosen)
    rest = [i for i in order if i not in chosen]
    return np.array(chosen + rest[:n - len(chosen)])


def build_report(case_name, p, slide_path, signed_grid, reference=None):
    """PDF bytes for one case. p: owl.predict.Prediction; signed_grid: contribution minus the slide's median
    on the patch grid (owl.heatmap.attribution_maps), for the map on page 2."""
    reference = reference or {}
    ref_types = {d["type"]: d for d in reference.get("tissue_types", [])}
    shift = p.contrib - np.median(p.contrib)
    order = np.argsort(shift)
    up, down = spread_out(order[::-1], p.coords, min_gap(p), TOP), spread_out(order, p.coords, min_gap(p), TOP)
    s = summary(p, shift, ref_types)

    story = page_summary(case_name, p, reference, ref_types, s)
    story += [PageBreak()] + page_map(p, signed_grid, up, down)
    if s is not None and ref_types:
        story += [PageBreak()] + page_types(s, ref_types)
    story += [PageBreak()] + page_regions(p, slide_path, up, down, ref_types)
    story += [PageBreak()] + page_method(p, shift, reference, ref_types)
    return render(story, case_name)


def build_failed_report(case_name, years, group):
    """One page when the analysis failed: says so plainly instead of describing a prediction."""
    story = header(case_name) + [
        Paragraph("<b>The automatic analysis of this slide failed.</b>", BASE), Spacer(1, 6),
        Paragraph(f"The values returned for this case ({years:.1f} years, group <i>{group}</i>) are neutral "
                  "placeholders (the cohort median and the middle group), not a prediction for this patient. "
                  "No heat map or tissue analysis could be produced. Please review the slide manually.", BASE)]
    return render(story, case_name)


def build_minimal_report(case_name, years, group, pct):
    """One page with the prediction only, if the full report could not be built (the outputs stay valid)."""
    story = header(case_name) + [
        Paragraph(f"Predicted time free of recurrence: <b>{years:.1f} years</b> (mean for patients with a "
                  f"similar predicted risk). Risk group: <b>{group}</b>. The risk is higher than "
                  f"{100 * pct:.0f}% of the development patients.", BASE), Spacer(1, 6),
        Paragraph("The detailed report (map, tissue types and regions) could not be generated for this slide; "
                  "the prediction and the heat map file are not affected.", BASE)]
    return render(story, case_name)


# ---------------------------------------------------------------------------------------------- numbers

def summary(p, shift, ref_types):
    """Per tissue type: share here, share of all the upward and downward push."""
    if p.types is None:
        return None
    k = max(max(ref_types) + 1 if ref_types else 0, int(p.types.max()) + 1)
    pos, neg = np.clip(shift, 0, None), np.clip(-shift, 0, None)
    rows = []
    for t in range(k):
        sel = p.types == t
        rows.append({"type": t, "share": float(sel.mean()),
                     "push_up": float(pos[sel].sum() / max(pos.sum(), 1e-12)),
                     "push_down": float(neg[sel].sum() / max(neg.sum(), 1e-12))})
    return rows


def unusual(row, ref):
    """'more' / 'less' if this slide's share is outside the 10th-90th percentile of the training patients."""
    if row["share"] > ref["share_p90"]:
        return "more"
    if row["share"] < ref["share_p10"]:
        return "less"
    return None


def main_types(s, key, n=2, at_least=0.1):
    """The types behind most of the upward or downward push (at least 10% each, at most n; the first anyway)."""
    ranked = sorted(s, key=lambda r: -r[key])
    chosen = [r for r in ranked[:n] if r[key] >= at_least]
    return chosen or ranked[:1]


def slide_mpp(p):
    return f"{p.mpp:.2f} µm/px ({'40x' if p.mpp < 0.35 else '20x' if p.mpp < 0.7 else '10x'})" if p.mpp else ""


# ------------------------------------------------------------------------------------------------ pages

def header(case_name, p=None, reference=None):
    reference = reference or {}
    meta = ["Exam H&amp;E radical prostatectomy slide" + (f", {slide_mpp(p)}" if p is not None and p.mpp else ""),
            f"Date {datetime.date.today():%d %b %Y}"]
    if reference.get("model_name"):
        meta.append(f"Model {escape(reference['model_name'])}")
    return [Paragraph(f"Report {escape(case_name)}", CASE),
            Paragraph("&nbsp;&nbsp;&nbsp;&nbsp;".join(meta), SMALL), Spacer(1, 3),
            HRFlowable(width="100%", thickness=0.5, color=GREY, spaceAfter=5),
            Paragraph("<b>Research prototype</b> · an aid to the pathologist's review, not a diagnosis", SMALL),
            Spacer(1, 4)]


def page_summary(case_name, p, reference, ref_types, s):
    cohort, groups = reference.get("cohort", {}), reference.get("groups", {})
    n_train, tau = cohort.get("patients"), cohort.get("tau_years")
    story = header(case_name, p, reference) + [Paragraph("Biochemical recurrence risk report", H1)]

    horizon = f" within the first {tau:.1f} years" if tau else ""
    result = Table([[Paragraph("Predicted time free of recurrence", SMALL), Paragraph("Risk group", SMALL),
                     Paragraph("Risk compared with training patients", SMALL)],
                    [Paragraph(f"{p.years:.1f} years", BIG), Paragraph(p.group, BIG),
                     Paragraph(f"higher than {100 * p.pct:.0f}%", BIG)],
                    [Paragraph(f"mean time without biochemical recurrence{horizon}, for patients with a similar "
                               "predicted risk", SMALL),
                     Paragraph(group_sentence(p.group, groups), SMALL),
                     Paragraph(f"of the {n_train} development patients" if n_train else
                               "of the development patients", SMALL)]],
                   colWidths=[WIDTH / 3] * 3)
    result.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, GREY), ("INNERGRID", (0, 0), (-1, -1), 0.3, GREY),
                                ("BACKGROUND", (1, 0), (1, -1), GROUP_COLOURS.get(p.group, colors.white)),
                                ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story += [result, Spacer(1, 8), risk_bar(p.pct, groups.get("cuts", [0.45, 0.8]))]

    story += [Paragraph("Clinical context", H2), boxed([
        "Not available in this research cohort: no PSA, stage, treatment or referral reason was given to the model. "
        "In practice, this context lets the pathologist place the model's outcome estimate against the patient's own "
        "clinical picture."])]

    story.append(Paragraph("What the model relies on", H2))
    story += [Paragraph(b, BULLET, bulletText="•") for b in drivers(p, s, ref_types)]

    story += [Paragraph("Conclusion", H2), Paragraph(conclusion(p, s, ref_types), BASE), Spacer(1, 8)]
    story.append(boxed([
        "<b>How to read this report.</b> Each analysed patch receives a contribution, and the predicted risk is their "
        "sum. Each contribution is compared with the slide's median patch: "
        f"<font color='{RED}'><b>red</b></font> raises the predicted risk, <font color='{BLUE}'><b>blue</b></font> "
        "lowers it. Tissue types were found automatically and named by reviewers with medical training; whether a "
        "tissue is tumour is left to the pathologist. The model received no grading or staging information. The "
        "review checklist is on page 5."]))
    return story


def group_sentence(group, groups):
    g = groups.get(group)
    if not g:
        return "one of three groups (low, medium, high)"
    return (f"in this group of the development cohort, {pct_text(g['recurrence_free_5y'])} were free of "
            f"recurrence at 5 years and {pct_text(g['recurrence_free_10y'])} at 10 years")


def drivers(p, s, ref_types):
    """Bullets on the tissue behind the prediction, only from numbers computed for this slide."""
    if s is None:
        return ["Tissue types are not available for this model; see the map and the regions on the next pages."]
    out = []
    for key, word, colour in (("push_up", "Upward (red)", RED), ("push_down", "Downward (blue)", BLUE)):
        rows = main_types(s, key)
        names = " and ".join(bold_type(r["type"], ref_types) for r in rows)
        shares = " and ".join(pct_text(r[key]) for r in rows)
        verb = "accounts for" if len(rows) == 1 else "account for"
        direction = "upward" if key == "push_up" else "downward"
        out.append(f"<font color='{colour}'>{word}:</font> {names} {verb} {shares} of the {direction} contribution.")
    for r in s:
        if ref_types.get(r["type"], {}).get("artefact") and r["share"] >= 0.05:
            name = bold_type(r["type"], ref_types)
            name = name[:3] + name[3].upper() + name[4:] if name.startswith("<b>") else name  # starts the sentence
            out.append(f"{name} makes up {pct_text(r['share'])} of the analysed patches "
                       "and should be read with care.")
    return out


def conclusion(p, s, ref_types):
    tail = " This describes the model's output and is not a diagnosis."
    if s is None:
        return f"The model places this slide in the <b>{p.group}-risk</b> group.{tail}"
    up, down = main_types(s, "push_up", 1)[0]["type"], main_types(s, "push_down", 1)[0]["type"]
    if p.group == "high":
        why = f", mainly through <b>type {up}</b> patches"
    elif p.group == "low":
        why = f"; the strongest downward contributions come from <b>type {down}</b> patches"
    else:
        why = (f": upward contributions come mainly from <b>type {up}</b> patches and downward ones from "
               f"<b>type {down}</b> patches")
    return f"The model places this slide in the <b>{p.group}-risk</b> group{why}.{tail}"


def page_map(p, signed_grid, up, down):
    from owl.heatmap import preview

    story = [Paragraph("Where the prediction comes from", H2),
             Paragraph("Blue marks areas that pull the predicted risk down; red marks areas that push it up. Darker "
                       "colour means a larger difference from the slide's typical patch. Numbered circles mark the "
                       f"six strongest regions in each direction (R1 to R{len(up)}, B1 to B{len(down)}), at least "
                       f"{min_gap(p) / p.size0 * 0.112:.1f} mm apart; they are examined on page 4.", BASE),
             Spacer(1, 6)]
    if p.thumb is None:
        story.append(Paragraph("No low-resolution image of the slide was available.", BASE))
    else:
        scale = p.thumb.shape[1] / p.level0[0]
        img = preview(p.thumb, signed_grid, p.size0 * scale)
        if max(img.size) > 1600:
            img.thumbnail((1600, 1600))
            scale *= img.width / (p.thumb.shape[1])
        draw = ImageDraw.Draw(img)
        radius = max(6, int(max(img.size) / 90))
        font = ImageFont.load_default(size=int(radius * 1.8))
        for prefix, idx, colour in (("R", up, (192, 57, 43)), ("B", down, (44, 93, 158))):
            for n, i in enumerate(idx, 1):
                x = (p.coords[i, 0] + p.size0 / 2) * scale
                y = (p.coords[i, 1] + p.size0 / 2) * scale
                draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=colour,
                             width=max(2, radius // 3))
                draw.text((x + radius + 2, y - radius * 1.2), f"{prefix}{n}", fill=colour, font=font,
                          stroke_width=2, stroke_fill=(255, 255, 255))
        story += [fit_image(img, WIDTH, 16.5 * cm), Spacer(1, 4),
                  Paragraph(f"<font color='{BLUE}'><b>Blue</b></font>: pulls the predicted risk down"
                            f"&nbsp;&nbsp;&nbsp;&nbsp;<font color='{RED}'><b>Red</b></font>: pushes the predicted "
                            "risk up", BASE),
                  Paragraph("Colours are spread over neighbouring tissue for display. The values come from the "
                            "analysed patches only.", SMALL)]

    removed = 1 - p.n_clean / max(p.n_mask_tiles, 1)
    quality = (f"{p.n_mask_tiles:,} tissue patches (112 µm wide) lie in the tissue mask. {pct_text(removed)} were set "
               "aside as glass debris or surgical margin ink, because ink marks the resection margin. "
               f"{len(p.coords):,} of the remaining {p.n_clean:,} were analysed"
               + (", spread over the whole slide." if p.n_clean > len(p.coords) else "."))
    story += [Paragraph("Analysis quality", H2), Paragraph(quality, BASE)]
    story += [Paragraph(f"Note: {escape(note)}.", BASE) for note in p.notes]
    return story


def page_types(s, ref_types):
    story = [Paragraph("Tissue composition", H2),
             Paragraph("<b>Share here</b>: proportion of this slide's analysed patches that belong to each tissue type. "
                       "<b>Usual share</b>: middle 80% of development patients. <b>Push up / down</b>: share of the "
                       "upward (red) or downward (blue) contribution of this slide that comes from that type. "
                       "<b>Cohort HR</b>: hazard ratio of recurrence per standard deviation of the type's share in the "
                       "development cohort (95% interval). <b>q</b>: p-value after correction for 16 types. Cohort "
                       "associations are exploratory, not validated markers.", BASE), Spacer(1, 6)]
    header_row = ["Tissue type", "Share here", "Usual share", "Push up", "Push down", "Cohort HR (95% CI)", "q"]
    rows = [[Paragraph(f"<b>{h}</b>", CELL) for h in header_row]]
    shown = sorted(s, key=lambda r: -(r["push_up"] + r["push_down"]))
    for r in shown:
        ref = ref_types.get(r["type"], {})
        side = unusual(r, ref) if ref else None
        share = pct_text(r["share"]) + (f" ({side} than usual)" if side else "")
        cohort = (f"{ref['hazard_ratio_per_sd']:.2f} ({ref['hr_low_95']:.2f}–{ref['hr_high_95']:.2f})"
                  if ref else "")
        rows.append([Paragraph(escape(type_label(r["type"], ref_types)), CELL), Paragraph(share, CELL),
                     Paragraph(f"{pct_text(ref['share_p10'])}–{pct_text(ref['share_p90'])}" if ref else "", CELL),
                     Paragraph(f"<font color='{RED}'>{pct_text(r['push_up'])}</font>", CELL),
                     Paragraph(f"<font color='{BLUE}'>{pct_text(r['push_down'])}</font>", CELL),
                     Paragraph(cohort, CELL), Paragraph(f"{ref['q_value']:.3f}" if ref else "", CELL)])
    table = Table(rows, colWidths=[5.6 * cm, 2.6 * cm, 1.9 * cm, 1.4 * cm, 1.6 * cm, 2.9 * cm, 1.4 * cm],
                  repeatRows=1)
    style = [("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
             ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#cccccc")),
             ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for n, r in enumerate(shown, 1):
        ref = ref_types.get(r["type"], {})
        if ref and ref["q_value"] < 0.05:
            style.append(("BACKGROUND", (0, n), (-1, n), colors.HexColor("#efefef")))
    table.setStyle(TableStyle(style))
    story += [table, Spacer(1, 4),
              Paragraph("<b>Shaded rows</b>: tissue types whose share was associated with recurrence in the "
                        "development cohort after correction for 16 tests (q &lt; 0.05).", SMALL)]
    return story


def page_regions(p, slide_path, up, down, ref_types):
    import tiffslide

    from owl.tiling import read_patch

    story = [Paragraph("The regions that weigh most", H2),
             Paragraph("Each image shows one analysed patch (green square, 112 µm) inside a region three times wider. "
                       "Below each image: its position on the slide (level-0 pixels, top-left corner) and its tissue "
                       f"type. <font color='{RED}'><b>R</b></font> = pushes the predicted risk up most; "
                       f"<font color='{BLUE}'><b>B</b></font> = pulls it down most. "
                       "Contributions are relative to the typical patch of this slide.", BASE),
             Paragraph("Check each patch against its type name: does the tissue look like the description?", SMALL),
             Spacer(1, 4)]
    size = 4.0 * cm
    with tiffslide.TiffSlide(str(slide_path)) as slide:
        w, h = slide.dimensions
        for prefix, idx, title, colour in (("R", up, "Push the risk up", RED), ("B", down, "Pull the risk down", BLUE)):
            cells = []
            for n, i in enumerate(idx, 1):
                x, y = p.coords[i]
                side = 3 * p.size0
                x0 = int(min(max(x + p.size0 / 2 - side / 2, 0), max(w - side, 0)))
                y0 = int(min(max(y + p.size0 / 2 - side / 2, 0), max(h - side, 0)))
                img = read_patch(slide, x0, y0, side, 336)
                f = 336 / side
                ImageDraw.Draw(img).rectangle([(x - x0) * f, (y - y0) * f, (x - x0 + p.size0) * f,
                                               (y - y0 + p.size0) * f], outline=(0, 170, 0), width=3)
                label = type_label(int(p.types[i]), ref_types) if p.types is not None else ""
                cells.append([fit_image(img, size, size),
                              Paragraph(f"<font color='{colour}'><b>{prefix}{n}</b></font> · x {x:,}, y {y:,}<br/>"
                                        f"{escape(label)}", CELL)])
            grid = [[c[0] for c in cells[:3]], [c[1] for c in cells[:3]],
                    [c[0] for c in cells[3:]], [c[1] for c in cells[3:]]]
            grid = [row + [""] * (3 - len(row)) for row in grid if row]
            table = Table(grid, colWidths=[WIDTH / 3] * 3)
            table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "LEFT")]))
            story += [KeepTogether([Paragraph(f"<font color='{colour}'><b>{title}</b></font>", BASE), table])]
    return story


def page_method(p, shift, reference, ref_types):
    cohort, groups = reference.get("cohort", {}), reference.get("groups", {})
    story = [Paragraph("About this analysis", H2), Paragraph("Method", H3), Paragraph(
        "Patches of 224 × 224 pixels (0.5 µm per pixel) inside the tissue mask; glass debris and surgical margin ink "
        "are excluded. Each patch is described by a frozen pathology foundation model (UNI2-h). A multiple-instance "
        "model trained on time to recurrence gives each patch a contribution. The risk is exactly the sum of these "
        "contributions.", BASE)]
    if cohort:
        g = "; ".join(f"{name} {groups[name]['patients']}, {pct_text(groups[name]['recurrence_free_5y'])} free of "
                      f"recurrence at 5 years" for name in ("low", "medium", "high") if name in groups)
        faith = reference.get("faithfulness_top10_vs_random")
        story += [Paragraph("Development and validation", H3), Paragraph(
            f"{cohort['patients']} prostatectomy patients: {cohort['recurrences']} recurrences, median follow-up "
            f"{cohort['median_follow_up_years']:.1f} years. Five-fold cross-validation C-index: "
            f"{cohort['cindex_cv_mean']:.3f} ± {cohort['cindex_cv_std']:.3f} (0.5 = chance, 1 = perfect). The group "
            f"cut-offs were set on this same cohort, so the group figures ({g}) are not an independent validation."
            + (f" In a test on extracted features, not yet on images, removing the 10% most influential patches "
               f"changed the predicted risk {faith:.0f} times more than removing random patches." if faith else ""),
            BASE)]
    story += [Paragraph("Transferability", H3), Paragraph(
        "The approach is not specific to prostate. It needs only patient-level outcome data and no pathologist "
        "annotation, so it could be applied to other cancers and organs. This has not been tested here: applying it "
        "requires re-deriving the model, its tissue types and cut-offs, and validating them externally, on another "
        "centre, scanner or staining protocol.", BASE), Paragraph("Limits", H3)]
    story += [Paragraph(x, BULLET, bulletText="•") for x in (
        "Single-centre cohort, no external validation. No clinical data (PSA, stage) was used.",
        "The predicted time is an average for patients with a similar risk, not a date for this patient.",
        "Tissue associations are exploratory, not adjusted for other pathological findings or tumour volume. Tissue "
        "shares add up to 100% per slide, so hazard ratios are not independent.",
        "Contributions show what the model uses, not what causes recurrence.",
        "Unusual staining, little tissue or many artefacts may reduce reliability.")]
    story += [Paragraph("Research use only", H3), Paragraph(
        "An aid to the pathologist's review. It is not a diagnostic device, does not replace the pathologist's "
        "assessment, and must be read with the slide and the clinical information.", BASE), Spacer(1, 6)]

    flags = [f"artefacts set aside: {pct_text(1 - p.n_clean / max(p.n_mask_tiles, 1))}"]
    if ref_types:
        unnamed = [str(t) for t, d in sorted(ref_types.items()) if not d["name"]]
        flags.append("tissue types without a name: " + (", ".join(unnamed) if unnamed else "none"))
    artefact = [t for t, d in ref_types.items() if d.get("artefact")]
    if p.types is not None and artefact:
        strongest = np.argsort(-np.abs(shift))[:max(1, int(TOP_SHARE * len(shift)))]
        flags.append("artefact-type tissue among the 10% strongest patches: "
                     + pct_text(float(np.isin(p.types[strongest], artefact).mean())))
    items = ("The highlighted patches (red and blue) show the tissue described by their type name.",
             "The tissue on this slide is covered by the model's tissue types.",
             "Artefacts (debris, unusual staining, margin ink) do not drive the highlighted patches.",
             "I reviewed the main drivers of the prediction on this slide and find them relevant for this patient. "
             "(If not, note why below.)")
    checklist = Table([[Paragraph("<b>Review checklist (for the pathologist)</b>", BOX), ""]]
                      + [[tick_box(), Paragraph(x, BOX)] for x in items]
                      + [[Paragraph("<b>Flagged by the analysis for this slide:</b> " + "; ".join(flags) + ".", BOX),
                          ""]], colWidths=[0.6 * cm, WIDTH - 0.6 * cm])
    checklist.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, GREY), ("SPAN", (0, 0), (1, 0)),
                                   ("SPAN", (0, -1), (1, -1)), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 2),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    story += [checklist, Spacer(1, 6)]
    validation = Table([[Paragraph("<b>Not validated by a pathologist</b> until the box below is ticked.", BOX), ""],
                        [tick_box(), Paragraph("Reviewed and validated&nbsp;&nbsp;&nbsp; Date: ______________"
                                               "&nbsp;&nbsp;&nbsp; Reviewer: ______________", BOX)],
                        [Paragraph("Notes", SMALL), ""], [Spacer(1, 2.2 * cm), ""]],
                       colWidths=[0.6 * cm, WIDTH - 0.6 * cm])
    validation.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, GREY), ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                                    ("SPAN", (0, 0), (1, 0)), ("SPAN", (0, 2), (1, 2)), ("SPAN", (0, 3), (1, 3)),
                                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                    ("LINEABOVE", (0, 2), (-1, 2), 0.4, GREY), ("LEFTPADDING", (0, 0), (-1, -1), 7),
                                    ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(KeepTogether([validation]))
    return story


# ---------------------------------------------------------------------------------------------- helpers

def risk_bar(pct, cuts):
    """Horizontal bar: the three groups along the training risk percentiles, a marker at this patient."""
    width, height = WIDTH, 1.5 * cm
    d = Drawing(width, height)
    x0, bar_w, y, bar_h = 0.2 * cm, width - 0.4 * cm, 0.55 * cm, 0.45 * cm
    edges = [0, *cuts, 1]
    for (a, b), name in zip(zip(edges[:-1], edges[1:]), ("low", "medium", "high")):
        d.add(Rect(x0 + a * bar_w, y, (b - a) * bar_w, bar_h, fillColor=GROUP_COLOURS[name], strokeColor=GREY,
                   strokeWidth=0.4))
        d.add(String(x0 + (a + b) / 2 * bar_w, y + 0.13 * cm, name, fontName="Helvetica", fontSize=7.5,
                     textAnchor="middle", fillColor=GREY))
    mx = x0 + float(np.clip(pct, 0, 1)) * bar_w
    d.add(Polygon([mx, y + bar_h + 0.05 * cm, mx - 0.18 * cm, y + bar_h + 0.42 * cm, mx + 0.18 * cm,
                   y + bar_h + 0.42 * cm], fillColor=colors.black, strokeColor=colors.black))
    d.add(Line(mx, y - 0.05 * cm, mx, y + bar_h, strokeColor=colors.black, strokeWidth=1.2))
    d.add(String(x0, 0.05 * cm, "lower risk", fontName="Helvetica", fontSize=7, fillColor=GREY))
    d.add(String(x0 + bar_w, 0.05 * cm, "higher risk", fontName="Helvetica", fontSize=7, fillColor=GREY,
                 textAnchor="end"))
    d.add(String(x0 + bar_w / 2, 0.05 * cm, "risk percentile among the development patients", fontName="Helvetica",
                 fontSize=7, fillColor=GREY, textAnchor="middle"))
    return d


def tick_box():
    """An empty square to tick by hand (drawn, so it shows in every PDF viewer)."""
    d = Drawing(9, 11)
    d.add(Rect(0, 1, 8, 8, fillColor=colors.white, strokeColor=colors.black, strokeWidth=0.7))
    return d


def boxed(paragraphs, background=LIGHT):
    t = Table([[Paragraph(x, BOX)] for x in paragraphs], colWidths=[WIDTH])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, GREY), ("BACKGROUND", (0, 0), (-1, -1), background),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def fit_image(img, max_w, max_h):
    """A PIL image as a JPEG flowable that fits in max_w x max_h points."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    longest = 1600
    if max(img.size) > longest:
        img = img.copy()
        img.thumbnail((longest, longest), PILImage.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    ratio = min(max_w / img.width, max_h / img.height)
    return Image(buf, width=img.width * ratio, height=img.height * ratio)


def numbered_canvas(case_name):
    """A canvas that writes the footer once all pages are known, so it can say 'page 2 / 5'."""
    class NumberedCanvas(Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._pages = []

        def showPage(self):
            self._pages.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            for n, state in enumerate(self._pages, 1):
                self.__dict__.update(state)
                self.saveState()
                self.setStrokeColor(colors.HexColor("#cccccc"))
                self.line(1.6 * cm, 1.35 * cm, A4[0] - 1.6 * cm, 1.35 * cm)
                self.setFont("Helvetica", 7.5)
                self.setFillColor(GREY)
                self.drawString(1.6 * cm, 1.0 * cm, f"{case_name} · research prototype, not a diagnosis")
                self.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"page {n} / {len(self._pages)}")
                self.restoreState()
                super().showPage()
            super().save()

    return NumberedCanvas


def render(story, case_name):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.4 * cm,
                            bottomMargin=1.6 * cm, title=f"Biochemical recurrence risk report - {case_name}",
                            author="OWL challenge research prototype")
    doc.build(story, canvasmaker=numbered_canvas(case_name))
    return buf.getvalue()
