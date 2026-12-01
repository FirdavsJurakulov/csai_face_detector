"""Create the four-page submission PDF from measured results and the student's notes."""

from collections import Counter
from io import BytesIO
from urllib.parse import urlsplit
import json
from xml.sax.saxutils import escape

from .protocol import KINDS

LABELS = {
    "real": "Live",
    "print": "Printed photo",
    "screen_photo": "Screen photo",
    "video_replay": "Video replay",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def required_text(details, key):
    value = details.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Complete {key!r} in the report details file.")
    return value.strip()


def percentage(value):
    return "Unavailable" if value is None else f"{value:.1%}"


def generate(args):
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:
        raise ValueError("Install reportlab to generate the submission PDF.") from exc

    training, test, details = read_json(args.training), read_json(args.test), read_json(args.details)
    setup = training["training_settings"]
    if test["split"] != "test" or setup["dataset_manifest_sha256"] != test["dataset_manifest_sha256"]:
        raise ValueError("Use the training and held-out test JSON files from the same run.")
    name, student_id, repo = (required_text(details, field) for field in ("name", "student_id", "github"))
    if not repo.startswith(("https://github.com/", "https://www.github.com/")):
        raise ValueError("Enter the GitHub repository HTTPS URL in the details file.")
    collection = required_text(details, "collection")
    ethics = required_text(details, "ethics")
    failures = details.get("failures")
    if not isinstance(failures, list) or not 2 <= len(failures) <= 3:
        raise ValueError("Provide two or three observed failure cases.")
    ai = required_text(details, "ai_disclosure")

    body = ParagraphStyle("Body", fontName="Helvetica", fontSize=10.25, leading=14.5, spaceAfter=8)
    lead = ParagraphStyle("Lead", parent=body, fontSize=12, leading=16, textColor=colors.HexColor("#28533c"))
    title = ParagraphStyle("Title", parent=body, fontName="Helvetica-Bold", fontSize=24, leading=29, spaceAfter=8)
    heading = ParagraphStyle(
        "Heading", parent=body, fontName="Helvetica-Bold", fontSize=14.5, leading=18,
        alignment=TA_LEFT, spaceBefore=12, spaceAfter=6, keepWithNext=True,
        textColor=colors.HexColor("#20412e"),
    )
    story = []

    def paragraph(text, style=body):
        for part in text.split("\n\n"):
            story.append(Paragraph(escape(part.strip()).replace("\n", "<br/>"), style))

    def table(rows, widths):
        content = [[Paragraph(escape(str(cell)), body) for cell in row] for row in rows]
        grid = Table(content, colWidths=widths, hAlign="LEFT", repeatRows=1)
        grid.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce9df")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6f3")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
            ("LINEBELOW", (0, 0), (-1, 0), 0.45, colors.HexColor("#91a997")),
        ]))
        story.extend([grid, Spacer(1, 6)])

    paragraph("CSAI-3210 · Assignment 2", lead)
    paragraph("Face liveness detection", title)
    paragraph(f"{name} · {student_id}\n{repo}")
    paragraph("Data collection and split", heading)
    paragraph(collection)
    records = [["Split and source", "People / groups", "Live clips / crops", "Fake clips / crops"]]
    totals = Counter()
    for split, sources in training["source_counts"].items():
        for source, values in sources.items():
            clips, crops = values["presentations_by_type"], values["crops_by_type"]
            real_clips, real_crops = clips.get("real", 0), crops.get("real", 0)
            fake_clips = sum(clips.get(kind, 0) for kind in KINDS[1:])
            fake_crops = sum(crops.get(kind, 0) for kind in KINDS[1:])
            records.append([f"{split.capitalize()} / {source}", values.get("people", values.get("sample_groups", 0)),
                            f"{real_clips} / {real_crops}", f"{fake_clips} / {fake_crops}"])
            if source == "phone":
                totals.update({kind: crops.get(kind, 0) for kind in KINDS})
    table(records, [145, 75, 130, 130])
    paragraph("Phone crops across splits. " + ", ".join(f"{LABELS[kind]} {totals[kind]}" for kind in KINDS) + ".")

    sources = {}
    for row in training.get("supplemental_sources", []):
        repository = urlsplit(row["url"]).path.split("/resolve/", 1)[0]
        sources["https://huggingface.co" + repository] = f"{row['publisher']} ({row['license']})"
    if sources:
        paragraph("Training supplement sources:")
        for url, credit in sources.items():
            paragraph(f"{credit} ? {url}")

    paragraph("Model and training", heading)
    paragraph(
        f"OpenCV YuNet cropped faces to 224 × 224 RGB. MobileNetV3-Small used TorchVision "
        f"{setup['weights']} weights and a new two-logit REAL/FAKE layer. "
        f"The head-only phase froze the other pretrained parameters for {setup['head_epochs']} epochs "
        f"at {setup['head_lr']:.2g}. The fine-tuning phase ran for {setup['finetune_epochs']} epochs "
        f"at {setup['finetune_lr']:.2g}, training the last {setup['finetune_feature_blocks']} feature blocks "
        "and the new layer while keeping BatchNorm running statistics fixed. Freezing early layers "
        "preserved generic visual features and limited how many weights a small dataset could fit. "
        f"AdamW used batch size {setup['batch_size']}, weight decay {setup['weight_decay']:.2g} and seed {setup['seed']}. "
        f"Balanced validation log loss selected epoch {setup['best_epoch']} ({setup['best_stage'].replace('_', ' ')})."
    )

    measured = test["metrics"]
    matrix = measured["confusion_matrix"]
    thresholds = training["validation_at_selected_threshold"]
    if measured["threshold_real"] != thresholds["threshold_real"]:
        raise ValueError("Training and evaluation used different thresholds.")
    paragraph("Held-out presentation results", heading)
    table([
        ["Ground truth", "Reported REAL", "Reported FAKE"],
        ["Real", matrix["actual_real"]["predicted_real"], matrix["actual_real"]["predicted_fake"]],
        ["Fake", matrix["actual_fake"]["predicted_real"], matrix["actual_fake"]["predicted_fake"]],
    ], [160, 160, 160])
    paragraph(
        f"Fake accepted as real among scored fakes: {percentage(measured['fake_accepted_rate_scored'])}. "
        f"Real rejected as fake among scored real presentations: {percentage(measured['real_rejected_rate_scored'])}. "
        f"Coverage: {percentage(measured['coverage'])}. Accuracy with missed decisions counted as errors: "
        f"{percentage(measured['accuracy_all_presentations'])}."
    )
    table(
        [["Condition", "Presentations", "Reported REAL", "Reported FAKE", "No answer"]] +
        [[LABELS[kind], row["total"], row["predicted_real"], row["predicted_fake"], row["no_decision"]]
         for kind, row in measured["by_kind"].items()],
        [116, 91, 91, 91, 91],
    )

    paragraph("Decision threshold", heading)
    paragraph(
        f"The system answered REAL at P(REAL) ≥ {measured['threshold_real']:.6f}. "
        f"The validation sweep minimized {setup['fake_accept_cost']:g} × the fake acceptance rate "
        "plus the real rejection rate. A bank has reason to assign a greater cost to accepting a fake "
        "because an impersonator could gain access to an account. A stricter threshold can increase rejection "
        "of genuine customers. The selected threshold was fixed before evaluating the held-out people."
    )

    paragraph("Observed failures", heading)
    for item in failures:
        if not isinstance(item, dict):
            raise ValueError("Each failure needs a case and its explanation.")
        paragraph(f"{required_text(item, 'case')}. {required_text(item, 'explanation')}")

    paragraph("Consent and risks", heading)
    paragraph(ethics)
    paragraph("AI coding assistance", heading)
    paragraph(ai)

    def page_number(canvas, document):
        if document.page > 4:
            raise ValueError("The report exceeds four pages. Shorten the collection, ethics or failure notes.")
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(colors.HexColor("#526858"))
        canvas.drawRightString(A4[0] - 49, 30, str(document.page))

    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, leftMargin=50, rightMargin=50, topMargin=43, bottomMargin=48,
        title="CSAI-3210 | Face liveness detection", author=name,
    )
    document.build(story, onFirstPage=page_number, onLaterPages=page_number)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output.getvalue())
    print(f"Saved submission PDF to {args.output}")
