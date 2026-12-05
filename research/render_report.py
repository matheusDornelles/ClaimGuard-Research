"""Render the manuscript and the paired-bootstrap results figure."""
import csv
from pathlib import Path

import markdown
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf

ROOT = Path(__file__).resolve().parent


def plot_results(rows):
    rows = [row for row in rows if row["analysis"] == "primary"]
    fig, ax = plt.subplots(figsize=(7, 2.75), layout="constrained")
    ax.axvline(0, color="#718096", linewidth=0.9)
    for y, row in enumerate(rows):
        delta, low, high = [float(row[k]) for k in ("delta", "ci_low", "ci_high")]
        ax.plot([low, high], [y, y], color="#24586e", linewidth=1.5)
        ax.scatter(delta, y, s=21, color="#116b7a", zorder=3)
    ax.set_yticks(range(len(rows)), [f'{r["medium"].title()} · {r["generator"]}' for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Change in AUROC after adding local repetition")
    ax.grid(axis="x", alpha=.25)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=9)
    fig.savefig(ROOT / "results" / "delta.png", dpi=180)
    plt.close(fig)


def render(markup):
    css = """
    body { font-family: serif; font-size: 10.7pt; color: #17232e; line-height: 1.22; }
    h1, h2, h3 { font-family: sans-serif; color: #153546; }
    h1 { font-size: 28pt; line-height: 1.05; }
    h2 { font-size: 17pt; margin-top: 0.45em; }
    h3 { font-size: 12pt; }
    a { color: #116b7a; }
    table { width: 100%; border-collapse: collapse; font-size: 9pt; }
    th, td { border-bottom: 1px solid #d2dce1; padding: 3pt; }
    th { background: #eaf1f4; }
    img { width: 100%; }
    """
    page = pymupdf.Rect(0, 0, 612, 792)
    area = pymupdf.Rect(61, 55, 551, 735)
    output = ROOT / "CS500-preprint.pdf"
    with pymupdf.open() as doc:
        for section in markup.split("<!-- PAGE -->"):
            html = markdown.markdown(section, extensions=["tables"])
            story = pymupdf.Story(html=html, user_css=css, archive=pymupdf.Archive(str(ROOT)))
            with story.write_with_links(lambda *_: (page, area, None)) as section_pdf:
                doc.insert_pdf(section_pdf)
        doc.set_metadata({"title": "Does Local Repetition Generalize Across AI-Generated Media?",
                          "subject": "CS 500 Mini-PhD research manuscript"})
        for i, sheet in enumerate(doc, 1):
            sheet.draw_line((61, 750), (551, 750), color=(.76, .80, .83), width=.5)
            sheet.insert_text((61, 768), "CS 500     /     RESEARCH MANUSCRIPT", fontsize=8)
            sheet.insert_text((539, 768), str(i), fontsize=8)
        doc.save(output, garbage=4, deflate=True)


def render_slides(markup):
    css = """
    body { font-family: sans-serif; font-size: 19pt; color: #17232e; }
    h1 { color: #153546; font-size: 32pt; }
    strong { color: #116b7a; }
    th, td { border-bottom: 1px solid #d2dce1; padding: 5pt; }
    img { width: 470pt; }
    """
    page = pymupdf.Rect(0, 0, 720, 405)
    area = pymupdf.Rect(45, 22, 675, 372)
    with pymupdf.open() as deck:
        for slide in markup.split("<!-- PAGE -->"):
            html = markdown.markdown(slide, extensions=["tables"])
            story = pymupdf.Story(html=html, user_css=css, archive=pymupdf.Archive(str(ROOT)))
            with story.write_with_links(lambda *_: (page, area, None)) as section:
                if len(section) != 1:
                    raise ValueError("Slide content exceeds one page")
                deck.insert_pdf(section)
        for number, sheet in enumerate(deck, 1):
            sheet.insert_text((45, 387), f"CS 500  /  CLAIMGUARD                                     {number}",
                              fontsize=9, color=(.30, .40, .45))
        deck.save(ROOT / "CS500-defense.pdf", garbage=4, deflate=True)


if __name__ == "__main__":
    with (ROOT / "results" / "metrics.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    plot_results(rows)
    render((ROOT / "manuscript.md").read_text(encoding="utf-8"))
    render_slides((ROOT / "slides.md").read_text(encoding="utf-8"))
