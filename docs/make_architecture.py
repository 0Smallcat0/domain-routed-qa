"""Draws docs/architecture.svg.   python docs/make_architecture.py"""
from html import escape
from pathlib import Path

INK, SOFT, BLUE, ORANGE = "#1d2733", "#5b6775", "#1f5fa8", "#b4540a"
parts = []


def box(x, y, w, h, title, lines=(), stroke=INK, fill="#ffffff"):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
    top = y + h / 2 - 9 * len(lines) + 5
    parts.append(f'<text x="{x + w / 2}" y="{top}" class="t" fill="{stroke}">{escape(title)}</text>')
    for i, line in enumerate(lines):
        parts.append(f'<text x="{x + w / 2}" y="{top + 19 + 17 * i}" class="s">{escape(line)}</text>')


def arrow(*points, dashed=False):
    d = "M" + " L".join(f"{x} {y}" for x, y in points)
    parts.append(f'<path d="{d}" fill="none" stroke="{SOFT}" stroke-width="1.8" marker-end="url(#a)"'
                 + (' stroke-dasharray="5 4"' if dashed else "") + "/>")


# once per run
box(20, 20, 170, 74, "PDF corpus", ["text and tables,", "parallel workers"])
box(240, 20, 230, 74, "Index", ["BM25 + dense passages,", "document heads and names"])
arrow((190, 57), (238, 57))
# per question
box(20, 190, 130, 74, "Question")
box(200, 175, 190, 104, "Domain router", ["rules on the words", "and the documents;", "model if none fires"])
box(450, 135, 210, 74, "Facility path", ["hypothetical answer 0.7,", "40 or 56 passages graded"], BLUE, "#eef4fb")
box(450, 245, 210, 74, "Paper path", ["hypothetical answer 0.4,", "56 passages graded"], ORANGE, "#fdf3ea")
box(720, 175, 190, 104, "Graded relevance", ["P(Yes) per passage,", "keep P >= 0.1,", "strongest text last"])
box(970, 175, 190, 104, "Answer", ["calculator check,", "up to two revisions,", "quoted source line"])
box(200, 360, 190, 74, "Two thresholds", ["set by hand; decide none", "of 25 sample questions"])
box(720, 360, 440, 74, "Time governor", ["behind schedule: less grading and text, no model check or revision;", "extractive answers from 310 s before the one-hour limit"])
arrow((150, 227), (198, 227))
arrow((295, 94), (295, 173))
arrow((470, 57), (815, 57), (815, 173))
arrow((390, 227), (420, 227), (420, 172), (448, 172))
arrow((390, 227), (420, 227), (420, 282), (448, 282))
arrow((660, 172), (690, 172), (690, 227), (718, 227))
arrow((660, 282), (690, 282), (690, 227), (718, 227))
arrow((910, 227), (968, 227))
arrow((295, 360), (295, 281), dashed=True)
arrow((815, 360), (815, 281), dashed=True)
arrow((1065, 360), (1065, 281), dashed=True)

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 454" font-family="Segoe UI, Helvetica, Arial, sans-serif">
<title>Architecture: a domain router sends each question to the facility path or the paper path</title>
<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="{SOFT}"/></marker></defs>
<style>.t{{font-size:18px;font-weight:600;text-anchor:middle}}.s{{font-size:14px;fill:{SOFT};text-anchor:middle}}</style>
<rect width="1180" height="454" fill="#ffffff"/>
''' + "\n".join(parts) + "\n</svg>\n"
Path(__file__).with_name("architecture.svg").write_text(svg, encoding="utf-8", newline="\n")
