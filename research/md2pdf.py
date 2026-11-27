"""Markdown report -> PDF: markdown-it-py to HTML, then headless Chrome prints it.

usage: python md2pdf.py report.md out.pdf ["subtitle line"]
"""
import html
import pathlib
import re
import subprocess
import sys
import tempfile

from markdown_it import MarkdownIt

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm;
        @bottom-center { content: counter(page); font: 9pt 'Segoe UI', sans-serif; color: #666; } }
@page :first { @bottom-center { content: ""; } }
html { font: 10.5pt/1.5 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; color: #1b1f23; }
body { margin: 0; }
h1 { font-size: 24pt; line-height: 1.2; margin: 0 0 4pt; }
h2 { font-size: 15pt; margin: 22pt 0 6pt; padding-bottom: 3pt; border-bottom: 1.2pt solid #2f5d8a;
     color: #1f3f5f; break-after: avoid; }
h3 { font-size: 12pt; margin: 14pt 0 4pt; color: #1f3f5f; break-after: avoid; }
h4 { font-size: 10.5pt; margin: 10pt 0 2pt; break-after: avoid; }
p { margin: 0 0 7pt; orphans: 3; widows: 3; }
ul, ol { margin: 0 0 7pt; padding-left: 18pt; }
li { margin-bottom: 2.5pt; }
a { color: #1a4f8b; text-decoration: none; overflow-wrap: break-word; }
code { font: 9pt Consolas, 'Courier New', monospace; background: #f1f3f5; padding: 0 2pt; border-radius: 2pt;
       overflow-wrap: break-word; }
pre { background: #f1f3f5; padding: 7pt 9pt; border-radius: 3pt; white-space: pre-wrap;
      break-inside: avoid; margin: 0 0 8pt; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 10pt; font-size: 9pt; line-height: 1.35; }
th, td { border: 0.6pt solid #c3c9d0; padding: 3.5pt 5pt; text-align: left; vertical-align: top;
         overflow-wrap: break-word; }
th { background: #e8eef5; }
tr { break-inside: avoid; }
thead { display: table-header-group; }
blockquote { margin: 0 0 8pt; padding: 5pt 10pt; border-left: 3pt solid #2f5d8a; background: #f5f8fb; }
blockquote p:last-child { margin-bottom: 0; }
.sub { color: #555; margin: 0 0 14pt; }
.toc { break-after: page; }
.toc ol { list-style: none; padding-left: 0; }
.toc li { margin-bottom: 4pt; }
.toc .l3 { padding-left: 14pt; font-size: 9.5pt; }
hr { border: 0; border-top: 0.6pt solid #c3c9d0; margin: 12pt 0; }
"""


def build_html(md_text, subtitle=""):
    md = MarkdownIt("commonmark").enable("table").enable("strikethrough")
    tokens = md.parse(md_text)
    toc, title, n = [], "", 0
    for i, tok in enumerate(tokens):
        if tok.type != "heading_open":
            continue
        text = "".join(c.content for c in tokens[i + 1].children or [] if c.type in ("text", "code_inline"))
        if tok.tag == "h1" and not title:
            title = text
        elif tok.tag in ("h2", "h3"):
            n += 1
            tok.attrSet("id", f"s{n}")
            toc.append((tok.tag, f"s{n}", text))
    body = md.renderer.render(tokens, md.options, {})
    sub = f'<p class="sub">{html.escape(subtitle)}</p>' if subtitle else ""
    toc_html = "".join(
        f'<li class="l{t[1]}"><a href="#{i}">{html.escape(x)}</a></li>' for t, i, x in toc if t == "h2"
    )
    toc_block = f'<div class="toc"><h2>Contents</h2><ol>{toc_html}</ol></div>' if toc_html else ""
    # the title and subtitle come first, then the contents list, then the rest
    body = re.sub(r"(<h1>.*?</h1>)", lambda m: m.group(1) + sub + "\x00", body, count=1, flags=re.S)
    head, _, rest = body.partition("\x00")
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
        f"<style>{CSS}</style></head><body>{head}{toc_block}{rest}</body></html>"
    )


def main():
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]).resolve()
    subtitle = sys.argv[3] if len(sys.argv) > 3 else ""
    page = pathlib.Path(tempfile.mkdtemp()) / "report.html"
    page.write_text(build_html(src.read_text(encoding="utf-8"), subtitle), encoding="utf-8")
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={out}", page.as_uri()],
        check=True, timeout=180,
    )
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
