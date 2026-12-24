"""rapor/report.md -> rapor/report.pdf (A4), printed by the installed Edge or Chrome.

  pip install markdown
  python scripts/build_report.py
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
CSS = """
@page { size: A4; margin: 22mm 20mm; }
body { font: 11pt/1.4 "Times New Roman", serif; }
h1 { font-size: 19pt; text-align: center; margin: 0 0 14pt; }
h2 { font-size: 14pt; margin-top: 18pt; } h3 { font-size: 12pt; }
h2, h3 { break-after: avoid; }
h2:first-of-type { break-before: page; }          /* cover page */
h1 { padding-top: 45mm; }
h2:last-of-type ~ ol li { text-align: left; overflow-wrap: anywhere; }
p, li { text-align: justify; }
table { border-collapse: collapse; margin: 8pt auto; font-size: 8.5pt; line-height: 1.25; }
th, td { border: 0.5pt solid #888; padding: 2pt 5pt; text-align: left; } th { background: #eee; }
tr, img, pre { break-inside: avoid; }
img { display: block; margin: 8pt auto; max-width: 100%; max-height: 165mm; }
pre { font: 7.6pt/1.25 Consolas, monospace; background: #f5f5f5; padding: 5pt; }
code { font-family: Consolas, monospace; font-size: 88%; }
blockquote { border: 0.5pt solid #c60; padding: 2pt 8pt; margin: 8pt 0; }
"""


def browser():
    for base in (os.environ.get("ProgramFiles(x86)", ""), os.environ.get("ProgramFiles", "")):
        for exe in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
            if base and os.path.exists(os.path.join(base, exe)):
                return os.path.join(base, exe)
    return shutil.which("chromium") or shutil.which("google-chrome")


def main():
    src, pdf = ROOT / "rapor" / "report.md", ROOT / "rapor" / "report.pdf"
    body = markdown.markdown(src.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"])
    html = (f'<!doctype html><html lang="en"><meta charset="utf-8"><base href="{src.as_uri()}">'
            f"<title>Sudocheck report</title><style>{CSS}</style><body>{body}</body></html>")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([browser(), "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                        f"--user-data-dir={tmp}/profile", f"--print-to-pdf={pdf}", page.as_uri()],
                       check=True, timeout=100, capture_output=True)
    print("written", pdf)


if __name__ == "__main__":
    main()
