"""Markdown -> safe HTML -> PDF, with Bangla support.

Backends: (1) headless Chromium: real shaping, selectable text;
(2) Pillow + libraqm: real shaping, pages are images (text not selectable).
"""
import base64
import html
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENGALI = re.compile("([\u0964\u0965\u0980-\u09ff\u200c\u200d]+)")
BANGLA_FONTS = [
    str(HERE / "fonts" / "NotoSansBengali-Regular.ttf"),
    "/system/fonts/NotoSansBengali-Regular.ttf",
    "/system/fonts/NotoSansBengali-VF.ttf",
    "/system/fonts/NotoSerifBengali-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
]
LATIN_FONTS = [
    "/system/fonts/Roboto-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
]


class PdfError(RuntimeError):
    pass


def find_font(candidates, env=None):
    for p in [os.environ.get(env or "", "")] + candidates:
        if p and Path(p).is_file():
            return p
    return None


def md_blocks(text):
    """Yield (kind, text). Supports headings, bullets, numbered lists, code fences, paragraphs."""
    code = False
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.strip().startswith("```"):
            code = not code
            continue
        if code:
            yield "code", line
        elif m := re.match(r"(#{1,3})\s+(.*)", line):
            yield f"h{len(m.group(1))}", m.group(2)
        elif m := re.match(r"\s*[-*]\s+(.*)", line):
            yield "li", m.group(1)
        elif m := re.match(r"\s*(\d+\.\s+.*)", line):
            yield "p", m.group(1)
        elif line.strip():
            yield "p", line


def to_html(markdown, title="Document"):
    def inline(s):
        s = html.escape(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)

    out, group = [], None
    for kind, text in md_blocks(markdown):
        want = {"li": "ul", "code": "pre"}.get(kind)
        if group and group != want:
            out.append(f"</{group}>")
            group = None
        if want and not group:
            out.append(f"<{want}>")
            group = want
        if kind == "code":
            out.append(html.escape(text))
        else:
            out.append(f"<{kind}>{inline(text)}</{kind}>")
    if group:
        out.append(f"</{group}>")

    face = ""
    custom = os.environ.get("BANGLA_FONT", "")
    if custom and Path(custom).is_file():
        data = base64.b64encode(Path(custom).read_bytes()).decode()
        face = f"@font-face{{font-family:OwnerBangla;src:url(data:font/ttf;base64,{data})}}"
    return (
        '<!doctype html><html lang="bn"><head><meta charset="utf-8">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        'style-src \'unsafe-inline\'; font-src data:">'
        f"<title>{html.escape(title)}</title><style>{face}@page{{size:A4;margin:18mm}}"
        "body{font-family:OwnerBangla,'Noto Sans Bengali','FreeSerif',sans-serif;line-height:1.6;font-size:12pt}"
        "pre{white-space:pre-wrap;background:#f2f2f2;padding:8px}</style></head><body>"
        + "\n".join(out) + "</body></html>"
    )


def chromium_pdf(html_text, out):
    exe = os.environ.get("CHROMIUM_PATH") or next(
        (p for n in ("chromium-browser", "chromium", "google-chrome") if (p := shutil.which(n))), None)
    if not exe:
        raise PdfError("Chromium not found")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "doc.html"
        src.write_text(html_text, encoding="utf-8")
        cmd = [exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
               f"--user-data-dir={tmp}/profile", f"--print-to-pdf={out}"]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            cmd.append("--no-sandbox")
        cmd.append(src.as_uri())
        env = {k: v for k, v in os.environ.items() if not re.search("KEY|TOKEN|SECRET|PASSWORD", k)}
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=90, env=env)
        except (subprocess.SubprocessError, OSError) as e:
            raise PdfError(f"Chromium failed: {type(e).__name__}") from None


def raster_pdf(markdown, out):
    try:
        from PIL import Image, ImageDraw, ImageFont, features
    except ImportError:
        raise PdfError("Pillow is not installed") from None
    has_bangla = bool(BENGALI.search(markdown))
    if has_bangla and not features.check("raqm"):
        raise PdfError("Pillow lacks libraqm, so Bangla would render incorrectly")
    bn_path = find_font(BANGLA_FONTS, "BANGLA_FONT")
    latin_path = find_font(LATIN_FONTS)
    if has_bangla and not bn_path:
        raise PdfError("No Bangla font found. Put NotoSansBengali-Regular.ttf in fonts/ or set BANGLA_FONT")
    layout = ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC
    cache = {}

    def font(bangla, size):
        path = bn_path if bangla else latin_path
        if (path, size) not in cache:
            cache[path, size] = (ImageFont.truetype(path, size, layout_engine=layout)
                                 if path else ImageFont.load_default(size))
        return cache[path, size]

    if has_bangla:
        f = font(True, 30)
        if bytes(f.getmask("\u0995")) == bytes(f.getmask("\U0010fffd")):
            raise PdfError("The selected font has no Bangla glyphs")

    def runs(s):
        return [(bool(BENGALI.fullmatch(r)), r) for r in BENGALI.split(s) if r]

    def width(s, size):
        return sum(font(b, size).getlength(r) for b, r in runs(s))

    W, H, M = 1240, 1754, 110
    pages, y = [], H

    def draw_line(s, size):
        nonlocal y
        step = int(size * 1.65)
        if y + step > H - M:
            pages.append(Image.new("L", (W, H), 255))
            y = M
        d, x = ImageDraw.Draw(pages[-1]), M
        for b, r in runs(s):
            d.text((x, y + size), r, font=font(b, size), fill=0, anchor="ls")
            x += font(b, size).getlength(r)
        y += step

    for kind, text in md_blocks(markdown):
        size = {"h1": 44, "h2": 36, "h3": 30, "code": 22}.get(kind, 25)
        text = text if kind == "code" else re.sub(r"\*\*|`", "", text)
        text = ("\u2022 " + text) if kind == "li" else text
        line = ""
        for token in re.findall(r"\S+\s*|\s+", text) or [" "]:
            if line and width(line + token, size) > W - 2 * M:
                draw_line(line, size)
                line = ""
            while width(token, size) > W - 2 * M:  # very long unbroken word
                cut = len(token) - 1
                while cut > 1 and width(token[:cut], size) > W - 2 * M:
                    cut -= 1
                draw_line(token[:cut], size)
                token = token[cut:]
            line += token
        draw_line(line, size)
    if not pages:
        draw_line(" ", 25)
    pages[0].save(out, "PDF", resolution=150, save_all=True, append_images=pages[1:])


def make_pdf(markdown, out, backend=None):
    """Write <out> (PDF) and a sibling .html. Returns the backend used."""
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    backend = backend or os.environ.get("PDF_BACKEND", "auto")
    page = to_html(markdown, out.stem)
    out.with_suffix(".html").write_text(page, encoding="utf-8")
    partial = out.with_name(out.stem + ".partial.pdf")
    errors = []
    for name, fn, arg in (("chromium", chromium_pdf, page), ("pillow", raster_pdf, markdown)):
        if backend not in ("auto", name):
            continue
        try:
            fn(arg, partial)
            if not partial.is_file() or partial.read_bytes()[:5] != b"%PDF-":
                raise PdfError("no valid PDF produced")
            partial.replace(out)
            return name
        except (PdfError, OSError) as e:
            errors.append(f"{name}: {e}")
        finally:
            partial.unlink(missing_ok=True)
    raise PdfError("; ".join(errors) or f"Unknown PDF_BACKEND {backend}")
