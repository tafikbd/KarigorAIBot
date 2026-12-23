"""Model Markdown -> Telegram HTML, split so that no tag is ever cut in half."""
import html
import re


def split_markdown(text, limit=3000):
    parts, buf, size, fence = [], [], 0, None
    for line in (text or " ").split("\n"):
        for i in range(0, max(1, len(line)), limit):
            piece = line[i:i + limit]
            if buf and size + len(piece) + 1 > limit:
                parts.append("\n".join(buf + (["```"] if fence is not None else [])))
                buf = [fence] if fence is not None else []
                size = sum(len(x) + 1 for x in buf)
            buf.append(piece)
            size += len(piece) + 1
            if piece.lstrip().startswith("```"):
                fence = None if fence is not None else piece.strip()
    parts.append("\n".join(buf))
    return [p for p in parts if p.strip()] or [" "]


def _inline(line):
    codes = []

    def keep(m):
        codes.append(f"<code>{html.escape(m[1], quote=False)}</code>")
        return f"\x00{len(codes) - 1}\x00"

    line = re.sub(r"`([^`\n]+)`", keep, line)
    line = html.escape(line, quote=False)
    line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
    line = re.sub(r"\[([^\]]+)\]\((https?://[^\s)\"]+)\)", r'<a href="\2">\1</a>', line)
    return re.sub("\x00(\\d+)\x00", lambda m: codes[int(m[1])], line)


def to_html(text):
    out, code, header = [], None, None
    for line in re.sub(r"【[^】]*】", "", text).split("\n"):
        s = line.strip()
        if s.startswith("```"):
            if code is None:
                code = []
            else:
                out.append("<pre>" + html.escape("\n".join(code), quote=False) + "</pre>")
                code = None
            continue
        if code is not None:
            code.append(line)
            continue
        if len(s) > 1 and s.startswith("|") and s.endswith("|"):  # tables are unreadable on a phone
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            if header is None:
                header = cells
                out.append("<b>" + " · ".join(_inline(c.replace("**", "")) for c in cells) + "</b>")
            else:
                out.append("▪️ " + "\n   ".join(_inline(c) for c in cells if c))
            continue
        header = None
        m = re.match(r"#{1,6}\s+(.*)", s)
        if m:
            out.append("🔹 <b>" + _inline(m[1].replace("**", "")) + "</b>")
        elif re.fullmatch(r"-{3,}|\*{3,}", s):
            out.append("━━━━━━━━━━")
        else:
            out.append(_inline(re.sub(r"^(\s*)[-*]\s+", r"\1• ", line)))
    if code is not None:
        out.append("<pre>" + html.escape("\n".join(code), quote=False) + "</pre>")
    return "\n".join(out)
