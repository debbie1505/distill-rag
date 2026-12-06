"""Read a resume into plain text for review: LaTeX (.tex), Markdown or plain text.

LaTeX is converted with a small brace-aware parser instead of regexes, because
resume templates nest commands (`\\href{...}{\\underline{...}}`). Unknown
commands are dropped but their text is kept, so most templates come out
readable. Phone numbers and emails are redacted before anything leaves the
machine: the review doesn't need them.
"""

from __future__ import annotations

import re
from pathlib import Path


class ResumeError(ValueError):
    pass


# command -> how many brace arguments it takes and what to output
_KEEP_LAST = {"href": 2}  # \href{url}{text} -> text
_KEEP = {"textbf", "textit", "emph", "underline", "textsc", "texttt", "mbox", "text", "small", "normalsize"}
_DROP_WITH_ARGS = {"vspace": 1, "hspace": 1, "label": 1, "setlength": 2, "addtolength": 2, "input": 1,
                   "begin": 1, "end": 1, "color": 1, "titlerule": 0, "newpage": 0, "pagebreak": 0}
_SYMBOLS = {"textasciitilde": "~", "textbar": "|", "ldots": "...", "LaTeX": "LaTeX", "TeX": "TeX",
            "textendash": "–", "textemdash": "—", "quad": " ", "qquad": " ", "item": "\n"}
_ESCAPES = {"&": "&", "%": "%", "$": "$", "#": "#", "_": "_", "{": "{", "}": "}", "\\": "\n", " ": " ", ",": " "}


def _group(s: str, i: int, open_: str = "{", close: str = "}") -> tuple[str, int] | None:
    """If s[i:] (after spaces) starts a group, return (inside, index after it)."""
    j = i
    while j < len(s) and s[j] in " \t":
        j += 1
    if j >= len(s) or s[j] != open_:
        return None
    depth, k = 0, j
    while k < len(s):
        c = s[k]
        if c == "\\":
            k += 2
            continue
        if c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return s[j + 1 : k], k + 1
        k += 1
    return s[j + 1 :], len(s)  # unbalanced: take the rest


def _args(s: str, i: int, n: int) -> tuple[list[str], int]:
    out = []
    opt = _group(s, i, "[", "]")  # skip one optional [..] argument
    if opt:
        i = opt[1]
    for _ in range(n):
        g = _group(s, i)
        if g is None:
            break
        out.append(g[0])
        i = g[1]
    opt = _group(s, i, "[", "]")
    if opt and n:
        i = opt[1]
    return out, i


def latex_to_text(src: str) -> str:
    body = src
    m = re.search(r"\\begin\{document\}(.*?)(\\end\{document\}|$)", src, re.S)
    if m:
        body = m.group(1)
    body = re.sub(r"(?<!\\)%.*", "", body)  # comments
    text = _convert(body)
    text = text.replace("``", '"').replace("''", '"').replace("---", "—").replace("--", "–")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _convert(s: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == "$":  # inline math: keep the content ($|$ is a separator in many templates)
            j = s.find("$", i + 1)
            j = len(s) if j < 0 else j
            out.append(_convert(s[i + 1 : j]))
            i = j + 1
            continue
        if c in "{}":
            i += 1
            continue
        if c == "~":
            out.append(" ")
            i += 1
            continue
        if c != "\\":
            out.append(c)
            i += 1
            continue
        # a command
        if i + 1 < len(s) and not s[i + 1].isalpha():
            out.append(_ESCAPES.get(s[i + 1], ""))
            i += 2
            continue
        m = re.match(r"[A-Za-z]+\*?", s[i + 1 :])
        name = m.group(0).rstrip("*")
        i += 1 + len(m.group(0))
        if name in _SYMBOLS:
            out.append(_SYMBOLS[name])
        elif name in _KEEP_LAST:
            args, i = _args(s, i, _KEEP_LAST[name])
            out.append(_convert(args[-1]) if args else "")
        elif name in _DROP_WITH_ARGS:
            _, i = _args(s, i, _DROP_WITH_ARGS[name])
        elif name == "section" or name == "subsection":
            args, i = _args(s, i, 1)
            out.append(f"\n\n{_convert(args[0]).strip().upper() if args else ''}\n")
        elif name.lower().endswith("item") and name != "item":  # \resumeItem{...}, \cvitem{...}
            args, i = _args(s, i, 1)
            out.append("\n- " + (_convert(args[0]).strip() if args else ""))
        elif name in _KEEP:
            pass  # the braces that follow are dropped, the text inside is kept
        else:
            # Unknown command, e.g. a template's \resumeOneLine{a}{b}{c}: keep every
            # brace argument right after it, joined with " | ", on its own line.
            args, j = [], i
            while (g := _group(s, j)) is not None:
                args.append(g[0])
                j = g[1]
            if args:
                out.append("\n" + " | ".join(_convert(a).strip() for a in args) + "\n")
                i = j
    return "".join(out)


def layout_notes(src: str) -> list[str]:
    """Facts about how a LaTeX resume looks that the plain text loses."""
    notes = []
    m = re.search(r"\\documentclass\[([^\]]*)\]", src)
    if m and (size := re.search(r"(\d+)pt", m.group(1))):
        notes.append(f"base font size {size.group(1)}pt")
    fonts = {"newtxtext": "Times", "mathptmx": "Times", "times": "Times", "helvet": "Helvetica (Arial-like)",
             "arial": "Arial", "lmodern": "Latin Modern", "charter": "Charter", "sourcesanspro": "Source Sans Pro",
             "roboto": "Roboto", "calibri": "Calibri"}
    found = [name for pkg, name in fonts.items() if re.search(r"\\usepackage(\[[^\]]*\])?\{[^}]*\b" + pkg + r"\b", src)]
    notes.append("font " + (found[0] if found else "Computer Modern (LaTeX default)"))
    return notes


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
_PHONE = re.compile(r"(\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}")


def redact(text: str) -> str:
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))


def load_resume(path: str | Path) -> tuple[str, list[str]]:
    """(plain text with contact details redacted, layout notes)."""
    path = Path(path)
    if not path.is_file():
        raise ResumeError(f"resume not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".pdf" or suffix == ".docx":
        raise ResumeError(f"{suffix} isn't supported yet: use the .tex source, or save the resume as .txt or .md")
    src = path.read_text(encoding="utf-8")
    if suffix == ".tex":
        text, notes = latex_to_text(src), layout_notes(src)
    else:
        text, notes = src.strip(), []
    if len(text.split()) < 50:
        raise ResumeError(f"{path} has almost no text after conversion; is it the right file?")
    return redact(text), notes
