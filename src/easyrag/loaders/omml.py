"""Convert Office Math (OMML, the equations in Word files) to LaTeX.

Covers what equations are mostly made of: fractions, scripts, roots, sums and integrals,
delimiters, functions, accents, limits, matrices and equation arrays. Anything else keeps its
text, so nothing is lost, only less well formatted.
"""

from __future__ import annotations

from xml.etree import ElementTree as ET

_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"

# Unicode symbols Word writes, and their LaTeX commands.
_SYMBOLS = {
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta", "ε": r"\epsilon",
    "ζ": r"\zeta", "η": r"\eta", "θ": r"\theta", "ι": r"\iota", "κ": r"\kappa",
    "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu", "ξ": r"\xi", "π": r"\pi", "ρ": r"\rho",
    "σ": r"\sigma", "τ": r"\tau", "υ": r"\upsilon", "φ": r"\phi", "χ": r"\chi", "ψ": r"\psi",
    "ω": r"\omega", "Γ": r"\Gamma", "Δ": r"\Delta", "Θ": r"\Theta", "Λ": r"\Lambda",
    "Ξ": r"\Xi", "Π": r"\Pi", "Σ": r"\Sigma", "Φ": r"\Phi", "Ψ": r"\Psi", "Ω": r"\Omega",
    "≤": r"\leq", "≥": r"\geq", "≠": r"\neq", "≈": r"\approx", "≡": r"\equiv", "∝": r"\propto",
    "±": r"\pm", "∓": r"\mp", "×": r"\times", "÷": r"\div", "·": r"\cdot", "∞": r"\infty",
    "∂": r"\partial", "∇": r"\nabla", "∈": r"\in", "∉": r"\notin", "⊂": r"\subset",
    "⊆": r"\subseteq", "∪": r"\cup", "∩": r"\cap", "∀": r"\forall", "∃": r"\exists",
    "→": r"\to", "←": r"\leftarrow", "⇒": r"\Rightarrow", "⇔": r"\Leftrightarrow",
    "…": r"\ldots", "⋯": r"\cdots", "−": "-", "′": "'",
}  # fmt: skip

_NARY = {
    "∑": r"\sum", "∏": r"\prod", "∫": r"\int", "∬": r"\iint", "∭": r"\iiint", "∮": r"\oint",
    "⋃": r"\bigcup", "⋂": r"\bigcap",
}  # fmt: skip

_ACCENTS = {
    "̂": r"\hat", "̃": r"\tilde", "̇": r"\dot", "̈": r"\ddot",
    "⃗": r"\vec", "̅": r"\bar", "¯": r"\bar", "̌": r"\check",
}  # fmt: skip

_FUNCTIONS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh",
    "tanh", "log", "ln", "exp", "lim", "max", "min", "sup", "inf", "det", "arg", "deg", "gcd",
}  # fmt: skip

_DELIMITERS = {"{": r"\{", "}": r"\}", "": ".", "〈": r"\langle", "〉": r"\rangle", "|": "|"}


def omml_to_latex(node: ET.Element) -> str:
    """The LaTeX for an `m:oMath` element (or any part of one)."""
    return " ".join(_convert(node).split())


def _convert(node: ET.Element | None) -> str:
    if node is None:
        return ""
    return "".join(_element(child) for child in node)


def _arg(node: ET.Element, name: str) -> str:
    return _convert(node.find(f"{_M}{name}"))


def _property(node: ET.Element, path: str, default: str) -> str:
    """An `m:val` attribute below the element's properties, e.g. the character of an n-ary."""
    found = node.find(path.replace("m:", _M))
    if found is None:
        return default
    return found.get(f"{_M}val", default)


def _element(el: ET.Element) -> str:
    if not el.tag.startswith(_M):
        return ""  # w:rPr and other formatting
    tag = el.tag[len(_M) :]
    if tag == "r":
        return "".join(_text(t.text or "") for t in el.iter(f"{_M}t"))
    if tag == "f":
        return rf"\frac{{{_arg(el, 'num')}}}{{{_arg(el, 'den')}}}"
    if tag == "sSup":
        return f"{{{_arg(el, 'e')}}}^{{{_arg(el, 'sup')}}}"
    if tag == "sSub":
        return f"{{{_arg(el, 'e')}}}_{{{_arg(el, 'sub')}}}"
    if tag == "sSubSup":
        return f"{{{_arg(el, 'e')}}}_{{{_arg(el, 'sub')}}}^{{{_arg(el, 'sup')}}}"
    if tag == "sPre":
        return f"{{}}_{{{_arg(el, 'sub')}}}^{{{_arg(el, 'sup')}}}{{{_arg(el, 'e')}}}"
    if tag == "rad":
        degree = _arg(el, "deg")
        return rf"\sqrt[{degree}]{{{_arg(el, 'e')}}}" if degree else rf"\sqrt{{{_arg(el, 'e')}}}"
    if tag == "nary":
        char = _property(el, "m:naryPr/m:chr", "∫")
        result = _NARY.get(char, _SYMBOLS.get(char, char))
        sub, sup = _arg(el, "sub"), _arg(el, "sup")
        if sub:
            result += f"_{{{sub}}}"
        if sup:
            result += f"^{{{sup}}}"
        return f"{result} {_arg(el, 'e')}"
    if tag == "d":
        begin = _property(el, "m:dPr/m:begChr", "(")
        end = _property(el, "m:dPr/m:endChr", ")")
        separator = _property(el, "m:dPr/m:sepChr", "|")
        parts = [_convert(e) for e in el.findall(f"{_M}e")]
        left, right = _DELIMITERS.get(begin, begin), _DELIMITERS.get(end, end)
        return rf"\left{left} {f' {separator} '.join(parts)} \right{right}"
    if tag == "func":
        name = _arg(el, "fName").strip()
        if name in _FUNCTIONS:
            name = "\\" + name
        return f"{name}{{{_arg(el, 'e')}}}"
    if tag == "acc":
        accent = _ACCENTS.get(_property(el, "m:accPr/m:chr", "̂"), r"\hat")
        return f"{accent}{{{_arg(el, 'e')}}}"
    if tag == "bar":
        under = _property(el, "m:barPr/m:pos", "top") == "bot"
        return rf"{chr(92)}{'underline' if under else 'overline'}{{{_arg(el, 'e')}}}"
    if tag == "limLow":
        return f"{_arg(el, 'e')}_{{{_arg(el, 'lim')}}}"
    if tag == "limUpp":
        return f"{_arg(el, 'e')}^{{{_arg(el, 'lim')}}}"
    if tag == "groupChr":
        over = _property(el, "m:groupChrPr/m:pos", "bot") == "top"
        return rf"{chr(92)}{'overbrace' if over else 'underbrace'}{{{_arg(el, 'e')}}}"
    if tag == "m":
        rows = [
            " & ".join(_convert(e) for e in row.findall(f"{_M}e")) for row in el.findall(f"{_M}mr")
        ]
        return r"\begin{matrix} " + r" \\ ".join(rows) + r" \end{matrix}"
    if tag == "eqArr":
        rows = [_convert(e) for e in el.findall(f"{_M}e")]
        return r"\begin{aligned} " + r" \\ ".join(rows) + r" \end{aligned}"
    if tag.endswith("Pr"):
        return ""  # properties: characters and positions, read above where they matter
    return _convert(el)  # e, num, oMath, box, phant, ...: their content


def _text(text: str) -> str:
    out = []
    for char in text:
        command = _SYMBOLS.get(char)
        out.append(f"{command} " if command and command.startswith("\\") else command or char)
    return "".join(out)
