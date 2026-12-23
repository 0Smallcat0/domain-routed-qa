"""Re-compute the arithmetic of a draft answer with a restricted evaluator (no eval)."""
import ast
import math
import re

from .config import CALC_TOLERANCE


_CALC_FUNCS = {
    "log": math.log, "ln": math.log, "log10": math.log10, "log2": math.log2, "exp": math.exp,
    "sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max, "floor": math.floor,
    "ceil": math.ceil, "sin": math.sin, "cos": math.cos, "tan": math.tan,
}
_CALC_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expr):
    """Value of an arithmetic expression (numbers, + - * / ** %, a few math
    functions); anything else raises an exception. Expressions without an
    operation (a bare number) are not calculations and raise too."""
    tree = ast.parse(expr, mode="eval")
    ops = {"n": 0}

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _CALC_CONSTS:
            return _CALC_CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            left, right = ev(node.left), ev(node.right)
            ops["n"] += 1
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Mod):
                return left % right
            if isinstance(node.op, ast.Pow) and abs(right) <= 64 and abs(left) <= 1e30:
                return left ** right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in _CALC_FUNCS and not node.keywords and 1 <= len(node.args) <= 3:
            ops["n"] += 1
            return float(_CALC_FUNCS[node.func.id](*[ev(a) for a in node.args]))
        raise ValueError("not plain arithmetic")

    value = ev(tree)
    if not ops["n"] or isinstance(value, complex) or not math.isfinite(value):
        raise ValueError("no calculation")
    return float(value)


def _py_expr(text):
    s = text.strip().strip("$`").replace("−", "-").replace("–", "-")
    s = s.replace("×", "*").replace("·", "*").replace("÷", "/").replace("^", "**")
    s = re.sub(r"\\times|\\cdot", "*", s).replace("\\div", "/")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)  # thousands separators
    s = re.sub(r"\bln\s*\(", "log(", s)
    return s


def _parse_number(text):
    s = text.strip().replace("−", "-").replace("–", "-")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"\s*(?:×|\*|x|\\times)\s*10\s*(?:\^|\*\*)\s*\{?\s*([-+]?\d+)\s*\}?", r"e\1", s)
    mt = re.search(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s)
    return float(mt.group(0)) if mt else None


def _close(a, b, tol, strict):
    if not strict:
        return abs(a - b) <= tol * max(abs(a), abs(b)) + 1e-12
    return (math.isfinite(a) and math.isfinite(b)
            and abs(a - b) <= tol * max(abs(a), abs(b)) + 4 * math.ulp(max(abs(a), abs(b))))


def _format_value(v):
    """A calculator value written the way it should be copied: 7 significant
    digits, thousands separators, scientific notation only for very large or
    small magnitudes (615883.5 -> '615,883.5', 7.8e17 -> '7.802751 × 10^17')."""
    a = abs(v)
    if a == 0:
        return "0"
    if 1e-4 <= a < 1e9:
        s = f"{v:,.{max(0, 6 - math.floor(math.log10(a)))}f}"
        return s.rstrip("0").rstrip(".") if "." in s else s
    mant, exp = f"{v:.6e}".split("e")
    return f"{mant.rstrip('0').rstrip('.')} × 10^{int(exp)}"


def _rounding_close(value, claim, stated):
    """True when the stated result is the value rounded to the digits it is written with."""
    if not math.isfinite(value) or not math.isfinite(claim):
        return False
    s = stated.strip().replace("−", "-").replace("–", "-")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"\s*(?:×|\*|x|\\times)\s*10\s*(?:\^|\*\*)\s*\{?\s*([-+]?\d+)\s*\}?", r"e\1", s)
    match = re.search(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s)
    if not match:
        return False
    mantissa, _, exponent = match.group(0).lower().partition("e")
    exp = int(exponent or 0)
    if "." in mantissa:
        places = len(mantissa.split(".", 1)[1])
    else:
        digits = mantissa.lstrip("+-")
        places = -len(digits) + len(digits.rstrip("0")) if digits.strip("0") else 0
    try:
        half_unit = 0.5 * (10.0 ** (exp - places))
    except OverflowError:
        return True
    return abs(value - claim) <= half_unit + 4 * math.ulp(max(abs(value), abs(claim)))


def _listed_in_draft(stated, draft):
    """Require the extracted result to occur as a number in the draft."""
    number = _parse_number(stated)
    if number is None:
        return False
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", draft.replace("−", "-").replace("–", "-"))
    text = re.sub(r"\s*(?:×|\*|x|\\times)\s*10\s*(?:\^|\*\*)\s*\{?\s*([-+]?\d+)\s*\}?", r"e\1", text)
    return any(float(m.group(0)) == number for m in re.finditer(
        r"(?<![\w.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?!\w|\.\d)", text))


def calc_errors(listing, draft, by_rounding):
    """Lines 'CALC: <expression> = <stated result>' whose stated result the
    calculator contradicts. A result off by a unit or percent factor
    (10^±2, 10^±3, 10^±6, within 0.5 %) counts as a conversion, not an error, whether or
    not a unit is written, so a slip of that size is not detected.
    Without by_rounding a difference up to 1e-12 passes too, so results that small are not checked.

    by_rounding: the stated result must match to its own digits and must occur in the draft;
    otherwise a relative error up to CALC_TOLERANCE passes."""
    errors = []
    for line in listing.splitlines():
        line = line.strip().strip("`*-• ").strip()
        if not line.upper().startswith("CALC"):
            continue
        body = line.split(":", 1)[1] if ":" in line[:6] else line[4:]
        body = body.replace("≈", "=").replace("\\approx", "=")
        if "=" not in body:
            continue
        expr, stated = body.rsplit("=", 1)
        expr = expr.rstrip("=<>! ")
        try:
            value = safe_eval(_py_expr(expr))
            claim = _parse_number(stated)
        except Exception:  # noqa: BLE001
            continue
        if claim is None:
            continue
        if by_rounding:
            if not _listed_in_draft(stated, draft) or _rounding_close(value, claim, stated):
                continue
        elif _close(value, claim, CALC_TOLERANCE, strict=False):
            continue
        if any(_close(value * f, claim, CALC_TOLERANCE / 2, strict=by_rounding)
               for f in (1e2, 1e-2, 1e3, 1e-3, 1e6, 1e-6)):
            continue
        errors.append(f"- {expr.strip()} = {_format_value(value)} (your answer: {stated.strip()[:60]})")
    return errors
