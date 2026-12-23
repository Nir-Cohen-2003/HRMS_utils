"""Strict, cached-by-label parsing of in-source neutral loss annotations."""

from __future__ import annotations

import re

import polars as pl

from hrms_utils.formula_annotation.element_table import ELEMENT_SYMBOLS

_ELEMENT_INDEX = {symbol: index for index, symbol in enumerate(ELEMENT_SYMBOLS)}
_TOKEN = re.compile(r"(Na|Cl|Br|H|C|N|O|F|P|S|K|I)([1-9][0-9]*)?")
_TERM = re.compile(r"([+-])([0-9]*)([A-Za-z0-9]+)")
_ODD_ATOMIC_NUMBER_INDICES = tuple(
    _ELEMENT_INDEX[symbol]
    for symbol in ("H", "N", "F", "Na", "P", "Cl", "K", "Br", "I")
)


def parse_formula(value: str | None) -> list[int] | None:
    if not value:
        return None
    counts = [0] * 12
    position = 0
    for match in _TOKEN.finditer(value):
        if match.start() != position:
            return None
        count = int(match.group(2) or 1)
        counts[_ELEMENT_INDEX[match.group(1)]] += count
        if counts[_ELEMENT_INDEX[match.group(1)]] > 2**31 - 1:
            return None
        position = match.end()
    return counts if position == len(value) and any(counts) else None


def parse_loss(value: str | None) -> dict[str, object]:
    result: dict[str, object] = {
        "label_status": "unsupported_ion",
        "label_mode": None,
        "loss_formula": None,
        "loss_counts": None,
        "water_count": 0,
    }
    if value is None:
        return result
    text = re.sub(r"\s+", "", value.translate(str.maketrans("−–—", "---")))
    match = re.fullmatch(r"\[M(.*)\](1?[+-])", text)
    if match is None:
        return result
    body, charge = match.groups()
    mode = "P" if charge.endswith("+") else "N"
    terms = list(_TERM.finditer(body))
    if not terms or "".join(term.group(0) for term in terms) != body:
        return result
    carrier = [
        (term.group(1), term.group(2), term.group(3))
        for term in terms
        if term.group(1) == ("+" if mode == "P" else "-")
        and term.group(2) == ""
        and term.group(3) == "H"
    ]
    if len(carrier) != 1:
        return result
    carrier_used = False
    counts = [0] * 12
    water_count = 0
    for term in terms:
        sign, coefficient_text, formula = term.groups()
        if not carrier_used and (sign, coefficient_text, formula) == carrier[0]:
            carrier_used = True
            continue
        if sign != "-" or (coefficient_text and coefficient_text.startswith("0")):
            return result
        coefficient = int(coefficient_text or 1)
        parsed = parse_formula(formula)
        if parsed is None or coefficient == 0:
            return result
        # A neutral odd-electron term denotes a radical, even when repeated twice.
        if sum(parsed[index] for index in _ODD_ATOMIC_NUMBER_INDICES) % 2:
            result["label_status"] = "unsupported_radical_loss"
            return result
        counts = [old + coefficient * new for old, new in zip(counts, parsed)]
        if max(counts) > 2**31 - 1:
            return result
        if parsed == [2, 0, 0, 1] + [0] * 8:
            water_count += coefficient
    if not any(counts):
        result["label_status"] = "ordinary_ion"
        return result
    symbols = (
        ["C", "H"]
        + sorted(symbol for symbol in ELEMENT_SYMBOLS if symbol not in {"C", "H"})
        if counts[_ELEMENT_INDEX["C"]]
        else sorted(ELEMENT_SYMBOLS)
    )
    formula = "".join(
        symbol
        + (
            str(counts[_ELEMENT_INDEX[symbol]])
            if counts[_ELEMENT_INDEX[symbol]] != 1
            else ""
        )
        for symbol in symbols
        if counts[_ELEMENT_INDEX[symbol]]
    )
    result.update(
        label_status="eligible",
        label_mode=mode,
        loss_formula=formula,
        loss_counts=counts,
        water_count=water_count,
    )
    return result


def loss_lookup(values: pl.Series) -> pl.DataFrame:
    records = [
        {"raw_precursor_type": value, **parse_loss(value)}
        for value in values.unique().to_list()
    ]
    return pl.DataFrame(
        records,
        schema={
            "raw_precursor_type": pl.String,
            "label_status": pl.String,
            "label_mode": pl.String,
            "loss_formula": pl.String,
            "loss_counts": pl.Array(pl.Int64, 12),
            "water_count": pl.Int64,
        },
    )


def formula_lookup(values: pl.Series) -> pl.DataFrame:
    records = [
        {"molecular_formula": value, "metadata_formula": parse_formula(value)}
        for value in values.unique().to_list()
    ]
    return pl.DataFrame(
        records,
        schema={
            "molecular_formula": pl.String,
            "metadata_formula": pl.Array(pl.Int64, 12),
        },
    )
