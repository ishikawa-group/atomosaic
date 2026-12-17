"""Formal charges and whole-number defect counts."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

#: Only elements whose usual oxidation state in ionic solids is not ambiguous. Others must be given.
OXIDATION_STATES = {
    "H": 1, "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
    "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2, "Cd": 2,
    "Al": 3, "Ga": 3, "In": 3, "Sc": 3, "Y": 3, "La": 3, "Gd": 3, "Lu": 3,
    "Si": 4, "Ge": 4, "Zr": 4, "Hf": 4, "Ta": 5,
    "X": 0,  # an empty interstitial site
    "O": -2, "N": -3, "F": -1, "Cl": -1, "Br": -1, "I": -1,
}


def oxidation_state(element: str, given: dict[str, int]) -> int:
    if element in given:
        return given[element]
    if element in OXIDATION_STATES:
        return OXIDATION_STATES[element]
    raise ValueError(_ask([element]))


def _ask(elements: list[str]) -> str:
    return (f"State the oxidation state of {' and '.join(elements)} in your material: "
            f"oxidation_states={{{', '.join(f'{e!r}: ...' for e in elements)}}} when the builder is made.")


def known_states(elements, given: dict[str, int]) -> None:
    """Refuse at once all elements whose oxidation state is not known."""
    missing = sorted(e for e in elements if e not in given and e not in OXIDATION_STATES)
    if missing:
        raise ValueError(_ask(missing))


def exact(value) -> Fraction:
    """Turn 0.2, '0.2', '1/5' or '20%' into an exact fraction, so 0.2 means one fifth."""
    text = str(value).strip()
    try:
        return Fraction(text[:-1].strip()) / 100 if text.endswith("%") else Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"{value!r} is not a fraction. Write 0.1, '1/10' or '10%'.") from None


def written(share: Fraction) -> str:
    """The fraction for a message. A long decimal such as 0.3333333333333333 gets a hint."""
    if share.denominator <= 10**6:
        return str(share)
    return f"{float(share):g} (a rounded decimal; write '1/3' in quotes for exactly one third)"


def amount(number: Fraction) -> str:
    """A number of atoms for a message, such as 5.4, or 'about 9' when it comes from a rounded decimal."""
    return "about " * (number.denominator > 10**6) + f"{float(number):g}"


def whole(name: str, value, least: int = 0) -> int:
    """``value`` as an int, refused when it is not a whole number or too small."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a whole number, not {value!r}.")
    if value < least:
        raise ValueError(f"{name} must {'not be negative' if least == 0 else f'be at least {least}'}.")
    return int(value)


@dataclass(frozen=True)
class Compensation:
    """Vacancies of one element, and optionally protons, that balance a charge deficit.

    deficit + charge = q N(V) + N(H), where q is the charge of the vacancy (+2 for oxygen,
    -2 for Mg), charge is the wanted charge of the cell, and hydration = N(H) / (deficit + charge).
    """
    hydration: Fraction
    element: str = "O"
    vacancy_charge: int = 2
    charge: int = 0

    def counts(self, deficit: int) -> tuple[int, int] | None:
        """(vacancies, protons), or None when they are not whole numbers or have the wrong sign."""
        needed = deficit + self.charge
        protons = needed * self.hydration
        vacancies = (needed - protons) / self.vacancy_charge
        if protons.denominator != 1 or vacancies.denominator != 1 or vacancies < 0 or protons < 0:
            return None
        return int(vacancies), int(protons)
