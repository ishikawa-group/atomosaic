"""A paragraph for the methods section of a paper, written from the recipe. Check and edit it before you use it."""
from __future__ import annotations

from fractions import Fraction


def _num(x) -> str:
    return f"{float(x):g}"


def _region(value) -> str:
    if not isinstance(value, dict) or value.get("text") in (None, "everywhere"):
        return ""
    return f" ({value['text']})"


def _shells(n: int) -> str:
    return "within the first neighbour shell" if n == 1 else f"within the first {n} neighbour shells"


def _share(value) -> str:
    share = Fraction(str(value))
    return f"{float(share) * 100:g} %"


def _step(step: dict, counts: dict, result) -> str | None:
    kind, o = step["step"], step
    if kind == "from_file":
        return f"The starting structure was read from {o['file']}."
    if kind == "repeat":
        r = o["repeats"]
        return f"A {' x '.join(map(str, r))} supercell was made." if len(r) == 3 and not isinstance(r[0], list) else f"A supercell (matrix {r}) was made."
    if kind == "strain":
        return "The cell was strained by " + ", ".join(f"{100 * x:+g} %" for x in o["amount"]) + " along the three cell vectors."
    if kind == "conventional":
        return "The conventional cell was used."
    if kind == "surface":
        return (f"A ({' '.join(map(str, o['miller']))}) slab with {o['planes']} atomic planes, {o['top']} on top, and {_num(o['vacuum_total_A'])} A "
                "of vacuum in total was cut.")
    if kind == "grain_boundary":
        b = getattr(result.builder, "boundary", None)
        what = f"a sigma {b.sigma} boundary, {b.angle_deg:.2f} deg about {list(b.axis)}; " if b is not None and b.sigma else ""
        return (f"A periodic bicrystal with two ({' '.join(map(str, o['plane']))}) mirror boundaries ({what}grains of {o['layers']} plane repeats) "
                "was built; the gap and in-plane shift were chosen so that no contact is shorter than "
                f"{_share(o['min_contact'])} of the same contact in the crystal.")
    if kind == "add_amorphous_layer":
        return f"A random {o['composition']} layer of {_num(o['thickness_A'])} A at {_num(o['density_g_cm3'])} g/cm3 was put on the {o['side']} of the slab."
    if kind == "add_empty_sites":
        return "Empty interstitial sites were added."
    if kind == "substitute":
        amount = f"{o['count']}" if o.get("count") is not None else f"{_share(o['fraction'])} of the"
        return f"{amount} {o['host']} sites{_region(o.get('region'))} were replaced by {o['dopant']}."
    if kind == "compensate":
        v, h = counts.get(f"V_{o['vacancy']}", 0), counts.get("H", 0)
        parts = [f"{v} {o['vacancy']} vacanc{'y' if v == 1 else 'ies'}"] * bool(v)
        parts += [f"{h} lattice proton{'' if h == 1 else 's'} (O-H bonds of 0.98 A)"] * bool(h)
        charge = f" to a cell charge of {o['charge']:+d}" if o.get("charge") else ""
        return f"The charge was balanced{charge} by {' and '.join(parts) or 'nothing'}{_region(o.get('region'))}."
    if kind == "vacancies":
        return f"{o['count']} {o['element']} vacanc{'y was' if o['count'] == 1 else 'ies were'} introduced{_region(o.get('region'))}."
    if kind == "min_distance":
        pair = f"{o['a']} sites were kept at least {_num(o['angstrom'])} A apart from each other" if o["a"] == o["b"] else \
            f"The sites of {o['a']} and {o['b']} were kept at least {_num(o['angstrom'])} A apart"
        return pair[0].upper() + pair[1:] + "."
    if kind == "exclude_neighbors":
        who = f"No two {o['a']} were" if o["a"] == o["b"] else f"No {o['a']} and {o['b']} were"
        return f"{who} {_shells(o['shell'])} of each other."
    if kind in ("neighbor_pairs", "neighbors_per_atom"):
        bounds = [f"at least {o['min']}"] * bool(o["min"]) + [f"at most {o['max']}"] * (o["max"] is not None)
        limit = f"exactly {o['min']}" if o["min"] == o["max"] else " and ".join(bounds)
        near = _shells(o["shell"]) if o.get("shell") else f"closer than {_num(o['angstrom'])} A"
        if kind == "neighbor_pairs":
            return f"The cell had {limit} {o['a']}-{o['b']} neighbour pairs ({near})."
        return f"Every {o['a']} had {limit} {o['b']} {near}."
    if kind == "bound":
        amount = f"{o['count']}" if o.get("count") is not None else _share(o["fraction"]) + " of the"
        return f"{amount} {o['a']} were placed next to a {o['to']} and the others away from every {o['to']}."
    if kind == "quota":
        return f"{o['species']} in {o['region']['text']} was limited to {o['min']}-{o['max'] if o['max'] is not None else 'any'}."
    if kind == "quota_per_layer":
        return f"At most {o['max']} {o['species']} were allowed per {o['element']} layer."
    if kind == "equal_faces":
        return "Every defect was placed on both faces, so that both faces are alike."
    if kind == "adsorb":
        return f"{o['count']} {o['species']} were adsorbed on {o['site']} sites above {o['on']}."
    if kind == "fill_occupancies":
        return "The partly occupied sites of the file were filled with whole atoms."
    return None


def _call(call: dict, result) -> str | None:
    kind = call["call"]
    if kind == "generate":
        return (f"{len(result)} {'symmetry-distinct ' if call.get('unique', True) else ''}configurations were drawn at random under these "
                f"constraints (seed {call['seed']}); they are not a thermodynamic ensemble.")
    if kind == "generate_sqs":
        return f"{len(result)} special quasirandom structures were made by simulated annealing of the Warren-Cowley parameters of {call['shells']} shells."
    if kind == "pairs":
        return (f"{len(result)} pairs of structures were made that differ only by the position of one {call['species']}; the moved atom has the same "
                "neighbouring defects in both members.")
    if kind == "series":
        return (f"{len(result)} series were made in which one {call['species']} occupies each of {len(call['regions'])} regions "
                f"({', '.join(call['regions'])}) on the same background, with the same neighbouring defects.")
    if kind == "most_random":
        return f"The {call['n']} structures closest to a random arrangement of {call['species']} were kept."
    if kind == "lowest_electrostatic":
        return f"The {call['n']} structures with the lowest point-charge electrostatic energy were kept."
    if kind == "orientations":
        return "Further O-H orientations were drawn for every arrangement."
    return None


def methods_text(result, versions: bool = True) -> str:
    """A draft paragraph for a methods section, made from a pool, pair set or series. Edit it before you use it.

    With ``versions=False`` the versions of ASE, spglib and OR-Tools are left out.
    """
    from .recipe import versions as installed
    counts = dict(getattr(result.plan, "defect_counts", {}) or {})
    sentences = [s for s in (_step(step, counts, result) for step in result.steps) if s]
    sentences += [s for s in (_call(call, result) for call in result.calls) if s]
    v = installed()
    tools = f"AtoMosaic {v['atomosaic']}" + (f" (with ASE {v['ase']}, spglib {v['spglib']} and OR-Tools {v['ortools']})" if versions else "")
    text = f"Structures were built with {tools}. " + " ".join(sentences)
    if result.plan is not None and result.plan.charge is not None:
        charge = result.plan.charge
        text += " Every structure is formally charge neutral." if charge == 0 else f" Every structure has a formal charge of {charge:+d}."
    text += (" Atoms sit on ideal lattice sites, so the structures are starting points to be relaxed. "
             "The full recipe, including all random seeds, is stored in recipe.json and can be run again with `atomosaic run`.")
    return text
