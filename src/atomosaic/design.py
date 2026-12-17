"""The design page: build structures by clicking. The browser shows them, and Builder does all the work.

The page sends its whole list of steps with every request, and the answer is made from this list alone. So every
step can be undone, removed or saved, and the same list can be written as a Python script.
"""
from __future__ import annotations

import io
import json
import secrets
import tempfile
import threading
import warnings
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path

import numpy as np
from ase.constraints import FixAtoms
from ase.data import atomic_numbers
from ase.io import write
from ase.spacegroup import crystal

from .amorphous import amorphous_box
from .builder import Builder
from .configuration import Configuration, vacancy
from .export import rattled
from .regions import Region
from .surface import is_primitive
from .view import _Pages

MAX_ATOMS = 3000
MAX_STRUCTURES = 100
STRUCTURAL = ("conventional", "repeat", "strain", "surface", "add_amorphous_layer")
READABLE = {".cif": "cif", ".vasp": "vasp", ".poscar": "vasp", ".xyz": "extxyz", ".extxyz": "extxyz"}
# Crystals that can be made without a file: space group, places of the elements, third angle, and an example (elements, a, c).
TYPES = {
    "Perovskite ABX3": (221, [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)], 90, ("Ba Zr O", 4.2, None)),
    "Fluorite AX2": (225, [(0, 0, 0), (0.25, 0.25, 0.25)], 90, ("Ce O", 5.41, None)),
    "Rock salt AX": (225, [(0, 0, 0), (0.5, 0.5, 0.5)], 90, ("Mg O", 4.21, None)),
    "Rutile AX2": (136, [(0, 0, 0), (0.305, 0.305, 0)], 90, ("Ti O", 4.59, 2.96)),
    "Wurtzite AX": (186, [(1 / 3, 2 / 3, 0), (1 / 3, 2 / 3, 0.375)], 120, ("Ga N", 3.19, 5.19)),
    "Zinc blende AX": (216, [(0, 0, 0), (0.25, 0.25, 0.25)], 90, ("Zn S", 5.41, None)),
    "fcc metal": (225, [(0, 0, 0)], 90, ("Pt", 3.92, None)),
    "bcc metal": (229, [(0, 0, 0)], 90, ("Fe", 2.87, None)),
    "hcp metal": (194, [(1 / 3, 2 / 3, 0.25)], 120, ("Ti", 2.95, 4.68)),
}


# -- from the list of steps to a Builder ------------------------------------------------
def _region(spec) -> Region | None:
    return None if spec is None else Region.from_spec(spec)


def _region_code(spec) -> str:
    kind, values = spec
    if kind in ("and", "or"):
        return f" {'&' if kind == 'and' else '|'} ".join(_region_code(v) for v in values)
    if kind == "not":
        return "~" + _region_code(values[0])
    return f"Region.{kind}({', '.join(map(repr, values))})"


def _start(doc) -> tuple[Builder, list[str], str]:
    start, states = doc["start"], {k: int(v) for k, v in doc.get("oxidation_states", {}).items()}
    extra = f", oxidation_states={states!r}" if states else ""
    if "type" in start:
        group, places, angle, _ = TYPES[start["type"]]
        elements, a = list(start["elements"]), float(start["a"])
        c = float(start.get("c") or a)
        if len(elements) != len(places) or len(set(elements)) != len(elements) or any(e not in atomic_numbers or e == "X" for e in elements):
            raise ValueError(f"{start['type']} needs {len(places)} different element{'s' * (len(places) > 1)}, such as {TYPES[start['type']][3][0]}.")
        if not (1 < a < 50 and 1 < c < 50):
            raise ValueError("The lattice constants must be between 1 and 50 A.")
        options = {"spacegroup": group, "cellpar": [a, a, c, 90, 90, angle]}
        return (Builder(crystal(elements, places, **options), oxidation_states=states),
                [f"b = Builder(crystal({elements!r}, {places!r}, {', '.join(f'{k}={v!r}' for k, v in options.items())}){extra})"],
                "from ase.spacegroup import crystal")
    if "amorphous" in start:
        options = {"density_g_cm3": float(start["density_g_cm3"]), "n_atoms": int(start["n_atoms"]), "seed": int(start.get("seed", 0))}
        Design._size(options["n_atoms"])
        glass = amorphous_box(start["amorphous"], **options)
        b = Builder(glass.atoms, oxidation_states=states)
        b.filling = glass
        return b, [f"glass = amorphous_box({start['amorphous']!r}, {', '.join(f'{k}={v!r}' for k, v in options.items())})",
                   f"b = Builder(glass.atoms{extra})"], "from atomosaic import amorphous_box"
    name = Path(start["name"]).name
    # VASP files are often called POSCAR or CONTCAR, without a suffix.
    suffix = Path(name).suffix.lower()
    kind = "vasp" if "POSCAR" in name.upper() or "CONTCAR" in name.upper() else READABLE.get(suffix)
    if kind is None:
        raise ValueError(f"{name} cannot be opened here. Use CIF, POSCAR or XYZ.")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / (name if suffix in READABLE or kind == "vasp" else name + ".vasp")
        path.write_text(start["text"], encoding="utf-8")
        b = Builder.from_file(path, surface=bool(start.get("surface")), oxidation_states=states)
    return b, [f"b = Builder.from_file({name!r}{', surface=True' if start.get('surface') else ''}{extra})"], ""


def _calls(b: Builder, steps: list[dict]) -> list[tuple[str, dict]]:
    """Builder calls for the rules. Sites chosen by hand are removed from random doping with the same element."""
    parent, calls = b.parent, []
    by_hand: dict[tuple[str, str], set[int]] = {}
    for step in steps:
        if step["kind"] == "pick":
            for i in step["sites"]:
                if not 0 <= i < len(parent):
                    raise ValueError("A chosen atom does not exist any more.")
                for sites in by_hand.values():
                    sites.discard(i)  # the last choice counts
                by_hand.setdefault((str(parent.symbols[i]), step["to"]), set()).add(i)
    gone = {host: sites for (host, to), sites in by_hand.items() if to == "vacancy" and sites}
    for (host, to), sites in by_hand.items():
        if to not in ("vacancy", host) and sites:
            calls.append(("substitute", {"host": host, "dopant": to, "count": len(sites), "region": ["ids", [sorted(sites)]],
                                         **({"antisite": True} if to in parent.symbols else {})}))
    done = set()
    for step in steps:
        kind, step = step["kind"], {k: v for k, v in step.items() if k != "kind"}
        if kind == "random":
            chosen = sorted(set().union(*(s for (h, to), s in by_hand.items() if to == step["dopant"] and h == step["host"]), set()))
            region = step.get("region")
            if chosen:
                apart = ["not", [["ids", [chosen]]]]
                region = apart if region is None else ["and", [region, apart]]
            calls.append(("substitute", {"host": step["host"], "dopant": step["dopant"], "count": step["count"], "region": region,
                                         **({"antisite": True} if step["dopant"] in parent.symbols else {})}))
        elif kind == "vacancies":
            sites = sorted(gone.get(step["element"], ()))
            calls.append(("vacancies", {"count": step["count"] + len(sites), "region": step.get("region"), "element": step["element"]}))
            if sites and step.get("region"):
                calls[-1][1]["region"] = ["or", [step["region"], ["ids", [sites]]]]
            done.add(step["element"])
        elif kind == "compensate":
            region, sites = step.get("region"), sorted(gone.get(step["vacancy"], ()))
            if region and sites:
                region = ["or", [region, ["ids", [sites]]]]
            calls.append(("compensate", {"hydration": step["hydration"], "vacancy": step["vacancy"], "region": region}))
            done.add(step["vacancy"])
        elif kind == "apart":
            calls.append(("exclude_neighbors", {"a": step["a"], "b": step["b"]}))
        elif kind == "fill":
            calls.append(("fill_occupancies", {}))
    for host, sites in gone.items():
        region = ["ids", [sorted(sites)]]
        # Vacancies chosen by hand count as part of those that balance the charge.
        calls.append(("quota", {"species": f"V_{host}", "region": region, "min": len(sites)}) if host in done
                     else ("vacancies", {"count": len(sites), "region": region, "element": host}))
    order = ("fill_occupancies", "substitute", "vacancies", "compensate", "quota", "exclude_neighbors")
    return sorted(calls, key=lambda c: order.index(c[0]))


def _options(options: dict) -> dict:
    return {k: _region(v) if k == "region" else v for k, v in options.items() if v is not None}


def _line(method: str, options: dict) -> str:
    return f"{method}({', '.join(f'{k}=' + (_region_code(v) if k == 'region' else repr(v)) for k, v in options.items() if v is not None)})"


class Design:
    """The state that belongs to one list of steps."""

    def __init__(self, doc: dict, rules: bool = True):
        self.b, self.code, needs = _start(doc)
        self._size(len(self.b.parent))
        for step in doc["steps"]:
            if step["kind"] in STRUCTURAL:
                options = {k: v for k, v in step.items() if k != "kind"}
                if step["kind"] == "repeat":
                    self._size(len(self.b.parent) * abs(options["repeats"][0] * options["repeats"][1] * options["repeats"][2]))
                if step["kind"] == "surface":
                    self._size(options["planes"] * options["repeat_xy"][0] * options["repeat_xy"][1])
                if step["kind"] == "add_amorphous_layer" and not 0 < options["thickness_A"] <= 60:
                    raise ValueError("The thickness of the layer must be between 0 and 60 A.")
                self.b = getattr(self.b, step["kind"])(**options)
                self._size(len(self.b.parent))
                self.code.append(f"b = b.{_line(step['kind'], options)}")
        self.calls = _calls(self.b, doc["steps"]) if rules else []
        # The last choice for every site, as in a Configuration.
        last = {i: s["to"] for s in doc["steps"] if s["kind"] == "pick" for i in s["sites"]} if rules else {}
        self.by_hand = [(vacancy(str(self.b.parent.symbols[i])) if to == "vacancy" else to, i) for i, to in last.items() if to != self.b.parent.symbols[i]]
        for method, options in self.calls:
            getattr(self.b, method)(**_options(options))
            self.code.append(f"b.{_line(method, options)}")
        regions = any("Region." in line for line in self.code)
        self.head = [*filter(None, [needs]), f"from atomosaic import Builder{', Region' * regions}", ""]
        self.n, self.seed = int(doc.get("n", 1)), int(doc.get("seed", 0))
        if not 1 <= self.n <= MAX_STRUCTURES:
            raise ValueError(f"The number of structures must be between 1 and {MAX_STRUCTURES}.")

    @staticmethod
    def _size(atoms: int) -> None:
        if atoms > MAX_ATOMS:
            raise ValueError(f"This would give {atoms} atoms. The design page is limited to {MAX_ATOMS}; use Python for larger structures.")

    @property
    def doped(self) -> bool:
        return any(m in ("substitute", "vacancies", "fill_occupancies") for m, _ in self.calls)

    def pool(self):
        return self.b.generate(self.n, seed=self.seed, time_limit=30.0)

    def script(self, format: str = "vasp") -> str:
        last = (["print(b.validate())", f"pool = b.generate({self.n}, seed={self.seed})", f'pool.export("structures", format="{format}")']
                if self.doped else ['b.parent.atoms.write("POSCAR", format="vasp", direct=True, sort=True)'])
        return "\n".join([*self.head, *self.code, *last]) + "\n"


# -- answers to the page --------------------------------------------------------------------
def build(doc: dict) -> dict:
    """The structures of the page, with a report, the numbers that the forms need, and the Python script."""
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        d = Design(doc)
        parent, pages = d.b.parent, _Pages(False)
        out = {"surface": parent.surface, "elements": {s: len(parent.sites(s)) for s in sorted(set(parent.symbols.tolist()))},
               "layers": {s: len(parent.layers(s)) for s in set(parent.symbols.tolist())} if parent.surface else {},
               "symbols": parent.symbols.tolist(), "mixed": bool(d.b._mixed),
               "parts": sorted(set(parent.atoms.arrays["part"].tolist())) if "part" in parent.atoms.arrays else [],
               "status": "", "report": [], "charge": None, "script": d.script()}
        if d.doped:
            plan = d.b.validate()
            out |= {"status": plan.status, "charge": plan.charge, "defects": plan.defect_counts, "suggestions": plan.suggestions,
                    "report": list(plan.reasons)}
            if plan.status == "feasible":
                pool = d.pool()
                for name, c in pool.named():
                    pages.add(c, name)
                if len(pool) < d.n:
                    out["report"].append(f"{len(pool)} of {d.n} structures made: {pool.stopped}")
        elif d.calls:
            out["report"].append("Add a dopant or a vacancy first; these rules have nothing to act on.")
        if not pages.frames and d.by_hand:  # show at least what was changed by hand
            pages.add(Configuration(parent, frozenset(d.by_hand), (), 0), "Changes by hand only")
            out["report"].append("The picture shows only the atoms that were changed by hand.")
        if not pages.frames:
            atoms = parent.atoms.copy()
            atoms.set_array("site_id", np.arange(len(atoms)))
            pages.add(atoms, "Undoped structure" if d.calls else "Structure")
        if "amorphous" in out["parts"]:
            made = d.b.filling
            out["report"].append("The amorphous part is a random first guess. Melt and quench, or at least relax, before use."
                                 + (f" Density {made.density_g_cm3:.2f} g/cm3." if made else ""))
        out["report"] += [r for r in d.b.remarks if r not in out["report"]]
    own = [str(w.message) for w in heard if issubclass(w.category, UserWarning) and "partly occupied" in str(w.message)]
    return out | {"frames": pages.frames, "warnings": own}


def surfaces(doc: dict) -> dict:
    """Slabs without a dipole, cut from the crystal before it was repeated."""
    steps = [s for s in doc["steps"] if s["kind"] in ("conventional", "strain")]
    b = Design({**doc, "steps": steps, "n": 1}, rules=False).b
    conventional = not b.parent.surface and is_primitive(b.parent.atoms)
    if conventional:
        b = b.conventional()
    found = b.flat_slabs(int(doc.get("max_index", 1)), float(doc.get("min_thickness_A", 10)))
    return {"conventional": conventional, "slabs": [{"options": s.options, "text": str(s), "charged": bool(s.charged)} for s in found]}


def export(doc: dict) -> tuple[str, str, bytes]:
    """File name, content type and content: one structure, or a zip file with all of them and their recipe."""
    d, format = Design(doc), doc.get("format", "vasp")
    if format not in ("vasp", "extxyz", "gpumd", "lammps"):
        raise ValueError("Unknown format.")
    fixed = Region.depth(0, float(doc["fix_A"]), side="bottom") if doc.get("fix_A") and d.b.parent.surface else None
    one = doc.get("one")
    if one is not None or not d.doped:
        if format not in ("vasp", "extxyz"):
            raise ValueError("A single file can be POSCAR or XYZ. Download all structures for the other formats.")
        if d.doped:
            pool = d.pool()
            atoms = rattled(pool[int(one)], 0.0)
            held = None if fixed is None else [k for k, i in enumerate(atoms.arrays["host_id"].tolist()) if i in fixed.sites(d.b.parent)]
        else:
            atoms = d.b.parent.atoms.copy()
            held = None if fixed is None else sorted(fixed.sites(d.b.parent))
        if held:
            atoms.set_constraint(FixAtoms(held))
        text = io.StringIO()
        if format == "vasp":
            write(text, atoms, format="vasp", direct=True, sort=True)
        else:
            atoms.set_constraint()
            write(text, atoms, format="extxyz")
        return ("POSCAR" if format == "vasp" else "structure.extxyz"), "text/plain", text.getvalue().encode()
    with tempfile.TemporaryDirectory() as folder:
        out = d.pool().export(Path(folder) / "structures", format=format, fixed=fixed)
        (out / "build.py").write_text(d.script(format), encoding="utf-8")
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
            for file in sorted(out.rglob("*")):
                if file.is_file():
                    z.write(file, Path("structures") / file.relative_to(out))
    return "structures.zip", "application/zip", data.getvalue()


# -- the local server ------------------------------------------------------------------------
def page(first: dict | None = None, key: str = "") -> str:
    """The viewer with the design panel."""
    read = lambda name: files("atomosaic").joinpath(name).read_text(encoding="utf-8")
    start = json.dumps({"key": key, "start": first, "types": {k: v[3] for k, v in TYPES.items()}, "symbols": [s for s in atomic_numbers if s != "X"]})
    start = start.replace("<", "\\u003c")
    return read("viewer.html").replace("<!--DESIGN-->", read("design.html").replace("/*START*/null", start))


def _handler(first, key: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, status: int, kind: str, body: bytes, name: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if name:
                self.send_header("X-File-Name", name)
            self.end_headers()
            self.wfile.write(body)

        def _allowed(self) -> bool:
            """Only pages opened by this program may talk to it, not other web sites in the same browser."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            return host in ("127.0.0.1", "localhost")

        def do_GET(self):
            if not self._allowed() or self.path != f"/?key={key}":
                return self._send(403, "text/plain", b"Open the address that the atomosaic command printed.")
            self._send(200, "text/html; charset=utf-8", page(first, key).encode())

        def do_POST(self):
            if not self._allowed() or not secrets.compare_digest(self.headers.get("X-Key", ""), key):
                return self._send(403, "text/plain", b"Not allowed.")
            try:
                size = int(self.headers.get("Content-Length", 0))
                if size > 50_000_000:
                    raise ValueError("The file is too large.")
                doc = json.loads(self.rfile.read(size))
                if self.path == "/export":
                    name, kind, body = export(doc)
                    return self._send(200, kind, body, name)
                answer = json.dumps({"/build": build, "/surfaces": surfaces}[self.path](doc), default=lambda x: x.item())
            except Exception as error:  # the message is shown on the page
                answer = json.dumps({"error": str(error) or type(error).__name__})
            self._send(200, "application/json", answer.encode())

    return Handler


def serve(file=None, surface: bool = False, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """A server that only this computer can reach, and its address."""
    first = None if file is None else {"name": Path(file).name, "text": Path(file).read_text(encoding="utf-8"), "surface": surface}
    key = secrets.token_urlsafe(12)
    server = ThreadingHTTPServer(("127.0.0.1", port), _handler(first, key))
    server.daemon_threads = True
    return server, f"http://127.0.0.1:{server.server_address[1]}/?key={key}"


def design(file=None, surface: bool = False, port: int = 0, open_browser: bool = True) -> None:
    """Open the design page in the browser and keep it running until Ctrl-C.

    ``file`` is a CIF, POSCAR or XYZ file to start from; it can also be opened on the page. The page works on this
    computer only and sends nothing to the internet.
    """
    server, address = serve(file, surface, port)
    print(f"Design page: {address}\nPress Ctrl-C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.3, webbrowser.open, (address,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
