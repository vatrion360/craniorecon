"""Coduri Osteoware (Smithsonian, v2.4) citite direct din tabelele programului (RESOURCES/Osteoware 240-37)
și exportul CSV al inventarului, patologiilor și tafonomiei cu numele de câmp Osteoware.

Tabelele sunt în formatul Advantage Database Server (.ADT): antet de 400 octeți, descrieri de coloane de câte
200 de octeți, apoi înregistrări de lungime fixă. Se citesc doar coloanele de tip text/întreg/real.
Programul NU scrie în tabelele Osteoware: CSV-urile se introduc acolo de către utilizator.
"""
from __future__ import annotations

import csv
import struct
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from .paths import OSTEO  # noqa: E402


def read_adt(path) -> list[dict]:
    b = Path(path).read_bytes()
    nrec, doff, rlen = (struct.unpack_from("<I", b, o)[0] for o in (24, 32, 36))
    cols = []
    for i in range((doff - 400) // 200):
        o = 400 + 200 * i
        cols.append((b[o:o + 128].split(b"\0")[0].decode("latin1"), struct.unpack_from("<H", b, o + 129)[0],
                     struct.unpack_from("<H", b, o + 131)[0], struct.unpack_from("<H", b, o + 135)[0]))
    out = []
    for r in range(nrec):
        base, rec = doff + r * rlen, {}
        for name, typ, off, ln in cols:
            raw = b[base + off: base + off + ln]
            if typ in (4, 20):
                rec[name] = raw.decode("latin1").rstrip("\0 ").strip()
            elif typ == 11 and ln == 4:
                rec[name] = struct.unpack("<i", raw)[0]
            elif typ == 12 and ln == 2:
                rec[name] = struct.unpack("<h", raw)[0]
            elif typ == 10 and ln == 8:
                rec[name] = struct.unpack("<d", raw)[0]
        out.append(rec)
    return out


# ---------------------------------------------------------------------------- inventory
# Osteoware cranial inventory fields -> (Romanian label, bone, side). Completeness codes (Buikstra & Ubelaker 1994):
INV_CODES = {0: "absent", 1: "complet (> 75%)", 2: "parțial (25–75%)", 3: "slab (< 25%)"}
INV_FIELDS = [
    ("Front", "Frontal", "frontal", None), ("Lfront", "Frontal stâng", "frontal", "st"), ("Rfront", "Frontal drept", "frontal", "dr"),
    ("Lpar", "Parietal stâng", "parietal", "st"), ("Rpar", "Parietal drept", "parietal", "dr"),
    ("Occip", "Occipital", "occipital", None),
    ("Ltemp", "Temporal stâng", "temporal", "st"), ("Rtemp", "Temporal drept", "temporal", "dr"),
    ("LTMJ", "Fosa mandibulară (ATM) stângă", "tmj", "st"), ("RTMJ", "Fosa mandibulară (ATM) dreaptă", "tmj", "dr"),
    ("Sphenoid", "Sfenoid", "sfenoid", None),
    ("Lzygom", "Zigomatic stâng", "zigomatic", "st"), ("Rzygom", "Zigomatic drept", "zigomatic", "dr"),
    ("Lmax", "Maxilar stâng", "maxilar", "st"), ("Rmax", "Maxilar drept", "maxilar", "dr"),
    ("Lpalat", "Palatin stâng", "palatin", "st"), ("Rpalat", "Palatin drept", "palatin", "dr"),
    ("Lcondyl", "Condil mandibular stâng", "condil", "st"), ("Mandib", "Mandibulă (corp + ramuri)", "mandibula", None),
    ("Rcondyl", "Condil mandibular drept", "condil", "dr"),
]


def completeness_code(pct: float | None) -> int:
    if pct is None or pct < 3:
        return 0
    return 1 if pct >= 75 else 2 if pct >= 25 else 3


# ---------------------------------------------------------------------------- pathology catalogue
SIDE_CODES = {1: "dreapta", 2: "stânga", 3: "bilateral", 4: "linia mediană", 5: "necunoscută"}
ASPECT_CODES = {1: "suprafața superioară / tabla externă", 2: "suprafața inferioară / tabla internă", 3: "medial",
                4: "lateral", 5: "dorsal / posterior", 6: "ventral / anterior", 7: "circumferențial"}
BONE_CODES = {"craniu": 200, "frontal": 201, "parietal": 202, "occipital": 203, "temporal": 204, "zigomatic": 205,
              "maxilar": 206, "mandibula": 207, "palatin": 208, "nazal": 219, "sfenoid": 220, "tmj": 228, "dinti": 299}
PATH_TYPES = {1: "Formă anormală", 2: "Dimensiune anormală", 3: "Pierdere osoasă (leziuni litice)",
              4: "Formare osoasă anormală", 5: "Traumatism / fractură",
              6: "Leziuni poroase craniene (hiperostoză poroasă, cribra orbitalia)", 7: "Vertebre",
              8: "Articulații / degenerativ"}


@lru_cache(maxsize=1)
def path_catalogue() -> list[dict]:
    """Observation codes from PATHCODES.ADT: [{type, obs, code, bone, heading, text}] (headings: code 0)."""
    f = OSTEO / "PATHCODES.ADT"
    if not f.exists():
        return []
    rows = [r for r in read_adt(f) if r.get("PATHTYPE", 0) > 0]
    heads = {(r["PATHTYPE"], r["OBS"], r["BONECODE"]): r["Pathtext"] for r in rows if r["PATHCODE"] == 0}
    heads_any = {(r["PATHTYPE"], r["OBS"]): r["Pathtext"] for r in rows if r["PATHCODE"] == 0}
    out = []
    for r in sorted(rows, key=lambda r: r.get("sortcode", 0)):
        if r["PATHCODE"] == 0:
            continue
        h = heads.get((r["PATHTYPE"], r["OBS"], r["BONECODE"])) or heads_any.get((r["PATHTYPE"], r["OBS"]), "")
        out.append(dict(type=r["PATHTYPE"], obs=r["OBS"], code=r["PATHCODE"], bone=r["BONECODE"], heading=h,
                        text=r["Pathtext"]))
    return out


def cranial_path_options() -> list[dict]:
    """Codes usable on the skull: generic (any bone) or cranial (bone codes 200–299)."""
    return [o for o in path_catalogue() if o["bone"] < 0 or 200 <= o["bone"] < 300]


def code_label(o: dict) -> str:
    return f"{o['type']}.{o['obs']}.{o['code']} – {o['heading']}: {o['text']}"


def find_code(ptype: int, code: int) -> dict | None:
    return next((o for o in path_catalogue() if o["type"] == ptype and o["code"] == code), None)


# ---------------------------------------------------------------------------- taphonomy
# Osteoware Taphonomy fields (flags 'X'), grouped, with Romanian labels
TAPH_GROUPS = {
    "Colorații": [("Cuprous_staining", "verde (cupru)"), ("Algae_staining", "alge"), ("Red_staining", "roșie"),
                  ("Ferrous_staining", "fier"), ("Black_staining", "neagră"), ("Soil_staining", "sol"),
                  ("Mottled_staining", "pătată"), ("Root_staining", "rădăcini"), ("Other_staining", "altă colorație")],
    "Aderențe": [("Adipocere_adherent", "adipoceară"), ("Tissue_adherent", "țesut"), ("Dried_DecompFl_Adherent", "fluide uscate"),
                 ("HairFur_adherent", "păr"), ("Insect_adherent", "insecte"), ("Lichen_adherent", "licheni"),
                 ("Roots_adherent", "rădăcini"), ("Soil_adherent", "sol"), ("TextImp_adherent", "amprentă textilă"),
                 ("Other_adherent", "altă aderență")],
    "Modificări culturale / de curatoriat": [
        ("Cutmarks", "urme de tăiere"), ("Intentional_Fracture", "fractură intenționată"), ("PM_drill_cut", "găurire / tăiere postmortem"),
        ("Excavate_damage", "deteriorare la săpătură"), ("Lab_cutmarks", "urme de laborator"), ("Bleach_Clean", "albire / curățare"),
        ("Hardware", "elemente de montaj"), ("Preservative_Glue", "consolidant / adeziv"), ("Plaster_Reconst", "reconstrucție cu ipsos"),
        ("Sampled", "eșantionat"), ("Other_Curation_Mod", "altă modificare de curatoriat")],
    "Deteriorări naturale": [
        ("Sun_Bleach", "albire solară"), ("Plant_damage", "plante / rădăcini"), ("Rodent_toothmarks", "rozătoare"),
        ("Carnivore_toothmarks", "carnivore"), ("Unid_animal_damage", "animal neidentificat"), ("Insect_damage", "insecte"),
        ("Abrasion_Erosion", "abraziune / eroziune"), ("Warping", "deformare"), ("ContErosion", "eroziune corticală"),
        ("Burning", "ardere"), ("Other_damage", "altă deteriorare")],
}
WEATHERING = {-1: "neevaluat", 0: "0 – fără fisuri", 1: "1 – fisuri longitudinale", 2: "2 – exfoliere",
              3: "3 – suprafață fibroasă", 4: "4 – os fibros, aspru", 5: "5 – se fragmentează"}   # Behrensmeyer 1978
BONE_COLOR = {-1: "neevaluat", 1: "alb / crem", 2: "galben / bej", 3: "maro deschis", 4: "maro închis", 5: "negru / cenușiu", 6: "altă"}


# ---------------------------------------------------------------------------- CSV export
def _w(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header); w.writerows(rows)


def export_csv(out: Path, ident: dict, inventory: dict, pathology: list, taphonomy: dict) -> list[Path]:
    """inventory: {field: code}; pathology: confirmed candidates [{type, code, bone, side, aspect, descr}];
    taphonomy: {field: True/False, 'Bone weathering': int, 'Bone color': int, 'Comments': str}."""
    out.mkdir(parents=True, exist_ok=True)
    key = [ident.get("Catkey", ""), ident.get("Indiv", ""), ident.get("RECR", "")]
    f1, f2, f3 = out / "inventar_osteoware.csv", out / "patologii_osteoware.csv", out / "tafonomie_osteoware.csv"
    fields = [f for f, *_ in INV_FIELDS]
    _w(f1, ["Catkey", "Indiv", "RECR"] + fields + ["Comments"],
       [key + [inventory.get(f, 0) for f in fields] + [ident.get("inv_comments", "")]])
    _w(f2, ["Catkey", "Indiv", "RECR", "PathType", "BONECODE", "SIDE", "ASPECT", "OBS1", "Description"],
       [key + [p["type"], p["bone"], p["side"], p.get("aspect", ""), p["code"], p.get("descr", "")] for p in pathology])
    flags = [f for g in TAPH_GROUPS.values() for f, _ in g]
    _w(f3, ["Catkey", "Indiv", "RECR", "Bone color", "Bone weathering"] + flags + ["Comments"],
       [key + [taphonomy.get("Bone color", ""), taphonomy.get("Bone weathering", "")]
        + ["X" if taphonomy.get(f) else "" for f in flags] + [taphonomy.get("Comments", "")]])
    return [f1, f2, f3]
