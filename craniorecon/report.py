"""Raportul antropologic: hărți colorate (comune interfeței și raportului), imagini randate, HTML, PDF, CSV.

Culori (metoda dataviz a proiectului):
- oase: 8 nuanțe categoriale în ordine fixă + gri pentru restul (palatin, lacrimal, vomer, necunoscut);
  identitatea nu stă doar în culoare: legenda și tabelul de inventar o repetă;
- abateri locale: divergent albastru (depresiune) – gri neutru – roșu (elevație), ±2 mm;
- rugozitate: secvențial într-o singură nuanță (portocaliu), 1×–3× mediana calotei;
- margini de fractură: primele 3 nuanțe categoriale (sigure pe toate perechile).
"""
from __future__ import annotations

import base64
import html
import json
import time
from pathlib import Path

import numpy as np

from .osteoware import (ASPECT_CODES, BONE_COLOR, INV_CODES, PATH_TYPES, SIDE_CODES, TAPH_GROUPS, WEATHERING,
                        export_csv, find_code)
from .paleo import BONES, OUT
from .i18n import tr

BASE = np.array([0.93, 0.90, 0.84])                     # bone without data
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#9b9a95"
BONE_COL = dict(zip(["frontal", "parietal", "occipital", "temporal", "sfenoid", "zigomatic", "maxilar", "nazal"], CAT))
MARGIN_COL = {1: CAT[0], 2: CAT[1], 3: CAT[2]}
MARGIN_TXT = {1: "aspect postmortem (margine dreaptă, neregulată)", 2: "posibil perimortem (oblică, netedă) – de verificat",
              3: "nedeterminat"}
DIV_NEG, DIV_MID, DIV_POS = "#1c5cab", "#e4e1da", "#c8383a"
SIDE_RO_R = {"st": "stânga", "dr": "dreapta"}
SEQ = ["#fbe6da", "#f5b48f", "#eb6834", "#b8461a", "#7a2d0f"]
STATUS = {"confirmat": ("#d03b3b", "● confirmat"), "necontrolat": ("#fab219", "◆ necontrolat"), "respins": ("#8a8a86", "✕ respins")}
KIND_RO = {"depresiune": "depresiune", "elevatie": "elevație", "porozitate": "zonă poroasă", "ingrosare": "calotă îngroșată",
           "orbita": "acoperiș orbitar", "sant": "șanț / linie", "seg_leziune": "leziune (segment)",
           "seg_deteriorare": "deteriorare (segment)"}


def status_of(c: dict, cs: dict) -> str:
    """The observer's decision; a lesion they delimited themselves counts as confirmed until they say otherwise."""
    return cs.get(str(c["id"]), {}).get("status", "confirmat" if c.get("source") == "segment" else "necontrolat")
MAP_NAMES = ["oase (inventar)", "abateri locale (mm)", "rugozitate", "margini de fractură", "grosimea calotei (mm)"]
THICK = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def _ramp(t, stops):
    stops = np.array([hex2rgb(s) for s in stops])
    t = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2); f = (t - i)[:, None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def map_colors(maps: dict, kind: int) -> np.ndarray:
    """Per-vertex RGB (0–1) of the decimated cranium for one of MAP_NAMES."""
    n = len(maps["V_RAS"]); c = np.tile(BASE, (n, 1))
    if kind == 0:
        for i, b in enumerate(BONES):
            m = maps["bone"] == i
            c[m] = hex2rgb(BONE_COL.get(b, OTHER))
    elif kind == 1:
        d = maps["dev"]; ok = np.isfinite(d)
        t = (np.clip(d[ok], -2, 2) + 2) / 4
        c[ok] = _ramp(t, [DIV_NEG, DIV_MID, DIV_POS])
    elif kind == 2:
        r = maps["rough"]; ok = np.isfinite(r)
        c[ok] = _ramp((r[ok] - 1.0) / 2.0, SEQ)
    elif kind == 3:
        for k, col in MARGIN_COL.items():
            c[maps["margin"] == k] = hex2rgb(col)
    elif kind == 4 and "thick" in maps:
        t = maps["thick"]; ok = np.isfinite(t)
        c[ok] = _ramp((t[ok] - 2.0) / 8.0, THICK)
    return c


def legend_html(kind: int) -> str:
    sw = lambda col, txt: f"<span style='color:{col}'>■</span> {html.escape(txt)}"
    if kind == 0:
        return " &nbsp; ".join([sw(c, b) for b, c in BONE_COL.items()] + [sw(OTHER, "alte oase / necunoscut")])
    if kind == 1:
        return (f"{sw(DIV_NEG, 'depresiune −2 mm')} &nbsp; {sw(DIV_MID, '0')} &nbsp; {sw(DIV_POS, 'elevație +2 mm')}"
                " &nbsp; (doar tabla externă a calotei, la ≥ 7 mm de margini)")
    if kind == 2:
        return f"{sw(SEQ[0], '1× mediana calotei')} &nbsp; {sw(SEQ[2], '2×')} &nbsp; {sw(SEQ[4], '≥ 3×')}"
    if kind == 4:
        return f"{sw(THICK[0], '2 mm')} &nbsp; {sw(THICK[2], '6 mm')} &nbsp; {sw(THICK[4], '≥ 10 mm')} &nbsp; (grosimea totală a calotei)"
    return " &nbsp; ".join(sw(MARGIN_COL[k], t) for k, t in MARGIN_TXT.items())


# ---------------------------------------------------------------------------- images
VIEWS = {"anterior": ((0, 1, 0), (0, 0, 1)), "stânga": ((-1, 0, 0), (0, 0, 1)), "dreapta": ((1, 0, 0), (0, 0, 1)),
         "superior": ((0, 0, 1), (0, 1, 0)), "posterior": ((0, -1, 0), (0, 0, 1))}


def render_views(maps, kind, mandible=None, cands=None, views=("anterior", "stânga", "dreapta", "superior"),
                 out_dir=OUT, tag="", size=(760, 640)):
    """Off-screen renders (main thread only). cands: [(id, centre_RAS, colour hex)]."""
    import pyvista as pv
    out_dir = Path(out_dir) / "imagini"; out_dir.mkdir(parents=True, exist_ok=True)
    V, F = maps["V_RAS"], maps["F"]
    mesh = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).astype(np.int64).ravel())
    mesh.point_data["rgb"] = (map_colors(maps, kind) * 255).astype(np.uint8)
    files = []
    for vname in views:
        vec, up = VIEWS[vname]
        p = pv.Plotter(off_screen=True, window_size=size)
        p.set_background("white")
        p.add_mesh(mesh, scalars="rgb", rgb=True, smooth_shading=True)
        if mandible is not None:
            p.add_mesh(mandible, color=(0.86, 0.80, 0.95), smooth_shading=True)
        if cands:
            for cid, c, col in cands:
                p.add_mesh(pv.Sphere(radius=3.2, center=c), color=col)
            p.add_point_labels(np.array([c for _, c, _ in cands]), [str(i) for i, _, _ in cands], font_size=18,
                               point_size=1, shape_opacity=0.75, always_visible=True, text_color="black")
        p.view_vector(vec, up); p.reset_camera(); p.camera.zoom(1.25)
        f = out_dir / f"{tag}_{vname}.png"
        p.screenshot(str(f)); p.close(); files.append(f)
    return files


# ---------------------------------------------------------------------------- HTML / PDF
def _img(f: Path, embed: bool, width=250):
    if embed:
        src = "data:image/png;base64," + base64.b64encode(Path(f).read_bytes()).decode()
    else:
        src = Path(f).as_uri()
    return f"<img src='{src}' width='{width}'>"


def _table(head, rows):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table border='1' cellspacing='0' cellpadding='4'><tr>{h}</tr>{b}</table>"


CSS = """body{font-family:'Segoe UI',Arial,sans-serif;font-size:10.5pt;color:#1d1d1b;max-width:1100px;margin:24px auto;padding:0 16px}
h1{font-size:18pt;margin-bottom:2px} h2{font-size:13pt;margin-top:22px;border-bottom:1px solid #ccc;padding-bottom:3px}
table{border-collapse:collapse;margin:6px 0} th{background:#f0efec;text-align:left} td,th{font-size:9.5pt;border:1px solid #bbb}
.muted{color:#5b5a56} .note{background:#faf6ea;border-left:3px solid #eda100;padding:6px 10px}"""


def build_html(state: dict, res: dict, imgs: dict, embed=True) -> str:
    ident = state.get("ident", {})
    e = lambda s: html.escape(str(s if s is not None else ""))
    out = [f"<html><head><meta charset='utf-8'><title>Raport antropologic {e(ident.get('Catkey', ''))}</title>"
           f"<style>{CSS}</style></head><body>"]
    out.append(f"<h1>Raport antropologic – craniu {e(ident.get('Catkey', ''))}</h1>"
               f"<p class='muted'>Generat {time.strftime('%Y-%m-%d %H:%M')} cu craniorecon; analiza automată din "
               f"{e(res.get('data', ''))}. Observator: {e(ident.get('RECR') or '—')}.</p>")
    out.append("<h2>1. Identificare</h2>" + _table(["Câmp", "Valoare"], [
        ["Cod specimen (Catkey)", e(ident.get("Catkey"))], ["Individ", e(ident.get("Indiv"))],
        ["Sit / context", e(ident.get("site"))], ["Sex (estimat de observator)", e(ident.get("sex"))],
        ["Vârstă (estimată de observator)", e(ident.get("age"))], ["Observații generale", e(ident.get("notes"))]]))
    st = res.get("statistici", {})
    out.append("<h2>2. Material și metodă</h2>"
               f"<p>Scanare de suprafață (fără culoare), rezoluție medie {st.get('rezolutie_scanare_mm', '?')} mm între vârfuri. "
               "Toate observațiile automate privesc <b>doar osul original</b>; zonele reconstruite (oglindire, model statistic) "
               "nu intră în inventar, patologii sau tafonomie. Oasele se identifică prin atlasul BodyParts3D deformat pe modelul "
               f"statistic de formă (referința {e(res.get('referinta_model', ''))}) potrivit pe specimen.</p>"
               "<p class='note'>Candidații de mai jos sunt <b>semnalări geometrice pentru observator</b>, nu diagnostice. "
               "Fără culoare și textură, criteriile cromatice (colorația marginilor de fractură, colorații, ardere) nu pot fi "
               "evaluate automat; porii mai mici de ~2× rezoluția scanării nu sunt detectabili.</p>")
    # inventory
    inv = state.get("inventory", {})
    rows = []
    for r in res.get("inventar", []):
        code = inv.get(r["field"], r["code_auto"])
        pct = r.get("pct_seg", r["pct"])
        rows.append([e(r["label"]), e(r["field"]), ("—" if pct is None else f"{pct:.0f}%") + (" (segmente)" if "pct_seg" in r else ""),
                     f"{code} – {e(INV_CODES[code])}" + (" <i>(modificat)</i>" if code != r["code_auto"] else "")])
    out.append("<h2>3. Inventar (coduri Osteoware / Buikstra &amp; Ubelaker)</h2>"
               "<p>Procentul = fracțiunea suprafeței osului (în modelul potrivit pe specimen) acoperită de os original.</p>"
               + _table(["Os", "Câmp Osteoware", "Păstrat (automat)", "Cod"], rows)
               + (f"<p>Dentiție: {e(state.get('teeth', ''))}</p>" if state.get("teeth") else "")
               + "".join(_img(f, embed) for f in imgs.get("oase", [])) + f"<p class='muted'>{legend_html(0)}</p>")
    # pathology
    cs = state.get("cands", {})
    allc = res.get("candidati", [])
    cands = [c for c in allc if c.get("kind") != "seg_deteriorare"]
    damage = [c for c in allc if c.get("kind") == "seg_deteriorare" and status_of(c, cs) != "respins"]
    def cstate(c):
        return cs.get(str(c["id"]), {})
    conf = [c for c in cands if status_of(c, cs) == "confirmat"]
    unchecked = [c for c in cands if status_of(c, cs) == "necontrolat"]
    rej = [c for c in cands if status_of(c, cs) == "respins"]
    def crow(c):
        s = cstate(c); code = s.get("code", c["code"]); o = find_code(code[0], code[2]) if code else None
        return [str(c["id"]), e(KIND_RO.get(c["kind"], c["kind"])), e(c["bone"]), e({"dr": "dreapta", "st": "stânga"}.get(c["side"], "mediană")),
                f"{c['size'][0]:.0f} × {c['size'][1]:.0f} mm", e(c["details"]),
                e(f"{code[0]}.{code[1]}.{code[2]} {o['text']}" if o else ""), e(s.get("note", ""))]
    head = ["#", "Tip", "Os", "Latura", "Dimensiune", "Semnalare automată", "Cod Osteoware", "Notă observator"]
    nseg = sum(1 for c in cands if c.get("source") == "segment")
    out.append("<h2>4. Patologii</h2>"
               f"<p>{len(cands) - nseg} candidați semnalați automat și {nseg} leziuni delimitate de observator (segmente): "
               f"{len(conf)} confirmate, {len(unchecked)} necontrolate, {len(rej)} respinse.</p>"
               + ("<h3>Confirmate de observator</h3>" + _table(head, [crow(c) for c in conf]) if conf else "<p>Nicio patologie confirmată.</p>")
               + ("<h3>Semnalate automat, încă necontrolate</h3>" + _table(head, [crow(c) for c in unchecked]) if unchecked else "")
               + "".join(_img(f, embed) for f in imgs.get("candidati", [])))
    if imgs.get("abateri"):
        out.append("<p><b>Abateri locale de la suprafața netedă</b></p>" + "".join(_img(f, embed) for f in imgs["abateri"])
                   + f"<p class='muted'>{legend_html(1)}</p>")
    # taphonomy
    tp, ta = state.get("taph", {}), res.get("tafonomie_auto", {})
    flags = [f"{grp}: " + ", ".join(lab for f, lab in items if tp.get(f)) for grp, items in TAPH_GROUPS.items()
             if any(tp.get(f) for f, _ in items)]
    gro = st.get("grosime_calota_la_margini_mm") or {}
    dmg = ("<p><b>Zone deteriorate delimitate de observator</b></p>" + _table(
        ["#", "Zonă", "Os", "Latura", "Aspect", "Dimensiune", "Arie", "Notă"],
        [[e(c["id"]), e(c["title"]), e(c["bone"]), e({"dr": "dreapta", "st": "stânga"}.get(c["side"], "mediană")),
          e(ASPECT_CODES.get(c["aspect"], "")), f"{c['size'][0]:.0f} × {c['size'][1]:.0f} mm", f"{c['area_mm2'] / 100:.1f} cm²",
          e(cs.get(str(c["id"]), {}).get("note", ""))] for c in damage])) if damage else ""
    out.append("<h2>5. Tafonomie</h2>" + _table(["Câmp", "Valoare"], [
        ["Intemperizare (Behrensmeyer)", e(WEATHERING.get(tp.get("Bone weathering", -1), ""))],
        ["Culoarea osului", e(BONE_COLOR.get(tp.get("Bone color", -1), ""))],
        ["Modificări observate", e("; ".join(flags) or "niciuna marcată")],
        ["Comentarii", e(tp.get("Comments", ""))]]) +
        f"<p>Măsurat automat: {ta.get('margini', 0)} margini de fractură pe calotă (~{ta.get('lungime_margini_mm', 0)} mm în total): "
        f"{ta.get('margini_postmortem', 0)} cu aspect postmortem, {ta.get('margini_posibil_perimortem', 0)} posibil perimortem, "
        f"{ta.get('margini_nedeterminate', 0)} nedeterminate. Grosimea calotei la margini: mediana {gro.get('mediana', '?')} mm "
        f"(p10–p90 {gro.get('p10', '?')}–{gro.get('p90', '?')} mm).</p>"
        + _table(["#", "Os", "Latura", "Lungime", "Grosime", "Abatere de la 90°", "Rugozitate", "Clasificare"],
                 [[str(m["id"]), e(m["bone"]), e(m["side"]), f"{m['length_mm']} mm", f"{m['thickness_mm']} mm",
                   f"{m['angle_dev_deg']}°", f"{m['rough_rel']}×", e(m["cls"])] for m in res.get("margini", [])[:25]])
        + "".join(_img(f, embed) for f in imgs.get("margini", [])) + f"<p class='muted'>{legend_html(3)}</p>" + dmg)
    cm = state.get("_craniometrie")
    if cm:
        srcro = {"observat": "observat", "oglindit": "<b>din oglindire</b>", "model": "<b>din model</b>",
                 "reconstruit": "<b>din reconstrucție</b>"}
        mrows = [[e(r["code"]), e(r["descr"]), e(r["points"]) + (f" ({SIDE_RO_R.get(r['side'], '')})" if r.get("side") else ""),
                  f"{r['value']:.1f}", srcro.get(r.get("source") or ("observat" if r["observed"] else "reconstruit"))]
                 for r in cm["rows"] if r["value"] is not None]
        irows = [[e(tr(i["name"])), e(i["formula"]), f"{i['value']:.1f}",
                  srcro.get(i.get("source") or ("observat" if i["observed"] else "reconstruit"))] for i in cm["indices"]]
        missing = [r["code"] for r in cm["rows"] if r["value"] is None]
        out.append("<h2>Craniometrie</h2>"
                   f"<p>Măsurate pe {e(cm['surface'])}. Distanțele sunt corzi în linie dreaptă, iar arcurile urmează suprafața "
                   "(drum minim, netezit). Sursa unei măsurători e partea cea mai puțin sigură dintre punctele ei (și, la arcuri, "
                   "tot drumul): <i>observat</i> = os original, <i>din oglindire</i> = osul simetric al aceluiași individ, "
                   "<i>din model</i> = prezis de modelul statistic, cu incertitudinea acestuia.</p>"
                   + (_table(["Cod", "Măsurătoare", "Puncte", "mm", "Sursă"], mrows) if mrows else "<p>Nicio măsurătoare.</p>")
                   + (_table(["Indice", "Formula", "Valoare", "Sursă"], irows) if irows else "")
                   + (f"<p class='muted'>Neîncă măsurate: {', '.join(missing)}.</p>" if missing else ""))
    segt = state.get("_seg_tables")
    if segt:
        rows = []
        for part, tab in segt.items():
            for r in tab:
                rows.append([e({"craniu": "craniu", "mandibula": "mandibulă"}.get(part, part)), e(r["nume"]), e(r["tip"]),
                             e((r["os"] + " " + r["latura"]).strip() or "—"), f"{r['arie_cm2']:.1f}"])
        out.append("<h2>Segmente (delimitate de observator)</h2><p>Regiuni ale suprafeței originale: oase pe suturi, "
                   "leziuni, deteriorări. Inventarul folosește segmentele de tip os acolo unde există.</p>"
                   + _table(["Piesa", "Segment", "Tip", "Os / latura", "Arie cm²"], rows)
                   + "".join(_img(f, embed) for f in imgs.get("segmente", [])))
    rec = state.get("reconstructie")
    if rec:
        out.append("<h2>6. Reconstrucția (informativ)</h2><p>" + e(rec) + "</p>")
    out.append("<h2>Anexe</h2><p>CSV cu numele de câmp Osteoware (pentru introducere manuală în Osteoware): "
               "<code>inventar_osteoware.csv</code>, <code>patologii_osteoware.csv</code>, <code>tafonomie_osteoware.csv</code>. "
               "Analiza completă: <code>analiza.json</code>.</p></body></html>")
    return "".join(out)


def write_pdf(html_text: str, pdf_path: Path):
    """PDF through Qt's rich-text engine (needs a QGuiApplication)."""
    from PySide6 import QtCore, QtGui
    doc = QtGui.QTextDocument()
    doc.setDefaultStyleSheet(CSS.replace("max-width:1100px;margin:24px auto;padding:0 16px", ""))
    doc.setHtml(html_text)
    w = QtGui.QPdfWriter(str(pdf_path))
    w.setPageSize(QtGui.QPageSize(QtGui.QPageSize.A4))
    w.setPageMargins(QtCore.QMarginsF(14, 14, 14, 14), QtGui.QPageLayout.Millimeter)
    w.setResolution(150)
    doc.setPageSize(QtCore.QSizeF(w.width(), w.height()))
    doc.print_(w)


def render_segments(meshes, out_dir, views=("anterior", "stânga", "dreapta", "superior"), size=(760, 640)):
    """meshes: pyvista PolyData with cell 'rgb' (segments), already in world coordinates."""
    import pyvista as pv
    out_dir = Path(out_dir) / "imagini"; out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for vname in views:
        vec, up = VIEWS[vname]
        p = pv.Plotter(off_screen=True, window_size=size); p.set_background("white")
        for m in meshes:
            p.add_mesh(m, scalars="rgb", rgb=True, preference="cell")
        p.view_vector(vec, up); p.reset_camera(); p.camera.zoom(1.25)
        f = out_dir / f"segmente_{vname}.png"; p.screenshot(str(f)); p.close(); files.append(f)
    return files


def export_report(state: dict, res: dict, maps: dict, mandible_pv=None, out=OUT, log=print, segments=None,
                  craniometry=None, landmarks=None, T_in=None) -> dict:
    """Renders, HTML (self-contained), PDF and the Osteoware CSVs. Main thread (rendering)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cs = state.get("cands", {})
    marks = [(c["id"], c["centre_RAS"], STATUS[status_of(c, cs)][0])
             for c in res.get("candidati", []) if status_of(c, cs) != "respins"]
    if craniometry:
        state = dict(state, _craniometrie=craniometry)
    imgs = dict(oase=render_views(maps, 0, mandible_pv, views=("anterior", "stânga", "dreapta"), out_dir=out, tag="oase"),
                candidati=render_views(maps, 0, None, marks, views=("superior", "stânga", "dreapta", "posterior"), out_dir=out, tag="candidati"),
                abateri=render_views(maps, 1, None, views=("superior", "stânga", "dreapta", "posterior"), out_dir=out, tag="abateri"),
                margini=render_views(maps, 3, None, views=("superior", "stânga", "dreapta"), out_dir=out, tag="margini"))
    if segments and segments.get("meshes"):
        imgs["segmente"] = render_segments(segments["meshes"], out)
        state = dict(state, _seg_tables=segments.get("tables", {}))
    from .i18n import tr
    h = tr(build_html(state, res, imgs, embed=True))
    (out / "raport.html").write_text(h, encoding="utf-8")
    write_pdf(tr(build_html(state, res, imgs, embed=False)), out / "raport.pdf")
    inv = {r["field"]: state.get("inventory", {}).get(r["field"], r["code_auto"]) for r in res.get("inventar", [])}
    patho = []
    for c in res.get("candidati", []):
        s = cs.get(str(c["id"]), {})
        if status_of(c, cs) == "confirmat" and c.get("kind") != "seg_deteriorare":
            code = s.get("code", c["code"]) or ("", "", "")
            patho.append(dict(type=code[0], code=code[2], bone=c["bone_code"], side=c["side_code"], aspect=c.get("aspect", 1),
                              descr=f"#{c['id']} {tr(KIND_RO.get(c['kind'], c['kind']))}; {s.get('note', '')}".strip("; ")))
    ident = dict(state.get("ident", {}), inv_comments=state.get("teeth", ""))
    taph = dict(state.get("taph", {}))
    dmg = [c for c in res.get("candidati", []) if c.get("kind") == "seg_deteriorare" and status_of(c, cs) != "respins"]
    if dmg:                                    # Osteoware taphonomy is per individual: the zones go into the comments
        taph["Comments"] = "; ".join([taph.get("Comments", "")] + [f"{c['title']} ({tr(c['bone'])}, {c['area_mm2'] / 100:.1f} cm²)"
                                                                     for c in dmg]).strip("; ")
    csvs = export_csv(out, ident, inv, patho, taph)
    if craniometry:
        csvs.append(export_craniometry(out, ident, craniometry["rows"]))
    if landmarks:
        csvs += export_landmarks(out, landmarks, T_in)
    json.dump(state, open(out / "stare_raport.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    log(f"raport exportat în {out}: raport.html, raport.pdf, " + ", ".join(f.name for f in csvs))
    return dict(html=out / "raport.html", pdf=out / "raport.pdf", csv=csvs)


def export_craniometry(out: Path, ident: dict, rows: list) -> Path:
    """CranMetr fields of Osteoware (mm, one decimal); measurements from the reconstruction are listed in Comments."""
    import csv
    f = out / "craniometrie_osteoware.csv"
    codes = [r["code"] for r in rows]
    mir = [r["code"] for r in rows if r["value"] is not None and r.get("source") == "oglindit"]
    recon = [r["code"] for r in rows if r["value"] is not None and not r["observed"] and r.get("source") != "oglindit"]
    with open(f, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["Catkey", "Indiv", "RECR"] + codes + ["Comments"])
        w.writerow([ident.get("Catkey", ""), ident.get("Indiv", ""), ident.get("RECR", "")]
                   + ["" if r["value"] is None else f"{r['value']:.1f}" for r in rows]
                   + ["; ".join(x for x in ((tr("din oglindire:") + " " + ", ".join(mir)) if mir else "",
                                            (tr("din model:") + " " + ", ".join(recon)) if recon else "") if x)])
    return f


def export_landmarks(out: Path, lm: dict, T_in=None) -> list:
    """Landmarks: 3D Slicer .fcsv (session frame, RAS mm) and CSV in the coordinates and units of the input file."""
    from .craniometry import info
    from .i18n import tr
    f1, f2 = out / "landmarkuri_RAS.fcsv", out / "landmarkuri_coordonate_fisier.csv"
    lines = ["# Markups fiducial file version = 4.11", "# CoordinateSystem = RAS",
             "# columns = id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID"]
    Ti = np.linalg.inv(np.asarray(T_in)) if T_in is not None else np.eye(4)
    rows = ["cheie;nume;latura;x;y;z;sursa"]
    for i, (k, v) in enumerate(lm.items()):
        p = np.asarray(v["pos"], float); name, side, _ = info(k); name = tr(name)
        lines.append(f"{i},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},0,0,0,1,1,1,0,{k},{name},")
        q = Ti[:3, :3] @ p + Ti[:3, 3]
        rows.append(f"{k};{name};{side};{q[0]:.6g};{q[1]:.6g};{q[2]:.6g};{tr(v.get('status', ''))}")
    f1.write_text("\n".join(lines), encoding="utf-8"); f2.write_text("\n".join(rows), encoding="utf-8-sig")
    return [f1, f2]


# exported for the GUI
__all__ = ["MAP_NAMES", "map_colors", "legend_html", "export_report", "STATUS", "KIND_RO", "PATH_TYPES",
           "SIDE_CODES", "ASPECT_CODES"]
