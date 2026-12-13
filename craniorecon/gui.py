"""Interfață grafică: markeri anatomici, planuri de simetrie, oglindire supervizată, articulare.

Pornire:  .venv\\Scripts\\python -m craniorecon.gui      (sau dublu-clic pe porneste_gui.bat)

Navigare 3D: clic-stânga + trage = rotire, rotița = zoom, Shift + clic-stânga = deplasare.
CLIC-DREAPTA pe os = acțiunea modului curent (plasează markerul selectat / adaugă zonă de excludere).
„✋ Mută cu mouse-ul” activ: clic-stânga + trage mută mandibula sau craniul (translație, pe o axă sau liber).
„📥 Importă craniu / mandibulă” înlocuiește osul cu alt fișier; butoanele opac/transparent sunt lângă bifele oaselor.
"""
from __future__ import annotations

import contextlib
import copy
from dataclasses import replace as dc_replace
import ctypes
import io
import json
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import open3d as o3d
import pyvista as pv
import vtk
from PySide6 import QtCore, QtGui, QtWidgets
from pyvistaqt import QtInteractor

from .i18n import LANGS, get_lang, tr
from .landmarks import CRANIUM_MARKERS, MANDIBLE_MARKERS, MarkerSet
from scipy.spatial import cKDTree

from .session import Session, apply_T, plane_transform

COL = dict(bone=(0.92, 0.88, 0.78), mand=(0.86, 0.80, 0.95), mirror=(0.35, 0.6, 0.95),
           median=(1.0, 0.85, 0.0), st=(0.1, 0.75, 0.2), dr=(0.9, 0.15, 0.15), off=(0.6, 0.6, 0.6),
           sel=(0.0, 0.9, 1.0), excl=(1.0, 0.2, 0.2), plane_c=(1.0, 0.55, 0.1), plane_m=(0.6, 0.3, 0.9))
DESCR = {c: d for c, _, _, d in CRANIUM_MARKERS + MANDIBLE_MARKERS}
KIND_LABEL = {"median": "median", "bilateral": "bilateral", "referinta": "referință"}


def plane_report_lines(rep: dict) -> list:
    """Short lines describing a fitted plane: fit, random uncertainty, prior sensitivity, fossae."""
    out = [f"{rep.get('n_median', 0)} markeri mediani, {rep.get('n_pairs', 0)} perechi; RMS {rep.get('rms_mm', 0):.2f} mm"]
    if "tilt_vs_prior_deg" in rep:
        out.append(f"față de planul inițial: {rep['tilt_vs_prior_deg']:.2f}°, {rep.get('shift_vs_prior_mm', 0):+.2f} mm")
    u = rep.get("incertitudine")
    if u:
        src = "din plasări repetate" if u.get("pooled_sd_mm") else "presupus, o singură plasare"
        cond = rep.get("prior_used") and rep.get("sensibilitate_prior_mm", 0) > 3
        out.append(f"Incertitudine (zgomot de plasare {u['sigma_mm']:.1f} mm, {src}): "
                   f"imaginea oglindită a punctului „{u['punct']}” se mută p50 {u['far_p50_mm']:.1f} mm, "
                   f"p95 {u['far_p95_mm']:.1f} mm" + (" (condiționată de planul inițial)" if cond else ""))
    fo = rep.get("fose")
    if fo:
        ln = f"Fose: distanță la plan {fo['h_mm']:.1f} mm (lățime {2 * fo['h_mm']:.1f} mm)"
        if fo.get("asym_mm") is not None:
            ln += f", asimetrie dreapta−stânga {fo['asym_mm']:+.1f} mm"
            if abs(fo["asym_mm"]) > 3:
                ln += " – mare, verifică markerii fg"
        out.append(ln + f"; centrul condilului: {'automat' if fo['condil_sursa'] == 'auto' else 'manual'}")
        for lv in rep.get("levers", []):
            out.append(f"Pârghie condil–fosă: rezidual {lv['residual_mm']:+.1f} mm ({lv['residual_sigma']:.1f} σ)"
                       + (" – CONFLICT cu markerii" if lv["conflict"] else ""))
        fm = rep.get("fata_de_markeri")
        if fm:
            out.append(f"Față de planul fără fose: {fm['unghi_deg']:.1f}°, condilul oglindit {fm['condil_mm']:.1f} mm; "
                       f"RMS markeri {fm['rms_crestere_mm']:+.2f} mm față de markerii singuri")
    if "latime_condili_mm" in rep:
        out.append(f"Lățime între centrele condililor (după oglindire): {rep['latime_condili_mm']:.1f} mm")
    if "sensibilitate_prior_mm" in rep and not fo:
        s = rep["sensibilitate_prior_mm"]
        out.append(f"Sensibilitate la planul inițial: condilul oglindit se mută {s:.1f} mm"
                   + (" – markerii singuri nu fixează planul; folosește fosele" if s > 3 else ""))
    return out


def to_pv(m: o3d.geometry.TriangleMesh) -> pv.PolyData:
    # copies: VTK must never point into open3d's buffers (a mesh freed on a worker thread while the
    # view renders it = reading freed memory; this froze the GUI during imports)
    V = np.array(m.vertices, dtype=np.float64, copy=True); F = np.asarray(m.triangles)
    pd = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).astype(np.int64).ravel())
    if m.has_vertex_colors():
        pd.point_data["rgb"] = (np.clip(np.asarray(m.vertex_colors), 0, 1) * 255).astype(np.uint8)
    return pd


class Cancelled(Exception):
    """Raised inside a worker thread when the user presses ⏹ Oprește."""


class Worker(QtCore.QThread):
    log = QtCore.Signal(str)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(self, fn):
        super().__init__(); self.fn = fn; self._tid = None

    def run(self):
        from .ssm import UnusableModel
        sig = self.log
        self._tid = threading.get_ident()

        class W(io.TextIOBase):
            def write(self, t):
                if t.strip():
                    sig.emit(t.rstrip())
                return len(t)
        try:
            with contextlib.redirect_stdout(W()):
                r = self.fn()
            self.done.emit(r)
        except Cancelled:
            self.cancelled.emit()
        except UnusableModel as e:                       # the reason is enough; no traceback
            self.failed.emit(str(e))
        except Exception:
            self.failed.emit(traceback.format_exc())

    def cancel(self):
        """Asynchronous exception in the worker thread: takes effect at the next Python instruction (a long
        numpy / open3d call finishes first)."""
        if self.isRunning() and self._tid is not None:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(self._tid), ctypes.py_object(Cancelled))


class HelpBox(QtWidgets.QFrame):
    """Short instruction always visible + details on demand (less text on screen)."""

    def __init__(self, summary: str, details: str = ""):
        super().__init__(); self.setObjectName("helpBox")
        L = QtWidgets.QVBoxLayout(self); L.setContentsMargins(10, 6, 6, 6); L.setSpacing(4)
        top = QtWidgets.QHBoxLayout()
        s = QtWidgets.QLabel(summary); s.setWordWrap(True); s.setTextFormat(QtCore.Qt.RichText)
        top.addWidget(s, 1)
        self.det = QtWidgets.QLabel(details); self.det.setWordWrap(True); self.det.setTextFormat(QtCore.Qt.RichText)
        self.det.setVisible(False); self.det.setObjectName("helpDetails")
        if details:
            b = QtWidgets.QToolButton(); b.setText("detalii ▾"); b.setCheckable(True); b.setAutoRaise(True)
            b.toggled.connect(lambda on: (self.det.setVisible(on), b.setText("ascunde ▴" if on else "detalii ▾")))
            top.addWidget(b, 0, QtCore.Qt.AlignTop)
        L.addLayout(top); L.addWidget(self.det)


def app_icon() -> QtGui.QIcon:
    """The craniorecon logo (assets/craniorecon.svg, transparent background)."""
    return QtGui.QIcon(str(Path(__file__).with_name("assets") / "craniorecon.svg"))


def primary(b: QtWidgets.QPushButton) -> QtWidgets.QPushButton:
    """Main action of a step: accent colour (see the theme)."""
    b.setObjectName("primary"); b.setMinimumHeight(32)
    return b


# model completion: the model is the mean of this many fits on different draws of points on the bone (ssm.fit_draws).
# results/26: 5 draws halve the draw-to-draw spread of the completion, same accuracy; ~1.5–2 min more than one draw.
SSM_DRAWS = 5
PROV_COL = {"observat": "#0ca30c", "oglindit": "#2a78d6", "model": "#b8701a", "reconstruit": "#b8701a"}
SOURCE_RO = {"observat": "observat", "oglindit": "din oglindire", "model": "din model", "reconstruit": "din reconstrucție"}


def step_icon(state: str) -> QtGui.QIcon:
    """'done' = green check, 'current' = blue dot, 'todo' = grey ring."""
    pm = QtGui.QPixmap(36, 36); pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm); p.setRenderHint(QtGui.QPainter.Antialiasing)
    if state == "done":
        p.setBrush(QtGui.QColor("#0ca30c")); p.setPen(QtCore.Qt.NoPen); p.drawEllipse(3, 3, 30, 30)
        pen = QtGui.QPen(QtGui.QColor("white"), 4); pen.setCapStyle(QtCore.Qt.RoundCap); p.setPen(pen)
        p.drawPolyline([QtCore.QPointF(10, 18.5), QtCore.QPointF(15.5, 24), QtCore.QPointF(26, 12)])
    elif state == "current":
        p.setBrush(QtGui.QColor("#2a78d6")); p.setPen(QtCore.Qt.NoPen); p.drawEllipse(7, 7, 22, 22)
    else:
        p.setBrush(QtCore.Qt.NoBrush); p.setPen(QtGui.QPen(QtGui.QColor("#9b9a95"), 3)); p.drawEllipse(7, 7, 22, 22)
    p.end()
    return QtGui.QIcon(pm)


THEMES = {
    "luminoasă": dict(bg="#f6f5f2", panel="#ffffff", text="#1d1d1b", muted="#5b5a56", border="#d9d6cf", accent="#2a78d6",
                      accent2="#256abf", help="#eef4fc", alt="#f3f2ee", sel="#cde2fb", view=("#ffffff", "#e6ebf1")),
    "întunecată": dict(bg="#1f1f1e", panel="#2a2a28", text="#f0efec", muted="#c3c2b7", border="#43433f", accent="#3987e5",
                       accent2="#2a78d6", help="#243246", alt="#30302d", sel="#184f95", view=("#1c1d20", "#3a3d43")),
}


def theme_qss(t: dict) -> str:
    return f"""
    QWidget {{ font-size: 10pt; }}
    QMainWindow, QDialog {{ background: {t['bg']}; }}
    QWidget#sidePanel, QScrollArea > QWidget > QWidget {{ background: {t['panel']}; }}
    QLabel {{ color: {t['text']}; }}
    QLabel#muted, QLabel#helpDetails {{ color: {t['muted']}; }}
    QGroupBox {{ border: 1px solid {t['border']}; border-radius: 7px; margin-top: 16px; padding: 10px 8px 8px 8px;
                font-weight: 600; color: {t['text']}; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
    QPushButton {{ border: 1px solid {t['border']}; border-radius: 6px; padding: 5px 12px; background: {t['alt']}; color: {t['text']}; }}
    QPushButton:hover {{ border-color: {t['accent']}; }}
    QPushButton:pressed, QPushButton:checked {{ background: {t['sel']}; }}
    QPushButton:disabled {{ color: {t['muted']}; }}
    QPushButton#primary {{ background: {t['accent']}; color: white; border: none; font-weight: 600; padding: 7px 16px; }}
    QPushButton#primary:hover {{ background: {t['accent2']}; }}
    QToolButton {{ border-radius: 5px; padding: 4px 7px; color: {t['text']}; }}
    QToolButton:hover {{ background: {t['alt']}; }}
    QToolButton:checked {{ background: {t['sel']}; }}
    QToolBar {{ background: {t['panel']}; border: none; border-bottom: 1px solid {t['border']}; spacing: 3px; padding: 3px 6px; }}
    QTabWidget::pane {{ border: none; }}
    QTabBar::tab {{ padding: 7px 6px; color: {t['muted']}; border: none; border-bottom: 2px solid transparent; }}
    QTabBar::tab:selected {{ color: {t['text']}; border-bottom: 2px solid {t['accent']}; font-weight: 600; }}
    QTabBar::tab:hover {{ color: {t['text']}; }}
    QFrame#helpBox {{ background: {t['help']}; border-left: 3px solid {t['accent']}; border-radius: 4px; }}
    QTableWidget {{ gridline-color: {t['border']}; selection-background-color: {t['sel']}; selection-color: {t['text']};
                   alternate-background-color: {t['alt']}; }}
    QHeaderView::section {{ background: {t['alt']}; color: {t['text']}; border: none; border-bottom: 1px solid {t['border']}; padding: 4px; }}
    QStatusBar {{ background: {t['panel']}; border-top: 1px solid {t['border']}; }}
    QDockWidget::title {{ background: {t['alt']}; padding: 4px; }}
    QPlainTextEdit {{ font-family: Consolas, monospace; font-size: 9pt; }}
    """


class PartPanel(QtWidgets.QWidget):
    """Tab for one structure: markers, plane, exclusion zones, mirroring."""

    def __init__(self, app: "MainWindow", part: str):
        super().__init__()
        self.app, self.part = app, part
        L = QtWidgets.QVBoxLayout(self)
        L.addWidget(HelpBox(
            "Plasează markerii pe repere, calculează <b>planul de simetrie</b>, apoi <b>▶ Rulează oglindirea</b>.",
            "1) <b>Sugerează automat</b> pune markeri pe profilul planului curent (doar punct de plecare).<br>"
            "2) Selectează un marker în tabel, alege modul <b>Plasează marker</b> și dă <b>clic-dreapta</b> pe reperul "
            "anatomic real. Debifează markerii nesiguri.<br>"
            "3) <b>Calculează planul</b>, verifică imaginea în oglindă (albastru), adaugă <b>zone de excludere</b> unde "
            "oglinda ar dubla os existent (ex. dinți), apoi <b>Rulează oglindirea</b>.<br>"
            "Orice modificare de markeri, plan sau zone se poate anula cu <b>Ctrl+Z</b>."))
        top = QtWidgets.QHBoxLayout()
        self.b_run_top = primary(QtWidgets.QPushButton("▶ Rulează oglindirea"))
        self.b_run_top.clicked.connect(lambda: self.run_mirror())
        top.addWidget(self.b_run_top); top.addStretch(1)
        L.addLayout(top)

        # markers table
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Marker", "Tip", "Sursă", "Folosit", "Rezid. mm"])
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self.app.refresh_markers)
        self.table.itemChanged.connect(self._item_changed)
        self.table.setMinimumHeight(260)
        L.addWidget(self.table, 3)

        row = QtWidgets.QHBoxLayout()
        for txt, fn in (("Sugerează automat", self.suggest), ("Șterge poziția", self.clear_marker),
                        ("Încarcă markeri…", self.load_markers), ("Salvează markeri…", self.save_markers)):
            b = QtWidgets.QPushButton(txt); b.clicked.connect(fn); row.addWidget(b)
        L.addLayout(row)

        # repeated blind placement: every marker placed again without seeing the earlier placements
        rg = QtWidgets.QGroupBox("Plasare repetată (runde oarbe)")
        rl = QtWidgets.QGridLayout(rg)
        self.b_round = QtWidgets.QPushButton("Începe o rundă"); self.b_round.clicked.connect(self.start_round)
        self.b_round_close = QtWidgets.QPushButton("Închide runda"); self.b_round_close.clicked.connect(self.close_round)
        self.b_round_cancel = QtWidgets.QPushButton("Anulează runda"); self.b_round_cancel.clicked.connect(self.cancel_round)
        self.b_round.setToolTip("Pozițiile de până acum se ascund; plasează din nou fiecare marker de la zero. "
                                "La închidere, poziția fiecărui marker devine media rundelor, iar împrăștierea lor "
                                "dă incertitudinea planului.")
        self.lbl_round = QtWidgets.QLabel(""); self.lbl_round.setWordWrap(True)
        rl.addWidget(self.b_round, 0, 0); rl.addWidget(self.b_round_close, 0, 1); rl.addWidget(self.b_round_cancel, 0, 2)
        rl.addWidget(self.lbl_round, 1, 0, 1, 3)
        L.addWidget(rg)

        # modes
        mode = QtWidgets.QGroupBox("Mod clic-dreapta")
        ml = QtWidgets.QHBoxLayout(mode)
        self.rb_nav = QtWidgets.QRadioButton("Doar navigare"); self.rb_nav.setChecked(True)
        self.rb_place = QtWidgets.QRadioButton("Plasează marker")
        self.rb_excl = QtWidgets.QRadioButton("Zonă de excludere")
        for rb in (self.rb_nav, self.rb_place, self.rb_excl):
            ml.addWidget(rb)
        L.addWidget(mode)

        # plane
        pg = QtWidgets.QGroupBox("Plan de simetrie")
        pl = QtWidgets.QGridLayout(pg)
        self.cb_prior = QtWidgets.QCheckBox("regularizare spre planul inițial"); self.cb_prior.setChecked(True)
        b_fit = QtWidgets.QPushButton("Calculează planul din markeri"); b_fit.clicked.connect(self.fit)
        b_reset = QtWidgets.QPushButton("Resetează planul"); b_reset.clicked.connect(self.reset_plane)
        self.lbl_plane = QtWidgets.QLabel("plan inițial"); self.lbl_plane.setWordWrap(True)
        self.cb_show_plane = QtWidgets.QCheckBox("arată planul"); self.cb_show_plane.setChecked(True)
        self.cb_show_mirror = QtWidgets.QCheckBox("arată imaginea în oglindă (albastru)")
        for cb in (self.cb_show_plane, self.cb_show_mirror):
            cb.toggled.connect(lambda _: self.app.refresh_part(self.part))
        pl.addWidget(b_fit, 0, 0); pl.addWidget(b_reset, 0, 1); pl.addWidget(self.cb_prior, 1, 0, 1, 2)
        pl.addWidget(self.cb_show_plane, 2, 0); pl.addWidget(self.cb_show_mirror, 2, 1)
        self.cb_fossae = self.sp_sigma_h = None
        if part == "mandibula":
            self.cb_fossae = QtWidgets.QCheckBox("constrânge cu fosele mandibulare ale craniului (markerii fg)")
            self.cb_fossae.setToolTip(
                "Centrul capului condilian trebuie să stea la aceeași distanță de planul mandibulei ca centrul "
                "fosei mandibulare față de planul craniului. Condilul e la ~100 mm de simfiză: fixează rotația "
                "planului, pe care markerii simfizei singuri nu o pot fixa. Plasează întâi pe craniu "
                "„Fosa mandibulară – centru” (o parte ajunge).")
            self.sp_sigma_h = QtWidgets.QDoubleSpinBox(); self.sp_sigma_h.setRange(0.5, 6.0)
            self.sp_sigma_h.setSingleStep(0.1); self.sp_sigma_h.setValue(1.8); self.sp_sigma_h.setSuffix(" mm")
            self.sp_sigma_h.setToolTip(
                "Cât de sigură e distanța fosă–plan ca distanță condil–plan: ~1.8 mm pentru fose reale pe un "
                "craniu complet, ~2.5 mm pentru fose prezise de model (craniu completat). Perechea centrul fosei – "
                "centrul capului condilian nu a fost validată pe cranii de referință.")
            row_f = QtWidgets.QHBoxLayout()
            row_f.addWidget(QtWidgets.QLabel("incertitudine fosă–condil σ:")); row_f.addWidget(self.sp_sigma_h)
            row_f.addStretch(1)
            pl.addWidget(self.cb_fossae, 3, 0, 1, 2); pl.addLayout(row_f, 4, 0, 1, 2)
        pl.addWidget(self.lbl_plane, 5, 0, 1, 2)
        L.addWidget(pg)

        # exclusions
        eg = QtWidgets.QGroupBox("Zone de excludere (os oglindit NU se adaugă aici)")
        el = QtWidgets.QGridLayout(eg)
        self.sp_rad = QtWidgets.QDoubleSpinBox(); self.sp_rad.setRange(1, 40); self.sp_rad.setValue(8); self.sp_rad.setSuffix(" mm")
        self.lst_excl = QtWidgets.QListWidget(); self.lst_excl.setMaximumHeight(70)
        b_del = QtWidgets.QPushButton("Șterge zona"); b_del.clicked.connect(self.del_excl)
        b_clr = QtWidgets.QPushButton("Șterge toate"); b_clr.clicked.connect(self.clear_excl)
        el.addWidget(QtWidgets.QLabel("rază:"), 0, 0); el.addWidget(self.sp_rad, 0, 1); el.addWidget(b_del, 0, 2); el.addWidget(b_clr, 0, 3)
        el.addWidget(self.lst_excl, 1, 0, 1, 4)
        L.addWidget(eg)

        # mirroring
        mg = QtWidgets.QGroupBox("Oglindire")
        mgl = QtWidgets.QGridLayout(mg)
        self.sp_core = QtWidgets.QDoubleSpinBox(); self.sp_core.setRange(1, 15); self.sp_core.setSingleStep(0.5)
        self.sp_core.setValue(3.0 if part == "craniu" else 2.5); self.sp_core.setSuffix(" mm")
        self.sp_core.setToolTip("os oglindit mai aproape de atât de osul original e considerat asimetrie, nu lipsă")
        self.sp_rad_f = QtWidgets.QDoubleSpinBox(); self.sp_rad_f.setRange(0, 15); self.sp_rad_f.setValue(7.0 if part == "craniu" else 0.0)
        self.sp_rad_f.setSuffix(" mm"); self.sp_rad_f.setToolTip("filtru radial: respinge os oglindit dacă există os original pe aceeași rază (0 = oprit)")
        self.sp_bridge = QtWidgets.QDoubleSpinBox(); self.sp_bridge.setRange(0, 8); self.sp_bridge.setSingleStep(0.5)
        self.sp_bridge.setValue(3.0); self.sp_bridge.setSuffix(" mm")
        self.sp_bridge.setToolTip("închide fante până la 2× această valoare între osul original și cel adăugat, lângă planul median (0 = oprit)")
        self.cmb_sp = QtWidgets.QComboBox(); self.cmb_sp.addItems(["0.3", "0.4", "0.5"])
        self.cmb_sp.setCurrentText("0.4" if part == "craniu" else "0.3")
        self.b_run = QtWidgets.QPushButton("▶ Rulează oglindirea"); self.b_run.clicked.connect(self.run_mirror)
        self.cb_show_result = QtWidgets.QCheckBox("arată rezultatul (bej = original, albastru = adăugat)")
        self.cb_show_result.setChecked(True); self.cb_show_result.toggled.connect(lambda _: self.app.refresh_part(self.part))
        self.lbl_res = QtWidgets.QLabel(""); self.lbl_res.setWordWrap(True)
        mgl.addWidget(QtWidgets.QLabel("prag lipsă:"), 0, 0); mgl.addWidget(self.sp_core, 0, 1)
        mgl.addWidget(QtWidgets.QLabel("filtru radial:"), 0, 2); mgl.addWidget(self.sp_rad_f, 0, 3)
        mgl.addWidget(QtWidgets.QLabel("voxel (mm):"), 1, 0); mgl.addWidget(self.cmb_sp, 1, 1)
        mgl.addWidget(QtWidgets.QLabel("punte linie mediană:"), 1, 2); mgl.addWidget(self.sp_bridge, 1, 3)
        mgl.addWidget(self.b_run, 2, 0, 1, 4); mgl.addWidget(self.cb_show_result, 3, 0, 1, 4)
        mgl.addWidget(self.lbl_res, 4, 0, 1, 4)
        L.addWidget(mg)
        self.populate()

    # ---------------- table
    @property
    def P(self):
        return self.app.S.parts[self.part]

    def populate(self):
        self.table.blockSignals(True)
        ms = self.P.markers.markers
        self.table.setRowCount(len(ms))
        res = self.P.plane_report.get("residuals_mm", {})
        sp = self.P.markers.spread()["per_marker"]
        pend = self.P.markers.pending
        for r, m in enumerate(ms):
            it = QtWidgets.QTableWidgetItem(m.label); it.setToolTip(DESCR.get(m.code, "")); it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
            self.table.setItem(r, 0, it)
            for c, txt in ((1, KIND_LABEL.get(m.kind, m.kind)), (2, self._source_text(m, sp, pend))):
                x = QtWidgets.QTableWidgetItem(txt); x.setFlags(x.flags() & ~QtCore.Qt.ItemIsEditable); self.table.setItem(r, c, x)
            chk = QtWidgets.QTableWidgetItem(); chk.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            chk.setCheckState(QtCore.Qt.Checked if m.active else QtCore.Qt.Unchecked); self.table.setItem(r, 3, chk)
            rv = res.get(m.key)
            x = QtWidgets.QTableWidgetItem("" if rv is None else f"{rv:+.2f}"); x.setFlags(x.flags() & ~QtCore.Qt.ItemIsEditable)
            if rv is not None and abs(rv) > 2.0:
                x.setForeground(QtGui.QBrush(QtGui.QColor("red")))
            self.table.setItem(r, 4, x)
        self.table.blockSignals(False)
        self._round_status()

    @staticmethod
    def _source_text(m, sp, pend):
        if pend is not None:                                   # blind round: only this round's state is shown
            return "rundă: plasat" if m.key in pend else ("rundă: de plasat" if m.pos is not None else "neplasat")
        if m.pos is None:
            return "neplasat"
        if m.key in sp:
            n, sd = sp[m.key]
            return f"manual ×{n} (±{sd:.1f} mm)"
        return {"auto": "automat", "manual": "manual"}.get(m.source, "—")

    def _round_status(self):
        ms = self.P.markers
        inr = ms.in_round
        self.b_round.setEnabled(not inr); self.b_round_close.setEnabled(inr); self.b_round_cancel.setEnabled(inr)
        for cb in (self.cb_show_plane, self.cb_show_mirror, self.cb_show_result):   # hidden while blind
            cb.setEnabled(not inr)
        if inr:
            self.lbl_round.setText(f"Runda {ms.round_number} în curs: {len(ms.pending)} markeri plasați. "
                                   f"Pozițiile anterioare sunt ascunse; planul se calculează după închiderea rundei.")
            return
        sp = ms.spread()
        if sp["pooled_sd_mm"] is None:
            self.lbl_round.setText("O singură plasare: incertitudinea planului presupune 0.5 mm per marker.")
        else:
            self.lbl_round.setText(f"Repetabilitate: abatere standard comună {sp['pooled_sd_mm']:.2f} mm pe axă "
                                   f"({len(sp['per_marker'])} markeri plasați de ≥2 ori).")
    def _item_changed(self, item):
        if item.column() == 3:
            self.app.push_undo(f"[{self.part}] marker activ/inactiv")
            self.P.markers.markers[item.row()].active = item.checkState() == QtCore.Qt.Checked
            self.app.refresh_markers()

    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    # ---------------- actions
    def suggest(self):
        if self.P.markers.in_round:
            self.app.log("Rundă de plasare deschisă: sugestiile automate sunt oprite până o închizi."); return
        self.app.push_undo(f"[{self.part}] markeri sugerați")
        keys = self.app.S.suggest(self.part)
        self.app.log(f"[{self.part}] markeri propuși automat: {', '.join(keys) or 'niciunul'} "
                     f"(stau pe profilul planului curent; mută-i pe reperele reale)")
        if any(k.startswith("cc_") for k in keys):
            self.app.log(f"[{self.part}] centrul capului condilian e calculat din suprafață (folosit doar ca "
                         f"pârghie cu fosele, nu intră în plan); mută-l dacă nu e pe centrul capului")
        self.populate(); self.app.refresh_markers()

    def clear_marker(self):
        r = self.selected()
        if r is not None:
            self.app.push_undo(f"[{self.part}] poziție marker ștearsă")
            ms = self.P.markers; m = ms.markers[r]
            if ms.in_round:
                ms.pending.pop(m.key, None)
            else:
                m.pos, m.source, m.samples = None, "", []
            self.populate(); self.app.refresh_markers()

    def place(self, local_pos):
        r = self.selected()
        if r is None:
            self.app.log("Selectează întâi un marker în tabel."); return
        mset = self.P.markers; m = mset.markers[r]
        self.app.push_undo(f"[{self.part}] {m.label} plasat")
        mset.place(m.key, local_pos)
        self.app.log(f"[{self.part}] {m.label} plasat la {np.round(local_pos, 1).tolist()}"
                     + (f" (runda {mset.round_number})" if mset.in_round else ""))
        # advance to the next marker still to place (in a round: placed before, not yet in this round)
        ms = mset.markers
        order = list(range(r + 1, len(ms))) + list(range(0, r))
        if mset.in_round:
            nxt = next((i for i in order if ms[i].key not in mset.pending and ms[i].pos is not None),
                       next((i for i in order if ms[i].key not in mset.pending), r))
        else:
            nxt = next((i for i in order if ms[i].pos is None), r)
        self.populate(); self.table.selectRow(nxt); self.app.refresh_markers()

    def add_excl(self, local_pos):
        self.app.push_undo(f"[{self.part}] zonă de excludere adăugată")
        self.P.exclude.append((list(map(float, local_pos)), float(self.sp_rad.value())))
        self._fill_excl(); self.app.refresh_part(self.part)

    def _fill_excl(self):
        self.lst_excl.clear()
        for c, r in self.P.exclude:
            self.lst_excl.addItem(f"centru {np.round(c, 1).tolist()}  rază {r:.0f} mm")

    def del_excl(self):
        i = self.lst_excl.currentRow()
        if i >= 0:
            self.app.push_undo(f"[{self.part}] zonă de excludere ștearsă")
            del self.P.exclude[i]; self._fill_excl(); self.app.refresh_part(self.part)

    def clear_excl(self):
        self.app.push_undo(f"[{self.part}] zone de excludere șterse")
        self.P.exclude.clear(); self._fill_excl(); self.app.refresh_part(self.part)

    def fit(self):
        self.app.push_undo(f"[{self.part}] plan calculat")
        fossae = self.cb_fossae is not None and self.cb_fossae.isChecked()
        try:
            rep = self.app.S.fit(self.part, use_prior=self.cb_prior.isChecked(), use_fossae=fossae,
                                 sigma_h=self.sp_sigma_h.value() if fossae else 1.8)
        except Exception as e:
            self.app.log(f"Nu pot calcula planul: {e}"); return
        lines = plane_report_lines(rep)
        self.lbl_plane.setText("<br>".join(lines))
        for ln in lines:
            self.app.log(f"[{self.part}] plan: {ln}")
        self.populate(); self.app.refresh_part(self.part)

    def start_round(self):
        ms = self.P.markers
        if not ms.placed(active_only=False):
            self.app.log("Plasează întâi markerii o dată; runda următoare îi plasează din nou, fără să-i vezi."); return
        self.app.push_undo(f"[{self.part}] rundă de plasare începută")
        ms.start_round()
        self.app.log(f"[{self.part}] runda {ms.round_number}: pozițiile anterioare sunt ascunse; plasează din nou "
                     f"fiecare marker (clic-dreapta, modul Plasează marker).")
        self.rb_place.setChecked(True)
        first = next((i for i, m in enumerate(ms.markers) if m.pos is not None), 0)
        self.populate(); self.table.selectRow(first); self.app.refresh_all()

    def close_round(self):
        ms = self.P.markers
        if not ms.in_round:
            return
        self.app.push_undo(f"[{self.part}] rundă de plasare închisă")
        k = ms.close_round()
        sp = ms.spread()
        self.app.log(f"[{self.part}] rundă închisă: {k} markeri plasați din nou; poziția fiecăruia = media rundelor"
                     + (f"; abatere standard comună {sp['pooled_sd_mm']:.2f} mm pe axă" if sp["pooled_sd_mm"] else "")
                     + ". Recalculează planul.")
        self.populate(); self.app.refresh_all()

    def cancel_round(self):
        if self.P.markers.in_round:
            self.app.push_undo(f"[{self.part}] rundă de plasare anulată")
            self.P.markers.cancel_round(); self.app.log(f"[{self.part}] rundă anulată")
            self.populate(); self.app.refresh_all()

    def reset_plane(self):
        self.app.push_undo(f"[{self.part}] plan resetat")
        self.app.S.reset_plane(self.part); self.lbl_plane.setText("plan inițial")
        self.populate(); self.app.refresh_part(self.part)

    def run_mirror(self):
        sp, tc, rf, br = float(self.cmb_sp.currentText()), self.sp_core.value(), self.sp_rad_f.value(), self.sp_bridge.value()
        self.app.run_async(lambda: self.app.S.run_mirror(self.part, spacing=sp, t_core=tc, radial_tol=rf, midline_bridge=br),
                           self._mirror_done,
                           f"oglindire {self.part} (durează {'~3–5 min' if self.part == 'craniu' else '~30 s'})…")

    def _mirror_done(self, stats):
        txt = f"original {stats['original_cm3']:.1f} cm³, adăugat {stats['added_cm3']:.1f} cm³"
        self.lbl_res.setText(txt); self.app.log(f"[{self.part}] oglindire gata: {txt}")
        self.cb_show_mirror.setChecked(False)
        self.app.refresh_part(self.part)

    def save_markers(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Salvează markeri", f"markeri_{self.part}.json", "JSON (*.json)")
        if fn:
            self.P.markers.save(fn); self.app.log(f"salvat {fn}")

    def load_markers(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Încarcă markeri", "", "JSON (*.json)")
        if fn:
            ms = MarkerSet.load(fn)
            if ms.structure != self.P.markers.structure:
                self.app.log("Fișierul conține markeri pentru altă structură."); return
            self.app.push_undo(f"[{self.part}] markeri încărcați")
            self.P.markers = ms; self.populate(); self.app.refresh_markers()


NUDGE_FIELDS = (("hinge", "închidere (rotație în condil)", 10, 0.5, " °"),
                ("roll", "ruliu: stânga jos (+) / dreapta jos (−)", 5, 0.25, " °"),
                ("ap", "anterior (+) / posterior (−)", 10, 0.5, " mm"),
                ("vert", "sus (+) / jos (−)", 10, 0.5, " mm"),
                ("lat", "dreapta (+) / stânga (−)", 10, 0.5, " mm"))


def add_nudge_controls(store: dict, grid: QtWidgets.QGridLayout):
    for i, (k, lab, rng, st, suf) in enumerate(NUDGE_FIELDS):
        s = QtWidgets.QDoubleSpinBox(); s.setRange(-rng, rng); s.setSingleStep(st); s.setSuffix(suf)
        store[k] = s; grid.addWidget(QtWidgets.QLabel(lab), i, 0); grid.addWidget(s, i, 1)


def apply_nudge(S, store: dict):
    v = {k: s.value() for k, s in store.items()}
    S.nudge(v["hinge"], v["ap"], v["vert"], v["lat"], v["roll"])
    for s in store.values():
        s.setValue(0)


class ArticulationPanel(QtWidgets.QWidget):
    def __init__(self, app: "MainWindow"):
        super().__init__()
        self.app = app
        L = QtWidgets.QVBoxLayout(self)
        L.addWidget(HelpBox(
            "Aliniază mandibula cu craniul, închide automat până la contactul dinților, apoi ajustează fin.",
            "Recomandat: oglindește întâi craniul și mandibula (pașii 1–2).<br>"
            "<b>1.</b> Aliniază planul mandibulei cu planul craniului (fixează poziția laterală, ruliul, girația).<br>"
            "<b>2.</b> Închidere automată: rotație în jurul condilului + retragerea condilului, până la contactul dinților.<br>"
            "<b>3.</b> Ajustează manual (sau cu ✋ Mută cu mouse-ul) și urmărește valorile de contact/penetrare. "
            "Fiecare mutare se poate anula cu <b>Ctrl+Z</b>."))
        for txt, fn in (("1. Aliniază planul mandibulei cu planul craniului", self.align),
                        ("2. Închidere automată (ocluzie)", self.close_auto),
                        ("Evaluează ocluzia", self.evaluate),
                        ("Resetează poziția mandibulei (din fișier)", self.reset)):
            b = QtWidgets.QPushButton(txt); b.clicked.connect(fn); L.addWidget(b)
        g = QtWidgets.QGroupBox("Ajustare manuală (în cadrul craniului)")
        gl = QtWidgets.QGridLayout(g)
        self.sp = {}
        add_nudge_controls(self.sp, gl)
        b = QtWidgets.QPushButton("Aplică ajustarea"); b.clicked.connect(self.nudge); gl.addWidget(b, len(self.sp), 0, 1, 2)
        L.addWidget(g)
        self.lbl = QtWidgets.QLabel(""); self.lbl.setWordWrap(True); self.lbl.setTextFormat(QtCore.Qt.RichText)
        L.addWidget(self.lbl); L.addStretch(1)

    def _warn(self):
        S = self.app.S
        miss = [n for n in ("craniu", "mandibula") if S.parts[n].result is None]
        if miss:
            self.app.log("Atenție: nu există încă rezultat oglindit pentru " + ", ".join(miss) +
                         " – se folosește osul original (ocluzia se evaluează pe dentiția incompletă).")

    def align(self):
        self.app.push_undo("mandibula aliniată cu planul craniului")
        self._warn(); r = self.app.S.align_planes()
        self.app.log(f"plan mandibulă -> plan craniu: rotație {r['rotation_deg']:.2f}°, deplasare {r['shift_mm']:+.2f} mm")
        self.app.refresh_part("mandibula"); self.evaluate(); self.app.compl.conflicts_if_shown()

    def close_auto(self):
        self.app.push_undo("închidere automată")
        self._warn()
        self.app.run_async(self.app.S.auto_close, self._closed, "închidere automată (~3 min)…")

    def _closed(self, r):
        self.app.log(f"închidere {r['hinge_deg']:.1f}°, condil deplasat "
                     f"{json.dumps({k: round(v, 1) for k, v in r['condyle_shift_mm'].items()})} mm")
        self.app.refresh_part("mandibula"); self.evaluate(); self.app.compl.conflicts_if_shown()

    def nudge(self):
        self.app.push_undo("ajustare manuală mandibulă")
        apply_nudge(self.app.S, self.sp)
        self.app.refresh_part("mandibula"); self.evaluate(); self.app.compl.conflicts_if_shown()

    def reset(self):
        self.app.push_undo("poziția mandibulei resetată")
        self.app.S.T_mand = np.eye(4); self.app.refresh_part("mandibula"); self.lbl.setText("")
        self.app.compl.conflicts_if_shown()

    def evaluate(self):
        self.app.run_async(self.app.S.occlusion_report, self._show, "evaluare ocluzie…")

    def _show(self, r):
        col = "red" if r["penetration_max_mm"] > 1.5 else "black"
        self.lbl.setText(
            f"<b>Ocluzie</b>: cuspizi în contact (&lt;0,5 mm): {100*r['contact_fraction_lt_0_5mm']:.0f}%; "
            f"cel mai mic decalaj (p10): {r['closest_gap_p10_mm']:.2f} mm<br>"
            f"<span style='color:{col}'>penetrare: {100*r['penetration_fraction']:.0f}% din cuspizi, max {r['penetration_max_mm']:.1f} mm</span><br>"
            f"<b>Condil</b> (cadrul craniului): lateral {r['condyle_lateral_mm']:.1f} mm, anterior {r['condyle_anterior_mm']:.1f} mm, "
            f"superior {r['condyle_superior_mm']:.1f} mm")


def k30_text(ref=None) -> str:
    """The K30 kernel-mode status of a reference, as plain text (log)."""
    from .ssm import kernel_status
    ks = kernel_status(ref)
    return ("testate pe această referință" if ks == "propriu" else
            "parametri comuni, netestate pe această referință" if ks == "comun" else "absente")


def model_problem(ref) -> str | None:
    """Why the model of a reference cannot be used (log / dialog text), or None if it can (ssm.model_problem)."""
    from .ssm import model_problem as problem
    return problem(ref)


K30_TIP = ("Modurile de nucleu K30 sunt deformări netede mici (nucleu gaussian, 30 mm, 2 mm) adăugate modelului la încărcare, "
           "pe media referinței active. Au fost testate pe A0225 (analizele 30–31). Pe celelalte referințe folosesc aceiași parametri, "
           "dar netestați: verifică referința cu python -m craniorecon.benchmark, cu și fără --fara-nucleu.")


class ReferenceDialog(QtWidgets.QDialog):
    """Choice of the reference skull of the statistical shape model. The model depends only on the reference
    (not on the specimen): built once per reference (~45 min, separate process) and reused. The reference must
    be complete everywhere and cranium-only; what it lacks the model can never reconstruct."""

    def __init__(self, panel: "CompletionPanel"):
        super().__init__(panel)
        from .ssm import active_ref
        self.panel, self.app, self.rows = panel, panel.app, []
        self.setWindowTitle("Referința modelului statistic de formă"); self.resize(900, 560)
        L = QtWidgets.QVBoxLayout(self)
        t = QtWidgets.QLabel(
            f"Referința activă: <b>{active_ref()}</b>. Toate craniile bibliotecii se aduc în corespondență pe forma referinței, "
            "deci <b>ce lipsește din referință, modelul nu poate reconstrui</b> (ex.: o arcadă zigomatică ruptă în CT), iar ce are "
            "în plus (mandibulă, vertebre) modelul prezice și el. Alege un craniu fără probleme; verifică-l vizual (clic pe rând). "
            "Modelul se construiește o singură dată pe referință (~45 min, în fundal) și apoi se reutilizează pentru orice specimen.")
        t.setWordWrap(True); t.setTextFormat(QtCore.Qt.RichText); L.addWidget(t)
        self.cb_ok = QtWidgets.QCheckBox("doar fără probleme"); self.cb_ok.toggled.connect(self.fill); L.addWidget(self.cb_ok)
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Craniu", "Potrivire mm", "Arcadă st. mm", "Arcadă dr. mm", "Probleme", "Model"])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(4, QtWidgets.QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self.preview)
        L.addWidget(self.table, 1)
        r = QtWidgets.QHBoxLayout()
        b_eval = QtWidgets.QPushButton("Evaluează biblioteca (~3 min)"); b_eval.clicked.connect(self.evaluate)
        b_use = QtWidgets.QPushButton("Folosește referința selectată"); b_use.clicked.connect(self.use)
        b_build = QtWidgets.QPushButton("Construiește modelul (~45 min, în fundal)"); b_build.clicked.connect(self.build)
        for b in (b_eval, b_use, b_build):
            r.addWidget(b)
        L.addLayout(r)
        self.lbl = QtWidgets.QLabel(""); self.lbl.setWordWrap(True); L.addWidget(self.lbl)
        self.load_cached()

    @staticmethod
    def model_built(ref) -> bool:
        """A usable model: the library's correspondences are done and enough skulls pass their QC (ssm.model_state)."""
        from .ssm import model_state
        return model_state(ref)["utilizabil"]

    @staticmethod
    def model_cell(ref) -> str:
        from .ssm import kernel_status, model_state
        st = model_state(ref)
        if not st["construit"]:
            return ""
        if not st["utilizabil"]:
            return f"nefolosibil · {st['trec_qc']}/{st['corespondente']} cranii trec QC"
        ks = kernel_status(ref)
        return "construit" + (" · K30 testat" if ks == "propriu" else " · K30 netestat" if ks == "comun" else "")

    def load_cached(self):
        from .ssm import SSM_ROOT
        f = SSM_ROOT / "referinte_candidate.json"
        if f.exists():
            rows = json.load(open(f, encoding="utf-8"))
            self.rows = sorted(rows, key=lambda r: (len(r["probleme"]), r["potrivire_specimen_mm"]))
            self.cb_ok.setChecked(True); self.fill()
        else:
            self.lbl.setText("Biblioteca nu e evaluată încă: apasă „Evaluează biblioteca”.")

    def evaluate(self):
        from .ssm import rank_references
        self.app.run_async(lambda: rank_references(workers=14), self._evaluated, "evaluarea craniilor ca referință (~3 min)…")

    def _evaluated(self, rows):
        self.rows = rows; self.fill()

    def fill(self):
        rows = [r for r in self.rows if not (self.cb_ok.isChecked() and r["probleme"])]
        self.table.setRowCount(len(rows)); self._shown = rows
        for i, r in enumerate(rows):
            vals = (r["id"], f"{r['potrivire_specimen_mm']:.2f}", f"{r['arcada_stanga_mm']:.1f}", f"{r['arcada_dreapta_mm']:.1f}",
                    "; ".join(r["probleme"]) or "—", self.model_cell(r["id"]))
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v); it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if (c == 4 and r["probleme"]) or (c == 5 and v.startswith("nefolosibil")):
                    it.setForeground(QtGui.QColor("#b02020"))
                if c == 5 and v.startswith("nefolosibil"):
                    it.setToolTip(model_problem(r["id"]))
                self.table.setItem(i, c, it)
        self.table.resizeColumnsToContents()
        self.lbl.setText(f"{len(rows)} cranii afișate din {len(self.rows)} evaluate.")

    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        return self._shown[rows[0].row()]["id"] if rows else None

    def preview(self):
        cid = self.selected()
        if cid is None:
            return
        from .complete import SpecimenContext, load_registrations, load_template
        from .ssm import SPEC_WORK
        work = self.panel.work if (self.panel.work / "ctx").exists() and self.panel.rank_belongs_here() else SPEC_WORK
        regs = load_registrations(work)
        if cid not in regs:
            self.lbl.setText(f"{cid} nu are înregistrare pe specimen; previzualizarea nu e disponibilă."); return
        m = load_template(cid); m.transform(regs[cid]["T"])
        m.transform(np.linalg.inv(SpecimenContext.load(work / "ctx").F))
        if work == SPEC_WORK and not self.panel.rank_belongs_here():
            self.lbl.setText("Previzualizare poziționată pe specimenul proiectului (aproximativ pentru specimenul deschis).")
        self.panel._prev = m; self.panel.cb_prev.setChecked(True); self.panel.draw()

    def use(self):
        from .ssm import set_active_ref
        cid = self.selected()
        if cid is None:
            return
        from .ssm import model_state
        st = model_state(cid)
        if not st["construit"]:
            self.lbl.setText(f"Modelul pentru {cid} nu e construit: apasă „Construiește modelul”."); return
        if not st["utilizabil"]:
            self.lbl.setText(model_problem(cid)); return
        set_active_ref(cid); self.panel.update_ref_label()
        self.app.log(f"referința modelului statistic: {cid}")
        self.app.log(f"moduri de nucleu K30: {k30_text(cid)}"); self.accept()

    def build(self):
        cid = self.selected()
        if cid is None:
            return
        self.panel.build_model(cid); self.lbl.setText(f"construcția modelului {cid} a pornit în fundal (vezi jurnalul)")


class CompletionPanel(QtWidgets.QWidget):
    """Tab 4: completion of bilaterally-missing regions from registered MUG500+ templates."""

    def __init__(self, app: "MainWindow"):
        super().__init__()
        self.app = app
        from .session import specimen_dir
        self.ctx = None; self.rank_ctx = None; self.regs = []; self.result = None; self.unc = None; self.excl = []
        root = Path(__file__).resolve().parents[1]
        self.work = specimen_dir(app.S, root / "results/05_completare", "sesiune")    # ranking of THIS specimen
        self.out_dir = specimen_dir(app.S, root / "results/06_complet")
        L = QtWidgets.QVBoxLayout(self)
        L.addWidget(HelpBox(
            "Completează zonele care lipsesc pe <b>ambele</b> părți cu modelul statistic de formă: apasă "
            "<b>▶ Completează</b> (~2–3 min).",
            "Arcade zigomatice, temporale, orbite, bază – din craniile MUG500+, potrivite pe osul tău existent "
            "(original + oglindit).<br><b>Alternativ, din șabloane:</b> 1. Clasează biblioteca (~5–10 min); 2. verifică "
            "șabloanele (clic pe rând = previzualizare verde) și bifează-le; 3. alege geometria și completează.<br>"
            "Corectează cu zone de excludere (clic-dreapta). Harta de conflicte arată unde mandibula intră în craniul completat."))
        rr = QtWidgets.QHBoxLayout()
        self.lbl_ref = QtWidgets.QLabel(""); self.lbl_ref.setTextFormat(QtCore.Qt.RichText); self.lbl_ref.setWordWrap(True)
        b_ref = QtWidgets.QPushButton("Referința modelului…"); b_ref.clicked.connect(lambda: ReferenceDialog(self).exec())
        rr.addWidget(self.lbl_ref, 1); rr.addWidget(b_ref); L.addLayout(rr)
        self.update_ref_label()
        self.proc = None
        r1 = QtWidgets.QHBoxLayout()
        b_rank = QtWidgets.QPushButton("1. Clasează biblioteca"); b_rank.clicked.connect(self.rank)
        b_load = QtWidgets.QPushButton("Încarcă clasamentul anterior"); b_load.clicked.connect(self.load_rank)
        r1.addWidget(b_rank); r1.addWidget(b_load); L.addLayout(r1)
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Folosit", "Șablon", "Formă mm", "După def. mm", "Deformare mm", "Scară", "Înclinare °"])
        self.table.setToolTip("Formă = potrivirea înainte de deformare (asemănarea reală de formă, criteriul principal); "
                              "După def. = potrivirea după deformare; Deformare = cât a trebuit deformat șablonul")
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self.preview)
        self.table.setMinimumHeight(280); L.addWidget(self.table, 3)
        g = QtWidgets.QGridLayout()
        self.sp_k = QtWidgets.QSpinBox(); self.sp_k.setRange(1, 30); self.sp_k.setValue(8)
        b_top = QtWidgets.QPushButton("Bifează primele K"); b_top.clicked.connect(self.check_top)
        self.sp_vote = QtWidgets.QDoubleSpinBox(); self.sp_vote.setRange(0.2, 0.9); self.sp_vote.setSingleStep(0.05); self.sp_vote.setValue(0.5)
        self.sp_vote.setToolTip("fracțiunea minimă de șabloane care trebuie să aibă os într-un voxel")
        self.cmb_sp = QtWidgets.QComboBox(); self.cmb_sp.addItems(["0.5", "0.4", "0.6"])
        g.addWidget(QtWidgets.QLabel("K:"), 0, 0); g.addWidget(self.sp_k, 0, 1); g.addWidget(b_top, 0, 2)
        self.cmb_mode = QtWidgets.QComboBox()
        self.cmb_mode.addItems(["model statistic de formă (toată biblioteca) – recomandat",
                                "șablonul central (medoid) dintre cele bifate", "șablonul selectat în tabel",
                                "vot majoritar al celor bifate"])
        self.cmb_mode.setToolTip("Sursa geometriei.\n"
                                 "Model statistic: forma cea mai probabilă dintre variațiile reale ale celor ~450 de cranii, plus deformări netede mici, "
                                 "potrivită doar pe osul tău; nu cere clasarea; incertitudinea = eroarea așteptată din validare.\n"
                                 "Medoid/selectat: un singur șablon deformat liber (CPD); votul poate pierde oasele subțiri. "
                                 "Pentru șabloane, incertitudinea vine din toate șabloanele bifate.")
        self.sp_bridge = QtWidgets.QDoubleSpinBox(); self.sp_bridge.setRange(0, 10); self.sp_bridge.setValue(6); self.sp_bridge.setSuffix(" mm")
        self.sp_bridge.setToolTip("punte pe linia mediană a calotei: închide fante până la 2× valoarea")
        g.addWidget(QtWidgets.QLabel("geometrie:"), 1, 0); g.addWidget(self.cmb_mode, 1, 1, 1, 3)
        g.addWidget(QtWidgets.QLabel("vot:"), 2, 0); g.addWidget(self.sp_vote, 2, 1)
        g.addWidget(QtWidgets.QLabel("voxel mm:"), 2, 2); g.addWidget(self.cmb_sp, 2, 3)
        g.addWidget(QtWidgets.QLabel("punte calotă:"), 3, 0); g.addWidget(self.sp_bridge, 3, 1)
        L.addLayout(g)
        mode = QtWidgets.QGroupBox("Clic-dreapta")
        ml = QtWidgets.QHBoxLayout(mode)
        self.rb_nav = QtWidgets.QRadioButton("Doar navigare"); self.rb_nav.setChecked(True)
        self.rb_excl = QtWidgets.QRadioButton("Zonă de excludere")
        self.sp_rad = QtWidgets.QDoubleSpinBox(); self.sp_rad.setRange(2, 40); self.sp_rad.setValue(10); self.sp_rad.setSuffix(" mm")
        b_clr = QtWidgets.QPushButton("Șterge zonele"); b_clr.clicked.connect(self.clear_excl)
        for w in (self.rb_nav, self.rb_excl, QtWidgets.QLabel("rază:"), self.sp_rad, b_clr):
            ml.addWidget(w)
        L.addWidget(mode)
        b_run = primary(QtWidgets.QPushButton("▶ Completează"))
        b_run.clicked.connect(self.run); L.addWidget(b_run)
        vis = QtWidgets.QHBoxLayout()
        self.cb_show = QtWidgets.QCheckBox("arată rezultatul (verde = din șabloane)"); self.cb_show.setChecked(True)
        self.cb_unc = QtWidgets.QCheckBox("hartă de incertitudine"); self.cb_prev = QtWidgets.QCheckBox("previzualizare șablon"); self.cb_prev.setChecked(True)
        for cb in (self.cb_show, self.cb_unc, self.cb_prev):
            cb.toggled.connect(lambda _: self.draw()); vis.addWidget(cb)
        L.addLayout(vis)
        self.cb_full = QtWidgets.QCheckBox("model statistic: completează integral – tot craniul, și lângă mandibulă (recomandat)")
        self.cb_full.setChecked(True)
        self.cb_full.setToolTip("Tot ce lipsește, oricât de departe de osul existent (ex. calota întreagă), independent de poziția "
                                "mandibulei, deci conflictele cu mandibula devin vizibile. Zonele îndepărtate au incertitudine mare "
                                "(harta de incertitudine). " + chr(10) + "Debifat: os nou doar până la 30 mm de osul existent și la ≥ 3–12 mm de mandibulă.")
        L.addWidget(self.cb_full)
        seam = QtWidgets.QHBoxLayout()
        self.cb_attach = QtWidgets.QCheckBox("racordează sursa la osul păstrat (fără treaptă la marginea defectului)")
        self.cb_attach.setToolTip("Înainte de fuziune, modelul / șabloanele sunt lipite pe osul păstrat acolo unde îl acoperă "
                                  "(doar deplasare pe normală, până la 2 mm), iar corecția se stinge treptat în defect (≈12 mm), "
                                  "deci mijlocul unui defect mare păstrează forma sursei. Funcționează pentru orice os lipsă. "
                                  + chr(10) + "Experimental: hărțile de incertitudine au fost validate fără racordare.")
        self.cb_seam_smooth = QtWidgets.QCheckBox("netezire locală a cusăturii")
        self.cb_seam_smooth.setToolTip("Netezire Taubin (nu micșorează osul) doar pe osul adăugat aflat la ≤ 3 mm de osul păstrat; "
                                       "osul păstrat nu se mișcă. Lustruiește trecerea, nu corectează o treaptă mare.")
        seam.addWidget(self.cb_attach); seam.addWidget(self.cb_seam_smooth); seam.addStretch(1)
        L.addLayout(seam)
        self.cb_morph = QtWidgets.QCheckBox("morph: mută pe osul păstrat zonele sursei deplasate în bloc (abateri mari, coerente)")
        self.cb_morph.setToolTip("Înainte de racordare: unde sursa e deplasată coerent față de osul păstrat (ex. fața modelului cu "
                                 "5–7 mm mai proeminentă decât maxilarul real), sursa e deformată pe osul păstrat. O abatere "
                                 "e acceptată doar dacă se potrivește cu vecinii ei (6 mm); o groapă izolată e ignorată. Restul "
                                 "sursei (ex. zigomaticul) urmează lin, fără să se miște mai mult decât osul de care e prins, iar "
                                 "corecția se stinge în defect pe ≈30 mm. Include și racordarea. Funcționează pentru orice os lipsă."
                                 + chr(10) + "Validare (6 cranii × 8 tipare de defect, cu adevăr cunoscut): la defectele feței (maxilar, "
                                 "zigomatice) acuratețea osului adăugat crește în 6 din 6 cranii, cusătura se îmbunătățește la toate "
                                 "tiparele, completitudinea rămâne practic aceeași (în mediană); la găuri mici izolate abaterile mari cresc ușor."
                                 + chr(10) + "Experimental: hărțile de incertitudine au fost validate fără morph.")
        L.addWidget(self.cb_morph)
        # mandible vs completed cranium: conflict map + repositioning
        gm = QtWidgets.QGroupBox("Mandibula față de craniul completat")
        gml = QtWidgets.QVBoxLayout(gm)
        self.cb_conf = QtWidgets.QCheckBox("hartă de conflicte pe mandibulă"); self.cb_conf.toggled.connect(self._toggle_conf)
        gml.addWidget(self.cb_conf)
        leg = QtWidgets.QLabel("<span style='color:#db1f1f'>■</span> intră în os peste marja de eroare &nbsp; "
                               "<span style='color:#f78c26'>■</span> intră în os, în marja de eroare &nbsp; "
                               "<span style='color:#e6c21a'>■</span> contact (&lt; 1 mm) &nbsp; "
                               "<span style='color:#b9a9d9'>■</span> liber")
        leg.setTextFormat(QtCore.Qt.RichText); leg.setWordWrap(True); gml.addWidget(leg)
        gg = QtWidgets.QGridLayout(); self.sp_m = {}
        add_nudge_controls(self.sp_m, gg)
        gml.addLayout(gg)
        rb = QtWidgets.QHBoxLayout()
        b_ap = QtWidgets.QPushButton("Aplică și reevaluează"); b_ap.clicked.connect(self.nudge_mandible)
        b_re = QtWidgets.QPushButton("Reevaluează"); b_re.clicked.connect(self.compute_conflicts)
        rb.addWidget(b_ap); rb.addWidget(b_re); gml.addLayout(rb)
        self.lbl_conf = QtWidgets.QLabel(""); self.lbl_conf.setWordWrap(True); self.lbl_conf.setTextFormat(QtCore.Qt.RichText)
        gml.addWidget(self.lbl_conf)
        L.addWidget(gm)
        self.conf = None; self.result_c = None
        rel = self.out_dir.relative_to(Path(__file__).resolve().parents[1]).as_posix()
        b_save = QtWidgets.QPushButton(f"💾 Salvează craniul completat ({rel})"); b_save.clicked.connect(self.save)
        L.addWidget(b_save)
        self.lbl = QtWidgets.QLabel(""); self.lbl.setWordWrap(True); L.addWidget(self.lbl); L.addStretch(1)

    # ---- statistical-model reference
    def update_ref_label(self):
        from .ssm import active_ref, kernel_status, model_state
        ref = active_ref()
        st = model_state(ref)
        ks = kernel_status(ref)
        k30 = ("testate pe această referință" if ks == "propriu" else
               "<span style='color:#a06000'>parametri comuni, netestate pe această referință</span>" if ks == "comun" else "absente")
        warn = ("" if st["utilizabil"] else
                " – <span style='color:#b02020'>modelul nu e construit</span>" if not st["construit"] else
                f" – <span style='color:#b02020'>modelul nu e utilizabil</span> · {st['trec_qc']}/{st['corespondente']} cranii trec QC")
        self.lbl_ref.setText(f"Model statistic: referința <b>{ref}</b>{warn} · moduri de nucleu K30: {k30}")
        self.lbl_ref.setToolTip(K30_TIP)

    def build_model(self, ref: str):
        """Build the model of a reference in a separate process (~45 min); the GUI stays usable."""
        if self.proc is not None and self.proc.state() != QtCore.QProcess.NotRunning:
            self.app.log("O construcție de model rulează deja."); return
        root = Path(__file__).resolve().parents[1]
        p = QtCore.QProcess(self); p.setWorkingDirectory(str(root))
        env = QtCore.QProcessEnvironment.systemEnvironment(); env.insert("PYTHONIOENCODING", "utf-8"); env.insert("PYTHONUNBUFFERED", "1")
        p.setProcessEnvironment(env); p.setProcessChannelMode(QtCore.QProcess.MergedChannels)

        def out():
            for line in bytes(p.readAll()).decode("utf-8", "replace").splitlines():
                if line.strip() and "WARNING" not in line:
                    self.app.log(f"[model {ref}] {line}")

        def fin(code, _status):
            from .ssm import set_active_ref
            if code == 0 and ReferenceDialog.model_built(ref):
                set_active_ref(ref); self.app.log(f"modelul cu referința {ref} e gata și activ")
            elif code == 0 and model_problem(ref):
                self.app.log(model_problem(ref))
            else:
                self.app.log(f"construcția modelului {ref} a eșuat (cod {code})")
            self.update_ref_label()
        p.readyReadStandardOutput.connect(out); p.finished.connect(fin)
        p.start(sys.executable, ["-m", "craniorecon.ssm", "build", "--ref", ref, "--workers", "14"])
        self.proc = p
        self.app.log(f"construcția modelului cu referința {ref} a pornit (~45 min, în fundal)")

    # ---- helpers
    def Finv(self):
        return np.linalg.inv(self.ctx.F)

    def rank(self):
        from .complete import rank_library, specimen_context
        S = self.app.S
        if S.parts["craniu"].result is None:
            self.app.log("Atenție: craniul nu e oglindit; se folosește osul original (încarcă sesiunea 04 sau rulează oglindirea).")
        src = S.parts["craniu"].source
        work = self.work

        def job():
            ctx = specimen_context(S)
            regs = rank_library(ctx, work, workers=14)
            json.dump({"craniu": src}, open(work / "specimen.json", "w", encoding="utf-8"), ensure_ascii=False)
            return ctx, regs
        self.app.run_async(job, self._ranked, "clasare bibliotecă (~5–10 min)…")

    def _ranked(self, r):
        self.rank_ctx, self.regs = r; self.fill(); self.check_top()
        self.app.log(f"clasare gata: {len(self.regs)} șabloane; cel mai bun {self.regs[0]['id']} ({self.regs[0]['score_mm']:.2f} mm)")

    def rank_belongs_here(self) -> bool:
        """The saved ranking (and its specimen context) must be of the specimen that is open now."""
        from .session import is_project_specimen
        f = self.work / "specimen.json"
        if f.exists():
            src = json.load(open(f, encoding="utf-8")).get("craniu")
            return bool(src) and Path(src).resolve() == Path(self.app.S.parts["craniu"].source).resolve()
        return is_project_specimen(self.app.S)          # older ranking without specimen.json: the project's own

    def load_rank(self):
        from .complete import SpecimenContext, load_registrations
        if not (self.work / "ctx").exists() or not self.rank_belongs_here():
            self.app.log("Nu există un clasament salvat pentru specimenul deschis: apasă „1. Clasează biblioteca”.")
            return
        try:
            self.rank_ctx = SpecimenContext.load(self.work / "ctx"); d = load_registrations(self.work)
            self.regs = list(d.values()); self.fill(); self.check_top()
            self.app.log(f"clasament încărcat din {self.work} ({len(self.regs)} șabloane)")
        except Exception as e:
            self.app.log(f"Nu există clasament salvat: {e}")

    def fill(self):
        self.table.blockSignals(True); self.table.setRowCount(len(self.regs))
        for i, r in enumerate(self.regs):
            chk = QtWidgets.QTableWidgetItem(); chk.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            chk.setCheckState(QtCore.Qt.Unchecked); self.table.setItem(i, 0, chk)
            for c, v in enumerate((r["id"], f"{r['score_rigid_mm']:.2f}", f"{r['score_mm']:.2f}", f"{r['deform_mean_mm']:.1f}",
                                   f"{r['scale']:.3f}", f"{r['pitch']}"), start=1):
                it = QtWidgets.QTableWidgetItem(v); it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable); self.table.setItem(i, c, it)
        self.table.blockSignals(False)

    def check_top(self):
        k = self.sp_k.value()
        for i in range(self.table.rowCount()):
            self.table.item(i, 0).setCheckState(QtCore.Qt.Checked if i < k else QtCore.Qt.Unchecked)

    def selected_regs(self):
        return [self.regs[i] for i in range(self.table.rowCount()) if self.table.item(i, 0).checkState() == QtCore.Qt.Checked]

    def preview(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows or self.rank_ctx is None:
            return
        from .complete import deformed_template
        r = self.regs[rows[0].row()]
        m = deformed_template(r["id"], r); m.transform(np.linalg.inv(self.rank_ctx.F))
        self._prev = m; self.draw()

    def add_excl(self, world):
        self.app.push_undo("zonă de excludere (completare)")
        self.excl.append((list(map(float, world)), float(self.sp_rad.value()))); self.draw()

    def clear_excl(self):
        self.app.push_undo("zone de excludere șterse (completare)")
        self.excl.clear(); self.draw()

    def run(self):
        from .complete import complete
        sp, vote, br = float(self.cmb_sp.currentText()), self.sp_vote.value(), self.sp_bridge.value()
        mi = self.cmb_mode.currentIndex()
        if mi == 0:
            return self.run_ssm(sp, br)
        mi -= 1
        regs = self.selected_regs()
        if not regs or self.rank_ctx is None:
            self.app.log("Clasează biblioteca și bifează cel puțin un șablon."); return
        if not self.rank_belongs_here():
            self.app.log("Clasamentul încărcat e al altui specimen: clasează biblioteca pentru specimenul deschis."); return
        ctx = self.rank_ctx
        F = ctx.F
        excl = [((F[:3, :3] @ np.asarray(c) + F[:3, 3]).tolist(), r) for c, r in self.excl]
        mode, gi = ("medoid", None) if mi == 0 else ("vot", None)
        if mi == 1:
            rows = self.table.selectionModel().selectedRows()
            if not rows:
                self.app.log("Selectează un rând în tabel (șablonul folosit pentru geometrie)."); return
            sel = self.regs[rows[0].row()]
            if sel not in regs:
                regs = [sel] + regs
            gi = regs.index(sel)
        def done(r):
            self.ctx = ctx; self._done(r)
        attach, smooth = self.seam_options()

        def job():
            full, unc, st = complete(ctx, regs, spacing=sp, vote=vote, exclude=excl, mode=mode, geom_index=gi,
                                     midline_bridge=br, attach=attach, seam_smooth=smooth)
            return full, unc, st, self.hybrid_of(full, F)
        self.app.run_async(job, done,
                           f"completare ({len(regs)} șabloane pentru incertitudine, ~{1 + len(regs) // 3} min)…")

    def seam_options(self):
        """(attach, seam_smooth) for complete / complete_ssm from the three seam checkboxes; morph includes attaching."""
        attach = dict(morph=True) if self.cb_morph.isChecked() else (True if self.cb_attach.isChecked() else None)
        return attach, (10 if self.cb_seam_smooth.isChecked() else 0)

    def run_ssm(self, sp, br):
        """Statistical shape model completion: no ranking needed; the specimen context is taken from the
        current session (mirrored cranium + articulated mandible)."""
        from .complete import specimen_context
        from .ssm import active_ref, complete_ssm, load_model
        S = self.app.S
        problem = model_problem(active_ref())
        if problem:
            self.app.log(problem); return
        if S.parts["craniu"].result is None:
            self.app.log("Atenție: craniul nu e oglindit; se folosește osul original (rulează oglindirea în pasul 1).")
        excl_world = list(self.excl)
        full_skull = self.cb_full.isChecked()
        attach, smooth = self.seam_options()

        def job():
            ctx = specimen_context(S)                    # the open specimen, as it is now
            F = ctx.F
            excl = [((F[:3, :3] @ np.asarray(c) + F[:3, 3]).tolist(), r) for c, r in excl_world]
            full, unc, st, _ = complete_ssm(ctx, load_model(), spacing=sp, exclude=excl, midline_bridge=br,
                                            roi_kw=None if not full_skull else dict(use_mandible=False, max_dist=250.0),
                                            attach=attach, seam_smooth=smooth, n_draws=SSM_DRAWS, log=lambda *a: None)
            st["fara_excludere_mandibula"] = full_skull
            return ctx, (full, unc, st, self.hybrid_of(full, F))

        def done(r):
            self.ctx = r[0]; self._done(r[1])
            st = r[1][2]
            if st.get("moduri_nucleu_sursa") == "comun":
                self.app.log(f"Atenție: modurile de nucleu K30 ({st.get('moduri_nucleu')}) sunt netestate pe referința {st.get('referinta')} "
                             "(parametri comuni); verifică cu python -m craniorecon.benchmark")
            if st.get("trageri_puncte", 1) > 1:
                n, s0 = st["trageri_puncte"], st.get("samanta_puncte")
                self.app.log(f"modelul e media a {n} potriviri pe trageri diferite de puncte, fără sămânță" if s0 is None else
                             f"modelul e media a {n} potriviri pe trageri diferite de puncte (semințele {s0}–{s0 + n - 1})")
        self.app.run_async(job, done, f"completare cu modelul statistic de formă (media a {SSM_DRAWS} potriviri, ~4–5 min)…")

    def hybrid_of(self, full_c, F):
        """(worker) Hybrid completed cranium: the original scan exactly + the added bone; how far the closed (voxel)
        version strays from the original bone. Cranial frame."""
        from . import provenance as pvn
        orig = o3d.geometry.TriangleMesh(self.app.S.parts["craniu"].mesh); orig.transform(F)
        hyb, lab, idx = pvn.hybrid(orig, full_c, return_index=True)
        return hyb, lab, pvn.deviation(orig, full_c), pvn.summary(lab, hyb), idx

    def _done(self, out):
        full, unc, st = out[:3]
        self.result_c = o3d.geometry.TriangleMesh(full)          # cranial frame copy, for the conflict map
        full.transform(self.Finv()); self.result, self.unc, self.stats = full, unc, st
        self.hybrid = self.prov = self.unc_hybrid = None
        if len(out) > 3 and out[3] is not None:
            hyb, lab, dev, areas = out[3][:4]
            hyb.transform(self.Finv()); self.hybrid, self.prov = hyb, lab
            if len(out[3]) > 4 and unc is not None:          # uncertainty carried over to the hybrid's vertices
                idx = out[3][4]; self.unc_hybrid = np.where(idx >= 0, np.asarray(unc)[np.maximum(idx, 0)], 0.0)
            st["deviatie_os_original_in_varianta_inchisa"] = dev; st["arie_pe_provenienta_cm2"] = areas
            self.app.log(f"craniul hibrid păstrează scanarea originală exact (observat {areas['observat']} cm², oglindit "
                         f"{areas['oglindit']} cm², model {areas['model']} cm²); varianta închisă (voxeli) abate osul original "
                         f"cu > 1 mm pe {dev['peste_1_mm_procent']}% din suprafață (max {dev['max_mm']} mm)")
        self.conf = None
        if st.get("mode") == "ssm":
            kind = ({"empiric_distanta": "eroare așteptată din validare (p95 pe regiune și distanța față de osul păstrat, "
                                         "scalată cu potrivirea pe osul existent)",
                     "empiric": "eroare așteptată din validare (p95 pe regiune)"}.get(st.get("uncertainty"),
                                                                                 "abatere posterioară a modelului"))
            if st.get("incertitudine_extrapolata_procent"):
                kind += (f"; {st['incertitudine_extrapolata_procent']:.0f}% din osul adăugat e dincolo de distanțele "
                         f"validate ({st['distanta_max_validata_mm']:.0f} mm), acolo valoarea e extrapolată")
            warn = ""
            if st.get("lipsuri_unilaterale_model"):
                warn = (" ATENȚIE: modelul are os doar pe o parte în: " + ", ".join(st["lipsuri_unilaterale_model"]) +
                        " (probabil un defect al referinței; alege altă referință din „Referința modelului…”).")
            self.lbl.setText(f"model statistic de formă, referința {st.get('referinta', '?')} ({st['n_shapes']} cranii, "
                             f"{st['k']} moduri); adăugat {st['added_cm3']:.1f} cm³; potrivire pe osul existent "
                             f"{st['resid_median']:.2f} mm (mediană); incertitudine = {kind}: mediană "
                             f"{st['uncertainty_median_mm']:.1f} mm.{warn}")
        else:
            self.lbl.setText(f"geometrie din {', '.join(st['geometry_from'])}; adăugat {st['added_cm3']:.1f} cm³; "
                             f"incertitudine mediană {st['uncertainty_median_mm']:.1f} mm, p90 {st['uncertainty_p90_mm']:.1f} mm "
                             f"(față de {len(st['templates'])} șabloane)")
        self.app.log(self.lbl.text())
        if st.get("racordare"):
            r = st["racordare"]
            anc = np.median([s["ancorate_procent"] for s in r])
            mv = np.median([s.get("deplasare_ancore_mediana_mm", 0.0) for s in r])
            p95 = max(s.get("deplasare_ancore_p95_mm", 0.0) for s in r)
            mo = [s["morph"] for s in r if s.get("morph")]
            if mo:
                self.app.log(f"morph pe osul păstrat: {np.median([x['ancorate_procent'] for x in mo]):.0f}% din sursă pe osul "
                             f"păstrat, deplasare mediană {np.median([x.get('deplasare_ancore_mediana_mm', 0.0) for x in mo]):.2f} mm "
                             f"(max {max(x.get('deplasare_max_mm', 0.0) for x in mo):.1f} mm), "
                             f"{np.median([x.get('perechi_incoerente_procent', 0.0) for x in mo]):.0f}% perechi respinse ca incoerente")
            self.app.log(f"racordare la osul păstrat: {anc:.0f}% din sursă ancorată, deplasare mediană {mv:.2f} mm "
                         f"(p95 {p95:.2f} mm), stinsă în defect pe ~{r[0]['decay_mm']:.0f} mm")
        if st.get("netezire_cusatura"):
            self.app.log(f"netezire locală a cusăturii: {st['netezire_cusatura']['varfuri_mutate']} vârfuri ale osului "
                         f"adăugat (≤ 3 mm de osul păstrat)")
        self.app.cb_cr.setChecked(False)     # show the completed cranium instead of the input cranium
        self.draw()
        if self.cb_conf.isChecked():
            self.compute_conflicts()

    # ---- mandible vs completed cranium
    def _toggle_conf(self, on):
        if on and self.conf is None:
            self.compute_conflicts()
        else:
            self.app.cb_md.setChecked(not on); self.draw()

    def conflicts_if_shown(self):
        """Called after the mandible moved (tab 3 or here): refresh the map if it is displayed."""
        if self.cb_conf.isChecked() and self.result_c is not None:
            self.compute_conflicts()
        else:
            self.conf = None

    def nudge_mandible(self):
        self.app.push_undo("ajustare mandibulă (completare)")
        apply_nudge(self.app.S, self.sp_m)
        self.app.refresh_part("mandibula")
        if self.result_c is not None:
            if not self.cb_conf.isChecked():
                self.cb_conf.setChecked(True)          # triggers the computation
            else:
                self.compute_conflicts()

    def compute_conflicts(self):
        if not self.app.S.has_mandible:
            self.app.log("Specimenul nu are mandibulă: harta de conflicte nu se poate calcula.")
            self.cb_conf.blockSignals(True); self.cb_conf.setChecked(False); self.cb_conf.blockSignals(False)
            return
        if self.result_c is None or self.ctx is None:
            self.app.log("Completează întâi craniul (▶ Completează); harta se calculează față de craniul completat.")
            self.cb_conf.blockSignals(True); self.cb_conf.setChecked(False); self.cb_conf.blockSignals(False)
            return
        from .tmj import mandible_conflicts
        S, F = self.app.S, self.ctx.F
        P = S.parts["mandibula"]
        base = P.result if P.result is not None else P.mesh
        T = S.T_mand.copy()
        cran, unc = self.result_c, self.unc

        def job():
            md = base.simplify_quadric_decimation(200000) if len(base.triangles) > 200000 else o3d.geometry.TriangleMesh(base)
            md.transform(T)                              # world (session frame)
            mc = o3d.geometry.TriangleMesh(md); mc.transform(F)
            res = mandible_conflicts(mc, cran, unc)
            md.vertex_colors = o3d.utility.Vector3dVector(res["colors"]); md.compute_vertex_normals()
            return md, res
        self.app.run_async(job, self._conf_done, "hartă de conflicte mandibulă – craniu completat…")

    def _conf_done(self, out):
        self.conf_mesh, self.conf = out
        rows = []
        for z, r in self.conf["zones"].items():
            if r["peste_marja_procent"] > 0.5:
                c, txt = "#db1f1f", f"intră până la {r['penetrare_max_mm']:.1f} mm, peste marja de {r['marja_mm']:.1f} mm ({r['peste_marja_procent']:.0f}%)"
            elif r["in_marja_procent"] > 0.5:
                c, txt = "#f78c26", f"intră până la {r['penetrare_max_mm']:.1f} mm, în marja de {r['marja_mm']:.1f} mm"
            elif r["contact_procent"] > 0.5:
                c, txt = "#b8960f", f"contact (cea mai mică distanță {max(r['distanta_min_mm'], 0):.1f} mm)"
            else:
                c, txt = self.app.tc["muted"], f"liber (cea mai mică distanță {r['distanta_min_mm']:.1f} mm)"
            rows.append(f"<b>{z}</b>: <span style='color:{c}'>{txt}</span>")
        self.lbl_conf.setText("<br>".join(rows))
        self.app.log("conflicte mandibulă: " + "; ".join(
            f"{z} {r['penetrare_max_mm']:.1f} mm" for z, r in self.conf["zones"].items()))
        if not self.cb_conf.isChecked():
            self.cb_conf.blockSignals(True); self.cb_conf.setChecked(True); self.cb_conf.blockSignals(False)
        self.app.cb_md.setChecked(False)          # the coloured mandible replaces the plain one
        self.draw()

    def draw(self):
        p = self.app.plotter
        for n in ("compl_res", "compl_prev", "compl_excl", "compl_conf"):
            p.remove_actor(n, render=False)
        if self.cb_conf.isChecked() and getattr(self, "conf_mesh", None) is not None and self.conf is not None:
            p.add_mesh(to_pv(self.conf_mesh), scalars="rgb", rgb=True, name="compl_conf", smooth_shading=True)
        if self.result is not None and self.cb_show.isChecked():
            m = self.result
            if self.cb_unc.isChecked() and self.unc is not None:
                import matplotlib.cm as cm
                c = cm.viridis(np.clip(self.unc / 5.0, 0, 1))[:, :3]
                c[self.unc == 0] = [0.92, 0.88, 0.78]
                m = o3d.geometry.TriangleMesh(m); m.vertex_colors = o3d.utility.Vector3dVector(c)
            see_through = self.cb_conf.isChecked() and self.conf is not None   # conflicts lie INSIDE the cranium
            p.add_mesh(to_pv(m), scalars="rgb", rgb=True, name="compl_res", smooth_shading=True,
                       opacity=0.35 if see_through else 1.0)
        if getattr(self, "_prev", None) is not None and self.cb_prev.isChecked():
            p.add_mesh(to_pv(self._prev), color=(0.3, 0.75, 0.35), opacity=0.35, name="compl_prev", pickable=False)
        if self.excl:
            sph = pv.MultiBlock([pv.Sphere(radius=r, center=c) for c, r in self.excl]).combine()
            p.add_mesh(sph, color=COL["excl"], opacity=0.3, name="compl_excl", pickable=False)
        self.app.apply_opacity(render=False)
        p.render()

    def reset_result(self):
        """The cranium was replaced (import): the completion and the conflict map no longer apply."""
        self.ctx = None; self.rank_ctx = None; self.regs = []; self.result = None; self.result_c = None; self.unc = None
        self.conf = None; self.conf_mesh = None; self._prev = None; self.hybrid = self.prov = self.unc_hybrid = None
        self.table.setRowCount(0)
        self.lbl_conf.setText("")
        self.draw()

    def save(self):
        if self.result is None:
            self.app.log("Nu există încă un rezultat de completare."); return
        from .session import M_IN_TO_RAS, h
        from .meshio import save_mesh
        out = self.out_dir; out.mkdir(parents=True, exist_ok=True)
        S = self.app.S
        Minv = np.linalg.inv(S.T_in)                      # back to the input files' coordinates and units
        closed = o3d.geometry.TriangleMesh(self.result); closed.transform(Minv)
        save_mesh(closed, out / "craniu_complet_inchis_cadru_aliniat.ply")          # watertight (voxel) version
        cr = closed
        if getattr(self, "hybrid", None) is not None:      # default: the original scan exactly + the added bone
            cr = o3d.geometry.TriangleMesh(self.hybrid); cr.transform(Minv)
            np.save(out / "provenienta_per_vertex.npy", self.prov)
            if getattr(self, "unc_hybrid", None) is not None:
                np.save(out / "incertitudine_hibrid_mm_per_vertex.npy", self.unc_hybrid)
        save_mesh(cr, out / "craniu_complet_cadru_aliniat.ply")
        if S.has_mandible:
            M = S.parts["mandibula"]
            md = o3d.geometry.TriangleMesh(M.result if M.result is not None else M.mesh)
            md.transform(S.T_mand); md.transform(Minv); save_mesh(md, out / "mandibula_cadru_aliniat.ply")
            save_mesh(cr + md, out / "CRANIU_MANDIBULA_complet_cadru_aliniat.ply")
        np.save(out / "incertitudine_mm_per_vertex.npy", self.unc)
        extra = dict(exclude_RAS=self.excl, T_mandibula_RAS_4x4=S.T_mand.tolist())
        if self.conf is not None:
            extra["conflicte_mandibula"] = self.conf["zones"]
        json.dump(dict(self.stats, **extra), open(out / "completare.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        self.app.log(f"Salvat în {out}")


class SegmentDialog(QtWidgets.QDialog):
    """New / edit segment: kind, bone and side (for bones), name, colour, note."""

    def __init__(self, parent, part, seg=None):
        super().__init__(parent)
        from .segment import BONES, KINDS, SIDE_RO
        self.part = part
        self.setWindowTitle("Segment" if seg else "Segment nou")
        f = QtWidgets.QFormLayout(self)
        self.cmb_kind = QtWidgets.QComboBox()
        for k, v in KINDS.items():
            self.cmb_kind.addItem(v, k)
        self.cmb_bone = QtWidgets.QComboBox(); self.cmb_bone.addItem("—", None)
        for k, lab, _ in BONES[part]:
            self.cmb_bone.addItem(lab, k)
        self.cmb_side = QtWidgets.QComboBox()
        for k in ("st", "dr", None):
            self.cmb_side.addItem(SIDE_RO[k] or "— (median / nepereche)", k)
        self.ed_name = QtWidgets.QLineEdit(); self.ed_note = QtWidgets.QLineEdit()
        self.color = seg.color if seg else None
        self.b_col = QtWidgets.QPushButton("culoare…"); self.b_col.clicked.connect(self.pick_color)
        f.addRow("Tip", self.cmb_kind); f.addRow("Os", self.cmb_bone); f.addRow("Latura", self.cmb_side)
        f.addRow("Nume", self.ed_name); f.addRow("Notă", self.ed_note); f.addRow("", self.b_col)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); f.addRow(bb)
        self._auto = True
        for w in (self.cmb_kind, self.cmb_bone, self.cmb_side):
            w.currentIndexChanged.connect(self._autoname)
        self.ed_name.textEdited.connect(lambda _: setattr(self, "_auto", False))
        if seg:
            self.cmb_kind.setCurrentIndex(max(self.cmb_kind.findData(seg.kind), 0))
            self.cmb_bone.setCurrentIndex(max(self.cmb_bone.findData(seg.bone), 0))
            self.cmb_side.setCurrentIndex(max(self.cmb_side.findData(seg.side), 0))
            self.ed_name.setText(seg.name); self.ed_note.setText(seg.note); self._auto = False
        else:
            self._autoname()
        self._paint_btn()

    def _autoname(self):
        from .segment import KINDS, SIDE_RO, bone_label
        if not self._auto:
            return
        k, b, s = self.cmb_kind.currentData(), self.cmb_bone.currentData(), self.cmb_side.currentData()
        base = bone_label(self.part, b) if b else ""
        name = (base + (f" {SIDE_RO[s]}" if s else "")) if k == "os" else (KINDS[k] + (f" – {base}" if base else "")
                                                                          + (f" {SIDE_RO[s]}" if s and base else ""))
        self.ed_name.setText(name.strip() or KINDS[k])

    def pick_color(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.color or "#2a78d6"), self)
        if c.isValid():
            self.color = c.name(); self._paint_btn()

    def _paint_btn(self):
        if self.color:
            self.b_col.setStyleSheet(f"background:{self.color}; color:white")

    def values(self):
        return dict(name=self.ed_name.text().strip() or "segment", kind=self.cmb_kind.currentData(),
                    bone=self.cmb_bone.currentData(), side=self.cmb_side.currentData(), color=self.color,
                    note=self.ed_note.text())


class SegmentPanel(QtWidgets.QWidget):
    """Step 'Segmente': regions of the surface (bones along the sutures, lesions, damage)."""
    TOOLS = (("nav", "Navigare"), ("brush", "Pensulă"), ("erase", "Radieră"), ("lasso", "Lasou"),
             ("line", "Linie pe sutură"), ("fill", "Umple"))

    def __init__(self, app: "MainWindow"):
        super().__init__()
        self.app = app
        self.lines = {}            # part -> list of polylines (vertex ids, local)
        self._obs = []; self._drag = None; self._lasso_actor = None; self.pds = {}
        L = QtWidgets.QVBoxLayout(self)
        L.addWidget(HelpBox(
            "Împarte suprafața în <b>oase</b> (pe suturi) sau <b>zone</b> (leziuni, deteriorări). Pornește de la "
            "segmentarea automată și corectează: alege un segment în tabel, o unealtă, apoi <b>clic-dreapta</b> pe os.",
            "<b>Pensulă / Radieră</b>: clic-dreapta + trage; raza se reglează.<br>"
            "<b>Lasou</b>: clic-dreapta + trage un contur pe ecran; se iau fețele din contur (implicit doar cele vizibile).<br>"
            "<b>Linie pe sutură</b>: clic-dreapta pe puncte succesive de-a lungul suturii; între ele se trasează drumul cel mai "
            "scurt pe os. <b>Închide</b> unește ultimul punct cu primul; <b>Linie nouă</b> începe alta.<br>"
            "<b>Umple</b>: clic-dreapta într-o regiune: se colorează tot ce e legat de punct, are aceeași etichetă și nu trece "
            "peste linii – așa împarți un segment pe o sutură (ex. parietal / occipital pe lambdoidă).<br>"
            "Clic-stânga rotește în continuare imaginea. Totul se anulează cu <b>Ctrl+Z</b>."))
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Piesa:"))
        self.cmb_part = QtWidgets.QComboBox(); self.cmb_part.currentIndexChanged.connect(lambda _: self.fill_table())
        top.addWidget(self.cmb_part, 1)
        self.cb_show = QtWidgets.QCheckBox("arată segmentele"); self.cb_show.setChecked(True)
        self.cb_show.toggled.connect(lambda _: self.app.refresh_all()); top.addWidget(self.cb_show)
        L.addLayout(top)
        ra = QtWidgets.QHBoxLayout()
        self.b_auto = primary(QtWidgets.QPushButton("▶ Segmentare automată a oaselor (~1 min)"))
        self.b_auto.setToolTip("Oasele din atlasul BodyParts3D, potrivit pe modelul statistic și pe specimen. "
                               "Înlocuiește segmentele existente ale piesei (se poate anula).")
        self.b_auto.clicked.connect(self.auto_segment); ra.addWidget(self.b_auto, 1)
        b = QtWidgets.QPushButton("Tot osul = un segment"); b.clicked.connect(self.whole); ra.addWidget(b)
        L.addLayout(ra)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["", "Segment", "Tip", "Os / latura", "Arie cm²"])
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False); self.table.setMinimumHeight(220)
        self.table.doubleClicked.connect(lambda _: self.edit())
        L.addWidget(self.table)
        rb = QtWidgets.QHBoxLayout()
        for txt, fn in (("+ Segment…", self.new), ("Editează…", self.edit), ("Golește", self.empty), ("Șterge", self.delete)):
            bb = QtWidgets.QPushButton(txt); bb.clicked.connect(fn); rb.addWidget(bb)
        L.addLayout(rb)
        g = QtWidgets.QGroupBox("Unealta (clic-dreapta pe os)"); gl = QtWidgets.QGridLayout(g)
        self.rb = {}
        for i, (k, lab) in enumerate(self.TOOLS):
            r = QtWidgets.QRadioButton(lab); r.toggled.connect(lambda on, k=k: on and self.set_tool(k))
            self.rb[k] = r; gl.addWidget(r, i // 3, i % 3)
        self.rb["nav"].setChecked(True)
        self.sp_r = QtWidgets.QDoubleSpinBox(); self.sp_r.setRange(0.5, 40); self.sp_r.setValue(4.0); self.sp_r.setSuffix(" mm")
        self.cb_vis = QtWidgets.QCheckBox("lasou: doar suprafața vizibilă"); self.cb_vis.setChecked(True)
        gl.addWidget(QtWidgets.QLabel("rază pensulă:"), 2, 0); gl.addWidget(self.sp_r, 2, 1); gl.addWidget(self.cb_vis, 2, 2)
        lr = QtWidgets.QHBoxLayout()
        for txt, fn in (("Închide linia", self.close_line), ("Linie nouă", self.new_line), ("↶ ultimul punct", self.undo_point),
                        ("Șterge liniile", self.clear_lines)):
            bb = QtWidgets.QPushButton(txt); bb.clicked.connect(fn); lr.addWidget(bb)
        gl.addLayout(lr, 3, 0, 1, 3)
        L.addWidget(g)
        self.lbl = QtWidgets.QLabel(""); self.lbl.setObjectName("muted"); self.lbl.setWordWrap(True); L.addWidget(self.lbl)
        L.addStretch(1)
        self.refresh_parts()

    # ---------------- data
    @property
    def S(self):
        return self.app.S

    def part(self):
        return self.cmb_part.currentData() or "craniu"

    def segset(self, part=None, create=False):
        from .segment import SegmentSet
        part = part or self.part()
        segs = self.S.segments
        if part not in segs and create:
            segs[part] = SegmentSet(part, self.S.parts[part].disp)
        return segs.get(part)

    def showing(self, part) -> bool:
        ss = self.S.segments.get(part)
        return self.cb_show.isChecked() and ss is not None and bool(ss.segs)

    def refresh_parts(self):
        cur = self.part()
        self.cmb_part.blockSignals(True); self.cmb_part.clear()
        for p, lab in (("craniu", "craniu"), ("mandibula", "mandibulă")):
            if p in self.S.parts:
                self.cmb_part.addItem(lab, p)
        self.cmb_part.setCurrentIndex(max(self.cmb_part.findData(cur), 0)); self.cmb_part.blockSignals(False)
        self.fill_table()

    def fill_table(self):
        ss = self.segset()
        rows = list(ss.segs.values()) if ss else []
        sel = self.current_id()
        self.table.setRowCount(len(rows))
        from .segment import KINDS, SIDE_RO, bone_label
        for i, s in enumerate(rows):
            sw = QtWidgets.QTableWidgetItem("■"); sw.setForeground(QtGui.QColor(s.color)); sw.setData(QtCore.Qt.UserRole, s.id)
            vals = (s.name, KINDS.get(s.kind, s.kind),
                    (bone_label(self.part(), s.bone) + (f" {SIDE_RO[s.side]}" if s.side else "")) if s.bone else "—",
                    f"{ss.area_mm2(s.id) / 100:.1f}")
            self.table.setItem(i, 0, sw)
            for j, v in enumerate(vals, 1):
                it = QtWidgets.QTableWidgetItem(v); it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable); self.table.setItem(i, j, it)
        self.table.resizeColumnToContents(0)
        if sel is not None:
            for i in range(self.table.rowCount()):
                if self.table.item(i, 0).data(QtCore.Qt.UserRole) == sel:
                    self.table.selectRow(i)
        tot = ss.area.sum() if ss else 0
        lab = (ss.area[ss.labels > 0].sum() if ss else 0)
        self.lbl.setText(f"{len(rows)} segmente; {lab / 100:.0f} din {tot / 100:.0f} cm² ale piesei sunt segmentate." if ss else
                         "Niciun segment: pornește cu segmentarea automată sau „+ Segment…”.")

    def current_id(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        return self.table.item(rows[0].row(), 0).data(QtCore.Qt.UserRole) if rows else None

    def recolor(self, part=None):
        part = part or self.part()
        pd = self.pds.get(part); ss = self.segset(part)
        if pd is not None and ss is not None and self.showing(part):
            pd.cell_data["rgb"] = ss.colors(); self.app.plotter.render()
        else:
            self.app.refresh_part(part)

    def actor_mesh(self, part):
        """PolyData of the part's display mesh coloured by segment (one colour per face)."""
        ss = self.segset(part)
        P = self.S.parts[part]
        pd = to_pv(P.disp)
        pd.point_data.clear()
        pd.cell_data["rgb"] = ss.colors()
        self.pds[part] = pd
        return pd

    # ---------------- segments
    def new(self):
        d = SegmentDialog(self, self.part())
        if d.exec():
            self.app.push_undo("segment nou")
            v = d.values(); ss = self.segset(create=True)
            sid = ss.add(v["name"], v["kind"], v["bone"], v["side"], v["color"]); ss.segs[sid].note = v["note"]
            self.fill_table(); self._select(sid); self.app.refresh_part(self.part())

    def _select(self, sid):
        for i in range(self.table.rowCount()):
            if self.table.item(i, 0).data(QtCore.Qt.UserRole) == sid:
                self.table.selectRow(i)

    def edit(self):
        sid = self.current_id(); ss = self.segset()
        if sid is None or ss is None:
            return
        d = SegmentDialog(self, self.part(), ss.segs[sid])
        if d.exec():
            self.app.push_undo("segment modificat")
            v = d.values(); s = ss.segs[sid]
            s.name, s.kind, s.bone, s.side, s.note = v["name"], v["kind"], v["bone"], v["side"], v["note"]
            s.color = v["color"] or s.color
            self.fill_table(); self.recolor()

    def empty(self):
        sid = self.current_id(); ss = self.segset()
        if sid is not None and ss is not None:
            self.app.push_undo("segment golit"); ss.clear(sid); self.fill_table(); self.recolor()

    def delete(self):
        sid = self.current_id(); ss = self.segset()
        if sid is not None and ss is not None:
            self.app.push_undo("segment șters"); ss.remove(sid); self.fill_table(); self.app.refresh_part(self.part())

    def whole(self):
        from .segment import BONES
        part = self.part()
        self.app.push_undo("tot osul = un segment")
        ss = self.segset(create=True)
        b = "mandibula" if part == "mandibula" else None
        sid = ss.add(BONES[part][0][1] if b else "craniu (tot)", "os", b, None)
        ss.labels[:] = sid; self.fill_table(); self._select(sid); self.app.refresh_part(part)

    def auto_segment(self):
        from .segment import SegmentSet
        if self.part() != "craniu":
            self.app.log("Segmentarea automată e pentru craniu; pentru mandibulă folosește „Tot osul = un segment”."); return
        S = self.S

        def job():
            from . import paleo
            F = S.cranial_frame()
            cran_c = o3d.geometry.TriangleMesh(S.parts["craniu"].mesh); cran_c.transform(F)
            ssm, X, _ = paleo.fitted_model(S, cran_c)
            lab = paleo.bone_labels(ssm)
            ss = SegmentSet("craniu", S.parts["craniu"].disp)
            Cc = ss.C @ F[:3, :3].T + F[:3, 3]
            ok = np.flatnonzero(lab >= 0)
            d, i = cKDTree(X[ok]).query(Cc)
            bone = np.where(d < 12.0, lab[ok][i], -1)
            ss.from_bone_labels(bone, Cc[:, 0], paleo.BONES)
            return ss
        self.app.push_undo("segmentare automată")
        self.app.run_async(job, self._auto_done, "segmentare automată a oaselor (atlas pe modelul statistic, ~1 min)…")

    def _auto_done(self, ss):
        self.S.segments["craniu"] = ss
        self.cmb_part.setCurrentIndex(max(self.cmb_part.findData("craniu"), 0))
        self.fill_table(); self.app.refresh_part("craniu")
        self.app.log(f"segmentare automată: {len(ss.segs)} segmente; verifică suturile și corectează cu linia + umplerea")

    # ---------------- tools
    def set_tool(self, k):
        self.tool = k
        it = self.app.plotter.iren.interactor
        for o in self._obs:
            it.RemoveObserver(o)
        self._obs = []
        if k != "nav":
            if self.app.btn_move.isChecked():
                self.app.btn_move.setChecked(False)
            self._obs = [it.AddObserver(ev, fn, 20.0) for ev, fn in (
                ("RightButtonPressEvent", self._press), ("MouseMoveEvent", self._move),
                ("RightButtonReleaseEvent", self._release))]
        self.app.status.setText({"nav": "", "brush": "pensulă: clic-dreapta + trage", "erase": "radieră: clic-dreapta + trage",
                                 "lasso": "lasou: clic-dreapta + trage conturul", "line": "linie: clic-dreapta pe puncte",
                                 "fill": "umple: clic-dreapta în regiune"}[k])

    def tool_off(self):
        self.rb["nav"].setChecked(True)

    def _abort(self, it, ev):
        for o in self._obs:
            cmd = it.GetCommand(o)
            if cmd is not None:
                cmd.SetAbortFlag(1)

    def _pick(self, x, y):
        part = self.part()
        a = self.app.plotter.actors.get(f"{part}_surf")
        if a is None:
            return None
        pk = vtk.vtkCellPicker(); pk.SetTolerance(0.0005); pk.PickFromListOn(); pk.AddPickList(a)
        if not pk.Pick(x, y, 0, self.app.plotter.renderer) or pk.GetCellId() < 0:
            return None
        T = self.app.T(part)
        local = apply_T(np.linalg.inv(T), np.array(pk.GetPickPosition())[None])[0]
        return int(pk.GetCellId()), local

    def _need_segment(self):
        sid = self.current_id()
        if sid is None and self.tool not in ("erase", "line"):
            self.app.log("Alege întâi un segment în tabel (sau creează unul cu „+ Segment…”).")
        return sid

    def _press(self, obj, ev):
        self._abort(obj, ev)
        x, y = obj.GetEventPosition()
        if not self.showing(self.part()) and self.tool != "line":
            if self.segset() is None or not self.segset().segs:
                self.app.log("Nu există segmente pe această piesă: creează unul cu „+ Segment…” sau segmentarea automată.")
                return
        if self.tool in ("brush", "erase"):
            sid = self._need_segment()
            if sid is None and self.tool == "brush":
                return
            self.app.push_undo(self.tool); self._drag = dict(sid=0 if self.tool == "erase" else sid); self._paint(x, y)
        elif self.tool == "lasso":
            if self._need_segment() is None:
                return
            self.app.push_undo("lasou"); self._drag = dict(poly=[(x, y)]); self._draw_lasso()
        elif self.tool == "line":
            self._add_point(x, y)
        elif self.tool == "fill":
            sid = self._need_segment()
            pk = self._pick(x, y)
            if sid is None or pk is None:
                return
            ss = self.segset()
            keys = np.concatenate([ss.edge_keys(l) for l in self.lines.get(self.part(), []) if len(l) > 1] or [np.zeros(0, np.int64)])
            ids = ss.fill(pk[0], keys)
            if len(ids) > 0.6 * len(ss.F):
                self.app.log(f"Umplerea ar acoperi {100 * len(ids) / len(ss.F):.0f}% din piesă: linia nu e închisă? (nu am aplicat)")
                return
            self.app.push_undo("umplere"); ss.labels[ids] = sid
            self.fill_table(); self.recolor()

    def _paint(self, x, y):
        pk = self._pick(x, y)
        if pk is None:
            return
        ss = self.segset(); f, p = pk
        ids = ss.brush(p, ss.N[f], self.sp_r.value())
        ss.labels[ids] = self._drag["sid"]
        self.recolor()

    def _move(self, obj, ev):
        if self._drag is None:
            return
        self._abort(obj, ev)
        x, y = obj.GetEventPosition()
        if "poly" in self._drag:
            px, py = self._drag["poly"][-1]
            if abs(x - px) + abs(y - py) > 3:
                self._drag["poly"].append((x, y)); self._draw_lasso()
        else:
            self._paint(x, y)

    def _release(self, obj, ev):
        if self._drag is None:
            return
        self._abort(obj, ev)
        d, self._drag = self._drag, None
        if "poly" in d:
            self._remove_lasso()
            if len(d["poly"]) >= 3:
                self._apply_lasso(d["poly"])
        self.fill_table()

    def _draw_lasso(self):
        ren = self.app.plotter.renderer
        pts = vtk.vtkPoints()
        poly = self._drag["poly"]
        for x, y in poly + [poly[0]]:
            pts.InsertNextPoint(x, y, 0)
        lines = vtk.vtkCellArray(); lines.InsertNextCell(len(poly) + 1)
        for i in range(len(poly) + 1):
            lines.InsertCellPoint(i)
        pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetLines(lines)
        if self._lasso_actor is None:
            m = vtk.vtkPolyDataMapper2D(); a = vtk.vtkActor2D(); a.SetMapper(m)
            a.GetProperty().SetColor(0.85, 0.15, 0.15); a.GetProperty().SetLineWidth(2)
            ren.AddActor2D(a); self._lasso_actor = a
        self._lasso_actor.GetMapper().SetInputData(pd)
        self.app.plotter.render()

    def _remove_lasso(self):
        if self._lasso_actor is not None:
            self.app.plotter.renderer.RemoveActor2D(self._lasso_actor); self._lasso_actor = None

    def _apply_lasso(self, poly):
        ren = self.app.plotter.renderer; rw = self.app.plotter.render_window
        rw.Render()
        cam = ren.GetActiveCamera()
        M = cam.GetCompositeProjectionTransformMatrix(ren.GetTiledAspectRatio(), -1, 1)
        M = np.array([[M.GetElement(i, j) for j in range(4)] for i in range(4)])
        w, h = ren.GetSize(); ox, oy = ren.GetOrigin()

        def w2d(P):
            Q = P @ M[:3, :3].T + M[:3, 3]; ww = P @ M[3, :3] + M[3, 3]
            ndc = Q / ww[:, None]
            xy = np.stack([(ndc[:, 0] + 1) / 2 * w + ox, (ndc[:, 1] + 1) / 2 * h + oy], 1)
            return xy, (ndc[:, 2] + 1) / 2
        zb = None
        if self.cb_vis.isChecked():
            W, H = rw.GetSize()
            arr = vtk.vtkFloatArray(); rw.GetZbufferData(0, 0, W - 1, H - 1, arr)
            from vtkmodules.util.numpy_support import vtk_to_numpy
            Z = vtk_to_numpy(arr).reshape(H, W)

            def zb(xy):
                xi = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1); yi = np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
                zz = np.minimum.reduce([Z[np.clip(yi + dy, 0, H - 1), np.clip(xi + dx, 0, W - 1)]
                                        for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
                return zz
        view = np.array(cam.GetDirectionOfProjection())
        ss = self.segset()
        ids = ss.lasso(w2d, poly, zb, view, T=self.app.T(self.part()))
        ss.labels[ids] = self.current_id()
        self.app.log(f"lasou: {len(ids)} fețe")
        self.recolor()

    # ---------------- suture lines
    def _add_point(self, x, y):
        pk = self._pick(x, y)
        if pk is None:
            return
        ss = self.segset(create=True)
        v = ss.nearest_vertex(pk[1])
        L = self.lines.setdefault(self.part(), [])
        if not L or getattr(self, "_new_line", False):
            L.append([v]); self._new_line = False
        else:
            L[-1].extend(ss.path(L[-1][-1], v)[1:])
        self.draw_lines()

    def close_line(self):
        L = self.lines.get(self.part(), [])
        if L and len(L[-1]) > 2:
            ss = self.segset(); L[-1].extend(ss.path(L[-1][-1], L[-1][0])[1:]); self._new_line = True; self.draw_lines()

    def new_line(self):
        self._new_line = True

    def undo_point(self):
        L = self.lines.get(self.part(), [])
        if L:
            L[-1] = L[-1][:-1] if len(L[-1]) > 1 else []
            if not L[-1]:
                L.pop()
            self.draw_lines()

    def clear_lines(self):
        self.lines[self.part()] = []; self.draw_lines()

    def draw_lines(self):
        p = self.app.plotter
        for part in ("craniu", "mandibula"):
            p.remove_actor(f"{part}_segline", render=False)
            ss = self.S.segments.get(part) if self.S else None
            Ls = [l for l in self.lines.get(part, []) if len(l) > 1]
            if ss is None or not Ls:
                continue
            T = self.app.T(part)
            pts, cells = [], []
            for l in Ls:
                i0 = len(pts); pts.extend(ss.V[l]); cells.append(np.r_[len(l), np.arange(i0, i0 + len(l))])
            pd = pv.PolyData(np.asarray(pts)); pd.lines = np.concatenate(cells)
            a = p.add_mesh(pd, color=(0.9, 0.1, 0.1), line_width=3, name=f"{part}_segline", pickable=False,
                           render_lines_as_tubes=True)
            a.user_matrix = T
        p.render()


class ReportPanel(QtWidgets.QWidget):
    """Tab 5: inventory, pathology and taphonomy screening on the ORIGINAL bone, observer's assessment,
    report export (HTML + PDF + Osteoware CSV)."""

    def __init__(self, app: "MainWindow"):
        super().__init__()
        from . import osteoware as ow
        from .paleo import OUT
        from .report import MAP_NAMES
        from .paleo import report_dir
        self.app, self.ow, self.out = app, ow, report_dir(app.S)
        self.res = None; self.maps = None; self._map_mesh = None
        self.state = dict(ident={}, inventory={}, cands={}, taph={}, teeth="", exported=False)
        L = QtWidgets.QVBoxLayout(self)
        L.addWidget(HelpBox(
            "Inventarul, patologiile și tafonomia, <b>doar pe osul original</b>. Programul semnalează, tu decizi: "
            "confirmi sau respingi fiecare candidat, ajustezi codurile, apoi exporți raportul.",
            "<b>Analiza automată</b> (~2 min): oasele se identifică prin atlasul BodyParts3D potrivit pe modelul statistic; "
            "inventarul = cât din fiecare os acoperă scanarea; pe calotă se caută depresiuni, elevații, zone rugoase, "
            "îngroșări și marginile de fractură (lungime, grosime, unghi, rugozitate).<br>"
            "<b>Limite:</b> scanarea nu are culoare, deci colorațiile, arderea și colorația marginilor (criteriul principal "
            "peri- vs postmortem) le evaluezi tu pe os. Candidații sunt semnalări, nu diagnostice.<br>"
            "<b>Export:</b> <code>results/10_raport/</code> – raport.html, raport.pdf și CSV-uri cu numele de câmp Osteoware "
            "(se introduc manual în Osteoware)."))
        # identification
        g = QtWidgets.QGroupBox("Identificare"); f = QtWidgets.QFormLayout(g)
        self.ed = {}
        for k, lab, ph in (("Catkey", "Cod specimen", "ex. M12-C3"), ("Indiv", "Individ", "ex. A"),
                           ("RECR", "Observator (inițiale)", ""), ("site", "Sit / context", "ex. necropola …, mormântul …"),
                           ("sex", "Sex", "estimarea ta"), ("age", "Vârstă", "estimarea ta"), ("notes", "Observații", "")):
            e = QtWidgets.QLineEdit(); e.setPlaceholderText(ph)
            e.textChanged.connect(lambda t, k=k: self.state["ident"].__setitem__(k, t))
            self.ed[k] = e; f.addRow(lab, e)
        L.addWidget(g)
        b = primary(QtWidgets.QPushButton("▶ Analizează osul original (~2 min)")); b.clicked.connect(self.analyse)
        L.addWidget(b)
        self.lbl_meta = QtWidgets.QLabel(""); self.lbl_meta.setObjectName("muted"); self.lbl_meta.setWordWrap(True)
        L.addWidget(self.lbl_meta)
        # maps
        mg = QtWidgets.QHBoxLayout()
        mg.addWidget(QtWidgets.QLabel("Hartă pe craniu:"))
        self.cmb_map = QtWidgets.QComboBox(); self.cmb_map.addItems(["niciuna"] + MAP_NAMES)
        self.cmb_map.currentIndexChanged.connect(lambda _: self.draw())
        mg.addWidget(self.cmb_map, 1)
        self.cb_marks = QtWidgets.QCheckBox("candidați numerotați"); self.cb_marks.setChecked(True)
        self.cb_marks.toggled.connect(lambda _: self.draw()); mg.addWidget(self.cb_marks)
        L.addLayout(mg)
        self.lbl_leg = QtWidgets.QLabel(""); self.lbl_leg.setWordWrap(True); self.lbl_leg.setTextFormat(QtCore.Qt.RichText)
        L.addWidget(self.lbl_leg)
        # inventory
        gi = QtWidgets.QGroupBox("Inventar (coduri Osteoware: 1 > 75%, 2 = 25–75%, 3 < 25%, 0 absent)")
        gil = QtWidgets.QVBoxLayout(gi)
        self.t_inv = QtWidgets.QTableWidget(0, 3); self.t_inv.setHorizontalHeaderLabels(["Os", "Păstrat", "Cod"])
        self.t_inv.setToolTip("Păstrat = cât din os acoperă scanarea; „seg.” = calculat din segmentele tale (pasul Segmente), "
                              "altfel din atlas")
        self.t_inv.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.t_inv.verticalHeader().setVisible(False); self.t_inv.setMinimumHeight(220); self.t_inv.setAlternatingRowColors(True)
        gil.addWidget(self.t_inv)
        b_si = QtWidgets.QPushButton("↻ Inventar din segmente"); b_si.setToolTip("recalculează inventarul din segmentele de tip os (rapid)")
        b_si.clicked.connect(self.inventory_from_segments); gil.addWidget(b_si)
        self.ed_teeth = QtWidgets.QLineEdit(); self.ed_teeth.setPlaceholderText("dentiție: dinți prezenți / pierduți antemortem / postmortem…")
        self.ed_teeth.textChanged.connect(lambda t: self.state.__setitem__("teeth", t)); gil.addWidget(self.ed_teeth)
        L.addWidget(gi)
        # candidates
        gc = QtWidgets.QGroupBox("Patologii – candidați semnalați automat"); gcl = QtWidgets.QVBoxLayout(gc)
        self.t_c = QtWidgets.QTableWidget(0, 6)
        self.t_c.setHorizontalHeaderLabels(["#", "Tip", "Os / latura", "Dimensiune", "Valoare", "Stare"])
        self.t_c.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.t_c.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.t_c.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.t_c.verticalHeader().setVisible(False); self.t_c.setMinimumHeight(200)
        self.t_c.itemSelectionChanged.connect(self.select_cand)
        gcl.addWidget(self.t_c)
        self.lbl_c = QtWidgets.QLabel("Selectează un candidat: camera se duce la el."); self.lbl_c.setWordWrap(True)
        self.lbl_c.setObjectName("muted"); gcl.addWidget(self.lbl_c)
        fr = QtWidgets.QFormLayout()
        self.cmb_st = QtWidgets.QComboBox()
        for k in ("necontrolat", "confirmat", "respins"):
            self.cmb_st.addItem(k, k)                       # shown translated, the value stays the key
        self.cmb_st.currentIndexChanged.connect(lambda _: self._set_status(self.cmb_st.currentData()))
        self.cmb_code = QtWidgets.QComboBox(); self.cmb_code.setMaxVisibleItems(25)
        self.cmb_code.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_code.setMinimumContentsLength(28); self.cmb_code.view().setMinimumWidth(620)
        self._codes = ow.cranial_path_options()
        for o in self._codes:
            self.cmb_code.addItem(ow.code_label(o))
        self.cmb_code.currentIndexChanged.connect(self._set_code)
        self.ed_note = QtWidgets.QLineEdit(); self.ed_note.setPlaceholderText("observația ta (aspect, margini, vindecare…)")
        self.ed_note.textChanged.connect(self._set_note)
        fr.addRow("Stare", self.cmb_st); fr.addRow("Cod Osteoware", self.cmb_code); fr.addRow("Notă", self.ed_note)
        gcl.addLayout(fr)
        rb = QtWidgets.QHBoxLayout()
        for txt, st in (("✓ Confirmă", "confirmat"), ("✕ Respinge", "respins")):
            bb = QtWidgets.QPushButton(txt); bb.clicked.connect(lambda _, s=st: (self.cmb_st.setCurrentIndex(self.cmb_st.findData(s)), self.next_cand()))
            rb.addWidget(bb)
        bn = QtWidgets.QPushButton("Următorul ▸"); bn.clicked.connect(self.next_cand); rb.addWidget(bn)
        gcl.addLayout(rb)
        L.addWidget(gc)
        # craniometry
        gm = QtWidgets.QGroupBox("Craniometrie (landmark-uri și măsurători de bază)"); gml = QtWidgets.QVBoxLayout(gm)
        self.lbl_surf = QtWidgets.QLabel(""); self.lbl_surf.setObjectName("muted"); self.lbl_surf.setWordWrap(True)
        gml.addWidget(self.lbl_surf)
        self.cb_place = QtWidgets.QCheckBox("clic-dreapta pe craniu plasează landmark-ul selectat")
        self.cb_place.setToolTip("Selectează un rând, apoi clic-dreapta pe reper; selecția trece la următorul neplasat")
        gml.addWidget(self.cb_place)
        self.t_lm = QtWidgets.QTableWidget(0, 3); self.t_lm.setHorizontalHeaderLabels(["Landmark", "Latura", "Stare"])
        self.t_lm.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.t_lm.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.t_lm.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.t_lm.verticalHeader().setVisible(False); self.t_lm.setMinimumHeight(200)
        self.t_lm.itemSelectionChanged.connect(self.draw_lm)
        gml.addWidget(self.t_lm)
        rl2 = QtWidgets.QHBoxLayout()
        for txt, fn, tip in (("Sugerează (g, op, eu, zy)", self.suggest_lm, "propuneri automate pe suprafața de măsurare – verifică-le"),
                             ("Preia din markerii planului", self.lm_from_plane, "g, n, b, l, op, pr din pasul 1"),
                             ("Șterge poziția", self.clear_lm, "")):
            bb = QtWidgets.QPushButton(txt); bb.setToolTip(tip); bb.clicked.connect(fn); rl2.addWidget(bb)
        gml.addLayout(rl2)
        self.t_ms = QtWidgets.QTableWidget(0, 4); self.t_ms.setHorizontalHeaderLabels(["Cod", "Măsurătoare", "mm", "Sursă"])
        self.t_ms.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.t_ms.verticalHeader().setVisible(False); self.t_ms.setMinimumHeight(200)
        gml.addWidget(self.t_ms)
        self.lbl_idx = QtWidgets.QLabel(""); self.lbl_idx.setWordWrap(True); gml.addWidget(self.lbl_idx)
        L.addWidget(gm)
        self._surf = None; self._surf_key = None; self.meas = []
        # taphonomy
        gt = QtWidgets.QGroupBox("Tafonomie"); gtl = QtWidgets.QVBoxLayout(gt)
        self.lbl_t = QtWidgets.QLabel(""); self.lbl_t.setWordWrap(True); gtl.addWidget(self.lbl_t)
        ft = QtWidgets.QFormLayout()
        self.cmb_w = QtWidgets.QComboBox(); self.cmb_col = QtWidgets.QComboBox()
        for cmb, d, key in ((self.cmb_w, ow.WEATHERING, "Bone weathering"), (self.cmb_col, ow.BONE_COLOR, "Bone color")):
            for k, v in d.items():
                cmb.addItem(v, k)
            cmb.currentIndexChanged.connect(lambda _, c=cmb, k=key: self.state["taph"].__setitem__(k, c.currentData()))
        ft.addRow("Intemperizare (Behrensmeyer)", self.cmb_w); ft.addRow("Culoarea osului", self.cmb_col)
        gtl.addLayout(ft)
        tb = QtWidgets.QToolBox()
        self.cb_t = {}
        for grp, items in ow.TAPH_GROUPS.items():
            w = QtWidgets.QWidget(); gl = QtWidgets.QGridLayout(w); gl.setContentsMargins(4, 2, 4, 2)
            for i, (fld, lab) in enumerate(items):
                cb = QtWidgets.QCheckBox(lab); cb.toggled.connect(lambda on, f=fld: self.state["taph"].__setitem__(f, on))
                self.cb_t[fld] = cb; gl.addWidget(cb, i // 2, i % 2)
            tb.addItem(w, grp)
        tb.setMinimumHeight(190); gtl.addWidget(tb)
        self.ed_tc = QtWidgets.QLineEdit(); self.ed_tc.setPlaceholderText("comentarii tafonomie")
        self.ed_tc.textChanged.connect(lambda t: self.state["taph"].__setitem__("Comments", t)); gtl.addWidget(self.ed_tc)
        L.addWidget(gt)
        # export
        rr = QtWidgets.QHBoxLayout()
        bs = QtWidgets.QPushButton("💾 Salvează evaluarea"); bs.clicked.connect(self.save_state)
        be = primary(QtWidgets.QPushButton("📄 Exportă raportul (HTML + PDF + CSV)")); be.clicked.connect(self.export)
        bo = QtWidgets.QPushButton("📂"); bo.setToolTip("deschide folderul raportului"); bo.clicked.connect(
            lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.out))))
        rr.addWidget(bs); rr.addWidget(be, 1); rr.addWidget(bo); L.addLayout(rr)
        self.lbl_exp = QtWidgets.QLabel(""); self.lbl_exp.setWordWrap(True); self.lbl_exp.setOpenExternalLinks(True)
        self.lbl_exp.setTextFormat(QtCore.Qt.RichText); L.addWidget(self.lbl_exp)
        L.addStretch(1)
        self.load_previous()
        self.fill_lm()

    # ---------------- craniometry
    def measure_surface(self):
        """Completed skull (step 4) if there is one, else the cranium as opened; original bone tells them apart."""
        from .craniometry import MeasureSurface
        S = self.app.S; compl = getattr(self.app, "compl", None)
        hyb = getattr(compl, "hybrid", None) if compl is not None else None
        if hyb is not None:
            surf, labels = hyb, compl.prov
        elif compl is not None and compl.result is not None:
            from .provenance import labels_from_colors
            surf = compl.result; labels = labels_from_colors(surf)
        else:
            surf, labels = S.parts["craniu"].disp, None
        key = (id(surf), id(S.parts["craniu"].disp))
        if self._surf_key != key:
            self._surf = MeasureSurface(surf, S.parts["craniu"].disp, labels=labels); self._surf_key = key
            self._surf_name = ("craniul completat hibrid (pasul 4)" if hyb is not None else
                               "craniul completat (pasul 4)" if surf is not S.parts["craniu"].disp else "craniul deschis")
            lm = self.state.get("landmarks", {})            # a new surface: the provenance of every landmark changes
            if lm:
                st = self._surf.status(np.array([v["pos"] for v in lm.values()], float))
                for v, s in zip(lm.values(), st):
                    v["status"] = str(s)
        return self._surf

    def lm_key(self):
        from .craniometry import keys
        rows = self.t_lm.selectionModel().selectedRows()
        return keys()[rows[0].row()] if rows else None

    def fill_lm(self):
        from .craniometry import SIDE_RO, info, keys
        lm = self.state.setdefault("landmarks", {})
        sel = self.lm_key()
        self.t_lm.blockSignals(True); ks = keys(); self.t_lm.setRowCount(len(ks))
        for i, k in enumerate(ks):
            name, side, descr = info(k)
            v = lm.get(k)
            st = "neplasat" if v is None else v.get("status", "") + (" · auto" if v.get("src") == "auto" else "")
            for j, t in enumerate((name, SIDE_RO[side], st)):
                it = QtWidgets.QTableWidgetItem(t); it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable); it.setToolTip(descr)
                if j == 2 and v is not None:
                    it.setForeground(QtGui.QColor(PROV_COL.get(v.get("status"), "#b8701a")))
                self.t_lm.setItem(i, j, it)
        if sel in ks:
            self.t_lm.selectRow(ks.index(sel))
        self.t_lm.blockSignals(False)
        self.recompute()

    def recompute(self):
        from .craniometry import indices, measure
        lm = self.state.get("landmarks", {})
        surf = None
        if not lm:
            self.lbl_surf.setText("Suprafața de măsurare: craniul completat (pasul 4), dacă există, altfel craniul deschis.")
        else:
          try:
            surf = self.measure_surface()
            self.lbl_surf.setText(f"Suprafața de măsurare: {self._surf_name}. Verde = landmark pe os original, "
                                  "albastru = pe os oglindit, portocaliu = pe os prezis de model.")
          except Exception as e:
            self.lbl_surf.setText(f"suprafața de măsurare nu e disponibilă: {e}")
        self.meas = measure(lm, surf) if lm else measure({}, None)
        self.t_ms.setRowCount(len(self.meas))
        for i, r in enumerate(self.meas):
            src = "" if r["value"] is None else SOURCE_RO.get(r.get("source"), "din reconstrucție")
            for j, t in enumerate((r["code"], r["descr"] + (f" ({r['side']})" if r.get("side") else ""),
                                   "—" if r["value"] is None else f"{r['value']:.1f}", src)):
                it = QtWidgets.QTableWidgetItem(t); it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if j == 3 and r.get("source") not in (None, "observat"):
                    it.setForeground(QtGui.QColor(PROV_COL.get(r.get("source"), "#b8701a")))
                self.t_ms.setItem(i, j, it)
        self.t_ms.resizeColumnToContents(0); self.t_ms.resizeColumnToContents(2)
        idx = indices(self.meas)
        self.lbl_idx.setText(tr("Indici:") + " " + ("; ".join(f"{tr(d['name'])} {d['value']:.1f}" + ("" if d["observed"] else f" ({tr(SOURCE_RO.get(d.get('source'), 'din reconstrucție'))})")
                                                            for d in idx) if idx else tr("— (lipsesc măsurătorile)")))

    def place_landmark(self, world):
        from .craniometry import keys
        k = self.lm_key()
        if k is None:
            self.app.log("Selectează întâi un landmark în tabel."); return
        surf = self.measure_surface()
        self.state["landmarks"][k] = dict(pos=list(map(float, world)), src="manual", status=surf.status(world)[0])
        ks = keys(); lm = self.state["landmarks"]
        nxt = next((j for j in list(range(ks.index(k) + 1, len(ks))) + list(range(ks.index(k))) if ks[j] not in lm), ks.index(k))
        self.fill_lm(); self.t_lm.selectRow(nxt); self.draw_lm()

    def suggest_lm(self):
        from .craniometry import suggest
        from .frame import Plane
        from .mirror import braincase_centre
        surf = self.measure_surface(); F = self.app.S.cranial_frame()
        C = surf.V @ F[:3, :3].T + F[:3, 3]
        lm = self.state.setdefault("landmarks", {})
        new = suggest(surf.V, F, braincase_centre(C, Plane([1.0, 0.0, 0.0], 0.0)), {k: v["pos"] for k, v in lm.items()},
                      main=surf.main)
        for k, p in new.items():
            lm[k] = dict(pos=p, src="auto", status=surf.status(np.asarray(p))[0])
        self.app.log(f"landmark-uri propuse: {', '.join(new) or 'niciunul nou'} (verifică-le pe craniu)")
        self.fill_lm(); self.draw_lm()

    def lm_from_plane(self):
        surf = self.measure_surface()
        ms = self.app.S.parts["craniu"].markers
        lm = self.state.setdefault("landmarks", {}); got = []
        for k in ("g", "n", "b", "l", "op", "pr"):
            m = ms.get(k)
            if m is not None and m.pos is not None:
                lm[k] = dict(pos=list(map(float, m.pos)), src="markeri", status=surf.status(np.asarray(m.pos))[0])
                got.append(k)
        self.app.log(f"preluat din markerii planului: {', '.join(got) or 'nimic'}"); self.fill_lm(); self.draw_lm()

    def clear_lm(self):
        k = self.lm_key()
        if k is not None and self.state.get("landmarks", {}).pop(k, None) is not None:
            self.fill_lm(); self.draw_lm()

    def draw_lm(self):
        p = self.app.plotter
        for n in ("rap_lm", "rap_lmlbl", "rap_lmsel"):
            p.remove_actor(n, render=False)
        lm = self.state.get("landmarks", {})
        if lm:
            P = np.array([v["pos"] for v in lm.values()])
            col = np.array([QtGui.QColor(PROV_COL.get(v.get("status"), "#b8701a")).getRgb()[:3] for v in lm.values()], np.uint8)
            pd = pv.PolyData(P); pd.point_data["rgb"] = col
            p.add_points(pd, scalars="rgb", rgb=True, render_points_as_spheres=True, point_size=13, name="rap_lm", pickable=False)
            p.add_point_labels(P, list(lm), font_size=11, point_size=1, shape_opacity=0.5, always_visible=True,
                               name="rap_lmlbl", pickable=False)
            k = self.lm_key()
            if k in lm:
                p.add_points(np.asarray(lm[k]["pos"])[None], color=COL["sel"], point_size=26, opacity=0.6,
                             render_points_as_spheres=True, name="rap_lmsel", pickable=False)
        p.render()

    # ---------------- state
    def load_previous(self):
        fa, fs = self.out / "analiza.json", self.out / "stare_raport.json"
        if fs.exists():
            try:
                self.state.update(json.load(open(fs, encoding="utf-8")))
            except Exception:
                pass
        for k, e in self.ed.items():
            e.blockSignals(True); e.setText(self.state["ident"].get(k, "")); e.blockSignals(False)
        self.ed_teeth.setText(self.state.get("teeth", ""))
        tp = self.state["taph"]
        for cmb, key in ((self.cmb_w, "Bone weathering"), (self.cmb_col, "Bone color")):
            i = cmb.findData(tp.get(key, -1)); cmb.setCurrentIndex(max(i, 0))
        for f, cb in self.cb_t.items():
            cb.blockSignals(True); cb.setChecked(bool(tp.get(f))); cb.blockSignals(False)
        self.ed_tc.setText(tp.get("Comments", ""))
        if fa.exists():
            self.res = json.load(open(fa, encoding="utf-8")); self.fill()

    def save_state(self):
        self.out.mkdir(parents=True, exist_ok=True)
        json.dump(self.state, open(self.out / "stare_raport.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        self.app.log(f"evaluarea salvată în {self.out / 'stare_raport.json'}")

    # ---------------- analysis
    def analyse(self):
        from . import paleo
        S = self.app.S
        self.app.run_async(lambda: paleo.analyse(S, out=self.out), self._analysed, "analiză antropologică pe osul original (~2 min)…")

    def _analysed(self, res):
        self.res = res; self.maps = None
        keep = {c["id"]: self.state["cands"].get(str(c["id"])) for c in res["candidati"]}
        segs = {k: v for k, v in self.state["cands"].items() if str(k).startswith("S")}     # decisions on segments stay
        self.state["cands"] = {**{str(k): v for k, v in keep.items() if v}, **segs}
        self.fill()
        if self.cmb_map.currentIndex() == 0:
            self.cmb_map.setCurrentIndex(1)
        self.draw()

    def get_maps(self):
        if self.maps is None:
            from .paleo import load_maps
            self.maps = load_maps(self.out)
            self._map_mesh = None
        return self.maps

    def cstate(self, cid) -> dict:
        return self.state["cands"].setdefault(str(cid), {})

    def fill(self):
        from .report import KIND_RO, STATUS
        r = self.res
        st = r.get("statistici", {})
        self.lbl_meta.setText(f"Analiză din {r.get('data', '?')}: {len(r['candidati'])} candidați, {len(r['margini'])} margini de "
                              f"fractură; rezoluția scanării {st.get('rezolutie_scanare_mm', '?')} mm.")
        # inventory
        self.t_inv.setRowCount(len(r["inventar"]))
        for i, row in enumerate(r["inventar"]):
            it = QtWidgets.QTableWidgetItem(row["label"]); it.setToolTip(f"câmp Osteoware: {row['field']}")
            it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable); self.t_inv.setItem(i, 0, it)
            pct = row.get("pct_seg", row["pct"])
            it = QtWidgets.QTableWidgetItem(("—" if pct is None else f"{pct:.0f}%") + (" seg." if "pct_seg" in row else ""))
            it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable); self.t_inv.setItem(i, 1, it)
            cmb = QtWidgets.QComboBox()
            for k, v in self.ow.INV_CODES.items():
                cmb.addItem(f"{k} – {v}", k)
            code = self.state["inventory"].get(row["field"], row["code_auto"])
            cmb.setCurrentIndex(cmb.findData(code))
            cmb.currentIndexChanged.connect(lambda _, c=cmb, f=row["field"], a=row["code_auto"]: self._inv_changed(f, c.currentData(), a))
            self.t_inv.setCellWidget(i, 2, cmb)
        self.t_inv.resizeColumnToContents(1); self.t_inv.setColumnWidth(2, 175)
        # candidates
        allc = self.all_cands()
        self.t_c.blockSignals(True); self.t_c.setRowCount(len(allc))
        for i, c in enumerate(allc):
            s = self.status(c)
            val = (f"{c['depth']:.1f} mm" if c["kind"] in ("depresiune", "elevatie", "sant", "ingrosare")
                   else f"{c['area_mm2'] / 100:.1f} cm²" if c.get("source") == "segment" else f"{c['depth']:.1f}× rugozitate")
            side = {"dr": "dreapta", "st": "stânga"}.get(c["side"], "mediană")
            for j, v in enumerate((str(c["id"]), KIND_RO.get(c["kind"], c["kind"]), f"{c['bone']} / {side}",
                                   f"{c['size'][0]:.0f}×{c['size'][1]:.0f} mm", val, STATUS[s][1])):
                it = QtWidgets.QTableWidgetItem(v); it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if j == 5:
                    it.setForeground(QtGui.QColor(STATUS[s][0]))
                self.t_c.setItem(i, j, it)
        self.t_c.blockSignals(False); self.t_c.resizeColumnsToContents()
        ta = r["tafonomie_auto"]; gro = st.get("grosime_calota_la_margini_mm") or {}
        self.lbl_t.setText(f"Măsurat automat: {ta['margini']} margini de fractură pe calotă (~{ta['lungime_margini_mm']} mm): "
                           f"{ta['margini_postmortem']} aspect postmortem, {ta['margini_posibil_perimortem']} posibil perimortem, "
                           f"{ta['margini_nedeterminate']} nedeterminate. Grosimea la margini ~{gro.get('mediana', '?')} mm. "
                           "Culoarea marginilor (decisivă) o verifici pe os.")

    def inventory_from_segments(self):
        from . import paleo
        if self.res is None:
            self.app.log("Rulează întâi analiza (▶ Analizează osul original)."); return
        try:
            self.res = paleo.update_inventory_from_segments(self.app.S, self.out, self.app.log); self.fill()
        except Exception as e:
            self.app.log(f"Nu pot recalcula din segmente: {e}")

    def _inv_changed(self, field, code, auto):
        if code == auto:
            self.state["inventory"].pop(field, None)
        else:
            self.state["inventory"][field] = code

    # ---------------- candidates
    def all_cands(self) -> list:
        from .paleo import segment_findings
        auto = self.res["candidati"] if self.res else []
        try:
            seg = segment_findings(self.app.S, self.get_maps())
        except Exception as e:
            self.app.log(f"segmentele nu pot fi citite pentru raport: {e}"); seg = []
        self._all = auto + seg
        return self._all

    def status(self, c) -> str:
        from .report import status_of
        return status_of(c, self.state["cands"])

    def cand(self):
        rows = self.t_c.selectionModel().selectedRows()
        allc = getattr(self, "_all", None) or self.all_cands()
        return allc[rows[0].row()] if rows and rows[0].row() < len(allc) else None

    def select_cand(self):
        c = self.cand()
        if c is None:
            return
        s = self.cstate(c["id"])
        code = s.get("code", c["code"])
        for w in (self.cmb_st, self.cmb_code, self.ed_note):
            w.blockSignals(True)
        self.cmb_st.setCurrentIndex(self.cmb_st.findData(self.status(c)))
        idx = next((i for i, o in enumerate(self._codes) if code and [o["type"], o["obs"], o["code"]] == list(code)), -1)
        self.cmb_code.setCurrentIndex(idx)
        self.ed_note.setText(s.get("note", ""))
        for w in (self.cmb_st, self.cmb_code, self.ed_note):
            w.blockSignals(False)
        self.lbl_c.setText(f"<b>#{c['id']} {c['title']}</b>: {c['details']}")
        self.lbl_c.setTextFormat(QtCore.Qt.RichText)
        self.draw(); self.fly_to(np.asarray(c["centre_RAS"]))

    def fly_to(self, p):
        maps = self.get_maps()
        ctr = maps["V_RAS"].mean(0) if maps is not None else np.zeros(3)
        d = p - ctr; d /= max(np.linalg.norm(d), 1e-9)
        up = (0, 0, 1) if abs(d[2]) < 0.85 else (0, 1, 0)
        self.app.plotter.camera_position = [tuple(p + 170 * d), tuple(p), up]
        self.app.plotter.render()

    def next_cand(self):
        rows = self.t_c.selectionModel().selectedRows()
        n = self.t_c.rowCount()
        if n:
            self.t_c.selectRow(((rows[0].row() + 1) if rows else 0) % n)

    def _set_status(self, s):
        from .report import STATUS
        c = self.cand()
        if c is None:
            return
        self.cstate(c["id"])["status"] = s
        r = self.t_c.selectionModel().selectedRows()[0].row()
        it = self.t_c.item(r, 5); it.setText(STATUS[s][1]); it.setForeground(QtGui.QColor(STATUS[s][0]))
        self.draw()

    def _set_code(self, i):
        c = self.cand()
        if c is not None and i >= 0:
            o = self._codes[i]; self.cstate(c["id"])["code"] = [o["type"], o["obs"], o["code"]]

    def _set_note(self, t):
        c = self.cand()
        if c is not None:
            self.cstate(c["id"])["note"] = t

    # ---------------- 3D
    def draw(self):
        from .report import STATUS, legend_html, map_colors
        p = self.app.plotter
        for n in ("rap_map", "rap_marks", "rap_lbl", "rap_sel"):
            p.remove_actor(n, render=False)
        k = self.cmb_map.currentIndex() - 1
        self.lbl_leg.setText(legend_html(k) if k >= 0 else "")
        if k >= 0 and self.get_maps() is not None:
            m = self.maps
            if self._map_mesh is None:
                F = m["F"]
                self._map_mesh = pv.PolyData(m["V_RAS"], np.hstack([np.full((len(F), 1), 3), F]).astype(np.int64).ravel())
            self._map_mesh.point_data["rgb"] = (map_colors(m, k) * 255).astype(np.uint8)
            p.add_mesh(self._map_mesh, scalars="rgb", rgb=True, name="rap_map", smooth_shading=True, pickable=False)
            if self.app.cb_cr.isChecked():
                self.app.cb_cr.setChecked(False)              # the map replaces the plain cranium
        if self.res and self.cb_marks.isChecked():
            cs = [c for c in (getattr(self, "_all", None) or self.all_cands()) if self.status(c) != "respins"]
            if cs:
                P = np.array([c["centre_RAS"] for c in cs])
                col = np.array([QtGui.QColor(STATUS[self.status(c)][0]).getRgb()[:3] for c in cs])
                pd = pv.PolyData(P); pd.point_data["rgb"] = col.astype(np.uint8)
                p.add_points(pd, scalars="rgb", rgb=True, render_points_as_spheres=True, point_size=18, name="rap_marks", pickable=False)
                p.add_point_labels(P, [str(c["id"]) for c in cs], font_size=13, point_size=1, shape_opacity=0.6,
                                   always_visible=True, name="rap_lbl", pickable=False)
            c = self.cand()
            if c is not None:
                p.add_points(np.asarray(c["centre_RAS"])[None], color=COL["sel"], point_size=34, opacity=0.5,
                             render_points_as_spheres=True, name="rap_sel", pickable=False)
        p.render()

    # ---------------- export
    def export(self):
        if self.res is None:
            self.app.log("Rulează întâi analiza (▶ Analizează osul original)."); return
        from .report import export_report
        maps = self.get_maps()
        S = self.app.S
        mand = to_pv(S.parts["mandibula"].disp).transform(S.T_mand, inplace=False) if S.has_mandible else None
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        self.app.status.setText("export raport (randări)…"); QtWidgets.QApplication.processEvents()
        try:
            self.state["exported"] = True
            seg = dict(meshes=[], tables={})
            for part, ss in S.segments.items():
                if ss.segs:
                    pd = pv.PolyData(ss.V, np.hstack([np.full((len(ss.F), 1), 3), ss.F]).astype(np.int64).ravel())
                    pd.cell_data["rgb"] = ss.colors()
                    seg["meshes"].append(pd.transform(self.app.T(part), inplace=False)); seg["tables"][part] = ss.table()
            from .craniometry import indices
            self.recompute()
            cm = dict(rows=self.meas, indices=indices(self.meas), surface=getattr(self, "_surf_name", ""))
            res = dict(self.res, candidati=self.all_cands())
            out = export_report(self.state, res, maps, mand, out=self.out, log=self.app.log, segments=seg,
                                craniometry=cm if any(r["value"] is not None for r in self.meas) else None,
                                landmarks=self.state.get("landmarks") or None, T_in=S.T_in)
        except Exception:
            self.state["exported"] = False
            self.app.log(traceback.format_exc()); self.app.status.setText("eroare la export"); return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        link = lambda f: f"<a href='{QtCore.QUrl.fromLocalFile(str(f)).toString()}'>{Path(f).name}</a>"
        self.lbl_exp.setText("Exportat: " + ", ".join(link(f) for f in [out["html"], out["pdf"]] + out["csv"]))
        self.app.status.setText("raport exportat"); self.app.update_steps()


class StartPage(QtWidgets.QWidget):
    """Shown at start-up and with 🆕 Specimen: nothing is loaded until you choose the files."""
    FRAME_TXT = {"auto": "nealiniat sau necunoscut: aliniază automat (recomandat)",
                 "aliniat": "deja aliniat anatomic, LPS: x = stânga, y = posterior, z = sus (ca CRANIU-ALINIAT.PLY)",
                 "ras": "deja aliniat anatomic, RAS: x = dreapta, y = anterior, z = sus"}

    def __init__(self, app: "MainWindow"):
        super().__init__(); self.app = app
        L = QtWidgets.QVBoxLayout(self); L.setContentsMargins(18, 14, 18, 14); L.setSpacing(12)
        head = QtWidgets.QHBoxLayout()
        logo = QtWidgets.QLabel(); logo.setPixmap(app_icon().pixmap(88, 88)); head.addWidget(logo, 0, QtCore.Qt.AlignTop)
        t = QtWidgets.QLabel("<h2 style='margin:0'>craniorecon</h2>Reconstrucție și analiză craniană. Începe cu un craniu: "
                             "fișierul de suprafață al specimenului (.ply, .obj, .stl), în orice orientare și unitate "
                             "(mm, cm sau m – se detectează). Un fișier nealiniat se orientează automat după modelul "
                             "statistic; verifică apoi orientarea și reglează planul cu markerii.")
        t.setWordWrap(True); t.setTextFormat(QtCore.Qt.RichText); head.addWidget(t, 1); L.addLayout(head)
        g = QtWidgets.QGroupBox("Specimen nou"); f = QtWidgets.QGridLayout(g)
        self.ed_cr, self.ed_md = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        self.ed_cr.setPlaceholderText("craniul (obligatoriu)"); self.ed_md.setPlaceholderText("mandibula (opțional)")
        for r, (lab, ed) in enumerate((("Craniu", self.ed_cr), ("Mandibulă", self.ed_md))):
            b = QtWidgets.QPushButton("…"); b.setMaximumWidth(36); b.clicked.connect(lambda _, e=ed: self.browse(e))
            f.addWidget(QtWidgets.QLabel(lab), r, 0); f.addWidget(ed, r, 1); f.addWidget(b, r, 2)
        self.cmb_frame = QtWidgets.QComboBox(); self.cmb_frame.setMinimumContentsLength(30)
        self.cmb_frame.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for k, v in self.FRAME_TXT.items():
            self.cmb_frame.addItem(v, k)
        f.addWidget(QtWidgets.QLabel("Orientare"), 2, 0); f.addWidget(self.cmb_frame, 2, 1, 1, 2)
        self.cmb_units = QtWidgets.QComboBox()
        for k in ("auto", "mm", "cm", "m"):
            self.cmb_units.addItem(k, k)
        self.lbl_units = QtWidgets.QLabel(""); self.lbl_units.setObjectName("muted"); self.lbl_units.setWordWrap(True)
        f.addWidget(QtWidgets.QLabel("Unități"), 3, 0); f.addWidget(self.cmb_units, 3, 1); f.addWidget(self.lbl_units, 4, 1, 1, 2)
        self.ed_cr.editingFinished.connect(self.check_units)
        b_open = primary(QtWidgets.QPushButton("▶ Deschide specimenul")); b_open.clicked.connect(self.open_new)
        f.addWidget(b_open, 5, 0, 1, 3)
        self._units_needed = False
        L.addWidget(g)
        b_sess = QtWidgets.QPushButton("📂 Deschide o sesiune salvată…"); b_sess.clicked.connect(self.app.load_session)
        L.addWidget(b_sess)
        gr = QtWidgets.QGroupBox("Recente"); rl = QtWidgets.QVBoxLayout(gr)
        self.lst = QtWidgets.QListWidget(); self.lst.itemDoubleClicked.connect(lambda _: self.open_recent())
        rl.addWidget(self.lst)
        rb = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Deschide"); b.clicked.connect(self.open_recent); rb.addWidget(b)
        b = QtWidgets.QPushButton("Completează câmpurile"); b.setToolTip("copiază fișierele în formularul de sus")
        b.clicked.connect(self.fill_from_recent); rb.addWidget(b)
        b = QtWidgets.QPushButton("Scoate din listă"); b.clicked.connect(self.remove_recent); rb.addWidget(b)
        rl.addLayout(rb); L.addWidget(gr, 1)
        self.b_back = QtWidgets.QPushButton("↩ Înapoi la specimenul deschis"); self.b_back.clicked.connect(self.app.show_work)
        L.addWidget(self.b_back)
        self.refresh()

    def browse(self, ed):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Alege fișierul", ed.text() or str(self.app.last_dir()),
                                                      "Mesh-uri (*.ply *.obj *.stl *.off);;Toate fișierele (*)")
        if fn:
            ed.setText(fn)
            if ed is self.ed_cr:
                self.check_units()

    def check_units(self):
        """Size of the cranium file -> plausible units; when two readings are plausible (a 40 mm fragment in mm
        or a 400 mm skull in cm) the user must choose before opening."""
        from .session import UNITS, detect_units, mesh_diagonal
        fn = self.ed_cr.text().strip()
        self._units_needed = False
        if not fn or not Path(fn).exists():
            self.lbl_units.setText(""); return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            d = mesh_diagonal(o3d.io.read_triangle_mesh(fn))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        f, cands = detect_units(d)
        sizes = " · ".join(f"{UNITS[c]} → {d * c:.0f} mm" for c in (1.0, 10.0, 1000.0))
        if f is not None:
            self.cmb_units.setCurrentIndex(self.cmb_units.findData(UNITS[f]))
            self.lbl_units.setText(tr("Diagonala fișierului:") + f" {d:.4g} ({sizes}). " + tr("Detectat:") + f" {UNITS[f]}.")
        else:
            self.cmb_units.setCurrentIndex(0); self._units_needed = True
            self.lbl_units.setText("<span style='color:#b8701a'>" + tr("Unități ambigue – alege-le:") + f"</span> {d:.4g} = {sizes}")

    def units(self):
        u = self.cmb_units.currentData()
        return None if u == "auto" else u

    def refresh(self):
        self.lst.clear()
        for r in self.app.recents():
            md = Path(r["md"]).name if r.get("md") else "fără mandibulă"
            it = QtWidgets.QListWidgetItem(f"{Path(r['cr']).name}  +  {md}   ·   {Path(r['cr']).parent}")
            it.setToolTip(f"craniu: {r['cr']}\nmandibulă: {r.get('md') or '—'}\norientare: {r.get('frame') if isinstance(r.get('frame'), str) else 'din sesiune'}")
            self.lst.addItem(it)
        self.b_back.setVisible(self.app.S is not None)

    def _sel(self):
        i = self.lst.currentRow(); rec = self.app.recents()
        return rec[i] if 0 <= i < len(rec) else None

    def open_new(self):
        cr, md = self.ed_cr.text().strip(), self.ed_md.text().strip()
        if not cr or not Path(cr).exists():
            QtWidgets.QMessageBox.warning(self, "Craniu", "Alege fișierul craniului."); return
        if md and not Path(md).exists():
            QtWidgets.QMessageBox.warning(self, "Mandibulă", "Fișierul mandibulei nu există."); return
        self.check_units()
        if self._units_needed and self.units() is None:
            QtWidgets.QMessageBox.warning(self, "Unități", "Mărimea fișierului se potrivește cu mai multe unități. "
                                          "Alege unitatea (mm, cm sau m) înainte de deschidere.")
            return
        self.app.open_specimen(cr, md or None, self.cmb_frame.currentData(), units=self.units())

    def open_recent(self):
        r = self._sel()
        if r:
            self.app.open_specimen(r["cr"], r.get("md"), r.get("frame", "aliniat"), units=r.get("units"))

    def fill_from_recent(self):
        r = self._sel()
        if r:
            self.ed_cr.setText(r["cr"]); self.ed_md.setText(r.get("md") or "")
            self.cmb_frame.setCurrentIndex(max(self.cmb_frame.findData(r.get("frame", "aliniat")), 0))
            self.cmb_units.setCurrentIndex(max(self.cmb_units.findData(r.get("units") or "auto"), 0)); self.check_units()

    def remove_recent(self):
        i = self.lst.currentRow(); rec = self.app.recents()
        if 0 <= i < len(rec):
            del rec[i]; self.app.settings.setValue("recente", json.dumps(rec)); self.refresh()


class MainWindow(QtWidgets.QMainWindow):
    VIEWS = (("Anterior", (0, 1, 0), (0, 0, 1)), ("Dreapta", (1, 0, 0), (0, 0, 1)), ("Stânga", (-1, 0, 0), (0, 0, 1)),
             ("Superior", (0, 0, 1), (0, 1, 0)), ("Inferior", (0, 0, -1), (0, 1, 0)), ("Posterior", (0, -1, 0), (0, 0, 1)))
    STEPS = ("Craniu", "Mandibulă", "Articulare", "Completare", "Segmente", "Raport")

    def __init__(self):
        super().__init__()
        self.settings = QtCore.QSettings("craniorecon", "gui")
        self.setWindowTitle("craniorecon – reconstrucție și analiză craniană")
        self.resize(1760, 1030)
        split = QtWidgets.QSplitter()
        self.plotter = QtInteractor(split)
        split.addWidget(self.plotter.interactor)
        right = QtWidgets.QWidget(); right.setObjectName("sidePanel"); right.setMinimumWidth(560)
        rl = QtWidgets.QVBoxLayout(right); rl.setContentsMargins(8, 4, 8, 4)
        self.lbl_src = QtWidgets.QLabel(""); self.lbl_src.setWordWrap(True); self.lbl_src.setObjectName("muted")
        rl.addWidget(self.lbl_src)
        self.tabs = QtWidgets.QTabWidget(); self.tabs.setDocumentMode(True); self.tabs.setIconSize(QtCore.QSize(14, 14))
        self.tabs.tabBar().setExpanding(True); self.tabs.setUsesScrollButtons(False); self.tabs.setElideMode(QtCore.Qt.ElideNone)
        self.stack = QtWidgets.QStackedWidget(); rl.addWidget(self.stack, 1)
        self.settings = QtCore.QSettings("craniorecon", "gui")
        self.S = None
        self.start = StartPage(self); self.stack.addWidget(self.start); self.stack.addWidget(self.tabs)
        split.addWidget(right); split.setStretchFactor(0, 1); split.setSizes([1160, 600])
        self.setCentralWidget(split)
        self.workers = []; self.job = None; self.save_dir = None
        self.undo_stack, self.redo_stack = [], []
        self._mv = None; self._mv_obs = []
        self._build_toolbars()
        self._build_log_dock()
        self._build_statusbar()
        self.apply_theme(self.settings.value("tema", "luminoasă"))
        self.tabs.currentChanged.connect(lambda _: (self.refresh_markers(), self.update_steps()))
        self.plotter.iren.add_observer("RightButtonPressEvent", self._right_click)
        self.btn_move.setEnabled(False)
        self.show_start()
        self.status.setText("niciun specimen deschis")
        import os
        if os.environ.get("CRANIO_SELFTEST_START"):
            QtCore.QTimer.singleShot(300, self._selftest_start)
        if any(os.environ.get(k) for k in ("CRANIO_SELFTEST", "CRANIO_SELFTEST_VIEW", "CRANIO_SELFTEST_RAPORT", "CRANIO_SELFTEST_SEG",
                                           "CRANIO_SELFTEST_CM")):
            from .session import DEFAULT_CRANIUM, DEFAULT_MANDIBLE
            QtCore.QTimer.singleShot(0, lambda: self.open_specimen(str(DEFAULT_CRANIUM), str(DEFAULT_MANDIBLE), "aliniat"))

    # ---------------- specimens
    def recents(self) -> list:
        try:
            rec = json.loads(self.settings.value("recente", "") or "[]")
        except Exception:
            rec = []
        if not rec and not self.settings.value("recente_initializate"):
            from .session import DEFAULT_CRANIUM, DEFAULT_MANDIBLE
            if DEFAULT_CRANIUM.exists():             # the project's own specimen, offered once (not opened)
                rec = [dict(cr=str(DEFAULT_CRANIUM), md=str(DEFAULT_MANDIBLE) if DEFAULT_MANDIBLE.exists() else None,
                            frame="aliniat")]
                self.settings.setValue("recente", json.dumps(rec))
            self.settings.setValue("recente_initializate", True)
        return rec

    def add_recent(self, cr, md, frame, units=None):
        rec = [r for r in self.recents() if not (r["cr"] == str(cr) and r.get("md") == (str(md) if md else None))]
        rec.insert(0, dict(cr=str(cr), md=str(md) if md else None, frame=frame, units=units))
        self.settings.setValue("recente", json.dumps(rec[:8]))

    def last_dir(self) -> Path:
        rec = self.recents()
        return Path(rec[0]["cr"]).parent if rec else Path(__file__).resolve().parents[1]

    def show_start(self):
        self.start.refresh(); self.stack.setCurrentIndex(0)
        if self.S is None:
            self.plotter.add_text(tr("Niciun specimen deschis.") + "\n" + tr("Alege craniul în panoul din dreapta."), name="welcome",
                                  position="upper_left", font_size=9, color=self.tc["muted"])
            self.plotter.render()

    def show_work(self):
        if self.S is not None:
            self.stack.setCurrentIndex(1)

    def open_specimen(self, cr, md=None, frame="aliniat", session_dir=None, units=None):
        if self.job is not None:
            self.log("O operație rulează deja; așteaptă să se termine."); return

        def job():
            S = Session(cr, md, frame=frame, defaults=False, units=units)
            items = S.load_saved(session_dir) if session_dir else []
            return S, items
        self.add_recent(cr, md, frame, units)
        self.save_dir = Path(session_dir) if session_dir else None
        self.run_async(job, self._opened, f"deschidere {Path(cr).name}" + (f" + {Path(md).name}" if md else "") + " (~1 min)…")

    def _opened(self, r):
        S, items = r
        self._loaded(S)
        if items:
            self._after_session_load(items)

    # ---------------- window chrome
    def _act(self, tb, text, fn, keys=None, tip="", checkable=False):
        a = QtGui.QAction(text, self); a.setCheckable(checkable)
        if keys:
            a.setShortcuts([QtGui.QKeySequence(k) for k in (keys if isinstance(keys, (list, tuple)) else [keys])])
        sc = " / ".join(k.toString(QtGui.QKeySequence.NativeText) for k in a.shortcuts())
        a.setToolTip(tr(tip or text) + (f"  ({sc})" if sc else ""))
        (a.toggled if checkable else a.triggered).connect(fn)
        tb.addAction(a)
        return a

    def _build_toolbars(self):
        tb = QtWidgets.QToolBar("Fișiere și vederi"); tb.setMovable(False); tb.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        self.addToolBar(tb); self.tb_main = tb
        self._act(tb, "📥 Craniu…", lambda: self.import_part("craniu"), "Ctrl+I", "Importă craniul din alt fișier")
        self._act(tb, "📥 Mandibulă…", lambda: self.import_part("mandibula"), "Ctrl+Shift+I", "Importă mandibula din alt fișier")
        self._act(tb, "📂 Sesiune…", self.load_session, "Ctrl+O", "Încarcă o sesiune salvată")
        self._act(tb, "💾 Salvează", self.save_all, "Ctrl+S", "Salvează tot în results/03_gui")
        tb.addSeparator()
        self.act_undo = self._act(tb, "↶ Anulează", self.undo, ["Ctrl+Z"], "Anulează ultima modificare")
        self.act_redo = self._act(tb, "↷ Refă", self.redo, ["Ctrl+Y", "Ctrl+Shift+Z"], "Refă")
        self.act_undo.setEnabled(False); self.act_redo.setEnabled(False)
        tb.addSeparator()
        for i, (txt, vec, up) in enumerate(self.VIEWS, 1):
            self._act(tb, txt, lambda _=False, v=vec, u=up: self._view(v, u), f"Ctrl+{i}", f"Vedere {txt.lower()}")
        self._act(tb, "⤢ Încadrează", lambda: (self.plotter.reset_camera(), self.plotter.render()), "Ctrl+0", "Încadrează tot")
        w = QtWidgets.QWidget(); w.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred); tb.addWidget(w)
        self._act(tb, "🌓 Temă", self.toggle_theme, "Ctrl+Shift+L", "Temă luminoasă / întunecată")
        self._act(tb, "⌨ Scurtături", self.show_shortcuts, "F1", "Lista scurtăturilor de tastatură")
        other = "en" if get_lang() == "ro" else "ro"
        self._act(tb, f"🌐 {LANGS[other]}", lambda: self.switch_language(other), None,
                  "Limba interfeței și a rapoartelor (repornește programul)")
        self.addToolBarBreak()
        t2 = QtWidgets.QToolBar("Afișare și mutare"); t2.setMovable(False); self.addToolBar(t2)
        self.cb_cr = QtWidgets.QCheckBox("craniu"); self.cb_cr.setChecked(True)
        self.cb_md = QtWidgets.QCheckBox("mandibulă"); self.cb_md.setChecked(True)
        self.cb_lbl = QtWidgets.QCheckBox("etichete markeri"); self.cb_lbl.setChecked(True)
        self.btn_tr = {}
        for part, cb, key in (("craniu", self.cb_cr, "Ctrl+T"), ("mandibula", self.cb_md, "Ctrl+Shift+T")):
            cb.toggled.connect(lambda _: self.refresh_all()); t2.addWidget(cb)
            b = QtWidgets.QToolButton(); b.setText("opac"); b.setCheckable(True); b.setShortcut(QtGui.QKeySequence(key))
            b.setToolTip(f"os opac / transparent ({key})")
            b.toggled.connect(lambda on, b=b: (b.setText("transparent" if on else "opac"), self.apply_opacity()))
            self.btn_tr[part] = b; t2.addWidget(b); t2.addSeparator()
        t2.addWidget(QtWidgets.QLabel(" transparență "))
        self.sl_op = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.sl_op.setRange(10, 95); self.sl_op.setValue(65)
        self.sl_op.setMaximumWidth(100); self.sl_op.setToolTip("cât de transparent e osul marcat „transparent”")
        self.sl_op.valueChanged.connect(lambda _: self.apply_opacity()); t2.addWidget(self.sl_op)
        self.cb_lbl.toggled.connect(lambda _: self.refresh_all()); t2.addWidget(self.cb_lbl)
        t2.addSeparator()
        self.btn_move = QtWidgets.QToolButton(); self.btn_move.setText("✋ Mută cu mouse-ul"); self.btn_move.setCheckable(True)
        self.btn_move.setShortcut(QtGui.QKeySequence("Ctrl+M"))
        self.btn_move.setToolTip("Activ: clic-stânga + trage mută osul ales (rotirea camerei e oprită; rotița = zoom). "
                                 "Esc iese din mod. (Ctrl+M)")
        self.btn_move.toggled.connect(self._move_mode); t2.addWidget(self.btn_move)
        self.cmb_mv_tgt = QtWidgets.QComboBox(); self.cmb_mv_tgt.addItems(["mandibula", "craniul"])
        self.cmb_mv_ax = QtWidgets.QComboBox()
        self.cmb_mv_ax.addItems(["doar stânga–dreapta", "doar sus–jos", "doar anterior–posterior", "liber (în planul ecranului)"])
        self.lbl_mv = QtWidgets.QLabel("")
        for w_ in (self.cmb_mv_tgt, self.cmb_mv_ax, self.lbl_mv):
            t2.addWidget(w_)
        QtGui.QShortcut(QtGui.QKeySequence("Esc"), self, activated=self._escape)
        for i in range(6):
            QtGui.QShortcut(QtGui.QKeySequence(f"Alt+{i + 1}"), self, activated=lambda i=i: self.tabs.setCurrentIndex(i))

    def _build_log_dock(self):
        self.logbox = QtWidgets.QPlainTextEdit(); self.logbox.setReadOnly(True); self.logbox.setMaximumBlockCount(3000)
        self.log_dock = QtWidgets.QDockWidget("Jurnal", self); self.log_dock.setObjectName("jurnal")
        self.log_dock.setWidget(self.logbox)
        self.log_dock.setFeatures(QtWidgets.QDockWidget.DockWidgetClosable | QtWidgets.QDockWidget.DockWidgetMovable)
        self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, self.log_dock)
        self.resizeDocks([self.log_dock], [150], QtCore.Qt.Vertical)
        a = self.log_dock.toggleViewAction(); a.setText("📜 Jurnal"); a.setShortcut(QtGui.QKeySequence("Ctrl+J"))
        a.setToolTip("arată / ascunde jurnalul (Ctrl+J)")
        self.tb_main.addAction(a)

    def _build_statusbar(self):
        sb = self.statusBar()
        self.status = QtWidgets.QLabel("se încarcă datele…"); sb.addWidget(self.status, 1)
        self.lbl_time = QtWidgets.QLabel(""); sb.addPermanentWidget(self.lbl_time)
        self.progress = QtWidgets.QProgressBar(); self.progress.setMaximumWidth(220); self.progress.setMaximumHeight(16)
        self.progress.setTextVisible(False); sb.addPermanentWidget(self.progress)
        self.btn_stop = QtWidgets.QPushButton("⏹ Oprește"); self.btn_stop.clicked.connect(self.cancel_job)
        self.btn_stop.setToolTip("Oprește operația în curs (se oprește la următorul pas sigur)")
        sb.addPermanentWidget(self.btn_stop)
        for w in (self.lbl_time, self.progress, self.btn_stop):
            w.hide()
        self._tick = QtCore.QTimer(self); self._tick.timeout.connect(self._tick_time)

    # ---------------- theme
    def apply_theme(self, name):
        name = name if name in THEMES else "luminoasă"
        t = THEMES[name]; self.theme = name; self.tc = t
        app = QtWidgets.QApplication.instance()
        app.setStyle("Fusion")
        pal = QtGui.QPalette()
        for role, col in ((QtGui.QPalette.Window, t["bg"]), (QtGui.QPalette.Base, t["panel"]), (QtGui.QPalette.AlternateBase, t["alt"]),
                          (QtGui.QPalette.Text, t["text"]), (QtGui.QPalette.WindowText, t["text"]), (QtGui.QPalette.Button, t["alt"]),
                          (QtGui.QPalette.ButtonText, t["text"]), (QtGui.QPalette.Highlight, t["accent"]),
                          (QtGui.QPalette.HighlightedText, "#ffffff"), (QtGui.QPalette.ToolTipBase, t["panel"]),
                          (QtGui.QPalette.ToolTipText, t["text"]), (QtGui.QPalette.PlaceholderText, t["muted"])):
            pal.setColor(role, QtGui.QColor(col))
        app.setPalette(pal)
        app.setStyleSheet(theme_qss(t))
        bot, top = t["view"]
        self.plotter.set_background(bot, top=top)
        self.settings.setValue("tema", name)

    def switch_language(self, lang):
        self.settings.setValue("limba", lang); self.settings.sync()
        msg = {"en": "The program restarts in English. Unsaved work in the open session is lost – save it first.",
               "ro": "Programul repornește în română. Lucrul nesalvat din sesiunea deschisă se pierde – salvează-l întâi."}[lang]
        if QtWidgets.QMessageBox.question(self, "craniorecon", msg) != QtWidgets.QMessageBox.Yes:
            self.settings.setValue("limba", get_lang()); return
        QtCore.QProcess.startDetached(sys.executable, ["-m", "craniorecon.gui"])
        QtWidgets.QApplication.quit()

    def toggle_theme(self):
        self.apply_theme("întunecată" if self.theme == "luminoasă" else "luminoasă")

    def show_shortcuts(self):
        rows = [("Ctrl+1 … Ctrl+6", "vederi: anterior, dreapta, stânga, superior, inferior, posterior"), ("Ctrl+0", "încadrează tot"),
                ("Alt+1 … Alt+6", "pașii 1–6"), ("Ctrl+Z / Ctrl+Y", "anulează / refă (markeri, plane, zone, poziția mandibulei)"),
                ("Ctrl+T / Ctrl+Shift+T", "craniu / mandibulă transparent"), ("Ctrl+M, Esc", "mută cu mouse-ul / ieși din mod"),
                ("Ctrl+I / Ctrl+Shift+I", "importă craniu / mandibulă"), ("Ctrl+O / Ctrl+S", "încarcă sesiune / salvează tot"),
                ("Ctrl+J", "jurnal"), ("Ctrl+Shift+L", "temă luminoasă / întunecată"),
                ("clic-stânga + trage", "rotește (sau mută osul, în modul ✋)"), ("Shift + clic-stânga", "deplasează imaginea"),
                ("rotița", "zoom"), ("clic-dreapta pe os", "acțiunea modului curent (marker, zonă de excludere)")]
        QtWidgets.QMessageBox.information(self, "Scurtături", "<table cellpadding='3'>" + "".join(
            f"<tr><td><b>{k}</b></td><td>{v}</td></tr>" for k, v in rows) + "</table>")

    # ---------------- infrastructure
    def log(self, t):
        self.logbox.appendPlainText(t)

    def run_async(self, fn, on_done, msg):
        self.status.setText(msg); self.log(msg)
        self.setEnabled_tabs(False)
        w = Worker(fn); self.workers.append(w); self.job = w
        self._job_t0 = time.time(); self._tick.start(500)
        self.progress.setRange(0, 0)
        for x in (self.lbl_time, self.progress, self.btn_stop):
            x.show()
        self.btn_stop.setEnabled(True)
        w.log.connect(self._job_log)

        def end():
            self.job = None; self._tick.stop()
            for x in (self.lbl_time, self.progress, self.btn_stop):
                x.hide()
            self.setEnabled_tabs(True)
            return f"{time.time() - self._job_t0:.0f} s"

        def ok(r):
            el = end(); self.status.setText(f"gata ({el})"); on_done(r); self.update_steps()

        def bad(tb):
            end(); self.status.setText("eroare – detalii în jurnal"); self.log(tb); self.log_dock.show()

        def cancelled():
            end(); self.status.setText("oprit"); self.log("operație oprită de utilizator")
        w.done.connect(ok); w.failed.connect(bad); w.cancelled.connect(cancelled); w.start()

    def _job_log(self, t):
        self.log(t)
        m = re.search(r"(\d+)\s*/\s*(\d+)", t)
        if m and 1 < int(m.group(2)) < 100000 and int(m.group(1)) <= int(m.group(2)):
            self.progress.setRange(0, int(m.group(2))); self.progress.setValue(int(m.group(1)))

    def _tick_time(self):
        self.lbl_time.setText(f"{time.time() - self._job_t0:.0f} s")

    def cancel_job(self):
        if self.job is not None:
            self.job.cancel(); self.btn_stop.setEnabled(False); self.status.setText("se oprește…")

    def setEnabled_tabs(self, on):
        self.tabs.setEnabled(on)

    # ---------------- steps
    def step_done(self) -> list:
        if self.S is None:
            return [False] * 6
        S = self.S
        imp = lambda p: bool(S.parts[p].source) and Path(S.parts[p].source).name not in ("craniu_aliniat.ply", "mandibula_aliniata.ply")
        hm = S.has_mandible
        return [S.parts["craniu"].result is not None or imp("craniu"),
                hm and (S.parts["mandibula"].result is not None or imp("mandibula")),
                hm and not np.allclose(S.T_mand, np.eye(4)),
                (hasattr(self, "compl") and self.compl.result is not None) or imp("craniu"),
                any(ss.segs and (ss.labels > 0).any() for ss in S.segments.values()),
                hasattr(self, "report") and bool(self.report.state.get("exported"))]

    def update_steps(self):
        if not hasattr(self, "report"):
            return
        cur = self.tabs.currentIndex()
        for i, d in enumerate(self.step_done()):
            self.tabs.setTabIcon(i, step_icon("done" if d else "current" if i == cur else "todo"))

    # ---------------- undo / redo (markers, planes, exclusion zones, mandible pose)
    def snapshot(self) -> dict:
        S = self.S
        return dict(parts={n: dict(markers=copy.deepcopy(p.markers), exclude=copy.deepcopy(p.exclude),
                                   plane=(list(p.plane.normal), float(p.plane.d)), report=copy.deepcopy(p.plane_report))
                           for n, p in S.parts.items()},
                    T_mand=S.T_mand.copy(), compl_excl=copy.deepcopy(self.compl.excl),
                    seg={p: (ss, ss.labels.copy(), copy.deepcopy(ss.segs)) for p, ss in S.segments.items()})

    def push_undo(self, label: str):
        if self.S is None or not hasattr(self, "compl"):
            return
        self.undo_stack.append((label, self.snapshot())); self.undo_stack = self.undo_stack[-60:]
        self.redo_stack.clear(); self._undo_ui()

    def _undo_ui(self):
        self.act_undo.setEnabled(bool(self.undo_stack)); self.act_redo.setEnabled(bool(self.redo_stack))
        self.act_undo.setToolTip(f"Anulează: {self.undo_stack[-1][0]} (Ctrl+Z)" if self.undo_stack else "Nimic de anulat")
        self.act_redo.setToolTip(f"Refă: {self.redo_stack[-1][0]} (Ctrl+Y)" if self.redo_stack else "Nimic de refăcut")

    def _restore(self, snap):
        from .frame import Plane
        S = self.S
        moved = not np.allclose(S.T_mand, snap["T_mand"])
        for n, d in snap["parts"].items():
            p = S.parts[n]
            p.markers, p.exclude, p.plane_report = d["markers"], d["exclude"], d["report"]
            p.plane = Plane(d["plane"][0], d["plane"][1])
        S.T_mand = snap["T_mand"]; S._art = None
        self.compl.excl = snap["compl_excl"]
        S.segments = {}
        for p, (ss, lab, segs) in snap.get("seg", {}).items():
            ss.labels, ss.segs = lab.copy(), copy.deepcopy(segs); S.segments[p] = ss
        if hasattr(self, "segp"):
            self.segp.fill_table()
        for pan in self.panels.values():
            pan.populate(); pan._fill_excl()
        self.refresh_all(); self.compl.draw()
        if moved and self.art is not None:
            self.art.lbl.setText(""); self.compl.conflicts_if_shown()
        self.update_steps()

    def undo(self):
        if not self.undo_stack or self.S is None:
            return
        label, snap = self.undo_stack.pop()
        self.redo_stack.append((label, self.snapshot())); self._restore(snap); self._undo_ui()
        self.log(f"anulat: {label}")

    def redo(self):
        if not self.redo_stack or self.S is None:
            return
        label, snap = self.redo_stack.pop()
        self.undo_stack.append((label, self.snapshot())); self._restore(snap); self._undo_ui()
        self.log(f"refăcut: {label}")

    def _loaded(self, S):
        """A specimen was opened: (re)build every step for it."""
        if self.btn_move.isChecked():
            self.btn_move.setChecked(False)
        self.S = S
        (self.plotter.clear_actors if hasattr(self.plotter, "clear_actors") else self.plotter.clear)()
        self.plotter.remove_actor("welcome")
        self.undo_stack.clear(); self.redo_stack.clear(); self._undo_ui()
        self.tabs.blockSignals(True)
        while self.tabs.count():
            w = self.tabs.widget(0); self.tabs.removeTab(0); w.deleteLater()
        self.panels = {"craniu": PartPanel(self, "craniu")}
        self.art = None
        self.md_stack, self.art_stack = QtWidgets.QStackedWidget(), QtWidgets.QStackedWidget()
        for st, what in ((self.md_stack, "Oglindirea mandibulei"), (self.art_stack, "Articularea")):
            st.addWidget(self._no_mandible_page(what))

        def scroll(w):  # panels are taller than small screens: make them scrollable
            sa = QtWidgets.QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(w)
            sa.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            return sa
        self.compl = CompletionPanel(self)
        self.segp = SegmentPanel(self)
        self.report = ReportPanel(self)
        tips = ("Markeri, plan de simetrie și oglindirea craniului", "Markeri, plan de simetrie și oglindirea mandibulei",
                "Poziția mandibulei: aliniere, închidere, ajustare", "Zonele care lipsesc pe ambele părți (model statistic)",
                "Oase pe suturi, leziuni, deteriorări: pensulă, lasou, linie + umplere",
                "Inventar, patologii, tafonomie și raportul antropologic")
        for i, (w, name) in enumerate(zip((self.panels["craniu"], self.md_stack, self.art_stack, self.compl, self.segp,
                                           self.report), self.STEPS)):
            self.tabs.addTab(scroll(w), name); self.tabs.setTabToolTip(i, f"{tips[i]}  (Alt+{i + 1})")
        self.tabs.blockSignals(False)
        if S.has_mandible:
            self._attach_mandible()
        self.stack.setCurrentIndex(1)
        self.refresh_all(); self._view((0, 1, 0), (0, 0, 1)); self.update_src_label(); self.update_steps()
        if self.report.res is not None:
            self.report.draw()
        self.log(f"Specimen deschis: {Path(S.parts['craniu'].source).name}"
                 + (f" + {Path(S.parts['mandibula'].source).name}" if S.has_mandible else " (fără mandibulă)")
                 + ". Cadru de lucru: RAS (x = dreapta, y = anterior, z = superior).")
        import os
        if os.environ.get("CRANIO_SELFTEST"):
            QtCore.QTimer.singleShot(500, self._selftest)
        elif os.environ.get("CRANIO_SELFTEST_VIEW"):
            QtCore.QTimer.singleShot(500, self._selftest_view)
        elif os.environ.get("CRANIO_SELFTEST_RAPORT"):
            QtCore.QTimer.singleShot(500, self._selftest_report)
        elif os.environ.get("CRANIO_SELFTEST_SEG"):
            QtCore.QTimer.singleShot(500, self._selftest_seg)
        elif os.environ.get("CRANIO_SELFTEST_CM"):
            QtCore.QTimer.singleShot(500, self._selftest_cm)

    def _selftest_cm(self):
        """Craniometry + lesion segments in the report: completed skull from results/06_complet, a painted lesion,
        suggested landmarks, measurements, export to a test folder; then quits."""
        import os
        from .meshio import load_mesh
        out = Path(os.environ["CRANIO_SELFTEST_CM"]); out.mkdir(parents=True, exist_ok=True)
        pe = QtWidgets.QApplication.processEvents
        f = Path(__file__).resolve().parents[1] / "results/06_complet/craniu_complet_cadru_aliniat.ply"
        m = load_mesh(f); m.transform(self.S.T_in); m.compute_vertex_normals()
        self.compl.result = m; self.compl.unc = np.zeros(len(m.vertices)); self.compl.stats = {}
        from . import provenance as pvn
        hyb, lab, idx = pvn.hybrid(self.S.parts["craniu"].mesh, m, return_index=True)
        self.compl.hybrid, self.compl.prov = hyb, lab
        self.compl.unc_hybrid = np.where(idx >= 0, self.compl.unc[np.maximum(idx, 0)], 0.0)
        print("HIBRID", len(hyb.triangles), np.bincount(lab, minlength=3).tolist(), pvn.summary(lab, hyb),
              pvn.deviation(self.S.parts["craniu"].mesh, m, 50000), flush=True)
        ss = self.segp.segset("craniu", create=True)
        sid = ss.add("leziune test", "leziune", None, None)
        c = ss.C[np.argmax(ss.C[:, 2])]; ss.labels[ss.brush(c, ss.N[np.argmax(ss.C[:, 2])], 6.0)] = sid
        did = ss.add("deteriorare test", "deteriorare", None, None)
        c2 = ss.C[np.argmin(ss.C[:, 1])]; ss.labels[ss.brush(c2, ss.N[np.argmin(ss.C[:, 1])], 8.0)] = did
        rp = self.report; self.tabs.setCurrentIndex(5); pe()
        if rp.res is None:
            print("FARA ANALIZA", flush=True)
        rp.fill()
        seg = [c for c in rp._all if c.get("source") == "segment"]
        print("SEGMENTE IN RAPORT", [(c["id"], c["kind"], c["bone"], c["side"], c["aspect"], c["area_mm2"], rp.status(c)) for c in seg], flush=True)
        rp.suggest_lm()
        lm = rp.state["landmarks"]
        print("LANDMARKURI", {k: v["status"] for k, v in lm.items()}, flush=True)
        # place nasion by hand on the surface: the midline point just below glabella
        surf = rp.measure_surface(); F = self.S.cranial_frame(); C = surf.V @ F[:3, :3].T + F[:3, 3]
        g = F[:3, :3] @ np.asarray(lm["g"]["pos"]) + F[:3, 3]
        cand = np.flatnonzero((np.abs(C[:, 0]) < 2) & (C[:, 2] < g[2] - 8) & (C[:, 2] > g[2] - 25) & (C[:, 1] > g[1] - 15))
        if len(cand):
            from .craniometry import keys
            rp.t_lm.selectRow(keys().index("n")); rp.place_landmark(surf.V[cand[np.argmax(C[cand, 1])]])
        print("MASURATORI", [(r["code"], r["value"], r.get("source")) for r in rp.meas if r["value"]], flush=True)
        print("INDICI", rp.lbl_idx.text(), flush=True)
        self._view((-1, 0.3, 0.2), (0, 0, 1)); pe(); self.plotter.screenshot(str(out / "gui_3d_craniometrie.png"))
        self.grab().save(str(out / "gui_fereastra_craniometrie.png"))
        rp.out = out / "raport_craniometrie"; rp.export(); pe()
        files = sorted(p.name for p in rp.out.glob("*.*"))
        print("EXPORT", files, flush=True)
        h = (rp.out / "raport.html").read_text(encoding="utf-8")
        print("HTML", "Craniometrie" in h, "leziune (segment)" in h, "Zone deteriorate" in h, flush=True)
        print((rp.out / "craniometrie_osteoware.csv").read_text(encoding="utf-8-sig")[:400], flush=True)
        self.compl.out_dir = out / "completare"; self.compl.save(); pe()
        print("SALVARE", sorted(p.name for p in self.compl.out_dir.glob("*.*")), flush=True)
        print("SELFTEST OK", flush=True); QtCore.QTimer.singleShot(300, QtWidgets.QApplication.quit)

    def _selftest_seg(self):
        """Segmentation: atlas start, brush, suture line + fill, lasso, undo, save + reload; then quits."""
        import os, tempfile
        out = Path(os.environ["CRANIO_SELFTEST_SEG"]); out.mkdir(parents=True, exist_ok=True)
        pe = QtWidgets.QApplication.processEvents
        sg = self.segp
        self.tabs.setCurrentIndex(4); pe()

        def disp(pw):
            ren = self.plotter.renderer; ren.SetWorldPoint(*pw, 1.0); ren.WorldToDisplay(); return ren.GetDisplayPoint()[:2]

        def area(name):
            ss = self.S.segments["craniu"]; sid = next(k for k, v in ss.segs.items() if v.name == name)
            return sid, ss.area_mm2(sid) / 100

        def done(ss):
            sg._auto_done_orig(ss); pe()
            print("AUTO", [(r["nume"], r["arie_cm2"]) for r in ss.table()], flush=True)
            self._view((-1, 0.2, 0.3), (0, 0, 1)); pe()
            self.plotter.screenshot(str(out / "gui_3d_segmente_auto.png")); self.grab().save(str(out / "gui_fereastra_segmente.png"))
            ss = self.S.segments["craniu"]
            sid, a0 = area("parietal stâng"); sg._select(sid)
            # brush: paint on the parietal from the screen
            c = ss.C[ss.labels == sid].mean(0)
            x, y = disp(ss.C[np.argmin(np.linalg.norm(ss.C - c, axis=1))])
            sg.rb["brush"].setChecked(True); sg.sp_r.setValue(6.0)
            nid = ss.add("leziune test", "leziune", "parietal", "st"); sg.fill_table(); sg._select(nid)
            sg.push = None
            self.push_undo("pensulă"); sg._drag = dict(sid=nid); sg._paint(int(x), int(y)); sg._drag = None
            print("PENSULA", round(ss.area_mm2(nid) / 100, 2), "cm²", flush=True)
            # suture line (loop around a visible point) + fill inside it, as a user would do
            f0, p0 = sg._pick(int(x), int(y)); n0 = ss.N[f0]
            u = np.cross(n0, [0, 0, 1.0]); u /= np.linalg.norm(u); v = np.cross(n0, u)
            sheet = np.flatnonzero(ss.N @ n0 > 0.5)
            sg.rb["line"].setChecked(True)
            for ang in np.linspace(0, 2 * np.pi, 9)[:-1]:
                q = p0 + 18 * (np.cos(ang) * u + np.sin(ang) * v)
                q = ss.C[sheet[np.argmin(np.linalg.norm(ss.C[sheet] - q, axis=1))]]
                xx, yy = disp(q); sg._add_point(int(xx), int(yy))
            sg.close_line(); pe()
            lid = ss.add("zonă test", "deteriorare", "parietal", "st"); sg.fill_table(); sg._select(lid)
            sg.rb["fill"].setChecked(True)
            keys = np.concatenate([ss.edge_keys(l) for l in sg.lines["craniu"]])
            fs = int(sheet[np.argmin(np.linalg.norm(ss.C[sheet] - (p0 + 11 * u), axis=1))])   # inside the loop, off the brush spot
            self.push_undo("umplere"); ids = ss.fill(fs, keys); ss.labels[ids] = lid; sg.recolor()
            print("UMPLERE", round(ss.area_mm2(lid) / 100, 1), "cm² (cercul de 18 mm: ~10 cm²)", flush=True)
            self.plotter.screenshot(str(out / "gui_3d_segmente_unelte.png"))
            # lasso around the screen centre
            sg.rb["lasso"].setChecked(True)
            w, h = self.plotter.renderer.GetSize()
            poly = [(w / 2 - 60, h / 2 - 60), (w / 2 + 60, h / 2 - 60), (w / 2 + 60, h / 2 + 60), (w / 2 - 60, h / 2 + 60)]
            kid = ss.add("lasou test", "altul"); sg.fill_table(); sg._select(kid)
            self.push_undo("lasou"); sg._apply_lasso(poly)
            print("LASOU", round(ss.area_mm2(kid) / 100, 1), "cm²", flush=True)
            self.undo(); ss2 = self.S.segments["craniu"]
            print("ANULARE lasou ->", round(ss2.area_mm2(kid) / 100, 1), "cm²", flush=True)
            tmp = Path(tempfile.mkdtemp(prefix="cranio_seg_")); self.S.save(tmp)
            from .segment import SegmentSet
            back = SegmentSet.load(tmp, "craniu", self.S.parts["craniu"].disp)
            print("SALVARE+REINCARCARE", len(back.segs), "segmente, etichete identice:", bool((back.labels == ss2.labels).all()), flush=True)
            sg.tool_off()
            rp = self.report; orig_an = rp._analysed

            def analysed(res):
                orig_an(res)
                print("INVENTAR", [(r["field"], r.get("pct_seg", r["pct"]), r["sursa"]) for r in rp.res["inventar"]][:8], flush=True)
                rp.out = out / "raport_segmente"; rp.export(); pe()
                print("EXPORT SEGMENTE", sorted(p.name for p in (rp.out / "imagini").glob("segmente_*.png")), flush=True)
                print("SELFTEST OK", flush=True); QtCore.QTimer.singleShot(300, QtWidgets.QApplication.quit)
            rp._analysed = analysed
            rp.out.mkdir(parents=True, exist_ok=True); rp.analyse()
        sg._auto_done_orig = sg._auto_done
        sg.auto_segment = sg.auto_segment
        orig = sg._auto_done
        sg._auto_done = done
        sg.auto_segment()

    def _selftest_start(self):
        """Empty start -> cranium only -> add the mandible -> save -> reopen the saved session; then quits."""
        import os, tempfile
        from .session import DEFAULT_CRANIUM, DEFAULT_MANDIBLE
        out = Path(os.environ["CRANIO_SELFTEST_START"]); out.mkdir(parents=True, exist_ok=True)
        pe = QtWidgets.QApplication.processEvents
        print("START", "specimen" if self.S else "gol", "pagina", self.stack.currentIndex(), "recente", len(self.recents()), flush=True)
        self.grab().save(str(out / "gui_fereastra_start.png"))
        tmp = Path(tempfile.mkdtemp(prefix="cranio_sesiune_"))
        orig = self._opened

        def opened1(r):
            orig(r); pe()
            print("CRANIU SINGUR", "mandibula" in self.S.parts, "tab2:", type(self.md_stack.currentWidget()).__name__, flush=True)
            self.tabs.setCurrentIndex(1); pe(); self.grab().save(str(out / "gui_fereastra_fara_mandibula.png"))
            self.do_import("mandibula", str(DEFAULT_MANDIBLE), "aliniat", on_done=added)

        def added():
            pe()
            print("MANDIBULA ADAUGATA", type(self.md_stack.currentWidget()).__name__, type(self.art_stack.currentWidget()).__name__,
                  "mutare activă:", self.btn_move.isEnabled(), flush=True)
            self.save_dir = tmp; self.S.save(tmp)
            from .session import Session as _S
            print("SURSE SALVATE", [Path(x).name if x else None for x in _S.sources_of(tmp)[:2]], flush=True)
            self.S = None; self._opened = opened2
            cr, md, fr = _S.sources_of(tmp)
            self.open_specimen(cr, md, fr, session_dir=tmp)

        def opened2(r):
            orig(r); pe()
            print("REDESCHIS", Path(self.S.parts["craniu"].source).name, self.S.has_mandible, "raport:", self.report.out.name, flush=True)
            self.grab().save(str(out / "gui_fereastra_redeschis.png"))
            print("SELFTEST OK", flush=True); QtCore.QTimer.singleShot(300, QtWidgets.QApplication.quit)
        self._opened = opened1
        self.open_specimen(str(DEFAULT_CRANIUM), None, "aliniat")

    def _escape(self):
        self.btn_move.setChecked(False)
        if hasattr(self, "segp"):
            self.segp.tool_off()

    def _no_mandible_page(self, what):
        w = QtWidgets.QWidget(); L = QtWidgets.QVBoxLayout(w)
        L.addWidget(HelpBox(f"{what} are nevoie de o mandibulă. Specimenul deschis nu are una."))
        b = primary(QtWidgets.QPushButton("📥 Importă mandibula…")); b.clicked.connect(lambda: self.import_part("mandibula"))
        L.addWidget(b); L.addStretch(1)
        return w

    def _attach_mandible(self):
        """The mandible steps (2, 3) become available."""
        if "mandibula" not in self.panels:
            self.panels["mandibula"] = PartPanel(self, "mandibula")
            self.md_stack.addWidget(self.panels["mandibula"]); self.md_stack.setCurrentWidget(self.panels["mandibula"])
            self.art = ArticulationPanel(self)
            self.art_stack.addWidget(self.art); self.art_stack.setCurrentWidget(self.art)
        self.btn_move.setEnabled(True)
        if hasattr(self, "segp"):
            self.segp.refresh_parts()

    def _selftest_report(self):
        """Scripted test: undo/redo, tab 5 (analysis, maps, candidate review, export to a test folder), dark theme."""
        import os
        out = Path(os.environ["CRANIO_SELFTEST_RAPORT"]); out.mkdir(parents=True, exist_ok=True)
        pe = QtWidgets.QApplication.processEvents
        sess = Path(__file__).resolve().parents[1] / "results/04_oglindire_markeri"
        if sess.exists():
            self.log("autotest: sesiune " + ", ".join(self.S.load_saved(sess))); self.refresh_all()
        n0 = len(self.compl.excl); self.compl.add_excl([0.0, 0.0, 0.0])
        ok1 = len(self.compl.excl) == n0 + 1; self.undo(); ok2 = len(self.compl.excl) == n0
        self.redo(); ok3 = len(self.compl.excl) == n0 + 1; self.undo()
        T0 = self.S.T_mand.copy(); self.push_undo("test"); self.S.nudge(ap_mm=2.0); moved = not np.allclose(T0, self.S.T_mand)
        self.undo(); ok4 = moved and np.allclose(T0, self.S.T_mand)
        print("UNDO", ok1, ok2, ok3, ok4, flush=True)
        self.tabs.setCurrentIndex(5); pe()
        rp = self.report

        def after():
            rp.get_maps(); rp.out = out / "raport"
            rp.cmb_map.setCurrentIndex(2); rp.t_c.selectRow(0); rp.cmb_st.setCurrentIndex(rp.cmb_st.findData("confirmat")); pe()
            self.plotter.screenshot(str(out / "gui_3d_raport_candidat.png"))
            self._view((0, 0, 1), (0, 1, 0)); pe(); self.plotter.screenshot(str(out / "gui_3d_raport_abateri.png"))
            self.grab().save(str(out / "gui_fereastra_raport.png"))
            for k, nm in ((1, "oase"), (4, "margini"), (5, "grosime")):
                rp.cmb_map.setCurrentIndex(k); self._view((-1, 0.25, 0.25), (0, 0, 1)); pe()
                self.plotter.screenshot(str(out / f"gui_3d_raport_{nm}.png"))
            rp.export(); pe()
            print("EXPORT", sorted(p.name for p in (out / "raport").glob("*.*")), flush=True)
            self.toggle_theme(); pe(); self.grab().save(str(out / "gui_fereastra_tema_intunecata.png")); self.toggle_theme()
            print("PASI", self.step_done(), flush=True)
            print("SELFTEST OK", flush=True); QtCore.QTimer.singleShot(300, QtWidgets.QApplication.quit)
        if rp.res is None:
            orig = rp._analysed

            def done(res):
                orig(res); after()
            rp._analysed = done; rp.analyse()
        else:
            after()

    def _selftest_view(self):
        """Scripted test of import, opacity buttons and mouse moves (simulated drags), then quits."""
        import os
        out = Path(os.environ["CRANIO_SELFTEST_VIEW"]); out.mkdir(parents=True, exist_ok=True)
        d = Path(__file__).resolve().parents[1] / "results/06_complet"
        pe = QtWidgets.QApplication.processEvents

        def drag(tgt, dx):
            self.cmb_mv_tgt.setCurrentIndex(0 if tgt == "mandibula" else 1); self.cmb_mv_ax.setCurrentIndex(0)
            P = self.S.parts[tgt]
            c = apply_T(self.T(tgt), np.asarray(P.disp.get_center())[None])[0]
            ren, it = self.plotter.renderer, self.plotter.iren.interactor
            ren.SetWorldPoint(*c, 1.0); ren.WorldToDisplay(); x, y, _ = ren.GetDisplayPoint()
            T0 = self.S.T_mand.copy()
            it.SetEventPosition(int(x), int(y)); self._mv_press()
            for k in range(1, 11):
                it.SetEventPosition(int(x + k * dx / 10), int(y + k)); self._mv_drag(); pe()
            txt = self.lbl_mv.text(); self._mv_release(); pe()
            shift = self.S.cranial_frame()[:3, :3] @ (self.S.T_mand[:3, 3] - T0[:3, 3])
            print("MUTARE", tgt, "|", txt, "| mandibula fata de craniu (dr, ant, sus):", np.round(shift, 2).tolist(), flush=True)

        def after():
            self.btn_tr["craniu"].setChecked(True); pe()
            self._view((1, 0.35, -0.1), (0, 0, 1)); pe()
            self.plotter.screenshot(str(out / "gui_3d_import_craniu_transparent.png"))
            self.grab().save(str(out / "gui_fereastra_import.png"))
            self._view((0, 1, 0), (0, 0, 1)); pe()
            self.btn_move.setChecked(True)
            drag("mandibula", 120); pe()
            self.plotter.screenshot(str(out / "gui_3d_mutare_mandibula.png"))
            drag("craniu", -120); pe()
            self.plotter.screenshot(str(out / "gui_3d_mutare_craniu.png"))
            self.grab().save(str(out / "gui_fereastra_mutare.png"))
            self.btn_move.setChecked(False)
            print("SURSE", self.lbl_src.text(), flush=True)
            print("SELFTEST OK", flush=True); QtCore.QTimer.singleShot(300, QtWidgets.QApplication.quit)
        self.do_import("craniu", str(d / "craniu_complet_cadru_aliniat.ply"),
                       on_done=lambda: self.do_import("mandibula", str(d / "mandibula_cadru_aliniat.ply"), on_done=after))

    def _selftest(self):
        """Scripted smoke test: exercises the main actions and saves window captures, then quits."""
        import os
        out = Path(os.environ["CRANIO_SELFTEST"]); out.mkdir(parents=True, exist_ok=True)
        pc = self.panels["craniu"]
        self.tabs.setCurrentIndex(0); pc.suggest(); pc.table.selectRow(0); pc.fit()
        pc.cb_show_mirror.setChecked(True)
        pr = self.S.parts["craniu"].markers.get("pr")
        if pr is not None and pr.pos is not None:
            pc.add_excl(np.asarray(pr.pos) + np.array([12.0, -5.0, 0.0]))
        self._view((0, 1, -0.3), (0, 0, 1)); QtWidgets.QApplication.processEvents()
        self.plotter.screenshot(str(out / "gui_3d_craniu.png")); self.grab().save(str(out / "gui_fereastra_craniu.png"))
        pm = self.panels["mandibula"]
        self.tabs.setCurrentIndex(1); pm.suggest(); pm.table.selectRow(1); pm.fit(); pm.cb_show_mirror.setChecked(True)
        self._view((0, 1, 0.6), (0, 0, 1)); QtWidgets.QApplication.processEvents()
        self.plotter.screenshot(str(out / "gui_3d_mandibula.png")); self.grab().save(str(out / "gui_fereastra_mandibula.png"))
        self.tabs.setCurrentIndex(2); QtWidgets.QApplication.processEvents()
        self.grab().save(str(out / "gui_fereastra_articulare.png"))
        if os.environ.get("CRANIO_SELFTEST_COMPL"):
            pm.cb_show_mirror.setChecked(False); pc.cb_show_mirror.setChecked(False)
            self.tabs.setCurrentIndex(3); self.compl.load_rank(); self.compl.table.selectRow(1)
            QtWidgets.QApplication.processEvents(); self._view((-1, 0.3, 0), (0, 0, 1))
            self.plotter.screenshot(str(out / "gui_3d_completare_previzualizare.png"))
            self.grab().save(str(out / "gui_fereastra_completare.png"))
            orig = self.compl._done

            def done2(res):
                orig(res); QtWidgets.QApplication.processEvents(); self._view((-1, 0.3, 0), (0, 0, 1))
                self.plotter.screenshot(str(out / "gui_3d_completare_rezultat.png"))
                self.compl.cb_unc.setChecked(True); QtWidgets.QApplication.processEvents()
                self.plotter.screenshot(str(out / "gui_3d_completare_incertitudine.png"))
                self.grab().save(str(out / "gui_fereastra_completare_rezultat.png"))
                self.compl.cb_unc.setChecked(False); self.compl.cb_prev.setChecked(False)
                orig_conf, step = self.compl._conf_done, {"n": 0}

                def conf2(res2):
                    orig_conf(res2); QtWidgets.QApplication.processEvents()
                    step["n"] += 1
                    tag = "conflicte" if step["n"] == 1 else "conflicte_dupa_ruliu"
                    for nm, vec in (("stanga", (-1, 0.15, -0.35)), ("dreapta", (1, 0.15, -0.35))):
                        self._view(vec, (0, 0, 1)); self.plotter.camera.zoom(1.8)
                        self.plotter.screenshot(str(out / f"gui_3d_{tag}_{nm}.png"))
                    self.grab().save(str(out / f"gui_fereastra_{tag}.png"))
                    print("ZONE", tag, json.dumps({z: round(r["penetrare_max_mm"], 2) for z, r in res2[1]["zones"].items()},
                                                  ensure_ascii=False), flush=True)
                    if step["n"] == 1:
                        self.compl.sp_m["roll"].setValue(1.5); self.compl.nudge_mandible()
                    else:
                        print("SELFTEST OK", flush=True); QtCore.QTimer.singleShot(300, QtWidgets.QApplication.quit)
                self.compl._conf_done = conf2
                self.compl.cb_conf.setChecked(True)
            self.compl._done = done2
            sess = Path(__file__).resolve().parents[1] / "results/04_oglindire_markeri"
            if sess.exists():
                self.log("autotest: sesiune " + ", ".join(self.S.load_saved(sess))); self.refresh_all()
            dlg = ReferenceDialog(self.compl); dlg.show(); QtWidgets.QApplication.processEvents()
            dlg.table.selectRow(0); QtWidgets.QApplication.processEvents()
            dlg.grab().save(str(out / "gui_fereastra_referinta.png"))
            print("REFERINTE", dlg.table.rowCount(), "afișate; selectat", dlg.selected(), flush=True)
            dlg.close(); self.compl._prev = None; self.compl.cb_prev.setChecked(False)
            self.compl.run()
            return
        self.log("autotest gata"); print("SELFTEST OK", flush=True)
        QtCore.QTimer.singleShot(300, QtWidgets.QApplication.quit)

    def _view(self, vec, up):
        self.plotter.view_vector(vec, up); self.plotter.reset_camera(); self.plotter.render()

    def current_part(self):
        i = self.tabs.currentIndex()
        return ("craniu", "mandibula", None, None, None, None)[i] if i >= 0 else None

    def T(self, part):
        return self.S.T_mand if part == "mandibula" else np.eye(4)

    # ---------------- picking
    def _right_click(self, obj, ev):
        if self.S is None:
            return
        if hasattr(self, "report") and self.tabs.currentIndex() == 5 and self.report.cb_place.isChecked():
            x, y = self.plotter.iren.interactor.GetEventPosition()
            picker = vtk.vtkCellPicker(); picker.SetTolerance(0.0005); picker.PickFromListOn()
            for nm in ("compl_res", "craniu_surf", "craniu_res", "rap_map"):
                a = self.plotter.actors.get(nm)
                if a is not None and a.GetVisibility():
                    picker.AddPickList(a)
            if picker.Pick(x, y, 0, self.plotter.renderer):
                self.report.place_landmark(np.array(picker.GetPickPosition()))
            return
        if self.tabs.currentIndex() == 3:                      # completion tab: exclusion zones
            if not self.compl.rb_excl.isChecked():
                return
            x, y = self.plotter.iren.interactor.GetEventPosition()
            picker = vtk.vtkCellPicker(); picker.SetTolerance(0.0005)
            if picker.Pick(x, y, 0, self.plotter.renderer):
                self.compl.add_excl(np.array(picker.GetPickPosition()))
            return
        part = self.current_part()
        if part is None or part not in self.panels:
            return
        pan = self.panels[part]
        if pan.rb_nav.isChecked():
            return
        x, y = self.plotter.iren.interactor.GetEventPosition()
        picker = vtk.vtkCellPicker(); picker.SetTolerance(0.0005); picker.PickFromListOn()
        for nm in (f"{part}_surf", f"{part}_res"):
            a = self.plotter.actors.get(nm)
            if a is not None and a.GetVisibility():
                picker.AddPickList(a)
        if not picker.Pick(x, y, 0, self.plotter.renderer):
            return
        world = np.array(picker.GetPickPosition())
        local = apply_T(np.linalg.inv(self.T(part)), world[None])[0]
        if pan.rb_place.isChecked():
            pan.place(local)
        elif pan.rb_excl.isChecked():
            pan.add_excl(local)

    # ---------------- importing other meshes
    def update_src_label(self):
        if self.S is None:
            return
        def nm(p):
            src = self.S.parts[p].source if p in self.S.parts else None
            return Path(src).name if src else "—"
        self.lbl_src.setText(f"Fișiere: craniu = <b>{nm('craniu')}</b> · mandibulă = <b>{nm('mandibula')}</b>"
                             + (f" · sesiune: <b>{self.save_dir.name}</b>" if self.save_dir else ""))

    def ask_frame(self, fn, same_ok=True):
        opts = dict(StartPage.FRAME_TXT)
        if self.S is not None and same_ok:
            opts = {"sesiune": "aceleași coordonate ca specimenul deschis (același scanner / export)", **opts}
        it, ok = QtWidgets.QInputDialog.getItem(self, "Orientarea fișierului", f"Cum e orientat {Path(fn).name}?",
                                                list(opts.values()), 0, False)
        return list(opts)[list(opts.values()).index(it)] if ok else None

    def import_part(self, part):
        if self.S is None and part == "mandibula":
            self.show_start(); self.log("Deschide întâi un craniu (mandibula se poate alege în același formular)."); return
        what = "craniul" if part == "craniu" else "mandibula"
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, f"Importă {what}", str(self.last_dir()),
                                                      "Mesh-uri (*.ply *.obj *.stl *.off);;Toate fișierele (*)")
        if not fn:
            return
        if part == "craniu":
            new = True
            if self.S is not None:
                q = QtWidgets.QMessageBox(self); q.setWindowTitle("Craniu")
                q.setText(f"Ce este {Path(fn).name}?")
                b_new = q.addButton("Un specimen nou", QtWidgets.QMessageBox.AcceptRole)
                b_same = q.addButton("O versiune a craniului deschis (ex. completat)", QtWidgets.QMessageBox.ActionRole)
                q.addButton("Renunță", QtWidgets.QMessageBox.RejectRole)
                q.exec()
                if q.clickedButton() not in (b_new, b_same):
                    return
                new = q.clickedButton() is b_new
            fr = self.ask_frame(fn, same_ok=not new)
            if fr is None:
                return
            if new:
                return self.open_specimen(fn, None, fr)
            return self.do_import(part, fn, fr)
        fr = self.ask_frame(fn)
        if fr is not None:
            self.do_import(part, fn, fr)

    def do_import(self, part, fn, frame="sesiune", on_done=None):
        if self.btn_move.isChecked():
            self.btn_move.setChecked(False)

        def done(info):
            self.undo_stack.clear(); self.redo_stack.clear(); self._undo_ui()
            if part == "mandibula":
                self._attach_mandible()
            pan = self.panels[part]; pan.lbl_res.setText("")
            pan.cb_show_result.setChecked(False)
            if part == "craniu":
                self.compl.reset_result()
            else:
                self.art.lbl.setText(""); self.compl.conflicts_if_shown()
            self.segp.refresh_parts()
            self.refresh_all(); self.update_src_label()
            self.log(f"Importat {part}: {Path(fn).name} ({info['triunghiuri']:,} triunghiuri"
                     f"{', cu culori' if info['culori'] else ''}). Markerii, planul și zonele de excludere au fost păstrați"
                     + (". Mandibula e afișată exact unde o pune fișierul." if part == "mandibula" else "."))
            if on_done:
                on_done()
        self.run_async(lambda: self.S.import_part(part, fn, frame), done, f"import {part} din {Path(fn).name}…")

    # ---------------- opacity
    def bone_opacity(self, part):
        return 1.0 - self.sl_op.value() / 100.0 if self.btn_tr[part].isChecked() else 1.0

    def apply_opacity(self, render=True):
        """Opacity of the bone surfaces: applied to the existing actors, no rebuilding."""
        acts = self.plotter.actors
        groups = {"craniu": ("craniu_surf", "craniu_res", "compl_res"), "mandibula": ("mandibula_surf", "mandibula_res", "compl_conf")}
        see_through = hasattr(self, "compl") and self.compl.cb_conf.isChecked() and self.compl.conf is not None
        for part, names in groups.items():
            for n in names:
                a = acts.get(n)
                if a is None:
                    continue
                op = self.bone_opacity(part)
                if n == "compl_res" and see_through:          # conflicts lie inside the cranium
                    op = min(op, 0.35)
                a.GetProperty().SetOpacity(op)
        if render:
            self.plotter.render()

    # ---------------- moving a bone with the mouse
    def _move_mode(self, on):
        it = self.plotter.iren.interactor
        if on:
            if self.S is None:
                self.btn_move.setChecked(False); return
            self._style0 = it.GetInteractorStyle()
            it.SetInteractorStyle(vtk.vtkInteractorStyleUser())          # no camera rotation while moving
            self._mv_obs = [it.AddObserver(ev, fn, 10.0) for ev, fn in (
                ("LeftButtonPressEvent", self._mv_press), ("MouseMoveEvent", self._mv_drag),
                ("LeftButtonReleaseEvent", self._mv_release),
                ("MouseWheelForwardEvent", lambda *_: self._zoom(1.1)), ("MouseWheelBackwardEvent", lambda *_: self._zoom(1 / 1.1)))]
            self.lbl_mv.setText("clic-stânga + trage pe ecran")
        else:
            for o in self._mv_obs:
                it.RemoveObserver(o)
            self._mv_obs = []; self._mv = None
            if getattr(self, "_style0", None) is not None:
                it.SetInteractorStyle(self._style0)
            self.lbl_mv.setText("")

    def _zoom(self, f):
        self.plotter.camera.zoom(f); self.plotter.render()

    def _mv_axis(self):
        R = self.S.cranial_frame()[:3, :3]              # rows: cranial right / anterior / superior, in RAS
        i = self.cmb_mv_ax.currentIndex()
        return R[i].copy() if i < 3 else None

    def _unproject(self, x, y, z):
        ren = self.plotter.renderer
        ren.SetDisplayPoint(float(x), float(y), z); ren.DisplayToWorld()
        w = np.array(ren.GetWorldPoint())
        return w[:3] / w[3]

    def _mv_press(self, *_):
        it, ren, acts = self.plotter.iren.interactor, self.plotter.renderer, self.plotter.actors
        x, y = it.GetEventPosition()
        tgt = "mandibula" if self.cmb_mv_tgt.currentIndex() == 0 else "craniu"
        mine = [n for n in acts if n.startswith(tgt + "_") or n == ("compl_conf" if tgt == "mandibula" else "compl_res")]
        picker = vtk.vtkCellPicker(); picker.SetTolerance(0.0005); picker.PickFromListOn()
        for n in mine:
            if isinstance(acts[n], vtk.vtkActor) and acts[n].GetVisibility():
                picker.AddPickList(acts[n])
        if picker.Pick(x, y, 0, ren):
            anchor = np.array(picker.GetPickPosition())
        else:
            P = self.S.parts[tgt]
            anchor = apply_T(self.T(tgt), np.asarray(P.disp.get_center())[None])[0]
        ren.SetWorldPoint(*anchor, 1.0); ren.WorldToDisplay()
        moving = {}                                     # mandible actors and their pose at press time
        for n, a in acts.items():
            if (n.startswith("mandibula_") or n == "compl_conf") and hasattr(a, "SetUserMatrix"):
                um = a.GetUserMatrix()
                moving[n] = np.eye(4) if um is None else np.array([[um.GetElement(i, j) for j in range(4)] for i in range(4)])
        self._mv = dict(tgt=tgt, z=ren.GetDisplayPoint()[2], last=(x, y), total=np.zeros(3), axis=self._mv_axis(),
                        T0=self.S.T_mand.copy(), M0=moving)

    def _mv_drag(self, *_):
        m = self._mv
        if m is None:
            return
        it, ren = self.plotter.iren.interactor, self.plotter.renderer
        x, y = it.GetEventPosition()
        d = self._unproject(x, y, m["z"]) - self._unproject(*m["last"], m["z"])
        m["last"] = (x, y)
        if m["axis"] is not None:
            d = (d @ m["axis"]) * m["axis"]
        if m["tgt"] == "craniu":
            # the cranium stays the reference frame (your aligned frame): moving it = moving the mandible the
            # other way and the camera with it, so on screen only the cranium moves
            cam = ren.GetActiveCamera()
            cam.SetPosition(*(np.array(cam.GetPosition()) - d)); cam.SetFocalPoint(*(np.array(cam.GetFocalPoint()) - d))
            ren.ResetCameraClippingRange()
            d = -d
        m["total"] += d
        Td = np.eye(4); Td[:3, 3] = m["total"]
        for n, M0 in m["M0"].items():
            a = self.plotter.actors.get(n)
            if a is not None:
                M = Td @ M0; vm = vtk.vtkMatrix4x4()
                for i in range(4):
                    for j in range(4):
                        vm.SetElement(i, j, float(M[i, j]))
                a.SetUserMatrix(vm)
        c = self.S.cranial_frame()[:3, :3] @ (m["total"] if m["tgt"] == "mandibula" else -m["total"])
        what = "mandibula" if m["tgt"] == "mandibula" else "craniul"
        self.lbl_mv.setText(f"{what}: {c[0]:+.1f} mm dreapta, {c[1]:+.1f} mm anterior, {c[2]:+.1f} mm sus")
        self.plotter.render()

    def _mv_release(self, *_):
        m, self._mv = self._mv, None
        if m is None or np.linalg.norm(m["total"]) < 1e-6:
            return
        Td = np.eye(4); Td[:3, 3] = m["total"]
        self.push_undo("mutare cu mouse-ul")
        self.S.T_mand = Td @ m["T0"]
        self.refresh_part("mandibula")
        self.log(f"mutare cu mouse-ul – {self.lbl_mv.text()} (poziția mandibulei față de craniu a fost actualizată)")
        self.compl.conflicts_if_shown()

    # ---------------- drawing
    def refresh_all(self):
        if self.S is None:
            return
        for p in self.S.parts:
            self.refresh_part(p, render=False)
        self.refresh_markers()

    def refresh_part(self, part, render=True):
        S, P = self.S, self.S.parts[part]
        pan = self.panels[part]
        T = self.T(part)
        visible = (self.cb_cr if part == "craniu" else self.cb_md).isChecked()
        # blind round open (any part): no plane, mirror or mirrored result – they show where the old plane is
        blind = any(p.markers.in_round for p in S.parts.values())
        show_res = P.result is not None and pan.cb_show_result.isChecked() and not blind
        names = [f"{part}_{k}" for k in ("surf", "res", "mirror", "plane", "excl")]
        for n in names:
            self.plotter.remove_actor(n, render=False)
        if visible:
            if hasattr(self, "segp") and self.segp.showing(part):
                a = self.plotter.add_mesh(self.segp.actor_mesh(part), scalars="rgb", rgb=True, preference="cell",
                                          name=f"{part}_surf", smooth_shading=False)
            elif show_res:
                if not hasattr(P, "_res_disp") or P._res_src is not P.result:
                    d = P.result.simplify_quadric_decimation(700000) if len(P.result.triangles) > 700000 else P.result
                    P._res_disp, P._res_src = to_pv(d), P.result
                a = self.plotter.add_mesh(P._res_disp, scalars="rgb", rgb=True, name=f"{part}_res", smooth_shading=True)
            else:
                if not hasattr(P, "_disp_pv"):
                    P._disp_pv = to_pv(P.disp)
                if "rgb" in P._disp_pv.point_data:            # imported mesh with its own colours (e.g. provenance)
                    a = self.plotter.add_mesh(P._disp_pv, scalars="rgb", rgb=True, name=f"{part}_surf", smooth_shading=True)
                else:
                    a = self.plotter.add_mesh(P._disp_pv, color=COL["bone"] if part == "craniu" else COL["mand"],
                                              name=f"{part}_surf", smooth_shading=True)
            a.user_matrix = T
            if pan.cb_show_mirror.isChecked() and not blind:
                a = self.plotter.add_mesh(to_pv(S.mirror_preview(part)), color=COL["mirror"], opacity=0.45,
                                          name=f"{part}_mirror", pickable=False, smooth_shading=True)
                a.user_matrix = T
            if pan.cb_show_plane.isChecked() and not blind:
                pl = plane_transform(P.plane, T)
                c = apply_T(T, np.asarray(P.disp.get_center())[None])[0]
                c = c - (c @ pl.n - pl.d) * pl.n
                size = 230 if part == "craniu" else 150
                self.plotter.add_mesh(pv.Plane(center=c, direction=pl.n, i_size=size, j_size=size),
                                      color=COL["plane_c"] if part == "craniu" else COL["plane_m"], opacity=0.18,
                                      name=f"{part}_plane", pickable=False)
            if P.exclude:
                sph = pv.MultiBlock([pv.Sphere(radius=r, center=c) for c, r in P.exclude]).combine()
                a = self.plotter.add_mesh(sph, color=COL["excl"], opacity=0.3, name=f"{part}_excl", pickable=False)
                a.user_matrix = T
        self.apply_opacity(render=False)
        self.refresh_markers(render=render)

    def refresh_markers(self, render=True):
        if self.S is None:
            return
        cur = self.current_part()
        for part in self.S.parts:
            for n in (f"{part}_mk", f"{part}_mksel", f"{part}_mklbl"):
                self.plotter.remove_actor(n, render=False)
            visible = (self.cb_cr if part == "craniu" else self.cb_md).isChecked()
            mset = self.S.parts[part].markers
            if mset.in_round:                     # blind round: earlier placements stay hidden
                ms = [dc_replace(mset.get(k), pos=p) for k, p in mset.pending.items()]
            else:
                ms = mset.placed(active_only=False)
            if not visible or not ms:
                continue
            T = self.T(part)
            pts = apply_T(T, np.array([m.pos for m in ms], float))
            col = np.array([COL["off"] if not m.active else COL[m.side or "median"] for m in ms])
            pd = pv.PolyData(pts); pd.point_data["rgb"] = (col * 255).astype(np.uint8)
            self.plotter.add_points(pd, scalars="rgb", rgb=True, render_points_as_spheres=True,
                                    point_size=16 if part == cur else 10, name=f"{part}_mk", pickable=False)
            if self.cb_lbl.isChecked() and part == cur:
                self.plotter.add_point_labels(pts, [m.key for m in ms], font_size=11, point_size=1, shape_opacity=0.35,
                                              name=f"{part}_mklbl", always_visible=True, pickable=False)
            if part == cur:
                r = self.panels[part].selected()
                if r is not None:
                    m = mset.markers[r]
                    pos = mset.pending.get(m.key) if mset.in_round else m.pos
                    if pos is not None:
                        p = apply_T(T, np.asarray(pos, float)[None])
                        self.plotter.add_points(p, color=COL["sel"], point_size=26, render_points_as_spheres=True,
                                                name=f"{part}_mksel", pickable=False, opacity=0.6)
        if render:
            self.plotter.render()

    def load_session(self):
        from .session import Session as _S
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder cu sesiune salvată",
                                                       str(self.save_dir or Path(__file__).resolve().parents[1] / "results"))
        if not d:
            return
        cr, md, frame = _S.sources_of(d)
        same = self.S is not None and cr and Path(cr).resolve() == Path(self.S.parts["craniu"].source).resolve()
        if not same:
            if not cr or not Path(cr).exists():
                why = (f"Craniul din sesiune nu mai există la calea salvată:<br>{cr}<br>(proiectul a fost mutat?)"
                       if cr else "Sesiunea nu spune din ce fișiere a fost făcută (lipsește sesiune.json).")
                QtWidgets.QMessageBox.warning(self, "Sesiune", why + "<br>Deschide întâi craniul, apoi sesiunea.")
                return
            return self.open_specimen(cr, md if md and Path(md).exists() else None, frame, session_dir=d)
        self.save_dir = Path(d)
        self.run_async(lambda: self.S.load_saved(d), self._after_session_load, f"încărcare sesiune din {d}…")

    def _after_session_load(self, items):
        if True:
            for pan in self.panels.values():
                pan.populate(); pan._fill_excl()
                st = pan.P.mirror_stats
                if st:
                    pan.lbl_res.setText(f"original {st.get('original_cm3', 0):.1f} cm³, adăugat {st.get('added_cm3', 0):.1f} cm³")
                rep = pan.P.plane_report
                if rep:
                    pan.lbl_plane.setText("<br>".join(plane_report_lines(rep)))
            self.refresh_all(); self.update_src_label(); self.update_steps()
            self.log("Încărcat: " + (", ".join(items) or "nimic"))

    def save_all(self):
        if self.S is None:
            return
        if self.save_dir is None:
            d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folderul sesiunii (se salvează aici de acum)",
                                                           str(Path(__file__).resolve().parents[1] / "results/03_gui"))
            if not d:
                return
            self.save_dir = Path(d); self.update_src_label()
        open_rounds = [p for p, P in self.S.parts.items() if P.markers.in_round]
        if open_rounds:
            self.log(f"Atenție: rundă de plasare deschisă ({', '.join(open_rounds)}); pozițiile din runda curentă "
                     f"nu se salvează până nu închizi runda.")
        out = self.S.save(self.save_dir)
        self.log(f"Salvat în {out}: markeri (JSON + .fcsv pentru 3D Slicer), planuri, zone de excludere, "
                 f"craniu/mandibulă/combinat în cadrul aliniat, poza mandibulei.")


def main():
    from .i18n import install_qt
    pv.global_theme.allow_empty_mesh = True
    app = QtWidgets.QApplication(sys.argv)
    app.setWindowIcon(app_icon())
    install_qt()                                  # English: every text shown by Qt goes through the catalog
    w = MainWindow(); w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
