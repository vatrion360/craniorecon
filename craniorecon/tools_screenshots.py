"""Screenshots for the documentation, made on the MUG500+ demo cranium (examples/).

    python -m craniorecon.tools_screenshots --out docs/screenshots [--lang en]

Opens the demo specimen (automatic alignment), completes it with the statistical shape model, segments the bones,
runs the anthropological analysis and the craniometry, and saves window captures at each step. Then quits.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/screenshots")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--specimen", default=str(ROOT / "examples/demo_cranium_MUG500_A0277.ply"))
    a = ap.parse_args()
    os.environ["CRANIO_LANG"] = a.lang
    import numpy as np
    import pyvista as pv
    from PySide6 import QtCore, QtWidgets
    from . import gui
    from .i18n import install_qt
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pv.global_theme.allow_empty_mesh = True
    app = QtWidgets.QApplication(sys.argv)
    app.setWindowIcon(gui.app_icon())
    install_qt()
    # recent files: only the demo while capturing (the user's own paths must never appear); restored at the end
    st = QtCore.QSettings("craniorecon", "gui")
    saved = (st.value("recente", ""), st.value("recente_initializate"))
    spec = os.path.relpath(a.specimen) if Path(a.specimen).is_relative_to(Path.cwd()) else a.specimen
    st.setValue("recente", json.dumps([dict(cr=spec, md=None, frame="auto")])); st.setValue("recente_initializate", True)
    app.aboutToQuit.connect(lambda: (st.setValue("recente", saved[0]), st.setValue("recente_initializate", saved[1] or True)))
    w = gui.MainWindow(); w.resize(1600, 960); w.show()
    pe = QtWidgets.QApplication.processEvents
    shot = lambda name: (pe(), w.grab().save(str(out / f"{name}.png")), print("captură", name, flush=True))

    def step_start():
        w.start.ed_cr.setText(spec); w.start.cmb_frame.setCurrentIndex(0)
        shot("01_start")
        orig = w._opened

        def opened(r):
            orig(r); w._view((0.35, 1, 0.25), (0, 0, 1)); shot("02_specimen_opened")
            QtCore.QTimer.singleShot(200, step_complete)
        w._opened = opened
        w.start.open_new()

    def step_complete():
        c = w.compl
        w.tabs.setCurrentIndex(3); c.cmb_mode.setCurrentIndex(0); c.cb_full.setChecked(True)
        od = c._done

        def done(res):
            od(res); w._view((0.6, 1, 0.3), (0, 0, 1)); shot("03_completion")
            c.cb_unc.setChecked(True); shot("04_uncertainty"); c.cb_unc.setChecked(False)
            QtCore.QTimer.singleShot(200, step_segments)
        c._done = done
        c.run()

    def step_segments():
        sg = w.segp
        w.tabs.setCurrentIndex(4); w.compl.cb_show.setChecked(False); w.cb_cr.setChecked(True)

        def done(ss):
            sg._auto_done_orig(ss); w._view((-1, 0.3, 0.25), (0, 0, 1)); shot("05_segments")
            sg.cb_show.setChecked(False); w.compl.cb_show.setChecked(True)
            QtCore.QTimer.singleShot(200, step_report)
        sg._auto_done_orig = sg._auto_done
        sg._auto_done = done
        sg.auto_segment()

    def step_report():
        rp = w.report
        w.tabs.setCurrentIndex(5)
        orig = rp._analysed

        def analysed(res):
            orig(res); rp.cb_marks.setChecked(False); w.compl.cb_show.setChecked(False)
            rp.cmb_map.setCurrentIndex(1); w.cb_cr.setChecked(False)
            w._view((-1, 0.25, 0.4), (0, 0, 1)); shot("06_report_bones")
            rp.cmb_map.setCurrentIndex(0); w.compl.cb_show.setChecked(True); rp.suggest_lm(); rp.draw_lm()
            w._view((0.2, 1, 0.3), (0, 0, 1)); shot("07_report_craniometry")
            w.toggle_theme(); shot("08_dark_theme"); w.toggle_theme()
            print("GATA", flush=True); QtCore.QTimer.singleShot(300, app.quit)
        rp._analysed = analysed
        rp.analyse()

    QtCore.QTimer.singleShot(300, step_start)
    app.exec()


if __name__ == "__main__":
    main()
