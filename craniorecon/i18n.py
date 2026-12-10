"""Interface language (Romanian / English).

The program is written in Romanian; English comes from a catalog (craniorecon/locale/en.json) applied where text
leaves the program: Qt widgets (labels, buttons, tooltips, tables, combo boxes, dialogs), the log and the status bar,
the HTML/PDF report and the CSV comments. Strings with values inside (e.g. "adăugat 12.3 cm³") are matched against
templates ("adăugat {} cm³" -> "added {} cm³"); the values are translated too when they are known words.

Language: CRANIO_LANG=ro|en, else the GUI setting (QSettings craniorecon/gui "limba"), default ro.
CRANIO_I18N_MISSES=<file> collects untranslated Romanian text (to complete the catalog).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

_LANG = os.environ.get("CRANIO_LANG", "").lower() or None
_CAT = None
_TAG = re.compile(r"(<[^>]*>|&nbsp;|&lt;|&gt;|&amp;|\n|\s*[·•|]\s*)")
_RO = re.compile(r"[ăâîșțşţĂÂÎȘȚŞŢ]|\b(și|sau|din|pentru|este|nu|craniu|mandibul|osul?|lipsă|gata|eroare|segment|pasul|"
                 r"încarcă|salvează|arată|alege|verifică)\b", re.I)
LANGS = {"ro": "Română", "en": "English"}


def get_lang() -> str:
    global _LANG
    if _LANG is None:
        try:
            from PySide6 import QtCore
            _LANG = str(QtCore.QSettings("craniorecon", "gui").value("limba", "ro") or "ro")
        except Exception:
            _LANG = "ro"
    return _LANG if _LANG in LANGS else "ro"


def set_lang(lang: str):
    global _LANG
    _LANG = lang if lang in LANGS else "ro"


def _catalog():
    global _CAT
    if _CAT is None:
        f = Path(__file__).with_name("locale") / "en.json"
        d = json.load(open(f, encoding="utf-8")) if f.exists() else {"exact": {}, "templates": []}
        exact = {k.strip(): v for k, v in d.get("exact", {}).items()}
        temps, by_prefix = [], {}
        for ro, en in sorted(d.get("templates", []), key=lambda t: -len(t[0].replace("{}", ""))):
            parts = ro.split("{}")
            rx = re.compile("^" + "(.*?)".join(re.escape(p) for p in parts) + "$", re.S)
            generic = not re.search(r"[A-Za-zăâîșțĂÂÎȘȚ]", "".join(parts))   # e.g. "{}: {}" – only if its parts translate
            item = (rx, en, len(parts) - 1, generic)
            key = parts[0][:4]
            (by_prefix.setdefault(key, []) if len(key) == 4 else temps).append(item)
        _CAT = (exact, by_prefix, temps)
    return _CAT


def _value(v: str) -> str:
    """A template value in the current language; surrounding spaces kept (e.g. " ATENȚIE: …" appended to a label)."""
    core = v.strip()
    t = _one(core) if core else None
    return v if t is None else v[:len(v) - len(v.lstrip())] + t + v[len(v.rstrip()):]


def _fill(en: str, vals: list) -> str:
    vals = [_value(v) for v in vals]
    if re.search(r"\{\d+\}", en):
        return re.sub(r"\{(\d+)\}", lambda m: vals[int(m.group(1))] if int(m.group(1)) < len(vals) else "", en)
    it = iter(vals)
    return re.sub(r"\{\}", lambda m: next(it, ""), en)


def _one(s: str):
    if not s or len(s) > 2000:
        return s if not s else None
    exact, by_prefix, temps = _catalog()
    if s in exact:
        return exact[s]
    for rx, en, n, generic in by_prefix.get(s[:4], []) + temps:
        m = rx.match(s)
        if m:
            g = list(m.groups())
            if generic and (len(s) > 300 or re.search(r"<[A-Za-z/]", s)
                            or any(_RO.search(x) and _one(x.strip()) is None for x in g)):
                continue
            return _fill(en, g)
    return None


def _miss(s: str):
    f = os.environ.get("CRANIO_I18N_MISSES")
    if f and re.search(r"[A-Za-zăâîșțĂÂÎȘȚ]{3}", s) and not re.fullmatch(r"[\w.\-\/:]+\.(ply|obj|stl|json|csv|png|npz|pdf|html)", s):
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(s.replace("\n", "\\n") + "\n")


def tr(s):
    """Text in the current language (the program's Romanian text when the language is Romanian)."""
    if get_lang() == "ro" or not isinstance(s, str) or not s.strip():
        return s
    r = _one(s.strip()) if len(s) < 400 and not re.search(r"<[A-Za-z/]", s) else None
    if r is not None:
        return s[:len(s) - len(s.lstrip())] + r + s[len(s.rstrip()):]
    out = []
    for p in _TAG.split(s):
        if not p or _TAG.fullmatch(p) or not p.strip():
            out.append(p); continue
        core = p.strip(); t = _one(core)
        if t is None:
            _miss(core); t = core
        out.append(p[:len(p) - len(p.lstrip())] + t + p[len(p.rstrip()):])
    return "".join(out)


def fragments(s: str) -> list:
    """The pieces tr() looks up (used to build the catalog)."""
    return [p.strip() for p in _TAG.split(s) if p and not _TAG.fullmatch(p) and p.strip()]


# ---------------------------------------------------------------------------- Qt
def install_qt():
    """Every text given to Qt widgets goes through tr(): constructors and setters of the classes the GUI uses."""
    if get_lang() == "ro":
        return
    from PySide6 import QtGui, QtWidgets

    def wrap_ctor(cls, idx=0):
        class C(cls):
            def __init__(self, *a, **k):
                a = list(a)
                if len(a) > idx and isinstance(a[idx], str):
                    a[idx] = tr(a[idx])
                super().__init__(*a, **k)
        C.__name__ = cls.__name__
        return C

    def wrap_method(cls, name, idx=0, many=False):
        orig = getattr(cls, name)

        def f(self, *a, **k):
            a = list(a)
            if len(a) > idx:
                if many and isinstance(a[idx], (list, tuple)):
                    a[idx] = [tr(x) if isinstance(x, str) else x for x in a[idx]]
                elif isinstance(a[idx], str):
                    a[idx] = tr(a[idx])
            return orig(self, *a, **k)
        setattr(cls, name, f)

    W = QtWidgets
    # setters first, on the Qt classes themselves (objects Qt creates – e.g. a dock's toggle action – use them too)
    for cls, name, idx, many in ((W.QWidget, "setToolTip", 0, False), (W.QWidget, "setWindowTitle", 0, False),
                                 (W.QLabel, "setText", 0, False), (W.QAbstractButton, "setText", 0, False),
                                 (W.QLineEdit, "setPlaceholderText", 0, False), (W.QGroupBox, "setTitle", 0, False),
                                 (W.QComboBox, "addItem", 0, False), (W.QComboBox, "addItems", 0, True),
                                 (W.QTableWidget, "setHorizontalHeaderLabels", 0, True), (W.QTabWidget, "addTab", 1, False),
                                 (W.QTabWidget, "setTabToolTip", 1, False), (W.QToolBox, "addItem", 1, False),
                                 (W.QTableWidgetItem, "setText", 0, False), (W.QTableWidgetItem, "setToolTip", 0, False),
                                 (W.QListWidget, "addItem", 0, False), (W.QPlainTextEdit, "appendPlainText", 0, False),
                                 (QtGui.QAction, "setText", 0, False), (QtGui.QAction, "setToolTip", 0, False),
                                 (W.QMessageBox, "setText", 0, False), (W.QProgressDialog, "setLabelText", 0, False),
                                 (W.QFormLayout, "addRow", 0, False), (W.QDockWidget, "setWindowTitle", 0, False)):
        wrap_method(cls, name, idx, many)
    # then the constructors that take a text
    for name in ("QLabel", "QPushButton", "QCheckBox", "QRadioButton", "QGroupBox", "QToolButton", "QTableWidgetItem",
                 "QListWidgetItem", "QDockWidget", "QToolBar"):
        setattr(W, name, wrap_ctor(getattr(W, name)))
    QtGui.QAction = wrap_ctor(QtGui.QAction)
    for name in ("information", "warning", "question", "critical"):
        orig = getattr(W.QMessageBox, name)

        def f(parent, title, text, *a, _o=orig, **k):
            return _o(parent, tr(title), tr(text), *a, **k)
        setattr(W.QMessageBox, name, staticmethod(f))
    og = W.QInputDialog.getItem

    def get_item(parent, title, label, items, *a, **k):
        shown = [tr(x) for x in items]
        txt, ok = og(parent, tr(title), tr(label), shown, *a, **k)
        return (items[shown.index(txt)] if txt in shown else txt), ok
    W.QInputDialog.getItem = staticmethod(get_item)
    for name in ("getOpenFileName", "getSaveFileName", "getExistingDirectory"):
        orig = getattr(W.QFileDialog, name)

        def f(parent, caption="", *a, _o=orig, **k):
            return _o(parent, tr(caption), *a, **k)
        setattr(W.QFileDialog, name, staticmethod(f))
