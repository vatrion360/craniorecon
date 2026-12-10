import json
from pathlib import Path

import pytest

from craniorecon import i18n


@pytest.fixture
def en():
    i18n.set_lang("en")
    yield
    i18n.set_lang("ro")


def test_catalog_templates_consistent():
    d = json.load(open(Path(i18n.__file__).with_name("locale") / "en.json", encoding="utf-8"))
    for ro, en_ in d["templates"]:
        assert ro.count("{}") == en_.count("{}"), ro


def test_romanian_is_identity():
    i18n.set_lang("ro")
    assert i18n.tr("Unități ambigue – alege-le:") == "Unități ambigue – alege-le:"


def test_exact_and_template(en):
    assert i18n.tr("Unități ambigue – alege-le:") == "Ambiguous units – choose them:"
    assert i18n.tr("unități detectate: cm (diagonala fișierului 21.3)") == "units detected: cm (file diagonal 21.3)"
    assert i18n.tr("  din model  ") == "  from the model  "            # surrounding spaces kept


def test_html_fragments(en):
    assert i18n.tr("<b>din oglindire:</b> XCB").startswith("<b>from mirroring:</b>")


def test_template_values_with_surrounding_spaces(en):
    """A value appended with a leading space (a warning after a label) is translated, its spaces kept."""
    s = ("model statistic de formă, referința A0225 (440 cranii, 193 moduri); adăugat 56.3 cm³; potrivire pe osul existent "
         "0.37 mm (mediană); incertitudine = eroare așteptată din validare (p95 pe regiune): mediană 1.2 mm. ATENȚIE: modelul "
         "are os doar pe o parte în: temporal (probabil un defect al referinței; alege altă referință din „Referința modelului…”).")
    out = i18n.tr(s)
    assert "ATENȚIE" not in out and "mm. WARNING: the model has bone on one side only in:" in out


def test_new_options_messages(en):
    assert i18n.tr("Atenție: nu există încă rezultat oglindit pentru craniu, mandibula – se folosește osul original "
                   "(ocluzia se evaluează pe dentiția incompletă).").startswith("Warning: there is no mirrored result yet for cranium, mandible")
    assert i18n.tr("  morph sursa 1/1: 48% din vârfuri pe osul păstrat, deplasare mediană 0.36 mm (p95 1.59 mm), "
                   "3% perechi respinse ca incoerente") == ("  morph of source 1/1: 48% of the vertices on the preserved bone, "
                                                             "median shift 0.36 mm (p95 1.59 mm), 3% of the pairs rejected as incoherent")
    assert i18n.tr("Nu pot calcula planul: Prea puține puncte pentru plan fără regularizare") == \
        "Cannot compute the plane: Too few points for a plane without regularisation"
