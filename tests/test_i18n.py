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
