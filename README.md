<p align="center"><img src="docs/logo/craniorecon_transparent.svg" width="180" alt="craniorecon logo"></p>

# craniorecon

**Reconstruction and anthropological analysis of fragmentary human crania from 3D surface scans.**

[Română](README.ro.md) · [User guide](docs/USER_GUIDE.md) · [Ghid de utilizare](docs/GHID_UTILIZARE.md) ·
License: [Apache 2.0](LICENSE)

craniorecon takes the surface scan of a damaged skull (cranium and, optionally, mandible – `.ply`, `.obj`,
`.stl`), completes it into the most plausible whole skull, and documents what was actually preserved: bone
inventory, pathology and taphonomy screening, craniometry and an anthropological report with Osteoware-compatible
exports. It was built for archaeological crania prepared for facial approximation, but works on any fragmentary
adult skull.

The interface and everything the program produces (log, HTML/PDF report, CSV comments) are available in
**English and Romanian**.

![craniorecon](docs/screenshots/03_completion.png)

## What it does

| Step | What happens |
|---|---|
| **Open** | Any orientation and unit (mm / cm / m detected). Unaligned scans are aligned automatically on a statistical shape model (multi-start robust ICP, works on partial crania). |
| **1–2. Cranium / Mandible** | Symmetry plane of each part from anatomical markers (with automatic suggestions); supervised **mirroring** of the bone missing on one side, with exclusion zones; the original bone is never altered. |
| **3. Articulation** | Mandible aligned to the cranial plane, automatic closing to dental contact, manual adjustment, occlusion metrics. |
| **4. Completion** | Regions missing on **both** sides (zygomatic arches, temporals, base, whole vault…) from a **statistical shape model** of ~440 MUG500+ skulls fitted only to the preserved bone, with an expected error per region and distance to the preserved bone; or from deformed MUG500+ templates. A **hybrid** completed cranium keeps your original scan exactly and adds only the missing bone, each vertex tagged observed / mirrored / model. Conflict map of the mandible against the completed cranium. |
| **5. Segments** | Interactive surface segmentation: automatic bone segmentation (BodyParts3D atlas on the shape model), **brush, eraser, lasso, suture line + fill**; bones, lesions, damaged zones. |
| **6. Report** | Inventory (Buikstra & Ubelaker / Osteoware codes) from the atlas or your segments; screening of the vault (depressions, elevations, porosity, thickness, fracture margins); pathology candidates with Osteoware codes; taphonomy; **craniometry** (25 landmarks, 19 Osteoware measurements, indices – each with its source: *observed*, *from mirroring* or *from the model*); HTML/PDF report, Osteoware CSVs, landmarks for 3D Slicer and other programs. |

Also: undo/redo (Ctrl+Z), keyboard shortcuts, light/dark theme, progress with a stop button, sessions that reopen
with their source files, results written back in the coordinates and units of your files.

<table>
<tr><td><img src="docs/screenshots/01_start.png" width="420"></td><td><img src="docs/screenshots/05_segments.png" width="420"></td></tr>
<tr><td align="center">Start page</td><td align="center">Automatic bone segmentation</td></tr>
<tr><td><img src="docs/screenshots/06_report_bones.png" width="420"></td><td><img src="docs/screenshots/07_report_craniometry.png" width="420"></td></tr>
<tr><td align="center">Report: bone map and inventory</td><td align="center">Craniometry on the completed skull</td></tr>
</table>

*Screenshots: demo specimen made from MUG500+ skull A0277 with regions removed (`examples/`).*

## Installation

Windows 10/11 (tested), Python 3.11 or 3.12 (not 3.13+: some 3D packages are not available for it yet).
Linux/macOS should work but are not tested. No GPU is needed.

**Simplest (Windows):** download or clone the repository and double-click **`start_gui.bat`** (Romanian messages:
`porneste_gui.bat`). On the first start it finds Python 3.12 or 3.11, creates the environment in `.venv` and installs
the packages (needs internet, about 1 GB, 5–15 minutes, only once), then opens the program. If the installation is
interrupted, starting the file again resumes it.

**Manually:**

```powershell
git clone https://github.com/vatrion360/craniorecon.git
cd craniorecon
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m craniorecon.gui
```

### Data

| What | Where | Needed for |
|---|---|---|
| Statistical shape model (reference A0225, 440 MUG500+ skulls) | `models/ssm/ref_A0225/` – **included** (~65 MB) | completion, alignment, bone labels |
| BodyParts3D skull bones | `data/bodyparts3d/` – **included** | bone identification, segmentation, inventory |
| Demo specimen | `examples/demo_cranium_MUG500_A0277.ply` – **included** | trying the program |
| Osteoware code tables | copy `PATHCODES.ADT`, `PathLocDesc.ADT` (and the `.adi` files) from your Osteoware installation into `third_party/osteoware/`, or set `CRANIO_OSTEOWARE` to that folder | Osteoware codes in the pathology list (the rest works without them) |
| MUG500+ library (optional) | download from [figshare](https://doi.org/10.6084/m9.figshare.9616319), then `python -m craniorecon.library --src <folder with the NRRD masks> --out data/mug500_library` | completion from templates, building models for other references |

## Quick start

1. Start the program, choose `examples/demo_cranium_MUG500_A0277.ply` as the cranium, keep *align automatically*,
   **▶ Open the specimen**.
2. Step **4 Completion** → **▶ Complete** (~2–3 min): the missing vault and arches are predicted, with their
   expected error.
3. Step **5 Segments** → **▶ Automatic bone segmentation**; correct a suture with *Line on suture* + *Fill*.
4. Step **6 Report** → **▶ Analyse the original bone**, review the candidates, place or suggest landmarks,
   **📄 Export the report**.

The full walkthrough is in the [user guide](docs/USER_GUIDE.md).

## Validation

Leave-one-out on 30 MUG500+ skulls, each cut with the missing-region pattern of a real fragmentary specimen
(zygomatic arches, temporal squamae and glenoid fossae, orbital walls, cranial base), reconstructed by the shape model built without that skull,
compared with the real skull:

| | Deformed templates (CPD, 10 skulls) | Statistical shape model (30 skulls) |
|---|---|---|
| Median accuracy | 2.08 mm | **1.01 mm** |
| p95 accuracy | 8.35 mm | **4.27 mm** |
| Missing bone rebuilt within ≤ 2 mm | 54% | **84%** |
| Bizygomatic breadth error | up to 24 mm | **mean −0.3 mm**, median 0.9 mm, max 6.5 mm |

Per skull the p95 error ranges from 2.6 to 12.9 mm: most skulls are rebuilt well, a few (about 1 in 5) much less so.

**Uncertainty shown on reconstructed bone** = the p95 error of this validation for the vertex's region and its
distance to the preserved bone (on the face it grows from ~2.5 mm next to the bone to ~10 mm at 10–15 mm). Checked
leave-one-out, it covers on average 95.7% of the real errors of a skull it has not seen (worst skull 83.4%); the
region-only value used in v1.0 covered 94.7% (worst 78.7%). It gives the right magnitude per zone, but does not tell
which individual points are wrong. Bone farther from the preserved bone than the validated distances (~28 mm, e.g. a
whole missing vault) is flagged as extrapolated. Reconstructed regions are plausible hypotheses, not observations;
the report keeps them apart from the original bone.

## Outputs

Everything goes under `results/` (one folder per specimen): sessions (markers, planes, segments, mandible pose,
`sesiune.json`), the completed cranium (hybrid = original scan + added bone, and a closed watertight version) with
per-vertex provenance and uncertainty, the report (`raport.html`, `raport.pdf`,
`inventar_osteoware.csv`, `patologii_osteoware.csv`, `tafonomie_osteoware.csv`, `craniometrie_osteoware.csv`,
`landmarkuri_RAS.fcsv`, `landmarkuri_coordonate_fisier.csv`). Meshes are saved in the coordinates and units of the
input files.

## Limitations

- Surface scans have no colour: staining, burning and the colour of fracture margins (the main peri- vs postmortem
  criterion) must be assessed on the bone. Screening results are flags for the observer, not diagnoses.
- Sex and age are not estimated automatically; the observer enters them.
- Completion reflects the variation of the MUG500+ population (modern CT data); far-from-bone regions carry larger
  uncertainty, shown on the model.
- Nonmetric and macromorphoscopic traits are left to Osteoware.

## Project layout

```
craniorecon/            the program (Python package)
  gui.py                interface (6 steps)
  session.py            specimen, frames, units, automatic alignment, sessions
  mirror.py, articulate.py, mandible.py      symmetry, articulation
  ssm.py, complete.py, validate.py, tmj.py   shape model, completion, validation, TMJ check
  provenance.py, uncertainty.py              hybrid cranium, provenance, expected error
  seam.py                                    attaching the completion source to the preserved bone
  segment.py, paleo.py, craniometry.py, report.py, osteoware.py   segmentation, analysis, report
  i18n.py, locale/en.json                    languages
models/ssm/ref_A0225/   statistical shape model (MUG500+, CC BY 4.0)
data/bodyparts3d/       BodyParts3D skull bones (CC BY 4.0)
examples/               demo specimen (MUG500+ A0277, modified, CC BY 4.0)
docs/                   user guides (EN, RO), screenshots
tests/                  unit tests (python -m pytest tests; run on every push by GitHub Actions)
```

## License and credits

craniorecon is open source under the **[Apache License 2.0](LICENSE)**. The data it ships keep their own licenses –
see [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md):

- **MUG500+** – Li J., Krall M., Trummer F., Memon A.R., Pepe A., Gsaxner C., et al. (2021). *MUG500+: Database of
  500 high-resolution healthy human skulls and 29 craniotomy skulls and implants.* Data in Brief 39:107524,
  [doi:10.1016/j.dib.2021.107524](https://doi.org/10.1016/j.dib.2021.107524); dataset
  [doi:10.6084/m9.figshare.9616319](https://doi.org/10.6084/m9.figshare.9616319), **CC BY 4.0**. The shape model
  and the demo specimen are derived from it.
- **BodyParts3D**, © The Database Center for Life Science, licensed under **CC Attribution 4.0 International**.
- **Osteoware** (Smithsonian Institution, NMNH) – not included; craniorecon reads its code tables from your
  installation and writes CSVs with its field names.
- The shape-model method follows **scalismo** / Gaussian Process Morphable Models (Lüthi et al. 2018), re-implemented
  in Python (no scalismo code included).
- Python libraries: numpy, scipy, open3d, pyvista, VTK, PySide6 (LGPL-3.0), matplotlib, scikit-image, libigl;
  optional pynrrd, pycpd, pymeshlab (GPL-3.0, only for building new models).

If you use craniorecon in research, please cite MUG500+ and BodyParts3D as above.
