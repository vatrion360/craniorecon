# Third-party data, software and methods

craniorecon itself is licensed under the [Apache License 2.0](LICENSE). The items below keep their own licenses.

## Data shipped in this repository

| Item | Where | License | Required attribution |
|---|---|---|---|
| **MUG500+** skull database (derived statistical shape model; demo skull A0277, modified) | `models/ssm/ref_A0225/`, `examples/demo_cranium_MUG500_A0277.ply` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Li J., Krall M., Trummer F., Memon A.R., Pepe A., Gsaxner C., et al. (2021). *MUG500+: Database of 500 high-resolution healthy human skulls and 29 craniotomy skulls and implants.* Data in Brief 39:107524, [doi:10.1016/j.dib.2021.107524](https://doi.org/10.1016/j.dib.2021.107524). Dataset: [doi:10.6084/m9.figshare.9616319](https://doi.org/10.6084/m9.figshare.9616319) |
| **BodyParts3D** skull bones (unmodified OBJ files) | `data/bodyparts3d/` | [CC BY 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html) | "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International" |

The statistical shape model is derived data: every library skull was deformed onto the reference skull A0225, and
the mean shape and principal modes were computed. It is redistributed under CC BY 4.0, with the attribution above.

## Data and software used but NOT shipped

| Item | Use in craniorecon | License / terms |
|---|---|---|
| **MUG500+** full database (NRRD masks / STL) | optional: template library for "completion from templates" and for building new shape models | CC BY 4.0, download from [figshare](https://doi.org/10.6084/m9.figshare.9616319) |
| **Osteoware** (Smithsonian NMNH) | the pathology code tables (`PATHCODES.ADT`, `PathLocDesc.ADT`) are read from a local Osteoware installation; CSV exports use Osteoware field names | free software of the Smithsonian Institution; not redistributed here. See the [Osteoware page](https://naturalhistory.si.edu/research/anthropology/programs/repatriation-office/osteoware) |
| **scalismo** (University of Basel) | the Gaussian-process shape-model method (non-rigid correspondence, PCA, posterior fit) was re-implemented in Python; no scalismo code is included | Apache 2.0 |

## Python dependencies (installed by the user, not shipped)

| Package | License | Notes |
|---|---|---|
| numpy, scipy, scikit-image | BSD-3-Clause | |
| open3d | MIT | |
| pyvista, pyvistaqt | MIT | |
| VTK | BSD-3-Clause | |
| PySide6 (Qt for Python) | LGPL-3.0 (or commercial) | used as a dynamically linked library |
| matplotlib | Matplotlib License (BSD-style) | |
| libigl (Python bindings) | MPL-2.0 | |
| pynrrd | MIT | only for reading MUG500+ NRRD masks |
| pycpd | MIT | only for completion from templates (CPD) |
| pymeshlab | GPL-3.0 | only for building new shape models; not needed to run the program |

craniorecon does not include or modify the code of these packages; they are installed from PyPI
(`requirements.txt`). If you redistribute a bundle that contains them, follow their licenses (in particular
LGPL-3.0 for PySide6 and GPL-3.0 for pymeshlab).

## References for the methods

- Buikstra J.E., Ubelaker D.H. (1994). *Standards for Data Collection from Human Skeletal Remains.* (inventory codes)
- Behrensmeyer A.K. (1978). Taphonomic and ecologic information from bone weathering. *Paleobiology* 4:150–162.
- Howells W.W. (1973). *Cranial Variation in Man.* (craniometric definitions)
- Lüthi M., Gerig T., Jud C., Vetter T. (2018). Gaussian Process Morphable Models. *IEEE TPAMI* 40:1860–1873.
- Amberg B., Romdhani S., Vetter T. (2007). Optimal step nonrigid ICP algorithms for surface registration. *CVPR.*
