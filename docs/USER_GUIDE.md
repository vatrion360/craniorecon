# craniorecon – user guide

The interface is available in **English and Romanian** (toolbar button 🌐; the program restarts in the other
language). Everything the program produces – interface, log, HTML/PDF report, CSV comments – follows that choice.

**Start:** double-click `start_gui.bat` (Windows). On the first start it sets up the Python environment by itself
(`.venv`, about 1 GB of packages, 5–15 minutes, only once). Or from a terminal:

```powershell
.venv\Scripts\python -m craniorecon.gui
```

## Start: open a specimen

The program starts **with no specimen loaded**. In the panel on the right:

- **New specimen:** the cranium (required), the mandible (optional) and the **orientation**, then
  **▶ Open the specimen** (~1 min).
  - **Units** (mm, cm or m): *auto* reads them from the size of the object (a plausible bone is 25–400 mm across)
    and shows what it found under the file. When the size fits more than one unit (e.g. a 30 mm fragment or a
    300 mm skull written in cm), the program does not guess: choose the unit before opening. Everything is converted
    to mm; saved files go back to the units and coordinates of your file.
  - **Orientation:**
    - **"align automatically"** (default): any file, in any pose. The cranium is fitted onto the statistical shape
      model from 84 starting orientations, with a fit that also works for partial crania (e.g. without the vault).
      The log reports the fit; above ~4 mm it says "UNCERTAIN" – then check the orientation.
    - **"already aligned"**: the file is already anatomically aligned, in an LPS (x = left, y = posterior, z = up)
      or RAS (x = right, y = anterior, z = up) frame.
  - After opening, check the orientation with the standard views, then refine the symmetry plane with markers
    (step 1).
  - A mandible imported later uses by default the same coordinates as the specimen (same scanner / export).
- **📂 Open a saved session…:** a folder saved with 💾. The program reopens the source files (`sesiune.json`), then
  the markers, planes, results, segments and the mandible pose.
- **Recent:** double-click reopens a specimen.

Try it with the demo specimen `examples/demo_cranium_MUG500_A0277.ply` (a MUG500+ skull with regions removed).

![start](screenshots/01_start.png)

## The window

- **Left:** the 3D view.
- **Top, two toolbars:** import, session, save, ↶ undo / ↷ redo, standard views, theme, shortcuts, log, language;
  then cranium / mandible (visible, opaque / transparent), transparency, marker labels, ✋ move with the mouse.
- **Right, the 6 steps:** **Cranium → Mandible → Articulation → Completion → Segments → Report**. An icon shows the
  state of each step: green ✓ = done, blue dot = current step, grey circle = to do. Each step starts with a short
  instruction; **details ▾** opens the full explanation.
- **Bottom:** the **log** (Ctrl+J) and the **status bar** – during long operations it shows the elapsed time, a
  progress bar and **⏹ Stop** (it stops at the next safe step).
- **Theme** light / dark (🌓, Ctrl+Shift+L), kept between sessions.

| Shortcut | Action |
|---|---|
| Ctrl+1 … Ctrl+6, Ctrl+0 | views: anterior, right, left, superior, inferior, posterior; fit everything |
| Alt+1 … Alt+6 | steps 1–6 |
| Ctrl+Z / Ctrl+Y | undo / redo (markers, planes, exclusion zones, mandible pose, segments) – up to 60 steps |
| Ctrl+T / Ctrl+Shift+T | cranium / mandible transparent |
| Ctrl+M, Esc | move with the mouse / leave the mode (also leaves a segmentation tool) |
| Ctrl+I / Ctrl+Shift+I | import cranium / mandible |
| Ctrl+O / Ctrl+S | load a session / save everything |
| Ctrl+J, F1 | log; list of shortcuts |

**3D navigation:** left-click + drag = rotate, Shift + left-click = pan, wheel = zoom,
**right-click on the bone = the action of the current mode** (place a marker, exclusion zone, segmentation tool,
landmark).

![dark theme](screenshots/08_dark_theme.png)

## Import, transparency, moving with the mouse

- **📥 Cranium… / 📥 Mandible…** replace or add a bone from another file. With a specimen open, a cranium file can be
  *a new specimen* or *a version of the open cranium* (e.g. a completed one – markers, plane and zones are kept).
- **Opaque / transparent** next to each bone, with a **transparency** slider – useful to see the condyle in the
  fossa or the dental contact through the cranium.
- **✋ Move with the mouse:** left-click + drag translates the chosen bone (mandible or cranium) along one cranial
  axis (left–right by default, up–down, anterior–posterior) or freely in the screen plane. The cranium stays the
  reference frame: "moving the cranium" moves the mandible the other way and the camera with it, so saved files
  keep your coordinates.

## Step 1–2: Cranium and Mandible – symmetry plane and mirroring

Each part has **its own symmetry plane**.

1. **Suggest automatically** places markers on the profile of the current plane (starting points only).
2. **Move the markers onto the real landmarks:** select the row, choose *Place marker* and right-click on the bone;
   the selection moves to the next unplaced marker. Cranium: glabella, nasion, bregma, lambda, opisthocranion, inion,
   anterior nasal spine, prosthion, incisive foramen, staphylion. Mandible: infradentale, pogonion, gnathion,
   menton, mental spine. Bilateral pairs only where **both** sides are original.
3. **Uncheck** uncertain markers (*Used* column).
4. **Compute the plane from markers** – *Resid. mm* shows each marker's distance to the plane (red above 2 mm).
   Below the plane, the **uncertainty** says how far the mirror image of a distant point moves (the condyle on the
   mandible, the most lateral point on the cranium) when the markers move by ordinary placement noise (p50 / p95).
   This is random error only: a systematic error (a marker on the wrong feature, a wrong initial plane) does not show
   there. For the mandible, the **sensitivity to the initial plane** is how far the mirrored condyle moves between
   the plane with and without regularisation. Above ~3 mm, the symphysis markers alone do not fix the plane's
   rotation; the arbitrary initial plane does. Use the fossae then.

   **Mandibular fossae (partial mandible).** The symphysis markers span ~15 mm and the condyle is ~100 mm behind
   them, so the mandible plane's rotation is left undetermined. The fossa constraint fixes it:
   1. On the cranium, place **Mandibular fossa – centre** (centre of the glenoid concavity, between the medial and
      the lateral rim). One side is enough; with both, the mean is used and the asymmetry shown. Use the real
      fossae on a complete cranium, or the predicted ones on a model-completed cranium.
   2. On the mandible, **Suggest automatically** computes **Condylar head – centre** on the preserved side; check it
      and move it if it is not on the centre of the head. *Reference* markers do not enter the plane directly.
   3. Tick *constrain with the cranium's mandibular fossae* and choose σ: ~1.8 mm for real fossae, ~2.5 mm for
      fossae predicted by the model. Then **Compute the plane**. The condyle centre is kept at the fossa's distance
      from the cranial plane, and the regularisation stops pulling the plane.
   4. Read the report, but keep one thing in mind: with markers only on the symphysis, the width between the
      condyles is twice the fossa distance **by construction**, and nothing in the report can check the fossa. The
      symphysis does not fix the rotation, so it accepts almost any distance at no cost. On the *New folder* data,
      a 4 mm change of the distance moved the marker RMS by only 0.08 mm. A small lever residual or an unchanged RMS
      does **not** prove agreement. The only real checks are the asymmetry between the two fossae (when both are
      placed) and a genuine bilateral pair on the mandible.

   The pairing of fossa centre and condylar head centre has not been validated on reference crania, hence the wide
   σ. The width between the condyles becomes practically twice the fossa distance, so the quality of that marker
   decides the result.

   **Repeated placement (blind rounds).** To measure your real placement uncertainty, use **Start a round**. The
   earlier positions are hidden and you place every marker again from scratch. **Close the round**: each marker's
   position becomes the mean of the rounds, and the *Source* column shows `manual ×n (±SD)`. The pooled spread
   replaces the assumed 0.5 mm in the plane's uncertainty. While a round is open, the plane is not computed and the
   round is not saved. Two or three rounds a few hours apart are enough. Rounds reduce the random error; the fossae
   reduce the systematic rotation error. The two complement each other.
5. **Show the mirror image** and check that it falls onto the original bone along the midline.
6. **Exclusion zones** (right-click with *Exclusion zone*): no mirrored bone is added inside – use them where the
   mirror would **duplicate** existing structures.
7. Parameters: *missing threshold* (mirrored bone closer than this to the original counts as asymmetry), *radial
   filter* (cranium), *voxel* size.
8. **▶ Run the mirroring** (~3–5 min cranium, ~30 s mandible): beige = original, blue = added.

## Step 3: Articulation

1. **Align the mandible's plane with the cranial plane** (lateral position, roll, yaw).
2. **Automatic closing (occlusion):** rotation about the condyle + condyle retraction until the teeth touch (~3 min).
3. **Manual adjustment:** closing (°), roll (°, left down +), anterior/posterior, up/down, lateral (mm).
4. **Evaluate the occlusion:** cusps in contact, smallest gap, penetration (red above 1.5 mm), condyle position.

## Step 4: Completion of regions missing on both sides

![completion](screenshots/03_completion.png)

**Recommended: statistical shape model** (default): press **▶ Complete** (~4–5 min). The completed shape is the most
probable one among the real variations of ~440 MUG500+ skulls, fitted only to your bone (original + mirrored); the
A0225 model also has small smooth deformations (Gaussian-kernel modes over ~30 mm) that let it follow your bone where
it departs from modern skulls (at the maxilla–zygoma junction of a medieval specimen the median error fell from 0.98
to 0.69 mm). Another reference gets the same K30 modes, not tested on it: the label next to "Model reference…" shows
"shared parameters, not tested on this reference" and the log warns after the completion. The
displayed uncertainty is the **expected error from the validation** (p95) per region and distance to the preserved
bone: ~2.5–4 mm next to the bone, up to ~10 mm on the face 10–20 mm away; from about 25 mm on it is not reliable, in either direction; it no longer grows when the fit to the bone is poor. The model is the mean
of 5 fits, each on a different draw of points on the bone (seeds 0–4): one draw is partly luck, and on a test specimen
the mean halved the draw-to-draw variation without changing the accuracy. The same session gives the same result on
every run.

- **Complete integrally** (default): everything that is missing, however far from the existing bone (e.g. a whole
  vault), independently of the mandible pose – so conflicts with the mandible become visible.
- **Attach the source to the preserved bone** (experimental, off by default; model and templates): the fitted model
  never lies exactly on your bone (a few tenths of a mm on average, a few mm locally), so the added bone can start
  with a step at the defect edge, or as a second wall beside the preserved bone. With the option on, before the
  fusion the source is snapped onto the preserved bone where it covers it (along the normal only, at most 2 mm;
  larger offsets are treated as mismatches and ignored) and the correction fades out into the defect over ~12 mm, so
  the middle of a large defect keeps the model's shape. It has no bone-specific rule: it works for any missing bone
  or region. The uncertainty maps were validated without it.
- **Morph onto the preserved bone** (experimental, off by default; includes attaching): for offsets too large for
  attaching – e.g. a model whose midface stands 5–7 mm further forward than a flatter real maxilla while the orbits
  fit. The source is deformed onto the preserved bone wherever its offset is coherent (it agrees within 2 mm with its
  neighbours over 6 mm; an isolated pit or the other table of the bone is ignored). The rest of the source (e.g. the
  zygomatic bone) follows smoothly and never moves more than the bone it is attached to; the correction fades out
  into the defect over ~30 mm. The two walls of a thin bone (zygomatic arch, vault tables, sinus walls) are tied
  together across the thickness and move together, so the bone does not get thinner. Validation on 6 skulls × 8 defect patterns with known truth: for facial defects
  (maxilla, zygomatic bones) the accuracy of the added bone improved in 6 of 6 skulls (median 1.06 → 0.98 mm with
  both zygomatic bones missing, 1.42 → 1.31 mm with the maxilla missing), the seam improved in every pattern and
  completeness stayed practically the same in the median (within 1.5 percentage points; single skulls up to 4).
  For small isolated holes the median improves slightly but the largest deviations grow. The uncertainty maps were validated without it.
- **Local seam smoothing** (off by default): Taubin smoothing (does not shrink the bone) of the added bone within
  3 mm of the preserved bone; the preserved bone never moves. It polishes the transition but cannot remove a large
  step – that is what attaching is for.
- **Model reference…:** the model is built on one reference skull; *what the reference lacks, the model can never
  reconstruct*. The dialog lists the library skulls with quality indicators (arch continuity, attached mandible or
  spine, one-sided gaps). Building a model for another reference takes ~45 min in the background and needs the
  MUG500+ library (see the README). A model is usable only if at least 400 library skulls pass the correspondence
  check; otherwise the *Model* column shows "unusable" with their count, and the reference cannot be chosen. If it is
  active anyway, completion, automatic bone segmentation, the anthropological analysis and auto-alignment stop with
  the reason in the log: the library does not fit it (e.g. A0471, 1 of 464).
- **Alternatively, from templates** (needs the MUG500+ library): *Rank the library* (~8 min, per specimen), check the
  templates (click = green preview), choose the geometry (medoid / selected / vote) and complete.
- **Mandible against the completed cranium:** the **conflict map** colours the mandible – red = enters the bone
  beyond the expected error, orange = within the error margin, yellow = contact < 1 mm, purple = free – with a
  summary per zone (condyles, coronoids, rest). Reposition and **Apply and re-evaluate**.
- **Two versions of the completed cranium.** The mirroring and the completion work on a voxel volume, which
  re-creates the original bone slightly smoothed (thin structures – teeth, orbital walls, nasal bones – can be
  thinned or thickened). So the program also builds a **hybrid cranium**: your original scan **exactly as it is** plus
  only the added bone, each vertex tagged *observed* / *mirrored* / *model*. The log reports the area of each part
  and how far the closed (voxel) version strays from your original bone (e.g. > 1 mm on ~4–5% of the surface).
- **💾 Save the completed cranium** writes (`results/06_complet/<specimen>/`):
  - `craniu_complet_cadru_aliniat.ply` – the **hybrid** cranium (use it for measurements and for display; it is not
    watertight: a seam of ~0.6 mm stays where added bone meets original bone);
  - `craniu_complet_inchis_cadru_aliniat.ply` – the **closed** voxel version (watertight: 3D printing, volumes);
  - `provenienta_per_vertex.npy` – provenance of every vertex of the hybrid (0 observed, 1 mirrored, 2 model) and
    `incertitudine_hibrid_mm_per_vertex.npy` – its expected error per vertex (0 on original bone);
  - the mandible in its current pose, the combination, the uncertainty per vertex of the closed version and the
    parameters (`completare.json`, with the deviation of the closed version and the area per provenance).

![uncertainty](screenshots/04_uncertainty.png)

Safety rules: the existing bone is never modified or covered; no bone below the cranial base (template spine); in
template mode, no bone next to your mandible.

## Step 5: Segments (bones along the sutures, lesions, damage)

![segments](screenshots/05_segments.png)

Divide the original surface into **bones** delimited along the sutures, or **zones** (lesion / pathology,
taphonomic damage, other). Each segment has a type, bone, side, colour and its area in cm².

1. **▶ Automatic bone segmentation** (~1 min, cranium): the BodyParts3D atlas, fitted to the statistical model and
   the specimen, gives one segment per bone (and side). A starting point: borders are approximate (a few mm to
   ~1 cm). For the mandible: **Whole bone = one segment**.
2. Choose a segment in the table (or **+ Segment…**), then a **tool** – applied with **right-click** (left-click
   still rotates):
   - **Brush / Eraser:** right-click + drag; adjustable radius; only the sheet that is hit (not the inner table).
   - **Lasso:** right-click + drag an outline on the screen; by default only visible faces.
   - **Line on suture:** right-click on successive points along a suture; between them the line follows the
     shortest path on the bone. **Close the line**, **New line**, **↶ last point**, **Delete the lines**.
   - **Fill:** right-click inside a region: everything connected to the point, with the same label and not crossing
     the lines goes into the chosen segment – e.g. draw the lambdoid over "parietal" and fill the part below with
     "occipital". Not applied if it would cover over 60% of the part (an open line).
3. Segments are saved with the session; Ctrl+Z undoes every change.

In the report, the inventory uses the bone segments where they exist, lesion segments become pathology entries and
damage segments go to taphonomy.

## Step 6: Report – inventory, pathology, taphonomy, craniometry

![report](screenshots/06_report_bones.png)

Everything is computed **on the original bone only**, never on reconstructed bone. The program flags; the observer
decides.

1. **Identification:** specimen code, individual, observer, site, sex and age (your estimates).
2. **▶ Analyse the original bone** (~2 min):
   - bones identified with the BodyParts3D atlas deformed onto the shape model;
   - **inventory** = how much of each bone's surface the scan covers → Osteoware codes (Buikstra & Ubelaker:
     1 > 75%, 2 = 25–75%, 3 < 25%, 0 absent);
   - **vault screening:** local depressions and elevations (open sutures are ignored), rough or porous areas, orbital
     roofs, **vault thickness** and thickened areas, **fracture margins** (length, thickness, angle to the outer
     table, roughness, tentative classification).
3. **Maps on the cranium:** bones, local deviations, roughness, fracture margins, vault thickness, with legends.
4. **Candidates:** click a row – the camera goes there; **✓ Confirm / ✕ Reject**, Osteoware code (from the
   Osteoware tables), note. Your lesion segments appear as *lesion (segment)*, with bone, side, area and aspect
   (ectocranial / endocranial).
5. **Inventory:** codes can be changed (marked "modified" in the report); **↻ Inventory from segments**.
6. **Craniometry:** 25 landmarks (g, n, b, l, op, o, ba, ns, pr; bilateral eu, ft, zy, d, ec, orbital margins, al,
   ecm), placed with right-click on the **completed** (hybrid) cranium if there is one; **Suggest (g, op, eu, zy)**.
   Each landmark has one of three sources: **green = original bone**, **blue = mirrored bone** (the symmetric bone of
   the same individual), **orange = predicted by the model** (with its uncertainty). 19 measurements with Osteoware
   names (GOL, XCB, ZYB, WFB, BBH, BNL, BPL, NPH, NLH, NLB, OBH, OBB, MAB, FRC/FARC, PAC/PARC, OCC/OARC – arcs on the
   surface) and the cranial, orbital, nasal and upper facial indices; the source of each is the **least reliable**
   of its points (for arcs, of the whole path). The CSV comment lists the measurements from mirroring and from the
   model.
7. **Taphonomy:** weathering (Behrensmeyer), colour, staining, adherents, cultural / curation modifications,
   natural damage, comments.
8. **📄 Export the report** → `results/10_raport/<cranium file name>/`: `raport.html`, `raport.pdf`, CSV files with
   Osteoware field names (`inventar_`, `patologii_`, `tafonomie_`, `craniometrie_osteoware.csv`), landmarks
   (`landmarkuri_RAS.fcsv` for 3D Slicer, `landmarkuri_coordonate_fisier.csv` in your file's coordinates – e.g. for a
   facial approximation program) and `stare_raport.json` (your assessment).

![craniometry](screenshots/07_report_craniometry.png)

**Limits:** the scan has no colour – staining, burning and the colour of fracture margins (the main peri- vs
postmortem criterion) are assessed on the bone; pores smaller than ~2× the scan resolution are not visible;
candidates are geometric flags, not diagnoses.

## Saving

**💾 Save** (Ctrl+S) writes into the session folder (chosen the first time): markers (JSON and `.fcsv`), planes,
exclusion zones, results in your file's coordinates and units, the mandible pose, segments and `sesiune.json` (the
source files and their transformation – the session reopens identically). Completion, ranking and report outputs
have one folder per specimen under `results/`.

## Known limitations

- Automatic marker and landmark suggestions are simple and must be checked.
- Mirroring and completion work on a voxel volume: the added surface is slightly smoothed. The hybrid cranium keeps
  your original scan exactly; the closed version is a voxel re-creation of it (its deviation is in the log).
- Without glenoid fossae the condyle position comes from the occlusion and the reconstructed fossae; judge it
  anatomically.
