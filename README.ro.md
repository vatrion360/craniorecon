<p align="center"><img src="docs/logo/craniorecon_transparent.svg" width="180" alt="craniorecon logo"></p>

# craniorecon

**Reconstrucția și analiza antropologică a craniilor umane fragmentare, din scanări 3D de suprafață.**

[English](README.md) · [Ghid de utilizare](docs/GHID_UTILIZARE.md) · [User guide](docs/USER_GUIDE.md) ·
Licență: [Apache 2.0](LICENSE)

craniorecon pornește de la scanarea de suprafață a unui craniu deteriorat (craniu și, opțional, mandibulă –
`.ply`, `.obj`, `.stl`), îl completează până la craniul întreg cel mai plauzibil și documentează ce s-a păstrat
efectiv: inventarul osos, screening de patologii și tafonomie, craniometrie și un raport antropologic cu exporturi
compatibile Osteoware. A fost făcut pentru cranii arheologice pregătite pentru aproximare facială, dar merge pe
orice craniu adult fragmentar.

Interfața și tot ce produce programul (jurnal, raport HTML/PDF, comentarii CSV) sunt în **română și engleză**
(butonul 🌐).

![craniorecon](docs/screenshots/ro/03_completion.png)

## Ce face

| Pas | Ce se întâmplă |
|---|---|
| **Deschidere** | Orice orientare și unitate (mm / cm / m, detectate). Scanările nealiniate se aliniază automat pe un model statistic de formă (ICP robust din mai multe orientări, merge și pe cranii parțiale). |
| **1–2. Craniu / Mandibulă** | Planul de simetrie al fiecărei piese din markeri anatomici (cu sugestii automate); **oglindirea** supervizată a osului care lipsește pe o parte, cu zone de excludere; osul original nu se modifică niciodată. |
| **3. Articulare** | Mandibula aliniată pe planul craniului, închidere automată până la contactul dinților, ajustare manuală, valori de ocluzie. |
| **4. Completare** | Zonele care lipsesc pe **ambele** părți (arcade zigomatice, temporale, bază, calota întreagă…) dintr-un **model statistic de formă** al ~440 de cranii MUG500+, potrivit doar pe osul păstrat, cu eroarea așteptată pe regiune și pe distanța față de osul păstrat; sau din șabloane MUG500+ deformate. Un craniu completat **hibrid** păstrează scanarea originală exact și adaugă doar osul lipsă, fiecare vertex marcat observat / oglindit / model. Hartă de conflicte a mandibulei față de craniul completat. |
| **5. Segmente** | Segmentarea interactivă a suprafeței: oasele automat (atlasul BodyParts3D pe modelul statistic), **pensulă, radieră, lasou, linie pe sutură + umplere**; oase, leziuni, zone deteriorate. |
| **6. Raport** | Inventar (coduri Buikstra & Ubelaker / Osteoware) din atlas sau din segmentele tale; screening pe calotă (depresiuni, elevații, porozitate, grosime, margini de fractură); candidați de patologii cu coduri Osteoware; tafonomie; **craniometrie** (25 de landmark-uri, 19 măsurători Osteoware, indici – fiecare cu sursa ei: *observat*, *din oglindire* sau *din model*); raport HTML/PDF, CSV-uri Osteoware, landmark-uri pentru 3D Slicer și alte programe. |

În plus: anulare (Ctrl+Z), scurtături, temă luminoasă/întunecată, progres cu buton de oprire, sesiuni care se
redeschid cu fișierele lor sursă, rezultate scrise înapoi în coordonatele și unitățile fișierelor tale.

<table>
<tr><td><img src="docs/screenshots/ro/01_start.png" width="420"></td><td><img src="docs/screenshots/ro/05_segments.png" width="420"></td></tr>
<tr><td align="center">Pagina de start</td><td align="center">Segmentarea automată a oaselor</td></tr>
<tr><td><img src="docs/screenshots/ro/06_report_bones.png" width="420"></td><td><img src="docs/screenshots/ro/07_report_craniometry.png" width="420"></td></tr>
<tr><td align="center">Raport: harta oaselor și inventarul</td><td align="center">Craniometrie pe craniul completat</td></tr>
</table>

*Capturi: specimen demonstrativ făcut din craniul MUG500+ A0277, cu regiuni eliminate (`examples/`).*

## Instalare

Windows 10/11 (testat), Python 3.11 sau 3.12 (nu 3.13+: unele pachete 3D nu există încă pentru ele).
Linux/macOS ar trebui să meargă, dar nu sunt testate. Nu e nevoie de GPU.

**Cel mai simplu (Windows):** descarci sau clonezi depozitul și dai dublu-clic pe **`porneste_gui.bat`** (mesaje în
engleză: `start_gui.bat`). La prima pornire găsește Python 3.12 sau 3.11, creează mediul în `.venv` și instalează
pachetele (e nevoie de internet, aprox. 1 GB, 5–15 minute, o singură dată), apoi deschide programul. Dacă instalarea
se întrerupe, o nouă pornire o continuă.

**Manual:**

```powershell
git clone https://github.com/vatrion360/craniorecon.git
cd craniorecon
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m craniorecon.gui
```

### Date

| Ce | Unde | Pentru |
|---|---|---|
| Modelul statistic de formă (referința A0225, 440 de cranii MUG500+) | `models/ssm/ref_A0225/` – **inclus** (~65 MB) | completare, aliniere, etichetarea oaselor |
| Oasele craniului din BodyParts3D | `data/bodyparts3d/` – **inclus** | identificarea oaselor, segmentare, inventar |
| Specimen demonstrativ | `examples/demo_cranium_MUG500_A0277.ply` – **inclus** | încercarea programului |
| Tabelele de coduri Osteoware | copiază `PATHCODES.ADT`, `PathLocDesc.ADT` (și fișierele `.adi`) din instalarea ta Osteoware în `third_party/osteoware/`, sau setează `CRANIO_OSTEOWARE` spre acel folder | codurile Osteoware din lista de patologii (restul merge și fără ele) |
| Biblioteca MUG500+ (opțional) | descarcă de pe [figshare](https://doi.org/10.6084/m9.figshare.9616319), apoi `python -m craniorecon.library --src <folderul cu măștile NRRD> --out data/mug500_library` | completarea din șabloane, construirea de modele pentru alte referințe |

## Pornire rapidă

1. Pornește programul, alege `examples/demo_cranium_MUG500_A0277.ply` drept craniu, păstrează *aliniază automat*,
   **▶ Deschide specimenul**.
2. Pasul **4 Completare** → **▶ Completează** (~4–5 min): calota și arcadele lipsă sunt prezise, cu eroarea așteptată.
3. Pasul **5 Segmente** → **▶ Segmentare automată a oaselor**; corectează o sutură cu *Linie pe sutură* + *Umple*.
4. Pasul **6 Raport** → **▶ Analizează osul original**, verifică candidații, pune sau sugerează landmark-uri,
   **📄 Exportă raportul**.

## Validare

Leave-one-out pe 30 de cranii MUG500+, fiecare tăiat după tiparul de lipsă al unui specimen fragmentar real (arcade
zigomatice, scuame temporale și fose glenoide, pereți orbitari, baza craniului), reconstruit de modelul construit fără acel craniu și comparat cu craniul real (model fără modurile de nucleu, tăieturi cu pereți interiori; cifrele cu modurile de nucleu, pe potriviri pe suprafața vizibilă, sunt mai jos):

| | Șabloane deformate (CPD, 10 cranii) | Model statistic de formă (30 de cranii) |
|---|---|---|
| Acuratețe mediană | 2,08 mm | **1,01 mm** |
| Acuratețe p95 | 8,35 mm | **4,27 mm** |
| Os lipsă refăcut la ≤ 2 mm | 54% | **84%** |
| Eroarea lățimii bizigomatice | până la 24 mm | **medie −0,3 mm**, mediană 0,9 mm, maxim 6,5 mm |

Pe fiecare craniu, eroarea p95 variază între 2,6 și 12,9 mm: majoritatea craniilor se refac bine, câteva (cam unul din
cinci) mult mai slab.

**Moduri de nucleu (din 2026-12-13).** Modelul A0225 adaugă la cele 193 de moduri PCA 288 de moduri de deformare netedă
cu nucleu gaussian (lungime de corelație 30 mm, amplitudine 2 mm; augmentarea din cadrul Gaussian Process Morphable
Models), refăcute din `moduri_nucleu.json` la încărcarea modelului (~3 s) și folosite doar la completare (etichetele
segmentării, screeningul din raport și alinierea automată rămân pe modelul PCA cu care au fost verificate). Pe aceleași 30 de tăieturi, potrivite pe
suprafața vizibilă din exterior, eroarea mediană trece de la 1,01 la 0,99 mm și p95 de la 4,22 la 4,17 mm; la testul de
ascundere de mai jos, banda joncțiunii trece de la 0,98 la 0,69 mm mediană și de la 15,0 la 10,6% puncte peste 3 mm.
Celelalte referințe folosesc aceiași parametri din fișierul comun `models/ssm/moduri_nucleu.json`, cu modurile refăcute
pe media lor, dar netestate pe ele: GUI-ul arată lângă referință „testate pe această referință” sau „parametri comuni,
netestate”. O referință se verifică cu `python -m craniorecon.benchmark --ref <ID>`, cu și fără `--fara-nucleu`; o copie
a fișierului în `ref_<ID>/` o marchează ca testată.

**Incertitudinea arătată pe osul reconstruit** = eroarea p95 din această validare pentru regiunea vertexului și
distanța lui față de osul păstrat (pe față crește de la ~2,5 mm lângă os la ~10 mm la 10–15 mm). Tăieturile validării
sunt tăieturi voxel, cu pereți interiori pe care scanarea unui craniu uscat nu îi are, așa că tabelul e calibrat pe
potriviri făcute doar pe suprafața lor vizibilă din exterior (media a 5 trageri de puncte, ca în program), cu modelul
așa cum e instalat (cu modurile de nucleu). Verificată leave-one-out, acoperă în medie 95,6% din erorile reale ale unui
craniu nevăzut (cel mai slab craniu 78,5%). Nu mai crește când potrivirea pe osul păstrat e slabă: leave-one-out nu a
ales o astfel de scalare, dar la limită (95,1–95,6% pentru orice scalare). Pe un specimen medieval real, cu o parte din
propriul os ascunsă și prezisă (joncțiunea maxilar–zigomatic și o bandă de control), a acoperit 94,8–99,9% din erori
și 91,8–99,7% la sub 3 mm de osul păstrat (modelul simplu, fără racordare: 92,7–99,8% și 88,9–99,6%); fața lui se abate
de la craniile moderne, deci acolo nu se ajunge mereu la 95%. Dă mărimea corectă pe zone,
dar nu arată care puncte anume sunt greșite. Osul mai departe de osul păstrat decât distanțele validate (~28 mm, de
exemplu o calotă lipsă întreagă) e marcat ca extrapolat și primește valoarea cea mai mare a regiunii lui; de la ~25 mm
în sus, valorile se sprijină pe puține cranii și nu sunt de încredere în niciun sens (pe față, celula de 30–45 mm e
3,1 mm, după ce cranii de test au os atât de departe; cu modelul de dinainte era 26,6 mm, de la un singur craniu). Zonele reconstruite sunt ipoteze plauzibile, nu observații; raportul le ține
separat de osul original.

**Testul de ascundere (comandă locală).** Cifrele de mai sus pentru specimen vin dintr-un test de ascundere: os real
de la joncțiunea maxilar–zigomatic (și o bandă de control) e ascuns, prezis cu completarea cu model a programului și
comparat cu osul ascuns. Testul se poate rula din nou după orice schimbare, pe aceleași puncte și cu aceeași regulă:

```
python -m craniorecon.benchmark --set <folderul setului> --out <folder nou> --procese 3 [--compara <folderul unei rulări anterioare>]
```

Dă eroarea pe bandă și sămânță și acoperirea incertitudinii afișate; `--compara` aplică regula de adoptare față de o
rulare anterioară (fiecare sămânță mai bună la joncțiune, banda de control nu mai rea, stabilitate între semințe).
Durează ~8 min cu 3 procese, ~3 min cu `--rapid` (banda joncțiunii, o sămânță; o verificare rapidă, nu poate decide).
Fiecare potrivire e media a 5 trageri de puncte, ca în program, dar sămânța de test s folosește tragerile s, s+3, s+6, …
(sămânța 0: 0, 3, 6, 9, 12, nu 0–4 ca în program), ca semințele să nu-și împartă tragerile. Evaluează modelul potrivit și
suprafețele racordate (cu și fără morph) pe craniul tăiat, nu fuziunea voxel. E legat de un singur specimen: setul
(craniul și benzile lui ascunse) e privat și nu face parte din acest depozit, iar o comandă care să facă un set din alt
specimen nu există încă; formatul setului e descris în `craniorecon/benchmark.py`. Testul lent din
`tests/test_benchmark.py` îl rulează când `CRANIO_BENCHMARK_SET` arată spre un set.

## Limite

- Scanările de suprafață nu au culoare: colorațiile, arderea și culoarea marginilor de fractură (criteriul principal
  peri- vs postmortem) se evaluează pe os. Rezultatele screening-ului sunt semnalări, nu diagnostice.
- Sexul și vârsta nu se estimează automat; le introduce observatorul.
- Completarea reflectă variația populației MUG500+ (CT moderne); zonele îndepărtate de os au incertitudine mai mare.
- Trăsăturile nonmetrice și macromorfoscopice rămân în Osteoware.

## Licență și surse

craniorecon e open source, sub **[licența Apache 2.0](LICENSE)**. Datele incluse își păstrează licențele – vezi
[NOTICE](NOTICE) și [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md):

- **MUG500+** – Li et al. (2021), Data in Brief 39:107524, [doi:10.1016/j.dib.2021.107524](https://doi.org/10.1016/j.dib.2021.107524);
  set de date [doi:10.6084/m9.figshare.9616319](https://doi.org/10.6084/m9.figshare.9616319), **CC BY 4.0**. Modelul
  statistic și specimenul demonstrativ derivă din el.
- **BodyParts3D**, © The Database Center for Life Science, licențiat **CC Attribution 4.0 International**.
- **Osteoware** (Smithsonian Institution, NMNH) – nu e inclus; craniorecon citește tabelele de coduri din instalarea
  ta și scrie CSV-uri cu numele lui de câmp.
- Metoda modelului statistic urmează **scalismo** / Gaussian Process Morphable Models (Lüthi et al. 2018),
  reimplementată în Python (fără cod scalismo), inclusiv augmentarea modelului PCA cu nucleu gaussian.
- Biblioteci Python: numpy, scipy, open3d, pyvista, VTK, PySide6 (LGPL-3.0), matplotlib, scikit-image, libigl;
  opțional pynrrd, pycpd, pymeshlab (GPL-3.0, doar pentru construirea de modele noi).
