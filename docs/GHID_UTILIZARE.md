# craniorecon – ghid de utilizare

Interfața e disponibilă în **română și engleză** (butonul 🌐 din bară; programul repornește în cealaltă limbă). Tot ce produce programul – interfață, jurnal, raport HTML/PDF, comentarii CSV – urmează această alegere.

**Pornire:** dublu-clic pe `porneste_gui.bat` (Windows). La prima pornire pregătește singur mediul Python (`.venv`, aprox. 1 GB de pachete, 5–15 minute, o singură dată). Alternativ, din terminal:

```powershell
.venv\Scripts\python -m craniorecon.gui
```

Programul pornește **fără niciun specimen încărcat**. În panoul din dreapta alegi:
- **Specimen nou:** craniul (obligatoriu), mandibula (opțional) și **orientarea**, apoi **▶ Deschide specimenul** (~1 min).
  - **Unitățile** (mm, cm sau m): *auto* le deduce din mărimea obiectului (un os plauzibil are 25–400 mm) și arată sub fișier ce a găsit. Dacă mărimea se potrivește cu mai multe unități (de exemplu un fragment de 30 mm sau un craniu de 300 mm scris în cm), programul nu ghicește: alegi unitatea înainte de deschidere. Totul se convertește în mm; fișierele salvate revin în unitățile și coordonatele fișierului tău.
  - **Orientarea:**
    - **„aliniază automat”** (implicit): pentru orice fișier, în orice poziție. Craniul se potrivește pe modelul statistic de formă pornind din 84 de orientări, iar potrivirea robustă merge și pe cranii parțiale (de exemplu, fără calotă). Jurnalul arată calitatea potrivirii; peste ~4 mm scrie „NESIGURĂ”, iar atunci verifică orientarea.
    - **„deja aliniat”**: fișierul e deja aliniat anatomic, în cadrul LPS (ca `CRANIU-ALINIAT.PLY`) sau RAS.
  - După deschidere, verifică orientarea cu vederile standard, apoi reglează planul cu markerii, în pasul 1.
  - Mandibula importată ulterior folosește implicit aceleași coordonate ca specimenul (același scanner sau export).
- **📂 Deschide o sesiune salvată…:** un folder salvat cu 💾. Programul redeschide singur fișierele din care a fost făcut (`sesiune.json`), apoi markerii, planurile, rezultatele și poziția mandibulei.
- **Recente:** dublu-clic redeschide un specimen.

Poți încerca programul cu specimenul demonstrativ `examples/demo_cranium_MUG500_A0277.ply` (un craniu MUG500+ din care s-au eliminat regiuni).

**🆕** sau **📥 Craniu…** din bară, cu un specimen deschis, întreabă dacă fișierul e *un specimen nou* sau *o versiune a craniului deschis* (de exemplu, cel completat).

**Fără mandibulă**, pașii Mandibulă și Articulare arată un buton **📥 Importă mandibula…**. Ceilalți pași (oglindirea craniului, completarea, raportul) merg și fără ea. Planul inițial se calculează din simetria craniului aliniat.

![start](screenshots/ro/01_start.png)

![fereastra](screenshots/ro/06_report_bones.png)

## Așezarea ferestrei

- **Stânga:** imaginea 3D.
- **Sus, două bare de unelte:**
  - prima: import, sesiune, salvare, ↶ anulează / ↷ refă, vederile standard, temă, scurtături, jurnal;
  - a doua: craniu / mandibulă (vizibil, opac / transparent), transparență, etichete markeri, ✋ mută cu mouse-ul.
- **Dreapta, cei 6 pași de lucru:** **Craniu → Mandibulă → Articulare → Completare → Segmente → Raport**. Lângă fiecare pas, o pictogramă arată starea: ✓ verde = gata, punct albastru = pasul curent, cerc gri = de făcut. Fiecare pas începe cu o instrucțiune scurtă; **detalii ▾** deschide explicația completă.
- **Jos:**
  - **jurnalul** (Ctrl+J îl ascunde sau îl arată);
  - **bara de stare**: în timpul unei operații lungi apar timpul scurs, o bară de progres și butonul **⏹ Oprește**. Oprirea are loc la următorul pas sigur: un calcul numeric în curs se termină întâi.
- **Tema** luminoasă sau întunecată (🌓, Ctrl+Shift+L) se păstrează între porniri.

### Anulare și scurtături

**Ctrl+Z / Ctrl+Y** anulează / refac (până la 60 de pași): markerii, planurile, zonele de excludere și poziția mandibulei (aliniere, închidere automată, ajustări, mutări cu mouse-ul). Nu se anulează calculele mari (oglindirea, completarea): se refac cu butonul lor. Importul unui os golește istoricul.

| Scurtătură | Acțiune |
|---|---|
| Ctrl+1 … Ctrl+6, Ctrl+0 | vederi: anterior, dreapta, stânga, superior, inferior, posterior; încadrează tot |
| Alt+1 … Alt+6 | pașii 1–6 |
| Ctrl+Z / Ctrl+Y | anulează / refă |
| Ctrl+T / Ctrl+Shift+T | craniu / mandibulă transparent |
| Ctrl+M, Esc | mută cu mouse-ul / ieși din mod |
| Ctrl+I / Ctrl+Shift+I | importă craniu / mandibulă |
| Ctrl+O / Ctrl+S | încarcă sesiune / salvează tot |
| Ctrl+J, F1 | jurnal; lista scurtăturilor |

![tema întunecată](screenshots/ro/08_dark_theme.png)

## Navigare 3D

| Acțiune | Comandă |
|---|---|
| Rotire | clic-stânga + trage |
| Deplasare | Shift + clic-stânga + trage |
| Zoom | rotița mouse-ului |
| Vederi standard | butoanele de sus: Anterior, Dreapta, Stânga, Superior, Inferior, Posterior |
| Acțiunea modului curent | **clic-dreapta pe os** (plasează markerul selectat sau adaugă o zonă de excludere) |

**Culori**

| Element | Culoare |
|---|---|
| Os original | bej (craniu) / mov deschis (mandibulă) |
| Imaginea în oglindă | albastru transparent |
| Markeri mediani | galben |
| Markeri bilaterali | verde (stânga) / roșu (dreapta) |
| Marker neutilizat | gri |
| Marker selectat | cyan |
| Zone de excludere | sfere roșii transparente |
| Plan de simetrie | portocaliu (craniu) / violet (mandibulă) |

## Fișiere, transparență și mutare cu mouse-ul (barele de sus)

**Ce fișiere sunt încărcate.** Rândul „Fișiere: craniu = … · mandibulă = …” arată mereu ce mesh-uri vezi.

**📥 Craniu… / 📥 Mandibulă…** (import) înlocuiesc osul respectiv cu alt fișier (`.ply`, `.obj`, `.stl`, `.off`). De exemplu, craniul completat și mandibula din `results/06_complet/`.
- După alegerea fișierului se cere cadrul de coordonate. Implicit e **cadrul fișierului aliniat** (ca `CRANIU-ALINIAT.PLY`), în care salvează programul tot. Alternativa e RAS.
- Craniul și mandibula rămân **obiecte separate**: le poți ascunde, face transparente sau muta independent. Dacă fișierul are culori (de exemplu, proveniența: original / oglindit / model), sunt afișate.
- Mandibula importată apare **exact unde o pune fișierul**: poziția ei de lucru se resetează la cea din fișier.
- Markerii, planul și zonele de excludere se păstrează. Un rezultat vechi de oglindire sau de completare se renunță, pentru că nu mai corespunde osului nou.

**Opac / transparent.** Lângă bifele *craniu* și *mandibulă* e câte un buton care comută osul între opac și transparent. Cursorul **transparență** reglează cât de transparent e osul marcat „transparent”. Util ca să vezi condilul în fosă sau contactul dinților prin craniu.

**✋ Mută cu mouse-ul.** Cât timp butonul e apăsat:
- **clic-stânga + trage** mută osul ales (mandibula sau craniul), în loc să rotească imaginea. Rotița face în continuare zoom.
- Mișcarea e o **translație**, pe o singură axă a craniului (**stânga–dreapta**, implicit; sus–jos; anterior–posterior) sau liber în planul ecranului.
- Alege o vedere în care axa se vede pe ecran: pentru stânga–dreapta, vederea Anterior sau Superior. Din vederea laterală, stânga–dreapta e „în adâncime” și nu se mișcă nimic.
- Lângă buton se afișează deplasarea, în mm, în cadrul craniului.
- La eliberarea mouse-ului, poziția nouă a mandibulei față de craniu se păstrează. Se salvează cu 💾 și reface harta de conflicte din tab-ul 4, dacă e afișată.
- **Craniul rămâne cadrul de referință** (cadrul tău aliniat). Când „muți craniul”, programul mută de fapt mandibula invers și camera odată cu ea: pe ecran se mișcă doar craniul, iar fișierele salvate rămân în cadrul aliniat.
- Pentru rotații (închidere, ruliu), folosește ajustarea manuală din tab-urile 3 și 4. Apasă din nou butonul ca să revii la rotirea imaginii.

![import și transparență](screenshots/ro/02_specimen_opened.png)

## Tab 1: Craniu și tab 2: Mandibulă

Fiecare piesă are **propriul plan de simetrie**. Mandibula nu se mai oglindește față de planul craniului.

1. **Sugerează automat.** Pune markeri pe profilul planului curent. Sunt doar puncte de pornire: stau deja pe plan, deci nu aduc informație nouă până nu îi muți.
2. **Mută markerii pe reperele anatomice reale.** Selectează rândul în tabel, bifează modul *Plasează marker* și dă **clic-dreapta** pe os. Selecția trece automat la următorul marker neplasat.

   **Craniu** – plasează cât mai mulți markeri mediani bine răspândiți: glabella, nasion, bregma și lambda (la intersecția suturilor), opisthocranion, inion, spina nazală anterioară, prosthion (între incisivii centrali), foramen incisiv, staphylion.

   **Mandibulă** – infradentale (între incisivii centrali inferiori), pogonion, gnathion, menton, spina mentalis (pe fața linguală).

   **Perechi bilaterale** (orbitale, frontomalare, ectomalare, cuspid M1, foramen mentonier, gonion) – se plasează doar dacă **ambele** părți sunt originale. Contribuie la plan prin mijlocul perechii și prin direcția stânga–dreapta.
3. **Debifează** (coloana *Folosit*) markerii nesiguri, de exemplu pe zone erodate.
4. **Calculează planul din markeri.** Coloana *Rezid. mm* arată distanța fiecărui marker față de plan; peste 2 mm apare cu roșu. Un reziduu mare înseamnă un marker plasat greșit sau o asimetrie reală.
   - Opțiunea *regularizare spre planul inițial* evită salturi când sunt puțini markeri.
   - Sub plan apare **incertitudinea**: cât se mută imaginea în oglindă a unui punct îndepărtat (condilul la mandibulă, punctul cel mai lateral la craniu) dacă markerii se mișcă cu zgomotul obișnuit de plasare (p50 / p95). E doar eroarea întâmplătoare. O eroare sistematică (marker pe alt reper, plan inițial greșit) nu apare aici.
   - La mandibulă apare și **sensibilitatea la planul inițial**: cât se mută condilul oglindit între planul cu regularizare și cel fără. Peste ~3 mm, markerii simfizei nu fixează singuri rotația planului: o fixează planul inițial, care e arbitrar. Folosește atunci fosele (mai jos).

   **Fosele mandibulare (când mandibula e parțială).** Markerii simfizei acoperă ~15 mm, iar condilul e la ~100 mm în spate, deci rotația planului mandibulei rămâne nedeterminată. Constrângerea cu fosele o fixează:
   1. Pe craniu, plasează **Fosa mandibulară – centru** (centrul concavității glenoide, între marginea medială și cea laterală). O parte ajunge; cu ambele, programul folosește media și arată asimetria. Pe un craniu complet folosește fosele reale. Pe un craniu completat de model, folosește fosele prezise.
   2. Pe mandibulă, **Sugerează automat** calculează **Capul condilian – centru** pe partea păstrată. Verifică-l și mută-l dacă nu stă pe centrul capului. Markerii de tip *referință* nu intră direct în plan.
   3. Bifează *constrânge cu fosele mandibulare ale craniului* și alege σ: ~1.8 mm pentru fose reale, ~2.5 mm pentru fose prezise de model. Apoi **Calculează planul**. Centrul condilului va sta la aceeași distanță de plan ca centrul fosei față de planul craniului, iar regularizarea nu mai trage planul.
   4. Citește raportul, dar ține cont de un lucru: cu markeri doar pe simfiză, lățimea dintre condili iese **prin construcție** de două ori distanța fosei. Raportul nu are cum să verifice fosa. Simfiza nu fixează rotația, deci acceptă orice distanță aproape fără cost. Pe datele din *New folder*, o schimbare de 4 mm a distanței a mutat RMS-ul markerilor cu doar 0.08 mm. Un reziduu mic al pârghiei sau un RMS neschimbat **nu** dovedesc potrivirea. Singurele verificări reale sunt asimetria dintre cele două fose (când le plasezi pe amândouă) și o pereche bilaterală autentică pe mandibulă.

   Asocierea centrul fosei – centrul capului condilian nu a fost validată pe cranii de referință, de aceea σ e larg. Lățimea dintre condili devine practic de două ori distanța fosei, deci calitatea acestui marker decide rezultatul.

   **Plasare repetată (runde oarbe).** Pentru incertitudinea reală a plasării tale: **Începe o rundă**. Pozițiile anterioare se ascund și plasezi din nou fiecare marker de la zero. **Închide runda**: poziția fiecărui marker devine media rundelor, iar coloana *Sursă* arată `manual ×n (±SD)`. Abaterea comună a rundelor înlocuiește valoarea presupusă de 0.5 mm în incertitudinea planului. Cât timp runda e deschisă, planul nu se calculează și runda nu se salvează. 2–3 runde la câteva ore distanță sunt suficiente. Rundele reduc eroarea întâmplătoare; fosele reduc eroarea sistematică de rotație. Sunt complementare.
5. **Arată imaginea în oglindă.** Verifică vizual că imaginea în oglindă cade peste osul original pe linia mediană: dinții, simfiza, nasul.
6. **Zone de excludere.** Bifează modul *Zonă de excludere*, alege raza și dă clic-dreapta. În interiorul sferei nu se adaugă os oglindit. Folosește-le acolo unde oglinda ar **dubla** structuri existente: dinți maxilari decalați, segmentul mandibular care trece de linia mediană.
7. **Parametri**

   | Parametru | Ce face |
   |---|---|
   | prag lipsă | Os oglindit mai aproape de atât de osul original e tratat ca asimetrie, nu ca lipsă. Mărește-l (4–6 mm) dacă apar dublări. |
   | filtru radial (doar craniu) | Respinge osul oglindit dacă pe aceeași rază, pornind din centrul neurocraniului, există os original. |
   | voxel | Rezoluția volumului de lucru. |

8. **Rulează oglindirea.** Butonul **▶ Rulează oglindirea** e sus în fiecare tab, sub instrucțiuni, și încă o dată la baza panoului (derulează în jos). Durează ~3–5 min pentru craniu și ~30 s pentru mandibulă. Rezultatul apare colorat: bej = original, albastru = adăugat. Dacă nu e bun, adaugă zone sau mută markeri și rulează din nou.

## Tab 3: Articulare (după oglindirea ambelor piese)



1. **Aliniază planul mandibulei cu planul craniului.** Fixează poziția laterală, ruliul și girația mandibulei completate.
2. **Închidere automată (ocluzie).** Rotație în jurul condilului și retragerea condilului, până la contactul dinților. Durează ~3 min.
3. **Ajustare manuală**: închidere (°), ruliu (°, stânga jos +), anterior/posterior, sus/jos, lateral (mm), apoi *Aplică ajustarea*.
4. **Evaluează ocluzia** afișează:
   - procentul de cuspizi în contact;
   - cel mai mic decalaj;
   - penetrarea (cu roșu dacă depășește 1,5 mm);
   - poziția condilului în cadrul craniului.

## Tab 4: Completare (zonele care lipsesc pe ambele părți)

Se face după oglindire. Modelul statistic livrat (referința A0225, ~440 de cranii MUG500+) e suficient; completarea din șabloane și construirea altor modele cer biblioteca MUG500+ (vezi README).

![completare](screenshots/ro/03_completion.png)

**Referința modelului** (sus în tab, butonul **Referința modelului…**)
- Toate craniile bibliotecii se aduc în corespondență pe forma unui craniu de referință.
  - **Ce lipsește din referință, modelul nu poate reconstrui pe niciun specimen.** De exemplu, dacă arcada zigomatică a referinței e ruptă chiar în CT, modelul n-o va reface niciodată.
  - Ce are referința în plus (mandibulă, vertebre), modelul prezice și el.
- Fereastra listează craniile bibliotecii cu indicatori automați:
  - potrivirea cu specimenul;
  - continuitatea arcadei stângi și drepte;
  - mandibulă sau coloană atașată;
  - lipsuri pe o singură parte (verificare de simetrie).

  Bifa *doar fără probleme* le filtrează. Clic pe un rând arată craniul în verde transparent; verifică-l vizual.
- Modelul depinde **doar de referință**, nu de specimen:
  - **Construiește modelul** rulează o singură dată pe referință, ~45 min, într-un proces separat; interfața rămâne utilizabilă.
  - La final, referința devine activă; data viitoare modelul se încarcă imediat.
  - **Folosește referința selectată** comută pe un model deja construit.
  - Un model e utilizabil doar dacă cel puțin 400 de cranii ale bibliotecii trec controlul corespondențelor. Altfel coloana *Model* arată „nefolosibil” cu numărul lor, iar referința nu poate fi aleasă. Dacă ajunge totuși activă, completarea, segmentarea automată a oaselor, analiza antropologică și alinierea automată se opresc cu motivul în jurnal: biblioteca nu se potrivește pe ea (ex. A0471, 1 din 464).
- După completare, dacă modelul are os doar pe o parte (semn de defect al referinței), eticheta rezultatului arată un avertisment cu regiunea.

**Recomandat: model statistic de formă.** Este opțiunea implicită din *geometrie*.
- Nu cere clasarea: apasă direct **▶ Completează** (~4–5 min). Dacă ai încărcat clasamentul, se folosește specimenul salvat atunci; altfel, sesiunea curentă.
- Modelul e media a 5 potriviri, fiecare pe altă tragere de puncte de pe os (semințele 0–4). O singură tragere ține și de noroc: pe un specimen de test, media a redus la jumătate variația de la o tragere la alta, fără să schimbe precizia. Aceeași sesiune dă același rezultat la fiecare rulare.
- Forma completată e cea mai probabilă dintre variațiile reale ale celor ~440 de cranii, potrivită doar pe osul tău. Referința implicită e A0225. Modelul A0225 are în plus deformări netede mici (moduri de nucleu gaussian, pe ~30 mm), care îl lasă să urmeze osul tău acolo unde diferă de craniile moderne: la joncțiunea maxilar–zigomatic a unui specimen medieval, eroarea mediană a scăzut de la 0,98 la 0,69 mm. Dacă alegi altă referință, primește aceleași moduri K30, dar netestate pe ea: eticheta de lângă „Referința modelului…” arată „parametri comuni, netestate pe această referință”, iar după completare jurnalul te avertizează.
- Incertitudinea afișată e **eroarea așteptată din validare** (p95), pe regiune și pe distanța față de osul păstrat: ~2,5–4 mm lângă os, până la ~10 mm pe față la 10–20 mm de el. De la ~25 mm în sus, valorile nu sunt de încredere, în niciun sens. Incertitudinea nu mai crește când potrivirea pe os e slabă.
- De ~2 ori mai precis decât șabloanele deformate (vezi validarea din README).

**Alternativ, din șabloane** (pașii de mai jos):

1. **Clasează biblioteca** (~8 min). Fiecare craniu de referință e aliniat (poziție, rotație, scară) și apoi deformat neliniar (CPD) **doar pe osul tău existent**. Zonele lipsă urmează deformarea.
   - Tabelul e ordonat după **Formă mm**, potrivirea înainte de deformare, adică asemănarea reală de formă.
   - Butonul **Încarcă clasamentul anterior** reia clasarea salvată, fără s-o mai rulezi.
2. **Verifică șabloanele.** Clic pe un rând afișează șablonul deformat în verde transparent. Bifează șabloanele de folosit; **Bifează primele K** le alege automat pe cele mai bune.
3. **Geometria.** Opțiuni:

   | Opțiune | Ce face |
   |---|---|
   | **model statistic de formă** – implicit | Vezi mai sus. Nu folosește tabelul. |
   | **șablonul central (medoid)** | Craniul cel mai „tipic” dintre cele bifate. Oasele subțiri (arcade zigomatice, pereți) rămân intacte. |
   | **șablonul selectat în tabel** | Alegi tu craniul sursă. |
   | **vot majoritar** | Pierde oasele subțiri când șabloanele nu se suprapun exact. |

   Incertitudinea se calculează mereu din **toate** șabloanele bifate.
4. **Zone de excludere.** Bifează *Zonă de excludere* și dă clic-dreapta pe o zonă nedorită (de exemplu o „aripă” cu incertitudine mare). Rulează din nou.
5. **▶ Completează** (~1–2 min). Rezultatul apare colorat: bej = original, albastru = oglindit, **verde = din șabloane**. Bifa **hartă de incertitudine** arată mov ≈ 0 mm până la galben ≥ 5 mm.
6. **Punte calotă** (implicit 6 mm) închide fâșiile înguste rămase pe linia mediană a calotei, de până la 12 mm.
7. **Completare integrală.** Bifa *model statistic: completează integral, și lângă mandibulă* e activă implicit.
   - Modelul are doar craniul, fără mandibulă proprie, deci craniul se completează independent de poziția mandibulei.
   - Debifat, se păstrează regula veche: os nou doar la 3–12 mm de mandibulă.
   - **Racordează sursa la osul păstrat** (experimental, debifat implicit; model statistic și șabloane).
     - Modelul potrivit nu stă niciodată exact pe osul tău: abaterea e de câteva zecimi de mm în medie și de câțiva mm local.
     - De aceea osul adăugat poate începe cu o treaptă la marginea defectului, sau ca un al doilea perete lângă osul păstrat.
     - Cu bifa activă, înainte de fuziune sursa e lipită pe osul păstrat acolo unde îl acoperă: doar pe normală, maximum 2 mm. Deplasările mai mari sunt tratate ca nepotriviri și ignorate.
     - Corecția se stinge treptat în defect, pe ~12 mm, deci mijlocul unui defect mare păstrează forma modelului.
     - Nu are reguli pentru un anumit os: funcționează pentru orice os sau porțiune lipsă.
     - Hărțile de incertitudine au fost validate fără racordare.
   - **Morph pe osul păstrat** (experimental, debifat implicit; include racordarea).
     - Pentru abateri prea mari pentru racordare: de ex. un model a cărui față stă cu 5–7 mm mai în față decât un maxilar real mai plat, deși orbitele se potrivesc.
     - Sursa e deformată pe osul păstrat acolo unde abaterea e coerentă: se potrivește (la ≤ 2 mm) cu vecinii pe o rază de 6 mm. O groapă izolată sau cealaltă tablă a osului sunt ignorate.
     - Restul sursei (ex. zigomaticul) urmează lin și nu se mișcă mai mult decât osul de care e prins; corecția se stinge în defect pe ~30 mm.
     - Cei doi pereți ai unui os subțire (arcada zigomatică, tablele calotei, pereții sinusurilor) sunt legați prin grosimea osului și se mișcă împreună, ca osul să nu se subțieze.
     - Validare pe 6 cranii × 8 tipare de defect, cu adevăr cunoscut: la defectele feței (maxilar, zigomatice) acuratețea osului adăugat s-a îmbunătățit în 6 din 6 cranii (mediana 1.06 → 0.98 mm cu ambele zigomatice lipsă, 1.42 → 1.31 mm cu maxilarul lipsă); cusătura s-a îmbunătățit la toate tiparele, iar completitudinea a rămas practic aceeași în mediană (cel mult 1.5 puncte procentuale; la câte un craniu până la 4).
     - La găuri mici izolate mediana se îmbunătățește puțin, dar abaterile cele mai mari cresc.
     - Hărțile de incertitudine au fost validate fără morph.
   - **Netezire locală a cusăturii** (debifat implicit): netezire Taubin (nu micșorează osul) a osului adăugat aflat la ≤ 3 mm de osul păstrat; osul păstrat nu se mișcă. Lustruiește trecerea, dar nu corectează o treaptă mare; pentru asta e racordarea.
8. **Mandibula față de craniul completat** (grupul de sub rezultat). Bifează **hartă de conflicte pe mandibulă**. Craniul devine semitransparent, iar mandibula se colorează:

   | Culoare | Semnificație |
   |---|---|
   | roșu | intră în os mai adânc decât eroarea așteptată a osului din zona respectivă (0,5 mm pentru os original sau oglindit; eroarea din validare, ~2–4 mm, pentru os reconstruit) |
   | portocaliu | intră în os, dar în marja de eroare: poate fi eroarea modelului |
   | galben | contact, sub 1 mm |
   | mov | liber |

   - Sub hartă apare un rezumat pe zone: condil stânga/dreapta, coronoid stânga/dreapta (față de arcadele zigomatice reconstruite), restul mandibulei.
   - **Repoziționare:** închidere, **ruliu** (stânga jos +), anterior/posterior, sus/jos, lateral. Apoi **Aplică și reevaluează**; harta se recalculează (~10 s). Ajustările din tab-ul 3 actualizează și ele harta, dacă e afișată.
   - Ocluzia (contactul dinților) se evaluează în tab-ul 3, cu **Evaluează ocluzia**.

   
9. **Două variante ale craniului completat.** Oglindirea și completarea lucrează pe volum (voxeli), care refac și osul original ușor netezit (structurile subțiri – dinți, pereții orbitei, oasele nazale – se pot subția sau îngroșa). De aceea programul face și un **craniu hibrid**: scanarea ta originală **exact cum e** plus doar osul adăugat, fiecare vertex marcat *observat* / *oglindit* / *model*. Jurnalul arată aria fiecărei părți și cât se abate varianta închisă (voxeli) de la osul original (de exemplu > 1 mm pe ~4–5% din suprafață).
10. **💾 Salvează craniul completat** scrie în `results/06_complet/<specimen>/`:
    - `craniu_complet_cadru_aliniat.ply` – craniul **hibrid** (pentru măsurători și afișare; nu e etanș: rămâne o cusătură de ~0,6 mm unde osul adăugat întâlnește osul original);
    - `craniu_complet_inchis_cadru_aliniat.ply` – varianta **închisă** din voxeli (etanșă: imprimare 3D, volume);
    - `provenienta_per_vertex.npy` – proveniența fiecărui vertex al craniului hibrid (0 observat, 1 oglindit, 2 model) și `incertitudine_hibrid_mm_per_vertex.npy` – eroarea lui așteptată per vertex (0 pe osul original);
    - mandibula **în poziția curentă** și varianta combinată, incertitudinea per vertex a variantei închise, parametrii, poza mandibulei și rezumatul conflictelor (`completare.json`, cu abaterea variantei închise și aria pe proveniență).

**Reguli automate de siguranță la transplant:**
- osul existent nu se modifică și nu se acoperă;
- nu se ia os de sub baza craniului (coloana șablonului);
- la completarea din șabloane (și la modelul statistic, dacă debifezi completarea integrală), nu se ia os de lângă mandibula ta: 12 mm sub nivelul condilului (ramul și coronoida șablonului) și 3 mm deasupra lui, ca fosa glenoidă să se poată reconstrui;
- nu se ia os mai departe de 30 mm de osul existent.

## Pasul 5: Segmente (oase pe suturi, leziuni, deteriorări)

Împarți suprafața originală în regiuni: **oase** delimitate pe suturi (coronală, sagitală, lambdoidă, scuamoasă…) sau **zone** (leziune / patologie, deteriorare tafonomică, altă zonă). Fiecare segment are tip, os, latură, culoare și aria în cm².

1. **▶ Segmentare automată a oaselor** (~1 min, doar craniul). Atlasul BodyParts3D, potrivit pe modelul statistic și pe specimen, dă câte un segment pe os (și pe latură, la oasele perechi). E un punct de plecare: granițele sunt aproximative (câțiva mm până la ~1 cm față de suturi) și le corectezi tu. La mandibulă, **Tot osul = un segment**.
2. **Alegi un segment** în tabel (sau **+ Segment…**: tip, os, latură), apoi o **unealtă**. Unealta se aplică cu **clic-dreapta** pe os, iar clic-stânga rotește în continuare imaginea:
   - **Pensulă / Radieră:** clic-dreapta + trage; raza se reglează (mm). Se colorează doar foaia lovită (tabla externă), nu și cea internă de dedesubt.
   - **Lasou:** clic-dreapta + trage un contur pe ecran. Se iau fețele din contur, implicit doar cele vizibile.
   - **Linie pe sutură:** clic-dreapta pe puncte succesive de-a lungul suturii. Între puncte, linia urmează drumul cel mai scurt pe os. **Închide linia** unește ultimul punct cu primul; **Linie nouă** începe alta; **↶ ultimul punct**; **Șterge liniile**.
   - **Umple:** clic-dreapta într-o regiune. Se trece în segmentul ales tot ce e legat de punct, are aceeași etichetă și nu trece peste linii. Exemplu: trasezi lambdoida peste segmentul „parietal” și umpli partea de sub ea cu „occipital”. Dacă umplerea ar acoperi peste 60% din piesă (linie neînchisă), nu se aplică.
3. **Esc** revine la navigare. Totul se anulează cu **Ctrl+Z**. Segmentele se salvează cu sesiunea (💾): `segmente_craniu.npz/.json`, `segmente_mandibula.npz/.json`.

**În raport:**
- inventarul folosește segmentele de tip os acolo unde există (coloana „Păstrat” arată „seg.”). Procentul e partea din suprafața osului, în modelul potrivit pe specimen, acoperită de segment. Se ia cea mai bună dintre toate suprafețele și tabla externă, deci un os colorat doar din exterior contează complet;
- **↻ Inventar din segmente** recalculează rapid după ce modifici segmentele;
- raportul exportat are o secțiune „Segmente”, cu tabel și imagini.

![segmente](screenshots/ro/05_segments.png)

## Pasul 6: Raport (inventar, patologii, tafonomie)

Totul se calculează **doar pe osul original** (scanarea), niciodată pe oasele reconstruite. Programul semnalează, iar observatorul decide.

1. **Identificare:** cod specimen, individ, observator, sit, sex și vârstă (estimările tale).
2. **▶ Analizează osul original** (~2 min; prima dată ~1 min în plus, pentru etichetarea oaselor):
   - **oasele** se identifică prin atlasul BodyParts3D (oase individuale), deformat o singură dată pe modelul statistic al referinței active și apoi transferat pe specimen;
   - **inventarul** = cât din suprafața fiecărui os e acoperită de scanare, convertit în codurile Osteoware (1 > 75%, 2 = 25–75%, 3 < 25%, 0 absent). Fosa mandibulară e regiunea temporalului de deasupra condilului. Mandibula se compară cu propria imagine în oglindă;
   - **screening pe calotă:**
     - depresiuni și elevații locale, față de o suprafață netedă potrivită pe un inel de 5–15 mm. Liniile de sutură deschisă se elimină automat;
     - zone rugoase sau poroase (~1 mm) și acoperișul orbitelor;
     - **grosimea calotei** (rază de la tabla externă la cea internă) și zonele îngroșate;
     - **marginile de fractură**: lungime, grosime, unghiul față de tabla externă, rugozitate, cu o clasificare orientativă (postmortem / posibil perimortem / nedeterminat).
3. **Hartă pe craniu:** oase, abateri locale, rugozitate, margini de fractură, grosimea calotei, fiecare cu legendă. Candidații apar numerotați pe craniu.
4. **Candidați:** clic pe rând duce camera la candidat. Pentru fiecare: **✓ Confirmă / ✕ Respinge**, codul Osteoware (din tabelele Osteoware, cu sugestia automată preselectată) și o notă. **Următorul ▸** trece la candidatul următor.
   - **Segmentele tale de tip „leziune”** (pasul Segmente) apar aici ca *leziune (segment)*, implicit confirmate. Osul (al segmentului sau, dacă lipsește, cel din atlas), latura, dimensiunea, aria și **aspectul** (tabla externă = ectocranian, tabla internă = endocranian) se calculează din segment. Tu alegi codul Osteoware.
   - **Segmentele de tip „deteriorare”** merg la tafonomie, în tabelul „Zone deteriorate” al raportului. În CSV-ul de tafonomie apar la comentarii, pentru că în Osteoware tafonomia se înregistrează pe individ, nu pe zonă.
   - După ce modifici segmentele, apasă **↻ Inventar din segmente**: reîmprospătează și lista.
5. **Inventar:** codurile automate se pot schimba din listă; în raport, cele schimbate apar „(modificat)”. Dentiția se descrie în câmpul de sub tabel.
6. **Craniometrie** (landmark-uri și măsurători de bază):
   - **Suprafața de măsurare** e craniul completat hibrid (pasul 4), dacă există, altfel craniul deschis. Lățimi ca ZYB sau XCB se pot lua astfel și pe un craniu fragmentar.
   - **Landmark-urile (25)**: g, n, b, l, op, o, ba, ns, pr și, pe ambele părți, eu, ft, zy, d, ec, marginile orbitei, al, ecm. Bifezi „clic-dreapta pe craniu plasează…”, selectezi rândul și dai clic-dreapta pe reper. Descrierea fiecăruia apare la trecerea mouse-ului peste rând.
   - **Sugerează (g, op, eu, zy)** propune automat aceste puncte, de verificat. **Preia din markerii planului** copiază g, n, b, l, op, pr din pasul 1.
   - **Sursa fiecărui landmark**, în trei clase: **verde = os original**, **albastru = os oglindit** (osul simetric al aceluiași individ), **portocaliu = os prezis de model** (cu incertitudinea lui).
   - **Măsurători** (nume Osteoware): GOL, XCB, ZYB, WFB, BBH, BNL, BPL, NPH, NLH, NLB, OBH, OBB (stânga, altfel dreapta), MAB, FRC/FARC, PAC/PARC, OCC/OARC. Arcurile urmează suprafața. Sursa unei măsurători (și a unui indice) e partea cea mai puțin sigură dintre punctele ei – la arcuri, tot drumul: *observat*, *din oglindire* sau *din model*. Comentariul din CSV listează măsurătorile din oglindire și din model.
   - **Indici:** cranian, orbital, nazal, facial superior.
7. **Tafonomie:** intemperizarea (Behrensmeyer), culoarea, colorațiile, aderențele, modificările culturale sau de curatoriat, deteriorările naturale, comentarii. Rezumatul automat al marginilor de fractură e afișat deasupra.
8. **📄 Exportă raportul** scrie în `results/10_raport/<numele fișierului craniului>/` (un folder pe specimen):
   - `raport.html`, cu imaginile incluse;
   - `raport.pdf`;
   - `inventar_osteoware.csv`, `patologii_osteoware.csv` (doar candidații confirmați) și `tafonomie_osteoware.csv`, cu numele de câmp Osteoware, de introdus manual în Osteoware;
   - `craniometrie_osteoware.csv` (câmpurile CranMetr; măsurătorile din reconstrucție sunt trecute la comentarii);
   - `landmarkuri_RAS.fcsv` (3D Slicer) și `landmarkuri_coordonate_fisier.csv` (în coordonatele și unitățile fișierului tău, de exemplu pentru programul de aproximare facială);
   - `stare_raport.json`, cu evaluarea ta, inclusiv landmark-urile, reîncărcată la următoarea pornire.

**💾 Salvează evaluarea** păstrează evaluarea fără export.

**Limite**
- Scanarea nu are culoare. Colorația marginilor de fractură (criteriul principal peri- vs postmortem), colorațiile și arderea le evaluezi tu, pe os.
- Porii mai mici de ~2× rezoluția scanării (0,2 mm) nu se văd.
- Candidații sunt semnalări geometrice, nu diagnostice.

## Reluarea unei sesiuni

Butonul **📂 Sesiune…** (sus, Ctrl+O) reîncarcă dintr-un folder salvat:
- markerii, planurile, zonele de excludere;
- poziția mandibulei;
- rezultatele oglindite, dacă folderul le conține.




## Salvare

Butonul **💾 Salvează** (Ctrl+S) scrie în folderul sesiunii: la prima salvare îl alegi (implicit `results/03_gui/`), iar o sesiune deschisă dintr-un folder se salvează tot acolo. Conținut:

| Fișier | Conținut |
|---|---|
| `markeri_*.json` | Markerii; se reîncarcă cu *Încarcă markeri…* |
| `markeri_*_RAS.fcsv` | Markerii pentru 3D Slicer (coordonate RAS) |
| `plan_*.json` | Planul, reziduurile, zonele de excludere, statistici |
| `craniu_cadru_aliniat.ply`, `mandibula_cadru_aliniat.ply`, `CRANIU_MANDIBULA_cadru_aliniat.ply` | Rezultatele, în cadrul fișierului tău aliniat |
| `articulare.json` | Poza mandibulei (matrice 4×4) |
| `sesiune.json` | Fișierele sursă (craniu, mandibulă) și transformarea lor în cadrul de lucru (orientare + unități): din el se redeschide sesiunea identic |

Rezultatele se scriu în coordonatele și unitățile fișierelor de intrare. Clasamentul șabloanelor, craniul completat și raportul au câte un folder pe specimen (`results/05_completare/specimene/<craniu>/`, `results/06_complet/specimene/<craniu>/`, `results/10_raport/<craniu>/`). Un clasament salvat se încarcă doar pentru specimenul pentru care a fost făcut.

## Limitări cunoscute

- Sugestiile automate de markeri sunt simple (extreme pe profilul median), deci trebuie verificate.
- Oglindirea și completarea lucrează pe volum (voxeli): suprafața adăugată e ușor netezită. Craniul hibrid păstrează scanarea originală exact; varianta închisă o refac din voxeli (abaterea ei apare în jurnal).
- Fosele glenoide lipsesc. Poziția condilului rezultă din ocluzie și din retragerea limitată, deci trebuie judecată anatomic de tine.
