# POC: Cross-Modal Brain Registration (MRI to PLI)

Dokument definiuje minimalny działający zakres prototypu (Proof of Concept), podział odpowiedzialności między dwie osoby oraz kontrakt danych wymagany do płynnego przejścia od Zadania 4 do dalszych etapów.

## 1. Cel projektu i założenia POC

* **Cel główny:** Opracowanie i ewaluacja pipeline'u rejestracji obrazów MRI do obrazów Polarized Light Imaging (PLI) o wyższej rozdzielczości na danych z Oxford Digital Brain Bank (minimum 1 próbka ludzkiego *corpus callosum*).
* **Cel POC (granica Zadania 4):** Potwierdzenie technicznej wykonalności rejestracji cross-modal (Rigid + Affine) na jednej wybranej próbce, w spójnym układzie współrzędnych fizycznych, z możliwością przeniesienia wyliczonej transformacji na oryginalne dane PLI w pełnej rozdzielczości.
* **Stack technologiczny (do potwierdzenia w Zadaniu 4A):**
  * [ ] SimpleITK
  * [ ] ANTsPy (`antspyx`)
  * Format roboczy obrazów: `.nii.gz` (z zachowanymi metadanymi `spacing`, `origin`, `direction`).

---

## 2. Podział zadań i harmonogram sekwencyjny

| Zadanie | Zakres | Właściciel | Skrypt / Artefakt | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Eksploracja Oxford Digital Brain Bank, wybór próbki (*corpus callosum*), analiza metadanych | Osoba 1 | `src/01_explore.py` | [ ] Do zrobienia |
| **2** | Preprocessing MRI i PLI, wybór kanału PLI, ujednolicenie układu współrzędnych | Osoba 1 | `src/02_preprocess.py` | [ ] Do zrobienia |
| **3** | Subsampling PLI do rozdzielczości zgodnej z MRI (minimum 3 poziomy) | Osoba 1 | `src/03_subsample.py` | [ ] Do zrobienia |
| **4A** | Bazowa rejestracja Rigid + Affine, zapis transformacji, aktualizacja `metadata_contract.json` | Osoba 1 | `src/04_baseline_reg.py` | [ ] Do zrobienia |
| **4B** | Odbiór POC, weryfikacja układu współrzędnych, parametryzacja pipeline'u | Osoba 2 | `src/04_baseline_reg.py` | [ ] Oczekuje na 4A |
| **5** | Rejestracja deformowalna (SyN / B-Spline), porównanie metryk cross-modal (MI, NMI, NCC) | Osoba 2 | `src/05_deformable.py` | [ ] Oczekuje |
| **6** | Niezależna walidacja ilościowa (landmarki, TRE, Dice, HD95, ASD) | Osoba 2 | `src/06_validate.py` | [ ] Oczekuje |
| **7** | Analiza wrażliwości (poziom subsamplingu, inicjalizacja, hiperparametry) | Osoba 2 | `src/07_sensitivity.py` | [ ] Oczekuje |
| **8** | Wizualizacje (overlays, checkerboards, kontury) i analiza przypadków błędnych | Osoba 2 | `src/08_visualize.py` | [ ] Oczekuje |

---

## 3. Wybrany zbiór danych (do uzupełnienia przez Osobę 1 w Zadaniu 1)

| Parametr | MRI | PLI (oryginał) | PLI (subsampled - baza POC) |
| :--- | :--- | :--- | :--- |
| **ID próbki / zasobu** | `TBD` | `TBD` | `TBD` |
| **Region anatomiczny** | Corpus callosum | Corpus callosum | Corpus callosum |
| **Format źródłowy** | `TBD` | `TBD` | `.nii.gz` |
| **Wymiary (px / vox)** | `TBD` | `TBD` | `TBD` |
| **Rozdzielczość (mm)** | `TBD` | `TBD` | `TBD` |
| **Wybrany kanał / kontrast** | `TBD` | `TBD` (np. transmittance / retardance) | Zgodny z oryginałem |
| **Stan wyrównania początkowego** | `TBD` | `TBD` | Wstępnie ujednolicony |

---

## 4. Kontrakt danych między Osobą 1 a Osobą 2

Aby uniknąć ręcznego przepisywania ścieżek i błędów skalowania, wszystkie artefakty przekazywane po Zadaniu 4A muszą spełniać poniższe zasady:

1. **Jednostki fizyczne:** Wszystkie obrazy w `data/processed/` oraz `data/subsampled/` zapisane są jako `.nii.gz` z poprawnym `spacing` w milimetrach.
2. **Nienaruszalność danych źródłowych:** Oryginalne PLI w pełnej rozdzielczości nie jest nadpisywane; transformacje muszą dać się nałożyć bezpośrednio na pełną rozdzielczość w przestrzeni fizycznej.
3. **Konwencja nazewnicza:**
   * Przetworzone MRI: `data/processed/{subject_id}_mri.nii.gz`
   * Przetworzone PLI (pełna rozdzielczość): `data/processed/{subject_id}_pli_{channel}_full.nii.gz`
   * Wersje subsampled: `data/subsampled/{subject_id}_pli_{channel}_scale_{factor}x.nii.gz`
   * Transformacje bazowe: `results/transforms/{subject_id}_rigid.tfm` oraz `{subject_id}_affine.tfm` (lub `.mat` dla ANTs)
4. **Centralny rejestr:** Wszystkie ścieżki, parametry subsamplingu i metadane są zapisywane w `metadata_contract.json`.

---

## 5. Kryteria odbioru POC (Handoff: Osoba 1 -> Osoba 2)

Zadanie 4A uznaje się za zamknięte, gdy spełnione są wszystkie poniższe warunki:

- [ ] Wybrana próbka *corpus callosum* z Oxford Digital Brain Bank ma udokumentowane wymiary i `spacing` w tabeli w sekcji 3.
- [ ] Pliki w `data/processed/` i `data/subsampled/` generują się deterministycznie po uruchomieniu skryptów `01`–`03`.
- [ ] Wygenerowano co najmniej 3 poziomy subsamplingu PLI do późniejszej analizy wrażliwości.
- [ ] Skrypt `src/04_baseline_reg.py` uruchamia się bez błędów i wykonuje rejestrację Rigid + Affine z miarą cross-modal (np. Mattes Mutual Information).
- [ ] Wyliczona transformacja została zaaplikowana testowo na PLI w wysokiej rozdzielczości bez utraty zgodności przestrzennej (brak obrotu o 90/180 stopni, brak błędnego przeskalowania).
- [ ] Zapisano co najmniej jeden obraz kontrolny (`results/figures/poc_overlay_check.png`) z nałożonym MRI i zarejestrowanym PLI.
- [ ] Plik `metadata_contract.json` jest wypełniony i zacommitowany w repozytorium.

---

## 6. Przepływ pracy w Git

* `main` — stabilna wersja projektu (mergowanie wyłącznie przez Pull Request po weryfikacji).
* `dev` — wspólna gałąź integracyjna.
* Gałęzie robocze Osoby 1: `feat/p1-task1-explore`, `feat/p1-task2-preprocess`, `feat/p1-task3-subsample`, `feat/p1-task4-poc`.
* Gałęzie robocze Osoby 2: `feat/p2-task4-setup`, `feat/p2-task5-deformable`, `feat/p2-task6-validation`, `feat/p2-task7-sensitivity`, `feat/p2-task8-visualization`.
* **Uwaga dotycząca dużych plików:** Katalogi `data/` i `results/transforms/` są wykluczone w `.gitignore`. Przekazanie paczki danych po Zadaniu 4A odbywa się przez dysk współdzielony lub skrypt pobierający z dokładną strukturą katalogów.

---

## 7. Rejestr decyzji technicznych i ryzyk

| Data | Decyzja / Ryzyko | Uzasadnienie / Plan mitygacji | Autor |
| :--- | :--- | :--- | :--- |
| `YYYY-MM-DD` | Wybór między 2D-to-2D (wybrany przekrój MRI) a 2D-to-3D | Do rozstrzygnięcia po inspekcji geometrii danych w Zadaniu 1 | Osoba 1 |
| `YYYY-MM-DD` | Wybór kanału PLI (transmittance vs retardance) | Zależy od widoczności granic *corpus callosum* względem kontrastu MRI | Osoba 1 |