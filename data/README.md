# Bundled Derived Datasets: Provenance, Attribution, and Upstream Licenses

The software source code in the repository root is governed by [`../LICENSE`](../LICENSE), whereas the de-identified derived neuroimaging feature archives in `data/` remain governed by the upstream licenses, data-use agreements, and attribution requirements of their respective source datasets listed below. Any redistribution or academic use of these files must preserve the attributions, DOIs, and upstream license terms documented here.

---

## 1. `openneuro.npz` — School-Age OpenNeuro `ds005234` sMRI + Task-Evoked MEG Cohort ($N = 74$)

- **Contents**: Pre-extracted 16-ROI FreeSurfer regional morphometric features (`74 × 16 × 8`), source-level MEG vowel-contrast node features (`74 × 16 × 36`), signed MEG functional connectivity matrices (`74 × 16 × 16`), aligned demographic covariates (`age`, `hand`, `IQ`), bilateral auditory–language ROI names, and Words-in-Noise (WIN) speech-in-noise behavioral summaries.
- **Upstream Dataset & Title**: OpenNeuro Dataset `ds005234` — *"Perception of vowel sounds in children with autism spectrum disorders and typically developing children (MEG/ERF study)"*
- **Version**: `v2.2.0` (2024)
- **Authors (`dataset_description.json`, v2.2.0)**: Kirill A. Fadeev, Ilacai V. Romero Reyes, Dzerassa D. Goiaeva, Tatyana S. Obukhova, Tatyana M. Ovsiannikova, Andrey O. Prokofyev, Anna M. Rytikova, Artyom Y. Novikov, Vladimir V. Kozunov, Tatyana A. Stroganova, and Elena V. Orekhova
- **Dataset DOI**: [`10.18112/openneuro.ds005234.v2.2.0`](https://doi.org/10.18112/openneuro.ds005234.v2.2.0)
- **Primary Companion Publication DOI**: [`10.1186/s11689-024-09585-2`](https://doi.org/10.1186/s11689-024-09585-2) (*Journal of Neurodevelopmental Disorders*, vol. 16, no. 1, 2024)
- **Upstream License & Attribution Requirement**:
  - OpenNeuro metadata declares **`License: CC0`** (Creative Commons Zero v1.0 Universal Public Domain Dedication) together with an explicit acknowledgment requirement asking users to **provide CC BY-style attribution to the authors and cite the dataset DOI (`10.18112/openneuro.ds005234.v2.2.0`) and primary publication (`10.1186/s11689-024-09585-2`)**.
  - Regional structural morphometry was extracted with FreeSurfer (`10.1016/j.neuroimage.2012.01.021`).

---

## 2. `abide.npz` — Multi-Site School-Age ABIDE-I sMRI + rs-fMRI Cohort ($N = 256$ across 7 sites)

- **Contents**: Pre-extracted school-age (6–12 years) DiFuMo-128 rs-fMRI regional node features (`256 × 128 × 44`), Fisher-$z$ functional connectivity matrices (`256 × 128 × 128`), 118-dimensional whole-brain FreeSurfer 6 structural morphometric vectors broadcast across nodes (`256 × 128 × 118`), demographic covariates (`age`, `sex`, `hand`, plus cognitive-score sensitivity columns), DiFuMo-128 parcel labels, and aligned clinical/behavioral scale records across the 7 retained sites with $N \ge 20$ (`NYU`, `KKI`, `UM_1`, `Stanford`, `UCLA_1`, `Yale`, `OHSU`).
- **Governing Composite Terms**: Because `abide.npz` combines derivatives from ABIDE-I PCP/CPAC, Zenodo FreeSurfer 6 structural derivatives, and the DiFuMo-128 functional atlas, downstream use and redistribution of `abide.npz` are governed by **Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (`CC BY-NC-SA 3.0`)** and the **ABIDE-I / INDI non-commercial research data-use terms**.

### 2.1 ABIDE-I Consortium & Preprocessed Connectomes Project (PCP / C-PAC)
- **Source & Version**: Autism Brain Imaging Data Exchange I (`ABIDE-I`), Preprocessed Connectomes Project (`PCP`) C-PAC pipeline (`filt_global` rs-fMRI release and de-identified phenotypic table).
- **Authors / Creators**: Adriana Di Martino *et al.* (ABIDE-I Consortium); Cameron Craddock, Yassine Benhajali, Carlton Chu, Francois Chouinard, Alan Evans, András Jakab, Budhachandra Singh Khundrakpam, John David Lewis, Qingyang Li, Michael Milham, Chaogan Yan, and Pierre Bellec (Preprocessed Connectomes Project / INDI).
- **Primary Publication DOI & Resource URL**: [`10.1038/mp.2013.78`](https://doi.org/10.1038/mp.2013.78) (*Molecular Psychiatry*, vol. 19, no. 6, pp. 659–667, 2014); [`http://preprocessed-connectomes-project.org/abide/`](http://preprocessed-connectomes-project.org/abide/).
- **Upstream License / Data-Use Terms**: Unrestricted for **non-commercial scientific research** under 1000 Functional Connectomes Project / INDI and ABIDE-I Data Usage Guidelines, subject to participant de-identification and citation of `10.1038/mp.2013.78` and the Preprocessed Connectomes Project.

### 2.2 Zenodo FreeSurfer 6 Structural Derivatives for ABIDE-I
- **Source & Title**: *"Brain volumes computed with FreeSurfer 6 for all ABIDE I subjects"*
- **Version**: Zenodo Record `8068739` (`v1`, June 2023; computed with FreeSurfer v6.0 `recon-all`, [`10.1016/j.neuroimage.2012.01.021`](https://doi.org/10.1016/j.neuroimage.2012.01.021))
- **Author / Creator**: Tim Schäfer (Department of Child and Adolescent Psychiatry, Psychosomatics and Psychotherapy, University Hospital Frankfurt, Goethe University Frankfurt am Main)
- **Dataset DOI**: [`10.5281/zenodo.8068739`](https://doi.org/10.5281/zenodo.8068739)
- **Upstream License**: **Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (`CC BY-NC-SA 3.0`)** ([`https://creativecommons.org/licenses/by-nc-sa/3.0/`](https://creativecommons.org/licenses/by-nc-sa/3.0/)). Any derivative or redistribution of these structural features must remain non-commercial, attribute Tim Schäfer (`10.5281/zenodo.8068739`) and ABIDE-I (`10.1038/mp.2013.78`), and share adaptations under `CC BY-NC-SA 3.0` (or a compatible Creative Commons license).

### 2.3 DiFuMo-128 Functional Mode Atlas
- **Source & Version**: Dictionaries of Functional Modes (`DiFuMo`), 128-region (`2 mm` MNI space) parcellation fetched via `nilearn.datasets.fetch_atlas_difumo(dimension=128, resolution_mm=2)` ([`10.3389/fninf.2014.00014`](https://doi.org/10.3389/fninf.2014.00014)).
- **Authors / Creators**: Kamalaker Dadi, Gaël Varoquaux, Antonia Machlouzarides-Shalit, Krzysztof J. Gorgolewski, Demian Wassermann, Bertrand Thirion, and Arthur Mensch
- **Primary Publication & 128-Region Download Entry**: [`10.1016/j.neuroimage.2020.117126`](https://doi.org/10.1016/j.neuroimage.2020.117126) (*NeuroImage*, vol. 221, Art. no. 117126, 2020); 128-region OSF entry [`https://osf.io/wjvd5/`](https://osf.io/wjvd5/) (Nilearn download URL: [`https://osf.io/wjvd5/download`](https://osf.io/wjvd5/download)).
- **Upstream Usage Terms**: Per Nilearn's official DiFuMo atlas documentation, usage is unrestricted for **non-commercial research purposes** with attribution and citation of Dadi *et al.* (`10.1016/j.neuroimage.2020.117126`).

---

## 3. `splits_10seeds.json` — Pre-Fixed Ten-Split Stratified Five-Fold Indices

- **Contents**: Exact zero-based `train_idx` and `test_idx` fold partitions across the ten pre-fixed stratified five-fold splits (`seeds 0–4` development and `seeds 10–14` confirmation) for OpenNeuro (`N = 74`) and each of the 7 retained ABIDE-I sites (`N = 256` total).
- **Provenance & License**: Generated by the authors of CoR-GraNet (`StratifiedKFold(n_splits=5, shuffle=True)`) and loaded directly at runtime by `utils.get_stratified_splits` via `configs.json`; contains index metadata only and is released under the repository's non-commercial academic research terms.
