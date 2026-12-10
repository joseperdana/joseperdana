# Jose Putra Perdana Taneo

**Portfolio: [joseperdana.github.io](https://joseperdana.github.io)**

Informatics student at Universitas Brawijaya (FILKOM, GPA 3.87 / 4.00, expected Jul 2027) and a member of the Apple Developer Academy @ UC Surabaya 2026 cohort. I build ML systems and the backends and iOS apps around them, and I write down what I expect to happen before I run an experiment.

Malang, Indonesia · [joseperdanat@gmail.com](mailto:joseperdanat@gmail.com) · [LinkedIn](https://linkedin.com/in/josetaneo) · [Hugging Face](https://huggingface.co/josetaneo)

Targets: Backend / Full-Stack, iOS / Mobile, ML / AI engineering internships.

> A claim asks you to trust me. Evidence lets you check. I can open the artifact behind any figure below, and every limitation is stated next to the number it limits.

---

## How I work

- **Predictions written before the run.** VIOM has 37 `prediksi-*.md` files, each written before the experiment it predicts, plus 98 training runs and 111 experiment logs.
- **A failed experiment, reported.** In MusicBrainstorm, EXP-07 (a per-octave chroma bias fix after Korzeniowski and Widmer, 2017) made every metric worse. It is written up with a diagnosis and an admission of what the experiment could not show.
- **A control that tests my own method.** MusicBrainstorm's EXP-06 re-recorded 240 files through speaker, air and microphone, and included a digital loopback control. The loopback came out byte-identical to the clean condition (McNemar p = 1.0), so the recording method itself adds no bias.

---

## 1. VIOM: shrimp weight from one photo

*Apple Developer Academy Final Challenge, Oct-Nov 2026. Team of 5. My role: AI Engineer, sole author of every shipped model.*

**Problem.** Traditional whiteleg shrimp (*Litopenaeus vannamei*) pond farmers estimate average body weight by guessing or hand-weighing. VIOM estimates it from one photo of a feeding tray (ANCO). The name "VIOM" is the team's product name; the work is the estimation pipeline described here.

**Decisions.**
- **Only segmentation is learned** (Ultralytics YOLO26s-seg, 2 posture classes, 1024 px). Scale rectification, skeleton length, mask area and the weight formula are explicit code that can be unit-tested.
- **The weight formula was chosen by tournament.** 18 candidate equations (allometric, Fulton, volume-slice, ridge, HistGradientBoosting, and a replication of Zhao et al. 2025, *Aquaculture Reports* 45:103137) were scored by leave-one-shrimp-out cross-validation on 41 shrimp. The winner, `W = a * VTL^b1 * Area^b2` per posture, reached 7.3% MAPE. The team's first idea (grams per area) scored 32.0%.
- **A from-scratch Swift port** of the measurement and ArUco stack: 21 files, 5,265 lines, no OpenCV. It matches Python to 0.012% on body length. Its ArUco detector had corner error p90 of 0.17 px against 1.19 px for `cv2.aruco`, and found 21/21 markers on real photos against 18/21.
- **Core ML parity gate:** at most 1% ABW drift against PyTorch; mask IoU median 0.97 on 484 of 486 paired shrimp.

**Results.**

| Measurement | Before | After | Source |
|---|---|---|---|
| Zero-shot per-pond ABW error, 4 unseen ponds | 29.8% | 9.2% | F5 Probolinggo field validation, 18 Nov 2026, against physical scales (shrimp measured: 97 to 258) |
| Per-shrimp weight MAPE | 6.25% | 5.20 ± 0.19% (3 seeds) | Locked 26-shrimp holdout (MAE 0.43 to 0.38 g, RMSE 0.59 g) |
| ANCO mask success | 40% (63/159) | 95% (151/159) | Mask success counts (measurable shrimp per set: 39 to 114) |
| Validation mask mAP50-95 | 0.711 | 0.873 | Validation set (mAP50 0.994) |
| Synthetic curved-shrimp MAPE | 29.1% | 11.4% | Synthetic set |

A second model segments leftover feed in the tray: coverage error of 1.53 percentage points, pellet IoU 0.79, and 0 of 7 cases of the safety-critical error where plenty of feed was read as empty.

**On-device latency, with its caveat.** 181 ms per photo end to end on an iPhone (23 ms of that is inference), against at least 1.1 s for a server round trip, with no accuracy loss (5.3% vs 5.4% MAPE). **This was measured on the v2 model and was not re-measured for the v3 that shipped.**

### Honest limits of the VIOM numbers

- **The 9.2% is development-grade.** F5 was **one field day**, with one scale batch per pond, and one pond (P4) had fewer than 30 shrimp.
- **The reference scale is itself off by about 9%.** The ANCO-ring reference scale carries its own ±9% error, so the 9.2% is not a clean accuracy figure.
- **The team target is not met.** The goal was under 10% in every pond, ideally 5%. That has not been achieved.
- **Error is uneven by size class:** XS 1.5%, M 3.3%, S 9.1%, L 11.3%.
- **Not in the artifacts, so not claimed:** R², classification accuracy, and v3 iPhone latency.
- **Training artifacts have no git authorship.** `runs/`, `data/` and `primary_dataset/` are gitignored, so provenance is documentary (args.yaml paths, dated logs, the 37 prediction files), not cryptographic.
- **Teammate model work did not ship.** A YOLO26 m/l size pilot was rejected (22.5% vs 11.0% mean error), and a tabular notebook trained no model and became the documented backup formula.

**Ownership.** Sole contributor on the repository's main branch; 93.8% of lines added across all branches (git log --numstat); named model owner in CONTRIBUTING.md.

**Where to check.** The ML repository is **private and lives on a teammate's account**, so there is no public link. I can walk through it on screen. The public artifact is the dataset: [huggingface.co/datasets/josetaneo/udang-vaname](https://huggingface.co/datasets/josetaneo/udang-vaname) (CC BY-NC 4.0, gated, 1,738 downloads, 314 annotated rows: madura_anotasi 221, madura_udang 69, sidoarjo_udang 24). Both split files record "Anotator tunggal: Jose", so I annotated it alone.

Stack: Python, PyTorch, Ultralytics YOLO, Core ML FP16, OpenCV, scikit-image, Swift, Apple Vision. CI runs ruff, a model-regression check and a CLI smoke test; 52 automated tests; gitleaks pre-commit; `ultralytics==8.4.177` pinned.

---

## 2. faceID-KP: face-recognition attendance kiosk

*2025 to present, in production. Sole backend and computer-vision engineer. Public repo: [joseperdana/faceID-KP](https://github.com/joseperdana/faceID-KP).*

**Problem.** A paper sign-in sheet bottlenecked the door of a youth congregation of 70-130 members (the range the repo's own docs record) at GKI Bromo, Malang.

**Decisions.**
- **`pgvector` instead of an external vector service.** 512-dimensional ArcFace embeddings (InsightFace `buffalo_l`) are matched by cosine similarity inside Postgres, so a match and its member record come back in one ACID transaction with no extra network hop.
- **Inference off the async event loop.** CPU-bound ONNXRuntime work runs in worker threads so check-ins do not stall other requests. A test enforces it.
- **Rate limits (SlowAPI):** 5/min on auth, 30/min and 60/min on kiosk routes, 20/min and 60/min on observability.
- **Geofence of 200 m behind a feature flag**, which logs `outside_radius_allowed` when the flag is off.
- **Verification:** 105 test functions across 9 test modules.

**Limits, from the repo's own documentation.**
- **150 ms is a design budget (P95), not a measurement.** Each check-in records per-stage timings with `time.perf_counter()`, but no latency aggregate exists in the repo.
- **RLS protects clients, not the server path.** The backend acts as a privileged client, so Supabase row-level security does not constrain it.
- The base schema and the `vector(512)` column were created outside the committed migrations, so a fresh clone cannot provision its own database.

Stack: Python 3.12, FastAPI, Supabase (PostgreSQL, pgvector), InsightFace, ONNXRuntime, SlowAPI, Sentry, Playwright, pytest.

---

## 3. MusicBrainstorm: musical key detection, 24 classes

*Apple Developer Academy Challenge 4, Aug-Sep 2026. Solo ML research and Core ML conversion. Private repo.*

**Problem.** Classify audio into 24 keys (12 pitch classes, major or minor) on GiantSteps, on a fixed 696-slice test set that stayed constant across two dataset generations.

**Results.**

| Method | Accuracy | MIREX score |
|---|---|---|
| Create ML baseline | 9.63% | 16.65% |
| Krumhansl-Schmuckler chromagram templates, **no training** | 33.33% | 42.39% |
| Custom 1D-CNN | 36.35% | 46.25% |

Classical signal processing with no training beat the AutoML baseline 3.5 times. The trained CNN (36.35%) edges past it only narrowly. The Core ML model is 188 KB.

**EXP-06 (robustness).** 240 files re-recorded speaker to air to microphone in three conditions. The digital loopback control gave metrics byte-identical to clean (McNemar p = 1.0). Paired McNemar tests showed that ambient noise is the only significant degradation (accuracy 15.126%, p = 3.14e-06); the quiet room was not significant (32.92%, p = 0.7751).

**Limits.** The 12-way rotation augmentation (2,400 to 28,800 samples) is verified as a mechanism in code; its effect on accuracy was not measured. EXP-07 is a documented negative result (see above). The `ios/` directory is empty, so **no iOS app shipped** from this project. 37 commits with RED/GREEN TDD discipline and Python-to-Swift parity fixtures. The repo is private.

Stack: PyTorch, coremltools, Create ML, NumPy/SciPy (STFT, chromagram), Apple Silicon MPS.

---

## 4. Apple Developer Academy team challenges

*Apr-Jul 2026. Repositories are on teammates' accounts, not mine. Commit counts were recounted with `git rev-list` and `git shortlog` after merging author identities.*

| Project | My commits | Total | Team |
|---|---|---|---|
| **should-i-really**: narrative social-media simulation (Jul 13-31) | 87 | 237 (36.7%, highest) | 4 |
| **fih**: "a fishing game without fishing" (May 12-27) | 48 | 294 (16.3%, 3rd) | 4 |
| **shiflow**: guitar learning app (Apr 6-15) | 34 | 100 (34.0%, highest) | 5 |

- **should-i-really** (SwiftUI, SwiftData): 32 unique story paths converging on 16 endings, derived from the content data. 86 commits carry a `CA7-` Jira ticket in the branch name; 87 merged pull requests; 10 Swift Testing suites with 23 `@Test` cases. I owned the profile page, timeline progress bar, game-state persistence tied to SwiftData, pause menu, the story-engine migration from dummy JSON to real content, and accessibility work (input labels, Dynamic Type).
- **fih** (SpriteKit + SwiftUI): a teammate holds 185 of the 294 commits, so my share is not the point. I built the weather system and the whole audio and haptics layer, and configured TestFlight signing. It is the only one of the three with TestFlight signing configured.
- **shiflow** (SwiftUI, AVFoundation): I built the MetronomeManager and a single tempo source shared across exercise screens, which fixed beat and tick desync, plus the `Chord` data layer and chord audio.

---

## 5. Komisi Anak: Sunday school management

*2024 to present. Sole developer. Stack: React 19, Vite 8, Tailwind 4, Google Apps Script with clasp, Playwright.*

**Problem.** Per-class spreadsheets for 121 children across 7 age-bracket classes. I unified them into one data layer and made medical risk visible at check-in.

- **41 of 121 children (33.88%)** are flagged CRITICAL or MEDIUM medical severity (13 CRITICAL, 28 MEDIUM; the other 80 are LOW). Severity is precomputed and shown during live check-in, so a teacher sees asthma, epilepsy or heart conditions without opening a record.
- **Promotion chain of 7 tiers** (EFRATA to YERUSALEM, then ALUMNI), triggered by an operator rather than a schedule. `backupDatabase()` runs before any change, and a teacher override outranks the default status.
- 6 Playwright spec files, 12 `test()` cases.

**Limits.** This project is **not under version control**, so I make no commit claims. Oxlint is configured but run locally; there is no CI. Ages 0-15 hold for 109 of 121 records (1 corrupt, 12 unparseable).

---

## Also

- [Spam-Email-Detection](https://github.com/joseperdana/Spam-Email-Detection) (Jan 2025, coursework scale): TF-IDF + Multinomial Naive Bayes. The split happens before resampling, so the held-out set keeps its real 13% spam rate (0.99 weighted F1 on 572 messages — weighted, so the 87% legitimate majority flatters it). Two caveats apply to that score: the vectorizer was fitted before the split, and the "legitimate" class is a linguistics mailing list, so it will not generalise to a normal inbox.
- Digital Ministry & Youth Commission, GKI Bromo: system administrator and youth coordinator since Oct 2023.
