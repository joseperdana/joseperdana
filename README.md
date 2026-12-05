# Jose Putra Perdana Taneo

**Backend, iOS and ML engineer.** Informatics undergraduate at Universitas Brawijaya (GPA 3.87),
currently in the **Apple Developer Academy Cohort 2026 @UC Surabaya**, and a research assistant
in FILKOM's Intelligent Systems lab.

I build things people actually use — an attendance kiosk a congregation runs every week, a
practice tool I use on stage — and I measure whether they worked.

📍 Malang / Surabaya, Indonesia ·
[LinkedIn](https://linkedin.com/in/josetaneo) ·
[joseperdanat@gmail.com](mailto:joseperdanat@gmail.com)

---

## Projects

**VIOM** — Shrimp biomass from a single photo · YOLO26s-seg, Core ML, Swift · *Apple Developer Academy final challenge*
AI engineer for a 5-person team, and sole author of every model that shipped. An iOS app that estimates
whiteleg shrimp weight from one photo of a feeding tray, for pond farmers who otherwise guess.

Across four field trips I annotated the dataset myself (221 + 146 segmentation masks against caliper and
scale ground truth), ran 98 training runs, and picked the weight equation by leave-one-shrimp-out tournament
over 18 candidates — the winner, a per-posture dual-power law on mask length and area, beat our first idea
**7.3% vs 32% MAPE**. Average-body-weight error on four ponds the model had never seen fell from **±30% to
±9%**; per-shrimp MAPE to **5.2 ± 0.2%**. I ported the measurement and ArUco stack to Swift from scratch
(5,265 LOC, no OpenCV), matching the Python reference to **0.012%**, so the whole pipeline runs in **181 ms
on an iPhone** instead of a 1.1 s server round-trip — with no accuracy cost.

A prediction file was committed *before* every run, and the model card lists what still doesn't work: the
±9% is one field day, and our own <10%-every-pond target isn't met yet.

Dataset is public: [🤗 josetaneo/udang-vaname](https://huggingface.co/datasets/josetaneo/udang-vaname) (CC BY-NC 4.0).
Code lives in the team's private repo.

**[faceID-KP](https://github.com/joseperdana/faceID-KP)** — Biometric attendance kiosk · Python, FastAPI, Supabase + pgvector, InsightFace
Face-recognition check-in running in production for a 100+ member youth congregation since 2025.
512-dim embeddings matched over `pgvector`; ONNXRuntime inference kept off the async event loop
with a test that enforces it. 17 test modules, Sentry telemetry, deployed to an Ubuntu VPS.

**[alat-kulik](https://github.com/joseperdana/alat-kulik)** — Song-practice web app · JavaScript, Supabase, Web MIDI
Line-by-line chord and numbered-notation sheets bound to timestamps in an mp3, with loop and
50–100% tempo. Follows Studio One's transport live by decoding MIDI Time Code in the browser.

**[socratic-mentor](https://github.com/joseperdana/socratic-mentor)** — Agent skill for Socratic engineering coaching · Shell, Markdown
Seven coaching modes that teach by questioning instead of answering. MIT, installable.

### Apple Developer Academy — earlier team challenges
Built in squads of 5–6. Repos live on teammates' accounts; commit shares below are from `git shortlog`.

- **should-i-really** — narrative social-media simulation · SwiftUI, SwiftData, Swift Testing
  **87 of 231 commits (38%), top contributor.** Built the profile page and segmented timeline,
  SwiftData game-state persistence across 16 endings, accessibility passes, and the test package.
  Run on Jira tickets and 100+ pull requests.
- **shiflow** — guitar learning app · SwiftUI, AVFoundation
  **34 of 92 commits (37%), top contributor.** Built the MetronomeManager and made one tempo source
  drive every exercise screen, fixing beat desync; modeled the `Chord` data layer used app-wide.
- **fih** — "a fishing game without fishing" · SpriteKit, CoreHaptics, AVFoundation
  **48 of 287 commits (17%).** Owned the weather system end-to-end and the whole audio/haptics layer;
  configured TestFlight signing and distribution.

### Research
**MusicBrainstorm** — musical key detection from audio · PyTorch, Core ML, Apple Silicon MPS
Eight-experiment ablation took Top-1 accuracy from **9.0% to 40.8%** on GiantSteps, beating the
Create ML baseline 4x with a 188 KB custom Core ML model. Validated by re-recording 240 files
through speaker-to-air-to-mic, with a digital loopback control proving the method added no bias
(p=1.0000), and McNemar paired tests isolating ambient noise as the only significant degradation.
Includes a documented negative result I excluded from the final model.

---

## Tools I can be interviewed on

**Languages** Python · Swift · TypeScript · JavaScript · SQL · Java
**Backend** FastAPI · Supabase (PostgreSQL, pgvector, RLS) · REST · JWT
**iOS** SwiftUI · SwiftData · SpriteKit · AVFoundation · Core ML · Apple Vision
**ML / CV** PyTorch · Ultralytics YOLO (segmentation) · Core ML · InsightFace · OpenCV · scikit-image · IndoBERT · scikit-learn · XGBoost
**Frontend** React · Vite · Tailwind CSS
**Ops & testing** Docker · Jenkins · Playwright · pytest · Sentry · Prometheus / Grafana

---

Outside the editor I play guitar and keys in gospel, pop and funk — which is where
most of my project ideas come from.
