# Adaptive InfoLens — Beyond Surprisal

A data-science research prototype examining whether word-level eye-tracking-informed scoring improves reading highlight selection over a surprisal-only baseline.

## Online research demo

https://adaptive-infolens-research.partedape18.chatgpt.site/ (public static website; deployed and checked on 2026-12-11).

## Quick start (no dependencies, no model download)

```bash
python3 -m http.server 8000 --directory site
```

Open http://localhost:8000 (or open site/index.html directly). The homepage renders archived aggregate results; the laboratory displays frozen OneStop test cases. It is **not** a live model inference service.

## Verify the released evidence (no extra packages)

```bash
python3 scripts/verify_release.py --out verification
```

The check reads the archived result CSVs, recomputes the dashboard's 9 benchmark rows, validates the five history-model rows and all 30 case/reader/budget combinations, and verifies SHA-256 digests of the 20 frozen files. The GitHub Actions workflow runs this same check on push. It does **not** retrain the models or recompute statistical intervals from raw observations.

For model definitions, see [Model glossary](docs/MODEL_GLOSSARY.md). 中文读者可在模型说明中查看 M0–M7 和 Direct 的含义；项目网页可直接体验已冻结的案例。

## Key findings

Held-out reader protocol (54 readers, 379,249 word areas, 3,486 trials). At 20% budget (77,284 highlights), raw GPT-2 surprisal Precision@K = 31.503%, Direct M2 = 36.783%, Two-stage M3 = 38.281%. The corresponding improvements are +5.279 and +6.778 percentage points. Phase 19: history reduces overall MAE, but meaningful rank accuracy gains remain unestablished. M6 vs M4 +0.056 pp, 95% reader-paired CI [-0.047, 0.154]. Cross-reader overlap falls from 99.04% to 94.78%.

**Do not interpret these as causal improvements in comprehension, reading speed, retention, or clinical outcomes.** The actual InfoLens default uses Qwen3; GPT-2 is an InfoLens-inspired comparator. Phase 18/19 use a previously examined frozen split. Full methods and aggregate results are in results/ and paper_analysis/.

## What is included

- site/: static research dashboard and anonymized frozen demonstration; no network service, API key, or user tracking.
- src/: archived early project data preparation, training, evaluation scripts and notebook runner.
- paper_analysis/phase18 and phase19: archived supplemental analysis scripts and method notes.
- results/: selected archived aggregate CSVs. No raw per-participant tables, models, credentials, or unpublished manuscript.
- docs/: provenance, settings, and release/reproduction limitations.
- tests/: browser and data checks.

This is an **archival research release** assembled from research archives; the full late-phase local project is not available in this archive. See docs/REPRODUCIBILITY.md for precise limitations and integration steps before claiming end-to-end reproducibility. The original frozen artifacts have not been changed.

## Sources and attribution

- Original upstream reference: [InfoLens, dqy08, b2fdca4](https://github.com/dqy08/InfoLens/tree/b2fdca4c871c43dfdf48467bc81211fd8fb320cc). No upstream source code is bundled.
- Berzak, Y., Malmaud, J., Shubi, O., Meiri, Y., Lion, D., & Levy, R. (2025). *OneStop: A 360-Participant English Eye Tracking Dataset with Different Reading Regimes*. Scientific Data. https://doi.org/10.1038/s41597-025-06272-2
- [Data repository](https://osf.io/2prdq/) · [Official docs](https://lacclab.github.io/OneStop-Eye-Movements/). Eye tracking data CC BY 4.0, OneStopQA textual materials and annotations CC BY-SA 4.0. The demo includes selected, reformatted text and corresponding eye-tracking reference values with derived model predictions; local reader labels do not identify participants. Text adaptations retain CC BY-SA 4.0. See docs/DATA_ATTRIBUTION.md.
- Project was developed for Introduction to Data Science. The project team approved public release of the research code and selected anonymized examples. No new permissive software license is presumed; see NOTICE.md. AI assisted code, analysis, documentation and implementation; outputs rely on actual archived experiments.

## Deployment

The static site requires no backend, database, cloud model, or secret. Deploy the site/ folder as a static site (Vercel settings in vercel.json). See [publishing instructions](docs/PUBLISHING.md) for safe GitHub publication. The full original Mac research folder is not part of this release.
