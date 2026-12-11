# Phase 20 QA
- Cloud-browser static preview rendered 1440-class desktop layout.
- Switched displayed 10%, 20%, and 30% budgets; GPT-2 / Direct M2 / Two-stage M3 values were 20.40 / 24.38 / 25.42%; 31.50 / 36.78 / 38.28%; 41.10 / 47.01 / 48.31%. M3 deltas +5.02 / +6.78 / +7.21 pp.
- Actual browser selected all 30 (case, reader, budget) combinations and independently recomputed expected hit counts from embedded data: 30/30 passed, 0 mismatches.
- Word detail showed actual reference, surprisal, classification probability, conditional and expected duration; projection toggled correctly.
- No page-origin error found in inspected console; browser extension metadata produced unrelated errors.
- Local Python Playwright smoke test could not launch because container Chromium executable is missing. Cloud preview used instead. Mobile visual QA remains outstanding; responsive CSS is present.
- test_release.py is portable for later retest with Python playwright and its Chromium installation (or CHROMIUM_PATH).
- Public deployment opened successfully and rendered archived results. Online 30% budget returned +7.21 pp; online lab initial model hit count 9/21, reader switching and return navigation succeeded.
