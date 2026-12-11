# Repository publication and review

The project team approved publication of research code and anonymized, precomputed demo data on 2026-12-11 (Asia/Shanghai). This package excludes the manuscript, student IDs, participant identifiers, raw eye-tracking files, trained model weights, virtual environments, credentials and caches. It includes selected case-local labels and the attributed, licensed demo text and eye-tracking values, as explained in DATA_ATTRIBUTION.md.

A public repository is not equivalent to an open-source software license. The project team's original code is not assigned a new permissive license here. Preserve attribution and consult the team before selecting a software license. Third-party data terms remain unchanged.

## Local check
```bash
python3 scripts/verify_release.py --out verification
python3 -m http.server 8000 --directory site
```
The current public dashboard is https://adaptive-infolens-research.partedape18.chatgpt.site/ and is independently deployed using ChatGPT Sites. It is not a GitHub Pages deployment.

## Publish on GitHub
Use a new, empty repository named adaptive-infolens or an explicitly chosen existing repository. Verify that the account and repository visibility are correct. Do not overwrite an existing repository or commit from the original data-bearing research folder. Run the commands below from **this extracted, audited package**.
```bash
git init -b main
git add .
git diff --cached --stat
git commit -m "Release archived Adaptive InfoLens research prototype"
gh auth status
gh repo create adaptive-infolens --public --source=. --remote=origin --push
```
If Git identity is missing, set the intended author identity locally before committing. If GitHub CLI is not installed, use the GitHub web UI to create an empty repository and then use `git remote add origin <confirmed repository URL>` and `git push -u origin main`. If the repository already exists, stop and inspect it rather than replacing it.
The workflow checks archived evidence on push; it does not claim to retrain the pipeline. After publication, verify the README, Actions result, and release visibility. Do not publish private research artifacts as release attachments.
