# Project Setup

## Getting started

1. Clone the repo and `cd` into it.
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Keeping requirements.txt current

If you install a new package, add it to `requirements.txt` (with a version pin) in the same commit/PR that uses it, so nobody else's environment breaks silently.

## Branch workflow

- Don't commit directly to `main`.
- Create a branch per feature/task: `git checkout -b yourname-feature-description`
- Push and open a PR for review before merging.

## Data files

Large data files (gridMET NetCDFs, FPA FOD, NLCD rasters) should **not** be committed to the repo. Add a `data/` entry to `.gitignore` and instead document in this file (or a `data/README.md`) where/how to download or regenerate them.
