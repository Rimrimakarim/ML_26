# Semester archive audit — 18 December 2026

This audit was requested as part of end-of-semester local cleanup. Remote repositories are retained.

## Verified Git state

The remotes were contacted directly using `git fetch --prune origin` and `git ls-remote --heads --tags origin`. All local branch and tag commits were compared against the freshly advertised remote refs with `git rev-list --branches --tags --not <remote commit IDs>`. Every repository returned zero unpublished commits.

| Local directory | Remote | Checked-out commit | Local work outside committed history |
| --- | --- | --- | --- |
| Task_ML | https://github.com/Rimrimakarim/ML_26 | 94bfacbe0bc92ef2fa2f6824137a37b1678fe572 | Clean tracked files; 440 ignored files, including training checkpoints and results |
| final-project-machine_learning | https://github.com/Fahmialfayadh/final-project-machine_learning | ae4a6924c2bc75c58bf7efc35777e7ed43cc1e4e | 48 untracked files: 3 metric CSVs, 44 model binaries, and experiments/perbandingan_e1_e5.ipynb; 865 ignored files |
| hf-digit-space | https://huggingface.co/spaces/Makasihlagi/digit-classifier | 61937115eb7e03fb034b60eb88a786fdd932abbe | Clean tracked files; one ignored Python cache |
| Modul-ML-RKA | https://github.com/kcv-if/Modul-ML-RKA | 72e11f8d47e132f313e81acf596ce229eaaf91aa | One modified Decision Tree notebook and 16 deleted tracked files |
| Modul-Praktikum-ML-RKA | https://github.com/kcv-if/Modul-Praktikum-ML-RKA | ee4520a68950f114e328601e4c93d515aaba4c52 | Five deleted tracked notebook templates; no new file content |

The assignment repository was fully pushed at the checked commit. This does not mean ignored files, untracked files, or folders without Git metadata were uploaded.

## Preservation and cleanup

The archive will preserve all existing files, including ignored artifacts, untracked files, Git metadata, coursework spreadsheets, PDFs, notebooks, datasets, and non-repository directories. Non-repository directories include Pratikum_ML, ETS-ML, digit-classifier, Materi, and Excell Latihan. Those directories have no remote provenance verified by this audit.

A full file manifest with SHA-256 hashes and the detailed repository audit will be included in the ZIP. Every archive member must pass decompression and SHA-256 comparison, and the source inventory must remain unchanged, before local source files are removed. Archive output and its checksum are excluded from the source inventory.

This commit records the audit and preservation procedure. It does not assert that ZIP verification or local deletion has already completed. The final local verification receipt records those outcomes.
