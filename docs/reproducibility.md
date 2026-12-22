# Reproducibility record

## Verified environment

- Python 3.10.14
- NumPy 1.26.4
- SciPy 1.14.1
- Matplotlib 3.10.0
- PyYAML 6.0.2
- PyTorch 2.0.1 with CUDA 11.8

## Completed checks

1. All public Python files compile successfully.
2. The complete model passes a CPU forward test using a `(1, 40, 7, 7)` input.
3. Output shapes match the velocity and source-frequency travel-time heads.
4. The refactored architecture loads the paper checkpoint with `strict=True`.
5. Proposed-only field inference completes without importing ablation models.
6. Public source and documentation contain no private absolute project paths.

## Remaining release checks

Before a future versioned release, update `CITATION.cff` if publication details
or ORCID identifiers become available, record the release commit, and confirm
that the GitHub Release contains the three fixed data subsets, metadata archive,
and matching SHA-256 checksum file.

