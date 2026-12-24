# Independent re-derivations

One document for each derivation document of `docs/proofs/`, with the scripts that its author wrote (`adversarial_<document>.py`). Run a
script from the repository root with `PYTHONPATH=. python docs/proofs/independent/adversarial_<document>.py`.

Four scripts test functions with the signatures that they had until version 3.4.1 (a bound that Theorem 6 replaced, and the label bound
before it used c/sep). They belong to readings that `docs/proofs/VERDICTS.md` names with their commit, and run at the tag `v3.4.1`:
`adversarial_resolutions_upward.py`, `adversarial_round17_changes.py`, `adversarial_completions_e04_e05_e07.py` and
`adversarial_labels_underflow.py` (its part on the label bound). The current bounds are tested by the scripts of
`thm2_polar-factor`, `thm6_projector`, `thm8_rho`, `E-07_davis_kahan` and `c12_labels`.
