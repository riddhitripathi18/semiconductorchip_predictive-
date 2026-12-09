# Vendored RTL: PicoRV32

- **Source repository:** https://github.com/YosysHQ/picorv32
- **Pinned commit:** `ef203c2b0a3fb793280f5114941416c425c5b461` (2026-09-07)
- **License:** ISC License — see [COPYING](picorv32/COPYING)
- **Primary RTL file:** [picorv32.v](picorv32/picorv32.v)

## Notes
- Cloned and stripped of nested `.git` so the pinned RTL baseline is tracked directly inside this repository (re-cloning for optional git-history mining can use `data/`).
- Do not edit [picorv32.v](picorv32/picorv32.v) in place for experiments; the mutation runner copies it to a temporary build/mutant workspace before injecting bugs.
