# Compact EFF-001 Evidence

`eff-001-records.json.gz` contains the 150 registered cell summaries and the 3,600
development rollout outcomes. It does not contain model weights or demonstration
trajectories.

Run this command from the repository root:

```bash
make verify-result
```

The verifier checks the bundle SHA-256, frozen protocol and recipe identity, matrix
completeness, action-space pairing, trial identity, development-only flags, and outcome
totals. It then recomputes the AUC values and the registered crossed-factor bootstrap
interval. It writes new tables and six SVG figures under
`outputs/public_result_verification/`.

The data in this folder use the CC BY 4.0 license. The repository code uses the MIT
license.
