# Publication scope

This public repository distributes **code and aggregate results only**.

Included:

- The unchanged experiment implementation, regression tests, dependency pins, and analysis scripts.
- The confirmed protocol and configuration, including immutable model/dataset revisions and sampling seeds.
- English method descriptions, result interpretation, reproduction instructions, and limitations.
- Aggregate metrics, confidence intervals, cost summaries, mechanism summaries, and figures.
- Source-identity and validation summaries.

Not distributed:

- Complete generated trajectories, individual grading records, cross-score event dumps, or full forward ledgers.
- Raw prepared dataset files, per-question queue manifests, operational logs, or SSH access information.
- Full blinded review materials, sealed annotation rationales, reveal/identity mappings, or tokenizer/model caches.
- The privately archived experiment ZIP. There is no public raw-data Release attachment.

All 4,320 generations and their detailed records remain preserved and verified in the original private backup. This publication choice does not change the experiment, remove samples from its analysis, or change the numerical results. The public summaries do not independently substitute for access to those detailed records.

New runs can be prepared from the pinned upstream revisions using the supplied code. Exact numerical regeneration is subject to BF16 computation-shape effects and the recorded execution environment. The original analysis and mechanism scripts are included for transparency, but scripts that reference the archived workspace require those privately held inputs or a corresponding local layout.
