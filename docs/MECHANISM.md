# Exploratory mechanism analysis

This follow-up uses existing logs only: no new generation, model forward, or teacher-forced scoring. It examines why strong starting-token identifiability did not coincide with shorter reasoning in this experiment.

## Scope and annotation

The full population contains 22,012 main-test R events: 4,335 from GSM8K and 17,677 from MATH-500. Using seed 20261127, the audit independently samples 25 events from the top score decile and 25 from the full population for each dataset. Sampling is without replacement within each pool; the pools may overlap. The realized sample contains 100 unique events from 66 questions. The uniform-all group is not a low-score group: two samples per dataset belong to its population's top decile.

The annotator sees the problem, the previous 100 output tokens, the three candidate/own-continuation blocks, and the selected suffix attached to each competing root. Scores, sampling strata, event identities, reference answers, and final outcomes are hidden until labels are sealed. The assistant already knows the aggregate experiment results; this is **not independent human blinding**.

Both rival substitutions are labeled before score revelation, giving 200 comparisons. After sealing, the main event label is taken from the strongest rival: the candidate that actually supplies the denominator in the selected R score. The audit does not select the most visibly malformed but irrelevant competitor after inspecting scores.

The five categories are lexical/subword completion (L), syntax/expression (S), local mathematical content (M), explicit reasoning direction (D), and uncertain (U). Confidence and visible surface incompatibility are recorded separately. A different number or local operation is not automatically a different multi-step strategy. S includes punctuation and alternative phrasing; it does not always mean grammatical error.

## Descriptive findings

| Group | Events | L | S | M | D | U |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K top decile | 25 | 3 | 20 | 1 | 0 | 1 |
| GSM8K uniform-all | 25 | 5 | 20 | 0 | 0 | 0 |
| MATH-500 top decile | 25 | 6 | 17 | 1 | 0 | 1 |
| MATH-500 uniform-all | 25 | 3 | 21 | 1 | 0 | 0 |

Surface categories L+S cover 46/50 top-decile events and 49/50 uniform-all events. A stricter description requiring a surface category, high confidence, and directly visible incompatibility covers 38/50 and 34/50. The high-score group is therefore not shown to be more surface-driven than the comparison group.

These are labels for visible differences, not percentages of the numerical score attributable to grammar. D=0 means no sampled short window provided sufficiently clear evidence for that label; it does not establish that reasoning-direction differences never occur.

## Recorded examples

| Event | Selected block | Same suffix under the strongest rival | Selected log ratio |
|---|---|---|---:|
| B009 | ` Let me think. \n\nFirst` | ` Well me think. \n\nFirst` | 47.742394 |
| B011 | ` re-express the problem to` | ` verify-express the problem to` | 49.783646 |
| B025 | ` Brinley has five tests` | ` sheinley has five tests` | 52.439077 |
| B052 | ` \n\nBut let me double-check` | ` ThenBut let me double-check` | 41.720539 |
| B061 | ` let me take derivative of g` | ` to me take derivative of g` | 30.368538 |

The rival text in this table is the **cross-scoring substitution**, not a claim that the model generated that malformed sentence. In B009, the rival's own rollout was ` Well, maybe. Let me`, a natural alternative. Thus a phrase can be common across problems while remaining highly specific to one starting token among local alternatives.

## Interpretation limits

The results supply a plausible mechanism clue: lexical and expression constraints can produce large likelihood ratios without selecting a more useful next reasoning step. They do not identify the causal reason for the final length changes, and they do not label every checking phrase as redundant.

The sampling unit is an event, not an equally weighted question. Frequent-branch questions contribute more events, multiple events can share a trajectory, and the equal dataset/stratum sample sizes do not estimate a population-frequency-weighted prevalence. No significance test treats these 100 events as independent observations.

The aggregate [summary](../analysis_results_20261127/branch_mechanism/mechanism_summary.json), [protocol](../analysis_results_20261127/branch_mechanism/protocol.json), and [audit validation](../analysis_results_20261127/branch_mechanism/audit_validation.json) are tracked in Git. Full extracted events, sealed original-language rationales, sampled texts, reveal keys, and tokenizer files are retained privately. Sealed annotation files are not translated in place because their exact hashes are part of the audit. The short illustrative excerpts above are part of the aggregate interpretation, not a release of the complete review dataset.
