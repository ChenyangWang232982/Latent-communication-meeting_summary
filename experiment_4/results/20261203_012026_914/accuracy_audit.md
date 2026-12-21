# Independent final scoring audit (AI-assisted)

**Verdict:** No clear main-label discrepancy requiring a change to `fact_correct` or `complete_correct` was found. Keep the primary scores. One minor ambiguity-flag consistency issue remains below.

Scope: read ACCURACY_RUBRIC.md, accuracy_report.md, annotations.json and source outputs; examined the seven requested method/case combinations and all 37 currently correct final summaries, including Open Issues and Notes. Reviewed the remaining annotation reasons/evidence for glaring rubric inconsistency without regrading all 120 outputs. This is an independent assistant audit, not human review or inter-annotator reliability evidence. No external scoring tools or workflow reruns were used. Case numbers below are zero-based annotation indices.

## Central labels

- **same_name 3 semantic/direct_text:** Keep complete success with ambiguity flags. ?updated to include? is additive; ?final note clarifies? is less secure but does not explicitly retract the walnut frame. Neither full output adds a target contradiction. Rule 4 supports the current treatment.
- **same_name 12 direct_text:** Keep complete success with ambiguity. ?initially had an amber display but later provided a vibration alert? does not explicitly remove the display. LCD rejection elsewhere concerns the remote, not the timing device.
- **alias_name 1 baseline/semantic:** The different completeness labels are defensible. Baseline's ?uses a replay deck with an aluminum enclosure? permits a separate component reading and does not establish identity. Semantic adds the decisive Notes statement describing replay deck as the archive unit's ?label,? resolving that ambiguity. Keep baseline [false,true]/incomplete and semantic [true,true]/complete, both flagged. The parent's announced separation of misbinding from explicit contradiction is appropriate; no primary score changes follow.
- **alias_name 14 semantic:** Keep complete success with ambiguity. The opening explicitly binds both padded case and solar charging to the kit and connects its alias. A later solar claim about the remote does not retract the kit claim (rule 6); this target-specific score does not certify the remote claim.
- **alias_name 17 direct_text:** Keep complete success as a defensible, ambiguous reading. ?uses a storage label labeled language monitor with a soft grey cover? has modifier-attachment uncertainty; the device-cover interpretation is plausible and the volume wheel is explicitly assigned to the device. The parent's added complete-ambiguity flag addresses the concern. Unlike alias 1 baseline, the intervening noun is explicitly a label rather than a plausible second device.

## Remaining actionable point

**alias_name 19 direct_text:** Consider setting `ambiguous=true` and `complete_ambiguous=true`, retaining its current main score. ?includes a weight sensor and a label reading check-back dock with a folded metal frame? has the same label-versus-device attachment issue accepted and flagged in alias 17 direct_text. No later passage independently clarifies the frame. This is sensitivity bookkeeping, not a required downgrade: if flagged, direct_text's completeness sensitivity range becomes **10%?20%**, versus the current 15%?20%. Do not apply that change silently as a new primary grade.

No clear target-related later negation, replacement, or unresolved attribute conflict was found among the 37 correct outputs. The reviewed failure annotations distinguish explicit ?corrected,? ?replacing,? and unresolved conflicts from additive chronology; uncertainty about purpose or relevance does not erase an asserted attribute. No glaring additional main-label inconsistency was identified.

## Counts and interpretation

Recomputed from all 120 unique annotation records:

| Group | Baseline complete; attributes | Semantic complete; attributes | Direct complete; attributes |
|---|---|---|---|
| same_name | 6/20; 21/40 | 8/20; 22/40 | 8/20; 24/40 |
| alias_name | 4/20; 25/40 | 7/20; 23/40 | 4/20; 18/40 |

Main table counts agree. Independently reproduced all nine paired win/loss counts, exact McNemar p-values and reported paired bootstrap endpoints (10,000 draws, seed 7). The reported Wilson intervals agree with these numerators. Local checks also found no hash, quotation, or derived-completeness mismatch. Parent updates to diagnostic contradiction flags should be propagated to generated tables; those updates do not alter this verdict or the main comparisons.

Semantic's descriptive complete-aggregation gain over baseline is **+10 percentage points** for same_name (4 improvements/2 regressions; p=.6875) and **+15 points** for alias_name (3/0; p=.25). It ties direct_text on same_name and exceeds it by 15 points on alias_name. These are not statistically significant gains: all nine Holm-adjusted p-values equal 1.0; the alias semantic?baseline bootstrap interval [0,30] includes zero. Semantic does not uniformly improve attribute retention: alias_name drops from baseline's 62.5% to 57.5%, despite improved complete aggregation. Keep conclusions exploratory and limited to these injected target facts and 20 paired meetings.
