# InfiniSense offline score audit

Extract software.zip and data.zip into the same empty directory. The six
files must sit side by side. Open a terminal there. Use stock CPython
3.13 or 3.14 and choose new output names on each run.

    python3 -I -S reproduce.py --output report.json --summary results.md

Start with results.md. The opening table tracks retrieval, base delivery and repairs.
Then check the answer contrasts in Figure 3 and the split by prior delivery in Appendix U.4. The remaining tables
cover this study's entries in Tables 1 through 6, MEMLENS 32K scores, comparisons with the calibrated base,
and the joint bands for the best external comparator in each column.
Table 2 separates multiple-choice macro EM, direct-answer EM and judge accuracy
from the earlier mixed scores. Look up the prior column in the sources in
Appendix M.1. The package contains no prior author predictions.
All computed numbers come from the same run as report.json. Omit the optional
--summary argument for JSON alone. The outputs are outside the checksums.
Neither file should be used as a new input.

| What to verify | Where in report.json | Relevant source arrays |
| --- | --- | --- |
| Query time, scoring retries | timings.open, timings.gallery, score_logs | timings, score_logs, open, mc |
| Net answer credit by change in clue coverage | completion_credit.mc, completion_credit.open | completion_trace, mc, open, cap, reach and repeat arrays |
| MemEye retrieved turns, delivery and repairs | delivery_path | fixed, open, open_cap, open_reach |
| GPT-6-luna paired re-read | paired_backbone.mc, paired_backbone.open | paired_backbone, mc, open |
| Natural omission eligibility and matches | omission_design, panel.json from intervene.py | omission_design, natural, natural_repeat |
| Restoring the same image in two contexts | contexts.all.interaction, contexts.present, contexts.absent | contexts, attribution, memeye_removal, omission_design |
| Natural omissions split by initial retrieval | delivery_interventions.all, delivery_interventions.partial | omission_design, fixed, open_cap, natural, natural_repeat, alternatives |
| Sensitivity to the choice of alternative | alternatives.primary, matched_nearest, matched_omitted, nearest_mean and selection_range | alternatives, omission_design, natural |
| Independent 0–2 image choices on open MemEye | open_policies.locator_minus_direct, arms, trigger_matrix, distinct_reader, distinct_judge | open_policies, open, fixed |
| Mem-Gallery direct answers | gallery_direct.all, paired, types, histories, reader, judge | gallery_direct, gallery_format, gallery |
| Mem-Gallery lexical measures | gallery_format.systems, full_by_type, full_minus | gallery_format, gallery |
| Mem-Gallery formatting without task codes | surface.systems, full_minus | surface, gallery_format, gallery |
| Mem-Gallery grading of text edits | semantic.methods, requests | semantic, gallery |
| MEMLENS whole-answer agreement | lens_literal.methods, full_minus_base | lens_literal, lens_judges, lens |
| MemEye control without history or images | shortcuts.primary, shortcuts.second | shortcuts, navigation, mc_reference, mc |
| MemEye navigation rerun | navigation.primary, navigation.second | navigation, mc_reference, mc |
| MemEye release bounds | mc_revision, mc.systems | mc_reference, mc |
| Three fixed-count coverage replays | fixed.replay, last column of each row | fixed |
| Figure 3a from top to bottom | fixed.arms.base.locator_minus, memeye_removal.matched_minus_omitted and matched_minus_third, natural.primary and matched_minus_omitted, natural_repeat.matched_vs_foil.change and matched_vs_omitted.change | fixed, memeye_removal, natural, natural_repeat |
| Which distinguishing images the base missed | attribution.omission.absent, contribution and conditional | attribution, fixed, memeye_removal |
| Tables 1 and 2 | mc.systems, open.systems, paired_backbone, gallery_direct.all, lens_judges.judges | mc, open, paired_backbone, gallery_direct, lens_judges, lens |
| Table 3 sensitivity | open_slots.count_minus_choice, mc_slots.count_minus_choice, gallery_reach.answer.counts, lens_reach.sets | open_slots, mc_slots, open_cap, mc_cap, open_reach, mc_reach, gallery_reach, lens_reach |
| MEMLENS fixed-answer panel | lens_judges.judges, pairwise, all_credit, usage | lens_judges, lens, lens_reach |
| MemLens 32K | lens.correct, lens.full_minus_calibrated, lens.full_minus_earlier | lens |
| Table 3 | open_slots.percent, mc_slots.percent, gallery_reach.all, lens_reach.sets.primary | open_slots, mc_slots, gallery_reach, lens_reach |
| Reallocate additions (R.4) | allocation.open, mc, gallery, lens | open_reach, mc_reach, open_cap, mc_cap, gallery_reach, lens_reach |
| Figure 3b | attribution.omission, especially base and absent | attribution, memeye_removal, memeye, fixed |
| Figure 4b | open_reach.id.percent, observed coverage and two-slot preview ceiling | open_reach, open_cap |
| Figure 4c | fixed.first_coverage, fixed.arms.base.locator_minus and natural_repeat.matched_vs_omitted.change | fixed, natural_repeat, natural |
| Figures 10–12 | delivery_path, lens_judges.pairwise, open_policies.delivery and open_policies.locator_minus_direct | open_reach, open_cap, fixed, lens, lens_judges, open_policies |
| Figures 13–15 | open_reach.id.percent, mc_reach.id.percent, proximity, natural.omitted_to_matched | open_reach, mc_reach, proximity, natural |
| Table 4 | rank_allocation for the same total and proximity for additional fills | proposals, proximity, open_fill, open_cap, gallery_reach, lens_reach |
| Sensitivity to shared errors | grade_stress, especially reader_gap.foil.path | review_grades, answer_ids, natural, natural_repeat, views |
| Alternative judge on fixed answers | review_grades.repeated, second, observed, unique | review_grades, answer_ids, natural, natural_repeat, views |
| Same answers across three input conditions | answer_ids.all, strings_foil, strings_omission | answer_ids, natural, natural_repeat, views |
| Predicting the value of missing images | support.profiles.em, agreement, groups, tasks | support |
| New reader and MEMLENS interventions | views.eye, views.miss, views.present | views, natural, natural_repeat |
| New draws for natural omissions | natural_repeat.matched_vs_omitted and matched_vs_foil | natural_repeat, natural |
| Figure 8 context, panels a and c | natural.omitted_to_matched, natural.foil_to_matched | natural |
| Table 6 | views.eye, views.miss, views.present | views, natural, natural_repeat |
| Table 5 | memeye_removal, natural.scores, natural.matched_minus_omitted, natural.primary, natural_repeat.arms, alternatives.scores | memeye_removal, memeye, natural, natural_repeat, alternatives |

J is rubric credit expressed on a 100-point scale. A complete
list measures image coverage only. New scores
do not replace earlier model draws. The constructed and natural contrasts
use different lists, and the same questions can appear in both. No
automatic score can certify an answer's semantic correctness.

No installation, credentials, data download or network connection is needed.
The program checks file digests, row counts, shared inputs and agreement between
two representations of the historical choice task. It writes unrounded results.
For a first check, look up the following paths in the output.

| Path | Estimand |
| --- | --- |
| mc.systems and open.systems | Twelve cells and their unweighted mean by system and backbone |
| mc.full_minus.base and open.full_minus.base | Question-weighted changes over the calibrated base |
| judges and gallery | Same-answer rejudging and the separate Mem-Gallery protocol |
| lens | Archived MemLens 32K results |
| fixed.replay and fixed.arms | Three coverage replays and new open answers at fixed image counts |
| legacy.strict and controlled.primary | Four-order correctness and fixed-trigger appended image choice |
| memeye.primary | Matched minus crossed answer scores for one changed slot |
| memeye.direct.gain and memeye.rerank.gain | Conditional policy gains over uniform two-way choice |
| memeye_removal | Fresh matched, omitted, crossed and third-image contrasts |
| memeye_choice | Paired differences between the two selectors and fixed-hit bounds |
| phrasing.comparisons.hybrid | Retrieval under alternative stems on the same index |
| phrasing.archive | Retrieval consistency for the original open stems |
| macro | Within-cell paired resampling, per-column bands and history exchange checks |
| open_cap and mc_cap | Coverage of archival append policies and the best attainable two-slot coverage |
| open_reach and mc_reach | Feasible coverage by candidate source, eligibility and append capacity |
| open_repeat and mc_repeat | Vote across three lists with fixed and relaxed image counts, plus the ceiling for their union |
| allocation | Maximum complete lists at observed total additions per run and rotation. Costs come from missing preview IDs. Base images remain fixed. |
| open_slots and mc_slots | Uniform delivery, realized count and access to two extra slots |
| open_fill and mc_fill | Full-coverage rates after filling unused slots and precision on further images |
| natural.primary | Adding an annotated view versus an alternative to a naturally incomplete base |
| lens_reach.sets and lens_reach.credit | Compare three ways to assign picture targets in MemLens 32K and recover the original score totals |
| gallery_reach.all and gallery_reach.errors | Apply the image-slot diagnostic to Mem-Gallery with nonempty targets and unpack the original error taxonomy |
| proposals | Top two eligible previews per question before additions, including unscored questions |
| proximity | Rank eligible previews without image labels and audit equal-count coverage on three benchmarks |
| attribution.omission and attribution.swap | Separate contributions of already present and missing images to two earlier controlled contrasts |
| menus.open, menus.append and menus.replace | Uniform choice among distinct evaluated lists versus using a complete-coverage oracle |
| extension.primary and extension.pooled | Deletion contrast on 48 additional questions and the secondary combined sample |
| importance.primary | Removing the initially missing view versus removing a delivered clue on a completed list |
| gallery.histories | Conversation bootstrap of full minus calibrated base |

## Audit a different selector

The standalone program uses no model and reads no benchmark files. Try its
three examples first.

    python3 -I -S diagnose.py --example --output cases.jsonl
    python3 -I -S diagnose.py --input cases.jsonl --output checks.jsonl
    python3 -I -S diagnose.py --input cases.jsonl --summary --output summary.json

Supply one JSON object per line. The four required fields are lists of
distinct, nonempty string IDs.

| Key | Meaning |
| --- | --- |
| base | Original ordered list of images |
| candidates | IDs available to the selector, including any already delivered |
| required | Nonempty set of exact IDs needed for complete coverage, including any outside the pool |
| selected | Actual new IDs after filtering, in delivery order |
| capacity | Maximum number of new images permitted, default 2 |
| drop | Number of trailing base images to evict first, default 0 |
| content | Optional map from every used ID to a string denoting its file class. Omission treats IDs as distinct files |

Supply only candidates visible to the question at its time. No selected
file may equal a base file, including a dropped one, or another selected
file. For a fixed-count replacement of k trailing images set both drop and
capacity to k and provide k selected IDs. The base must already be free of
duplicate files. A class can simply be an opaque string shared by aliases.

The first example has two IDs referring to the same file. Of the six pairs
of IDs, one pair repeats that file. Two of the five legal pairs supply the
required ID, giving uniform probability 0.4. The policy picks the wrong
alias. In the second example, one selected file cannot cover two missing
clues. In the third, a dropped clue cannot be selected again.

The output has one record per input, in the same order. The fields legal and
successful are exact ID-subset counts at the realized number of additions.
The program uses integer polynomial coefficients with no enumeration.
The fields possible_at_count and possible_at_capacity distinguish changing
only the chosen IDs from allowing up to the full capacity with the same
retained prefix. A choice_miss is an observed failure that is feasible at the
realized count. A requires_more case becomes feasible only with more slots.
Neither flag predicts the effect on answers. The program writes no IDs.

### From retrieval to answer credit

Run the summary command on the example file. The outputs contain counts,
indicators and scores only. The example input contains artificial IDs.
The first record has every required ID on retrieved turns, lacks one in
the base and could have delivered it at the same count. The second gains
one ID and remains incomplete. The third evicts a required image.
The answer changes in those three records are illustrative.

Each optional input below must appear on all rows or on none. The first
four lists above still suffice for the allocation audit.

* **retrieved** holds all distinct image IDs attached to retrieved turns
  before truncation or expansion, even when not in candidates. A delivery
  gap requires complete retrieval and incomplete base delivery.
  In retrieval.all, divide base_incomplete.weight by retrieved.weight if
  the denominator is positive. repairable and repaired count subsets of
  base_incomplete. retrieval.partial covers the complementary rows.
* **credit** is a two-number list [base, final] on a 0-to-1 scale.
  Use the mean base credit for the same question and order. The change
  is final minus base. Net credit sums weighted changes. Divide by the
  number of questions and multiply by 100 for contribution_points.
  These are contributions to the overall difference, not within-group
  effects. Replacing or removing an original can also shift answer scores.
* **question**, **order** and **run** are optional together. Use nonempty
  local strings and a distinct triple for each draw. Keep required IDs
  fixed within question, and the base list and base credit fixed within
  question and order. Give every available run in one order equal weight,
  every observed order in one question equal weight and every question
  one unit of weight. Without the three fields each line is a separate
  question. Provide one row for each observed draw. The program cannot
  infer absent orders. Record exclusions separately.

The summary reports raw draws and effective question weight. rates_pct
gives percentages. Under changes, an evicted required ID takes precedence
over any new ID. Otherwise the four groups distinguish prior completeness,
no new required ID, a partial repair and newly complete delivery. Review
the individual new_clues and lost_clues counts for simultaneous gains
and losses. The output never includes the local grouping keys.

For the paper's Table 22, group by question, order and run as above.
For Table 3, pool available records within a question. To do this with
a common base list, omit credit, use one order label and encode the
original order and run together in a distinct run key. Missing draws
can make the two weighting rules differ. To check a single run, filter
the inputs before applying the command. Do not enter private histories,
image bytes, answers or identifying text in these records.

## Scope

The arrays in outcomes.json cover MemEye, Mem-Gallery and MEMLENS 32K. This audit cannot
recheck the semantic correctness of individual judgments, recover raw benchmark inputs,
regenerate model completions, rebuild an index or establish independence of
model training. See the paper for the prompts, source revisions, exclusion rules,
and the distinction between historical and newly collected observations.
The code uses the Python standard library. The numerical arrays contain no
question text, answer strings, images, identifiers from the datasets, API logs
or author paths. Some arrays retain ordinal group membership and record order
for deterministic resampling. They are not designed to prevent linkage to public
benchmarks. Use for scientific review and noncommercial research only. Do not
try to identify individuals. The source benchmarks retain their original terms.

## Reading outcomes.json

Each top-level array uses positional columns. Within an array, each row is one
question unless specified otherwise. A list code indicates equality only within
the current question. Group codes are local ordinal indices. Null denotes an
unavailable value. Booleans denote predicates. Stored scores are fractions,
while the output uses percentage points for means and differences. See the
following schema alongside the named functions in reproduce.py.

* **open, mc** contain history, cell, nine primary systems, nine second-backbone
  systems, then the primary base, no Zoomer and no appended originals.
  SYSTEMS in the script specifies system order. Y is the outer cell axis in
  increasing order and X the inner axis. Each system holds repeats, each
  containing one score or four rotation scores. Macro estimates average
  available repeats per order before pooling available observations within
  each cell. Question contrasts give zero to an order with no scored repeat.
  A recorded numeric zero remains zero throughout.
* **completion_trace** contains 371 open rows, then 371 choice rows in
  the same order as open and mc. Each row has the history code, number of
  clue IDs missing from the first base, a bit for identical ordered IDs
  in both base runs (true by construction for choice), then three runs of
  new clue counts, with one or four orders. Null denotes an absent draw.
  The exporter checks that every recorded full list extends that order's
  first calibrated base and that the second open base has the same number
  of missing clues. Recheck counts with cap, reach and, where complete,
  the three pending lists in repeat. Count distinct annotated IDs only.
  A crop cannot add an ID.

  For each available run subtract the mean calibrated credit for its
  question and order (one choice run or two open runs). Assign the result
  to one of four groups according to the first base and the additions.
  Divide by the number of available runs for this order and the number
  of orders. Within each group, sum over all 371 questions for net units,
  then multiply by 100/371 for points. Use archived numeric credits. These
  totals decompose the question contrast, not the twelve-cell macro score.
  A question may contribute to several groups. first_base uses the first
  base answer only. unchanged_minus_completed compares the first three
  groups together with the last. Use 5,000 paired question draws with
  seed 20261228 and separately flip whole histories.

  For an additional sensitivity check raw_net weights each recorded
  choice draw equally. In each missing draw keep the observed base
  score, allow either choice outcome, and allow newly complete only
  for an incomplete base. Sum the smallest and largest compatible
  contributions to the unchanged-minus-completed margin separately.
  These are missingness bounds, not sampling intervals. An unchanged
  completeness flag can hide a partial repair. The decomposition
  cannot identify a causal effect of any group.

* **score_logs** covers every file in open and mc, including ablations.
  The columns are split (0 for open and 1 for mc), system column in
  open or mc, repeat, lines, distinct IDs, nulls, numeric failures, and a
  list of verified earlier grades displaced by failed judgments. Each
  replacement gives question index, order index, and successful credit.
  All indices start at zero. The exporter verifies equality with the
  original answer on the author's machine. It rejects conflicting valid
  grades. The primary result keeps the archived numeric scores.
  In score_logs, archived and verified each give macro followed by
  question-weighted credit for the full system, base and difference.
* **timings** gives original DeepSeek query measurements for 371 open
  MemEye rows (two base runs, three full runs) followed by 1,711
  Mem-Gallery rows (base, full) in its earlier mixed protocol. Each run
  has evidence assembly and total query seconds to six decimal places,
  then thousands and remainder of reader input and output tokens.
  Query times cover retrieval through the returned answer, excluding
  indexing and evaluation. Use the middle value or mean of the middle
  pair for the median and rank ceil(.95 n) for the 95th percentile.
  All measurements describe successful query attempts. The observed
  service and load can differ across runs. Pooled rows have the same
  weight for every query including repeats.
* **mc_reference** contains an index into mc and a cell number on the earlier
  MemEye release for each changed question. Both indices start at zero.
  The two releases are 5df4ca78eda9 (earlier) and f139f89d08bf (current).
  All questions in one history changed. Each of the other seven histories
  retains its questions, options and cells. The export checks these facts on
  the two sets of eight multiple-choice files. The audit can verify cell
  counts from the links. Verifying the original text needs both releases.
  For mc_revision, average all twelve attempts for an unchanged question,
  counting missing attempts as zero. Bound each revised question between
  zero and one in its earlier cell, ignoring all its current responses. The
  endpoints are attainable for fixed unchanged responses. Current EM per
  question follows the available-repeat convention of the main analysis.
* **navigation** follows the 28 links in mc_reference. Each row contains
  two blocks in DeepSeek and GPT-6-luna order. Each block contains the
  four fresh May decisions followed by the four fresh July decisions, in
  the published rotation order. A null marks a terminal failure, worth
  zero. For each model the primary paired contrast averages May minus
  July over the four orders for each question. Its interval resamples the
  28 resulting pairs 5,000 times. All share a single history.
  The two mixed-run macro scores keep the same 343 archived means as
  mc_revision and insert the fresh 28 question means, each in its release
  cell. The middle macro column applies the May cell assignment to the
  July responses. Its difference from July is the regrouping component.
  The difference from this middle column to May is the response component
  under the earlier weights. This decomposition depends on the order of
  substitution. Neither mixed score represents 371 fresh predictions.
* **judges** contains cell and five pairs of effective scores in DeepSeek and
  GPT-5.5 order. The first three pairs are full-system repeats, then SRAG(V)
  and M2A. Only the 367 questions with identical successful answers across both
  judge logs in every run remain.
* **gallery** contains the visual-search flag, then Mem0, A-Mem, FC(V),
  SRAG(V), M2A, calibrated base and full scores, then history. **lens** contains full,
  before calibration, A2 (calibrated base) and A6 scores. Missing values count as zero.
* **fixed** contains history, replacement count, direct-selection validity,
  feasibility category, exact uniform completion probability, lexical cue,
  completeness of retrieved turns, three replays, five new reader outcomes and
  a longer-limit rerun for the affected subset only. The categories from zero
  are no trigger, prefix complete, evicted clue, unavailable clue, insufficient
  slots, solvable by choice and duplicate content. Replays record completeness
  before additions, under a cap of twelve and at the original count. Reader
  outcomes are list code, completeness and score in FIXED order. Longer-limit
  outcomes omit the direct arm.
* **legacy** contains history, balanced-letter flag and four blocks for base
  then three full repeats. Blocks contain four scores, the same-image-list
  flag and the stable-answer-content flag. **controlled** contains history,
  direct validity, balanced-letter flag and seven arms in POLICIES order.
  Each arm has list code, image count, complete delivery, stable content and
  four rotation scores. Missing new reads count as zero. Each rotation is
  included exactly once per policy. The 262 unchanged questions contribute
  zero difference to the scaled estimate.
* **memeye** uses one row per crossed pair. Columns are history, whether
  X was repeated, six reader scores, direct credits, reranker credits and
  a reserved empty array. Score order is AX, AY, BX, BY, A repeat and B
  repeat. Credit order is the two presentations of A then those of B. Half
  credit denotes chance fallback or a tied rank. Only the four original scores enter the main
  effect and policy gains. Each pair gets equal weight.

* **memeye_removal** uses the same pair order as the MemEye
  crossed experiment. Fields are history and the two question scores under
  matched, crossed, omitted and third-image conditions. Null instead of a
  two-score array means no appropriate third image existed. These are fresh,
  interleaved reads. The earlier scores enter only a separate comparison
  between waves. The choice analysis uses the same two recorded selections
  in each wave. It computes a direct-minus-reranker difference for the binary
  label choices and another for the corresponding answer scores. For a fixed
  number of label hits, feasible_range sorts two copies of each question's
  matched-minus-crossed score. Assigning hits to the lowest or highest values
  gives the empirical endpoints relative to uniform choice. These are
  descriptive bounds using observed answers. Neither is a confidence interval.
* **phrasing** contains the history, changed-stem flag, matching order and set
  flags, two list lengths, Jaccard similarity, seven pairs of coverage flags
  in VIEWS order, and five archive flags. The two columns of each pair give A
  (open) and B (choice stem without options). Net differences use B minus A.
  The seven views are hybrid top 10, equal prefixes, hybrid top 5, lexical,
  vector, all fused turns and the first 60 images of retrieved sessions.
  Archive flags give equality of units, turns and top images, followed by
  archived completeness for top images and turns. The archive contrasts use
  A for archived and B for rebuilt, on all 371 questions. Discordance is
  unsigned and includes changes in either direction.

* **open_cap and mc_cap** contain a history code and three repeats, each
  comprising one open or four choice records. Missing traces are null.
  A nonmissing record gives the number of matched IDs outside the base,
  the four numbers appended after suppressing duplicate file contents,
  five completeness bits and feasibility of complete coverage with at most
  two picks. Counts are ordered first two, first and last, last two and all.
  Bits include the base before those four alternatives. A two-slot oracle
  could supply the missing clue IDs only if they occur among the matches
  and obey the same byte constraints. The pooled mean averages statements
  over available records within each question and then across questions.
  The bounds instead let each missing record contribute any paired difference
  from minus one to one and divide by the full planned number of records.

* **open_reach and mc_reach** align one-to-one with the cap arrays. Within
  each available trace the first flag indicates whether the matcher was
  activated. There are two more records, one for required IDs and one
  allowing equal file content. Each contains observed complete delivery, a
  flag for a conflict with content deduplication, and a sorted list of the
  earliest stage where each missing clue is available. Codes 0 through 3
  are matching output, previews, full retrieved sessions and entire visible
  history. The original base is fixed. If there is no byte conflict, complete
  delivery requires that all missing labels be available by the specified
  stage and that their count fit the append budget. The report crosses stages
  with 1, 2, 4 or unlimited extra slots. The two-slot increments follow this
  order. The final step relaxes the slot count. Wider candidate pools can
  change the activation and selection decisions. The active_previews_2 field
  freezes activation. The steps omit one history at a time and separately
  summarize each repeat using questions with a trace in that repeat.
  These are label-informed ceilings for delivery only.

* **open_repeat and mc_repeat** give one triple per option order (one per
  open question). Codes -1, -2 and -3 exclude a missing record, changed
  ordered base or changed ordered previews, in that order. Each included
  triple contains file classes, three lists of pending IDs, and the subset
  of those IDs required to complete coverage. Local IDs are positions
  within the union of pending IDs sorted by preview order. File classes
  start at zero. A class of -1 conflicts with an existing base file.
  The aligned reach records supply the total number of missing labels,
  including those never matched. The vote_order function receives only
  the first two fields. It ranks IDs by descending vote count, ascending
  sum of positions, then ascending local ID. It skips files already used.
  The comparison gives each draw exactly as many new images as originally
  delivered. The secondary up_to_two rule allows a longer prefix when
  available. The single, any and union ceilings respectively average the
  three label-informed bounds, allow the best one, or allow mixing all
  three lists. We average included orders within a question. Counts of
  better, worse and changed are over individual draws. Other event counts
  are over triples. The bounds instead average all scheduled orders,
  allowing changes of either sign on excluded triples. These analyses
  compare delivery alone. They reuse the original runs.

* **open_slots and mc_slots** have the order and missing entries of the cap
  arrays. Each tuple stores the eligible ID count, number of pairs with
  identical bytes, size of the sole required file class (zero unless one
  missing ID is available and compatible), and the exact legal and successful
  subset counts. The realized number of additions comes from the first
  length of the cap array. The reach records give the remaining labels and
  file constraints. The at_count function checks both counts with separate
  formulas for zero, one and two additions. Uniform delivery uses equal
  weight per legal unordered set of IDs. The rates average records within
  questions. The bounds assign extreme values to missing records before
  averaging all scheduled records. Images added are counted after filtering.

* **open_fill and mc_fill** keep every actual addition fixed. Records line up
  with the cap arrays. Each record contains the number of eligible IDs, the
  number of further images added, the number of legal ID sets at this size,
  the number that complete coverage, the sum of clue counts across those sets
  and three pairs of outcomes. Each pair is a coverage flag and the number
  of new clue IDs. The order is image-and-turn cosine, retrieval-key cosine
  and earliest preview. Counts and coverage exclude newly selecting any file
  already present in the delivered list or question. The uniform reference
  averages all legal sets. Source minus uniform compares observed decisions
  with this exact expectation, so a question can lose by a small fraction.
  The new_clue_pct field divides the question-weighted mean number of further
  clue IDs by the corresponding mean number of further images. Gains count
  records relative to retaining the original list alone.

* **natural** contains the history index, original number of base images,
  whether the original first selection supplied the missing clue, and three
  raw grades. The order is matched view, alternative view and no added view.
  The program maps 0 to 0, 0.25 and 0.5 to half credit, and 0.75 and 1 to
  full credit. The primary contrast uses the first two conditions, sharing
  one new image slot and identical text. These are newly generated answers.
  The eligible questions are defined with labels, and neither the sample nor
  the missing image should be treated as known at inference. The two
  by_selection strata use the same rule on different questions and are
  descriptive. Equal weighting of the seven history means is a sensitivity
  check. Null grades score zero in the main analysis. The bounds vary each
  missing value over the full score range.

  The two 3 by 3 matrices count transitions for the same 56 questions.
  Rows describe the omission or alternative-view condition. Columns always
  describe the matched view. Each axis runs from zero through half to full
  credit. Count a full switch as one and the other changes as halves.
  These counts contextualize panels (a) and (c) of Figure 8. The individual
  thumbnails and text, and the separate zoom example in (b), cannot be
  reconstructed from the numerical archive.

* **paired_backbone** covers 371 open questions followed by 371 choice
  questions in the same order as open and mc. Each row gives the history,
  cell, a flag for the higher-numbered member of a duplicate pair of
  base requests, and an array with one open or four choice orders. Each
  order gives the numbers of added originals, crop views and detail
  upgrades, followed by either a single shared response or two responses
  (base then full). Each response records the raw grade or exact match,
  reader usage and judge usage, in the format below. Score choice locally.
  Missing outcomes earn zero. The extreme imputations keep shared scores
  equal. The complete-pair check requires all orders. Equal inputs are
  shared only within the same question and order.
  Average over orders, then questions within each of twelve cells, then
  cells. The two primary 97.5% intervals use 10,000 paired question draws
  within cells, resetting seed 20261230 for each format. History flips
  preserve these weights. For a dropped history leaving a cell empty,
  keep its original weight and bound its contribution by the full score
  range. The by_question estimates give all questions equal weight.
  Conditional estimates pool the individual orders that meet each
  criterion. Orders with new originals may also have detail changes.
  Reader totals by arm attribute shared costs to both arms. The distinct
  totals count them once. The three earlier full runs in mc and open
  remain separate from this new batch.

* **open_policies** keeps the same question order as open and fixed.
  Each row gives history, cell, original base size, preview count, number
  of missing targets, number of these visible in the pool, three arms
  and two selector records. The arm order is base, Direct and Locator.
  Each arm gives a within-question request index in first occurrence
  order, counts of images and previously unseen turns added, number of
  missing targets supplied, raw grade, read usage and judge usage.
  Null raw grades score zero. Raw grades 0, .25, .5, .75, 1 map to
  0, .5, .5, 1, 1. Identical messages share the entire outcome within
  the question. A missing shared grade cannot contribute to the gap
  even in the extreme imputations. The two selector records give
  success, the count of distinct in-pool selections before removing
  delivered IDs, whether the matcher ran, whether fallback ran, and
  selector usage. Direct has no decomposer. The trigger matrix counts
  the number of images actually appended, with Direct defining rows and
  Locator columns. Histories and cells are indexed from zero.
  Each usage vector gives logical calls, known HTTP attempts, thousands
  and remainder of input tokens, thousands and remainder of output
  tokens, and the number of prior failed checkpoints. Only returned
  usage is observable. Per-arm reader totals include shared messages.
  Use distinct_reader and distinct_judge for actual totals.
  The primary J comparison uses 10,000 paired question draws, seed
  20261230, at 95%. Exact flips preserve histories. Equal-count and
  coverage subgroups condition on selection and are descriptive.

* **support** records one natural Mem-Gallery omission per question.
  Columns are conversation, type (GALLERY_TYPES), retained image count,
  question image count, turn distance, three pairs of support votes and
  three outcomes. Arm order is M (target), F (alternative), O (no addition).
  Vote order is GPT-5.5 then Qwen3-VL-Plus. Codes 0, 1, 2 and 3 denote
  supported, unsupported, uncertain and invalid. Null means unavailable.
  Map these to 1, 0, .5 and .5 and give null half credit for prediction.
  Vote counts follow this order with a fifth count for nulls. The three
  category agreement matrix and unweighted kappa use valid letters only.
  Each available reader outcome gives public whole-answer EM, F1 and a
  length-limit indicator. Two null scores flag an empty reply even when
  the service returned a finish reason. A missing answer earns zero. The primary outcomes
  are the M minus F EM difference and the slope of this difference on
  the M minus F difference in mean support votes, with an intercept.
  For each of 10,000 samples draw the original number of conversations
  with replacement using seed 20261230. Carry their questions with them,
  repeating an entire conversation for each draw. Retain question weights.
  The two 97.5% intervals use the outer 1/80 order statistics on each side
  (zero-based indices floor(n/80) and n-1-floor(n/80)). Report undefined
  slopes and withhold the slope interval if fewer than 9,500 draws give a
  varying predictor. Descriptive checks include F1, omission, separate
  raters, and dropping each conversation. Unique means both raters support
  M and reject F and O. Available means they both support F or both
  support O. Other covers the rest. Only the two raters saw references.
* **views** contains one fresh triple of outcomes per question. First field
  0 indicates the 56 earlier MemEye cases (in the same order), 1 the 46
  natural MEMLENS omissions and 2 the 213 MEMLENS cases originally complete.
  The other fields are history (MemEye) or task (MEMLENS, in lens_reach
  order), retained image count, target count and turn distance (the last
  two null for MemEye), two selector letters, raw grades [M,F,O] and three
  output-limit flags. The two letters use codes 0=A, 1=B, 2=tie, 3=invalid.
  M is A first and B second. Count ties and invalid selections as half.
  MemEye maps the five grading bands to [0,.5,.5,1,1]. MEMLENS is binary.
  Null answers or grades receive zero in the main contrast. The bounds
  penalize missing grades on either side in turn. M appends a target, F
  appends a same-session alternative, O leaves the shortened list alone.
  For both natural groups estimate M minus F, resampling questions 10,000
  times with seed 20261230. Report percentiles at zero-based indices 125
  and 9874 for two 97.5% intervals, and 250 and 9749 for 95%. Keep all
  three arms and both orders together. Only the MemEye history flips use
  whole histories. The two groups on MEMLENS condition on different
  questions. Subtracting their means cannot show an effect of the original
  retrieval decision. Given the two-order target hit fraction c and
  measured answer gap d, the gain over uniform choice is (c-.5)d. The
  list was built using labels and has only two candidates. The additional
  standardized comparison uses the task counts of the actual omissions.
  Reweight originally complete questions in these same tasks and drop
  tasks with no natural cases. Independently resample within each group
  and task at the original size, retaining the task weights. This check
  was added after inspection. It does not equalize the questions. The
  exploratory reader_change compares the new M minus F for each question
  to its earlier three-draw mean, with the same paired resampling. Reader
  and batch both change.
The optional grade_stress check uses both judges' mapped credits. Give every distinct answer within question one signed weight.
Count its occurrences in M minus F, or M minus O. For the reader contrast,
triple the second reader's signed weight and subtract the sum over three
repetitions, then divide by three. Combine identical strings before
bounding. Zero weights cancel. For every disagreement let credit range
over [0,1], sharing it across identical answers. This gives row zero of
path. Each later row permits changing one more agreed grade, up to the
first row reaching or crossing zero. Lower and upper endpoints can change
different answers. The calculation does not assume either judge is right
when they disagree and does not estimate a probability of shared error.

* **review_grades** contains one five-band Qwen3-VL-Plus score per
  within-question answer code in answer_ids, in ascending code order.
  A null is an unavailable grade. All observations of a repeated answer
  share its grade for this check. Restore the original multiplicities
  when scoring each arm. Apply the official 0, .5, .5, 1, 1 transformation.
  The primary sensitivity quantities are the change in M minus F under
  the new judge on the three DeepSeek repeat readings and the new reader.
  Use 10,000 paired question draws with seed 20261230 and 97.5% intervals
  for the two comparisons. Complete uses whole questions with no missing
  grades in the contrast. The bounds vary each absent grade from zero
  to one using the same value wherever its code occurs. In the confusion
  tables, rows are old grades and columns new, in order 0, .5, 1.
  Observed counts every use and unique counts each answer once per
  question. Missing grades are excluded only for agreement.
* **answer_ids** links exact saved answer strings on each of the 56
  natural MemEye questions. Each row has the three arms M, F and O.
  The five codes per arm cover the first reading, three fresh repetitions
  and the new reader, in this order. Codes start at zero for each
  question and are assigned in order of first appearance. A code has no
  relation to any other question. The exporter makes no changes to the
  stored answer text. Repeated responses allow checking the consistency
  of their grades. For the three repetitions only, strings_foil and
  strings_omission use the same comparisons and resampling as for
  credit disagreement below. A string difference can be entirely stylistic.
* **natural_repeat** follows the same 56 questions in their original order.
  Each row contains the zero-based index, history code, original base size,
  first-run selection flag and three new panels (matched, alternative,
  omitted). Each panel contains three fresh draws. A draw has the raw
  grade, a code for exact equality of the prediction string within that
  question, and a flag for provider-reported reader output above the
  requested limit. Codes start at zero in order of first occurrence and
  have no meaning across questions. Missing grades count as zero, and
  the complete-case check drops any question missing one of nine grades.
  The initial grades do not enter the repeated estimates.

  Across is the fraction of unequal rubric credits among nine cross-input
  pairs per question. Within is the corresponding fraction among six
  distinct within-input pairs. The signed difference can be negative.
  Resample questions 10,000 times with seed 20261229, retaining all nine
  draws and using order statistics 251 and 9750. Omit redoes the average
  without each whole history. The score change uses mean credit instead.
  The 20 possible splits of six scores into groups of three, counted with
  multiplicity, give a further exploratory upper-tail check under input
  exchangeability within each question and independent reassignments across
  questions. The test uses the sum of 18 times the signed differences to
  avoid floating-point ties. It tests distributional changes, not gains.
  The overage check drops entire questions above the requested output cap.
  The switch check uses original grades only to identify zero-to-full or
  full-to-zero cases. It counts continued direction in the new means and
  strict agreement in all nine cross-input comparisons separately.

* **importance** indexes the 55 natural rows with at least two labeled
  images. The four fields are the zero-based natural row index, new raw
  grades, zero-based positions of the deleted slots in the full list, and
  an optional record linking a previous paired deletion. The first grade
  is for the complete list. The rest are in slot-deletion order, starting
  with the view that was missing from the base. We average grades after
  deletion of a delivered clue within each question before comparing with
  deletion of the missed clue. A positive difference means a larger loss
  on removing a delivered clue, on average. The earlier record gives the
  zero-based index of the earlier target within the deletions, then its
  included and omitted effective scores in the paired study. Zero means
  the initial target in both studies was the same. The corresponding
  comparisons use earlier answers for context, never to replace the fresh
  observations. Each earlier question occurred in only one pair, while
  this table uses individual questions. The bootstrap resamples questions
  and the history check keeps each of the seven histories intact.

* **extension** covers 48 further questions, including 36 with multiple
  missed clues. The fields are history, completed list length, number of
  previously missed clues, whether all misses were available in the previews,
  raw grades, and deletion positions. Grades start with the complete list.
  The remaining grades and zero-based positions cover all missed clues
  first, followed by all delivered clues. We subtract the mean for delivered
  deletions from the mean for missed deletions within each question. The
  primary estimate averages questions. The secondary pooled analysis adds
  the 55 importance rows with one vote per question. History zero is absent
  in the earlier sample, so its history numbers shift up by one when
  pooled. History three is absent from the new batch. Each deletion
  comparison uses 10,000 question bootstrap draws. Neither question
  resampling nor pooling makes the two batches independent across histories.
  history_mean weights the observed history means equally. Nulls and raw
  scores follow the conventions in natural.

## Mem-Gallery exact match and output conventions

The gallery_format rows align with gallery, including the conversation code
in the last field of gallery. Each row starts with a category code in the
order AR, CD, FR, KR, MR, TR, TTL, VR, VS. Seven metric arrays follow, in
the same system order as gallery. Each stores raw EM, raw F1, raw BLEU-1,
blind EM, EM before sorting, formatted EM, formatted F1 and formatted BLEU-1.
The report averages all questions, giving the same weight to each. It
resamples the 20 conversations together across systems 10,000 times. The
leave-one-out range drops one entire conversation at a time.

The formatter was specified after inspecting response prefixes and raw
overlap. Blind maps only a leading whole-word UNKNOWN to "Not mentioned."
Next, for conflict detection (CD), retain a leading Yes or No alone. For
image search (VS), emit every explicit D#:IMG_# in the order written.
Finally sort those pairs numerically by day and image, preserving repeats
and digit widths. Each step retains prior changes. No reference is used in
formatting. The source benchmark requests output shapes by type. The
other four lexical columns use the same raw and final strings as EM.

Outcomes were computed locally with the benchmark normalization, Porter
stemming for unigram F1 and NLTK sentence BLEU-1 with method 1 smoothing.
The audit starts at the per-item lexical scores. Recomputing those scores
requires the private predictions, the benchmarks and their scoring code.
These answer-format comparisons do not change the historical mixed score.

## Checking which Gallery questions have an image target

The gallery_reach array shares the 1,711 rows and conversation codes of
gallery. Each row contains conversation, VS flag, presence of a clue
annotation, any retrieved clue turn in the base, failed resolution, shared
file between a question image and a preview, shared file between a question
image and a clue image, answer-ID status, clue target and answer target.
The five status codes are zero for non-VS, one for no parsed IDs, two for
an out-of-history ID, three for valid IDs different from the linked images
and four for valid IDs identical to them. Null targets are excluded from
coverage rates. The historical delivered error category includes the sum
of delivered, text and no_clue in gallery_reach.errors.

Each nonempty target records observed coverage, whether a duplicate file
prevents exact completion, and the sorted earliest access levels of each
missing label. Zero means matched, one means visible in the first 60
previews, two means elsewhere in retrieved sessions and three means
elsewhere in the history. The remaining fields are the number appended,
eligible preview count, count of duplicate-file preview pairs, size of
the sole required file class when one missing ID is eligible, number of
legal sets at the observed count, and number of such sets that complete
the target. Repeated query files are flagged separately. Removing these
questions gives the no_overlap check.

counts gives totals, including expected complete lists under uniform
choice. gap is the two-slot preview ceiling minus the two-slot match
ceiling in percentage points. Resample whole conversations 10,000 times,
preserving their question counts. strata gives counts and sums of answer
credit before and after running the full system. These groups use observed
lists and do not isolate a causal effect. The answer and clue_aligned
fields compare two target definitions on the same image-finding questions.

## MEMLENS 32K fixed-answer regrading

The lens_judges rows follow lens and lens_reach in question order. Each
row contains the task code, a flag for membership in the published subset
of 195 questions, three within-question group indices and a list of groups.
The systems are full, calibrated base and earlier. This differs from the
column order in lens. The archived DeepSeek scores use columns 0, 2 and 1
of lens. A null index denotes the single missing full-system answer. It
earns zero in totals and is excluded from agreement on answered items.

One group means one distinct grading prompt for that question. Equal
answers share the grade within a question. Each group contains three
records in order, GPT-5.5, Qwen4-Max and Qwen3-VL-Plus. Each record
stores a binary credit, parser code, output-limit flag, input tokens,
output tokens and attempt count. The parser codes 0, 1, 2 and 3 denote
a numeric answer_score, a prose verdict, a bracketed score and a zero
default. The public parsing rule also applies to length-limited replies.
The audit checks that a default cannot receive credit. The cap_zero and
cap_one counts set every capped decision to zero and one respectively.

Only the three new judges use the unmodified public grading prompt.
None of the four judges is the original benchmark judge. Counts for
the nested subset and per-task results are descriptive. Panel differences
use 5,000 paired question resamples conditional on archived answers.
Omit_type removes one task at a time. Pairwise agreement reports the
direction of disagreements and Cohen's kappa on answered items.
All_credit counts answers credited by all four judges and is a sensitivity
analysis. The data contain no judge rationales, user messages or request IDs.

## MemLens target definitions and shared contexts

lens_reach follows the 789 rows in lens. Its fields are task code,
two lists of ordinal session groups (answer and background), presence of
a marked turn outside the answer sessions, repeated ID in the full history,
repeated ID among preview occurrences, failed resolution, three target
sizes and three numerical delivery records. Tasks in order are information
extraction, temporal reasoning, knowledge update, multi-session reasoning
and refusal. In by_type the first four tasks have counts for one and
multiple target images. Refusal has no nonempty targets.

The primary proxy uses distinct IDs attached to marked turns in this
question's answer sessions. The wider proxies use all images in those
sessions and all images on marked turns anywhere. These are alternative
annotation rules. Use them in that order both for sizes and for delivery
records. A null record means no picture target under that rule. An empty
outer list of records means the single lost reader trace. The other
records follow the nonempty Gallery target schema. The sets field gives
totals, including expected counts for uniform. The aligned groups hold
questions fixed across the three target definitions.

The gap is the increase in the two-addition ceiling when choosing from
all previews rather than matches. Its interval uses 10,000 question
resamples, conditional on the observed inputs. Background sessions
recur across questions. The omit_background field separately excludes
all questions using one recurring background session at a time. Each
omission uses the 633 evaluable questions before removing that group.
The credit field partitions all historical answer scores, scoring
the single failed full-system answer zero as in lens. Session group
membership permits testing overlap but increases linkage risk. No
original session names, image names or question IDs are included.

## Filling slots without reading the labels

The proposals array contains 2,870 rows. Each holds a dataset code, question
index, group code and one record per run. The 371 open MemEye questions have
three records each. All 1,711 Mem-Gallery and 788 MEMLENS questions with
available lists enter allocation, even those with empty targets. The missing
MEMLENS trace cannot contribute. Each record contains the observed count,
number of missing target IDs at the base (null for no targets), observed
completeness (false for no targets) and up to two [cost, required] pairs.
Start with the base, before any observed additions. Apply the same proximity
cost described below, keep the cheapest proposal per file, break ties in
preview order and retain up to two distinct files. Use only the costs and
the sum of counts within a run for the pooled rule. At the boundary take
a uniformly chosen subset of the tied proposals without replacement.
A question needing d tied proposals has probability C(s,d)/C(t,d) of
getting them all if s slots remain for t proposals and its other requirements
are met. A choice above the boundary cannot be supplied. At the original
count take each question's first k proposals. The flags are used for scoring
only. The omitted-history check recomputes the budget and cutoff. In the
Markdown summary, each MemEye question contributes three lists to the total.
Question weights are unchanged because each contributes equally.

The proximity array contains 2,134 questions in three consecutive blocks.
Each row gives corpus (0 MemEye open, 1 Gallery, 2 MemLens 32K), zero-based
source row in open_fill, gallery_reach or lens_reach, history (task type
for MemLens), and a list of runs. MemEye has three runs per question.
Gallery requires a nonempty linked image set. MemLens requires images on
marked turns in the answer sessions and an available input trace.

A run stores the previously added count, the number of target IDs still
missing and an array of eligible IDs in preview order. Each ID is represented
by a within-run file class, its minimum proximity cost, its best exact
turn rank (zero if absent), and a Boolean marking a missing target. Only
the last field and the missing count are used for scoring. No class numbers
link across runs. Ordered statistics may still be linkable to public data.
The inputs to the minimum are omitted, so the numeric replay starts at
the per-ID costs. It repeats ranking, byte deduplication, exhaustive counting
of valid subsets, coverage scoring and paired resampling.

To apply the rule to a new history, run the following example in the
unpacked directory using stock Python. The list of turns includes all
text-only turns. Session identifiers need only be unique within a history.
The hits are zero-based turn indices in retrieval order. The keys of the
content mapping are image IDs and the values are file equivalence classes.
Supply the query file classes as the exclusion set, and two minus the
number of additions already delivered as the remaining capacity.

~~~python
from diagnose import rank_previews

turns = [("s", ["a"]), ("s", []), ("s", ["b"]), ("s", ["c"])]
n, costs, picks = rank_previews(turns, [2], ["b"], {"a": "A", "b": "B", "c": "C"}, set(), 1)
assert n == 3 and costs == [("a", 3, 0), ("c", 2, 0)]
assert picks == {"near": ["c"], "hit": ["a"], "order": ["a"]}
~~~

The function first takes up to 60 preview occurrences in history order
from sessions with hits and excludes files already shown or in the query.
For each distinct ID it minimizes one-based hit rank times one plus the
absolute turn distance, over same-session hits and eligible occurrences.
The hit control sorts by exact turn rank, then puts all remaining IDs last.
All ties follow first preview occurrence. Each method skips duplicate files
until the slots are full or the pool is exhausted. Uniform averages over
all legal equal-size unordered ID sets. The limit keeps prior additions.
It can be lower than the two-slot ceiling obtained by replacing them.

Report fields under proximity.memeye, proximity.gallery and proximity.lens
give complete coverage in percent, gains in numbers of traces (fractional
for uniform), percent of additional IDs in the target and paired differences
in percentage points. Average the three MemEye runs within a question.
Resample whole histories for MemEye and Gallery, questions for MemLens.
Omit one history or one MemLens task type at a time. The intervals are
descriptive. No new answers were generated for these lists.

## Linking the two experiments without mixing their answers

The attribution rows follow the same 109 pairs as memeye_removal and memeye.
Within each pair the two entries follow the original A and B questions.
Each entry stores a row index in fixed, then five flags about the target
in the changed slot for that question. They indicate membership in the
base, in its first equal-count replacement, in the preview pool, and
whether the base includes a file with identical bytes or identical decoded
pixels after reader encoding. This information was joined by ID locally.
The linkage, flags and source grades are inputs to the numerical replay.

Use columns 1 and 3 of memeye_removal (indices start at zero) for matched
minus omitted. For the earlier swap use the first minus second and fourth
minus third values of the score list in memeye. Preserve the sign of both
gains and losses. Within each group, conditional divides by group size.
Contribution instead divides by all 218 questions, including the zeros for
other groups. Report both in points. For the missed-image contribution,
resample whole question pairs and, separately, histories with replacement.
The sign check exchanges conditions together within each history.

This accounting groups responses to constructed lists by what was present
in a different retrieval run. It does not predict the gain from adding
the missing images to the real base, or represent an upper bound on it.

## Choosing among recorded lists

The menus analysis uses only the fixed and controlled arrays. For the
120 open questions with replacements, compare Locator with reranking and
include direct selection on the 112 valid questions. A failed direct
selection retained the original list, which does not satisfy the specified
replacement count. For the 109 choice questions, make two separate
comparisons, one for adding and one for replacing. Each uses Locator,
uniform and direct. The recorded choice fallback duplicates the uniform
input. Collapse identical ordered inputs before applying the following rules.

Within each question give all distinct lists equal probability. Then give
equal probability only to lists with maximum binary coverage on that
question. If all lists lack a clue this still includes every list.
coverage and maximum give the two expected coverage percentages. uniform
and preferred give their respective answer scores in percent. The effect
is the second mean minus the first, in points. mixed restricts to questions
with at least one list of each type and contrasts their complete and
incomplete conditional means. Intervals resample 10,000 times by question,
holding the sets of lists and scores fixed. strict repeats both choice
studies with correctness required on all four orders.

ties counts questions with multiple maximizing lists. different_scores
counts questions where maximizing lists have different answer scores.
maximizers gives the attainable minimum and maximum mean score over
assignments with the largest attainable complete count. unrestricted
drops that constraint. covered_width and uncovered_width split the
maximizers range by whether completion is possible among the available
lists. These ranges use the observed scores including zeros for failures.
missing_bounds varies each failed answer from zero to one only for the
effect, keeping its value shared wherever the input repeats. The bounds
describe fixed, recorded alternatives. They cannot identify performance
on new images, new model draws or a new corpus.

## Uncertainty

The fields wins and losses count sampling units, as given by units. These
are question pairs for the crossed and removal experiments
and individual questions for fixed-count, stem and seven-policy
comparisons. The additional fields question_wins and question_losses count
individual questions even when the resampling unit is larger.

The fields ci_97_5 give 97.5% intervals. These wider intervals were specified
for two planned comparisons. We retain this correction for the constructed MemEye pairs.
The 56 actual misses use question intervals. All ci fields give 95% intervals.
Each contrast starts a new pseudorandom stream seeded with 20261228. We
resample questions 5,000 times for earlier work, stem sensitivity and the seven-policy study,
and whole pairs 10,000 times for
crossed studies. Endpoints are sorted bootstrap entries at zero-based indices
N/40 and N-1-N/40. The sign test discards ties. Where reported, the separate
history flip enumerates all sign assignments of grouped totals. Omissions
drop one group at a time. For the earlier question-level differences in gallery and lens, each question
is its own unit. The separate gallery.histories field samples 20 conversations
10,000 times and retains question weighting, allowing the denominator to vary. Results condition on the recorded choices, model
draws and sampled histories. Supplementary contrasts are descriptive. A
non-significant difference does not establish equivalence.

The macro audit draws questions within each cell 5,000 times, keeping all
rotations, repeats and systems together. Each main-table column has its own
band. The radius is the 95th percentile of the maximum absolute deviation
from observed contrasts within the column. The primary model includes eight
baselines and its calibrated base. The second has eight baselines. The
history exchange check swaps all records of two systems within a history and
recomputes all 12 cells for all 256 configurations. It assumes exchangeability
and is descriptive. complete_omissions gives the range after deleting a
history that leaves all cells represented. partial_bounds retains the 12-cell
weights and allows each completely absent cell to contribute any difference
between -100 and +100. These are sensitivity bounds, not confidence intervals.

## Direct generation on Mem-Gallery

**gallery_direct** contains the same 1,711 questions in gallery order.
Each row consists of the history index, type index in gallery_format order,
one or two reader records, two outcomes (calibrated base then full) and
a list of grades scoped to this question. A single reader record applies to
both arms when the serialized requests are identical. Different requests
with identical returned text still share one grade for the question.
The archive contains the numeric results of these checks. It cannot verify
prompt text, rerun the models or identify which two strings were equal.

The reader fields give the service alias index (0 to 2 for the three
reported spellings of the same requested model), the length-limit and
empty-output flags, thousands of input tokens, remaining input tokens,
output tokens and request attempts. A null marks terminal failure.
Each outcome holds EM, token F1, BLEU-1 and one additional field. That
field gives the image-ID set match on visual search, the local grade index
on other questions and null on missing or blank replies. Each grade stores
the raw rubric value, input and output tokens and HTTP attempts. A null
grade is a failed judgment. Empty replies and failures score zero.
Rubric values 0 and 0.25 give zero, 0.5 gives half credit, and 0.75 and
1 give full credit. Only the mixed measure uses these grades.

The lexical scores are for the entire response before any rewriting.
Every question counts once per arm. The primary contrast is full minus
base EM. Resampling draws 20 whole conversations with replacement 10,000
times and keeps the question weights within each draw. The leave-one-out
range omits one conversation at a time. The distinct block restricts the
comparison to questions where the two requests differ. Service totals
count each unique request once. They exclude the archived retrieval work.

## Checking answer formats against a second measure

**surface** follows gallery_format in the same 1,711 rows and seven-system
order. Each system has EM, F1 and BLEU-1 on the output-only version.
Map an initial UNKNOWN token to “Not mentioned.”, retain an initial Yes or No
alone, and sort image IDs only for an explicit list with no other prose.
This diagnostic does not use the task label. The earlier formatter uses
task labels for conflict detection and visual search. Both are post hoc.

**semantic** follows gallery. Each row contains three index lists (full,
base, A-Mem) and a local list of grades. A null index list marks visual
search or an unchanged string. Each nonempty list indexes the raw,
task-formatted and output-only versions in order. Identical strings
within one question reuse the same grade. A grade holds the raw rubric
score, input tokens, output tokens and attempts. Collapse 0 and .25 to
zero and .75 and 1 to one. Keep .5 unchanged. Compare the same edited
cases within each system. The history bootstrap samples whole conversations
and pools these cases. Sample sizes can differ across systems.

**lens_literal** follows lens_judges. Each arm (full, base, earlier) has
four equality flags for trimmed strings, normalized strings, normalized
strings after refusal mapping, and a typed check. The last check uses
whole normalized strings on extraction and updates. Other questions
require a complete refusal, number, currency amount, binary answer,
calendar date or eight-item permutation. Empty predictions receive zero.
The four-judge intersection requires credit from every judge. Agreement
excludes a missing response. This check cannot reproduce the original
benchmark judge. These data allow recounting each result. Reapplying
the string rules and the rubric requires the original text.

## Questions and options alone

The first 371 **shortcuts** rows follow mc. The last 28 follow mc_reference
and use the earlier navigation questions. Each row marks whether a query
image was removed, then gives four rotations for DeepSeek and four for
GPT-6-luna. The control sees the question and options with the public
format instruction. It sees no image, history, date field or task name.
The extra system message is as follows.

> You will only see a question and four candidate answers, without conversation history or images. Choose the most plausible answer even if uncertain. Reply with one option letter only.

A null response is a failed call. Each stored response has a credit bit,
a parser code (0 invalid, 1 extracted, 2 single letter ignoring whitespace
and case), a length-cap flag, a returned model code, input tokens, output
tokens and attempts. Within the DeepSeek request, returned codes 0, 1 and
2 stand for deepseek-v4.1-flash-1017, deepseek-v4-1-flash-261017 and
DeepSeek-V4.1-Flash. For GPT-6-luna code 0 denotes gpt-6-luna-2026-09-22.
Returned strings cannot establish version identity.

The July comparison retains all 371 questions and assigns zero to missing
full and control answers. Use four rotations once for the control and
three times for the full archive. For the macro interval sample whole
questions within each of the twelve cells. The navigation comparison
uses a fresh single run for each rotation in each condition. For each
index take full minus control, then May minus July. Resample 28 indices.
Both use 5,000 draws with seed 20261228. These contrasts also change
instructions and draw timing. They cannot identify the effect of images
or prove exposure to a particular benchmark.

### Following the same question through delivery

The four open arrays listed above use the same sorted question order. The
retrieval flag in fixed measures all target IDs in the union of images on
retrieved turns, before session supplementation. Split by this flag and
the base flag before looking at any selection outcome. For incomplete
bases compute preview_cost under the two-image cap. Count repairs in each
run and how often each question is repaired across the three runs.
The 'partial' row includes cases with no target in the retrieved turns.
The system score difference averages the three full and two calibrated
runs separately within question. The replacement score difference uses
the separate fixed-count read. Neither conditions on a successful repair.
These post hoc contrasts use the same paired question bootstrap as fixed.
The four rows in changed instead condition on realized coverage transitions
among lists that differ. Their totals are raw score units.

## Construct and score matched additions on a new system

Run this independent check after extracting the archives. It screens all
371 questions, identifies the closest eligible alternative before reading
any grades, compares the recovered pairs with the stored choices, and
recomputes the first and repeat effects for the 56 eligible questions.
It also rebuilds the full set of 144 eligible alternatives. Check
`all.target_minus.alternative` in panel.json against
`alternatives.primary` in report.json. Both use fresh readings of the
target and every alternative, including a new read of the closest one.

    python3 -I -S intervene.py --paper outcomes.json --output panel.json

For another system, start with a small example. These commands use no
network, require no accounts and make no predictions.

    python3 -I -S intervene.py --example --output cases.json
    python3 -I -S intervene.py --input cases.json --output jobs.json
    python3 -I -S intervene.py --input cases.json --draws 3 --all --output more.json

Supply a JSON array of cases in the order used for sampling. Each case has
a unique `question` key and a `history` key shared within that history.
Use the example's field names. `base`, `required` and `previews` are ordered lists
of distinct image IDs. `query_image` indicates a query containing an image.
`ready` indicates the presence of a valid prior base answer and grade,
regardless of the value. Supply only images the reader may access.
For each base or preview image, facts maps its ID to five entries in order.

1. An opaque equivalence class for the session and timestamp.
2. A class for the transmitted width and height.
3. A class for the RGB pixels decoded after transmission encoding.
4. An integer turn position, including text-only turns.
5. A Boolean indicating prior successful use in that history.

Use nonempty strings for the first three classes. Only equality matters.
The prior-use check can be disabled for a new design by setting all such
flags true. Document any change. This flag does not confer permission.

The target must be the only absent required ID and be visible in previews.
A legal alternative is a non-required preview in the same first two classes.
Exclude the base and target pixels and require both prior-use flags.
Choose the smallest absolute turn distance. Break ties by the ascending
hex digest of SHA-256 on the UTF-8 string
`20261228|question|target|alternative` with the three IDs substituted.
Each job preserves the original base order and requests one addition
or null. With --all, include each eligible alternative ID once per draw.
The paper uses one and three draws in separate batches. Job shuffling
uses seed 20261228. Keep the manifest, ID lookup and results private.

Give the reader exactly the same question, text, base images, source
labels and image encoding in all arms. Have a local adapter resolve the
addition ID to pixels, displaying only the common session and date for
that slot. The target and alternative messages should differ only at the
image payload. Removing the final image and label should restore the
omission input. Do not send job IDs, answers, annotations, ranks or file
classes to the reader. A separate authorized grader supplies a JSON array
of objects with keys `job` and `raw`. Enter a grade in 0, .25, .5, .75, 1
or null for a failed call. Use the same input, draws and --all setting.

    python3 -I -S intervene.py --input cases.json --scores grades.json --output comparisons.json

The tool rejects missing, duplicate and stale jobs. Null receives zero.
It averages effective credit over draws and alternatives within question.
Scores are target, mean alternative, omission, nearest alternative.
Differences subtract each comparator from the target. Each interval uses
10,000 paired question draws. Score resampling uses seed 20261228 for
one draw and 20261229 for repeated reads. The two-sided flip calculation
uses all history signs up to 12 histories, otherwise it returns null.
The checks cannot verify annotations, image content or a reader's reasoning
without the authorized originals.

* **contexts** keeps the 109 swap pairs and both original directions per
  pair. Each direction includes its question index (shared with fixed,
  attribution and omission_design), zero-based changing slot, presence of
  the target in the base, P+ and B+ image counts, number of *other*
  required IDs absent from B+, and four new outcomes in P+, P-, B+, B-
  order. Each outcome has a raw grade or null, reader usage and judge
  usage as for open_policies. P uses the original paired list, B the
  question's individual base context with the target inserted or moved to
  the paired position. Both use numbered session/date labels. Subtract
  the omission in each context, then subtract the B gain from the P gain.
  Failures earn zero. The worst and best possible values for missing
  outcomes use the signs +, -, -, + in that difference. Exclude affected
  questions separately for complete_delta.
  Each interval resamples original pairs 10,000 times with seed 20261228.
  Keep both directions together and compute the score per question. In
  each baseline-presence subgroup, sample only pairs with a member in the
  subgroup and keep all eligible directions. The number of eligible
  questions may vary across resamples. The two subgroups share pairs.
  Compare the paired-context gain to its earlier estimate in drift. This
  descriptive contrast is the only one using prior grades. The experiment
  varies the other text and pictures together. It does not identify a
  separate effect of neighboring pixels, wording, number of images or rank.
* **delivery_interventions** is an analysis of existing tables. Align
  omission_design, fixed and open_cap in question order. Use the seventh
  field of fixed to tell whether the retrieved turns contain all clues.
  Keep the questions with a selected pair in omission_design and check
  the target and nearest alternative against alternatives. Count actual
  completion in each of the original three runs separately. For each
  retained question and arm, average the five mapped scores on the same
  inputs as alternatives.shared. Compare target, nearest and empty, one
  question at a time. Within each retrieval stratum, draw 10,000 samples
  of questions with replacement and seed 20261228, then separately flip
  signs by whole history. The 15 repeated outcomes per question do not
  form 15 independent samples. The split was chosen after the results.

* **alternatives** follows the same 56 natural omissions. Each row holds
  a zero-based panel index, question-local IDs (target, then each eligible
  alternative by absolute turn distance and tie rank), and the outcomes
  for these IDs followed by one more for the unextended base. Each of
  those outcomes gives a raw grade or null, reader usage and judge usage
  as in open_policies. All arms are new. None of these grades contributes
  to the original or three-repeat estimates or the second-judge check.
  First average mapped credit over alternatives within each question,
  then take the paired mean over questions. The target grade is shared
  across all within-question comparisons. The primary interval resamples
  whole questions 10,000 times with seed 20261228. For missing grades,
  use zero, also dropping incomplete questions or imputing worst and best
  cases for the target-minus-mean contrast. The separate selection range
  compares the target to the highest and lowest *observed* alternative
  score per question. These extremes use outcome information and do not
  describe a selector available before answering.
  After seeing the new readings we added a separate sensitivity check.
  In alternatives.shared, only the target, closest eligible alternative
  and omission have identical inputs across all three batches. Draw order
  is first, three interleaved repeats and the all-alternative study.
  Average the five paired differences within question. Keep all draws
  together in each resample. Neither the five draws nor the 144 alternative
  IDs are independent sampling units. Check against shared in panel.json.
* **omission_design** contains one row per open question. Columns give
  history ordinal, query-image and ready flags, base, required and preview
  lists, facts, ranked tie order and the original selected pair (or []).
  IDs and class codes are local to each question. Facts prepend the ID to
  the five entries described above. Facts and ranks are present only when
  a text question has one missing clue inside the preview pool. The ranks
  preserve the original tie rule without publishing source identifiers.
  These codes can be linkable to public data. Neither raw messages nor
  source image digests are provided.
