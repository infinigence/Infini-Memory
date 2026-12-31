# InfiniSense numerical checks

Read percentages as scores or delivery rates and differences as points. Each contrast uses its own inputs. Question sets overlap. The JSON report retains full precision and additional checks.

## From retrieval to delivery on MemEye

| All clues in retrieved turns | Base complete | Base incomplete | Repairable omissions | Repaired by run | Repaired in all three |
| --- | ---: | ---: | ---: | --- | ---: |
| Yes | 234 | 61 | 57 | 16, 18, 22 | 15 |
| No | 4 | 72 | 45 | 15, 17, 19 | 13 |

Repairable uses at most two distinct additional files from previews. The following fixed-count contrast replaces images instead.


## Net answer credit by change in clue coverage

Average available runs within each order, then orders within each question. Units sum over questions. The rows describe joint outcomes, not effects of selection.

| Score | Delivery | Draws | Net units | Points | First base only (units) |
| --- | --- | ---: | ---: | ---: | ---: |
| Choice EM | Already complete | 2,803 | +3.375 | +0.91 | +3.375 |
| Choice EM | Incomplete, no new clue | 991 | +2.667 | +0.72 | +2.667 |
| Choice EM | Incomplete, some new clues | 248 | +4.833 | +1.30 | +4.833 |
| Choice EM | Newly complete | 385 | +8.125 | +2.19 | +8.125 |
| Open J | Already complete | 714 | -1.750 | -0.47 | -6.000 |
| Open J | Incomplete, no new clue | 238 | -1.583 | -0.43 | +0.333 |
| Open J | Incomplete, some new clues | 54 | +3.750 | +1.01 | +3.333 |
| Open J | Newly complete | 107 | +5.500 | +1.48 | +6.000 |

Equal weight per recorded choice draw gives a net margin of +33 for unchanged completeness over newly complete. Filling 25 missing draws bounds the margin at [+11, +56]. This is a missingness check.

## Independent selection on all open MemEye questions

| Policy | Added 0 / 1 / 2 | Images added | Complete lists | J | Selector input tokens | Reader input tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| base | 371 / 0 / 0 | 0 | 238 | 73.99 | 0 | 3122474 |
| direct | 245 / 57 / 69 | 195 | 284 | 76.42 | 3502080 | 3242384 |
| locator | 258 / 73 / 40 | 153 | 274 | 76.95 | 3534055 | 3218336 |

Locator minus Direct on 371 questions gives a J difference of +0.54 [-1.75, 2.83] (paired 95%). The two policies share 259 reader inputs. Per-arm token totals count shared requests in each applicable arm. See distinct_reader for actual usage across all arms.

## GPT-6-luna on paired, frozen inputs

| Measure | Questions | Base | Full | Gap | 97.5% interval | History flip | Equal-question gap |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Choice EM | 371 | 88.06 | 91.32 | +3.26 | [0.97, 6.11] | 0.0625 | +2.43 |
| Open J | 371 | 79.66 | 81.49 | +1.83 | [-2.38, 6.79] | 0.5000 | -0.81 |

Fresh readings of both arms, with equal weights for the 12 cells in the main comparison. Resample questions within cell, retaining all order pairs. The last column gives equal weight to each question. The full scores here are separate from the three archived runs.

## Independent readings of alternative images (Table 6)

All scores are percentages. M supplies the target, F a different view from the same session, O neither. The first two rows report the planned paired 97.5% intervals for M minus F. The final row starts with complete lists and is descriptive (95%).

| Panel | n | M | F | O | M minus F | Interval | Wins/losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MemEye GPT-6-luna | 56 | 69.64 | 57.14 | 61.61 | +12.50 | [-1.79, 26.79] | 13/4 |
| MEMLENS missed | 46 | 56.52 | 56.52 | 54.35 | +0.00 | [-13.04, 13.04] | 4/4 |
| MEMLENS present | 213 | 59.15 | 39.44 | 43.19 | +19.72 | [13.62, 25.82] | 47/5 |

Paired order screening is conditional on a label-built shortlist. Uniform and selected are expected credits over the measured choices and answers.

| Panel | Target hit | Uniform | Selected | Difference | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| MemEye GPT-6-luna | 53.57 | 63.39 | 62.72 | -0.67 | [-4.02, 2.46] |
| MEMLENS missed | 53.26 | 56.52 | 58.15 | +1.63 | [0.00, 4.35] |
| MEMLENS present | 71.95 | 49.30 | 56.81 | +7.51 | [5.28, 9.98] |

Post hoc, reweight the 163 originally complete MEMLENS cases in overlapping tasks to the task mix of actual misses. Their estimated M minus F is +4.99. The reweighted difference from misses is +4.99 [-7.77, 18.03]. Other case differences remain.

## All eligible alternatives for natural omissions

| New readout | Questions | J difference | Paired 95% interval |
| --- | ---: | ---: | --- |
| Target minus mean alternative | 56 | +10.15 | [0.95, 19.40] |
| Target minus nearest alternative | 56 | +9.82 | [-0.89, 21.43] |
| Target minus omission | 56 | +12.50 | [2.68, 23.21] |
| Nearest minus mean alternative | 56 | +0.33 | [-5.89, 6.85] |
| Target minus nearest (all five draws, post hoc) | 56 | -0.89 | [-6.61, 5.54] |
| Target minus omission (all five draws, post hoc) | 56 | +4.11 | [-3.57, 12.68] |

Each question has equal weight across 144 alternatives. Scores vary on 11 of 42 questions with several choices. Choosing a comparator after seeing the scores gives a range of +0.00 to +17.86. These extremes include variation in generation and grading.

## Which natural omissions follow complete retrieval?

Mean of five draws per question. The original three runs in the fourth column are separate.

| Retrieval | Base incomplete | Tested | Repaired by run | Target vs nearest | Target vs empty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete | 61 | 32 | 10, 11, 14 | -2.81 [-8.75, 3.12] | +8.12 [-1.56, 19.06] |
| Incomplete | 72 | 24 | 10, 11, 13 | +1.67 [-9.17, 14.17] | -1.25 [-12.92, 12.92] |

Post hoc split. Intervals resample questions, keeping all 15 answers together.

## How restoration changes with the surrounding evidence

| Initial target | Questions | P+ | P- | B+ | B- | P gain | B gain | Difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| all | 218 | 73.85 | 42.43 | 68.58 | 44.72 | +31.42 | +23.85 | +7.57 | [0.00, 15.37] |
| present | 178 | 80.34 | 44.38 | 71.91 | 43.54 | +35.96 | +28.37 | +7.58 | [-0.55, 16.20] |
| absent | 40 | 45.00 | 33.75 | 53.75 | 50.00 | +11.25 | +3.75 | +7.50 | [-8.33, 23.08] |

P uses the paired context. B uses each question's own base text and surrounding images. The same question, target and slot are used in each context. Removing the target also removes its label. Resample the original pairs together, then give each retained question equal weight. All four arms are new. The difference is P gain minus B gain.

## Prior support and answer utility on Mem-Gallery

79 natural omissions across 16 conversations. Each auditor received the reference and one input before new answers. The reader received no reference. Both primary intervals resample conversations.

| Estimate | Points | 97.5% interval | Valid draws |
| --- | ---: | ---: | ---: |
| M minus F, whole-answer EM | -2.53 | [-8.70, 3.23] | 10000 |
| EM slope per unit of support | +26.98 | [-51.08, 87.24] | 10000 |

The slope is an association. Both human agreement and performance on new histories remain unknown.

## Independent judge on the 56 natural MemEye omissions

| Reader batch | Original M minus F | New M minus F | Change | Interval for change |
| --- | ---: | ---: | ---: | --- |
| DeepSeek first | -5.36 | -3.57 | +1.79 | descriptive |
| DeepSeek repeats | -2.98 | -2.98 | +0.00 | [-3.27, 3.27] |
| GPT-6-luna | +12.50 | +14.29 | +1.79 | [-4.46, 7.14] |

J differences are in points. Qwen3-VL-Plus rescored fixed answers. The two 97.5% intervals resample whole questions.

## Sensitivity to shared grading errors

Retain joint grades, allow any credit for disputed answers, and then release the fewest agreements needed to lose the sign. Count a repeated answer once per question. These are bounds on fixed samples, without resampling.

| M minus F | Nonzero weights | Disputed | Bounds in points | Extra agreements |
| --- | ---: | ---: | --- | ---: |
| DeepSeek first | 98 | 5 | [-8.93, 0.00] | 0 |
| DeepSeek repeats | 252 | 17 | [-8.33, 1.79] | 0 |
| GPT-6-luna | 88 | 7 | [4.46, 16.96] | 3 |
| New reader minus repeats | 324 | 24 | [2.68, 25.30] | 2 |

## Timing and retry sensitivity

Times are observed seconds from query entry through answer, excluding indexing and grading. Gallery timings use the original mixed protocol.

| Data | Run | Median assembly | Median query | 95th percentile query | Reader input | Reader output |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| open | Base 1 | 2.31 | 14.40 | 71.27 | 8465 | 1105 |
| open | Base 2 | 3.44 | 17.34 | 71.49 | 8498 | 1254 |
| open | Full 1 | 44.18 | 55.78 | 187.35 | 9264 | 1097 |
| open | Full 2 | 57.58 | 72.51 | 185.44 | 9207 | 1109 |
| open | Full 3 | 61.09 | 79.15 | 163.88 | 9209 | 1053 |
| gallery | Base | 2.57 | 7.56 | 18.33 | 5702 | 335 |
| gallery | Full | 33.55 | 39.96 | 123.13 | 5884 | 343 |

Reinstating 3 verified grades changes 2 scores. The full minus base macro J difference moves from +0.99 to +0.94 points.

## Answer changes on MemEye (Figure 3)

| Change | Unit | Count | J difference | Paired 95% interval |
| --- | --- | ---: | ---: | ---: |
| Equal-count Locator minus base | question | 371 | -0.54 | [-3.50, 2.29] |
| Paired view minus omission | pair | 109 | +34.63 | [27.98, 41.28] |
| Paired view minus third image | pair | 79 | +31.96 | [24.05, 39.87] |
| Missed view minus alternative (first) | question | 56 | -5.36 | [-15.18, 4.46] |
| Missed view minus omission (first) | question | 56 | +0.89 | [-13.39, 15.18] |
| Missed view minus alternative (repeat) | question | 56 | -2.98 | [-9.82, 4.17] |
| Missed view minus omission (repeat) | question | 56 | +2.38 | [-6.25, 11.61] |

All clues reach the reader on 238 base questions. The three equal-count replays give 259, 262, 267. Only the first replay supplies the new answers for the first row.

## Was the distinguishing view absent? (Appendix U.4)

| Target in the base | Questions | Net credit | Within group | All questions |
| --- | ---: | ---: | ---: | ---: |
| Present | 178 | 66.5 | 37.36 | 30.50 |
| Absent | 40 | 9.0 | 22.50 | 4.13 |
| All | 218 | 75.5 | 34.63 | 34.63 |

The final column divides each signed credit total by 218 and multiplies by 100. This splits the constructed contrast. It does not estimate a gain on actual lists.

## Main system results (Table 1)

Each of the twelve cells has equal weight. EM averages across option orders. J uses the rubric.

| System | DeepSeek EM | DeepSeek J | Second EM | Second J |
| --- | ---: | ---: | ---: | ---: |
| Mem0 | 64.2 | 53.9 | 66.9 | 49.3 |
| A-Mem | 55.3 | 48.2 | 46.1 | 43.9 |
| MemoryOS | 59.5 | 39.5 | 59.7 | 42.0 |
| FC(V) | 73.8 | 53.2 | 76.6 | 56.6 |
| SRAG(V) | 77.3 | 72.6 | 78.6 | 72.5 |
| MIRIX | 81.5 | 66.5 | 71.4 | 59.8 |
| MMA | 66.9 | 58.5 | 74.5 | 65.9 |
| M2A | 79.4 | 69.5 | 53.5 | 49.3 |
| Calibrated base | 84.2 | 78.8 | — | — |
| InfiniSense | 89.0 | 79.8 | 91.3 | 78.6 |
| Base (replay) | — | — | 88.1 | 79.7 |
| Full (replay) | — | — | 91.3 | 81.5 |

The second backbone is GPT-6-luna. The following bands compare the full system to the highest-scoring external baseline, simultaneous within each column (Appendix X).

| Backbone | Metric | Comparator | Difference | Joint 95% band |
| --- | --- | --- | ---: | ---: |
| primary | EM | MIRIX | +7.50 | [0.54, 14.47] |
| primary | J | SRAG(V) | +7.17 | [-1.09, 15.43] |
| second | EM | SRAG(V) | +12.71 | [5.89, 19.54] |
| second | J | SRAG(V) | +6.04 | [-2.22, 14.30] |

## MemEye multiple-choice release sensitivity

Keep responses on 343 identical questions, counting failures as zero. All 28 revised questions receive either zero or full credit in the earlier release. Of these, 18 changed cell. The ranges are logical bounds conditional on the fixed responses. They do not predict a rerun.

| Backbone | Current EM per question | Earlier macro range | Earlier range per question |
| --- | ---: | ---: | ---: |
| DeepSeek | 85.85 | [75.60, 89.60] | [78.05, 85.60] |
| GPT-6-luna | 87.53 | [77.76, 91.76] | [80.03, 87.58] |

## MemEye navigation rerun

Each release has 28 questions with four orders. The mixed macro scores retain the other 343 questions. The middle macro column assigns fresh July answers to May cells.

| Backbone | July /112 | May /112 | July % | May % | May minus July | Paired 95% interval | July macro | Regrouped | May macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek | 111 | 64 | 99.11 | 57.14 | -41.96 | [-57.14, -26.79] | 88.80 | 89.39 | 84.84 |
| GPT-6-luna | 111 | 55 | 99.11 | 49.11 | -50.00 | [-65.18, -34.82] | 91.29 | 91.56 | 86.27 |

## MemEye option-only probe

July, 371 questions. No conversation or images. Full uses the archive and zero for failures.

| Model | Macro | Mean | All four | Full | Gap | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | 52.89 | 47.91 | 104 | 88.77 | +35.88 | [29.38, 42.65] |
| second | 53.82 | 48.11 | 107 | 91.29 | +37.48 | [31.98, 43.28] |

## MemEye option-only navigation

Paired changes are May minus July. Change in gap subtracts the option-only change from the fresh full change.

| Model | July | May | Change | 95% interval | Full change | Change in gap | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | 83.93 | 49.11 | -34.82 | [-51.79, -17.86] | -41.96 | -7.14 | [-24.11, 8.93] |
| second | 70.54 | 57.14 | -13.39 | [-27.68, 1.79] | -50.00 | -36.61 | [-56.25, -16.96] |

## Scores from this study (Table 2)

Check the prior column against the papers in Appendix M.1. The MemEye release and readers differ. MEMLENS ranges cover substitute judges only.

| Benchmark and metric | Base | InfiniSense |
| --- | ---: | ---: |
| MemEye DeepSeek macro EM | 84.21 | 88.96 |
| MemEye GPT-6-luna macro EM | unavailable | 91.29 |
| Paired replay EM | 88.06 | 91.32 |
| Mem-Gallery direct EM | 56.28 | 55.99 |
| MEMLENS 32K accuracy | 68.44 to 70.34 | 71.48 to 73.26 |

## Mem-Gallery earlier mixed scores (appendix)

| System | All | VS | Non-VS |
| --- | ---: | ---: | ---: |
| Mem0 | 68.7 | 7.2 | 82.1 |
| A-Mem | 82.9 | 85.3 | 82.3 |
| FC(V) | 79.5 | 52.9 | 85.2 |
| SRAG(V) | 76.5 | 74.5 | 76.9 |
| M2A | 66.9 | 48.0 | 71.1 |
| Calibrated base | 89.9 | 88.6 | 90.2 |
| InfiniSense | 89.7 | 88.9 | 89.8 |

## Mem-Gallery public lexical measures

Percent over all questions. Blind changes only explicit UNKNOWN. In order adds polarity and ID extraction. Sorted also orders the IDs.

| System | Raw EM | Blind | In order | Sorted EM | Raw F1 | F1 | Raw BLEU-1 | BLEU-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mem0 | 21.33 | 30.22 | 34.02 | 34.02 | 41.10 | 52.00 | 34.88 | 46.73 |
| A-Mem | 44.77 | 44.77 | 47.75 | 47.93 | 64.84 | 67.38 | 58.62 | 61.33 |
| FC(V) | 34.02 | 34.02 | 37.99 | 37.99 | 56.39 | 60.04 | 50.32 | 54.13 |
| SRAG(V) | 32.03 | 32.03 | 36.00 | 36.00 | 55.13 | 58.79 | 48.34 | 52.17 |
| M2A | 7.07 | 7.07 | 11.05 | 11.05 | 21.46 | 25.21 | 16.53 | 20.39 |
| Calibrated base | 40.44 | 48.80 | 53.59 | 55.58 | 62.45 | 73.76 | 56.65 | 69.05 |
| InfiniSense | 41.38 | 49.91 | 54.65 | 56.22 | 62.25 | 73.68 | 56.75 | 69.25 |

Formatted EM differences in points. Resample conversations, keeping question weights.

| Comparison | Wins | Losses | Change | Conversation 95% interval | Leave one out |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same system vs raw | 254 | 0 | +14.85 | [12.35, 17.33] | [14.36, 15.46] |
| Mem0 | 440 | 60 | +22.21 | [18.55, 26.19] | [20.19, 22.66] |
| A-Mem | 262 | 120 | +8.30 | [4.89, 11.91] | [7.86, 9.83] |
| FC(V) | 425 | 113 | +18.23 | [13.73, 22.32] | [16.73, 19.00] |
| SRAG(V) | 415 | 69 | +20.22 | [16.51, 23.87] | [18.46, 20.64] |
| M2A | 790 | 17 | +45.18 | [40.78, 49.61] | [43.72, 45.87] |
| base | 74 | 63 | +0.64 | [-0.56, 1.96] | [0.36, 0.93] |

## Mem-Gallery direct generation

The complete reader output is scored. Mixed uses set match for visual search and the five-band rubric elsewhere. Only EM is the primary measure.

| System | Matches | EM | F1 | BLEU-1 | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibrated base | 963 | 56.28 | 76.58 | 71.73 | 90.62 |
| InfiniSense | 958 | 55.99 | 76.18 | 71.25 | 90.36 |

Full minus base in points, resampling conversations. Last column omits one at a time.

| Score | Wins | Losses | Change | 95% interval | Leave one out |
| --- | ---: | ---: | ---: | ---: | ---: |
| EM | 25 | 30 | -0.29 | [-1.08, 0.46] | [-0.44, -0.12] |
| F1 | 89 | 109 | -0.40 | [-0.96, 0.13] | [-0.49, -0.27] |
| BLEU-1 | 90 | 110 | -0.48 | [-1.07, 0.09] | [-0.58, -0.35] |
| Mixed | 10 | 14 | -0.26 | [-0.81, 0.19] | [-0.34, -0.09] |

| Type | Questions | Base EM | Full EM | Wins | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR | 184 | 75.54 | 73.91 | 1 | 4 |
| CD | 81 | 95.06 | 95.06 | 0 | 0 |
| FR | 219 | 41.55 | 41.10 | 0 | 1 |
| KR | 81 | 25.93 | 27.16 | 2 | 1 |
| MR | 206 | 6.80 | 6.80 | 2 | 2 |
| TR | 123 | 52.85 | 52.03 | 2 | 3 |
| TTL | 337 | 50.74 | 50.15 | 14 | 16 |
| VR | 174 | 66.09 | 67.24 | 3 | 1 |
| VS | 306 | 88.24 | 87.91 | 1 | 2 |

| History | Questions | Base EM | Full EM | Wins | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 57 | 49.12 | 43.86 | 0 | 3 |
| 1 | 77 | 55.84 | 57.14 | 2 | 1 |
| 2 | 74 | 54.05 | 51.35 | 1 | 3 |
| 3 | 54 | 33.33 | 35.19 | 1 | 0 |
| 4 | 111 | 61.26 | 60.36 | 0 | 1 |
| 5 | 63 | 49.21 | 50.79 | 2 | 1 |
| 6 | 106 | 51.89 | 50.00 | 1 | 3 |
| 7 | 90 | 68.89 | 68.89 | 0 | 0 |
| 8 | 61 | 40.98 | 39.34 | 0 | 1 |
| 9 | 87 | 79.31 | 81.61 | 2 | 0 |
| 10 | 78 | 53.85 | 56.41 | 2 | 0 |
| 11 | 74 | 59.46 | 58.11 | 0 | 1 |
| 12 | 68 | 41.18 | 39.71 | 0 | 1 |
| 13 | 92 | 68.48 | 70.65 | 3 | 1 |
| 14 | 57 | 42.11 | 40.35 | 0 | 1 |
| 15 | 136 | 65.44 | 66.91 | 4 | 2 |
| 16 | 82 | 47.56 | 46.34 | 1 | 2 |
| 17 | 205 | 56.10 | 55.61 | 6 | 7 |
| 18 | 75 | 68.00 | 66.67 | 0 | 1 |
| 19 | 64 | 45.31 | 43.75 | 0 | 1 |

1026 shared reader requests. Each question contributes exactly once per system. 2396 reader and 1673 grading requests.

## MemLens 32K scores

This comparison uses a separate judgment rubric and only variants of the same system.

| System | Correct | Questions | Score |
| --- | ---: | ---: | ---: |
| InfiniSense | 576 | 789 | 73.00 |
| Calibrated base | 555 | 789 | 70.34 |
| Earlier version | 565 | 789 | 71.61 |

## MEMLENS 32K fixed answers across judges

DeepSeek is the archived judge. The three new judges use the public prompt. None is the original benchmark judge. The subset is nested.

| Judge | Full | Base | Earlier | Full % | Base % | Earlier % | Full minus base | 95% interval | Subset full | Subset base | Subset earlier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek | 576 | 555 | 565 | 73.00 | 70.34 | 71.61 | 2.66 | [0.51, 4.94] | 140 | 131 | 138 |
| GPT-5.5 | 577 | 553 | 566 | 73.13 | 70.09 | 71.74 | 3.04 | [1.01, 5.20] | 139 | 128 | 138 |
| Qwen4-Max | 578 | 552 | 567 | 73.26 | 69.96 | 71.86 | 3.30 | [1.14, 5.45] | 140 | 129 | 139 |
| Qwen3-VL-Plus | 564 | 540 | 555 | 71.48 | 68.44 | 70.34 | 3.04 | [0.76, 5.32] | 136 | 127 | 136 |

All judges credit 564 full-system outputs. Decisions differ on 16 of 788 answered questions. One missing answer scores zero. Full and subset denominators are 789 and 195.


## Mem-Gallery output-only formatting

Same 1,711 answers. No task code was used to format the output.

| System | EM | F1 | BLEU-1 | Gains over raw | Losses to raw | Gains over sorted | Losses to sorted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mem0 | 36.41 | 53.93 | 48.86 | 258 | 0 | 41 | 0 |
| A-Mem | 50.67 | 68.60 | 63.22 | 101 | 0 | 48 | 1 |
| FC(V) | 40.09 | 60.91 | 55.49 | 104 | 0 | 37 | 1 |
| SRAG(V) | 37.81 | 59.33 | 53.32 | 99 | 0 | 32 | 1 |
| M2A | 13.56 | 26.90 | 22.45 | 111 | 0 | 43 | 0 |
| base | 57.10 | 75.74 | 71.07 | 285 | 0 | 52 | 26 |
| full | 57.69 | 75.51 | 71.13 | 279 | 0 | 49 | 24 |

## Mem-Gallery regrading of edited text

Only changed non-search responses. Entries are credit totals. The difference compares output-only formatting to the original in points.

| System | Changed | Raw | Requested | Output only | Gains | Losses | Gap | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 363 | 298.0 | 288.0 | 282.5 | 2 | 24 | -4.27 | [-7.67, -1.27] |
| base | 357 | 295.5 | 286.5 | 281.5 | 2 | 22 | -3.92 | [-7.21, -1.49] |
| A-Mem | 253 | 187.0 | 187.0 | 166.5 | 5 | 27 | -8.10 | [-12.45, -4.42] |

## MEMLENS literal and typed comparisons

The first four columns give counts out of 789. The closed comparison excludes one missing full-system response. All is the four-judge intersection.

| System | Raw | Normalized | Refusal | Typed | Closed correct | Closed answered | Typed only | All only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 336 | 383 | 469 | 476 | 289 | 426 | 0 | 88 |
| base | 315 | 348 | 435 | 442 | 278 | 427 | 0 | 97 |
| earlier | 329 | 367 | 452 | 460 | 283 | 427 | 0 | 94 |

## Full system minus calibrated base

These differences weight questions equally. The model can add images and crops.

| Task | Questions | Difference | Question 95% interval |
| --- | ---: | ---: | ---: |
| MemEye choice | 371 | +5.12 | [3.02, 7.33] |
| MemEye open | 371 | +1.59 | [-1.15, 4.56] |
| Mem-Gallery | 1711 | -0.26 | [-1.08, 0.61] |
| MemLens 32K | 789 | +2.66 | [0.51, 4.94] |

## How many additions are needed (Table 3)

Sent and the two preview ceilings are complete coverage (%). Choice and count are consecutive gaps in points, computed before rounding. k preserves the number sent on each trace.

| Benchmark | Sent | Best at k | Best up to two | Choice | Count |
| --- | ---: | ---: | ---: | ---: | ---: |
| MemEye open | 73.76 | 82.03 | 91.64 | 8.27 | 9.61 |
| MemEye choice | 71.77 | 79.26 | 89.49 | 7.48 | 10.23 |
| Mem-Gallery | 85.04 | 88.32 | 96.81 | 3.27 | 8.50 |
| MEMLENS 32K | 87.68 | 88.94 | 97.79 | 1.26 | 8.85 |

## Count minus choice on MemEye (Table 3 sensitivity)

Each contrast uses the same histories for both gaps. Ranges show the smallest and largest observed differences.

| Format | Question weights | Equal histories | Omit one history | Individual histories | Choice larger |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open | +1.35 | +2.03 | [0.21, 3.65] | [-13.07, 9.52] | 2/8 |
| Choice | +2.75 | +3.12 | [0.49, 5.71] | [-15.85, 17.93] | 1/8 |

## Reassigning the observed number of additions (Appendix R.4)

These are label-based bounds on complete lists. Each row has an independent budget. Base coverage plus one-image and two-image repairs gives the ceiling. Need is the cost of reaching that ceiling. Local keeps separate budgets by history for MemEye, conversation for Mem-Gallery and task type for MEMLENS. Retain protects observed complete status. Freeze keeps all additions on those lists. Both apply to the pooled budget.

| Batch | Lists | Budget | Need | One | Two | Base | Sent | Pooled | Retain | Freeze | Local | Ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open 1.1 | 371 | 159 | 133 | 71 | 31 | 238 | 269 | 340 | 340 | 329 | 334 | 340 |
| Open 2.1 | 371 | 153 | 133 | 71 | 31 | 238 | 273 | 340 | 340 | 331 | 335 | 340 |
| Open 3.1 | 371 | 150 | 133 | 71 | 31 | 238 | 279 | 340 | 340 | 331 | 333 | 340 |
| Choice 1.1 | 368 | 144 | 125 | 65 | 30 | 234 | 268 | 329 | 329 | 322 | 320 | 329 |
| Choice 1.2 | 369 | 139 | 127 | 65 | 31 | 234 | 264 | 330 | 330 | 322 | 320 | 330 |
| Choice 1.3 | 367 | 144 | 126 | 64 | 31 | 233 | 266 | 328 | 328 | 317 | 318 | 328 |
| Choice 1.4 | 369 | 147 | 127 | 65 | 31 | 234 | 265 | 330 | 330 | 324 | 319 | 330 |
| Choice 2.1 | 367 | 138 | 124 | 66 | 29 | 233 | 268 | 328 | 328 | 323 | 315 | 328 |
| Choice 2.2 | 366 | 135 | 123 | 65 | 29 | 233 | 261 | 327 | 327 | 319 | 313 | 327 |
| Choice 2.3 | 367 | 144 | 125 | 67 | 29 | 232 | 263 | 328 | 328 | 323 | 315 | 328 |
| Choice 2.4 | 371 | 142 | 129 | 67 | 31 | 234 | 266 | 332 | 332 | 321 | 319 | 332 |
| Choice 3.1 | 370 | 140 | 128 | 66 | 31 | 234 | 269 | 331 | 331 | 321 | 319 | 331 |
| Choice 3.2 | 371 | 140 | 129 | 67 | 31 | 234 | 265 | 332 | 332 | 325 | 319 | 332 |
| Choice 3.3 | 371 | 143 | 129 | 67 | 31 | 234 | 269 | 332 | 332 | 324 | 319 | 332 |
| Choice 3.4 | 371 | 136 | 129 | 67 | 31 | 234 | 264 | 332 | 332 | 321 | 317 | 332 |
| Mem-Gallery | 1130 | 244 | 187 | 109 | 39 | 946 | 961 | 1094 | 1094 | 1028 | 1076 | 1094 |
| MEMLENS 32K | 633 | 70 | 92 | 58 | 17 | 544 | 555 | 608 | 608 | 570 | 584 | 619 |

MemEye labels give run and rotation. For unavailable choice traces, charge two slots and credit no budget. The minimum remaining balance over the twelve batches is 2 images.

## Ranking with the same total number of additions (Appendix R.8)

Use the rank and distance rule at the recorded count per question or at a common total per run. Include lists with empty targets in the allocation. Only nonempty targets enter coverage. Unscored columns give additions to empty-target questions. Integrate cutoff ties without replacement.

| Study | Lists | Scored | Budget | Unscored sent | Unscored pooled | Base % | Sent % | Fixed % | Pooled % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MemEye open | 1113 | 1113 | 462 | 0 | 0.00 | 64.15 | 73.76 | 65.50 | 65.50 |
| Mem-Gallery | 1711 | 1130 | 406 | 162 | 105.04 | 83.72 | 85.04 | 86.02 | 85.54 |
| MEMLENS 32K | 788 | 633 | 83 | 13 | 17.69 | 85.94 | 87.68 | 86.41 | 86.51 |

MemEye sent minus fixed and pooled after omitting one history and recomputing each cutoff (percentage points) [3.96, 9.72] and [4.13, 9.56].

## Complete delivery on MemEye (Figure 4 and appendix)

The first two rows are recorded. The others give upper bounds with up to two additions.

| Pool | Open | Choice |
| --- | ---: | ---: |
| Base | 64.15 | 63.07 |
| Delivered | 73.76 | 71.77 |
| Matches | 73.94 | 71.95 |
| Previews | 91.64 | 89.49 |
| Retrieved sessions | 91.64 | 89.49 |
| History | 93.80 | 92.99 |

Figure 4, successive gains after observed delivery (points) +0.18, +17.70, +0.00, +2.16.

## Delivery with and without unused slots (Table 4)

Rank and Pool use the same addition budget. Uniform and Nearby use extra slots. Target definitions differ across tasks. The final column divides targets added by the number of images added by the rank and distance rule.

| Task | Questions | Sent | Rank | Pool | Uniform | Nearby | Added images | Target share (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MemEye open | 371 | 73.76 | 65.50 | 65.50 | 74.70 | 76.55 | 1,743 | 5.11 |
| Mem-Gallery | 1,130 | 85.04 | 86.02 | 85.54 | 85.56 | 90.09 | 2,016 | 5.06 |
| MemLens 32K | 633 | 87.68 | 86.41 | 86.51 | 89.37 | 91.00 | 1,196 | 2.59 |

## Restoring or exchanging one view (Table 5)

All rows use MemEye J. The first resamples pairs and retains the original 97.5% adjusted interval. The other rows resample questions and give 95% intervals. Other denotes the competing view in a pair, a same-session alternative on a miss, or the within-question average over all eligible alternatives in the final batch.

| Context | Units | Clue | Other | Empty | Clue minus empty | Interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pairs | 109 | 76.83 | 43.12 | 42.20 | +34.63 | [27.06, 42.20] |
| Actual misses | 56 | 61.61 | 66.96 | 60.71 | +0.89 | [-13.39, 15.18] |
| Misses, repeat | 56 | 61.01 | 63.99 | 58.63 | +2.38 | [-6.25, 11.61] |
| Misses, all alternatives | 56 | 73.21 | 63.07 | 60.71 | +12.50 | [2.68, 23.21] |

For the first draw the primary contrast is Match minus Other, -5.36 points with a 95% interval of [-15.18, 4.46].

### Omission to matched view on actual misses

| Starting credit | End at 0 | End at 0.5 | End at 1 |
| --- | ---: | ---: | ---: |
| 0 | 12 | 0 | 8 |
| 0.5 | 1 | 1 | 2 |
| 1 | 8 | 0 | 24 |

### Alternative view to matched view on actual misses

| Starting credit | End at 0 | End at 0.5 | End at 1 |
| --- | ---: | ---: | ---: |
| 0 | 14 | 0 | 3 |
| 0.5 | 2 | 1 | 0 |
| 1 | 5 | 0 | 31 |

### Three new draws per condition on the same questions

Do not combine these answers with the original transitions above. Across compares two different inputs. Within compares repeated draws of each input. Excess subtracts within from across.

| Contrast | Across | Within | Excess | 95% interval | Mean J change | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Missing view vs omission | 27.78 | 20.83 | +6.94 | [0.30, 14.98] | +2.38 | [-6.25, 11.61] |
| Missing view vs alternative | 21.23 | 18.75 | +2.48 | [-1.19, 7.34] | -2.98 | [-9.82, 4.17] |

These checks start at numerical outcomes. Use the README for row definitions, missingness, group dependence and exclusions. This package cannot validate individual judgments, rerun hosted inference, measure latency or reconstruct the search index.
