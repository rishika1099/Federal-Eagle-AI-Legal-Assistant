# Federal Eagle: evaluation results

Model: `gemini-3.8-flash`. Run date: 2026-12-26. Search covers the full U.S. Code (53 titles, 50,819 sections in force).

## Headline (held-out cases)

50 fact patterns that were written before the search system was changed and never used to tune it. A case counts only when a **main** statute is found. Ranges are 95% confidence intervals.

| What was measured | Result |
|---|---|
| Search: right statute ranked first | 92% (81% to 97%) |
| Search: right statute in the top 5 | 100% (93% to 100%) |
| Full pipeline: right statute listed first | 94% (84% to 98%) |
| Full pipeline: right statute among those returned (up to 5) | 100% (93% to 100%) |
| Case type correct (criminal, civil, administrative) | 98% |
| Usable drafts | 50 of 50 |
| Cited statutes that exist in the U.S. Code | 100% |
| Cited statutes that came from the search step | 100% |
| "Why relevant" explanations fully supported by the facts (LLM judge) | 89% |
| LLM cost per case | $0.047 |
| Time per case | 56s typical (median), 60s average, 105s slowest |

## Statute search

![Ablation](charts/retrieval_ablation.png)

| Configuration | Ranked first | In top 5 | Among the 40 candidates | Recall@5 (main + secondary) |
|---|---|---|---|---|
| Full system | 92% (81% to 97%) | 100% (93% to 100%) | 100% | 76% |
| Without citations the model recalled | 92% (81% to 97%) | 98% (90% to 100%) | 98% | 74% |
| Without reranking | 64% (50% to 76%) | 94% (84% to 98%) | 100% | 49% |
| Semantic search only | 38% (26% to 52%) | 68% (54% to 79%) | 96% | 34% |
| Keyword search (BM25) only | 50% (37% to 63%) | 82% (69% to 90%) | 96% | 47% |
| No LLM at all | 8% (3% to 19%) | 16% (8% to 29%) | 38% | 10% |

The language model often writes a citation it remembers into its own search queries. The second row removes those, so it shows what search finds without the model's memory. "No LLM at all" searches with the raw text of the scenario.

![Datasets](charts/retrieval_datasets.png)

The two development sets were visible while the system was being built, so read them as a sanity check, not as evidence. Labels in the synthetic set were written by a language model and some are debatable.

<details><summary>Every held-out case: expected statute, top result, rank</summary>

| Case | Main statute(s) | Top result | Rank of main statute |
|---|---|---|---|
| `newborn_leave` | 29 U.S.C. § 2615 | 29 U.S.C. § 2614 | 2 |
| `unpaid_extra_hours` | 29 U.S.C. § 207 | 29 U.S.C. § 207 | 1 |
| `wheelchair_job` | 42 U.S.C. § 12112 | 42 U.S.C. § 12112 | 1 |
| `passed_over_religion` | 42 U.S.C. § 2000e-2 | 42 U.S.C. § 2000e-2 | 1 |
| `older_worker_layoff` | 29 U.S.C. § 623 | 29 U.S.C. § 623 | 1 |
| `landlord_children` | 42 U.S.C. § 3604 | 42 U.S.C. § 3604 | 1 |
| `police_beating` | 42 U.S.C. § 1983 | 42 U.S.C. § 1983 | 1 |
| `clinic_referral_payments` | 42 U.S.C. § 1320a-7b | 42 U.S.C. § 1320a-7b | 1 |
| `midnight_collector` | 15 U.S.C. § 1692d, 15 U.S.C. § 1692c | 15 U.S.C. § 1692c | 1 |
| `credit_file_mistake` | 15 U.S.C. § 1681i | 15 U.S.C. § 1681i | 1 |
| `prerecorded_calls` | 47 U.S.C. § 227 | 47 U.S.C. § 227 | 1 |
| `photo_on_billboard` | 17 U.S.C. § 501 | 17 U.S.C. § 501 | 1 |
| `game_lock_bypass` | 17 U.S.C. § 1201 | 17 U.S.C. § 1201 | 1 |
| `copied_invention` | 35 U.S.C. § 271 | 35 U.S.C. § 271 | 1 |
| `knockoff_handbags` | 18 U.S.C. § 2320 | 18 U.S.C. § 2320 | 1 |
| `eagle_feathers` | 16 U.S.C. § 668 | 16 U.S.C. § 668 | 1 |
| `grizzly_shooting` | 16 U.S.C. § 1538 | 16 U.S.C. § 1538 | 1 |
| `ship_oil_bypass` | 33 U.S.C. § 1908 | 33 U.S.C. § 1908 | 1 |
| `river_discharge` | 33 U.S.C. § 1311, 33 U.S.C. § 1319 | 33 U.S.C. § 1311 | 1 |
| `asbestos_teardown` | 42 U.S.C. § 7413 | 42 U.S.C. § 7413 | 1 |
| `paid_marriage` | 8 U.S.C. § 1325 | 8 U.S.C. § 1325 | 1 |
| `hidden_in_truck` | 8 U.S.C. § 1324 | 8 U.S.C. § 1324 | 1 |
| `fear_of_return` | 8 U.S.C. § 1158 | 8 U.S.C. § 1158 | 1 |
| `came_back_after_removal` | 8 U.S.C. § 1326 | 8 U.S.C. § 1326 | 1 |
| `hidden_assets_bankruptcy` | 18 U.S.C. § 152 | 18 U.S.C. § 152 | 1 |
| `creditor_keeps_taking` | 11 U.S.C. § 362 | 11 U.S.C. § 362 | 1 |
| `laser_at_jet` | 18 U.S.C. § 39A | 18 U.S.C. § 39A | 1 |
| `punched_flight_attendant` | 49 U.S.C. § 46504 | 49 U.S.C. § 46504 | 1 |
| `overseas_official_gift` | 15 U.S.C. § 78dd-2, 15 U.S.C. § 78dd-1 | 15 U.S.C. § 78dd-2 | 1 |
| `agreed_bids` | 15 U.S.C. § 1 | 15 U.S.C. § 1 | 1 |
| `inspector_envelope` | 18 U.S.C. § 201 | 21 U.S.C. § 622 | 2 |
| `told_agents_a_lie` | 18 U.S.C. § 1001 | 18 U.S.C. § 1001 | 1 |
| `shredded_files` | 18 U.S.C. § 1519 | 18 U.S.C. § 1519 | 1 |
| `attacked_for_ethnicity` | 18 U.S.C. § 249 | 18 U.S.C. § 249 | 1 |
| `ex_boyfriend_messages` | 18 U.S.C. § 2261A | 18 U.S.C. § 2261A | 1 |
| `bought_gun_for_felon` | 18 U.S.C. § 932, 18 U.S.C. § 922 | 18 U.S.C. § 932 | 1 |
| `restaurant_burned` | 18 U.S.C. § 844 | 18 U.S.C. § 844 | 1 |
| `agency_ignores_request` | 5 U.S.C. § 552 | 5 U.S.C. § 552 | 1 |
| `reported_waste_demoted` | 5 U.S.C. § 2302 | 5 U.S.C. § 2302 | 1 |
| `deployed_lost_job` | 38 U.S.C. § 4312, 38 U.S.C. § 4313 | 38 U.S.C. § 4312 | 1 |
| `orders_break_lease` | 50 U.S.C. § 3955 | 50 U.S.C. § 3955 | 1 |
| `night_vision_export` | 22 U.S.C. § 2778 | 22 U.S.C. § 2778 | 1 |
| `dirty_food_plant` | 21 U.S.C. § 331 | 21 U.S.C. § 331 | 1 |
| `dead_mother_checks` | 42 U.S.C. § 408 | 18 U.S.C. § 641 | 2 |
| `union_pension_theft` | 18 U.S.C. § 664 | 18 U.S.C. § 664 | 1 |
| `trench_collapse` | 29 U.S.C. § 654 | 29 U.S.C. § 666 | 2 |
| `fired_for_organizing` | 29 U.S.C. § 158 | 29 U.S.C. § 158 | 1 |
| `school_refuses_testing` | 20 U.S.C. § 1414, 20 U.S.C. § 1412 | 20 U.S.C. § 1414 | 1 |
| `reimbursed_donations` | 52 U.S.C. § 30122 | 52 U.S.C. § 30122 | 1 |
| `rolled_back_mileage` | 49 U.S.C. § 32703 | 49 U.S.C. § 32703 | 1 |

</details>

## Case intake

| Test set | Case type | Legal domain label | Federal hooks F1 |
|---|---|---|---|
| Held-out (never tuned on) | 98% | 84% | not labeled |
| Synthetic (development) | 86% | 69% | 0.56 |
| Original (development) | 100% | 75% | 0.59 |

The domain and hooks scores compare words, so a correct answer phrased differently counts as a miss.

## Drafts

| Check | Result |
|---|---|
| Output matches the required structure | 100% |
| Statutes cited that the search step did not return | 0 |
| Model's own quotes that match the official text, before repair | 100% |
| Draft format rules followed | 96% |
| LLM judge: "why relevant" claims supported by the facts and statute text | 89% |
| LLM judge: explanation ties a stated fact to a specific rule | 82% |
| LLM judge: explanation raises a needless doubt (lower is better) | 2% |
| LLM judge: draft addresses the question | 96% |

Quotes are scored as the model wrote them. The app then replaces every quote with the official text, so users always see the real wording; that step is not counted as a score. A typical unsupported explanation says a statute applies although the facts leave one of its requirements open. The judge is the same model as the pipeline, which tends to be lenient.

## Precedents

| Check | Result |
|---|---|
| Cases with at least one precedent | 47 of 50 |
| Links on trusted legal sites | 97% |
| Links that look like court opinions | 68% |

Nobody has checked whether the holdings are described correctly. Search results also change over time.

## Cost and time

![Time](charts/stage_time.png)

![Cost](charts/stage_cost.png)

Measured from the provider's token counts on every call: 34,507 input and 5,700 output tokens per case (thinking tokens included), over 8.4 calls. Prices: $0.75 per million input tokens and $3.75 per million output tokens. For Gemini 3.8 Flash that is an introductory price; Google lists double from January 1, 2027. Web search fees are not included. Cases ran 5 at a time, which can make each one a little slower than running alone. Time also depends on how fast the model service answers.

## Limits of this evaluation

- **The held-out scenarios and labels were written by an AI assistant (Claude), not a lawyer.** Each citation was checked to exist, but the choice of main statute has not been reviewed by a person.
- 50 cases is still small. Use the ranges, not the single numbers.
- The same author wrote each scenario and picked its statute, so these cases are probably easier than questions from real users.
- The drafter prompt was improved after an earlier run on these cases showed weak explanations. The changes were designed and chosen on the development cases only.
- Each case ran once. Results move a little between runs.
- Scenarios are short and mostly involve one clear federal issue. Real situations are messier.
- Nothing here measures whether the legal analysis is right.

Regenerate with `python -m evaluation.runners.build_results_md`. Metric definitions: [evaluation/README.md](../README.md).
