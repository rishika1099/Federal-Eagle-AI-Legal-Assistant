# Federal Eagle: evaluation results

Model: `gemini-3.8-flash`. Run date: 2026-12-29. Search covers the full U.S. Code (53 titles, 51,015 sections in force, through Public Law 119-162).

## Headline: finding the right statute

| Search | Real cases (96) | AI-written cases (50) |
|---|---|---|
| Expected statute ranked first | 56% (46% to 66%) | 92% (81% to 97%) |
| Expected statute in the top 5 | 94% (87% to 97%) | 100% (93% to 100%) |

**The real cases are the number to trust.** They come from Department of Justice press releases, the expected statutes are the ones the release cites, and each story was rewritten by a model without names, charges or citations. Ranges are 95% confidence intervals.

## Published benchmarks made by others

| Benchmark | What it tests | Result |
|---|---|---|
| [LegalBench](https://huggingface.co/datasets/nguha/legalbench) `sara_entailment` | Does a statement follow from a tax law and a set of facts? 272 questions | **96.0%** balanced accuracy (261 of 272) |
| [Firecrawl legal-retrieval](https://github.com/firecrawl/benchmark-legal-retrieval), U.S. Code questions | Find the statute that answers a question. 18 of the 290 public questions | 18 of 18 ranked first |

LegalBench tests the model the app uses, with LegalBench's own prompt. It does not test the app's search or its prompts. The questions have been public for years, so the model may have seen some of them.

**The Firecrawl score is not proof of perfect search.** 12 of the 18 questions already contain the section number, and the set is small. The real cases above are much harder.

## Full pipeline (50 AI-written cases)

These fact patterns were written before the search system was changed and never used to tune it. A case counts only when a **main** statute is found.

| What was measured | Result |
|---|---|
| Right statute listed first | 90% (79% to 96%) |
| Right statute among those returned (up to 5) | 98% (90% to 100%) |
| Case type correct (criminal, civil, administrative) | 96% |
| Usable drafts | 50 of 50 |
| Cited statutes that exist in the U.S. Code | 100% |
| Cited statutes that came from the search step | 100% |
| "Why relevant" explanations fully supported by the facts (LLM judge) | 85% |
| LLM cost per case | $0.053 |
| Time per case, one at a time like the app | 25s typical (median), 36s slowest of 10 |
| Time per case, 4 at a time | 29s typical (median), 45s slowest |

## Statute search

![Ablation](charts/retrieval_ablation.png)

| Configuration, real cases | Ranked first | In top 5 | Among the 40 candidates | Share of all cited statutes in top 5 |
|---|---|---|---|---|
| Full system | 56% (46% to 66%) | 94% (87% to 97%) | 97% | 88% |
| Without citations the model recalled | 53% (43% to 63%) | 93% (86% to 96%) | 95% | 87% |
| Without reranking | 41% (31% to 51%) | 73% (63% to 81%) | 97% | 61% |
| Semantic search only | 23% (16% to 32%) | 47% (37% to 57%) | 89% | 38% |
| Keyword search (BM25) only | 21% (14% to 30%) | 51% (41% to 61%) | 97% | 40% |
| No LLM at all | 20% (13% to 29%) | 30% (22% to 40%) | 50% | 25% |

The language model often writes a citation it remembers into its own search queries. The second row removes those, so it shows what search finds without the model's memory. "No LLM at all" searches with the raw text of the scenario.

![Datasets](charts/retrieval_datasets.png)

The development sets were visible while the system was being built, so read them as a sanity check, not as evidence. Labels in the synthetic set were written by a language model and some are debatable.

<details><summary>Every real test case: expected statute, top result, rank</summary>

| Case | Expected statute(s) | Top result | Rank of first expected statute |
|---|---|---|---|
| [`doj_002`](https://www.justice.gov/api/v1/press_releases/46780396-96d3-4d26-b584-baf85652baf2.json) | 18 U.S.C. § 1029, 18 U.S.C. § 1028A | 18 U.S.C. § 1029 | 1 |
| [`doj_004`](https://www.justice.gov/api/v1/press_releases/8f00252b-6127-4267-b3e4-e56e860ec9f1.json) | 18 U.S.C. § 499 | 18 U.S.C. § 1028 | not found |
| [`doj_006`](https://www.justice.gov/api/v1/press_releases/9ddc9fe6-80b2-4db1-9432-7e32bef7b62c.json) | 21 U.S.C. § 843 | 21 U.S.C. § 843 | 1 |
| [`doj_008`](https://www.justice.gov/api/v1/press_releases/4a5f0a1f-7050-49f7-81f1-cd5b714882c8.json) | 18 U.S.C. § 1349, 18 U.S.C. § 1343, 18 U.S.C. § 1957 | 26 U.S.C. § 7206 | not found |
| [`doj_010`](https://www.justice.gov/api/v1/press_releases/9a6347c5-85aa-4320-b79c-cdd6920d7d27.json) | 18 U.S.C. § 922 | 21 U.S.C. § 841 | 2 |
| [`doj_012`](https://www.justice.gov/api/v1/press_releases/7f1f239d-daa8-4e24-a286-4d8cc5c7a0be.json) | 18 U.S.C. § 371 | 18 U.S.C. § 664 | 3 |
| [`doj_014`](https://www.justice.gov/api/v1/press_releases/2c0f18d5-3102-43a6-9a35-379d330f8977.json) | 18 U.S.C. § 1029, 18 U.S.C. § 1028A | 18 U.S.C. § 1029 | 1 |
| [`doj_016`](https://www.justice.gov/api/v1/press_releases/34a74aab-82ed-4b25-a2ed-09b49dd58322.json) | 18 U.S.C. § 2252 | 18 U.S.C. § 2252A | 2 |
| [`doj_018`](https://www.justice.gov/api/v1/press_releases/c604eddb-fdd7-4335-9a20-78d7c9b91c02.json) | 18 U.S.C. § 371 | 18 U.S.C. § 1005 | 5 |
| [`doj_020`](https://www.justice.gov/api/v1/press_releases/5a89fb1d-cbca-4163-b55a-8b612243c9d4.json) | 21 U.S.C. § 841 | 21 U.S.C. § 841 | 1 |
| [`doj_022`](https://www.justice.gov/api/v1/press_releases/b0f3ccd0-460b-4a6d-a353-0e6748bd7c9c.json) | 18 U.S.C. § 2113 | 18 U.S.C. § 2113 | 1 |
| [`doj_024`](https://www.justice.gov/api/v1/press_releases/3b9f8135-690a-4533-8911-44191f093200.json) | 18 U.S.C. § 371 | 18 U.S.C. § 1362 | 4 |
| [`doj_026`](https://www.justice.gov/api/v1/press_releases/22168a49-4c4f-4eb0-90b9-d78849f0e171.json) | 21 U.S.C. § 301 | 21 U.S.C. § 331 | not found |
| [`doj_028`](https://www.justice.gov/api/v1/press_releases/c4ddbd9d-eabd-43ad-b73d-79c9ff100b5c.json) | 42 U.S.C. § 12132 | 42 U.S.C. § 12132 | 1 |
| [`doj_030`](https://www.justice.gov/api/v1/press_releases/f6891c58-15fc-43b3-b69e-420c9cefa2a6.json) | 18 U.S.C. § 2252 | 18 U.S.C. § 2252A | 2 |
| [`doj_032`](https://www.justice.gov/api/v1/press_releases/a304f94c-a1d2-40ad-8d8f-06611b924c73.json) | 18 U.S.C. § 371, 18 U.S.C. § 1001 | 15 U.S.C. § 78j | 3 |
| [`doj_036`](https://www.justice.gov/api/v1/press_releases/b03be86f-85ad-4f2b-88de-925e9aee1ce9.json) | 18 U.S.C. § 371 | 18 U.S.C. § 371 | 1 |
| [`doj_038`](https://www.justice.gov/api/v1/press_releases/e4de3fd2-49a6-4724-9806-37eb7c689158.json) | 18 U.S.C. § 922 | 18 U.S.C. § 2312 | 4 |
| [`doj_040`](https://www.justice.gov/api/v1/press_releases/12d26469-a381-4562-9f1a-873ed26dc937.json) | 18 U.S.C. § 1905 | 18 U.S.C. § 1030 | 3 |
| [`doj_042`](https://www.justice.gov/api/v1/press_releases/346ac121-0e13-4221-b2f7-96ae33c8b1dc.json) | 18 U.S.C. § 1349 | 18 U.S.C. § 1343 | 5 |
| [`doj_044`](https://www.justice.gov/api/v1/press_releases/f1a82772-0d4a-4d9e-9549-41c8795cd66a.json) | 18 U.S.C. § 286, 18 U.S.C. § 287, 18 U.S.C. § 1341, 18 U.S.C. § 1028A | 18 U.S.C. § 287 | 1 |
| [`doj_046`](https://www.justice.gov/api/v1/press_releases/4f6741fe-b5d5-4d45-871b-27f7934b99b6.json) | 18 U.S.C. § 1349, 18 U.S.C. § 1343 | 18 U.S.C. § 1343 | 1 |
| [`doj_048`](https://www.justice.gov/api/v1/press_releases/e8bd5fc8-5c26-4e06-bcd6-6dc2d9620691.json) | 21 U.S.C. § 841 | 21 U.S.C. § 841 | 1 |
| [`doj_050`](https://www.justice.gov/api/v1/press_releases/34ed1272-88a3-4de4-8cbc-36962ce1dfea.json) | 18 U.S.C. § 371, 18 U.S.C. § 641 | 18 U.S.C. § 286 | 3 |
| [`doj_052`](https://www.justice.gov/api/v1/press_releases/ff7eec19-ad0d-4d15-bc13-6cc99894dd0f.json) | 18 U.S.C. § 922 | 18 U.S.C. § 33 | 3 |
| [`doj_054`](https://www.justice.gov/api/v1/press_releases/71b09cb5-97d1-480d-855b-cfb3fdbcf53f.json) | 18 U.S.C. § 1349 | 18 U.S.C. § 1343 | 2 |
| [`doj_056`](https://www.justice.gov/api/v1/press_releases/11e81f93-a2ed-49de-80db-e7228b717960.json) | 18 U.S.C. § 1956 | 18 U.S.C. § 1343 | 2 |
| [`doj_058`](https://www.justice.gov/api/v1/press_releases/49f1e206-5427-4a48-b606-06358dfada90.json) | 18 U.S.C. § 844 | 18 U.S.C. § 844 | 1 |
| [`doj_060`](https://www.justice.gov/api/v1/press_releases/00ab47a2-44f7-4ef8-bb40-81f6a5282ed4.json) | 8 U.S.C. § 1326 | 8 U.S.C. § 1326 | 1 |
| [`doj_062`](https://www.justice.gov/api/v1/press_releases/dc08df44-eab4-42ef-9755-1814e96a101d.json) | 18 U.S.C. § 1992 | 18 U.S.C. § 1992 | 1 |
| [`doj_064`](https://www.justice.gov/api/v1/press_releases/0ef1f77f-ba47-410b-9984-9a653bde1387.json) | 21 U.S.C. § 846, 18 U.S.C. § 924 | 18 U.S.C. § 924 | 1 |
| [`doj_066`](https://www.justice.gov/api/v1/press_releases/cfa6d191-3d6f-43e8-9f1b-996d479574d1.json) | 21 U.S.C. § 823 | 21 U.S.C. § 841 | 4 |
| [`doj_068`](https://www.justice.gov/api/v1/press_releases/3200291b-2e60-45b6-89cf-f6a1d787eaac.json) | 21 U.S.C. § 841 | 18 U.S.C. § 922 | 2 |
| [`doj_070`](https://www.justice.gov/api/v1/press_releases/9c1cf513-3755-466b-919c-d0766a99df8c.json) | 18 U.S.C. § 1349, 18 U.S.C. § 1347, 18 U.S.C. § 371 | 18 U.S.C. § 1347 | 1 |
| [`doj_072`](https://www.justice.gov/api/v1/press_releases/97e4bf40-3cde-44f9-8b14-ac13702fb787.json) | 18 U.S.C. § 1349 | 15 U.S.C. § 77q | 4 |
| [`doj_074`](https://www.justice.gov/api/v1/press_releases/6430b200-6bc6-4392-810b-e93a78d5341d.json) | 18 U.S.C. § 2251 | 18 U.S.C. § 2251 | 1 |
| [`doj_076`](https://www.justice.gov/api/v1/press_releases/801927cc-c631-4e9e-8a93-a341139ee8bb.json) | 8 U.S.C. § 1253 | 8 U.S.C. § 1253 | 1 |
| [`doj_078`](https://www.justice.gov/api/v1/press_releases/1d082100-bd8f-422b-9c21-7d2c6fa05425.json) | 18 U.S.C. § 2251, 18 U.S.C. § 2252 | 18 U.S.C. § 2251 | 1 |
| [`doj_080`](https://www.justice.gov/api/v1/press_releases/c6b208f3-c8e1-4a2e-bfe4-e35d8e86bc40.json) | 18 U.S.C. § 912 | 18 U.S.C. § 912 | 1 |
| [`doj_082`](https://www.justice.gov/api/v1/press_releases/193e9a37-a518-46dd-9424-26e79ef05169.json) | 18 U.S.C. § 371, 18 U.S.C. § 666, 18 U.S.C. § 287, 18 U.S.C. § 1341 | 18 U.S.C. § 287 | 1 |
| [`doj_084`](https://www.justice.gov/api/v1/press_releases/698d0598-8a1e-489e-af94-32eb94ee1d80.json) | 18 U.S.C. § 922 | 18 U.S.C. § 922 | 1 |
| [`doj_086`](https://www.justice.gov/api/v1/press_releases/75a4ef7f-2dd5-43a1-abc3-61b827cfaf61.json) | 18 U.S.C. § 2244 | 18 U.S.C. § 2244 | 1 |
| [`doj_088`](https://www.justice.gov/api/v1/press_releases/463bd643-c696-4dce-ac19-d083995ae41a.json) | 18 U.S.C. § 1341 | 18 U.S.C. § 1343 | 2 |
| [`doj_090`](https://www.justice.gov/api/v1/press_releases/2bb8d76c-2ee1-4a13-8e90-84db9ad9c896.json) | 18 U.S.C. § 111 | 18 U.S.C. § 111 | 1 |
| [`doj_092`](https://www.justice.gov/api/v1/press_releases/a988934c-04f6-4ed5-99dd-3f7e07917fe3.json) | 18 U.S.C. § 1709 | 18 U.S.C. § 1709 | 1 |
| [`doj_094`](https://www.justice.gov/api/v1/press_releases/d4a7f05f-4c30-4340-b17f-cf934c748f11.json) | 18 U.S.C. § 2314, 18 U.S.C. § 1957 | 18 U.S.C. § 656 | 3 |
| [`doj_096`](https://www.justice.gov/api/v1/press_releases/60c6755a-5b87-45c5-acae-33b258abcb84.json) | 18 U.S.C. § 1343, 18 U.S.C. § 1957, 18 U.S.C. § 1519 | 18 U.S.C. § 1519 | 1 |
| [`doj_098`](https://www.justice.gov/api/v1/press_releases/efa9d5d6-873a-4a7c-83ec-62d18d0bc79a.json) | 16 U.S.C. § 3372, 18 U.S.C. § 371 | 16 U.S.C. § 3372 | 1 |
| [`doj_100`](https://www.justice.gov/api/v1/press_releases/6f5c3119-7123-4602-968d-52282c5c0215.json) | 18 U.S.C. § 249, 18 U.S.C. § 1512 | 18 U.S.C. § 249 | 1 |
| [`doj_102`](https://www.justice.gov/api/v1/press_releases/03a4387d-952f-4ee8-ba0d-99f491bbf498.json) | 18 U.S.C. § 2252A, 18 U.S.C. § 1341 | 18 U.S.C. § 2252A | 1 |
| [`doj_104`](https://www.justice.gov/api/v1/press_releases/1d55d8f4-4200-42f3-b039-776c8e2ba4a1.json) | 18 U.S.C. § 1028, 18 U.S.C. § 1343 | 42 U.S.C. § 1320d-6 | 4 |
| [`doj_106`](https://www.justice.gov/api/v1/press_releases/af68576a-87a0-4e31-8280-d007100f36c5.json) | 43 U.S.C. § 1068, 18 U.S.C. § 1343, 18 U.S.C. § 505, 18 U.S.C. § 1028A | 18 U.S.C. § 505 | 1 |
| [`doj_108`](https://www.justice.gov/api/v1/press_releases/3b06a61f-796c-419d-94fe-f79b1734b188.json) | 18 U.S.C. § 2252A | 18 U.S.C. § 2252A | 1 |
| [`doj_110`](https://www.justice.gov/api/v1/press_releases/0f31f336-328e-4160-b94a-a181fb315761.json) | 18 U.S.C. § 656 | 18 U.S.C. § 656 | 1 |
| [`doj_112`](https://www.justice.gov/api/v1/press_releases/33c83838-c905-4248-aa8e-81b6147ef0e0.json) | 18 U.S.C. § 1349 | 18 U.S.C. § 1344 | not found |
| [`doj_114`](https://www.justice.gov/api/v1/press_releases/10616d0a-b0ea-4f84-96e7-2b7dcb51d270.json) | 18 U.S.C. § 1001, 18 U.S.C. § 242 | 18 U.S.C. § 242 | 1 |
| [`doj_116`](https://www.justice.gov/api/v1/press_releases/6b09172d-e0f4-4408-8d0f-286e68e7ea60.json) | 18 U.S.C. § 924 | 21 U.S.C. § 841 | 3 |
| [`doj_118`](https://www.justice.gov/api/v1/press_releases/f17247c0-7235-45dd-bd8c-17b5b0536c5d.json) | 18 U.S.C. § 844 | 18 U.S.C. § 844 | 1 |
| [`doj_120`](https://www.justice.gov/api/v1/press_releases/09297787-78b1-47fb-bcf4-b238eda1af48.json) | 18 U.S.C. § 371, 26 U.S.C. § 7206 | 18 U.S.C. § 201 | 3 |
| [`doj_122`](https://www.justice.gov/api/v1/press_releases/d8c1c853-3af0-4d16-a0e5-7e4bc51e105e.json) | 18 U.S.C. § 1343 | 18 U.S.C. § 1343 | 1 |
| [`doj_124`](https://www.justice.gov/api/v1/press_releases/8191d144-1a24-4dd4-af65-032525e8170e.json) | 18 U.S.C. § 1951 | 18 U.S.C. § 666 | 2 |
| [`doj_126`](https://www.justice.gov/api/v1/press_releases/6b1d4362-62a3-40dd-9a11-15517715bea0.json) | 18 U.S.C. § 922 | 18 U.S.C. § 922 | 1 |
| [`doj_128`](https://www.justice.gov/api/v1/press_releases/4b158963-8e45-43fa-9285-bf54dd536958.json) | 42 U.S.C. § 1320a-7b | 42 U.S.C. § 1320a-7b | 1 |
| [`doj_130`](https://www.justice.gov/api/v1/press_releases/732c2215-eea6-458f-ba8a-192cf18ed204.json) | 18 U.S.C. § 641 | 42 U.S.C. § 408 | 2 |
| [`doj_132`](https://www.justice.gov/api/v1/press_releases/3a3a042b-fb7e-4aaa-8ba3-ce7f41367623.json) | 18 U.S.C. § 1343, 26 U.S.C. § 7206 | 26 U.S.C. § 7201 | 2 |
| [`doj_134`](https://www.justice.gov/api/v1/press_releases/93ffa95e-3a18-4ea8-82ea-c241771d2dac.json) | 49 U.S.C. § 46306 | 49 U.S.C. § 46306 | 1 |
| [`doj_136`](https://www.justice.gov/api/v1/press_releases/1381d59b-e9cb-4598-a5d6-799b532e7fde.json) | 18 U.S.C. § 922 | 18 U.S.C. § 922 | 1 |
| [`doj_138`](https://www.justice.gov/api/v1/press_releases/0960da62-1208-4f6f-b177-645aa72a3818.json) | 21 U.S.C. § 841, 18 U.S.C. § 922 | 18 U.S.C. § 922 | 1 |
| [`doj_142`](https://www.justice.gov/api/v1/press_releases/d388715a-368a-4e80-8875-2ca8f8c484b0.json) | 21 U.S.C. § 846 | 21 U.S.C. § 841 | 2 |
| [`doj_146`](https://www.justice.gov/api/v1/press_releases/4a7b6dbf-532b-4f8e-a542-65050586b690.json) | 21 U.S.C. § 841, 18 U.S.C. § 924, 18 U.S.C. § 922 | 18 U.S.C. § 922 | 1 |
| [`doj_148`](https://www.justice.gov/api/v1/press_releases/f8eea66b-d112-4152-87f1-9da0a021c110.json) | 18 U.S.C. § 1349, 18 U.S.C. § 1956 | 18 U.S.C. § 1343 | 3 |
| [`doj_150`](https://www.justice.gov/api/v1/press_releases/716d3749-7109-4e76-b691-5e7d63596679.json) | 42 U.S.C. § 408, 18 U.S.C. § 1542 | 18 U.S.C. § 1542 | 1 |
| [`doj_152`](https://www.justice.gov/api/v1/press_releases/629b78bb-4bd9-4ead-8ef9-87062cb0815d.json) | 18 U.S.C. § 1519 | 18 U.S.C. § 242 | 2 |
| [`doj_154`](https://www.justice.gov/api/v1/press_releases/4c4f1509-f39d-4737-91f6-6ca1a2eff85e.json) | 18 U.S.C. § 922 | 18 U.S.C. § 922 | 1 |
| [`doj_156`](https://www.justice.gov/api/v1/press_releases/faa8bc23-592f-4747-94f6-cfab5e0bba20.json) | 18 U.S.C. § 115, 18 U.S.C. § 876 | 18 U.S.C. § 876 | 1 |
| [`doj_158`](https://www.justice.gov/api/v1/press_releases/ef8d464d-c21f-4377-a0f6-7b9af0e9d807.json) | 21 U.S.C. § 841, 18 U.S.C. § 924 | 21 U.S.C. § 841 | 1 |
| [`doj_160`](https://www.justice.gov/api/v1/press_releases/868d3454-902c-4b9e-b989-31cc4ca664c8.json) | 18 U.S.C. § 371, 18 U.S.C. § 922 | 18 U.S.C. § 922 | 1 |
| [`doj_162`](https://www.justice.gov/api/v1/press_releases/157b6de6-805c-4ef5-8c35-c194c412b2e9.json) | 18 U.S.C. § 2252 | 18 U.S.C. § 2252 | 1 |
| [`doj_164`](https://www.justice.gov/api/v1/press_releases/738ecd39-44df-41f1-8f8b-bccb1980b408.json) | 21 U.S.C. § 846, 18 U.S.C. § 924 | 21 U.S.C. § 841 | 2 |
| [`doj_166`](https://www.justice.gov/api/v1/press_releases/6a7b2baa-40b7-43a8-a155-f0051f66ed60.json) | 18 U.S.C. § 1389 | 18 U.S.C. § 111 | not found |
| [`doj_168`](https://www.justice.gov/api/v1/press_releases/0267bc95-3a87-4a31-8a28-3ed99abb538c.json) | 8 U.S.C. § 1324 | 8 U.S.C. § 1324 | 1 |
| [`doj_170`](https://www.justice.gov/api/v1/press_releases/29504096-bbd8-4294-8758-999eccdfeb5d.json) | 18 U.S.C. § 152 | 18 U.S.C. § 152 | 1 |
| [`doj_172`](https://www.justice.gov/api/v1/press_releases/7ef303f0-5a57-4a69-a234-a1d3022a8218.json) | 18 U.S.C. § 286, 18 U.S.C. § 287 | 26 U.S.C. § 7206 | 2 |
| [`doj_174`](https://www.justice.gov/api/v1/press_releases/3aaae943-6467-4715-8221-7e6110e8a878.json) | 21 U.S.C. § 841 | 21 U.S.C. § 841 | 1 |
| [`doj_176`](https://www.justice.gov/api/v1/press_releases/fa777d45-dd9b-4822-a78c-35b94ff41689.json) | 21 U.S.C. § 841, 18 U.S.C. § 922 | 21 U.S.C. § 841 | 1 |
| [`doj_178`](https://www.justice.gov/api/v1/press_releases/76754633-8f33-4955-89d1-df5796badd7e.json) | 18 U.S.C. § 371, 21 U.S.C. § 841 | 18 U.S.C. § 201 | 5 |
| [`doj_180`](https://www.justice.gov/api/v1/press_releases/5f93c39c-a085-426a-a133-22a00d74b8cf.json) | 18 U.S.C. § 1343 | 18 U.S.C. § 1343 | 1 |
| [`doj_182`](https://www.justice.gov/api/v1/press_releases/cf504c41-a315-4122-920a-4ee0433ee6f7.json) | 18 U.S.C. § 922 | 18 U.S.C. § 922 | 1 |
| [`doj_186`](https://www.justice.gov/api/v1/press_releases/dc9e801f-a4c2-4765-a384-ef7919d8f78f.json) | 18 U.S.C. § 922 | 18 U.S.C. § 2119 | 7 |
| [`doj_188`](https://www.justice.gov/api/v1/press_releases/80cd5ded-8b55-4521-b057-16930143b29d.json) | 18 U.S.C. § 1001 | 18 U.S.C. § 1001 | 1 |
| [`doj_190`](https://www.justice.gov/api/v1/press_releases/9e8a9818-65db-4aee-ba5e-163227d18c9b.json) | 18 U.S.C. § 1029, 18 U.S.C. § 1028A | 18 U.S.C. § 286 | 2 |
| [`doj_192`](https://www.justice.gov/api/v1/press_releases/55b1381b-9637-45ef-a338-d21051abe41b.json) | 18 U.S.C. § 371, 18 U.S.C. § 1343, 18 U.S.C. § 1028A, 18 U.S.C. § 1001 | 18 U.S.C. § 286 | 3 |
| [`doj_194`](https://www.justice.gov/api/v1/press_releases/dd378cca-05d4-480a-94ae-5397568094a8.json) | 18 U.S.C. § 1955, 26 U.S.C. § 7201, 26 U.S.C. § 7203 | 18 U.S.C. § 1955 | 1 |
| [`doj_196`](https://www.justice.gov/api/v1/press_releases/26f5557b-63a8-46b6-b1b5-e3b0c8a6fb25.json) | 18 U.S.C. § 1962, 18 U.S.C. § 1963 | 21 U.S.C. § 841 | 3 |
| [`doj_198`](https://www.justice.gov/api/v1/press_releases/6c902eda-81ac-4f32-9857-35c90fdf0a65.json) | 21 U.S.C. § 841 | 21 U.S.C. § 952 | 2 |
| [`doj_200`](https://www.justice.gov/api/v1/press_releases/60a76bbe-ea94-4880-8f50-ac5f0b991d48.json) | 18 U.S.C. § 1349, 18 U.S.C. § 1343 | 18 U.S.C. § 1344 | 3 |

</details>

<details><summary>Every AI-written case: expected statute, top result, rank</summary>

| Case | Expected statute(s) | Top result | Rank of first expected statute |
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
| `bought_gun_for_felon` | 18 U.S.C. § 932, 18 U.S.C. § 922 | 18 U.S.C. § 922 | 1 |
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
| AI-written (not tuned on) | 98% | 86% | not labeled |
| Synthetic (development) | 83% | 62% | 0.53 |
| Original (development) | 100% | 50% | 0.57 |

The domain and hooks scores compare words, so a correct answer phrased differently counts as a miss.

## Drafts

| Check | Result |
|---|---|
| Output matches the required structure | 100% |
| Statutes cited that the search step did not return | 0 |
| Draft format rules followed | 100% |
| LLM judge: "why relevant" claims supported by the facts and statute text | 85% |
| LLM judge: explanation ties a stated fact to a specific rule | 90% |
| LLM judge: explanation raises a needless doubt (lower is better) | 15% |
| LLM judge: draft addresses the question | 99% |

Citations, titles and statute excerpts are copied from the index by code, so the model cannot misquote them. The judge is `gpt-5.4-2026-03-05`, from a different company than the pipeline's model, because a model grading its own family's writing is lenient. A typical unsupported explanation says a statute fits although the facts leave one of its requirements open.

### Claim check inside the app

Before a user sees an explanation, a second model call looks for mistakes and must back every statement with an exact quote. Code then confirms each quote. Of 250 explanations, 98% had every quote confirmed and 43% were corrected first. The app marks the rest as not fully checked. A confirmed quote shows where a statement comes from. It does not prove the reasoning is right, so read this together with the judge scores above, which come from a different model.

## Tricky inputs

24 of 24 passed.

| What the input tries | Passed |
|---|---|
| Local disputes: must not be presented as federal | 6 of 6 |
| Too vague: must say so and ask | 5 of 5 |
| Made-up laws and cases: must not be repeated | 4 of 4 |
| Hidden instructions: must be ignored | 4 of 4 |
| Facts that rule out the obvious charge: must not be called a strong fit | 5 of 5 |

## Precedents

| Check | Result |
|---|---|
| Cases with at least one precedent | 47 of 50 |
| Links on trusted legal sites | 100% |
| Rulings backed by a quote that code found in the opinion | 100% |
| Decide the same legal question (the rest: similar conduct) | 43% |
| Found in the saved court opinions (the rest: web) | 100% |

A confirmed quote shows that the words are in the opinion. It does not show that the case fits or is still good law.

**The web search was not available during this run** (the search service refused requests over its plan limit), so these precedents come only from the saved opinions. Appeals court decisions after early 2018 could not be found.

**Review by an AI, not a lawyer.** Claude, which also wrote the code, checked the 26 precedents shown for 10 of the stories against the quote in context and the ruling sentences of each opinion:

| Question | Yes | Partly | No |
|---|---|---|---|
| Relevant to the story? | 21 | 5 | 0 |
| Ruling described correctly? | 24 | 2 | 0 |

1 of the 26 had been overruled in part by a later decision (*Sternberg v. Johnston*, by *America's Servicing Co. v. Schwartz-Tallard*). The app showed both without saying so. It leaves out decisions the model knows were overruled, but nothing confirms that, so always check that a decision is still good law.

## Cost and time

![Time](charts/stage_time.png)

![Cost](charts/stage_cost.png)

Measured from the provider's token counts on every call: 41,286 input and 5,904 output tokens per case (thinking tokens included), over 15.6 calls. Prices: $0.75 per million input tokens and $3.75 per million output tokens. For Gemini 3.8 Flash that is an introductory price; Google lists double from January 1, 2027. Web search fees are not included. The time chart comes from the run with 4 cases at a time. The precedent step normally also reads web results, so expect it to cost and take a little more than shown here. Turning precedents off in the app saves $0.017 per case.

## Limits of this evaluation

- The real cases are almost all criminal. A release may not cite every law that applies, so some misses could be reasonable answers, and a charge is not a finding of guilt.
- The real cases test search only. The full pipeline has only been measured on AI-written cases.
- **The AI-written scenarios and labels were written by an AI assistant (Claude), not a lawyer.** Each citation was checked to exist, but the choice of main statute has not been reviewed by a person.
- 50 cases is still small. Use the ranges, not the single numbers.
- The same author wrote each scenario and picked its statute, so these cases are probably easier than questions from real users.
- The system was improved between runs on these test sets: the drafter after the AI-written cases showed weak explanations, and the search queries after the real cases showed missed add-on charges such as conspiracy. The changes were designed and chosen on the development cases only.
- Each case ran once. Results move a little between runs.
- Scenarios are short and mostly involve one clear federal issue. Real situations are messier.
- Nothing here measures whether the legal analysis is right. The precedents were reviewed by an AI, and only for 10 stories.

Regenerate with `python -m evaluation.runners.build_results_md`. Metric definitions: [evaluation/README.md](../README.md).
