# To do

Ideas and known gaps, most useful first. Tick an item when it is done and move it to the bottom.

## Next

- [ ] **Fewer needless doubts.** Fixed in the claim check: 17 fell to 1 of 145 on practice cases (graded by Gemini), and explanations stayed supported. Still to do: confirm it in the final test, where the published figure is 27%.
- [ ] **Rank the best statute first more often.** 55% on real cases, although 94% have it in the top 5.
- [ ] **Local collection of court opinions, searched together with the web.** This would let code confirm quotes from opinions, as it already does for statutes.
  - Source: Caselaw Access Project. Harvard lifted its limits on use in March 2024. Its opinions stop around 2020, so the web is still needed for newer ones.
  - First step: Supreme Court since 1950 (about 0.7 GB) and federal appeals courts since 2010 (about 1.2 GB), keeping only opinions that cite the statutes we need.
  - CLERC and LePaRD fit better as tests than as app data.
- [ ] **Check whether the precedents are relevant.** Fill in the last two columns of `logs/precedent_review.csv` (10 cases, 28 precedents, local file only).
- [ ] **Update the U.S. Code.** Done on the local copy: Public Law 119-162, 51,015 sections, and search scores about the same without AI. Still to do: the final test, then push the law files.
## Later

- [ ] **Lawyer review** of the test answers and a sample of explanations.
- [ ] **Test the full pipeline on real cases.** Only the search step has been tested on them so far.
- [ ] **More real civil cases.** The current ones are almost all criminal.
- [ ] **Shared job queue**, only needed if the app ever runs on more than one server.

## Tried and dropped

- Splitting statutes by subsection: no better than 150-word chunks.
- Following cross-references between statutes: could reach only 5 of 35 missed statutes and adds about 21 sections per case.

## Before any paid run

Decide what to run, estimate the tokens, try it on 1 or 2 cases, then run it once. The `--judge` option uses OpenAI credits (about 241,000 input and 40,000 output tokens for 50 cases).

## Done
