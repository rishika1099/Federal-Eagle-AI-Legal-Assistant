# To do

Ideas and known gaps, most useful first. Tick an item when it is done and move it to the bottom.

## Next

- [ ] **Fewer needless doubts.** 27% of explanations raise a doubt the facts already settle. The claim check is the likely cause. Tune it on the development cases only.
- [ ] **Rank the best statute first more often.** 55% on real cases, although 94% have it in the top 5.
- [ ] **Local collection of court opinions, searched together with the web.** Start with Supreme Court and federal appeals opinions that cite the statutes in the test cases. This would let code confirm quotes from opinions, as it already does for statutes.
  - Likely source: Caselaw Access Project. Check the license and download size first.
  - CLERC and LePaRD fit better as tests than as app data. LePaRD is for non-commercial use only.
- [ ] **Check whether the precedents are relevant.** Read the precedents in about 10 saved reports and mark each one relevant or not. Needs no API calls.
- [ ] **Update the U.S. Code.** The current copy is from December 2025 (Public Law 119-59). `python usc_vectordb_builder.py --update` downloads the newest one (about 109 MB). Rerun the search tests afterwards.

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
