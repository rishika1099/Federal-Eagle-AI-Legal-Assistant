# To do

Ideas and known gaps, most useful first. Tick an item when it is done and move it to the bottom.

## Next

- [ ] **Warn when a saved precedent was later overruled.** The review found *Sternberg v. Johnston* shown next to the decision that overruled it in part. First step: search the saved opinions for "is overruled" near the case name.
- [ ] **Test precedents with the web search on.** The final test ran while the web search was over its plan limit, so it measured the saved opinions only. Re-run just the precedent step on the 50 cases.
- [ ] **Keep explanations within the facts.** The judge found 85% fully supported. Removing needless doubts may have made some explanations too sure. Look at the unsupported ones before changing anything.
- [ ] **Rank the best statute first more often.** About 56% on real cases, although 94% have it in the top 5.
- [ ] **Publish the updated law files.** Git has the December 2025 release. `python usc_vectordb_builder.py --update` fetches Public Law 119-162, which the tests used. The files are 666 MB.

## Later

- [ ] **Lawyer review** of the test answers, a sample of explanations and the precedents (only an AI has reviewed those).
- [ ] **Test the full pipeline on real cases.** Only the search step has been tested on them so far.
- [ ] **More real civil cases.** The current ones are almost all criminal.
- [ ] **Shared job queue**, only needed if the app ever runs on more than one server.

## Tried and dropped

- Splitting statutes by subsection: no better than 150-word chunks.
- Following cross-references between statutes: could reach only 5 of 35 missed statutes and adds about 21 sections per case.

## Before any paid run

Decide what to run, estimate the tokens, try it on 1 or 2 cases, then run it once. The `--judge` option uses OpenAI credits (about 241,000 input and 40,000 output tokens for 50 cases).

## Done

- [x] **Fewer needless doubts.** The claim check now removes doubts the facts do not support.
- [x] **Local collection of court opinions, searched together with the web.** 38,698 opinions from the Caselaw Access Project. Every ruling shown needs a quote that code finds in the opinion.
- [x] **Check whether the precedents are relevant.** Reviewed by an AI for 10 stories. See the results page.
- [x] **Update the U.S. Code** to Public Law 119-162 (51,015 sections) on the local copy.
