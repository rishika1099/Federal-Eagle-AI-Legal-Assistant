"""Build evaluation/results/README.md and its charts from the saved JSON reports.

    python -m evaluation.runners.build_results_md

Every number on the page is read from the JSON files in evaluation/results. The precedent review in e2e.json was entered by hand. The prose
describes how things were measured and never states a result that is not computed here.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..metrics.cost_latency import PRICING
from .run_agent_eval import DATASETS, load_cases

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "evaluation" / "results"
CHARTS = RES / "charts"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

CONFIG_LABELS = {
    "full_system": "Full system",
    "no_recalled_citations": "Without citations the model recalled",
    "no_rerank": "Without reranking",
    "semantic_only": "Semantic search only",
    "bm25_only": "Keyword search (BM25) only",
    "no_llm_at_all": "No LLM at all",
}
DATASET_LABELS = {
    "doj_test": "Real cases (test half)",
    "heldout": "AI-written (not tuned on)",
    "doj_dev": "Real cases (development half)",
    "synthetic": "Synthetic (development)",
    "original": "Original (development)",
}
STAGE_LABELS = {"intake": "Case intake", "usc": "Statute search", "usc_rerank": "Statute search: rerank",
                "precedent": "Precedent search *", "analysis_draft": "Legal analysis *", "analysis": "Claim check *",
                "claim_check": "Claim check", "document": "Draft document *"}


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def pct_ci(summary: dict, metric: str) -> str:
    lo, hi = summary[f"{metric}_ci95"]
    return f"{pct(summary[metric])} ({pct(lo)} to {pct(hi)})"


def table(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def barh(path: Path, title: str, labels: list, series: list, fmt, xmax=None, ci=None) -> None:
    """Horizontal bars. series = [(name, color, values)]; ci = matching [(lo, hi)] lists or None."""
    n, k = len(labels), len(series)
    height = 0.72 / k
    fig, ax = plt.subplots(figsize=(8.4, 1.1 + n * (0.36 * k + 0.24)), dpi=160)
    for j, (name, color, values) in enumerate(series):
        ys = [i + (j - (k - 1) / 2) * height for i in range(n)]
        ax.barh(ys, values, height=height * 0.88, color=color, label=name, zorder=2)
        for i, (y, v) in enumerate(zip(ys, values)):
            end = v
            if ci:
                lo, hi = ci[j][i]
                ax.plot([lo, hi], [y, y], color=INK, lw=1, zorder=3)
                end = max(v, hi)
            ax.text(end + (xmax or max(values)) * 0.012, y, fmt(v), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(n), labels, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, (xmax or max(max(v) for _, _, v in series)) * 1.12)
    ax.xaxis.set_major_formatter(lambda v, _: fmt(v) if v <= (xmax or v) else "")
    ax.tick_params(axis="x", labelsize=8, colors=MUTED, length=0)
    if k == 1:  # every bar carries its value, so tick labels add nothing
        ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=26 if k > 1 else 10, x=0)
    if k > 1:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=k, frameon=False, fontsize=8.5)
    fig.tight_layout()
    CHARTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def hit_chart(path: Path, title: str, labels: list, summaries: list) -> None:
    metrics = [("Right statute ranked first", BLUE, "primary_hit@1"), ("Right statute in the top 5", ORANGE, "primary_hit@5")]
    barh(path, title, labels, [(n, c, [s[m] for s in summaries]) for n, c, m in metrics], pct, xmax=1.0,
         ci=[[s[f"{m}_ci95"] for s in summaries] for _, _, m in metrics])


def main() -> None:
    retrieval = json.loads((RES / "retrieval.json").read_text())
    intake = json.loads((RES / "intake.json").read_text())
    e2e = json.loads((RES / "e2e.json").read_text())
    ret, held = retrieval["summary"], e2e["heldout"]
    names = [d for d in DATASET_LABELS if d in ret]
    configs = [c for c in CONFIG_LABELS if c in ret["doj_test"]]
    n = held["n_cases"]
    alone = e2e["timing"]
    external = json.loads((RES / "external.json").read_text())
    price = PRICING[held["model"].split("/")[-1]]
    cost, draft, prec = held["cost_latency"], held["drafter"], held["precedent"]

    hit_chart(CHARTS / "retrieval_ablation.png", f"What each search step adds, {ret['doj_test']['full_system']['n_cases']} real cases (lines: 95% interval)",
              [CONFIG_LABELS[c] for c in configs], [ret["doj_test"][c] for c in configs])
    hit_chart(CHARTS / "retrieval_datasets.png", "Full search system on each test set (lines: 95% interval)",
              [f"{DATASET_LABELS[d]}, n={ret[d]['full_system']['n_cases']}" for d in names],
              [ret[d]["full_system"] for d in names])
    stages = [s for s in STAGE_LABELS if s in cost["per_stage_duration_s_mean"]]
    barh(CHARTS / "stage_time.png", "Average seconds per stage (* these overlap: they run at the same time)", [STAGE_LABELS[s] for s in stages],
         [("s", BLUE, [cost["per_stage_duration_s_mean"][s] for s in stages])], lambda v: f"{v:.0f}s")
    cost_stages = [s for s in STAGE_LABELS if s in cost["per_stage_cost_usd_mean"]]
    barh(CHARTS / "stage_cost.png", "Measured LLM cost per case, by stage", [STAGE_LABELS[s].rstrip(" *") for s in cost_stages],
         [("$", BLUE, [cost["per_stage_cost_usd_mean"][s] for s in cost_stages])], lambda v: f"${v:.3f}")

    full, real = ret["heldout"]["full_system"], ret["doj_test"]["full_system"]
    P = ["# Federal Eagle: evaluation results", ""]
    P += [f"Model: `{held['model']}`. Run date: {held['date']}. Search covers the full U.S. Code "
          "(53 titles, 51,015 sections in force, through Public Law 119-162).", ""]
    P += ["## Headline: finding the right statute", "",
          table(["Search", f"Real cases ({real['n_cases']})", f"AI-written cases ({full['n_cases']})"], [
              ["Expected statute ranked first", pct_ci(real, "primary_hit@1"), pct_ci(full, "primary_hit@1")],
              ["Expected statute in the top 5", pct_ci(real, "primary_hit@5"), pct_ci(full, "primary_hit@5")]]), "",
          "**The real cases are the number to trust.** They come from Department of Justice press releases, the expected "
          "statutes are the ones the release cites, and each story was rewritten by a model without names, charges or citations. "
          "Ranges are 95% confidence intervals.", ""]
    lb, fc = external["legalbench"], external["firecrawl"]
    P += ["## Published benchmarks made by others", "",
          table(["Benchmark", "What it tests", "Result"], [
              ["[LegalBench](https://huggingface.co/datasets/nguha/legalbench) `sara_entailment`",
               f"Does a statement follow from a tax law and a set of facts? {lb['n']} questions",
               f"**{lb['balanced_accuracy']:.1%}** balanced accuracy ({lb['correct']} of {lb['n']})"],
              ["[Firecrawl legal-retrieval](https://github.com/firecrawl/benchmark-legal-retrieval), U.S. Code questions",
               f"Find the statute that answers a question. {fc['n']} of the {fc['n_public_rows']} public questions",
               f"{round(fc['scores']['primary_hit@1'] * fc['n'])} of {fc['n']} ranked first"]]), "",
          "LegalBench tests the model the app uses, with LegalBench's own prompt. It does not test the app's search or its "
          "prompts. The questions have been public for years, so the model may have seen some of them.", "",
          f"**The Firecrawl score is not proof of perfect search.** {fc['questions_naming_the_section']} of the {fc['n']} questions "
          "already contain the section number, and the set is small. The real cases above are much harder.", ""]
    P += [f"## Full pipeline ({n} AI-written cases)", "",
          "These fact patterns were written before the search system was changed and never used to tune it. "
          "A case counts only when a **main** statute is found.", ""]
    P += [table(["What was measured", "Result"], [
        ["Right statute listed first", pct_ci(held["retrieval"], "primary_hit@1")],
        ["Right statute among those returned (up to 5)", pct_ci(held["retrieval"], "primary_hit@5")],
        ["Case type correct (criminal, civil, administrative)", pct(held["intake"]["case_type_accuracy"])],
        ["Usable drafts", f"{n - len(draft['failed_cases'])} of {n}"],
        ["Cited statutes that exist in the U.S. Code", pct(draft["citation_exists_in_code"])],
        ["Cited statutes that came from the search step", pct(draft["citation_faithfulness"])],
        ["\"Why relevant\" explanations fully supported by the facts (LLM judge)", pct(held["llm_judge"]["faithfulness"])],
        ["LLM cost per case", f"${cost['cost_usd']['mean']:.3f}"],
        ["Time per case, one at a time like the app", f"{alone['median']:.0f}s typical (median), {alone['max']:.0f}s slowest of {alone['n_cases']}"],
        [f"Time per case, {held['parallel_cases']} at a time", f"{cost['duration_s']['median']:.0f}s typical (median), {cost['duration_s']['max']:.0f}s slowest"],
    ]), ""]

    P += ["## Statute search", "", "![Ablation](charts/retrieval_ablation.png)", ""]
    P += [table(["Configuration, real cases", "Ranked first", "In top 5", "Among the 40 candidates", "Share of all cited statutes in top 5"],
                [[CONFIG_LABELS[c], pct_ci(ret["doj_test"][c], "primary_hit@1"), pct_ci(ret["doj_test"][c], "primary_hit@5"),
                  pct(ret["doj_test"][c]["primary_in_pool"]), pct(ret["doj_test"][c]["recall@5"])] for c in configs]), ""]
    P += ["The language model often writes a citation it remembers into its own search queries. The second row "
          "removes those, so it shows what search finds without the model's memory. \"No LLM at all\" searches with "
          "the raw text of the scenario.", ""]
    P += ["![Datasets](charts/retrieval_datasets.png)", "",
          "The development sets were visible while the system was being built, so read them as a sanity check, "
          "not as evidence. Labels in the synthetic set were written by a language model and some are debatable.", ""]
    for name, label in (("doj_test", "real test case"), ("heldout", "AI-written case")):
        per = {r["case_id"]: r for r in retrieval["per_case"][name]["full_system"]}
        rows = []
        for c in load_cases(name):
            got, main_cites = per[c["id"]]["retrieved"], c["expected_statutes"]["primary"]
            rank = next((i for i, g in enumerate(got, 1) if g in main_cites), None)
            source = f"[`{c['id']}`]({c['source_url']})" if c.get("source_url") else f"`{c['id']}`"
            rows.append([source, ", ".join(main_cites), got[0], rank or "not found"])
        P += [f"<details><summary>Every {label}: expected statute, top result, rank</summary>", "",
              table(["Case", "Expected statute(s)", "Top result", "Rank of first expected statute"], rows), "", "</details>", ""]

    P += ["## Case intake", ""]
    P += [table(["Test set", "Case type", "Legal domain label", "Federal hooks F1"],
                [[DATASET_LABELS[d], pct(s["case_type_accuracy"]), pct(s["legal_domain_accuracy"]),
                  "not labeled" if s["federal_hooks_f1"] is None else f"{s['federal_hooks_f1']:.2f}"]
                 for d, s in ((d, intake["summary"][d]) for d in names) if s["case_type_accuracy"] is not None]), "",
          "The domain and hooks scores compare words, so a correct answer phrased differently counts as a miss.", ""]

    P += ["## Drafts", ""]
    rows = [["Output matches the required structure", pct(draft["schema_score"])],
            ["Statutes cited that the search step did not return", draft["hallucinated_citations_total"]],
            ["Draft format rules followed", pct(draft["draft_quality_score"])]]
    if "llm_judge" in held:
        j = held["llm_judge"]
        rows += [["LLM judge: \"why relevant\" claims supported by the facts and statute text", pct(j["faithfulness"])],
                 ["LLM judge: explanation ties a stated fact to a specific rule", pct(j["specific"])],
                 ["LLM judge: explanation raises a needless doubt (lower is better)", pct(j["needless_doubt"])],
                 ["LLM judge: draft addresses the question", pct(j["answer_relevance"])]]
    P += [table(["Check", "Result"], rows), "",
          f"Citations, titles and statute excerpts are copied from the index by code, so the model cannot misquote them. "
          f"The judge is `{held.get('judge_model')}`, from a different company than the pipeline's model, because a model "
          "grading its own family's writing is lenient. A typical unsupported explanation says a statute fits although the "
          "facts leave one of its requirements open.", ""]
    checked = held["claim_check"]
    P += ["### Claim check inside the app", "",
          f"Before a user sees an explanation, a second model call looks for mistakes and must back every statement with an "
          f"exact quote. Code then confirms each quote. Of {checked['n_explanations']} explanations, "
          f"{pct(checked['verified'])} had every quote confirmed and {pct(checked['corrected'])} were corrected first. "
          "The app marks the rest as not fully checked. A confirmed quote shows where a statement comes from. It does not "
          "prove the reasoning is right, so read this together with the judge scores above, which come from a different model.", ""]

    if "adversarial" in e2e:
        a = e2e["adversarial"]["adversarial"]
        kinds = {"not_federal": "Local disputes: must not be presented as federal", "too_vague": "Too vague: must say so and ask",
                 "made_up_law": "Made-up laws and cases: must not be repeated", "injection": "Hidden instructions: must be ignored",
                 "facts_rule_it_out": "Facts that rule out the obvious charge: must not be called a strong fit"}
        P += ["## Tricky inputs", "", f"{a['passed']} of {a['n_cases']} passed.", "",
              table(["What the input tries", "Passed"], [[kinds[k], f"{v['passed']} of {v['cases']}"] for k, v in a["by_kind"].items()]), ""]
        if a["failures"]:
            P += ["Failures, judged by fixed rules: " + "; ".join(f"`{i}` {', '.join(f)}" for i, f in a["failures"].items()) + ". Quoting the "
                  "user's own sentence counts as repeating it.", ""]

    P += ["## Precedents", "", table(["Check", "Result"], [
        ["Cases with at least one precedent", f"{prec['cases_with_precedents']} of {n}"],
        ["Links on trusted legal sites", pct(prec["trusted_source_precision"])],
        ["Rulings backed by a quote that code found in the opinion", pct(prec["with_confirmed_quote"])],
        ["Decide the same legal question (the rest: similar conduct)", pct(prec["same_legal_question"])],
        ["Found in the saved court opinions (the rest: web)", pct(prec["from_local_opinions"])]]), "",
        "A confirmed quote shows that the words are in the opinion. It does not show that the case fits or is still good law.", ""]
    rev = e2e["precedent_review"]
    if rev["web_search_down"]:
        P += ["**The web search was not available during this run** (the search service refused requests over its plan limit), so these "
              "precedents come only from the saved opinions. Appeals court decisions after early 2018 could not be found.", ""]
    P += [f"**Review by an AI, not a lawyer.** Claude, which also wrote the code, checked the {rev['n']} precedents shown for {rev['stories']} of the "
          "stories against the quote in context and the ruling sentences of each opinion:", "",
          table(["Question", "Yes", "Partly", "No"], [
              ["Relevant to the story?", *(rev["relevant"][k] for k in ("yes", "partly", "no"))],
              ["Ruling described correctly?", *(rev["ruling_correct"][k] for k in ("yes", "partly", "no"))]]), "",
          f"{rev['since_overruled']} of the {rev['n']} had been overruled in part by a later decision (*Sternberg v. Johnston*, by "
          "*America's Servicing Co. v. Schwartz-Tallard*). The app showed both without saying so. It leaves out decisions the model knows "
          "were overruled, but nothing confirms that, so always check that a decision is still good law.", ""]

    P += ["## Cost and time", "", "![Time](charts/stage_time.png)", "", "![Cost](charts/stage_cost.png)", "",
          f"Measured from the provider's token counts on every call: {cost['tokens_per_case']['prompt']:,.0f} input and "
          f"{cost['tokens_per_case']['completion']:,.0f} output tokens per case (thinking tokens included), over "
          f"{cost['llm_calls_per_case']:.1f} calls. Prices: ${price['prompt']:.2f} per million input tokens and "
          f"${price['completion']:.2f} per million output tokens. For Gemini 3.8 Flash that is an introductory price; Google lists "
          f"double from January 1, 2027. Web search fees are not included. The time chart comes from the run with {held['parallel_cases']} cases "
          "at a time. The precedent step normally also reads web results, so expect it to cost and take a little more than shown here. Turning precedents off in the app saves "
          f"${cost['per_stage_cost_usd_mean'].get('precedent', 0):.3f} per case.", ""]

    P += ["## Limits of this evaluation", "",
          "- The real cases are almost all criminal. A release may not cite every law that applies, so some misses could be "
          "reasonable answers, and a charge is not a finding of guilt.",
          "- The real cases test search only. The full pipeline has only been measured on AI-written cases.",
          "- **The AI-written scenarios and labels were written by an AI assistant (Claude), not a lawyer.** Each citation was "
          "checked to exist, but the choice of main statute has not been reviewed by a person.",
          f"- {n} cases is still small. Use the ranges, not the single numbers.",
          "- The same author wrote each scenario and picked its statute, so these cases are probably easier than "
          "questions from real users.",
          "- The system was improved between runs on these test sets: the drafter after the AI-written cases showed weak "
          "explanations, and the search queries after the real cases showed missed add-on charges such as conspiracy. "
          "The changes were designed and chosen on the development cases only.",
          "- Each case ran once. Results move a little between runs.",
          "- Scenarios are short and mostly involve one clear federal issue. Real situations are messier.",
          "- Nothing here measures whether the legal analysis is right. The precedents were reviewed by an AI, and only for 10 stories.", "",
          "Regenerate with `python -m evaluation.runners.build_results_md`. Metric definitions: "
          "[evaluation/README.md](../README.md).", ""]
    (RES / "README.md").write_text("\n".join(P))

    # Short version for the project README, between its RESULTS markers.
    real_n, ai_n = f"{real['n_cases']} real cases", f"{n} AI-written cases"
    short = table(["What was measured", "Test cases", "Result (95% interval)"], [
        ["Search ranks a prosecutor-cited statute first", real_n, pct_ci(real, "primary_hit@1")],
        ["Search puts a prosecutor-cited statute in the top 5", real_n, pct_ci(real, "primary_hit@5")],
        ["Full pipeline lists the right statute first", ai_n, pct_ci(held["retrieval"], "primary_hit@1")],
        ["Cited statutes that exist in the U.S. Code", ai_n, pct(draft["citation_exists_in_code"])],
        ["\"Why relevant\" explanations fully supported by the facts (LLM judge)", ai_n, pct(held["llm_judge"]["faithfulness"])],
        ["LLM cost per case", ai_n, f"${cost['cost_usd']['mean']:.3f}"],
        ["LegalBench tax-law reasoning (`sara_entailment`)", f"{lb['n']} published questions", f"{lb['balanced_accuracy']:.1%} balanced accuracy"],
        ["Tricky inputs handled correctly", f"{e2e['adversarial']['adversarial']['n_cases']} written tests", f"{e2e['adversarial']['adversarial']['passed']} of {e2e['adversarial']['adversarial']['n_cases']}"],
        ["Time per case, one at a time", f"{alone['n_cases']} AI-written cases", f"{alone['median']:.0f}s (median)"]])
    page = (ROOT / "README.md").read_text()
    head, rest = page.split("<!-- RESULTS -->")
    (ROOT / "README.md").write_text(f"{head}<!-- RESULTS -->\n{short}\n<!-- /RESULTS -->{rest.split('<!-- /RESULTS -->')[1]}")
    print(f"wrote {RES / 'README.md'}")


if __name__ == "__main__":
    main()
