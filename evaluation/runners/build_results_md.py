"""Build evaluation/results/README.md and its charts from the saved JSON reports.

    python -m evaluation.runners.build_results_md

Every number on the page is read from retrieval.json, intake.json or e2e.json. The prose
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
    "heldout": "Held-out (never tuned on)",
    "synthetic": "Synthetic (development)",
    "original": "Original (development)",
}
STAGE_LABELS = {"case_intake": "Case intake", "usc_retrieval": "Statute retrieval",
                "usc_rerank": "Rerank (inside retrieval)", "precedent_search": "Precedent search",
                "drafter": "Drafter"}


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
    configs = [c for c in CONFIG_LABELS if c in ret["heldout"]]
    n = held["n_cases"]
    price = PRICING[held["model"].split("/")[-1]]
    cost, draft, prec = held["cost_latency"], held["drafter"], held["precedent"]

    hit_chart(CHARTS / "retrieval_ablation.png", f"What each search step adds, {n} held-out cases (lines: 95% interval)",
              [CONFIG_LABELS[c] for c in configs], [ret["heldout"][c] for c in configs])
    hit_chart(CHARTS / "retrieval_datasets.png", "Full search system on each test set (lines: 95% interval)",
              [f"{DATASET_LABELS[d]}, n={ret[d]['full_system']['n_cases']}" for d in names],
              [ret[d]["full_system"] for d in names])
    stages = ["case_intake", "usc_retrieval", "precedent_search", "drafter"]
    barh(CHARTS / "stage_time.png", "Measured seconds per case, by stage", [STAGE_LABELS[s] for s in stages],
         [("s", BLUE, [cost["per_stage_duration_s_mean"][s] for s in stages])], lambda v: f"{v:.0f}s")
    cost_stages = [s for s in STAGE_LABELS if s in cost["per_stage_cost_usd_mean"]]
    barh(CHARTS / "stage_cost.png", "Measured LLM cost per case, by stage", [STAGE_LABELS[s] for s in cost_stages],
         [("$", BLUE, [cost["per_stage_cost_usd_mean"][s] for s in cost_stages])], lambda v: f"${v:.3f}")

    full = ret["heldout"]["full_system"]
    P = ["# Federal Eagle: evaluation results", ""]
    P += [f"Model: `{held['model']}`. Run date: {held['date']}. Search covers the full U.S. Code "
          "(53 titles, 50,819 sections in force).", ""]
    P += ["## Headline (held-out cases)", "",
          f"{n} fact patterns that were written before the search system was changed and never used to tune it. "
          "A case counts only when a **main** statute is found. Ranges are 95% confidence intervals.", ""]
    P += [table(["What was measured", "Result"], [
        ["Search: right statute ranked first", pct_ci(full, "primary_hit@1")],
        ["Search: right statute in the top 5", pct_ci(full, "primary_hit@5")],
        ["Full pipeline: right statute listed first", pct_ci(held["retrieval"], "primary_hit@1")],
        ["Full pipeline: right statute among those returned (up to 5)", pct_ci(held["retrieval"], "primary_hit@5")],
        ["Case type correct (criminal, civil, administrative)", pct(held["intake"]["case_type_accuracy"])],
        ["Usable drafts", f"{n - len(draft['failed_cases'])} of {n}"],
        ["Cited statutes that exist in the U.S. Code", pct(draft["citation_exists_in_code"])],
        ["Cited statutes that came from the search step", pct(draft["citation_faithfulness"])],
        ["\"Why relevant\" explanations fully supported by the facts (LLM judge)", pct(held["llm_judge"]["faithfulness"])],
        ["LLM cost per case", f"${cost['cost_usd']['mean']:.3f}"],
        ["Time per case", f"{cost['duration_s']['median']:.0f}s typical (median), {cost['duration_s']['mean']:.0f}s average, {cost['duration_s']['max']:.0f}s slowest"],
    ]), ""]

    P += ["## Statute search", "", "![Ablation](charts/retrieval_ablation.png)", ""]
    P += [table(["Configuration", "Ranked first", "In top 5", "Among the 40 candidates", "Recall@5 (main + secondary)"],
                [[CONFIG_LABELS[c], pct_ci(ret["heldout"][c], "primary_hit@1"), pct_ci(ret["heldout"][c], "primary_hit@5"),
                  pct(ret["heldout"][c]["primary_in_pool"]), pct(ret["heldout"][c]["recall@5"])] for c in configs]), ""]
    P += ["The language model often writes a citation it remembers into its own search queries. The second row "
          "removes those, so it shows what search finds without the model's memory. \"No LLM at all\" searches with "
          "the raw text of the scenario.", ""]
    P += ["![Datasets](charts/retrieval_datasets.png)", "",
          "The two development sets were visible while the system was being built, so read them as a sanity check, "
          "not as evidence. Labels in the synthetic set were written by a language model and some are debatable.", ""]

    per = {r["case_id"]: r for r in retrieval["per_case"]["heldout"]["full_system"]}
    rows = []
    for c in load_cases("heldout"):
        got, main_cites = per[c["id"]]["retrieved"], c["expected_statutes"]["primary"]
        rank = next((i for i, g in enumerate(got, 1) if g in main_cites), None)
        rows.append([f"`{c['id']}`", ", ".join(main_cites), got[0], rank or "not in top 10"])
    P += ["<details><summary>Every held-out case: expected statute, top result, rank</summary>", "",
          table(["Case", "Main statute(s)", "Top result", "Rank of main statute"], rows), "", "</details>", ""]

    P += ["## Case intake", ""]
    P += [table(["Test set", "Case type", "Legal domain label", "Federal hooks F1"],
                [[DATASET_LABELS[d], pct(s["case_type_accuracy"]), pct(s["legal_domain_accuracy"]),
                  "not labeled" if s["federal_hooks_f1"] is None else f"{s['federal_hooks_f1']:.2f}"]
                 for d, s in ((d, intake["summary"][d]) for d in names)]), "",
          "The domain and hooks scores compare words, so a correct answer phrased differently counts as a miss.", ""]

    P += ["## Drafts", ""]
    rows = [["Output matches the required structure", pct(draft["schema_score"])],
            ["Statutes cited that the search step did not return", draft["hallucinated_citations_total"]],
            ["Model's own quotes that match the official text, before repair", pct(draft["excerpt_grounding_before_repair"])],
            ["Draft format rules followed", pct(draft["draft_quality_score"])]]
    if "llm_judge" in held:
        j = held["llm_judge"]
        rows += [["LLM judge: \"why relevant\" claims supported by the facts and statute text", pct(j["faithfulness"])],
                 ["LLM judge: explanation ties a stated fact to a specific rule", pct(j["specific"])],
                 ["LLM judge: explanation raises a needless doubt (lower is better)", pct(j["needless_doubt"])],
                 ["LLM judge: draft addresses the question", pct(j["answer_relevance"])]]
    P += [table(["Check", "Result"], rows), "",
          "Quotes are scored as the model wrote them. The app then replaces every quote with the official text, so "
          "users always see the real wording; that step is not counted as a score. A typical unsupported explanation "
          "says a statute applies although the facts leave one of its requirements open. The judge is the same model as the "
          "pipeline, which tends to be lenient.", ""]

    P += ["## Precedents", "", table(["Check", "Result"], [
        ["Cases with at least one precedent", f"{prec['cases_with_precedents']} of {n}"],
        ["Links on trusted legal sites", pct(prec["trusted_source_precision"])],
        ["Links that look like court opinions", pct(prec["opinion_page_precision"])]]), "",
        "Nobody has checked whether the holdings are described correctly. Search results also change over time.", ""]

    P += ["## Cost and time", "", "![Time](charts/stage_time.png)", "", "![Cost](charts/stage_cost.png)", "",
          f"Measured from the provider's token counts on every call: {cost['tokens_per_case']['prompt']:,.0f} input and "
          f"{cost['tokens_per_case']['completion']:,.0f} output tokens per case (thinking tokens included), over "
          f"{cost['llm_calls_per_case']:.1f} calls. Prices: ${price['prompt']:.2f} per million input tokens and "
          f"${price['completion']:.2f} per million output tokens. For Gemini 3.8 Flash that is an introductory price; Google lists "
          f"double from January 1, 2027. Web search fees are not included. Cases ran {held['parallel_cases']} at a time, which can make "
          "each one a little slower than running alone. Time also depends on how fast the model service answers.", ""]

    P += ["## Limits of this evaluation", "",
          "- **The held-out scenarios and labels were written by an AI assistant (Claude), not a lawyer.** Each citation was "
          "checked to exist, but the choice of main statute has not been reviewed by a person.",
          f"- {n} cases is still small. Use the ranges, not the single numbers.",
          "- The same author wrote each scenario and picked its statute, so these cases are probably easier than "
          "questions from real users.",
          "- The drafter prompt was improved after an earlier run on these cases showed weak explanations. The changes were "
          "designed and chosen on the development cases only.",
          "- Each case ran once. Results move a little between runs.",
          "- Scenarios are short and mostly involve one clear federal issue. Real situations are messier.",
          "- Nothing here measures whether the legal analysis is right.", "",
          "Regenerate with `python -m evaluation.runners.build_results_md`. Metric definitions: "
          "[evaluation/README.md](../README.md).", ""]
    (RES / "README.md").write_text("\n".join(P))

    # Short version for the project README, between its RESULTS markers.
    short = table([f"Held-out test ({n} cases)", "Result (95% interval)"], [
        ["Search puts a right statute first", pct_ci(full, "primary_hit@1")],
        ["Search puts a right statute in the top 5", pct_ci(full, "primary_hit@5")],
        ["Full pipeline lists a right statute first", pct_ci(held["retrieval"], "primary_hit@1")],
        ["Cited statutes that exist in the U.S. Code", pct(draft["citation_exists_in_code"])],
        ["\"Why relevant\" explanations fully supported by the facts (LLM judge)", pct(held["llm_judge"]["faithfulness"])],
        ["LLM cost per case", f"${cost['cost_usd']['mean']:.3f}"],
        ["Time per case", f"{cost['duration_s']['median']:.0f}s (median)"]])
    page = (ROOT / "README.md").read_text()
    head, rest = page.split("<!-- RESULTS -->")
    (ROOT / "README.md").write_text(f"{head}<!-- RESULTS -->\n{short}\n<!-- /RESULTS -->{rest.split('<!-- /RESULTS -->')[1]}")
    print(f"wrote {RES / 'README.md'}")


if __name__ == "__main__":
    main()
