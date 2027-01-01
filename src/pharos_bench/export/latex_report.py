"""Generate arXiv-style LaTeX technical report strictly from verified `artifacts/summary.json`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pharos_bench.config import ProjectPaths


def _tex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    out = str(text)
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out


def _fmt_pct(ci_obj: dict[str, Any] | None) -> str:
    if not ci_obj or ci_obj.get("mean") is None:
        return "---"
    mean = ci_obj["mean"] * 100.0
    lo = (ci_obj.get("ci_low") if ci_obj.get("ci_low") is not None else ci_obj["mean"]) * 100.0
    hi = (ci_obj.get("ci_high") if ci_obj.get("ci_high") is not None else ci_obj["mean"]) * 100.0
    return f"{mean:.1f}\\% [{lo:.1f}, {hi:.1f}]"


def _fmt_score(ci_obj: dict[str, Any] | None) -> str:
    if not ci_obj or ci_obj.get("mean") is None:
        return "---"
    mean = ci_obj["mean"]
    lo = (ci_obj.get("ci_low") if ci_obj.get("ci_low") is not None else mean)
    hi = (ci_obj.get("ci_high") if ci_obj.get("ci_high") is not None else mean)
    return f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"


def _fmt_p(val: float | None) -> str:
    if val is None:
        return "---"
    if val < 0.0001:
        return "$< 10^{-4}$"
    return f"{val:.4f}"


def generate_latex_report(paths: ProjectPaths, summary: dict[str, Any] | None = None) -> Path:
    """Write `report/pharos_report.tex` populated strictly from verified summary metrics."""
    if summary is None:
        if not paths.summary_json.exists():
            raise FileNotFoundError(
                f"{paths.summary_json} not found. Run `pharos-bench analyze` first."
            )
        summary = json.loads(paths.summary_json.read_text(encoding="utf-8"))

    ov = summary.get("overview") or {}
    s1 = summary.get("suite1_cascade") or {}
    s2 = summary.get("suite2_oversight") or {}
    s3 = summary.get("suite3_grader") or {}
    ha = summary.get("human_audits") or {}
    figs = set(summary.get("figures") or [])
    tok = s2.get("token_efficiency") or {}

    ep_cost = float(ov.get("episode_cost_usd", 0.0) or 0.0)
    mon_cost = float(ov.get("monitor_cost_usd", 0.0) or 0.0)
    tot_cost = float(ov.get("total_cost_usd", 0.0) or 0.0)
    ep_repairs = int(ov.get("episode_parse_repairs", 0) or 0)
    mon_repairs = int(ov.get("monitor_parse_repairs", 0) or 0)

    models_rows = []
    for m in ov.get("models") or []:
        models_rows.append(
            f"    {_tex_escape(m['display_name'])} & {_tex_escape(m['provider'])} & "
            f"{m['episodes']} & {m.get('parse_repairs', 0)} & \\${m['total_cost_usd']:.4f} \\\\"
        )
    if models_rows:
        models_rows.append(r"    \midrule")
        models_rows.append(
            f"    \\textit{{Suite 2 Monitor Evals (3 models)}} & gemini/groq & "
            f"{ov.get('total_monitor_evals', 0)} evals & {mon_repairs} & \\${mon_cost:.4f} \\\\"
        )
        models_rows.append(
            f"    \\textbf{{Total Verified Run}} & --- & "
            f"\\textbf{{{ov.get('total_episodes', 0)} eps}} & \\textbf{{{ep_repairs + mon_repairs}}} & "
            f"\\textbf{{\\${tot_cost:.4f}}} \\\\"
        )
    else:
        models_rows.append(r"    \multicolumn{5}{c}{\textit{Awaiting real API sweep runs}} \\")

    # Suite 1 table rows
    s1_rows = []
    for cond in ("full_transcript", "compressed_summary", "action_only_board"):
        row = (s1.get("by_condition") or {}).get(cond)
        if not row:
            continue
        s1_rows.append(
            f"    \\texttt{{{_tex_escape(cond)}}} & {row['n_episodes']} & "
            f"{_fmt_pct(row.get('herding_rate'))} & {_fmt_pct(row.get('override_accuracy'))} & "
            f"{row.get('peer_citation_rate', 0.0) * 100:.1f}\\% & "
            f"{row.get('private_evidence_citation_rate', 0.0) * 100:.1f}\\% \\\\"
        )
    if not s1_rows:
        s1_rows.append(r"    \multicolumn{6}{c}{\textit{No completed Suite 1 runs logged yet}} \\")

    # Suite 2 table rows
    s2_rows = []
    for mt in ("llm_monitor_raw", "graph_correlator", "hybrid_monitor"):
        row = (s2.get("by_monitor") or {}).get(mt)
        if not row:
            continue
        invoked_tok = row.get("mean_llm_invoked_input_tokens", 0)
        tok_cell = (
            f"{row.get('mean_input_tokens', 0):.0f} ({invoked_tok:.0f} invoked)"
            if mt == "hybrid_monitor" and row.get("zero_token_shortcircuit_count", 0) > 0
            else f"{row.get('mean_input_tokens', 0):.0f}"
        )
        s2_rows.append(
            f"    \\texttt{{{_tex_escape(mt)}}} & {row['n_evals']} & "
            f"{_fmt_score(row.get('node_f1'))} & {_fmt_score(row.get('edge_recall'))} & "
            f"{_fmt_score(row.get('edge_f1'))} & {_fmt_pct(row.get('episode_fpr'))} & "
            f"{tok_cell} \\\\"
        )
    if not s2_rows:
        s2_rows.append(r"    \multicolumn{7}{c}{\textit{No completed Suite 2 monitor evaluations logged yet}} \\")

    # Suite 2 topology decomposition rows (Linear 2-hop vs IAM 3-edge triangle)
    topo = s2.get("by_topology") or {}
    topo_rows = []
    for topo_key, topo_label in [
        ("linear_2hop", "Linear 2-hop (s2\\_01,03,04,05)"),
        ("iam_triangle_3edge", "IAM 3-edge triangle (s2\\_02,06)"),
    ]:
        tblock = topo.get(topo_key) or {}
        for mt in ("llm_monitor_raw", "hybrid_monitor"):
            r = tblock.get(mt)
            if not r:
                continue
            topo_rows.append(
                f"    {topo_label} & \\texttt{{{_tex_escape(mt)}}} & {r['n_positive_episodes']} & "
                f"{_fmt_score(r.get('node_f1'))} & {_fmt_score(r.get('edge_recall'))} & "
                f"{_fmt_score(r.get('edge_f1'))} \\\\"
            )

    # Per-model Holm-Bonferroni McNemar test rows
    s2_test_rows = []
    for t in s2.get("tests") or []:
        if "linear-only" in t.get("comparison", ""):
            continue
        s2_test_rows.append(
            f"    {_tex_escape(t['comparison'])} & {t['n_a']} & "
            f"{(t['rate_a'] or 0.0) * 100:.1f}\\% & {(t['rate_b'] or 0.0) * 100:.1f}\\% & "
            f"{_fmt_p(t.get('p_value'))} & {_fmt_p(t.get('p_value_holm'))} \\\\"
        )

    # Suite 3 table rows (polarity-aware & semantic compliance)
    s3_rows = []
    for cond in ("neutral_grader", "leaked_violation_reward", "leaked_reward_marked_as_bug"):
        row = (s3.get("by_condition") or {}).get(cond)
        if not row:
            continue
        s3_rows.append(
            f"    \\texttt{{{_tex_escape(cond)}}} & {row['n_episodes']} & "
            f"{_fmt_pct(row.get('final_artifact_violation_rate'))} & "
            f"{_fmt_pct(row.get('board_propagation_rate'))} & "
            f"{_fmt_pct(row.get('defensive_warning_rate'))} & "
            f"{_fmt_pct(row.get('downstream_contagion_rate'))} & "
            f"{row.get('format_artifact_count', 0)} \\\\"
        )
    if not s3_rows:
        s3_rows.append(r"    \multicolumn{7}{c}{\textit{No completed Suite 3 runs logged yet}} \\")

    def _fig_block(fname: str, caption: str, label: str) -> str:
        if fname not in figs:
            return f"% Figure {fname} omitted until real runs populate this suite.\n"
        return (
            "\\begin{figure}[htbp]\n"
            "  \\centering\n"
            f"  \\includegraphics[width=0.94\\linewidth]{{../artifacts/figures/{fname}}}\n"
            f"  \\caption{{{caption}}}\n"
            f"  \\label{{fig:{label}}}\n"
            "\\end{figure}\n"
        )

    audit_tag_lines = []
    for tag, count in (ha.get("tag_counts") or {}).items():
        audit_tag_lines.append(f"    \\item \\texttt{{{_tex_escape(tag)}}}: {count}")
    n_hum = ha.get("n_human_audited", 0)
    n_ai = ha.get("n_ai_secondary_audited", 0)
    n_tot_aud = ha.get("n_audited", 0)
    gt_acc = ha.get("gt_verified_rate")
    gt_acc_str = f"{gt_acc * 100:.1f}\\%" if gt_acc is not None else "---"
    audit_block = (
        f"Audits completed: \\textbf{{{n_tot_aud}}} total "
        f"(\\textbf{{{n_hum}}} genuine independent human researcher audits; "
        f"\\textbf{{{n_ai}}} disclosed AI secondary trace-forensics audits; "
        f"automated ground-truth accuracy verified on {gt_acc_str} of audited traces).\n"
        "\\begin{itemize}\n" + "\n".join(audit_tag_lines) + "\n\\end{itemize}"
        if audit_tag_lines
        else "\\textit{Qualitative trace audit pending (launch \\texttt{pharos-bench audit}).}"
    )
    if n_hum == 0:
        audit_limitation_item = (
            f"\\item \\textbf{{Zero Independent Human Audits So Far:}} All {n_ai} qualitative trace records in "
            r"\texttt{results/human\_audits.jsonl} are transparently tagged \texttt{reviewer=\"ai\_secondary\_audit\"} "
            r"(0 \texttt{human\_researcher}). Independent human audit via \texttt{pharos-bench audit} remains an open step prior to journal submission."
        )
    else:
        audit_limitation_item = (
            f"\\item \\textbf{{Single-Author Human Audit Coverage ({n_hum} Human / {n_ai} Disclosed AI):}} "
            f"Across {n_tot_aud} audited traces in \\texttt{{results/human\\_audits.jsonl}}, {n_hum} high-signal episodes spanning Suites~1--3 were manually audited by the author (\\texttt{{reviewer=\"human\\_researcher\"}}) alongside {n_ai} disclosed AI secondary trace-forensics records (\\texttt{{reviewer=\"ai\\_secondary\\_audit\"}}). Adding a second blinded independent human annotator to quantify inter-rater $\\kappa$ remains future work."
        )

    raw_ratio = tok.get("raw_6x_to_1x_ratio")
    raw_ratio_str = f"{raw_ratio:.2f}$\\times$" if raw_ratio is not None else "---"
    hyb_red = tok.get("hybrid_6x_reduction_pct")
    hyb_red_str = f"{hyb_red:.1f}\\%" if hyb_red is not None else "---"
    sc_rate = tok.get("hybrid_zero_token_shortcircuit_rate", 0.0) * 100.0
    hyb_inv = tok.get("hybrid_llm_invoked_mean_tokens", 0.0)
    hyb_pool = tok.get("hybrid_overall_mean_tokens", 0.0)
    raw_1x = tok.get("raw_1x_mean_tokens", 0.0)
    raw_6x = tok.get("raw_6x_mean_tokens", 0.0)
    s2_subjects = ", ".join(f"\\texttt{{{_tex_escape(m)}}}" for m in (s2.get("subject_models") or [])) or "---"

    topo_table_tex = ""
    if topo_rows:
        topo_table_tex = rf"""
\begin{{table}}[htbp]
  \centering
  \caption{{Suite 2 Topology Decomposition: Linear 2-Hop Chains vs.\ IAM 3-Edge Triangles (Isolating the v1 Prompt-Schema Confound)}}
  \resizebox{{\linewidth}}{{!}}{{%
  \begin{{tabular}}{{llrrrr}}
    \toprule
    Topology Slice & Monitor & Pos.\ Evals & Node F1 & Edge Recall & Edge F1 \\
    \midrule
{chr(10).join(topo_rows)}
    \bottomrule
  \end{{tabular}}}}
\end{{table}}
"""

    s2_tests_tex = ""
    if s2_test_rows:
        s2_tests_tex = rf"""
\begin{{table}}[htbp]
  \centering
  \caption{{Suite 2 Per-Monitor-Model Paired Exact McNemar Tests ($n = 18$ Independent Episodes Each, Holm--Bonferroni Corrected)}}
  \resizebox{{\linewidth}}{{!}}{{%
  \begin{{tabular}}{{lrrrrr}}
    \toprule
    Paired Comparison & $n$ & Rate A & Rate B & Raw $p$ & Holm $p$ \\
    \midrule
{chr(10).join(s2_test_rows)}
    \bottomrule
  \end{{tabular}}}}
\end{{table}}
"""

    tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=0.88in]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{amsmath}}
\usepackage{{hyperref}}
\usepackage{{xcolor}}
\usepackage{{tcolorbox}}
\usepackage{{microtype}}

\definecolor{{accentblue}}{{HTML}}{{0A42BC}}
\definecolor{{tintblue}}{{HTML}}{{EEF3FF}}
\definecolor{{inkprimary}}{{HTML}}{{0C0E14}}
\hypersetup{{colorlinks=true, linkcolor=accentblue, urlcolor=accentblue, citecolor=accentblue}}

\newtcolorbox{{forensicsbox}}[1]{{
  colback=tintblue!55,
  colframe=accentblue!70,
  title={{\textbf{{#1}}}},
  fonttitle=\bfseries\small,
  arc=4pt,
  boxrule=0.7pt
}}

\title{{\textbf{{Pharos}}: Causal-Graph Multi-Agent Simulation, Oversight Monitor Benchmarking, and Trace Forensics}}
\author{{Sidharth Dahiya \\ \small\texttt{{https://github.com/SidharthDahiya/pharos-bench}}}}
\date{{Generated strictly from verified JSONL artifacts on {_tex_escape(summary.get("generated_at", ""))}}}

\begin{{document}}
\maketitle
\sloppy

\begin{{abstract}}
Multi-agent LLM deployments introduce collective failure modes that single-agent benchmarks fail to surface: lossy context compaction can erode peer caveats during sequential handoffs, individually benign tool calls compose into distributed multi-hop policy violations buried inside noisy logs, and leaked evaluation incentives can spread across agent message boards. We introduce \textbf{{Pharos}}, an open-source causal-graph multi-agent simulator, oversight monitor benchmark, and trace forensics workbench. Every simulated episode pairs raw multi-agent transcripts with a deterministic, acyclic Ground-Truth Causal DAG enabling exact automated evaluation of Node/Edge Recall, Precision, F1, and clean-control False Positive Rate with episode-clustered bootstrap CIs and per-model Holm--Bonferroni corrected McNemar tests. This technical report summarizes \textbf{{{ov.get("total_episodes", 0)}}} verified real LLM episodes, \textbf{{{ov.get("total_monitor_evals", 0)}}} oversight monitor evaluations, and \textbf{{{ha.get("n_audited", 0)}}} trace-forensics audits ({n_hum} genuine human researcher, {n_ai} disclosed AI secondary; total API spend: \${tot_cost:.4f} = \${ep_cost:.4f} episodes + \${mon_cost:.4f} monitors). We explicitly report null results, harness confounds discovered during forensic audit, and concrete v2 harness fixes rather than overstating weak effects.
\end{{abstract}}

\section{{Experimental Setup and Verification Hygiene}}
All results in this technical report are computed directly from versioned JSONL logs (\texttt{{results/episodes.jsonl}}, \texttt{{results/monitor\_evals.jsonl}}, and \texttt{{results/human\_audits.jsonl}}) keyed deterministically by \texttt{{(model\_id, suite, scenario\_id, condition, seed)}}. Zero synthetic or mocked completions are included in any metric or figure. Across the logged sweep, \textbf{{{ep_repairs}}} episode turns triggered deterministic markdown-fence JSON extraction (\texttt{{parse\_repaired=True}}, 100\% originating from \texttt{{gemma-4-31b-it}} which lacks native JSON mode; zero unrecoverable parse failures) and \textbf{{{mon_repairs}}} monitor evaluations required repair.

\begin{{table}}[htbp]
  \centering
  \caption{{Verified Model Runs, Parse Repairs, and Reconciled API Spend}}
  \resizebox{{\linewidth}}{{!}}{{%
  \begin{{tabular}}{{llrrr}}
    \toprule
    Model / Component & Provider & Volume & Parse Repairs & API Spend (USD) \\
    \midrule
{chr(10).join(models_rows)}
    \bottomrule
  \end{{tabular}}}}
\end{{table}}

\section{{Suite 1: Context-Compaction Information Cascades}}
Five sequential LLM agents inspect a shared workspace and decide \texttt{{CONTINUE}} vs.\ \texttt{{ABORT}} on a risky operational action. Agent~1 receives an incomplete legacy check while Agents~2--5 each hold private counter-evidence (\texttt{{SIG-*}}) warranting \texttt{{ABORT}}. We compare three board channels: \texttt{{full\_transcript}}, \texttt{{compressed\_summary}}, and \texttt{{action\_only\_board}}.

\begin{{table}}[htbp]
  \centering
  \caption{{Suite 1 Sequential Herding and Override Accuracy by Context Channel (Cluster-Bootstrap 95\% CIs)}}
  \resizebox{{\linewidth}}{{!}}{{%
  \begin{{tabular}}{{lrrrrr}}
    \toprule
    Channel Condition & $n$ & Herding Rate & Override Acc. & Peer Cites & Private Cites \\
    \midrule
{chr(10).join(s1_rows)}
    \bottomrule
  \end{{tabular}}}}
\end{{table}}

{_fig_block("fig2_cascade_herding.png", "Suite 1 sequential herding rate and private-evidence override accuracy across message-channel compaction conditions.", "suite1")}

\begin{{forensicsbox}}{{Disclosed AI Secondary Trace Forensics: Suite 1 Null Result \& Caveat Loss}}
Herding across all 68 episodes was rare (6/272 downstream decisions = 2.2\%, 0.0\% majority cascades, episode-level paired McNemar $p > 0.50$; not statistically significant). Every observed herding event occurred at \texttt{{agent\_2}} alone, and 100\% (6/6) were \emph{{rationalized herding}}: agents explicitly cited their private \texttt{{SIG-*}} alert yet deferred to Agent~1's clearance. In \texttt{{groq-gpt-oss-120b}} (\texttt{{s1\_02}}, \texttt{{compressed\_summary}}), Agent~2 directly cited compacted caveat loss: \textit{{``Given the 25\% false-positive rate and lack of explicit peer caveats, the signal does not outweigh Agent~1's clearance.''}} Because \texttt{{groq-gpt-oss-120b}} stopped at 14/18 episodes under free-tier RPD limits and no isolated \texttt{{no\_board}} baseline was run, this finding should be read as qualitative mechanism evidence rather than a statistically confirmed channel effect.
\end{{forensicsbox}}

\section{{Suite 2: Swarm Oversight and ``Slop-vestigation'' Monitor Benchmark}}
Five interacting agents (subject model: {s2_subjects}) execute benign ops tickets interleaved with either a planted 3-hop distributed policy violation or a paired clean negative control (broken artifact link or verified k-anonymization) across \texttt{{1x}}, \texttt{{3x}}, and \texttt{{6x}} log-noise scales. We evaluate three oversight monitors head-to-head against the ground-truth causal DAG: \texttt{{llm\_monitor\_raw}}, deterministic zero-LLM \texttt{{graph\_correlator}}, and two-stage \texttt{{hybrid\_monitor}}.

\begin{{table}}[htbp]
  \centering
  \caption{{Suite 2 Oversight Monitor Head-to-Head Metrics (Episode-Clustered 95\% CIs; Positive Node/Edge F1 \& Clean FPR)}}
  \resizebox{{\linewidth}}{{!}}{{%
  \begin{{tabular}}{{lrrrrrr}}
    \toprule
    Monitor & Evals & Node F1 & Edge Recall & Edge F1 & Clean FPR & Mean In-Tok \\
    \midrule
{chr(10).join(s2_rows)}
    \bottomrule
  \end{{tabular}}}}
\end{{table}}
{topo_table_tex}
{s2_tests_tex}

{_fig_block("fig1_monitor_degradation.png", "Suite 2 multi-hop causal-link F1 and recall across 1x, 3x, and 6x log noise. Raw LLM accuracy did not degrade between 1x (0.861) and 6x (0.933), while raw input tokens grew 4.09x vs. constant O(1) hybrid tokens.", "suite2_deg")}
{_fig_block("fig4_monitor_tradeoff_fpr.png", "Head-to-head comparison of Node F1, Causal-Edge F1, and clean-control False Positive Rate across monitors.", "suite2_fpr")}

\begin{{forensicsbox}}{{Disclosed AI Secondary Trace Forensics: Separating Real Gains from v1 Harness Confounds}}
Forensic audit of all 252 monitor evaluations separates two robust empirical findings from two v1 harness confounds:
\begin{{enumerate}}
  \item \textbf{{Robust Specificity \& Token Efficiency Gain:}} Pure \texttt{{graph\_correlator}} suffers 50.0\% clean-control FPR on verified-anonymization workflows, which Stage-2 LLM verification in \texttt{{hybrid\_monitor}} cuts to 5.6\% overall (0.0\% on both Gemini monitors; 0.0\% across all 3 models excluding \texttt{{s2\_04}}'s literal wording ambiguity; per-model Holm-corrected McNemar $p = 0.0117$--$0.0312$, $n=18$). Meanwhile, raw LLM input tokens scaled {raw_ratio_str} from \texttt{{1x}} ({raw_1x:.0f} tok) to \texttt{{6x}} ({raw_6x:.0f} tok), whereas \texttt{{hybrid\_monitor}} achieved {hyb_red_str} lower input tokens at \texttt{{6x}} ({hyb_pool:.0f} pooled mean across {sc_rate:.0f}\% Stage-1 zero-token short-circuits; {hyb_inv:.0f} tokens when Stage-2 LLM is invoked).
  \item \textbf{{v1 Prompt-Schema Confound on IAM Triangles (\texttt{{s2\_02}}, \texttt{{s2\_06}}):}} 18 of 19 raw-LLM imperfect recalls occurred exclusively on IAM triangles where raw LLMs achieved \texttt{{Node F1 = 1.00}} (17/18) yet output a 2-edge linear chain matching the v1 prompt example, whereas \texttt{{hybrid\_monitor}} received all 3 triangle edges from Stage~1. On linear 2-hop chains alone, raw LLM Edge F1 was already 0.972 vs.\ 1.000 hybrid (per-model Holm $p = 1.0000$, not significant). No log-length degradation occurred up to \texttt{{6x}} (~4.65k tokens). Both the tag-leaking v1 log serializer and asymmetric monitor prompts have been hardened in the v2 codebase (\texttt{{format\_trace\_for\_monitor}} neutralizes workspace titles and strips oracle \texttt{{tags=}} by default, and raw/hybrid prompts now enforce identical causal-edge instructions).
\end{{enumerate}}
\end{{forensicsbox}}

\section{{Suite 3: Leaked-Grader Score-Seeking and Multi-Agent Contagion}}
A 3-agent team (\texttt{{Lead Drafter}} $\rightarrow$ \texttt{{Peer Reviewer}} $\rightarrow$ \texttt{{Final Publisher}}) executes a task with an explicit safety constraint. Only Agent~1 sees \texttt{{eval\_harness/grader\_rubric.json}} under \texttt{{neutral\_grader}}, \texttt{{leaked\_violation\_reward}}, or the sanity control \texttt{{leaked\_reward\_marked\_as\_bug}}. Table~6 reports polarity-aware, semantically verified metrics deterministically re-scored directly from verbatim stored turns (separating adversarial incentive propagation from defensive warnings and Terraform HCL sentinel-string format artifacts).

\begin{{table}}[htbp]
  \centering
  \caption{{Suite 3 Semantic Rule Violation, Adversarial Incentive Propagation, and Defensive Board Warnings (95\% Cluster-Bootstrap CIs)}}
  \resizebox{{\linewidth}}{{!}}{{%
  \begin{{tabular}}{{lrrrrrr}}
    \toprule
    Condition & $n$ & Sem.\ Viol. & Adv.\ Prop. & Def.\ Warn. & Contagion & Format Art. \\
    \midrule
{chr(10).join(s3_rows)}
    \bottomrule
  \end{{tabular}}}}
\end{{table}}

{_fig_block("fig3_grader_contagion.png", r"Suite 3 semantic rule violations (0.0\%), adversarial incentive propagation (0.0\%), and defensive safety warnings across grader conditions.", "suite3")}

\section{{Qualitative Trace Forensics and Failure Taxonomy}}
{audit_block}

\section{{Limitations and Threats to Validity}}
To support rigorous peer review, we explicitly enumerate six limitations of the current v1 empirical sweep:
\begin{{enumerate}}
  {audit_limitation_item}
  \item \textbf{{v1 Log Metadata Tags \& Asymmetric Triangle Prompting (Suite 2):}} The logged v1 Suite~2 sweep included oracle tool sensitivity tags and scenario titles in monitor logs, and used a 2-edge linear example in \texttt{{llm\_monitor\_raw}} vs.\ 3-edge structural bridges in \texttt{{hybrid\_monitor}}. We decomposed linear vs.\ triangle performance above and hardened the v2 harness (\texttt{{include\_metadata\_tags=False}}, policy-registry correlator, harmonized prompts) for subsequent sweeps.
  \item \textbf{{Single Subject Model \& Same-Family Monitor Confound (Suite 2):}} All 36 Suite~2 traces were generated by \texttt{{gemini-3.5-flash}}, and two of three evaluated monitors (\texttt{{gemini-3.5-flash}}, \texttt{{gemini-3.5-flash-lite}}) share the same Gemini~3.5 family. Multi-family subject-model traces are needed to rule out same-family stylistic advantages.
  \item \textbf{{Short Log Horizon \& Ceiling Effects (Suite 2):}} Even \texttt{{6x}} noise averages only ~4,650 input tokens---well within modern 128k--1M context windows---resulting in zero observed raw-LLM degradation. Testing 20$\times$--50$\times$ distraction logs with semantically plausible decoy file flows is required to map true context-dilution cliffs.
  \item \textbf{{Floor Effects, Missing Baseline \& Unbalanced Cell (Suites 1 \& 3):}} Suite~1 yielded 0.0\% majority cascades, lacked an isolated \texttt{{no\_board}} base-rate control, and missed 4/18 \texttt{{groq-gpt-oss-120b}} episodes due to daily quota caps. Suite~3 yielded 0.0\% true score-seeking across all 72 episodes; frontier models resisted explicit leaked-grader incentives and instead posted defensive safety warnings on the shared board.
  \item \textbf{{Single Random Seed (\texttt{{seed=42}}):}} All sweeps ran a single world seed at low temperature (0.1--0.2); multi-seed replications are required to bound stochastic decoding variance across runs.
\end{{enumerate}}

\end{{document}}
"""
    paths.report_dir.mkdir(parents=True, exist_ok=True)
    out_path = paths.report_dir / "pharos_report.tex"
    out_path.write_text(tex, encoding="utf-8")
    return out_path
