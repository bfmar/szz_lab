"""Generate an Emacs Org-mode qualitative error report with ASCII Git DAG graphs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
import subprocess
from typing import Any

import pandas as pd

from szz_analysis.error_analysis import (
    CommitMetadata,
    build_error_analysis_dataframe,
    find_merge_base,
    inspect_commit,
    is_ancestor,
    resolve_bare_clone_path,
    rev_list_count,
    summarize_error_modes,
)


def _trunc(text: Any, limit: int = 70) -> str:
    cleaned = " ".join(str(text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


def _fmt_days(days: float | None) -> str:
    if days is None or pd.isna(days):
        return "? dias"
    abs_d = abs(float(days))
    if abs_d >= 365:
        return f"{abs_d:.0f} dias (~{abs_d / 365.25:.1f} anos)"
    return f"{abs_d:.1f} dias"


def _find_prefix_commit(repo_path: Path, sha: str) -> tuple[int, str | None]:
    clean = sha.strip().lower()
    for k in range(min(16, len(clean)), 6, -1):
        proc = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", f"--disambiguate={clean[:k]}"],
            capture_output=True,
            text=True,
            check=False,
        )
        matches = [m.strip() for m in proc.stdout.splitlines() if m.strip()]
        if len(matches) == 1:
            return k, matches[0]
    return 0, None


def _edge_label(commits: int | None, days: float | None, fp_dist: int | None = None) -> str:
    c_str = f"{commits} commit{'s' if commits != 1 else ''}" if commits is not None else "? commits"
    parts = [c_str, _fmt_days(days)]
    if fp_dist is not None and commits is not None and fp_dist != commits:
        parts.append(f"1st-parent: {fp_dist}")
    return ", ".join(parts)


def _render_node(tag: str, meta: CommitMetadata | None) -> str:
    if not meta or not meta.exists:
        return f"* [{tag:<4}] (inexistente no clone)"
    return f"* [{tag:<4}] {meta.iso_date or '????-??-??'}  {meta.sha[:10]}  {_trunc(meta.subject, 68)}"


def build_ascii_graph(row: Mapping[str, Any], repo_path: Path | None) -> str:
    """Build an ASCII Git DAG graph showing topological/temporal distance between PRED, GT, and FIX."""
    if repo_path is None or not repo_path.is_dir():
        return "(repositório local não encontrado)"

    repo_str = str(repo_path)
    rel = str(row.get("git_relation") or "")
    pred_sha = str(row.get("predicted_sha") or "")
    gt_sha = str(row.get("ground_truth_sha") or "")
    fix_sha = str(row.get("fixing_sha") or "")

    fix_m = inspect_commit(repo_str, fix_sha) if fix_sha else None
    gt_m = inspect_commit(repo_str, gt_sha) if gt_sha else None
    pred_m = inspect_commit(repo_str, pred_sha) if pred_sha else None

    lines: list[str] = []

    if rel == "empty_ground_truth":
        lines.append(_render_node("FIX", fix_m))
        if fix_m and fix_m.exists and pred_m and pred_m.exists and is_ancestor(repo_str, pred_m.sha, fix_m.sha):
            c_pf = rev_list_count(repo_str, pred_m.sha, fix_m.sha)
            d_pf = (fix_m.timestamp - pred_m.timestamp) / 86400.0 if (fix_m.timestamp and pred_m.timestamp) else None
            lines.append(f"|  ... ({_edge_label(c_pf, d_pf)}) ...")
        else:
            lines.append("|  (branch distinta do FIX)")
        lines.append(_render_node("PRED", pred_m))
        lines.append("   [GT  ] (VAZIO no oráculo — nenhum commit introdutor anotado)")
        return "\n".join(lines)

    if rel == "gt_sha_not_found":
        lines.append(_render_node("FIX", fix_m))
        if fix_m and fix_m.exists and pred_m and pred_m.exists and is_ancestor(repo_str, pred_m.sha, fix_m.sha):
            c_pf = rev_list_count(repo_str, pred_m.sha, fix_m.sha)
            d_pf = (fix_m.timestamp - pred_m.timestamp) / 86400.0 if (fix_m.timestamp and pred_m.timestamp) else None
            lines.append(f"|  ... ({_edge_label(c_pf, d_pf)}) ...")
        lines.append(_render_node("PRED", pred_m))
        lines.append(f"   [GT  ] {gt_sha[:10]}  (INEXISTENTE no clone local — commit órfão/ausente no oráculo)")
        return "\n".join(lines)

    if rel == "pred_sha_not_found":
        k, resolved = _find_prefix_commit(repo_path, pred_sha)
        if resolved and gt_m and gt_m.exists and resolved == gt_m.sha:
            lines.append(_render_node("FIX", fix_m))
            if fix_m and fix_m.exists and is_ancestor(repo_str, gt_m.sha, fix_m.sha):
                c_gf = rev_list_count(repo_str, gt_m.sha, fix_m.sha)
                d_gf = (fix_m.timestamp - gt_m.timestamp) / 86400.0 if (fix_m.timestamp and gt_m.timestamp) else None
                lines.append(f"|  ... ({_edge_label(c_gf, d_gf)}) ...")
            lines.append(_render_node("GT", gt_m))
            lines.append(f"   ^~~ [PRED ALUCINADO] {pred_sha}")
            lines.append(f"       Prefixo de {k} chars ({pred_sha[:k]}) == GT real (distância real = 0 commits);")
            lines.append(f"       os {40 - k} dígitos finais foram inventados sem rodar `git rev-parse`.")
            return "\n".join(lines)
        if resolved:
            res_m = inspect_commit(repo_str, resolved)
            lines.append(f"! [PRED ALUCINADO] {pred_sha} (inexistente no repo)")
            lines.append(f"  Prefixo de {k} chars ({pred_sha[:k]}) corresponde ao commit real: {resolved}")
            lines.append("")
            if gt_m and gt_m.exists:
                if is_ancestor(repo_str, res_m.sha, gt_m.sha):
                    c_rg = rev_list_count(repo_str, res_m.sha, gt_m.sha)
                    d_rg = (gt_m.timestamp - res_m.timestamp) / 86400.0 if (gt_m.timestamp and res_m.timestamp) else None
                    lines.append(_render_node("FIX", fix_m))
                    if fix_m and fix_m.exists and is_ancestor(repo_str, gt_m.sha, fix_m.sha):
                        c_gf = rev_list_count(repo_str, gt_m.sha, fix_m.sha)
                        d_gf = (fix_m.timestamp - gt_m.timestamp) / 86400.0 if (fix_m.timestamp and gt_m.timestamp) else None
                        lines.append(f"|  ... ({_edge_label(c_gf, d_gf)}) ...")
                    lines.append(_render_node("GT", gt_m))
                    lines.append(f"|  ... ({_edge_label(c_rg, d_rg)} — REAL mais antigo que GT) ...")
                    lines.append(_render_node("REAL", res_m))
                elif is_ancestor(repo_str, gt_m.sha, res_m.sha):
                    c_gr = rev_list_count(repo_str, gt_m.sha, res_m.sha)
                    d_gr = (res_m.timestamp - gt_m.timestamp) / 86400.0 if (gt_m.timestamp and res_m.timestamp) else None
                    lines.append(_render_node("FIX", fix_m))
                    if fix_m and fix_m.exists and is_ancestor(repo_str, res_m.sha, fix_m.sha):
                        c_rf = rev_list_count(repo_str, res_m.sha, fix_m.sha)
                        d_rf = (fix_m.timestamp - res_m.timestamp) / 86400.0 if (fix_m.timestamp and res_m.timestamp) else None
                        lines.append(f"|  ... ({_edge_label(c_rf, d_rf)}) ...")
                    lines.append(_render_node("REAL", res_m))
                    lines.append(f"|  ... ({_edge_label(c_gr, d_gr)} — REAL mais recente que GT) ...")
                    lines.append(_render_node("GT", gt_m))
                else:
                    lines.append(_render_node("FIX", fix_m))
                    lines.append(_render_node("GT", gt_m))
                    lines.append(_render_node("REAL", res_m))
            return "\n".join(lines)

        lines.append(_render_node("FIX", fix_m))
        lines.append(_render_node("GT", gt_m))
        lines.append(f"! [PRED ALUCINADO] {pred_sha} (sem correspondência no repositório)")
        return "\n".join(lines)

    raw_cb = row.get("commits_between")
    raw_fp = row.get("first_parent_distance")
    raw_dd = row.get("days_diff")
    c_between = int(raw_cb) if pd.notna(raw_cb) else None
    fp_dist = int(raw_fp) if pd.notna(raw_fp) else None
    days_diff = float(raw_dd) if pd.notna(raw_dd) else None

    if rel == "pred_is_ancestor_of_gt" and gt_m and pred_m:
        gt_anc_fix = bool(fix_m and fix_m.exists and is_ancestor(repo_str, gt_m.sha, fix_m.sha))
        if gt_anc_fix and fix_m:
            c_gf = rev_list_count(repo_str, gt_m.sha, fix_m.sha)
            d_gf = (fix_m.timestamp - gt_m.timestamp) / 86400.0 if (fix_m.timestamp and gt_m.timestamp) else None
            lines.append(_render_node("FIX", fix_m))
            lines.append(f"|  ... ({_edge_label(c_gf, d_gf)}) ...")
            lines.append(_render_node("GT", gt_m))
        else:
            mb_gf = find_merge_base(repo_str, gt_m.sha, fix_m.sha) if (fix_m and fix_m.exists) else None
            lines.append(_render_node("FIX", fix_m) + "   (branch paralela ao GT)")
            lines.append("|\\")
            lines.append("| " + _render_node("GT", gt_m))
            if mb_gf:
                lines.append(f"| |  (merge-base FIX/GT: {mb_gf[:10]})")
            lines.append("|/")
        conn = "|  " if c_between == 1 else "|  ... "
        suffix = "" if c_between == 1 else " ..."
        lines.append(f"{conn}({_edge_label(c_between, days_diff, fp_dist)} — PRED mais antigo){suffix}")
        lines.append(_render_node("PRED", pred_m))
        return "\n".join(lines)

    if rel == "pred_is_descendant_of_gt" and gt_m and pred_m:
        pred_anc_fix = bool(fix_m and fix_m.exists and is_ancestor(repo_str, pred_m.sha, fix_m.sha))
        gt_anc_fix = bool(fix_m and fix_m.exists and is_ancestor(repo_str, gt_m.sha, fix_m.sha))
        if pred_anc_fix and fix_m:
            c_pf = rev_list_count(repo_str, pred_m.sha, fix_m.sha)
            d_pf = (fix_m.timestamp - pred_m.timestamp) / 86400.0 if (fix_m.timestamp and pred_m.timestamp) else None
            lines.append(_render_node("FIX", fix_m))
            lines.append(f"|  ... ({_edge_label(c_pf, d_pf)}) ...")
            lines.append(_render_node("PRED", pred_m))
            conn = "|  " if c_between == 1 else "|  ... "
            suffix = "" if c_between == 1 else " ..."
            lines.append(f"{conn}({_edge_label(c_between, days_diff, fp_dist)} — PRED mais recente){suffix}")
            lines.append(_render_node("GT", gt_m))
        else:
            c_gf = rev_list_count(repo_str, gt_m.sha, fix_m.sha) if (gt_anc_fix and fix_m) else None
            d_gf = (fix_m.timestamp - gt_m.timestamp) / 86400.0 if (fix_m and fix_m.timestamp and gt_m.timestamp) else None
            lines.append(_render_node("FIX", fix_m))
            lines.append(f"|  ... ({_edge_label(c_gf, d_gf)}) ...")
            lines.append("|   " + _render_node("PRED", pred_m))
            lines.append(f"|   /  ({_edge_label(c_between, days_diff, fp_dist)} — PRED descendente em branch lateral)")
            lines.append("| /")
            lines.append(_render_node("GT", gt_m))
        return "\n".join(lines)

    if rel == "divergent_branch" and gt_m and pred_m:
        mb = find_merge_base(repo_str, pred_m.sha, gt_m.sha)
        mb_m = inspect_commit(repo_str, mb) if mb else None
        d_pred = rev_list_count(repo_str, mb, pred_m.sha) if mb else None
        d_gt = rev_list_count(repo_str, mb, gt_m.sha) if mb else None
        gt_anc_fix = bool(fix_m and fix_m.exists and is_ancestor(repo_str, gt_m.sha, fix_m.sha))
        pred_anc_fix = bool(fix_m and fix_m.exists and is_ancestor(repo_str, pred_m.sha, fix_m.sha))

        fix_note = []
        if gt_anc_fix:
            fix_note.append("GT ancestral do FIX")
        if pred_anc_fix:
            fix_note.append("PRED ancestral do FIX")
        if not fix_note:
            fix_note.append("nenhum é ancestral direto do FIX")

        lines.append(_render_node("FIX", fix_m) + f"   [{'; '.join(fix_note)}]")
        lines.append("|")
        lines.append("|\\")
        lines.append(f"| * [GT  ] {gt_m.iso_date}  {gt_m.sha[:10]}  {_trunc(gt_m.subject, 60)}")
        lines.append(f"| |  ({d_gt} commits até BASE)")
        lines.append(f"* | [PRED] {pred_m.iso_date}  {pred_m.sha[:10]}  {_trunc(pred_m.subject, 60)}")
        lines.append(f"| |  ({d_pred} commits até BASE | Δtempo PRED−GT: {days_diff} dias)")
        lines.append("|/")
        if mb_m and mb_m.exists:
            lines.append(_render_node("BASE", mb_m) + f"  [distância total: {c_between} commits]")
        else:
            lines.append("* [BASE] (sem ancestral comum — históricos desconexos)")
        return "\n".join(lines)

    return f"(relação não mapeada: {rel})"


def _is_true(val: Any) -> bool:
    return bool(pd.notna(val) and val)


def _build_diagnostic_bullets(row: Mapping[str, Any]) -> list[str]:
    bullets: list[str] = []
    mode = str(row.get("error_mode") or "")

    mode_desc = {
        "deeper_than_gt_file_creation": "Recuou além do GT até o commit que criou o arquivo (~diff-filter=A~ ou commit raiz).",
        "deeper_than_gt_earlier_commit": "Recuou além do GT para um commit anterior na mesma cadeia histórica.",
        "shallower_than_gt_intermediate_edit": "Parou em uma edição intermediária mais recente que o GT.",
        "shallower_than_gt_refactoring_or_large": "Parou em um commit intermediário com perfil de refatoração/renomeação ou commit grande (>=20 arquivos).",
        "partial_match_overprediction": "Acertou o commit do GT, mas incluiu este commit extra como falso positivo (overprediction).",
        "divergent_branch_cherry_pick": "Escolheu um commit com mesmo título/conteúdo (cherry-pick/backport) em outra branch.",
        "divergent_branch_same_files": "Escolheu um commit em branch divergente tocando os mesmos arquivos.",
        "divergent_branch_different_files": "Escolheu um commit em branch divergente tocando arquivos diferentes.",
        "sha_completion_hallucination": "Encontrou o hash curto correto, mas alucinou os dígitos hexadecimais restantes sem rodar ~git rev-parse~.",
        "hallucinated_sha": "SHA inexistente no repositório.",
        "gt_sha_not_found": "O SHA do Ground Truth não existe no clone local (commit órfão/ausente no oráculo).",
        "empty_gt_false_alarm": "O oráculo não possui commit introdutor (GT vazio), mas o agente apontou um commit.",
    }
    bullets.append(f"*Modo de falha:* ~{mode}~ — {mode_desc.get(mode, mode)}")

    flags: list[str] = []
    if _is_true(row.get("gt_mentioned_in_commands")):
        flags.append("SHA do GT apareceu explicitamente nos comandos Git executados pelo agente (quase-acerto cognitivo)")

    overlap = row.get("files_overlap_count")
    if pd.notna(overlap):
        ov_int = int(overlap)
        if ov_int > 0:
            flags.append(f"PRED e GT tocam {ov_int} arquivo(s) em comum")
        else:
            flags.append("PRED e GT não compartilham o mesmo caminho exato de arquivo")

    if (not _is_true(row.get("pred_touches_fix_files"))) and _is_true(row.get("pred_touches_fix_basename")):
        flags.append("mesmo nome de arquivo do FIX, mas em caminho diferente (arquivo movido/renomeado)")
    if _is_true(row.get("pred_creates_fix_file")):
        flags.append("PRED criou o arquivo modificado pelo FIX")
    if _is_true(row.get("gt_creates_fix_file")):
        flags.append("GT foi o commit que criou o arquivo modificado pelo FIX")
    if _is_true(row.get("pred_refactoring_like")):
        nf = int(row["pred_num_files"]) if pd.notna(row.get("pred_num_files")) else "?"
        flags.append(f"PRED tem perfil de refatoração/grande ({nf} arquivos)")
    if _is_true(row.get("gt_refactoring_like")):
        nf = int(row["gt_num_files"]) if pd.notna(row.get("gt_num_files")) else "?"
        flags.append(f"GT tem perfil de refatoração/grande ({nf} arquivos)")
    if _is_true(row.get("same_subject")):
        flags.append("PRED e GT têm o mesmo título normalizado (cherry-pick/backport)")

    strat = [
        "usou ~git blame~" if _is_true(row.get("used_git_blame")) else "não usou ~git blame~",
        "~history_before_blame=True~" if _is_true(row.get("history_before_blame")) else "~history_before_blame=False~",
        f"{int(row.get('num_turns') or 0)} turnos / {int(row.get('num_tool_calls') or 0)} tool calls",
    ]
    bullets.append(f"*Trajetória:* {', '.join(strat)}.")
    if flags:
        bullets.append(f"*Sinais Git:* {'; '.join(flags)}.")
    return bullets


def _escape_org_quote(text: str) -> str:
    out = []
    for line in str(text or "").splitlines():
        if line.lstrip().startswith("*") or line.lstrip().startswith("#+"):
            out.append("," + line)
        else:
            out.append(line)
    return "\n".join(out).strip()


def export_error_report_org(
    records: Iterable[Mapping[str, Any]],
    repository_root: str | Path,
    output_path: str | Path,
    *,
    run_id: str | None = None,
) -> Path:
    """Export a complete Org-mode report with ASCII Git graphs and reasoning for every wrong commit."""
    rec_list = list(records)
    repo_root = Path(repository_root)
    err_df = build_error_analysis_dataframe(rec_list, repo_root)
    rec_map = {(r["source_dataset"], r["cve_id"]): r for r in rec_list}

    resolved_run_id = run_id or (rec_list[0].get("run_id") if rec_list else "unknown")
    model_name = rec_list[0].get("model") if rec_list else "unknown"
    prompt_ver = rec_list[0].get("prompt_version") if rec_list else "unknown"
    n_non_exact_cves = len(err_df.drop_duplicates(["source_dataset", "cve_id"])) if not err_df.empty else 0

    org: list[str] = [
        f"#+TITLE: Análise Qualitativa de Todos os Commits Errados — {resolved_run_id}",
        f"#+DATE: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "#+OPTIONS: toc:3 num:nil ^:nil",
        "#+STARTUP: overview",
        "",
        f"Relatório completo e reprodutível de todos os *{len(err_df)} commits falso-positivos* "
        f"(em *{n_non_exact_cves} CVEs não-exatos*) da execução ~{resolved_run_id}~ "
        f"(~{model_name}~ / ~{prompt_ver}~), apresentando para cada commit errado:",
        "1. A /distância até o commit real (GT)/ representada como um /grafo DAG Git/ (datas, SHAs, títulos, nº de commits e diferença em dias).",
        "2. O /diagnóstico estrutural/ (modo de falha, trajetória Git e sinais topológicos).",
        "3. A /razão da escolha/ apresentada pelo agente (~reasoning~ verbatim ou reconstruída via comandos executados).",
        "",
        "* Resumo Quantitativo dos Erros",
        "",
    ]

    summary = summarize_error_modes(err_df)
    ds_cols = [c for c in summary.columns if c not in {"total", "pct_of_fps"}]
    header = "| Modo de Falha | " + " | ".join(ds_cols) + " | Total | % dos FPs |"
    sep = "|---" + "+---:" * (len(ds_cols) + 2) + "|"
    org.append(header)
    org.append(sep)
    for mode_name, srow in summary.iterrows():
        if mode_name == "total":
            org.append(sep)
        vals = " | ".join(str(int(srow[c])) for c in ds_cols)
        org.append(f"| {mode_name} | {vals} | {int(srow['total'])} | {srow['pct_of_fps']:.1f}% |")
    org.append("")

    mode_order = [m for m in summary.index if m != "total"]

    for dataset in ds_cols:
        ds_df = err_df[err_df["source_dataset"] == dataset].copy()
        n_cves = ds_df["cve_id"].nunique()
        org.append(f"* Dataset: {dataset} ({len(ds_df)} commits errados em {n_cves} CVEs)")
        org.append("")

        for mode in mode_order:
            m_df = ds_df[ds_df["error_mode"] == mode].copy()
            if m_df.empty:
                continue
            m_df = m_df.sort_values(
                by=["commits_between", "cve_id"],
                ascending=[True, True],
                na_position="last",
            )
            org.append(f"** Modo: {mode} ({len(m_df)} commits)")
            org.append("")

            cve_counts = m_df["cve_id"].value_counts().to_dict()
            cve_seen: dict[str, int] = {}

            for _, row in m_df.iterrows():
                cve = str(row["cve_id"])
                proj = str(row["project_name"])
                pred_short = str(row["predicted_sha"] or "")[:10]
                gt_short = str(row["ground_truth_sha"] or "VAZIO")[:10]
                cve_seen[cve] = cve_seen.get(cve, 0) + 1
                suffix = f" [FP {cve_seen[cve]}/{cve_counts[cve]}]" if cve_counts[cve] > 1 else ""

                if pd.notna(row["commits_between"]) and pd.notna(row["days_diff"]):
                    dist_tag = f"{int(row['commits_between'])} commits, {float(row['days_diff']):+.0f}d"
                else:
                    dist_tag = str(row["git_relation"])

                org.append(f"*** {cve} ({proj}){suffix} — pred={pred_short} vs gt={gt_short} ({dist_tag})")
                org.append(":PROPERTIES:")
                org.append(f":CVE: {cve}")
                org.append(f":DATASET: {dataset}")
                org.append(f":PROJECT: {proj}")
                org.append(f":OUTCOME: {row['entry_outcome']}")
                org.append(f":ERROR_MODE: {mode}")
                org.append(f":GIT_RELATION: {row['git_relation']}")
                org.append(f":PRED_SHA: {row['predicted_sha']}")
                org.append(f":GT_SHA: {row['ground_truth_sha'] or 'NONE'}")
                org.append(f":FIX_SHA: {row['fixing_sha'] or 'NONE'}")
                org.append(f":COMMITS_BETWEEN: {int(row['commits_between']) if pd.notna(row['commits_between']) else 'N/A'}")
                org.append(f":FIRST_PARENT_DIST: {int(row['first_parent_distance']) if pd.notna(row['first_parent_distance']) else 'N/A'}")
                org.append(f":DAYS_DIFF: {row['days_diff'] if pd.notna(row['days_diff']) else 'N/A'}")
                org.append(f":GT_IN_COMMANDS: {_is_true(row.get('gt_mentioned_in_commands'))}")
                org.append(f":USED_BLAME: {_is_true(row.get('used_git_blame'))}")
                org.append(":END:")
                org.append("")

                raw_rec = rec_map.get((dataset, cve), {})
                repo_path = resolve_bare_clone_path(
                    raw_rec.get("repository_url"),
                    repo_root,
                    source_dataset=dataset,
                    cve_id=cve,
                )

                org.append("**** Distância no Grafo Git")
                org.append("#+BEGIN_EXAMPLE")
                org.append(build_ascii_graph(row, repo_path))
                org.append("#+END_EXAMPLE")
                org.append("")

                org.append("**** Diagnóstico & Razão da Escolha")
                for b in _build_diagnostic_bullets(row):
                    org.append(f"- {b}")
                org.append("")

                reasoning = str(row.get("reasoning") or "").strip()
                if not reasoning or reasoning.lower() == "placeholder":
                    tcs = raw_rec.get("tool_calls") or []
                    cmds = [
                        (tc.get("tool_input") or {}).get("command", "")
                        for tc in tcs
                        if (tc.get("tool_input") or {}).get("command")
                    ]
                    org.append("#+BEGIN_QUOTE")
                    org.append(
                        f"(O agente retornou reasoning=\"{reasoning or 'vazio'}\". "
                        f"Com base nos comandos executados: {' || '.join(cmds[:3])})"
                    )
                    org.append("#+END_QUOTE")
                else:
                    org.append("#+BEGIN_QUOTE")
                    org.append(_escape_org_quote(reasoning))
                    org.append("#+END_QUOTE")
                org.append("")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(org) + "\n", encoding="utf-8")
    return out_file
