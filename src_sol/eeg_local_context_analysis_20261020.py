#!/usr/bin/env python3
"""Describe epoch-wise local/final correctness in frozen SHHS val/C4 models."""
from __future__ import annotations

import argparse
from datetime import datetime
import html
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eeg_n2n3_diagnosis_20261020 import CLASSES, ROOT, digest, dump, labels_from_xml, softmax
from eeg_train import score_epoch_outputs

GROUPS = ["both_correct", "local_wrong_final_right", "local_right_final_wrong", "both_wrong"]
GROUP_NAMES = ["两头都对", "局部错、最终对", "局部对、最终错", "两头都错"]
ARM_NAMES = {"constant": "固定尺度", "perrecording": "逐记录归一化"}


def paired_group(y, local, final):
    return np.select([(local == y) & (final == y), (local != y) & (final == y),
                      (local == y) & (final != y)], GROUPS[:3], default=GROUPS[3])


def fourway(df):
    n = len(df)
    counts = {g: int((df.group == g).sum()) for g in GROUPS}
    local_correct = counts[GROUPS[0]] + counts[GROUPS[2]]
    final_correct = counts[GROUPS[0]] + counts[GROUPS[1]]
    return {"epochs": n, **counts, "local_correct": local_correct, "final_correct": final_correct,
            "local_accuracy": local_correct / n if n else None,
            "final_accuracy": final_correct / n if n else None,
            "net_correct_epochs": final_correct - local_correct,
            "same_wrong_label": int(((df.group == "both_wrong") & (df.local_pred == df.final_pred)).sum()),
            "different_wrong_label": int(((df.group == "both_wrong") & (df.local_pred != df.final_pred)).sum())}


def load_arm(out, arm, official, index, previous_metrics):
    member = out / "members" / arm
    meta = json.loads((member / "provenance.json").read_text())
    if meta["split"] != "val" or not meta.get("completed_at"):
        raise ValueError(f"Incomplete or unexpected source: {member}")
    if digest(member / "epoch_outputs.npz") != meta["epoch_outputs_sha256"]:
        raise ValueError("Export content hash changed")
    with np.load(member / "epoch_outputs.npz") as z:
        arrays = {k: z[k].copy() for k in z.files}
    stems = np.array([Path(v).stem for v in meta["record_paths"]])
    if set(stems) != set(official):
        raise ValueError("Export does not cover exactly the 100 validation records")
    record = stems[arrays["record_ids"]]
    mask = np.zeros(len(record), dtype=bool)
    for name in stems:
        idx = np.flatnonzero(record == name)
        mask[idx] = np.isin(arrays["epoch_indices"][idx], official[name])
        if mask[idx].sum() != len(official[name]):
            raise ValueError(f"Missing official epochs: {name}")
    arrays = {k: v[mask] for k, v in arrays.items()}
    record = record[mask]
    y = arrays["labels"]
    local, final = arrays["local_logits"].argmax(1), arrays["final_logits"].argmax(1)
    df = pd.DataFrame({"arm": arm, "record": record, "npz_epoch_index": arrays["epoch_indices"],
                       "true": y, "local_pred": local, "final_pred": final,
                       "group": paired_group(y, local, final)})
    if df.duplicated(["record", "npz_epoch_index"]).any():
        raise ValueError("Duplicate epoch identities")
    df["local_correct"] = local == y
    df["final_correct"] = final == y
    for name, values in (("local", arrays["local_logits"]), ("final", arrays["final_logits"])):
        probabilities = softmax(values)
        for i, stage in enumerate(CLASSES):
            df[f"{name}_p_{stage}"] = probabilities[:, i]
        df[f"{name}_confidence"] = probabilities.max(1)
        df[f"{name}_true_probability"] = probabilities[np.arange(len(y)), y]
    for name in ("true", "local_pred", "final_pred"):
        df[f"{name}_label"] = df[name].map(dict(enumerate(CLASSES)))
    timeline = []
    xml_hashes = {}
    for name, group in df.groupby("record", sort=False):
        xml = Path(index.loc[name, "label_path"])
        labels, codes = labels_from_xml(xml)
        xml_hashes[name] = digest(xml)
        keep = np.flatnonzero(labels >= 0)
        raw_idx = keep[group.npz_epoch_index.to_numpy()]
        if not np.array_equal(labels[raw_idx], group.true):
            raise ValueError(f"Raw timeline label mismatch: {name}")
        degree = np.zeros(len(group), dtype=int)
        transition = np.zeros(len(group), dtype=bool)
        n2n3 = np.zeros(len(group), dtype=bool)
        edge = np.flatnonzero(np.diff(raw_idx) == 1)
        truth = group.true.to_numpy()
        changes = truth[edge] != truth[edge + 1]
        swaps = ((truth[edge] == 2) & (truth[edge + 1] == 3)) | ((truth[edge] == 3) & (truth[edge + 1] == 2))
        degree[edge] += 1
        degree[edge + 1] += 1
        transition[edge[changes]] = True
        transition[edge[changes] + 1] = True
        n2n3[edge[swaps]] = True
        n2n3[edge[swaps] + 1] = True
        for j, e in enumerate(raw_idx):
            context = labels[max(0, e - 2):e + 3]
            timeline.append({"record": name, "npz_epoch_index": int(group.npz_epoch_index.iloc[j]),
                "raw_epoch_index": int(e), "raw_epoch_number_1based": int(e + 1), "start_seconds": int(e * 30),
                "raw_rk_label": int(codes[e]), "adjacent_scored_neighbours": int(degree[j]),
                "transition_group": "transition" if transition[j] else "stable" if degree[j] else "isolated",
                "adjacent_N2N3_change": bool(n2n3[j]),
                "label_context_5epochs": "/".join(CLASSES[v] if v >= 0 else "unknown" for v in context)})
    df = df.merge(pd.DataFrame(timeline), on=["record", "npz_epoch_index"], validate="one_to_one", sort=False)
    with np.load(Path(meta["archived_evaluation"]) / "epoch_outputs.npz") as z:
        archive_logits = z["logits"][mask]
        archive_pred = archive_logits.argmax(1)
    df["archived_final_pred"] = archive_pred
    df["backend_final_prediction_changed"] = archive_pred != final
    for feature in ("rms_raw_uv", "rms_model_uv", "slow_ptp_p90_uv", "slow_ge75_fraction", "scale_ratio", "raw_saturation_fraction"):
        # The previous analysis only measured N2/N3. Missing values for other
        # true stages mean unmeasured, never a fabricated zero or dropped epoch.
        lookup = previous_metrics.set_index(["record", "npz_epoch_index"])[feature]
        df[feature] = lookup.reindex(pd.MultiIndex.from_frame(df[["record", "npz_epoch_index"]])).to_numpy()
    df.to_csv(member / "epoch_decisions.csv", index=False)
    measured = {name: score_epoch_outputs(arrays[f"{name}_logits"], y, 5) for name in ("local", "final")}
    result = {"overall": fourway(df), "metrics": measured, "export_provenance": meta,
              "export_epochs_excluded_by_official_rule": int((~mask).sum()),
              "per_class": {c: fourway(df[df.true == k]) for k, c in enumerate(CLASSES)},
              "transition_strata": {s: fourway(df[df.transition_group == s]) for s in ("transition", "stable", "isolated")}}
    archived_df = df.copy()
    archived_df["final_pred"] = archive_pred
    archived_df["group"] = paired_group(y, local, archive_pred)
    result["archived_final_sensitivity"] = fourway(archived_df)
    result["N2N3_directions"] = {}
    for true, wrong in ((2, 3), (3, 2)):
        selected = y == true
        result["N2N3_directions"][f"N{true}_to_N{wrong}"] = {
            "local_errors": int((selected & (local == wrong)).sum()),
            "final_errors": int((selected & (final == wrong)).sum()),
            "corrected_to_true": int((selected & (local == wrong) & (final == true)).sum()),
            "introduced_from_correct": int((selected & (local == true) & (final == wrong)).sum()),
            "persistent": int((selected & (local == wrong) & (final == wrong)).sum()),
            "changed_to_other_error": int((selected & (local == wrong) & ~np.isin(final, [true, wrong])).sum()),
            "changed_from_other_error": int((selected & ~np.isin(local, [true, wrong]) & (final == wrong)).sum())}
    result["group_features_N2N3"] = {}
    for true in (2, 3):
        for key, group in df[df.true == true].groupby("group"):
            result["group_features_N2N3"][f"N{true}/{key}"] = {"epochs": len(group),
                "adjacent_N2N3_fraction": float(group.adjacent_N2N3_change.mean()),
                "median_input_rms_uv": float(group.rms_model_uv.median()),
                "median_slow_ptp_p90_uv": float(group.slow_ptp_p90_uv.median()),
                "median_slow_ge75_fraction": float(group.slow_ge75_fraction.median())}
    strata = df.groupby(["true_label", "transition_group", "group"], sort=False).size().rename("epochs").reset_index()
    strata.to_csv(member / "class_transition_groups.csv", index=False)
    triads = df.groupby(["true_label", "local_pred_label", "final_pred_label"], sort=False).size().rename("epochs").reset_index()
    triads.sort_values("epochs", ascending=False).to_csv(member / "label_prediction_triplets.csv", index=False)
    df[df.backend_final_prediction_changed].to_csv(member / "backend_discrepancies.csv", index=False)
    return df, result, xml_hashes


def markdown_table(frame):
    rows = frame.astype(str).values.tolist()
    return "\n".join(["| " + " | ".join(frame.columns) + " |", "|" + "|".join(["---"] * len(frame.columns)) + "|",
                       *["| " + " | ".join(row) + " |" for row in rows]])


def write_report(out, arms, frames, cases):
    overall_rows, class_rows, strata_rows = [], [], []
    for arm, result in arms.items():
        a = result["overall"]
        overall_rows.append([ARM_NAMES[arm], a["epochs"], *[a[k] for k in GROUPS],
            f"{100*a['local_accuracy']:.3f}", f"{100*a['final_accuracy']:.3f}", a["net_correct_epochs"]])
        for c, values in result["per_class"].items():
            class_rows.append([ARM_NAMES[arm], c, values["epochs"], *[values[k] for k in GROUPS],
                              f"{100*values['local_accuracy']:.2f}", f"{100*values['final_accuracy']:.2f}"])
        for name, values in result["transition_strata"].items():
            if values["epochs"]:
                strata_rows.append([ARM_NAMES[arm], name, values["epochs"], *[values[k] for k in GROUPS],
                                    f"{100*values['local_accuracy']:.2f}", f"{100*values['final_accuracy']:.2f}"])
    overall_df = pd.DataFrame(overall_rows, columns=["归一化", "Epoch", *GROUP_NAMES, "局部Acc%", "最终Acc%", "净增正确"])
    classes_df = pd.DataFrame(class_rows, columns=["归一化", "真值", "Epoch", *GROUP_NAMES, "局部召回%", "最终召回%"])
    strata_df = pd.DataFrame(strata_rows, columns=["归一化", "分层", "Epoch", *GROUP_NAMES, "局部Acc%", "最终Acc%"])
    overall_df.to_csv(out / "overall.csv", index=False)
    classes_df.to_csv(out / "per_class.csv", index=False)
    strata_df.to_csv(out / "transition_strata.csv", index=False)
    parts = ["# 论文模型local_classifier与最终分类头：Epoch配对诊断", "2026-10-20 · SHHS官方val100条 · C4-A1 · seed42 · 同checkpoint双头CPU/FP32。",
        "[打开可筛选的全部Epoch报告](report.html) · [固定尺度完整清单](members/constant/epoch_decisions.csv) · "
        "[逐记录完整清单](members/perrecording/epoch_decisions.csv) · [原20案例补充](previous20_head_predictions.csv)",
        "## 总体结果", markdown_table(overall_df), "![各阶段召回率对比](per_class_recall.png)",
        "“局部错、最终对”与“局部对、最终错”均严格按真值划分；双错包含同错误标签和换成另一错误标签。"
        "完整清单保留全部官方评分Epoch，包括所有双对/双错，不只输出有利案例。", "## 各睡眠阶段", markdown_table(classes_df),
        "## 转换邻接与稳定区间", markdown_table(strata_df),
        "转换=至少一个同记录、同官方评分范围、原始EDF索引相差1且真值不同的邻Epoch；稳定=有邻居且无真值变化；"
        "孤立=没有上述邻居，单列而非当稳定。此处为描述统计，不作记录间独立性或显著性推断。",
        "## N2/N3定向错误迁移"]
    for arm, result in arms.items():
        rows = [[direction, *values.values()] for direction, values in result["N2N3_directions"].items()]
        parts.extend([f"### {ARM_NAMES[arm]}", markdown_table(pd.DataFrame(rows, columns=["方向", "局部错误", "最终错误", "修正为真值", "原对变错", "持续", "转其他错", "其他错迁入"]))])
        a = result["overall"]
        parts.append(f"双错中同错标签{a['same_wrong_label']:,}个、不同错标签{a['different_wrong_label']:,}个。"
                     f"macro-F1：局部{100*result['metrics']['local']['macro_f1']:.3f}%→最终{100*result['metrics']['final']['macro_f1']:.3f}%。")
    main = arms["constant"]
    n2 = main["N2N3_directions"]["N2_to_N3"]
    n3 = main["N2N3_directions"]["N3_to_N2"]
    transition = main["transition_strata"]["transition"]
    stable = main["transition_strata"]["stable"]
    triads = frames["constant"].groupby(["true", "local_pred", "final_pred"]).size()
    parts.extend(["## 主要发现与具体Epoch线索（固定尺度为主）",
        f"1. 最终头总体增益明确，但不是无代价：修正{main['overall'][GROUPS[1]]:,}个、引入{main['overall'][GROUPS[2]]:,}个错误，"
        f"净增{main['overall']['net_correct_epochs']:,}个正确。N1召回"
        f"{100*main['per_class']['N1']['local_accuracy']:.2f}%→{100*main['per_class']['N1']['final_accuracy']:.2f}%，幅度最大；"
        f"局部将N1判REM、最终修正为N1有{int(triads.get((1,4,1),0)):,}个。"
        f"N2修正中REM→N2有{int(triads.get((2,4,2),0)):,}个，占全部N2修正"
        f"{100*triads.get((2,4,2),0)/main['per_class']['N2'][GROUPS[1]]:.1f}%。最终头的作用远不止N2/N3边界。",
        f"2. 固定尺度N2→N3总数几乎未变（{n2['local_errors']:,}→{n2['final_errors']:,}），"
        f"但内部有{n2['corrected_to_true']}个修正与{n2['introduced_from_correct']}个新增；不能用净变化小推断它没有改动这些Epoch。"
        f"N3→N2为{n3['local_errors']:,}→{n3['final_errors']:,}，修正{n3['corrected_to_true']}个、"
        f"新增{n3['introduced_from_correct']}个，另有其他类别错误迁移，已在上表完整列出。",
        f"3. 最终N2→N3中{100*n2['persistent']/n2['final_errors']:.1f}%已是局部头的同方向错误；"
        f"最终N3→N2中该比例为{100*n3['persistent']/n3['final_errors']:.1f}%。"
        "因此，把现有N2/N3残余错误整体归咎于BiGRU过平滑，证据不足；大量问题在局部读出已经存在。"
        "这同样不能证明Epoch编码器缺信息，因为辅助线性头可能未充分利用表示。",
        f"4. 新增错误富集在转换邻接：转换Epoch占全部{100*transition['epochs']/main['overall']['epochs']:.1f}%，"
        f"却占局部对而最终错的{100*transition[GROUPS[2]]/main['overall'][GROUPS[2]]:.1f}%。"
        f"在局部已经分对的Epoch内，转错率为转换组"
        f"{100*transition[GROUPS[2]]/transition['local_correct']:.2f}%、稳定组"
        f"{100*stable[GROUPS[2]]/stable['local_correct']:.2f}%。"
        "这是优先人工复核的分层线索；标签歧义、头容量、残差与监督差异仍是替代解释。",
        "5. 原20例提供直接追踪：S08两种归一化均为真N2，local=N2而final=N3；"
        "S18固定尺度真N3，两头都判N2，最终置信度更高；S03固定尺度为local=N3→final=N2的有效修正，"
        "但逐记录模型同一Epoch却为local=N2→final=N3。完整概率及原始30秒图在下方。",
        "后续诊断应分别看“局部已错且最终未纠正”和“局部正确却被最终改变”两类；"
        "前者需确认局部证据/辅助读出的局限，后者优先核查转换附近上下文。当前结果不足以直接确定新模块。",
        "## N2/N3各对错组的幅值与邻接特征（全组描述）"])
    features = []
    for arm, result in arms.items():
        for name, f in result["group_features_N2N3"].items():
            features.append([ARM_NAMES[arm], name, f["epochs"], f"{f['median_input_rms_uv']:.2f}",
                f"{f['median_slow_ptp_p90_uv']:.2f}", f"{100*f['median_slow_ge75_fraction']:.2f}", f"{100*f['adjacent_N2N3_fraction']:.2f}"])
    parts.append(markdown_table(pd.DataFrame(features, columns=["归一化", "真值/对错组", "Epoch", "输入RMS µV", "慢波P90 µV", "≥75代理覆盖%", "N2/N3邻接%"])))
    parts.extend(["慢波指标复用上一轮测量；仅N2/N3已有测量，其余真值阶段CSV留空表示未测，不填0。"
                  "自动慢波代理不等于临床人工评分。", "## 原20例：分别是哪一头分对/分错",
                  "这些案例是此前按归一化错误选出的20例，并非按双头结果重新选样。每例保留原波形入口。"])
    case_rows = []
    for row in cases.itertuples():
        case_rows.append([f"[{row.sample_id}](../n2n3_diagnosis_val_20261020/figures/{row.sample_id}.png)", ARM_NAMES[row.arm],
            row.record, row.raw_epoch_number_1based, row.true_label, row.local_pred_label, row.final_pred_label,
            GROUP_NAMES[GROUPS.index(row.group)], f"{row.local_confidence:.3f}/{row.final_confidence:.3f}"])
    parts.append(markdown_table(pd.DataFrame(case_rows, columns=["案例", "归一化", "记录", "原始Epoch#", "真值", "局部", "最终", "对错组", "置信度局部/最终"])))
    parts.extend(["## 数值后端核对与边界",
        "两头主比较来自同一次CPU/FP32前向、同窗口平均；当前源码和checkpoint与历史CUDA归档哈希匹配。"
        "CPU与CUDA不是逐位相同的浮点实现，以下差异完整保留，未改写历史归档。"])
    for arm, result in arms.items():
        p = result["export_provenance"]["archive_parity"]
        sensitivity = result["archived_final_sensitivity"]
        parts.append(f"- {ARM_NAMES[arm]}：全导出argmax不同{p['argmax_mismatch_epochs']}个；"
            f"最大logit绝对差{p['max_abs_logit_difference']:.6g}；官方范围内不同{int(frames[arm].backend_final_prediction_changed.sum())}个。"
            f"用历史最终预测替代本次CPU最终预测，四组计数为{[sensitivity[g] for g in GROUPS]}；"
            f"[差异Epoch完整表](members/{arm}/backend_discrepancies.csv)。")
    parts.extend(["局部头为96→5的辅助监督头（权重0.2），最终头读出192维的BiGRU+局部投影残差+LayerNorm。"
        "两头共享编码器，但容量、损失强度不同，checkpoint按最终val macro-F1选取。"
        "因此这能定位局部证据与最终决策的分歧，不能单独量化BiGRU因果贡献或把局部头当充分训练的单Epoch基线。",
        "当前只分析一个seed；val兼作早停并用于多次开发，跨记录幅值/标签分布可能混杂。"
        "两头softmax均未校准。没有训练新模型、没有根据测试结果选模型，也没有更改论文数值。",
        "## 重现", "```bash\ncd <repository root>\n"
        "OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES='' \\\n"
        "python -B src_sol/eeg_local_context_analysis_20261020.py\n```",
        "完整导出命令见成员provenance.json与[诊断范围文档](../../../docs/experiments/local_context_val_20261020.md)。"
        "全部源哈希和XML时间轴哈希在summary.json；分析脚本快照在analysis_source.py。"])
    (out / "report.md").write_text("\n\n".join(parts) + "\n")
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (arm, result) in zip(axes, arms.items()):
        x = np.arange(5)
        for offset, head, label in ((-.18, "local", "local_classifier"), (.18, "final", "最终分类头")):
            ax.bar(x + offset, [100*result["metrics"][head]["per_class"][c]["recall"] for c in CLASSES], .36, label=label)
        ax.set(xticks=x, xticklabels=CLASSES, title=ARM_NAMES[arm], ylabel="各真值阶段召回率 %", ylim=(0, 100))
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "per_class_recall.png", dpi=140)
    plt.close(fig)
    return overall_df, classes_df, strata_df


def write_html(out, frames, overall, classes, strata):
    records = sorted(set(frames["constant"].record))
    record_ids = dict(zip(records, range(len(records))))
    browser_rows = []
    for arm_id, (arm, df) in enumerate(frames.items()):
        for r in df.itertuples():
            browser_rows.append([arm_id, record_ids[r.record], r.npz_epoch_index, r.raw_epoch_number_1based, r.start_seconds,
                r.true, r.local_pred, r.final_pred, round(r.local_confidence, 6), round(r.final_confidence, 6),
                round(r.local_true_probability, 6), round(r.final_true_probability, 6), GROUPS.index(r.group), r.transition_group])
    from markdown_it import MarkdownIt
    narrative = MarkdownIt("commonmark").enable("table").render((out / "report.md").read_text())
    import base64
    chart = base64.b64encode((out / "per_class_recall.png").read_bytes()).decode()
    narrative = narrative.replace('src="per_class_recall.png"', f'src="data:image/png;base64,{chart}"')
    document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>局部与最终分类头：Epoch诊断</title>
<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1450px;margin:28px auto;padding:0 20px;color:#182331}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #d5dce1;padding:5px 8px;white-space:nowrap}th{background:#f2f5f7}select,input,button{font:inherit;padding:5px;margin:4px}#browser{border:1px solid #d5dce1;padding:16px;background:#fafbfc}section{overflow:auto}a{color:#146593}</style>
<h1>local_classifier 与最终分类头：逐Epoch对照</h1><p>SHHS官方验证集 · C4-A1 · seed42 · CPU/FP32 · 每臂100,330 Epoch</p>
<p>先按组筛选需要人工复核的Epoch；全量预测和五类概率可下载CSV。页面概率显示到六位小数，原始FP32 logits保留在成员NPZ。</p>
<div id="browser"><label>归一化<select id="arm"><option value="">全部</option><option value="0">固定尺度</option><option value="1">逐记录</option></select></label>
<label>对错组<select id="group"><option value="">全部</option><option value="0">两头都对</option><option value="1">局部错、最终对</option><option value="2">局部对、最终错</option><option value="3">两头都错</option></select></label>
<label>真值<select id="stage"><option value="">全部</option><option value="0">Wake</option><option value="1">N1</option><option value="2">N2</option><option value="3">N3</option><option value="4">REM</option></select></label>
<label>位置<select id="position"><option value="">全部</option><option>transition</option><option>stable</option><option>isolated</option></select></label>
<label>记录<input id="record" placeholder="例如 205035"></label><label>每页<select id="size"><option>50</option><option>100</option><option>200</option></select></label>
<p id="status" aria-live="polite"></p><button id="prev">上一页</button><button id="next">下一页</button><section><table><thead><tr><th>归一化</th><th>记录</th><th>NPZ索引0基</th><th>原始Epoch#1基</th><th>起点秒</th><th>真值</th><th>局部</th><th>最终</th><th>局部P预测</th><th>最终P预测</th><th>局部P真值</th><th>最终P真值</th><th>对错组</th><th>位置</th></tr></thead><tbody id="body"></tbody></table></section></div>
<h2>完整分析与原20案例</h2>__NARRATIVE__
<script>const rows=__ROWS__,records=__RECORDS__,stages=__STAGES__,groups=__GROUPS__,arms=['固定尺度','逐记录'];
const controls=['arm','group','stage','position','record','size'].map(id=>document.getElementById(id));let selected=rows,page=0;
function render(){const size=Number(controls[5].value),pages=Math.ceil(selected.length/size);if(page>=pages)page=Math.max(0,pages-1);
document.getElementById('status').textContent=`匹配 ${selected.length.toLocaleString()} / ${rows.length.toLocaleString()} Epoch；第 ${page+1} / ${pages||1} 页。分页仅影响显示，全部匹配项均可翻页查看。`;
document.getElementById('prev').disabled=page===0;document.getElementById('next').disabled=(page+1)*size>=selected.length;
document.getElementById('body').innerHTML=selected.slice(page*size,(page+1)*size).map(r=>'<tr>'+[arms[r[0]],records[r[1]],r[2],r[3],r[4],stages[r[5]],stages[r[6]],stages[r[7]],r[8].toFixed(6),r[9].toFixed(6),r[10].toFixed(6),r[11].toFixed(6),groups[r[12]],r[13]].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');}
function filter(){const [a,g,s,p,r]=controls.map(e=>e.value);selected=rows.filter(x=>(a===''||x[0]===Number(a))&&(g===''||x[12]===Number(g))&&(s===''||x[5]===Number(s))&&(p===''||x[13]===p)&&(r===''||records[x[1]].includes(r.trim())));page=0;render();}
controls.forEach(e=>e.addEventListener('input',filter));document.getElementById('prev').onclick=()=>{page--;render()};document.getElementById('next').onclick=()=>{page++;render()};render();</script></html>"""
    document = document.replace("__NARRATIVE__", narrative).replace("__ROWS__", json.dumps(browser_rows, separators=(",", ":")))
    document = document.replace("__RECORDS__", json.dumps(records)).replace("__STAGES__", json.dumps(CLASSES)).replace("__GROUPS__", json.dumps(GROUP_NAMES, ensure_ascii=False))
    (out / "report.html").write_text(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/analysis/local_context_val_20261020")
    out = parser.parse_args().output_dir.resolve()
    previous = ROOT / "runs/analysis/n2n3_diagnosis_val_20261020"
    previous_metrics = pd.read_csv(previous / "epoch_metrics.csv")
    prior_cases = pd.read_csv(previous / "selected_epochs.csv")
    index = pd.read_csv(ROOT / "data/EEG_shhs_c4/index.csv").set_index("record_id")
    split = pd.read_csv(ROOT / "data/meta_data_shhs_official5463/split.csv")
    val_stems = {Path(p).stem for p in split.loc[split.split == "val", "split_path"]}
    with np.load(ROOT / "data/meta_data_shhs_official5463/official_epochs.npz") as z:
        official = {s: z[s].copy() for s in val_stems}
    frames, arms, xml_hashes = {}, {}, {}
    for arm in ARM_NAMES:
        frames[arm], arms[arm], xml_hashes = load_arm(out, arm, official, index, previous_metrics)
    keys = ["record", "npz_epoch_index", "true", "raw_epoch_index"]
    pd.testing.assert_frame_equal(frames["constant"][keys], frames["perrecording"][keys])
    cases = pd.concat([prior_cases[["sample_id", "record", "npz_epoch_index"]].merge(df, on=["record", "npz_epoch_index"], validate="one_to_one")
                       for df in frames.values()], ignore_index=True)
    if len(cases) != 40:
        raise ValueError("Not all previous20 cases are represented in both arms")
    cases.to_csv(out / "previous20_head_predictions.csv", index=False)
    overall, classes, strata = write_report(out, arms, frames, cases)
    write_html(out, frames, overall, classes, strata)
    summary = {"created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "command": [sys.executable, *sys.argv],
               "analysis_script_sha256": digest(Path(__file__)), "split": "val", "seed": 42, "lead": "C4-A1",
               "test_predictions_read": False, "training_started": False, "arms": arms, "xml_sha256": xml_hashes,
               "previous_metrics_sha256": digest(previous / "epoch_metrics.csv"), "previous_cases_sha256": digest(previous / "selected_epochs.csv"),
               "definitions": {"groups": dict(zip(GROUPS, GROUP_NAMES)), "primary_backend": "both heads, same CPU FP32 forward",
                               "probabilities": "softmax of mean window logits; uncalibrated", "missing_signal_metrics": "unmeasured for true classes outside N2/N3"}}
    dump(out / "summary.json", summary)
    shutil.copyfile(__file__, out / "analysis_source.py")
    excluded = {"artifact_manifest.json", "verification.json"}
    dump(out / "artifact_manifest.json", {str(p.relative_to(out)): digest(p) for p in out.rglob("*")
                                         if p.is_file() and p.name not in excluded and p.suffix != ".log"})
    print(overall.to_string(index=False), flush=True)
    print(classes.to_string(index=False), flush=True)
    print(strata.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
