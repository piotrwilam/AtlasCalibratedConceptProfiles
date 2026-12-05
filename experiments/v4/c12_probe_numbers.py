r"""C12 (Paper 1 v4): the probe numbers of Appendix C.5, on one layer convention.

Audit items 16, 17 and 32 (notes section 14). Read-only: every number is read from the
existing `validation/paper1/PROBE.json` and `PROBE_TWO_ROLE.json`; nothing is refitted.

Layer convention (primary): the VERDICT layer -- the probe key `<space>|verdict|L<n>`, one
layer per construct (the construct's own verdict layer; PROBE_MARGINS.json uses the same).
For comparison: `pooled` = the verdict-layer and peak-norm-layer probes taken together
(two values per construct), which is what the untrained "0.653" was computed on.

For the two-role probe each pair has two verdict layers (one per construct). Primary: the
first-named construct's verdict layer (For's L22; If's L21); for comparison, both layers.

    .venv/bin/python -m experiments.v4.c12_probe_numbers
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
from profilebattery.paths import data_root

V = data_root() / "validation"
SRC = V / "paper1"
OUT = V / "paper1_v4/c12"
REFS = ("untrained", "pretrain_iter_0001000", "pretrain_iter_0020000", "pretrain_iter_0484865")
TRAINED = REFS[1:]
TOKENS = {"untrained": "0 B", "pretrain_iter_0001000": "4.19 B",
          "pretrain_iter_0020000": "83.9 B", "pretrain_iter_0484865": "2,034 B (end)"}


def summary(rows, ref, space, conv, subset=None):
    acc, auc, ctl = [], [], []
    for v in rows.values():
        if v["reference"] != ref or (subset and v["construct"] not in subset):
            continue
        for pk, p in v["probes"].items():
            s, kind, _ = pk.split("|")
            if s != space or (conv != "pooled" and kind != conv):
                continue
            acc.append(p["accuracy"])
            auc.append(p["auc"])
            ctl.append(p["control_accuracy"])
    if not acc:
        return None
    acc, auc = np.asarray(acc), np.asarray(auc)
    return {"n_probes": int(acc.size), "median_accuracy": float(np.median(acc)),
            "median_auc": float(np.median(auc)), "min_accuracy": float(acc.min()),
            "max_accuracy": float(acc.max()), "min_auc": float(auc.min()),
            "n_accuracy_ge_0.99": int((acc >= 0.99).sum()),
            "n_auc_ge_0.99": int((auc >= 0.99).sum()),
            "median_control_accuracy": float(np.median(ctl))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    P = json.loads((SRC / "PROBE.json").read_text())
    rows = P["rows"]
    H = set(P["hidden_unit_population"]["constructs"])
    tab = {}
    for ref in REFS:
        for space in ("resid_2240", "hidden_6144"):
            for conv in ("verdict", "peak_norm", "pooled"):
                tab[f"{ref}|{space}|{conv}"] = summary(rows, ref, space, conv)
            tab[f"{ref}|{space}|pooled|31"] = summary(rows, ref, space, "pooled", H)
            tab[f"{ref}|{space}|verdict|31"] = summary(rows, ref, space, "verdict", H)

    def g(ref, space, conv, key):
        return tab[f"{ref}|{space}|{conv}"][key]

    # two-role probe
    T = json.loads((SRC / "PROBE_TWO_ROLE.json").read_text())["rows"]
    two = {}
    for ref in REFS:
        for space in ("resid_2240", "hidden_6144"):
            first, both = [], []
            for k, v in T.items():
                if not k.startswith(ref + "|") or not v["kind"].startswith("two roles"):
                    continue
                lead = k.split("|")[1]
                for pk, p in v["probes"].items():
                    if not pk.startswith(space):
                        continue
                    both.append(p["accuracy"])
                    if pk.split("|")[1] == f"{lead}_verdict":
                        first.append(p["accuracy"])
            ctl = {}
            for k, v in T.items():
                if k.startswith(ref + "|") and v["kind"].startswith("control"):
                    lead = k.split("|")[1]
                    ctl[v["pair"]] = {pk: p["accuracy"] for pk, p in v["probes"].items()
                                      if pk.startswith(space)}
            two[f"{ref}|{space}"] = {
                "first_construct_verdict_layer": {"n": len(first), "min": min(first),
                                                  "max": max(first),
                                                  "median": float(np.median(first))},
                "both_verdict_layers": {"n": len(both), "min": min(both), "max": max(both),
                                        "median": float(np.median(both))},
                "controls": ctl}

    R, N = "resid_2240", "hidden_6144"
    U = "untrained"
    items = [
        # ---- untrained (audit 16, 32)
        {"id": "untrained_median_acc_resid", "text": "C.5: median accuracy 0.653 on the residual stream (untrained)",
         "old": 0.653, "new_verdict": g(U, R, "verdict", "median_accuracy"),
         "pooled_two_layers": g(U, R, "pooled", "median_accuracy"),
         "source_key": "PROBE.json rows[untrained|*].probes['resid_2240|verdict|L*'].accuracy, median over 164",
         "note": "old 0.653 = pooled over verdict and peak-norm layers"},
        {"id": "untrained_median_acc_neurons", "text": "C.5: median accuracy 0.802 on the neurons (untrained)",
         "old": 0.802, "new_verdict": g(U, N, "verdict", "median_accuracy"),
         "pooled_two_layers": g(U, N, "pooled", "median_accuracy"),
         "source_key": "PROBE.json rows[untrained|*].probes['hidden_6144|verdict|L*'].accuracy, median over 31",
         "note": "old 0.802 is the RESIDUAL stream on the 31 neuron constructs, pooled over two layers "
                 f"({tab[f'{U}|{R}|pooled|31']['median_accuracy']:.4f}); on the residual stream "
                 f"at the verdict layer for those 31 it is {tab[f'{U}|{R}|verdict|31']['median_accuracy']:.4f}"},
        {"id": "untrained_n_ge_0.99", "text": "C.5: no construct reaches 0.99 (untrained)",
         "old": 0,
         "new_verdict": {"resid_accuracy": g(U, R, "verdict", "n_accuracy_ge_0.99"),
                         "resid_auc": g(U, R, "verdict", "n_auc_ge_0.99"),
                         "neurons_accuracy": g(U, N, "verdict", "n_accuracy_ge_0.99"),
                         "neurons_auc": g(U, N, "verdict", "n_auc_ge_0.99")},
         "pooled_two_layers": {"resid_accuracy": g(U, R, "pooled", "n_accuracy_ge_0.99"),
                               "resid_auc": g(U, R, "pooled", "n_auc_ge_0.99"),
                               "neurons_accuracy": g(U, N, "pooled", "n_accuracy_ge_0.99"),
                               "neurons_auc": g(U, N, "pooled", "n_auc_ge_0.99")},
         "source_key": "PROBE.json rows[untrained|*] accuracy/auc >= 0.99",
         "note": "true for accuracy; by AUC one construct reaches 0.99 on the residual stream at the verdict layer"},
        {"id": "shuffled_label_control", "text": "C.5: with shuffled labels its accuracy is 0.50",
         "old": 0.50,
         "new_verdict": {r: g(r, R, "verdict", "median_control_accuracy") for r in REFS},
         "source_key": "PROBE.json probes[...].control_accuracy, median, resid verdict"},
    ]
    for r in TRAINED:
        items.append({"id": f"trained_median_acc_resid|{r}",
                      "text": f"C.5: median accuracy at {TOKENS[r]} (0.998 first, 0.999 at 83.9 B and end)",
                      "old": {"pretrain_iter_0001000": 0.998}.get(r, 0.999),
                      "new_verdict": g(r, R, "verdict", "median_accuracy"),
                      "pooled_two_layers": g(r, R, "pooled", "median_accuracy"),
                      "source_key": f"PROBE.json rows[{r}|*].probes['resid_2240|verdict|L*'].accuracy, median over 164"})
    items += [
        {"id": "trained_n_acc_ge_0.99_resid", "text": "C.5: between 145 and 148 of the 164 at 0.99 or above (accuracy)",
         "old": "145-148",
         "new_verdict": {r: g(r, R, "verdict", "n_accuracy_ge_0.99") for r in TRAINED},
         "pooled_two_layers_of_328_probes": {r: g(r, R, "pooled", "n_accuracy_ge_0.99") for r in TRAINED},
         "source_key": "PROBE.json resid_2240|verdict accuracy >= 0.99, count of 164"},
        {"id": "trained_min_acc_resid", "text": "C.5: the lowest is 0.902",
         "old": 0.902,
         "new_verdict": {r: g(r, R, "verdict", "min_accuracy") for r in TRAINED},
         "new_verdict_over_all_trained": min(g(r, R, "verdict", "min_accuracy") for r in TRAINED),
         "pooled_two_layers_over_all_trained": min(g(r, R, "pooled", "min_accuracy") for r in TRAINED),
         "neurons_verdict": {r: g(r, N, "verdict", "min_accuracy") for r in TRAINED},
         "source_key": "PROBE.json resid_2240|verdict accuracy, min over 164",
         "note": "0.902 is the neurons' minimum (hidden_6144 verdict, 4.19 B)"},
        {"id": "trained_median_auc_resid", "text": "C.5: AUC median 1.000 at every trained reference",
         "old": 1.000, "new_verdict": {r: g(r, R, "verdict", "median_auc") for r in TRAINED},
         "source_key": "PROBE.json resid_2240|verdict auc, median"},
        {"id": "trained_n_auc_ge_0.99_resid", "text": "C.5: with 145 to 148 of 164 constructs at or above 0.99 (AUC)",
         "old": "145-148",
         "new_verdict": {r: g(r, R, "verdict", "n_auc_ge_0.99") for r in TRAINED},
         "pooled_two_layers_of_328_probes": {r: g(r, R, "pooled", "n_auc_ge_0.99") for r in TRAINED},
         "source_key": "PROBE.json resid_2240|verdict auc >= 0.99, count of 164"},
        {"id": "trained_min_auc_resid", "text": "(not in text) minimum AUC, trained",
         "old": None, "new_verdict": {r: g(r, R, "verdict", "min_auc") for r in TRAINED},
         "source_key": "PROBE.json resid_2240|verdict auc, min"},
        {"id": "trained_neurons", "text": "(not in text) the 31 neuron constructs, trained, verdict layer",
         "old": None,
         "new_verdict": {r: {k: g(r, N, "verdict", k) for k in
                             ("median_accuracy", "n_accuracy_ge_0.99", "n_auc_ge_0.99",
                              "min_accuracy")} for r in TRAINED},
         "source_key": "PROBE.json hidden_6144|verdict"},
        # ---- two-role (audit 32)
        {"id": "two_role_untrained_range_resid", "text": "C.5: the probe reads 0.68 to 0.75 on the untrained model",
         "old": "0.68-0.75",
         "new_first_construct_verdict_layer": two[f"{U}|{R}"]["first_construct_verdict_layer"],
         "both_verdict_layers": two[f"{U}|{R}"]["both_verdict_layers"],
         "neurons_first_construct_verdict_layer": two[f"{U}|{N}"]["first_construct_verdict_layer"],
         "neurons_both_verdict_layers": two[f"{U}|{N}"]["both_verdict_layers"],
         "source_key": "PROBE_TWO_ROLE.json rows[untrained|<pair>] (5 two-role pairs: For vs ListComp/GeneratorExp/SetComp/DictComp, If vs IfExp), probes['resid_2240|<C>_verdict|L*'].accuracy",
         "note": "0.68-0.75 is the residual stream at the first-named construct's verdict layer (For L22, If L21); with both constructs' verdict layers it is 0.68-0.79"},
        {"id": "two_role_trained_median_resid", "text": "C.5: 0.999 at the median from the first checkpoint on",
         "old": 0.999,
         "new_first_construct_verdict_layer": {r: two[f"{r}|{R}"]["first_construct_verdict_layer"]["median"] for r in TRAINED},
         "both_verdict_layers": {r: two[f"{r}|{R}"]["both_verdict_layers"]["median"] for r in TRAINED},
         "min_first_construct_verdict_layer": {r: two[f"{r}|{R}"]["first_construct_verdict_layer"]["min"] for r in TRAINED},
         "source_key": "PROBE_TWO_ROLE.json rows[<ref>|<pair>] resid_2240"},
        {"id": "two_role_controls_resid", "text": "(v1 text) floor ListComp/GeneratorExp 0.543, ceiling For/While 0.890",
         "old": {"floor": 0.543, "ceiling": 0.890},
         "new": {r: two[f"{r}|{R}"]["controls"] for r in REFS},
         "source_key": "PROBE_TWO_ROLE.json control rows"},
    ]
    out = {"task": "C12, Paper 1 v4: the probe numbers of C.5",
           "layer_convention": "primary = verdict layer (one probe per construct, the construct's own "
                               "verdict layer; the margins in PROBE_MARGINS.json use the same); "
                               "comparison = pooled over the verdict and peak-norm layers",
           "two_role_convention": "primary = the first-named construct's verdict layer (For L22, If L21); "
                                  "comparison = both constructs' verdict layers",
           "populations": {"residual": "164 constructs (P1 minus 5 built-in names)",
                           "neurons": "31 constructs with per-prompt hidden vectors"},
           "items": items, "summary_table": tab, "two_role_table": two,
           "sources": [str(SRC / "PROBE.json"), str(SRC / "PROBE_TWO_ROLE.json")],
           "script": "experiments/v4/c12_probe_numbers.py"}
    (OUT / "C12_PROBE.json").write_text(json.dumps(out, indent=1, default=float))
    for it in items:
        print(json.dumps({k: v for k, v in it.items() if k not in ("source_key",)}, default=float)[:600])


if __name__ == "__main__":
    main()
