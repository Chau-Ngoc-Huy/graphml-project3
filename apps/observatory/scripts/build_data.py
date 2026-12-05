#!/usr/bin/env python3
"""Build the Observatory data layer (public/data/*.json) from the team's REAL result files.

    python3 scripts/build_data.py --team ../.. --bundle ../../data/vg_bundle

--team    root of the graphml-project3 repo (reads results/, results/adamf, results/psg_*, results/xai, queries/, results/clip_baseline)
--bundle  unzipped VG bundle (data/images.jsonl, data/captions.jsonl, data/object_vocab_train.json); only used for
          test-set captions, image objects/relations and the concept vocabulary (no features are read)

Standard library only. Every per-query rank file is cross-checked: MRR recomputed from ranks must equal the MRR the
owner reported, and group MRR from the CLIP ranks must match the group breakdown in protocol_coco_full.json (proves query order alignment).
"""
import argparse
import glob
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--team", default="../..")
ap.add_argument("--bundle", default="../../data/vg_bundle")
ap.add_argument("--out", default="public/data")
a = ap.parse_args()
TEAM, BUNDLE, OUT = Path(a.team).resolve(), Path(a.bundle).resolve(), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
METRICS = ["R@1", "R@5", "R@10", "MRR", "nDCG@10"]


def rd(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def mrr(ranks):
    return 100.0 * sum(1.0 / r for r in ranks) / len(ranks)


def ms(d):  # {metric: {mean, std}} -> compact
    return {m: {"mean": round(d[m]["mean"], 2), "std": round(d[m]["std"], 2)} for m in METRICS if m in d}


def single(d):
    return {m: {"mean": round(d[m], 2), "std": None} for m in METRICS if m in d}


# --------------------------------------------------------------------------- test queries (same order as every rank file)
images = jl(BUNDLE / "data" / "images.jsonl")
caps = jl(BUNDLE / "data" / "captions.jsonl")
vocab = rd(BUNDLE / "data" / "object_vocab_train.json")
test_imgs = sorted(im["idx"] for im in images if im["split"] == "test")
caps_of = {}
for c in caps:
    caps_of.setdefault(c["img"], []).append(c)
img_pos = {idx: i for i, idx in enumerate(test_imgs)}
vid = {v: i for i, v in enumerate(vocab)}
GROUPS = ["direct", "indirect", "no_concept"]
q_text, q_img, q_group, q_conc = [], [], [], []
for idx in test_imgs:
    for c in caps_of[idx]:
        q_text.append(c["text"])
        q_img.append(img_pos[idx])
        q_group.append(GROUPS.index(c["group"]))
        q_conc.append([vid[x] for x in c.get("concepts", []) if x in vid])
assert len(q_text) == 10696, len(q_text)
img_out = []
for idx in test_imgs:
    im = images[idx]
    img_out.append({"vg": im["vg_id"], "coco": im["coco_id"], "url": im["url"], "objects": im["objects"][:30],
                    "relations": im["relations"][:40]})

# --------------------------------------------------------------------------- models with per-query ranks
KF = rd(TEAM / "results/adamf/protocol_coco_full.json")
KA = rd(TEAM / "results/adamf/protocol_coco_adapter.json")
HR = TEAM / "results/ranks"


def qagraph_official(exp):
    f = sorted(glob.glob(str(TEAM / f"results/{exp}/*kaggle-3seed*.json")))
    return rd(f[-1]) if f else None


def official_from_qagraph(exp):
    d = qagraph_official(exp)
    m, run = d["metrics"], d["run"]
    g = run.get("extra", {}).get("graph", {})
    return {
        "protocol": "3 seed (Kaggle T4)",
        "test1k": ms(m["test"]), "full": ms(m["test_full"]),
        "groups1k": {k: ms(v) for k, v in m["by_group"].items()},
        "alpha": round(m["alpha"]["mean"], 3),
        "cost": {"wall_time_s": run.get("wall_time_s"), "peak_vram_gb": run.get("peak_vram_gb"),
                 "sec_per_sample": run.get("sec_per_sample"), "device": "Kaggle Tesla T4", "scope": "3 seed huấn luyện + đánh giá"},
        "graph": {k: g.get(k) for k in ("n_label", "E_contains", "E_sg_rel", "E_concept", "variant")} if g else None,
        "config": {"gnn": run["config"]["gnn"].get("kind"), "variant": run["config"].get("graph", {}).get("variant"),
                   "extra": run["config"].get("extra")},
        "source": f"results/{exp}/" + Path(sorted(glob.glob(str(TEAM / f'results/{exp}/*kaggle-3seed*.json')))[-1]).name,
    }


def official_from_protocol(rec, src):
    out = {"protocol": "3 fold gallery, 1 seed huấn luyện" if "Adapter" in rec["name"] or "AdaMF" in rec["name"] else "3 fold gallery (tất định)",
           "test1k": ms(rec["mean_std"]), "full": single(rec["full"]),
           "groups1k": {k: ms(v) for k, v in rec.get("by_group", {}).items()}, "source": src}
    m = re.search(r"a=([0-9.]+)", rec["name"])
    out["alpha"] = float(m.group(1)) if m else None
    return out


MODELS = [
    # id, name, short, owner, family, flags, rank source, official
    dict(id="clip", name="CLIP (đóng băng)", short="CLIP", family="baseline",
         desc="OpenCLIP ViT-B/32 laion2b, cosine văn bản–ảnh, không học gì. Mốc cho mọi phương pháp.",
         flags=dict(adapter=False, graph=False, relations=False, conceptnet=False, learned=False, gnn=None),
         ranks=("protocol", KF["CLIP"]["full"]["ranks"]), official=official_from_protocol(KF["CLIP"], "results/adamf/protocol_coco_full.json")),
    dict(id="clip_lex", name="CLIP + presence matching", short="+Presence", family="lexical",
         desc="α·z(cos) + (1−α)·z(tỉ lệ concept của câu có trong danh sách object của ảnh). Không relation, không học.",
         flags=dict(adapter=False, graph=False, relations=False, conceptnet=False, learned=False, gnn=None),
         ranks=("protocol", KF["CLIP+presence (no relations)"]["full"]["ranks"]),
         official=official_from_protocol(KF["CLIP+presence (no relations)"], "results/adamf/protocol_coco_full.json")),
    dict(id="clip_adamf", name="CLIP + AdaMF-MAT", short="+AdaMF-MAT", family="kgc",
         desc="AdaMF-MAT (LREC-COLING 2024) học MMKG ảnh–concept; điểm = độ hợp lý của (ảnh, contains, concept).",
         flags=dict(adapter=False, graph=True, relations=True, conceptnet=False, learned=True, gnn=None),
         ranks=("protocol", KF["CLIP+AdaMF-MAT"]["full"]["ranks"]),
         official=official_from_protocol(KF["CLIP+AdaMF-MAT"], "results/adamf/protocol_coco_full.json")),
    dict(id="adapter_s", name="CLIP + Adapter-S (huấn luyện riêng)", short="Adapter-S", family="adapter",
         desc="Hai phép chiếu tuyến tính 512×512 học bằng InfoNCE trên caption/ảnh train.",
         flags=dict(adapter=True, graph=False, relations=False, conceptnet=False, learned=True, gnn=None),
         ranks=("protocol", KA["CLIP+Adapter"]["full"]["ranks"]), official=official_from_protocol(KA["CLIP+Adapter"], "results/adamf/protocol_coco_adapter.json")),
    dict(id="adapter_s_lex", name="Adapter-S + presence matching", short="Adapter-S+Presence", family="lexical",
         desc="Adapter-S (huấn luyện riêng) + presence matching (không relation).",
         flags=dict(adapter=True, graph=False, relations=False, conceptnet=False, learned=True, gnn=None),
         ranks=("protocol", KA["CLIP+Adapter+presence (no relations)"]["full"]["ranks"]),
         official=official_from_protocol(KA["CLIP+Adapter+presence (no relations)"], "results/adamf/protocol_coco_adapter.json")),
    dict(id="adapter_s_adamf", name="Adapter-S + AdaMF-MAT", short="Adapter-S+AdaMF", family="kgc",
         desc="Adapter-S (huấn luyện riêng) + điểm AdaMF-MAT, ghép bằng α trên z-score.",
         flags=dict(adapter=True, graph=True, relations=True, conceptnet=False, learned=True, gnn=None),
         ranks=("protocol", KA["CLIP+Adapter+AdaMF-MAT"]["full"]["ranks"]),
         official=official_from_protocol(KA["CLIP+Adapter+AdaMF-MAT"], "results/adamf/protocol_coco_adapter.json")),
]
HUY = [
    ("vg_qa_ablation_no_edge", "CLIP + Adapter-J (học chung)", "Adapter-J", "adapter", "Adapter học chung, graph bị tắt (no_edge ⇒ s_G = 0). Mốc đúng để đo đóng góp của graph.",
     dict(adapter=True, graph=False, relations=False, conceptnet=False, learned=True, gnn=None)),
    ("vg_qa", "QA-Graph · GAT · contains + sg_rel", "GAT", "graph", "Graph score phụ thuộc query: concept của câu ↔ label của ảnh qua GNN trên label graph (edge contains + relation scene graph).",
     dict(adapter=True, graph=True, relations=True, conceptnet=False, learned=True, gnn="GAT")),
    ("vg_qa_ablation_no_rel", "QA-Graph · chỉ contains", "GAT·contains", "ablation", "Bỏ toàn bộ edge label–label (sg_rel); chỉ còn ảnh–chứa–label.",
     dict(adapter=True, graph=True, relations=False, conceptnet=False, learned=True, gnn="GAT")),
    ("vg_qa_cn", "QA-Graph · GAT · + ConceptNet", "GAT+CN", "graph", "Thêm 1 000 concept và ~16k edge ConceptNet (IsA, AtLocation, Synonym…).",
     dict(adapter=True, graph=True, relations=True, conceptnet=True, learned=True, gnn="GAT")),
    ("vg_qa_cn_no_sg", "QA-Graph · GAT · contains + ConceptNet", "GAT·CN−sg", "graph", "ConceptNet nhưng bỏ edge sg_rel.",
     dict(adapter=True, graph=True, relations=True, conceptnet=True, learned=True, gnn="GAT")),
    ("vg_qa_cn_sage", "QA-Graph · SAGE · + ConceptNet", "SAGE+CN", "graph", "Như GAT+CN nhưng GNN = GraphSAGE.",
     dict(adapter=True, graph=True, relations=True, conceptnet=True, learned=True, gnn="SAGE")),
    ("vg_qa_cn_no_sg_sage", "QA-Graph · SAGE · contains + ConceptNet", "SAGE·CN−sg ★", "graph", "Cấu hình chính đề xuất (JOURNAL #9): cao nhất và đơn giản nhất.",
     dict(adapter=True, graph=True, relations=True, conceptnet=True, learned=True, gnn="SAGE")),
    ("vg_qa_cn_shuffle", "QA-Graph · edge shuffle", "Shuffle", "ablation", "Ablation: giữ số edge nhưng xáo đầu cuối. Kiểm tra model có dùng NỘI DUNG edge hay không.",
     dict(adapter=True, graph=True, relations=True, conceptnet=True, learned=True, gnn="GAT")),
]
for exp, name, short, fam, desc, flags in HUY:
    MODELS.append(dict(id=exp, name=name, short=short, family=fam, desc=desc, flags=flags,
                       ranks=("qa_graph", rd(HR / f"{exp}.seed0.test_full.json")["ranks"]), official=official_from_qagraph(exp)))
OFFICIAL_ONLY = [
    ("vg_qa_cn_gcn", "QA-Graph · GCN · + ConceptNet", "GCN+CN", dict(adapter=True, graph=True, relations=True, conceptnet=True, learned=True, gnn="GCN")),
    ("vg_qa_cn_no_sg_gcn", "QA-Graph · GCN · contains + ConceptNet", "GCN·CN−sg", dict(adapter=True, graph=True, relations=True, conceptnet=True, learned=True, gnn="GCN")),
]
for exp, name, short, flags in OFFICIAL_ONLY:
    MODELS.append(dict(id=exp, name=name, short=short, family="graph", flags=flags,
                       desc="Biến thể GNN = GCN (chỉ có số chính thức 3 seed, chưa có rank từng query).",
                       ranks=None, official=official_from_qagraph(exp)))

# --------------------------------------------------------------------------- cross-checks (fail loudly)
ranks_out, checks = {}, []
for m in MODELS:
    if not m["ranks"]:
        m["hasRanks"] = False
        continue
    src, r = m["ranks"]
    assert len(r) == 10696, (m["id"], len(r))
    got = mrr(r)
    if src == "protocol":
        want = m["official"]["full"]["MRR"]["mean"]
    else:  # QA-Graph: seed-0 full-pool MRR is the first value of test_full.MRR
        d = qagraph_official(m["id"])["metrics"]["test_full"]["MRR"]["values"][0]
        want = round(d, 2)
    assert abs(got - want) < 0.02, (m["id"], got, want)
    checks.append({"model": m["id"], "mrr_from_ranks": round(got, 2), "reported": want})
    m["seed0FullMRR"] = round(got, 2)
    m["hasRanks"] = True
    ranks_out[m["id"]] = r
    del m["ranks"]
for m in MODELS:
    m.pop("ranks", None)
kclip = KF["CLIP"]["full"]["by_group"]
for gi, g in enumerate(["direct", "indirect"]):
    rr = [r for r, gg in zip(ranks_out["clip"], q_group) if gg == gi]
    assert abs(mrr(rr) - kclip[g]["MRR"]) < 0.01 and len(rr) == kclip[g]["n"], (g, mrr(rr), kclip[g])
checks.append({"model": "clip", "check": "group alignment direct/indirect matches protocol by_group", "ok": True})

# --------------------------------------------------------------------------- other results
PAIRED_ID = {"CLIP": "clip", "CLIP+khớp tên": "clip_lex", "CLIP+AdaMF-MAT": "clip_adamf"}
paired = {PAIRED_ID.get(k, k): v for k, v in rd(TEAM / "results/adamf/vs_qagraph_paired.json").items()}
kq = rd(TEAM / "queries/eval_queries.json")
lvl2 = []
md = (TEAM / "results/adamf/level2_vg_own_experiment.md").read_text(encoding="utf-8")
sec = md.split("## Results on the 24 eval queries", 1)[1].split("\n## ", 1)[0]
grp = None
for line in sec.splitlines():
    cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
    if len(cells) == 7 and cells[1] and not cells[1].startswith("---") and cells[1] != "Method":
        grp = cells[0] or grp
        lvl2.append({"group": grp, "method": cells[1], **{k: float(v) for k, v in zip(METRICS, cells[2:])}})
repro = []
rmd = (TEAM / "results/adamf/adamf_mat_repro.md").read_text(encoding="utf-8")
for line in rmd.split("## Comparison with the paper", 1)[1].splitlines():
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) == 6 and cells[0] in ("MKG-W", "MKG-Y") and cells[1] in ("paper", "ours"):
        repro.append({"dataset": cells[0], "who": cells[1], **{k: float(v) for k, v in zip(["MRR", "Hits@1", "Hits@3", "Hits@10"], cells[2:])}})
tb = rd(TEAM / "results/clip_baseline/results/clip_baseline.json")
i2t = {"test1k": ms(tb["i2t_test"]["mean_std"]), "full": single(tb["i2t_test"]["full"])}
examples = []
for line in (TEAM / "results/clip_baseline/results/clip_success_failure.csv").read_text(encoding="utf-8").splitlines()[1:]:
    pass  # qualitative CLIP examples are recomputed in the browser from ranks (same definition), kept file as provenance

# --------------------------------------------------------------------------- PSG ∩ COCO (official 3 seed, merged like tools/psg_table.py)
def merged_seeds(exp):
    """psg_qa*: one file for seed 0 (*-s0.json) + one for seeds 1,2 (*-s12.json); psg_clip: one 3-seed file. Population std."""
    files = sorted(glob.glob(str(TEAM / f"results/{exp}/*.json")))
    assert files, exp
    vals, runs = {}, []
    for f in files:
        d = rd(f)
        m = d["metrics"]
        for split in ("test", "test_full"):
            for k in METRICS:
                v = m[split][k]
                vals.setdefault((split, None, k), []).extend(v["values"] if isinstance(v, dict) else [v])
        for g, gm in m.get("by_group", {}).items():
            for k in METRICS:
                if k in gm:
                    vals.setdefault(("group", g, k), []).extend(gm[k]["values"])
        if isinstance(m.get("alpha"), dict):
            vals.setdefault(("alpha", None, None), []).extend(m["alpha"]["values"])
        runs.append(d["run"])
    def agg(xs):
        mu = sum(xs) / len(xs)
        sd = (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5 if len(xs) > 1 else None
        return {"mean": round(mu, 2), "std": None if sd is None else round(sd, 2), "n": len(xs)}
    n_seeds = len(vals[("test", None, "MRR")])
    off = {"protocol": f"{n_seeds} seed (máy local, GAT)" if exp != "psg_clip" else "3 fold gallery (tất định)",
           "test1k": {k: agg(vals[("test", None, k)]) for k in METRICS},
           "full": {k: agg(vals[("test_full", None, k)]) for k in METRICS},
           "groups1k": {g: {k: agg(vals[("group", g, k)]) for k in METRICS if ("group", g, k) in vals}
                        for g in ("direct", "indirect", "no_concept") if ("group", g, "MRR") in vals},
           "alpha": round(sum(vals[("alpha", None, None)]) / len(vals[("alpha", None, None)]), 3) if ("alpha", None, None) in vals else None,
           "cost": {"wall_time_s": round(sum(r.get("wall_time_s") or 0 for r in runs), 1),
                    "sec_per_sample": runs[0].get("sec_per_sample"), "device": "CPU (cpu_threads=2)", "scope": f"{n_seeds} seed huấn luyện + đánh giá"},
           "source": ", ".join(f"results/{exp}/{Path(f).name}" for f in files)}
    for v in off["full"].values():
        if exp == "psg_clip":
            v["std"] = None  # full pool is deterministic for frozen CLIP
    return off, n_seeds


PSG_MODELS = [  # id, name, short, family, flags (same semantics as VG), desc
    ("psg_clip", "CLIP (đóng băng)", "CLIP", "baseline", dict(adapter=False, graph=False, relations=False, conceptnet=False, learned=False, gnn=None),
     "Cùng OpenCLIP ViT-B/32 laion2b, không học gì."),
    ("psg_qa_ablation_no_edge", "CLIP + adapter (no edge)", "Adapter", "adapter", dict(adapter=True, graph=False, relations=False, conceptnet=False, learned=True, gnn=None),
     "Adapter học chung, graph bị tắt (s_G = 0). Mốc để đo đóng góp của graph."),
    ("psg_qa_ablation_no_rel", "QA-Graph · chỉ contains", "contains", "ablation", dict(adapter=True, graph=True, relations=False, conceptnet=False, learned=True, gnn="GAT"),
     "Chỉ edge ảnh–contains–label; không có edge label–label."),
    ("psg_qa", "QA-Graph · contains + sg_rel", "contains+sg_rel", "graph", dict(adapter=True, graph=True, relations=True, conceptnet=False, learned=True, gnn="GAT"),
     "Thêm edge relation PSG (sg_rel, gộp không hướng)."),
    ("psg_qa_cn_no_sg", "QA-Graph · contains + ConceptNet", "contains+CN", "graph", dict(adapter=True, graph=True, relations=True, conceptnet=True, learned=True, gnn="GAT"),
     "ConceptNet nhưng bỏ edge sg_rel."),
    ("psg_qa_cn", "QA-Graph · contains + sg_rel + ConceptNet", "contains+sg_rel+CN ★", "graph", dict(adapter=True, graph=True, relations=True, conceptnet=True, learned=True, gnn="GAT"),
     "Cấu hình cao nhất trên PSG."),
    ("psg_qa_ablation_shuffle", "QA-Graph · contains + sg_rel, edge shuffle", "Shuffle (sg_rel)", "ablation", dict(adapter=True, graph=True, relations=True, conceptnet=False, learned=True, gnn="GAT"),
     "Ablation: giữ số edge nhưng xáo đầu cuối."),
    ("psg_qa_cn_shuffle", "QA-Graph · + ConceptNet, edge shuffle", "Shuffle (CN)", "ablation", dict(adapter=True, graph=True, relations=True, conceptnet=True, learned=True, gnn="GAT"),
     "Ablation của cấu hình cao nhất: xáo edge."),
]
psg_models = []
for pid, name, short, fam, flags, desc in PSG_MODELS:
    off, n_seeds = merged_seeds(pid)
    pm = dict(id=pid, name=name, short=short, family=fam, flags=flags, desc=desc, official=off, seeds=n_seeds)
    rk = HR / f"{pid}.seed0.test_full.json"
    if rk.exists():  # seed-0 per-query ranks must reproduce the seed-0 full-pool MRR of the s0 file
        r = rd(rk)["ranks"]
        assert len(r) == 10933, (pid, len(r))
        s0 = rd(sorted(glob.glob(str(TEAM / f"results/{pid}/*-s0.json")))[0])["metrics"]["test_full"]["MRR"]
        want = s0["values"][0] if isinstance(s0, dict) else s0
        assert abs(mrr(r) - want) < 0.02, (pid, mrr(r), want)
        pm["seed0FullMRR"] = round(mrr(r), 2)
        checks.append({"model": pid, "mrr_from_ranks": round(mrr(r), 2), "reported": round(want, 2)})
    psg_models.append(pm)
P = {m["id"]: m["official"] for m in psg_models}
# numbers quoted in the report (report.tex §VI-A) — fail loudly if the merge differs
REPORT_PSG = {"psg_clip": (59.59, None), "psg_qa_ablation_no_edge": (62.67, 0.03), "psg_qa_ablation_no_rel": (64.35, 0.08),
              "psg_qa": (64.17, 0.09), "psg_qa_cn": (64.41, 0.12), "psg_qa_cn_shuffle": (62.17, 0.13)}
for pid, (mu, sd) in REPORT_PSG.items():
    got = P[pid]["full"]["MRR"]
    assert abs(got["mean"] - mu) < 0.006 and (sd is None or abs(got["std"] - sd) < 0.006), (pid, got, mu, sd)
    assert pid == "psg_clip" or got["n"] == 3, (pid, got)
checks.append({"model": "psg", "check": "PSG 3-seed full-pool MRR (mean ± std) matches report §VI-A for 6 configs", "ok": True})


# --------------------------------------------------------------------------- direct / indirect paired CI (seed 0, full pool)
GROUP_LABEL = {"CLIP + adapter (không cạnh)": "Adapter (no edge)", "chỉ contains": "contains only",
               "contains + sg_rel": "contains + sg_rel", "contains + ConceptNet (SAGE)": "contains + ConceptNet (SAGE)",
               "contains + ConceptNet, xáo cạnh": "contains + ConceptNet, edge shuffle",
               "contains + sg_rel + ConceptNet": "contains + sg_rel + ConceptNet",
               "contains + sg_rel + ConceptNet, xáo cạnh": "contains + sg_rel + ConceptNet, edge shuffle"}


def group_ci(path):
    g = rd(path)
    rows = []
    for k, v in g.items():
        if k in ("n", "relations_vs_contains_only", "same_gnn_vs_contains_only"):
            continue
        rows.append({"name": GROUP_LABEL.get(k, k), "MRR": {a: round(x, 2) for a, x in v["MRR"].items()},
                     "vs_adapter": {a: {"delta": round(x["delta"], 3), "ci95": [round(c, 3) for c in x["ci95"]], "p_value": x["p_value"]}
                                    for a, x in v.get("vs_adapter", {}).items()} or None})
    pd = lambda d: {a: {"delta": round(x["delta"], 3), "ci95": [round(c, 3) for c in x["ci95"]], "p_value": x["p_value"]} for a, x in d.items()}
    best = {"vg": "contains + ConceptNet (SAGE)", "psg": "contains + sg_rel + ConceptNet"}[Path(path).stem.split("_")[0]]
    # tools/groups_vs_adapter.py: relations_vs_contains_only = best config − contains only (VG mixes SAGE vs GAT);
    # same_gnn_vs_contains_only = every GAT config with label–label edges − contains only (GAT)
    rel = {"name": f"{best} − contains only", "vs": pd(g["relations_vs_contains_only"])}
    same = [{"name": f"{k} − contains only", "vs": pd(v)} for k, v in g["same_gnn_vs_contains_only"].items()]
    return {"n": g["n"], "rows": rows, "relations_vs_contains": rel, "same_gnn": same}


groups = {"vg": group_ci(TEAM / "results/vg_groups.json"), "psg": group_ci(TEAM / "results/psg_groups.json")}
gp = {r["name"]: r for r in groups["psg"]["rows"]}["contains + sg_rel + ConceptNet"]["vs_adapter"]["all"]
assert abs(gp["delta"] - 1.56) < 0.005, gp  # report: +1,56 [1,21; 1,89]
gv = {r["name"]: r for r in groups["vg"]["rows"]}["contains + ConceptNet (SAGE)"]["vs_adapter"]["all"]
assert abs(gv["delta"] - 1.93) < 0.005, gv  # report: +1,93 [1,49; 2,32]
assert groups["psg"]["n"]["all"] == 10933 and groups["vg"]["n"]["all"] == 10696

# --------------------------------------------------------------------------- AdaMF-MAT on PSG (seed 0, full pool, ref = CLIP + Adapter + AdaMF-MAT)
ADAMF_LABEL = {"CLIP + khớp tên (không quan hệ)": "CLIP + presence matching", "CLIP + Adapter + khớp tên": "CLIP + Adapter + presence matching",
               "CLIP + Adapter (không đồ thị)": "CLIP + Adapter-J (QA-Graph no edge)", "CLIP + AdaMF-MAT, xáo cạnh": "CLIP + AdaMF-MAT, edge shuffle",
               "CLIP + AdaMF-MAT, bỏ quan hệ": "CLIP + AdaMF-MAT, drop relations", "CLIP + Adapter + AdaMF-MAT, xáo cạnh": "CLIP + Adapter + AdaMF-MAT, edge shuffle",
               "CLIP + Adapter + AdaMF-MAT, bỏ quan hệ": "CLIP + Adapter + AdaMF-MAT, drop relations", "QA-Graph, xáo cạnh": "QA-Graph, edge shuffle", "QA-Graph (chỉ contains)": "QA-Graph (contains only)"}
psg_adamf = [{"name": ADAMF_LABEL.get(k, k), "MRR": {a: round(x, 2) for a, x in v["MRR"].items()},
              "vs_ref": {a: {"delta": round(x["delta"], 3), "ci95": [round(c, 3) for c in x["ci95"]], "p_value": x["p_value"]} for a, x in v["vs_ref"].items()}
                        if v.get("vs_ref") else None}
             for k, v in rd(TEAM / "results/psg_vs_adamf.json").items()]
pa = {r["name"]: r for r in psg_adamf}
assert abs(pa["CLIP + AdaMF-MAT"]["MRR"]["all"] - 60.30) < 0.006 and abs(pa["CLIP + presence matching"]["MRR"]["all"] - 60.52) < 0.006
assert abs(pa["CLIP + Adapter + AdaMF-MAT"]["MRR"]["all"] - 62.22) < 0.006
checks.append({"model": "psg_adamf", "check": "PSG AdaMF-MAT 60,30 / presence 60,52 / Adapter+AdaMF 62,22 match report §VI-D", "ok": True})

# --------------------------------------------------------------------------- xAI: two runs, never merged (results/xai/qa_vg_psg_xai/README.md)
import csv
import shutil

XR = TEAM / "results/xai/qa_vg_psg_xai"
XS, XP = XR / "xai-20261121-130842", XR / "path-20261121-184857"
IMG_OUT = OUT / "xai"
IMG_OUT.mkdir(parents=True, exist_ok=True)


def csvrows(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(x):
    try:
        return round(float(x), 4)
    except (TypeError, ValueError):
        return x


def copy_img(src, run, name):
    dst = IMG_OUT / run / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return f"data/xai/{run}/{name}"


labels = {ds: rd(TEAM / f"results/graph_inputs/{ds}/graph_extra_cn/labels.json") for ds in ("vg", "psg")}
# survey run: 12 captions / dataset × 3 seeds × budget 1/3/5 edges, 20 random same-type edge sets as control
s_overall = [{k: num(v) for k, v in r.items()} for r in csvrows(XS / "analysis/overall.csv")]
s_ci = [{k: num(v) for k, v in r.items()} for r in csvrows(XS / "analysis/advantage_bootstrap_ci.csv")]
s_group = [{k: num(v) for k, v in r.items()} for r in csvrows(XS / "analysis/by_group_outcome.csv")]
ci3 = {r["dataset"]: r for r in s_ci if r["k"] == 3}
assert abs(ci3["vg"]["mean_advantage"] - 0.729) < 0.0006 and abs(ci3["psg"]["mean_advantage"] - 0.996) < 0.0006, ci3
expl = {ds: {e["caption_id"]: e for e in rd(XS / f"{ds}_seed0_explanations.json") if e["requested_k"] == 3} for ds in ("vg", "psg")}
corr = {(r["dataset"], r["caption_id"], r["seed"], r["k"]): r for r in csvrows(XS / "analysis/xai_results_corrected.csv")}
survey_cases = []
for c in csvrows(XS / "analysis/case_studies_10.csv"):
    ds, cid = c["dataset"], int(c["caption_id"])
    ex = expl[ds][cid]["explanation"]
    assert str(ex["image_id"]) == c["top1_image_id"], (ds, cid)
    contrib = {x["edge_id"]: x for x in ex["contributions"]}
    edges = [{"label": labels[ds][int(e["source"].split(":")[1])], "relation": e["relation"], "image": e["target"],
              "drop": round(contrib[e["id"]]["final_contribution"], 3) if e["id"] in contrib else None} for e in ex["edges"]]
    row = corr[(ds, str(cid), "0", "3")]
    assert abs(float(row["fidelity_advantage"]) - float(c["fidelity_advantage"])) < 1e-6, (ds, cid)
    gt = copy_img(XS / "analysis" / c["gt_image_file"], "survey", Path(c["gt_image_file"]).name)
    top = gt if c["top1_image_file"] == c["gt_image_file"] else copy_img(XS / "analysis" / c["top1_image_file"], "survey", Path(c["top1_image_file"]).name)
    survey_cases.append({"dataset": ds, "id": cid, "group": c["group"], "match": c["ground_truth_image_id"] == c["top1_image_id"],
                         "query": c["query"], "gt_rank_before": int(c["gt_rank_before"]), "gt_rank_after": int(c["gt_rank_after"]),
                         "top1_rank_after": int(c["top1_rank_after"]), "advantage": round(float(c["fidelity_advantage"]), 3),
                         "final_drop": round(float(row["final_score_drop"]), 3), "random_drop": round(float(row["random_final_score_drop_mean"]), 3),
                         "baseline": {k: round(v, 3) for k, v in ex["baseline"].items()}, "edges": edges,
                         "img_gt": gt, "img_top1": top, "url_gt": c["gt_source_url"], "url_top1": c["top1_source_url"]})
edge_mix = {}
for ds in ("vg", "psg"):  # budget 3, all seeds: how many selected edges are label → image (contains), how many 2-edge paths
    E = [e["explanation"] for sd in (0, 1, 2) for e in rd(XS / f"{ds}_seed{sd}_explanations.json") if e["requested_k"] == 3]
    ed = [x for e in E for x in e["edges"]]
    edge_mix[ds] = {"edges": len(ed), "label_image": sum(x["source"].startswith("label:") and x["target"].startswith("image:") for x in ed),
                    "paths_len2": sum(len(p["edge_ids"]) == 2 for e in E for p in e["paths"])}
assert edge_mix["vg"]["label_image"] == 102 and edge_mix["psg"]["label_image"] == 104, edge_mix  # report §VI-E
REPORT_CASE_LABELS = {6120: "umbrella rain people", 60916: "clock building window", 68975: "car snow meter", 58392: "horse car road",
                      66698: "suitcase person pavement", 85390: "zebra antelope grass", 47795: "giraffe zebra fence",
                      76884: "motorcycle person road", 73603: "remote person tv", 46151: "kite person grass"}
for sc in survey_cases:
    assert " ".join(e["label"] for e in sc["edges"]) == REPORT_CASE_LABELS[sc["id"]], (sc["id"], sc["edges"])
checks.append({"model": "xai", "check": "10 survey case labels (seed 0, 3 edges) match report Table XII", "ok": True})

# direct-query run: 34 reviewed direct queries (18 VG, 16 PSG) × 3 seeds × budget 1/2/3; control = other object edges of the same image
d_cov = [{k: num(v) for k, v in r.items()} for r in csvrows(XP / "analysis/coverage.csv")]
d_ci = [{k: num(v) for k, v in r.items()} for r in csvrows(XP / "analysis/cluster_bootstrap_ci.csv")]
cv3 = {r["dataset"]: r for r in d_cov if r["budget"] == 3}
assert abs(cv3["vg"]["mean_fidelity_advantage"] - 0.646) < 0.0006 and abs(cv3["psg"]["mean_fidelity_advantage"] - 1.094) < 0.0006, cv3
assert cv3["psg"]["matched_cases"] == 45 and round(cv3["vg"]["selected_path_rate"] * cv3["vg"]["n_cases"]) == 51
paths = [json.loads(l) for l in open(XP / "paths.jsonl", encoding="utf-8") if l.strip()]
review = {(r["dataset"], r["query_id"]): r for r in csvrows(XP / "analysis/semantic_case_review.csv")}
direct_cases = []
for c in csvrows(XP / "analysis/case_studies_10.csv"):
    ds, qid = c["dataset"], c["query_id"]
    sel = [p for p in paths if p["dataset"] == ds and p["query_id"] == qid and p["model_seed"] == 0 and p["selected_at_budgets"]]
    sel.sort(key=lambda p: (min(p["selected_at_budgets"]), -p["final_score_drop"]))
    gt = copy_img(XP / "analysis/case_images" / Path(c["gt_image_file"]).name, "direct", Path(c["gt_image_file"]).name)
    ret = copy_img(XP / "analysis/case_images" / Path(c["retrieved_image_file"]).name, "direct", Path(c["retrieved_image_file"]).name)
    rv = review.get((ds, qid), {})
    direct_cases.append({"dataset": ds, "id": int(qid), "group": c["source_group"], "match": c["exact_id_outcome"] == "match",
                         "query": c["query"], "gt_rank": int(c["gt_rank"]), "retrieved_relevance": rv.get("retrieved_relevance") or c["retrieved_relevance"],
                         "paths": [{"concept": p["query_concept"], "label": p["terminal_image_label"], "nodes": p["node_ids"],
                                    "edge_types": p["edge_types"], "budgets": p["selected_at_budgets"], "drop": round(p["final_score_drop"], 3),
                                    "rank_after": p["target_rank_after"], "valid": p["structural_validity"]} for p in sel],
                         "img_gt": gt, "img_top1": ret, "url_gt": c["gt_source_url"], "url_top1": c["retrieved_source_url"]})
assert sum(d["retrieved_relevance"] == "supported" for d in direct_cases) == 10
xai = {"survey": {"run": "xai-20261121-130842", "overall": s_overall, "ci": s_ci, "by_group": s_group, "cases": survey_cases, "edge_mix": edge_mix},
       "direct": {"run": "path-20261121-184857", "protocol": rd(XP / "protocol.json") | {"manifest": None},
                  "coverage": d_cov, "ci": d_ci, "cases": direct_cases}}
checks.append({"model": "xai", "check": "survey k=3 advantage 0,729 / 0,996 and direct k=3 advantage 0,646 / 1,094 match report §VI-E", "ok": True})

split = rd(TEAM / "results/clip_baseline/split/split.json")["meta"]
fmeta = rd(TEAM / "results/clip_baseline/features_meta.json")
meta = {
    "title": "Truy vấn đa phương thức có giải thích bằng đồ thị",
    "dataset": {"name": "Visual Genome ∩ MS-COCO", "pool": split["pool_sizes"], "split": {"train": split["n_train"] or 15000,
                "val": split["pool_sizes"]["val"], "test": split["pool_sizes"]["test"]},
                "images_encoded": fmeta["n_images_ok"], "captions": fmeta["n_captions"], "clip": f"{fmeta['model']} / {fmeta['pretrained']}",
                "test_queries": len(q_text), "test_images": len(test_imgs), "vocab": len(vocab)},
    "protocol": {"gallery_size": split["gallery_size"], "top_k": split["top_k"], "seeds": split["seeds"], "seed_data": split["seed_data"]},
    "checks": checks,
    "sources": {"qa_graph": "results/*/…kaggle-3seed.json, results/ranks/*.json, results/JOURNAL.md",
                "adamf": "results/adamf/protocol_coco_full.json, protocol_coco_adapter.json, vs_qagraph_paired.json, adamf_mat_repro.md, level2_vg_own_experiment.md, queries/eval_queries.json",
                "clip_baseline": "results/clip_baseline/results/clip_baseline.json, split/split.json",
                "psg": "results/psg_*/ (s0 + s12 → 3 seed, như tools/psg_table.py), results/ranks/psg_*.json",
                "groups": "results/vg_groups.json, results/psg_groups.json",
                "psg_adamf": "results/psg_vs_adamf.json, results/adamf_psg/",
                "xai": "results/xai/qa_vg_psg_xai/{xai-20261121-130842,path-20261121-184857}/"},
}
results = {"paired": paired, "level2": lvl2, "repro": repro, "i2t": i2t, "kqueries": kq,
           "psg": {"models": psg_models, "n_queries": 10933, "n_images": 2186}, "groups": groups, "psgAdamf": psg_adamf, "xai": xai}

def dump(name, obj):
    p = OUT / name
    p.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  {p} {p.stat().st_size / 1e3:.0f} KB")

dump("meta.json", meta)
dump("models.json", MODELS)
dump("results.json", results)
dump("queries.json", {"text": q_text, "img": q_img, "group": q_group, "concepts": q_conc, "groups": GROUPS})
dump("images.json", img_out)
dump("vocab.json", vocab)
dump("ranks.json", ranks_out)
print("checks:", len(checks), "passed")
