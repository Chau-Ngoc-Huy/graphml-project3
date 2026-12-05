/** Typed shapes of the files produced by scripts/build_data.py (all from REAL team results). */
export const METRIC_KEYS = ["R@1", "R@5", "R@10", "MRR", "nDCG@10"] as const;
export type MetricKey = (typeof METRIC_KEYS)[number];

export interface Stat {
  mean: number;
  std: number | null;
}
export type MetricSet = Partial<Record<MetricKey, Stat>>;

export type Family = "baseline" | "lexical" | "kgc" | "adapter" | "graph" | "ablation";
export type QueryGroup = "direct" | "indirect" | "no_concept";

export interface ModelFlags {
  adapter: boolean;
  graph: boolean;
  relations: boolean;
  conceptnet: boolean;
  learned: boolean;
  gnn: string | null;
}

export interface ModelCost {
  wall_time_s?: number | null;
  peak_vram_gb?: number | null;
  sec_per_sample?: number | null;
  device?: string;
  scope?: string;
}

export interface GraphStats {
  n_label?: number;
  E_contains?: number;
  E_sg_rel?: number;
  E_concept?: number;
  variant?: string;
}

export interface ModelOfficial {
  protocol: string;
  test1k: MetricSet;
  full: MetricSet;
  groups1k: Partial<Record<QueryGroup, MetricSet>>;
  alpha?: number | null;
  cost?: ModelCost;
  graph?: GraphStats | null;
  config?: { gnn?: string | null; variant?: string; extra?: string | null };
  source: string;
}

export interface ModelInfo {
  id: string;
  name: string;
  short: string;
  family: Family;
  desc: string;
  flags: ModelFlags;
  official: ModelOfficial;
  hasRanks: boolean;
  seed0FullMRR?: number;
}

export interface Meta {
  title: string;
  dataset: {
    name: string;
    pool: Record<"train" | "val" | "test", number>;
    split: Record<"train" | "val" | "test", number>;
    images_encoded: number;
    captions: number;
    clip: string;
    test_queries: number;
    test_images: number;
    vocab: number;
  };
  protocol: { gallery_size: number; top_k: number; seeds: number[]; seed_data: number };
  checks: { model: string; mrr_from_ranks?: number; reported?: number; check?: string; ok?: boolean }[];
  sources: Record<string, string>;
}

export interface QueriesData {
  text: string[];
  img: number[];
  group: number[];
  concepts: number[][];
  groups: QueryGroup[];
}

export interface ImageInfo {
  vg: number;
  coco: number;
  url: string;
  objects: string[];
  relations: [string, string, string][];
}

export interface PairedDelta {
  delta: number;
  ci95: [number, number];
  p_value: number;
}
export interface PairedRow {
  MRR: Record<"all" | "direct" | "indirect", number>;
  vs_AdaMF?: Record<"all" | "direct" | "indirect", PairedDelta>;
}
export interface Level2Row {
  group: string;
  method: string;
  "R@1": number;
  "R@5": number;
  "R@10": number;
  MRR: number;
  "nDCG@10": number;
}
export interface ReproRow {
  dataset: string;
  who: "paper" | "ours";
  MRR: number;
  "Hits@1": number;
  "Hits@3": number;
  "Hits@10": number;
}
export interface KQuery {
  id: string;
  group: "direct" | "indirect";
  text: string;
  triple: [string, string, string];
  positives: number[];
  examples: { image: number; via?: string }[];
}
export type GroupKey = "all" | "direct" | "indirect";

/** PSG ∩ COCO model: official numbers only (3 seed merged), no per-query UI data. */
export interface PsgModel extends Omit<ModelInfo, "hasRanks"> {
  seeds: number;
}

export interface GroupCIRow {
  name: string;
  MRR: Record<GroupKey, number>;
  vs_adapter: Record<GroupKey, PairedDelta> | null;
}
export interface GroupCI {
  n: Record<GroupKey, number>;
  rows: GroupCIRow[];
  relations_vs_contains: { name: string; vs: Record<GroupKey, PairedDelta> };
  same_gnn: { name: string; vs: Record<GroupKey, PairedDelta> }[];
}

export interface AdamfPsgRow {
  name: string;
  MRR: Record<GroupKey, number>;
  vs_ref: Record<GroupKey, PairedDelta> | null;
}

export type XaiRow = Record<string, number | string>;
export interface SurveyCase {
  dataset: "vg" | "psg";
  id: number;
  group: string;
  match: boolean;
  query: string;
  gt_rank_before: number;
  gt_rank_after: number;
  top1_rank_after: number;
  advantage: number;
  final_drop: number;
  random_drop: number;
  baseline: { clip_score: number; graph_score: number; final_score: number };
  edges: { label: string; relation: string; image: string; drop: number | null }[];
  img_gt: string;
  img_top1: string;
  url_gt: string;
  url_top1: string;
}
export interface DirectCase {
  dataset: "vg" | "psg";
  id: number;
  group: string;
  match: boolean;
  query: string;
  gt_rank: number;
  retrieved_relevance: string;
  paths: { concept: string; label: string; nodes: string[]; edge_types: string[]; budgets: number[]; drop: number; rank_after: number; valid: boolean }[];
  img_gt: string;
  img_top1: string;
  url_gt: string;
  url_top1: string;
}
export interface XaiData {
  survey: { run: string; overall: XaiRow[]; ci: XaiRow[]; by_group: XaiRow[]; cases: SurveyCase[]; edge_mix: Record<"vg" | "psg", { edges: number; label_image: number; paths_len2: number }> };
  direct: { run: string; protocol: { seeds: number[]; edge_budgets: number[]; random_repeats: number; selected_query_ids: Record<string, number[]> }; coverage: XaiRow[]; ci: XaiRow[]; cases: DirectCase[] };
}

export interface ResultsData {
  paired: Record<string, PairedRow>;
  level2: Level2Row[];
  repro: ReproRow[];
  i2t: { test1k: MetricSet; full: MetricSet };
  kqueries: KQuery[];
  psg: { models: PsgModel[]; n_queries: number; n_images: number };
  groups: Record<"vg" | "psg", GroupCI>;
  psgAdamf: AdamfPsgRow[];
  xai: XaiData;
}

export type RanksData = Record<string, number[]>;

export interface Dataset {
  meta: Meta;
  models: ModelInfo[];
  results: ResultsData;
  queries: QueriesData;
  images: ImageInfo[];
  vocab: string[];
  ranks: RanksData;
}
