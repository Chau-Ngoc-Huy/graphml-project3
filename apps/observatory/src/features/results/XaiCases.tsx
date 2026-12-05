import { useState } from "react";
import { ArrowRight } from "lucide-react";
import { useData } from "@/data/DataProvider";
import type { DirectCase, SurveyCase } from "@/data/types";
import { fmt } from "@/lib/format";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { ImageThumb, RankPill, Section, SourceNote } from "@/components/common";

const img = (p: string) => `${import.meta.env.BASE_URL}${p}`;
type Filter = "all" | "match" | "mismatch";

function Images({ c }: { c: { match: boolean; img_gt: string; img_top1: string; url_gt: string; url_top1: string } }) {
  if (c.match) {
    return <ImageThumb url={img(c.img_gt)} fallback={c.url_gt} alt="ảnh đứng đầu = ảnh chuẩn" className="aspect-[4/3]" badge={<Badge variant="good" className="bg-background/90">top-1 = ảnh chuẩn</Badge>} />;
  }
  return (
    <div className="grid grid-cols-2 gap-1.5">
      <ImageThumb url={img(c.img_top1)} fallback={c.url_top1} alt="ảnh đứng đầu" className="aspect-[4/3]" badge={<Badge variant="flow" className="bg-background/90">top-1</Badge>} />
      <ImageThumb url={img(c.img_gt)} fallback={c.url_gt} alt="ảnh chuẩn" className="aspect-[4/3]" badge={<Badge variant="muted" className="bg-background/90">ảnh chuẩn</Badge>} />
    </div>
  );
}

function Node({ kind, children }: { kind: "concept" | "label" | "image"; children: React.ReactNode }) {
  const cls = { concept: "border-warn/40 bg-warn/10 text-warn", label: "border-primary/40 bg-primary/10 text-primary", image: "border-flow/40 bg-flow/10 text-flow" }[kind];
  return <span className={cn("rounded border px-1.5 py-0.5 font-mono text-[11px]", cls)}>{children}</span>;
}

function Head({ c }: { c: { dataset: string; group: string; match: boolean; query: string } }) {
  return (
    <>
      <div className="flex flex-wrap items-center gap-1.5">
        <Badge variant="outline">{c.dataset.toUpperCase()}</Badge>
        <Badge variant="outline">{c.group}</Badge>
        {c.match ? <Badge variant="good">khớp ID</Badge> : <Badge variant="warn">khác ID</Badge>}
      </div>
      <div className="text-[13px] leading-snug">“{c.query}”</div>
    </>
  );
}

function SurveyCard({ c }: { c: SurveyCase }) {
  return (
    <div className="space-y-3 rounded-lg border bg-surface p-3">
      <Images c={c} />
      <Head c={c} />
      <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
        ảnh chuẩn <RankPill rank={c.gt_rank_before} /> <ArrowRight className="h-3 w-3" /> <RankPill rank={c.gt_rank_after} /> sau khi xoá 3 cạnh
      </div>
      <div className="space-y-1">
        {c.edges.map((e) => (
          <div key={e.label} className="flex items-center justify-between gap-2">
            <div className="flex min-w-0 flex-wrap items-center gap-1">
              <Node kind="label">{e.label}</Node>
              <span className="text-[10px] text-muted-foreground">—{e.relation}→</span>
              <Node kind="image">top-1</Node>
            </div>
            {e.drop != null && <span className="shrink-0 font-mono text-[11px] text-muted-foreground" title="Mức giảm điểm khi chỉ xoá cạnh này (leave-one-edge-out)">−{fmt(e.drop, 3)}</span>}
          </div>
        ))}
      </div>
      <div className="flex justify-between border-t pt-2 font-mono text-[11px] text-muted-foreground">
        <span>d<sub>E</sub> {fmt(c.final_drop, 3)} · d<sub>R</sub> {fmt(c.random_drop, 3)}</span>
        <span className="text-good">F = {fmt(c.advantage, 3)}</span>
      </div>
    </div>
  );
}

function DirectCard({ c }: { c: DirectCase }) {
  return (
    <div className="space-y-3 rounded-lg border bg-surface p-3">
      <Images c={c} />
      <Head c={c} />
      <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
        ảnh chuẩn <RankPill rank={c.gt_rank} />
        <span className="ml-auto">top-1 được chấm</span>
        <Badge variant={c.retrieved_relevance === "supported" ? "good" : "warn"}>{c.retrieved_relevance === "supported" ? "hỗ trợ" : c.retrieved_relevance}</Badge>
      </div>
      <div className="space-y-1">
        {c.paths.map((p) => (
          <div key={p.nodes.join()} className="flex items-center justify-between gap-2">
            <div className="flex min-w-0 flex-wrap items-center gap-1">
              <Node kind="concept">{p.concept}</Node>
              <span className="text-[10px] text-muted-foreground">≡</span>
              <Node kind="label">{p.label}</Node>
              <span className="text-[10px] text-muted-foreground">—{p.edge_types.join("→")}→</span>
              <Node kind="image">top-1</Node>
            </div>
            <span className="flex shrink-0 flex-col items-end font-mono text-[10px] leading-tight text-muted-foreground">
              <span title="Mức giảm điểm khi xoá riêng path này">−{fmt(p.drop, 3)}</span>
              <span title="Ngân sách cạnh mà path này được chọn">k∈{`{${p.budgets.join(",")}}`}</span>
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function FilterBar({ value, onChange }: { value: Filter; onChange: (v: Filter) => void }) {
  return (
    <ToggleGroup type="single" value={value} onValueChange={(v) => v && onChange(v as Filter)}>
      <ToggleGroupItem value="all">Tất cả</ToggleGroupItem>
      <ToggleGroupItem value="match">Khớp ID</ToggleGroupItem>
      <ToggleGroupItem value="mismatch">Khác ID</ToggleGroupItem>
    </ToggleGroup>
  );
}

const keep = (f: Filter) => (c: { match: boolean }) => f === "all" || (f === "match") === c.match;

export function XaiCases() {
  const ds = useData();
  const { survey, direct } = ds.results.xai;
  const [f1, setF1] = useState<Filter>("all");
  const [f2, setF2] = useState<Filter>("all");
  return (
    <div className="space-y-12">
      <Section title="10 caption của lượt khảo sát, seed 0, 3 cạnh"
        description="Năm trường hợp ảnh đứng đầu trùng ID ảnh chuẩn và năm trường hợp khác ID. Nhãn liệt kê các cạnh contains được chọn để giải thích ảnh đứng đầu; số bên phải là mức giảm điểm khi chỉ xoá cạnh đó. “Khác ID” là phân nhóm theo đáp án benchmark, không phải phán quyết ảnh sai về ngữ nghĩa."
        aside={<FilterBar value={f1} onChange={setF1} />}>
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-5">
          {survey.cases.filter(keep(f1)).map((c) => <SurveyCard key={`${c.dataset}${c.id}`} c={c} />)}
        </div>
        <p className="max-w-[82ch] text-[13px] leading-relaxed text-muted-foreground">
          Các nhãn cho thấy nguồn điểm của ảnh được chọn (object nổi bật của câu), nhưng không xác nhận số lượng, hành động hay quan hệ không gian mà câu yêu cầu,
          ví dụ “đen trắng”, “giữa các xe” hay “mang vali”.
        </p>
        <SourceNote>{survey.run}/analysis/case_studies_10.csv · {"{vg,psg}"}_seed0_explanations.json · graph_inputs/*/graph_extra_cn/labels.json</SourceNote>
      </Section>

      <Section title="10 query của lượt truy vấn trực tiếp, seed 0: rà ảnh"
        description="Năm query có ảnh đứng đầu trùng ID và năm khác ID, lấy từ 34 query direct đã duyệt. Path: concept trong câu ≡ label của graph —contains→ ảnh top-1; số bên phải là mức giảm điểm khi xoá riêng path đó, k là các ngân sách cạnh mà path được chọn. Với năm ảnh khác ID, nhóm xem ảnh top-1 cạnh ảnh chuẩn và câu query rồi chấm theo thang hỗ trợ / mâu thuẫn / không chắc."
        aside={<FilterBar value={f2} onChange={setF2} />}>
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-5">
          {direct.cases.filter(keep(f2)).map((c) => <DirectCard key={`${c.dataset}${c.id}`} c={c} />)}
        </div>
        <p className="max-w-[82ch] text-[13px] leading-relaxed text-muted-foreground">
          Cả {direct.cases.filter((c) => c.retrieved_relevance === "supported").length}/{direct.cases.length} ảnh đứng đầu được chấm phù hợp với query, nên đo bằng khớp ID có thể đánh giá thấp sự phù hợp ngữ nghĩa.
          Tuy vậy chỉ có năm ảnh khác ID được chấm, chọn có phân tầng, nhãn là kết quả thảo luận chung và người chấm biết ảnh nào do model trả về: không dùng để ước lượng độ chính xác trên toàn bộ 34 query.
          Hai bộ mười trường hợp phục vụ hai phân tích khác nhau và không cộng gộp.
        </p>
        <SourceNote>{direct.run}/analysis/case_studies_10.csv · semantic_case_review.csv · paths.jsonl</SourceNote>
      </Section>
    </div>
  );
}
