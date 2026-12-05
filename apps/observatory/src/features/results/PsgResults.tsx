import { useMemo } from "react";
import { useData } from "@/data/DataProvider";
import type { PsgModel } from "@/data/types";
import { ADAPTER_ID, BASELINE_ID, BEST_ID, modelColor } from "@/lib/models";
import { fmt, fmtInt, fmtStat } from "@/lib/format";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Section, SourceNote, Stat } from "@/components/common";
import { MetricBars } from "@/components/charts/MetricBars";
import { GroupedBars } from "@/components/charts/GroupedBars";
import { COLORS } from "@/components/charts/theme";

export const PSG_BEST = "psg_qa_cn";
const PSG_ADAPTER = "psg_qa_ablation_no_edge";

/** Same configuration on both datasets (VG id, PSG id). VG "graph" = best ConceptNet config (SAGE), PSG = best (GAT). */
const PAIRS: [string, string, string][] = [
  ["CLIP", BASELINE_ID, "psg_clip"],
  ["Adapter (no edge)", ADAPTER_ID, PSG_ADAPTER],
  ["contains only", "vg_qa_ablation_no_rel", "psg_qa_ablation_no_rel"],
  ["contains + sg_rel", "vg_qa", "psg_qa"],
  ["Graph cao nhất (CN)", BEST_ID, PSG_BEST],
  ["Edge shuffle (CN)", "vg_qa_cn_shuffle", "psg_qa_cn_shuffle"],
];

export function PsgResults() {
  const ds = useData();
  const psg = ds.results.psg;
  const byId = useMemo(() => new Map(psg.models.map((m) => [m.id, m])), [psg]);
  const full = (id: string) => byId.get(id)!.official.full.MRR!;
  const sorted = [...psg.models].sort((a, b) => (b.official.full.MRR?.mean ?? 0) - (a.official.full.MRR?.mean ?? 0));
  const color = (m: PsgModel) => modelColor({ ...m, hasRanks: false });
  const nInd = ds.results.groups.psg.n;
  const both = PAIRS.map(([name, vg, p]) => ({ cfg: name, "VG ∩ COCO": ds.modelById.get(vg)!.official.full.MRR!.mean, "PSG ∩ COCO": full(p).mean }));

  return (
    <div className="space-y-8">
      <section className="grid grid-cols-2 gap-x-8 gap-y-6 border-y py-6 md:grid-cols-4">
        <Stat label="CLIP (PSG)" value={fmt(full("psg_clip").mean)} sub="MRR toàn pool · tất định" />
        <Stat label="Adapter (no edge)" value={fmt(full(PSG_ADAPTER).mean)} sub={`± ${fmt(full(PSG_ADAPTER).std)} · 3 seed`} />
        <Stat label="Cấu hình cao nhất" tone="primary" value={fmt(full(PSG_BEST).mean)} sub={`± ${fmt(full(PSG_BEST).std)} · contains + sg_rel + CN`} />
        <Stat label="Edge shuffle" tone="bad" value={fmt(full("psg_qa_cn_shuffle").mean)} sub={`thấp hơn Adapter ${fmt(full(PSG_ADAPTER).mean - full("psg_qa_cn_shuffle").mean)}`} />
      </section>

      <Section title="Panoptic Scene Graph ∩ MS-COCO: kết luận có lặp lại không?"
        description={`Cùng pipeline, chạy lại trên bộ thứ hai: ${fmtInt(psg.n_images)} ảnh test, ${fmtInt(psg.n_queries)} query; ${fmtInt(nInd.indirect)} query (${fmt((100 * nInd.indirect) / nInd.all, 0)} %) là indirect. 8 cấu hình × 3 seed, GNN = GAT. Đường đứt = CLIP.`}>
        <div className="grid gap-6 lg:grid-cols-[1.2fr_1fr]">
          <div className="panel p-4">
            <MetricBars domain={[58, 66]} reference={full("psg_clip").mean} referenceLabel="CLIP"
              data={sorted.map((m) => ({ name: m.short, value: m.official.full.MRR!.mean, std: m.official.full.MRR!.std, color: color(m) }))} />
          </div>
          <div className="space-y-3 text-[13px] leading-relaxed">
            <p><span className="font-medium text-good">Graph vẫn có ích.</span> Mọi biến thể có edge vượt Adapter {fmt(full("psg_qa").mean - full(PSG_ADAPTER).mean)}–{fmt(full(PSG_BEST).mean - full(PSG_ADAPTER).mean)} MRR (3 seed).</p>
            <p><span className="font-medium text-bad">Edge shuffle tụt dưới mốc.</span> Cả hai bản shuffle ({fmt(full("psg_qa_ablation_shuffle").mean)}, {fmt(full("psg_qa_cn_shuffle").mean)}) thấp hơn Adapter {fmt(full(PSG_ADAPTER).mean)}: model dùng nội dung edge.</p>
            <p><span className="font-medium text-warn">Relation vẫn không phải nguồn tăng.</span> Dù {fmt((100 * nInd.indirect) / nInd.all, 0)} % query là indirect, chỉ contains ({fmt(full("psg_qa_ablation_no_rel").mean)}) đã ngang các cấu hình có sg_rel / ConceptNet (chênh ≤ {fmt(Math.max(...["psg_qa", "psg_qa_cn", "psg_qa_cn_no_sg"].map((id) => Math.abs(full(id).mean - full("psg_qa_ablation_no_rel").mean))))}).</p>
          </div>
        </div>
      </Section>

      <Section title="Hai bộ dữ liệu, cùng cấu hình" description="MRR toàn pool test, mean 3 seed. “Graph cao nhất (CN)”: VG = contains + ConceptNet (SAGE), PSG = contains + sg_rel + ConceptNet (GAT). Hai bộ có gallery khác nhau nên chỉ so hình dạng, không so trị tuyệt đối.">
        <div className="panel p-4">
          <GroupedBars xKey="cfg" data={both} domain={[58, 66]} height={280}
            series={[{ key: "VG ∩ COCO", label: "VG ∩ COCO", color: COLORS.primary }, { key: "PSG ∩ COCO", label: "PSG ∩ COCO", color: COLORS.flow }]} />
        </div>
      </Section>

      <Section title="Bảng đầy đủ PSG" description="Toàn pool: mean ± std 3 seed (std quần thể, như tools/psg_table.py). Gallery 1K: mean ± std theo seed; direct / indirect là MRR 1K. Seed 0 (ranks): MRR tính lại từ rank từng query, khớp file kết quả.">
        <div className="panel">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Cấu hình</TableHead>
                <TableHead className="text-right">MRR toàn pool</TableHead>
                <TableHead className="text-right">R@1 toàn pool</TableHead>
                <TableHead className="text-right">MRR 1K</TableHead>
                <TableHead className="text-right">Direct</TableHead>
                <TableHead className="text-right">Indirect</TableHead>
                <TableHead className="text-right">α*</TableHead>
                <TableHead className="text-right">Seed 0 (ranks)</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {sorted.map((m) => (
                <TableRow key={m.id}>
                  <TableCell>
                    <div className="flex items-center gap-2 whitespace-nowrap" title={m.desc}>
                      <span className="inline-block h-2 w-2 shrink-0 rounded-full" style={{ background: color(m) }} />{m.name}
                      {m.id === PSG_BEST && <Badge>cao nhất</Badge>}
                    </div>
                  </TableCell>
                  <TableCell className="whitespace-nowrap text-right font-mono">{fmtStat(m.official.full.MRR)}</TableCell>
                  <TableCell className="whitespace-nowrap text-right font-mono">{fmtStat(m.official.full["R@1"])}</TableCell>
                  <TableCell className="whitespace-nowrap text-right font-mono">{fmtStat(m.official.test1k.MRR)}</TableCell>
                  <TableCell className="text-right font-mono">{fmt(m.official.groups1k.direct?.MRR?.mean)}</TableCell>
                  <TableCell className="text-right font-mono">{fmt(m.official.groups1k.indirect?.MRR?.mean)}</TableCell>
                  <TableCell className="text-right font-mono">{fmt(m.official.alpha, 2)}</TableCell>
                  <TableCell className="text-right font-mono text-muted-foreground">{fmt(m.seed0FullMRR)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
        <SourceNote>{ds.meta.sources.psg}</SourceNote>
      </Section>
    </div>
  );
}
