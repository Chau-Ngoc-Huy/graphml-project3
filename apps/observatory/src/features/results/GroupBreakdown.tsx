import { useState } from "react";
import { useData } from "@/data/DataProvider";
import type { GroupKey } from "@/data/types";
import { fmt, fmtInt } from "@/lib/format";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Delta, Section, SourceNote } from "@/components/common";
import { CIPlot } from "@/components/charts/CIPlot";

const GROUPS: [GroupKey, string][] = [["all", "Tất cả"], ["direct", "Direct"], ["indirect", "Indirect"]];

export function DatasetToggle({ value, onChange }: { value: "vg" | "psg"; onChange: (v: "vg" | "psg") => void }) {
  return (
    <ToggleGroup type="single" value={value} onValueChange={(v) => v && onChange(v as "vg" | "psg")}>
      <ToggleGroupItem value="vg">VG ∩ COCO</ToggleGroupItem>
      <ToggleGroupItem value="psg">PSG ∩ COCO</ToggleGroupItem>
    </ToggleGroup>
  );
}

/** Paired bootstrap Δ MRR vs Adapter (no edge), split by query group; seed 0, full test pool. */
export function GroupBreakdown() {
  const ds = useData();
  const [d, setD] = useState<"vg" | "psg">("vg");
  const g = ds.results.groups[d];
  const rows = g.rows.filter((r) => r.vs_adapter);
  const rel = g.relations_vs_contains;
  return (
    <div className="space-y-8">
      <Section title="Graph giúp nhóm query nào?"
        description={`Δ MRR so với Adapter (no edge), paired bootstrap theo query, seed 0, toàn pool test. ${d === "vg" ? "VG" : "PSG"}: ${fmtInt(g.n.direct)} direct, ${fmtInt(g.n.indirect)} indirect trên ${fmtInt(g.n.all)} query. Xanh: CI95 nằm hẳn bên phải 0.`}
        aside={<DatasetToggle value={d} onChange={setD} />}>
        <div className="grid gap-4 xl:grid-cols-3">
          {GROUPS.map(([k, label]) => (
            <div key={k} className="panel p-4">
              <div className="mb-2 text-xs font-medium text-muted-foreground">{label} <span className="font-mono">(n = {fmtInt(g.n[k])})</span></div>
              <CIPlot labelWidth={150} data={rows.map((r) => ({ name: r.name, delta: r.vs_adapter![k].delta, lo: r.vs_adapter![k].ci95[0], hi: r.vs_adapter![k].ci95[1] }))} />
            </div>
          ))}
        </div>
      </Section>
      <div className="panel">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Cấu hình (seed 0)</TableHead>
                {GROUPS.map(([k, l]) => <TableHead key={k} className="text-right">MRR {l.toLowerCase()}</TableHead>)}
                {GROUPS.map(([k, l]) => <TableHead key={`d${k}`} className="text-right">Δ {l.toLowerCase()} [CI95]</TableHead>)}
              </TableRow>
            </TableHeader>
            <TableBody>
              {g.rows.map((r) => (
                <TableRow key={r.name}>
                  <TableCell className="whitespace-nowrap">{r.name}</TableCell>
                  {GROUPS.map(([k]) => <TableCell key={k} className="text-right font-mono">{fmt(r.MRR[k])}</TableCell>)}
                  {GROUPS.map(([k]) => (
                    <TableCell key={`d${k}`} className="whitespace-nowrap text-right font-mono text-xs">
                      {r.vs_adapter ? <><Delta value={r.vs_adapter[k].delta} /> <span className="text-muted-foreground">[{fmt(r.vs_adapter[k].ci95[0])}; {fmt(r.vs_adapter[k].ci95[1])}]</span></> : <span className="text-muted-foreground">mốc</span>}
                    </TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
      </div>
      <Section title="Edge label–label có thêm gì so với chỉ contains?"
        description={`Hiệu ghép cặp (cấu hình − contains only), seed 0, toàn pool. Các dòng cùng GNN (GAT)${d === "vg" ? "; dòng cuối là cấu hình cao nhất (SAGE), nên lẫn cả hiệu ứng kiến trúc" : ""}.`}>
        <div className="panel">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>So sánh</TableHead>
                {GROUPS.map(([k, l]) => <TableHead key={k} className="text-right">Δ {l.toLowerCase()} [CI95] · p</TableHead>)}
              </TableRow>
            </TableHeader>
            <TableBody>
              {[...g.same_gnn, ...(g.same_gnn.some((s) => s.name === rel.name) ? [] : [rel])].map((s) => (
                <TableRow key={s.name}>
                  <TableCell className="whitespace-nowrap">{s.name}</TableCell>
                  {GROUPS.map(([k]) => (
                    <TableCell key={k} className="whitespace-nowrap text-right font-mono text-xs">
                      <Delta value={s.vs[k].delta} /> <span className="text-muted-foreground">[{fmt(s.vs[k].ci95[0])}; {fmt(s.vs[k].ci95[1])}] · {fmt(s.vs[k].p_value, 3)}</span>
                    </TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
        <p className="max-w-[82ch] text-[13px] leading-relaxed text-muted-foreground">
          {d === "vg"
            ? "Trên VG, mức tăng so với Adapter tập trung ở query direct. Thêm edge relation chuyển một phần nhỏ lợi ích sang nhóm indirect nhưng giảm ở nhóm direct, nên tổng chỉ tăng tối đa 0,26 MRR khi cùng GAT."
            : "Trên PSG, nhóm indirect có tăng so với Adapter, nhưng chỉ contains đã đủ: thêm sg_rel / ConceptNet không đổi kết quả (CI95 chứa 0)."}
        </p>
      </Section>
      <SourceNote>{ds.meta.sources.groups}</SourceNote>
    </div>
  );
}
