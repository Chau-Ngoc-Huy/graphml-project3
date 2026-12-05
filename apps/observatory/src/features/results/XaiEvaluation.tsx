import { AlertTriangle } from "lucide-react";
import { useData } from "@/data/DataProvider";
import type { XaiRow } from "@/data/types";
import { fmt } from "@/lib/format";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { InfoTip, Section, SourceNote } from "@/components/common";
import { GroupedBars } from "@/components/charts/GroupedBars";
import { CIPlot } from "@/components/charts/CIPlot";
import { COLORS } from "@/components/charts/theme";

const DS = { vg: "VG ∩ COCO", psg: "PSG ∩ COCO" } as const;
const n = (r: XaiRow, k: string) => Number(r[k]);
const pct = (x: number, d = 1) => `${fmt(100 * x, d)} %`;
const order = (a: XaiRow, b: XaiRow) => (a.dataset === b.dataset ? 0 : a.dataset === "vg" ? -1 : 1);

export function XaiEvaluation() {
  const ds = useData();
  const { survey, direct } = ds.results.xai;
  const sOverall = [...survey.overall].sort(order);
  const sCI = new Map(survey.ci.map((r) => [`${r.dataset}:${r.k}`, r]));
  const dCov = [...direct.coverage].sort(order);
  const dCI = new Map(direct.ci.map((r) => [`${r.dataset}:${r.budget}`, r]));
  const nq = direct.protocol.selected_query_ids;

  return (
    <div className="space-y-10">
      <div className="max-w-[82ch] space-y-3 text-[13px] leading-relaxed text-muted-foreground">
        <p>
          Câu hỏi: cạnh được chọn để giải thích ảnh đứng đầu có thật sự ảnh hưởng đến điểm của QA-Graph không? Mỗi phép can thiệp xoá cạnh khỏi graph,
          chạy lại model trên đúng 100 ảnh candidate rồi đo mức giảm điểm của ảnh đó.
        </p>
        <div className="grid gap-2 rounded-lg border bg-surface p-4 font-mono text-[12px] text-foreground md:grid-cols-2">
          <div>d<sub>E</sub> = s(q,i;G) − s(q,i;G∖E) <span className="font-sans text-muted-foreground">mức giảm khi xoá cạnh giải thích</span></div>
          <div>F = d<sub>E</sub> − mean<sub>b</sub> d<sub>R<sub>b</sub></sub> <span className="font-sans text-muted-foreground">fidelity advantage so với đối chứng</span></div>
          <div>S = 1 − |E| / |E<sub>eligible</sub>| <span className="font-sans text-muted-foreground">sparsity</span></div>
          <div>V<sub>str</sub> = |E<sub>valid</sub>| / |E| <span className="font-sans text-muted-foreground">validity cấu trúc</span></div>
        </div>
        <p className="flex items-start gap-2 text-warn">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          Hai lượt dưới đây dùng tập query, đối chứng và ngân sách cạnh khác nhau: không gộp số của chúng thành một ước lượng chung. Mức giảm điểm thuộc thang của tổng hai z-score, không phải % hay MRR; thang của VG và PSG khác nhau.
        </p>
      </div>

      <Section title="Lượt 1 · khảo sát: 12 caption mỗi bộ × 3 seed"
        description={`Caption chọn theo nhóm query và kết quả seed 0 (thành công / thất bại). Ngân sách 1, 3, 5 cạnh; đối chứng = 20 tập cạnh ngẫu nhiên cùng loại, cùng số cạnh. Run ${survey.run}.`}>
        <div className="grid gap-6 lg:grid-cols-2">
          {(["vg", "psg"] as const).map((d) => (
            <div key={d} className="panel p-4">
              <div className="mb-2 text-xs font-medium text-muted-foreground">{DS[d]}: mức giảm điểm ảnh đứng đầu</div>
              <GroupedBars xKey="k" height={220}
                data={sOverall.filter((r) => r.dataset === d).map((r) => ({ k: `${r.requested_k} cạnh`, "Xoá cạnh giải thích": n(r, "final_drop"), "Xoá cạnh ngẫu nhiên": n(r, "random_drop") }))}
                series={[{ key: "Xoá cạnh giải thích", label: "Xoá cạnh giải thích", color: COLORS.primary }, { key: "Xoá cạnh ngẫu nhiên", label: "Xoá cạnh ngẫu nhiên", color: COLORS.muted }]} />
            </div>
          ))}
        </div>
        <div className="panel">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Bộ</TableHead>
                <TableHead className="text-right">Cạnh</TableHead>
                <TableHead className="text-right">n</TableHead>
                <TableHead className="text-right">d<sub>E</sub></TableHead>
                <TableHead className="text-right">d<sub>R</sub></TableHead>
                <TableHead className="text-right">Fidelity advantage [CI95]</TableHead>
                <TableHead className="text-right">Top-1 đổi</TableHead>
                <TableHead className="text-right">Ảnh chuẩn lên hạng</TableHead>
                <TableHead className="text-right">Sparsity</TableHead>
                <TableHead className="text-right">V<sub>str</sub></TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {sOverall.map((r) => {
                const ci = sCI.get(`${r.dataset}:${r.requested_k}`)!;
                return (
                  <TableRow key={`${r.dataset}${r.requested_k}`} className={r.requested_k === 3 ? "bg-primary/5" : undefined}>
                    <TableCell className="whitespace-nowrap">{DS[r.dataset as "vg"]}</TableCell>
                    <TableCell className="text-right font-mono">{r.requested_k}</TableCell>
                    <TableCell className="text-right font-mono">{r.n}</TableCell>
                    <TableCell className="text-right font-mono">{fmt(n(r, "final_drop"), 3)}</TableCell>
                    <TableCell className="text-right font-mono text-muted-foreground">{fmt(n(r, "random_drop"), 3)}</TableCell>
                    <TableCell className="whitespace-nowrap text-right font-mono">{fmt(n(ci, "mean_advantage"), 3)} <span className="text-xs text-muted-foreground">[{fmt(n(ci, "bootstrap_low"), 3)}; {fmt(n(ci, "bootstrap_high"), 3)}]</span></TableCell>
                    <TableCell className="text-right font-mono">{Math.round(n(r, "top1_changed") * n(r, "n"))}/{r.n}</TableCell>
                    <TableCell className="text-right font-mono">{Math.round(n(r, "gt_improved") * n(r, "n"))}/{r.n}</TableCell>
                    <TableCell className="text-right font-mono">{fmt(n(r, "sparsity_pct"), 1)} %</TableCell>
                    <TableCell className="text-right font-mono">{pct(n(r, "structural_validity"), 0)}</TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </div>
        <p className="max-w-[82ch] text-[13px] leading-relaxed text-muted-foreground">
          Advantage dương ở mọi ngân sách trên cả hai bộ. Nhưng làm yếu ảnh đứng đầu không bảo đảm ảnh chuẩn được đưa lên: ở 3 cạnh, ảnh chuẩn chỉ lên hạng trong{" "}
          {sOverall.filter((r) => r.requested_k === 3).map((r) => `${Math.round(n(r, "gt_improved") * n(r, "n"))}/${r.n} trường hợp ${r.dataset === "vg" ? "VG" : "PSG"}`).join(" và ")}.
          Validity cấu trúc 100 % là kiểm tra lược đồ (cạnh tồn tại, đúng kiểu đỉnh và chiều), không phải xác nhận bằng mắt.
        </p>
        <SourceNote>{survey.run}/analysis/overall.csv · advantage_bootstrap_ci.csv (CI bootstrap theo caption)</SourceNote>
      </Section>

      <Section title={`Lượt 2 · truy vấn trực tiếp đã duyệt: ${nq.vg.length + nq.psg.length} query (${nq.vg.length} VG, ${nq.psg.length} PSG) × 3 seed`}
        description="40 ứng viên được khoá trước khi chạy XAI; nhóm xem ảnh chuẩn cạnh câu query và chỉ giữ câu có ảnh chuẩn được chấm “hỗ trợ” và thật sự thuộc nhóm direct. Ngân sách 1, 2, 3 cạnh; đối chứng = các cạnh object khác của chính ảnh đó.">
        <div className="grid gap-6 lg:grid-cols-[1fr_1.3fr]">
          <div className="panel p-4">
            <div className="mb-2 flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
              Fidelity advantage, CI95 bootstrap theo query
              <InfoTip text="Các seed của cùng một query nằm chung một cụm khi bootstrap. Chỉ tính trên trường hợp có đối chứng." />
            </div>
            <CIPlot valueLabel="Advantage (CI95)" digits={3} labelWidth={110}
              data={dCov.map((r) => { const ci = dCI.get(`${r.dataset}:${r.budget}`)!; return { name: `${r.dataset === "vg" ? "VG" : "PSG"} · ${r.budget} cạnh`, delta: n(ci, "advantage_mean"), lo: n(ci, "advantage_ci_low"), hi: n(ci, "advantage_ci_high") }; })} />
          </div>
          <div className="panel">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Bộ</TableHead>
                  <TableHead className="text-right">Cạnh</TableHead>
                  <TableHead className="text-right">Có giải thích</TableHead>
                  <TableHead className="text-right">Có đối chứng</TableHead>
                  <TableHead className="text-right">Advantage [CI95]</TableHead>
                  <TableHead className="text-right">Sparsity</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {dCov.map((r) => {
                  const ci = dCI.get(`${r.dataset}:${r.budget}`)!;
                  return (
                    <TableRow key={`${r.dataset}${r.budget}`}>
                      <TableCell className="whitespace-nowrap">{DS[r.dataset as "vg"]}</TableCell>
                      <TableCell className="text-right font-mono">{r.budget}</TableCell>
                      <TableCell className="text-right font-mono">{Math.round(n(r, "selected_path_rate") * n(r, "n_cases"))}/{r.n_cases}</TableCell>
                      <TableCell className="text-right font-mono">{r.matched_cases}/{r.n_cases}</TableCell>
                      <TableCell className="whitespace-nowrap text-right font-mono">{fmt(n(ci, "advantage_mean"), 3)} <span className="text-xs text-muted-foreground">[{fmt(n(ci, "advantage_ci_low"), 3)}; {fmt(n(ci, "advantage_ci_high"), 3)}]</span></TableCell>
                      <TableCell className="text-right font-mono">{fmt(100 * n(r, "mean_sparsity"), 1)} %</TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </div>
        </div>
        <ul className="max-w-[82ch] list-disc space-y-1.5 pl-5 text-[13px] leading-relaxed text-muted-foreground">
          <li>Ba trường hợp VG không có giải thích đều thuộc cùng một query ở ba seed, vẫn nằm trong mẫu số. Ba trường hợp PSG ở 3 cạnh thiếu tập đối chứng độc lập nên không được tính advantage (không gán bằng 0).</li>
          <li>Advantage là thống kê có điều kiện: bộ giải thích đã chọn cạnh theo chính mức giảm điểm, nên đối chứng này không phải kiểm định độc lập về độ đúng ngữ nghĩa.</li>
          <li>Ở lượt khảo sát, 3 cạnh: {survey.edge_mix.vg.label_image}/{survey.edge_mix.vg.edges} cạnh VG và {survey.edge_mix.psg.label_image}/{survey.edge_mix.psg.edges} cạnh PSG là cạnh label → ảnh (contains); chỉ có {survey.edge_mix.vg.paths_len2} và {survey.edge_mix.psg.paths_len2} path dài hai cạnh. Giải thích chủ yếu cho thấy model dựa vào tín hiệu object.</li>
        </ul>
        <SourceNote>{direct.run}/analysis/coverage.csv · cluster_bootstrap_ci.csv · protocol.json</SourceNote>
      </Section>
    </div>
  );
}
