"""View A (scaffold): ranked subgroups with held-out excess disagreement and
95% bootstrap CIs, as an anywidget rendered with D3. Clicking a row sets
`selected`, which views B and D will listen to."""
import anywidget
import traitlets

_ESM = """
import * as d3 from "https://cdn.jsdelivr.net/npm/d3@7.9.0/+esm";

function render({ model, el }) {
  const draw = () => {
    el.innerHTML = "";
    const rows = model.get("rows");
    const W = 640, rowH = 22, M = {l: 320, r: 20, t: 24, b: 30};
    const H = M.t + M.b + rowH * rows.length;
    const svg = d3.select(el).append("svg").attr("width", W).attr("height", H)
      .style("font", "12px sans-serif");
    const lo = d3.min(rows, d => d.ci_lo), hi = d3.max(rows, d => d.ci_hi);
    const x = d3.scaleLinear().domain([Math.min(0, lo), hi]).nice()
      .range([M.l, W - M.r]);
    const y = (i) => M.t + i * rowH + rowH / 2;

    svg.append("g").attr("transform", `translate(0,${H - M.b})`)
      .call(d3.axisBottom(x).ticks(5));
    svg.append("line").attr("x1", x(0)).attr("x2", x(0))
      .attr("y1", M.t).attr("y2", H - M.b).attr("stroke", "#999")
      .attr("stroke-dasharray", "3,3");

    const g = svg.selectAll("g.row").data(rows).join("g").attr("class", "row")
      .style("cursor", "pointer")
      .on("click", (_, d) => { model.set("selected", d.subgroup); model.save_changes(); });
    g.append("text").attr("x", M.l - 8).attr("y", (d, i) => y(i)).attr("dy", "0.35em")
      .attr("text-anchor", "end").text(d => `${d.subgroup} (n=${d.n_val})`)
      .attr("font-weight", d => d.subgroup === model.get("selected") ? "bold" : null);
    g.append("line").attr("x1", d => x(d.ci_lo)).attr("x2", d => x(d.ci_hi))
      .attr("y1", (d, i) => y(i)).attr("y2", (d, i) => y(i))
      .attr("stroke", d => d.ci_lo > 0 ? "#c0392b" : "#7f8c8d").attr("stroke-width", 2);
    g.append("circle").attr("cx", d => x(d.excess_val)).attr("cy", (d, i) => y(i))
      .attr("r", 4).attr("fill", d => d.ci_lo > 0 ? "#c0392b" : "#7f8c8d");
    svg.append("text").attr("x", M.l).attr("y", 14)
      .text("Excess disagreement on held-out patients (95% CI)");
  };
  draw();
  model.on("change:rows", draw);
  model.on("change:selected", draw);
}
export default { render };
"""


class SubgroupView(anywidget.AnyWidget):
    _esm = _ESM
    rows = traitlets.List([]).tag(sync=True)
    selected = traitlets.Unicode("").tag(sync=True)

    @classmethod
    def from_validation(cls, val_df):
        cols = ["subgroup", "n_val", "excess_val", "ci_lo", "ci_hi"]
        return cls(rows=val_df.dropna(subset=["excess_val"])[cols].to_dict("records"))
