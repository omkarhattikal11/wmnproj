import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

// Loosely typed on purpose: @types/plotly.js lags behind plotly.js (waterfall, nbinsx, yaxis2…).
type Props = {
  data: object[];
  layout?: Record<string, any>;
  height?: number;
};

const BASE: Partial<Plotly.Layout> = {
  margin: { l: 56, r: 20, t: 30, b: 56 },
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "#ffffff",
  font: { family: "Inter, system-ui, sans-serif", size: 12, color: "#1e293b" },
  legend: { orientation: "h", y: -0.3 },
  xaxis: { gridcolor: "#e2e8f0", zerolinecolor: "#cbd5e1" },
  yaxis: { gridcolor: "#e2e8f0", zerolinecolor: "#cbd5e1" },
};

/** Thin wrapper around plotly.js (no extra React binding needed). */
export default function Plot({ data, layout, height = 340 }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    const merged: Partial<Plotly.Layout> = {
      ...BASE,
      ...layout,
      height,
      xaxis: { ...BASE.xaxis, ...(layout?.xaxis ?? {}) },
      yaxis: { ...BASE.yaxis, ...(layout?.yaxis ?? {}) },
    };
    Plotly.react(ref.current, data as Plotly.Data[], merged as Partial<Plotly.Layout>, { responsive: true, displaylogo: false });
  }, [data, layout, height]);
  useEffect(() => {
    const el = ref.current;
    return () => { if (el) Plotly.purge(el); };
  }, []);
  return <div ref={ref} className="plot" />;
}
