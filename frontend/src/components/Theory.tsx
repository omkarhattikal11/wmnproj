import { ReactNode, useState } from "react";
import Tex from "./Tex";

/** A collapsible "background" panel that explains the theory behind a result. */
export function Theory({ title, children, open = true, tag }: { title: string; children: ReactNode; open?: boolean; tag?: string }) {
  const [isOpen, setOpen] = useState(open);
  return (
    <section className={`theory ${isOpen ? "open" : ""}`}>
      <button className="theory-head" onClick={() => setOpen(!isOpen)}>
        <span className="theory-icon">📘</span>
        <span className="theory-title">{title}</span>
        {tag && <span className="theory-tag">{tag}</span>}
        <span className="chev">{isOpen ? "▾" : "▸"}</span>
      </button>
      {isOpen && <div className="theory-body">{children}</div>}
    </section>
  );
}

/** Table explaining each symbol of an equation. */
export function Symbols({ rows }: { rows: [string, string, string?][] }) {
  return (
    <table className="symbols">
      <tbody>
        {rows.map(([sym, meaning, value]) => (
          <tr key={sym}>
            <td className="sym"><Tex>{sym}</Tex></td>
            <td>{meaning}</td>
            <td className="val">{value ?? ""}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** One numbered step of a calculation: equation, the same equation with live numbers, and a note. */
export function Step({ n, title, formula, live, note }: { n: number; title: string; formula: string; live?: string; note?: ReactNode }) {
  return (
    <div className="step">
      <div className="step-num">{n}</div>
      <div className="step-body">
        <div className="step-title">{title}</div>
        <Tex block>{formula}</Tex>
        {live && <div className="step-live"><Tex block>{live}</Tex></div>}
        {note && <div className="step-note">{note}</div>}
      </div>
    </div>
  );
}

/** A plain-language interpretation box ("what this tells you"). */
export function Insight({ children, tone = "info" }: { children: ReactNode; tone?: "info" | "good" | "bad" }) {
  return <div className={`insight ${tone}`}><strong>What this tells you: </strong>{children}</div>;
}

export function Kpi({ label, value, sub, tone }: { label: string; value: string; sub?: string; tone?: "good" | "bad" }) {
  return (
    <div className={`kpi ${tone ?? ""}`}>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      {sub && <div className="kpi-sub">{sub}</div>}
    </div>
  );
}

export const f = (v: number | null | undefined, d = 1) => (v === null || v === undefined || !Number.isFinite(v) ? "—" : v.toFixed(d));
