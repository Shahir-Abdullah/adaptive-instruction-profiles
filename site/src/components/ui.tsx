import { useState, type ReactNode } from "react";

export function Card({ title, children, actions, className = "" }: { title?: ReactNode; children: ReactNode; actions?: ReactNode; className?: string }) {
  return (
    <section className={`rounded-xl border border-black/10 bg-white p-4 shadow-sm dark:border-white/10 dark:bg-[#191919] sm:p-5 ${className}`}>
      {(title || actions) && (
        <div className="mb-3 flex items-center justify-between gap-2">
          {title && <h3 className="text-base font-semibold">{title}</h3>}
          {actions && <div className="flex gap-2 print:hidden">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function Explain({ children, label = "How is this calculated?" }: { children: ReactNode; label?: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mt-3 text-sm print:hidden">
      <button onClick={() => setOpen(!open)} className="text-accent hover:underline dark:text-accent-dark" aria-expanded={open}>
        {open ? "▾" : "▸"} {label}
      </button>
      {open && <div className="mt-2 space-y-2 rounded-lg bg-black/[0.03] p-3 text-[#444] dark:bg-white/[0.05] dark:text-[#bbb]">{children}</div>}
    </div>
  );
}

export function Button({ children, onClick, active = false, small = false }: { children: ReactNode; onClick?: () => void; active?: boolean; small?: boolean }) {
  return (
    <button
      onClick={onClick}
      className={`rounded-full border ${small ? "px-3 py-1 text-xs" : "px-3.5 py-1.5 text-sm"} transition-colors ${
        active
          ? "border-accent bg-accent/10 font-semibold text-accent dark:border-accent-dark dark:text-accent-dark"
          : "border-black/15 hover:bg-black/5 dark:border-white/15 dark:hover:bg-white/10"
      }`}
    >
      {children}
    </button>
  );
}

export function Segmented<T extends string | number>({ options, value, onChange, label }: { options: { value: T; label: string }[]; value: T; onChange: (v: T) => void; label?: string }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label={label}>
      {label && <span className="mr-1 text-xs text-[#666] dark:text-[#9c9c9c]">{label}</span>}
      {options.map((o) => (
        <Button key={String(o.value)} small active={o.value === value} onClick={() => onChange(o.value)}>{o.label}</Button>
      ))}
    </div>
  );
}

export function Slider({ label, value, min, max, step, onChange, format }: { label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; format?: (v: number) => string }) {
  return (
    <label className="block">
      <div className="flex justify-between text-sm">
        <span className="text-[#444] dark:text-[#bbb]">{label}</span>
        <span className="font-medium tabular-nums">{format ? format(value) : value}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className="w-full accent-[#257de0]" />
    </label>
  );
}

export function Select<T extends string | number>({ label, value, options, onChange }: { label: string; value: T; options: { value: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <label className="flex items-center justify-between gap-3 text-sm">
      <span className="text-[#444] dark:text-[#bbb]">{label}</span>
      <select
        value={String(value)}
        onChange={(e) => {
          const o = options.find((x) => String(x.value) === e.target.value);
          if (o) onChange(o.value);
        }}
        className="max-w-[60%] rounded-md border border-black/15 bg-white px-2 py-1 dark:border-white/15 dark:bg-[#222]"
      >
        {options.map((o) => <option key={String(o.value)} value={String(o.value)}>{o.label}</option>)}
      </select>
    </label>
  );
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="rounded-xl border border-black/10 bg-white p-4 dark:border-white/10 dark:bg-[#191919]">
      <div className="text-xs uppercase tracking-wide text-[#666] dark:text-[#9c9c9c]">{label}</div>
      <div className="mt-1 text-2xl font-semibold">{value}</div>
      {sub && <div className="mt-1 text-xs text-[#666] dark:text-[#9c9c9c]">{sub}</div>}
    </div>
  );
}

export function Loading({ error }: { error?: string | null }) {
  return <div className="p-8 text-center text-sm text-[#666]">{error ? `Could not load data: ${error}` : "Loading…"}</div>;
}

export function PageTitle({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="mb-6">
      <h1 className="text-2xl font-bold sm:text-3xl">{title}</h1>
      {children && <p className="mt-2 max-w-3xl text-[#555] dark:text-[#aaa]">{children}</p>}
    </div>
  );
}

export function Table({ head, rows, caption }: { head: ReactNode[]; rows: ReactNode[][]; caption?: ReactNode }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm tabular-nums">
        {caption && <caption className="mb-2 text-left text-xs text-[#666] dark:text-[#9c9c9c]">{caption}</caption>}
        <thead>
          <tr className="border-b border-black/10 text-left text-xs uppercase tracking-wide text-[#666] dark:border-white/10 dark:text-[#9c9c9c]">
            {head.map((h, i) => <th key={i} className="px-2 py-2 font-medium">{h}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-black/5 dark:border-white/5">
              {r.map((c, j) => <td key={j} className="px-2 py-1.5">{c}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Swatch({ color }: { color: string }) {
  return <span className="inline-block h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: color }} />;
}
