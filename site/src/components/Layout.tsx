import { useState } from "react";
import { NavLink, Outlet } from "react-router-dom";

const LINKS = [
  ["/", "Home"],
  ["/demo", "Demo"],
  ["/analytics", "Analytics"],
  ["/method", "Method"],
  ["/results", "Results"],
  ["/about", "About"],
] as const;

export const REPO_URL = "https://github.com/Shahir-Abdullah/adaptive-instruction-profiles";

function ThemeToggle() {
  const [dark, setDark] = useState(document.documentElement.classList.contains("dark"));
  const toggle = () => {
    const next = !dark;
    document.documentElement.classList.toggle("dark", next);
    localStorage.setItem("theme", next ? "dark" : "light");
    setDark(next);
  };
  return (
    <button onClick={toggle} className="rounded-full p-2 hover:bg-black/5 dark:hover:bg-white/10" aria-label="Toggle dark mode" title="Toggle dark mode">
      {dark ? "☀︎" : "☾"}
    </button>
  );
}

export default function Layout() {
  const [open, setOpen] = useState(false);
  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-20 border-b border-black/10 bg-white/90 backdrop-blur dark:border-white/10 dark:bg-[#191919]/90 print:hidden">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3">
          <NavLink to="/" className="font-semibold">Adaptive Instruction</NavLink>
          <nav className="hidden items-center gap-1 md:flex">
            {LINKS.map(([to, label]) => (
              <NavLink key={to} to={to} end={to === "/"}
                className={({ isActive }) => `rounded-md px-3 py-1.5 text-sm ${isActive ? "font-semibold text-accent dark:text-accent-dark" : "hover:bg-black/5 dark:hover:bg-white/10"}`}>
                {label}
              </NavLink>
            ))}
            <ThemeToggle />
          </nav>
          <div className="flex items-center md:hidden">
            <ThemeToggle />
            <button onClick={() => setOpen(!open)} className="p-2" aria-label="Menu">☰</button>
          </div>
        </div>
        {open && (
          <nav className="border-t border-black/10 px-4 py-2 dark:border-white/10 md:hidden">
            {LINKS.map(([to, label]) => (
              <NavLink key={to} to={to} end={to === "/"} onClick={() => setOpen(false)} className="block py-2 text-sm">{label}</NavLink>
            ))}
          </nav>
        )}
      </header>
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8">
        <Outlet />
      </main>
      <footer className="border-t border-black/10 py-6 text-center text-xs text-[#666] dark:border-white/10 dark:text-[#9c9c9c] print:hidden">
        <p className="font-medium italic">Research demo on public datasets, not for decisions about real students.</p>
        <p className="mt-1">CSE 6023 course project · Team 11 · Data: OULAD (CC BY 4.0), UCI Student Performance (CC BY 4.0), ASSISTments 2009–10</p>
      </footer>
    </div>
  );
}
