"use client";
import "./globals.css";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion, AnimatePresence } from "framer-motion";
import {
  Dna, Cpu, BarChart2, Microscope, BookOpen, ChevronRight, Zap, FlaskConical,
} from "lucide-react";
import { cn } from "@/lib/utils";

const NAV = [
  { href: "/",            label: "Home",          icon: Dna },
  { href: "/train",       label: "Train",         icon: Cpu },
  { href: "/analytics",   label: "Analytics",     icon: FlaskConical },
  { href: "/insights",    label: "Insights",      icon: BarChart2 },
  { href: "/predict",     label: "Predict",       icon: Microscope },
  { href: "/mutations",   label: "SNP Analyzer",  icon: Zap },
  { href: "/methodology", label: "Methodology",   icon: BookOpen },
];

/* Deterministic pseudo-random based on index (avoids hydration mismatch) */
function seededVal(i: number, offset = 0) {
  return ((Math.sin(i * 9301 + offset * 49297) + 1) / 2);
}

const ORBS = Array.from({ length: 6 }, (_, i) => ({
  id: i,
  size: 280 + seededVal(i, 1) * 320,
  left: `${seededVal(i, 2) * 100}%`,
  top: `${seededVal(i, 3) * 100}%`,
  hue: i % 2 === 0 ? "13,148,136" : "99,102,241",
  dur: 18 + seededVal(i, 4) * 22,
  delay: seededVal(i, 5) * 8,
}));

const PARTICLES = Array.from({ length: 28 }, (_, i) => ({
  id: i,
  size: 2 + seededVal(i, 6) * 3,
  left: `${seededVal(i, 7) * 100}%`,
  top: `${seededVal(i, 8) * 100}%`,
  dur: 6 + seededVal(i, 9) * 14,
  delay: seededVal(i, 10) * 6,
  dy: -(30 + seededVal(i, 11) * 40),
}));

function AnimatedBackground() {
  return (
    <div className="fixed inset-0 pointer-events-none overflow-hidden z-0" aria-hidden>
      {/* Slow-drifting radial orbs */}
      {ORBS.map((orb) => (
        <motion.div
          key={orb.id}
          className="absolute rounded-full blur-3xl opacity-[0.07]"
          style={{
            width: orb.size,
            height: orb.size,
            left: orb.left,
            top: orb.top,
            background: `radial-gradient(circle, rgba(${orb.hue},0.9) 0%, transparent 70%)`,
            translateX: "-50%",
            translateY: "-50%",
          }}
          animate={{
            x: [0, seededVal(orb.id, 12) * 80 - 40, 0],
            y: [0, seededVal(orb.id, 13) * 60 - 30, 0],
            scale: [1, 1.12, 1],
            opacity: [0.06, 0.11, 0.06],
          }}
          transition={{
            duration: orb.dur,
            repeat: Infinity,
            ease: "easeInOut",
            delay: orb.delay,
          }}
        />
      ))}

      {/* Floating micro-particles */}
      {PARTICLES.map((p) => (
        <motion.div
          key={p.id}
          className="absolute rounded-full"
          style={{
            width: p.size,
            height: p.size,
            left: p.left,
            top: p.top,
            background: p.id % 3 === 0
              ? "rgba(13,148,136,0.5)"
              : p.id % 3 === 1
              ? "rgba(99,102,241,0.4)"
              : "rgba(6,182,212,0.35)",
          }}
          animate={{
            y: [0, p.dy, 0],
            opacity: [0, 0.7, 0],
            scale: [0.8, 1.2, 0.8],
          }}
          transition={{
            duration: p.dur,
            repeat: Infinity,
            ease: "easeInOut",
            delay: p.delay,
          }}
        />
      ))}

      {/* Subtle grid scan line */}
      <motion.div
        className="absolute inset-x-0 h-px bg-gradient-to-r from-transparent via-teal-400/20 to-transparent"
        animate={{ top: ["0%", "100%"] }}
        transition={{ duration: 12, repeat: Infinity, ease: "linear" }}
      />
    </div>
  );
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  const path = usePathname();

  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-navy">
        <AnimatedBackground />

        {/* Sidebar */}
        <aside className="fixed left-0 top-0 h-full w-56 glass border-r border-white/5 z-50 flex flex-col py-6 px-4">
          {/* Logo */}
          <div className="flex items-center gap-2 mb-10 px-2">
            <motion.div
              className="p-2 rounded-lg bg-teal/20 border border-teal/30"
              animate={{ boxShadow: ["0 0 0px rgba(13,148,136,0)", "0 0 12px rgba(13,148,136,0.35)", "0 0 0px rgba(13,148,136,0)"] }}
              transition={{ duration: 3, repeat: Infinity, ease: "easeInOut" }}
            >
              <Dna size={18} className="text-teal-400" />
            </motion.div>
            <div>
              <p className="text-sm font-semibold text-white leading-none">MRSA</p>
              <p className="text-[10px] text-slate-400 leading-none mt-0.5">SNP Predictor</p>
            </div>
          </div>

          {/* Nav links */}
          <nav className="flex flex-col gap-1 flex-1">
            {NAV.map(({ href, label, icon: Icon }, idx) => {
              const active = href === "/" ? path === "/" : path.startsWith(href);
              return (
                <Link key={href} href={href}>
                  <motion.div
                    initial={{ opacity: 0, x: -12 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ delay: idx * 0.05, duration: 0.3 }}
                    whileHover={{ x: 4, transition: { duration: 0.15 } }}
                    whileTap={{ scale: 0.97 }}
                    className={cn(
                      "flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer",
                      active
                        ? "bg-teal/20 text-teal-300 border border-teal/30"
                        : "text-slate-400 hover:text-slate-200 hover:bg-white/5"
                    )}
                  >
                    <motion.span
                      animate={active ? { rotate: [0, 8, -8, 0] } : {}}
                      transition={{ duration: 2, repeat: Infinity, repeatDelay: 4 }}
                    >
                      <Icon size={16} />
                    </motion.span>
                    {label}
                    {active && (
                      <motion.span
                        className="ml-auto"
                        initial={{ opacity: 0, x: -4 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ duration: 0.2 }}
                      >
                        <ChevronRight size={12} className="text-teal-400" />
                      </motion.span>
                    )}
                  </motion.div>
                </Link>
              );
            })}
          </nav>

          {/* Footer badge */}
          <div className="px-2 pt-4 border-t border-white/5 space-y-1.5">
            <p className="text-[10px] text-slate-500 leading-relaxed">
              MRSA oxacillin resistance prediction using genomic AMR data.
            </p>
            <p className="text-[9px] text-slate-600 leading-relaxed">
              Dataset:{" "}
              <a
                href="https://www.ncbi.nlm.nih.gov/pathogens/isolates"
                target="_blank"
                rel="noopener noreferrer"
                className="text-teal-500/70 hover:text-teal-400 transition-colors"
              >
                NCBI Pathogen Detection
              </a>
              {" "}— S. aureus isolates
            </p>
          </div>
        </aside>

        {/* Main content */}
        <main className="ml-56 min-h-screen relative z-10">
          <AnimatePresence mode="wait">
            <motion.div
              key={path}
              initial={{ opacity: 0, y: 16, filter: "blur(4px)" }}
              animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
              exit={{ opacity: 0, y: -10, filter: "blur(4px)" }}
              transition={{ duration: 0.3, ease: "easeOut" }}
              className="min-h-screen"
            >
              {children}
            </motion.div>
          </AnimatePresence>
        </main>
      </body>
    </html>
  );
}
