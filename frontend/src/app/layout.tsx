"use client";
import "./globals.css";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion, AnimatePresence } from "framer-motion";
import {
  Dna, UploadCloud, Cpu, BarChart2, Microscope, BookOpen, ChevronRight, Zap,
} from "lucide-react";
import { cn } from "@/lib/utils";

const NAV = [
  { href: "/",            label: "Home",          icon: Dna },
  { href: "/dataset",     label: "Dataset",       icon: UploadCloud },
  { href: "/train",       label: "Train",         icon: Cpu },
  { href: "/insights",    label: "Insights",      icon: BarChart2 },
  { href: "/predict",     label: "Predict",       icon: Microscope },
  { href: "/mutations",   label: "Mutations",     icon: Zap },
  { href: "/methodology", label: "Methodology",   icon: BookOpen },
];

export default function RootLayout({ children }: { children: React.ReactNode }) {
  const path = usePathname();

  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-navy">
        {/* Sidebar */}
        <aside className="fixed left-0 top-0 h-full w-56 glass border-r border-white/5 z-50 flex flex-col py-6 px-4">
          {/* Logo */}
          <div className="flex items-center gap-2 mb-10 px-2">
            <div className="p-2 rounded-lg bg-teal/20 border border-teal/30">
              <Dna size={18} className="text-teal-400" />
            </div>
            <div>
              <p className="text-sm font-semibold text-white leading-none">MRSA</p>
              <p className="text-[10px] text-slate-400 leading-none mt-0.5">SNP Predictor</p>
            </div>
          </div>

          {/* Nav links */}
          <nav className="flex flex-col gap-1 flex-1">
            {NAV.map(({ href, label, icon: Icon }) => {
              const active = href === "/" ? path === "/" : path.startsWith(href);
              return (
                <Link key={href} href={href}>
                  <motion.div
                    whileHover={{ x: 3 }}
                    className={cn(
                      "flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors",
                      active
                        ? "bg-teal/20 text-teal-300 border border-teal/30"
                        : "text-slate-400 hover:text-slate-200 hover:bg-white/5"
                    )}
                  >
                    <Icon size={16} />
                    {label}
                    {active && (
                      <ChevronRight size={12} className="ml-auto text-teal-400" />
                    )}
                  </motion.div>
                </Link>
              );
            })}
          </nav>

          {/* Footer badge */}
          <div className="px-2 pt-4 border-t border-white/5">
            <p className="text-[10px] text-slate-500 leading-relaxed">
              Research platform for MRSA oxacillin resistance prediction using genomic SNP data.
            </p>
          </div>
        </aside>

        {/* Main content */}
        <main className="ml-56 min-h-screen">
          <AnimatePresence mode="wait">
            <motion.div
              key={path}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.25, ease: "easeOut" }}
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
