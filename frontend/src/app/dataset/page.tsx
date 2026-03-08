"use client";
import { useState, useEffect } from "react";
import { motion } from "framer-motion";
import { FlaskConical, Database, AlertTriangle, CheckCircle2, RefreshCw } from "lucide-react";
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer } from "recharts";
import { api } from "@/lib/api";
import { GlowCard } from "@/components/GlowCard";
import { SectionHeader } from "@/components/SectionHeader";

const COLORS = ["#0d9488", "#6366f1"];

export default function DatasetPage() {
  const [summary, setSummary] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError]     = useState<string | null>(null);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      const res = await api.loadDemo();
      setSummary(res.summary);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  // Auto-load from the built-in CSV on mount
  useEffect(() => { load(); }, []);

  const pieData = summary
    ? Object.entries(summary.class_balance as Record<string, number>).map(([name, value]) => ({ name, value }))
    : [];

  return (
    <div className="p-10 min-h-screen grid-bg">
      <SectionHeader
        eyebrow="Step 1"
        title="Dataset Explorer"
        subtitle="Loaded directly from isolates.csv — NCBI Pathogen Detection data. Inspect class balance, missing data, and feature dimensions before training."
      />

      {/* Source badge */}
      <div className="flex items-center gap-3 mb-8">
        <div className="flex items-center gap-2 px-4 py-2 rounded-xl bg-teal/10 border border-teal/25 text-teal-300 text-sm font-medium">
          <FlaskConical size={14} />
          isolates.csv — NCBI Pathogen Detection (balanced sample)
        </div>
        <motion.button
          whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
          onClick={load}
          disabled={loading}
          className="flex items-center gap-2 px-4 py-2 glass border border-white/10 text-slate-300 rounded-xl text-sm hover:border-teal/40 transition-all disabled:opacity-50"
        >
          <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
          {loading ? "Loading…" : "Reload"}
        </motion.button>
      </div>

      {error && (
        <div className="flex items-center gap-2 text-red-400 bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-3 mb-6 text-sm">
          <AlertTriangle size={16} /> {error}
        </div>
      )}

      {loading && (
        <div className="grid grid-cols-3 gap-4">
          {[...Array(6)].map((_, i) => (
            <div key={i} className="glass rounded-2xl h-32 animate-pulse border border-white/5" />
          ))}
        </div>
      )}

      {summary && !loading && (
        <>
          {/* Stat cards */}
          <div className="grid grid-cols-4 gap-4 mb-6">
            {[
              { label: "Isolates",     value: summary.n_rows,          color: "text-teal-400" },
              { label: "Total Columns", value: summary.n_cols,         color: "text-indigo-400" },
              { label: "SNP Features", value: summary.n_snp_features,  color: "text-violet-400" },
              { label: "Label Column", value: summary.label_col ?? "auto-detect", color: "text-emerald-400" },
            ].map(({ label, value, color }, i) => (
              <motion.div
                key={label}
                initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}
                transition={{ delay: i * 0.06 }}
                className="glass rounded-2xl p-5 border border-white/7"
              >
                <p className="text-xs text-slate-400 uppercase tracking-wider mb-1">{label}</p>
                <p className={`text-2xl font-bold ${color}`}>{value}</p>
              </motion.div>
            ))}
          </div>

          <div className="grid grid-cols-3 gap-5 mb-6">
            {/* Class balance */}
            <GlowCard className="p-6 col-span-1">
              <p className="text-xs text-slate-400 uppercase tracking-wider mb-4">Class Balance</p>
              <ResponsiveContainer width="100%" height={160}>
                <PieChart>
                  <Pie data={pieData} cx="50%" cy="50%" innerRadius={45} outerRadius={70} dataKey="value">
                    {pieData.map((_, i) => <Cell key={i} fill={COLORS[i % COLORS.length]} />)}
                  </Pie>
                  <Tooltip
                    contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8 }}
                  />
                </PieChart>
              </ResponsiveContainer>
              <div className="flex justify-center gap-5 mt-2">
                {pieData.map(({ name, value }, i) => (
                  <div key={name} className="flex items-center gap-1.5 text-xs">
                    <div className="w-2 h-2 rounded-full" style={{ background: COLORS[i] }} />
                    <span className="text-slate-400">{name}: <span className="text-white font-medium">{value}</span></span>
                  </div>
                ))}
              </div>
            </GlowCard>

            {/* Missing data */}
            <GlowCard className="p-6 col-span-2">
              <p className="text-xs text-slate-400 uppercase tracking-wider mb-4">Top Missing Data (%)</p>
              {Object.keys(summary.top_missing_pct).length === 0 ? (
                <div className="flex items-center gap-2 text-emerald-400 text-sm mt-6">
                  <CheckCircle2 size={16} /> No missing values detected.
                </div>
              ) : (
                <div className="space-y-2">
                  {Object.entries(summary.top_missing_pct as Record<string, number>).slice(0, 6).map(([col, pct]) => (
                    <div key={col}>
                      <div className="flex justify-between text-xs text-slate-400 mb-1">
                        <span className="font-mono truncate max-w-[200px]">{col}</span>
                        <span>{pct}%</span>
                      </div>
                      <div className="h-1 bg-white/10 rounded-full overflow-hidden">
                        <motion.div
                          className="h-full bg-amber-400 rounded-full"
                          initial={{ width: 0 }} animate={{ width: `${pct}%` }}
                          transition={{ duration: 0.8 }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </GlowCard>
          </div>

          {/* Data preview */}
          <GlowCard className="p-6 overflow-hidden">
            <p className="text-xs text-slate-400 uppercase tracking-wider mb-4">Data Preview (first 5 rows)</p>
            <div className="overflow-x-auto">
              <table className="text-xs text-slate-300 w-full">
                <thead>
                  <tr>
                    {summary.columns_preview.slice(0, 10).map((c: string) => (
                      <th key={c} className="text-left text-slate-500 font-mono pb-2 pr-6 whitespace-nowrap">{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {summary.head.map((row: any, i: number) => (
                    <tr key={i} className="border-t border-white/5">
                      {summary.columns_preview.slice(0, 10).map((c: string) => (
                        <td key={c} className="py-1.5 pr-6 font-mono text-slate-400 whitespace-nowrap">
                          {row[c] === "" ? <span className="text-red-400/60">—</span> : String(row[c]).slice(0, 12)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </GlowCard>
        </>
      )}
    </div>
  );
}
