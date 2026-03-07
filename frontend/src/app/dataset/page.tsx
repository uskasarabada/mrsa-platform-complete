"use client";
import { useState } from "react";
import { motion } from "framer-motion";
import { UploadCloud, FlaskConical, Database, AlertTriangle, CheckCircle2 } from "lucide-react";
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer } from "recharts";
import { api } from "@/lib/api";
import { GlowCard } from "@/components/GlowCard";
import { SectionHeader } from "@/components/SectionHeader";

const COLORS = ["#0d9488", "#6366f1"];

export default function DatasetPage() {
  const [summary, setSummary] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState<string | null>(null);
  const [snpFile, setSnpFile] = useState<File | null>(null);

  async function handleLoadDemo() {
    setLoading(true); setError(null);
    try {
      const res = await api.loadDemo();
      setSummary(res.summary);
    } catch (e: any) { setError(e.message); }
    finally { setLoading(false); }
  }

  async function handleUpload() {
    if (!snpFile) return;
    setLoading(true); setError(null);
    try {
      const res = await api.uploadDataset(snpFile);
      setSummary(res.summary);
    } catch (e: any) { setError(e.message); }
    finally { setLoading(false); }
  }

  const pieData = summary
    ? Object.entries(summary.class_balance as Record<string, number>).map(([name, value]) => ({ name, value }))
    : [];

  return (
    <div className="p-10 min-h-screen grid-bg">
      <SectionHeader
        eyebrow="Step 1"
        title="Dataset Explorer"
        subtitle="Upload a real SNP dataset or load the synthetic demo. Inspect class balance, missing data, and feature dimensions before training."
      />

      {/* Actions */}
      <div className="flex gap-4 mb-8 flex-wrap">
        <motion.button
          whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
          onClick={handleLoadDemo}
          disabled={loading}
          className="flex items-center gap-2 px-5 py-3 bg-teal text-white rounded-xl font-semibold text-sm hover:bg-teal-400 transition-colors disabled:opacity-50"
        >
          <FlaskConical size={16} />
          {loading ? "Loading…" : "Load Synthetic Demo"}
        </motion.button>

        <label className="flex items-center gap-2 px-5 py-3 glass border border-white/10 text-slate-200 rounded-xl font-semibold text-sm hover:border-teal/40 transition-all cursor-pointer">
          <UploadCloud size={16} />
          {snpFile ? snpFile.name : "Upload SNP CSV"}
          <input type="file" accept=".csv,.tsv,.txt" className="hidden"
            onChange={e => {
              const file = e.target.files?.[0];
              if (file) {
                // Basic validation
                if (file.size > 1024 * 1024 * 1024) { // 1GB
                  setError("File too large (max 1GB)");
                  return;
                }
                if (!file.name.toLowerCase().match(/\.(csv|tsv|txt)$/)) {
                  setError("Please upload a CSV, TSV, or TXT file");
                  return;
                }
              }
              setSnpFile(file ?? null);
              setError(null);
            }} />
        </label>

        {snpFile && (
          <motion.button
            whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
            onClick={handleUpload} disabled={loading}
            className="px-5 py-3 bg-indigo text-white rounded-xl font-semibold text-sm disabled:opacity-50"
          >
            {loading ? "Uploading…" : "Analyze Upload"}
          </motion.button>
        )}
      </div>

      {error && (
        <div className="flex items-center gap-2 text-red-400 bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-3 mb-6 text-sm">
          <AlertTriangle size={16} /> {error}
        </div>
      )}

      {/* Demo note */}
      {!summary && !loading && (
        <GlowCard className="p-8 text-center" glow="none">
          <Database size={36} className="text-slate-600 mx-auto mb-3" />
          <p className="text-slate-400 mb-1">No dataset loaded.</p>
          <p className="text-xs text-slate-600 mb-4">Load the demo or upload your own SNP CSV to begin.</p>

          <div className="text-left bg-slate-800/50 rounded-lg p-4 text-xs">
            <p className="font-semibold text-slate-300 mb-2">Expected CSV Format:</p>
            <ul className="text-slate-400 space-y-1">
              <li>• <strong>isolate_id</strong> column (unique sample identifiers)</li>
              <li>• <strong>oxacillin_resistance</strong> column (0=Susceptible, 1=Resistant)</li>
              <li>• SNP feature columns (numeric values 0/1 or empty)</li>
              <li>• Supports CSV, TSV, and TXT files</li>
              <li>• Automatic separator detection</li>
            </ul>
          </div>
        </GlowCard>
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
              { label: "Isolates", value: summary.n_rows, color: "text-teal-400" },
              { label: "Total Columns", value: summary.n_cols, color: "text-indigo-400" },
              { label: "SNP Features", value: summary.n_snp_features, color: "text-violet-400" },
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
                    labelStyle={{ color: "#94a3b8" }}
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
