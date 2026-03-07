"use client";
import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Microscope, AlertTriangle, ShieldAlert, ShieldCheck, RefreshCw } from "lucide-react";
import { api } from "@/lib/api";
import { GlowCard } from "@/components/GlowCard";
import { SectionHeader } from "@/components/SectionHeader";

export default function PredictPage() {
  const [isolates, setIsolates] = useState<string[]>([]);
  const [labels,   setLabels]   = useState<number[]>([]);
  const [selected, setSelected] = useState<string>("");
  const [ensembleMode, setEnsembleMode] = useState<string>("combined");
  const [result,   setResult]   = useState<any>(null);
  const [loading,  setLoading]  = useState(false);
  const [error,    setError]    = useState<string | null>(null);
  const [loaded,   setLoaded]   = useState(false);

  async function loadIsolates() {
    setLoading(true); setError(null);
    try {
      const res = await api.testIsolates();
      setIsolates(res.isolate_ids);
      setLabels(res.true_labels);
      setLoaded(true);
    } catch (e: any) { setError(e.message); }
    finally { setLoading(false); }
  }

  async function predict() {
    if (!selected) return;
    setLoading(true); setError(null); setResult(null);
    try {
      const res = await api.predictSample(selected);
      setResult({ ...res, ensemble_used: ensembleMode });
    } catch (e: any) { setError(e.message); }
    finally { setLoading(false); }
  }

  const isResistant = result?.prediction === 1;
  const trueLabel   = labels[isolates.indexOf(selected)];

  return (
    <div className="p-10 min-h-screen grid-bg">
      <SectionHeader
        eyebrow="Step 4"
        title="Sample Prediction"
        subtitle="Select a held-out isolate from the test set and generate a predicted resistance probability, along with the top contributing SNP features."
      />

      {/* Load isolates */}
      {!loaded && (
        <motion.button
          whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
          onClick={loadIsolates} disabled={loading}
          className="flex items-center gap-2 px-6 py-3 bg-teal text-white rounded-xl font-semibold text-sm mb-8 hover:bg-teal-400 transition-colors disabled:opacity-50 shadow-glow"
        >
          <Microscope size={16} />
          {loading ? "Loading isolates…" : "Load Test-Set Isolates"}
        </motion.button>
      )}

      {error && (
        <div className="flex items-center gap-2 text-red-400 bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-3 mb-6 text-sm">
          <AlertTriangle size={16} /> {error}
        </div>
      )}

      {loaded && (
        <div className="grid grid-cols-2 gap-6">
          {/* Isolate selector */}
          <GlowCard className="p-6">
            <p className="text-xs text-slate-400 uppercase tracking-wider mb-4">Select Isolate</p>
            <div className="mb-4">
              <select
                value={selected}
                onChange={e => { setSelected(e.target.value); setResult(null); }}
                className="w-full bg-navy-800 border border-white/10 rounded-lg px-3 py-2.5 text-sm text-slate-200 focus:outline-none focus:border-teal/50"
                style={{ background: "#0f1628" }}
              >
                <option value="">— Select an isolate —</option>
                {isolates.map((id, i) => (
                  <option key={id} value={id}>
                    {id} (True: {labels[i] === 1 ? "Resistant" : "Susceptible"})
                  </option>
                ))}
              </select>
            </div>

            {/* Ensemble selection */}
            <div className="mb-4">
              <p className="text-xs text-slate-400 uppercase tracking-wider mb-2">Ensemble Mode</p>
              <select
                value={ensembleMode}
                onChange={e => setEnsembleMode(e.target.value)}
                className="w-full bg-navy-800 border border-white/10 rounded-lg px-3 py-2.5 text-sm text-slate-200 focus:outline-none focus:border-teal/50"
                style={{ background: "#0f1628" }}
              >
                <option value="combined">Combined Ensemble (A + B + Meta-learning)</option>
                <option value="ensemble_a">Ensemble A (Tree-based)</option>
                <option value="ensemble_b">Ensemble B (Linear/Kernel)</option>
              </select>
            </div>

            <motion.button
              whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
              onClick={predict} disabled={!selected || loading}
              className="w-full py-2.5 bg-indigo text-white rounded-xl text-sm font-semibold disabled:opacity-50 hover:bg-indigo-400 transition-colors"
            >
              {loading ? "Predicting…" : "Generate Prediction"}
            </motion.button>

            {/* Isolate list preview */}
            <div className="mt-5 max-h-52 overflow-y-auto space-y-1">
              {isolates.slice(0, 30).map((id, i) => (
                <button key={id} onClick={() => { setSelected(id); setResult(null); }}
                  className={`w-full text-left px-3 py-1.5 rounded-lg text-xs font-mono flex justify-between items-center transition-colors ${
                    selected === id ? "bg-teal/15 text-teal-300 border border-teal/25" : "text-slate-500 hover:bg-white/5"
                  }`}
                >
                  <span>{id}</span>
                  <span className={labels[i] === 1 ? "text-red-400" : "text-emerald-400"}>
                    {labels[i] === 1 ? "R" : "S"}
                  </span>
                </button>
              ))}
            </div>
          </GlowCard>

          {/* Result panel */}
          <div>
            <AnimatePresence mode="wait">
              {!result && !loading && (
                <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                  className="glass rounded-2xl border border-white/5 p-10 text-center h-full flex flex-col items-center justify-center">
                  <Microscope size={36} className="text-slate-600 mb-3" />
                  <p className="text-slate-500 text-sm">Select an isolate and run prediction</p>
                </motion.div>
              )}

              {loading && (
                <motion.div key="loading" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                  className="glass rounded-2xl border border-white/5 p-10 text-center h-full flex flex-col items-center justify-center">
                  <RefreshCw size={28} className="text-teal-400 animate-spin mb-3" />
                  <p className="text-slate-400 text-sm">Running model inference…</p>
                </motion.div>
              )}

              {result && (
                <motion.div key="result" initial={{ opacity: 0, scale: 0.97 }} animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0 }} transition={{ duration: 0.3 }}>
                  {/* Verdict banner */}
                  <div className={`rounded-2xl border p-6 mb-4 ${
                    isResistant
                      ? "bg-red-500/10 border-red-500/30"
                      : "bg-emerald-500/10 border-emerald-500/30"
                  }`}>
                    <div className="flex items-center gap-3 mb-2">
                      {isResistant
                        ? <ShieldAlert size={24} className="text-red-400" />
                        : <ShieldCheck size={24} className="text-emerald-400" />}
                      <p className={`text-xl font-bold ${isResistant ? "text-red-300" : "text-emerald-300"}`}>
                        {result.label}
                      </p>
                    </div>
                    <p className="text-xs text-slate-400">
                      Model: <span className="text-slate-200">{result.model_used}</span>
                      {result.true_label !== undefined && (
                        <> · True label: <span className={result.true_label === result.prediction ? "text-emerald-400" : "text-red-400"}>
                          {result.true_label === 1 ? "Resistant" : "Susceptible"}
                          {result.true_label === result.prediction ? " ✓ Correct" : " ✗ Mismatch"}
                        </span></>
                      )}
                    </p>
                  </div>

                  {/* Probability bars */}
                  <GlowCard className="p-5 mb-4">
                    <p className="text-xs text-slate-400 mb-3 uppercase tracking-wider">Predicted Probability</p>
                    {[
                      { label: "Resistant",   val: result.prob_resistant,   color: "#ef4444" },
                      { label: "Susceptible", val: result.prob_susceptible, color: "#10b981" },
                    ].map(({ label, val, color }) => (
                      <div key={label} className="mb-3">
                        <div className="flex justify-between text-xs mb-1">
                          <span className="text-slate-400">{label}</span>
                          <span className="font-bold" style={{ color }}>{val}%</span>
                        </div>
                        <div className="h-2 bg-white/8 rounded-full overflow-hidden">
                          <motion.div className="h-full rounded-full"
                            style={{ background: color }}
                            initial={{ width: 0 }} animate={{ width: `${val}%` }}
                            transition={{ duration: 0.8, ease: "easeOut" }}
                          />
                        </div>
                      </div>
                    ))}
                  </GlowCard>

                  {/* Top contributing SNPs */}
                  {result.top_features?.length > 0 && (
                    <GlowCard className="p-5">
                      <p className="text-xs text-slate-400 mb-3 uppercase tracking-wider">Top Contributing SNPs</p>
                      <div className="space-y-2">
                        {result.top_features.map((f: any, i: number) => (
                          <motion.div key={f.feature} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }}
                            transition={{ delay: i * 0.05 }}
                            className="flex items-center gap-3 text-xs">
                            <span className="text-slate-500 w-4 font-mono">{i + 1}</span>
                            <span className="font-mono text-slate-300 flex-1">{f.feature}</span>
                            <span className={`font-mono font-semibold ${f.shap >= 0 ? "text-red-400" : "text-emerald-400"}`}>
                              {f.shap >= 0 ? "+" : ""}{f.shap.toFixed(4)}
                            </span>
                          </motion.div>
                        ))}
                      </div>
                      <p className="text-[10px] text-slate-600 mt-3">
                        Positive SHAP → pushes prediction toward Resistant. Negative → toward Susceptible.
                      </p>
                    </GlowCard>
                  )}
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>
      )}
    </div>
  );
}
