"use client";
import { useState } from "react";
import { motion } from "framer-motion";
import { Cpu, AlertTriangle, CheckCircle2, FlaskConical, TrendingUp, Activity } from "lucide-react";
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis, ResponsiveContainer,
  BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend,
  LineChart, Line, ReferenceLine,
} from "recharts";
import { api } from "@/lib/api";
import { GlowCard } from "@/components/GlowCard";
import { MetricCard } from "@/components/MetricCard";
import { SectionHeader } from "@/components/SectionHeader";
import { MODEL_COLORS } from "@/lib/utils";

const ENSEMBLE_MODES = [
  { id: "combined", name: "Combined Ensemble (Recommended)", description: "Individual models → Ensemble A (trees) + Ensemble B (linear/kernel) → Meta-learner stacking" },
  { id: "ensemble_a", name: "Ensemble A — Tree Models", description: "Random Forest + XGBoost + Extra Trees + Balanced RF" },
  { id: "ensemble_b", name: "Ensemble B — Linear/Kernel Models", description: "Logistic Regression + SVM (RBF) + Linear SVM + L2-LR" },
];

const METRICS = ["accuracy", "f1", "precision", "recall", "roc_auc"];

// Research-aligned metric descriptions
const METRIC_INFO: Record<string, { label: string; desc: string; color: string }> = {
  f1:       { label: "F1 Score",    color: "#14b8a6", desc: "Harmonic mean of precision and recall — primary metric per Zhang et al. (2022)" },
  roc_auc:  { label: "ROC-AUC",     color: "#6366f1", desc: "Area under the ROC curve — measures model discrimination ability across all thresholds" },
  accuracy: { label: "Accuracy",    color: "#10b981", desc: "Overall correct classifications" },
  precision:{ label: "Precision",   color: "#f59e0b", desc: "Of predicted MRSA, fraction truly resistant" },
  recall:   { label: "Recall (TPR)",color: "#ec4899", desc: "Sensitivity — fraction of true MRSA cases identified" },
};

export default function TrainPage() {
  const [selectedEnsemble, setSelectedEnsemble] = useState<string>("combined");
  const [runCV, setRunCV]         = useState(false);
  const [varThresh, setVarThresh] = useState(0.01);
  const [testSize, setTestSize]   = useState(0.20);

  const [prepResult, setPrepResult] = useState<any>(null);
  const [results, setResults]       = useState<any>(null);

  const [phase, setPhase]   = useState<"idle" | "prep" | "training" | "done">("idle");
  const [error, setError]   = useState<string | null>(null);

  async function run() {
    setError(null);
    try {
      setPhase("prep");
      const prep = await api.preprocess({ variance_threshold: varThresh, test_size: testSize });
      setPrepResult(prep);
      setPhase("training");
      const res = await api.train({ ensemble_mode: selectedEnsemble, run_cv: runCV });
      setResults(res);
      setPhase("done");
    } catch (e: any) {
      setError(e.message);
      setPhase("idle");
    }
  }

  // ── Derive chart data ────────────────────────────────────────────────────
  const metaMetrics  = results?.meta_learner?.metrics;
  const ensembleAMet = results?.individual_ensembles?.["Ensemble A"]?.ensemble_metrics;
  const ensembleBMet = results?.individual_ensembles?.["Ensemble B"]?.ensemble_metrics;

  // Performance comparison bar chart (per metric)
  const barData = results && selectedEnsemble === "combined"
    ? METRICS.map(m => ({
        metric: m === "roc_auc" ? "ROC-AUC" : m.toUpperCase(),
        "Ensemble A (Trees)": ensembleAMet?.[m],
        "Ensemble B (Linear)": ensembleBMet?.[m],
        "Meta Ensemble": metaMetrics?.[m],
      }))
    : results
    ? METRICS.map(m => ({
        metric: m === "roc_auc" ? "ROC-AUC" : m.toUpperCase(),
        [ENSEMBLE_MODES.find(e => e.id === selectedEnsemble)?.name || selectedEnsemble]:
          results?.ensemble_metrics?.[m],
      }))
    : [];

  // ROC curve data from meta learner (fpr/tpr arrays)
  const rocData = metaMetrics?.roc_curve
    ? metaMetrics.roc_curve.fpr.map((fpr: number, i: number) => ({
        fpr: fpr,
        tpr: metaMetrics.roc_curve.tpr[i],
      }))
    : [];

  // Individual model metrics table
  const individualModels: Array<{ name: string; ensemble: string; metrics: any }> = [];
  if (results?.individual_ensembles) {
    for (const [ensName, ens] of Object.entries(results.individual_ensembles as Record<string, any>)) {
      if (ens.individual_models) {
        for (const [mName, mData] of Object.entries(ens.individual_models as Record<string, any>)) {
          individualModels.push({ name: mName, ensemble: ensName, metrics: (mData as any).metrics });
        }
      }
    }
  }

  const topF1 = metaMetrics?.f1;
  const topAUC = metaMetrics?.roc_auc;

  return (
    <div className="p-10 min-h-screen grid-bg">
      <SectionHeader
        eyebrow="Step 2"
        title="Model Training Dashboard"
        subtitle="Each model trains individually on NCBI S. aureus AMR data, then merges into Ensemble A (trees) and Ensemble B (linear/kernel), which a meta-learner stacks into the final prediction. Per Zhang et al. (2022): non-linear ensemble best captures polygenic MRSA resistance."
      />

      {/* Research alignment banner */}
      <div className="flex flex-wrap gap-2 mb-6">
        {[
          "mecA → PBP2a → β-lactam resistance (Li et al. 2025)",
          "Polygenic resistance: RF + XGBoost + SVM ensemble (Zhang et al. 2022)",
          "MRSA label = mecA or mecC presence (CDC 2024)",
          "NCBI Pathogen Detection S. aureus AMR data",
        ].map(tag => (
          <span key={tag} className="text-xs px-3 py-1 rounded-full bg-teal/10 border border-teal/20 text-teal-300">
            {tag}
          </span>
        ))}
      </div>

      {/* Config panel */}
      <GlowCard className="p-6 mb-6">
        <p className="text-xs text-slate-400 uppercase tracking-wider mb-4">Training Configuration</p>
        <div className="grid grid-cols-2 gap-8">
          <div>
            <p className="text-sm text-slate-300 mb-3 font-medium">Ensemble Strategy</p>
            <div className="space-y-3">
              {ENSEMBLE_MODES.map(mode => (
                <div key={mode.id} className="flex items-start gap-3">
                  <input type="radio" id={mode.id} name="ensemble" value={mode.id}
                    checked={selectedEnsemble === mode.id}
                    onChange={e => setSelectedEnsemble(e.target.value)}
                    className="mt-1 accent-teal-400" />
                  <div>
                    <label htmlFor={mode.id} className="text-sm text-slate-300 font-medium cursor-pointer">{mode.name}</label>
                    <p className="text-xs text-slate-500 mt-0.5">{mode.description}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
          <div className="space-y-4">
            <div>
              <label className="text-xs text-slate-400 block mb-1">
                Variance Threshold: <span className="text-teal-300">{varThresh}</span>
              </label>
              <input type="range" min={0} max={0.1} step={0.005} value={varThresh}
                onChange={e => setVarThresh(+e.target.value)} className="w-full accent-teal-400" />
            </div>
            <div>
              <label className="text-xs text-slate-400 block mb-1">
                Test Split: <span className="text-teal-300">{(testSize * 100).toFixed(0)}%</span>
              </label>
              <input type="range" min={0.1} max={0.4} step={0.05} value={testSize}
                onChange={e => setTestSize(+e.target.value)} className="w-full accent-teal-400" />
            </div>
            <label className="flex items-center gap-2 text-xs text-slate-400 cursor-pointer">
              <input type="checkbox" checked={runCV} onChange={e => setRunCV(e.target.checked)} className="accent-teal-400" />
              Run 5-fold cross-validation
            </label>
          </div>
        </div>
      </GlowCard>

      <motion.button
        whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
        onClick={run}
        disabled={phase === "prep" || phase === "training"}
        className="flex items-center gap-2 px-7 py-3 bg-teal text-white rounded-xl font-semibold text-sm mb-8 hover:bg-teal-400 transition-colors disabled:opacity-50 shadow-glow"
      >
        <Cpu size={16} />
        {phase === "prep" ? "Preprocessing…" : phase === "training" ? "Training models…" : "Run Training Pipeline"}
      </motion.button>

      {(phase === "prep" || phase === "training") && (
        <div className="grid grid-cols-4 gap-4 mb-6">
          {[...Array(4)].map((_, i) => (
            <div key={i} className="glass rounded-2xl h-28 animate-pulse border border-white/5" />
          ))}
        </div>
      )}

      {error && (
        <div className="flex items-center gap-2 text-red-400 bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-3 mb-6 text-sm">
          <AlertTriangle size={16} /> {error}
        </div>
      )}

      {prepResult && (
        <div className="grid grid-cols-5 gap-3 mb-6">
          {[
            { label: "Samples",         v: prepResult.n_samples },
            { label: "AMR Features",    v: prepResult.n_features },
            { label: "Train Set",       v: prepResult.train_size },
            { label: "Test Set",        v: prepResult.test_size },
            { label: "Low-var Removed", v: prepResult.removed_low_variance },
          ].map(({ label, v }, i) => (
            <motion.div key={label} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.05 }}
              className="glass rounded-xl p-4 border border-white/5 text-center">
              <p className="text-xs text-slate-500 mb-1">{label}</p>
              <p className="text-xl font-bold text-teal-300">{v}</p>
            </motion.div>
          ))}
        </div>
      )}

      {phase === "done" && results && (
        <>
          {/* ── Primary metric banner: F1 + ROC-AUC ─────────────────────────── */}
          <motion.div
            initial={{ opacity: 0, y: -12 }} animate={{ opacity: 1, y: 0 }}
            className="grid grid-cols-2 gap-4 mb-6"
          >
            <div className="flex items-center gap-4 rounded-2xl border-2 border-teal/40 bg-teal/5 px-6 py-5">
              <TrendingUp size={32} className="text-teal-400 flex-shrink-0" />
              <div>
                <p className="text-xs text-teal-300 uppercase tracking-wider font-semibold mb-0.5">F1 Score</p>
                <p className="text-4xl font-bold text-white">{topF1 !== undefined ? (topF1 * 100).toFixed(1) + "%" : "—"}</p>
                <p className="text-xs text-slate-400 mt-1">Harmonic mean of precision &amp; recall (Zhang et al. 2022)</p>
              </div>
            </div>
            <div className="flex items-center gap-4 rounded-2xl border-2 border-indigo-500/40 bg-indigo-500/5 px-6 py-5">
              <Activity size={32} className="text-indigo-400 flex-shrink-0" />
              <div>
                <p className="text-xs text-indigo-300 uppercase tracking-wider font-semibold mb-0.5">ROC-AUC</p>
                <p className="text-4xl font-bold text-white">{topAUC !== undefined ? (topAUC * 100).toFixed(1) + "%" : "—"}</p>
                <p className="text-xs text-slate-400 mt-1">Area under the ROC curve — discrimination ability across all thresholds</p>
              </div>
            </div>
          </motion.div>

          {/* ── All metrics grid ─────────────────────────────────────────────── */}
          <div className="grid grid-cols-5 gap-3 mb-6">
            {METRICS.map((metric, i) => (
              <MetricCard
                key={metric}
                label={METRIC_INFO[metric]?.label ?? metric}
                value={metaMetrics?.[metric]}
                display="percent"
                color={METRIC_INFO[metric]?.color ?? "#14b8a6"}
                delay={i * 0.05}
              />
            ))}
          </div>

          {/* ── Training hierarchy: Individual → Ensemble → Meta ─────────────── */}
          <GlowCard className="p-6 mb-6">
            <p className="text-xs text-slate-400 uppercase tracking-wider mb-4">
              Training Hierarchy — Individual Models → Ensembles → Meta-Learner
            </p>
            <p className="text-xs text-slate-500 mb-5">
              Each model trains independently on the full training set, capturing unique viewpoints of
              the AMR feature space. Ensemble A (tree-based, non-linear) and Ensemble B (linear/kernel)
              aggregate individual predictions. The meta-learner stacks both ensembles into the final
              MRSA/MSSA prediction. Per Zhang et al. (2022): non-linear models best capture polygenic
              resistance patterns.
            </p>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-left text-slate-500 border-b border-white/5">
                    <th className="pb-2 pr-4 font-medium">Model</th>
                    <th className="pb-2 pr-4 font-medium">Ensemble</th>
                    <th className="pb-2 pr-4 font-medium text-teal-400">F1</th>
                    <th className="pb-2 pr-4 font-medium text-indigo-400">ROC-AUC</th>
                    <th className="pb-2 pr-4 font-medium">Accuracy</th>
                    <th className="pb-2 pr-4 font-medium">Precision</th>
                    <th className="pb-2 font-medium">Recall</th>
                  </tr>
                </thead>
                <tbody>
                  {individualModels.map(({ name, ensemble, metrics: m }) => (
                    <tr key={name} className="border-b border-white/5">
                      <td className="py-2 pr-4 font-medium" style={{ color: MODEL_COLORS[name] ?? "#94a3b8" }}>{name}</td>
                      <td className="py-2 pr-4 text-slate-400">{ensemble}</td>
                      <td className="py-2 pr-4 text-teal-300 font-semibold">{m ? (m.f1 * 100).toFixed(1) + "%" : "—"}</td>
                      <td className="py-2 pr-4 text-indigo-300 font-semibold">{m ? (m.roc_auc * 100).toFixed(1) + "%" : "—"}</td>
                      <td className="py-2 pr-4 text-slate-300">{m ? (m.accuracy * 100).toFixed(1) + "%" : "—"}</td>
                      <td className="py-2 pr-4 text-slate-300">{m ? (m.precision * 100).toFixed(1) + "%" : "—"}</td>
                      <td className="py-2 text-slate-300">{m ? (m.recall * 100).toFixed(1) + "%" : "—"}</td>
                    </tr>
                  ))}
                  {/* Ensemble A row */}
                  {ensembleAMet && (
                    <tr className="border-b border-white/5 bg-blue-500/5">
                      <td className="py-2 pr-4 font-semibold text-blue-300">Ensemble A (avg)</td>
                      <td className="py-2 pr-4 text-slate-400">Tree models combined</td>
                      <td className="py-2 pr-4 text-teal-300 font-semibold">{(ensembleAMet.f1 * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4 text-indigo-300 font-semibold">{(ensembleAMet.roc_auc * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4 text-slate-300">{(ensembleAMet.accuracy * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4 text-slate-300">{(ensembleAMet.precision * 100).toFixed(1)}%</td>
                      <td className="py-2 text-slate-300">{(ensembleAMet.recall * 100).toFixed(1)}%</td>
                    </tr>
                  )}
                  {/* Ensemble B row */}
                  {ensembleBMet && (
                    <tr className="border-b border-white/5 bg-purple-500/5">
                      <td className="py-2 pr-4 font-semibold text-purple-300">Ensemble B (avg)</td>
                      <td className="py-2 pr-4 text-slate-400">Linear/kernel combined</td>
                      <td className="py-2 pr-4 text-teal-300 font-semibold">{(ensembleBMet.f1 * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4 text-indigo-300 font-semibold">{(ensembleBMet.roc_auc * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4 text-slate-300">{(ensembleBMet.accuracy * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4 text-slate-300">{(ensembleBMet.precision * 100).toFixed(1)}%</td>
                      <td className="py-2 text-slate-300">{(ensembleBMet.recall * 100).toFixed(1)}%</td>
                    </tr>
                  )}
                  {/* Meta-learner row */}
                  {metaMetrics && (
                    <tr className="bg-teal/5">
                      <td className="py-2 pr-4 font-bold text-teal-400">Meta-Ensemble (final)</td>
                      <td className="py-2 pr-4 text-slate-400">Stacked A + B</td>
                      <td className="py-2 pr-4 text-teal-300 font-bold text-sm">{(metaMetrics.f1 * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4 text-indigo-300 font-bold text-sm">{(metaMetrics.roc_auc * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4 text-slate-300 font-semibold">{(metaMetrics.accuracy * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-4 text-slate-300 font-semibold">{(metaMetrics.precision * 100).toFixed(1)}%</td>
                      <td className="py-2 text-slate-300 font-semibold">{(metaMetrics.recall * 100).toFixed(1)}%</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </GlowCard>

          {/* ── ROC Curve ────────────────────────────────────────────────────── */}
          {rocData.length > 0 && (
            <GlowCard className="p-6 mb-6">
              <div className="flex items-center justify-between mb-2">
                <p className="text-xs text-slate-400 uppercase tracking-wider">ROC Curve — Meta-Ensemble</p>
                <span className="text-sm font-bold text-indigo-300">
                  AUC = {topAUC !== undefined ? (topAUC * 100).toFixed(1) + "%" : "—"}
                </span>
              </div>
              <p className="text-xs text-slate-500 mb-4">
                The ROC curve plots True Positive Rate (sensitivity / recall) vs False Positive Rate across all
                classification thresholds. The AUC (area under curve) measures discrimination ability —
                1.0 is perfect, 0.5 is random chance. A higher AUC means the model more reliably separates
                MRSA (mecA+) from susceptible (mecA-) isolates.
              </p>
              <ResponsiveContainer width="100%" height={260}>
                <LineChart data={rocData} margin={{ top: 5, right: 20, bottom: 20, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                  <XAxis dataKey="fpr" type="number" domain={[0, 1]}
                    label={{ value: "False Positive Rate", position: "insideBottom", offset: -10, fill: "#64748b", fontSize: 11 }}
                    tick={{ fill: "#94a3b8", fontSize: 10 }} tickFormatter={v => v.toFixed(1)} />
                  <YAxis domain={[0, 1]}
                    label={{ value: "True Positive Rate (Sensitivity)", angle: -90, position: "insideLeft", fill: "#64748b", fontSize: 11 }}
                    tick={{ fill: "#94a3b8", fontSize: 10 }} tickFormatter={v => v.toFixed(1)} />
                  <Tooltip
                    formatter={(v: any) => [(v as number).toFixed(3)]}
                    contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8 }}
                  />
                  {/* Diagonal reference (random classifier) */}
                  <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
                    stroke="#475569" strokeDasharray="4 4" label={{ value: "Random (AUC=0.5)", fill: "#475569", fontSize: 10 }} />
                  <Line dataKey="tpr" dot={false} stroke="#6366f1" strokeWidth={2.5} name="ROC Curve" />
                </LineChart>
              </ResponsiveContainer>
            </GlowCard>
          )}

          {/* ── Bar chart comparison ─────────────────────────────────────────── */}
          <GlowCard className="p-6">
            <p className="text-xs text-slate-400 uppercase tracking-wider mb-5">Per-Metric Comparison</p>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={barData} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis dataKey="metric" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8 }} />
                <Legend />
                {selectedEnsemble === "combined" ? (
                  <>
                    <Bar dataKey="Ensemble A (Trees)" fill="#3b82f6" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Ensemble B (Linear)" fill="#8b5cf6" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Meta Ensemble" fill="#14b8a6" radius={[3, 3, 0, 0]} />
                  </>
                ) : (
                  <Bar dataKey={ENSEMBLE_MODES.find(m => m.id === selectedEnsemble)?.name || selectedEnsemble}
                    fill="#14b8a6" radius={[3, 3, 0, 0]} />
                )}
              </BarChart>
            </ResponsiveContainer>
          </GlowCard>
        </>
      )}
    </div>
  );
}
