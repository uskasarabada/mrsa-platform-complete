"use client";
import { useState } from "react";
import { motion } from "framer-motion";
import { Cpu, AlertTriangle, CheckCircle2, ChevronDown } from "lucide-react";
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis, ResponsiveContainer,
  BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend,
} from "recharts";
import { api } from "@/lib/api";
import { GlowCard } from "@/components/GlowCard";
import { MetricCard } from "@/components/MetricCard";
import { SectionHeader } from "@/components/SectionHeader";
import { MODEL_COLORS } from "@/lib/utils";

const ENSEMBLE_MODES = [
  { id: "combined", name: "Combined Ensemble", description: "Uses both Ensemble A and B with meta-learning" },
  { id: "ensemble_a", name: "Ensemble A", description: "Tree-based models (RF, XGBoost, Extra Trees)" },
  { id: "ensemble_b", name: "Ensemble B", description: "Linear models (Logistic Regression, SVM)" },
];

const METRICS = ["accuracy", "f1", "precision", "recall", "roc_auc"];

export default function TrainPage() {
  const [selectedEnsemble, setSelectedEnsemble] = useState<string>("combined");
  const [runCV, setRunCV]         = useState(true);
  const [varThresh, setVarThresh] = useState(0.01);
  const [testSize, setTestSize]   = useState(0.20);

  const [prepResult, setPrepResult] = useState<any>(null);
  const [results, setResults]       = useState<any>(null);
  const [bestModel, setBestModel]   = useState<string | null>(null);
  const [interpretation, setInterp] = useState<string>("");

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
      setBestModel(selectedEnsemble);
      setInterp(res._interpretation ?? "");
      setPhase("done");
    } catch (e: any) {
      setError(e.message);
      setPhase("idle");
    }
  }

  // Build comparison chart data
  const barData = results
    ? METRICS.map(m => {
        const row: any = { metric: m.replace("_", " ").replace("roc auc", "ROC-AUC").toUpperCase() };
        if (selectedEnsemble === "combined") {
          row["Ensemble A"] = results.individual_ensembles["Ensemble A"].ensemble_metrics[m];
          row["Ensemble B"] = results.individual_ensembles["Ensemble B"].ensemble_metrics[m];
          row["Combined"] = results.meta_learner.metrics[m];
        } else {
          const ensembleName = ENSEMBLE_MODES.find(mode => mode.id === selectedEnsemble)?.name || selectedEnsemble;
          row[ensembleName] = results.ensemble_metrics[m];
        }
        return row;
      })
    : [];

  // Radar per best model
  const radarData = results && bestModel
    ? METRICS.map(m => ({
        metric: m.toUpperCase().replace("_", " "),
        value:  results[bestModel]?.metrics[m] ?? 0,
      }))
    : [];

  return (
    <div className="p-10 min-h-screen grid-bg">
      <SectionHeader
        eyebrow="Step 2"
        title="Model Training Dashboard"
        subtitle="Preprocess the dataset and train multiple classifiers. Compare performance across Accuracy, F1, Precision, Recall, and ROC-AUC."
      />

      {/* Config panel */}
      <GlowCard className="p-6 mb-6">
        <p className="text-xs text-slate-400 uppercase tracking-wider mb-4">Configuration</p>
        <div className="grid grid-cols-2 gap-8">
          {/* Ensemble selection */}
          <div>
            <p className="text-sm text-slate-300 mb-3 font-medium">Select Ensemble</p>
            <div className="space-y-3">
              {ENSEMBLE_MODES.map(mode => (
                <div key={mode.id} className="flex items-start space-x-3">
                  <input
                    type="radio"
                    id={mode.id}
                    name="ensemble"
                    value={mode.id}
                    checked={selectedEnsemble === mode.id}
                    onChange={(e) => setSelectedEnsemble(e.target.value)}
                    className="mt-1"
                  />
                  <div>
                    <label htmlFor={mode.id} className="text-sm text-slate-300 font-medium cursor-pointer">
                      {mode.name}
                    </label>
                    <p className="text-xs text-slate-500 mt-1">{mode.description}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
          {/* Parameters */}
          <div className="space-y-4">
            <div>
              <label className="text-xs text-slate-400 block mb-1">
                Variance Threshold: <span className="text-teal-300">{varThresh}</span>
              </label>
              <input type="range" min={0} max={0.1} step={0.005} value={varThresh}
                onChange={e => setVarThresh(+e.target.value)}
                className="w-full accent-teal-400" />
            </div>
            <div>
              <label className="text-xs text-slate-400 block mb-1">
                Test Split: <span className="text-teal-300">{(testSize * 100).toFixed(0)}%</span>
              </label>
              <input type="range" min={0.1} max={0.4} step={0.05} value={testSize}
                onChange={e => setTestSize(+e.target.value)}
                className="w-full accent-teal-400" />
            </div>
            <label className="flex items-center gap-2 text-xs text-slate-400 cursor-pointer">
              <input type="checkbox" checked={runCV} onChange={e => setRunCV(e.target.checked)}
                className="accent-teal-400" />
              Run 5-fold cross-validation (slower)
            </label>
          </div>
        </div>
      </GlowCard>

      {/* Run button */}
      <motion.button
        whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
        onClick={run}
        disabled={phase === "prep" || phase === "training"}
        className="flex items-center gap-2 px-7 py-3 bg-teal text-white rounded-xl font-semibold text-sm mb-8 hover:bg-teal-400 transition-colors disabled:opacity-50 shadow-glow"
      >
        <Cpu size={16} />
        {phase === "prep" ? "Preprocessing…" : phase === "training" ? "Training models…" : "Run Training Pipeline"}
      </motion.button>

      {/* Animated loading state */}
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

      {/* Prep summary */}
      {prepResult && (
        <div className="grid grid-cols-5 gap-3 mb-6">
          {[
            { label: "Samples", v: prepResult.n_samples },
            { label: "Features", v: prepResult.n_features },
            { label: "Train Size", v: prepResult.train_size },
            { label: "Test Size", v: prepResult.test_size },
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

      {/* Results */}
      {phase === "done" && results && (
        <>
          {/* Best model banner */}
          <motion.div
            initial={{ opacity: 0, scale: 0.97 }} animate={{ opacity: 1, scale: 1 }}
            className="flex items-center gap-3 bg-emerald-500/10 border border-emerald-500/25 rounded-xl px-5 py-4 mb-6"
          >
            <CheckCircle2 className="text-emerald-400 flex-shrink-0" size={20} />
            <div>
              <p className="text-sm font-semibold text-white">
                Ensemble: <span className="text-emerald-400">{ENSEMBLE_MODES.find(m => m.id === selectedEnsemble)?.name}</span>
              </p>
              <p className="text-xs text-slate-400 mt-0.5">
                {selectedEnsemble === "combined"
                  ? "Meta-learning combines predictions from both Ensemble A and B"
                  : selectedEnsemble === "ensemble_a"
                    ? "Tree-based ensemble with feature selection focus"
                    : "Linear and kernel-based ensemble with regularization focus"
                }
              </p>
            </div>
          </motion.div>

          {/* Ensemble results */}
          {selectedEnsemble === "combined" ? (
            <div className="mb-6">
              <p className="text-sm font-semibold mb-3 text-teal-300">
                Combined Ensemble Performance
              </p>
              <div className="grid grid-cols-5 gap-3">
                {METRICS.map((metric, i) => (
                  <MetricCard
                    key={metric}
                    label={metric.replace("_", " ").replace("roc auc", "ROC-AUC")}
                    value={results.meta_learner.metrics[metric]}
                    display="percent"
                    color="#14b8a6"
                    delay={i * 0.05}
                  />
                ))}
              </div>
              {/* Individual ensemble summaries */}
              <div className="grid grid-cols-2 gap-4 mt-4">
                {["Ensemble A", "Ensemble B"].map((ensemble, i) => (
                  <div key={ensemble} className="glass rounded-xl p-4 border border-white/5">
                    <p className="text-xs text-slate-400 uppercase tracking-wider mb-2">{ensemble}</p>
                    <div className="grid grid-cols-2 gap-2">
                      {METRICS.slice(0, 4).map(metric => (
                        <div key={metric} className="text-center">
                          <p className="text-xs text-slate-500">{metric.toUpperCase()}</p>
                          <p className="text-sm font-semibold text-slate-300">
                            {(results.individual_ensembles[ensemble].ensemble_metrics[metric] * 100).toFixed(1)}%
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="mb-6">
              <p className="text-sm font-semibold mb-3 text-teal-300">
                {ENSEMBLE_MODES.find(m => m.id === selectedEnsemble)?.name} Performance
              </p>
              <div className="grid grid-cols-5 gap-3">
                {METRICS.map((metric, i) => (
                  <MetricCard
                    key={metric}
                    label={metric.replace("_", " ").replace("roc auc", "ROC-AUC")}
                    value={results.ensemble_metrics[metric]}
                    display="percent"
                    color="#14b8a6"
                    delay={i * 0.05}
                  />
                ))}
              </div>
              {/* Individual model results */}
              <div className="mt-4 space-y-3">
                {Object.keys(results.individual_models).map((model, mi) => (
                  <div key={model} className="glass rounded-xl p-4 border border-white/5">
                    <p className="text-sm font-medium mb-2" style={{ color: MODEL_COLORS[model] || "#94a3b8" }}>
                      {model}
                    </p>
                    <div className="grid grid-cols-5 gap-2">
                      {METRICS.map(metric => (
                        <div key={metric} className="text-center">
                          <p className="text-xs text-slate-500">{metric.toUpperCase()}</p>
                          <p className="text-sm font-semibold text-slate-300">
                            {(results.individual_models[model].metrics[metric] * 100).toFixed(1)}%
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Bar chart comparison */}
          <GlowCard className="p-6 mt-4">
            <p className="text-xs text-slate-400 uppercase tracking-wider mb-5">Performance Comparison</p>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={barData} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis dataKey="metric" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8 }} />
                <Legend />
                {selectedEnsemble === "combined" ? (
                  <>
                    <Bar dataKey="Ensemble A" fill="#3b82f6" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Ensemble B" fill="#8b5cf6" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Combined" fill="#14b8a6" radius={[3, 3, 0, 0]} />
                  </>
                ) : (
                  <Bar dataKey={ENSEMBLE_MODES.find(m => m.id === selectedEnsemble)?.name || selectedEnsemble} fill="#14b8a6" radius={[3, 3, 0, 0]} />
                )}
              </BarChart>
            </ResponsiveContainer>
          </GlowCard>
        </>
      )}
    </div>
  );
}
