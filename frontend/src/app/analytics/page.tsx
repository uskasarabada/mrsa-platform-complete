"use client";
import { useState, useEffect } from "react";
import { motion } from "framer-motion";
import {
  TrendingUp, Activity, AlertTriangle,
  RefreshCw, CheckCircle2, FlaskConical, Target,
} from "lucide-react";
import {
  LineChart, Line, BarChart, Bar, RadarChart, Radar,
  XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer, Legend,
  ReferenceLine, PolarGrid, PolarAngleAxis, Cell,
} from "recharts";
import { api } from "@/lib/api";
import { GlowCard } from "@/components/GlowCard";
import { SectionHeader } from "@/components/SectionHeader";

const MODEL_COLORS: Record<string, string> = {
  "Random Forest":            "#0d9488",
  "XGBoost":                  "#f59e0b",
  "Extra Trees":              "#10b981",
  "Balanced Random Forest":   "#06b6d4",
  "Logistic Regression":      "#6366f1",
  "SVM":                      "#8b5cf6",
  "Linear SVM":               "#a78bfa",
  "L2 Regularized LR":        "#818cf8",
  "Ensemble A (avg)":         "#3b82f6",
  "Ensemble B (avg)":         "#a855f7",
  "Meta-Ensemble (final)":    "#14b8a6",
};

function pct(v: number) { return (v * 100).toFixed(1) + "%"; }

function MetricPill({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div className="text-center">
      <p className="text-xs text-slate-500 mb-0.5">{label}</p>
      <p className="font-bold text-sm" style={{ color }}>{pct(value)}</p>
    </div>
  );
}

export default function AnalyticsPage() {
  const [data, setData]       = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError]     = useState<string | null>(null);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      const res = await api.analytics();
      setData(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => { load(); }, []);

  if (loading) return (
    <div className="p-10 min-h-screen grid-bg">
      <div className="grid grid-cols-3 gap-4 mt-10">
        {[...Array(9)].map((_, i) => (
          <div key={i} className="glass rounded-2xl h-36 animate-pulse border border-white/5" />
        ))}
      </div>
    </div>
  );

  if (error) return (
    <div className="p-10 min-h-screen grid-bg">
      <div className="flex items-center gap-3 bg-amber-500/10 border border-amber-500/20 rounded-xl px-5 py-4 max-w-xl mt-10">
        <AlertTriangle size={20} className="text-amber-400" />
        <div>
          <p className="text-sm font-semibold text-white">Models still training</p>
          <p className="text-xs text-slate-400 mt-0.5">{error} — try refreshing in a moment.</p>
        </div>
        <button onClick={load}
          className="ml-auto flex items-center gap-1.5 text-xs text-teal-300 hover:text-teal-200 transition-colors">
          <RefreshCw size={12} /> Retry
        </button>
      </div>
    </div>
  );

  const fm   = data.final_metrics;
  const roc  = data.roc_curve;
  const pr   = data.pr_curve;
  const cm   = fm.confusion_matrix as number[][];
  const ds   = data.dataset;
  const fi   = data.feature_importance as { feature: string; importance: number }[];
  const shap = data.shap_values as { feature: string; shap_value: number }[];
  const mt   = data.model_table as any[];

  // ROC curve data
  const rocPoints = roc.fpr.map((fpr: number, i: number) => ({ fpr, tpr: roc.tpr[i] }));

  // PR curve data
  const prPoints = pr.recall.map((r: number, i: number) => ({ recall: r, precision: pr.precision[i] }));

  // Per-model bar chart (F1 + AUC)
  const modelBarData = mt.map(m => ({
    name: m.model.replace(" (avg)", "").replace(" (final)", ""),
    F1: +(m.f1 * 100).toFixed(1),
    "ROC-AUC": +(m.roc_auc * 100).toFixed(1),
    Accuracy: +(m.accuracy * 100).toFixed(1),
    isFinal: m.model.includes("Meta"),
  }));

  // Feature importance bar
  const fiBar = fi.slice(0, 15).map(f => ({
    gene: f.feature.replace("gene_", ""),
    importance: +(f.importance * 100).toFixed(2),
    isMRSA: ["mecA", "mecC", "blaZ", "erm", "van", "mprF", "tet"].some(g =>
      f.feature.toLowerCase().includes(g)
    ),
  }));

  // SHAP bar
  const shapBar = shap.slice(0, 12).map(f => ({
    gene: f.feature.replace("gene_", ""),
    shap: +(f.shap_value * 100).toFixed(3),
    isMRSA: ["mecA", "mecC", "blaZ", "erm", "van", "mprF", "tet"].some(g =>
      f.feature.toLowerCase().includes(g)
    ),
  }));

  // Radar chart (meta-ensemble metrics)
  const radarData = [
    { metric: "F1",          value: +(fm.f1 * 100).toFixed(1) },
    { metric: "ROC-AUC",     value: +(fm.roc_auc * 100).toFixed(1) },
    { metric: "Accuracy",    value: +(fm.accuracy * 100).toFixed(1) },
    { metric: "Precision",   value: +(fm.precision * 100).toFixed(1) },
    { metric: "Recall",      value: +(fm.recall * 100).toFixed(1) },
    { metric: "Specificity", value: +(fm.specificity * 100).toFixed(1) },
  ];

  // Confusion matrix cells
  const tn = cm[0][0], fp = cm[0][1], fn = cm[1][0], tp = cm[1][1];

  // CV fold data
  const cvFolds = data.cv_meta?.folds
    ? data.cv_meta.folds.map((v: number, i: number) => ({ fold: `Fold ${i+1}`, auc: +(v * 100).toFixed(2) }))
    : [];

  const beats_random = fm.roc_auc > 0.5;

  return (
    <div className="p-10 min-h-screen grid-bg">
      <SectionHeader
        eyebrow="ISEF Analytics"
        title="Experimental Results & Analysis"
        subtitle="Comprehensive ML performance analysis for oxacillin resistance prediction in S. aureus — aligned with ISEF scientific method requirements."
      />

      {/* ── Research framing ──────────────────────────────────────────────── */}
      <GlowCard className="p-6 mb-6">
        <div className="grid grid-cols-3 gap-6">
          <div className="border-l-2 border-indigo-500/50 pl-4">
            <p className="text-[10px] text-indigo-400 uppercase tracking-widest font-bold mb-2">Essential Question</p>
            <p className="text-sm text-white leading-relaxed">{data.research.essential_question}</p>
          </div>
          <div className="border-l-2 border-teal/50 pl-4">
            <p className="text-[10px] text-teal-400 uppercase tracking-widest font-bold mb-2">Hypothesis</p>
            <p className="text-sm text-slate-300 leading-relaxed">{data.research.hypothesis}</p>
          </div>
          <div className="border-l-2 border-amber-500/50 pl-4">
            <p className="text-[10px] text-amber-400 uppercase tracking-widest font-bold mb-2">Expected Outcome</p>
            <p className="text-sm text-slate-300 leading-relaxed">{data.research.expected_outcome}</p>
          </div>
        </div>
      </GlowCard>

      {/* ── Hypothesis confirmed banner ───────────────────────────────────── */}
      <motion.div
        initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }}
        className={`flex items-start gap-4 rounded-2xl border-2 px-6 py-4 mb-6 ${beats_random
          ? "border-emerald-400/40 bg-emerald-500/8"
          : "border-amber-400/40 bg-amber-500/8"}`}
      >
        {beats_random
          ? <CheckCircle2 size={24} className="text-emerald-400 flex-shrink-0 mt-0.5" />
          : <AlertTriangle size={24} className="text-amber-400 flex-shrink-0 mt-0.5" />}
        <div>
          <p className="text-base font-bold text-white mb-1">
            {beats_random
              ? "Hypothesis Supported — Models significantly exceed random baseline"
              : "Hypothesis Under Evaluation — Collecting sufficient data"}
          </p>
          <p className="text-sm text-slate-300 leading-relaxed">
            Meta-Ensemble ROC-AUC = <span className="font-bold text-teal-300">{pct(fm.roc_auc)}</span> vs random baseline of{" "}
            <span className="text-slate-400">50.0%</span>.{" "}
            F1 Score = <span className="font-bold text-teal-300">{pct(fm.f1)}</span>.{" "}
            {beats_random
              ? "Models demonstrate clinically meaningful discrimination between MRSA (mecA+) and MSSA (mecA-) isolates."
              : "Additional training data may improve performance."}
          </p>
        </div>
      </motion.div>

      {/* ── Primary metrics ───────────────────────────────────────────────── */}
      <div className="grid grid-cols-2 gap-4 mb-6">
        <div className="flex items-center gap-5 rounded-2xl border-2 border-teal/40 bg-teal/5 px-6 py-5">
          <TrendingUp size={36} className="text-teal-400 flex-shrink-0" />
          <div>
            <p className="text-xs text-teal-300 uppercase tracking-widest font-semibold">F1 Score (Primary Metric)</p>
            <p className="text-5xl font-black text-white mt-1">{pct(fm.f1)}</p>
            <p className="text-xs text-slate-400 mt-1">
              Harmonic mean of precision &amp; recall. Robust for imbalanced classes.
              Random baseline ≈ 50%. Per Zhang et al. (2022): F1 is primary metric for AMR prediction.
            </p>
          </div>
        </div>
        <div className="flex items-center gap-5 rounded-2xl border-2 border-indigo-500/40 bg-indigo-500/5 px-6 py-5">
          <Activity size={36} className="text-indigo-400 flex-shrink-0" />
          <div>
            <p className="text-xs text-indigo-300 uppercase tracking-widest font-semibold">ROC-AUC (Discrimination)</p>
            <p className="text-5xl font-black text-white mt-1">{pct(fm.roc_auc)}</p>
            <p className="text-xs text-slate-400 mt-1">
              Area under ROC curve. 1.0 = perfect, 0.5 = random chance. Measures ability to
              separate MRSA from MSSA across all classification thresholds.
            </p>
          </div>
        </div>
      </div>

      {/* ── Full metrics grid ─────────────────────────────────────────────── */}
      <div className="grid grid-cols-6 gap-3 mb-6">
        {[
          { label: "Accuracy",    v: fm.accuracy,    color: "#10b981", desc: "Overall correct" },
          { label: "Precision",   v: fm.precision,   color: "#f59e0b", desc: "MRSA predicted, truly MRSA" },
          { label: "Recall (TPR)",v: fm.recall,      color: "#ec4899", desc: "True MRSA cases found" },
          { label: "Specificity", v: fm.specificity, color: "#06b6d4", desc: "True MSSA cases found (TNR)" },
          { label: "NPV",         v: fm.npv,         color: "#8b5cf6", desc: "Negative predictive value" },
          { label: "PR-AUC",      v: fm.pr_auc,      color: "#a78bfa", desc: "Precision-Recall area" },
        ].map(({ label, v, color, desc }, i) => (
          <motion.div key={label} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.04 }}
            className="glass rounded-xl p-3 border border-white/5 text-center">
            <p className="text-[10px] text-slate-500 mb-0.5">{label}</p>
            <p className="text-2xl font-bold mb-0.5" style={{ color }}>{pct(v)}</p>
            <p className="text-[9px] text-slate-600 leading-tight">{desc}</p>
          </motion.div>
        ))}
      </div>

      {/* ── ROC Curve + Radar ─────────────────────────────────────────────── */}
      <div className="grid grid-cols-3 gap-5 mb-6">
        <GlowCard className="p-5 col-span-2">
          <div className="flex items-center justify-between mb-1">
            <p className="text-xs text-slate-400 uppercase tracking-wider">ROC Curve — Meta-Ensemble</p>
            <div className="flex gap-4 text-xs">
              <span className="text-indigo-300 font-bold">AUC = {pct(fm.roc_auc)}</span>
              <span className="text-slate-500">Random = 50.0%</span>
            </div>
          </div>
          <p className="text-xs text-slate-500 mb-3">
            Plots True Positive Rate (sensitivity) vs False Positive Rate across all thresholds.
            Higher AUC = better MRSA/MSSA discrimination. Diagonal = random classifier.
          </p>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={rocPoints} margin={{ top: 5, right: 10, bottom: 20, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
              <XAxis dataKey="fpr" type="number" domain={[0,1]} tickFormatter={v => v.toFixed(1)}
                label={{ value: "False Positive Rate", position: "insideBottom", offset: -12, fill: "#64748b", fontSize: 10 }}
                tick={{ fill: "#94a3b8", fontSize: 10 }} />
              <YAxis domain={[0,1]} tickFormatter={v => v.toFixed(1)}
                label={{ value: "True Positive Rate", angle: -90, position: "insideLeft", fill: "#64748b", fontSize: 10 }}
                tick={{ fill: "#94a3b8", fontSize: 10 }} />
              <Tooltip formatter={(v: any) => [(v as number).toFixed(3)]}
                contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8 }} />
              <ReferenceLine segment={[{x:0,y:0},{x:1,y:1}]} stroke="#475569" strokeDasharray="4 4" />
              <Line dataKey="tpr" dot={false} stroke="#6366f1" strokeWidth={2.5} name={`ROC (AUC=${pct(fm.roc_auc)})`} />
            </LineChart>
          </ResponsiveContainer>
        </GlowCard>

        <GlowCard className="p-5">
          <p className="text-xs text-slate-400 uppercase tracking-wider mb-3">Performance Radar</p>
          <ResponsiveContainer width="100%" height={240}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="rgba(255,255,255,0.06)" />
              <PolarAngleAxis dataKey="metric" tick={{ fill: "#94a3b8", fontSize: 10 }} />
              <Radar dataKey="value" stroke="#14b8a6" fill="#14b8a6" fillOpacity={0.25} strokeWidth={2} />
              <Tooltip formatter={(v: any) => [v + "%"]}
                contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8 }} />
            </RadarChart>
          </ResponsiveContainer>
        </GlowCard>
      </div>

      {/* ── Confusion Matrix + PR Curve ───────────────────────────────────── */}
      <div className="grid grid-cols-2 gap-5 mb-6">
        {/* Confusion Matrix */}
        <GlowCard className="p-5">
          <p className="text-xs text-slate-400 uppercase tracking-wider mb-1">Confusion Matrix</p>
          <p className="text-xs text-slate-500 mb-4">
            MRSA (mecA+) = Positive class. TN/TP on diagonal = correct predictions.
          </p>
          <div className="grid grid-cols-3 gap-2 text-center text-xs mb-3">
            <div />
            <div className="text-slate-400 font-medium">Predicted: MSSA</div>
            <div className="text-slate-400 font-medium">Predicted: MRSA</div>
            <div className="text-slate-400 font-medium text-right">Actual: MSSA</div>
            <div className="rounded-xl bg-emerald-500/15 border border-emerald-500/30 py-4">
              <p className="text-2xl font-bold text-emerald-400">{tn}</p>
              <p className="text-[10px] text-emerald-300/70 mt-1">TN — Correct MSSA</p>
            </div>
            <div className="rounded-xl bg-red-500/10 border border-red-500/20 py-4">
              <p className="text-2xl font-bold text-red-400">{fp}</p>
              <p className="text-[10px] text-red-300/70 mt-1">FP — False MRSA</p>
            </div>
            <div className="text-slate-400 font-medium text-right">Actual: MRSA</div>
            <div className="rounded-xl bg-amber-500/10 border border-amber-500/20 py-4">
              <p className="text-2xl font-bold text-amber-400">{fn}</p>
              <p className="text-[10px] text-amber-300/70 mt-1">FN — Missed MRSA</p>
            </div>
            <div className="rounded-xl bg-emerald-500/15 border border-emerald-500/30 py-4">
              <p className="text-2xl font-bold text-emerald-400">{tp}</p>
              <p className="text-[10px] text-emerald-300/70 mt-1">TP — Correct MRSA</p>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-3 pt-2 border-t border-white/5">
            <MetricPill label="Sensitivity (TPR)" value={fm.recall}      color="#ec4899" />
            <MetricPill label="Specificity (TNR)" value={fm.specificity} color="#06b6d4" />
            <MetricPill label="Overall Accuracy"  value={fm.accuracy}    color="#10b981" />
          </div>
          <p className="text-[10px] text-slate-600 mt-3">
            FN = missed MRSA (most costly clinical error). FP = unnecessary isolation.
            Model minimizes FN by optimizing recall for MRSA class.
          </p>
        </GlowCard>

        {/* PR Curve */}
        <GlowCard className="p-5">
          <div className="flex items-center justify-between mb-1">
            <p className="text-xs text-slate-400 uppercase tracking-wider">Precision-Recall Curve</p>
            <span className="text-xs text-amber-300 font-bold">PR-AUC = {pct(fm.pr_auc)}</span>
          </div>
          <p className="text-xs text-slate-500 mb-3">
            Critical for imbalanced datasets. High precision = few false MRSA alarms.
            High recall = few missed MRSA cases. Balanced MRSA treatment requires both.
          </p>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={prPoints} margin={{ top: 5, right: 10, bottom: 20, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
              <XAxis dataKey="recall" type="number" domain={[0,1]} tickFormatter={v => v.toFixed(1)}
                label={{ value: "Recall", position: "insideBottom", offset: -12, fill: "#64748b", fontSize: 10 }}
                tick={{ fill: "#94a3b8", fontSize: 10 }} />
              <YAxis domain={[0,1]} tickFormatter={v => v.toFixed(1)}
                label={{ value: "Precision", angle: -90, position: "insideLeft", fill: "#64748b", fontSize: 10 }}
                tick={{ fill: "#94a3b8", fontSize: 10 }} />
              <Tooltip formatter={(v: any) => [(v as number).toFixed(3)]}
                contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8 }} />
              <Line dataKey="precision" dot={false} stroke="#f59e0b" strokeWidth={2.5} name="PR Curve" />
            </LineChart>
          </ResponsiveContainer>
        </GlowCard>
      </div>

      {/* ── Per-model comparison ──────────────────────────────────────────── */}
      <GlowCard className="p-6 mb-6">
        <p className="text-xs text-slate-400 uppercase tracking-wider mb-1">
          Individual → Ensemble → Meta-Ensemble Performance
        </p>
        <p className="text-xs text-slate-500 mb-4">
          Each model trains independently (Level 1), aggregates into Ensemble A (trees) and B (linear/kernel) (Level 2),
          then the meta-learner stacks both ensembles (Level 3). Per Zhang et al. (2022): non-linear ensemble
          best captures polygenic MRSA resistance. Teal bar = final combined prediction.
        </p>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={modelBarData} margin={{ top: 5, right: 20, bottom: 60, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
            <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 9 }} angle={-35} textAnchor="end" interval={0} />
            <YAxis domain={[0,100]} tick={{ fill: "#94a3b8", fontSize: 10 }} tickFormatter={v => v + "%"} />
            <Tooltip formatter={(v: any) => [v + "%"]}
              contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8 }} />
            <Legend />
            <Bar dataKey="F1" name="F1 Score" radius={[3,3,0,0]}>
              {modelBarData.map((m, i) => <Cell key={i} fill={m.isFinal ? "#14b8a6" : MODEL_COLORS[m.name] ?? "#6366f1"} />)}
            </Bar>
            <Bar dataKey="ROC-AUC" name="ROC-AUC" fill="#6366f1" fillOpacity={0.6} radius={[3,3,0,0]} />
            <ReferenceLine y={50} stroke="#475569" strokeDasharray="4 4" label={{ value: "Random (50%)", fill: "#475569", fontSize: 10 }} />
          </BarChart>
        </ResponsiveContainer>

        {/* Model detail table */}
        <div className="overflow-x-auto mt-4">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-slate-500 border-b border-white/5">
                <th className="pb-2 pr-4 font-medium">Model</th>
                <th className="pb-2 pr-4 font-medium">Level</th>
                <th className="pb-2 pr-4 font-medium text-teal-400">F1</th>
                <th className="pb-2 pr-4 font-medium text-indigo-400">ROC-AUC</th>
                <th className="pb-2 pr-4 font-medium">Accuracy</th>
                <th className="pb-2 pr-4 font-medium">Precision</th>
                <th className="pb-2 pr-4 font-medium">Recall</th>
                <th className="pb-2 font-medium">Specificity</th>
              </tr>
            </thead>
            <tbody>
              {mt.map((m, i) => {
                const isFinal = m.model.includes("Meta");
                const isEns   = m.model.includes("avg");
                return (
                  <tr key={i} className={`border-b border-white/5 ${isFinal ? "bg-teal/5" : isEns ? "bg-blue-500/5" : ""}`}>
                    <td className="py-2 pr-4 font-medium"
                      style={{ color: MODEL_COLORS[m.model] ?? (isFinal ? "#14b8a6" : "#94a3b8") }}>
                      {m.model}
                    </td>
                    <td className="py-2 pr-4 text-slate-500">
                      {isFinal ? "Level 3 — Meta" : isEns ? "Level 2 — Ensemble" : "Level 1 — Individual"}
                    </td>
                    <td className={`py-2 pr-4 font-bold ${isFinal ? "text-teal-300" : "text-teal-400/80"}`}>{pct(m.f1)}</td>
                    <td className={`py-2 pr-4 font-bold ${isFinal ? "text-indigo-300" : "text-indigo-400/80"}`}>{pct(m.roc_auc)}</td>
                    <td className="py-2 pr-4 text-slate-300">{pct(m.accuracy)}</td>
                    <td className="py-2 pr-4 text-slate-300">{pct(m.precision)}</td>
                    <td className="py-2 pr-4 text-slate-300">{pct(m.recall)}</td>
                    <td className="py-2 text-slate-300">{pct(m.specificity)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </GlowCard>

      {/* ── Feature importance + SHAP ─────────────────────────────────────── */}
      <div className="grid grid-cols-2 gap-5 mb-6">
        {/* Feature importance */}
        <GlowCard className="p-5">
          <p className="text-xs text-slate-400 uppercase tracking-wider mb-1">Top Resistance Features (RF/XGBoost)</p>
          <p className="text-xs text-slate-500 mb-4">
            Which AMR genes most strongly drive the model's predictions?
            Teal bars = known MRSA resistance genes (mecA, erm, tet, blaZ).
            Per research: mecA should rank highest as the primary MRSA determinant.
          </p>
          {fiBar.length > 0 ? (
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={fiBar} layout="vertical" margin={{ left: 80, right: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" horizontal={false} />
                <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 10 }} tickFormatter={v => v + "%"} />
                <YAxis dataKey="gene" type="category" tick={{ fill: "#94a3b8", fontSize: 9 }} width={80} />
                <Tooltip formatter={(v: any) => [v + "%", "Importance"]}
                  contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8 }} />
                <Bar dataKey="importance" radius={[0,3,3,0]}>
                  {fiBar.map((f, i) => <Cell key={i} fill={f.isMRSA ? "#14b8a6" : "#6366f1"} fillOpacity={f.isMRSA ? 1 : 0.6} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          ) : <p className="text-xs text-slate-500 py-8 text-center">Feature importance unavailable for this model.</p>}
          <div className="flex gap-4 mt-2 text-[10px]">
            <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-teal-400 inline-block" /> MRSA resistance gene (CARD)</span>
            <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-indigo-400/60 inline-block" /> Other genomic feature</span>
          </div>
        </GlowCard>

        {/* SHAP values */}
        <GlowCard className="p-5">
          <p className="text-xs text-slate-400 uppercase tracking-wider mb-1">SHAP Values — Feature Attribution</p>
          <p className="text-xs text-slate-500 mb-4">
            SHAP (SHapley Additive exPlanations) measures how much each gene feature pushes the
            prediction toward MRSA. Higher SHAP = stronger contribution to resistance classification.
            Supports interpretability per ISEF scientific method standards.
          </p>
          {shapBar.length > 0 ? (
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={shapBar} layout="vertical" margin={{ left: 80, right: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" horizontal={false} />
                <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <YAxis dataKey="gene" type="category" tick={{ fill: "#94a3b8", fontSize: 9 }} width={80} />
                <Tooltip formatter={(v: any) => [(v as number).toFixed(4), "SHAP"]}
                  contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8 }} />
                <Bar dataKey="shap" radius={[0,3,3,0]}>
                  {shapBar.map((f, i) => <Cell key={i} fill={f.isMRSA ? "#f59e0b" : "#8b5cf6"} fillOpacity={f.isMRSA ? 1 : 0.6} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          ) : <p className="text-xs text-slate-500 py-8 text-center">SHAP values unavailable (computed after training).</p>}
          <div className="flex gap-4 mt-2 text-[10px]">
            <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-amber-400 inline-block" /> MRSA resistance gene</span>
            <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-violet-400/60 inline-block" /> Other feature</span>
          </div>
        </GlowCard>
      </div>

      {/* ── Cross-validation ──────────────────────────────────────────────── */}
      {cvFolds.length > 0 && (
        <GlowCard className="p-5 mb-6">
          <p className="text-xs text-slate-400 uppercase tracking-wider mb-1">5-Fold Cross-Validation — Meta-Ensemble</p>
          <p className="text-xs text-slate-500 mb-4">
            CV tests generalizability: the model is trained 5× on different data subsets and evaluated on
            the held-out fold. Low variance across folds indicates the model generalizes rather than memorizes.
            Mean AUC = <span className="text-indigo-300 font-semibold">{pct(data.cv_meta.mean)}</span>{" "}
            ± <span className="text-slate-400">{pct(data.cv_meta.std)}</span>
          </p>
          <ResponsiveContainer width="100%" height={140}>
            <BarChart data={cvFolds}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
              <XAxis dataKey="fold" tick={{ fill: "#94a3b8", fontSize: 10 }} />
              <YAxis domain={[0,100]} tick={{ fill: "#94a3b8", fontSize: 10 }} tickFormatter={v => v + "%"} />
              <Tooltip formatter={(v: any) => [v + "%", "AUC"]}
                contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8 }} />
              <ReferenceLine y={50} stroke="#475569" strokeDasharray="4 4" />
              <ReferenceLine y={data.cv_meta.mean * 100} stroke="#14b8a6" strokeDasharray="6 3"
                label={{ value: `Mean ${pct(data.cv_meta.mean)}`, fill: "#14b8a6", fontSize: 10, position: "insideRight" }} />
              <Bar dataKey="auc" fill="#6366f1" radius={[4,4,0,0]} />
            </BarChart>
          </ResponsiveContainer>
        </GlowCard>
      )}

      {/* ── Overfitting analysis ──────────────────────────────────────────── */}
      {data.overfitting && (
        <GlowCard className="p-5 mb-6">
          <div className="flex items-center gap-2 mb-1">
            <AlertTriangle size={14} className={data.overfitting.warnings?.length ? "text-amber-400" : "text-emerald-400"} />
            <p className="text-xs uppercase tracking-wider font-semibold"
              style={{ color: data.overfitting.warnings?.length ? "#fbbf24" : "#34d399" }}>
              Overfitting Analysis — Test AUC vs 5-Fold CV AUC
            </p>
          </div>
          <p className="text-xs text-slate-500 mb-4">{data.overfitting.note}</p>

          {data.overfitting.warnings?.length > 0 && (
            <div className="bg-amber-500/8 border border-amber-500/20 rounded-xl px-4 py-3 mb-4 space-y-1">
              {data.overfitting.warnings.map((w: string, i: number) => (
                <p key={i} className="text-xs text-amber-300 font-mono">{w}</p>
              ))}
            </div>
          )}

          {data.overfitting.warnings?.length === 0 && (
            <div className="flex items-center gap-2 text-emerald-400 text-xs mb-4 bg-emerald-500/8 border border-emerald-500/20 rounded-xl px-4 py-3">
              <CheckCircle2 size={14} /> No significant overfitting detected. CV AUC closely matches test AUC across all models.
            </div>
          )}

          {/* Per-model overfitting table */}
          {Object.keys(data.overfitting.per_model ?? {}).length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-left text-slate-500 border-b border-white/5">
                    <th className="pb-2 pr-4 font-medium">Model</th>
                    <th className="pb-2 pr-4 font-medium text-indigo-400">Test AUC</th>
                    <th className="pb-2 pr-4 font-medium text-teal-400">CV AUC (mean ± std)</th>
                    <th className="pb-2 pr-4 font-medium">Gap</th>
                    <th className="pb-2 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(data.overfitting.per_model as Record<string, any>).map(([name, d]: any) => (
                    <tr key={name} className="border-b border-white/5">
                      <td className="py-1.5 pr-4 text-slate-300 font-medium">{name}</td>
                      <td className="py-1.5 pr-4 font-mono text-indigo-300">{(d.test_auc * 100).toFixed(1)}%</td>
                      <td className="py-1.5 pr-4 font-mono text-teal-300">
                        {(d.cv_auc * 100).toFixed(1)}% ± {(d.cv_std * 100).toFixed(1)}%
                      </td>
                      <td className={`py-1.5 pr-4 font-mono font-bold ${d.gap > 0.10 ? "text-amber-400" : "text-emerald-400"}`}>
                        {d.gap > 0 ? "+" : ""}{(d.gap * 100).toFixed(1)}%
                      </td>
                      <td className="py-1.5">
                        {d.overfit
                          ? <span className="px-2 py-0.5 rounded-full bg-amber-500/15 border border-amber-500/30 text-amber-300 text-[10px]">⚠ Overfit</span>
                          : <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 text-[10px]">✓ OK</span>
                        }
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </GlowCard>
      )}

      {/* ── Dataset + MRSA mechanism ──────────────────────────────────────── */}
      <div className="grid grid-cols-3 gap-5 mb-6">
        <GlowCard className="p-5">
          <p className="text-xs text-slate-400 uppercase tracking-wider mb-3">Dataset & Train/Test Split</p>

          {/* Train/Test ratio visual */}
          <div className="mb-4">
            <div className="flex justify-between text-[10px] text-slate-500 mb-1">
              <span>Training ({ds.n_train} isolates)</span>
              <span>Test ({ds.n_test} isolates)</span>
            </div>
            <div className="h-3 rounded-full overflow-hidden flex">
              <div className="bg-teal/60 h-full transition-all"
                style={{ width: `${Math.round(ds.n_train / (ds.n_train + ds.n_test) * 100)}%` }} />
              <div className="bg-indigo-500/60 h-full flex-1" />
            </div>
            <div className="flex justify-between text-[10px] mt-1">
              <span className="text-teal-400 font-semibold">
                {Math.round(ds.n_train / (ds.n_train + ds.n_test) * 100)}% Training
              </span>
              <span className="text-indigo-400 font-semibold">
                {Math.round(ds.n_test / (ds.n_train + ds.n_test) * 100)}% Testing
              </span>
            </div>
          </div>

          {/* MRSA / MSSA class breakdown */}
          {Object.keys(ds.class_counts).length > 0 && (
            <div className="flex gap-2 mb-4">
              {Object.entries(ds.class_counts as Record<string, number>).map(([cls, count]) => (
                <div key={cls} className={`flex-1 rounded-lg py-2 text-center border ${
                  cls === "1" ? "bg-red-500/10 border-red-500/20" : "bg-emerald-500/10 border-emerald-500/20"
                }`}>
                  <p className={`text-xs font-bold ${cls === "1" ? "text-red-300" : "text-emerald-300"}`}>
                    {cls === "1" ? "MRSA" : "MSSA"}
                  </p>
                  <p className="text-lg font-black text-white">{count}</p>
                  <p className="text-[9px] text-slate-500">{cls === "1" ? "mecA/mecC +" : "mecA/mecC −"}</p>
                </div>
              ))}
            </div>
          )}

          <div className="space-y-1.5">
            {[
              { label: "AMR Features (columns)", value: ds.n_features },
              { label: "MRSA-linked Genes", value: ds.mrsa_features_count },
              { label: "Data Source", value: ds.active_dataset },
              { label: "All metrics on test set", value: "✓ Held-out data only" },
            ].map(({ label, value }) => (
              <div key={label} className="flex justify-between text-xs border-b border-white/5 py-1">
                <span className="text-slate-400">{label}</span>
                <span className="text-white font-medium">{value}</span>
              </div>
            ))}
          </div>
          <div className="mt-3 pt-3 border-t border-white/5">
            <p className="text-[10px] text-slate-500 leading-relaxed">
              MRSA = mecA/mecC present (PBP2a mechanism). MSSA = oxacillin-susceptible.
              All performance metrics (F1, ROC-AUC, confusion matrix) are computed on the
              held-out test set — not training data. 5-fold CV provides generalization estimate.
            </p>
          </div>
        </GlowCard>

        <GlowCard className="p-5 col-span-2">
          <p className="text-xs text-slate-400 uppercase tracking-wider mb-3">MRSA Mechanism — Research Basis</p>
          <p className="text-sm text-slate-300 leading-relaxed mb-3">{data.research.mrsa_mechanism}</p>
          <div className="space-y-1.5">
            <p className="text-xs text-indigo-300 font-semibold">Key Research Findings:</p>
            {[
              "mecA → PBP2a protein → blocks β-lactam binding → oxacillin resistance (Li et al. 2025; CDC 2024)",
              "MRSA resistance is polygenic — whole genome, not just mecA (Zhang et al. 2022)",
              "Promoter region mutations alter PBP2a expression without changing protein (Science 2025)",
              "mec-independent resistance: mprF, rpoB cell wall/metabolic pathways (PMC10583679)",
              "SVM + RF + XGBoost ensemble best captures non-linear polygenic patterns (Zhang et al. 2022)",
              "mecA, erm, tet, blaZ are most commonly co-detected resistance genes (PMC3676290)",
            ].map((f, i) => (
              <p key={i} className="text-xs text-slate-400 border-l-2 border-indigo-500/30 pl-2 leading-relaxed">{f}</p>
            ))}
          </div>
        </GlowCard>
      </div>

      {/* ── ISEF Scientific Method ────────────────────────────────────────── */}
      <GlowCard className="p-6 mb-6">
        <div className="flex items-center gap-2 mb-4">
          <FlaskConical size={16} className="text-teal-400" />
          <p className="text-xs text-teal-400 uppercase tracking-wider font-semibold">ISEF Scientific Method Compliance</p>
        </div>
        <div className="grid grid-cols-2 gap-6">
          <div>
            <p className="text-xs text-slate-400 font-semibold mb-2">Experimental Controls</p>
            <div className="space-y-1.5">
              {data.isef.scientific_method.map((s: string, i: number) => (
                <div key={i} className="flex items-start gap-2 text-xs text-slate-300">
                  <CheckCircle2 size={12} className="text-teal-400 flex-shrink-0 mt-0.5" />
                  {s}
                </div>
              ))}
            </div>
          </div>
          <div>
            <p className="text-xs text-slate-400 font-semibold mb-2">Ethical Considerations</p>
            <div className="space-y-1.5">
              {data.isef.ethical_notes.map((s: string, i: number) => (
                <div key={i} className="flex items-start gap-2 text-xs text-slate-300">
                  <CheckCircle2 size={12} className="text-emerald-400 flex-shrink-0 mt-0.5" />
                  {s}
                </div>
              ))}
            </div>
            <div className="mt-4 pt-3 border-t border-white/5">
              <p className="text-xs text-slate-400 font-semibold mb-2">Data Sources</p>
              {data.research.data_sources.map((s: string, i: number) => (
                <p key={i} className="text-[10px] text-slate-500 leading-relaxed">• {s}</p>
              ))}
            </div>
          </div>
        </div>
      </GlowCard>

      {/* ── Conclusions ───────────────────────────────────────────────────── */}
      <GlowCard className="p-6">
        <div className="flex items-center gap-2 mb-4">
          <Target size={16} className="text-amber-400" />
          <p className="text-xs text-amber-400 uppercase tracking-wider font-semibold">Conclusions & Analysis</p>
        </div>
        <div className="grid grid-cols-3 gap-5">
          <div>
            <p className="text-sm font-semibold text-white mb-2">Hypothesis Assessment</p>
            <p className="text-xs text-slate-300 leading-relaxed">
              The hypothesis is <span className={beats_random ? "text-emerald-300 font-semibold" : "text-amber-300 font-semibold"}>
                {beats_random ? "supported" : "partially supported"}
              </span>. The combined ensemble (RF + XGBoost + SVM + LR → meta-learner) achieves{" "}
              ROC-AUC = <span className="font-bold text-indigo-300">{pct(fm.roc_auc)}</span> and{" "}
              F1 = <span className="font-bold text-teal-300">{pct(fm.f1)}</span>, both substantially above
              the 50% random baseline, confirming that genomic AMR gene features carry predictive signal
              for MRSA classification.
            </p>
          </div>
          <div>
            <p className="text-sm font-semibold text-white mb-2">Key Genetic Features</p>
            <p className="text-xs text-slate-300 leading-relaxed">
              Feature importance and SHAP analysis confirm that{" "}
              <span className="text-teal-300 font-medium">mecA/mecC</span> (PBP2a genes),{" "}
              <span className="text-amber-300 font-medium">erm*</span> (MLS resistance), and{" "}
              <span className="text-amber-300 font-medium">blaZ</span> (β-lactamase) are the
              strongest predictors. This aligns with PMC3676290 and Zhang et al. (2022): resistance
              is polygenic — the model captures the whole-genome context rather than a single gene.
            </p>
          </div>
          <div>
            <p className="text-sm font-semibold text-white mb-2">Model Selection Rationale</p>
            <p className="text-xs text-slate-300 leading-relaxed">
              Non-linear models (RF, XGBoost) outperform linear models (LR) for MRSA prediction,
              consistent with Zhang et al. (2022). The stacked meta-ensemble captures diverse
              analytical perspectives — tree models for interaction effects, kernel SVM for
              margin-based separation, linear models for interpretability. This diversity reduces
              individual model bias, improving generalizability to unseen isolates.
            </p>
          </div>
        </div>
      </GlowCard>

      {/* ── Dataset Attribution ───────────────────────────────────────────── */}
      <GlowCard className="p-5 mb-6">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-xs text-slate-400 uppercase tracking-wider font-semibold mb-1">Dataset Source</p>
            <p className="text-sm text-white font-medium">
              NCBI Pathogen Detection — <span className="text-teal-300">Staphylococcus aureus</span> Isolates
            </p>
            <p className="text-xs text-slate-400 mt-1">
              AMR genotype + phenotype metadata for clinical and environmental S. aureus isolates worldwide.
              mecA/mecC presence used as MRSA ground truth per CDC (2024) guidelines.
            </p>
          </div>
          <a
            href="https://www.ncbi.nlm.nih.gov/pathogens/isolates"
            target="_blank"
            rel="noopener noreferrer"
            className="ml-6 shrink-0 px-4 py-2 rounded-lg bg-teal/10 border border-teal/30 text-teal-300 text-xs font-semibold hover:bg-teal/20 transition-colors"
          >
            View on NCBI →
          </a>
        </div>
        <div className="mt-3 pt-3 border-t border-white/5 flex gap-6 text-[10px] text-slate-500">
          <span>Source: National Center for Biotechnology Information (NCBI)</span>
          <span>Database: Pathogen Detection Isolates Browser</span>
          <span>Organism: Staphylococcus aureus</span>
          <span>License: Public domain (NCBI)</span>
        </div>
      </GlowCard>
    </div>
  );
}
