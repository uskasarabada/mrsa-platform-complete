"use client";
import { useState } from "react";
import { motion } from "framer-motion";
import { BarChart2, AlertTriangle, Info } from "lucide-react";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Cell,
} from "recharts";
import { api } from "@/lib/api";
import { GlowCard } from "@/components/GlowCard";
import { SectionHeader } from "@/components/SectionHeader";
import { MODEL_COLORS } from "@/lib/utils";

// All 8 individual models across both ensembles
const MODELS = [
  // Ensemble A — tree-based
  "Random Forest", "XGBoost", "Extra Trees", "Balanced Random Forest",
  // Ensemble B — linear/kernel
  "Logistic Regression", "SVM", "Linear SVM", "L2 Regularized LR",
];
const KNOWN_MRSA_LOCI = ["mecA", "SCCmec", "pbp2a", "blaZ", "norA", "fusA", "rpoB", "gyrA"];

function isMrsaLocus(feature: string) {
  return KNOWN_MRSA_LOCI.some(locus => feature.toLowerCase().includes(locus.toLowerCase()));
}

export default function InsightsPage() {
  const [model, setModel]   = useState("Random Forest");
  const [data, setData]     = useState<any>(null);
  const [loading, setLoad]  = useState(false);
  const [error, setError]   = useState<string | null>(null);
  const [tab, setTab]       = useState<"fi" | "shap">("fi");

  async function fetchInsights(m: string) {
    setLoad(true); setError(null);
    try {
      const res = await api.insights(m);
      setData(res);
    } catch (e: any) { setError(e.message); }
    finally { setLoad(false); }
  }

  function selectModel(m: string) {
    setModel(m);
    fetchInsights(m);
  }

  const fiData  = data?.feature_importance?.slice(0, 15) ?? [];
  const shapData = data?.shap_values?.slice(0, 15) ?? [];
  const color   = MODEL_COLORS[model] ?? "#0d9488";

  return (
    <div className="p-10 min-h-screen grid-bg">
      <SectionHeader
        eyebrow="Step 3"
        title="Mutation Insights"
        subtitle="Identify which SNPs are most predictive of oxacillin resistance. Feature importance and SHAP values rank mutations by their contribution to model predictions."
      />

      {/* Model selector — Ensemble A */}
      <div className="mb-2">
        <p className="text-[10px] text-slate-500 uppercase tracking-widest mb-1.5 px-1">Ensemble A — Tree-based</p>
        <div className="flex flex-wrap gap-2 mb-4">
          {["Random Forest", "XGBoost", "Extra Trees", "Balanced Random Forest"].map(m => (
            <button key={m} onClick={() => selectModel(m)}
              className={`px-4 py-2 rounded-lg text-sm font-medium border transition-all ${
                model === m ? "border-opacity-60 bg-opacity-20" : "text-slate-500 border-white/10 hover:border-white/20"
              }`}
              style={model === m ? { borderColor: MODEL_COLORS[m] ?? "#0d9488", backgroundColor: (MODEL_COLORS[m] ?? "#0d9488") + "22", color: MODEL_COLORS[m] ?? "#0d9488" } : {}}
            >
              {m}
            </button>
          ))}
        </div>
        {/* Ensemble B */}
        <p className="text-[10px] text-slate-500 uppercase tracking-widest mb-1.5 px-1">Ensemble B — Linear / Kernel</p>
        <div className="flex flex-wrap gap-2 mb-6">
          {["Logistic Regression", "SVM", "Linear SVM", "L2 Regularized LR"].map(m => (
            <button key={m} onClick={() => selectModel(m)}
              className={`px-4 py-2 rounded-lg text-sm font-medium border transition-all ${
                model === m ? "border-opacity-60 bg-opacity-20" : "text-slate-500 border-white/10 hover:border-white/20"
              }`}
              style={model === m ? { borderColor: MODEL_COLORS[m] ?? "#6366f1", backgroundColor: (MODEL_COLORS[m] ?? "#6366f1") + "22", color: MODEL_COLORS[m] ?? "#6366f1" } : {}}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      {/* Biological context note */}
      <div className="flex gap-3 bg-amber-500/8 border border-amber-500/20 rounded-xl px-5 py-4 mb-6">
        <Info size={16} className="text-amber-400 flex-shrink-0 mt-0.5" />
        <div className="text-xs text-slate-400 leading-relaxed">
          <span className="text-amber-300 font-medium">Scientific guardrail: </span>
          Feature importance reflects <em>predictive association</em> — not causal mechanism.
          Features tagged <span className="text-teal-400 font-mono">MRSA-locus</span> overlap with
          known resistance genes (mecA, SCCmec, pbp2a, etc.) but wet-lab validation is required
          before any mechanistic claim can be made.
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 text-red-400 bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-3 mb-6 text-sm">
          <AlertTriangle size={16} /> {error}
        </div>
      )}

      {!data && !loading && (
        <GlowCard className="p-10 text-center" glow="none">
          <BarChart2 size={36} className="text-slate-600 mx-auto mb-3" />
          <p className="text-slate-400">Select a model above to load mutation insights.</p>
          <p className="text-xs text-slate-600 mt-1">Make sure you have trained models first.</p>
        </GlowCard>
      )}

      {loading && (
        <div className="space-y-3">
          {[...Array(5)].map((_, i) => (
            <div key={i} className="glass rounded-xl h-10 animate-pulse border border-white/5" />
          ))}
        </div>
      )}

      {data && !loading && (
        <>
          {/* Tab toggle */}
          <div className="flex gap-1 mb-6 p-1 bg-white/5 rounded-lg w-fit">
            {[["fi", "Feature Importance"], ["shap", "SHAP Values"]].map(([key, label]) => (
              <button key={key} onClick={() => setTab(key as "fi" | "shap")}
                className={`px-4 py-2 rounded-md text-xs font-medium transition-all ${
                  tab === key ? "bg-white/10 text-white" : "text-slate-500 hover:text-slate-300"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-5">
            {/* Chart */}
            <GlowCard className="p-6">
              <p className="text-xs text-slate-400 uppercase tracking-wider mb-4">
                Top 15 {tab === "fi" ? "Features by Importance" : "Features by Mean |SHAP|"}
              </p>
              <ResponsiveContainer width="100%" height={380}>
                <BarChart
                  data={(tab === "fi" ? fiData : shapData).map((d: any) => ({
                    name: d.feature.length > 14 ? d.feature.slice(0, 14) + "…" : d.feature,
                    fullName: d.feature,
                    value: tab === "fi" ? d.importance : d.shap_value,
                    mrsa: isMrsaLocus(d.feature),
                  }))}
                  layout="vertical"
                  margin={{ left: 10, right: 20 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" horizontal={false} />
                  <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <YAxis type="category" dataKey="name" width={110} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{ background: "#0f1628", border: "1px solid rgba(255,255,255,0.08)", borderRadius: 8, fontSize: 12 }}
                    formatter={(v: any, _: any, p: any) => [v.toFixed(5), p.payload.fullName]}
                  />
                  <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                    {(tab === "fi" ? fiData : shapData).map((_: any, i: number) => {
                      const entry = (tab === "fi" ? fiData : shapData)[i];
                      return (
                        <Cell
                          key={i}
                          fill={isMrsaLocus(entry.feature) ? "#0d9488" : color + "99"}
                        />
                      );
                    })}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <div className="flex gap-4 mt-2">
                <div className="flex items-center gap-1.5 text-xs text-slate-500">
                  <div className="w-2 h-2 rounded-full bg-teal" /> Known MRSA locus
                </div>
                <div className="flex items-center gap-1.5 text-xs text-slate-500">
                  <div className="w-2 h-2 rounded-full" style={{ background: color + "99" }} /> Other SNP
                </div>
              </div>
            </GlowCard>

            {/* Ranked table */}
            <GlowCard className="p-6 overflow-auto">
              <p className="text-xs text-slate-400 uppercase tracking-wider mb-4">Ranked Mutation Table</p>
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-left text-slate-500 border-b border-white/5">
                    <th className="pb-2 pr-4">Rank</th>
                    <th className="pb-2 pr-4">Feature / SNP</th>
                    <th className="pb-2 pr-4">{tab === "fi" ? "Importance" : "|SHAP|"}</th>
                    <th className="pb-2">Tag</th>
                  </tr>
                </thead>
                <tbody>
                  {(tab === "fi" ? fiData : shapData).map((d: any, i: number) => {
                    const val = tab === "fi" ? d.importance : d.shap_value;
                    const mrsa = isMrsaLocus(d.feature);
                    return (
                      <motion.tr
                        key={d.feature}
                        initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }}
                        transition={{ delay: i * 0.04 }}
                        className="border-b border-white/5 hover:bg-white/3 transition-colors"
                      >
                        <td className="py-2 pr-4 text-slate-500 font-mono">{i + 1}</td>
                        <td className="py-2 pr-4 font-mono text-slate-300">{d.feature}</td>
                        <td className="py-2 pr-4 font-mono" style={{ color }}>{val.toFixed(5)}</td>
                        <td className="py-2">
                          {mrsa && (
                            <span className="px-2 py-0.5 rounded-full bg-teal/15 border border-teal/30 text-teal-300 text-[10px]">
                              MRSA-locus
                            </span>
                          )}
                        </td>
                      </motion.tr>
                    );
                  })}
                </tbody>
              </table>
            </GlowCard>
          </div>
        </>
      )}
    </div>
  );
}
