"use client";

import { useState, useEffect, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Dna, ShieldAlert, ShieldCheck, AlertTriangle, RefreshCw,
  Zap, RotateCcw, Shuffle, Info, Cpu, Activity, TrendingUp, BookOpen,
} from "lucide-react";
import { api } from "@/lib/api";
import { GlowCard } from "@/components/GlowCard";
import { SectionHeader } from "@/components/SectionHeader";

// Research-aligned MRSA gene reference (mirrors data_fetcher.py CARD_MRSA_GENES)
// Sources: Li et al. (2025), Zhang et al. (2022), CDC (2024), PMC3676290
const CARD_GENE_INFO: Record<string, { mechanism: string; drug_class: string; priority: string; mrsa_defining?: boolean; note?: string }> = {
  mecA: {
    mechanism: "Encodes PBP2a — low-affinity penicillin-binding protein. Continues cell wall synthesis even when β-lactam antibiotics (oxacillin, methicillin) are present. Primary MRSA mechanism.",
    drug_class: "β-lactams: oxacillin, methicillin, all penicillins, cephalosporins",
    priority: "critical", mrsa_defining: true,
    note: "mecA PROMOTER MUTATIONS alter PBP2a expression levels without changing the protein — key finding per Zhang et al. (2022) and Science (2025).",
  },
  mecC: {
    mechanism: "Divergent mecA homolog — encodes a PBP2a variant with similar β-lactam resistance. Less common but clinically significant; missed by standard mecA PCR tests.",
    drug_class: "β-lactams: oxacillin, methicillin",
    priority: "critical", mrsa_defining: true,
  },
  blaZ: {
    mechanism: "β-lactamase — enzymatically destroys the β-lactam ring of penicillins. Often plasmid-encoded, spread by horizontal gene transfer. Does NOT confer oxacillin resistance alone.",
    drug_class: "Penicillins: ampicillin, amoxicillin",
    priority: "high",
    note: "blaZ co-occurs with mecA in 40–60% of MRSA isolates (PMC3676290).",
  },
  "erm(A)": { mechanism: "23S rRNA methyltransferase — modifies ribosomal target, blocking macrolide/lincosamide/streptogramin (MLS) binding.", drug_class: "MLS: erythromycin, clindamycin, streptogramins", priority: "high" },
  "erm(B)": { mechanism: "23S rRNA methyltransferase — ribosomal target modification.", drug_class: "MLS antibiotics", priority: "high" },
  "erm(C)": { mechanism: "23S rRNA methyltransferase — most common erm gene in S. aureus. Ribosomal target modification.", drug_class: "MLS antibiotics, macrolides", priority: "high" },
  "tet(K)": { mechanism: "MFS efflux pump — actively exports tetracycline from the bacterial cell.", drug_class: "Tetracyclines", priority: "moderate" },
  "tet(M)": { mechanism: "Ribosomal protection protein — displaces tetracycline from the ribosomal A-site.", drug_class: "Tetracyclines", priority: "moderate" },
  "tet(L)": { mechanism: "MFS efflux pump — active tetracycline export.", drug_class: "Tetracyclines", priority: "moderate" },
  vanA: {
    mechanism: "D-Ala:D-Lac ligase — alters peptidoglycan precursor, reducing vancomycin binding affinity by 1000×. VRSA mechanism.",
    drug_class: "Glycopeptides: vancomycin (1st-line MRSA treatment), teicoplanin",
    priority: "critical",
    note: "Vancomycin is 1st-line treatment for MRSA per Li et al. (2025). vanA = vancomycin resistance = VRSA.",
  },
  vanB: { mechanism: "D-Ala:D-Lac ligase variant — vancomycin-resistant but teicoplanin-susceptible.", drug_class: "Vancomycin", priority: "critical" },
  "aac(6')-aph(2'')": { mechanism: "Bifunctional aminoglycoside-modifying enzyme — reduces ribosomal binding affinity.", drug_class: "Aminoglycosides: gentamicin (MRSA treatment per Li et al. 2025), tobramycin", priority: "high" },
  mprF: {
    mechanism: "Lysylphosphatidylglycerol synthase — modifies membrane charge, repelling cationic daptomycin (lipopeptide MRSA treatment).",
    drug_class: "Daptomycin (MRSA treatment per Li et al. 2025), cationic antimicrobial peptides",
    priority: "high",
    note: "mec-INDEPENDENT resistance mechanism. S. aureus can be resistant even without mecA (PMC10583679).",
  },
  norA: { mechanism: "MFS efflux pump — exports fluoroquinolones. Overexpression from promoter mutations increases resistance.", drug_class: "Fluoroquinolones", priority: "moderate" },
  fusA: { mechanism: "EF-G mutation — prevents fusidic acid from stabilising the EF-G:ribosome complex.", drug_class: "Fusidic acid", priority: "moderate" },
  rpoB: {
    mechanism: "RNA polymerase β-subunit mutations — alter drug binding site. Promoter region mutations alter gene expression.",
    drug_class: "Rifampicin",
    priority: "moderate",
    note: "Key PROMOTER region gene — functional changes often occur in promoter rather than coding region (Science 2025).",
  },
  dfrA: { mechanism: "Acquired DHFR with low trimethoprim affinity — target replacement resistance.", drug_class: "Trimethoprim", priority: "moderate" },
  dfrG: { mechanism: "Acquired DHFR with low trimethoprim affinity — target replacement.", drug_class: "Trimethoprim", priority: "moderate" },
};

// Gene name normalization: "gene_mecA" → "mecA"
function featureToGeneName(feat: string): string {
  return feat.replace(/^gene_/, "").replace(/_or_/g, "/");
}

function getCardInfo(feat: string) {
  const geneName = featureToGeneName(feat);
  // Direct match
  if (CARD_GENE_INFO[geneName]) return CARD_GENE_INFO[geneName];
  // Prefix match (e.g. gene_ermA → erm(A))
  for (const [key, val] of Object.entries(CARD_GENE_INFO)) {
    const norm = key.replace("(", "").replace(")", "").replace("-", "_").replace("/", "_").replace("'", "");
    if (geneName.toLowerCase() === norm.toLowerCase()) return val;
    if (geneName.toLowerCase().startsWith(norm.toLowerCase())) return val;
  }
  return null;
}

function isMrsaDefining(feat: string) {
  const info = getCardInfo(feat);
  return info?.mrsa_defining === true;
}

function priorityColor(p: string) {
  return p === "critical" ? "text-red-400" : p === "high" ? "text-amber-400" : "text-slate-400";
}

const MODEL_COLORS: Record<string, string> = {
  "Random Forest":          "#0d9488",
  "XGBoost":                "#f59e0b",
  "Extra Trees":            "#10b981",
  "Balanced Random Forest": "#06b6d4",
  "Logistic Regression":    "#6366f1",
  "SVM":                    "#8b5cf6",
  "Linear SVM":             "#a78bfa",
  "L2 Regularized LR":      "#818cf8",
};

type SNPValues = Record<string, number>;

export default function MutationsPage() {
  const [features, setFeatures]           = useState<string[]>([]);
  const [snpValues, setSnpValues]         = useState<SNPValues>({});
  const [isolates, setIsolates]           = useState<{ id: string; label: number }[]>([]);
  const [selectedIsolate, setSelectedIsolate] = useState<string>("");
  const [result, setResult]               = useState<any>(null);
  const [loading, setLoading]             = useState(false);
  const [initLoading, setInitLoading]     = useState(true);
  const [autoTraining, setAutoTraining]   = useState(false);
  const [modelsReady, setModelsReady]     = useState(false);
  const [modelMetrics, setModelMetrics]   = useState<any>(null);
  const [error, setError]                 = useState<string | null>(null);
  const [hoveredFeature, setHoveredFeature] = useState<string | null>(null);
  const [showAllSNPs, setShowAllSNPs]     = useState(false);

  // ── Scenario analysis state ────────────────────────────────────────────
  const [activeTab, setActiveTab]         = useState<"scenario" | "snp">("scenario");
  const [scenarioText, setScenarioText]   = useState("");
  const [scenarioResult, setScenarioResult] = useState<any>(null);
  const [scenarioLoading, setScenarioLoading] = useState(false);
  const [scenarioError, setScenarioError] = useState<string | null>(null);

  // ── Load features, isolates, and model status on mount ────────────────
  useEffect(() => {
    async function init() {
      try {
        const [featRes, isoRes, statusRes] = await Promise.all([
          api.features(),
          api.isolatesList(),
          api.modelStatus(),
        ]);
        setFeatures(featRes.feature_names);
        setIsolates(isoRes.isolates);
        setModelsReady(statusRes.models_trained);
        if (statusRes.metrics) setModelMetrics(statusRes.metrics);
        const init: SNPValues = {};
        for (const f of featRes.feature_names) init[f] = 0;
        setSnpValues(init);
      } catch {
        // features not yet ready — OK, will show prepare button
      } finally {
        setInitLoading(false);
      }
    }
    init();

    // Poll for model readiness if still training
    const poll = setInterval(async () => {
      try {
        const s = await api.modelStatus();
        if (s.models_trained) {
          setModelsReady(true);
          if (s.metrics) setModelMetrics(s.metrics);
          clearInterval(poll);
        }
      } catch {}
    }, 4000);
    return () => clearInterval(poll);
  }, []);

  // ── Load reference isolate ─────────────────────────────────────────────
  const loadIsolate = useCallback(async (id: string) => {
    if (!id) return;
    try {
      const res = await api.isolateValues(id);
      setSnpValues(res.values);
    } catch {}
  }, []);

  useEffect(() => { loadIsolate(selectedIsolate); }, [selectedIsolate, loadIsolate]);

  // ── Auto-train trigger ─────────────────────────────────────────────────
  async function triggerAutoTrain() {
    setAutoTraining(true);
    setError(null);
    try {
      const res = await api.autoTrain();
      setModelsReady(true);
      if (res.metrics) setModelMetrics(res.metrics);
      // Refresh features after training
      const [featRes, isoRes] = await Promise.all([api.features(), api.isolatesList()]);
      setFeatures(featRes.feature_names);
      setIsolates(isoRes.isolates);
      const init: SNPValues = {};
      for (const f of featRes.feature_names) init[f] = 0;
      setSnpValues(init);
    } catch (e: any) {
      setError(`Training failed: ${e.message}`);
    } finally {
      setAutoTraining(false);
    }
  }

  // ── Prediction ─────────────────────────────────────────────────────────
  async function predict() {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await api.predictCustomProfile({ snp_profile: snpValues });
      setResult(res);
      if (res.model_metrics) setModelMetrics(res.model_metrics);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  // ── Scenario analyzer ─────────────────────────────────────────────────
  async function analyzeScenario() {
    if (!scenarioText.trim()) return;
    setScenarioLoading(true);
    setScenarioError(null);
    setScenarioResult(null);
    try {
      const res = await api.analyzeScenario(scenarioText);
      setScenarioResult(res);
    } catch (e: any) {
      setScenarioError(e.message);
    } finally {
      setScenarioLoading(false);
    }
  }

  function randomize() {
    const next: SNPValues = {};
    for (const f of features) next[f] = Math.random() > 0.7 ? 1 : 0;
    setSnpValues(next);
  }

  function reset() {
    const z: SNPValues = {};
    for (const f of features) z[f] = 0;
    setSnpValues(z);
  }

  // ── Partition features ─────────────────────────────────────────────────
  const mrsaDefining = features.filter(f => isMrsaDefining(f));
  const withCardInfo = features.filter(f => !isMrsaDefining(f) && getCardInfo(f) !== null);
  const otherFeatures = features.filter(f => !isMrsaDefining(f) && getCardInfo(f) === null);

  const displayOther = showAllSNPs ? otherFeatures : otherFeatures.slice(0, 24);

  const isResistant = result?.prediction === 1;

  if (initLoading) {
    return (
      <div className="p-10 min-h-screen grid-bg">
        <div className="grid grid-cols-3 gap-4 mt-16">
          {[...Array(6)].map((_, i) => <div key={i} className="glass rounded-2xl h-32 animate-pulse border border-white/5" />)}
        </div>
      </div>
    );
  }

  return (
    <div className="p-10 min-h-screen grid-bg">
      <SectionHeader
        eyebrow="Step 4"
        title="Resistance Analyzer"
        subtitle="Describe any clinical or genomic scenario in free text, or toggle individual AMR gene features to predict MRSA/MSSA status. Research-aligned annotations from CARD + Li et al. (2025) + Zhang et al. (2022)."
      />

      {/* ── Tab switcher ──────────────────────────────────────────────────── */}
      <div className="flex gap-1 mb-8 p-1 bg-white/5 rounded-xl w-fit border border-white/5">
        {[
          { id: "scenario" as const, label: "Scenario Analyzer", icon: "🧬" },
          { id: "snp"      as const, label: "SNP Profile",        icon: "⚙️" },
        ].map(tab => (
          <button key={tab.id} onClick={() => setActiveTab(tab.id)}
            className={`px-5 py-2.5 rounded-lg text-sm font-medium transition-all ${
              activeTab === tab.id
                ? "bg-teal/20 text-teal-300 border border-teal/30"
                : "text-slate-500 hover:text-slate-300"
            }`}
          >
            {tab.icon} {tab.label}
          </button>
        ))}
      </div>

      {/* ══════════════════════════════════════════════════════════════════ */}
      {/* ── SCENARIO ANALYSIS TAB ─────────────────────────────────────── */}
      {/* ══════════════════════════════════════════════════════════════════ */}
      {activeTab === "scenario" && (
        <div className="mb-8">
          <GlowCard className="p-6 mb-5">
            <p className="text-xs text-teal-400 uppercase tracking-wider font-semibold mb-1">
              Free-form Clinical / Genomic Scenario
            </p>
            <p className="text-xs text-slate-500 mb-4">
              Describe any scenario — patient isolate, gene profile, resistance pattern, clinical context.
              The analyzer extracts resistance genes, classifies MRSA vs MSSA, runs the ML ensemble,
              and provides research-backed treatment implications.
            </p>
            {/* Example prompts */}
            <div className="flex flex-wrap gap-2 mb-4">
              {[
                "Hospital MRSA isolate with mecA, blaZ, erm(C), and tet(M) co-resistance",
                "Community S. aureus: mecA positive, SCCmec type IV, norA efflux upregulation",
                "MSSA isolate — mecA negative, blaZ only, oxacillin susceptible",
                "VRSA concern: vanA detected alongside mecA and mprF",
                "Novel promoter mutation in mecA — reduced PBP2a expression, borderline oxacillin MIC",
              ].map(ex => (
                <button key={ex} onClick={() => setScenarioText(ex)}
                  className="text-[10px] px-3 py-1 rounded-full bg-white/5 border border-white/10 text-slate-400 hover:text-slate-200 hover:border-white/20 transition-all text-left">
                  {ex.slice(0, 55)}…
                </button>
              ))}
            </div>

            <textarea
              value={scenarioText}
              onChange={e => setScenarioText(e.target.value)}
              placeholder="e.g. Hospital-acquired MRSA isolate. mecA positive, blaZ present, erm(A) detected. Patient on vancomycin — check for resistance..."
              rows={5}
              className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-sm text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-teal/40 resize-none mb-4"
            />

            <div className="flex gap-3 items-center">
              <motion.button
                whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
                onClick={analyzeScenario}
                disabled={!scenarioText.trim() || scenarioLoading}
                className="flex items-center gap-2 px-6 py-2.5 bg-teal text-white rounded-xl font-semibold text-sm hover:bg-teal-400 transition-colors disabled:opacity-40 shadow-glow"
              >
                <Zap size={15} />
                {scenarioLoading ? "Analyzing…" : "Analyze Scenario"}
              </motion.button>
              {scenarioText && (
                <button onClick={() => { setScenarioText(""); setScenarioResult(null); setScenarioError(null); }}
                  className="text-xs text-slate-500 hover:text-slate-300 transition-colors flex items-center gap-1">
                  <RotateCcw size={12} /> Clear
                </button>
              )}
              <span className="text-[10px] text-slate-600 ml-auto">{scenarioText.length}/2000 chars</span>
            </div>

            {scenarioError && (
              <div className="flex items-center gap-2 text-red-400 text-xs bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-2 mt-3">
                <AlertTriangle size={13} /> {scenarioError}
              </div>
            )}
          </GlowCard>

          {/* ── Scenario Results ────────────────────────────────────────────── */}
          <AnimatePresence>
          {scenarioResult && (
            <motion.div
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              className="space-y-5"
            >
              {/* MRSA / MSSA verdict banner */}
              <div className={`flex items-center gap-5 rounded-2xl border-2 px-6 py-5 ${
                scenarioResult.phenotype_class === "mrsa" || scenarioResult.phenotype_class === "vrsa"
                  ? "border-red-400/40 bg-red-500/8"
                  : scenarioResult.phenotype_class === "mssa"
                  ? "border-emerald-400/40 bg-emerald-500/8"
                  : "border-amber-400/40 bg-amber-500/8"
              }`}>
                {scenarioResult.phenotype_class === "mrsa" || scenarioResult.phenotype_class === "vrsa"
                  ? <ShieldAlert size={36} className="text-red-400 flex-shrink-0" />
                  : scenarioResult.phenotype_class === "mssa"
                  ? <ShieldCheck size={36} className="text-emerald-400 flex-shrink-0" />
                  : <AlertTriangle size={36} className="text-amber-400 flex-shrink-0" />
                }
                <div className="flex-1">
                  <p className="text-xs uppercase tracking-widest font-semibold mb-1"
                    style={{ color: scenarioResult.phenotype_class === "mrsa" || scenarioResult.phenotype_class === "vrsa" ? "#f87171"
                      : scenarioResult.phenotype_class === "mssa" ? "#34d399" : "#fbbf24" }}>
                    Classification
                  </p>
                  <p className="text-2xl font-bold text-white mb-1">{scenarioResult.phenotype}</p>
                  <div className="flex gap-4 text-xs text-slate-400 mt-2 flex-wrap">
                    <span className="px-3 py-1 rounded-full bg-white/5 border border-white/10">
                      MRSA = mecA/mecC present → PBP2a → β-lactam resistance (CDC 2024)
                    </span>
                    <span className="px-3 py-1 rounded-full bg-white/5 border border-white/10">
                      MSSA = mecA/mecC absent → oxacillin susceptible
                    </span>
                  </div>
                </div>
                <div className="text-right flex-shrink-0">
                  {scenarioResult.ml_prediction && (
                    <div className="text-xs text-slate-400 mb-1">ML Model Prediction</div>
                  )}
                  {scenarioResult.ml_prediction
                    ? <>
                        <p className="text-sm font-bold"
                          style={{ color: scenarioResult.ml_prediction.includes("Resistant") ? "#f87171" : "#34d399" }}>
                          {scenarioResult.ml_prediction}
                        </p>
                        <p className="text-xs text-slate-500 mt-0.5">
                          Confidence: <span className="text-white font-semibold">{scenarioResult.model_confidence}%</span>
                        </p>
                      </>
                    : <p className="text-xs text-slate-500">Models training…</p>
                  }
                </div>
              </div>

              <div className="grid grid-cols-3 gap-5">
                {/* Detected genes */}
                <GlowCard className="p-5">
                  <p className="text-xs text-slate-400 uppercase tracking-wider mb-3 font-semibold">
                    Detected Resistance Genes ({scenarioResult.gene_count})
                  </p>
                  {scenarioResult.detected_genes.length > 0 ? (
                    <div className="flex flex-wrap gap-2">
                      {scenarioResult.detected_genes.map((g: string) => (
                        <span key={g} className={`px-2.5 py-1 rounded-lg text-xs font-mono font-semibold ${
                          g.toLowerCase().includes("mec") || g.toLowerCase().includes("pbp")
                            ? "bg-red-500/15 border border-red-500/30 text-red-300"
                            : g.toLowerCase().includes("van")
                            ? "bg-amber-500/15 border border-amber-500/30 text-amber-300"
                            : "bg-slate-700/50 border border-white/10 text-slate-300"
                        }`}>
                          {g}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <p className="text-xs text-slate-500">No specific AMR genes detected in text.</p>
                  )}
                  <div className="mt-4 pt-3 border-t border-white/5 space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-500">mecA/mecC present</span>
                      <span className={scenarioResult.resistance_profile.has_meca_mecc ? "text-red-400 font-semibold" : "text-emerald-400"}>
                        {scenarioResult.resistance_profile.has_meca_mecc ? "YES → MRSA" : "NO → MSSA"}
                      </span>
                    </div>
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-500">Multi-drug resistant</span>
                      <span className={scenarioResult.resistance_profile.multi_drug_resistant ? "text-amber-400" : "text-slate-400"}>
                        {scenarioResult.resistance_profile.multi_drug_resistant ? "Yes" : "No"}
                      </span>
                    </div>
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-500">Primary mechanism</span>
                      <span className="text-slate-300 text-right max-w-[140px]">{scenarioResult.resistance_profile.primary_mechanism}</span>
                    </div>
                  </div>
                </GlowCard>

                {/* Per-model ML breakdown */}
                <GlowCard className="p-5">
                  <p className="text-xs text-slate-400 uppercase tracking-wider mb-3 font-semibold">
                    Per-Model ML Predictions
                  </p>
                  {Object.keys(scenarioResult.model_comparisons ?? {}).length > 0 ? (
                    <div className="space-y-2">
                      {Object.entries(scenarioResult.model_comparisons as Record<string, any>).map(([name, d]: any) => (
                        <div key={name} className="flex items-center justify-between text-xs">
                          <span className="text-slate-400 truncate mr-2" style={{ color: MODEL_COLORS[name] ?? "#94a3b8" }}>{name}</span>
                          <div className="flex items-center gap-2 flex-shrink-0">
                            <div className="w-20 h-1.5 rounded-full bg-white/10 overflow-hidden">
                              <div className="h-full rounded-full"
                                style={{ width: `${d.prob_mrsa}%`, background: d.prediction === 1 ? "#f87171" : "#34d399" }} />
                            </div>
                            <span className={`font-semibold w-12 text-right ${d.prediction === 1 ? "text-red-400" : "text-emerald-400"}`}>
                              {d.prediction === 1 ? "MRSA" : "MSSA"}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="text-xs text-slate-500">ML predictions require trained models.</p>
                  )}
                  <div className="mt-4 pt-3 border-t border-white/5 text-[10px] text-slate-600">
                    {scenarioResult.research_alignment.mrsa_definition}
                  </div>
                </GlowCard>

                {/* Treatment implications */}
                <GlowCard className="p-5">
                  <p className="text-xs text-slate-400 uppercase tracking-wider mb-3 font-semibold">
                    Treatment Implications
                  </p>
                  {scenarioResult.treatment_implications.length > 0 ? (
                    <div className="space-y-2">
                      {scenarioResult.treatment_implications.map((t: string, i: number) => (
                        <p key={i} className="text-xs text-slate-300 border-l-2 border-amber-500/40 pl-2 leading-relaxed">{t}</p>
                      ))}
                    </div>
                  ) : (
                    <p className="text-xs text-slate-500">No specific treatment data. Provide gene profile for context.</p>
                  )}
                </GlowCard>
              </div>

              {/* Context notes + research refs */}
              {scenarioResult.context_notes.length > 0 && (
                <GlowCard className="p-5">
                  <p className="text-xs text-slate-400 uppercase tracking-wider mb-3 font-semibold">
                    Genomic Context &amp; Mechanism Notes
                  </p>
                  <div className="space-y-3">
                    {scenarioResult.context_notes.map((note: string, i: number) => (
                      <p key={i} className="text-xs text-slate-300 border-l-2 border-indigo-500/40 pl-3 leading-relaxed">{note}</p>
                    ))}
                  </div>
                  {scenarioResult.research_refs.length > 0 && (
                    <div className="mt-4 pt-3 border-t border-white/5 flex flex-wrap gap-2">
                      {scenarioResult.research_refs.map((ref: string, i: number) => (
                        <span key={i} className="text-[10px] px-2 py-0.5 rounded bg-indigo-500/10 border border-indigo-500/20 text-indigo-300">{ref}</span>
                      ))}
                    </div>
                  )}
                </GlowCard>
              )}

              {/* Disclaimer */}
              <p className="text-[10px] text-slate-600 text-center leading-relaxed">{scenarioResult.disclaimer}</p>
            </motion.div>
          )}
          </AnimatePresence>
        </div>
      )}

      {/* ══════════════════════════════════════════════════════════════════ */}
      {/* ── SNP PROFILE TAB wrapper ───────────────────────────────────── */}
      {/* ══════════════════════════════════════════════════════════════════ */}
      {activeTab === "snp" && <>

      {/* ── Research citations strip ──────────────────────────────────────── */}
      <div className="flex flex-wrap gap-2 mb-6">
        {[
          "mecA → PBP2a blocks β-lactams (CDC 2024)",
          "Polygenic resistance — whole genome context (Zhang et al. 2022)",
          "Promoter mutations alter expression without protein change (Science 2025)",
          "mec-independent resistance: mprF, rpoB (PMC10583679)",
          "MRSA treatments: vancomycin, gentamicin, daptomycin, teicoplanin (Li et al. 2025)",
        ].map(tag => (
          <span key={tag} className="text-xs px-3 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/20 text-indigo-300">{tag}</span>
        ))}
      </div>

      {/* ── Model metrics strip ───────────────────────────────────────────── */}
      {modelMetrics && (
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }}
          className="grid grid-cols-5 gap-3 mb-6">
          {[
            { key: "f1",          label: "F1 Score",    color: "text-teal-400",   icon: <TrendingUp size={14} /> },
            { key: "roc_auc",     label: "ROC-AUC",     color: "text-indigo-400", icon: <Activity size={14} /> },
            { key: "accuracy",    label: "Accuracy",    color: "text-emerald-400",icon: null },
            { key: "precision",   label: "Precision",   color: "text-amber-400",  icon: null },
            { key: "recall",      label: "Recall (TPR)",color: "text-pink-400",   icon: null },
          ].map(({ key, label, color, icon }) => (
            <div key={key} className="glass rounded-xl p-3 border border-white/5 text-center">
              <div className={`flex items-center justify-center gap-1 text-xs mb-1 ${color}`}>
                {icon}<span>{label}</span>
              </div>
              <p className={`text-xl font-bold ${color}`}>
                {modelMetrics[key] !== undefined ? (modelMetrics[key] * 100).toFixed(1) + "%" : "—"}
              </p>
            </div>
          ))}
        </motion.div>
      )}

      {/* ── Startup training indicator ────────────────────────────────────── */}
      {!modelsReady && !autoTraining && (
        <div className="flex items-center gap-4 bg-amber-500/10 border border-amber-500/20 rounded-xl px-5 py-4 mb-6">
          <AlertTriangle size={20} className="text-amber-400 flex-shrink-0" />
          <div className="flex-1">
            <p className="text-sm font-semibold text-white">Models loading from NCBI S. aureus data…</p>
            <p className="text-xs text-slate-400 mt-0.5">
              Auto-training on startup. If this takes too long, click Prepare Models.
            </p>
          </div>
          <motion.button whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
            onClick={triggerAutoTrain}
            className="flex items-center gap-2 px-4 py-2 bg-amber-500/20 border border-amber-500/30 text-amber-300 rounded-lg text-sm font-medium hover:bg-amber-500/30 transition-colors">
            <Cpu size={14} /> Prepare Models
          </motion.button>
        </div>
      )}

      {autoTraining && (
        <div className="flex items-center gap-3 bg-teal/10 border border-teal/20 rounded-xl px-5 py-4 mb-6 text-sm text-teal-300">
          <RefreshCw size={16} className="animate-spin" />
          Training ensemble from NCBI S. aureus AMR data (RF + XGBoost + SVM + LR → meta-learner)…
        </div>
      )}

      {error && (
        <div className="flex items-center gap-2 text-red-400 bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-3 mb-6 text-sm">
          <AlertTriangle size={16} /> {error}
        </div>
      )}

      {/* ── Main layout ───────────────────────────────────────────────────── */}
      <div className="grid grid-cols-5 gap-6">
        {/* Left: gene toggles */}
        <div className="col-span-3 space-y-5">
          {/* Reference isolate loader */}
          {isolates.length > 0 && (
            <GlowCard className="p-5">
              <p className="text-xs text-slate-400 uppercase tracking-wider mb-3">Load Reference Isolate</p>
              <div className="flex gap-3">
                <select
                  className="flex-1 bg-slate-900 border border-white/10 rounded-lg px-3 py-2 text-sm text-slate-300 focus:outline-none focus:border-teal/40"
                  value={selectedIsolate}
                  onChange={e => setSelectedIsolate(e.target.value)}
                >
                  <option value="">— Select an isolate —</option>
                  {isolates.map(iso => (
                    <option key={iso.id} value={iso.id}>
                      {iso.id} ({iso.label === 1 ? "MRSA / mecA+" : "MSSA / mecA-"})
                    </option>
                  ))}
                </select>
              </div>
            </GlowCard>
          )}

          {/* Action buttons */}
          <div className="flex gap-2">
            <motion.button whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
              onClick={randomize}
              className="flex items-center gap-1.5 px-3 py-2 glass border border-white/10 text-slate-300 rounded-xl text-sm hover:border-teal/30 transition-all">
              <Shuffle size={13} /> Randomize
            </motion.button>
            <motion.button whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
              onClick={reset}
              className="flex items-center gap-1.5 px-3 py-2 glass border border-white/10 text-slate-300 rounded-xl text-sm hover:border-red-500/30 transition-all">
              <RotateCcw size={13} /> Reset All
            </motion.button>
            <motion.button whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.97 }}
              onClick={predict}
              disabled={loading || !modelsReady}
              className="flex-1 flex items-center justify-center gap-2 px-5 py-2 bg-teal text-white rounded-xl text-sm font-semibold hover:bg-teal-400 transition-colors disabled:opacity-50 shadow-glow">
              <Zap size={14} className={loading ? "animate-pulse" : ""} />
              {loading ? "Predicting…" : "Predict Resistance"}
            </motion.button>
          </div>

          {features.length === 0 && (
            <div className="text-center py-10 text-slate-500 text-sm">
              Features load once models are ready.
            </div>
          )}

          {/* MRSA-defining genes (mecA, mecC) */}
          {mrsaDefining.length > 0 && (
            <GlowCard className="p-5">
              <div className="flex items-center gap-2 mb-3">
                <ShieldAlert size={14} className="text-red-400" />
                <p className="text-xs text-red-400 uppercase tracking-wider font-semibold">
                  Primary MRSA Determinants (mecA / mecC → PBP2a)
                </p>
              </div>
              <p className="text-xs text-slate-500 mb-4">
                Presence of mecA or mecC defines MRSA. These genes encode PBP2a, which continues cell wall
                synthesis even with β-lactam antibiotics present (oxacillin, methicillin). The MRSA resistance
                label in this model = mecA OR mecC detected (CDC 2024; Li et al. 2025).
              </p>
              <div className="grid grid-cols-2 gap-3">
                {mrsaDefining.map(f => {
                  const info = getCardInfo(f);
                  const on = snpValues[f] === 1;
                  return (
                    <div key={f}
                      className={`rounded-xl border p-3 cursor-pointer transition-all ${on ? "border-red-400/60 bg-red-500/10" : "border-white/8 hover:border-red-400/30"}`}
                      onClick={() => setSnpValues(prev => ({ ...prev, [f]: on ? 0 : 1 }))}
                      onMouseEnter={() => setHoveredFeature(f)}
                      onMouseLeave={() => setHoveredFeature(null)}
                    >
                      <div className="flex items-center justify-between mb-1.5">
                        <span className="text-sm font-semibold text-red-300">{featureToGeneName(f)}</span>
                        <span className={`text-xs font-bold px-2 py-0.5 rounded-full ${on ? "bg-red-400 text-white" : "bg-white/5 text-slate-400"}`}>
                          {on ? "PRESENT" : "absent"}
                        </span>
                      </div>
                      <p className="text-xs text-slate-500 leading-relaxed line-clamp-2">{info?.mechanism}</p>
                      {info?.note && <p className="text-xs text-amber-400/80 mt-1 leading-tight">{info.note}</p>}
                    </div>
                  );
                })}
              </div>
            </GlowCard>
          )}

          {/* Secondary CARD resistance genes */}
          {withCardInfo.length > 0 && (
            <GlowCard className="p-5">
              <div className="flex items-center gap-2 mb-3">
                <BookOpen size={14} className="text-amber-400" />
                <p className="text-xs text-amber-400 uppercase tracking-wider font-semibold">
                  Secondary AMR Genes (CARD / PMC3676290)
                </p>
              </div>
              <p className="text-xs text-slate-500 mb-4">
                erm* (MLS), tet* (tetracycline), blaZ (β-lactamase), vanA/B (vancomycin), mprF (daptomycin).
                Per Zhang et al. (2022): resistance rarely from single mutations — multiple genes contribute.
              </p>
              <div className="grid grid-cols-2 gap-2">
                {withCardInfo.map(f => {
                  const info = getCardInfo(f)!;
                  const on = snpValues[f] === 1;
                  const col = info.priority === "critical" ? "border-red-400/40 bg-red-500/5 hover:border-red-400/50"
                    : info.priority === "high" ? "border-amber-400/40 bg-amber-500/5 hover:border-amber-400/50"
                    : "border-white/8 hover:border-indigo-400/30";
                  return (
                    <div key={f}
                      className={`rounded-lg border p-2.5 cursor-pointer transition-all ${on ? col.split(" hover:")[0] + " opacity-100" : "border-white/8 hover:" + col.split(" hover:")[1]} ${on ? "opacity-100" : "opacity-70 hover:opacity-100"}`}
                      onClick={() => setSnpValues(prev => ({ ...prev, [f]: on ? 0 : 1 }))}
                      onMouseEnter={() => setHoveredFeature(f)}
                      onMouseLeave={() => setHoveredFeature(null)}
                    >
                      <div className="flex items-center justify-between mb-1">
                        <span className={`text-xs font-semibold ${priorityColor(info.priority)}`}>{featureToGeneName(f)}</span>
                        <span className={`text-[10px] px-1.5 py-0.5 rounded-full font-medium ${on ? "bg-teal-400/20 text-teal-300" : "bg-white/5 text-slate-500"}`}>
                          {on ? "ON" : "off"}
                        </span>
                      </div>
                      <p className="text-[10px] text-slate-500 leading-tight line-clamp-2">{info.drug_class}</p>
                    </div>
                  );
                })}
              </div>
            </GlowCard>
          )}

          {/* Other genomic features */}
          {otherFeatures.length > 0 && (
            <GlowCard className="p-5">
              <div className="flex items-center justify-between mb-3">
                <p className="text-xs text-slate-400 uppercase tracking-wider">Other Genomic Features</p>
                <span className="text-xs text-slate-500">{otherFeatures.length} features</span>
              </div>
              <p className="text-xs text-slate-500 mb-3">
                Per Zhang et al. (2022): MRSA resistance depends on the whole genome — regulatory systems,
                metabolic pathways, cell wall structure genes all contribute. These are captured as features.
              </p>
              <div className="grid grid-cols-3 gap-1.5">
                {displayOther.map(f => {
                  const on = snpValues[f] === 1;
                  return (
                    <div key={f}
                      className={`rounded-lg border px-2 py-1.5 cursor-pointer transition-all text-center ${on ? "border-indigo-400/50 bg-indigo-500/10 text-indigo-300" : "border-white/8 text-slate-500 hover:border-white/20"}`}
                      onClick={() => setSnpValues(prev => ({ ...prev, [f]: on ? 0 : 1 }))}
                    >
                      <p className="text-[10px] font-mono truncate">{f.replace("gene_", "")}</p>
                    </div>
                  );
                })}
              </div>
              {otherFeatures.length > 24 && (
                <button onClick={() => setShowAllSNPs(!showAllSNPs)}
                  className="mt-3 text-xs text-slate-400 hover:text-teal-300 transition-colors">
                  {showAllSNPs ? "Show fewer" : `Show all ${otherFeatures.length} features`}
                </button>
              )}
            </GlowCard>
          )}
        </div>

        {/* Right: prediction results */}
        <div className="col-span-2 space-y-4">
          {/* Hovering gene detail popup */}
          <AnimatePresence>
            {hoveredFeature && getCardInfo(hoveredFeature) && (
              <motion.div
                key={hoveredFeature}
                initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                className="glass border border-white/10 rounded-xl p-4 mb-2"
              >
                <p className="text-sm font-semibold text-white mb-1">{featureToGeneName(hoveredFeature)}</p>
                <p className="text-xs text-slate-300 leading-relaxed mb-2">{getCardInfo(hoveredFeature)?.mechanism}</p>
                <p className="text-xs text-slate-500"><span className="text-amber-400/80">Drug class:</span> {getCardInfo(hoveredFeature)?.drug_class}</p>
                {getCardInfo(hoveredFeature)?.note && (
                  <p className="text-xs text-amber-300/70 mt-1.5 border-t border-white/5 pt-1.5">{getCardInfo(hoveredFeature)?.note}</p>
                )}
              </motion.div>
            )}
          </AnimatePresence>

          {/* Prediction verdict */}
          {result ? (
            <AnimatePresence>
              <motion.div
                initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }}
                className={`rounded-2xl border-2 p-5 ${isResistant
                  ? "border-red-400/50 bg-red-500/10"
                  : "border-emerald-400/50 bg-emerald-500/10"}`}
              >
                <div className="flex items-center gap-3 mb-3">
                  {isResistant ? <ShieldAlert size={28} className="text-red-400" /> : <ShieldCheck size={28} className="text-emerald-400" />}
                  <div>
                    <p className={`text-xl font-bold ${isResistant ? "text-red-300" : "text-emerald-300"}`}>
                      {result.label}
                    </p>
                    <p className="text-xs text-slate-400">
                      {isResistant ? "MRSA — mecA/mecC detected: PBP2a-mediated β-lactam resistance" : "MSSA — no mecA/mecC: susceptible to β-lactam antibiotics"}
                    </p>
                  </div>
                </div>

                {/* Probability bars */}
                <div className="space-y-2 mb-4">
                  {[
                    { label: "P(Resistant / MRSA)", val: result.prob_resistant, color: "#ef4444" },
                    { label: "P(Susceptible / MSSA)", val: result.prob_susceptible, color: "#10b981" },
                  ].map(({ label, val, color }) => (
                    <div key={label}>
                      <div className="flex justify-between text-xs text-slate-400 mb-1">
                        <span>{label}</span><span className="font-bold" style={{ color }}>{val.toFixed(1)}%</span>
                      </div>
                      <div className="h-2 bg-white/5 rounded-full overflow-hidden">
                        <motion.div className="h-full rounded-full"
                          style={{ background: color }}
                          initial={{ width: 0 }} animate={{ width: `${val}%` }}
                          transition={{ duration: 0.8 }} />
                      </div>
                    </div>
                  ))}
                </div>

                {/* Explicit F1 + AUC of this prediction's model */}
                {result.model_metrics && (
                  <div className="flex gap-3 mb-3">
                    <div className="flex-1 text-center rounded-lg bg-teal/10 border border-teal/20 py-2">
                      <p className="text-xs text-teal-400">Model F1</p>
                      <p className="text-lg font-bold text-teal-300">{(result.model_metrics.f1 * 100).toFixed(1)}%</p>
                    </div>
                    <div className="flex-1 text-center rounded-lg bg-indigo-500/10 border border-indigo-500/20 py-2">
                      <p className="text-xs text-indigo-400">ROC-AUC</p>
                      <p className="text-lg font-bold text-indigo-300">{(result.model_metrics.roc_auc * 100).toFixed(1)}%</p>
                    </div>
                    <div className="flex-1 text-center rounded-lg bg-white/5 border border-white/8 py-2">
                      <p className="text-xs text-slate-400">Accuracy</p>
                      <p className="text-lg font-bold text-slate-300">{(result.model_metrics.accuracy * 100).toFixed(1)}%</p>
                    </div>
                  </div>
                )}
              </motion.div>

              {/* Research context */}
              {result.research_context?.length > 0 && (
                <GlowCard className="p-4">
                  <div className="flex items-center gap-2 mb-3">
                    <Info size={14} className="text-indigo-400" />
                    <p className="text-xs text-indigo-400 uppercase tracking-wider font-semibold">Research Findings</p>
                  </div>
                  <div className="space-y-2">
                    {result.research_context.map((ctx: string, i: number) => (
                      <p key={i} className="text-xs text-slate-300 leading-relaxed border-l-2 border-indigo-500/30 pl-3">{ctx}</p>
                    ))}
                  </div>
                </GlowCard>
              )}

              {/* Active MRSA loci */}
              {result.active_mrsa_loci?.length > 0 && (
                <GlowCard className="p-4">
                  <p className="text-xs text-slate-400 uppercase tracking-wider mb-3">Active Resistance Genes (CARD)</p>
                  <div className="space-y-2">
                    {result.active_mrsa_loci.map((locus: any) => (
                      <div key={locus.feature} className={`rounded-lg border p-2.5 ${locus.mrsa_defining ? "border-red-400/30 bg-red-500/5" : "border-amber-400/20 bg-amber-500/5"}`}>
                        <div className="flex items-center justify-between mb-1">
                          <span className={`text-xs font-semibold ${locus.mrsa_defining ? "text-red-300" : "text-amber-300"}`}>
                            {locus.gene}
                            {locus.mrsa_defining && <span className="ml-2 text-[10px] bg-red-500/30 px-1.5 py-0.5 rounded-full text-red-200">MRSA-defining</span>}
                          </span>
                          <span className={`text-[10px] ${priorityColor(locus.priority)}`}>{locus.priority}</span>
                        </div>
                        <p className="text-[10px] text-slate-400 leading-tight">{locus.drug_class}</p>
                      </div>
                    ))}
                  </div>
                </GlowCard>
              )}

              {/* SHAP top features */}
              {result.top_features?.length > 0 && (
                <GlowCard className="p-4">
                  <p className="text-xs text-slate-400 uppercase tracking-wider mb-3">SHAP — Top Contributing Features</p>
                  <div className="space-y-2">
                    {result.top_features.map((f: any) => {
                      const info = getCardInfo(f.feature);
                      const pct = Math.abs(f.shap) * 100;
                      const pushesResistance = f.shap > 0;
                      return (
                        <div key={f.feature}>
                          <div className="flex justify-between text-xs mb-0.5">
                            <span className={info?.mrsa_defining ? "text-red-300 font-medium" : "text-slate-300 font-mono"}>
                              {f.feature.replace("gene_", "")}
                              {info && <span className="ml-1 text-slate-500">({info.priority})</span>}
                            </span>
                            <span className={pushesResistance ? "text-red-400" : "text-emerald-400"}>
                              {pushesResistance ? "↑ resistant" : "↓ susceptible"}
                            </span>
                          </div>
                          <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
                            <motion.div className="h-full rounded-full"
                              style={{ background: pushesResistance ? "#ef4444" : "#10b981" }}
                              initial={{ width: 0 }} animate={{ width: `${Math.min(pct * 10, 100)}%` }}
                              transition={{ duration: 0.6 }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </GlowCard>
              )}

              {/* Per-model comparison */}
              {result.model_comparisons && Object.keys(result.model_comparisons).length > 0 && (
                <GlowCard className="p-4">
                  <p className="text-xs text-slate-400 uppercase tracking-wider mb-3">Per-Model Predictions</p>
                  <div className="space-y-2">
                    {Object.entries(result.model_comparisons as Record<string, any>).map(([name, m]) => (
                      <div key={name} className="flex items-center justify-between text-xs">
                        <span style={{ color: MODEL_COLORS[name] ?? "#94a3b8" }} className="font-medium">{name}</span>
                        <span className={m.prediction === 1 ? "text-red-400 font-semibold" : "text-emerald-400 font-semibold"}>{m.label}</span>
                        <span className="text-slate-400">{m.prob_resistant.toFixed(1)}% resistant</span>
                      </div>
                    ))}
                  </div>
                </GlowCard>
              )}

              {/* Data sources */}
              <GlowCard className="p-4">
                <p className="text-xs text-slate-500 uppercase tracking-wider mb-2">Data Sources</p>
                {(result.data_sources ?? [
                  "NCBI Pathogen Detection — Staphylococcus aureus AMR genotypes",
                  "CARD (Comprehensive Antibiotic Resistance Database) v3.2+",
                  "Li et al. (2025) Antibiotics 14(8):771",
                  "Zhang et al. (2022) Bioinformatics 38(2):325",
                ]).map((s: string) => (
                  <p key={s} className="text-xs text-slate-500 leading-relaxed">• {s}</p>
                ))}
              </GlowCard>
            </AnimatePresence>
          ) : (
            <GlowCard className="p-8 text-center">
              <Dna size={40} className="text-teal-400 mx-auto mb-3 opacity-50" />
              <p className="text-sm text-slate-400">Toggle gene features and click <span className="text-teal-300 font-medium">Predict Resistance</span></p>
              <p className="text-xs text-slate-500 mt-2">
                mecA/mecC = MRSA (PBP2a mechanism). All gene context from CARD + peer-reviewed literature.
              </p>
            </GlowCard>
          )}
        </div>
      </div>
      </>}
    </div>
  );
}
