"use client";
import Link from "next/link";
import { motion } from "framer-motion";
import { ArrowRight, Dna, Brain, FlaskConical, GitMerge, ShieldAlert, TrendingUp } from "lucide-react";
import { GlowCard } from "@/components/GlowCard";

const fadeUp = (delay = 0) => ({
  initial: { opacity: 0, y: 28 },
  animate: { opacity: 1, y: 0 },
  transition: { duration: 0.6, delay, ease: "easeOut" },
});

const WHY_CARDS = [
  {
    icon: ShieldAlert,
    color: "text-red-400",
    bg: "bg-red-500/10 border-red-500/20",
    title: "The MRSA Crisis",
    body: "Methicillin-resistant Staphylococcus aureus (MRSA) causes over 100,000 deaths annually worldwide. Oxacillin resistance, a proxy for methicillin resistance, renders first-line antibiotics ineffective — making rapid, accurate prediction critical for clinical outcomes.",
  },
  {
    icon: Dna,
    color: "text-teal-400",
    bg: "bg-teal/10 border-teal/20",
    title: "Why SNP Data?",
    body: "Single-nucleotide polymorphisms (SNPs) capture the genetic variation across bacterial isolates. SNP-based approaches allow us to identify genomic signatures associated with resistance without assuming prior knowledge of which genes are involved.",
  },
  {
    icon: Brain,
    color: "text-indigo-400",
    bg: "bg-indigo/10 border-indigo/20",
    title: "Why Machine Learning?",
    body: "Resistance phenotypes arise from complex, multi-locus interactions that traditional statistical tests may not capture. ML models can identify non-linear patterns across thousands of SNPs simultaneously, achieving higher predictive accuracy than single-marker approaches.",
  },
  {
    icon: FlaskConical,
    color: "text-violet-400",
    bg: "bg-violet/10 border-violet/20",
    title: "Why Interpretability?",
    body: "A black-box predictor has limited scientific value. SHAP values and feature importance rankings allow us to ask which mutations are most associated with resistance — providing hypotheses for follow-up wet-lab investigation and connecting computation to biology.",
  },
  {
    icon: GitMerge,
    color: "text-emerald-400",
    bg: "bg-emerald/10 border-emerald/20",
    title: "Interdisciplinary Design",
    body: "This project integrates genomics, statistics, and software engineering. The pipeline spans data ingestion, preprocessing, model comparison, and interpretable inference — reflecting the full scientific method in computational form.",
  },
  {
    icon: TrendingUp,
    color: "text-cyan-400",
    bg: "bg-cyan/10 border-cyan/20",
    title: "Why This Fits RMP",
    body: "RMP's emphasis on mentorship-driven, rigorous research makes it the ideal environment to deepen this work. The project demands advanced quantitative reasoning, hypothesis-driven model selection, and the intellectual discipline to distinguish predictive association from causal mechanism.",
  },
];

const PIPELINE_STEPS = [
  { n: "01", label: "Ingest", desc: "Load SNP matrix & phenotype labels" },
  { n: "02", label: "Preprocess", desc: "Normalize, impute, filter variance" },
  { n: "03", label: "Train", desc: "LR · RF · XGBoost · SVM" },
  { n: "04", label: "Evaluate", desc: "AUC · F1 · Precision · Recall" },
  { n: "05", label: "Interpret", desc: "SHAP values · Feature rankings" },
  { n: "06", label: "Report", desc: "Mutation table · Research summary" },
];

export default function HomePage() {
  return (
    <div className="grid-bg min-h-screen">
      {/* Hero */}
      <section
        className="relative px-10 pt-24 pb-20 overflow-hidden"
        style={{
          background:
            "radial-gradient(ellipse 90% 60% at 50% -10%, rgba(13,148,136,0.18) 0%, transparent 65%), radial-gradient(ellipse 60% 40% at 90% 110%, rgba(99,102,241,0.12) 0%, transparent 60%)",
        }}
      >
        {/* Floating DNA dots */}
        {[...Array(12)].map((_, i) => (
          <motion.div
            key={i}
            className="absolute rounded-full bg-teal-400/20"
            style={{
              width:  Math.random() * 6 + 3,
              height: Math.random() * 6 + 3,
              left:   `${Math.random() * 100}%`,
              top:    `${Math.random() * 100}%`,
            }}
            animate={{ y: [0, -18, 0], opacity: [0.3, 0.8, 0.3] }}
            transition={{ duration: 3 + Math.random() * 4, repeat: Infinity, delay: Math.random() * 3 }}
          />
        ))}

        <motion.div {...fadeUp(0)} className="max-w-3xl">
          <motion.span
            {...fadeUp(0.05)}
            className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-teal/10 border border-teal/25 text-teal-300 text-xs font-medium mb-6"
          >
            <Dna size={12} /> Computational Genomics · Antibiotic Resistance
          </motion.span>

          <motion.h1 {...fadeUp(0.1)} className="text-5xl font-bold text-white leading-tight mb-6">
            Predicting MRSA{" "}
            <span className="bg-gradient-to-r from-teal-300 to-cyan-400 bg-clip-text text-transparent">
              Oxacillin Resistance
            </span>{" "}
            from Genomic SNPs
          </motion.h1>

          <motion.p {...fadeUp(0.2)} className="text-slate-400 text-lg leading-relaxed mb-8 max-w-2xl">
            A machine learning research platform that trains interpretable classifiers on{" "}
            <em>Staphylococcus aureus</em> SNP data to predict antibiotic resistance and identify
            the genetic mutations most strongly associated with the MRSA phenotype.
          </motion.p>

          <motion.p
            {...fadeUp(0.25)}
            className="text-xs text-slate-500 italic mb-8 border-l-2 border-teal/30 pl-4"
          >
            "To what extent can machine learning models trained on genomic SNP features predict
            oxacillin resistance in <em>S. aureus</em>, and which mutations most strongly drive
            MRSA-associated resistance patterns?"
          </motion.p>

          <motion.div {...fadeUp(0.3)} className="flex gap-4 flex-wrap">
            <Link href="/dataset">
              <motion.button
                whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}
                className="flex items-center gap-2 px-6 py-3 bg-teal text-white rounded-xl font-semibold text-sm hover:bg-teal-400 transition-colors shadow-glow"
              >
                Explore Dataset <ArrowRight size={16} />
              </motion.button>
            </Link>
            <Link href="/train">
              <motion.button
                whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}
                className="flex items-center gap-2 px-6 py-3 glass border border-white/10 text-slate-200 rounded-xl font-semibold text-sm hover:border-teal/40 transition-all"
              >
                View Pipeline <ArrowRight size={16} />
              </motion.button>
            </Link>
          </motion.div>
        </motion.div>
      </section>

      {/* Pipeline steps */}
      <section className="px-10 py-14 border-t border-white/5">
        <motion.p {...fadeUp(0)} className="text-xs uppercase tracking-widest text-teal-400 mb-6">
          Research Pipeline
        </motion.p>
        <div className="grid grid-cols-6 gap-3">
          {PIPELINE_STEPS.map(({ n, label, desc }, i) => (
            <motion.div
              key={n}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.07, duration: 0.4 }}
              className="glass rounded-xl p-4 border border-white/5 hover:border-teal/30 transition-colors group"
            >
              <p className="text-2xl font-bold text-teal/40 group-hover:text-teal/70 transition-colors mb-2 font-mono">{n}</p>
              <p className="text-sm font-semibold text-white mb-1">{label}</p>
              <p className="text-xs text-slate-500">{desc}</p>
            </motion.div>
          ))}
        </div>
      </section>

      {/* Why this matters — 6-card grid */}
      <section className="px-10 py-14 border-t border-white/5">
        <motion.div {...fadeUp(0)} className="mb-8">
          <p className="text-xs uppercase tracking-widest text-teal-400 mb-2">Research Context</p>
          <h2 className="text-2xl font-bold text-white">Why This Research Matters</h2>
        </motion.div>
        <div className="grid grid-cols-3 gap-5">
          {WHY_CARDS.map(({ icon: Icon, color, bg, title, body }, i) => (
            <GlowCard key={title} delay={i * 0.08} className="p-6">
              <div className={`inline-flex p-2 rounded-lg border mb-4 ${bg}`}>
                <Icon size={18} className={color} />
              </div>
              <h3 className="font-semibold text-white mb-2">{title}</h3>
              <p className="text-sm text-slate-400 leading-relaxed">{body}</p>
            </GlowCard>
          ))}
        </div>
      </section>

      {/* Footer */}
      <footer className="px-10 py-8 border-t border-white/5 text-center text-xs text-slate-600">
        MRSA SNP Predictor · Research Demo Platform ·{" "}
        <span className="text-slate-500">Synthetic demo data — not real patient or isolate data</span>
      </footer>
    </div>
  );
}
