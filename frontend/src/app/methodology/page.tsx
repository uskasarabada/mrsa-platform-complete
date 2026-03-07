"use client";
import { motion } from "framer-motion";
import { SectionHeader } from "@/components/SectionHeader";
import { GlowCard } from "@/components/GlowCard";
import { BookOpen, AlertCircle, Lightbulb, Target, FlaskConical, GraduationCap } from "lucide-react";

const STEPS = [
  { n: "01", title: "Data Collection", icon: FlaskConical, color: "text-teal-400", bg: "bg-teal/10 border-teal/20",
    content: `Genomic SNP data for Staphylococcus aureus isolates is obtained from public repositories such as PATRIC/BV-BRC, NCBI Pathogen Detection, or ENA. Each isolate requires: (1) a binary phenotype label indicating oxacillin resistance or susceptibility, and (2) a SNP matrix where columns represent genomic variant positions and values indicate allele presence (1) or absence (0). Phenotype labels may be derived from MIC values using CLSI/EUCAST breakpoints, or from existing curated AMR metadata.` },
  { n: "02", title: "Preprocessing", icon: Target, color: "text-indigo-400", bg: "bg-indigo/10 border-indigo/20",
    content: `Raw SNP matrices are often noisy and high-dimensional. The preprocessing pipeline: normalizes phenotype labels across naming conventions (R/S, 1/0, Resistant/Susceptible); imputes missing values using column-wise medians; removes near-constant SNPs via a variance threshold filter (eliminating features that carry no signal); applies a stratified 80/20 train/test split to preserve class ratios; and applies StandardScaler where required by model architecture (LR, SVM).` },
  { n: "03", title: "Model Training & Selection", icon: BookOpen, color: "text-violet-400", bg: "bg-violet/10 border-violet/20",
    content: `Four classifiers are trained and compared: Logistic Regression (L2-regularized, class-balanced), Random Forest (200 trees, balanced weights), XGBoost (gradient boosting with early stopping), and SVM (RBF kernel, class-balanced). All models are evaluated on the held-out test set. Stratified 5-fold cross-validation provides an unbiased AUC estimate and confidence interval. The best model is selected by ROC-AUC, with F1 as a tiebreaker given class imbalance.` },
  { n: "04", title: "Evaluation", icon: Target, color: "text-emerald-400", bg: "bg-emerald/10 border-emerald/20",
    content: `Because MRSA datasets are often class-imbalanced (more resistant than susceptible isolates), accuracy alone is insufficient. Key metrics: ROC-AUC measures discrimination across all classification thresholds. F1 score balances precision and recall. Recall (sensitivity) is especially important in clinical contexts — a missed MRSA case is more dangerous than a false alarm. Confusion matrices identify systematic error patterns. All metrics are reported on the stratified test set and via cross-validation.` },
  { n: "05", title: "Interpretability", icon: Lightbulb, color: "text-cyan-400", bg: "bg-cyan/10 border-cyan/20",
    content: `Feature importance from tree models and SHAP (SHapley Additive exPlanations) values provide two complementary views of which SNPs drive predictions. SHAP is particularly valuable because it provides per-sample, signed contributions — showing not just which features matter globally, but whether each feature pushes a specific isolate toward or away from resistance. Features overlapping known MRSA loci (mecA, SCCmec, pbp2a) are flagged, though all biological interpretations require independent validation.` },
];

const LIMITATIONS = [
  "Class imbalance: most public S. aureus datasets contain more resistant than susceptible isolates, which can bias models toward over-predicting resistance.",
  "Dataset representativeness: isolates from specific geographic regions, clinical settings, or time periods may not generalize to other populations.",
  "SNP calling methodology: different variant callers and reference genomes produce different SNP matrices, affecting reproducibility across datasets.",
  "Overfitting risk in high-dimensional data: with many more features than samples, regularization and cross-validation are essential but may not fully prevent overfitting.",
  "Predictive association ≠ causal mechanism: a high-importance SNP may be in linkage disequilibrium with the true causal variant, or may reflect population structure rather than resistance biology.",
  "Wet-lab validation required: computational predictions must be confirmed by phenotypic assays, genome-wide association studies, or gene knockout experiments before clinical or mechanistic conclusions are drawn.",
];

const FUTURE = [
  "Expand to additional antibiotics (vancomycin, daptomycin, linezolid) for multi-drug resistance profiling.",
  "Incorporate pan-genome features (accessory gene presence/absence) alongside core SNPs.",
  "Apply phylogeny-aware train/test splitting to prevent inflated performance from clonal isolate overlap.",
  "Implement GWAS-style association testing (Fisher's exact, Cochran-Armitage) as a baseline for comparison.",
  "Deploy a real-time prediction API with genomic data upload for clinical decision support research.",
  "Investigate deep learning approaches (graph neural networks on genome graphs) for non-linear mutation interaction modeling.",
];

export default function MethodologyPage() {
  return (
    <div className="p-10 min-h-screen grid-bg">
      <SectionHeader
        eyebrow="Methods & Rationale"
        title="Research Methodology"
        subtitle="A step-by-step account of the computational pipeline, scientific guardrails, limitations, and future research directions."
      />

      {/* Pipeline steps */}
      <div className="space-y-4 mb-10">
        {STEPS.map(({ n, title, icon: Icon, color, bg, content }, i) => (
          <GlowCard key={n} delay={i * 0.07} className="p-6">
            <div className="flex gap-5">
              <div className={`flex-shrink-0 inline-flex p-2.5 rounded-xl border h-fit ${bg}`}>
                <Icon size={18} className={color} />
              </div>
              <div>
                <div className="flex items-center gap-3 mb-2">
                  <span className="text-xs font-mono text-slate-500">{n}</span>
                  <h3 className="font-semibold text-white">{title}</h3>
                </div>
                <p className="text-sm text-slate-400 leading-relaxed">{content}</p>
              </div>
            </div>
          </GlowCard>
        ))}
      </div>

      {/* Limitations */}
      <GlowCard className="p-6 mb-6" glow="indigo">
        <div className="flex items-center gap-2 mb-4">
          <AlertCircle size={16} className="text-amber-400" />
          <p className="text-sm font-semibold text-white">Known Limitations</p>
        </div>
        <ul className="space-y-2">
          {LIMITATIONS.map((l, i) => (
            <motion.li key={i} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.06 }}
              className="flex gap-3 text-sm text-slate-400">
              <span className="text-amber-400/60 flex-shrink-0 mt-0.5">→</span>
              {l}
            </motion.li>
          ))}
        </ul>
      </GlowCard>

      {/* Future directions */}
      <GlowCard className="p-6 mb-10" glow="teal">
        <div className="flex items-center gap-2 mb-4">
          <Lightbulb size={16} className="text-teal-400" />
          <p className="text-sm font-semibold text-white">Future Research Directions</p>
        </div>
        <ul className="space-y-2">
          {FUTURE.map((f, i) => (
            <motion.li key={i} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.06 }}
              className="flex gap-3 text-sm text-slate-400">
              <span className="text-teal-400/60 flex-shrink-0 mt-0.5">→</span>
              {f}
            </motion.li>
          ))}
        </ul>
      </GlowCard>

      {/* Why RMP */}
      <GlowCard className="p-8" glow="violet">
        <div className="flex items-center gap-2 mb-5">
          <GraduationCap size={18} className="text-violet-400" />
          <p className="font-semibold text-white">Why This Project Aligns with RMP</p>
        </div>
        <div className="grid grid-cols-2 gap-6 text-sm text-slate-400 leading-relaxed">
          <div>
            <p className="text-violet-300 font-medium mb-2 text-xs uppercase tracking-wider">Interdisciplinary Inquiry</p>
            <p>This project sits at the intersection of computational biology, statistics, and machine learning — precisely the kind of cross-disciplinary research that RMP is designed to support. No single field provides a complete solution; the strongest work requires fluency across all three.</p>
          </div>
          <div>
            <p className="text-violet-300 font-medium mb-2 text-xs uppercase tracking-wider">Advanced Quantitative Reasoning</p>
            <p>Choosing between models requires understanding bias-variance tradeoffs, regularization, and the statistical implications of class imbalance. Interpreting SHAP values demands familiarity with Shapley theory from cooperative game theory — a level of mathematical sophistication that RMP mentorship can help develop rigorously.</p>
          </div>
          <div>
            <p className="text-violet-300 font-medium mb-2 text-xs uppercase tracking-wider">Process-Based Investigation</p>
            <p>The research question is explicitly process-based: it asks not just whether prediction is possible, but to what extent, under what conditions, and which mutations drive it. This structure mirrors a real scientific investigation rather than a demonstration exercise.</p>
          </div>
          <div>
            <p className="text-violet-300 font-medium mb-2 text-xs uppercase tracking-wider">Mentorship Potential</p>
            <p>RMP's mentorship model is ideal for deepening this work. Open questions — phylogeny-aware validation, multi-drug resistance modeling, pan-genome integration — each represent a semester-scale research thread that would benefit directly from expert guidance in computational genomics or infectious disease.</p>
          </div>
        </div>
      </GlowCard>
    </div>
  );
}
