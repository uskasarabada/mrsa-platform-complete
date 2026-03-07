"use client";
import { motion } from "framer-motion";

interface SectionHeaderProps {
  eyebrow?: string;
  title: string;
  subtitle?: string;
}

export function SectionHeader({ eyebrow, title, subtitle }: SectionHeaderProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
      className="mb-10"
    >
      {eyebrow && (
        <p className="text-xs font-semibold uppercase tracking-[0.15em] text-teal-400 mb-3">
          {eyebrow}
        </p>
      )}
      <h1 className="text-3xl font-bold text-white mb-3">{title}</h1>
      {subtitle && (
        <p className="text-slate-400 max-w-2xl leading-relaxed">{subtitle}</p>
      )}
    </motion.div>
  );
}
