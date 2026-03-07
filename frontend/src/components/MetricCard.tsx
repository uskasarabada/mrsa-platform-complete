"use client";
import { motion, useMotionValue, useTransform, animate } from "framer-motion";
import { useEffect } from "react";
import { GlowCard } from "./GlowCard";

interface MetricCardProps {
  label: string;
  value: number;         // 0–1 fraction or raw
  display?: "percent" | "raw";
  color?: string;
  delay?: number;
  tooltip?: string;
}

function AnimatedNumber({ value, display }: { value: number; display: "percent" | "raw" }) {
  const mv = useMotionValue(0);
  const rounded = useTransform(mv, (v) =>
    display === "percent" ? `${(v * 100).toFixed(1)}%` : v.toFixed(4)
  );

  useEffect(() => {
    const ctrl = animate(mv, value, { duration: 1.2, ease: "easeOut" });
    return ctrl.stop;
  }, [value]);

  return <motion.span>{rounded}</motion.span>;
}

export function MetricCard({ label, value, display = "percent", color = "#0d9488", delay = 0, tooltip }: MetricCardProps) {
  const pct = display === "percent" ? value * 100 : value * 100;

  return (
    <GlowCard delay={delay} className="p-5">
      <p className="text-xs text-slate-400 uppercase tracking-wider mb-2">{label}</p>
      <p className="text-3xl font-bold text-white mb-3" title={tooltip}>
        <AnimatedNumber value={value} display={display} />
      </p>
      {/* Progress bar */}
      <div className="h-1.5 bg-white/10 rounded-full overflow-hidden">
        <motion.div
          className="h-full rounded-full"
          style={{ backgroundColor: color }}
          initial={{ width: 0 }}
          animate={{ width: `${Math.min(pct, 100)}%` }}
          transition={{ duration: 1.2, delay: delay + 0.2, ease: "easeOut" }}
        />
      </div>
    </GlowCard>
  );
}
