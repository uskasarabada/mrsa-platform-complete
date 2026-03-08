"use client";
import { motion } from "framer-motion";
import { cn } from "@/lib/utils";

interface GlowCardProps {
  children: React.ReactNode;
  className?: string;
  glow?: "teal" | "indigo" | "violet" | "emerald" | "none";
  delay?: number;
  hover?: boolean;
}

const glowMap = {
  teal:    "hover:shadow-[0_0_28px_rgba(13,148,136,0.32)] hover:border-teal/40",
  indigo:  "hover:shadow-[0_0_28px_rgba(99,102,241,0.32)] hover:border-indigo/40",
  violet:  "hover:shadow-[0_0_28px_rgba(139,92,246,0.32)] hover:border-violet/40",
  emerald: "hover:shadow-[0_0_28px_rgba(16,185,129,0.32)] hover:border-emerald/40",
  none:    "",
};

export function GlowCard({ children, className, glow = "teal", delay = 0, hover = true }: GlowCardProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 18, scale: 0.98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ duration: 0.45, delay, ease: [0.23, 1, 0.32, 1] }}
      whileHover={hover ? { y: -4, scale: 1.01, transition: { duration: 0.2, ease: "easeOut" } } : undefined}
      whileTap={hover ? { scale: 0.99 } : undefined}
      className={cn(
        "glass rounded-2xl border border-white/7 transition-all duration-300 relative overflow-hidden",
        glowMap[glow],
        className
      )}
    >
      {/* Subtle inner highlight on hover */}
      <motion.div
        className="absolute inset-0 rounded-2xl pointer-events-none"
        initial={{ opacity: 0 }}
        whileHover={{ opacity: 1 }}
        transition={{ duration: 0.3 }}
        style={{
          background:
            "linear-gradient(135deg, rgba(255,255,255,0.04) 0%, transparent 60%)",
        }}
      />
      {children}
    </motion.div>
  );
}
