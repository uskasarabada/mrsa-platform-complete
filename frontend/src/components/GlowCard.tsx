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
  teal:    "hover:shadow-[0_0_24px_rgba(13,148,136,0.30)] hover:border-teal/40",
  indigo:  "hover:shadow-[0_0_24px_rgba(99,102,241,0.30)] hover:border-indigo/40",
  violet:  "hover:shadow-[0_0_24px_rgba(139,92,246,0.30)] hover:border-violet/40",
  emerald: "hover:shadow-[0_0_24px_rgba(16,185,129,0.30)] hover:border-emerald/40",
  none:    "",
};

export function GlowCard({ children, className, glow = "teal", delay = 0, hover = true }: GlowCardProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay, ease: "easeOut" }}
      whileHover={hover ? { y: -3, transition: { duration: 0.2 } } : undefined}
      className={cn(
        "glass rounded-2xl border border-white/7 transition-all duration-300",
        glowMap[glow],
        className
      )}
    >
      {children}
    </motion.div>
  );
}
