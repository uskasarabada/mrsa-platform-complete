import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function pct(val: number) {
  return `${(val * 100).toFixed(1)}%`;
}

export const MODEL_COLORS: Record<string, string> = {
  // Ensemble A — tree-based
  "Random Forest":          "#0d9488",
  "XGBoost":                "#f59e0b",
  "Extra Trees":            "#10b981",
  "Balanced Random Forest": "#14b8a6",
  // Ensemble B — linear/kernel
  "Logistic Regression":    "#6366f1",
  "SVM":                    "#8b5cf6",
  "Linear SVM":             "#a78bfa",
  "L2 Regularized LR":      "#818cf8",
};
