import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function pct(val: number) {
  return `${(val * 100).toFixed(1)}%`;
}

export const MODEL_COLORS: Record<string, string> = {
  "Logistic Regression": "#6366f1",
  "Random Forest":       "#0d9488",
  "XGBoost":             "#f59e0b",
  "SVM":                 "#8b5cf6",
};
