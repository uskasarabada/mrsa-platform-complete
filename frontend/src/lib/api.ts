const BASE = "/api";

async function req<T>(path: string, opts?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail ?? "Request failed");
  }
  return res.json();
}

const J = (body: any): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  // Core dataset & training
  health:          () => req<any>("/health"),
  modelStatus:     () => req<any>("/model-status"),
  loadDemo:        () => req<any>("/demo"),
  datasetSummary:  () => req<any>("/dataset/summary"),
  preprocess:      (body: any)     => req<any>("/preprocess", J(body)),
  train:           (body: any)     => req<any>("/train",      J(body)),
  results:         ()              => req<any>("/results"),
  analytics:       ()              => req<any>("/analytics"),
  insights:        (model: string) => req<any>(`/insights/${encodeURIComponent(model)}`),

  // Test-set prediction
  testIsolates:    () => req<any>("/test-isolates"),
  predictSample:   (id: string, ensembleMode?: string) =>
    req<any>(`/predict/sample/${encodeURIComponent(id)}${ensembleMode ? `?ensemble_mode=${ensembleMode}` : ""}`),

  // CSV-driven SNP predictor (no upload needed)
  features:             () => req<{ feature_names: string[] }>("/features"),
  isolatesList:         () => req<{ isolates: { id: string; label: number }[] }>("/isolates"),
  isolateValues:        (id: string) =>
    req<{ isolate_id: string; values: Record<string, number>; label: number }>(`/isolates/${encodeURIComponent(id)}`),
  predictCustomProfile: (body: { snp_profile: Record<string, number>; model?: string }) =>
    req<any>("/predict/custom", J(body)),
  autoTrain:            () => req<any>("/auto-train", { method: "POST" }),

  // Legacy custom predict
  predictCustom:   (body: any) => req<any>("/predict", J(body)),

  // Mutation analysis
  predictMutations: (body: { mutations: string[] }) => req<any>("/predict/mutations", J(body)),
  analyzeMutation:  (mutation: string) => req<any>(`/mutations/analyze/${encodeURIComponent(mutation)}`),
  getGeneResearch:  (gene: string)     => req<any>(`/research/${encodeURIComponent(gene)}`),
  analyzeScenario:  (scenario: string) => req<any>("/analyze/scenario", J({ scenario })),

  // File upload (kept for compatibility)
  uploadDataset: async (snpFile: File, metaFile?: File) => {
    const fd = new FormData();
    fd.append("snp_file", snpFile);
    if (metaFile) fd.append("meta_file", metaFile);
    return req<any>("/upload", { method: "POST", body: fd });
  },
};
