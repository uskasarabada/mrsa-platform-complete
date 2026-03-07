const BASE = "/api";

async function req<T>(path: string, opts?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail ?? "Request failed");
  }
  return res.json();
}

export const api = {
  health:       ()            => req<{ status: string; demo_ready: boolean }>("/health"),
  loadDemo:     ()            => req<any>("/demo"),
  datasetSummary: ()          => req<any>("/dataset/summary"),
  preprocess:   (body: any)   => req<any>("/preprocess", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  train:        (body: any)   => req<any>("/train",      { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  results:      ()            => req<any>("/results"),
  insights:     (model: string) => req<any>(`/insights/${encodeURIComponent(model)}`),
  testIsolates: ()            => req<any>("/test-isolates"),
  predictSample:(id: string, ensembleMode?: string)  => req<any>(`/predict/sample/${encodeURIComponent(id)}${ensembleMode ? `?ensemble_mode=${ensembleMode}` : ''}`),
  predictCustom:(body: any)   => req<any>("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),

  // Mutation-based prediction APIs
  predictMutations: (body: { mutations: string[] }) => req<any>("/predict/mutations", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  analyzeMutation: (mutation: string) => req<any>(`/mutations/analyze/${encodeURIComponent(mutation)}`),
  getGeneResearch: (gene: string) => req<any>(`/research/${encodeURIComponent(gene)}`),

  uploadDataset: async (snpFile: File, metaFile?: File) => {
    const fd = new FormData();
    fd.append("snp_file", snpFile);
    if (metaFile) fd.append("meta_file", metaFile);
    return req<any>("/upload", { method: "POST", body: fd });
  },
};
