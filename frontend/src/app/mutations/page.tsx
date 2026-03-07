'use client';

import { useState, useEffect } from 'react';
import { api } from '@/lib/api';
import { GlowCard } from '@/components/GlowCard';
import { MetricCard } from '@/components/MetricCard';
import { SectionHeader } from '@/components/SectionHeader';

interface MutationAnalysis {
  mutation: string;
  gene: string;
  threat_level: 'low' | 'medium' | 'high' | 'critical';
  likelihood: number;
  confidence: number;
  research_evidence: string[];
  prevention_strategies: string[];
  isef_compliance: {
    ethical_considerations: string[];
    research_integrity: string[];
    scientific_validity: string[];
  };
}

interface PredictionResult {
  prediction: number;
  probability_resistant: number;
  probability_sensitive: number;
  confidence: number;
  feature_importance: Record<string, number>;
  mutation_analysis: MutationAnalysis[];
}

export default function MutationsPage() {
  const [mutations, setMutations] = useState<string>('');
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handlePredict = async () => {
    if (!mutations.trim()) {
      setError('Please enter at least one mutation');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const mutationList = mutations.split('\n').map(m => m.trim()).filter(m => m);
      const result = await api.predictMutations({ mutations: mutationList });
      setPrediction(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction failed');
    } finally {
      setLoading(false);
    }
  };

  const getThreatColor = (level: string) => {
    switch (level) {
      case 'critical': return 'text-red-400';
      case 'high': return 'text-orange-400';
      case 'medium': return 'text-yellow-400';
      case 'low': return 'text-green-400';
      default: return 'text-gray-400';
    }
  };

  const getThreatBg = (level: string) => {
    switch (level) {
      case 'critical': return 'bg-red-900/20 border-red-500/30';
      case 'high': return 'bg-orange-900/20 border-orange-500/30';
      case 'medium': return 'bg-yellow-900/20 border-yellow-500/30';
      case 'low': return 'bg-green-900/20 border-green-500/30';
      default: return 'bg-gray-900/20 border-gray-500/30';
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 p-8">
      <div className="max-w-6xl mx-auto space-y-8">
        <SectionHeader
          title="Mutation-Based Prediction"
          subtitle="Analyze antibiotic resistance based on genetic mutations"
        />

        <GlowCard>
          <div className="space-y-6">
            <div>
              <label className="block text-sm font-medium text-gray-300 mb-2">
                Enter Mutations (one per line)
              </label>
              <textarea
                value={mutations}
                onChange={(e) => setMutations(e.target.value)}
                placeholder="Example:
gyrA_S81F
parC_S80R
gyrB_E466D"
                className="w-full h-32 bg-slate-800/50 border border-slate-600 rounded-lg px-4 py-3 text-white placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-purple-500 focus:border-transparent"
              />
              <p className="text-sm text-gray-400 mt-2">
                Enter mutations in standard format (e.g., gene_position_change)
              </p>
            </div>

            <button
              onClick={handlePredict}
              disabled={loading}
              className="w-full bg-gradient-to-r from-purple-600 to-blue-600 hover:from-purple-700 hover:to-blue-700 disabled:opacity-50 disabled:cursor-not-allowed text-white font-semibold py-3 px-6 rounded-lg transition-all duration-200"
            >
              {loading ? 'Analyzing...' : 'Predict Resistance'}
            </button>

            {error && (
              <div className="bg-red-900/20 border border-red-500/30 rounded-lg p-4">
                <p className="text-red-400">{error}</p>
              </div>
            )}
          </div>
        </GlowCard>

        {prediction && (
          <div className="space-y-6">
            <GlowCard>
              <h3 className="text-xl font-semibold text-white mb-4">Prediction Results</h3>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <MetricCard
                  label="Resistance Probability"
                  value={prediction.probability_resistant}
                  display="percent"
                  color={prediction.probability_resistant > 0.5 ? '#ef4444' : '#10b981'}
                />
                <MetricCard
                  label="Sensitivity Probability"
                  value={prediction.probability_sensitive}
                  display="percent"
                  color="#3b82f6"
                />
                <MetricCard
                  label="Confidence"
                  value={prediction.confidence}
                  display="percent"
                  color="#8b5cf6"
                />
              </div>
            </GlowCard>

            <GlowCard>
              <h3 className="text-xl font-semibold text-white mb-4">Mutation Analysis</h3>
              <div className="space-y-4">
                {prediction.mutation_analysis.map((analysis, index) => (
                  <div key={index} className={`border rounded-lg p-4 ${getThreatBg(analysis.threat_level)}`}>
                    <div className="flex justify-between items-start mb-3">
                      <div>
                        <h4 className="text-lg font-medium text-white">{analysis.mutation}</h4>
                        <p className="text-gray-300">Gene: {analysis.gene}</p>
                      </div>
                      <div className="text-right">
                        <span className={`text-sm font-medium ${getThreatColor(analysis.threat_level)}`}>
                          {analysis.threat_level.toUpperCase()} THREAT
                        </span>
                        <p className="text-sm text-gray-400">
                          {(analysis.likelihood * 100).toFixed(1)}% likelihood
                        </p>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-4">
                      <div>
                        <h5 className="text-sm font-medium text-gray-300 mb-2">Research Evidence</h5>
                        <ul className="text-sm text-gray-400 space-y-1">
                          {analysis.research_evidence.slice(0, 3).map((evidence, i) => (
                            <li key={i} className="flex items-start">
                              <span className="text-purple-400 mr-2">•</span>
                              {evidence}
                            </li>
                          ))}
                        </ul>
                      </div>

                      <div>
                        <h5 className="text-sm font-medium text-gray-300 mb-2">Prevention Strategies</h5>
                        <ul className="text-sm text-gray-400 space-y-1">
                          {analysis.prevention_strategies.slice(0, 3).map((strategy, i) => (
                            <li key={i} className="flex items-start">
                              <span className="text-green-400 mr-2">•</span>
                              {strategy}
                            </li>
                          ))}
                        </ul>
                      </div>
                    </div>

                    <div className="border-t border-slate-600 pt-4">
                      <h5 className="text-sm font-medium text-gray-300 mb-2">ISEF Compliance</h5>
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs text-gray-400">
                        <div>
                          <span className="text-blue-400">Ethical:</span>
                          <ul className="mt-1 space-y-1">
                            {analysis.isef_compliance.ethical_considerations.slice(0, 2).map((item, i) => (
                              <li key={i}>• {item}</li>
                            ))}
                          </ul>
                        </div>
                        <div>
                          <span className="text-blue-400">Integrity:</span>
                          <ul className="mt-1 space-y-1">
                            {analysis.isef_compliance.research_integrity.slice(0, 2).map((item, i) => (
                              <li key={i}>• {item}</li>
                            ))}
                          </ul>
                        </div>
                        <div>
                          <span className="text-blue-400">Validity:</span>
                          <ul className="mt-1 space-y-1">
                            {analysis.isef_compliance.scientific_validity.slice(0, 2).map((item, i) => (
                              <li key={i}>• {item}</li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </GlowCard>
          </div>
        )}
      </div>
    </div>
  );
}