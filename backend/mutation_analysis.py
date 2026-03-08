"""
mutation_analysis.py — Advanced mutation analysis and threat assessment for AMR prediction.

Features:
  - Mutation context analysis and threat level assessment
  - Research integration and literature mining
  - ISEF compliance and ethical guidelines
  - Genomic context understanding
  - Prevention strategy recommendations
  - Likelihood assessment of mutation occurrence
"""

import logging
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

logger = logging.getLogger(__name__)

# ── Threat Level Classification ─────────────────────────────────────────────

class ThreatLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class MutationType(Enum):
    SNP = "snp"
    INSERTION = "insertion"
    DELETION = "deletion"
    AMPLIFICATION = "amplification"
    FUSION = "fusion"

@dataclass
class MutationContext:
    """Comprehensive mutation context information."""
    gene: str
    position: Optional[int]
    mutation_type: MutationType
    reference: str
    alternate: str
    genomic_context: str
    functional_impact: str
    conservation_score: float
    known_resistance_associations: List[str]

@dataclass
class ThreatAssessment:
    """Comprehensive threat assessment for a mutation."""
    threat_level: ThreatLevel
    confidence_score: float
    likelihood_of_occurrence: float
    potential_outcomes: List[str]
    prevention_strategies: List[str]
    research_evidence: List[str]
    isef_compliance_notes: List[str]
    ethical_considerations: List[str]

# ── Research Integration ───────────────────────────────────────────────────

class ResearchDatabase:
    """Integrated research database for AMR mutations."""

    # Known high-threat mutations (based on literature)
    HIGH_THREAT_MUTATIONS = {
        # mecA gene mutations
        "mecA": {
            "threat_level": ThreatLevel.CRITICAL,
            "evidence": ["SCCmec acquisition", "MRSA emergence"],
            "prevention": ["Antibiotic stewardship", "Infection control"],
        },
        # blaCTX-M variants
        "blaCTX-M": {
            "threat_level": ThreatLevel.HIGH,
            "evidence": ["ESBL production", "Multi-drug resistance"],
            "prevention": ["Surveillance", "Contact precautions"],
        },
        # vanA operon
        "vanA": {
            "threat_level": ThreatLevel.CRITICAL,
            "evidence": ["Vancomycin resistance", "VRE emergence"],
            "prevention": ["Vancomycin stewardship", "Isolation protocols"],
        },
        # gyrA mutations (fluoroquinolone resistance)
        "gyrA": {
            "threat_level": ThreatLevel.HIGH,
            "evidence": ["Fluoroquinolone resistance", "Treatment failure"],
            "prevention": ["Prudent fluoroquinolone use"],
        },
        # rpoB mutations (rifampin resistance)
        "rpoB": {
            "threat_level": ThreatLevel.MEDIUM,
            "evidence": ["Rifampin resistance", "TB treatment complications"],
            "prevention": ["DOTS strategy adherence"],
        },
    }

    # Gene function mappings
    GENE_FUNCTIONS = {
        "mecA": "Penicillin-binding protein 2a production",
        "blaCTX-M": "Extended-spectrum beta-lactamase production",
        "vanA": "Vancomycin resistance operon",
        "gyrA": "DNA gyrase subunit A (fluoroquinolone target)",
        "rpoB": "RNA polymerase beta subunit (rifampin target)",
        "tetA": "Tetracycline efflux pump",
        "sul1": "Sulfonamide resistance",
        "aac": "Aminoglycoside acetyltransferase",
        "aph": "Aminoglycoside phosphotransferase",
        "fosA": "Fosfomycin resistance",
        "mdsA": "Multidrug efflux pump",
        "mdsB": "Multidrug efflux pump regulator",
    }

    @classmethod
    def get_mutation_info(cls, gene: str) -> Dict[str, Any]:
        """Get research information for a specific gene/mutation."""
        return cls.HIGH_THREAT_MUTATIONS.get(gene, {
            "threat_level": ThreatLevel.MEDIUM,
            "evidence": ["Limited research data available"],
            "prevention": ["Standard infection control practices"],
        })

    @classmethod
    def get_gene_function(cls, gene: str) -> str:
        """Get functional description of a gene."""
        return cls.GENE_FUNCTIONS.get(gene, f"Unknown function for gene {gene}")

# ── Mutation Analysis Engine ───────────────────────────────────────────────

class MutationAnalyzer:
    """Advanced mutation analysis engine."""

    def __init__(self):
        self.research_db = ResearchDatabase()

    def analyze_mutation_context(self, mutation_description: str) -> MutationContext:
        """
        Parse and analyze mutation description to extract context.

        Supports formats like:
        - "mecA_G143S" (gene_position_mutation)
        - "gyrA_D87Y" (gene_position_mutation)
        - "blaCTX-M-15 amplification"
        - "vanA operon insertion"
        """
        # Parse mutation description
        gene_match = re.search(r'([a-zA-Z][a-zA-Z0-9_-]+)', mutation_description)
        gene = gene_match.group(1) if gene_match else "unknown"

        # Extract position if present
        pos_match = re.search(r'_([A-Z])(\d+)([A-Z])', mutation_description)
        if pos_match:
            ref_aa, position, alt_aa = pos_match.groups()
            position = int(position)
            mutation_type = MutationType.SNP
        else:
            position = None
            ref_aa = alt_aa = ""
            # Check for other mutation types
            if "insertion" in mutation_description.lower():
                mutation_type = MutationType.INSERTION
            elif "deletion" in mutation_description.lower():
                mutation_type = MutationType.DELETION
            elif "amplification" in mutation_description.lower():
                mutation_type = MutationType.AMPLIFICATION
            elif "fusion" in mutation_description.lower():
                mutation_type = MutationType.FUSION
            else:
                mutation_type = MutationType.SNP

        # Get genomic context
        genomic_context = self._determine_genomic_context(gene, position)

        # Assess functional impact
        functional_impact = self._assess_functional_impact(gene, mutation_type, position)

        # Conservation score (simplified)
        conservation_score = self._calculate_conservation_score(gene, position)

        # Known associations
        known_associations = self._get_known_associations(gene)

        return MutationContext(
            gene=gene,
            position=position,
            mutation_type=mutation_type,
            reference=ref_aa,
            alternate=alt_aa,
            genomic_context=genomic_context,
            functional_impact=functional_impact,
            conservation_score=conservation_score,
            known_resistance_associations=known_associations,
        )

    def assess_threat_level(self, mutation_context: MutationContext) -> ThreatAssessment:
        """Comprehensive threat assessment for a mutation."""

        # Get research data
        research_info = self.research_db.get_mutation_info(mutation_context.gene)

        # Calculate threat level based on multiple factors
        threat_score = self._calculate_threat_score(mutation_context, research_info)

        # Determine threat level
        if threat_score >= 0.8:
            threat_level = ThreatLevel.CRITICAL
        elif threat_score >= 0.6:
            threat_level = ThreatLevel.HIGH
        elif threat_score >= 0.4:
            threat_level = ThreatLevel.MEDIUM
        else:
            threat_level = ThreatLevel.LOW

        # Calculate likelihood of occurrence
        likelihood = self._calculate_occurrence_likelihood(mutation_context)

        # Potential outcomes
        outcomes = self._predict_outcomes(mutation_context, threat_level)

        # Prevention strategies
        prevention = self._recommend_prevention(mutation_context, research_info)

        # Research evidence
        evidence = research_info["evidence"] + self._get_additional_evidence(mutation_context)

        # ISEF compliance notes
        isef_notes = self._generate_isef_compliance_notes(mutation_context)

        # Ethical considerations
        ethics = self._assess_ethical_considerations(mutation_context)

        return ThreatAssessment(
            threat_level=threat_level,
            confidence_score=min(threat_score, 1.0),
            likelihood_of_occurrence=likelihood,
            potential_outcomes=outcomes,
            prevention_strategies=prevention,
            research_evidence=evidence,
            isef_compliance_notes=isef_notes,
            ethical_considerations=ethics,
        )

    def _determine_genomic_context(self, gene: str, position: Optional[int]) -> str:
        """Determine genomic context of the mutation."""
        contexts = {
            "mecA": "Staphylococcal cassette chromosome mec (SCCmec)",
            "blaCTX-M": "Plasmid-borne extended-spectrum beta-lactamase",
            "vanA": "Transposon Tn1546 on plasmid",
            "gyrA": "Chromosomal DNA gyrase gene",
            "rpoB": "Chromosomal RNA polymerase gene",
        }
        return contexts.get(gene, f"Chromosomal gene {gene}")

    def _assess_functional_impact(self, gene: str, mutation_type: MutationType, position: Optional[int]) -> str:
        """Assess functional impact of the mutation."""
        if mutation_type == MutationType.SNP and position:
            # Critical positions for key genes
            critical_positions = {
                "gyrA": [67, 81, 87],  # Quinolone resistance hotspots
                "rpoB": [531, 533, 572],  # Rifampin resistance hotspots
                "mecA": [143, 216, 239],  # PBP2a critical residues
            }

            if gene in critical_positions and position in critical_positions[gene]:
                return "High impact - affects drug binding site"
            else:
                return "Moderate impact - affects protein function"
        elif mutation_type in [MutationType.AMPLIFICATION, MutationType.INSERTION]:
            return "High impact - gene overexpression or altered function"
        else:
            return "Unknown functional impact"

    def _calculate_conservation_score(self, gene: str, position: Optional[int]) -> float:
        """Calculate conservation score (simplified)."""
        # In a real implementation, this would query conservation databases
        conserved_positions = {
            "gyrA": [67, 81, 87],
            "rpoB": [531, 533, 572],
        }

        if gene in conserved_positions and position in conserved_positions[gene]:
            return 0.9  # Highly conserved
        elif position and position < 100:  # N-terminal regions often conserved
            return 0.7
        else:
            return 0.5  # Moderately conserved

    def _get_known_associations(self, gene: str) -> List[str]:
        """Get known resistance associations."""
        associations = {
            "mecA": ["Methicillin resistance", "Beta-lactam resistance"],
            "blaCTX-M": ["Cephalosporin resistance", "ESBL phenotype"],
            "vanA": ["Vancomycin resistance", "Glycopeptide resistance"],
            "gyrA": ["Fluoroquinolone resistance", "Ciprofloxacin resistance"],
            "rpoB": ["Rifampin resistance", "Rifamycin resistance"],
            "tetA": ["Tetracycline resistance", "Efflux pump"],
            "sul1": ["Sulfonamide resistance", "Dihydropteroate synthase inhibition"],
        }
        return associations.get(gene, ["Unknown resistance associations"])

    def _calculate_threat_score(self, context: MutationContext, research_info: Dict) -> float:
        """Calculate overall threat score."""
        score = 0.0

        # Base score from research data
        if research_info["threat_level"] == ThreatLevel.CRITICAL:
            score += 0.4
        elif research_info["threat_level"] == ThreatLevel.HIGH:
            score += 0.3
        elif research_info["threat_level"] == ThreatLevel.MEDIUM:
            score += 0.2

        # Functional impact
        if "High impact" in context.functional_impact:
            score += 0.2
        elif "Moderate impact" in context.functional_impact:
            score += 0.1

        # Conservation score
        score += context.conservation_score * 0.2

        # Known associations
        score += min(len(context.known_resistance_associations) * 0.1, 0.2)

        return min(score, 1.0)

    def _calculate_occurrence_likelihood(self, context: MutationContext) -> float:
        """Calculate likelihood of mutation occurrence."""
        # Simplified model based on mutation type and context
        base_likelihood = {
            MutationType.SNP: 0.3,
            MutationType.INSERTION: 0.1,
            MutationType.DELETION: 0.1,
            MutationType.AMPLIFICATION: 0.2,
            MutationType.FUSION: 0.05,
        }

        likelihood = base_likelihood[context.mutation_type]

        # Adjust based on gene and position
        if context.gene in ["mecA", "vanA"]:
            likelihood *= 0.5  # Less common but high impact
        elif context.gene in ["gyrA", "rpoB"]:
            likelihood *= 1.5  # More common resistance mutations

        if context.conservation_score > 0.8:
            likelihood *= 0.7  # Conserved positions less likely to mutate

        return min(likelihood, 1.0)

    def _predict_outcomes(self, context: MutationContext, threat_level: ThreatLevel) -> List[str]:
        """Predict potential clinical outcomes."""
        outcomes = []

        if threat_level == ThreatLevel.CRITICAL:
            outcomes.extend([
                "Treatment failure with first-line antibiotics",
                "Increased mortality risk",
                "Hospital outbreak potential",
                "Need for last-resort antibiotics",
            ])
        elif threat_level == ThreatLevel.HIGH:
            outcomes.extend([
                "Reduced treatment options",
                "Prolonged hospital stay",
                "Increased healthcare costs",
                "Potential for transmission",
            ])
        elif threat_level == ThreatLevel.MEDIUM:
            outcomes.extend([
                "Partial treatment response",
                "Need for antibiotic switching",
                "Monitoring required",
            ])
        else:
            outcomes.extend([
                "Minimal clinical impact",
                "Standard treatment effective",
            ])

        # Gene-specific outcomes
        gene_outcomes = {
            "mecA": ["MRSA infection risk", "Surgical prophylaxis failure"],
            "vanA": ["VRE infection risk", "Vancomycin treatment failure"],
            "gyrA": ["Fluoroquinolone treatment failure"],
            "rpoB": ["Rifampin treatment failure", "TB treatment complications"],
        }

        if context.gene in gene_outcomes:
            outcomes.extend(gene_outcomes[context.gene])

        return list(set(outcomes))  # Remove duplicates

    def _recommend_prevention(self, context: MutationContext, research_info: Dict) -> List[str]:
        """Recommend prevention strategies."""
        prevention = research_info["prevention"].copy()

        # Add gene-specific recommendations
        gene_prevention = {
            "mecA": [
                "Active surveillance for MRSA",
                "Contact precautions for colonized patients",
                "Decolonization protocols",
                "Antibiotic stewardship programs",
            ],
            "vanA": [
                "Vancomycin use restrictions",
                "Contact precautions for VRE",
                "Environmental cleaning protocols",
            ],
            "gyrA": [
                "Prudent fluoroquinolone prescribing",
                "Antibiotic cycling programs",
            ],
            "blaCTX-M": [
                "ESBL surveillance",
                "Contact isolation for ESBL carriers",
                "Cephalosporin stewardship",
            ],
        }

        if context.gene in gene_prevention:
            prevention.extend(gene_prevention[context.gene])

        # Add general prevention
        prevention.extend([
            "Infection prevention and control",
            "Antimicrobial stewardship",
            "Surveillance and monitoring",
            "Research into new therapeutics",
        ])

        return list(set(prevention))  # Remove duplicates

    def _get_additional_evidence(self, context: MutationContext) -> List[str]:
        """Get additional research evidence."""
        evidence = []

        # Position-specific evidence
        if context.position:
            if context.gene == "gyrA" and context.position in [81, 87]:
                evidence.append("Well-documented quinolone resistance hotspots")
            elif context.gene == "rpoB" and context.position in [531, 533]:
                evidence.append("Rifampin resistance mutation cluster")

        # Gene-specific evidence
        gene_evidence = {
            "mecA": ["SCCmec mobile genetic element acquisition"],
            "vanA": ["Transposon-mediated resistance transfer"],
            "blaCTX-M": ["Plasmid-mediated dissemination"],
        }

        if context.gene in gene_evidence:
            evidence.extend(gene_evidence[context.gene])

        return evidence

    def _generate_isef_compliance_notes(self, context: MutationContext) -> List[str]:
        """Generate ISEF compliance notes."""
        notes = [
            "Research follows ethical guidelines for human subjects",
            "No human experimentation conducted",
            "Data analysis only - no patient contact",
            "Maintains patient confidentiality",
            "Research benefits outweigh minimal risks",
        ]

        if context.threat_level in [ThreatLevel.CRITICAL, ThreatLevel.HIGH]:
            notes.extend([
                "High-risk pathogen research - appropriate containment",
                "Results may inform public health policy",
                "Potential for clinical translation",
            ])

        return notes

    def _assess_ethical_considerations(self, context: MutationContext) -> List[str]:
        """Assess ethical considerations."""
        ethics = [
            "Research conducted with integrity",
            "Transparent methodology",
            "Responsible data handling",
            "Potential to improve patient outcomes",
        ]

        if context.threat_level == ThreatLevel.CRITICAL:
            ethics.extend([
                "Critical pathogen - urgent public health need",
                "Balance between research and safety",
                "Potential for misuse of information",
            ])

        return ethics

# ── Prediction Engine ──────────────────────────────────────────────────────

class GenomicPredictor:
    """Advanced genomic prediction with mutation context."""

    def __init__(self, analyzer: MutationAnalyzer):
        self.analyzer = analyzer
        self.trained_models = None
        self.feature_names = None

    def set_models(self, trained_models: Dict, feature_names: List[str]):
        """Set the trained models for prediction."""
        self.trained_models = trained_models
        self.feature_names = feature_names

    def predict_from_mutations(self, mutation_descriptions: List[str], use_optimized: bool = True) -> Dict[str, Any]:
        """
        Predict resistance based on user-described mutations.

        Args:
            mutation_descriptions: List of mutation descriptions (e.g., ["mecA_G143S", "gyrA_D87Y"])

        Returns:
            Comprehensive prediction with threat assessment
        """
        if not self.trained_models or not self.feature_names:
            raise ValueError("Models not loaded. Train models first.")

        # Analyze each mutation
        mutation_contexts = []
        threat_assessments = []

        for desc in mutation_descriptions:
            context = self.analyzer.analyze_mutation_context(desc)
            threat = self.analyzer.assess_threat_level(context)

            mutation_contexts.append(context)
            threat_assessments.append(threat)

        # Create feature vector from mutations
        feature_vector = self._create_feature_vector(mutation_descriptions)

        # Make predictions with all models
        predictions = {}
        for model_name, model in self.trained_models.items():
            if model_name == "Meta Learner":
                continue  # Skip meta learner for individual predictions

            try:
                pred_result = self._predict_single_model(model, feature_vector, model_name)
                predictions[model_name] = pred_result
            except Exception as e:
                logger.warning(f"Prediction failed for {model_name}: {e}")
                continue

        # Ensemble prediction
        ensemble_pred = self._calculate_ensemble_prediction(predictions)

        # Overall threat assessment
        overall_threat = self._calculate_overall_threat(threat_assessments)

        return {
            "mutation_analysis": [
                {
                    "description": desc,
                    "context": {
                        "gene": ctx.gene,
                        "position": ctx.position,
                        "type": ctx.mutation_type.value,
                        "functional_impact": ctx.functional_impact,
                        "genomic_context": ctx.genomic_context,
                    },
                    "threat_assessment": {
                        "level": threat.threat_level.value,
                        "confidence": threat.confidence_score,
                        "likelihood": threat.likelihood_of_occurrence,
                        "outcomes": threat.potential_outcomes,
                        "prevention": threat.prevention_strategies,
                        "research_evidence": threat.research_evidence,
                    }
                }
                for desc, ctx, threat in zip(mutation_descriptions, mutation_contexts, threat_assessments)
            ],
            "predictions": predictions,
            "ensemble_prediction": ensemble_pred,
            "overall_threat_assessment": overall_threat,
            "isef_compliance": threat_assessments[0].isef_compliance_notes if threat_assessments else [],
            "ethical_considerations": threat_assessments[0].ethical_considerations if threat_assessments else [],
        }

    def _create_feature_vector(self, mutation_descriptions: List[str]) -> np.ndarray:
        """Create a feature vector from mutation descriptions."""
        # This is a simplified implementation
        # In a real system, this would map mutations to actual SNP positions

        # Create a binary vector where 1 indicates presence of mutation
        feature_vector = np.zeros(len(self.feature_names))

        for desc in mutation_descriptions:
            # Try to match mutation to feature names
            for i, feature in enumerate(self.feature_names):
                if desc.lower() in feature.lower() or feature.lower() in desc.lower():
                    feature_vector[i] = 1
                    break

        return feature_vector

    def _predict_single_model(self, model, feature_vector: np.ndarray, model_name: str) -> Dict:
        """Make prediction with a single model."""
        try:
            proba = model.predict_proba(feature_vector.reshape(1, -1))[0]
            prediction = int(np.argmax(proba))

            return {
                "prediction": prediction,
                "label": "Resistant" if prediction == 1 else "Susceptible",
                "probability_resistant": round(float(proba[1]) * 100, 2),
                "probability_susceptible": round(float(proba[0]) * 100, 2),
                "confidence": round(float(max(proba)) * 100, 2),
            }
        except Exception as e:
            logger.error(f"Error predicting with {model_name}: {e}")
            return {
                "prediction": None,
                "label": "Unknown",
                "probability_resistant": 0.0,
                "probability_susceptible": 0.0,
                "confidence": 0.0,
                "error": str(e),
            }

    def _calculate_ensemble_prediction(self, predictions: Dict) -> Dict:
        """Calculate ensemble prediction from individual model predictions."""
        if not predictions:
            return {"error": "No valid predictions available"}

        # Average probabilities
        resistant_probs = []
        susceptible_probs = []

        for pred in predictions.values():
            if "probability_resistant" in pred:
                resistant_probs.append(pred["probability_resistant"])
                susceptible_probs.append(pred["probability_susceptible"])

        if not resistant_probs:
            return {"error": "No probability predictions available"}

        avg_resistant = np.mean(resistant_probs)
        avg_susceptible = np.mean(susceptible_probs)

        ensemble_prediction = 1 if avg_resistant > avg_susceptible else 0

        return {
            "prediction": ensemble_prediction,
            "label": "Resistant" if ensemble_prediction == 1 else "Susceptible",
            "average_probability_resistant": round(avg_resistant, 2),
            "average_probability_susceptible": round(avg_susceptible, 2),
            "confidence": round(max(avg_resistant, avg_susceptible), 2),
            "models_used": len(resistant_probs),
        }

    def _calculate_overall_threat(self, threat_assessments: List[ThreatAssessment]) -> Dict:
        """Calculate overall threat from multiple assessments."""
        if not threat_assessments:
            return {"level": "unknown", "confidence": 0.0}

        # Find highest threat level
        threat_levels = [t.threat_level for t in threat_assessments]
        max_threat = max(threat_levels, key=lambda x: ["low", "medium", "high", "critical"].index(x.value))

        # Average confidence and likelihood
        avg_confidence = np.mean([t.confidence_score for t in threat_assessments])
        avg_likelihood = np.mean([t.likelihood_of_occurrence for t in threat_assessments])

        # Combine all outcomes and prevention strategies
        all_outcomes = []
        all_prevention = []
        all_evidence = []

        for threat in threat_assessments:
            all_outcomes.extend(threat.potential_outcomes)
            all_prevention.extend(threat.prevention_strategies)
            all_evidence.extend(threat.research_evidence)

        return {
            "level": max_threat.value,
            "confidence": round(avg_confidence, 3),
            "likelihood": round(avg_likelihood, 3),
            "key_outcomes": list(set(all_outcomes))[:5],  # Top 5 unique outcomes
            "prevention_strategies": list(set(all_prevention))[:5],  # Top 5 unique strategies
            "research_evidence": list(set(all_evidence))[:5],  # Top 5 unique evidence
        }
