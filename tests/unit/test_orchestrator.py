"""
Tests for RAG Orchestrator
"""

import pytest
from medicalrag.core.orchestrator import MedicalRAGService
from medicalrag.core.base import QueryComplexity, MedicalContext


class TestMedicalRAGService:
    """Test suite for MedicalRAGService"""

    def setup_method(self):
        """Setup test fixtures"""
        self.service = MedicalRAGService()

    def test_assess_complexity_simple(self):
        """Test simple query detection"""
        query = "What is diabetes?"
        complexity = self.service.assess_complexity(query)
        assert complexity == QueryComplexity.SIMPLE

    def test_assess_complexity_critical(self):
        """Test critical query detection"""
        query = "Patient has severe chest pain and difficulty breathing"
        complexity = self.service.assess_complexity(query)
        assert complexity == QueryComplexity.CRITICAL

    def test_assess_complexity_complex(self):
        """Test complex query detection"""
        query = "What is the differential diagnosis for persistent cough?"
        complexity = self.service.assess_complexity(query)
        assert complexity == QueryComplexity.COMPLEX

    def test_assess_complexity_with_context(self):
        """Test complexity with critical urgency context"""
        query = "Patient has headache"
        ctx = MedicalContext(query=query, urgency="critical")
        complexity = self.service.assess_complexity(query, ctx)
        assert complexity == QueryComplexity.CRITICAL

    def test_retrieve_documents_diabetes(self):
        """Test document retrieval for diabetes query"""
        docs = self.service.retrieve_documents("diabetes symptoms", top_k=3)
        assert len(docs) <= 3
        assert len(docs) > 0
        assert any("diabetes" in doc.lower() for doc in docs)

    def test_calculate_agreement_high(self):
        """Test high agreement calculation"""
        response1 = "Diabetes is a metabolic disorder affecting glucose regulation."
        response2 = "Diabetes is a condition that affects glucose metabolism."
        agreement = self.service._calculate_agreement(response1, response2)
        assert agreement > 0.5

    def test_calculate_agreement_low(self):
        """Test low agreement calculation"""
        response1 = "Take medication immediately."
        response2 = "No treatment necessary, monitor only."
        agreement = self.service._calculate_agreement(response1, response2)
        assert agreement < 0.5
