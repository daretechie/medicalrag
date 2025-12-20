# MedicalRAG

[![CI](https://github.com/daretechie/medicalrag/actions/workflows/ci.yml/badge.svg)](https://github.com/daretechie/medicalrag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org/)
[![Sponsor](https://img.shields.io/badge/Sponsor-MedicalRAG-pink?logo=github-sponsors)](https://github.com/sponsors/daretechie)

> **Medical Retrieval-Augmented Generation API**

MedicalRAG is an open source, production-grade RAG engine for clinical decision support. It combines PubMed literature retrieval with multi-LLM orchestration to provide evidence-based medical answers with citations.

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Multi-LLM Failover** | Gemini → Claude → OpenAI → Self-hosted (Meditron) |
| **Ensemble Voting** | Critical queries use multiple LLMs for consensus |
| **PubMed Integration** | Ingest and search medical literature |
| **Weaviate Vector DB** | HIPAA-ready semantic search |
| **Citation Tracking** | Every answer includes verifiable sources |
| **HIPAA Audit Logging** | Full compliance-ready audit trail |

## 🚀 Quick Start

### Option 1: Developer Path (KISS)

```bash
# Clone and install
git clone https://github.com/daretechie/medicalrag.git
cd medicalrag
pip install -e ".[dev]"

# Configure
cp .env.example .env
# Add your API keys to .env

# Run
uvicorn medicalrag.main:app --reload
```

### Option 2: Docker (Production)

```bash
docker compose up -d
```

## 🔑 Environment Variables

```bash
# Required: At least one LLM provider
GOOGLE_API_KEY=your-gemini-key
ANTHROPIC_API_KEY=your-claude-key       # Optional fallback
OPENAI_API_KEY=your-openai-key          # Optional fallback

# Vector Database
WEAVIATE_URL=http://localhost:8080      # Or use embedded
WEAVIATE_API_KEY=                        # Optional for cloud

# Configuration
PRIMARY_LLM_PROVIDER=gemini              # gemini, claude, openai
FALLBACK_LLM_PROVIDER=claude
LOG_LEVEL=INFO
```

## 📡 API Endpoints

### Query Medical Knowledge

```bash
POST /api/v1/query
Content-Type: application/json

{
  "query": "What are the first-line treatments for type 2 diabetes?",
  "patient_age": 55,
  "medical_context": ["hypertension", "obesity"],
  "urgency": "normal"
}
```

**Response:**
```json
{
  "answer": "First-line treatment for type 2 diabetes typically includes...",
  "confidence": 0.92,
  "provider": "gemini",
  "citations": [
    {"source": "PubMed", "id": "37123456", "title": "ADA Standards of Care 2024"}
  ],
  "complexity": "moderate",
  "tokens_used": 1250,
  "latency_ms": 450
}
```

### Ingest PubMed Articles

```bash
POST /api/v1/ingest/pubmed
Content-Type: application/json

{
  "topic": "diabetes treatment",
  "max_articles": 100
}
```

### Health Check

```bash
GET /health

# Returns status of all services (LLM providers, vector DB)
```

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Application                     │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ Query API   │  │ Ingest API  │  │ Health API          │  │
│  └──────┬──────┘  └──────┬──────┘  └─────────────────────┘  │
│         │                │                                   │
│  ┌──────▼────────────────▼──────────────────────────────┐   │
│  │              RAG Orchestrator                         │   │
│  │  • Query complexity assessment                        │   │
│  │  • Intelligent routing (critical → ensemble)          │   │
│  │  • HIPAA audit logging                                │   │
│  └──────────────────────┬───────────────────────────────┘   │
│                         │                                    │
│  ┌──────────────────────▼───────────────────────────────┐   │
│  │              LLM Provider Factory                     │   │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌──────────┐   │   │
│  │  │ Gemini  │ │ Claude  │ │ OpenAI  │ │ Meditron │   │   │
│  │  └─────────┘ └─────────┘ └─────────┘ └──────────┘   │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              Vector Database (Weaviate)               │   │
│  │  • PubMed articles    • Clinical guidelines           │   │
│  │  • Drug databases     • Medical textbooks             │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

## 🔒 Security & Compliance

- **HIPAA Ready**: Audit logging, encryption at rest/transit
- **No PHI Storage**: Queries are logged without patient identifiers
- **Rate Limiting**: Built-in protection against abuse
- **API Key Auth**: Secure access control

See [SECURITY.md](SECURITY.md) for detailed security guidelines.

## 🧪 Testing

```bash
# Unit tests
pytest tests/unit -v

# E2E tests (requires running services)
docker compose up -d
pytest tests/e2e -v

# Coverage
pytest --cov=medicalrag --cov-report=html
```

## 🐳 Deployment

### Docker

```bash
docker build -t medicalrag:latest .
docker run -p 8000:8000 --env-file .env medicalrag:latest
```

### Kubernetes

```bash
kubectl apply -f k8s/
```

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

**Priority areas:**
- New LLM provider integrations
- Additional medical knowledge sources
- Performance optimizations
- Documentation improvements

## 🏢 Enterprise Support

Need SLA support, custom integrations, or managed hosting?

**MedicalRAG Enterprise** offers:
- 24/7 Priority Support
- Custom LLM Fine-tuning
- On-premise Deployment
- HIPAA BAA Available

📧 [Contact for Enterprise](mailto:deeprince2020@gmail.com)

## 📜 License

This project is licensed under the [MIT License](LICENSE).

---

**Part of the LuminaMed Ecosystem** | [VeriMed](https://github.com/daretechie/verimed) • MedicalRAG
