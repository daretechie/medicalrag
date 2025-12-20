# Contributing to MedicalRAG

Thank you for your interest in contributing to MedicalRAG! This document provides guidelines for contributing.

## 🚀 Quick Start

1. **Fork** the repository
2. **Clone** your fork: `git clone https://github.com/YOUR_USERNAME/medicalrag.git`
3. **Install** dev dependencies: `pip install -e ".[dev]"`
4. **Create** a branch: `git checkout -b feature/your-feature`
5. **Make** your changes
6. **Test**: `pytest tests/`
7. **Lint**: `ruff check .`
8. **Commit**: `git commit -m "feat: add your feature"`
9. **Push**: `git push origin feature/your-feature`
10. **Open** a Pull Request

## 📋 Development Setup

```bash
# Clone and setup
git clone https://github.com/daretechie/medicalrag.git
cd medicalrag
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -e ".[dev]"

# Setup pre-commit hooks
pre-commit install

# Run tests
pytest tests/ -v
```

## 🎯 Priority Areas

We especially welcome contributions in:

- **New LLM Providers**: Add support for additional language models
- **Knowledge Sources**: Integrate more medical databases (FDA, WHO, etc.)
- **Performance**: Optimize vector search and caching
- **Documentation**: Improve examples and guides
- **Tests**: Increase test coverage

## 📝 Commit Convention

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add new feature
fix: bug fix
docs: documentation changes
test: add or update tests
refactor: code refactoring
chore: maintenance tasks
```

## 🧪 Testing Requirements

- All new features must include tests
- Maintain or improve code coverage
- Run the full test suite before submitting

```bash
# Full test suite
pytest tests/ -v --cov=medicalrag

# Specific tests
pytest tests/unit/test_rag_orchestrator.py -v
```

## 🔍 Code Style

- We use **Ruff** for linting and formatting
- Follow PEP 8 guidelines
- Use type hints for all functions
- Document public APIs with docstrings

```bash
# Check linting
ruff check .

# Auto-fix issues
ruff check . --fix

# Format code
ruff format .
```

## 🏥 Medical AI Guidelines

When contributing to medical AI functionality:

1. **Safety First**: Never provide direct medical diagnoses
2. **Citations Required**: All medical claims must be sourced
3. **Confidence Scores**: Include uncertainty metrics
4. **Human-in-Loop**: Critical decisions require clinician review
5. **HIPAA Awareness**: Never log PHI in plain text

## 📄 Pull Request Process

1. Update documentation for any new features
2. Add tests for new functionality
3. Ensure all tests pass
4. Update CHANGELOG.md
5. Request review from maintainers

## 🤝 Code of Conduct

Please read and follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## ❓ Questions?

- Open a [Discussion](https://github.com/daretechie/medicalrag/discussions)
- Email: deeprince2020@gmail.com

---

Thank you for contributing to open source healthcare AI! 🏥
